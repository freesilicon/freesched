/*
 * Per-layer fixed-stride .fspack contiguous expert packer & strict loader.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Enforces 16-byte ARM64 NEON / Vulkan storage-buffer sub-tensor alignment and
 * 4 KiB page-aligned fixed expertStride at single-pass repack time without
 * requantization so every expert miss is a single contiguous read.
 */
#include "fs_moe_stream.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

struct fs_fspack_file {
  int                         fd;
  int                         owns_fd;
  uint64_t                    base_offset;
  uint64_t                    byte_length;
  fs_fspack_header_t          hdr;
  fs_fspack_subtensor_desc_t  subtensors[FS_FSPACK_MAX_SUBTENSORS];
};

static_assert(sizeof(off_t) >= 8, "fs_fspack requires 64-bit off_t for pread");

namespace {

bool is_pow2_u32(uint32_t v) {
  return v != 0u && (v & (v - 1u)) == 0u;
}

bool align_up_u64_checked(uint64_t val, uint64_t align, uint64_t* out) {
  if (align == 0u || (align & (align - 1u)) != 0u) {
    return false;
  }
  const uint64_t mask = align - 1u;
  if (val > std::numeric_limits<uint64_t>::max() - mask) {
    return false;
  }
  *out = (val + mask) & ~mask;
  return true;
}

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
    return false;
  }
  *out = a * b;
  return true;
}

bool add_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    return false;
  }
  *out = a + b;
  return true;
}

uint32_t crc32_update(uint32_t crc, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  crc = ~crc;
  for (size_t i = 0; i < len; ++i) {
    crc ^= p[i];
    for (int b = 0; b < 8; ++b) {
      const uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1u)));
      crc = (crc >> 1u) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}

uint32_t compute_fspack_crc32(const fs_fspack_header_t& hdr,
                              const fs_fspack_subtensor_desc_t* subs,
                              uint32_t num_subs) {
  fs_fspack_header_t zeroed = hdr;
  zeroed.header_crc32       = 0u;
  uint32_t crc              = crc32_update(0u, &zeroed, sizeof(zeroed));
  if (num_subs > 0u) {
    crc = crc32_update(crc, subs, static_cast<size_t>(num_subs) * sizeof(fs_fspack_subtensor_desc_t));
  }
  return crc;
}

fs_status_t write_full(int fd, const void* buf, size_t len) {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t      written = 0u;
  while (written < len) {
    ssize_t rc = write(fd, p + written, len - written);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return FS_ERR_IO;
    }
    if (rc == 0) {
      return FS_ERR_IO;
    }
    written += static_cast<size_t>(rc);
  }
  return FS_OK;
}

fs_status_t pread_full(int fd, void* buf, size_t len, uint64_t offset) {
  auto*  p    = static_cast<uint8_t*>(buf);
  size_t done = 0u;
  while (done < len) {
    ssize_t rc = pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
    if (rc < 0) {
      if (errno == EINTR) continue;
      return FS_ERR_IO;
    }
    if (rc == 0) {
      return FS_ERR_IO;
    }
    done += static_cast<size_t>(rc);
  }
  return FS_OK;
}

fs_status_t validate_layout(const fs_fspack_header_t&         hdr,
                            const fs_fspack_subtensor_desc_t* subs,
                            uint64_t                          actual_file_size) {
  if (hdr.magic != FS_FSPACK_MAGIC || hdr.version != FS_FSPACK_VERSION) {
    return FS_ERR_INVALID_ARG;
  }
  if (hdr.num_experts == 0u || hdr.num_experts > FS_MOE_MAX_EXPERTS) {
    return FS_ERR_INVALID_ARG;
  }
  if (hdr.num_subtensors == 0u || hdr.num_subtensors > FS_FSPACK_MAX_SUBTENSORS) {
    return FS_ERR_INVALID_ARG;
  }
  if (!is_pow2_u32(hdr.subtensor_align) || hdr.subtensor_align < FS_FSPACK_SUBTENSOR_ALIGN) {
    return FS_ERR_INVALID_ARG;
  }
  if (!is_pow2_u32(hdr.page_align) || hdr.page_align < FS_FSPACK_PAGE_ALIGN) {
    return FS_ERR_INVALID_ARG;
  }
  if (hdr.expert_stride == 0u || (hdr.expert_stride % hdr.page_align) != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const uint64_t raw_meta = sizeof(fs_fspack_header_t) +
                            static_cast<uint64_t>(hdr.num_subtensors) * sizeof(fs_fspack_subtensor_desc_t);
  if (hdr.data_offset < raw_meta || (hdr.data_offset % hdr.page_align) != 0u) {
    return FS_ERR_INVALID_ARG;
  }

  const uint32_t expected_crc = compute_fspack_crc32(hdr, subs, hdr.num_subtensors);
  if (hdr.header_crc32 != expected_crc) {
    return FS_ERR_INVALID_ARG;
  }

  /* Verify every sub-tensor is 16B+ aligned, in-bounds, and non-overlapping. */
  uint64_t prev_end = 0u;
  for (uint32_t i = 0; i < hdr.num_subtensors; ++i) {
    const fs_fspack_subtensor_desc_t& st = subs[i];
    if (st.byte_size == 0u) {
      return FS_ERR_INVALID_ARG;
    }
    if ((st.rel_offset % hdr.subtensor_align) != 0u) {
      return FS_ERR_INVALID_ARG;
    }
    if (st.rel_offset < prev_end) {
      return FS_ERR_INVALID_ARG;
    }
    uint64_t st_end = 0u;
    if (!add_u64_checked(st.rel_offset, st.byte_size, &st_end) || st_end > hdr.expert_stride) {
      return FS_ERR_OVERFLOW;
    }
    prev_end = st_end;
  }

  uint64_t payload_bytes = 0u;
  uint64_t expected_size = 0u;
  if (!mul_u64_checked(static_cast<uint64_t>(hdr.num_experts), hdr.expert_stride, &payload_bytes) ||
      !add_u64_checked(hdr.data_offset, payload_bytes, &expected_size)) {
    return FS_ERR_OVERFLOW;
  }
  if (hdr.total_file_bytes != expected_size || actual_file_size < expected_size) {
    return FS_ERR_INVALID_ARG;
  }
  return FS_OK;
}

} /* namespace */

extern "C" {

fs_status_t fs_fspack_pack_layer(const char*                  out_path,
                                 const fs_fspack_pack_spec_t* spec,
                                 fs_fspack_read_fn            read_cb,
                                 void*                        user_data,
                                 fs_fspack_header_t*          out_header) {
  if (!out_path || !spec || !read_cb || !spec->subtensors ||
      spec->num_experts == 0u || spec->num_experts > FS_MOE_MAX_EXPERTS ||
      spec->num_subtensors == 0u || spec->num_subtensors > FS_FSPACK_MAX_SUBTENSORS) {
    return FS_ERR_INVALID_ARG;
  }

  const uint32_t sub_align  = spec->subtensor_align ? spec->subtensor_align : FS_FSPACK_SUBTENSOR_ALIGN;
  const uint32_t page_align = spec->page_align ? spec->page_align : FS_FSPACK_PAGE_ALIGN;
  if (!is_pow2_u32(sub_align) || sub_align < FS_FSPACK_SUBTENSOR_ALIGN ||
      !is_pow2_u32(page_align) || page_align < FS_FSPACK_PAGE_ALIGN) {
    return FS_ERR_INVALID_ARG;
  }

  fs_fspack_subtensor_desc_t packed_subs[FS_FSPACK_MAX_SUBTENSORS];
  std::memset(packed_subs, 0, sizeof(packed_subs));

  uint64_t cursor = 0u;
  for (uint32_t i = 0; i < spec->num_subtensors; ++i) {
    if (spec->subtensors[i].byte_size == 0u) {
      return FS_ERR_INVALID_ARG;
    }
    uint64_t aligned_off = 0u;
    if (!align_up_u64_checked(cursor, sub_align, &aligned_off)) {
      return FS_ERR_OVERFLOW;
    }
    packed_subs[i]            = spec->subtensors[i];
    packed_subs[i].name[FS_FSPACK_SUBTENSOR_NAME - 1u] = '\0';
    packed_subs[i].rel_offset = aligned_off;
    if (!add_u64_checked(aligned_off, packed_subs[i].byte_size, &cursor)) {
      return FS_ERR_OVERFLOW;
    }
  }

  uint64_t expert_stride = 0u;
  if (!align_up_u64_checked(cursor, page_align, &expert_stride) || expert_stride == 0u) {
    return FS_ERR_OVERFLOW;
  }

  const uint64_t raw_meta = sizeof(fs_fspack_header_t) +
                            static_cast<uint64_t>(spec->num_subtensors) * sizeof(fs_fspack_subtensor_desc_t);
  uint64_t data_offset = 0u;
  if (!align_up_u64_checked(raw_meta, page_align, &data_offset)) {
    return FS_ERR_OVERFLOW;
  }

  uint64_t payload_bytes = 0u;
  uint64_t total_bytes   = 0u;
  if (!mul_u64_checked(static_cast<uint64_t>(spec->num_experts), expert_stride, &payload_bytes) ||
      !add_u64_checked(data_offset, payload_bytes, &total_bytes)) {
    return FS_ERR_OVERFLOW;
  }

  fs_fspack_header_t hdr;
  std::memset(&hdr, 0, sizeof(hdr));
  hdr.magic            = FS_FSPACK_MAGIC;
  hdr.version          = FS_FSPACK_VERSION;
  hdr.layer_idx        = spec->layer_idx;
  hdr.num_experts      = spec->num_experts;
  hdr.subtensor_align  = sub_align;
  hdr.page_align       = page_align;
  hdr.num_subtensors   = spec->num_subtensors;
  hdr.data_offset      = data_offset;
  hdr.expert_stride    = expert_stride;
  hdr.total_file_bytes = total_bytes;
  hdr.header_crc32     = compute_fspack_crc32(hdr, packed_subs, spec->num_subtensors);

  int fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) {
    return FS_ERR_IO;
  }

  fs_status_t st = write_full(fd, &hdr, sizeof(hdr));
  if (st == FS_OK) {
    st = write_full(fd, packed_subs,
                    static_cast<size_t>(spec->num_subtensors) * sizeof(fs_fspack_subtensor_desc_t));
  }
  if (st == FS_OK && data_offset > raw_meta) {
    std::vector<uint8_t> pad(static_cast<size_t>(data_offset - raw_meta), 0u);
    st = write_full(fd, pad.data(), pad.size());
  }

  /* Single-pass bounded-heap repack: allocate exactly ONE expert_stride staging buffer. */
  if (st == FS_OK) {
    std::vector<uint8_t> expert_buf(static_cast<size_t>(expert_stride), 0u);
    for (uint32_t e = 0; e < spec->num_experts && st == FS_OK; ++e) {
      std::memset(expert_buf.data(), 0, expert_buf.size());
      for (uint32_t s = 0; s < spec->num_subtensors; ++s) {
        st = read_cb(e, s, expert_buf.data() + packed_subs[s].rel_offset,
                     static_cast<size_t>(packed_subs[s].byte_size), user_data);
        if (st != FS_OK) {
          break;
        }
      }
      if (st == FS_OK) {
        st = write_full(fd, expert_buf.data(), expert_buf.size());
      }
    }
  }

  if (close(fd) != 0 && st == FS_OK) {
    st = FS_ERR_IO;
  }
  if (st != FS_OK) {
    unlink(out_path);
    return st;
  }
  if (out_header) {
    *out_header = hdr;
  }
  return FS_OK;
}

fs_status_t fs_fspack_open_fd(int                fd,
                              uint64_t           base_offset,
                              uint64_t           byte_length,
                              int                take_ownership,
                              fs_fspack_file_t** out_file) {
  if (fd < 0 || !out_file) {
    return FS_ERR_INVALID_ARG;
  }
  *out_file = nullptr;

  if (byte_length < sizeof(fs_fspack_header_t)) {
    return FS_ERR_INVALID_ARG;
  }
  const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  uint64_t       end_off = 0u;
  if (base_offset > max_off || !add_u64_checked(base_offset, byte_length, &end_off) ||
      end_off > max_off) {
    return FS_ERR_OVERFLOW;
  }

  struct stat st_buf;
  if (fstat(fd, &st_buf) != 0) {
    return FS_ERR_IO;
  }
  if (S_ISDIR(st_buf.st_mode) || S_ISFIFO(st_buf.st_mode) || S_ISSOCK(st_buf.st_mode)) {
    return FS_ERR_INVALID_ARG;
  }
  /* Verify descriptor is seekable (pread-compatible, e.g., regular file or SAF fd). */
  if (lseek(fd, 0, SEEK_CUR) < 0 && errno == ESPIPE) {
    return FS_ERR_INVALID_ARG;
  }
  if (S_ISREG(st_buf.st_mode)) {
    if (st_buf.st_size < 0 || end_off > static_cast<uint64_t>(st_buf.st_size)) {
      return FS_ERR_INVALID_ARG;
    }
  }

  auto* f = new (std::nothrow) fs_fspack_file();
  if (!f) return FS_ERR_NO_MEMORY;
  std::memset(f, 0, sizeof(*f));
  f->fd          = fd;
  f->owns_fd     = take_ownership ? 1 : 0;
  f->base_offset = base_offset;
  f->byte_length = byte_length;

  fs_status_t rc = pread_full(fd, &f->hdr, sizeof(f->hdr), base_offset);
  if (rc != FS_OK) {
    delete f;
    return rc;
  }
  if (f->hdr.num_subtensors == 0u || f->hdr.num_subtensors > FS_FSPACK_MAX_SUBTENSORS) {
    delete f;
    return FS_ERR_INVALID_ARG;
  }
  const size_t sub_bytes = static_cast<size_t>(f->hdr.num_subtensors) * sizeof(fs_fspack_subtensor_desc_t);
  if (sizeof(fs_fspack_header_t) + sub_bytes > byte_length) {
    delete f;
    return FS_ERR_INVALID_ARG;
  }
  uint64_t sub_off = 0u;
  if (!add_u64_checked(base_offset, sizeof(fs_fspack_header_t), &sub_off)) {
    delete f;
    return FS_ERR_OVERFLOW;
  }
  rc = pread_full(fd, f->subtensors, sub_bytes, sub_off);
  if (rc != FS_OK) {
    delete f;
    return rc;
  }

  rc = validate_layout(f->hdr, f->subtensors, byte_length);
  if (rc != FS_OK) {
    delete f;
    return rc;
  }

  *out_file = f;
  return FS_OK;
}

fs_status_t fs_fspack_open(const char* path, fs_fspack_file_t** out_file) {
  if (!path || !out_file) {
    return FS_ERR_INVALID_ARG;
  }
  *out_file = nullptr;

  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return FS_ERR_IO;
  }

  struct stat st_buf;
  if (fstat(fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode) ||
      st_buf.st_size < static_cast<off_t>(sizeof(fs_fspack_header_t))) {
    close(fd);
    return FS_ERR_INVALID_ARG;
  }
  const uint64_t actual_size = static_cast<uint64_t>(st_buf.st_size);
  const fs_status_t rc = fs_fspack_open_fd(fd, 0u, actual_size, 1, out_file);
  if (rc != FS_OK) {
    close(fd);
  }
  return rc;
}

void fs_fspack_close(fs_fspack_file_t* file) {
  if (!file) {
    return;
  }
  if (file->owns_fd && file->fd >= 0) {
    close(file->fd);
  }
  delete file;
}

const fs_fspack_header_t* fs_fspack_header(const fs_fspack_file_t* file) {
  return file ? &file->hdr : nullptr;
}

const fs_fspack_subtensor_desc_t* fs_fspack_subtensor(const fs_fspack_file_t* file, uint32_t idx) {
  if (!file || idx >= file->hdr.num_subtensors) {
    return nullptr;
  }
  return &file->subtensors[idx];
}

int fs_fspack_fd(const fs_fspack_file_t* file) {
  return file ? file->fd : -1;
}

uint64_t fs_fspack_base_offset(const fs_fspack_file_t* file) {
  return file ? file->base_offset : 0u;
}

uint64_t fs_fspack_byte_length(const fs_fspack_file_t* file) {
  return file ? file->byte_length : 0u;
}

fs_status_t fs_fspack_expert_offset(const fs_fspack_file_t* file,
                                    uint32_t                expert_idx,
                                    uint64_t*               out_file_offset,
                                    uint64_t*               out_stride) {
  if (!file || expert_idx >= file->hdr.num_experts || !out_file_offset) {
    return FS_ERR_INVALID_ARG;
  }
  uint64_t rel         = 0u;
  uint64_t off_in_pack = 0u;
  uint64_t end_in_pack = 0u;
  uint64_t abs_off     = 0u;
  if (!mul_u64_checked(static_cast<uint64_t>(expert_idx), file->hdr.expert_stride, &rel) ||
      !add_u64_checked(file->hdr.data_offset, rel, &off_in_pack) ||
      !add_u64_checked(off_in_pack, file->hdr.expert_stride, &end_in_pack) ||
      end_in_pack > file->hdr.total_file_bytes ||
      end_in_pack > file->byte_length ||
      !add_u64_checked(file->base_offset, off_in_pack, &abs_off)) {
    return FS_ERR_OVERFLOW;
  }
  *out_file_offset = abs_off;
  if (out_stride) {
    *out_stride = file->hdr.expert_stride;
  }
  return FS_OK;
}

} /* extern "C" */
