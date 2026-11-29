/*
 * Contiguous MoE Flash Streamer, Exclusive-Lease Whole-Run LFU Cache,
 * Coarse 2-Barrier Overlap Scheduler & METH-01 Parity Gate.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_moe_stream.h"
#include "fs_internal.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

/*
 * STRICT ANDROID ANTI-FOOTGUN RULE:
 * Never probe SYS_io_uring_setup or invoke io_uring syscalls on Android
 * (seccomp SIGSYS under app/Zygote sandbox). Unconditionally use the
 * bounded 64-bit pread/preadv pthread pool under __ANDROID__.
 */
#if defined(__linux__) && !defined(__ANDROID__)
#include <sys/mman.h>
#include <sys/syscall.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define FS_HAVE_LINUX_IO_URING 1
#endif
#endif
#endif

namespace {

struct fs_io_job {
  void*    dst;
  uint64_t file_offset;
  uint64_t byte_size;
  int      status; /* fs_status_t */
};

fs_status_t pread_exact(int fd, void* dst, size_t count, uint64_t offset) {
  auto*  p    = static_cast<uint8_t*>(dst);
  size_t done = 0u;
  while (done < count) {
    ssize_t rc = pread(fd, p + done, count - done, static_cast<off_t>(offset + done));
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

#if defined(FS_HAVE_LINUX_IO_URING) && !defined(__ANDROID__)
struct fs_uring_ring {
  int                  ring_fd   = -1;
  uint32_t             sq_entries = 0u;
  uint32_t             cq_entries = 0u;
  void*                sq_ptr    = MAP_FAILED;
  size_t               sq_map_sz = 0u;
  void*                cq_ptr    = MAP_FAILED;
  size_t               cq_map_sz = 0u;
  struct io_uring_sqe* sqes      = nullptr;
  size_t               sqes_sz   = 0u;

  uint32_t*            sq_head   = nullptr;
  uint32_t*            sq_tail   = nullptr;
  uint32_t*            sq_mask   = nullptr;
  uint32_t*            sq_array  = nullptr;

  uint32_t*            cq_head   = nullptr;
  uint32_t*            cq_tail   = nullptr;
  uint32_t*            cq_mask   = nullptr;
  struct io_uring_cqe* cqes      = nullptr;

  bool init(uint32_t qd) {
    struct io_uring_params params;
    std::memset(&params, 0, sizeof(params));
    int fd = static_cast<int>(syscall(SYS_io_uring_setup, qd, &params));
    if (fd < 0) {
      return false;
    }
    ring_fd    = fd;
    sq_entries = params.sq_entries;
    cq_entries = params.cq_entries;

    sq_map_sz = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
    cq_map_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    if (params.features & IORING_FEAT_SINGLE_MMAP) {
      if (cq_map_sz > sq_map_sz) sq_map_sz = cq_map_sz;
      cq_map_sz = sq_map_sz;
    }

    sq_ptr = mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                  ring_fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
      destroy();
      return false;
    }
    if (params.features & IORING_FEAT_SINGLE_MMAP) {
      cq_ptr = sq_ptr;
    } else {
      cq_ptr = mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                    ring_fd, IORING_OFF_CQ_RING);
      if (cq_ptr == MAP_FAILED) {
        destroy();
        return false;
      }
    }

    sqes_sz = params.sq_entries * sizeof(struct io_uring_sqe);
    void* sqe_mem = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         ring_fd, IORING_OFF_SQES);
    if (sqe_mem == MAP_FAILED) {
      destroy();
      return false;
    }
    sqes = static_cast<struct io_uring_sqe*>(sqe_mem);

    auto* sqb = static_cast<uint8_t*>(sq_ptr);
    auto* cqb = static_cast<uint8_t*>(cq_ptr);
    sq_head   = reinterpret_cast<uint32_t*>(sqb + params.sq_off.head);
    sq_tail   = reinterpret_cast<uint32_t*>(sqb + params.sq_off.tail);
    sq_mask   = reinterpret_cast<uint32_t*>(sqb + params.sq_off.ring_mask);
    sq_array  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.array);

    cq_head   = reinterpret_cast<uint32_t*>(cqb + params.cq_off.head);
    cq_tail   = reinterpret_cast<uint32_t*>(cqb + params.cq_off.tail);
    cq_mask   = reinterpret_cast<uint32_t*>(cqb + params.cq_off.ring_mask);
    cqes      = reinterpret_cast<struct io_uring_cqe*>(cqb + params.cq_off.cqes);
    return true;
  }

  void destroy() {
    if (sqes) {
      munmap(sqes, sqes_sz);
      sqes = nullptr;
    }
    if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) {
      munmap(cq_ptr, cq_map_sz);
    }
    cq_ptr = MAP_FAILED;
    if (sq_ptr != MAP_FAILED) {
      munmap(sq_ptr, sq_map_sz);
      sq_ptr = MAP_FAILED;
    }
    if (ring_fd >= 0) {
      close(ring_fd);
      ring_fd = -1;
    }
  }

  fs_status_t read_batch(int fd, fs_io_job* jobs, size_t count) {
    if (ring_fd < 0 || !jobs) return FS_ERR_IO;
    size_t idx = 0u;
    while (idx < count) {
      const size_t chunk = std::min<size_t>(count - idx, sq_entries);
      uint32_t     tail  = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
      for (size_t i = 0; i < chunk; ++i) {
        const uint32_t slot = tail & *sq_mask;
        struct io_uring_sqe& sqe = sqes[slot];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode    = IORING_OP_READ;
        sqe.fd        = fd;
        sqe.off       = jobs[idx + i].file_offset;
        sqe.addr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(jobs[idx + i].dst));
        sqe.len       = static_cast<uint32_t>(jobs[idx + i].byte_size);
        sqe.user_data = static_cast<uint64_t>(idx + i);
        sq_array[slot] = slot;
        ++tail;
      }
      __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

      long rc = syscall(SYS_io_uring_enter, ring_fd, static_cast<uint32_t>(chunk),
                        static_cast<uint32_t>(chunk), IORING_ENTER_GETEVENTS, nullptr, 0);
      if (rc < 0) {
        return FS_ERR_IO;
      }

      size_t completed = 0u;
      while (completed < chunk) {
        uint32_t head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
        uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        if (head == ctail) {
          long wrc = syscall(SYS_io_uring_enter, ring_fd, 0u,
                             static_cast<uint32_t>(chunk - completed),
                             IORING_ENTER_GETEVENTS, nullptr, 0);
          if (wrc < 0 && errno != EINTR) {
            return FS_ERR_IO;
          }
          continue;
        }
        while (head != ctail && completed < chunk) {
          const struct io_uring_cqe& cqe = cqes[head & *cq_mask];
          const size_t               jid = static_cast<size_t>(cqe.user_data);
          if (cqe.res == static_cast<int32_t>(jobs[jid].byte_size)) {
            jobs[jid].status = FS_OK;
          } else if (cqe.res > 0) {
            /* Short read: finish remainder synchronously via pread_exact. */
            const uint64_t got = static_cast<uint64_t>(cqe.res);
            jobs[jid].status   = pread_exact(
                fd, static_cast<uint8_t*>(jobs[jid].dst) + got,
                static_cast<size_t>(jobs[jid].byte_size - got),
                jobs[jid].file_offset + got);
          } else {
            jobs[jid].status = FS_ERR_IO;
          }
          ++head;
          ++completed;
        }
        __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
      }
      idx += chunk;
    }
    for (size_t i = 0; i < count; ++i) {
      if (jobs[i].status != FS_OK) {
        return static_cast<fs_status_t>(jobs[i].status);
      }
    }
    return FS_OK;
  }
};
#endif /* FS_HAVE_LINUX_IO_URING */

struct fs_slot_entry {
  void*    ptr               = nullptr; /* 2 MiB-aligned preallocated slot memory */
  int32_t  expert_id         = -1;      /* Resident expert_id or -1 if empty/evicted */
  uint64_t last_use_clock    = 0u;
  uint64_t generation        = 1u;      /* Monotonic lease generation */
  uint32_t consumer_refcount = 0u;      /* Active GPU/TPU/CPU consumer leases */
  int      io_in_flight      = 0;       /* 1 while pread / io_uring is writing this slot */
  int      is_staging        = 0;       /* 1 for transient speculative staging slots */
};

} /* namespace */

struct fs_moe_streamer {
  int                        fd             = -1;
  int                        owns_fd        = 0;
  uint64_t                   base_offset    = 0u;
  fs_fspack_header_t         hdr;
  uint32_t                   slot_count     = 0u; /* Committed LFU slots [0..slot_count) */
  uint32_t                   staging_count  = 0u; /* Transient speculative slots */
  uint32_t                   total_slots    = 0u;
  size_t                     slot_alloc_sz  = 0u;
  uint32_t                   io_threads     = 4u;
  uint32_t                   queue_depth    = 4u;
  uint32_t                   miss_tile_max  = FS_MOE_MISS_TILE_MAX;
  fs_io_backend_mode_t       active_io_mode = FS_IO_PREAD_BUFFERED;

  std::mutex                 mu;
  std::mutex                 io_mu; /* Serializes io_uring ring submission if active */
  std::vector<fs_slot_entry> slots;
  std::vector<uint64_t>      expert_freq;
  uint64_t                   use_clock      = 0u;

  int                        in_speculative = 0;
  fs_moe_stream_stats_t      stats;

#if defined(FS_HAVE_LINUX_IO_URING) && !defined(__ANDROID__)
  fs_uring_ring              uring;
  int                        uring_ready    = 0;
#endif
};

namespace {

fs_status_t run_io_batch(fs_moe_streamer_t* s, fs_io_job* jobs, size_t count) {
  if (count == 0u) return FS_OK;

#if defined(FS_HAVE_LINUX_IO_URING) && !defined(__ANDROID__)
  if (s->uring_ready) {
    std::lock_guard<std::mutex> iolk(s->io_mu);
    return s->uring.read_batch(s->fd, jobs, count);
  }
#endif

  if (count == 1u || s->io_threads <= 1u) {
    for (size_t i = 0; i < count; ++i) {
      jobs[i].status = pread_exact(s->fd, jobs[i].dst,
                                   static_cast<size_t>(jobs[i].byte_size),
                                   jobs[i].file_offset);
      if (jobs[i].status != FS_OK) {
        return static_cast<fs_status_t>(jobs[i].status);
      }
    }
    return FS_OK;
  }

  const uint32_t n_workers = static_cast<uint32_t>(std::min<size_t>(count, s->io_threads));
  std::atomic<size_t> next_job{0u};
  std::atomic<int>    first_err{FS_OK};
  std::vector<std::thread> workers;
  workers.reserve(n_workers);

  for (uint32_t w = 0; w < n_workers; ++w) {
    workers.emplace_back([&]() {
      for (;;) {
        const size_t i = next_job.fetch_add(1u, std::memory_order_relaxed);
        if (i >= count) break;
        const fs_status_t rc = pread_exact(s->fd, jobs[i].dst,
                                           static_cast<size_t>(jobs[i].byte_size),
                                           jobs[i].file_offset);
        jobs[i].status = rc;
        if (rc != FS_OK) {
          int expected = FS_OK;
          first_err.compare_exchange_strong(expected, static_cast<int>(rc));
        }
      }
    });
  }
  for (auto& t : workers) {
    t.join();
  }
  return static_cast<fs_status_t>(first_err.load());
}

/* Finds an unleased committed LFU victim slot (never evicts io_in_flight or leased slots). */
int select_committed_victim_locked(const fs_moe_streamer_t* s) {
  int      best_slot = -1;
  uint64_t best_freq = UINT64_MAX;
  uint64_t best_lru  = UINT64_MAX;

  for (uint32_t i = 0; i < s->slot_count; ++i) {
    const fs_slot_entry& sl = s->slots[i];
    if (sl.io_in_flight || sl.consumer_refcount > 0u) {
      continue;
    }
    if (sl.expert_id < 0) {
      return static_cast<int>(i); /* Empty unleased slot wins immediately */
    }
    const uint64_t freq = s->expert_freq[static_cast<size_t>(sl.expert_id)];
    if (best_slot < 0 || freq < best_freq ||
        (freq == best_freq && sl.last_use_clock < best_lru)) {
      best_slot = static_cast<int>(i);
      best_freq = freq;
      best_lru  = sl.last_use_clock;
    }
  }
  return best_slot;
}

/* Finds an unleased transient speculative staging slot (never touches committed LFU pool). */
int select_staging_victim_locked(const fs_moe_streamer_t* s) {
  int      best_slot = -1;
  uint64_t best_lru  = UINT64_MAX;
  for (uint32_t i = s->slot_count; i < s->total_slots; ++i) {
    const fs_slot_entry& sl = s->slots[i];
    if (sl.io_in_flight || sl.consumer_refcount > 0u) {
      continue;
    }
    if (sl.expert_id < 0) {
      return static_cast<int>(i);
    }
    if (best_slot < 0 || sl.last_use_clock < best_lru) {
      best_slot = static_cast<int>(i);
      best_lru  = sl.last_use_clock;
    }
  }
  return best_slot;
}

int find_resident_locked(const fs_moe_streamer_t* s, uint32_t expert_id, int include_staging) {
  const uint32_t limit = include_staging ? s->total_slots : s->slot_count;
  for (uint32_t i = 0; i < limit; ++i) {
    const fs_slot_entry& sl = s->slots[i];
    if (!sl.io_in_flight && sl.expert_id == static_cast<int32_t>(expert_id)) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

uint32_t count_resident_committed_locked(const fs_moe_streamer_t* s) {
  uint32_t n = 0u;
  for (uint32_t i = 0; i < s->slot_count; ++i) {
    if (s->slots[i].expert_id >= 0) ++n;
  }
  return n;
}

} /* namespace */

extern "C" {

fs_moe_stream_config_t fs_moe_stream_config_default(void) {
  fs_moe_stream_config_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size   = sizeof(cfg);
  cfg.slot_count    = FS_MOE_DEFAULT_SLOTS; /* 24 slots/layer (Phase A sweet spot) */
  cfg.io_threads    = 4u;
  cfg.queue_depth   = 4u;
  cfg.io_mode       = FS_IO_PREAD_BUFFERED;
  cfg.miss_tile_max = FS_MOE_MISS_TILE_MAX;
  return cfg;
}

fs_status_t fs_moe_streamer_create(const fs_fspack_file_t*       pack,
                                   const fs_moe_stream_config_t* cfg,
                                   fs_moe_streamer_t**           out_streamer) {
  if (!pack || !out_streamer) {
    return FS_ERR_INVALID_ARG;
  }
  *out_streamer = nullptr;

  const fs_fspack_header_t* hdr = fs_fspack_header(pack);
  const int                 pfd = fs_fspack_fd(pack);
  if (!hdr || pfd < 0) {
    return FS_ERR_INVALID_ARG;
  }

  fs_moe_stream_config_t eff = cfg ? *cfg : fs_moe_stream_config_default();
  if (eff.slot_count == 0u) eff.slot_count = FS_MOE_DEFAULT_SLOTS;
  if (eff.io_threads == 0u) eff.io_threads = 4u;
  if (eff.io_threads > 8u) eff.io_threads = 8u;
  if (eff.queue_depth == 0u) eff.queue_depth = 4u;
  if (eff.queue_depth > 8u) eff.queue_depth = 8u;
  if (eff.miss_tile_max == 0u || eff.miss_tile_max > FS_MOE_MISS_TILE_MAX) {
    eff.miss_tile_max = FS_MOE_MISS_TILE_MAX;
  }
  if (eff.slot_count < eff.miss_tile_max) {
    return FS_ERR_INVALID_ARG;
  }

  const int dup_fd = fcntl(pfd, F_DUPFD_CLOEXEC, 0);
  if (dup_fd < 0) {
    return FS_ERR_IO;
  }

  auto* s = new fs_moe_streamer();
  s->fd            = dup_fd;
  s->owns_fd       = 1;
  s->base_offset   = fs_fspack_base_offset(pack);
  s->hdr           = *hdr;
  s->slot_count    = eff.slot_count;
  s->staging_count = eff.miss_tile_max;
  s->total_slots   = eff.slot_count + eff.miss_tile_max;
  s->io_threads    = eff.io_threads;
  s->queue_depth   = eff.queue_depth;
  s->miss_tile_max = eff.miss_tile_max;
  s->active_io_mode = FS_IO_PREAD_BUFFERED;
  std::memset(&s->stats, 0, sizeof(s->stats));

  /* Allocate 2 MiB-aligned slot buffers (page-rounded size) upfront. */
  const size_t page_sz = static_cast<size_t>(hdr->page_align);
  s->slot_alloc_sz     = fs_align_up(static_cast<size_t>(hdr->expert_stride), page_sz);
  s->slots.resize(s->total_slots);
  s->expert_freq.assign(hdr->num_experts, 0u);

  for (uint32_t i = 0; i < s->total_slots; ++i) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, FS_MOE_SLOT_POOL_ALIGN, s->slot_alloc_sz) != 0 || !ptr) {
      fs_moe_streamer_destroy(s);
      return FS_ERR_NO_MEMORY;
    }
    s->slots[i].ptr        = ptr;
    s->slots[i].expert_id  = -1;
    s->slots[i].generation = 1u;
    s->slots[i].is_staging = (i >= s->slot_count) ? 1 : 0;
  }

#if defined(FS_HAVE_LINUX_IO_URING) && !defined(__ANDROID__)
  if (eff.io_mode == FS_IO_URING_BUFFERED || eff.io_mode == FS_IO_URING_DIRECT) {
    if (s->uring.init(s->queue_depth)) {
      s->uring_ready    = 1;
      s->active_io_mode = FS_IO_URING_BUFFERED;
#ifdef O_DIRECT
      if (eff.io_mode == FS_IO_URING_DIRECT) {
        const int cur_fl = fcntl(s->fd, F_GETFL);
        if (cur_fl >= 0 && fcntl(s->fd, F_SETFL, cur_fl | O_DIRECT) == 0) {
          s->active_io_mode = FS_IO_URING_DIRECT;
        }
      }
#endif
    }
  }
#endif

  s->stats.active_io_mode = s->active_io_mode;
  *out_streamer           = s;
  return FS_OK;
}

void fs_moe_streamer_destroy(fs_moe_streamer_t* s) {
  if (!s) return;
#if defined(FS_HAVE_LINUX_IO_URING) && !defined(__ANDROID__)
  if (s->uring_ready) {
    s->uring.destroy();
    s->uring_ready = 0;
  }
#endif
  for (auto& sl : s->slots) {
    if (sl.ptr) {
      std::free(sl.ptr);
      sl.ptr = nullptr;
    }
  }
  if (s->owns_fd && s->fd >= 0) {
    close(s->fd);
    s->fd = -1;
  }
  delete s;
}

void fs_moe_streamer_reset_stats(fs_moe_streamer_t* s) {
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->mu);
  const fs_io_backend_mode_t mode = s->active_io_mode;
  std::memset(&s->stats, 0, sizeof(s->stats));
  s->stats.active_io_mode = mode;
}

fs_status_t fs_moe_streamer_get_stats(const fs_moe_streamer_t* s, fs_moe_stream_stats_t* out_stats) {
  if (!s || !out_stats) return FS_ERR_INVALID_ARG;
  auto* ms = const_cast<fs_moe_streamer_t*>(s);
  std::lock_guard<std::mutex> lk(ms->mu);
  *out_stats                = s->stats;
  out_stats->active_io_mode = s->active_io_mode;
  out_stats->resident_slots = count_resident_committed_locked(s);
  uint32_t active           = 0u;
  for (const auto& sl : s->slots) {
    if (sl.consumer_refcount > 0u || sl.io_in_flight) ++active;
  }
  out_stats->active_leases = active;
  return FS_OK;
}

fs_status_t fs_moe_streamer_acquire_expert(fs_moe_streamer_t* s,
                                           uint32_t           expert_id,
                                           int                speculative,
                                           fs_slot_lease_t*   out_lease) {
  if (!s || !out_lease || expert_id >= s->hdr.num_experts) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_lease, 0, sizeof(*out_lease));

  int      victim_slot = -1;
  void*    dst_ptr     = nullptr;
  uint64_t file_offset = s->base_offset + s->hdr.data_offset +
                         static_cast<uint64_t>(expert_id) * s->hdr.expert_stride;

  {
    std::lock_guard<std::mutex> lk(s->mu);
    s->stats.total_requests++;
    const int use_spec = (speculative || s->in_speculative) ? 1 : 0;

    /* 1. Check resident hits (committed slots first; staging slots if speculative). */
    const int hit_slot = find_resident_locked(s, expert_id, use_spec);
    if (hit_slot >= 0) {
      fs_slot_entry& sl = s->slots[static_cast<size_t>(hit_slot)];
      s->use_clock++;
      sl.last_use_clock = s->use_clock;
      sl.consumer_refcount++;
      if (!use_spec) {
        s->expert_freq[expert_id]++;
      }
      s->stats.cache_hits++;

      out_lease->slot_idx       = static_cast<uint32_t>(hit_slot);
      out_lease->expert_id      = expert_id;
      out_lease->generation     = sl.generation;
      out_lease->data_ptr       = sl.ptr;
      out_lease->byte_size      = s->hdr.expert_stride;
      out_lease->is_speculative = sl.is_staging;
      return FS_OK;
    }

    /* 2. Miss: select unleased victim slot (staging pool if speculative, committed LFU otherwise). */
    victim_slot = use_spec ? select_staging_victim_locked(s)
                           : select_committed_victim_locked(s);
    if (victim_slot < 0) {
      s->stats.lease_contentions++;
      return FS_ERR_BUSY;
    }
    if (use_spec) {
      s->stats.speculative_evictions_prevented++;
    } else {
      s->expert_freq[expert_id]++;
    }

    fs_slot_entry& v = s->slots[static_cast<size_t>(victim_slot)];
    v.expert_id      = -1;
    v.io_in_flight   = 1;
    v.generation++;
    dst_ptr = v.ptr;
    s->stats.cache_misses++;
  }

  /* 3. Perform bounded storage read outside cache mutex. */
  const uint64_t t0 = fs_now_us();
  fs_io_job job{dst_ptr, file_offset, s->hdr.expert_stride, FS_OK};
  const fs_status_t io_rc = run_io_batch(s, &job, 1u);
  const uint64_t t1 = fs_now_us();

  std::lock_guard<std::mutex> lk(s->mu);
  fs_slot_entry& v = s->slots[static_cast<size_t>(victim_slot)];
  v.io_in_flight   = 0;
  s->stats.io_ops++;
  s->stats.io_wait_us += (t1 >= t0) ? (t1 - t0) : 0u;

  if (io_rc != FS_OK) {
    v.expert_id = -1;
    return io_rc;
  }

  s->use_clock++;
  v.expert_id      = static_cast<int32_t>(expert_id);
  v.last_use_clock = s->use_clock;
  v.consumer_refcount++;
  s->stats.bytes_read += s->hdr.expert_stride;

  out_lease->slot_idx       = static_cast<uint32_t>(victim_slot);
  out_lease->expert_id      = expert_id;
  out_lease->generation     = v.generation;
  out_lease->data_ptr       = v.ptr;
  out_lease->byte_size      = s->hdr.expert_stride;
  out_lease->is_speculative = v.is_staging;
  return FS_OK;
}

fs_status_t fs_moe_streamer_release_lease(fs_moe_streamer_t* s,
                                          fs_slot_lease_t*   lease,
                                          const fs_fence_t*  consumer_fence) {
  if (!s || !lease) {
    return FS_ERR_INVALID_ARG;
  }
  if (consumer_fence) {
    const fs_status_t frc = fs_fence_wait(consumer_fence, 5000u);
    if (frc != FS_OK) {
      return frc;
    }
  }

  std::lock_guard<std::mutex> lk(s->mu);
  if (lease->slot_idx >= s->total_slots || lease->generation == 0u) {
    return FS_ERR_OWNERSHIP;
  }
  fs_slot_entry& sl = s->slots[lease->slot_idx];
  if (sl.generation != lease->generation || sl.consumer_refcount == 0u) {
    return FS_ERR_OWNERSHIP;
  }
  sl.consumer_refcount--;
  lease->generation = 0u;
  lease->data_ptr   = nullptr;
  return FS_OK;
}

fs_status_t fs_moe_streamer_begin_speculative(fs_moe_streamer_t* s) {
  if (!s) return FS_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lk(s->mu);
  if (s->in_speculative) {
    return FS_ERR_BUSY;
  }
  s->in_speculative = 1;
  return FS_OK;
}

fs_status_t fs_moe_streamer_commit_speculative(fs_moe_streamer_t* s,
                                               const uint32_t*    accepted_expert_ids,
                                               uint32_t           accepted_count) {
  if (!s) return FS_ERR_INVALID_ARG;
  if (accepted_count > 0u && !accepted_expert_ids) return FS_ERR_INVALID_ARG;

  std::lock_guard<std::mutex> lk(s->mu);
  if (!s->in_speculative) {
    return FS_ERR_OWNERSHIP;
  }

  for (uint32_t i = 0; i < accepted_count; ++i) {
    const uint32_t eid = accepted_expert_ids[i];
    if (eid >= s->hdr.num_experts) {
      return FS_ERR_INVALID_ARG;
    }
    s->expert_freq[eid]++;

    /* If already in committed LFU cache, refresh recency. */
    const int comm_slot = find_resident_locked(s, eid, 0);
    if (comm_slot >= 0) {
      s->use_clock++;
      s->slots[static_cast<size_t>(comm_slot)].last_use_clock = s->use_clock;
      continue;
    }

    /* If loaded in an unleased staging slot, zero-copy pointer-swap into committed LFU victim! */
    int stg_slot = -1;
    for (uint32_t j = s->slot_count; j < s->total_slots; ++j) {
      if (!s->slots[j].io_in_flight && s->slots[j].consumer_refcount == 0u &&
          s->slots[j].expert_id == static_cast<int32_t>(eid)) {
        stg_slot = static_cast<int>(j);
        break;
      }
    }
    if (stg_slot >= 0) {
      const int victim = select_committed_victim_locked(s);
      if (victim >= 0) {
        fs_slot_entry& csl = s->slots[static_cast<size_t>(victim)];
        fs_slot_entry& ssl = s->slots[static_cast<size_t>(stg_slot)];
        std::swap(csl.ptr, ssl.ptr);
        s->use_clock++;
        csl.expert_id      = static_cast<int32_t>(eid);
        csl.last_use_clock = s->use_clock;
        csl.generation++;
        ssl.expert_id = -1;
        ssl.generation++;
      }
    }
  }

  /* Clear remaining unleased speculative staging slots. */
  for (uint32_t j = s->slot_count; j < s->total_slots; ++j) {
    if (s->slots[j].consumer_refcount == 0u && !s->slots[j].io_in_flight) {
      s->slots[j].expert_id = -1;
    }
  }
  s->in_speculative = 0;
  s->stats.speculative_commits++;
  return FS_OK;
}

fs_status_t fs_moe_streamer_rollback_speculative(fs_moe_streamer_t* s) {
  if (!s) return FS_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lk(s->mu);
  if (!s->in_speculative) {
    return FS_ERR_OWNERSHIP;
  }
  for (uint32_t j = s->slot_count; j < s->total_slots; ++j) {
    if (s->slots[j].consumer_refcount == 0u && !s->slots[j].io_in_flight) {
      s->slots[j].expert_id = -1;
      s->slots[j].generation++;
    }
  }
  s->in_speculative = 0;
  s->stats.speculative_rollbacks++;
  return FS_OK;
}

int fs_moe_streamer_is_resident(const fs_moe_streamer_t* s, uint32_t expert_id) {
  if (!s || expert_id >= s->hdr.num_experts) return 0;
  auto* ms = const_cast<fs_moe_streamer_t*>(s);
  std::lock_guard<std::mutex> lk(ms->mu);
  return find_resident_locked(s, expert_id, 0) >= 0 ? 1 : 0;
}

uint64_t fs_moe_streamer_expert_freq(const fs_moe_streamer_t* s, uint32_t expert_id) {
  if (!s || expert_id >= s->hdr.num_experts) return 0u;
  auto* ms = const_cast<fs_moe_streamer_t*>(s);
  std::lock_guard<std::mutex> lk(ms->mu);
  return s->expert_freq[expert_id];
}

/* =========================================================================
 * DSpark Exact-Union Hit-First Planner + Coarse 2-Barrier Overlap Scheduler
 * ========================================================================= */

fs_status_t fs_moe_plan_dspark_union(const fs_moe_streamer_t* s,
                                     const uint32_t*          routed_ids,
                                     uint32_t                 k_tokens,
                                     uint32_t                 top_k,
                                     fs_dspark_layer_plan_t*  out_plan) {
  if (!s || !routed_ids || !out_plan ||
      k_tokens == 0u || k_tokens > FS_MOE_MAX_DRAFT_K ||
      top_k == 0u || top_k > FS_MOE_MAX_TOP_K) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_plan, 0, sizeof(*out_plan));

  int32_t eid_to_idx[FS_MOE_MAX_EXPERTS];
  for (uint32_t i = 0; i < FS_MOE_MAX_EXPERTS; ++i) {
    eid_to_idx[i] = -1;
  }

  fs_dspark_union_entry_t tmp[FS_MOE_MAX_EXPERTS];
  uint32_t                unique_n = 0u;

  for (uint32_t t = 0; t < k_tokens; ++t) {
    for (uint32_t j = 0; j < top_k; ++j) {
      const uint32_t eid = routed_ids[t * top_k + j];
      if (eid >= s->hdr.num_experts) {
        return FS_ERR_INVALID_ARG;
      }
      int32_t idx = eid_to_idx[eid];
      if (idx < 0) {
        idx              = static_cast<int32_t>(unique_n++);
        eid_to_idx[eid]  = idx;
        tmp[idx].expert_id   = eid;
        tmp[idx].token_mask  = 0u;
        tmp[idx].ref_count   = 0u;
        tmp[idx].is_cache_hit = 0;
      }
      const uint32_t bit = (1u << t);
      if ((tmp[idx].token_mask & bit) == 0u) {
        tmp[idx].token_mask |= bit;
        tmp[idx].ref_count++;
      }
    }
  }

  /* Partition hit-first under a single cache snapshot so hits run before miss tiles. */
  auto* ms = const_cast<fs_moe_streamer_t*>(s);
  {
    std::lock_guard<std::mutex> lk(ms->mu);
    for (uint32_t i = 0; i < unique_n; ++i) {
      tmp[i].is_cache_hit = (find_resident_locked(s, tmp[i].expert_id, 0) >= 0) ? 1 : 0;
    }
  }

  uint32_t hit_n = 0u;
  for (uint32_t i = 0; i < unique_n; ++i) {
    if (tmp[i].is_cache_hit) {
      out_plan->entries[hit_n++] = tmp[i];
    }
  }
  uint32_t miss_n = 0u;
  for (uint32_t i = 0; i < unique_n; ++i) {
    if (!tmp[i].is_cache_hit) {
      out_plan->entries[hit_n + miss_n++] = tmp[i];
    }
  }

  out_plan->k_tokens       = k_tokens;
  out_plan->top_k          = top_k;
  out_plan->union_count    = unique_n;
  out_plan->hit_count      = hit_n;
  out_plan->miss_count     = miss_n;
  out_plan->miss_tile_max  = s->miss_tile_max;
  out_plan->num_miss_tiles = (miss_n + s->miss_tile_max - 1u) / s->miss_tile_max;
  return FS_OK;
}

fs_status_t fs_moe_execute_layer_overlap(fs_moe_streamer_t*            s,
                                         const fs_dspark_layer_plan_t* plan,
                                         int                           speculative,
                                         fs_shared_mlp_fn              shared_mlp_cb,
                                         fs_expert_compute_fn          expert_cb,
                                         void*                         user_data) {
  if (!s || !plan || !expert_cb) {
    return FS_ERR_INVALID_ARG;
  }

  const int      use_spec  = (speculative || s->in_speculative) ? 1 : 0;
  const uint32_t tile_cap  = s->miss_tile_max;
  const uint32_t n_hits    = plan->hit_count;
  const uint32_t n_misses  = plan->miss_count;

  /* 1. Acquire exclusive consumer leases for all planned hits (zero I/O). */
  std::vector<fs_slot_lease_t> hit_leases;
  std::vector<uint32_t>        deferred_misses;
  hit_leases.reserve(n_hits);

  {
    std::lock_guard<std::mutex> lk(s->mu);
    for (uint32_t i = 0; i < n_hits; ++i) {
      const fs_dspark_union_entry_t& ent = plan->entries[i];
      s->stats.total_requests += ent.ref_count;
      const int sl_idx = find_resident_locked(s, ent.expert_id, use_spec);
      if (sl_idx >= 0) {
        fs_slot_entry& sl = s->slots[static_cast<size_t>(sl_idx)];
        s->use_clock++;
        sl.last_use_clock = s->use_clock;
        sl.consumer_refcount++;
        if (!use_spec) {
          s->expert_freq[ent.expert_id] += ent.ref_count;
        }
        s->stats.cache_hits += ent.ref_count;
        fs_slot_lease_t lease;
        lease.slot_idx       = static_cast<uint32_t>(sl_idx);
        lease.expert_id      = ent.expert_id;
        lease.generation     = sl.generation;
        lease.data_ptr       = sl.ptr;
        lease.byte_size      = s->hdr.expert_stride;
        lease.is_speculative = sl.is_staging;
        hit_leases.push_back(lease);
      } else {
        /* Evicted between plan and execute: promote cleanly into miss list. */
        deferred_misses.push_back(i);
      }
    }
  }

  /* Collect all miss entry indices (any evicted hit + planned misses). */
  std::vector<uint32_t> miss_indices = deferred_misses;
  miss_indices.reserve(deferred_misses.size() + n_misses);
  for (uint32_t i = 0; i < n_misses; ++i) {
    miss_indices.push_back(n_hits + i);
  }

  /* Helper to reserve slots for a miss tile <= tile_cap and launch bounded parallel I/O. */
  struct TileFlight {
    std::vector<uint32_t>        entry_indices;
    std::vector<int>             slot_indices;
    std::vector<fs_io_job>       jobs;
    std::vector<fs_slot_lease_t> leases;
    fs_status_t                  io_rc     = FS_OK;
    uint64_t                     io_us     = 0u;
    std::thread                  io_thread;
    bool                         launched  = false;
  };

  auto launch_tile = [&](size_t start_pos, size_t end_pos, TileFlight* tf) -> fs_status_t {
    tf->entry_indices.clear();
    tf->slot_indices.clear();
    tf->jobs.clear();
    tf->leases.clear();
    tf->io_rc    = FS_OK;
    tf->io_us    = 0u;
    tf->launched = false;

    const size_t cnt = end_pos - start_pos;
    if (cnt == 0u) return FS_OK;

    std::lock_guard<std::mutex> lk(s->mu);
    for (size_t k = 0; k < cnt; ++k) {
      const uint32_t                 eidx = miss_indices[start_pos + k];
      const fs_dspark_union_entry_t& ent  = plan->entries[eidx];
      s->stats.total_requests += ent.ref_count;

      /* Re-check residency in case a prior tile or concurrent op brought it in. */
      const int already = find_resident_locked(s, ent.expert_id, use_spec);
      if (already >= 0) {
        fs_slot_entry& sl = s->slots[static_cast<size_t>(already)];
        s->use_clock++;
        sl.last_use_clock = s->use_clock;
        sl.consumer_refcount++;
        if (!use_spec) s->expert_freq[ent.expert_id] += ent.ref_count;
        s->stats.cache_hits += ent.ref_count;

        fs_slot_lease_t l{static_cast<uint32_t>(already), ent.expert_id, sl.generation,
                          sl.ptr, s->hdr.expert_stride, sl.is_staging};
        tf->entry_indices.push_back(eidx);
        tf->slot_indices.push_back(-1); /* Already loaded; no I/O job needed */
        tf->leases.push_back(l);
        continue;
      }

      const int victim = use_spec ? select_staging_victim_locked(s)
                                  : select_committed_victim_locked(s);
      if (victim < 0) {
        /* Unwind already-reserved slots in this tile before returning FS_ERR_BUSY. */
        for (int sv : tf->slot_indices) {
          if (sv >= 0) {
            s->slots[static_cast<size_t>(sv)].io_in_flight = 0;
            s->slots[static_cast<size_t>(sv)].expert_id    = -1;
          }
        }
        for (const auto& l : tf->leases) {
          if (l.generation != 0u && l.slot_idx < s->total_slots &&
              s->slots[l.slot_idx].consumer_refcount > 0u) {
            s->slots[l.slot_idx].consumer_refcount--;
          }
        }
        s->stats.lease_contentions++;
        return FS_ERR_BUSY;
      }

      fs_slot_entry& v = s->slots[static_cast<size_t>(victim)];
      v.expert_id      = -1;
      v.io_in_flight   = 1;
      v.generation++;
      if (use_spec) {
        s->stats.speculative_evictions_prevented++;
      } else {
        s->expert_freq[ent.expert_id] += ent.ref_count;
      }
      s->stats.cache_misses += ent.ref_count;

      const uint64_t foff = s->base_offset + s->hdr.data_offset +
                            static_cast<uint64_t>(ent.expert_id) * s->hdr.expert_stride;
      tf->entry_indices.push_back(eidx);
      tf->slot_indices.push_back(victim);
      tf->jobs.push_back(fs_io_job{v.ptr, foff, s->hdr.expert_stride, FS_OK});
      tf->leases.push_back(fs_slot_lease_t{static_cast<uint32_t>(victim), ent.expert_id,
                                           v.generation, v.ptr, s->hdr.expert_stride, v.is_staging});
    }

    if (!tf->jobs.empty()) {
      tf->launched  = true;
      tf->io_thread = std::thread([s, tf]() {
        const uint64_t t0 = fs_now_us();
        tf->io_rc         = run_io_batch(s, tf->jobs.data(), tf->jobs.size());
        const uint64_t t1 = fs_now_us();
        tf->io_us         = (t1 >= t0) ? (t1 - t0) : 0u;
      });
    }
    return FS_OK;
  };

  auto join_tile = [&](TileFlight* tf) -> fs_status_t {
    if (tf->launched && tf->io_thread.joinable()) {
      tf->io_thread.join();
      tf->launched = false;
    }
    std::lock_guard<std::mutex> lk(s->mu);
    if (!tf->jobs.empty()) {
      s->stats.io_ops += tf->jobs.size();
      s->stats.io_wait_us += tf->io_us;
      s->stats.miss_tiles_executed++;
    }
    for (size_t i = 0; i < tf->slot_indices.size(); ++i) {
      const int sv = tf->slot_indices[i];
      if (sv < 0) continue;
      fs_slot_entry& v = s->slots[static_cast<size_t>(sv)];
      v.io_in_flight   = 0;
      if (tf->io_rc == FS_OK) {
        s->use_clock++;
        v.expert_id      = static_cast<int32_t>(tf->leases[i].expert_id);
        v.last_use_clock = s->use_clock;
        v.consumer_refcount++;
        s->stats.bytes_read += s->hdr.expert_stride;
      } else {
        v.expert_id = -1;
        tf->leases[i].generation = 0u;
      }
    }
    return tf->io_rc;
  };

  auto release_leases = [&](std::vector<fs_slot_lease_t>& leases) {
    for (auto& l : leases) {
      if (l.generation != 0u) {
        (void)fs_moe_streamer_release_lease(s, &l, nullptr);
      }
    }
  };

  /* 2. BARRIER 1 OVERLAP WINDOW:
   * Size miss_tile[0] to never exceed unleased capacity while hit_leases are active
   * (committed mode: slot_count - hit_leases.size(); speculative mode: staging_count). */
  const size_t avail_during_hits =
      use_spec ? static_cast<size_t>(s->staging_count)
               : ((s->slot_count > hit_leases.size())
                      ? (static_cast<size_t>(s->slot_count) - hit_leases.size())
                      : 0u);
  const size_t first_cap = std::min<size_t>(tile_cap, avail_during_hits);
  const size_t first_end = std::min<size_t>(miss_indices.size(), first_cap);
  TileFlight   tile0;
  fs_status_t  rc        = launch_tile(0u, first_end, &tile0);
  if (rc != FS_OK) {
    release_leases(hit_leases);
    return rc;
  }

  const uint64_t comp_t0 = fs_now_us();
  if (shared_mlp_cb) {
    rc = shared_mlp_cb(user_data);
  }
  size_t lease_cursor = 0u;
  for (uint32_t i = 0; i < n_hits && rc == FS_OK; ++i) {
    bool was_deferred = false;
    for (uint32_t d : deferred_misses) {
      if (d == i) {
        was_deferred = true;
        break;
      }
    }
    if (was_deferred) continue;
    rc = expert_cb(&plan->entries[i], &hit_leases[lease_cursor++], user_data);
  }
  const uint64_t comp_t1 = fs_now_us();
  const uint64_t comp_us = (comp_t1 >= comp_t0) ? (comp_t1 - comp_t0) : 0u;

  /* Release hit leases immediately after Barrier 1 compute finishes so subsequent
   * miss tiles can safely reuse unleased slots if needed without contention. */
  release_leases(hit_leases);

  /* 3. BARRIER 2: Join miss_tile[0], record overlap savings, execute missed experts
   * in <= 8-expert tiles (releasing each tile's leases before launching the next tile
   * so a 16-slot cache can handle any union size cleanly). */
  const fs_status_t join0_rc = join_tile(&tile0);
  {
    std::lock_guard<std::mutex> lk(s->mu);
    s->stats.overlap_compute_us += comp_us;
    s->stats.overlap_saved_us += std::min<uint64_t>(comp_us, tile0.io_us);
  }
  if (rc == FS_OK) rc = join0_rc;

  for (size_t i = 0; i < tile0.entry_indices.size() && rc == FS_OK; ++i) {
    rc = expert_cb(&plan->entries[tile0.entry_indices[i]], &tile0.leases[i], user_data);
  }
  release_leases(tile0.leases);

  /* Remaining miss tiles (if miss_count > miss_tile_max) */
  for (size_t pos = first_end; pos < miss_indices.size() && rc == FS_OK; pos += tile_cap) {
    const size_t end = std::min<size_t>(miss_indices.size(), pos + tile_cap);
    TileFlight   tf;
    rc = launch_tile(pos, end, &tf);
    if (rc != FS_OK) break;
    const fs_status_t jrc = join_tile(&tf);
    if (rc == FS_OK) rc = jrc;
    for (size_t i = 0; i < tf.entry_indices.size() && rc == FS_OK; ++i) {
      rc = expert_cb(&plan->entries[tf.entry_indices[i]], &tf.leases[i], user_data);
    }
    release_leases(tf.leases);
  }

  return rc;
}

/* =========================================================================
 * METH-01 Distributional Parity Gate (Delta-NLL & Top-1 Exact Match)
 * ========================================================================= */

fs_status_t fs_compute_meth01_parity(const float*        cand_logits,
                                     const float*        ref_logits,
                                     uint32_t            vocab_size,
                                     uint32_t            target_token,
                                     fs_meth01_parity_t* out_parity) {
  if (!cand_logits || !ref_logits || !out_parity ||
      vocab_size == 0u || target_token >= vocab_size) {
    return FS_ERR_INVALID_ARG;
  }

  double   max_abs  = 0.0;
  double   ref_max  = static_cast<double>(ref_logits[0]);
  double   cand_max = static_cast<double>(cand_logits[0]);
  uint32_t ref_t1   = 0u;
  uint32_t cand_t1  = 0u;

  for (uint32_t i = 0; i < vocab_size; ++i) {
    const double r = static_cast<double>(ref_logits[i]);
    const double c = static_cast<double>(cand_logits[i]);
    if (!std::isfinite(r) || !std::isfinite(c)) {
      return FS_ERR_INVALID_ARG;
    }
    const double err = std::fabs(c - r);
    if (err > max_abs) max_abs = err;
    if (r > ref_max) {
      ref_max = r;
      ref_t1  = i;
    }
    if (c > cand_max) {
      cand_max = c;
      cand_t1  = i;
    }
  }

  double ref_sum  = 0.0;
  double cand_sum = 0.0;
  for (uint32_t i = 0; i < vocab_size; ++i) {
    ref_sum += std::exp(static_cast<double>(ref_logits[i]) - ref_max);
    cand_sum += std::exp(static_cast<double>(cand_logits[i]) - cand_max);
  }

  const double ref_log_z  = ref_max + std::log(ref_sum);
  const double cand_log_z = cand_max + std::log(cand_sum);
  const double ref_nll    = ref_log_z - static_cast<double>(ref_logits[target_token]);
  const double cand_nll   = cand_log_z - static_cast<double>(cand_logits[target_token]);

  out_parity->max_abs_logit_err = max_abs;
  out_parity->ref_nll           = ref_nll;
  out_parity->cand_nll          = cand_nll;
  out_parity->delta_nll         = std::fabs(cand_nll - ref_nll);
  out_parity->ref_top1          = ref_t1;
  out_parity->cand_top1         = cand_t1;
  out_parity->top1_exact_match  = (ref_t1 == cand_t1) ? 1 : 0;
  return FS_OK;
}

} /* extern "C" */
