/*
 * Unrooted Android app SDK session: owned (fd, offset, length) slice,
 * bounded pread/preadv worker pool, explicit close/cancel and
 * checkpoint-resume over generation-safe slot retirement (#18).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_android_sdk.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <mutex>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sys/uio.h>
#include <unistd.h>

namespace {

off_t off_t_max() { return std::numeric_limits<off_t>::max(); }

fs_status_t pread_exact(int fd, void* dst, size_t count, uint64_t offset) {
  if (offset > static_cast<uint64_t>(off_t_max())) return FS_ERR_OVERFLOW;
  if (count > 0u && offset > static_cast<uint64_t>(off_t_max()) - count)
    return FS_ERR_OVERFLOW;
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < count) {
    const ssize_t rc = pread(fd, p + done, count - done,
                             static_cast<off_t>(offset + done));
    if (rc < 0) {
      if (errno == EINTR) continue;
      return FS_ERR_IO;
    }
    if (rc == 0) return FS_ERR_IO;
    done += static_cast<size_t>(rc);
  }
  return FS_OK;
}

fs_status_t preadv_exact(int fd, void* dst, size_t count, uint64_t offset) {
  if (offset > static_cast<uint64_t>(off_t_max())) return FS_ERR_OVERFLOW;
  if (count > 0u && offset > static_cast<uint64_t>(off_t_max()) - count)
    return FS_ERR_OVERFLOW;
#if defined(__APPLE__)
  /* macOS has no preadv; fall through to the identical bounded pread. */
  return pread_exact(fd, dst, count, offset);
#else
  auto* base = static_cast<uint8_t*>(dst);
  struct iovec iov[2];
  int iovcnt = 1;
  if (count >= 4096u) {
    const size_t half = count / 2u;
    iov[0].iov_base = base;
    iov[0].iov_len = half;
    iov[1].iov_base = base + half;
    iov[1].iov_len = count - half;
    iovcnt = 2;
  } else {
    iov[0].iov_base = base;
    iov[0].iov_len = count;
  }
  int idx = 0;
  uint64_t cur = offset;
  while (idx < iovcnt) {
    const ssize_t rc = preadv(fd, &iov[idx], iovcnt - idx, static_cast<off_t>(cur));
    if (rc < 0) {
      if (errno == EINTR) continue;
      return FS_ERR_IO;
    }
    if (rc == 0) return FS_ERR_IO;
    size_t adv = static_cast<size_t>(rc);
    cur += adv;
    while (idx < iovcnt && adv > 0u) {
      if (adv >= iov[idx].iov_len) {
        adv -= iov[idx].iov_len;
        ++idx;
      } else {
        iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + adv;
        iov[idx].iov_len -= adv;
        adv = 0;
      }
    }
  }
  return FS_OK;
#endif
}

bool platform_fadvise_supported() {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
  return true;
#else
  return false;
#endif
}

bool apply_dontneed(int fd, uint64_t offset, uint64_t len) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
  const long ps = sysconf(_SC_PAGESIZE);
  const uint64_t page = ps > 0 ? static_cast<uint64_t>(ps) : 4096ull;
  const uint64_t mask = page - 1u;
  if (offset > ~0ull - mask) return false;
  if (len > ~0ull - offset) return false;
  const uint64_t start = (offset + mask) & ~mask;
  const uint64_t end = (offset + len) & ~mask;
  if (end <= start) return false;
  return posix_fadvise(fd, static_cast<off_t>(start),
                       static_cast<off_t>(end - start), POSIX_FADV_DONTNEED) == 0;
#else
  (void)fd;
  (void)offset;
  (void)len;
  return false;
#endif
}

struct ReadJob {
  int fd;
  uint8_t* dst;
  size_t len;
  uint64_t offset;
  fs_android_io_op_t op;
  fs_status_t status;
};

void* read_worker(void* arg) {
  auto* job = static_cast<ReadJob*>(arg);
  job->status = (job->op == FS_ANDROID_IO_PREADV)
                    ? preadv_exact(job->fd, job->dst, job->len, job->offset)
                    : pread_exact(job->fd, job->dst, job->len, job->offset);
  return nullptr;
}

} /* namespace */

struct fs_android_session {
  fs_android_config_t cfg;
  fs_fspack_file_t* pack;
  fs_moe_streamer_t* streamer;
  int fd; /* owned or duped descriptor backing the slice */
  uint64_t slice_offset;
  uint64_t slice_length;
  std::mutex mu;
  fs_android_stats_t stats;
  int has_pending;
  fs_slot_reservation_t pending_reservation;
  fs_io_token_t pending_io;
  uint64_t checkpoint_seq;
  uint64_t tokens_replayed;
};

extern "C" {

uint32_t fs_android_sdk_abi_version(void) {
  return (FS_ANDROID_SDK_ABI_MAJOR << 16) | FS_ANDROID_SDK_ABI_MINOR;
}

fs_android_config_t fs_android_config_default(void) {
  fs_android_config_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
  cfg.slot_count = 24u;
  cfg.io_threads = 4u;
  cfg.byte_budget = 64ull * 1024ull * 1024ull;
  cfg.io_op = FS_ANDROID_IO_PREAD;
  cfg.fadvise_dontneed = 0;
  return cfg;
}

fs_android_config_t fs_android_config_from_profile(const fs_runtime_profile_t* profile) {
  fs_android_config_t cfg = fs_android_config_default();
  if (!profile) return cfg;
  if (profile->slot_count && profile->slot_count <= 64u) cfg.slot_count = profile->slot_count;
  if (profile->io_threads && profile->io_threads <= 16u) cfg.io_threads = profile->io_threads;
  if (profile->byte_budget && profile->byte_budget <= (2ull << 30))
    cfg.byte_budget = profile->byte_budget;
  return cfg;
}

fs_status_t fs_android_session_open(const fs_android_slice_t* slice,
                                    const fs_android_config_t* cfg_in,
                                    fs_android_session_t** out_session) {
  if (!slice || !out_session) return FS_ERR_INVALID_ARG;
  *out_session = nullptr;
  if (slice->fd < 0 || slice->length == 0) return FS_ERR_INVALID_ARG;
  fs_android_config_t cfg = cfg_in ? *cfg_in : fs_android_config_default();
  if (cfg.slot_count == 0) cfg.slot_count = 24u;
  if (cfg.slot_count > 64u) return FS_ERR_INVALID_ARG;
  if (cfg.io_threads == 0) cfg.io_threads = 4u;
  if (cfg.io_threads > 16u) return FS_ERR_INVALID_ARG;
  if (cfg.byte_budget == 0) cfg.byte_budget = 64ull * 1024ull * 1024ull;
  if (cfg.byte_budget < 4096ull || cfg.byte_budget > (2ull << 30)) return FS_ERR_INVALID_ARG;

  int session_fd = slice->fd;
  int take = slice->take_ownership != 0 ? 1 : 0;
  if (!take) {
    session_fd = dup(slice->fd);
    if (session_fd < 0) return FS_ERR_IO;
    take = 1; /* the dup is ours to close */
  }
  fs_fspack_file_t* pack = nullptr;
  const fs_status_t rc = fs_fspack_open_fd(session_fd, slice->offset, slice->length,
                                           take, &pack);
  if (rc != FS_OK) {
    if (!slice->take_ownership && session_fd >= 0) close(session_fd);
    /* On failure the caller retains its fd (open_fd contract). */
    return rc;
  }
  fs_moe_stream_config_t scfg = fs_moe_stream_config_default();
  scfg.slot_count = cfg.slot_count;
  scfg.io_threads = cfg.io_threads;
  scfg.io_mode = FS_IO_PREAD_BUFFERED;
  fs_moe_streamer_t* streamer = nullptr;
  const fs_status_t src = fs_moe_streamer_create(pack, &scfg, &streamer);
  if (src != FS_OK) {
    fs_fspack_close(pack);
    return src;
  }
  auto* s = static_cast<fs_android_session*>(std::calloc(1, sizeof(fs_android_session)));
  if (!s) {
    fs_moe_streamer_destroy(streamer);
    fs_fspack_close(pack);
    return FS_ERR_NO_MEMORY;
  }
  /* calloc + placement for the mutex member. */
  new (&s->mu) std::mutex();
  s->cfg = cfg;
  s->pack = pack;
  s->streamer = streamer;
  s->fd = fs_fspack_fd(pack);
  s->slice_offset = slice->offset;
  s->slice_length = slice->length;
  s->stats.fadvise_supported = platform_fadvise_supported() ? 1 : 0;
  *out_session = s;
  return FS_OK;
}

void fs_android_session_close(fs_android_session_t* session) {
  if (!session) return;
  {
    std::lock_guard<std::mutex> lock(session->mu);
    if (session->has_pending) {
      /* Retire the pending generation before teardown (exactly-once). */
      fs_io_token_t tok = session->pending_io;
      fs_slot_reservation_t res = session->pending_reservation;
      session->pending_io = fs_io_token_t{};
      session->pending_reservation = fs_slot_reservation_t{};
      session->has_pending = 0;
      if (tok.token_id != 0) (void)fs_moe_streamer_retire_io(session->streamer, &tok);
      if (res.generation != 0) (void)fs_moe_streamer_cancel_reservation(session->streamer, &res);
    }
  }
  fs_moe_streamer_destroy(session->streamer);
  fs_fspack_close(session->pack); /* closes the owned/duped fd */
  session->mu.~mutex();
  std::free(session);
}

fs_status_t fs_android_session_read(fs_android_session_t* session, uint64_t rel_offset,
                                    void* dst, size_t len, size_t* out_read) {
  if (!session || !dst) return FS_ERR_INVALID_ARG;
  if (out_read) *out_read = 0;
  if (len == 0) return FS_OK;
  std::lock_guard<std::mutex> lock(session->mu);
  if (static_cast<uint64_t>(len) > session->cfg.byte_budget) {
    session->stats.budget_rejections++;
    return FS_ERR_OVERFLOW;
  }
  if (rel_offset >= session->slice_length) return FS_ERR_INVALID_ARG;
  uint64_t avail = session->slice_length - rel_offset;
  size_t want = len;
  if (static_cast<uint64_t>(want) > avail) {
    want = static_cast<size_t>(avail);
    session->stats.clamp_events++;
  }
  if (rel_offset > ~0ull - session->slice_offset) return FS_ERR_OVERFLOW;
  if (session->slice_offset > static_cast<uint64_t>(off_t_max()) ||
      session->slice_offset + rel_offset > static_cast<uint64_t>(off_t_max()))
    return FS_ERR_OVERFLOW;
  const uint64_t abs_off = session->slice_offset + rel_offset;
  /* Bounded worker pool: split into at most io_threads chunks. */
  uint32_t nworkers = static_cast<uint32_t>((want + 4095u) / 4096u);
  if (nworkers > session->cfg.io_threads) nworkers = session->cfg.io_threads;
  if (nworkers == 0) nworkers = 1;
  fs_status_t status = FS_OK;
  if (nworkers <= 1u) {
    status = (session->cfg.io_op == FS_ANDROID_IO_PREADV)
                 ? preadv_exact(session->fd, dst, want, abs_off)
                 : pread_exact(session->fd, dst, want, abs_off);
  } else {
    const size_t chunk = (want + nworkers - 1u) / nworkers;
    ReadJob jobs[16];
    pthread_t tids[16];
    bool created[16] = {};
    uint32_t njobs = 0;
    size_t off = 0;
    for (uint32_t i = 0; i < nworkers && off < want; ++i) {
      const size_t this_len = (want - off < chunk) ? (want - off) : chunk;
      jobs[i].fd = session->fd;
      jobs[i].dst = static_cast<uint8_t*>(dst) + off;
      jobs[i].len = this_len;
      jobs[i].offset = abs_off + off;
      jobs[i].op = session->cfg.io_op;
      jobs[i].status = FS_OK;
      if (pthread_create(&tids[i], nullptr, read_worker, &jobs[i]) == 0) {
        created[i] = true;
      } else {
        read_worker(&jobs[i]); /* inline fallback, already finished */
      }
      ++njobs;
      off += this_len;
    }
    for (uint32_t i = 0; i < njobs; ++i) {
      if (created[i]) pthread_join(tids[i], nullptr);
      if (status == FS_OK && jobs[i].status != FS_OK) status = jobs[i].status;
    }
  }
  if (status != FS_OK) return status;
  session->stats.bytes_read += want;
  session->stats.read_ops++;
  if (session->cfg.fadvise_dontneed) {
    session->stats.fadvise_calls++;
    (void)apply_dontneed(session->fd, abs_off, want);
  }
  if (out_read) *out_read = want;
  return FS_OK;
}

fs_status_t fs_android_session_acquire_expert(fs_android_session_t* session,
                                              uint32_t expert_id,
                                              fs_slot_lease_t* out_lease) {
  if (!session || !out_lease) return FS_ERR_INVALID_ARG;
  return fs_moe_streamer_acquire_expert(session->streamer, expert_id, 0, out_lease);
}

fs_status_t fs_android_session_release_expert(fs_android_session_t* session,
                                              fs_slot_lease_t* lease) {
  if (!session || !lease) return FS_ERR_INVALID_ARG;
  return fs_moe_streamer_release_lease(session->streamer, lease, nullptr);
}

fs_status_t fs_android_session_reserve_expert(fs_android_session_t* session,
                                              uint32_t expert_id,
                                              fs_slot_reservation_t* out_reservation,
                                              fs_io_token_t* out_io_token) {
  if (!session || !out_reservation || !out_io_token) return FS_ERR_INVALID_ARG;
  const fs_status_t rc = fs_moe_streamer_reserve_expert(session->streamer, expert_id, 0,
                                                        out_reservation, out_io_token);
  if (rc == FS_OK) {
    std::lock_guard<std::mutex> lock(session->mu);
    session->pending_reservation = *out_reservation;
    session->pending_io = *out_io_token;
    session->has_pending = 1;
  }
  return rc;
}

fs_status_t fs_android_session_read_reserved(fs_android_session_t* session,
                                             const fs_io_token_t* io_token) {
  if (!session || !io_token) return FS_ERR_INVALID_ARG;
  if (io_token->token_id == 0) return FS_OK; /* hit: no I/O needed */
  if (io_token->byte_size > session->cfg.byte_budget) {
    std::lock_guard<std::mutex> lock(session->mu);
    session->stats.budget_rejections++;
    return FS_ERR_OVERFLOW;
  }
  return fs_moe_streamer_read_reserved(session->streamer, io_token);
}

fs_status_t fs_android_session_complete_io(fs_android_session_t* session,
                                           fs_io_token_t* io_token,
                                           fs_status_t io_status) {
  if (!session || !io_token) return FS_ERR_INVALID_ARG;
  const fs_status_t rc = fs_moe_streamer_complete_io(session->streamer, io_token, io_status);
  std::lock_guard<std::mutex> lock(session->mu);
  if (session->has_pending && io_token->token_id == 0) session->has_pending = 0;
  return rc;
}

fs_status_t fs_android_session_cancel_reservation(fs_android_session_t* session,
                                                  fs_slot_reservation_t* reservation,
                                                  fs_io_token_t* io_token) {
  if (!session || !reservation) return FS_ERR_INVALID_ARG;
  /* Mark the generation first, then retire the I/O token exactly once;
   * a late completion through the retired token publishes nothing. */
  fs_status_t rc = fs_moe_streamer_cancel_reservation(session->streamer, reservation);
  if (io_token && io_token->token_id != 0) {
    const fs_status_t irc = fs_moe_streamer_retire_io(session->streamer, io_token);
    if (rc == FS_OK && irc != FS_OK && irc != FS_ERR_OWNERSHIP) rc = irc;
  }
  std::lock_guard<std::mutex> lock(session->mu);
  if (rc == FS_OK) session->stats.cancels++;
  session->has_pending = 0;
  return rc;
}

fs_status_t fs_android_session_cancel_pending(fs_android_session_t* session) {
  if (!session) return FS_ERR_INVALID_ARG;
  fs_slot_reservation_t res;
  fs_io_token_t tok;
  {
    std::lock_guard<std::mutex> lock(session->mu);
    if (!session->has_pending) return FS_ERR_NOT_FOUND;
    res = session->pending_reservation;
    tok = session->pending_io;
  }
  return fs_android_session_cancel_reservation(session, &res, &tok);
}

fs_status_t fs_android_session_evict_expert(fs_android_session_t* session,
                                            uint32_t expert_id) {
  if (!session) return FS_ERR_INVALID_ARG;
  return fs_moe_streamer_evict_expert(session->streamer, expert_id);
}

fs_status_t fs_android_session_advise_dontneed(fs_android_session_t* session,
                                               uint64_t rel_offset, uint64_t len) {
  if (!session) return FS_ERR_INVALID_ARG;
  if (rel_offset >= session->slice_length && len != 0) return FS_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lock(session->mu);
  session->stats.fadvise_calls++;
  (void)apply_dontneed(session->fd, session->slice_offset + rel_offset, len);
  return FS_OK; /* advisory only: clean no-op where unsupported */
}

fs_status_t fs_android_session_checkpoint(fs_android_session_t* session,
                                          uint64_t tokens_replayed,
                                          fs_android_checkpoint_t* out_checkpoint) {
  if (!session || !out_checkpoint) return FS_ERR_INVALID_ARG;
  std::memset(out_checkpoint, 0, sizeof(*out_checkpoint));
  out_checkpoint->struct_size = static_cast<uint32_t>(sizeof(*out_checkpoint));
  out_checkpoint->abi_major = FS_ANDROID_SDK_ABI_MAJOR;
  const fs_fspack_header_t* hdr = fs_fspack_header(session->pack);
  const uint32_t n = hdr ? hdr->num_experts : 0;
  uint32_t count = 0;
  for (uint32_t e = 0; e < n && count < FS_ANDROID_CHECKPOINT_MAX_RESIDENT; ++e) {
    if (fs_moe_streamer_is_resident(session->streamer, e)) {
      out_checkpoint->resident_experts[count++] = e;
    }
  }
  out_checkpoint->resident_count = count;
  std::lock_guard<std::mutex> lock(session->mu);
  session->tokens_replayed = tokens_replayed;
  out_checkpoint->bytes_read = session->stats.bytes_read;
  out_checkpoint->read_ops = session->stats.read_ops;
  out_checkpoint->tokens_replayed = tokens_replayed;
  out_checkpoint->generation_hint = ++session->checkpoint_seq;
  session->stats.checkpoints++;
  return FS_OK;
}

fs_status_t fs_android_session_resume(fs_android_session_t* session,
                                      const fs_android_checkpoint_t* checkpoint) {
  if (!session || !checkpoint) return FS_ERR_INVALID_ARG;
  if (checkpoint->abi_major != FS_ANDROID_SDK_ABI_MAJOR) return FS_ERR_UNSUPPORTED;
  if (checkpoint->resident_count > FS_ANDROID_CHECKPOINT_MAX_RESIDENT) {
    return FS_ERR_INVALID_ARG;
  }
  /* Re-warm residents through the live generation-safe acquire path. */
  for (uint32_t i = 0; i < checkpoint->resident_count; ++i) {
    fs_slot_lease_t lease;
    std::memset(&lease, 0, sizeof(lease));
    const fs_status_t rc = fs_android_session_acquire_expert(
        session, checkpoint->resident_experts[i], &lease);
    if (rc != FS_OK) return rc;
    const fs_status_t rrc = fs_android_session_release_expert(session, &lease);
    if (rrc != FS_OK) return rrc;
  }
  std::lock_guard<std::mutex> lock(session->mu);
  session->tokens_replayed = checkpoint->tokens_replayed;
  session->stats.resumes++;
  return FS_OK;
}

int fs_android_session_is_resident(fs_android_session_t* session, uint32_t expert_id) {
  if (!session) return 0;
  return fs_moe_streamer_is_resident(session->streamer, expert_id);
}

fs_status_t fs_android_session_get_stats(fs_android_session_t* session,
                                         fs_android_stats_t* out_stats) {
  if (!session || !out_stats) return FS_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lock(session->mu);
  *out_stats = session->stats;
  return FS_OK;
}

fs_status_t fs_android_session_get_stream_stats(fs_android_session_t* session,
                                                fs_moe_stream_stats_t* out_stats) {
  if (!session || !out_stats) return FS_ERR_INVALID_ARG;
  return fs_moe_streamer_get_stats(session->streamer, out_stats);
}

uint32_t fs_android_session_num_experts(fs_android_session_t* session) {
  if (!session) return 0;
  const fs_fspack_header_t* hdr = fs_fspack_header(session->pack);
  return hdr ? hdr->num_experts : 0;
}

uint64_t fs_android_session_slice_length(fs_android_session_t* session) {
  return session ? session->slice_length : 0;
}

} /* extern "C" */
