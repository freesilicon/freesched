/*
 * Debug-only TLA+ runtime trace hook for DMA-BUF, sync_file, and fence conformance.
 *
 * Strictly compiled out (zero instructions, zero branches, zero overhead) unless
 * FS_ENABLE_TLA_TRACE=1 is explicitly defined at compile time.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef FS_TLA_TRACE_H
#define FS_TLA_TRACE_H

#include "freesched.h"

#if defined(FS_ENABLE_TLA_TRACE) && FS_ENABLE_TLA_TRACE

#include <cstdint>
#include <cstdio>
#include <mutex>

namespace fs_tla_trace_detail {

struct trace_state {
  std::mutex mu;
  std::FILE* fp = nullptr;
  uintptr_t  buf_ptrs[4]{};
  uint64_t   fence_tokens[4]{};
};

inline trace_state& state(void) {
  static trace_state s;
  return s;
}

inline thread_local bool t_in_handoff = false;

inline const char* dev_to_tla(fs_dev_t dev) {
  switch (dev) {
    case FS_DEV_CPU_NEON:
    case FS_DEV_CPU_SME2:
      return "cpu";
    case FS_DEV_GPU_VK:
      return "vk";
    case FS_DEV_TPU:
      return "tpu";
    default:
      return nullptr;
  }
}

inline bool dev_is_consumer(fs_dev_t dev) {
  return dev == FS_DEV_GPU_VK || dev == FS_DEV_TPU;
}

inline const char* buf_name_locked(trace_state& s, uintptr_t ptr, bool allocate) {
  static const char* const kNames[4] = {"b1", "b2", "b3", "b4"};
  for (int i = 0; i < 4; ++i) {
    if (s.buf_ptrs[i] == ptr) {
      return kNames[i];
    }
  }
  if (!allocate) {
    return nullptr;
  }
  for (int i = 0; i < 4; ++i) {
    if (s.buf_ptrs[i] == 0u) {
      s.buf_ptrs[i] = ptr;
      return kNames[i];
    }
  }
  return nullptr;
}

inline void buf_free_locked(trace_state& s, uintptr_t ptr) {
  for (int i = 0; i < 4; ++i) {
    if (s.buf_ptrs[i] == ptr) {
      s.buf_ptrs[i] = 0u;
    }
  }
}

inline const char* fence_name_locked(trace_state& s, uint64_t token_id, bool allocate) {
  static const char* const kNames[4] = {"f1", "f2", "f3", "f4"};
  if (token_id == 0u) {
    return nullptr;
  }
  for (int i = 0; i < 4; ++i) {
    if (s.fence_tokens[i] == token_id) {
      return kNames[i];
    }
  }
  if (!allocate) {
    return nullptr;
  }
  for (int i = 0; i < 4; ++i) {
    if (s.fence_tokens[i] == 0u) {
      s.fence_tokens[i] = token_id;
      return kNames[i];
    }
  }
  return nullptr;
}

inline void fence_free_locked(trace_state& s, uint64_t token_id) {
  for (int i = 0; i < 4; ++i) {
    if (s.fence_tokens[i] == token_id) {
      s.fence_tokens[i] = 0u;
    }
  }
}

inline void format_mappings(uint32_t mask, char* out, size_t cap) {
  const bool has_vk  = (mask & (1u << static_cast<uint32_t>(FS_DEV_GPU_VK))) != 0u;
  const bool has_tpu = (mask & (1u << static_cast<uint32_t>(FS_DEV_TPU))) != 0u;
  if (has_vk && has_tpu) {
    std::snprintf(out, cap, "[\"vk\",\"tpu\"]");
  } else if (has_vk) {
    std::snprintf(out, cap, "[\"vk\"]");
  } else if (has_tpu) {
    std::snprintf(out, cap, "[\"tpu\"]");
  } else {
    std::snprintf(out, cap, "[]");
  }
}

} /* namespace fs_tla_trace_detail */

inline int fs_tla_trace_begin(const char* path) {
  if (!path || path[0] == '\0') {
    return -1;
  }
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.fp) {
    std::fclose(s.fp);
    s.fp = nullptr;
  }
  for (int i = 0; i < 4; ++i) {
    s.buf_ptrs[i]     = 0u;
    s.fence_tokens[i] = 0u;
  }
  s.fp = std::fopen(path, "w");
  return s.fp ? 0 : -1;
}

inline void fs_tla_trace_end(void) {
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.fp) {
    std::fflush(s.fp);
    std::fclose(s.fp);
    s.fp = nullptr;
  }
  for (int i = 0; i < 4; ++i) {
    s.buf_ptrs[i]     = 0u;
    s.fence_tokens[i] = 0u;
  }
}

inline void fs_tla_trace_set_in_handoff(bool v) {
  fs_tla_trace_detail::t_in_handoff = v;
}

inline void fs_tla_trace_alloc(const void* rec_ptr, int from_pool, int compat, fs_dev_t owner) {
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.fp || !rec_ptr) return;
  const char* owner_str = fs_tla_trace_detail::dev_to_tla(owner);
  const char* b         = fs_tla_trace_detail::buf_name_locked(s, reinterpret_cast<uintptr_t>(rec_ptr), true);
  if (!b || !owner_str) return;
  if (from_pool) {
    std::fprintf(
        s.fp,
        "{\"action\":\"AllocFromPool\",\"params\":{\"b\":\"%s\"},"
        "\"state\":{\"bufState\":{\"%s\":\"live\",\"...\":0},"
        "\"bufOwner\":{\"%s\":\"%s\",\"...\":0},\"bufGen\":{\"%s\":1,\"...\":0}}}\n",
        b, b, b, owner_str, b);
  } else {
    std::fprintf(
        s.fp,
        "{\"action\":\"AllocBuffer\",\"params\":{\"b\":\"%s\",\"compat\":%s},"
        "\"state\":{\"bufState\":{\"%s\":\"live\",\"...\":0},"
        "\"bufOwner\":{\"%s\":\"%s\",\"...\":0},\"bufGen\":{\"%s\":1,\"...\":0}}}\n",
        b, compat ? "true" : "false", b, b, owner_str, b);
  }
}

inline void fs_tla_trace_backend_import(const void* rec_ptr,
                                        fs_dev_t    dev,
                                        uint32_t    mapped_mask,
                                        int         ok) {
  if (fs_tla_trace_detail::t_in_handoff || !fs_tla_trace_detail::dev_is_consumer(dev)) {
    return;
  }
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.fp || !rec_ptr) return;
  const char* b = fs_tla_trace_detail::buf_name_locked(s, reinterpret_cast<uintptr_t>(rec_ptr), false);
  const char* c = fs_tla_trace_detail::dev_to_tla(dev);
  if (!b || !c) return;
  if (ok) {
    char maps[64];
    fs_tla_trace_detail::format_mappings(mapped_mask, maps, sizeof(maps));
    std::fprintf(
        s.fp,
        "{\"action\":\"BackendImportOk\",\"params\":{\"b\":\"%s\",\"c\":\"%s\"},"
        "\"state\":{\"bufMappings\":{\"%s\":%s,\"...\":0}}}\n",
        b, c, b, maps);
  } else {
    std::fprintf(
        s.fp,
        "{\"action\":\"BackendImportFail\",\"params\":{\"b\":\"%s\",\"c\":\"%s\"}}\n",
        b, c);
  }
}

inline void fs_tla_trace_handoff_start(const void* rec_ptr,
                                       fs_dev_t    from_dev,
                                       fs_dev_t    to_dev,
                                       uint64_t    new_gen,
                                       int         awaiting_map) {
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.fp || !rec_ptr) return;
  const char* b    = fs_tla_trace_detail::buf_name_locked(s, reinterpret_cast<uintptr_t>(rec_ptr), false);
  const char* from = fs_tla_trace_detail::dev_to_tla(from_dev);
  const char* to   = fs_tla_trace_detail::dev_to_tla(to_dev);
  if (!b || !from || !to) return;
  std::fprintf(
      s.fp,
      "{\"action\":\"HandoffStart\",\"params\":{\"b\":\"%s\",\"fromOwner\":\"%s\","
      "\"toOwner\":\"%s\",\"f\":\"none\"},"
      "\"state\":{\"bufOwner\":{\"%s\":\"%s\",\"...\":0},"
      "\"bufGen\":{\"%s\":%llu,\"...\":0},"
      "\"handoffPhase\":{\"%s\":\"%s\",\"...\":0}}}\n",
      b, from, to, b, to, b, static_cast<unsigned long long>(new_gen), b,
      awaiting_map ? "awaiting_map" : "idle");
}

inline void fs_tla_trace_handoff_map_done(const void* rec_ptr,
                                          int         ok,
                                          fs_dev_t    owner,
                                          uint64_t    gen,
                                          uint32_t    mapped_mask) {
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.fp || !rec_ptr) return;
  const char* b         = fs_tla_trace_detail::buf_name_locked(s, reinterpret_cast<uintptr_t>(rec_ptr), false);
  const char* owner_str = fs_tla_trace_detail::dev_to_tla(owner);
  if (!b || !owner_str) return;
  if (ok) {
    char maps[64];
    fs_tla_trace_detail::format_mappings(mapped_mask, maps, sizeof(maps));
    std::fprintf(
        s.fp,
        "{\"action\":\"HandoffMapCommit\",\"params\":{\"b\":\"%s\"},"
        "\"state\":{\"handoffPhase\":{\"%s\":\"idle\",\"...\":0},"
        "\"bufMappings\":{\"%s\":%s,\"...\":0}}}\n",
        b, b, b, maps);
  } else {
    std::fprintf(
        s.fp,
        "{\"action\":\"HandoffMapRollback\",\"params\":{\"b\":\"%s\"},"
        "\"state\":{\"handoffPhase\":{\"%s\":\"idle\",\"...\":0},"
        "\"bufOwner\":{\"%s\":\"%s\",\"...\":0},"
        "\"bufGen\":{\"%s\":%llu,\"...\":0}}}\n",
        b, b, b, owner_str, b, static_cast<unsigned long long>(gen));
  }
}

inline void fs_tla_trace_submit(const void* rec_ptr, uint64_t token_id, fs_dev_t dev) {
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.fp || !rec_ptr) return;
  const char* b = fs_tla_trace_detail::buf_name_locked(s, reinterpret_cast<uintptr_t>(rec_ptr), false);
  const char* c = fs_tla_trace_detail::dev_to_tla(dev);
  const char* f = fs_tla_trace_detail::fence_name_locked(s, token_id, true);
  if (!b || !c || !f) return;
  std::fprintf(
      s.fp,
      "{\"action\":\"SubmitOp\",\"params\":{\"b\":\"%s\",\"c\":\"%s\",\"f\":\"%s\"},"
      "\"state\":{\"bufAccess\":{\"%s\":\"%s\",\"...\":0},"
      "\"fenceState\":{\"%s\":\"unsignaled\",\"...\":0},"
      "\"fenceHwActive\":{\"%s\":true,\"...\":0},"
      "\"fenceCanceled\":{\"%s\":false,\"...\":0}}}\n",
      b, c, f, b, c, f, f, f);
}

inline void fs_tla_trace_cancel(uint64_t token_id) {
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.fp) return;
  const char* f = fs_tla_trace_detail::fence_name_locked(s, token_id, false);
  if (!f) return;
  std::fprintf(
      s.fp,
      "{\"action\":\"CancelFence\",\"params\":{\"f\":\"%s\"},"
      "\"state\":{\"fenceCanceled\":{\"%s\":true,\"...\":0},"
      "\"fenceHwActive\":{\"%s\":true,\"...\":0}}}\n",
      f, f, f);
}

inline void fs_tla_trace_complete_and_close(const void* rec_ptr, uint64_t token_id, int ok) {
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.fp) return;
  const char* b = rec_ptr
                      ? fs_tla_trace_detail::buf_name_locked(s, reinterpret_cast<uintptr_t>(rec_ptr), false)
                      : nullptr;
  const char* f = fs_tla_trace_detail::fence_name_locked(s, token_id, false);
  if (!b || !f) {
    std::fprintf(stderr,
                 "TLA_TRACE_ERROR: duplicate or unknown completion (rec=%p, token=%llu)\n",
                 rec_ptr, static_cast<unsigned long long>(token_id));
    std::fprintf(s.fp,
                 "{\"action\":\"DuplicateOrUnknownComplete\",\"params\":{\"token\":%llu}}\n",
                 static_cast<unsigned long long>(token_id));
    return;
  }
  std::fprintf(
      s.fp,
      "{\"action\":\"%s\",\"params\":{\"f\":\"%s\"},"
      "\"state\":{\"fenceState\":{\"%s\":\"%s\",\"...\":0},"
      "\"fenceHwActive\":{\"%s\":false,\"...\":0},"
      "\"bufAccess\":{\"%s\":\"none\",\"...\":0}}}\n",
      ok ? "PhysicalCompleteOk" : "PhysicalCompleteError", f, f, ok ? "signaled" : "error", f, b);
  std::fprintf(
      s.fp,
      "{\"action\":\"CloseFence\",\"params\":{\"f\":\"%s\"},"
      "\"state\":{\"fenceState\":{\"%s\":\"unused\",\"...\":0}}}\n",
      f, f);
  fs_tla_trace_detail::fence_free_locked(s, token_id);
}

inline void fs_tla_trace_release(const void* rec_ptr, int to_pool) {
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.fp || !rec_ptr) return;
  const char* b = fs_tla_trace_detail::buf_name_locked(s, reinterpret_cast<uintptr_t>(rec_ptr), false);
  if (!b) return;
  std::fprintf(
      s.fp,
      "{\"action\":\"ReleaseBuffer\",\"params\":{\"b\":\"%s\",\"toPool\":%s},"
      "\"state\":{\"bufState\":{\"%s\":\"%s\",\"...\":0},"
      "\"bufOwner\":{\"%s\":\"none\",\"...\":0}}}\n",
      b, to_pool ? "true" : "false", b, to_pool ? "pooled" : "free", b);
  if (!to_pool) {
    fs_tla_trace_detail::buf_free_locked(s, reinterpret_cast<uintptr_t>(rec_ptr));
  }
}

inline void fs_tla_trace_teardown(void) {
  auto&                       s = fs_tla_trace_detail::state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.fp) return;
  std::fprintf(s.fp, "{\"action\":\"RequestTeardown\",\"state\":{\"teardownRequested\":true}}\n");
}

#else

#define fs_tla_trace_begin(path)                              (0)
#define fs_tla_trace_end()                                    ((void)0)
#define fs_tla_trace_set_in_handoff(v)                        ((void)0)
#define fs_tla_trace_alloc(rec, from_pool, compat, owner)     ((void)0)
#define fs_tla_trace_backend_import(rec, dev, mask, ok)       ((void)0)
#define fs_tla_trace_handoff_start(rec, from, to, gen, await) ((void)0)
#define fs_tla_trace_handoff_map_done(rec, ok, own, gen, m)   ((void)0)
#define fs_tla_trace_submit(rec, tok, dev)                    ((void)0)
#define fs_tla_trace_cancel(tok)                              ((void)0)
#define fs_tla_trace_complete_and_close(rec, tok, ok)         ((void)0)
#define fs_tla_trace_release(rec, to_pool)                    ((void)0)
#define fs_tla_trace_teardown()                               ((void)0)

#endif /* FS_ENABLE_TLA_TRACE */

#endif /* FS_TLA_TRACE_H */
