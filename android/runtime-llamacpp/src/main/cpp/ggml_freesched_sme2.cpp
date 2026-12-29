/*
 * FreeSched CPU_SME2 GGML_BACKEND_DEVICE_TYPE_ACCEL dynamic backend plugin.
 *
 * Dispatches Q4_K / Q6_K / Q4_0 MUL_MAT and MUL_MAT_ID through libfreesched.so's
 * frozen 6-symbol fs_priv_sme2_*_v1 ABI:
 *   - Persistent F16-FMOPA weight packing (once per unique weight tensor)
 *   - Safe clean read-only file-backed page eviction via madvise(MADV_DONTNEED)
 *     (never evicts anonymous/writable buffers, preserving no-mmap safely)
 *   - 1T SME2 prefill (M >= 2) via fs_priv_sme2_mul_mat_packed_v1
 *   - Multi-thread stateless NEON SMLAL decode (M == 1) via
 *     fs_priv_sme2_gemv_packed_slice_v1
 *   - Zero-device clean fallback on non-SME2 hardware (e.g., Tensor G5)
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ggml_freesched_sme2.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <android/log.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define FS_SME2_LOG_TAG "FreeSchedGgmlSme2"
#define FS_SME2_LOGI(...) __android_log_print(ANDROID_LOG_INFO, FS_SME2_LOG_TAG, __VA_ARGS__)
#define FS_SME2_LOGW(...) __android_log_print(ANDROID_LOG_WARN, FS_SME2_LOG_TAG, __VA_ARGS__)

namespace {

/* Frozen mirror of include/freesched.h & src/fs_internal.h ABI v1 constants. */
constexpr uint32_t kFsPrivSme2AbiV1 = 1u;
constexpr uint32_t kFsPrivSme2FlagEnableQ4KFp32 = (1u << 0);
constexpr uint32_t kFsPrivSme2FlagFastF16 = (1u << 2);

enum FsStatus : int32_t {
  kFsOk = 0,
  kFsErrUnsupported = -9,
};

enum FsDtype : int32_t {
  kFsDtypeF32 = 0,
  kFsDtypeF16 = 1,
  kFsDtypeQ4_0 = 4,
  kFsDtypeQ4_K = 6,
  kFsDtypeQ6_K = 7,
};

struct FsPrivSme2MulMatV1Args {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t reserved;
  const void* src0;
  int32_t src0_dtype;
  size_t src0_row_bytes;
  const void* src1;
  int32_t src1_dtype;
  size_t src1_row_bytes;
  void* dst;
  int32_t dst_dtype;
  size_t dst_row_bytes;
  uint32_t m_dim;
  uint32_t n_dim;
  uint32_t k_dim;
};

struct FsPrivSme2PackWeightsV1Args {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t reserved;
  const void* src0;
  int32_t src0_dtype;
  size_t src0_row_bytes;
  void* dst;
  size_t dst_bytes;
  uint32_t n_dim;
  uint32_t k_dim;
};

struct FsPrivSme2MulMatPackedV1Args {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t reserved;
  const void* packed_src0;
  size_t packed_src0_bytes;
  const void* src1;
  int32_t src1_dtype;
  size_t src1_row_bytes;
  void* dst;
  int32_t dst_dtype;
  size_t dst_row_bytes;
  uint32_t m_dim;
  uint32_t n_dim;
  uint32_t k_dim;
};

struct FsPrivSme2GemvPackedSliceV1Args {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t reserved;
  const void* packed_src0;
  size_t packed_src0_bytes;
  const void* src1;
  int32_t src1_dtype;
  void* dst;
  int32_t dst_dtype;
  uint32_t n_dim;
  uint32_t k_dim;
  uint32_t slice_idx;
  uint32_t slice_count;
};

using FnSupportsV1 = int (*)(uint32_t, int32_t, uint32_t, uint32_t, uint32_t, uint32_t);
using FnMulMatV1 = int32_t (*)(const FsPrivSme2MulMatV1Args*);
using FnPackedSizeV1 = size_t (*)(uint32_t, int32_t, uint32_t, uint32_t, uint32_t);
using FnPackWeightsV1 = int32_t (*)(const FsPrivSme2PackWeightsV1Args*);
using FnMulMatPackedV1 = int32_t (*)(const FsPrivSme2MulMatPackedV1Args*);
using FnGemvPackedSliceV1 = int32_t (*)(const FsPrivSme2GemvPackedSliceV1Args*);

struct Sme2Abi {
  void* dl_handle = nullptr;
  FnSupportsV1 supports = nullptr;
  FnMulMatV1 mul_mat = nullptr;
  FnPackedSizeV1 packed_size = nullptr;
  FnPackWeightsV1 pack_weights = nullptr;
  FnMulMatPackedV1 mul_mat_packed = nullptr;
  FnGemvPackedSliceV1 gemv_packed_slice = nullptr;
  bool symbols_resolved = false;
  bool sme2_available = false;
};

Sme2Abi g_abi;
std::once_flag g_abi_once;

std::atomic<int32_t> g_sme2_active{0};
std::atomic<int32_t> g_decode_threads{4};
std::atomic<uint64_t> g_prefill_dispatches{0};
std::atomic<uint64_t> g_decode_dispatches{0};
std::atomic<uint64_t> g_direct_fallbacks{0};
std::atomic<uint64_t> g_packed_tensors{0};
std::atomic<uint64_t> g_packed_bytes{0};
std::atomic<uint64_t> g_evicted_bytes{0};

void init_abi_once() {
  void* h = dlopen("libfreesched.so", RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    h = RTLD_DEFAULT;
  } else {
    g_abi.dl_handle = h;
  }
  auto sym = [&](const char* name) -> void* {
    void* p = dlsym(h, name);
    if (!p && h != RTLD_DEFAULT) {
      p = dlsym(RTLD_DEFAULT, name);
    }
    return p;
  };
  g_abi.supports = reinterpret_cast<FnSupportsV1>(sym("fs_priv_sme2_supports_v1"));
  g_abi.mul_mat = reinterpret_cast<FnMulMatV1>(sym("fs_priv_sme2_mul_mat_v1"));
  g_abi.packed_size = reinterpret_cast<FnPackedSizeV1>(sym("fs_priv_sme2_packed_size_v1"));
  g_abi.pack_weights = reinterpret_cast<FnPackWeightsV1>(sym("fs_priv_sme2_pack_weights_v1"));
  g_abi.mul_mat_packed =
      reinterpret_cast<FnMulMatPackedV1>(sym("fs_priv_sme2_mul_mat_packed_v1"));
  g_abi.gemv_packed_slice =
      reinterpret_cast<FnGemvPackedSliceV1>(sym("fs_priv_sme2_gemv_packed_slice_v1"));

  g_abi.symbols_resolved =
      (g_abi.supports && g_abi.mul_mat && g_abi.packed_size && g_abi.pack_weights &&
       g_abi.mul_mat_packed && g_abi.gemv_packed_slice);
  if (g_abi.symbols_resolved) {
    g_abi.sme2_available =
        (g_abi.supports(kFsPrivSme2AbiV1, kFsDtypeQ4_K, 2u, 256u, 256u, kFsPrivSme2FlagFastF16) ==
         1);
  }
  FS_SME2_LOGI("abi init: resolved=%d sme2_available=%d",
               g_abi.symbols_resolved ? 1 : 0,
               g_abi.sme2_available ? 1 : 0);
}

const Sme2Abi& get_abi() {
  std::call_once(g_abi_once, init_abi_once);
  return g_abi;
}

bool ggml_type_to_fs_weight_dtype(enum ggml_type t, int32_t* out) {
  switch (t) {
    case GGML_TYPE_Q4_K:
      *out = kFsDtypeQ4_K;
      return true;
    case GGML_TYPE_Q6_K:
      *out = kFsDtypeQ6_K;
      return true;
    case GGML_TYPE_Q4_0:
      *out = kFsDtypeQ4_0;
      return true;
    default:
      return false;
  }
}

bool ggml_type_to_fs_act_dtype(enum ggml_type t, int32_t* out) {
  switch (t) {
    case GGML_TYPE_F32:
      *out = kFsDtypeF32;
      return true;
    case GGML_TYPE_F16:
      *out = kFsDtypeF16;
      return true;
    default:
      return false;
  }
}

/* Inspect current /proc/self/maps directly (no process-lifetime VMA snapshot) so a
 * subsequent non-mmap model reusing an unmapped VA range can never inherit eviction
 * eligibility from a previously unloaded mmap model. Called only once per newly packed tensor. */
bool is_clean_readonly_file_range(uintptr_t start, uintptr_t end) {
  FILE* fp = std::fopen("/proc/self/maps", "r");
  if (!fp) return false;
  bool match = false;
  char line[512];
  while (std::fgets(line, sizeof(line), fp)) {
    unsigned long long s = 0, e = 0, off = 0, ino = 0;
    char perms[8] = {};
    char dev[16] = {};
    int path_pos = 0;
    const int n = std::sscanf(line, "%llx-%llx %7s %llx %15s %llu %n",
                              &s, &e, perms, &off, dev, &ino, &path_pos);
    if (n < 6) continue;
    const uintptr_t vma_start = static_cast<uintptr_t>(s);
    const uintptr_t vma_end = static_cast<uintptr_t>(e);
    if (vma_start > start) {
      break;
    }
    if (start >= vma_start && end <= vma_end) {
      if (perms[0] == 'r' && perms[1] == '-' && perms[2] == '-' && ino != 0) {
        const char* p = line + path_pos;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '/' && std::strncmp(p, "/memfd:", 7) != 0 && std::strncmp(p, "/dev/", 5) != 0) {
          match = true;
        }
      }
      break;
    }
  }
  std::fclose(fp);
  return match;
}

void maybe_evict_clean_file_pages(const void* data, size_t byte_len) {
  if (!data || byte_len == 0u) return;
  const uintptr_t start = reinterpret_cast<uintptr_t>(data);
  const uintptr_t end = start + byte_len;
  if (end <= start) return;
  if (!is_clean_readonly_file_range(start, end)) {
    return;
  }
  const long ps = sysconf(_SC_PAGESIZE);
  const size_t page_sz = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
  const uintptr_t p_start = (start + page_sz - 1u) & ~(page_sz - 1u);
  const uintptr_t p_end = end & ~(page_sz - 1u);
  if (p_end > p_start) {
    const size_t len = static_cast<size_t>(p_end - p_start);
    if (madvise(reinterpret_cast<void*>(p_start), len, MADV_DONTNEED) == 0) {
      g_evicted_bytes.fetch_add(len, std::memory_order_relaxed);
    }
  }
}

/* Process-scoped persistent packed weight cache (cleared on model unload / backend free). */
struct PackedKey {
  const void* ptr;
  int32_t dtype;
  uint32_t n_dim;
  uint32_t k_dim;
  bool operator==(const PackedKey& o) const {
    return ptr == o.ptr && dtype == o.dtype && n_dim == o.n_dim && k_dim == o.k_dim;
  }
};

struct PackedKeyHash {
  size_t operator()(const PackedKey& k) const {
    size_t h = reinterpret_cast<uintptr_t>(k.ptr);
    h ^= static_cast<size_t>(k.dtype) * 0x9e3779b97f4a7c15ULL;
    h ^= (static_cast<size_t>(k.n_dim) << 16) ^ static_cast<size_t>(k.k_dim);
    return h;
  }
};

struct PackedEntry {
  void* buf = nullptr;
  size_t bytes = 0;
  bool pack_failed = false;

  PackedEntry() = default;
  ~PackedEntry() {
    if (buf) std::free(buf);
  }
  PackedEntry(const PackedEntry&) = delete;
  PackedEntry& operator=(const PackedEntry&) = delete;
  PackedEntry(PackedEntry&& o) noexcept
      : buf(o.buf), bytes(o.bytes), pack_failed(o.pack_failed) {
    o.buf = nullptr;
    o.bytes = 0;
  }
};

std::mutex g_cache_mu;
std::unordered_map<PackedKey, PackedEntry, PackedKeyHash> g_packed_cache;

const PackedEntry* get_or_pack_weight(const Sme2Abi& abi,
                                      const void* src0,
                                      int32_t dtype,
                                      size_t src0_row_bytes,
                                      uint32_t n_dim,
                                      uint32_t k_dim) {
  const PackedKey key{src0, dtype, n_dim, k_dim};
  {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    auto it = g_packed_cache.find(key);
    if (it != g_packed_cache.end()) {
      return &it->second;
    }
  }

  PackedEntry entry;
  const size_t need = abi.packed_size(kFsPrivSme2AbiV1, dtype, n_dim, k_dim, kFsPrivSme2FlagFastF16);
  if (need == 0u) {
    entry.pack_failed = true;
  } else {
    void* aligned_buf = nullptr;
    if (posix_memalign(&aligned_buf, 64u, need) != 0 || !aligned_buf) {
      entry.pack_failed = true;
    } else {
      FsPrivSme2PackWeightsV1Args pargs{};
      pargs.struct_size = static_cast<uint32_t>(sizeof(pargs));
      pargs.abi_version = kFsPrivSme2AbiV1;
      pargs.flags = kFsPrivSme2FlagFastF16;
      pargs.reserved = 0u;
      pargs.src0 = src0;
      pargs.src0_dtype = dtype;
      pargs.src0_row_bytes = src0_row_bytes;
      pargs.dst = aligned_buf;
      pargs.dst_bytes = need;
      pargs.n_dim = n_dim;
      pargs.k_dim = k_dim;
      const int32_t rc = abi.pack_weights(&pargs);
      if (rc == kFsOk) {
        entry.buf = aligned_buf;
        entry.bytes = need;
        g_packed_tensors.fetch_add(1u, std::memory_order_relaxed);
        g_packed_bytes.fetch_add(need, std::memory_order_relaxed);
        maybe_evict_clean_file_pages(src0, src0_row_bytes * static_cast<size_t>(n_dim));
      } else {
        std::free(aligned_buf);
        entry.pack_failed = true;
      }
    }
  }

  std::lock_guard<std::mutex> lk(g_cache_mu);
  auto [it, inserted] = g_packed_cache.emplace(key, std::move(entry));
  return &it->second;
}

/* Lightweight persistent worker pool for M==1 stateless NEON SMLAL decode slices.
 * Uses brief atomic spin-wait before sleeping on condvar to avoid Android futex
 * wake-up latency across ~250 matmuls/token while still yielding cleanly when idle. */
class DecodeSlicePool {
 public:
  DecodeSlicePool() = default;
  ~DecodeSlicePool() { shutdown(); }

  void dispatch(const Sme2Abi& abi,
                const FsPrivSme2GemvPackedSliceV1Args& tmpl,
                int n_threads) {
    int threads = n_threads < 1 ? 1 : (n_threads > 8 ? 8 : n_threads);
    if (threads == 1) {
      FsPrivSme2GemvPackedSliceV1Args a = tmpl;
      a.slice_idx = 0u;
      a.slice_count = 1u;
      abi.gemv_packed_slice(&a);
      return;
    }

    ensure_workers(threads - 1);
    const uint32_t slice_count = static_cast<uint32_t>(threads);
    cur_fn_ = abi.gemv_packed_slice;
    cur_args_ = tmpl;
    cur_args_.slice_count = slice_count;
    active_workers_ = threads - 1;
    remaining_.store(threads - 1, std::memory_order_release);
    const uint64_t next_gen = generation_.load(std::memory_order_relaxed) + 1u;
    generation_.store(next_gen, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_work_.notify_all();
    }

    /* Caller executes slice 0 inline. */
    FsPrivSme2GemvPackedSliceV1Args self_args = tmpl;
    self_args.slice_idx = 0u;
    self_args.slice_count = slice_count;
    abi.gemv_packed_slice(&self_args);

    /* Wait for worker slices to finish (spin briefly, then yield). */
    while (remaining_.load(std::memory_order_acquire) > 0) {
#if defined(__aarch64__)
      asm volatile("yield" ::: "memory");
#else
      std::this_thread::yield();
#endif
    }
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_.store(true, std::memory_order_release);
      generation_.fetch_add(1u, std::memory_order_release);
    }
    cv_work_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
    workers_.clear();
  }

 private:
  void ensure_workers(int needed) {
    while (static_cast<int>(workers_.size()) < needed) {
      const int worker_idx = static_cast<int>(workers_.size());
      workers_.emplace_back([this, worker_idx] { worker_loop(worker_idx); });
    }
  }

  void worker_loop(int worker_idx) {
    uint64_t seen_gen = 0;
    while (true) {
      /* Short spin for back-to-back layer matmuls (~250/tok), then sleep cleanly. */
      constexpr int kSpinIters = 4000;
      bool woke = false;
      for (int s = 0; s < kSpinIters; ++s) {
        if (stop_.load(std::memory_order_acquire)) return;
        if (generation_.load(std::memory_order_acquire) != seen_gen) {
          woke = true;
          break;
        }
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
      }
      if (!woke) {
        std::unique_lock<std::mutex> lk(mu_);
        sleepers_.fetch_add(1, std::memory_order_seq_cst);
        cv_work_.wait(lk, [&] {
          return stop_.load(std::memory_order_seq_cst) ||
                 generation_.load(std::memory_order_seq_cst) != seen_gen;
        });
        sleepers_.fetch_sub(1, std::memory_order_seq_cst);
        if (stop_.load(std::memory_order_acquire)) return;
      }
      seen_gen = generation_.load(std::memory_order_acquire);
      if (worker_idx < active_workers_) {
        FsPrivSme2GemvPackedSliceV1Args local_args = cur_args_;
        local_args.slice_idx = static_cast<uint32_t>(worker_idx + 1);
        if (cur_fn_) {
          cur_fn_(&local_args);
        }
        remaining_.fetch_sub(1, std::memory_order_release);
      }
    }
  }

  std::mutex mu_;
  std::condition_variable cv_work_;
  std::vector<std::thread> workers_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> generation_{0};
  std::atomic<int> remaining_{0};
  std::atomic<int> sleepers_{0};
  int active_workers_ = 0;
  FnGemvPackedSliceV1 cur_fn_ = nullptr;
  FsPrivSme2GemvPackedSliceV1Args cur_args_{};
};

struct FreeSchedBackendContext {
  int n_threads = 4;
  DecodeSlicePool pool;
  std::vector<uint8_t> scratch_a;
  std::vector<float> scratch_c;
};

bool run_one_matmul(FreeSchedBackendContext* ctx,
                    const Sme2Abi& abi,
                    const void* src0_ptr,
                    int32_t w_dtype,
                    size_t src0_row_bytes,
                    const void* src1_ptr,
                    int32_t a_dtype,
                    size_t src1_row_bytes,
                    void* dst_ptr,
                    size_t dst_row_bytes,
                    uint32_t m_dim,
                    uint32_t n_dim,
                    uint32_t k_dim) {
  const PackedEntry* packed =
      get_or_pack_weight(abi, src0_ptr, w_dtype, src0_row_bytes, n_dim, k_dim);
  if (packed && !packed->pack_failed && packed->buf) {
    if (m_dim == 1u) {
      FsPrivSme2GemvPackedSliceV1Args gargs{};
      gargs.struct_size = static_cast<uint32_t>(sizeof(gargs));
      gargs.abi_version = kFsPrivSme2AbiV1;
      gargs.flags = kFsPrivSme2FlagFastF16;
      gargs.reserved = 0u;
      gargs.packed_src0 = packed->buf;
      gargs.packed_src0_bytes = packed->bytes;
      gargs.src1 = src1_ptr;
      gargs.src1_dtype = a_dtype;
      gargs.dst = dst_ptr;
      gargs.dst_dtype = kFsDtypeF32;
      gargs.n_dim = n_dim;
      gargs.k_dim = k_dim;
      const int decode_t = g_decode_threads.load(std::memory_order_relaxed);
      ctx->pool.dispatch(abi, gargs, decode_t > 0 ? decode_t : ctx->n_threads);
      g_decode_dispatches.fetch_add(1u, std::memory_order_relaxed);
      return true;
    }

    FsPrivSme2MulMatPackedV1Args pargs{};
    pargs.struct_size = static_cast<uint32_t>(sizeof(pargs));
    pargs.abi_version = kFsPrivSme2AbiV1;
    pargs.flags = kFsPrivSme2FlagFastF16;
    pargs.reserved = 0u;
    pargs.packed_src0 = packed->buf;
    pargs.packed_src0_bytes = packed->bytes;
    pargs.src1 = src1_ptr;
    pargs.src1_dtype = a_dtype;
    pargs.src1_row_bytes = src1_row_bytes;
    pargs.dst = dst_ptr;
    pargs.dst_dtype = kFsDtypeF32;
    pargs.dst_row_bytes = dst_row_bytes;
    pargs.m_dim = m_dim;
    pargs.n_dim = n_dim;
    pargs.k_dim = k_dim;
    if (abi.mul_mat_packed(&pargs) == kFsOk) {
      g_prefill_dispatches.fetch_add(1u, std::memory_order_relaxed);
      return true;
    }
  }

  /* Direct fallback when packing is unsupported for this tensor (e.g. out-of-range F16 scale). */
  FsPrivSme2MulMatV1Args dargs{};
  dargs.struct_size = static_cast<uint32_t>(sizeof(dargs));
  dargs.abi_version = kFsPrivSme2AbiV1;
  dargs.flags = (w_dtype == kFsDtypeQ4_K) ? kFsPrivSme2FlagEnableQ4KFp32 : 0u;
  dargs.reserved = 0u;
  dargs.src0 = src0_ptr;
  dargs.src0_dtype = w_dtype;
  dargs.src0_row_bytes = src0_row_bytes;
  dargs.src1 = src1_ptr;
  dargs.src1_dtype = a_dtype;
  dargs.src1_row_bytes = src1_row_bytes;
  dargs.dst = dst_ptr;
  dargs.dst_dtype = kFsDtypeF32;
  dargs.dst_row_bytes = dst_row_bytes;
  dargs.m_dim = m_dim;
  dargs.n_dim = n_dim;
  dargs.k_dim = k_dim;
  if (abi.mul_mat(&dargs) == kFsOk) {
    g_direct_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    return true;
  }
  return false;
}

bool compute_mul_mat(FreeSchedBackendContext* ctx, struct ggml_tensor* dst) {
  const Sme2Abi& abi = get_abi();
  const struct ggml_tensor* src0 = dst->src[0];
  const struct ggml_tensor* src1 = dst->src[1];
  int32_t w_dtype = 0;
  int32_t a_dtype = 0;
  if (!ggml_type_to_fs_weight_dtype(src0->type, &w_dtype) ||
      !ggml_type_to_fs_act_dtype(src1->type, &a_dtype)) {
    return false;
  }
  const uint32_t k_dim = static_cast<uint32_t>(src0->ne[0]);
  const uint32_t n_dim = static_cast<uint32_t>(src0->ne[1]);
  const uint32_t m_dim = static_cast<uint32_t>(src1->ne[1]);
  const int64_t r2 = src1->ne[2] / src0->ne[2];
  const int64_t r3 = src1->ne[3] / src0->ne[3];

  for (int64_t i13 = 0; i13 < src1->ne[3]; ++i13) {
    for (int64_t i12 = 0; i12 < src1->ne[2]; ++i12) {
      const int64_t i03 = i13 / r3;
      const int64_t i02 = i12 / r2;
      const auto* w_ptr = static_cast<const uint8_t*>(src0->data) + i02 * src0->nb[2] + i03 * src0->nb[3];
      const auto* a_ptr = static_cast<const uint8_t*>(src1->data) + i12 * src1->nb[2] + i13 * src1->nb[3];
      auto* c_ptr = static_cast<uint8_t*>(dst->data) + i12 * dst->nb[2] + i13 * dst->nb[3];
      if (!run_one_matmul(ctx, abi, w_ptr, w_dtype, src0->nb[1], a_ptr, a_dtype, src1->nb[1],
                          c_ptr, dst->nb[1], m_dim, n_dim, k_dim)) {
        return false;
      }
    }
  }
  return true;
}

bool compute_mul_mat_id(FreeSchedBackendContext* ctx, struct ggml_tensor* dst) {
  const Sme2Abi& abi = get_abi();
  const struct ggml_tensor* src0 = dst->src[0];
  const struct ggml_tensor* src1 = dst->src[1];
  const struct ggml_tensor* ids = dst->src[2];
  int32_t w_dtype = 0;
  int32_t a_dtype = 0;
  if (!ggml_type_to_fs_weight_dtype(src0->type, &w_dtype) ||
      !ggml_type_to_fs_act_dtype(src1->type, &a_dtype)) {
    return false;
  }
  const uint32_t k_dim = static_cast<uint32_t>(src0->ne[0]);
  const uint32_t n_dim = static_cast<uint32_t>(src0->ne[1]);
  const int64_t n_expert = src0->ne[2];
  const int64_t n_expert_used = ids->ne[0];
  const int64_t n_tokens = ids->ne[1];
  const size_t a_elem = (a_dtype == kFsDtypeF16) ? 2u : 4u;
  const size_t a_row_bytes = static_cast<size_t>(k_dim) * a_elem;

  /* Group (token, slot) pairs by expert id for batched M >= 2 SME2 prefill. */
  struct SlotRef {
    int64_t tok;
    int64_t slot;
  };
  std::unordered_map<int32_t, std::vector<SlotRef>> groups;
  groups.reserve(static_cast<size_t>(n_expert_used * n_tokens));
  for (int64_t t = 0; t < n_tokens; ++t) {
    for (int64_t s = 0; s < n_expert_used; ++s) {
      const auto* id_ptr = reinterpret_cast<const int32_t*>(
          static_cast<const uint8_t*>(ids->data) + t * ids->nb[1] + s * ids->nb[0]);
      const int32_t ex = *id_ptr;
      if (ex < 0 || ex >= n_expert) {
        return false;
      }
      groups[ex].push_back({t, s});
    }
  }

  for (const auto& [ex, refs] : groups) {
    const auto* w_ptr = static_cast<const uint8_t*>(src0->data) + ex * src0->nb[2];
    const uint32_t m_group = static_cast<uint32_t>(refs.size());
    if (m_group == 1u) {
      const auto [t, s] = refs[0];
      const int64_t s1 = (src1->ne[1] == 1) ? 0 : s;
      const auto* a_ptr =
          static_cast<const uint8_t*>(src1->data) + t * src1->nb[2] + s1 * src1->nb[1];
      auto* c_ptr = static_cast<uint8_t*>(dst->data) + t * dst->nb[2] + s * dst->nb[1];
      if (!run_one_matmul(ctx, abi, w_ptr, w_dtype, src0->nb[1], a_ptr, a_dtype, a_row_bytes,
                          c_ptr, static_cast<size_t>(n_dim) * sizeof(float), 1u, n_dim, k_dim)) {
        return false;
      }
    } else {
      ctx->scratch_a.resize(static_cast<size_t>(m_group) * a_row_bytes);
      ctx->scratch_c.resize(static_cast<size_t>(m_group) * static_cast<size_t>(n_dim));
      for (uint32_t r = 0; r < m_group; ++r) {
        const auto [t, s] = refs[r];
        const int64_t s1 = (src1->ne[1] == 1) ? 0 : s;
        const auto* a_ptr =
            static_cast<const uint8_t*>(src1->data) + t * src1->nb[2] + s1 * src1->nb[1];
        std::memcpy(ctx->scratch_a.data() + static_cast<size_t>(r) * a_row_bytes, a_ptr, a_row_bytes);
      }
      if (!run_one_matmul(ctx, abi, w_ptr, w_dtype, src0->nb[1], ctx->scratch_a.data(), a_dtype,
                          a_row_bytes, ctx->scratch_c.data(),
                          static_cast<size_t>(n_dim) * sizeof(float), m_group, n_dim, k_dim)) {
        return false;
      }
      for (uint32_t r = 0; r < m_group; ++r) {
        const auto [t, s] = refs[r];
        auto* c_ptr = static_cast<uint8_t*>(dst->data) + t * dst->nb[2] + s * dst->nb[1];
        std::memcpy(c_ptr, ctx->scratch_c.data() + static_cast<size_t>(r) * n_dim,
                    static_cast<size_t>(n_dim) * sizeof(float));
      }
    }
  }
  return true;
}

/* ggml_backend_i implementation */
const char* fs_backend_get_name(ggml_backend_t /*backend*/) { return "FreeSched_SME2"; }

void fs_backend_free(ggml_backend_t backend) {
  auto* ctx = static_cast<FreeSchedBackendContext*>(backend->context);
  delete ctx;
  delete backend;
}

enum ggml_status fs_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph* cgraph) {
  auto* ctx = static_cast<FreeSchedBackendContext*>(backend->context);
  g_sme2_active.store(1, std::memory_order_relaxed);
  for (int i = 0; i < cgraph->n_nodes; ++i) {
    struct ggml_tensor* node = cgraph->nodes[i];
    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
      continue;
    }
    switch (node->op) {
      case GGML_OP_MUL_MAT:
        if (!compute_mul_mat(ctx, node)) return GGML_STATUS_FAILED;
        break;
      case GGML_OP_MUL_MAT_ID:
        if (!compute_mul_mat_id(ctx, node)) return GGML_STATUS_FAILED;
        break;
      case GGML_OP_NONE:
      case GGML_OP_RESHAPE:
      case GGML_OP_VIEW:
      case GGML_OP_PERMUTE:
      case GGML_OP_TRANSPOSE:
        break;
      default:
        return GGML_STATUS_FAILED;
    }
  }
  return GGML_STATUS_SUCCESS;
}

ggml_guid_t fs_backend_guid() {
  static ggml_guid guid = {0x46, 0x53, 0x53, 0x4d, 0x45, 0x32, 0x56, 0x31,
                           0x91, 0x4a, 0x2c, 0x7e, 0x0b, 0x33, 0x6d, 0x11};
  return &guid;
}

void fs_backend_set_n_threads(ggml_backend_t backend, int n_threads) {
  if (!backend || !ggml_guid_matches(backend->guid, fs_backend_guid())) return;
  auto* ctx = static_cast<FreeSchedBackendContext*>(backend->context);
  if (ctx) {
    ctx->n_threads = n_threads > 0 ? n_threads : 1;
  }
}

struct ggml_backend_i g_backend_i = {
    /* .get_name            = */ fs_backend_get_name,
    /* .free                = */ fs_backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ fs_backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

/* ggml_backend_device_i implementation */
const char* fs_dev_get_name(ggml_backend_dev_t /*dev*/) { return "FreeSched_SME2"; }
const char* fs_dev_get_description(ggml_backend_dev_t /*dev*/) {
  return "FreeSched ARMv9.2 SME2 (1T F16-FMOPA prefill + MT SMLAL decode)";
}
void fs_dev_get_memory(ggml_backend_dev_t /*dev*/, size_t* free_b, size_t* total_b) {
  *free_b = 0;
  *total_b = 0;
}
enum ggml_backend_dev_type fs_dev_get_type(ggml_backend_dev_t /*dev*/) {
  return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}
void fs_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props* props) {
  props->name = fs_dev_get_name(dev);
  props->description = fs_dev_get_description(dev);
  props->type = fs_dev_get_type(dev);
  fs_dev_get_memory(dev, &props->memory_free, &props->memory_total);
  props->caps = {
      /* .async                 = */ false,
      /* .host_buffer           = */ false,
      /* .buffer_from_host_ptr  = */ true,
      /* .events                = */ false,
      /* .mmap_support          = */ true,
      /* .fast_async_host_input = */ false,
  };
}

ggml_backend_reg_t ggml_backend_freesched_reg();

ggml_backend_t fs_dev_init_backend(ggml_backend_dev_t dev, const char* /*params*/) {
  auto* ctx = new FreeSchedBackendContext();
  return new ggml_backend{
      /* .guid    = */ fs_backend_guid(),
      /* .iface   = */ g_backend_i,
      /* .device  = */ dev,
      /* .context = */ ctx,
  };
}

ggml_backend_buffer_type_t fs_dev_get_buffer_type(ggml_backend_dev_t /*dev*/) {
  return ggml_backend_cpu_buffer_type();
}

ggml_backend_buffer_t fs_dev_buffer_from_host_ptr(ggml_backend_dev_t /*dev*/,
                                                  void* ptr,
                                                  size_t size,
                                                  size_t /*max_tensor_size*/) {
  return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

bool fs_dev_supports_op(ggml_backend_dev_t /*dev*/, const struct ggml_tensor* op) {
  const Sme2Abi& abi = get_abi();
  if (!abi.sme2_available || !op) return false;
  if (ggml_get_src_scale(op, 0) != nullptr) return false;

  switch (op->op) {
    case GGML_OP_NONE:
    case GGML_OP_RESHAPE:
    case GGML_OP_VIEW:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
      return true;

    case GGML_OP_MUL_MAT: {
      const struct ggml_tensor* src0 = op->src[0];
      const struct ggml_tensor* src1 = op->src[1];
      if (!src0 || !src1) return false;
      if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) return false;
      if (op->type != GGML_TYPE_F32) return false;
      int32_t w_dtype = 0;
      int32_t a_dtype = 0;
      if (!ggml_type_to_fs_weight_dtype(src0->type, &w_dtype) ||
          !ggml_type_to_fs_act_dtype(src1->type, &a_dtype)) {
        return false;
      }
      if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) return false;
      if (src0->nb[0] != ggml_type_size(src0->type) ||
          src1->nb[0] != ggml_type_size(src1->type) ||
          op->nb[0] != sizeof(float)) {
        return false;
      }
      if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src1->ne[1] <= 0) return false;
      const uint32_t k_dim = static_cast<uint32_t>(src0->ne[0]);
      const uint32_t n_dim = static_cast<uint32_t>(src0->ne[1]);
      const uint32_t m_probe = static_cast<uint32_t>(src1->ne[1] > 1 ? src1->ne[1] : 2);
      return abi.supports(kFsPrivSme2AbiV1, w_dtype, m_probe, n_dim, k_dim,
                          kFsPrivSme2FlagFastF16) == 1;
    }

    case GGML_OP_MUL_MAT_ID: {
      const struct ggml_tensor* src0 = op->src[0];
      const struct ggml_tensor* src1 = op->src[1];
      const struct ggml_tensor* ids = op->src[2];
      if (!src0 || !src1 || !ids) return false;
      if (op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
      int32_t w_dtype = 0;
      int32_t a_dtype = 0;
      if (!ggml_type_to_fs_weight_dtype(src0->type, &w_dtype) ||
          !ggml_type_to_fs_act_dtype(src1->type, &a_dtype)) {
        return false;
      }
      if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) return false;
      if (src0->nb[0] != ggml_type_size(src0->type) ||
          src1->nb[0] != ggml_type_size(src1->type) ||
          op->nb[0] != sizeof(float)) {
        return false;
      }
      if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] != 1) {
        return false;
      }
      const uint32_t k_dim = static_cast<uint32_t>(src0->ne[0]);
      const uint32_t n_dim = static_cast<uint32_t>(src0->ne[1]);
      return abi.supports(kFsPrivSme2AbiV1, w_dtype, 2u, n_dim, k_dim,
                          kFsPrivSme2FlagFastF16) == 1;
    }

    default:
      return false;
  }
}

bool fs_dev_supports_buft(ggml_backend_dev_t /*dev*/, ggml_backend_buffer_type_t buft) {
  return ggml_backend_buft_is_host(buft);
}

bool fs_dev_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor* op) {
  if (!op) return false;
  if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) return false;
  return fs_dev_supports_op(dev, op);
}

const struct ggml_backend_device_i g_device_i = {
    /* .get_name             = */ fs_dev_get_name,
    /* .get_description      = */ fs_dev_get_description,
    /* .get_memory           = */ fs_dev_get_memory,
    /* .get_type             = */ fs_dev_get_type,
    /* .get_props            = */ fs_dev_get_props,
    /* .init_backend         = */ fs_dev_init_backend,
    /* .get_buffer_type      = */ fs_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ fs_dev_buffer_from_host_ptr,
    /* .supports_op          = */ fs_dev_supports_op,
    /* .supports_buft        = */ fs_dev_supports_buft,
    /* .offload_op           = */ fs_dev_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

const char* fs_reg_get_name(ggml_backend_reg_t /*reg*/) { return "FreeSched_SME2"; }

size_t fs_reg_get_device_count(ggml_backend_reg_t /*reg*/) {
  return get_abi().sme2_available ? 1u : 0u;
}

ggml_backend_dev_t fs_reg_get_device(ggml_backend_reg_t reg, size_t index) {
  if (index != 0u || !get_abi().sme2_available) return nullptr;
  static struct ggml_backend_device dev = {
      /* .iface   = */ g_device_i,
      /* .reg     = */ reg,
      /* .context = */ nullptr,
  };
  dev.reg = reg;
  return &dev;
}

void* fs_reg_get_proc_address(ggml_backend_reg_t /*reg*/, const char* name) {
  if (name && std::strcmp(name, "ggml_backend_set_n_threads") == 0) {
    return reinterpret_cast<void*>(fs_backend_set_n_threads);
  }
  return nullptr;
}

const struct ggml_backend_reg_i g_reg_i = {
    /* .get_name         = */ fs_reg_get_name,
    /* .get_device_count = */ fs_reg_get_device_count,
    /* .get_device       = */ fs_reg_get_device,
    /* .get_proc_address = */ fs_reg_get_proc_address,
};

ggml_backend_reg_t ggml_backend_freesched_reg() {
  static struct ggml_backend_reg reg = {
      /* .api_version = */ GGML_BACKEND_API_VERSION,
      /* .iface       = */ g_reg_i,
      /* .context     = */ nullptr,
  };
  return &reg;
}

}  // namespace

extern "C" {

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void) {
  return ggml_backend_freesched_reg();
}

GGML_BACKEND_API int fs_sme2_plugin_probe_available(void) {
  return get_abi().sme2_available ? 1 : 0;
}

GGML_BACKEND_API int fs_sme2_plugin_supports_weight_tensor(int ggml_type,
                                                          int64_t k_dim,
                                                          int64_t n_dim) {
  const Sme2Abi& abi = get_abi();
  if (!abi.sme2_available || k_dim <= 0 || n_dim <= 0) return 0;
  if (k_dim > UINT32_MAX || n_dim > UINT32_MAX) return 0;
  int32_t w_dtype = 0;
  if (!ggml_type_to_fs_weight_dtype(static_cast<enum ggml_type>(ggml_type), &w_dtype)) {
    return 0;
  }
  return abi.supports(kFsPrivSme2AbiV1, w_dtype, 2u,
                      static_cast<uint32_t>(n_dim),
                      static_cast<uint32_t>(k_dim),
                      kFsPrivSme2FlagFastF16) == 1
             ? 1
             : 0;
}

GGML_BACKEND_API void fs_sme2_plugin_set_decode_threads(int n_threads) {
  const int clamped = n_threads < 1 ? 1 : (n_threads > 8 ? 8 : n_threads);
  g_decode_threads.store(clamped, std::memory_order_relaxed);
}

GGML_BACKEND_API void fs_sme2_plugin_get_telemetry(fs_sme2_plugin_telemetry_t* out) {
  if (!out) return;
  const Sme2Abi& abi = get_abi();
  out->symbols_resolved = abi.symbols_resolved ? 1 : 0;
  out->sme2_available = abi.sme2_available ? 1 : 0;
  out->sme2_active = g_sme2_active.load(std::memory_order_relaxed);
  out->reserved = 0;
  out->prefill_dispatches = g_prefill_dispatches.load(std::memory_order_relaxed);
  out->decode_dispatches = g_decode_dispatches.load(std::memory_order_relaxed);
  out->direct_fallbacks = g_direct_fallbacks.load(std::memory_order_relaxed);
  out->packed_tensors = g_packed_tensors.load(std::memory_order_relaxed);
  out->packed_bytes = g_packed_bytes.load(std::memory_order_relaxed);
  out->evicted_bytes = g_evicted_bytes.load(std::memory_order_relaxed);
}

GGML_BACKEND_API void fs_sme2_plugin_reset_counters(void) {
  g_sme2_active.store(0, std::memory_order_relaxed);
  g_prefill_dispatches.store(0, std::memory_order_relaxed);
  g_decode_dispatches.store(0, std::memory_order_relaxed);
  g_direct_fallbacks.store(0, std::memory_order_relaxed);
}

GGML_BACKEND_API void fs_sme2_plugin_clear_cache(void) {
  std::lock_guard<std::mutex> lk(g_cache_mu);
  g_packed_cache.clear();
  g_packed_tensors.store(0, std::memory_order_relaxed);
  g_packed_bytes.store(0, std::memory_order_relaxed);
  g_evicted_bytes.store(0, std::memory_order_relaxed);
}

}  // extern "C"
