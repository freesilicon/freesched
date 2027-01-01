/*
 * FreeSched CPU_SME2 ggml-cpu extra_buffer_type (index 0 before CPU_REPACK).
 *
 * Eliminates ACCEL graph splits and competing worker threadpools by packing
 * Q4_K / Q6_K / Q4_0 weights directly into ggml_backend_buffer at load time and
 * dispatching MUL_MAT / MUL_MAT_ID directly on ggml-cpu's own threadpool threads
 * through libfreesched.so's frozen 6-symbol fs_priv_sme2_*_v1 ABI:
 *   - 1T SME2 F16->F32 FMOPA prefill (M >= 2) via fs_priv_sme2_mul_mat_packed_v1
 *   - Multi-thread ARMv8.6 USDOT / ARMv8.2 SDOT / NEON SMLAL decode (M == 1)
 *     via fs_priv_sme2_gemv_packed_slice_v1 using zero-barrier static partitioning:
 *       * balanced panel slices (slice_idx = ith, slice_count = nth) for dense MUL_MAT
 *       * strided whole-expert ownership for MoE MUL_MAT_ID when n_used >= nth
 *       * strictly disjoint output slices relying on ggml-cpu's per-node barrier
 *   - Safe MADV_DONTNEED eviction of read-only mmap'd GGUF source pages ONLY
 *     when explicitly authorized by an active LLAMA_LOAD_MODE_MMAP load AND
 *     confirmed read-only file-backed via live /proc/self/maps inspection
 *   - Clean nullptr return on non-SME2 hardware (e.g., Tensor G5) so CPU_REPACK
 *     and ARM64 NEON run unmodified with zero overhead.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ggml_freesched_sme2.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "traits.h"

#ifdef __ANDROID__
#  include <android/log.h>
#  define FS_SME2_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "FreeSchedSme2Buft", __VA_ARGS__)
#  define FS_SME2_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "FreeSchedSme2Buft", __VA_ARGS__)
#else
#  define FS_SME2_LOGI(...) ((void)0)
#  define FS_SME2_LOGE(...) ((void)0)
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

/* Frozen fs_priv_sme2_*_v1 ABI constants & POD argument layouts (matches include/freesched.h
 * and src/fs_internal.h byte-for-byte). */
constexpr uint32_t kFsPrivSme2AbiV1 = 1u;
constexpr uint32_t kFsPrivSme2FlagFastF16 = 1u << 2;
constexpr int32_t  kFsOk = 0;

/* fs_dtype_t values (frozen in include/freesched.h). */
constexpr int32_t kFsDtypeF32 = 0;
constexpr int32_t kFsDtypeF16 = 1;
constexpr int32_t kFsDtypeQ40 = 4;
constexpr int32_t kFsDtypeQ4K = 6;
constexpr int32_t kFsDtypeQ6K = 7;

constexpr size_t kPackAlignBytes = 64u;

struct FsPrivSme2PackWeightsV1Args {
  uint32_t    struct_size;
  uint32_t    abi_version;
  uint32_t    flags;
  uint32_t    reserved;
  const void* src0;
  int32_t     src0_dtype;
  size_t      src0_row_bytes;
  void*       dst;
  size_t      dst_bytes;
  uint32_t    n_dim;
  uint32_t    k_dim;
};

struct FsPrivSme2MulMatPackedV1Args {
  uint32_t    struct_size;
  uint32_t    abi_version;
  uint32_t    flags;
  uint32_t    reserved;
  const void* packed_src0;
  size_t      packed_src0_bytes;
  const void* src1;
  int32_t     src1_dtype;
  size_t      src1_row_bytes;
  void*       dst;
  int32_t     dst_dtype;
  size_t      dst_row_bytes;
  uint32_t    m_dim;
  uint32_t    n_dim;
  uint32_t    k_dim;
};

struct FsPrivSme2GemvPackedSliceV1Args {
  uint32_t    struct_size;
  uint32_t    abi_version;
  uint32_t    flags;
  uint32_t    reserved;
  const void* packed_src0;
  size_t      packed_src0_bytes;
  const void* src1;
  int32_t     src1_dtype;
  void*       dst;
  int32_t     dst_dtype;
  uint32_t    n_dim;
  uint32_t    k_dim;
  uint32_t    slice_idx;
  uint32_t    slice_count;
};

using FnSupportsV1 = int (*)(uint32_t abi_version, int32_t weight_dtype, uint32_t m_dim,
                             uint32_t n_dim, uint32_t k_dim, uint32_t flags);
using FnPackedSizeV1 = size_t (*)(uint32_t abi_version, int32_t weight_dtype, uint32_t n_dim,
                                  uint32_t k_dim, uint32_t flags);
using FnPackWeightsV1 = int32_t (*)(const FsPrivSme2PackWeightsV1Args* args);
using FnMulMatPackedV1 = int32_t (*)(const FsPrivSme2MulMatPackedV1Args* args);
using FnGemvPackedSliceV1 = int32_t (*)(const FsPrivSme2GemvPackedSliceV1Args* args);

struct Sme2Abi {
  void*               lib_handle = nullptr;
  FnSupportsV1        supports = nullptr;
  FnPackedSizeV1      packed_size = nullptr;
  FnPackWeightsV1     pack_weights = nullptr;
  FnMulMatPackedV1    mul_mat_packed = nullptr;
  FnGemvPackedSliceV1 gemv_packed_slice = nullptr;
  bool                symbols_resolved = false;
  bool                sme2_available = false;

  Sme2Abi() {
    lib_handle = dlopen("libfreesched.so", RTLD_NOW | RTLD_LOCAL);
    void* lookup = lib_handle ? lib_handle : RTLD_DEFAULT;

    supports = reinterpret_cast<FnSupportsV1>(dlsym(lookup, "fs_priv_sme2_supports_v1"));
    packed_size = reinterpret_cast<FnPackedSizeV1>(dlsym(lookup, "fs_priv_sme2_packed_size_v1"));
    pack_weights = reinterpret_cast<FnPackWeightsV1>(dlsym(lookup, "fs_priv_sme2_pack_weights_v1"));
    mul_mat_packed =
        reinterpret_cast<FnMulMatPackedV1>(dlsym(lookup, "fs_priv_sme2_mul_mat_packed_v1"));
    gemv_packed_slice =
        reinterpret_cast<FnGemvPackedSliceV1>(dlsym(lookup, "fs_priv_sme2_gemv_packed_slice_v1"));

    symbols_resolved = (supports && packed_size && pack_weights && mul_mat_packed &&
                        gemv_packed_slice);
    if (symbols_resolved) {
      const int sup = supports(kFsPrivSme2AbiV1, kFsDtypeQ4K, 2u, 256u, 256u,
                               kFsPrivSme2FlagFastF16);
      sme2_available = (sup == 1);
      FS_SME2_LOGI("libfreesched.so SME2 ABI resolved (sme2_available=%d)",
                   sme2_available ? 1 : 0);
    } else {
      FS_SME2_LOGI("libfreesched.so SME2 ABI unavailable (dlopen=%p); NEON fallback active",
                   lib_handle);
    }
  }
};

const Sme2Abi& get_abi() {
  static const Sme2Abi abi;
  return abi;
}

/* Telemetry counters (process-scoped, cleared on model unload / reset). */
std::atomic<int32_t>  g_sme2_active{0};
std::atomic<uint64_t> g_prefill_dispatches{0};
std::atomic<uint64_t> g_decode_dispatches{0};
std::atomic<uint64_t> g_direct_fallbacks{0};
std::atomic<uint64_t> g_packed_tensors{0};
std::atomic<uint64_t> g_packed_bytes{0};
std::atomic<uint64_t> g_evicted_bytes{0};

/* Explicit immutable-mmap provenance gate set by llamacpp_jni ONLY during LLAMA_LOAD_MODE_MMAP. */
std::atomic<int32_t> g_mmap_evict_allowed{0};

inline size_t align_up_size(size_t val, size_t align) {
  return (val + (align - 1u)) & ~(align - 1u);
}

bool ggml_type_to_fs_weight_dtype(enum ggml_type t, int32_t* out) {
  switch (t) {
    case GGML_TYPE_Q4_K:
      *out = kFsDtypeQ4K;
      return true;
    case GGML_TYPE_Q6_K:
      *out = kFsDtypeQ6K;
      return true;
    case GGML_TYPE_Q4_0:
      *out = kFsDtypeQ40;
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

/* Roundtable D13 #6: exclude embeddings (including tied embeddings) and output heads
 * (including aliased/renamed heads) while preserving all blk.*.attn_output.weight layers. */
bool is_excluded_weight_name(const char* name) {
  if (!name || name[0] == '\0') return false;
  if (std::strstr(name, "embd") != nullptr) return true;
  if (std::strcmp(name, "output.weight") == 0) return true;
  if (std::strcmp(name, "lm_head.weight") == 0) return true;
  if (std::strncmp(name, "output_", 7) == 0 && std::strstr(name, ".weight") != nullptr) {
    return true;
  }
  const size_t len = std::strlen(name);
  if (len >= 14u && std::strcmp(name + len - 14u, ".output.weight") == 0) return true;
  if (len >= 15u && std::strcmp(name + len - 15u, ".lm_head.weight") == 0) return true;
  return false;
}

/* Inspect live /proc/self/maps directly (no process-lifetime snapshot) and require explicit
 * immutable-mmap provenance from the model loader before calling madvise(MADV_DONTNEED). */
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

void maybe_evict_mmap_source(const void* data, size_t byte_len) {
  if (g_mmap_evict_allowed.load(std::memory_order_acquire) == 0) return;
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

/* Convert a single BF16 activation row to F32 (rare fallback if a model forces BF16 src1). */
inline void widen_bf16_row_to_f32(const void* src_row, float* dst_row, uint32_t k_dim) {
  const auto* in = static_cast<const uint16_t*>(src_row);
  for (uint32_t i = 0; i < k_dim; ++i) {
    const uint32_t bits = static_cast<uint32_t>(in[i]) << 16u;
    std::memcpy(&dst_row[i], &bits, sizeof(float));
  }
}

struct PackedExpertLayout {
  int32_t  w_dtype = 0;
  uint32_t n_dim = 0;
  uint32_t k_dim = 0;
  size_t   packed_one_bytes = 0;
  size_t   expert_stride_bytes = 0;
};

bool compute_packed_expert_layout(const Sme2Abi& abi,
                                  const struct ggml_tensor* t,
                                  PackedExpertLayout* out) {
  if (!abi.sme2_available || !t || !out) return false;
  if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] != 1) return false;
  if (t->ne[0] > UINT32_MAX || t->ne[1] > UINT32_MAX) return false;
  int32_t w_dtype = 0;
  if (!ggml_type_to_fs_weight_dtype(t->type, &w_dtype)) return false;
  const uint32_t k_dim = static_cast<uint32_t>(t->ne[0]);
  const uint32_t n_dim = static_cast<uint32_t>(t->ne[1]);

  /* Lock-free thread-local shape cache: an LLM graph reuses ~6 distinct (dtype, n, k) shapes
   * across hundreds of ops per token, avoiding repeated ABI support/size queries on hot decode. */
  struct LayoutCacheEntry {
    int32_t  w_dtype = 0;
    uint32_t n_dim = 0;
    uint32_t k_dim = 0;
    bool     valid = false;
    bool     supported = false;
    size_t   packed_one_bytes = 0;
    size_t   expert_stride_bytes = 0;
  };
  constexpr size_t kCacheSize = 32u;
  thread_local LayoutCacheEntry cache[kCacheSize];
  const size_t slot =
      ((static_cast<size_t>(w_dtype) * 2654435761u) ^
       (static_cast<size_t>(n_dim) * 40503u) ^
       (static_cast<size_t>(k_dim) * 12289u)) &
      (kCacheSize - 1u);
  LayoutCacheEntry& entry = cache[slot];
  if (entry.valid && entry.w_dtype == w_dtype && entry.n_dim == n_dim && entry.k_dim == k_dim) {
    if (!entry.supported) return false;
    out->w_dtype = w_dtype;
    out->n_dim = n_dim;
    out->k_dim = k_dim;
    out->packed_one_bytes = entry.packed_one_bytes;
    out->expert_stride_bytes = entry.expert_stride_bytes;
    return true;
  }

  bool ok = false;
  size_t packed_one = 0u;
  size_t stride = 0u;
  if (abi.supports(kFsPrivSme2AbiV1, w_dtype, 2u, n_dim, k_dim, kFsPrivSme2FlagFastF16) == 1) {
    packed_one = abi.packed_size(kFsPrivSme2AbiV1, w_dtype, n_dim, k_dim, kFsPrivSme2FlagFastF16);
    if (packed_one != 0u) {
      stride = align_up_size(packed_one, kPackAlignBytes);
      if (stride >= packed_one) {
        ok = true;
      }
    }
  }
  entry.w_dtype = w_dtype;
  entry.n_dim = n_dim;
  entry.k_dim = k_dim;
  entry.valid = true;
  entry.supported = ok;
  entry.packed_one_bytes = packed_one;
  entry.expert_stride_bytes = stride;
  if (!ok) return false;

  out->w_dtype = w_dtype;
  out->n_dim = n_dim;
  out->k_dim = k_dim;
  out->packed_one_bytes = packed_one;
  out->expert_stride_bytes = stride;
  return true;
}

/* Zero-barrier lock-free alternating-slot work-stealing state keyed by ggml_threadpool*.
 * Safe because ggml-cpu executes ggml_barrier(tp) after every node (and at graph end),
 * and abort_callback only stops execution at node_n + 1 after the barrier. The nth-th
 * thread finishing slot s resets the inactive slot (s ^ 1) and publishes cur_slot = s ^ 1
 * with release semantics; the next op's acquire load observes clean {0, 0} with zero extra
 * barrier and zero mutex on the hot path (thread_local cache). */
struct DynPoolSlot {
  alignas(64) std::atomic<uint32_t> next_chunk{0u};
  alignas(64) std::atomic<uint32_t> done_count{0u};
};

struct DynPoolState {
  alignas(64) std::atomic<uint32_t> cur_slot{0u};
  DynPoolSlot slots[2];
};

constexpr size_t kMaxDynPools = 32u;

struct DynPoolTable {
  std::mutex   mu;
  uintptr_t    keys[kMaxDynPools] = {};
  DynPoolState states[kMaxDynPools];
  size_t       count = 0u;
};

DynPoolState* get_dyn_pool_state(uintptr_t tp_key) {
  if (tp_key == 0u) return nullptr;
  thread_local uintptr_t     tl_tp_key = 0u;
  thread_local DynPoolState* tl_dyn_state = nullptr;
  if (tl_tp_key == tp_key && tl_dyn_state != nullptr) {
    return tl_dyn_state;
  }
  static DynPoolTable table;
  std::lock_guard<std::mutex> lock(table.mu);
  for (size_t i = 0u; i < table.count; ++i) {
    if (table.keys[i] == tp_key) {
      tl_tp_key = tp_key;
      tl_dyn_state = &table.states[i];
      return tl_dyn_state;
    }
  }
  if (table.count >= kMaxDynPools) {
    return nullptr;
  }
  const size_t idx = table.count++;
  table.keys[idx] = tp_key;
  tl_tp_key = tp_key;
  tl_dyn_state = &table.states[idx];
  return tl_dyn_state;
}

class FreeSchedTensorTraits final : public ggml::cpu::tensor_traits {
 public:
  bool work_size(int /*n_threads*/, const struct ggml_tensor* /*op*/, size_t& size) override {
    size = 0u;
    return true;
  }

  bool compute_forward(struct ggml_compute_params* params, struct ggml_tensor* op) override {
    if (!params || !op) return false;
    if (op->op == GGML_OP_MUL_MAT) {
      return compute_mul_mat(params, op);
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
      return compute_mul_mat_id(params, op);
    }
    return false;
  }

 private:
  static bool compute_mul_mat(struct ggml_compute_params* params, struct ggml_tensor* dst) {
    const Sme2Abi& abi = get_abi();
    const struct ggml_tensor* src0 = dst->src[0];
    const struct ggml_tensor* src1 = dst->src[1];
    PackedExpertLayout layout{};
    if (!compute_packed_expert_layout(abi, src0, &layout)) {
      GGML_ABORT("FreeSched CPU_SME2 compute_mul_mat on unsupported tensor %s", src0->name);
    }

    const int ith = params->ith;
    const int nth = params->nth > 0 ? params->nth : 1;
    const int64_t m_dim = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    if (m_dim <= 0 || ne12 <= 0 || ne13 <= 0) {
      return true;
    }

    int32_t a_dtype = kFsDtypeF32;
    const bool src1_is_bf16 = (src1->type == GGML_TYPE_BF16);
    if (!src1_is_bf16 && !ggml_type_to_fs_act_dtype(src1->type, &a_dtype)) {
      GGML_ABORT("FreeSched CPU_SME2 unsupported src1 dtype %d", static_cast<int>(src1->type));
    }
    const size_t a_elem_bytes = (a_dtype == kFsDtypeF16) ? sizeof(uint16_t) : sizeof(float);
    const size_t a_row_bytes = static_cast<size_t>(layout.k_dim) * a_elem_bytes;

    /* Hot decode path (M == 1): zero-barrier lock-free alternating-slot dynamic chunk
     * stealing across ggml-cpu's threadpool for wide dense single-batch MUL_MAT
     * (n_dim >= nth*512 && n_dim >= k_dim, n_chunks = 2*nth), balancing heterogeneous core
     * speeds without re-quantizing narrow/tall projections or adding an extra pre-op barrier.
     * Falls back cleanly to static panel partitioning (slice_idx = ith, slice_count = nth)
     * when batches > 1, nth == 1, narrow/tall shape, null threadpool, or pool table full. */
    if (m_dim == 1) {
      if (ith < 0 || ith >= nth) {
        return true;
      }
      const uint32_t batches = static_cast<uint32_t>(ne12 * ne13);

      thread_local std::vector<float> tl_bf16_row;
      if (src1_is_bf16 && tl_bf16_row.size() < layout.k_dim) {
        tl_bf16_row.resize(layout.k_dim);
      }

      DynPoolState* dyn_state = nullptr;
      if (batches == 1u && nth > 1 && params->threadpool != nullptr &&
          static_cast<uint64_t>(layout.n_dim) >= static_cast<uint64_t>(nth) * 512u &&
          layout.n_dim >= layout.k_dim) {
        dyn_state = get_dyn_pool_state(reinterpret_cast<uintptr_t>(params->threadpool));
      }

      if (dyn_state != nullptr) {
        const void* a_ptr = src1->data;
        if (src1_is_bf16) {
          widen_bf16_row_to_f32(a_ptr, tl_bf16_row.data(), layout.k_dim);
          a_ptr = tl_bf16_row.data();
        }
        void* c_ptr = dst->data;

        const uint32_t s = dyn_state->cur_slot.load(std::memory_order_acquire);
        DynPoolSlot&   slot = dyn_state->slots[s];
        const uint32_t n_chunks = static_cast<uint32_t>(nth) * 2u;

        FsPrivSme2GemvPackedSliceV1Args gargs{};
        gargs.struct_size = static_cast<uint32_t>(sizeof(gargs));
        gargs.abi_version = kFsPrivSme2AbiV1;
        gargs.flags = kFsPrivSme2FlagFastF16;
        gargs.packed_src0 = src0->data;
        gargs.packed_src0_bytes = layout.packed_one_bytes;
        gargs.src1 = a_ptr;
        gargs.dst = c_ptr;
        gargs.src1_dtype = a_dtype;
        gargs.dst_dtype = kFsDtypeF32;
        gargs.n_dim = layout.n_dim;
        gargs.k_dim = layout.k_dim;
        gargs.slice_count = n_chunks;

        for (;;) {
          const uint32_t chunk = slot.next_chunk.fetch_add(1u, std::memory_order_relaxed);
          if (chunk >= n_chunks) {
            break;
          }
          gargs.slice_idx = chunk;
          const int32_t rc = abi.gemv_packed_slice(&gargs);
          if (rc != kFsOk) {
            g_direct_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            GGML_ABORT("FreeSched CPU_SME2 gemv_packed_slice failed rc=%d", rc);
          }
        }

        if (slot.done_count.fetch_add(1u, std::memory_order_acq_rel) ==
            static_cast<uint32_t>(nth) - 1u) {
          const uint32_t ns = s ^ 1u;
          dyn_state->slots[ns].next_chunk.store(0u, std::memory_order_relaxed);
          dyn_state->slots[ns].done_count.store(0u, std::memory_order_relaxed);
          dyn_state->cur_slot.store(ns, std::memory_order_release);
        }
      } else {
        const uint32_t slice_count = static_cast<uint32_t>(nth);
        const uint32_t s_idx = static_cast<uint32_t>(ith);

        for (uint32_t b = 0u; b < batches; ++b) {
          const int64_t i2 = static_cast<int64_t>(b % static_cast<uint32_t>(ne12));
          const int64_t i3 = static_cast<int64_t>(b / static_cast<uint32_t>(ne12));

          const void* a_ptr = static_cast<const uint8_t*>(src1->data) +
                              static_cast<size_t>(i3) * src1->nb[3] +
                              static_cast<size_t>(i2) * src1->nb[2];
          if (src1_is_bf16) {
            widen_bf16_row_to_f32(a_ptr, tl_bf16_row.data(), layout.k_dim);
            a_ptr = tl_bf16_row.data();
          }
          void* c_ptr = static_cast<uint8_t*>(dst->data) +
                        static_cast<size_t>(i3) * dst->nb[3] +
                        static_cast<size_t>(i2) * dst->nb[2];

          FsPrivSme2GemvPackedSliceV1Args gargs{};
          gargs.struct_size = static_cast<uint32_t>(sizeof(gargs));
          gargs.abi_version = kFsPrivSme2AbiV1;
          gargs.flags = kFsPrivSme2FlagFastF16;
          gargs.packed_src0 = src0->data;
          gargs.packed_src0_bytes = layout.packed_one_bytes;
          gargs.src1 = a_ptr;
          gargs.dst = c_ptr;
          gargs.src1_dtype = a_dtype;
          gargs.dst_dtype = kFsDtypeF32;
          gargs.n_dim = layout.n_dim;
          gargs.k_dim = layout.k_dim;
          gargs.slice_idx = s_idx;
          gargs.slice_count = slice_count;

          const int32_t rc = abi.gemv_packed_slice(&gargs);
          if (rc != kFsOk) {
            g_direct_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            GGML_ABORT("FreeSched CPU_SME2 gemv_packed_slice failed rc=%d", rc);
          }
        }
      }

      if (ith == 0) {
        g_sme2_active.store(1, std::memory_order_relaxed);
        g_decode_dispatches.fetch_add(1u, std::memory_order_relaxed);
      }
      /* ggml-cpu.c executes ggml_barrier after every node (and mul_mat_scale has its own
       * barrier if dst->src[2] != nullptr); no redundant trailing barrier needed. */
      return true;
    }

    /* Prefill / batch path (M >= 2): 1T SME2 F16->F32 FMOPA on ith == 0 avoids SME2 ZA contention. */
    if (ith == 0) {
      const bool src1_contig = !src1_is_bf16 && (src1->nb[1] == a_row_bytes);
      const size_t c_row_bytes = static_cast<size_t>(layout.n_dim) * sizeof(float);
      const bool dst_contig = (dst->nb[1] == c_row_bytes);
      thread_local std::vector<uint8_t> tl_a;
      thread_local std::vector<float> tl_c;

      for (int64_t i3 = 0; i3 < ne13; ++i3) {
        for (int64_t i2 = 0; i2 < ne12; ++i2) {
          const auto* a_plane = static_cast<const uint8_t*>(src1->data) +
                                static_cast<size_t>(i3) * src1->nb[3] +
                                static_cast<size_t>(i2) * src1->nb[2];
          auto* c_plane = static_cast<uint8_t*>(dst->data) +
                          static_cast<size_t>(i3) * dst->nb[3] +
                          static_cast<size_t>(i2) * dst->nb[2];

          const void* a_in = a_plane;
          if (!src1_contig) {
            tl_a.resize(static_cast<size_t>(m_dim) * a_row_bytes);
            for (int64_t r = 0; r < m_dim; ++r) {
              const uint8_t* row_src = a_plane + static_cast<size_t>(r) * src1->nb[1];
              if (src1_is_bf16) {
                widen_bf16_row_to_f32(
                    row_src,
                    reinterpret_cast<float*>(tl_a.data() + static_cast<size_t>(r) * a_row_bytes),
                    layout.k_dim);
              } else {
                std::memcpy(tl_a.data() + static_cast<size_t>(r) * a_row_bytes,
                            row_src, a_row_bytes);
              }
            }
            a_in = tl_a.data();
          }

          void* c_out = c_plane;
          if (!dst_contig) {
            tl_c.resize(static_cast<size_t>(m_dim) * static_cast<size_t>(layout.n_dim));
            c_out = tl_c.data();
          }

          FsPrivSme2MulMatPackedV1Args pargs{};
          pargs.struct_size = static_cast<uint32_t>(sizeof(pargs));
          pargs.abi_version = kFsPrivSme2AbiV1;
          pargs.flags = kFsPrivSme2FlagFastF16;
          pargs.packed_src0 = src0->data;
          pargs.packed_src0_bytes = layout.packed_one_bytes;
          pargs.src1 = a_in;
          pargs.src1_dtype = a_dtype;
          pargs.src1_row_bytes = a_row_bytes;
          pargs.dst = c_out;
          pargs.dst_dtype = kFsDtypeF32;
          pargs.dst_row_bytes = c_row_bytes;
          pargs.m_dim = static_cast<uint32_t>(m_dim);
          pargs.n_dim = layout.n_dim;
          pargs.k_dim = layout.k_dim;

          const int32_t rc = abi.mul_mat_packed(&pargs);
          if (rc != kFsOk) {
            g_direct_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            GGML_ABORT("FreeSched CPU_SME2 mul_mat_packed failed rc=%d", rc);
          }

          if (!dst_contig) {
            for (int64_t r = 0; r < m_dim; ++r) {
              std::memcpy(c_plane + static_cast<size_t>(r) * dst->nb[1],
                          tl_c.data() + static_cast<size_t>(r) * static_cast<size_t>(layout.n_dim),
                          c_row_bytes);
            }
          }
        }
      }
      g_sme2_active.store(1, std::memory_order_relaxed);
      g_prefill_dispatches.fetch_add(1u, std::memory_order_relaxed);
    }
    return true;
  }

  static bool compute_mul_mat_id(struct ggml_compute_params* params, struct ggml_tensor* dst) {
    const Sme2Abi& abi = get_abi();
    const struct ggml_tensor* src0 = dst->src[0];
    const struct ggml_tensor* src1 = dst->src[1];
    const struct ggml_tensor* ids = dst->src[2];
    PackedExpertLayout layout{};
    if (!ids || !compute_packed_expert_layout(abi, src0, &layout)) {
      GGML_ABORT("FreeSched CPU_SME2 compute_mul_mat_id on unsupported tensor %s", src0->name);
    }

    const int ith = params->ith;
    const int nth = params->nth > 0 ? params->nth : 1;
    const int64_t n_experts = src0->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    if (n_used <= 0 || n_tokens <= 0 || src1->ne[1] <= 0) {
      return true;
    }

    int32_t a_dtype = kFsDtypeF32;
    const bool src1_is_bf16 = (src1->type == GGML_TYPE_BF16);
    if (!src1_is_bf16 && !ggml_type_to_fs_act_dtype(src1->type, &a_dtype)) {
      GGML_ABORT("FreeSched CPU_SME2 unsupported MUL_MAT_ID src1 dtype %d",
                 static_cast<int>(src1->type));
    }
    const size_t a_elem_bytes = (a_dtype == kFsDtypeF16) ? sizeof(uint16_t) : sizeof(float);
    const size_t a_row_bytes = static_cast<size_t>(layout.k_dim) * a_elem_bytes;
    const size_t c_row_bytes = static_cast<size_t>(layout.n_dim) * sizeof(float);

    const auto* src0_base = static_cast<const uint8_t*>(src0->data);
    const auto* src1_base = static_cast<const uint8_t*>(src1->data);
    const auto* ids_base = static_cast<const uint8_t*>(ids->data);
    auto* dst_base = static_cast<uint8_t*>(dst->data);

    /* MoE decode path (n_tokens == 1): zero-barrier static partitioning across ggml-cpu threads.
     *   - When n_used >= nth: strided whole-expert ownership (s = ith, ith + nth, ...) so each
     *     expert runs slice_idx=0, slice_count=1 and disjoint dst rows never require a pre-barrier.
     *   - When n_used < nth: static balanced column slicing (slice_idx = ith, slice_count = nth)
     *     across every active expert slot with zero pre-op barrier. */
    if (n_tokens == 1) {
      if (ith < 0 || ith >= nth) {
        return true;
      }
      thread_local std::vector<float> tl_bf16_row;
      if (src1_is_bf16 && tl_bf16_row.size() < layout.k_dim) {
        tl_bf16_row.resize(layout.k_dim);
      }

      if (n_used >= nth && nth > 1) {
        for (int64_t s = static_cast<int64_t>(ith); s < n_used; s += static_cast<int64_t>(nth)) {
          const int32_t expert =
              *reinterpret_cast<const int32_t*>(ids_base + static_cast<size_t>(s) * ids->nb[0]);
          uint8_t* c_ptr = dst_base + static_cast<size_t>(s) * dst->nb[1];
          if (expert < 0 || static_cast<int64_t>(expert) >= n_experts) {
            std::memset(c_ptr, 0, c_row_bytes);
          } else {
            const int64_t s1 = s % src1->ne[1];
            const void* a_ptr = src1_base + static_cast<size_t>(s1) * src1->nb[1];
            if (src1_is_bf16) {
              widen_bf16_row_to_f32(a_ptr, tl_bf16_row.data(), layout.k_dim);
              a_ptr = tl_bf16_row.data();
            }
            const void* w_ptr = src0_base + static_cast<size_t>(expert) * layout.expert_stride_bytes;

            FsPrivSme2GemvPackedSliceV1Args gargs{};
            gargs.struct_size = static_cast<uint32_t>(sizeof(gargs));
            gargs.abi_version = kFsPrivSme2AbiV1;
            gargs.flags = kFsPrivSme2FlagFastF16;
            gargs.packed_src0 = w_ptr;
            gargs.packed_src0_bytes = layout.packed_one_bytes;
            gargs.src1 = a_ptr;
            gargs.dst = c_ptr;
            gargs.src1_dtype = a_dtype;
            gargs.dst_dtype = kFsDtypeF32;
            gargs.n_dim = layout.n_dim;
            gargs.k_dim = layout.k_dim;
            gargs.slice_idx = 0u;
            gargs.slice_count = 1u;

            const int32_t rc = abi.gemv_packed_slice(&gargs);
            if (rc != kFsOk) {
              g_direct_fallbacks.fetch_add(1u, std::memory_order_relaxed);
              GGML_ABORT("FreeSched CPU_SME2 MoE gemv_packed_slice failed rc=%d", rc);
            }
          }
        }
      } else {
        const uint32_t slice_count = static_cast<uint32_t>(nth);
        const uint32_t s_idx = static_cast<uint32_t>(ith);
        for (int64_t s = 0; s < n_used; ++s) {
          const int32_t expert =
              *reinterpret_cast<const int32_t*>(ids_base + static_cast<size_t>(s) * ids->nb[0]);
          uint8_t* c_ptr = dst_base + static_cast<size_t>(s) * dst->nb[1];
          if (expert < 0 || static_cast<int64_t>(expert) >= n_experts) {
            /* Only slice 0 zeroes an invalid/unrouted expert slot so slices never race. */
            if (s_idx == 0u) {
              std::memset(c_ptr, 0, c_row_bytes);
            }
          } else {
            const int64_t s1 = s % src1->ne[1];
            const void* a_ptr = src1_base + static_cast<size_t>(s1) * src1->nb[1];
            if (src1_is_bf16) {
              widen_bf16_row_to_f32(a_ptr, tl_bf16_row.data(), layout.k_dim);
              a_ptr = tl_bf16_row.data();
            }
            const void* w_ptr = src0_base + static_cast<size_t>(expert) * layout.expert_stride_bytes;

            FsPrivSme2GemvPackedSliceV1Args gargs{};
            gargs.struct_size = static_cast<uint32_t>(sizeof(gargs));
            gargs.abi_version = kFsPrivSme2AbiV1;
            gargs.flags = kFsPrivSme2FlagFastF16;
            gargs.packed_src0 = w_ptr;
            gargs.packed_src0_bytes = layout.packed_one_bytes;
            gargs.src1 = a_ptr;
            gargs.dst = c_ptr;
            gargs.src1_dtype = a_dtype;
            gargs.dst_dtype = kFsDtypeF32;
            gargs.n_dim = layout.n_dim;
            gargs.k_dim = layout.k_dim;
            gargs.slice_idx = s_idx;
            gargs.slice_count = slice_count;

            const int32_t rc = abi.gemv_packed_slice(&gargs);
            if (rc != kFsOk) {
              g_direct_fallbacks.fetch_add(1u, std::memory_order_relaxed);
              GGML_ABORT("FreeSched CPU_SME2 MoE sliced gemv failed rc=%d", rc);
            }
          }
        }
      }

      if (ith == 0) {
        g_sme2_active.store(1, std::memory_order_relaxed);
        g_decode_dispatches.fetch_add(1u, std::memory_order_relaxed);
      }
      return true;
    }

    /* MoE prefill path (n_tokens >= 2): group routed tokens per expert on ith == 0 and run
     * 1T SME2 F16->F32 FMOPA (or single-row GEMV when an expert receives 1 token). */
    if (ith == 0) {
      std::unordered_map<int32_t, std::vector<std::pair<int64_t, int64_t>>> groups;
      groups.reserve(static_cast<size_t>(n_experts < 64 ? n_experts : 64));
      for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
          const int32_t expert = *reinterpret_cast<const int32_t*>(
              ids_base + static_cast<size_t>(t) * ids->nb[1] + static_cast<size_t>(s) * ids->nb[0]);
          if (expert < 0 || static_cast<int64_t>(expert) >= n_experts) {
            std::memset(
                dst_base + static_cast<size_t>(t) * dst->nb[2] + static_cast<size_t>(s) * dst->nb[1],
                0, c_row_bytes);
            continue;
          }
          groups[expert].emplace_back(t, s);
        }
      }

      thread_local std::vector<uint8_t> tl_a;
      thread_local std::vector<float> tl_c;
      for (const auto& [expert, refs] : groups) {
        const void* w_ptr = src0_base + static_cast<size_t>(expert) * layout.expert_stride_bytes;
        const uint32_t m_group = static_cast<uint32_t>(refs.size());
        if (m_group == 1u) {
          const auto [t, s] = refs[0];
          const int64_t s1 = s % src1->ne[1];
          const void* a_ptr = src1_base + static_cast<size_t>(t) * src1->nb[2] +
                              static_cast<size_t>(s1) * src1->nb[1];
          if (src1_is_bf16) {
            tl_a.resize(a_row_bytes);
            widen_bf16_row_to_f32(a_ptr, reinterpret_cast<float*>(tl_a.data()), layout.k_dim);
            a_ptr = tl_a.data();
          }
          void* c_ptr = dst_base + static_cast<size_t>(t) * dst->nb[2] +
                        static_cast<size_t>(s) * dst->nb[1];

          FsPrivSme2GemvPackedSliceV1Args gargs{};
          gargs.struct_size = static_cast<uint32_t>(sizeof(gargs));
          gargs.abi_version = kFsPrivSme2AbiV1;
          gargs.flags = kFsPrivSme2FlagFastF16;
          gargs.packed_src0 = w_ptr;
          gargs.packed_src0_bytes = layout.packed_one_bytes;
          gargs.src1 = a_ptr;
          gargs.dst = c_ptr;
          gargs.src1_dtype = a_dtype;
          gargs.dst_dtype = kFsDtypeF32;
          gargs.n_dim = layout.n_dim;
          gargs.k_dim = layout.k_dim;
          gargs.slice_idx = 0u;
          gargs.slice_count = 1u;

          const int32_t rc = abi.gemv_packed_slice(&gargs);
          if (rc != kFsOk) {
            g_direct_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            GGML_ABORT("FreeSched CPU_SME2 MoE prefill gemv failed rc=%d", rc);
          }
        } else {
          tl_a.resize(static_cast<size_t>(m_group) * a_row_bytes);
          tl_c.resize(static_cast<size_t>(m_group) * static_cast<size_t>(layout.n_dim));
          for (uint32_t r = 0; r < m_group; ++r) {
            const auto [t, s] = refs[r];
            const int64_t s1 = s % src1->ne[1];
            const uint8_t* a_ptr = src1_base + static_cast<size_t>(t) * src1->nb[2] +
                                   static_cast<size_t>(s1) * src1->nb[1];
            if (src1_is_bf16) {
              widen_bf16_row_to_f32(
                  a_ptr,
                  reinterpret_cast<float*>(tl_a.data() + static_cast<size_t>(r) * a_row_bytes),
                  layout.k_dim);
            } else {
              std::memcpy(tl_a.data() + static_cast<size_t>(r) * a_row_bytes, a_ptr, a_row_bytes);
            }
          }

          FsPrivSme2MulMatPackedV1Args pargs{};
          pargs.struct_size = static_cast<uint32_t>(sizeof(pargs));
          pargs.abi_version = kFsPrivSme2AbiV1;
          pargs.flags = kFsPrivSme2FlagFastF16;
          pargs.packed_src0 = w_ptr;
          pargs.packed_src0_bytes = layout.packed_one_bytes;
          pargs.src1 = tl_a.data();
          pargs.src1_dtype = a_dtype;
          pargs.src1_row_bytes = a_row_bytes;
          pargs.dst = tl_c.data();
          pargs.dst_dtype = kFsDtypeF32;
          pargs.dst_row_bytes = c_row_bytes;
          pargs.m_dim = m_group;
          pargs.n_dim = layout.n_dim;
          pargs.k_dim = layout.k_dim;

          const int32_t rc = abi.mul_mat_packed(&pargs);
          if (rc != kFsOk) {
            g_direct_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            GGML_ABORT("FreeSched CPU_SME2 MoE prefill mul_mat failed rc=%d", rc);
          }

          for (uint32_t r = 0; r < m_group; ++r) {
            const auto [t, s] = refs[r];
            uint8_t* c_ptr = dst_base + static_cast<size_t>(t) * dst->nb[2] +
                             static_cast<size_t>(s) * dst->nb[1];
            std::memcpy(c_ptr,
                        tl_c.data() + static_cast<size_t>(r) * static_cast<size_t>(layout.n_dim),
                        c_row_bytes);
          }
        }
      }
      g_sme2_active.store(1, std::memory_order_relaxed);
      g_prefill_dispatches.fetch_add(1u, std::memory_order_relaxed);
    }
    return true;
  }
};

FreeSchedTensorTraits g_freesched_tensor_traits;

class FreeSchedExtraBufferType final : public ggml::cpu::extra_buffer_type {
 public:
  bool supports_op(ggml_backend_dev_t /*dev*/, const struct ggml_tensor* op) override {
    const Sme2Abi& abi = get_abi();
    if (!abi.sme2_available || !op) return false;
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) return false;
    if (op->type != GGML_TYPE_F32) return false;
    if (ggml_get_src_scale(op, 0) != nullptr) return false;

    const struct ggml_tensor* src0 = op->src[0];
    const struct ggml_tensor* src1 = op->src[1];
    if (!src0 || !src1) return false;
    if (!src0->buffer || !src0->buffer->buft || src0->buffer->buft->context != this) return false;
    if (src0->view_src != nullptr || !ggml_is_contiguous(src0)) return false;
    if (is_excluded_weight_name(src0->name)) return false;
    if (src1->buffer && !ggml_backend_buft_is_host(src1->buffer->buft)) return false;
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16 &&
        src1->type != GGML_TYPE_BF16) {
      return false;
    }
    const size_t expected_nb0 = (src1->type == GGML_TYPE_F32) ? sizeof(float) : sizeof(uint16_t);
    if (src1->nb[0] != expected_nb0) return false;

    if (op->op == GGML_OP_MUL_MAT) {
      if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) return false;
      if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    } else {
      const struct ggml_tensor* ids = op->src[2];
      if (!ids || ids->type != GGML_TYPE_I32) return false;
      if (src0->ne[2] < 1 || src0->ne[3] != 1) return false;
    }

    PackedExpertLayout layout{};
    return compute_packed_expert_layout(abi, src0, &layout);
  }

  ggml::cpu::tensor_traits* get_tensor_traits(const struct ggml_tensor* op) override {
    if (!op) return nullptr;
    if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) {
      const struct ggml_tensor* src0 = op->src[0];
      if (src0 && src0->buffer && src0->buffer->buft &&
          src0->buffer->buft->context == this) {
        return static_cast<ggml::cpu::tensor_traits*>(src0->extra);
      }
    }
    return nullptr;
  }
};

enum ggml_status fs_buffer_init_tensor(ggml_backend_buffer_t /*buffer*/,
                                       struct ggml_tensor* tensor) {
  if (tensor) {
    tensor->extra = static_cast<void*>(&g_freesched_tensor_traits);
  }
  return GGML_STATUS_SUCCESS;
}

void fs_buffer_set_tensor(ggml_backend_buffer_t /*buffer*/,
                          struct ggml_tensor* tensor,
                          const void* data,
                          size_t offset,
                          size_t size) {
  GGML_ASSERT(tensor != nullptr);
  GGML_ASSERT(data != nullptr);
  GGML_ASSERT(offset == 0u);
  GGML_ASSERT(size == ggml_nbytes(tensor));

  const Sme2Abi& abi = get_abi();
  PackedExpertLayout layout{};
  if (!compute_packed_expert_layout(abi, tensor, &layout)) {
    GGML_ABORT("FreeSched CPU_SME2 set_tensor on unsupported tensor %s", tensor->name);
  }

  const int64_t n_experts = tensor->ne[2];
  const size_t raw_expert_bytes =
      static_cast<size_t>(tensor->nb[1]) * static_cast<size_t>(tensor->ne[1]);
  const auto* src_bytes = static_cast<const uint8_t*>(data);
  auto* dst_bytes = static_cast<uint8_t*>(tensor->data);
  GGML_ASSERT(dst_bytes != nullptr);
  GGML_ASSERT((reinterpret_cast<uintptr_t>(dst_bytes) % kPackAlignBytes) == 0u);

  bool all_packed = true;
  for (int64_t e = 0; e < n_experts; ++e) {
    FsPrivSme2PackWeightsV1Args pargs{};
    pargs.struct_size = static_cast<uint32_t>(sizeof(pargs));
    pargs.abi_version = kFsPrivSme2AbiV1;
    pargs.flags = kFsPrivSme2FlagFastF16;
    pargs.src0 = src_bytes + static_cast<size_t>(e) * raw_expert_bytes;
    pargs.src0_dtype = layout.w_dtype;
    pargs.src0_row_bytes = tensor->nb[1];
    pargs.dst = dst_bytes + static_cast<size_t>(e) * layout.expert_stride_bytes;
    pargs.dst_bytes = layout.packed_one_bytes;
    pargs.n_dim = layout.n_dim;
    pargs.k_dim = layout.k_dim;

    const int32_t rc = abi.pack_weights(&pargs);
    if (rc != kFsOk) {
      FS_SME2_LOGI("pack_weights declined rc=%d tensor=%s expert=%lld; falling back to raw CPU",
                   rc, tensor->name, static_cast<long long>(e));
      all_packed = false;
      break;
    }
  }

  if (!all_packed) {
    /* Fall back cleanly to raw GGUF bytes + ggml-cpu default matmul (extra == nullptr). */
    std::memcpy(dst_bytes, src_bytes, size);
    tensor->extra = nullptr;
    g_direct_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    return;
  }

  /* Restore traits pointer if an earlier declined set_tensor cleared it. */
  tensor->extra = static_cast<void*>(&g_freesched_tensor_traits);
  g_packed_tensors.fetch_add(1u, std::memory_order_relaxed);
  g_packed_bytes.fetch_add(static_cast<size_t>(n_experts) * layout.expert_stride_bytes,
                           std::memory_order_relaxed);
  maybe_evict_mmap_source(data, size);
}

const char* fs_buft_get_name(ggml_backend_buffer_type_t /*buft*/) {
  return "CPU_FREESCHED_SME2";
}

ggml_backend_buffer_t fs_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
  ggml_backend_buffer_t buffer =
      ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
  if (!buffer) return nullptr;
  buffer->buft = buft;
  buffer->iface.init_tensor = fs_buffer_init_tensor;
  buffer->iface.set_tensor = fs_buffer_set_tensor;
  buffer->iface.get_tensor = nullptr;
  buffer->iface.cpy_tensor = nullptr;
  return buffer;
}

size_t fs_buft_get_alignment(ggml_backend_buffer_type_t /*buft*/) {
  return kPackAlignBytes;
}

size_t fs_buft_get_alloc_size(ggml_backend_buffer_type_t /*buft*/,
                              const struct ggml_tensor* tensor) {
  if (!tensor) return 0u;
  const size_t raw_bytes = ggml_nbytes(tensor);
  const Sme2Abi& abi = get_abi();
  PackedExpertLayout layout{};
  if (!compute_packed_expert_layout(abi, tensor, &layout)) {
    return raw_bytes;
  }
  const size_t n_experts = static_cast<size_t>(tensor->ne[2]);
  if (n_experts > SIZE_MAX / layout.expert_stride_bytes) {
    return raw_bytes;
  }
  const size_t packed_total = n_experts * layout.expert_stride_bytes;
  return packed_total > raw_bytes ? packed_total : raw_bytes;
}

}  // namespace

ggml_backend_buffer_type_t ggml_backend_cpu_freesched_sme2_buffer_type(void);

ggml_backend_buffer_type_t ggml_backend_cpu_freesched_sme2_buffer_type(void) {
  if (!get_abi().sme2_available) {
    return nullptr;
  }
  static FreeSchedExtraBufferType ctx;
  static struct ggml_backend_buffer_type buft = {
      /* .iface = */ {
          /* .get_name         = */ fs_buft_get_name,
          /* .alloc_buffer     = */ fs_buft_alloc_buffer,
          /* .alloc_buffer_n   = */ nullptr,
          /* .get_alignment    = */ fs_buft_get_alignment,
          /* .get_max_size     = */ nullptr,
          /* .get_alloc_size   = */ fs_buft_get_alloc_size,
          /* .get_alloc_size_n = */ nullptr,
          /* .is_host          = */ nullptr,
      },
      /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
      /* .context = */ &ctx,
  };
  return &buft;
}

extern "C" {

int fs_sme2_plugin_probe_available(void) {
  return get_abi().sme2_available ? 1 : 0;
}

void fs_sme2_plugin_get_telemetry(fs_sme2_plugin_telemetry_t* out) {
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

void fs_sme2_plugin_reset_counters(void) {
  g_sme2_active.store(0, std::memory_order_relaxed);
  g_prefill_dispatches.store(0, std::memory_order_relaxed);
  g_decode_dispatches.store(0, std::memory_order_relaxed);
  g_direct_fallbacks.store(0, std::memory_order_relaxed);
}

void fs_sme2_plugin_clear_telemetry(void) {
  fs_sme2_plugin_reset_counters();
  g_packed_tensors.store(0, std::memory_order_relaxed);
  g_packed_bytes.store(0, std::memory_order_relaxed);
  g_evicted_bytes.store(0, std::memory_order_relaxed);
}

void fs_sme2_plugin_set_mmap_evict(int allowed) {
  g_mmap_evict_allowed.store(allowed ? 1 : 0, std::memory_order_release);
}

}  // extern "C"
