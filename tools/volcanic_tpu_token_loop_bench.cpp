/*
 * volcanic_tpu_token_loop_bench - Multi-Layer Pipelined Transformer Token Decode
 * Loop over Zero-Copy shared buffers: PowerVR Volcanic GPU <-> EdgeTPU with a
 * 3-arm inter-IP synchronization comparison (host_staged vs sync_file_poll vs r_iif).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Per decode token, L transformer blocks are chained:
 *
 *   Volcanic GPU   : A[l]  = W_attn[l] @ x                (attention output projection GEMV)
 *        -- fence (GPU -> TPU) --
 *   EdgeTPU        : Y[l]  = W_ffn_int8[l] @ A[l]          (INT8 FFN projection, raw accum)
 *        -- fence (TPU -> GPU) --
 *   Volcanic GPU   : x     = RMSNorm(Y[l] * Scale[l] + x) * Gamma[l]   (dequant + residual + norm)
 *
 * EdgeTPU stage backends (--tpu-backend, default auto):
 *   openbuenos : libopenbuenos W8A16 over pinned DMA-BUF IOVAs (Tensor G5 node).
 *   nnapi      : selected automatically when no Tensor G5 node opens (e.g. Tensor
 *                G6): one NNAPI TENSOR_QUANT8_ASYMM NHWC 1x1 CONV_2D per layer
 *                compiled for the google-edgetpu ACCELERATOR (same lowering as
 *                src/fs_android_ahb_nnapi.cpp). The GPU writes A[l] as uint8 and
 *                reads Y[l] as uint8 through FP32<->QUANT8 bridge shaders, so the
 *                GPU and the EdgeTPU share the exact same zero-copy tensors
 *                (AHardwareBuffer BLOB GPU_DATA_BUFFER, or the pinned DMA-BUF).
 *   cpu        : CPU emulation of the TPU stage (FP32 W8A16).
 *
 * All fs_iova_pool activations, weights and norm parameters are allocated,
 * uploaded and pinned BEFORE the hot loop; the hot loop runs with fs_context
 * hot-loop mode active so any dynamic pool map/unmap fails closed
 * (hot_loop_map_count == 0 && hot_loop_unmap_count == 0 is asserted for the
 * pool slots). External backend resources (NNAPI AHardwareBuffers, or
 * libopenbuenos packed weight caches) are prepared/pre-warmed across all L
 * layers before hot-loop entry, and iova_observation_scope reports what the
 * pool counters observe.
 *
 * Synchronization arms for each of the 2*L inter-IP handoffs per token:
 *   host_staged    : CPU blocks on the producer (vkWaitForFences / synchronous
 *                    NNAPI or libopenbuenos compute) and bounces every tensor
 *                    through host memory (2L host copies per token).
 *   sync_file_poll : zero-copy. Each asynchronous hop exports a sync_file
 *                    (Vulkan SYNC_FD semaphore / NNAPI output sync fence) that
 *                    a waiter thread poll()s before waking the submitting
 *                    thread. NNAPI: 2L polls + wakeups per token.
 *                    --tpu-backend openbuenos (ob_gemm_matmul_f32_w8a16_dmabuf
 *                    waits synchronously before returning) and --tpu-backend
 *                    cpu: L wakeups (only the GPU -> TPU/CPU Vulkan SYNC_FD;
 *                    the synchronous output hop is counted in
 *                    synchronous_tpu_hops_per_tok / synchronous_cpu_hops_per_tok
 *                    rather than as a fenced handoff).
 *   r_iif          : zero-copy. NNAPI backend: the whole token is one kernel fence
 *                    chain (vkGetSemaphoreFdKHR -> ANeuralNetworksEvent_createFromSyncFenceFd
 *                    -> startComputeWithDependencies -> ANeuralNetworksEvent_getSyncFenceFd
 *                    -> vkImportSemaphoreFdKHR), gated by an AP-signaled /dev/iif fence
 *                    (bridged to a sync_file) imported into the GPU queue, with zero userspace
 *                    poll() between layers. Other backends: CPU-proxied IIF handoffs.
 *
 * --mock runs every stage on the CPU over the same pinned pool slots (and a
 * software IIF emulator) so host CI verifies the full control/data path,
 * numerics (cos vs an FP64 reference) and the JSON schema; --mock
 * --tpu-backend nnapi emulates the QUANT8 bridge + 1x1 CONV_2D bit-for-bit.
 * --mock never opens or ioctls the IIF node; only --live and --iif-probe-only do.
 *
 * Arms share one executor and its buffers. Every fs_iova_pool submission is
 * recorded in a ledger until its fence retires. When an arm fails, the
 * executor first releases any imported IIF gate, then proves every engine idle
 * (vkDeviceWaitIdle, no live NNAPI hop or IIF fence) and only then retires the
 * leftover submissions. If the gate cannot be signaled, it does not call
 * vkQueueWaitIdle/vkDeviceWaitIdle (bounded vkWaitForFences only), taints the
 * executor, and leaves in-flight slots unretired. A tainted executor skips
 * every later arm before it touches SLOT_X (executor_state in the JSON).
 *
 * Attention scores/softmax over a KV cache are intentionally NOT modelled; each
 * token is teacher-forced from a deterministic embedding table so arms are
 * numerically comparable token-by-token.
 */
#include "freesched.h"
#include "fs_iova_pool.h"
#include "volcanic_token_loop_util.h"
#include "volcanic_nnapi_edgetpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <condition_variable>
#include <mutex>
#include <thread>
#endif

#if defined(__linux__) && __has_include(<vulkan/vulkan.h>)
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan.h>
#define FS_TL_HAVE_VULKAN 1
#include "volcanic_tpu_spirv.h"
#include "volcanic_token_loop_spirv.h"
#include "volcanic_quant8_spirv.h"
#else
#define FS_TL_HAVE_VULKAN 0
#endif

#if defined(FREESCHED_HAVE_LIBFREETPU) || defined(FREESCHED_HAVE_LIBOPENBUENOS)
#if defined(__has_include)
#if __has_include("freetpu.h")
#include "freetpu.h"
#else
#include "openbuenos.h"
#endif
#elif defined(FREESCHED_HAVE_LIBFREETPU)
#include "freetpu.h"
#else
#include "openbuenos.h"
#endif
#endif

namespace {

using namespace fs_tokloop;

enum Arm { ARM_HOST_STAGED = 0, ARM_SYNC_FILE = 1, ARM_R_IIF = 2, ARM_COUNT = 3 };
const char* const kArmNames[ARM_COUNT] = {"host_staged", "sync_file_poll", "r_iif"};

uint64_t now_ns() {
  const auto t = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
}

/* =========================================================================
 * Deterministic synthetic transformer model + FP64 reference
 * ========================================================================= */

struct Model {
  uint32_t            d = 0u;
  uint32_t            layers = 0u;
  uint32_t            vocab = 0u;
  float               eps = 1e-5f;
  std::vector<float>  w_attn; /* [L][d(out)][d(in)] */
  std::vector<int8_t> w_ffn;  /* [L][d(out)][d(in)] */
  std::vector<float>  scale;  /* [L][d] */
  std::vector<float>  gamma;  /* [L][d] */
  std::vector<float>  embed;  /* [vocab][d] */
};

void build_model(Model* m, uint32_t d, uint32_t layers, uint64_t seed) {
  m->d = d;
  m->layers = layers;
  m->vocab = 97u;
  XorShift64 rng(seed);
  const size_t dd = static_cast<size_t>(d) * d;
  m->w_attn.resize(dd * layers);
  m->w_ffn.resize(dd * layers);
  m->scale.resize(static_cast<size_t>(d) * layers);
  m->gamma.resize(static_cast<size_t>(d) * layers);
  m->embed.resize(static_cast<size_t>(m->vocab) * d);
  const float attn_amp = std::sqrt(3.0f / static_cast<float>(d));
  for (float& w : m->w_attn) w = rng.symmetric() * attn_amp;
  for (int8_t& w : m->w_ffn) w = static_cast<int8_t>(static_cast<int>(rng.next() % 63u) - 31);
  /* |W_ffn| ~ U[-31, 31] (std ~= 18.2): dequant scale keeps Y*Scale ~ O(1). */
  const float base_scale = 1.0f / (18.2f * std::sqrt(static_cast<float>(d)));
  for (float& s : m->scale) s = base_scale * (0.9f + 0.2f * static_cast<float>(rng.uniform()));
  for (float& g : m->gamma) g = 0.9f + 0.2f * static_cast<float>(rng.uniform());
  for (float& e : m->embed) e = rng.symmetric();
}

uint32_t token_id(uint32_t t, uint32_t vocab) { return (t * 7919u + 13u) % vocab; }

/* FP64 reference; optionally accumulates per-layer max|A[l]| / max|Y[l]| (QUANT8 calibration). */
void reference_token(const Model& m, uint32_t tok, double* out, double* amax_a = nullptr,
                     double* amax_y = nullptr) {
  const uint32_t d = m.d;
  std::vector<double> x(d), a(d), y(d);
  const float* e = m.embed.data() + static_cast<size_t>(tok) * d;
  for (uint32_t i = 0u; i < d; ++i) x[i] = e[i];
  for (uint32_t l = 0u; l < m.layers; ++l) {
    const float* wa = m.w_attn.data() + static_cast<size_t>(l) * d * d;
    const int8_t* wf = m.w_ffn.data() + static_cast<size_t>(l) * d * d;
    for (uint32_t n = 0u; n < d; ++n) {
      double acc = 0.0;
      const float* row = wa + static_cast<size_t>(n) * d;
      for (uint32_t k = 0u; k < d; ++k) acc += static_cast<double>(row[k]) * x[k];
      a[n] = acc;
      if (amax_a && std::fabs(acc) > amax_a[l]) amax_a[l] = std::fabs(acc);
    }
    for (uint32_t n = 0u; n < d; ++n) {
      double acc = 0.0;
      const int8_t* row = wf + static_cast<size_t>(n) * d;
      for (uint32_t k = 0u; k < d; ++k) acc += static_cast<double>(row[k]) * a[k];
      y[n] = acc;
      if (amax_y && std::fabs(acc) > amax_y[l]) amax_y[l] = std::fabs(acc);
    }
    double ss = 0.0;
    const float* sc = m.scale.data() + static_cast<size_t>(l) * d;
    const float* ga = m.gamma.data() + static_cast<size_t>(l) * d;
    for (uint32_t n = 0u; n < d; ++n) {
      const double v = y[n] * static_cast<double>(sc[n]) + x[n];
      y[n] = v;
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + static_cast<double>(m.eps));
    for (uint32_t n = 0u; n < d; ++n) x[n] = y[n] * inv * static_cast<double>(ga[n]);
  }
  for (uint32_t i = 0u; i < d; ++i) out[i] = x[i];
}

/* CPU stage kernels (mock executor + live --tpu-backend cpu). */
void cpu_gemv_f32(const float* w, const float* x, float* y, uint32_t d) {
  for (uint32_t n = 0u; n < d; ++n) {
    const float* row = w + static_cast<size_t>(n) * d;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < d; ++k) acc += row[k] * x[k];
    y[n] = acc;
  }
}

void cpu_tpu_w8a16(const int8_t* w, const float* a, float* y, uint32_t d, std::vector<float>* scratch) {
  scratch->resize(d);
  float* ah = scratch->data();
  for (uint32_t k = 0u; k < d; ++k) ah[k] = fs_f16_to_f32(fs_f32_to_f16(a[k]));
  for (uint32_t n = 0u; n < d; ++n) {
    const int8_t* row = w + static_cast<size_t>(n) * d;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < d; ++k) acc += static_cast<float>(row[k]) * ah[k];
    y[n] = acc;
  }
}

void cpu_residual_rmsnorm(const float* y, const float* scale, float* x, const float* gamma,
                          uint32_t d, float eps) {
  float ss = 0.0f;
  for (uint32_t i = 0u; i < d; ++i) {
    const float v = y[i] * scale[i] + x[i];
    ss += v * v;
  }
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
  for (uint32_t i = 0u; i < d; ++i) {
    const float v = y[i] * scale[i] + x[i];
    x[i] = v * inv * gamma[i];
  }
}

/* =========================================================================
 * Upfront pinned fs_iova_pool layout
 * ========================================================================= */

enum SmallSlot : uint32_t {
  SLOT_X = 0u,
  SLOT_MID0 = 1u,
  SLOT_MID1 = 2u,
  SLOT_OUT0 = 3u,
  SLOT_OUT1 = 4u,
  SLOT_H = 5u,
  SLOT_QMID0 = 6u, /* uint8 QUANT8 A[l] (NNAPI EdgeTPU input, dmabuf_fd mode) */
  SLOT_QMID1 = 7u,
  SLOT_QOUT0 = 8u, /* uint8 QUANT8 Y[l] (NNAPI EdgeTPU output, dmabuf_fd mode) */
  SLOT_QOUT1 = 9u,
  SLOT_PARAM_BASE = 10u /* scale[l] = BASE + l, gamma[l] = BASE + L + l */
};

struct Pools {
  fs_context_t*   ctx = nullptr;
  fs_iova_pool_t* small = nullptr; /* activations + per-layer scale/gamma */
  fs_iova_pool_t* weights = nullptr; /* per-layer W_attn */
  uint32_t        d = 0u;
  uint32_t        layers = 0u;
  bool            hot = false;

  uint32_t mid_slot(uint32_t p) const { return SLOT_MID0 + (p & 1u); }
  uint32_t out_slot(uint32_t p) const { return SLOT_OUT0 + (p & 1u); }
  uint32_t qmid_slot(uint32_t p) const { return SLOT_QMID0 + (p & 1u); }
  uint32_t qout_slot(uint32_t p) const { return SLOT_QOUT0 + (p & 1u); }
  uint32_t scale_slot(uint32_t l) const { return SLOT_PARAM_BASE + l; }
  uint32_t gamma_slot(uint32_t l) const { return SLOT_PARAM_BASE + layers + l; }
  fs_dmabuf_t* sbuf(uint32_t slot) const { return fs_iova_pool_slot_buffer(small, slot); }
  fs_dmabuf_t* wbuf(uint32_t l) const { return fs_iova_pool_slot_buffer(weights, l); }
  float* host(fs_dmabuf_t* b) const { return static_cast<float*>(b->host_ptr); }
  uint8_t* host_u8(fs_dmabuf_t* b) const { return static_cast<uint8_t*>(b->host_ptr); }
};

size_t round_up(size_t v, size_t a) { return (v + a - 1u) / a * a; }

bool cpu_write(fs_context_t* ctx, fs_dmabuf_t* b, const void* src, size_t bytes, uint64_t* syncs) {
  if (!b->host_ptr) return false;
  if (fs_buffer_cpu_sync_begin(ctx, b, FS_DMA_SYNC_WRITE) != FS_OK) return false;
  std::memcpy(b->host_ptr, src, bytes);
  if (fs_buffer_cpu_sync_end(ctx, b, FS_DMA_SYNC_WRITE) != FS_OK) return false;
  if (syncs) *syncs += 2u;
  return true;
}

bool cpu_read(fs_context_t* ctx, fs_dmabuf_t* b, void* dst, size_t bytes, uint64_t* syncs) {
  if (!b->host_ptr) return false;
  if (fs_buffer_cpu_sync_begin(ctx, b, FS_DMA_SYNC_READ) != FS_OK) return false;
  std::memcpy(dst, b->host_ptr, bytes);
  if (fs_buffer_cpu_sync_end(ctx, b, FS_DMA_SYNC_READ) != FS_OK) return false;
  if (syncs) *syncs += 2u;
  return true;
}

bool setup_pools(fs_context_t* ctx, const Model& m, bool live, Pools* p, std::string* err) {
  p->ctx = ctx;
  p->d = m.d;
  p->layers = m.layers;
  const size_t act_bytes = round_up(static_cast<size_t>(m.d) * sizeof(float), 4096u);
  const size_t w_bytes = round_up(static_cast<size_t>(m.d) * m.d * sizeof(float), 4096u);

  fs_iova_pool_config_t cfg = fs_iova_pool_config_default();
  cfg.slot_count = SLOT_PARAM_BASE + 2u * m.layers;
  cfg.slot_bytes = act_bytes;
  cfg.initial_owner = FS_DEV_GPU_VK;
  cfg.pin_dev_mask = (1u << FS_DEV_GPU_VK) | (1u << FS_DEV_TPU);
  cfg.buf_flags = FS_BUF_ZERO_INIT;
  cfg.cacheability = FS_CACHE_CACHED;
  cfg.coherency_policy = FS_COHERENCY_POLICY_CACHED_SYNC;
  if (fs_iova_pool_create(ctx, &cfg, &p->small) != FS_OK || !p->small) {
    *err = std::string("fs_iova_pool_create(activations) failed: ") + fs_context_last_error(ctx);
    return false;
  }
  fs_iova_pool_config_t wcfg = cfg;
  wcfg.slot_count = m.layers;
  wcfg.slot_bytes = w_bytes;
  wcfg.pin_dev_mask = (1u << FS_DEV_GPU_VK);
  if (fs_iova_pool_create(ctx, &wcfg, &p->weights) != FS_OK || !p->weights) {
    *err = std::string("fs_iova_pool_create(weights) failed: ") + fs_context_last_error(ctx);
    return false;
  }
  auto check_buf = [&](fs_dmabuf_t* b) -> bool {
    if (!b || !b->host_ptr) return false;
    if (live && (b->backing != FS_BACKING_DMA_HEAP || b->dmabuf_fd < 0)) return false;
    return true;
  };
  for (uint32_t s = 0u; s < cfg.slot_count; ++s) {
    if (!check_buf(p->sbuf(s))) {
      *err = "activation pool slot lacks host mapping or real DMA-heap backing";
      return false;
    }
  }
  for (uint32_t l = 0u; l < m.layers; ++l) {
    if (!check_buf(p->wbuf(l))) {
      *err = "weight pool slot lacks host mapping or real DMA-heap backing";
      return false;
    }
  }
  /* Upload weights + norm params once (outside the hot loop). */
  const size_t dd = static_cast<size_t>(m.d) * m.d;
  for (uint32_t l = 0u; l < m.layers; ++l) {
    if (!cpu_write(ctx, p->wbuf(l), m.w_attn.data() + dd * l, dd * sizeof(float), nullptr) ||
        !cpu_write(ctx, p->sbuf(p->scale_slot(l)), m.scale.data() + static_cast<size_t>(m.d) * l,
                   m.d * sizeof(float), nullptr) ||
        !cpu_write(ctx, p->sbuf(p->gamma_slot(l)), m.gamma.data() + static_cast<size_t>(m.d) * l,
                   m.d * sizeof(float), nullptr)) {
      *err = std::string("weight upload (DMA_BUF_IOCTL_SYNC bracket) failed: ") + fs_context_last_error(ctx);
      return false;
    }
  }
  return true;
}

bool pools_enter_hot(Pools* p) {
  if (fs_iova_pool_enter_hot_loop(p->small) != FS_OK) return false;
  if (fs_iova_pool_enter_hot_loop(p->weights) != FS_OK) {
    (void)fs_iova_pool_exit_hot_loop(p->small);
    return false;
  }
  p->hot = true;
  return true;
}

void pools_exit_hot(Pools* p) {
  if (!p->hot) return;
  (void)fs_iova_pool_exit_hot_loop(p->weights);
  (void)fs_iova_pool_exit_hot_loop(p->small);
  p->hot = false;
}

void pools_destroy(Pools* p) {
  pools_exit_hot(p);
  if (p->weights) (void)fs_iova_pool_destroy(p->weights);
  if (p->small) (void)fs_iova_pool_destroy(p->small);
  p->weights = nullptr;
  p->small = nullptr;
}

struct HotStats {
  uint64_t maps = 0u, unmaps = 0u, map_rejects = 0u, unmap_rejects = 0u;
};

HotStats context_hot_stats(fs_context_t* ctx) {
  HotStats s{};
  uint64_t up = 0u, un = 0u;
  (void)fs_context_get_iova_stats(ctx, &up, &un, &s.maps, &s.unmaps, &s.map_rejects, &s.unmap_rejects);
  return s;
}


/* =========================================================================
 * Per-token counters + executor interface
 * ========================================================================= */

struct TokenCounters {
  uint64_t inter_ip_host_copies = 0u;
  uint64_t fence_handoffs = 0u;
  uint64_t cpu_dma_syncs = 0u;
  uint64_t sync_files_exported = 0u;
  uint64_t sync_files_imported = 0u;
  uint64_t iif_fences = 0u;
  /*
   * tpu_hw_us is hardware EdgeTPU execution time only (libopenbuenos
   * hw_execution_us). NNAPI, including synchronous ANeuralNetworksExecution_compute,
   * does not measure it: the JSON emits null unless tpu_hw_measured is set.
   * nnapi_sync_call_us is the host-side compute() duration and is null on fenced arms.
   */
  double   tpu_hw_us = 0.0;
  bool     tpu_hw_measured = false;
  double   nnapi_sync_call_us = 0.0;
  bool     nnapi_sync_call_measured = false;
  /*
   * Timing fields use the same interval definitions in every arm and executor:
   *  - host_wait_us: wall time the decode thread is blocked in host-side waits
   *    only: sync_file poll() (inline, or handed to the waiter thread),
   *    vkWaitForFences, vkQueueWaitIdle (IIF gate drain), ANeuralNetworksEvent_wait
   *    and the /dev/iif wait ioctl. Submission calls are excluded.
   *  - dispatch_submit_us: wall time inside vkQueueSubmit and
   *    ANeuralNetworksExecution_startComputeWithDependencies only (the NNAPI
   *    dependency event is created before that timer starts).
   *  - pipelined_chain_us: r_iif NNAPI chain only: first chain vkQueueSubmit
   *    through the token-boundary VkFence (it spans both fields above);
   *    pipelined_chains counts the chains.
   */
  double   host_wait_us = 0.0;
  double   dispatch_submit_us = 0.0;
  double   pipelined_chain_us = 0.0;
  uint64_t pipelined_chains = 0u;
  /*
   * Hops whose producer finished synchronously on the decode thread before the
   * handoff: --tpu-backend cpu W8A16 output writes (synchronous_cpu_hops) and
   * --tpu-backend openbuenos ob_gemm_matmul_f32_w8a16_dmabuf completions
   * (synchronous_tpu_hops). No asynchronous producer fence exists, so neither
   * is exported/polled or counted in fence_handoffs.
   */
  uint64_t synchronous_cpu_hops = 0u;
  uint64_t synchronous_tpu_hops = 0u;
  uint64_t userspace_fence_polls = 0u; /* poll()/CPU waits on an inter-IP fence (any thread) */
  /*
   * Cross-thread wakeups only: a separate waiter thread observed the fence and
   * woke the decode thread. Inline poll()/waits on the submitting thread count
   * in userspace_fence_polls but never here.
   */
  uint64_t userspace_wakeups = 0u;
  uint64_t nnapi_unfenced_hops = 0u;   /* NNAPI ran synchronously (driver lacks fenced exec) */
  double   nnapi_start_block_us = 0.0; /* wall time inside startComputeWithDependencies only */
  /*
   * ANeuralNetworksEvent_createFromSyncFenceFd (r_iif dependency events), kept
   * out of nnapi_start_block_us and dispatch_submit_us so both fenced arms time
   * the identical submission call.
   */
  double   nnapi_dep_event_create_us = 0.0;
  uint64_t nnapi_event_checks = 0u;    /* ANeuralNetworksEvent_wait status checks of fenced hops */
};

double us_since(uint64_t t0_ns) { return static_cast<double>(now_ns() - t0_ns) / 1e3; }

struct IifConfig {
  uint32_t gpu_ip = FS_IIF_IP_GPU;
  uint32_t tpu_ip = FS_IIF_IP_TPU;
  uint32_t ap_ip = FS_IIF_IP_AP; /* signaler id used for fences the CPU signals */
  uint32_t timeout_ms = 5000u;
};

/* Per-layer QUANT8_ASYMM parameters of the EdgeTPU NNAPI stage (A[l] in, Y[l] out). */
struct QuantCal {
  std::vector<Quant8> a, y;
};

void quantize_buf(const float* src, uint8_t* dst, const Quant8& q, uint32_t d) {
  const float inv = 1.0f / q.scale;
  for (uint32_t i = 0u; i < d; ++i) dst[i] = quant8_quantize(src[i], inv, q.zero_point);
}

void dequantize_buf(const uint8_t* src, float* dst, const Quant8& q, uint32_t d) {
  for (uint32_t i = 0u; i < d; ++i) dst[i] = quant8_dequantize(src[i], q.scale, q.zero_point);
}

class Executor {
 public:
  explicit Executor(Pools* pools) : pools_(pools) {}
  virtual ~Executor() = default;
  virtual const char* name() const = 0;
  /* Returns nullptr if the arm can run, else a short skip reason. */
  virtual const char* arm_unavailable(Arm arm) const = 0;
  virtual bool run_token(Arm arm, uint32_t tok, float* out_hidden, TokenCounters* c, std::string* err) = 0;

  /*
   * Failure recovery between arms. A failed or timed-out hop can return with
   * device work still queued and with fs_iova_pool submissions INFLIGHT (e.g.
   * a rejected GPU fence short-circuits the slot retire). Reusing the executor
   * is safe only once every engine is proven idle, so:
   *   1. quiesce(): vkDeviceWaitIdle (live), ob_graph_wait_all (libopenbuenos),
   *      and no NNAPI execution/event or IIF fence may still be outstanding;
   *   2. only if (1) holds, retire every submission still in the ledger
   *      (its device work is proven finished) and require every pool slot to
   *      be IDLE again (no INFLIGHT / CANCELED_DRAINING slot).
   * Any failure taints the executor: buffer reuse cannot be proven safe, and
   * run_arm() skips every later arm before it writes SLOT_X or any buffer.
   */
  bool last_failure_timed_out() const { return last_failure_timed_out_; }

  bool recover_after_failure(bool timed_out = false) {
    ++recoveries_;
    if (timed_out || last_failure_timed_out_) {
      /*
       * Bounded timeout recovery: an unsignaled fence means hardware completion
       * is unproven, so an unbounded drain (vkQueueWaitIdle / vkDeviceWaitIdle /
       * ANeuralNetworksEvent_wait) could hang indefinitely. Taint immediately
       * and leave every in-flight pool slot and NNAPI object quarantined.
       */
      if (!tainted_) {
        taint("fence wait timed out; skipped unbounded device drain (in-flight slots quarantined)");
      }
      return false;
    }
    std::string why;
    if (!quiesce(&why)) {
      taint("engines not proven idle: " + why);
      return false;
    }
    while (!ledger_.empty()) {
      LedgerEntry e = ledger_.back();
      ledger_.pop_back();
      if (fs_iova_pool_signal_fence(e.pool, &e.sub, -1, FS_OK) != FS_OK) {
        taint("retiring drained slot " + std::to_string(e.sub.slot_index) + " failed");
        return false;
      }
      ++retired_after_drain_;
    }
    if (!pools_idle(&why)) {
      taint(why);
      return false;
    }
    return true;
  }
  /* A successful arm must leave nothing in flight. */
  bool clean_after_success(std::string* why) const {
    if (!ledger_.empty()) {
      *why = std::to_string(ledger_.size()) + " pool submission(s) left INFLIGHT";
      return false;
    }
    return pools_idle(why);
  }
  bool               tainted() const { return tainted_; }
  const std::string& taint_reason() const { return taint_reason_; }
  uint64_t           recoveries() const { return recoveries_; }
  uint64_t           retired_after_drain() const { return retired_after_drain_; }
  size_t             ledger_size() const { return ledger_.size(); }

 protected:
  /* Proves every engine idle (no queued device work, no live NNAPI/IIF object). */
  virtual bool quiesce(std::string* why) = 0;
  virtual void on_taint() {}
  void taint(const std::string& why) {
    tainted_ = true;
    taint_reason_ = why;
    on_taint();
  }
  void mark_fence_timeout(const std::string& why) {
    last_failure_timed_out_ = true;
    taint(why);
  }

  /* Pool submission bookkeeping: a slot is INFLIGHT on `dev` (and in the ledger) until its fence retires. */
  bool slot_begin(fs_iova_pool_t* pool, uint32_t slot, fs_dev_t dev, fs_iova_submission_t* sub) {
    if (fs_iova_pool_submit(pool, slot, dev, sub) != FS_OK) return false;
    ledger_.push_back(LedgerEntry{pool, *sub});
    return true;
  }
  bool slot_end(fs_iova_pool_t* pool, fs_iova_submission_t* sub, int sync_fd) {
    const fs_iova_submission_t key = *sub;
    if (fs_iova_pool_signal_fence(pool, sub, sync_fd, FS_OK) != FS_OK) return false;
    for (size_t i = 0u; i < ledger_.size(); ++i) {
      const LedgerEntry& e = ledger_[i];
      if (e.pool == pool && e.sub.slot_index == key.slot_index && e.sub.generation == key.generation &&
          e.sub.fence_seq == key.fence_seq) {
        ledger_.erase(ledger_.begin() + static_cast<std::ptrdiff_t>(i));
        break;
      }
    }
    return true;
  }

 private:
  struct LedgerEntry {
    fs_iova_pool_t*      pool;
    fs_iova_submission_t sub;
  };
  bool pools_idle(std::string* why) const {
    fs_iova_pool_t* const ps[2] = {pools_->small, pools_->weights};
    for (fs_iova_pool_t* pool : ps) {
      fs_iova_pool_stats_t st{};
      if (!pool || fs_iova_pool_get_stats(pool, &st) != FS_OK) {
        *why = "fs_iova_pool_get_stats failed";
        return false;
      }
      if (st.inflight_slots != 0u || st.canceled_draining_slots != 0u) {
        *why = "pool not idle after drain: " + std::to_string(st.inflight_slots) + " INFLIGHT, " +
               std::to_string(st.canceled_draining_slots) + " CANCELED_DRAINING slot(s)";
        return false;
      }
    }
    return true;
  }

  Pools*                   pools_;
  std::vector<LedgerEntry> ledger_;
  bool                     tainted_ = false;
  bool                     last_failure_timed_out_ = false;
  std::string              taint_reason_;
  uint64_t                 recoveries_ = 0u;
  uint64_t                 retired_after_drain_ = 0u;
};

/*
 * Mock-only test seam (--fault-inject-gpu-fence ARM:CALL:LAYER): run_token call
 * CALL (0-based, warmup included) of ARM fails at LAYER as if the GPU fence of
 * the stage were rejected, with that stage's pool slot left INFLIGHT.
 * --fault-inject-quiesce-fail makes the drain unable to prove the device idle.
 */
struct FaultInject {
  int      arm = -1;
  uint32_t call = 0u;
  uint32_t layer = 0u;
  int      timeout_arm = -1;
  uint32_t timeout_call = 0u;
  uint32_t timeout_layer = 0u;
  bool     quiesce_fail = false;
};

/*
 * IIF CPU-proxy handoff: producer completion already observed -> create ->
 * submit_signaler -> signal -> wait -> destroy. Kernel fences are created with
 * the AP signaler id because the CPU is the IP that signals them.
 */
bool iif_handoff(IifFences* iif, uint32_t signaler_ip, uint32_t timeout_ms, TokenCounters* c,
                 std::string* err) {
  int h = -1;
  int rc = iif->create(signaler_ip, 1u, &h);
  if (rc != IIF_OK) {
    *err = "IIF create failed (" + std::string(iif_errno_reason(iif->last_errno())) + ")";
    return false;
  }
  rc = iif->submit_signaler(h);
  if (rc == IIF_OK) rc = iif->signal(h, 0);
  if (rc == IIF_OK) {
    const uint64_t tw = now_ns();
    rc = iif->wait(h, timeout_ms);
    c->host_wait_us += us_since(tw);
  }
  iif->destroy(h); /* never imported into another queue */
  if (rc != IIF_OK) {
    *err = "IIF submit/signal/wait failed rc=" + std::to_string(rc) + " (" +
           std::string(iif_errno_reason(iif->last_errno())) + ")";
    return false;
  }
  if (iif->kind() == FS_IIF_BACKEND_KERNEL) {
    c->userspace_fence_polls += 1u; /* inline poll() on the submitting thread: no cross-thread wakeup */
  }
  c->iif_fences += 1u;
  c->fence_handoffs += 1u;
  return true;
}

/* -------------------------------------------------------------------------
 * Mock executor: CPU "devices" over the same pinned pool slots
 * ------------------------------------------------------------------------- */

class MockExecutor : public Executor {
 public:
  MockExecutor(const Model& m, Pools* p, IifFences* iif, const IifConfig& ic, const QuantCal* qc,
               const FaultInject& fault)
      : Executor(p), m_(m), p_(p), iif_(iif), ic_(ic), qc_(qc), fault_(fault), stage_in_(m.d), stage_out_(m.d),
        stage_in_u8_(m.d), stage_out_u8_(m.d) {}
  const char* name() const override { return qc_ ? "mock_cpu_nnapi_quant8" : "mock_cpu"; }
  const char* arm_unavailable(Arm arm) const override {
    if (arm == ARM_R_IIF && iif_->kind() == FS_IIF_BACKEND_NONE) return "iif_unavailable";
    return nullptr;
  }

  bool run_token(Arm arm, uint32_t tok, float* out_hidden, TokenCounters* c, std::string* err) override {
    const uint32_t d = m_.d;
    const uint32_t call = calls_[arm]++;
    fs_context_t* ctx = p_->ctx;
    fs_dmabuf_t* xb = p_->sbuf(SLOT_X);
    if (!cpu_write(ctx, xb, m_.embed.data() + static_cast<size_t>(tok) * d, d * sizeof(float),
                   &c->cpu_dma_syncs)) {
      *err = "embedding upload failed";
      return false;
    }
    float* x = p_->host(xb);
    for (uint32_t l = 0u; l < m_.layers; ++l) {
      fs_dmabuf_t* mid = p_->sbuf(p_->mid_slot(l));
      fs_dmabuf_t* out = p_->sbuf(p_->out_slot(l));
      fs_dmabuf_t* qmid = p_->sbuf(p_->qmid_slot(l));
      fs_dmabuf_t* qout = p_->sbuf(p_->qout_slot(l));
      const int8_t* wf = m_.w_ffn.data() + static_cast<size_t>(l) * d * d;
      const bool staged = (arm == ARM_HOST_STAGED);
      fs_iova_submission_t sm{}, so{};
      /* GPU stage A (emulated) writes straight into the pinned mid slot. */
      if (!slot_begin(p_->small, p_->mid_slot(l), FS_DEV_GPU_VK, &sm)) {
        *err = "pool submit(mid, GPU) rejected";
        return false;
      }
      cpu_gemv_f32(p_->host(p_->wbuf(l)), x, p_->host(mid), d);
      if (qc_) quantize_buf(p_->host(mid), p_->host_u8(qmid), qc_->a[l], d); /* GPU FP32->QUANT8 bridge */
      if (fault_.timeout_arm == static_cast<int>(arm) && fault_.timeout_call == call && fault_.timeout_layer == l) {
        /* Same shape as a live unsignaled fence timeout: quarantine slot, taint immediately, skip quiesce(). */
        const std::string msg = "injected fence wait timeout at layer " + std::to_string(l) +
                                " (skipped unbounded drain; in-flight slot quarantined)";
        mark_fence_timeout(msg);
        *err = msg;
        return false;
      }
      if (fault_.arm == static_cast<int>(arm) && fault_.call == call && fault_.layer == l) {
        /* Same shape as a live rejected GPU fence: return before the mid slot retires. */
        *err = "injected GPU fence failure at layer " + std::to_string(l) + " (mid slot left INFLIGHT)";
        return false;
      }
      bool ok = true;
      if (staged) {
        ok = slot_end(p_->small, &sm, -1) &&
             (qc_ ? cpu_read(ctx, qmid, stage_in_u8_.data(), d, &c->cpu_dma_syncs)
                  : cpu_read(ctx, mid, stage_in_.data(), d * sizeof(float), &c->cpu_dma_syncs));
        c->inter_ip_host_copies += 1u;
      } else if (arm == ARM_SYNC_FILE) {
        ok = fence_roundtrip(FS_DEV_GPU_VK, &sm, c);
      } else {
        ok = iif_handoff(iif_, ic_.gpu_ip, ic_.timeout_ms, c, err) && slot_end(p_->small, &sm, -1);
      }
      if (!ok) {
        if (err->empty()) *err = "GPU->TPU handoff failed";
        return false;
      }
      /*
       * EdgeTPU stage (emulated W8A16, or the NNAPI QUANT8_ASYMM 1x1 CONV_2D
       * reference). Its submission is recorded on the slot it actually writes:
       * FP32 out(l) for W8A16, the QUANT8 qout(l) pool slot for the NNAPI path.
       */
      if (!slot_begin(p_->small, qc_ ? p_->qout_slot(l) : p_->out_slot(l), FS_DEV_TPU, &so)) {
        *err = "pool submit(out, TPU) rejected";
        return false;
      }
      if (qc_) {
        quant8_conv1x1_ref(staged ? stage_in_u8_.data() : p_->host_u8(qmid), qc_->a[l], wf, d, qc_->y[l],
                           staged ? stage_out_u8_.data() : p_->host_u8(qout));
      } else if (staged) {
        cpu_tpu_w8a16(wf, stage_in_.data(), stage_out_.data(), d, &scratch_);
      } else {
        cpu_tpu_w8a16(wf, p_->host(mid), p_->host(out), d, &scratch_);
      }
      if (staged) {
        ok = (qc_ ? cpu_write(ctx, qout, stage_out_u8_.data(), d, &c->cpu_dma_syncs)
                  : cpu_write(ctx, out, stage_out_.data(), d * sizeof(float), &c->cpu_dma_syncs)) &&
             slot_end(p_->small, &so, -1);
        c->inter_ip_host_copies += 1u;
      } else if (arm == ARM_SYNC_FILE) {
        ok = fence_roundtrip(FS_DEV_TPU, &so, c);
      } else {
        ok = iif_handoff(iif_, ic_.tpu_ip, ic_.timeout_ms, c, err) && slot_end(p_->small, &so, -1);
      }
      if (!ok) {
        if (err->empty()) *err = "TPU->GPU handoff failed";
        return false;
      }
      /* GPU stage C (emulated): [QUANT8->FP32 bridge] + dequant + residual + RMSNorm in place. */
      if (qc_) dequantize_buf(p_->host_u8(qout), p_->host(out), qc_->y[l], d);
      cpu_residual_rmsnorm(p_->host(out), p_->host(p_->sbuf(p_->scale_slot(l))), x,
                           p_->host(p_->sbuf(p_->gamma_slot(l))), d, m_.eps);
    }
    if (!cpu_read(ctx, xb, out_hidden, d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "hidden-state readback failed";
      return false;
    }
    return true;
  }

 private:
  bool fence_roundtrip(fs_dev_t producer, fs_iova_submission_t* sub, TokenCounters* c) {
    fs_fence_t f = fs_fence_init(producer);
    bool ok = fs_fence_signal(&f, -1) == FS_OK;
    if (ok) {
      const uint64_t tw = now_ns();
      ok = fs_fence_wait(&f, 5000u) == FS_OK;
      c->host_wait_us += us_since(tw);
    }
    ok = ok && slot_end(p_->small, sub, -1);
    fs_fence_close(&f);
    c->fence_handoffs += 1u;
    c->userspace_fence_polls += 1u; /* inline wait on the submitting thread: no cross-thread wakeup */
    return ok;
  }

  /* CPU "devices" finish synchronously: idle unless the test seam says otherwise or an IIF fence leaked. */
  bool quiesce(std::string* why) override {
    if (last_failure_timed_out()) {
      *why = "BUG: quiesce() called after fence timeout";
      return false;
    }
    if (fault_.quiesce_fail) {
      *why = "injected quiesce failure (device idle cannot be proven)";
      return false;
    }
    if (iif_->outstanding() != 0u) {
      *why = std::to_string(iif_->outstanding()) + " IIF fence(s) still open";
      return false;
    }
    return true;
  }

  const Model&         m_;
  Pools*               p_;
  IifFences*           iif_;
  IifConfig            ic_;
  const QuantCal*      qc_;
  FaultInject          fault_;
  uint32_t             calls_[ARM_COUNT] = {0u, 0u, 0u};
  std::vector<float>   stage_in_, stage_out_, scratch_;
  std::vector<uint8_t> stage_in_u8_, stage_out_u8_;
};

/* -------------------------------------------------------------------------
 * Live executor: Volcanic Vulkan + EdgeTPU (libopenbuenos | NNAPI accelerator | CPU)
 * ------------------------------------------------------------------------- */
#if FS_TL_HAVE_VULKAN

int dup_cloexec(int fd) {
  if (fd < 0) return -1;
  return fcntl(fd, F_DUPFD_CLOEXEC, 0);
}

/*
 * Every producer fence the live executor polls is a kernel sync_file (Vulkan
 * SYNC_FD export, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, NNAPI completion fence).
 * POLLIN alone is not success: a fence that signaled with an error is readable
 * too, so sync_fd_wait_handoff() also requires SYNC_IOC_FILE_INFO.status == 1
 * before the consumer may touch the buffer.
 */
bool poll_sync_fd(int fd, int timeout_ms, bool* timed_out = nullptr) {
  if (timed_out) *timed_out = false;
  const char* why = nullptr;
  int32_t status = 0;
  const bool ok = sync_fd_wait_handoff(fd, timeout_ms, SYNC_FD_KERNEL_SYNC_FILE, &why, &status);
  if (!ok) {
    if (timed_out && why && std::strcmp(why, "timeout") == 0) *timed_out = true;
    std::fprintf(stderr, "sync_file handoff rejected: %s (status=%d)\n", why ? why : "?", static_cast<int>(status));
  }
  return ok;
}

/* poll_sync_fd() on the decode thread, accounted as host_wait_us. */
bool poll_sync_fd_timed(int fd, int timeout_ms, TokenCounters* c, bool* timed_out = nullptr) {
  const uint64_t tw = now_ns();
  const bool ok = poll_sync_fd(fd, timeout_ms, timed_out);
  c->host_wait_us += us_since(tw);
  return ok;
}

/*
 * sync_file_poll arm helper: a dedicated waiter thread poll()s each fence fd
 * and wakes the submitting thread through a condition variable, modelling the
 * classic userspace runtime handoff (one poll + one cross-thread wakeup/hop).
 */
class FdWaiter {
 public:
  ~FdWaiter() { stop(); }
  void start() {
    if (started_) return;
    quit_ = false;
    worker_ = std::thread([this]() { loop(); });
    started_ = true;
  }
  void stop() {
    if (!started_) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      quit_ = true;
    }
    cv_.notify_all();
    worker_.join();
    started_ = false;
  }
  bool started() const { return started_; }
  /* Borrowed fd; returns once the waiter thread observed it signaled (or timed out). */
  bool wait(int fd, int timeout_ms, bool* timed_out = nullptr) {
    if (timed_out) *timed_out = false;
    std::unique_lock<std::mutex> lk(mu_);
    fd_ = fd;
    timeout_ms_ = timeout_ms;
    done_ = false;
    timed_out_ = false;
    has_job_ = true;
    cv_.notify_all();
    cv_.wait(lk, [this]() { return done_; });
    if (timed_out) *timed_out = timed_out_;
    return ok_;
  }

 private:
  void loop() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      cv_.wait(lk, [this]() { return quit_ || has_job_; });
      if (quit_) return;
      const int fd = fd_;
      const int to = timeout_ms_;
      has_job_ = false;
      lk.unlock();
      /* Same verdict as poll_sync_fd(): POLLIN plus SYNC_IOC_FILE_INFO.status == 1. */
      const char* why = nullptr;
      int32_t status = 0;
      const bool ok = sync_fd_wait_handoff(fd, to, SYNC_FD_KERNEL_SYNC_FILE, &why, &status);
      const bool to_hit = !ok && why && std::strcmp(why, "timeout") == 0;
      if (!ok) {
        std::fprintf(stderr, "sync_file handoff rejected (waiter): %s (status=%d)\n", why ? why : "?",
                     static_cast<int>(status));
      }
      lk.lock();
      ok_ = ok;
      timed_out_ = to_hit;
      done_ = true;
      cv_.notify_all();
    }
  }

  std::thread             worker_;
  std::mutex              mu_;
  std::condition_variable cv_;
  bool                    started_ = false;
  bool                    quit_ = false;
  bool                    has_job_ = false;
  bool                    done_ = false;
  bool                    ok_ = false;
  bool                    timed_out_ = false;
  int                     fd_ = -1;
  int                     timeout_ms_ = 0;
};

struct VkDmaBuffer {
  VkBuffer       buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize   size = 0u;
};

#define FS_TL_VK_INSTANCE_FNS(X)               \
  X(vkDestroyInstance)                         \
  X(vkEnumeratePhysicalDevices)                \
  X(vkGetPhysicalDeviceProperties)             \
  X(vkGetPhysicalDeviceMemoryProperties)       \
  X(vkGetPhysicalDeviceQueueFamilyProperties)  \
  X(vkEnumerateDeviceExtensionProperties)      \
  X(vkCreateDevice)                            \
  X(vkGetDeviceProcAddr)

#define FS_TL_VK_DEVICE_FNS(X)        \
  X(vkDestroyDevice)                  \
  X(vkGetDeviceQueue)                 \
  X(vkQueueSubmit)                    \
  X(vkQueueWaitIdle)                  \
  X(vkDeviceWaitIdle)                 \
  X(vkCreateBuffer)                   \
  X(vkDestroyBuffer)                  \
  X(vkGetBufferMemoryRequirements)    \
  X(vkAllocateMemory)                 \
  X(vkFreeMemory)                     \
  X(vkBindBufferMemory)               \
  X(vkGetMemoryFdPropertiesKHR)       \
  X(vkCreateShaderModule)             \
  X(vkDestroyShaderModule)            \
  X(vkCreateDescriptorSetLayout)      \
  X(vkDestroyDescriptorSetLayout)     \
  X(vkCreatePipelineLayout)           \
  X(vkDestroyPipelineLayout)          \
  X(vkCreateComputePipelines)         \
  X(vkDestroyPipeline)                \
  X(vkCreateDescriptorPool)           \
  X(vkDestroyDescriptorPool)          \
  X(vkAllocateDescriptorSets)         \
  X(vkUpdateDescriptorSets)           \
  X(vkCreateCommandPool)              \
  X(vkDestroyCommandPool)             \
  X(vkAllocateCommandBuffers)         \
  X(vkBeginCommandBuffer)             \
  X(vkEndCommandBuffer)               \
  X(vkCmdBindPipeline)                \
  X(vkCmdBindDescriptorSets)          \
  X(vkCmdPushConstants)               \
  X(vkCmdDispatch)                    \
  X(vkCmdPipelineBarrier)             \
  X(vkCreateFence)                    \
  X(vkDestroyFence)                   \
  X(vkResetFences)                    \
  X(vkWaitForFences)                  \
  X(vkCreateSemaphore)                \
  X(vkDestroySemaphore)               \
  X(vkGetSemaphoreFdKHR)              \
  X(vkImportSemaphoreFdKHR)

struct VkRunner {
  void*            dl = nullptr;
  VkInstance       instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice         device = VK_NULL_HANDLE;
  VkQueue          queue = VK_NULL_HANDLE;
  uint32_t         qf = UINT32_MAX;
  VkPhysicalDeviceMemoryProperties mem_props{};
  char             device_name[256]{};
  uint32_t         vendor_id = 0u;
  bool             has_sem_fd = false;
  bool             has_qf_foreign = false;             /* VK_EXT_queue_family_foreign enabled */
  uint32_t         ext_qf = VK_QUEUE_FAMILY_IGNORED;   /* owner of tensors shared with the TPU (see init) */
  uint64_t         ownership_barriers = 0u;            /* recorded release + acquire buffer barriers */

  VkCommandPool         cmd_pool = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkDescriptorPool      dpool = VK_NULL_HANDLE;
  VkPipelineLayout      gemv_layout = VK_NULL_HANDLE, norm_layout = VK_NULL_HANDLE;
  VkPipeline            gemv_pipe = VK_NULL_HANDLE, norm_pipe = VK_NULL_HANDLE;
  VkPipelineLayout      quant_layout = VK_NULL_HANDLE, dequant_layout = VK_NULL_HANDLE;
  VkPipeline            quant_pipe = VK_NULL_HANDLE, dequant_pipe = VK_NULL_HANDLE;
  VkFence               fence = VK_NULL_HANDLE;
  VkSemaphore           sem_export = VK_NULL_HANDLE;
  VkSemaphore           sem_import = VK_NULL_HANDLE;
  /* Set when vkQueueSubmit signaled an export semaphore but SYNC_FD export failed. */
  VkSemaphore*          pending_signaled_export_ = nullptr;
  bool                  export_semaphore_recovery_failed = false;

  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
  PFN_vkCreateInstance      vkCreateInstance = nullptr;
#define FS_TL_DECL(fn) PFN_##fn fn = nullptr;
  FS_TL_VK_INSTANCE_FNS(FS_TL_DECL)
  FS_TL_VK_DEVICE_FNS(FS_TL_DECL)
#undef FS_TL_DECL

  bool init(const char* preferred, uint32_t max_sets, std::string* err) {
    dl = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl) dl = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
      *err = "dlopen(libvulkan.so) failed";
      return false;
    }
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(dl, "vkGetInstanceProcAddr"));
    if (!vkGetInstanceProcAddr) {
      *err = "dlsym(vkGetInstanceProcAddr) failed";
      return false;
    }
    vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "volcanic_tpu_token_loop_bench";
    app.pEngineName = "freesched";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (!vkCreateInstance || vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
      *err = "vkCreateInstance failed";
      return false;
    }
#define FS_TL_LOAD_I(fn) fn = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr(instance, #fn));
    FS_TL_VK_INSTANCE_FNS(FS_TL_LOAD_I)
#undef FS_TL_LOAD_I
    uint32_t n = 0u;
    if (!vkEnumeratePhysicalDevices || vkEnumeratePhysicalDevices(instance, &n, nullptr) != VK_SUCCESS || n == 0u) {
      *err = "no Vulkan physical devices";
      return false;
    }
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance, &n, devs.data());
    int best = -1;
    for (VkPhysicalDevice pd : devs) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(pd, &props);
      if (preferred && preferred[0] != '\0' && std::strstr(props.deviceName, preferred) == nullptr) continue;
      uint32_t ne = 0u;
      vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
      std::vector<VkExtensionProperties> exts(ne);
      if (ne) vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, exts.data());
      bool em = false, emfd = false, dmabuf = false, semfd = false, es = false, qff = false;
      for (const auto& e : exts) {
        if (!std::strcmp(e.extensionName, "VK_KHR_external_memory")) em = true;
        else if (!std::strcmp(e.extensionName, "VK_KHR_external_memory_fd")) emfd = true;
        else if (!std::strcmp(e.extensionName, "VK_EXT_external_memory_dma_buf")) dmabuf = true;
        else if (!std::strcmp(e.extensionName, "VK_KHR_external_semaphore_fd")) semfd = true;
        else if (!std::strcmp(e.extensionName, "VK_KHR_external_semaphore")) es = true;
        else if (!std::strcmp(e.extensionName, "VK_EXT_queue_family_foreign")) qff = true;
      }
      if (!(em && emfd && dmabuf)) continue;
      int score = 10 + ((props.vendorID == 0x1010u || std::strstr(props.deviceName, "PowerVR")) ? 100 : 0) +
                  ((semfd && es) ? 10 : 0);
      if (score > best) {
        best = score;
        phys = pd;
        vendor_id = props.vendorID;
        has_sem_fd = semfd && es;
        has_qf_foreign = qff;
        std::snprintf(device_name, sizeof(device_name), "%.255s", props.deviceName);
      }
    }
    if (!phys) {
      *err = "no Vulkan device with VK_EXT_external_memory_dma_buf matched";
      return false;
    }
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    uint32_t nq = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qfs.data());
    for (uint32_t q = 0u; q < nq; ++q) {
      if (qfs[q].queueCount && (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        qf = q;
        break;
      }
    }
    if (qf == UINT32_MAX) {
      *err = "no compute queue";
      return false;
    }
    std::vector<const char*> dev_exts = {"VK_KHR_external_memory", "VK_KHR_external_memory_fd",
                                         "VK_EXT_external_memory_dma_buf"};
    if (has_sem_fd) {
      dev_exts.push_back("VK_KHR_external_semaphore");
      dev_exts.push_back("VK_KHR_external_semaphore_fd");
    }
    /*
     * DMA-BUFs shared with the EdgeTPU are owned by a non-Vulkan device, which only
     * VK_QUEUE_FAMILY_FOREIGN_EXT (VK_EXT_queue_family_foreign) can represent.
     * VK_QUEUE_FAMILY_EXTERNAL is limited to the same physical device and driver,
     * so it is NOT a valid fallback: without the extension the accelerator
     * backends (openbuenos, nnapi) report themselves unavailable in select_tpu().
     */
    if (has_qf_foreign) dev_exts.push_back("VK_EXT_queue_family_foreign");
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();
    if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
      *err = "vkCreateDevice failed";
      return false;
    }
    /*
     * Without foreign ownership the only remaining consumer is the CPU-emulated
     * TPU (--tpu-backend cpu), which touches the DMA-BUFs from the host only
     * (DMA_BUF_IOCTL_SYNC + HOST-stage barriers). The tensors then stay owned by
     * the compute queue family and no queue-family transfer is recorded.
     */
    ext_qf = has_qf_foreign ? VK_QUEUE_FAMILY_FOREIGN_EXT : qf;
#define FS_TL_LOAD_D(fn) fn = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr(device, #fn));
    FS_TL_VK_DEVICE_FNS(FS_TL_LOAD_D)
#undef FS_TL_LOAD_D
    if (!vkQueueSubmit || !vkCreateBuffer || !vkGetMemoryFdPropertiesKHR || !vkCreateComputePipelines) {
      *err = "required Vulkan device entry points missing";
      return false;
    }
    if (!vkGetSemaphoreFdKHR || !vkImportSemaphoreFdKHR) has_sem_fd = false;
    vkGetDeviceQueue(device, qf, 0u, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = qf;
    if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) {
      *err = "vkCreateCommandPool failed";
      return false;
    }
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) {
      *err = "vkCreateFence failed";
      return false;
    }
    if (has_sem_fd) {
      VkExportSemaphoreCreateInfo esci{};
      esci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
      esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
      VkSemaphoreCreateInfo sci{};
      sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      sci.pNext = &esci;
      VkSemaphoreCreateInfo plain{};
      plain.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      if (vkCreateSemaphore(device, &sci, nullptr, &sem_export) != VK_SUCCESS ||
          vkCreateSemaphore(device, &plain, nullptr, &sem_import) != VK_SUCCESS) {
        has_sem_fd = false;
      }
    }
    VkDescriptorSetLayoutBinding b[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
      b[i].binding = i;
      b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      b[i].descriptorCount = 1u;
      b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 4u;
    dslci.pBindings = b;
    if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl) != VK_SUCCESS) {
      *err = "vkCreateDescriptorSetLayout failed";
      return false;
    }
    /* Every set uses the 4-binding storage-buffer layout above. */
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 4u * max_sets;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = max_sets;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &dpool) != VK_SUCCESS) {
      *err = "vkCreateDescriptorPool failed";
      return false;
    }
    return create_pipeline(g_volcanic_prefill_gemm_f32_spv, sizeof(g_volcanic_prefill_gemm_f32_spv), 16u,
                           &gemv_layout, &gemv_pipe, err) &&
           create_pipeline(g_volcanic_residual_rmsnorm_f32_spv, sizeof(g_volcanic_residual_rmsnorm_f32_spv),
                           8u, &norm_layout, &norm_pipe, err);
  }

  bool create_pipeline(const uint32_t* spv, size_t bytes, uint32_t push_bytes, VkPipelineLayout* out_layout,
                       VkPipeline* out_pipe, std::string* err) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = bytes;
    smci.pCode = spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smci, nullptr, &sm) != VK_SUCCESS) {
      *err = "vkCreateShaderModule failed";
      return false;
    }
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size = push_bytes;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device, &plci, nullptr, out_layout) != VK_SUCCESS) {
      vkDestroyShaderModule(device, sm, nullptr);
      *err = "vkCreatePipelineLayout failed";
      return false;
    }
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = *out_layout;
    const VkResult rc = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &cpci, nullptr, out_pipe);
    vkDestroyShaderModule(device, sm, nullptr);
    if (rc != VK_SUCCESS) {
      *err = "vkCreateComputePipelines failed";
      return false;
    }
    return true;
  }

  bool import_dmabuf(const fs_dmabuf_t* b, VkDmaBuffer* out, std::string* err) {
    return import_fd(b->dmabuf_fd, b->size, out, err);
  }

  /* Imports any DMA-BUF fd (borrowed; dup()ed for Vulkan) as a storage buffer. */
  bool import_fd(int src_fd, size_t size, VkDmaBuffer* out, std::string* err) {
    *out = VkDmaBuffer{};
    VkExternalMemoryBufferCreateInfo embci{};
    embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &embci;
    bci.size = static_cast<VkDeviceSize>(size);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bci, nullptr, &out->buffer) != VK_SUCCESS) {
      *err = "vkCreateBuffer(DMA_BUF) failed";
      return false;
    }
    VkMemoryRequirements reqs{};
    vkGetBufferMemoryRequirements(device, out->buffer, &reqs);
    VkMemoryFdPropertiesKHR fdp{};
    fdp.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    if (vkGetMemoryFdPropertiesKHR(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, src_fd, &fdp) !=
        VK_SUCCESS) {
      *err = "vkGetMemoryFdPropertiesKHR(DMA_BUF) failed";
      return false;
    }
    const uint32_t bits = reqs.memoryTypeBits & fdp.memoryTypeBits;
    uint32_t idx = UINT32_MAX;
    for (uint32_t pass = 0u; pass < 2u && idx == UINT32_MAX; ++pass) {
      for (uint32_t i = 0u; i < mem_props.memoryTypeCount; ++i) {
        const bool dev_local = (mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u;
        if ((bits & (1u << i)) && (pass == 1u || dev_local)) {
          idx = i;
          break;
        }
      }
    }
    if (idx == UINT32_MAX) {
      *err = "no Vulkan memory type compatible with DMA-BUF";
      return false;
    }
    const int fd = dup_cloexec(src_fd);
    if (fd < 0) {
      *err = "dup(dmabuf_fd) failed";
      return false;
    }
    VkImportMemoryFdInfoKHR imp{};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    imp.fd = fd;
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp;
    mai.allocationSize = std::max<VkDeviceSize>(reqs.size, static_cast<VkDeviceSize>(size));
    mai.memoryTypeIndex = idx;
    if (vkAllocateMemory(device, &mai, nullptr, &out->memory) != VK_SUCCESS) {
      close(fd);
      *err = "vkAllocateMemory(DMA_BUF import) failed";
      return false;
    }
    if (vkBindBufferMemory(device, out->buffer, out->memory, 0u) != VK_SUCCESS) {
      *err = "vkBindBufferMemory failed";
      return false;
    }
    out->size = static_cast<VkDeviceSize>(size);
    return true;
  }

  void destroy_buffer(VkDmaBuffer* b) {
    if (!device) return;
    if (b->buffer) vkDestroyBuffer(device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(device, b->memory, nullptr);
    *b = VkDmaBuffer{};
  }

  bool alloc_set(const VkDmaBuffer* const bufs[4], VkDescriptorSet* out) {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = dpool;
    ai.descriptorSetCount = 1u;
    ai.pSetLayouts = &dsl;
    if (vkAllocateDescriptorSets(device, &ai, out) != VK_SUCCESS) return false;
    VkDescriptorBufferInfo infos[4]{};
    VkWriteDescriptorSet w[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
      infos[i].buffer = bufs[i]->buffer;
      infos[i].range = bufs[i]->size;
      w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w[i].dstSet = *out;
      w[i].dstBinding = i;
      w[i].descriptorCount = 1u;
      w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device, 4u, w, 0u, nullptr);
    return true;
  }

  void barrier(VkCommandBuffer cb, VkPipelineStageFlags src_stage, VkAccessFlags src,
               VkPipelineStageFlags dst_stage, VkAccessFlags dst) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src;
    mb.dstAccessMask = dst;
    vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
  }

  /*
   * Queue-family ownership transfer of the DMA-BUF tensors shared with the
   * EdgeTPU. Between GPU submissions every shared tensor is owned by ext_qf
   * (the TPU side): a GPU stage acquires it (ext_qf -> qf) before its first
   * access and releases it (qf -> ext_qf) after its last one, so GPU writes
   * are made available to the external device and TPU writes become visible
   * to the GPU. Buffers are VK_SHARING_MODE_EXCLUSIVE; contents are preserved.
   */
  void transfer_ownership(VkCommandBuffer cb, const VkBuffer* bufs, uint32_t n, bool acquire) {
    VkBufferMemoryBarrier bmb[2]{};
    uint32_t m = 0u;
    for (uint32_t i = 0u; i < n && m < 2u; ++i) {
      if (bufs[i] == VK_NULL_HANDLE) continue;
      VkBufferMemoryBarrier& b = bmb[m++];
      b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      b.srcAccessMask = acquire ? 0u : static_cast<VkAccessFlags>(VK_ACCESS_SHADER_WRITE_BIT);
      b.dstAccessMask =
          acquire ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : 0u;
      b.srcQueueFamilyIndex = acquire ? ext_qf : qf;
      b.dstQueueFamilyIndex = acquire ? qf : ext_qf;
      b.buffer = bufs[i];
      b.offset = 0u;
      b.size = VK_WHOLE_SIZE;
    }
    if (m == 0u || ext_qf == qf) return; /* host-only CPU backend: no ownership transfer */
    vkCmdPipelineBarrier(cb, acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         acquire ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0u,
                         0u, nullptr, m, bmb, 0u, nullptr);
    ownership_barriers += m;
  }

  /*
   * [optional residual+RMSNorm of layer l-1] -> [optional GEMV of layer l], recorded once.
   * ext_in: TPU-produced tensor read by the norm (Y[l-1]); ext_out: GPU-produced tensor
   * the TPU reads next (A[l]). Either may be VK_NULL_HANDLE.
   */
  bool record(VkCommandBuffer cb, VkDescriptorSet norm_set, VkDescriptorSet gemv_set, uint32_t d, float eps,
              VkBuffer ext_in, VkBuffer ext_out) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
    const VkBuffer shared[2] = {ext_in, ext_out};
    barrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    transfer_ownership(cb, shared, 2u, true);
    if (norm_set != VK_NULL_HANDLE) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, norm_pipe);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, norm_layout, 0u, 1u, &norm_set, 0u, nullptr);
      uint32_t pc[2] = {d, 0u};
      std::memcpy(&pc[1], &eps, sizeof(float));
      vkCmdPushConstants(cb, norm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), pc);
      vkCmdDispatch(cb, 1u, 1u, 1u);
      barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    if (gemv_set != VK_NULL_HANDLE) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_pipe);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_layout, 0u, 1u, &gemv_set, 0u, nullptr);
      const uint32_t pc[4] = {1u, d, d, 0u}; /* M=1 decode row, K=d, N=d, decode_row=0 */
      vkCmdPushConstants(cb, gemv_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), pc);
      vkCmdDispatch(cb, (d + 15u) / 16u, 1u, 1u);
    }
    transfer_ownership(cb, shared, 2u, false);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT);
    return vkEndCommandBuffer(cb) == VK_SUCCESS;
  }

  /* FP32 <-> QUANT8_ASYMM bridge pipelines (EdgeTPU NNAPI stage). */
  bool init_quant(std::string* err) {
    if (quant_pipe != VK_NULL_HANDLE) return true;
    return create_pipeline(g_volcanic_quant_f32_u8_spv, sizeof(g_volcanic_quant_f32_u8_spv), 16u, &quant_layout,
                           &quant_pipe, err) &&
           create_pipeline(g_volcanic_dequant_u8_f32_spv, sizeof(g_volcanic_dequant_u8_f32_spv), 16u,
                           &dequant_layout, &dequant_pipe, err);
  }

  bool make_semaphore(bool exportable, VkSemaphore* out) {
    *out = VK_NULL_HANDLE;
    VkExportSemaphoreCreateInfo esci{};
    esci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = exportable ? &esci : nullptr;
    return vkCreateSemaphore(device, &sci, nullptr, out) == VK_SUCCESS;
  }
  void destroy_semaphore(VkSemaphore* s) {
    if (device && *s) vkDestroySemaphore(device, *s, nullptr);
    *s = VK_NULL_HANDLE;
  }

  void wait_idle() {
    if (device && queue) vkQueueWaitIdle(queue);
  }
  /* Whole-device drain for failure recovery: VK_SUCCESS proves no queued GPU work remains. */
  VkResult device_wait_idle() {
    if (!device || !vkDeviceWaitIdle) return VK_ERROR_INITIALIZATION_FAILED;
    return vkDeviceWaitIdle(device);
  }
  /* Bounded completion check. Never a substitute for an idle proof when the queue is blocked. */
  VkResult wait_fence_bounded(uint64_t timeout_ns) {
    if (!device || !fence || !vkWaitForFences) return VK_ERROR_INITIALIZATION_FAILED;
    return vkWaitForFences(device, 1u, &fence, VK_TRUE, timeout_ns);
  }
  bool export_replace_pending() const { return pending_signaled_export_ != nullptr; }
  /*
   * vkQueueSubmit succeeded and vkGetSemaphoreFdKHR failed, so `slot` is a
   * signaled binary semaphore. Drain, then replace it. Callers must already
   * have released any imported IIF gate; this uses vkDeviceWaitIdle.
   * A failed drain or recreate sets export_semaphore_recovery_failed and leaves
   * the semaphore unreplaced.
   */
  bool replace_pending_signaled_export() {
    if (!pending_signaled_export_) return true;
    VkSemaphore* slot = pending_signaled_export_;
    const VkResult vr = device_wait_idle();
    if (vr != VK_SUCCESS) {
      export_semaphore_recovery_failed = true;
      return false;
    }
    destroy_semaphore(slot);
    pending_signaled_export_ = nullptr;
    if (!make_semaphore(true, slot)) {
      export_semaphore_recovery_failed = true;
      return false;
    }
    return true;
  }

  void dispatch_bridge(VkCommandBuffer cb, bool quantize, VkDescriptorSet set, uint32_t d, const Quant8& q) {
    const VkPipeline pipe = quantize ? quant_pipe : dequant_pipe;
    const VkPipelineLayout lay = quantize ? quant_layout : dequant_layout;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0u, 1u, &set, 0u, nullptr);
    const float s = quantize ? 1.0f / q.scale : q.scale;
    uint32_t pc[4] = {d, 0u, static_cast<uint32_t>(q.zero_point), 0u};
    std::memcpy(&pc[1], &s, sizeof(float));
    vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), pc);
    vkCmdDispatch(cb, (d / 4u + 63u) / 64u, 1u, 1u);
  }

  /*
   * EdgeTPU NNAPI flavour of record(): [dequant Y[l-1] (u8) -> FP32] ->
   * [residual + RMSNorm of l-1] -> [GEMV of l] -> [quant A[l] FP32 -> u8].
   * ext_in: uint8 Y[l-1] the EdgeTPU wrote; ext_out: uint8 A[l] the EdgeTPU reads next.
   */
  bool record_q(VkCommandBuffer cb, VkDescriptorSet deq_set, VkDescriptorSet norm_set, VkDescriptorSet gemv_set,
                VkDescriptorSet q_set, uint32_t d, float eps, const Quant8* yq, const Quant8* aq, VkBuffer ext_in,
                VkBuffer ext_out) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
    const VkPipelineStageFlags cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkAccessFlags rw = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    const VkBuffer shared[2] = {ext_in, ext_out};
    barrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, cs, rw);
    transfer_ownership(cb, shared, 2u, true);
    if (deq_set != VK_NULL_HANDLE && yq) {
      dispatch_bridge(cb, false, deq_set, d, *yq);
      barrier(cb, cs, VK_ACCESS_SHADER_WRITE_BIT, cs, rw);
    }
    if (norm_set != VK_NULL_HANDLE) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, norm_pipe);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, norm_layout, 0u, 1u, &norm_set, 0u, nullptr);
      uint32_t pc[2] = {d, 0u};
      std::memcpy(&pc[1], &eps, sizeof(float));
      vkCmdPushConstants(cb, norm_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), pc);
      vkCmdDispatch(cb, 1u, 1u, 1u);
      barrier(cb, cs, VK_ACCESS_SHADER_WRITE_BIT, cs, rw);
    }
    if (gemv_set != VK_NULL_HANDLE) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_pipe);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_layout, 0u, 1u, &gemv_set, 0u, nullptr);
      const uint32_t pc[4] = {1u, d, d, 0u};
      vkCmdPushConstants(cb, gemv_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), pc);
      vkCmdDispatch(cb, (d + 15u) / 16u, 1u, 1u);
      if (q_set != VK_NULL_HANDLE && aq) {
        barrier(cb, cs, VK_ACCESS_SHADER_WRITE_BIT, cs, rw);
        dispatch_bridge(cb, true, q_set, d, *aq);
      }
    }
    transfer_ownership(cb, shared, 2u, false);
    barrier(cb, cs, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT);
    return vkEndCommandBuffer(cb) == VK_SUCCESS;
  }

  /*
   * Submits `cb`. wait_fd (owned, may be -1) is imported as a temporary SYNC_FD
   * payload of `imp` (or, if allow_poll, CPU-polled when import is unavailable;
   * otherwise closed and the submit fails). If export_fd != nullptr the
   * completion is signaled on `exp` and exported as a SYNC_FD.
   */
  bool submit_ex(VkCommandBuffer cb, int wait_fd, VkSemaphore imp, VkSemaphore* exp, int* export_fd, bool use_fence,
                 bool allow_poll, TokenCounters* c) {
    if (export_fd) *export_fd = -1;
    VkSemaphore exp_sem = (exp && *exp != VK_NULL_HANDLE) ? *exp : VK_NULL_HANDLE;
    VkSemaphore wait_sem = VK_NULL_HANDLE;
    /*
     * Every recorded command buffer starts with a foreign -> compute queue-family
     * ownership acquire of the TPU-written tensors. Legacy (non-sync2) acquires run
     * outside the defined pipeline stages, so a COMPUTE_SHADER wait would let the
     * acquire execute before the EdgeTPU signal. Block all commands instead.
     */
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (wait_fd >= 0) {
      bool imported = false;
      if (has_sem_fd && imp != VK_NULL_HANDLE) {
        VkImportSemaphoreFdInfoKHR ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
        ii.semaphore = imp;
        ii.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        ii.fd = wait_fd;
        imported = vkImportSemaphoreFdKHR(device, &ii) == VK_SUCCESS; /* fd owned by driver on success */
      }
      if (imported) {
        wait_sem = imp;
        c->sync_files_imported += 1u;
      } else if (allow_poll) {
        const bool ok = poll_sync_fd_timed(wait_fd, 5000, c);
        close(wait_fd);
        c->userspace_fence_polls += 1u;
        if (!ok) return false;
      } else {
        close(wait_fd);
        return false;
      }
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cb;
    if (wait_sem != VK_NULL_HANDLE) {
      si.waitSemaphoreCount = 1u;
      si.pWaitSemaphores = &wait_sem;
      si.pWaitDstStageMask = &wait_stage;
    }
    const bool do_export = export_fd && has_sem_fd && exp_sem != VK_NULL_HANDLE;
    if (do_export) {
      si.signalSemaphoreCount = 1u;
      si.pSignalSemaphores = &exp_sem;
    }
    if (use_fence) vkResetFences(device, 1u, &fence);
    const uint64_t ts = now_ns();
    const VkResult sr = vkQueueSubmit(queue, 1u, &si, use_fence ? fence : VK_NULL_HANDLE);
    c->dispatch_submit_us += us_since(ts);
    if (sr != VK_SUCCESS) return false;
    if (do_export) {
      VkSemaphoreGetFdInfoKHR gi{};
      gi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
      gi.semaphore = exp_sem;
      gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
      int fd = -1;
      if (vkGetSemaphoreFdKHR(device, &gi, &fd) != VK_SUCCESS) {
        /*
         * The submit already signaled this binary semaphore. Remember the slot
         * so the caller can replace it after any imported IIF gate is released.
         * Do not vkDeviceWaitIdle here: the queue may still be blocked on that gate.
         */
        pending_signaled_export_ = exp;
        return false;
      }
      *export_fd = fd; /* -1 is legal: payload already signaled */
      c->sync_files_exported += 1u;
    }
    return true;
  }

  bool submit(VkCommandBuffer cb, int wait_fd, int* export_fd, bool use_fence, TokenCounters* c) {
    return submit_ex(cb, wait_fd, sem_import, &sem_export, export_fd, use_fence, true, c);
  }

  bool wait_fence(TokenCounters* c, bool* timed_out = nullptr) {
    if (timed_out) *timed_out = false;
    const uint64_t tw = now_ns();
    const VkResult vr = vkWaitForFences(device, 1u, &fence, VK_TRUE, 5000000000ull);
    c->host_wait_us += us_since(tw);
    if (vr == VK_TIMEOUT && timed_out) *timed_out = true;
    return vr == VK_SUCCESS;
  }

  void shutdown() {
    if (device) {
      if (queue) vkQueueWaitIdle(queue);
      if (sem_export) vkDestroySemaphore(device, sem_export, nullptr);
      if (sem_import) vkDestroySemaphore(device, sem_import, nullptr);
      if (fence) vkDestroyFence(device, fence, nullptr);
      if (gemv_pipe) vkDestroyPipeline(device, gemv_pipe, nullptr);
      if (norm_pipe) vkDestroyPipeline(device, norm_pipe, nullptr);
      if (quant_pipe) vkDestroyPipeline(device, quant_pipe, nullptr);
      if (dequant_pipe) vkDestroyPipeline(device, dequant_pipe, nullptr);
      if (quant_layout) vkDestroyPipelineLayout(device, quant_layout, nullptr);
      if (dequant_layout) vkDestroyPipelineLayout(device, dequant_layout, nullptr);
      if (gemv_layout) vkDestroyPipelineLayout(device, gemv_layout, nullptr);
      if (norm_layout) vkDestroyPipelineLayout(device, norm_layout, nullptr);
      if (dpool) vkDestroyDescriptorPool(device, dpool, nullptr);
      if (dsl) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
      if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
      vkDestroyDevice(device, nullptr);
      device = VK_NULL_HANDLE;
    }
    if (instance && vkDestroyInstance) vkDestroyInstance(instance, nullptr);
    instance = VK_NULL_HANDLE;
    if (dl) dlclose(dl);
    dl = nullptr;
  }
};

enum TpuKind { TPU_CPU = 0, TPU_OB = 1, TPU_NNAPI = 2 };

/* One GPU<->TPU shared QUANT8 tensor: AHB BLOB (preferred) or a pinned pool DMA-BUF. */
struct QBuf {
  void*        ahb = nullptr;  /* owned AHardwareBuffer (ahb mode) */
  fs_dmabuf_t* pool = nullptr; /* borrowed pool slot (dmabuf_fd mode) */
  int          fd = -1;        /* borrowed DMA-BUF fd backing the tensor */
  size_t       bytes = 0u;
  VkDmaBuffer  vk;
  void*        nn_mem = nullptr;
};

class LiveExecutor : public Executor {
 public:
  LiveExecutor(const Model& m, Pools* p, IifFences* iif, const IifConfig& ic, const QuantCal& qc,
               const char* req_backend, const char* nn_device, const char* nn_mem)
      : Executor(p), m_(m), p_(p), iif_(iif), ic_(ic), qc_(qc), req_(req_backend), nn_device_(nn_device),
        nn_mem_req_(nn_mem),
        stage_in_(m.d), stage_out_(m.d), ones_(m.d, 1.0f), stage_in_u8_(m.d), stage_out_u8_(m.d) {}
  ~LiveExecutor() override { shutdown(); }

  const char* name() const override {
    return tpu_ == TPU_NNAPI ? "live_vulkan_nnapi" : (tpu_ == TPU_OB ? "live_vulkan_openbuenos" : "live_vulkan_cpu_tpu");
  }
  const char* tpu_name() const { return tpu_ == TPU_NNAPI ? "nnapi" : (tpu_ == TPU_OB ? "openbuenos" : "cpu"); }
  bool quant() const { return tpu_ == TPU_NNAPI; }
  const std::string& fallback_reason() const { return fallback_reason_; }
  const char* nn_device() const { return nn_.device_name(); }
  int64_t nn_feature_level() const { return nn_.device_feature_level(); }
  const std::string& nn_mem_mode() const { return nn_mem_mode_; }
  const std::string& nn_mem_fallback() const { return mem_fallback_reason_; }
  const std::string& staged_mem_mode() const { return staged_mem_mode_; }
  const std::string& staged_mem_fallback() const { return staged_fallback_reason_; }
  const char* vk_ext_qf_name() const { return vk_.has_qf_foreign ? "foreign_ext" : "none_host_only"; }
  uint64_t vk_ownership_barriers() const { return vk_.ownership_barriers; }
  bool nn_reusable() const { return nn_.reusable(); }
  bool nn_fenced() const { return nn_.fenced_api(); }
  const char* nn_fenced_dmabuf_policy() const { return nn_.fenced_policy(); }
  uint64_t nn_fenced_refusals() const { return nn_.fenced_refusals(); }
  uint64_t nn_exec_start_calls() const { return nn_.exec_start_calls(); }
  /* Debug-only opt-in to fenced DMA-BUF execution on an EdgeTPU (see nnapi_fenced_dmabuf_block_reason()). */
  void set_allow_edgetpu_dmabuf_fenced_probe(bool on) { allow_edgetpu_dmabuf_probe_ = on; }
  /*
   * The NNAPI chain imports the IIF gate into the GPU queue, which needs a working
   * FS_IIF_FENCE_BRIDGE_DMA sync_file (IifProbe::bridge_dma_ok). Raw kernel IIF
   * without the bridge stays available for the CPU-proxy handoffs only.
   */
  bool iif_gate() const { return tpu_ == TPU_NNAPI && iif_nnapi_gate_enabled(iif_->kind(), iif_bridge_dma_ok_); }
  void set_iif_bridge_dma_ok(bool ok) { iif_bridge_dma_ok_ = ok; }

  const char* arm_unavailable(Arm arm) const override {
    if (tpu_ == TPU_NNAPI) {
      /* Never alias the zero-copy tensors from the CPU: no isolated staging -> no host_staged arm. */
      if (arm == ARM_HOST_STAGED) return staged_isolated() ? nullptr : "host_staged_isolated_staging_unavailable";
      /* EdgeTPU x dmabuf_fd x fenced execution: skipped before any dispatch (shared HAL crash). */
      if (const char* why = nn_.fenced_block_reason()) return why;
      if (!vk_.has_sem_fd) return "vk_external_semaphore_sync_fd_unavailable";
      if (const char* why = nn_.fenced_feature_level_block_reason()) return why;
      if (!nn_.fenced_api()) return "nnapi_fenced_execution_unavailable";
      if (arm == ARM_R_IIF && sem_in_.size() != m_.layers + 1u) return "vk_chain_semaphores_unavailable";
      return nullptr;
    }
    if (arm == ARM_SYNC_FILE && !vk_.has_sem_fd) return "vk_external_semaphore_sync_fd_unavailable";
    if (arm == ARM_R_IIF && !iif_cpu_proxy_available(iif_->kind())) return "iif_unavailable";
    return nullptr;
  }
  const VkRunner& vk() const { return vk_; }

  bool init(const char* preferred, const char* heap, const char* dive, std::string* err) {
    const uint32_t L = m_.layers;
    /*
     * Descriptor sets per layer: GEMV + RMSNorm, the QUANT8 quant + dequant
     * bridge, and the isolated host_staged quant + dequant bridge = 6 sets
     * (24 storage-buffer descriptors). The TPU backend is chosen after Vulkan
     * init, so the pool always budgets the maximum.
     */
    if (!vk_.init(preferred, 6u * L, err)) return false;
    const uint32_t n_small = SLOT_PARAM_BASE + 2u * L;
    vsmall_.resize(n_small);
    vw_.resize(L);
    for (uint32_t s = 0u; s < n_small; ++s) {
      if (!vk_.import_dmabuf(p_->sbuf(s), &vsmall_[s], err)) return false;
    }
    for (uint32_t l = 0u; l < L; ++l) {
      if (!vk_.import_dmabuf(p_->wbuf(l), &vw_[l], err)) return false;
    }
    if (!select_tpu(heap, dive, err)) return false;
    gemv_sets_.resize(L);
    norm_sets_.resize(L);
    for (uint32_t l = 0u; l < L; ++l) {
      const VkDmaBuffer* g[4] = {&vsmall_[SLOT_X], &vw_[l], &vsmall_[SLOT_H], &vsmall_[p_->mid_slot(l)]};
      const VkDmaBuffer* n[4] = {&vsmall_[p_->out_slot(l)], &vsmall_[p_->scale_slot(l)], &vsmall_[SLOT_X],
                                 &vsmall_[p_->gamma_slot(l)]};
      if (!vk_.alloc_set(g, &gemv_sets_[l]) || !vk_.alloc_set(n, &norm_sets_[l])) {
        *err = "vkAllocateDescriptorSets failed";
        return false;
      }
    }
    if (quant()) {
      q_sets_.resize(L);
      deq_sets_.resize(L);
      for (uint32_t l = 0u; l < L; ++l) {
        const uint32_t pp = l & 1u;
        const VkDmaBuffer* q[4] = {&vsmall_[p_->mid_slot(l)], &qmid_[pp].vk, &vsmall_[SLOT_H], &vsmall_[SLOT_H]};
        const VkDmaBuffer* dq[4] = {&qout_[pp].vk, &vsmall_[p_->out_slot(l)], &vsmall_[SLOT_H], &vsmall_[SLOT_H]};
        if (!vk_.alloc_set(q, &q_sets_[l]) || !vk_.alloc_set(dq, &deq_sets_[l])) {
          *err = "vkAllocateDescriptorSets(quant8 bridge) failed";
          return false;
        }
      }
      if (staged_isolated()) {
        hq_sets_.resize(L);
        hdeq_sets_.resize(L);
        for (uint32_t l = 0u; l < L; ++l) {
          const uint32_t pp = l & 1u;
          const VkDmaBuffer* q[4] = {&vsmall_[p_->mid_slot(l)], &hmid_[pp].vk, &vsmall_[SLOT_H], &vsmall_[SLOT_H]};
          const VkDmaBuffer* dq[4] = {&hout_[pp].vk, &vsmall_[p_->out_slot(l)], &vsmall_[SLOT_H], &vsmall_[SLOT_H]};
          if (!vk_.alloc_set(q, &hq_sets_[l]) || !vk_.alloc_set(dq, &hdeq_sets_[l])) {
            *err = "vkAllocateDescriptorSets(host-staged quant8 bridge) failed";
            return false;
          }
        }
      }
    }
    cmds_.resize(L + 1u);
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = vk_.cmd_pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = L + 1u;
    if (vk_.vkAllocateCommandBuffers(vk_.device, &cai, cmds_.data()) != VK_SUCCESS) {
      *err = "vkAllocateCommandBuffers failed";
      return false;
    }
    if (quant() && staged_isolated()) {
      hcmds_.resize(L + 1u);
      if (vk_.vkAllocateCommandBuffers(vk_.device, &cai, hcmds_.data()) != VK_SUCCESS) {
        *err = "vkAllocateCommandBuffers(host-staged) failed";
        return false;
      }
      for (uint32_t l = 0u; l <= L; ++l) {
        const VkDescriptorSet ns = (l > 0u) ? norm_sets_[l - 1u] : VK_NULL_HANDLE;
        const VkDescriptorSet gs = (l < L) ? gemv_sets_[l] : VK_NULL_HANDLE;
        if (!vk_.record_q(hcmds_[l], (l > 0u) ? hdeq_sets_[l - 1u] : VK_NULL_HANDLE, ns, gs,
                          (l < L) ? hq_sets_[l] : VK_NULL_HANDLE, m_.d, m_.eps, (l > 0u) ? &qc_.y[l - 1u] : nullptr,
                          (l < L) ? &qc_.a[l] : nullptr, (l > 0u) ? hout_[(l - 1u) & 1u].vk.buffer : VK_NULL_HANDLE,
                          (l < L) ? hmid_[l & 1u].vk.buffer : VK_NULL_HANDLE)) {
          *err = "Vulkan command buffer recording (host-staged) failed";
          return false;
        }
      }
    }
    for (uint32_t l = 0u; l <= L; ++l) {
      const VkDescriptorSet ns = (l > 0u) ? norm_sets_[l - 1u] : VK_NULL_HANDLE;
      const VkDescriptorSet gs = (l < L) ? gemv_sets_[l] : VK_NULL_HANDLE;
      bool rok;
      if (quant()) {
        rok = vk_.record_q(cmds_[l], (l > 0u) ? deq_sets_[l - 1u] : VK_NULL_HANDLE, ns, gs,
                           (l < L) ? q_sets_[l] : VK_NULL_HANDLE, m_.d, m_.eps, (l > 0u) ? &qc_.y[l - 1u] : nullptr,
                           (l < L) ? &qc_.a[l] : nullptr, (l > 0u) ? qout_[(l - 1u) & 1u].vk.buffer : VK_NULL_HANDLE,
                           (l < L) ? qmid_[l & 1u].vk.buffer : VK_NULL_HANDLE);
      } else {
        /* W8A16: Y[l-1] (out slot) is TPU-written, A[l] (mid slot) is TPU-read. */
        rok = vk_.record(cmds_[l], ns, gs, m_.d, m_.eps,
                         (l > 0u) ? vsmall_[p_->out_slot(l - 1u)].buffer : VK_NULL_HANDLE,
                         (l < L) ? vsmall_[p_->mid_slot(l)].buffer : VK_NULL_HANDLE);
      }
      if (!rok) {
        *err = "Vulkan command buffer recording failed";
        return false;
      }
    }
    return true;
  }

  void mark_live_fence_timeout(const std::string& why) {
    gpu_queue_blocked_ = true;
    mark_fence_timeout(why);
  }

  /* Cross-thread poll() of one real sync_file fd (same accounting as the NNAPI sync_file_poll arm). */
  bool wait_on_waiter(int fd, int timeout_ms, TokenCounters* c, bool* timed_out = nullptr) {
    const uint64_t tw = now_ns();
    const bool ok = waiter_.wait(fd, timeout_ms, timed_out);
    c->host_wait_us += us_since(tw);
    c->userspace_fence_polls += 1u;
    c->userspace_wakeups += 1u;
    return ok;
  }

  bool run_token(Arm arm, uint32_t tok, float* out_hidden, TokenCounters* c, std::string* err) override {
    if (tpu_ == TPU_NNAPI) return run_token_nnapi(arm, tok, out_hidden, c, err);
    /* W8A16 sync_file_poll waits on FdWaiter; setup_nnapi() is the only other starter. */
    if (arm == ARM_SYNC_FILE) waiter_.start();
    const uint32_t d = m_.d;
    fs_context_t* ctx = p_->ctx;
    fs_dmabuf_t* xb = p_->sbuf(SLOT_X);
    if (!cpu_write(ctx, xb, m_.embed.data() + static_cast<size_t>(tok) * d, d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "embedding upload failed";
      return false;
    }
    const uint32_t proxy_ip_gpu = (iif_->kind() == FS_IIF_BACKEND_KERNEL) ? ic_.ap_ip : ic_.gpu_ip;
    for (uint32_t l = 0u; l < m_.layers; ++l) {
      const uint32_t pp = l & 1u;
      fs_dmabuf_t* mid = p_->sbuf(p_->mid_slot(l));
      fs_dmabuf_t* out = p_->sbuf(p_->out_slot(l));
      fs_iova_submission_t sm{}, so{};
      if (!slot_begin(p_->small, p_->mid_slot(l), FS_DEV_GPU_VK, &sm)) {
        *err = "pool submit(mid, GPU) rejected";
        return false;
      }
      /* ---- GPU stage (norm of l-1 + GEMV of l) and GPU -> TPU handoff ---- */
      bool ok = true;
      bool wait_to = false;
      if (arm == ARM_HOST_STAGED) {
        ok = vk_.submit(cmds_[l], -1, nullptr, true, c);
        ok = ok && vk_.wait_fence(c, &wait_to);
        if (wait_to) {
          const std::string msg = "GPU VkFence timed out at layer " + std::to_string(l);
          mark_live_fence_timeout(msg);
          *err = msg;
          return false;
        }
        ok = ok && slot_end(p_->small, &sm, -1) &&
             cpu_read(ctx, mid, stage_in_.data(), d * sizeof(float), &c->cpu_dma_syncs);
        c->inter_ip_host_copies += 1u;
      } else if (arm == ARM_SYNC_FILE) {
        /* GPU -> TPU: waiter-thread poll() of a real exported Vulkan SYNC_FD. */
        int g2t = -1;
        ok = vk_.submit(cmds_[l], -1, &g2t, false, c); /* fails if the SYNC_FD export fails */
        if (ok && g2t >= 0) ok = wait_on_waiter(g2t, 5000, c, &wait_to);
        if (g2t >= 0) close(g2t);
        if (wait_to) {
          const std::string msg = "GPU -> TPU sync_file poll timed out at layer " + std::to_string(l);
          mark_live_fence_timeout(msg);
          *err = msg;
          return false;
        }
        ok = ok && slot_end(p_->small, &sm, -1);
        c->fence_handoffs += 1u;
      } else {
        int g2t = -1;
        ok = vk_.submit(cmds_[l], -1, &g2t, !vk_.has_sem_fd, c);
        /*
         * CPU proxy: observe GPU completion, then signal the IIF the TPU side waits on.
         * g2t == -1 is an already-signaled Vulkan SYNC_FD payload: do not poll it.
         */
        if (ok && vk_.has_sem_fd) {
          if (g2t >= 0) {
            ok = poll_sync_fd_timed(g2t, 5000, c, &wait_to);
            c->userspace_fence_polls += 1u;
          }
        } else if (ok) {
          ok = vk_.wait_fence(c, &wait_to);
        }
        if (g2t >= 0) close(g2t);
        if (wait_to) {
          const std::string msg = "GPU -> TPU fence wait timed out at layer " + std::to_string(l);
          mark_live_fence_timeout(msg);
          *err = msg;
          return false;
        }
        ok = ok && iif_handoff(iif_, proxy_ip_gpu, ic_.timeout_ms, c, err) && slot_end(p_->small, &sm, -1);
      }
      if (!ok) {
        if (err->empty()) *err = "GPU stage / GPU->TPU handoff failed at layer " + std::to_string(l);
        return false;
      }
      /* ---- EdgeTPU W8A16 FFN stage ---- */
      if (!slot_begin(p_->small, p_->out_slot(l), FS_DEV_TPU, &so)) {
        *err = "pool submit(out, TPU) rejected";
        return false;
      }
      const int8_t* wf = m_.w_ffn.data() + static_cast<size_t>(l) * d * d;
      if (!run_tpu(arm == ARM_HOST_STAGED, wf, pp, mid, out, c, err)) return false;
      if (arm == ARM_HOST_STAGED) {
        ok = cpu_write(ctx, out, stage_out_.data(), d * sizeof(float), &c->cpu_dma_syncs) &&
             slot_end(p_->small, &so, -1);
        c->inter_ip_host_copies += 1u;
      } else if (tpu_ == TPU_CPU) {
        /*
         * --tpu-backend cpu: run_tpu() already wrote Y[l] synchronously on this
         * thread inside its DMA_BUF_IOCTL_SYNC bracket. No producer fence exists,
         * so exporting the DMA-BUF reservation fence could only return an
         * already-signaled stub, and a CPU-proxy IIF would gate nothing. Both
         * fenced arms report the hop as synchronous instead of as a fenced handoff.
         */
        ok = slot_end(p_->small, &so, -1);
        c->synchronous_cpu_hops += 1u;
      } else {
        /*
         * --tpu-backend openbuenos: ob_gemm_matmul_f32_w8a16_dmabuf() waits
         * synchronously for EdgeTPU completion before returning. Do not export or
         * poll a DMA-BUF fence or create a no-op CPU-proxy IIF after synchronous
         * completion; count the TPU -> GPU hop as synchronous (L per token) and
         * count only the GPU -> TPU Vulkan fence in fence_handoffs (L per token).
         */
        ok = slot_end(p_->small, &so, -1);
        c->synchronous_tpu_hops += 1u;
      }
      if (!ok) {
        if (err->empty()) *err = "TPU->GPU handoff failed at layer " + std::to_string(l);
        return false;
      }
    }
    /* Final residual + RMSNorm of layer L-1, then CPU readback at the token boundary. */
    bool fin_to = false;
    if (!vk_.submit(cmds_[m_.layers], -1, nullptr, true, c) || !vk_.wait_fence(c, &fin_to)) {
      if (fin_to) {
        const std::string msg = "final GPU norm VkFence timed out";
        mark_live_fence_timeout(msg);
        *err = msg;
      } else {
        *err = "final GPU norm submit failed";
      }
      return false;
    }
    if (!cpu_read(ctx, xb, out_hidden, d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "hidden-state readback failed";
      return false;
    }
    return true;
  }

  void on_taint() override { nn_.abandon_in_flight(); }

  void shutdown() {
    waiter_.stop();
    if (tainted() || gpu_queue_blocked_ || iif_gate_blocks_queue_ || last_failure_timed_out()) {
      /*
       * Do not vkQueueWaitIdle/vkDeviceWaitIdle or destroy Vulkan/NNAPI/DMA-BUF
       * objects while completion is unproven; preserve the NNAPI object graph
       * through process exit.
       */
      nn_.abandon_in_flight();
      return;
    }
    vk_.wait_idle();
#ifdef FREESCHED_HAVE_LIBOPENBUENOS
    shutdown_ob();
#endif
    (void)ones_.size(); /* host-staged EdgeTPU tile scale vector (libopenbuenos builds) */
    nn_.free_layers();
    release_qbufs();
    nn_.shutdown();
    for (VkSemaphore& s : sem_in_) vk_.destroy_semaphore(&s);
    for (VkSemaphore& s : sem_out_) vk_.destroy_semaphore(&s);
    sem_in_.clear();
    sem_out_.clear();
    for (VkDmaBuffer& b : vsmall_) vk_.destroy_buffer(&b);
    for (VkDmaBuffer& b : vw_) vk_.destroy_buffer(&b);
    vsmall_.clear();
    vw_.clear();
    vk_.shutdown();
  }

  uint64_t ob_upfront_maps() const { return ob_upfront_maps_; }
  uint32_t ob_prewarmed_layers() const { return ob_prewarmed_layers_; }
  uint64_t ahb_allocs() const { return ahb_.allocs; }
  uint32_t nn_ahb_registrations() const { return nn_ahb_registrations_; }

 private:
  /* ---- TPU backend auto-selection: openbuenos (Tensor G5 node) -> NNAPI accelerator -> error ---- */
  bool select_tpu(const char* heap, const char* dive, std::string* err) {
    if (req_ == "cpu") {
      tpu_ = TPU_CPU;
      return true;
    }
    /*
     * Zero-copy GPU<->EdgeTPU sharing needs VK_QUEUE_FAMILY_FOREIGN_EXT ownership
     * transfers; VK_QUEUE_FAMILY_EXTERNAL cannot name the EdgeTPU, so the shared
     * tensor contents would be undefined. Refuse the accelerator path cleanly.
     */
    if (!vk_.has_qf_foreign) {
      (void)heap;
      (void)dive;
      *err = std::string("VK_EXT_queue_family_foreign unsupported by '") + vk_.device_name +
             "': GPU<->EdgeTPU zero-copy accelerator path unavailable (try --tpu-backend cpu)";
      return false;
    }
    if (req_ == "openbuenos" || req_ == "auto") {
      std::string ob_err;
#ifdef FREESCHED_HAVE_LIBOPENBUENOS
      if (init_ob(heap, dive, &ob_err)) {
        tpu_ = TPU_OB;
        return true;
      }
      shutdown_ob();
#else
      (void)heap;
      (void)dive;
      ob_err = "built without FREESCHED_HAVE_LIBOPENBUENOS";
#endif
      if (req_ == "openbuenos") {
        *err = ob_err + " (try --tpu-backend nnapi or cpu)";
        return false;
      }
      fallback_reason_ = "openbuenos: " + ob_err;
    } else {
      (void)heap;
      (void)dive;
    }
    std::string nn_err;
    if (setup_nnapi(&nn_err)) {
      tpu_ = TPU_NNAPI;
      return true;
    }
    *err = (fallback_reason_.empty() ? std::string() : fallback_reason_ + "; ") + "nnapi: " + nn_err +
           " (try --tpu-backend cpu)";
    return false;
  }

#ifdef FREESCHED_HAVE_LIBOPENBUENOS
  static std::string sanitize_ob_error(std::string s) {
    const std::string needle = std::string("/data") + "/local" + "/tmp/";
    size_t pos = 0u;
    while ((pos = s.find(needle, pos)) != std::string::npos) {
      s.replace(pos, needle.size(), "<device-tmp>/");
      pos += 13u;
    }
    return s;
  }

  bool init_ob(const char* heap, const char* dive, std::string* err) {
    ob_config_t cfg = ob_config_default();
    cfg.mock_mode = 0;
    cfg.dma_heap_path = heap;
    cfg.perf_mode = 5u;
    if (ob_context_create(&cfg, &ob_) != OB_OK || !ob_) {
      *err = "ob_context_create failed (no Tensor G5 EdgeTPU node)";
      ob_ = nullptr;
      return false;
    }
    if (ob_gemm_register_builtin_emitter(ob_, dive) != OB_OK) {
      *err = sanitize_ob_error(std::string("ob_gemm_register_builtin_emitter failed: ") + ob_context_last_error(ob_));
      return false;
    }
    for (uint32_t pp = 0u; pp < 2u; ++pp) {
      if (!ob_map(p_->sbuf(p_->mid_slot(pp)), &mid_iova_[pp]) || !ob_map(p_->sbuf(p_->out_slot(pp)), &out_iova_[pp])) {
        *err = sanitize_ob_error(std::string("ob_dmabuf_map failed: ") + ob_context_last_error(ob_));
        return false;
      }
    }
    /*
     * Pre-warm every layer's libopenbuenos packed weight cache strictly BEFORE
     * fs_iova_pool_enter_hot_loop() (even when --warmup 0): ob_gemm_matmul_f32_w8a16_dmabuf
     * lazily packs and IOVA-maps per-layer weight buffers inside ob_context_t on
     * first use, so one full pass across all L layers keeps those allocations and
     * mappings out of the hot loop.
     */
    const uint32_t d = m_.d;
    std::vector<float> zeros(d, 0.0f);
    uint64_t dummy_sync = 0u;
    if (!cpu_write(p_->ctx, p_->sbuf(p_->mid_slot(0u)), zeros.data(), d * sizeof(float), &dummy_sync)) {
      *err = "libopenbuenos weight pre-warm zero-fill failed";
      return false;
    }
    ob_prewarmed_layers_ = 0u;
    for (uint32_t l = 0u; l < m_.layers; ++l) {
      const int8_t* wf = m_.w_ffn.data() + static_cast<size_t>(l) * d * d;
      ob_invoke_stats_t st{};
      const ob_status_t rc = ob_gemm_matmul_f32_w8a16_dmabuf(ob_, mid_iova_[0u], d * sizeof(float), wf, d, d,
                                                            out_iova_[0u], d * sizeof(float), &st);
      if (rc != OB_OK) {
        *err = sanitize_ob_error(std::string("libopenbuenos weight pre-warm failed at layer ") + std::to_string(l) +
                                 ": " + ob_status_string(rc) + " (" + ob_context_last_error(ob_) + ")");
        return false;
      }
      ob_prewarmed_layers_ += 1u;
    }
    return true;
  }

  void shutdown_ob() {
    if (ob_) {
      for (uint32_t pp = 0u; pp < 2u; ++pp) {
        if (mid_iova_[pp]) (void)ob_dmabuf_unmap(ob_, mid_iova_[pp]);
        if (out_iova_[pp]) (void)ob_dmabuf_unmap(ob_, out_iova_[pp]);
        mid_iova_[pp] = out_iova_[pp] = 0u;
      }
      ob_context_destroy(ob_);
      ob_ = nullptr;
    }
    ob_upfront_maps_ = 0u;
    ob_prewarmed_layers_ = 0u;
  }

  bool ob_map(fs_dmabuf_t* b, uint64_t* out_iova) {
    const off_t len = lseek(b->dmabuf_fd, 0, SEEK_END);
    const uint64_t sz = (len > 0 && static_cast<size_t>(len) >= b->size) ? static_cast<uint64_t>(len)
                                                                         : static_cast<uint64_t>(b->size);
    if (ob_dmabuf_map(ob_, b->dmabuf_fd, 0u, sz, OB_BUF_BIDIRECTIONAL, out_iova) != OB_OK) return false;
    ob_upfront_maps_ += 1u;
    return true;
  }
#endif

  /* ---- NNAPI accelerator stage (Tensor G6 google-edgetpu and other NNAPI NPUs) ---- */
  bool setup_nnapi(std::string* err) {
    const uint32_t L = m_.layers, d = m_.d;
    if (!nn_.init(nn_device_.c_str(), err)) return false;
    for (uint32_t l = 0u; l < L; ++l) {
      if (!nn_.compile_layer(m_.w_ffn.data() + static_cast<size_t>(l) * d * d, d, qc_.a[l], qc_.y[l], err)) {
        return false;
      }
    }
    const size_t qbytes = round_up(static_cast<size_t>(d), 4096u);
    bool ahb_ok = false;
    if (nn_mem_req_ != "dmabuf") {
      std::string ahb_err;
#if defined(__ANDROID__)
      if (!ahb_.load()) {
        ahb_err = "AHardwareBuffer entry points unavailable";
      } else {
        ahb_ok = true;
        for (uint32_t i = 0u; i < 4u && ahb_ok; ++i) {
          QBuf& q = (i < 2u) ? qmid_[i] : qout_[i - 2u];
          q.bytes = qbytes;
          if (!ahb_.alloc_blob(qbytes, FS_AHB_USAGE_GPU_DATA_BUFFER | FS_AHB_USAGE_CPU_READ_OFTEN |
                                           FS_AHB_USAGE_CPU_WRITE_OFTEN,
                               &q.ahb, &q.fd)) {
            ahb_err = "AHardwareBuffer_allocate(BLOB, GPU_DATA_BUFFER) failed";
            ahb_ok = false;
          } else if (!vk_.import_fd(q.fd, qbytes, &q.vk, &ahb_err)) {
            ahb_err = "Vulkan import of AHB DMA-BUF: " + ahb_err;
            ahb_ok = false;
          } else if (!nn_.import_ahb(q.ahb, &q.nn_mem)) {
            ahb_err = "ANeuralNetworksMemory_createFromAHardwareBuffer failed";
            ahb_ok = false;
          }
        }
      }
#else
      ahb_err = "AHardwareBuffer requires Android";
#endif
      if (!ahb_ok) {
        release_qbufs();
        if (nn_mem_req_ == "ahb") {
          *err = ahb_err;
          return false;
        }
        mem_fallback_reason_ = ahb_err;
      }
    }
    if (ahb_ok) {
      nn_.set_fenced_memory(false, allow_edgetpu_dmabuf_probe_);
      nn_mem_mode_ = "ahb_blob_gpu_data_buffer";
      nn_ahb_registrations_ = 4u; /* ANeuralNetworksMemory_createFromAHardwareBuffer, once, before the hot loop */
    } else {
      /*
       * dmabuf_fd shared tensors (explicit --nnapi-mem dmabuf, or the automatic
       * fallback after an AHB failure). On an EdgeTPU the first fenced execution
       * over these memories crashed the shared HAL, so unless the debug probe is
       * explicitly allowed the tensors are imported for the GPU only: NNAPI never
       * sees them, no fenced execution is created, and both fenced arms are
       * reported unavailable before dispatch.
       */
      nn_.set_fenced_memory(true, allow_edgetpu_dmabuf_probe_);
      const bool nn_blocked = nn_.fenced_block_reason() != nullptr;
      if (nn_blocked) {
        const std::string why = std::string(FS_NN_FENCED_DMABUF_BLOCKED) + " (" + nn_.device_name() +
                                "): fenced dmabuf_fd execution is disabled before dispatch; pass "
                                "--allow-edgetpu-dmabuf-fenced-probe to probe it";
        mem_fallback_reason_ = mem_fallback_reason_.empty() ? why : mem_fallback_reason_ + "; " + why;
      }
      for (uint32_t i = 0u; i < 4u; ++i) {
        QBuf& q = (i < 2u) ? qmid_[i] : qout_[i - 2u];
        q.pool = p_->sbuf((i < 2u) ? p_->qmid_slot(i) : p_->qout_slot(i - 2u));
        q.fd = q.pool->dmabuf_fd;
        q.bytes = q.pool->size;
        if (!vk_.import_dmabuf(q.pool, &q.vk, err)) return false;
        if (!nn_blocked && !nn_.import_fd(q.fd, q.bytes, &q.nn_mem)) {
          *err = "ANeuralNetworksMemory_createFromFd(DMA-BUF) failed";
          return false;
        }
      }
      nn_mem_mode_ = "dmabuf_fd";
      nn_zero_copy_bound_ = !nn_blocked;
    }
    /*
     * Live-silicon rule (Tensor G6): the zero-copy GPU<->EdgeTPU tensors must
     * never be CPU-accessed. A CPU lock+read/write of a shared tensor (even
     * correctly bracketed by AHardwareBuffer_lock/unlock) leaves cache state
     * that a later device-only GPU->EdgeTPU->GPU handoff observes as stale data
     * (cos 0.16..0.88 instead of 0.9998). The host_staged arm therefore copies
     * through its own CPU-visible bridge tensors.
     */
    if (!setup_staged_qbufs(qbytes, &staged_fallback_reason_)) {
      /* Fail closed: host_staged is reported unavailable instead of CPU-touching the zero-copy tensors. */
      staged_mem_mode_ = "unavailable";
    }
    std::vector<void*> in(L), out(L);
    for (uint32_t l = 0u; l < L; ++l) {
      in[l] = qmid_[l & 1u].nn_mem;
      out[l] = qout_[l & 1u].nn_mem;
    }
    if (nn_zero_copy_bound_ && !nn_.bind_zero_copy(in, out, err)) return false;
    if (!vk_.init_quant(err)) return false;
    if (vk_.has_sem_fd) {
      sem_in_.assign(L + 1u, VK_NULL_HANDLE);
      sem_out_.assign(L, VK_NULL_HANDLE);
      bool sok = true;
      for (VkSemaphore& s : sem_in_) sok = sok && vk_.make_semaphore(false, &s);
      for (VkSemaphore& s : sem_out_) sok = sok && vk_.make_semaphore(true, &s);
      if (!sok) {
        for (VkSemaphore& s : sem_in_) vk_.destroy_semaphore(&s);
        for (VkSemaphore& s : sem_out_) vk_.destroy_semaphore(&s);
        sem_in_.clear();
        sem_out_.clear();
      }
    }
    waiter_.start();
    return true;
  }

  /* Allocates the host_staged-only QUANT8 bridge tensors (CPU-visible AHB BLOBs). */
  bool setup_staged_qbufs(size_t qbytes, std::string* why) {
#if defined(__ANDROID__)
    if (!ahb_.ok && !ahb_.load()) {
      *why = "AHardwareBuffer entry points unavailable";
      return false;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
      QBuf& q = (i < 2u) ? hmid_[i] : hout_[i - 2u];
      q.bytes = qbytes;
      std::string e;
      if (!ahb_.alloc_blob(qbytes, FS_AHB_USAGE_GPU_DATA_BUFFER | FS_AHB_USAGE_CPU_READ_OFTEN |
                                       FS_AHB_USAGE_CPU_WRITE_OFTEN,
                           &q.ahb, &q.fd)) {
        *why = "AHardwareBuffer_allocate(host_staged bridge) failed";
        release_staged_qbufs();
        return false;
      }
      if (!vk_.import_fd(q.fd, qbytes, &q.vk, &e)) {
        *why = "Vulkan import of host_staged bridge: " + e;
        release_staged_qbufs();
        return false;
      }
    }
    staged_mem_mode_ = "isolated_ahb_blob";
    return true;
#else
    (void)qbytes;
    *why = "isolated host_staged bridge requires Android AHardwareBuffer";
    return false;
#endif
  }

  void release_one(QBuf* q) {
    if (q->nn_mem) nn_.free_mem(q->nn_mem);
    vk_.destroy_buffer(&q->vk);
#if defined(__ANDROID__)
    if (q->ahb && ahb_.release) ahb_.release(q->ahb);
#endif
    *q = QBuf{};
  }

  void release_staged_qbufs() {
    for (uint32_t i = 0u; i < 2u; ++i) {
      release_one(&hmid_[i]);
      release_one(&hout_[i]);
    }
  }

  void release_qbufs() {
    for (uint32_t i = 0u; i < 4u; ++i) release_one((i < 2u) ? &qmid_[i] : &qout_[i - 2u]);
    release_staged_qbufs();
  }

  bool staged_isolated() const {
    for (uint32_t i = 0u; i < 2u; ++i) {
      if (hmid_[i].vk.buffer == VK_NULL_HANDLE || hout_[i].vk.buffer == VK_NULL_HANDLE) return false;
    }
    return true;
  }

  bool q_read(QBuf& q, void* dst, size_t n, TokenCounters* c) {
#if defined(__ANDROID__)
    if (q.ahb) {
      c->cpu_dma_syncs += 2u;
      return ahb_.read(q.ahb, dst, n);
    }
#endif
    return cpu_read(p_->ctx, q.pool, dst, n, &c->cpu_dma_syncs);
  }

  bool q_write(QBuf& q, const void* src, size_t n, TokenCounters* c) {
#if defined(__ANDROID__)
    if (q.ahb) {
      c->cpu_dma_syncs += 2u;
      return ahb_.write(q.ahb, src, n);
    }
#endif
    return cpu_write(p_->ctx, q.pool, src, n, &c->cpu_dma_syncs);
  }

  /* fs_iova_pool submissions of one stage, released together once its fence is observed. */
  struct SlotSubs {
    fs_iova_submission_t s[2]{};
    uint32_t             n = 0u;
  };
  bool subs_begin(uint32_t slot, fs_dev_t dev, SlotSubs* ss) {
    if (ss->n >= 2u || !slot_begin(p_->small, slot, dev, &ss->s[ss->n])) return false;
    ++ss->n;
    return true;
  }
  bool subs_end(SlotSubs* ss) {
    bool ok = true;
    for (uint32_t i = 0u; i < ss->n; ++i) ok = slot_end(p_->small, &ss->s[i], -1) && ok;
    ss->n = 0u;
    return ok;
  }
  /* True when the QUANT8 GPU<->EdgeTPU tensors are fs_iova_pool slots (dmabuf_fd), false for external AHBs. */
  bool nn_pool_tensors() const { return nn_mem_mode_ == "dmabuf_fd"; }
  /* GPU command buffer l (0..L) writes FP32 mid(l) (GEMV, l < L) and FP32 out(l-1) (dequant of Y[l-1], l > 0). */
  bool gpu_quant_slots_begin(uint32_t l, SlotSubs* ss) {
    bool ok = (l >= m_.layers) || subs_begin(p_->mid_slot(l), FS_DEV_GPU_VK, ss);
    ok = ok && (l == 0u || subs_begin(p_->out_slot(l - 1u), FS_DEV_GPU_VK, ss));
    if (!ok) (void)subs_end(ss);
    return ok;
  }
  /* EdgeTPU hop l reads QUANT8 A[l] (qmid) and writes QUANT8 Y[l] (qout): tracked when they are pool slots. */
  bool tpu_quant_slots_begin(uint32_t l, SlotSubs* ss) {
    if (!nn_pool_tensors()) return true;
    const bool ok = subs_begin(p_->qmid_slot(l), FS_DEV_TPU, ss) && subs_begin(p_->qout_slot(l), FS_DEV_TPU, ss);
    if (!ok) (void)subs_end(ss);
    return ok;
  }

  bool run_token_nnapi(Arm arm, uint32_t tok, float* out_hidden, TokenCounters* c, std::string* err) {
    const uint32_t d = m_.d;
    fs_context_t* ctx = p_->ctx;
    fs_dmabuf_t* xb = p_->sbuf(SLOT_X);
    if (!cpu_write(ctx, xb, m_.embed.data() + static_cast<size_t>(tok) * d, d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "embedding upload failed";
      return false;
    }
    if (arm == ARM_HOST_STAGED && (!staged_isolated() || hcmds_.size() != m_.layers + 1u)) {
      *err = "host_staged isolated staging unavailable (zero-copy tensors are never CPU-accessed)";
      return false;
    }
    if (arm == ARM_R_IIF) {
      if (!run_chain_riif(c, err)) return false;
    } else {
      for (uint32_t l = 0u; l < m_.layers; ++l) {
        const uint32_t pp = l & 1u;
        /* ---- GPU: [dequant+norm of l-1] + GEMV of l + quant A[l] -> GPU -> TPU handoff ---- */
        SlotSubs gsub, tsub;
        if (!gpu_quant_slots_begin(l, &gsub)) {
          *err = "pool submit(mid/out, GPU) rejected";
          return false;
        }
        bool ok = true;
        bool gpu_wait_to = false;
        if (arm == ARM_HOST_STAGED) {
          ok = vk_.submit(hcmds_[l], -1, nullptr, true, c);
          ok = ok && vk_.wait_fence(c, &gpu_wait_to);
          if (gpu_wait_to) {
            const std::string msg = "GPU VkFence timed out at layer " + std::to_string(l);
            mark_live_fence_timeout(msg);
            *err = msg;
            return false;
          }
          ok = ok && subs_end(&gsub) && q_read(hmid_[pp], stage_in_u8_.data(), d, c);
          c->inter_ip_host_copies += 1u;
        } else {
          int g2t = -1;
          ok = vk_.submit_ex(cmds_[l], -1, VK_NULL_HANDLE, &vk_.sem_export, &g2t, false, false, c);
          if (ok && g2t >= 0) ok = wait_on_waiter(g2t, 5000, c, &gpu_wait_to); /* userspace poll + cross-thread wakeup */
          if (g2t >= 0) close(g2t);
          if (gpu_wait_to) {
            const std::string msg = "GPU -> EdgeTPU sync_file poll timed out at layer " + std::to_string(l);
            mark_live_fence_timeout(msg);
            *err = msg;
            c->fence_handoffs += 1u;
            return false;
          }
          ok = ok && subs_end(&gsub);
          c->fence_handoffs += 1u;
        }
        if (!ok) {
          if (err->empty()) *err = "GPU stage / GPU->TPU handoff failed at layer " + std::to_string(l);
          return false;
        }
        /* ---- EdgeTPU QUANT8_ASYMM 1x1 CONV_2D (NNAPI) ---- */
        if (arm == ARM_HOST_STAGED) {
          /*
           * Synchronous NNAPI compute on host copies (counted in tpu_hw_us); the
           * isolated AHB bridge tensors it writes are outside fs_iova_pool.
           */
          const uint64_t tt = now_ns();
          ok = nn_.compute_host(l, stage_in_u8_.data(), stage_out_u8_.data(), err);
          c->nnapi_sync_call_us += us_since(tt);
          c->nnapi_sync_call_measured = true;
          ok = ok && q_write(hout_[pp], stage_out_u8_.data(), d, c);
          c->inter_ip_host_copies += 1u;
        } else {
          if (!tpu_quant_slots_begin(l, &tsub)) {
            *err = "pool submit(qmid/qout, TPU) rejected";
            return false;
          }
          int n2g = -1;
          NnInflight inf;
          double bus = 0.0;
          bool unf = false;
          ok = nn_start(l, -1, &n2g, &inf, &bus, &unf, err);
          c->nnapi_start_block_us += bus;
          c->dispatch_submit_us += bus;
          c->nnapi_dep_event_create_us += inf.dep_event_create_us;
          c->host_wait_us += inf.unfenced_wait_us;
          if (unf) c->nnapi_unfenced_hops += 1u;
          bool wait_timed_out = false;
          if (ok && n2g >= 0) {
            c->sync_files_exported += 1u;
            ok = wait_on_waiter(n2g, 5000, c, &wait_timed_out);
          }
          if (n2g >= 0) close(n2g);
          if (wait_timed_out) {
            /*
             * Bounded timeout recovery: do not call unbounded nn_.wait_done(),
             * do not release live NNAPI objects, and do not retire tsub slots.
             */
            const std::string msg = "NNAPI completion fence timed out at layer " + std::to_string(l) +
                                    " (skipped unbounded ANeuralNetworksEvent_wait and device drain)";
            mark_live_fence_timeout(msg);
            if (err->empty()) *err = msg;
            c->fence_handoffs += 1u;
            return false;
          }
          /*
           * wait_on_waiter() already counted the TPU completion poll in host_wait_us.
           * Start tw here so host_wait_us counts the poll once and check_done()/wait_done() once.
           */
          const uint64_t tw = now_ns();
          if (ok) {
            /* The fence signaled: confirm the NNAPI execution itself succeeded before consuming Y[l]. */
            std::string e;
            c->nnapi_event_checks += 1u;
            ok = nn_.check_done(&inf, &e);
            if (!ok) *err = "EdgeTPU layer " + std::to_string(l) + ": " + e;
          } else {
            nn_.wait_done(&inf);
          }
          c->host_wait_us += us_since(tw);
          nn_release(&inf);
          /*
           * The hop is drained here (never started, check_done() returned, or
           * wait_done() blocked until it finished), so its QUANT8 slots retire even
           * on failure: a failed arm must not leave them INFLIGHT for the next arm.
           */
          ok = subs_end(&tsub) && ok;
          c->fence_handoffs += 1u;
        }
        if (!ok) {
          if (err->empty()) *err = "TPU stage / TPU->GPU handoff failed at layer " + std::to_string(l);
          return false;
        }
      }
      /* Final dequant (writes FP32 out(L-1)) + residual + RMSNorm of layer L-1. */
      const VkCommandBuffer fin = (arm == ARM_HOST_STAGED) ? hcmds_[m_.layers] : cmds_[m_.layers];
      SlotSubs fsub;
      if (!gpu_quant_slots_begin(m_.layers, &fsub)) {
        *err = "pool submit(out, GPU) rejected";
        return false;
      }
      bool fin_to = false;
      if (!vk_.submit(fin, -1, nullptr, true, c) || !vk_.wait_fence(c, &fin_to)) {
        if (fin_to) {
          const std::string msg = "final GPU norm VkFence timed out";
          mark_live_fence_timeout(msg);
          *err = msg;
        } else {
          *err = "final GPU norm submit failed";
        }
        return false;
      }
      if (!subs_end(&fsub)) {
        *err = "final GPU norm slot retire failed";
        return false;
      }
    }
    if (!cpu_read(ctx, xb, out_hidden, d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "hidden-state readback failed";
      return false;
    }
    return true;
  }

  /*
   * r_iif: the whole token is enqueued as one kernel-resolved fence chain with
   * zero userspace poll() between layers:
   *   [AP-signaled dma_iif_fence gate] -> GPU(l) --SYNC_FD--> NNAPI(l)
   *   --sync fence fd--> GPU(l+1) ... -> GPU(final norm) -> one VkFence at the
   *   token boundary.
   * GPU -> TPU: vkGetSemaphoreFdKHR(SYNC_FD) -> ANeuralNetworksEvent_createFromSyncFenceFd
   * dependency of ANeuralNetworksExecution_startComputeWithDependencies.
   * TPU -> GPU: ANeuralNetworksEvent_getSyncFenceFd -> vkImportSemaphoreFdKHR.
   * When /dev/iif is usable AND its FS_IIF_FENCE_BRIDGE_DMA bridge works
   * (probe bridge_dma_ok), layer 0's GPU submission additionally waits on an
   * FS_IIF_CREATE_FENCE(AP, 1) fence, bridged to a sync_file with
   * FS_IIF_FENCE_BRIDGE_DMA and imported as a SYNC_FD semaphore; the AP
   * signals it right after the submit, and the fence fd is closed only after
   * the queue drained (vkQueueWaitIdle).
   */
  bool run_chain_riif(TokenCounters* c, std::string* err) {
    const uint32_t L = m_.layers;
    /*
     * Pool slots the chain uses, INFLIGHT until the token-boundary drain: the GPU
     * writes FP32 mid(pp) (GEMV) and FP32 out(pp) (dequant of Y); the EdgeTPU
     * reads QUANT8 A (qmid) and writes QUANT8 Y (qout). The QUANT8 tensors are
     * tracked only in dmabuf_fd mode, where they are fs_iova_pool slots. In AHB
     * mode they are external AHardwareBuffers registered with NNAPI once before
     * the hot loop and are not attributed to any pool slot.
     */
    fs_iova_submission_t subs[8]{};
    uint32_t nsubs = 0u;
    const uint32_t used_pp = (L > 1u) ? 2u : 1u;
    bool ok = true;
    for (uint32_t pp = 0u; pp < used_pp && ok; ++pp) {
      const uint32_t slots[4] = {p_->mid_slot(pp), p_->out_slot(pp), p_->qmid_slot(pp), p_->qout_slot(pp)};
      const fs_dev_t devs[4] = {FS_DEV_GPU_VK, FS_DEV_GPU_VK, FS_DEV_TPU, FS_DEV_TPU};
      const uint32_t n = nn_pool_tensors() ? 4u : 2u;
      for (uint32_t i = 0u; i < n && ok; ++i) {
        ok = slot_begin(p_->small, slots[i], devs[i], &subs[nsubs]);
        if (ok) ++nsubs;
      }
    }
    if (!ok) {
      for (uint32_t i = 0u; i < nsubs; ++i) (void)slot_end(p_->small, &subs[i], -1);
      *err = "pool submit(chain) rejected";
      return false;
    }
    /* Ungated sync-fence chain (0 IIF fences) when the bridge is unavailable. */
    const bool use_gate = iif_gate();
    int gate_fd = -1;
    bool gate_signaled = false;
    int wait_fd = -1;
    if (use_gate) {
      if (iif_->create(ic_.ap_ip, 1u, &gate_fd) != IIF_OK) {
        *err = "IIF gate create failed (" + std::string(iif_errno_reason(iif_->last_errno())) + ")";
        ok = false;
      } else if (iif_->submit_signaler(gate_fd) != IIF_OK) {
        *err = "IIF gate submit_signaler failed (" + std::string(iif_errno_reason(iif_->last_errno())) + ")";
        ok = false;
      } else if (iif_->bridge_sync_file(gate_fd, &wait_fd) != IIF_OK) {
        /*
         * The raw IIF fd is anon_inode:iif_file, not a sync_file, so Vulkan
         * SYNC_FD import rejects it; the GPU waits on the bridged sync_file.
         */
        *err = "IIF gate FS_IIF_FENCE_BRIDGE_DMA sync_file bridge failed (" +
               std::string(iif_errno_reason(iif_->last_errno())) + ")";
        ok = false;
      }
      if (!ok) {
        /* The gate was never imported into the GPU queue: signal (best effort) and close. */
        if (gate_fd >= 0) {
          (void)iif_->signal(gate_fd, -ECANCELED);
          iif_->destroy(gate_fd);
        }
        for (uint32_t i = 0u; i < nsubs; ++i) (void)slot_end(p_->small, &subs[i], -1);
        return false;
      }
    }
    std::vector<NnInflight> infl(L);
    const uint64_t chain_t0 = now_ns();
    for (uint32_t l = 0u; l < L && ok; ++l) {
      int g2t = -1;
      ok = vk_.submit_ex(cmds_[l], wait_fd, sem_in_[l], &sem_out_[l], &g2t, false, false, c);
      wait_fd = -1; /* imported (driver-owned) or closed by submit_ex */
      if (l == 0u && use_gate && (ok || vk_.export_replace_pending())) {
        /* The queue submit landed with the bridged dma_iif_fence imported. */
        iif_imported_gate_fd_ = gate_fd;
        iif_gate_blocks_queue_ = true;
      }
      if (l == 0u && use_gate) {
        /* GPU layer 0 now waits on the dma_iif_fence; the AP releases it. */
        if (iif_->signal(gate_fd, ok ? 0 : -ECANCELED) == IIF_OK) {
          gate_signaled = true;
          iif_gate_blocks_queue_ = false;
          if (ok) c->iif_fences += 1u;
        } else if (ok || vk_.export_replace_pending()) {
          *err = "IIF gate signal failed (" + std::string(iif_errno_reason(iif_->last_errno())) + ")";
          ok = false;
        }
      }
      if (!ok) {
        if (g2t >= 0) close(g2t);
        if (err->empty()) *err = "GPU submit (chain) failed at layer " + std::to_string(l);
        break;
      }
      int n2g = -1;
      double bus = 0.0;
      bool unf = false;
      ok = nn_start(l, g2t, &n2g, &infl[l], &bus, &unf, err);
      if (g2t >= 0) close(g2t); /* NNAPI dup'd the dependency fd */
      c->nnapi_start_block_us += bus;
      c->dispatch_submit_us += bus;
      c->nnapi_dep_event_create_us += infl[l].dep_event_create_us;
      c->host_wait_us += infl[l].unfenced_wait_us;
      if (unf) c->nnapi_unfenced_hops += 1u;
      if (n2g >= 0) c->sync_files_exported += 1u;
      c->fence_handoffs += 2u;
      wait_fd = n2g;
    }
    bool fence_timed_out = false;
    if (ok) {
      ok = vk_.submit_ex(cmds_[L], wait_fd, sem_in_[L], nullptr, nullptr, true, false, c);
      wait_fd = -1;
      if (ok) ok = vk_.wait_fence(c, &fence_timed_out); /* the single CPU wait of the token */
      if (!ok && err->empty()) {
        *err = fence_timed_out ? "final GPU norm (chain) VkFence timed out" : "final GPU norm (chain) failed";
      }
    } else if (wait_fd >= 0) {
      close(wait_fd); /* an NNAPI completion fence, never imported */
      wait_fd = -1;
    }
    c->pipelined_chain_us += us_since(chain_t0);
    c->pipelined_chains += 1u;
    if (use_gate && !gate_signaled && gate_fd >= 0 && iif_gate_blocks_queue_) {
      /* Fail-safe: release a GPU wait on the imported dma_iif_fence BEFORE any idle wait. */
      if (iif_->signal(gate_fd, -ECANCELED) == IIF_OK) {
        gate_signaled = true;
        iif_gate_blocks_queue_ = false;
      }
    }
    if (fence_timed_out) {
      /*
       * Bounded timeout recovery: VkFence timed out (e.g., an unsignaled TPU
       * completion fence stalled the chain). Skip unbounded vkQueueWaitIdle /
       * vkDeviceWaitIdle / ANeuralNetworksEvent_wait, keep unproven slots and
       * NNAPI events quarantined, and taint immediately.
       */
      const std::string msg =
          "r_iif chain VkFence timed out; skipped unbounded vkQueueWaitIdle/vkDeviceWaitIdle and "
          "ANeuralNetworksEvent_wait (in-flight slots and NNAPI events quarantined)";
      mark_live_fence_timeout(msg);
      if (err->empty()) *err = msg;
      return false;
    }
    if (!release_blocking_iif_gate(c, err)) return false;
    if (!vk_.replace_pending_signaled_export()) {
      const std::string msg = "SYNC_FD export left a signaled binary semaphore and replacing it failed";
      taint(msg);
      if (err->empty()) *err = msg;
      return false;
    }
    /* pvrsrvkm retires imported IIF fences asynchronously: drain before closing the gate fd. */
    if (use_gate || !ok) {
      const uint64_t tw = now_ns();
      vk_.wait_idle();
      c->host_wait_us += us_since(tw);
    }
    /*
     * Token boundary: the single VkFence wait above implies every NNAPI
     * completion fence signaled; confirm each layer's execution status before
     * freeing its event (a fence can signal for a failed execution).
     */
    const bool chain_ok = ok;
    for (uint32_t l = 0u; l < L; ++l) {
      NnInflight& inf = infl[l];
      const uint64_t tw = now_ns();
      if (chain_ok) {
        std::string e;
        c->nnapi_event_checks += 1u;
        const bool done_ok = nn_.check_done(&inf, &e);
        c->host_wait_us += us_since(tw);
        if (!done_ok) {
          if (ok) *err = "EdgeTPU layer " + std::to_string(l) + ": " + e;
          ok = false;
        }
      } else {
        nn_.wait_done(&inf);
        c->host_wait_us += us_since(tw);
      }
      nn_release(&inf);
    }
    if (use_gate && gate_fd >= 0) {
      if (gate_signaled) {
        iif_->destroy(gate_fd);
      } else {
        /* Never close an unsignaled imported dma_iif_fence: leak the fd and fail. */
        if (err->empty()) *err = "IIF gate could not be signaled; fence fd intentionally leaked";
        ok = false;
      }
    }
    for (uint32_t i = 0u; i < nsubs; ++i) ok = slot_end(p_->small, &subs[i], -1) && ok;
    if (!ok && err->empty()) *err = "r_iif chain failed";
    return ok;
  }

  /* NNAPI hop accounting: every started hop is released (after its wait) before run_token returns. */
  static bool nn_holds(const NnInflight& inf) { return inf.execution || inf.dep_event || inf.out_event; }
  bool nn_start(uint32_t l, int dep_fd, int* out_fd, NnInflight* inf, double* bus, bool* unf, std::string* err) {
    const bool ok = nn_.start(l, dep_fd, out_fd, inf, bus, unf, err);
    if (nn_holds(*inf)) ++nn_outstanding_;
    return ok;
  }
  void nn_release(NnInflight* inf) {
    if (nn_holds(*inf) && nn_outstanding_ > 0u) --nn_outstanding_;
    nn_.release(inf);
  }

  /*
   * Signal/cancel an imported IIF gate before any unbounded queue wait. If the
   * signal fails, the queue may still be blocked on it: bounded vkWaitForFences
   * only, taint, and do not retire in-flight slots.
   */
  bool release_blocking_iif_gate(TokenCounters* c, std::string* why) {
    if (!iif_gate_blocks_queue_) return true;
    if (iif_imported_gate_fd_ >= 0 && iif_->signal(iif_imported_gate_fd_, -ECANCELED) == IIF_OK) {
      iif_gate_blocks_queue_ = false;
      return true;
    }
    const uint64_t tw = now_ns();
    const VkResult vr = vk_.wait_fence_bounded(5000000000ull);
    if (c) c->host_wait_us += us_since(tw);
    gpu_queue_blocked_ = true;
    const std::string msg =
        "imported IIF gate could not be released; skipped vkQueueWaitIdle/vkDeviceWaitIdle after bounded "
        "vkWaitForFences (VkResult " +
        std::to_string(static_cast<int>(vr)) + ")";
    taint(msg);
    if (why) {
      if (!why->empty()) *why += "; ";
      *why += msg;
    }
    return false;
  }

  /*
   * Failure-recovery drain. Release any imported IIF gate first. vkDeviceWaitIdle
   * must return VK_SUCCESS (a lost or hung device cannot prove buffer reuse safe),
   * any active libopenbuenos context must drain all in-flight jobs
   * (ob_graph_wait_all == OB_OK), every NNAPI hop must have been waited and
   * released, and no IIF fence may still be open (an unsignaled gate is
   * intentionally leaked rather than closed, which also fails here). When the
   * gate cannot be released, this returns without vkDeviceWaitIdle.
   */
  bool quiesce(std::string* why) override {
    if (last_failure_timed_out() || gpu_queue_blocked_) {
      const std::string msg =
          "fence wait timed out or GPU queue blocked; skipped unbounded vkQueueWaitIdle/vkDeviceWaitIdle";
      taint(msg);
      if (why) {
        if (!why->empty()) *why += "; ";
        *why += msg;
      }
      return false;
    }
    if (!release_blocking_iif_gate(nullptr, why)) return false;
    if (!vk_.replace_pending_signaled_export()) {
      const std::string msg = "SYNC_FD export left a signaled binary semaphore and replacing it failed";
      taint(msg);
      if (why->empty()) *why = msg;
      else *why += "; " + msg;
      return false;
    }
    bool ok = true;
    const VkResult vr = vk_.device_wait_idle();
    if (vr != VK_SUCCESS) {
      *why = "vkDeviceWaitIdle returned " + std::to_string(static_cast<int>(vr));
      ok = false;
    }
#ifdef FREESCHED_HAVE_LIBOPENBUENOS
    if (ob_ != nullptr) {
      const ob_status_t orc = ob_graph_wait_all(ob_, 0u);
      if (orc != OB_OK) {
        const char* st = ob_status_string(orc);
        const char* last = ob_context_last_error(ob_);
        *why += std::string(why->empty() ? "" : "; ") + "ob_graph_wait_all returned " + (st ? st : "error") +
                (last && last[0] ? std::string(" (") + last + ")" : std::string());
        ok = false;
      }
    }
#endif
    if (nn_outstanding_ != 0u) {
      *why += std::string(why->empty() ? "" : "; ") + std::to_string(nn_outstanding_) +
              " NNAPI hop(s) never waited/released";
      ok = false;
    }
    if (iif_->outstanding() != 0u) {
      *why += std::string(why->empty() ? "" : "; ") + std::to_string(iif_->outstanding()) + " IIF fence(s) still open";
      ok = false;
    }
    return ok;
  }

  bool run_tpu(bool staged, const int8_t* wf, uint32_t pp, fs_dmabuf_t* mid, fs_dmabuf_t* out, TokenCounters* c,
               std::string* err) {
    const uint32_t d = m_.d;
#ifdef FREESCHED_HAVE_LIBOPENBUENOS
    if (tpu_ == TPU_OB) {
      ob_invoke_stats_t st{};
      ob_status_t rc;
      if (staged) {
        rc = ob_gemm_matmul_f32_w8a16_tile(ob_, stage_in_.data(), wf, ones_.data(), d, d, stage_out_.data(), &st);
      } else {
        rc = ob_gemm_matmul_f32_w8a16_dmabuf(ob_, mid_iova_[pp], d * sizeof(float), wf, d, d, out_iova_[pp],
                                             d * sizeof(float), &st);
      }
      if (rc != OB_OK) {
        *err = sanitize_ob_error(std::string("EdgeTPU W8A16 failed: ") + ob_status_string(rc) + " (" +
                                 ob_context_last_error(ob_) + ")");
        return false;
      }
      c->tpu_hw_us += static_cast<double>(st.hw_execution_us);
      c->tpu_hw_measured = true;
      return true;
    }
#endif
    (void)pp;
    (void)c; /* only the libopenbuenos path and the fenced CPU path below use the counters */
    if (staged) {
      /* host_staged: the caller already counted the stage_in_ / stage_out_ copies. */
      cpu_tpu_w8a16(wf, stage_in_.data(), stage_out_.data(), d, &scratch_);
      return true;
    }
    /*
     * CPU-emulated TPU on the fenced arms: the shared DMA-BUF is copied into
     * stage_in_ and the result copied back from stage_out_ (with CPU cache
     * maintenance), i.e. the same two host copies per layer as host_staged.
     */
    if (!cpu_read(p_->ctx, mid, stage_in_.data(), d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "cpu-tpu mid read failed";
      return false;
    }
    c->inter_ip_host_copies += 1u;
    cpu_tpu_w8a16(wf, stage_in_.data(), stage_out_.data(), d, &scratch_);
    if (!cpu_write(p_->ctx, out, stage_out_.data(), d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "cpu-tpu out write failed";
      return false;
    }
    c->inter_ip_host_copies += 1u;
    return true;
  }

  const Model&                 m_;
  Pools*                       p_;
  IifFences*                   iif_;
  bool                         iif_bridge_dma_ok_ = false;
  IifConfig                    ic_;
  const QuantCal&              qc_;
  std::string                  req_, nn_device_, nn_mem_req_;
  TpuKind                      tpu_ = TPU_CPU;
  std::string                  fallback_reason_, nn_mem_mode_ = "none", mem_fallback_reason_;
  VkRunner                     vk_;
  std::vector<VkDmaBuffer>     vsmall_, vw_;
  std::vector<VkDescriptorSet> gemv_sets_, norm_sets_, q_sets_, deq_sets_, hq_sets_, hdeq_sets_;
  std::vector<VkCommandBuffer> cmds_, hcmds_; /* hcmds_: host_staged arm (QUANT8 path) */
  std::vector<VkSemaphore>     sem_in_, sem_out_;
  std::vector<float>           stage_in_, stage_out_, ones_, scratch_;
  std::vector<uint8_t>         stage_in_u8_, stage_out_u8_;
  NnEdgeTpu                    nn_;
  AhbApi                       ahb_;
  QBuf                         qmid_[2], qout_[2];
  QBuf                         hmid_[2], hout_[2]; /* host_staged-only bridge tensors */
  std::string                  staged_mem_mode_ = "none", staged_fallback_reason_;
  FdWaiter                     waiter_;
  int                          iif_imported_gate_fd_ = -1;
  bool                         iif_gate_blocks_queue_ = false;
  bool                         gpu_queue_blocked_ = false;
  uint64_t                     ob_upfront_maps_ = 0u;
  uint32_t                     ob_prewarmed_layers_ = 0u;
  uint32_t                     nn_ahb_registrations_ = 0u;
  bool                         allow_edgetpu_dmabuf_probe_ = false;
  bool                         nn_zero_copy_bound_ = true; /* false: dmabuf_fd blocked from NNAPI (EdgeTPU) */
  uint64_t                     nn_outstanding_ = 0u;       /* started NNAPI hops not yet released */
#ifdef FREESCHED_HAVE_LIBOPENBUENOS
  ob_context_t* ob_ = nullptr;
  uint64_t      mid_iova_[2] = {0u, 0u};
  uint64_t      out_iova_[2] = {0u, 0u};
#endif
};
#endif /* FS_TL_HAVE_VULKAN */

/* =========================================================================
 * Arm driver: warmup, timing, ctx switches, ODPM energy, parity
 * ========================================================================= */

struct ArmResult {
  bool               ran = false;
  bool               pass = false;
  std::string        skip_reason;
  std::string        error;
  std::string        recovery; /* after an error: "drained_retired" or "tainted" */
  std::vector<double> ms_per_tok;
  double             tok_per_s = 0.0;
  double             cos = 0.0, cos_min_tok = 0.0, max_abs_err = 0.0;
  double             ctx_vol_per_tok = 0.0, ctx_nonvol_per_tok = 0.0, ctx_all_threads_per_tok = 0.0;
  int                ctx_from_proc = 0;
  OdpmDelta          energy{};
  HotStats           hot{};
  TokenCounters      totals{};
  std::vector<float> outputs;
};

struct RunConfig {
  uint32_t    tokens = 64u;
  uint32_t    warmup = 2u;
  double      min_cos = 0.9999;
  const char* odpm_root = "/sys/bus/iio/devices";
  double      odpm_unit_j = 1e-6;
};

/* An arm failed: drain + retire (or taint) before any later arm may reuse the executor. */
void fail_arm(Executor* ex, ArmResult* r, const std::string& error) {
  r->error = error;
  r->recovery = ex->recover_after_failure(ex->last_failure_timed_out()) ? "drained_retired" : "tainted";
  if (ex->tainted()) r->error += " [executor tainted: " + ex->taint_reason() + "]";
}

void run_arm(Executor* ex, Arm arm, const Model& m, const RunConfig& rc, const std::vector<double>& ref,
             Pools* pools, ArmResult* r) {
  /* Checked before arm_unavailable() and before any run_token(): SLOT_X is never written. */
  if (ex->tainted()) {
    r->skip_reason = "executor_tainted";
    r->error = "skipped: executor tainted by an earlier arm (" + ex->taint_reason() + ")";
    return;
  }
  const char* why = ex->arm_unavailable(arm);
  if (why) {
    r->skip_reason = why;
    return;
  }
  const uint32_t d = m.d;
  std::vector<float> tmp(d);
  std::string err;
  for (uint32_t w = 0u; w < rc.warmup; ++w) {
    TokenCounters junk{};
    if (!ex->run_token(arm, token_id(w, m.vocab), tmp.data(), &junk, &err)) {
      fail_arm(ex, r, "warmup: " + err);
      return;
    }
  }
  r->outputs.assign(static_cast<size_t>(rc.tokens) * d, 0.0f);
  const HotStats hot0 = context_hot_stats(pools->ctx);
  OdpmSnapshot e0, e1;
  odpm_read_all(rc.odpm_root, &e0);
  double vol = 0.0, nonvol = 0.0, allthr = 0.0;
  int from_proc = 1;
  const uint64_t loop0 = now_ns();
  for (uint32_t t = 0u; t < rc.tokens; ++t) {
    const CtxSwitchSample c0 = sample_ctx_switches();
    const uint64_t t0 = now_ns();
    if (!ex->run_token(arm, token_id(t, m.vocab), r->outputs.data() + static_cast<size_t>(t) * d, &r->totals,
                       &err)) {
      fail_arm(ex, r, "token " + std::to_string(t) + ": " + err);
      return;
    }
    const uint64_t t1 = now_ns();
    const CtxSwitchSample c1 = sample_ctx_switches();
    r->ms_per_tok.push_back(static_cast<double>(t1 - t0) / 1e6);
    vol += static_cast<double>(c1.voluntary - c0.voluntary);
    nonvol += static_cast<double>(c1.nonvoluntary - c0.nonvoluntary);
    allthr += static_cast<double>((c1.ru_voluntary - c0.ru_voluntary) + (c1.ru_nonvoluntary - c0.ru_nonvoluntary));
    from_proc &= c1.from_proc_status;
  }
  const uint64_t loop1 = now_ns();
  if (!ex->clean_after_success(&err)) {
    fail_arm(ex, r, "arm finished with work in flight: " + err);
    return;
  }
  odpm_read_all(rc.odpm_root, &e1);
  r->energy = odpm_delta(e0, e1, rc.odpm_unit_j);
  const HotStats hot1 = context_hot_stats(pools->ctx);
  r->hot.maps = hot1.maps - hot0.maps;
  r->hot.unmaps = hot1.unmaps - hot0.unmaps;
  r->hot.map_rejects = hot1.map_rejects - hot0.map_rejects;
  r->hot.unmap_rejects = hot1.unmap_rejects - hot0.unmap_rejects;
  const double T = static_cast<double>(rc.tokens);
  r->ran = true;
  r->tok_per_s = T / (static_cast<double>(loop1 - loop0) / 1e9);
  r->ctx_vol_per_tok = vol / T;
  r->ctx_nonvol_per_tok = nonvol / T;
  r->ctx_all_threads_per_tok = allthr / T;
  r->ctx_from_proc = from_proc;
  const Parity all = parity_f32_vs_f64(r->outputs.data(), ref.data(), r->outputs.size());
  r->cos = all.cos;
  r->max_abs_err = all.max_abs_err;
  r->cos_min_tok = 1.0;
  for (uint32_t t = 0u; t < rc.tokens; ++t) {
    const Parity pt = parity_f32_vs_f64(r->outputs.data() + static_cast<size_t>(t) * d,
                                        ref.data() + static_cast<size_t>(t) * d, d);
    r->cos_min_tok = std::min(r->cos_min_tok, pt.cos);
  }
  r->pass = r->cos >= rc.min_cos && r->cos_min_tok >= rc.min_cos && r->hot.maps == 0u && r->hot.unmaps == 0u;
}

/* printf("%s") argument for a JSON number: finite -> fmt, inf/nan -> null. */
#define JNUM(v, fmt) json_finite_or_null(static_cast<double>(v), fmt).c_str()

void print_num_or_null(bool avail, double v) {
  if (!avail) {
    std::fputs("null", stdout);
    return;
  }
  const std::string encoded = json_finite_or_null(v);
  std::fputs(encoded.c_str(), stdout);
}

void json_escape_print(const std::string& s) { std::fputs(json_escape(s).c_str(), stdout); }

/* printf("%s") argument for a JSON string value: escaped and quoted (fs_tokloop::json_escape). */
#define JSTR(s) json_escape(s).c_str()

void print_iif_probe_json(const char* dev, const IifProbe& p, const IifAbi& abi) {
  std::fputs(iif_probe_json(dev, p, abi).c_str(), stdout);
}

void print_usage(const char* argv0) {
  std::fprintf(stderr,
               "Usage: %s [--mock|--live] [options]\n"
               "  --layers <L>              Transformer blocks per token (1..64, default 12)\n"
               "  --tokens <T>              Measured decode tokens (1..4096, default 64)\n"
               "  --d <n>                   Hidden size in {512,1024,1536,2048} (default 512)\n"
               "  --warmup <n>              Warmup tokens per arm (default 2)\n"
               "  --arms <list>             Comma list of host_staged,sync_file_poll,r_iif (default all;\n"
               "                            'sync_file' is accepted as an alias of sync_file_poll)\n"
               "  --min-cos <x>             Parity gate vs FP64 reference (default 0.9999; 0.995 for\n"
               "                            the QUANT8_ASYMM NNAPI stage)\n"
               "  --seed <n>                Model PRNG seed (default 20261202)\n"
               "  --iif-dev <path>          IIF device node (default /dev/iif)\n"
               "  --iif-signaler-ip <n>     Signaler IP of CPU-signaled IIF fences (default 3 = AP)\n"
               "  --iif-gpu-ip <n> / --iif-tpu-ip <n>  Software-emulator producer ids (default 2 / 1)\n"
               "  --iif-ioctl-create|--iif-ioctl-submit|--iif-ioctl-signal|--iif-ioctl-bridge <hex>\n"
               "                            UAPI request overrides (a bogus bridge request emulates an IIF\n"
               "                            driver without FS_IIF_FENCE_BRIDGE_DMA)\n"
               "  --iif-sw-fallback         Live: run CPU-proxy r_iif on the software IIF emulator\n"
               "  --require-iif             Fail unless r_iif ran and created IIF fences (live: kernel\n"
               "                            /dev/iif fences; --iif-sw-fallback does not satisfy it)\n"
               "  --iif-probe-only          Probe the IIF node, print JSON and exit (only this and --live\n"
               "                            open the IIF node; --mock uses the software fence backend)\n"
               "  --odpm-root <dir>         IIO root (default /sys/bus/iio/devices)\n"
               "  --odpm-unit-j <x>         Joules per energy_value unit (finite, > 0; default 1e-6)\n"
               "  --heap <path>             DMA-BUF heap (default /dev/dma_heap/system)\n"
               "  --dive <path>             Optional RV64 DIVE interpreter for libopenbuenos\n"
               "  --preferred-driver <str>  Vulkan device name filter (default PowerVR)\n"
               "  --tpu-backend <auto|openbuenos|nnapi|cpu>  EdgeTPU stage backend (default auto:\n"
               "                            libopenbuenos if a Tensor G5 node opens, else the NNAPI\n"
               "                            accelerator; mock: nnapi selects the QUANT8 emulation)\n"
               "  --nnapi-device <auto|str> NNAPI accelerator name substring (default auto, google-edgetpu first)\n"
               "  --nnapi-mem <auto|ahb|dmabuf>  Shared QUANT8 tensor memory (default auto: AHB BLOB\n"
               "                            GPU_DATA_BUFFER, falling back to the pinned DMA-BUF fd).\n"
               "                            On an EdgeTPU, dmabuf_fd memory is never used for fenced\n"
               "                            execution: the fenced arms are skipped before dispatch\n"
               "  --allow-edgetpu-dmabuf-fenced-probe  DEBUG ONLY: dispatch fenced EdgeTPU executions over\n"
               "                            dmabuf_fd memory (crashed the shared Tensor G6 EdgeTPU HAL)\n"
               "  --json                    Emit JSON\n"
               "  --fault-inject-gpu-fence <arm>:<call>:<layer>  MOCK TEST SEAM: fail that run_token call\n"
               "                            (0-based, warmup included) at <layer> with its GPU slot INFLIGHT\n"
               "  --fault-inject-fence-timeout <arm>:<call>:<layer>  MOCK TEST SEAM: simulate an unsignaled\n"
               "                            fence wait timeout at <layer> (bounded recovery, taints immediately)\n"
               "  --fault-inject-quiesce-fail  MOCK TEST SEAM: the failure drain cannot prove the device idle\n"
               "Numbers are parsed strictly (whole argument, finite, in range); invalid values exit 2.\n",
               argv0);
}

/* Decimal counts (--layers 12x, " 12", "-1", "012" style surprises are rejected or decimal). */
bool parse_count(const char* s, uint32_t* out) { return parse_strict_u32(s, 10, out); }

/* IP ids and ioctl request numbers accept 0x hex. */
bool parse_id(const char* s, uint32_t* out) { return parse_strict_u32(s, 0, out); }

bool parse_ioctl_req(const char* s, unsigned long* out) {
  unsigned long long v = 0u;
  if (!parse_strict_uint(s, 0, std::numeric_limits<unsigned long>::max(), &v)) return false;
  *out = static_cast<unsigned long>(v);
  return true;
}

/* --fault-inject-gpu-fence / --fault-inject-fence-timeout ARM:CALL:LAYER (mock test seam). */
bool parse_fault_target(const char* s, int* out_arm, uint32_t* out_call, uint32_t* out_layer) {
  const std::string v(s ? s : "");
  const size_t a = v.find(':');
  const size_t b = (a == std::string::npos) ? std::string::npos : v.find(':', a + 1u);
  if (b == std::string::npos) return false;
  const std::string arm = v.substr(0u, a), call = v.substr(a + 1u, b - a - 1u), layer = v.substr(b + 1u);
  *out_arm = -1;
  for (int k = 0; k < ARM_COUNT; ++k) {
    if (arm == kArmNames[k]) *out_arm = k;
  }
  return *out_arm >= 0 && parse_count(call.c_str(), out_call) && parse_count(layer.c_str(), out_layer);
}

}  // namespace

int main(int argc, char** argv) {
  bool        live = false;
  bool        json = false;
  bool        probe_only = false;
  bool        require_iif = false;
  bool        iif_sw_fallback = false;
  bool        min_cos_set = false;
  bool        allow_edgetpu_dmabuf_probe = false;
  uint32_t    layers = 12u, d = 512u;
  uint32_t    seed = 20261202u;
  bool        arm_on[ARM_COUNT] = {true, true, true};
  const char* iif_dev = "/dev/iif";
  const char* heap = "/dev/dma_heap/system";
  const char* dive = nullptr;
  const char* preferred = "PowerVR";
  const char* tpu_backend = "auto";
  const char* nn_device = "auto";
  const char* nn_mem = "auto";
  RunConfig   rc;
  IifConfig   ic;
  IifAbi      abi = iif_default_abi();
  FaultInject fault;
  bool        fault_set = false;

  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    const char* v = (i + 1 < argc) ? argv[i + 1] : nullptr;
    bool ok = true;
    if (!std::strcmp(a, "--mock")) {
      live = false;
    } else if (!std::strcmp(a, "--live")) {
      live = true;
    } else if (!std::strcmp(a, "--json")) {
      json = true;
    } else if (!std::strcmp(a, "--iif-probe-only")) {
      probe_only = true;
    } else if (!std::strcmp(a, "--require-iif")) {
      require_iif = true;
    } else if (!std::strcmp(a, "--iif-sw-fallback")) {
      iif_sw_fallback = true;
    } else if (!std::strcmp(a, "--allow-edgetpu-dmabuf-fenced-probe")) {
      allow_edgetpu_dmabuf_probe = true;
    } else if (!std::strcmp(a, "--fault-inject-quiesce-fail")) {
      fault.quiesce_fail = true;
      fault_set = true;
    } else if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
      print_usage(argv[0]);
      return 0;
    } else if (v == nullptr) {
      ok = false;
    } else {
      ++i;
      if (!std::strcmp(a, "--layers")) ok = parse_count(v, &layers);
      else if (!std::strcmp(a, "--tokens")) ok = parse_count(v, &rc.tokens);
      else if (!std::strcmp(a, "--d")) ok = parse_count(v, &d);
      else if (!std::strcmp(a, "--warmup")) ok = parse_count(v, &rc.warmup);
      else if (!std::strcmp(a, "--seed")) ok = parse_count(v, &seed);
      else if (!std::strcmp(a, "--min-cos")) {
        /* (0, 1]: finite, fully parsed; 0 is rejected by the config check below. */
        ok = parse_strict_double(v, 0.0, 1.0, &rc.min_cos) && rc.min_cos > 0.0;
        min_cos_set = true;
      }
      else if (!std::strcmp(a, "--iif-dev")) iif_dev = v;
      else if (!std::strcmp(a, "--iif-signaler-ip")) ok = parse_id(v, &ic.ap_ip) && ic.ap_ip <= 0xFFu;
      else if (!std::strcmp(a, "--iif-gpu-ip")) ok = parse_id(v, &ic.gpu_ip);
      else if (!std::strcmp(a, "--iif-tpu-ip")) ok = parse_id(v, &ic.tpu_ip);
      else if (!std::strcmp(a, "--iif-ioctl-create")) ok = parse_ioctl_req(v, &abi.create_req);
      else if (!std::strcmp(a, "--iif-ioctl-submit")) ok = parse_ioctl_req(v, &abi.submit_signaler_req);
      else if (!std::strcmp(a, "--iif-ioctl-signal")) ok = parse_ioctl_req(v, &abi.signal_req);
      else if (!std::strcmp(a, "--iif-ioctl-bridge")) ok = parse_ioctl_req(v, &abi.bridge_dma_req);
      else if (!std::strcmp(a, "--odpm-root")) rc.odpm_root = v;
      /* J per ODPM count: a partial parse (e.g. a Unicode minus) would silently scale every energy figure. */
      else if (!std::strcmp(a, "--odpm-unit-j")) ok = parse_strict_positive_double(v, &rc.odpm_unit_j);
      else if (!std::strcmp(a, "--fault-inject-gpu-fence")) {
        ok = parse_fault_target(v, &fault.arm, &fault.call, &fault.layer);
        fault_set = true;
      } else if (!std::strcmp(a, "--fault-inject-fence-timeout")) {
        ok = parse_fault_target(v, &fault.timeout_arm, &fault.timeout_call, &fault.timeout_layer);
        fault_set = true;
      }
      else if (!std::strcmp(a, "--heap")) heap = v;
      else if (!std::strcmp(a, "--dive")) dive = v;
      else if (!std::strcmp(a, "--preferred-driver")) preferred = v;
      else if (!std::strcmp(a, "--tpu-backend")) tpu_backend = v;
      else if (!std::strcmp(a, "--nnapi-device")) nn_device = v;
      else if (!std::strcmp(a, "--nnapi-mem")) nn_mem = v;
      else if (!std::strcmp(a, "--arms")) {
        for (bool& on : arm_on) on = false;
        std::string list(v);
        size_t pos = 0u;
        while (ok && pos <= list.size()) {
          const size_t comma = list.find(',', pos);
          const std::string tok = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
          bool matched = false;
          for (int k = 0; k < ARM_COUNT; ++k) {
            if (tok == kArmNames[k] || (k == ARM_SYNC_FILE && tok == "sync_file")) {
              arm_on[k] = true;
              matched = true;
            }
          }
          ok = matched;
          if (comma == std::string::npos) break;
          pos = comma + 1u;
        }
      } else {
        ok = false;
      }
    }
    if (!ok) {
      std::fprintf(stderr, "Invalid or unknown option: %s\n", a);
      print_usage(argv[0]);
      return 2;
    }
  }

  if (fault_set && live) {
    std::fprintf(stderr, "Invalid option: --fault-inject-* is a --mock test seam\n");
    return 2;
  }

  if (probe_only) {
    const IifProbe p = iif_probe(iif_dev, abi, ic.ap_ip, nullptr);
    print_iif_probe_json(iif_dev, p, abi);
    std::printf("\n");
    return 0;
  }

  const bool d_ok = (d == 512u || d == 1024u || d == 1536u || d == 2048u);
  const std::string req(tpu_backend);
  const bool backend_ok = (req == "auto" || req == "openbuenos" || req == "nnapi" || req == "cpu");
  const std::string mem_req(nn_mem);
  const bool mem_ok = (mem_req == "auto" || mem_req == "ahb" || mem_req == "dmabuf");
  if (!d_ok || layers == 0u || layers > 64u || rc.tokens == 0u || rc.tokens > 4096u || rc.warmup > 64u ||
      !(rc.min_cos > 0.0 && rc.min_cos <= 1.0) || !backend_ok || !mem_ok) {
    std::fprintf(stderr,
                 "Invalid config: d=%u (EdgeTPU W8A16 needs 512/1024/1536/2048) layers=%u (1..64) "
                 "tokens=%u (1..4096) warmup=%u (<=64) min_cos=%g tpu_backend=%s nnapi_mem=%s\n",
                 d, layers, rc.tokens, rc.warmup, rc.min_cos, tpu_backend, nn_mem);
    return 2;
  }

  Model model;
  build_model(&model, d, layers, seed);

  /* FP64 reference for every measured token + per-layer QUANT8 calibration ranges. */
  std::vector<double> ref(static_cast<size_t>(rc.tokens) * d);
  std::vector<double> amax_a(layers, 0.0), amax_y(layers, 0.0);
  for (uint32_t t = 0u; t < rc.tokens; ++t) {
    reference_token(model, token_id(t, model.vocab), ref.data() + static_cast<size_t>(t) * d, amax_a.data(),
                    amax_y.data());
  }
  QuantCal qcal;
  for (uint32_t l = 0u; l < layers; ++l) {
    qcal.a.push_back(quant8_from_absmax(amax_a[l]));
    qcal.y.push_back(quant8_from_absmax(amax_y[l]));
  }
  const bool mock_quant = !live && req == "nnapi";

  /*
   * IIF runtime detection (probe fences are AP-signaled). Only --live (and
   * --iif-probe-only above) touch the kernel driver: --mock never opens or
   * ioctls the IIF node, even as root on a Tensor device.
   */
  IifFences iif;
  const IifProbe probe = live ? iif_probe(iif_dev, abi, ic.ap_ip, &iif) : iif_probe_not_run("not_probed_mock");
  const char* iif_signal_path = "none";
  if (!live) {
    iif.init_sw();
    iif_signal_path = "sw_emulated";
  } else if (iif.kind() == FS_IIF_BACKEND_KERNEL) {
    iif_signal_path = "cpu_proxy";
  } else if (iif_sw_fallback) {
    iif.init_sw();
    iif_signal_path = "sw_emulated";
  }

  fs_config_t fcfg = fs_config_default();
  fcfg.mock_mode = live ? 0 : 1;
  fcfg.profile = FS_PROFILE_PIXEL10_LAGUNA;
  fcfg.dma_heap_path = heap;
  fs_context_t* fctx = nullptr;
  if (fs_context_create(&fcfg, &fctx) != FS_OK || !fctx) {
    std::fprintf(stderr, "fs_context_create failed\n");
    return 1;
  }

  Pools pools;
  std::string err;
  if (!setup_pools(fctx, model, live, &pools, &err)) {
    std::fprintf(stderr, "ERROR: %s\n", err.c_str());
    pools_destroy(&pools);
    fs_context_destroy(fctx);
    return 1;
  }

  Executor* ex = nullptr;
  MockExecutor* mock_ex = nullptr;
  const char* gpu_name = "cpu_emulated";
  uint64_t ob_upfront_maps = 0u;
  uint32_t ob_prewarmed_layers = 0u;
  std::string tpu_selected = mock_quant ? "nnapi_quant8_emulated" : "cpu_emulated";
  std::string tpu_fallback, nn_dev_name, nn_mem_mode = "none", nn_mem_fallback, staged_mem_mode = "none";
  std::string staged_mem_fallback, vk_qf_transfer = "none";
  uint64_t vk_ownership_barriers = 0u;
  bool quant = mock_quant, nn_reusable = false, nn_fenced = false, iif_gate = false;
  int64_t nn_dev_feature_level = -1;
  const char* nn_fenced_policy = "not_applicable";
#if FS_TL_HAVE_VULKAN
  LiveExecutor* live_ex = nullptr;
#endif
  if (!live) {
    mock_ex = new MockExecutor(model, &pools, &iif, ic, mock_quant ? &qcal : nullptr, fault);
    ex = mock_ex;
  } else {
#if FS_TL_HAVE_VULKAN
    live_ex = new LiveExecutor(model, &pools, &iif, ic, qcal, tpu_backend, nn_device, nn_mem);
    live_ex->set_allow_edgetpu_dmabuf_fenced_probe(allow_edgetpu_dmabuf_probe);
    live_ex->set_iif_bridge_dma_ok(probe.bridge_dma_ok);
    if (!live_ex->init(preferred, heap, dive, &err)) {
      std::fprintf(stderr, "ERROR: live init failed: %s\n", err.c_str());
      delete live_ex;
      pools_destroy(&pools);
      fs_context_destroy(fctx);
      return 1;
    }
    gpu_name = live_ex->vk().device_name;
    ob_upfront_maps = live_ex->ob_upfront_maps();
    ob_prewarmed_layers = live_ex->ob_prewarmed_layers();
    tpu_selected = live_ex->tpu_name();
    tpu_fallback = live_ex->fallback_reason();
    vk_qf_transfer = live_ex->vk_ext_qf_name();
    vk_ownership_barriers = live_ex->vk_ownership_barriers();
    quant = live_ex->quant();
    if (quant) {
      nn_dev_name = live_ex->nn_device();
      nn_dev_feature_level = live_ex->nn_feature_level();
      nn_mem_mode = live_ex->nn_mem_mode();
      staged_mem_mode = live_ex->staged_mem_mode();
      staged_mem_fallback = live_ex->staged_mem_fallback();
      nn_mem_fallback = live_ex->nn_mem_fallback();
      nn_reusable = live_ex->nn_reusable();
      nn_fenced = live_ex->nn_fenced();
      nn_fenced_policy = live_ex->nn_fenced_dmabuf_policy();
      iif_gate = live_ex->iif_gate();
      if (iif_gate) {
        iif_signal_path = "ap_signaled_gate_imported_into_gpu_queue";
      } else if (iif.kind() == FS_IIF_BACKEND_KERNEL) {
        iif_signal_path = "ungated_nnapi_sync_fence_chain_bridge_unavailable";
      }
    }
    ex = live_ex;
#else
    (void)preferred;
    (void)dive;
    (void)nn_device;
    std::fprintf(stderr, "ERROR: --live requires Linux/Android Vulkan headers\n");
    pools_destroy(&pools);
    fs_context_destroy(fctx);
    return 1;
#endif
  }
  /* 8-bit A[l]/Y[l] activations compound over L layers (cos ~0.9987 at d=2048, L=24). */
  if (quant && !min_cos_set) rc.min_cos = 0.995;

  /* Everything is allocated, uploaded, imported and IOVA-mapped: enter the hot loop. */
  if (!pools_enter_hot(&pools)) {
    std::fprintf(stderr, "ERROR: fs_iova_pool_enter_hot_loop failed\n");
    delete ex;
    pools_destroy(&pools);
    fs_context_destroy(fctx);
    return 1;
  }

#if FS_TL_HAVE_VULKAN
  const uint64_t ahb_allocs0 = live_ex ? live_ex->ahb_allocs() : 0u;
#endif
  ArmResult results[ARM_COUNT];
  for (int k = 0; k < ARM_COUNT; ++k) {
    if (!arm_on[k]) {
      results[k].skip_reason = "not_selected";
      continue;
    }
    run_arm(ex, static_cast<Arm>(k), model, rc, ref, &pools, &results[k]);
  }

  /*
   * IOVA observation scope. The pool counters cover every fs_iova_pool slot.
   * - In NNAPI AHB mode the QUANT8 GPU<->EdgeTPU tensors are external
   *   AHardwareBuffers (registered once with ANeuralNetworksMemory_createFromAHardwareBuffer
   *   before the hot loop); their driver-internal gralloc/NNAPI mappings are not
   *   observable from userspace, so hot_loop_map_count == 0 covers only the pool
   *   (Vulkan-imported) buffers. ahb_hot_loop_allocs counts AHardwareBuffer_allocate
   *   calls made by this process while the arms ran.
   * - In libopenbuenos mode every layer's packed weight cache is pre-warmed via
   *   ob_gemm_matmul_f32_w8a16_dmabuf before fs_iova_pool_enter_hot_loop()
   *   (ob_prewarmed_layers == L), but libopenbuenos manages those internal weight
   *   buffers outside fs_iova_pool so pool counters cannot directly observe them
   *   (vulkan_pool_only_openbuenos_weights_external).
   */
  uint64_t ahb_hot_allocs = 0u;
  uint32_t nn_ahb_regs = 0u;
  uint64_t nn_refusals = 0u, nn_exec_starts = 0u; /* fenced EdgeTPU dmabuf refusals / startComputeWithDependencies calls */
#if FS_TL_HAVE_VULKAN
  if (live_ex) {
    ahb_hot_allocs = live_ex->ahb_allocs() - ahb_allocs0;
    nn_ahb_regs = live_ex->nn_ahb_registrations();
    nn_refusals = live_ex->nn_fenced_refusals();
    nn_exec_starts = live_ex->nn_exec_start_calls();
  }
#endif
  const char* iova_scope = !live ? "full_pool_mock"
                           : (tpu_selected == "openbuenos") ? "vulkan_pool_only_openbuenos_weights_external"
                           : (quant && nn_mem_mode != "dmabuf_fd") ? "vulkan_pool_only_nnapi_ahb_external"
                                                                     : "full_pool_dmabuf";
  fs_iova_pool_stats_t ps_small{}, ps_w{};
  (void)fs_iova_pool_get_stats(pools.small, &ps_small);
  (void)fs_iova_pool_get_stats(pools.weights, &ps_w);
  pools_exit_hot(&pools);

  /* Cross-arm agreement (bit-exact expected in mock; reported in live). */
  double arms_max_abs_diff = 0.0;
  int first = -1;
  for (int k = 0; k < ARM_COUNT; ++k) {
    if (!results[k].ran) continue;
    if (first < 0) {
      first = k;
      continue;
    }
    for (size_t i = 0u; i < results[k].outputs.size(); ++i) {
      const double diff = std::fabs(static_cast<double>(results[k].outputs[i]) -
                                    static_cast<double>(results[first].outputs[i]));
      if (!(diff <= arms_max_abs_diff)) arms_max_abs_diff = diff;
    }
  }

  bool any_ran = false, all_pass = true;
  for (int k = 0; k < ARM_COUNT; ++k) {
    if (!arm_on[k]) continue;
    if (results[k].ran) {
      any_ran = true;
      all_pass = all_pass && results[k].pass;
    } else if (!results[k].error.empty()) {
      all_pass = false; /* an arm that could run but failed is a hard failure */
    }
  }
  const uint64_t hot_maps = ps_small.hot_loop_map_count + ps_w.hot_loop_map_count;
  const uint64_t hot_unmaps = ps_small.hot_loop_unmap_count + ps_w.hot_loop_unmap_count;
  bool pass = any_ran && all_pass && hot_maps == 0u && hot_unmaps == 0u;
  if (!live) pass = pass && arms_max_abs_diff == 0.0;
  /* --require-iif: r_iif must have measurably used IIF fences (kernel /dev/iif fences when live). */
  const bool iif_met =
      iif_requirement_met(live, results[ARM_R_IIF].ran, iif.kind(), results[ARM_R_IIF].totals.iif_fences);
  if (require_iif && !iif_met) pass = false;

  const double L2 = 2.0 * static_cast<double>(layers);
  if (json) {
    std::printf("{\"pass\":%s,\"mode\":%s,\"executor\":%s,\"gpu\":%s", pass ? "true" : "false",
                JSTR(live ? "live" : "mock"), JSTR(ex->name()), JSTR(gpu_name));
    std::printf(",\"vk_shared_tensor_ownership\":{\"queue_family\":%s,"
                "\"release_acquire_barriers_recorded\":%llu}",
                JSTR(vk_qf_transfer), static_cast<unsigned long long>(vk_ownership_barriers));
    std::printf(",\"tpu_backend\":%s,\"tpu_backend_requested\":%s,\"tpu_numerics\":%s,\"tpu_backend_fallback\":%s",
                JSTR(tpu_selected), JSTR(tpu_backend), JSTR(quant ? "quant8_asymm_conv1x1" : "w8a16_f32"),
                JSTR(tpu_fallback));
    const std::string nn_fl_json = (nn_dev_feature_level >= 0) ? std::to_string(nn_dev_feature_level) : "null";
    std::printf(",\"nnapi\":{\"device\":%s,\"device_feature_level\":%s,\"shared_mem\":%s,\"shared_mem_fallback\":%s,\"host_staged_mem\":%s,"
                "\"host_staged_mem_fallback\":%s,\"reusable_executions\":%s,\"fenced_api\":%s,"
                "\"fenced_dmabuf_policy\":%s,\"allow_edgetpu_dmabuf_fenced_probe\":%s,"
                "\"fenced_dmabuf_refusals\":%llu,\"exec_start_calls\":%llu},",
                JSTR(nn_dev_name), nn_fl_json.c_str(), JSTR(nn_mem_mode), JSTR(nn_mem_fallback), JSTR(staged_mem_mode),
                JSTR(staged_mem_fallback), nn_reusable ? "true" : "false", nn_fenced ? "true" : "false",
                JSTR(nn_fenced_policy), allow_edgetpu_dmabuf_probe ? "true" : "false",
                static_cast<unsigned long long>(nn_refusals), static_cast<unsigned long long>(nn_exec_starts));
    std::printf("\"sync_fd_handoff_check\":%s,", JSTR("poll_pollin_no_err_nval_and_sync_ioc_file_info_status_eq_1"));
    std::printf("\"layers\":%u,\"tokens\":%u,\"warmup\":%u,\"d_model\":%u,"
                "\"min_cos\":%s,\"handoffs_per_tok\":%u,",
                layers, rc.tokens, rc.warmup, d, json_finite_or_null(rc.min_cos, "%.6f").c_str(), 2u * layers);
    std::printf("\"iova_pool\":{\"slots\":%u,\"weight_slots\":%u,\"cacheability\":%s,\"coherency\":%s,"
                "\"upfront_pin_count\":%llu,\"hot_loop_map_count\":%llu,\"hot_loop_unmap_count\":%llu,"
                "\"total_submissions\":%llu,\"completed_drains\":%llu,\"ob_upfront_iova_maps\":%llu,"
                "\"ob_prewarmed_layers\":%u,\"iova_observation_scope\":%s,\"ahb_hot_loop_allocs\":%llu,"
                "\"nnapi_ahb_memories_registered_before_hot_loop\":%u},",
                ps_small.slot_count, ps_w.slot_count, JSTR(fs_cacheability_name(FS_CACHE_CACHED)),
                JSTR(fs_coherency_policy_name(FS_COHERENCY_POLICY_CACHED_SYNC)),
                static_cast<unsigned long long>(ps_small.upfront_pin_count + ps_w.upfront_pin_count),
                static_cast<unsigned long long>(hot_maps), static_cast<unsigned long long>(hot_unmaps),
                static_cast<unsigned long long>(ps_small.total_submissions + ps_w.total_submissions),
                static_cast<unsigned long long>(ps_small.completed_drains + ps_w.completed_drains),
                static_cast<unsigned long long>(ob_upfront_maps), ob_prewarmed_layers, JSTR(iova_scope),
                static_cast<unsigned long long>(ahb_hot_allocs), nn_ahb_regs);
    std::printf("\"executor_state\":{\"tainted\":%s,\"taint_reason\":%s,\"failure_recoveries\":%llu,"
                "\"submissions_retired_after_drain\":%llu,\"ledger_inflight_at_exit\":%llu,"
                "\"pool_inflight_slots_at_exit\":%u},",
                ex->tainted() ? "true" : "false", JSTR(ex->taint_reason()),
                static_cast<unsigned long long>(ex->recoveries()),
                static_cast<unsigned long long>(ex->retired_after_drain()),
                static_cast<unsigned long long>(ex->ledger_size()),
                ps_small.inflight_slots + ps_small.canceled_draining_slots + ps_w.inflight_slots +
                    ps_w.canceled_draining_slots);
    std::printf("\"iif\":{\"backend\":%s,\"signal_path\":%s,\"gpu_gate\":%s,\"bridge_dma_ok\":%s,"
                "\"signaler_ip\":%u,\"require_iif\":%s,\"requirement_met\":%s,\"dev_open_calls\":%llu,\"probe\":",
                JSTR(iif_backend_name(iif.kind())), JSTR(iif_signal_path), iif_gate ? "true" : "false",
                probe.bridge_dma_ok ? "true" : "false", ic.ap_ip, require_iif ? "true" : "false",
                iif_met ? "true" : "false", static_cast<unsigned long long>(iif_dev_open_calls()));
    print_iif_probe_json(iif_dev, probe, abi);
    std::printf("},\"arms\":[");
    bool first_out = true;
    for (int k = 0; k < ARM_COUNT; ++k) {
      const ArmResult& r = results[k];
      if (!first_out) std::printf(",");
      first_out = false;
      std::printf("{\"arm\":%s,\"ran\":%s", JSTR(kArmNames[k]), r.ran ? "true" : "false");
      if (!r.ran) {
        std::printf(",\"pass\":false,\"skip_reason\":");
        json_escape_print(r.skip_reason.empty() ? std::string("error") : r.skip_reason);
        if (!r.error.empty()) {
          std::printf(",\"error\":");
          json_escape_print(r.error);
        }
        if (!r.recovery.empty()) {
          std::printf(",\"recovery\":");
          json_escape_print(r.recovery);
        }
        std::printf("}");
        continue;
      }
      const double T = static_cast<double>(rc.tokens);
      const bool e = r.energy.available;
      std::printf(",\"pass\":%s,\"tok_per_s\":%s,\"ms_per_tok_p50\":%s,\"ms_per_tok_p99\":%s,"
                  "\"ms_per_tok_mean\":%s,",
                  r.pass ? "true" : "false", JNUM(r.tok_per_s, "%.6f"), JNUM(percentile(r.ms_per_tok, 50.0), "%.6f"),
                  JNUM(percentile(r.ms_per_tok, 99.0), "%.6f"), JNUM(mean(r.ms_per_tok), "%.6f"));
      std::printf("\"j_per_tok_gpu\":");
      print_num_or_null(e && r.energy.gpu_rails > 0, r.energy.gpu_j / T);
      std::printf(",\"j_per_tok_tpu\":");
      print_num_or_null(e && r.energy.tpu_rails > 0, r.energy.tpu_j / T);
      std::printf(",\"j_per_tok_vsys\":");
      print_num_or_null(e, r.energy.total_j / T);
      std::printf(",\"odpm_rails\":%d,", r.energy.rails);
      std::printf("\"cpu_ctx_switches_per_tok\":%s,\"voluntary_ctxt_switches_per_tok\":%s,"
                  "\"nonvoluntary_ctxt_switches_per_tok\":%s,\"ctx_switches_all_threads_per_tok\":%s,"
                  "\"ctx_source\":%s,",
                  JNUM(r.ctx_vol_per_tok + r.ctx_nonvol_per_tok, "%.4f"), JNUM(r.ctx_vol_per_tok, "%.4f"),
                  JNUM(r.ctx_nonvol_per_tok, "%.4f"), JNUM(r.ctx_all_threads_per_tok, "%.4f"),
                  JSTR(r.ctx_from_proc ? "proc_self_status" : "getrusage"));
      std::printf("\"hot_loop_map_count\":%llu,\"hot_loop_unmap_count\":%llu,",
                  static_cast<unsigned long long>(r.hot.maps), static_cast<unsigned long long>(r.hot.unmaps));
      /* Failed parity keeps pass=false; non-finite diagnostics (max_abs_err = inf on NaN) become null. */
      std::printf("\"cos\":%s,\"cos_min_tok\":%s,\"max_abs_err\":%s,", JNUM(r.cos, "%.9f"),
                  JNUM(r.cos_min_tok, "%.9f"), JNUM(r.max_abs_err, "%.6g"));
      std::printf("\"inter_ip_host_copies_per_tok\":%s,\"fence_handoffs_per_tok\":%s,\"synchronous_cpu_hops_per_tok\":%s,"
                  "\"synchronous_tpu_hops_per_tok\":%s,\"iif_fences_per_tok\":%s,\"sync_files_exported_per_tok\":%s,"
                  "\"sync_files_imported_per_tok\":%s,\"userspace_fence_polls_per_tok\":%s,"
                  "\"userspace_wakeups_per_tok\":%s,\"cpu_dma_syncs_per_tok\":%s,"
                  "\"nnapi_start_block_us_per_tok\":%s,\"nnapi_dep_event_create_us_per_tok\":%s,"
                  "\"nnapi_unfenced_hops_per_tok\":%s,"
                  "\"nnapi_event_checks_per_tok\":%s,"
                  "\"host_wait_us_per_tok\":%s,\"dispatch_submit_us_per_tok\":%s,\"pipelined_chain_us_per_tok\":%s,"
                  "\"tpu_hw_us_per_tok\":%s,\"nnapi_sync_call_us_per_tok\":%s,\"expected_handoffs_per_tok\":%s}",
                  JNUM(static_cast<double>(r.totals.inter_ip_host_copies) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.fence_handoffs) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.synchronous_cpu_hops) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.synchronous_tpu_hops) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.iif_fences) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.sync_files_exported) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.sync_files_imported) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.userspace_fence_polls) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.userspace_wakeups) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.cpu_dma_syncs) / T, "%.3f"),
                  JNUM(r.totals.nnapi_start_block_us / T, "%.3f"),
                  JNUM(r.totals.nnapi_dep_event_create_us / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.nnapi_unfenced_hops) / T, "%.3f"),
                  JNUM(static_cast<double>(r.totals.nnapi_event_checks) / T, "%.3f"),
                  JNUM(r.totals.host_wait_us / T, "%.3f"),
                  JNUM(r.totals.dispatch_submit_us / T, "%.3f"),
                  JNUM(r.totals.pipelined_chains ? r.totals.pipelined_chain_us / T : NAN, "%.3f"),
                  (r.totals.tpu_hw_measured ? JNUM(r.totals.tpu_hw_us / T, "%.3f") : "null"),
                  (r.totals.nnapi_sync_call_measured ? JNUM(r.totals.nnapi_sync_call_us / T, "%.3f") : "null"),
                  JNUM(L2, "%.0f"));
    }
    std::printf("],\"arms_max_abs_diff\":%s}\n", JNUM(arms_max_abs_diff, "%.6g"));
  } else {
    std::printf("[%s] volcanic_tpu_token_loop_bench (%s) L=%u T=%u d=%u gpu=%s tpu=%s%s%s iif=%s(%s)\n",
                pass ? "PASS" : "FAIL", live ? "live" : "mock", layers, rc.tokens, d, gpu_name, tpu_selected.c_str(),
                nn_dev_name.empty() ? "" : ":", nn_dev_name.c_str(), iif_backend_name(iif.kind()),
                probe.reason ? probe.reason : "");
    for (int k = 0; k < ARM_COUNT; ++k) {
      const ArmResult& r = results[k];
      if (!r.ran) {
        std::printf("  %-14s skipped: %s %s%s%s\n", kArmNames[k], r.skip_reason.c_str(), r.error.c_str(),
                    r.recovery.empty() ? "" : " recovery=", r.recovery.c_str());
        continue;
      }
      const double T = static_cast<double>(rc.tokens);
      std::printf("  %-14s %s tok/s=%.2f p50=%.3fms p99=%.3fms ctxsw/tok=%.2f polls/tok=%.1f copies/tok=%.1f "
                  "cos=%.8f maps=%llu\n",
                  kArmNames[k], r.pass ? "ok " : "BAD", r.tok_per_s, percentile(r.ms_per_tok, 50.0),
                  percentile(r.ms_per_tok, 99.0), r.ctx_vol_per_tok + r.ctx_nonvol_per_tok,
                  static_cast<double>(r.totals.userspace_fence_polls) / T,
                  static_cast<double>(r.totals.inter_ip_host_copies) / T, r.cos,
                  static_cast<unsigned long long>(r.hot.maps));
    }
  }

  if (live && ex->tainted()) {
    /*
     * Intentionally preserve the tainted live executor (and its in-flight
     * Vulkan/NNAPI/libopenbuenos/DMA-BUF objects) through process exit so no
     * member destructor tears down live hardware resources whose completion
     * could not be proved.
     */
  } else {
    delete ex;
    pools_destroy(&pools);
    fs_context_destroy(fctx);
  }
  return pass ? 0 : 1;
}
