/*
 * volcanic_tpu_token_loop_bench - Multi-Layer Pipelined Transformer Token Decode
 * Loop over Zero-Copy DMA-BUFs: PowerVR Volcanic GPU <-> EdgeTPU with a 3-arm
 * inter-IP synchronization comparison (host_staged vs sync_file vs r_iif).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Per decode token, L transformer blocks are chained:
 *
 *   Volcanic GPU   : A[l]  = W_attn[l] @ x                (attention output projection GEMV)
 *        -- fence (GPU -> TPU) --
 *   EdgeTPU W8A16  : Y[l]  = W_ffn_int8[l] @ FP16(A[l])    (INT8 FFN projection, raw accum)
 *        -- fence (TPU -> GPU) --
 *   Volcanic GPU   : x     = RMSNorm(Y[l] * Scale[l] + x) * Gamma[l]   (dequant + residual + norm)
 *
 * All activations, weights and norm parameters live in fs_iova_pool slots that
 * are allocated, uploaded and pinned (GPU + TPU) BEFORE the hot loop; the hot
 * loop runs with fs_context hot-loop mode active so any dynamic map/unmap fails
 * closed (hot_loop_map_count == 0 && hot_loop_unmap_count == 0 is asserted).
 *
 * Synchronization arms for each of the 2*L inter-IP handoffs per token:
 *   host_staged : CPU blocks on the producer (vkWaitForFences), bounces the tensor
 *                 through host staging memory (DMA_BUF_IOCTL_SYNC brackets + memcpy)
 *                 and runs the TPU stage on host pointers.
 *   sync_file   : zero-copy. GPU completion is exported as a SYNC_FD semaphore
 *                 payload and retired through fs_iova_pool_signal_fence(); TPU
 *                 completion is exported with DMA_BUF_IOCTL_EXPORT_SYNC_FILE and
 *                 imported as the next Vulkan submission's wait semaphore.
 *   r_iif       : zero-copy. Each handoff is an inter-IP fence (IIF) created on
 *                 the IIF device node (clean-room candidate ABI, see
 *                 volcanic_token_loop_util.h); when the producing IP cannot signal
 *                 the IIF natively, the CPU proxies the signal (reported as
 *                 iif_signal_path=cpu_proxy). Unavailable IIF -> arm skipped.
 *
 * --mock runs every stage on the CPU over the same pinned pool slots (and a
 * software IIF emulator) so host CI verifies the full control/data path,
 * numerics (cos >= 0.9999 vs an FP64 reference) and the JSON schema.
 * --live drives Vulkan (dlopen libvulkan) + libopenbuenos EdgeTPU zero-copy
 * IOVAs (or --tpu-backend cpu) on ARM64 Android/Linux.
 *
 * Attention scores/softmax over a KV cache are intentionally NOT modelled; each
 * token is teacher-forced from a deterministic embedding table so arms are
 * numerically comparable token-by-token.
 */
#include "freesched.h"
#include "fs_iova_pool.h"
#include "volcanic_token_loop_util.h"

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
#include <unistd.h>
#endif

#if defined(__linux__) && __has_include(<vulkan/vulkan.h>)
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan.h>
#define FS_TL_HAVE_VULKAN 1
#include "volcanic_tpu_spirv.h"
#include "volcanic_token_loop_spirv.h"
#else
#define FS_TL_HAVE_VULKAN 0
#endif

#ifdef FREESCHED_HAVE_LIBOPENBUENOS
#include "openbuenos.h"
#endif

namespace {

using namespace fs_tokloop;

enum Arm { ARM_HOST_STAGED = 0, ARM_SYNC_FILE = 1, ARM_R_IIF = 2, ARM_COUNT = 3 };
const char* const kArmNames[ARM_COUNT] = {"host_staged", "sync_file", "r_iif"};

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

void reference_token(const Model& m, uint32_t tok, double* out) {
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
    }
    for (uint32_t n = 0u; n < d; ++n) {
      double acc = 0.0;
      const int8_t* row = wf + static_cast<size_t>(n) * d;
      for (uint32_t k = 0u; k < d; ++k) acc += static_cast<double>(row[k]) * a[k];
      y[n] = acc;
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
  SLOT_PARAM_BASE = 6u /* scale[l] = BASE + l, gamma[l] = BASE + L + l */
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
  uint32_t scale_slot(uint32_t l) const { return SLOT_PARAM_BASE + l; }
  uint32_t gamma_slot(uint32_t l) const { return SLOT_PARAM_BASE + layers + l; }
  fs_dmabuf_t* sbuf(uint32_t slot) const { return fs_iova_pool_slot_buffer(small, slot); }
  fs_dmabuf_t* wbuf(uint32_t l) const { return fs_iova_pool_slot_buffer(weights, l); }
  float* host(fs_dmabuf_t* b) const { return static_cast<float*>(b->host_ptr); }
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

/* Pool submission bookkeeping (a slot is INFLIGHT on `dev` until its fence retires). */
bool slot_begin(fs_iova_pool_t* pool, uint32_t slot, fs_dev_t dev, fs_iova_submission_t* sub) {
  return fs_iova_pool_submit(pool, slot, dev, sub) == FS_OK;
}
bool slot_end(fs_iova_pool_t* pool, fs_iova_submission_t* sub, int sync_fd) {
  return fs_iova_pool_signal_fence(pool, sub, sync_fd, FS_OK) == FS_OK;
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
  double   tpu_hw_us = 0.0;
  double   sync_us = 0.0; /* time spent in fence waits / exports / imports / staging */
};

struct IifConfig {
  uint32_t gpu_ip = FS_IIF_IP_GPU;
  uint32_t tpu_ip = FS_IIF_IP_TPU;
  uint32_t timeout_ms = 5000u;
};

class Executor {
 public:
  virtual ~Executor() = default;
  virtual const char* name() const = 0;
  /* Returns nullptr if the arm can run, else a short skip reason. */
  virtual const char* arm_unavailable(Arm arm) const = 0;
  virtual bool run_token(Arm arm, uint32_t tok, float* out_hidden, TokenCounters* c, std::string* err) = 0;
};

/* IIF handoff helper: producer completion already observed -> create/signal/wait/destroy. */
bool iif_handoff(IifFences* iif, uint32_t signaler_ip, uint32_t timeout_ms, TokenCounters* c,
                 std::string* err) {
  int h = -1;
  int rc = iif->create(signaler_ip, 1u, &h);
  if (rc != IIF_OK) {
    *err = "IIF create failed (" + std::string(iif_errno_reason(iif->last_errno())) + ")";
    return false;
  }
  rc = iif->signal(h, 0);
  if (rc == IIF_OK) rc = iif->wait(h, timeout_ms);
  iif->destroy(h);
  if (rc != IIF_OK) {
    *err = "IIF signal/wait failed rc=" + std::to_string(rc) + " (" +
           std::string(iif_errno_reason(iif->last_errno())) + ")";
    return false;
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
  MockExecutor(const Model& m, Pools* p, IifFences* iif, const IifConfig& ic)
      : m_(m), p_(p), iif_(iif), ic_(ic), stage_in_(m.d), stage_out_(m.d) {}
  const char* name() const override { return "mock_cpu"; }
  const char* arm_unavailable(Arm arm) const override {
    if (arm == ARM_R_IIF && iif_->kind() == FS_IIF_BACKEND_NONE) return "iif_unavailable";
    return nullptr;
  }

  bool run_token(Arm arm, uint32_t tok, float* out_hidden, TokenCounters* c, std::string* err) override {
    const uint32_t d = m_.d;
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
      const int8_t* wf = m_.w_ffn.data() + static_cast<size_t>(l) * d * d;
      fs_iova_submission_t sm{}, so{};
      /* GPU stage A (emulated) writes straight into the pinned mid slot. */
      if (!slot_begin(p_->small, p_->mid_slot(l), FS_DEV_GPU_VK, &sm)) {
        *err = "pool submit(mid, GPU) rejected";
        return false;
      }
      cpu_gemv_f32(p_->host(p_->wbuf(l)), x, p_->host(mid), d);
      uint64_t t0 = now_ns();
      bool ok = true;
      if (arm == ARM_HOST_STAGED) {
        ok = slot_end(p_->small, &sm, -1) &&
             cpu_read(ctx, mid, stage_in_.data(), d * sizeof(float), &c->cpu_dma_syncs);
        c->inter_ip_host_copies += 1u;
      } else if (arm == ARM_SYNC_FILE) {
        ok = fence_roundtrip(FS_DEV_GPU_VK, &sm, c);
      } else {
        ok = iif_handoff(iif_, ic_.gpu_ip, ic_.timeout_ms, c, err) && slot_end(p_->small, &sm, -1);
      }
      c->sync_us += static_cast<double>(now_ns() - t0) / 1e3;
      if (!ok) {
        if (err->empty()) *err = "GPU->TPU handoff failed";
        return false;
      }
      /* EdgeTPU stage (emulated W8A16). */
      if (!slot_begin(p_->small, p_->out_slot(l), FS_DEV_TPU, &so)) {
        *err = "pool submit(out, TPU) rejected";
        return false;
      }
      if (arm == ARM_HOST_STAGED) {
        cpu_tpu_w8a16(wf, stage_in_.data(), stage_out_.data(), d, &scratch_);
      } else {
        cpu_tpu_w8a16(wf, p_->host(mid), p_->host(out), d, &scratch_);
      }
      t0 = now_ns();
      if (arm == ARM_HOST_STAGED) {
        ok = cpu_write(ctx, out, stage_out_.data(), d * sizeof(float), &c->cpu_dma_syncs) &&
             slot_end(p_->small, &so, -1);
        c->inter_ip_host_copies += 1u;
      } else if (arm == ARM_SYNC_FILE) {
        ok = fence_roundtrip(FS_DEV_TPU, &so, c);
      } else {
        ok = iif_handoff(iif_, ic_.tpu_ip, ic_.timeout_ms, c, err) && slot_end(p_->small, &so, -1);
      }
      c->sync_us += static_cast<double>(now_ns() - t0) / 1e3;
      if (!ok) {
        if (err->empty()) *err = "TPU->GPU handoff failed";
        return false;
      }
      /* GPU stage C (emulated): dequant + residual + RMSNorm in place. */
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
    bool ok = fs_fence_signal(&f, -1) == FS_OK && fs_fence_wait(&f, 5000u) == FS_OK &&
              slot_end(p_->small, sub, -1);
    fs_fence_close(&f);
    c->fence_handoffs += 1u;
    return ok;
  }

  const Model&       m_;
  Pools*             p_;
  IifFences*         iif_;
  IifConfig          ic_;
  std::vector<float> stage_in_, stage_out_, scratch_;
};

/* -------------------------------------------------------------------------
 * Live executor: Volcanic Vulkan + EdgeTPU (libopenbuenos or CPU fallback)
 * ------------------------------------------------------------------------- */
#if FS_TL_HAVE_VULKAN

int dup_cloexec(int fd) {
  if (fd < 0) return -1;
  return fcntl(fd, F_DUPFD_CLOEXEC, 0);
}

bool poll_sync_fd(int fd, int timeout_ms) {
  if (fd < 0) return true;
  struct pollfd pfd;
  std::memset(&pfd, 0, sizeof(pfd));
  pfd.fd = fd;
  pfd.events = POLLIN;
  const int rc = poll(&pfd, 1, timeout_ms);
  return rc > 0 && (pfd.revents & (POLLERR | POLLNVAL)) == 0;
}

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

  VkCommandPool         cmd_pool = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkDescriptorPool      dpool = VK_NULL_HANDLE;
  VkPipelineLayout      gemv_layout = VK_NULL_HANDLE, norm_layout = VK_NULL_HANDLE;
  VkPipeline            gemv_pipe = VK_NULL_HANDLE, norm_pipe = VK_NULL_HANDLE;
  VkFence               fence = VK_NULL_HANDLE;
  VkSemaphore           sem_export = VK_NULL_HANDLE;
  VkSemaphore           sem_import = VK_NULL_HANDLE;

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
      bool em = false, emfd = false, dmabuf = false, semfd = false, es = false;
      for (const auto& e : exts) {
        if (!std::strcmp(e.extensionName, "VK_KHR_external_memory")) em = true;
        else if (!std::strcmp(e.extensionName, "VK_KHR_external_memory_fd")) emfd = true;
        else if (!std::strcmp(e.extensionName, "VK_EXT_external_memory_dma_buf")) dmabuf = true;
        else if (!std::strcmp(e.extensionName, "VK_KHR_external_semaphore_fd")) semfd = true;
        else if (!std::strcmp(e.extensionName, "VK_KHR_external_semaphore")) es = true;
      }
      if (!(em && emfd && dmabuf)) continue;
      int score = 10 + ((props.vendorID == 0x1010u || std::strstr(props.deviceName, "PowerVR")) ? 100 : 0) +
                  ((semfd && es) ? 10 : 0);
      if (score > best) {
        best = score;
        phys = pd;
        vendor_id = props.vendorID;
        has_sem_fd = semfd && es;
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
    *out = VkDmaBuffer{};
    VkExternalMemoryBufferCreateInfo embci{};
    embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &embci;
    bci.size = static_cast<VkDeviceSize>(b->size);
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
    if (vkGetMemoryFdPropertiesKHR(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, b->dmabuf_fd, &fdp) !=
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
    const int fd = dup_cloexec(b->dmabuf_fd);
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
    mai.allocationSize = std::max<VkDeviceSize>(reqs.size, static_cast<VkDeviceSize>(b->size));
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
    out->size = static_cast<VkDeviceSize>(b->size);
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

  /* [optional residual+RMSNorm of layer l-1] -> [optional GEMV of layer l], recorded once. */
  bool record(VkCommandBuffer cb, VkDescriptorSet norm_set, VkDescriptorSet gemv_set, uint32_t d, float eps) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
    barrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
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
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT);
    return vkEndCommandBuffer(cb) == VK_SUCCESS;
  }

  /*
   * Submits `cb`. wait_fd (owned, may be -1) is imported as a temporary SYNC_FD
   * wait-semaphore payload (or CPU-polled if import is unavailable). If
   * export_fd != nullptr the completion is exported as a SYNC_FD.
   */
  bool submit(VkCommandBuffer cb, int wait_fd, int* export_fd, bool use_fence, TokenCounters* c) {
    if (export_fd) *export_fd = -1;
    VkSemaphore wait_sem = VK_NULL_HANDLE;
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (wait_fd >= 0) {
      bool imported = false;
      if (has_sem_fd) {
        VkImportSemaphoreFdInfoKHR ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
        ii.semaphore = sem_import;
        ii.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        ii.fd = wait_fd;
        imported = vkImportSemaphoreFdKHR(device, &ii) == VK_SUCCESS; /* fd owned by driver on success */
      }
      if (imported) {
        wait_sem = sem_import;
        c->sync_files_imported += 1u;
      } else {
        const bool ok = poll_sync_fd(wait_fd, 5000);
        close(wait_fd);
        if (!ok) return false;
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
    if (export_fd && has_sem_fd) {
      si.signalSemaphoreCount = 1u;
      si.pSignalSemaphores = &sem_export;
    }
    if (use_fence) vkResetFences(device, 1u, &fence);
    if (vkQueueSubmit(queue, 1u, &si, use_fence ? fence : VK_NULL_HANDLE) != VK_SUCCESS) return false;
    if (export_fd && has_sem_fd) {
      VkSemaphoreGetFdInfoKHR gi{};
      gi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
      gi.semaphore = sem_export;
      gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
      int fd = -1;
      if (vkGetSemaphoreFdKHR(device, &gi, &fd) != VK_SUCCESS) return false;
      *export_fd = fd; /* -1 is legal: payload already signaled */
      c->sync_files_exported += 1u;
    }
    return true;
  }

  bool wait_fence() { return vkWaitForFences(device, 1u, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS; }

  void shutdown() {
    if (device) {
      if (queue) vkQueueWaitIdle(queue);
      if (sem_export) vkDestroySemaphore(device, sem_export, nullptr);
      if (sem_import) vkDestroySemaphore(device, sem_import, nullptr);
      if (fence) vkDestroyFence(device, fence, nullptr);
      if (gemv_pipe) vkDestroyPipeline(device, gemv_pipe, nullptr);
      if (norm_pipe) vkDestroyPipeline(device, norm_pipe, nullptr);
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

class LiveExecutor : public Executor {
 public:
  LiveExecutor(const Model& m, Pools* p, IifFences* iif, const IifConfig& ic, bool tpu_ob)
      : m_(m), p_(p), iif_(iif), ic_(ic), tpu_ob_(tpu_ob), stage_in_(m.d), stage_out_(m.d), ones_(m.d, 1.0f) {}
  ~LiveExecutor() override { shutdown(); }

  const char* name() const override { return tpu_ob_ ? "live_vulkan_openbuenos" : "live_vulkan_cpu_tpu"; }
  const char* arm_unavailable(Arm arm) const override {
    if (arm == ARM_SYNC_FILE && !vk_.has_sem_fd) return "vk_external_semaphore_sync_fd_unavailable";
    if (arm == ARM_R_IIF && iif_->kind() == FS_IIF_BACKEND_NONE) return "iif_unavailable";
    return nullptr;
  }
  const VkRunner& vk() const { return vk_; }

  bool init(const char* preferred, const char* heap, const char* dive, std::string* err) {
    const uint32_t L = m_.layers;
    if (!vk_.init(preferred, 2u * L, err)) return false;
    const uint32_t n_small = SLOT_PARAM_BASE + 2u * L;
    vsmall_.resize(n_small);
    vw_.resize(L);
    for (uint32_t s = 0u; s < n_small; ++s) {
      if (!vk_.import_dmabuf(p_->sbuf(s), &vsmall_[s], err)) return false;
    }
    for (uint32_t l = 0u; l < L; ++l) {
      if (!vk_.import_dmabuf(p_->wbuf(l), &vw_[l], err)) return false;
    }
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
    for (uint32_t l = 0u; l <= L; ++l) {
      const VkDescriptorSet ns = (l > 0u) ? norm_sets_[l - 1u] : VK_NULL_HANDLE;
      const VkDescriptorSet gs = (l < L) ? gemv_sets_[l] : VK_NULL_HANDLE;
      if (!vk_.record(cmds_[l], ns, gs, m_.d, m_.eps)) {
        *err = "Vulkan command buffer recording failed";
        return false;
      }
    }
#ifdef FREESCHED_HAVE_LIBOPENBUENOS
    if (tpu_ob_) {
      ob_config_t cfg = ob_config_default();
      cfg.mock_mode = 0;
      cfg.dma_heap_path = heap;
      cfg.perf_mode = 5u;
      if (ob_context_create(&cfg, &ob_) != OB_OK || !ob_) {
        *err = "ob_context_create failed (EdgeTPU node unavailable? try --tpu-backend cpu)";
        ob_ = nullptr;
        return false;
      }
      if (ob_gemm_register_builtin_emitter(ob_, dive) != OB_OK) {
        *err = std::string("ob_gemm_register_builtin_emitter failed: ") + ob_context_last_error(ob_);
        return false;
      }
      for (uint32_t pp = 0u; pp < 2u; ++pp) {
        if (!ob_map(p_->sbuf(p_->mid_slot(pp)), &mid_iova_[pp]) || !ob_map(p_->sbuf(p_->out_slot(pp)), &out_iova_[pp])) {
          *err = std::string("ob_dmabuf_map failed: ") + ob_context_last_error(ob_);
          return false;
        }
      }
    }
#else
    (void)heap;
    (void)dive;
    if (tpu_ob_) {
      *err = "built without FREESCHED_HAVE_LIBOPENBUENOS; use --tpu-backend cpu";
      return false;
    }
#endif
    return true;
  }

  bool run_token(Arm arm, uint32_t tok, float* out_hidden, TokenCounters* c, std::string* err) override {
    const uint32_t d = m_.d;
    fs_context_t* ctx = p_->ctx;
    fs_dmabuf_t* xb = p_->sbuf(SLOT_X);
    if (!cpu_write(ctx, xb, m_.embed.data() + static_cast<size_t>(tok) * d, d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "embedding upload failed";
      return false;
    }
    int pending_t2g = -1; /* sync_file arm: TPU completion -> next GPU wait */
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
      uint64_t t0 = 0u;
      bool ok = true;
      if (arm == ARM_HOST_STAGED) {
        ok = vk_.submit(cmds_[l], -1, nullptr, true, c);
        t0 = now_ns();
        ok = ok && vk_.wait_fence() && slot_end(p_->small, &sm, -1) &&
             cpu_read(ctx, mid, stage_in_.data(), d * sizeof(float), &c->cpu_dma_syncs);
        c->inter_ip_host_copies += 1u;
      } else if (arm == ARM_SYNC_FILE) {
        int g2t = -1;
        ok = vk_.submit(cmds_[l], pending_t2g, &g2t, false, c);
        pending_t2g = -1;
        t0 = now_ns();
        /* fs_iova_pool retires the slot only after the exported sync_file signals. */
        ok = ok && slot_end(p_->small, &sm, g2t);
        if (g2t >= 0) close(g2t);
        c->fence_handoffs += 1u;
      } else {
        int g2t = -1;
        ok = vk_.submit(cmds_[l], -1, &g2t, !vk_.has_sem_fd, c);
        t0 = now_ns();
        /* CPU proxy: observe GPU completion, then signal the IIF the TPU side waits on. */
        ok = ok && (vk_.has_sem_fd ? poll_sync_fd(g2t, 5000) : vk_.wait_fence());
        if (g2t >= 0) close(g2t);
        ok = ok && iif_handoff(iif_, ic_.gpu_ip, ic_.timeout_ms, c, err) && slot_end(p_->small, &sm, -1);
      }
      c->sync_us += static_cast<double>(now_ns() - t0) / 1e3;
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
      t0 = now_ns();
      if (arm == ARM_HOST_STAGED) {
        ok = cpu_write(ctx, out, stage_out_.data(), d * sizeof(float), &c->cpu_dma_syncs) &&
             slot_end(p_->small, &so, -1);
        c->inter_ip_host_copies += 1u;
      } else if (arm == ARM_SYNC_FILE) {
        fs_fence_t f = fs_fence_init(FS_DEV_TPU);
        if (fs_buffer_export_sync_file(ctx, out, FS_DMA_SYNC_READ, &f) == FS_OK && f.sync_file_fd >= 0) {
          pending_t2g = f.sync_file_fd; /* ownership moves into the next vkQueueSubmit wait */
          f.sync_file_fd = -1;
          c->sync_files_exported += 1u;
        }
        fs_fence_close(&f);
        ok = slot_end(p_->small, &so, -1);
        c->fence_handoffs += 1u;
      } else {
        ok = iif_handoff(iif_, ic_.tpu_ip, ic_.timeout_ms, c, err) && slot_end(p_->small, &so, -1);
      }
      c->sync_us += static_cast<double>(now_ns() - t0) / 1e3;
      if (!ok) {
        if (pending_t2g >= 0) close(pending_t2g);
        if (err->empty()) *err = "TPU->GPU handoff failed at layer " + std::to_string(l);
        return false;
      }
    }
    /* Final residual + RMSNorm of layer L-1, then CPU readback at the token boundary. */
    if (!vk_.submit(cmds_[m_.layers], pending_t2g, nullptr, true, c) || !vk_.wait_fence()) {
      *err = "final GPU norm submit failed";
      return false;
    }
    if (!cpu_read(ctx, xb, out_hidden, d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "hidden-state readback failed";
      return false;
    }
    return true;
  }

  void shutdown() {
#ifdef FREESCHED_HAVE_LIBOPENBUENOS
    if (ob_) {
      for (uint32_t pp = 0u; pp < 2u; ++pp) {
        if (mid_iova_[pp]) (void)ob_dmabuf_unmap(ob_, mid_iova_[pp]);
        if (out_iova_[pp]) (void)ob_dmabuf_unmap(ob_, out_iova_[pp]);
        mid_iova_[pp] = out_iova_[pp] = 0u;
      }
      ob_context_destroy(ob_);
      ob_ = nullptr;
    }
#endif
    (void)ones_.size(); /* host-staged EdgeTPU tile scale vector (libopenbuenos builds) */
    for (VkDmaBuffer& b : vsmall_) vk_.destroy_buffer(&b);
    for (VkDmaBuffer& b : vw_) vk_.destroy_buffer(&b);
    vsmall_.clear();
    vw_.clear();
    vk_.shutdown();
  }

  uint64_t ob_upfront_maps() const { return ob_upfront_maps_; }

 private:
#ifdef FREESCHED_HAVE_LIBOPENBUENOS
  bool ob_map(fs_dmabuf_t* b, uint64_t* out_iova) {
    const off_t len = lseek(b->dmabuf_fd, 0, SEEK_END);
    const uint64_t sz = (len > 0 && static_cast<size_t>(len) >= b->size) ? static_cast<uint64_t>(len)
                                                                         : static_cast<uint64_t>(b->size);
    if (ob_dmabuf_map(ob_, b->dmabuf_fd, 0u, sz, OB_BUF_BIDIRECTIONAL, out_iova) != OB_OK) return false;
    ob_upfront_maps_ += 1u;
    return true;
  }
#endif

  bool run_tpu(bool staged, const int8_t* wf, uint32_t pp, fs_dmabuf_t* mid, fs_dmabuf_t* out, TokenCounters* c,
               std::string* err) {
    const uint32_t d = m_.d;
#ifdef FREESCHED_HAVE_LIBOPENBUENOS
    if (tpu_ob_) {
      ob_invoke_stats_t st{};
      ob_status_t rc;
      if (staged) {
        rc = ob_gemm_matmul_f32_w8a16_tile(ob_, stage_in_.data(), wf, ones_.data(), d, d, stage_out_.data(), &st);
      } else {
        rc = ob_gemm_matmul_f32_w8a16_dmabuf(ob_, mid_iova_[pp], d * sizeof(float), wf, d, d, out_iova_[pp],
                                             d * sizeof(float), &st);
      }
      if (rc != OB_OK) {
        *err = std::string("EdgeTPU W8A16 failed: ") + ob_status_string(rc) + " (" + ob_context_last_error(ob_) + ")";
        return false;
      }
      c->tpu_hw_us += static_cast<double>(st.hw_execution_us);
      return true;
    }
#endif
    (void)pp;
    if (staged) {
      cpu_tpu_w8a16(wf, stage_in_.data(), stage_out_.data(), d, &scratch_);
      return true;
    }
    /* CPU-emulated TPU on the shared DMA-BUFs (needs CPU cache maintenance). */
    if (!cpu_read(p_->ctx, mid, stage_in_.data(), d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "cpu-tpu mid read failed";
      return false;
    }
    cpu_tpu_w8a16(wf, stage_in_.data(), stage_out_.data(), d, &scratch_);
    if (!cpu_write(p_->ctx, out, stage_out_.data(), d * sizeof(float), &c->cpu_dma_syncs)) {
      *err = "cpu-tpu out write failed";
      return false;
    }
    return true;
  }

  const Model&                 m_;
  Pools*                       p_;
  IifFences*                   iif_;
  IifConfig                    ic_;
  bool                         tpu_ob_;
  VkRunner                     vk_;
  std::vector<VkDmaBuffer>     vsmall_, vw_;
  std::vector<VkDescriptorSet> gemv_sets_, norm_sets_;
  std::vector<VkCommandBuffer> cmds_;
  std::vector<float>           stage_in_, stage_out_, ones_, scratch_;
  uint64_t                     ob_upfront_maps_ = 0u;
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

void run_arm(Executor* ex, Arm arm, const Model& m, const RunConfig& rc, const std::vector<double>& ref,
             Pools* pools, ArmResult* r) {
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
      r->error = "warmup: " + err;
      return;
    }
  }
  r->outputs.assign(static_cast<size_t>(rc.tokens) * d, 0.0f);
  const HotStats hot0 = context_hot_stats(pools->ctx);
  std::vector<OdpmRail> e0, e1;
  odpm_read_all(rc.odpm_root, &e0);
  double vol = 0.0, nonvol = 0.0, allthr = 0.0;
  int from_proc = 1;
  const uint64_t loop0 = now_ns();
  for (uint32_t t = 0u; t < rc.tokens; ++t) {
    const CtxSwitchSample c0 = sample_ctx_switches();
    const uint64_t t0 = now_ns();
    if (!ex->run_token(arm, token_id(t, m.vocab), r->outputs.data() + static_cast<size_t>(t) * d, &r->totals,
                       &err)) {
      r->error = "token " + std::to_string(t) + ": " + err;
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

void print_num_or_null(bool avail, double v) {
  if (avail) {
    std::printf("%.9g", v);
  } else {
    std::printf("null");
  }
}

void json_escape_print(const std::string& s) {
  std::putchar('"');
  for (char ch : s) {
    if (ch == '"' || ch == '\\') {
      std::putchar('\\');
      std::putchar(ch);
    } else if (static_cast<unsigned char>(ch) < 0x20u) {
      std::printf("\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(ch)));
    } else {
      std::putchar(ch);
    }
  }
  std::putchar('"');
}

void print_iif_probe_json(const char* dev, const IifProbe& p, const IifAbi& abi) {
  std::printf(
      "{\"dev\":\"%s\",\"node_present\":%s,\"opened\":%s,\"create_ok\":%s,\"signal_ok\":%s,\"wait_ok\":%s,"
      "\"usable\":%s,\"open_errno\":%d,\"create_errno\":%d,\"signal_errno\":%d,\"wait_errno\":%d,"
      "\"reason\":\"%s\",\"abi\":\"cleanroom-candidate-v1\",\"ioctl_create\":\"0x%lx\","
      "\"ioctl_signal\":\"0x%lx\",\"ioctl_wait\":\"0x%lx\"}",
      dev ? dev : "", p.node_present ? "true" : "false", p.opened ? "true" : "false",
      p.create_ok ? "true" : "false", p.signal_ok ? "true" : "false", p.wait_ok ? "true" : "false",
      p.usable ? "true" : "false", p.open_errno, p.create_errno, p.signal_errno, p.wait_errno,
      p.reason ? p.reason : "", abi.create_req, abi.signal_req, abi.wait_req);
}

void print_usage(const char* argv0) {
  std::fprintf(stderr,
               "Usage: %s [--mock|--live] [options]\n"
               "  --layers <L>              Transformer blocks per token (1..64, default 12)\n"
               "  --tokens <T>              Measured decode tokens (1..4096, default 64)\n"
               "  --d <n>                   Hidden size in {512,1024,1536,2048} (default 512)\n"
               "  --warmup <n>              Warmup tokens per arm (default 2)\n"
               "  --arms <list>             Comma list of host_staged,sync_file,r_iif (default all)\n"
               "  --min-cos <x>             Parity gate vs FP64 reference (default 0.9999)\n"
               "  --seed <n>                Model PRNG seed (default 20261202)\n"
               "  --iif-dev <path>          IIF device node (default /dev/iif)\n"
               "  --iif-gpu-ip <n> / --iif-tpu-ip <n>  Signaler IP ids (default 2 / 1)\n"
               "  --iif-ioctl-create|--iif-ioctl-signal|--iif-ioctl-wait <hex>  ABI overrides\n"
               "  --iif-sw-fallback         Live: run r_iif on the software IIF emulator if /dev/iif is unusable\n"
               "  --require-iif             Fail unless the r_iif arm ran\n"
               "  --iif-probe-only          Probe the IIF node, print JSON and exit\n"
               "  --odpm-root <dir>         IIO root (default /sys/bus/iio/devices)\n"
               "  --odpm-unit-j <x>         Joules per energy_value unit (default 1e-6)\n"
               "  --heap <path>             DMA-BUF heap (default /dev/dma_heap/system)\n"
               "  --dive <path>             Optional RV64 DIVE interpreter for libopenbuenos\n"
               "  --preferred-driver <str>  Vulkan device name filter (default PowerVR)\n"
               "  --tpu-backend <openbuenos|cpu>  Live EdgeTPU stage backend (default openbuenos)\n"
               "  --json                    Emit JSON\n",
               argv0);
}

bool parse_u32(const char* s, uint32_t* out) {
  if (!s || !*s) return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long v = std::strtoul(s, &end, 0);
  if (errno != 0 || !end || *end != '\0' || v > 0xFFFFFFFFul) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

bool parse_ulong(const char* s, unsigned long* out) {
  if (!s || !*s) return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long v = std::strtoul(s, &end, 0);
  if (errno != 0 || !end || *end != '\0') return false;
  *out = v;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  bool        live = false;
  bool        json = false;
  bool        probe_only = false;
  bool        require_iif = false;
  bool        iif_sw_fallback = false;
  uint32_t    layers = 12u, d = 512u;
  uint32_t    seed = 20261202u;
  bool        arm_on[ARM_COUNT] = {true, true, true};
  const char* iif_dev = "/dev/iif";
  const char* heap = "/dev/dma_heap/system";
  const char* dive = nullptr;
  const char* preferred = "PowerVR";
  const char* tpu_backend = "openbuenos";
  RunConfig   rc;
  IifConfig   ic;
  IifAbi      abi = iif_default_abi();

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
    } else if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
      print_usage(argv[0]);
      return 0;
    } else if (v == nullptr) {
      ok = false;
    } else {
      ++i;
      if (!std::strcmp(a, "--layers")) ok = parse_u32(v, &layers);
      else if (!std::strcmp(a, "--tokens")) ok = parse_u32(v, &rc.tokens);
      else if (!std::strcmp(a, "--d")) ok = parse_u32(v, &d);
      else if (!std::strcmp(a, "--warmup")) ok = parse_u32(v, &rc.warmup);
      else if (!std::strcmp(a, "--seed")) ok = parse_u32(v, &seed);
      else if (!std::strcmp(a, "--min-cos")) rc.min_cos = std::atof(v);
      else if (!std::strcmp(a, "--iif-dev")) iif_dev = v;
      else if (!std::strcmp(a, "--iif-gpu-ip")) ok = parse_u32(v, &ic.gpu_ip);
      else if (!std::strcmp(a, "--iif-tpu-ip")) ok = parse_u32(v, &ic.tpu_ip);
      else if (!std::strcmp(a, "--iif-ioctl-create")) ok = parse_ulong(v, &abi.create_req);
      else if (!std::strcmp(a, "--iif-ioctl-signal")) ok = parse_ulong(v, &abi.signal_req);
      else if (!std::strcmp(a, "--iif-ioctl-wait")) ok = parse_ulong(v, &abi.wait_req);
      else if (!std::strcmp(a, "--odpm-root")) rc.odpm_root = v;
      else if (!std::strcmp(a, "--odpm-unit-j")) rc.odpm_unit_j = std::atof(v);
      else if (!std::strcmp(a, "--heap")) heap = v;
      else if (!std::strcmp(a, "--dive")) dive = v;
      else if (!std::strcmp(a, "--preferred-driver")) preferred = v;
      else if (!std::strcmp(a, "--tpu-backend")) tpu_backend = v;
      else if (!std::strcmp(a, "--arms")) {
        for (bool& on : arm_on) on = false;
        std::string list(v);
        size_t pos = 0u;
        while (ok && pos <= list.size()) {
          const size_t comma = list.find(',', pos);
          const std::string tok = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
          bool matched = false;
          for (int k = 0; k < ARM_COUNT; ++k) {
            if (tok == kArmNames[k]) {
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

  if (probe_only) {
    const IifProbe p = iif_probe(iif_dev, abi, ic.gpu_ip, nullptr);
    print_iif_probe_json(iif_dev, p, abi);
    std::printf("\n");
    return 0;
  }

  const bool d_ok = (d == 512u || d == 1024u || d == 1536u || d == 2048u);
  const bool tpu_ob = (std::strcmp(tpu_backend, "openbuenos") == 0);
  if (!d_ok || layers == 0u || layers > 64u || rc.tokens == 0u || rc.tokens > 4096u || rc.warmup > 64u ||
      !(rc.min_cos > 0.0 && rc.min_cos <= 1.0) ||
      (!tpu_ob && std::strcmp(tpu_backend, "cpu") != 0)) {
    std::fprintf(stderr,
                 "Invalid config: d=%u (EdgeTPU W8A16 needs 512/1024/1536/2048) layers=%u (1..64) "
                 "tokens=%u (1..4096) warmup=%u (<=64) min_cos=%g tpu_backend=%s\n",
                 d, layers, rc.tokens, rc.warmup, rc.min_cos, tpu_backend);
    return 2;
  }

  Model model;
  build_model(&model, d, layers, seed);

  /* FP64 reference for every measured token. */
  std::vector<double> ref(static_cast<size_t>(rc.tokens) * d);
  for (uint32_t t = 0u; t < rc.tokens; ++t) {
    reference_token(model, token_id(t, model.vocab), ref.data() + static_cast<size_t>(t) * d);
  }

  /* IIF runtime detection. */
  IifFences iif;
  const IifProbe probe = iif_probe(iif_dev, abi, ic.gpu_ip, live ? &iif : nullptr);
  const char* iif_signal_path = "none";
  if (!live) {
    iif.init_sw();
    iif_signal_path = "sw_emulated";
  } else if (iif.kind() == FS_IIF_BACKEND_KERNEL) {
    iif_signal_path = "cpu_proxy"; /* producer IPs cannot natively signal from this userspace path */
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
#if FS_TL_HAVE_VULKAN
  LiveExecutor* live_ex = nullptr;
#endif
  if (!live) {
    mock_ex = new MockExecutor(model, &pools, &iif, ic);
    ex = mock_ex;
  } else {
#if FS_TL_HAVE_VULKAN
    live_ex = new LiveExecutor(model, &pools, &iif, ic, tpu_ob);
    if (!live_ex->init(preferred, heap, dive, &err)) {
      std::fprintf(stderr, "ERROR: live init failed: %s\n", err.c_str());
      delete live_ex;
      pools_destroy(&pools);
      fs_context_destroy(fctx);
      return 1;
    }
    gpu_name = live_ex->vk().device_name;
    ob_upfront_maps = live_ex->ob_upfront_maps();
    ex = live_ex;
#else
    (void)preferred;
    (void)dive;
    std::fprintf(stderr, "ERROR: --live requires Linux/Android Vulkan headers\n");
    pools_destroy(&pools);
    fs_context_destroy(fctx);
    return 1;
#endif
  }

  /* Everything is allocated, uploaded, imported and IOVA-mapped: enter the hot loop. */
  if (!pools_enter_hot(&pools)) {
    std::fprintf(stderr, "ERROR: fs_iova_pool_enter_hot_loop failed\n");
    delete ex;
    pools_destroy(&pools);
    fs_context_destroy(fctx);
    return 1;
  }

  ArmResult results[ARM_COUNT];
  for (int k = 0; k < ARM_COUNT; ++k) {
    if (!arm_on[k]) {
      results[k].skip_reason = "not_selected";
      continue;
    }
    run_arm(ex, static_cast<Arm>(k), model, rc, ref, &pools, &results[k]);
  }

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
  if (require_iif && !results[ARM_R_IIF].ran) pass = false;

  const double L2 = 2.0 * static_cast<double>(layers);
  if (json) {
    std::printf("{\"pass\":%s,\"mode\":\"%s\",\"executor\":\"%s\",\"gpu\":", pass ? "true" : "false",
                live ? "live" : "mock", ex->name());
    json_escape_print(gpu_name);
    std::printf(",\"tpu_backend\":\"%s\",\"layers\":%u,\"tokens\":%u,\"warmup\":%u,\"d_model\":%u,"
                "\"min_cos\":%.6f,\"handoffs_per_tok\":%u,",
                live ? tpu_backend : "cpu_emulated", layers, rc.tokens, rc.warmup, d, rc.min_cos, 2u * layers);
    std::printf("\"iova_pool\":{\"slots\":%u,\"weight_slots\":%u,\"cacheability\":\"%s\",\"coherency\":\"%s\","
                "\"upfront_pin_count\":%llu,\"hot_loop_map_count\":%llu,\"hot_loop_unmap_count\":%llu,"
                "\"total_submissions\":%llu,\"completed_drains\":%llu,\"ob_upfront_iova_maps\":%llu},",
                ps_small.slot_count, ps_w.slot_count, fs_cacheability_name(FS_CACHE_CACHED),
                fs_coherency_policy_name(FS_COHERENCY_POLICY_CACHED_SYNC),
                static_cast<unsigned long long>(ps_small.upfront_pin_count + ps_w.upfront_pin_count),
                static_cast<unsigned long long>(hot_maps), static_cast<unsigned long long>(hot_unmaps),
                static_cast<unsigned long long>(ps_small.total_submissions + ps_w.total_submissions),
                static_cast<unsigned long long>(ps_small.completed_drains + ps_w.completed_drains),
                static_cast<unsigned long long>(ob_upfront_maps));
    std::printf("\"iif\":{\"backend\":\"%s\",\"signal_path\":\"%s\",\"probe\":", iif_backend_name(iif.kind()),
                iif_signal_path);
    print_iif_probe_json(iif_dev, probe, abi);
    std::printf("},\"arms\":[");
    bool first_out = true;
    for (int k = 0; k < ARM_COUNT; ++k) {
      const ArmResult& r = results[k];
      if (!first_out) std::printf(",");
      first_out = false;
      std::printf("{\"arm\":\"%s\",\"ran\":%s", kArmNames[k], r.ran ? "true" : "false");
      if (!r.ran) {
        std::printf(",\"pass\":false,\"skip_reason\":");
        json_escape_print(r.error.empty() ? r.skip_reason : std::string("error"));
        if (!r.error.empty()) {
          std::printf(",\"error\":");
          json_escape_print(r.error);
        }
        std::printf("}");
        continue;
      }
      const double T = static_cast<double>(rc.tokens);
      const bool e = r.energy.available;
      std::printf(",\"pass\":%s,\"tok_per_s\":%.6f,\"ms_per_tok_p50\":%.6f,\"ms_per_tok_p99\":%.6f,"
                  "\"ms_per_tok_mean\":%.6f,",
                  r.pass ? "true" : "false", r.tok_per_s, percentile(r.ms_per_tok, 50.0),
                  percentile(r.ms_per_tok, 99.0), mean(r.ms_per_tok));
      std::printf("\"j_per_tok_gpu\":");
      print_num_or_null(e && r.energy.gpu_rails > 0, r.energy.gpu_j / T);
      std::printf(",\"j_per_tok_tpu\":");
      print_num_or_null(e && r.energy.tpu_rails > 0, r.energy.tpu_j / T);
      std::printf(",\"j_per_tok_vsys\":");
      print_num_or_null(e, r.energy.total_j / T);
      std::printf(",\"odpm_rails\":%d,", r.energy.rails);
      std::printf("\"cpu_ctx_switches_per_tok\":%.4f,\"voluntary_ctxt_switches_per_tok\":%.4f,"
                  "\"nonvoluntary_ctxt_switches_per_tok\":%.4f,\"ctx_switches_all_threads_per_tok\":%.4f,"
                  "\"ctx_source\":\"%s\",",
                  r.ctx_vol_per_tok + r.ctx_nonvol_per_tok, r.ctx_vol_per_tok, r.ctx_nonvol_per_tok,
                  r.ctx_all_threads_per_tok, r.ctx_from_proc ? "proc_self_status" : "getrusage");
      std::printf("\"hot_loop_map_count\":%llu,\"hot_loop_unmap_count\":%llu,",
                  static_cast<unsigned long long>(r.hot.maps), static_cast<unsigned long long>(r.hot.unmaps));
      std::printf("\"cos\":%.9f,\"cos_min_tok\":%.9f,\"max_abs_err\":%.6g,",
                  r.cos, r.cos_min_tok, r.max_abs_err);
      std::printf("\"inter_ip_host_copies_per_tok\":%.3f,\"fence_handoffs_per_tok\":%.3f,"
                  "\"iif_fences_per_tok\":%.3f,\"sync_files_exported_per_tok\":%.3f,"
                  "\"sync_files_imported_per_tok\":%.3f,\"cpu_dma_syncs_per_tok\":%.3f,"
                  "\"sync_us_per_tok\":%.3f,\"tpu_hw_us_per_tok\":%.3f,\"expected_handoffs_per_tok\":%.0f}",
                  static_cast<double>(r.totals.inter_ip_host_copies) / T,
                  static_cast<double>(r.totals.fence_handoffs) / T, static_cast<double>(r.totals.iif_fences) / T,
                  static_cast<double>(r.totals.sync_files_exported) / T,
                  static_cast<double>(r.totals.sync_files_imported) / T,
                  static_cast<double>(r.totals.cpu_dma_syncs) / T, r.totals.sync_us / T, r.totals.tpu_hw_us / T, L2);
    }
    std::printf("],\"arms_max_abs_diff\":%.6g}\n", arms_max_abs_diff);
  } else {
    std::printf("[%s] volcanic_tpu_token_loop_bench (%s) L=%u T=%u d=%u gpu=%s iif=%s(%s)\n",
                pass ? "PASS" : "FAIL", live ? "live" : "mock", layers, rc.tokens, d, gpu_name,
                iif_backend_name(iif.kind()), probe.reason ? probe.reason : "");
    for (int k = 0; k < ARM_COUNT; ++k) {
      const ArmResult& r = results[k];
      if (!r.ran) {
        std::printf("  %-11s skipped: %s %s\n", kArmNames[k], r.skip_reason.c_str(), r.error.c_str());
        continue;
      }
      std::printf("  %-11s %s tok/s=%.2f p50=%.3fms p99=%.3fms ctxsw/tok=%.2f cos=%.8f maps=%llu\n", kArmNames[k],
                  r.pass ? "ok " : "BAD", r.tok_per_s, percentile(r.ms_per_tok, 50.0),
                  percentile(r.ms_per_tok, 99.0), r.ctx_vol_per_tok + r.ctx_nonvol_per_tok, r.cos,
                  static_cast<unsigned long long>(r.hot.maps));
    }
  }

  delete ex;
  pools_destroy(&pools);
  fs_context_destroy(fctx);
  return pass ? 0 : 1;
}
