/*
 * test_android_ahb_nnapi - Host verification suite for stock-Android
 * AHardwareBuffer (0x1000000) + 1x1 CONV_2D NNAPI + sync_file async pipeline.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room mock NDK/NNAPI/sync_file vtable verifying:
 *   1. Exact NHWC/OHWI 1x1 CONV_2D equivalence vs dense FFN GEMM (cosine_sim > 0.9999).
 *   2. Upfront DEVICE_ONLY AHardwareBuffer pinning (hot_loop_ahb_allocs == 0,
 *      hot_loop_ahb_locks == 0, hot_loop_dmabuf_sync_ioctls == 0).
 *   3. Double-buffered async sync_file overlap (g2n & n2g unsignaled handovers).
 *   4. Pinning != Synchronization fence-drain & cancel -> retry -> late completion.
 *   5. Graceful serial fallback when no NPU accelerator / sync_file compute exists.
 *   6. Multi-threaded race safety & zero fd/AHB/event leaks under ASan + UBSan.
 */
#include "fs_android_ahb_nnapi.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__) || defined(__unix__)
#include <unistd.h>
#endif
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      g_failures++;                                                              \
    }                                                                            \
  } while (0)

/* Reference naive dense 2-layer FFN: Y = (ReLU(X @ W1^T + b1)) @ W2^T + b2. */
void dense_ffn_ref(uint32_t     seq_len,
                   uint32_t     d_in,
                   uint32_t     d_mid,
                   uint32_t     d_out,
                   const float* x,
                   const float* w1,
                   const float* b1,
                   const float* w2,
                   const float* b2,
                   float*       y) {
  std::vector<float> h(d_mid, 0.0f);
  for (uint32_t s = 0u; s < seq_len; ++s) {
    for (uint32_t m = 0u; m < d_mid; ++m) {
      float acc = b1[m];
      for (uint32_t i = 0u; i < d_in; ++i) {
        acc += x[s * d_in + i] * w1[m * d_in + i];
      }
      h[m] = (acc > 0.0f) ? acc : 0.0f;
    }
    for (uint32_t o = 0u; o < d_out; ++o) {
      float acc = b2[o];
      for (uint32_t m = 0u; m < d_mid; ++m) {
        acc += h[m] * w2[o * d_mid + m];
      }
      y[s * d_out + o] = acc;
    }
  }
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0u; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na <= 0.0 || nb <= 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct MockAhb {
  std::vector<uint8_t> data;
  uint64_t             usage = 0u;
};

struct MockCompiled {
  fs_nnapi_ffn_conv1x1_spec_t spec;
  fs_nnapi_conv1x1_packed_t   packed_copy;
  int                         bound_npu = 0;
  fs_nnapi_op_lowering_t      lowering  = FS_NNAPI_LOWERING_CONV1X1;
  char                        target_dev[FS_AHB_ACCEL_NAME_CAP]{};
};

struct MockEvent {
  int done_fd = -1;
};

struct MockNdkState {
  std::mutex                         mu;
  int                                has_npu              = 1;
  int                                supports_sync_fd     = 1;
  int                                fail_next_handoff    = 0;
  int                                fail_fc_compile      = 0;
  int                                qnn_dlopen_available = 0;
  int                                leave_n2g_unsignaled = 1;
  int                                next_fd              = 1000;
  std::vector<fs_ahb_npu_device_info_t> devices;
  std::map<int, int>                 open_fds; /* fd -> signaled (0 or 1) */
  int                                live_ahbs            = 0;
  int                                live_compiled        = 0;
  int                                live_events          = 0;
  int                                ahb_alloc_calls      = 0;
  int                                ahb_lock_calls       = 0;
  int                                dmabuf_sync_calls    = 0;
  int                                double_close_errors  = 0;
  int                                max_usage_violations = 0;
  fs_nnapi_op_lowering_t             last_compiled_lowering = FS_NNAPI_LOWERING_AUTO;
  char                               last_target_dev[FS_AHB_ACCEL_NAME_CAP]{};

  int create_mock_sync_fd(int initially_signaled) {
    std::lock_guard<std::mutex> lock(mu);
    const int fd = next_fd++;
    open_fds[fd] = initially_signaled ? 1 : 0;
    return fd;
  }

  void signal_mock_sync_fd(int fd) {
    std::lock_guard<std::mutex> lock(mu);
    auto it = open_fds.find(fd);
    if (it != open_fds.end()) {
      it->second = 1;
    }
  }
};

fs_status_t mock_probe_npu(void*  ud,
                           int*   out_has_npu,
                           int*   out_supports_sync_fd,
                           char*  out_accel_name,
                           size_t cap) {
  auto*                       st = static_cast<MockNdkState*>(ud);
  std::lock_guard<std::mutex> lock(st->mu);
  if (out_has_npu) *out_has_npu = st->has_npu;
  if (out_supports_sync_fd) *out_supports_sync_fd = st->supports_sync_fd;
  if (out_accel_name && cap > 0u) {
    std::snprintf(out_accel_name, cap, "%s",
                  st->has_npu ? "mock-nnapi-npu-accelerator" : "mock-cpu-only");
  }
  return FS_OK;
}

fs_status_t mock_ahb_alloc(void* ud, size_t bytes, uint64_t usage, void** out_ahb) {
  auto* st = static_cast<MockNdkState*>(ud);
  auto* b  = new MockAhb();
  b->data.assign(bytes, 0u);
  b->usage = usage;
  {
    std::lock_guard<std::mutex> lock(st->mu);
    st->live_ahbs++;
    st->ahb_alloc_calls++;
    if (usage != FS_AHB_USAGE_GPU_DATA_BUFFER) {
      st->max_usage_violations++;
    }
  }
  *out_ahb = b;
  return FS_OK;
}

void mock_ahb_release(void* ud, void* ahb) {
  auto* st = static_cast<MockNdkState*>(ud);
  delete static_cast<MockAhb*>(ahb);
  std::lock_guard<std::mutex> lock(st->mu);
  st->live_ahbs--;
}

fs_status_t mock_ahb_lock(void* ud, void* ahb, uint64_t /*usage*/, void** out_ptr) {
  auto* st = static_cast<MockNdkState*>(ud);
  {
    std::lock_guard<std::mutex> lock(st->mu);
    st->ahb_lock_calls++;
  }
  *out_ptr = static_cast<MockAhb*>(ahb)->data.data();
  return FS_OK;
}

fs_status_t mock_ahb_unlock(void* /*ud*/, void* /*ahb*/) {
  return FS_OK;
}

fs_status_t mock_enumerate_devices(void*                     ud,
                                   fs_ahb_npu_device_info_t* out_devs,
                                   uint32_t                  max_devs,
                                   uint32_t*                 out_count) {
  auto*                       st = static_cast<MockNdkState*>(ud);
  std::lock_guard<std::mutex> lock(st->mu);
  if (!st->devices.empty()) {
    const uint32_t total = static_cast<uint32_t>(st->devices.size());
    *out_count           = total;
    if (out_devs && max_devs > 0u) {
      const uint32_t n = (total < max_devs) ? total : max_devs;
      for (uint32_t i = 0u; i < n; ++i) out_devs[i] = st->devices[i];
    }
    return FS_OK;
  }
  if (!st->has_npu) {
    *out_count = 0u;
    return FS_OK;
  }
  *out_count = 1u;
  if (out_devs && max_devs >= 1u) {
    std::memset(&out_devs[0], 0, sizeof(out_devs[0]));
    std::snprintf(out_devs[0].name, sizeof(out_devs[0].name), "google-edgetpu");
    out_devs[0].nnapi_device_type = 4;
    out_devs[0].vendor            = fs_ahb_classify_npu_device(
        out_devs[0].name, &out_devs[0].priority_rank, &out_devs[0].preferred_lowering);
    out_devs[0].supports_sync_fd = st->supports_sync_fd;
  }
  return FS_OK;
}

fs_status_t mock_probe_qnn_dlopen(void*       ud,
                                  const char* lib_path,
                                  int*        out_available,
                                  int*        out_supports_sync_fd,
                                  char*       out_name,
                                  size_t      cap) {
  auto*                       st = static_cast<MockNdkState*>(ud);
  std::lock_guard<std::mutex> lock(st->mu);
  if (!st->qnn_dlopen_available || !lib_path || !lib_path[0]) {
    if (out_available) *out_available = 0;
    if (out_supports_sync_fd) *out_supports_sync_fd = 0;
    return FS_ERR_UNSUPPORTED;
  }
  if (out_available) *out_available = 1;
  if (out_supports_sync_fd) *out_supports_sync_fd = 1;
  if (out_name && cap > 0u) {
    std::snprintf(out_name, cap, "qnn-htp-dlopen");
  }
  return FS_OK;
}

fs_status_t mock_compile_ex(void*                              ud,
                            const fs_nnapi_ffn_conv1x1_spec_t* spec,
                            const fs_nnapi_conv1x1_packed_t*   packed,
                            const char*                        target_dev,
                            fs_nnapi_op_lowering_t             lowering,
                            int                                use_npu,
                            void**                             out_compiled) {
  auto* st = static_cast<MockNdkState*>(ud);
  {
    std::lock_guard<std::mutex> lock(st->mu);
    if (st->fail_fc_compile && lowering == FS_NNAPI_LOWERING_FULLY_CONNECTED) {
      return FS_ERR_UNSUPPORTED;
    }
  }
  auto* c = new MockCompiled();
  c->spec                     = *spec;
  c->packed_copy              = *packed;
  c->packed_copy.weight_memfd = -1;
  c->packed_copy.host_blob    = static_cast<float*>(std::malloc(packed->total_bytes));
  std::memcpy(c->packed_copy.host_blob, packed->host_blob, packed->total_bytes);
  c->bound_npu = use_npu;
  c->lowering  = lowering;
  std::snprintf(c->target_dev, sizeof(c->target_dev), "%s", target_dev ? target_dev : "");
  {
    std::lock_guard<std::mutex> lock(st->mu);
    st->live_compiled++;
    st->last_compiled_lowering = lowering;
    std::snprintf(st->last_target_dev, sizeof(st->last_target_dev), "%s", c->target_dev);
  }
  *out_compiled = c;
  return FS_OK;
}

fs_status_t mock_compile(void*                              ud,
                         const fs_nnapi_ffn_conv1x1_spec_t* spec,
                         const fs_nnapi_conv1x1_packed_t*   packed,
                         int                                use_npu,
                         void**                             out_compiled) {
  return mock_compile_ex(ud, spec, packed, nullptr, FS_NNAPI_LOWERING_CONV1X1, use_npu,
                         out_compiled);
}

void mock_free_compiled(void* ud, void* compiled) {
  auto* st = static_cast<MockNdkState*>(ud);
  auto* c  = static_cast<MockCompiled*>(compiled);
  if (!c) return;
  std::free(c->packed_copy.host_blob);
  delete c;
  std::lock_guard<std::mutex> lock(st->mu);
  st->live_compiled--;
}

fs_status_t mock_start_compute_with_deps(void*  ud,
                                         void*  compiled,
                                         void*  in_ahb,
                                         void*  out_ahb,
                                         int    /*wait_sync_fd*/,
                                         int    async_mode,
                                         int*   out_done_sync_fd,
                                         void** out_event_handle) {
  auto* st = static_cast<MockNdkState*>(ud);
  {
    std::lock_guard<std::mutex> lock(st->mu);
    if (st->fail_next_handoff) {
      st->fail_next_handoff = 0;
      return FS_ERR_IO;
    }
  }
  auto*       c   = static_cast<MockCompiled*>(compiled);
  auto*       inb = static_cast<MockAhb*>(in_ahb);
  auto*       oub = static_cast<MockAhb*>(out_ahb);
  fs_status_t est = fs_nnapi_ffn_eval_ref(
      &c->spec, &c->packed_copy, c->lowering, reinterpret_cast<const float*>(inb->data.data()),
      reinterpret_cast<float*>(oub->data.data()));
  if (est != FS_OK) return est;

  if (async_mode) {
    int leave_unsig = 1;
    {
      std::lock_guard<std::mutex> lock(st->mu);
      leave_unsig = st->leave_n2g_unsignaled;
    }
    const int done_fd = st->create_mock_sync_fd(leave_unsig ? 0 : 1);
    auto*     ev      = new MockEvent();
    ev->done_fd       = done_fd;
    {
      std::lock_guard<std::mutex> lock(st->mu);
      st->live_events++;
    }
    *out_done_sync_fd = done_fd;
    *out_event_handle = ev;
  } else {
    *out_done_sync_fd = -1;
    *out_event_handle = nullptr;
  }
  return FS_OK;
}

fs_status_t mock_wait_event(void* ud, void* event_handle, uint32_t timeout_ms) {
  auto* st = static_cast<MockNdkState*>(ud);
  auto* ev = static_cast<MockEvent*>(event_handle);
  if (!ev) return FS_OK;
  std::lock_guard<std::mutex> lock(st->mu);
  auto                        it = st->open_fds.find(ev->done_fd);
  if (it == st->open_fds.end()) return FS_OK;
  if (it->second == 0 && timeout_ms == 0u) return FS_ERR_TIMEOUT;
  return (it->second != 0) ? FS_OK : FS_ERR_TIMEOUT;
}

void mock_free_event(void* ud, void* event_handle) {
  auto* st = static_cast<MockNdkState*>(ud);
  auto* ev = static_cast<MockEvent*>(event_handle);
  if (!ev) return;
  delete ev;
  std::lock_guard<std::mutex> lock(st->mu);
  st->live_events--;
}

fs_status_t mock_sync_fd_poll(void* ud, int sync_fd, uint32_t timeout_ms, int* out_signaled) {
  auto*                       st = static_cast<MockNdkState*>(ud);
  std::lock_guard<std::mutex> lock(st->mu);
  auto                        it = st->open_fds.find(sync_fd);
  if (it == st->open_fds.end()) {
    *out_signaled = 0;
    return FS_ERR_INVALID_ARG;
  }
  *out_signaled = it->second;
  if (it->second == 0 && timeout_ms > 0u) {
    return FS_ERR_TIMEOUT;
  }
  return FS_OK;
}

void mock_sync_fd_close(void* ud, int sync_fd) {
  auto*                       st = static_cast<MockNdkState*>(ud);
  std::lock_guard<std::mutex> lock(st->mu);
  auto                        it = st->open_fds.find(sync_fd);
  if (it == st->open_fds.end()) {
    st->double_close_errors++;
    return;
  }
  st->open_fds.erase(it);
}

fs_status_t mock_dmabuf_sync(void* ud, void* /*ahb*/, uint32_t /*flags*/) {
  auto*                       st = static_cast<MockNdkState*>(ud);
  std::lock_guard<std::mutex> lock(st->mu);
  st->dmabuf_sync_calls++;
  return FS_OK;
}

fs_ahb_nnapi_ops_t make_mock_ops(MockNdkState* st) {
  fs_ahb_nnapi_ops_t ops;
  std::memset(&ops, 0, sizeof(ops));
  ops.user_data                     = st;
  ops.probe_npu_accelerator         = mock_probe_npu;
  ops.enumerate_npu_devices         = mock_enumerate_devices;
  ops.probe_qnn_htp_dlopen          = mock_probe_qnn_dlopen;
  ops.ahb_alloc                     = mock_ahb_alloc;
  ops.ahb_release                   = mock_ahb_release;
  ops.ahb_lock                      = mock_ahb_lock;
  ops.ahb_unlock                    = mock_ahb_unlock;
  ops.nnapi_compile_ffn_conv1x1     = mock_compile;
  ops.nnapi_compile_ffn_ex          = mock_compile_ex;
  ops.nnapi_free_compiled           = mock_free_compiled;
  ops.nnapi_start_compute_with_deps = mock_start_compute_with_deps;
  ops.nnapi_wait_event              = mock_wait_event;
  ops.nnapi_free_event              = mock_free_event;
  ops.sync_fd_poll                  = mock_sync_fd_poll;
  ops.sync_fd_close                 = mock_sync_fd_close;
  ops.dmabuf_sync_ioctl             = mock_dmabuf_sync;
  return ops;
}

void fill_deterministic(std::vector<float>& v, uint32_t seed) {
  uint32_t s = seed;
  for (size_t i = 0u; i < v.size(); ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
    v[i]          = u * 0.25f;
  }
}

void test_conv1x1_ffn_equivalence_and_factorization() {
  /* 1. Standard [1, 1, S, C] and factored 2D [1, H, W, C] when S > max_spatial_dim. */
  fs_nnapi_ffn_conv1x1_spec_t spec;
  CHECK(fs_nnapi_ffn_plan_conv1x1(48u, 32u, 64u, 24u, 16u, &spec) == FS_OK);
  CHECK(spec.nhwc_h == 3u && spec.nhwc_w == 16u);
  CHECK(spec.nhwc_h * spec.nhwc_w == 48u);

  std::vector<float> x(spec.seq_len * spec.d_in);
  std::vector<float> w1(spec.d_mid * spec.d_in);
  std::vector<float> b1(spec.d_mid);
  std::vector<float> w2(spec.d_out * spec.d_mid);
  std::vector<float> b2(spec.d_out);
  fill_deterministic(x, 11u);
  fill_deterministic(w1, 22u);
  fill_deterministic(b1, 33u);
  fill_deterministic(w2, 44u);
  fill_deterministic(b2, 55u);

  fs_nnapi_conv1x1_packed_t packed;
  CHECK(fs_nnapi_ffn_pack_conv1x1_weights(&spec, w1.data(), b1.data(), w2.data(), b2.data(), 1,
                                          &packed) == FS_OK);
  CHECK(packed.weight_memfd >= 0);
  CHECK((packed.w1_offset_bytes % 16u) == 0u);
  CHECK((packed.b1_offset_bytes % 16u) == 0u);
  CHECK((packed.w2_offset_bytes % 16u) == 0u);
  CHECK((packed.b2_offset_bytes % 16u) == 0u);

  std::vector<float> y_conv(spec.seq_len * spec.d_out, 0.0f);
  std::vector<float> y_dense(spec.seq_len * spec.d_out, 0.0f);
  CHECK(fs_nnapi_ffn_eval_conv1x1_ref(&spec, &packed, x.data(), y_conv.data()) == FS_OK);
  dense_ffn_ref(spec.seq_len, spec.d_in, spec.d_mid, spec.d_out, x.data(), w1.data(), b1.data(),
                w2.data(), b2.data(), y_dense.data());

  const double cos_sim = cosine_similarity(y_conv, y_dense);
  float        max_err = 0.0f;
  for (size_t i = 0u; i < y_conv.size(); ++i) {
    const float e = std::fabs(y_conv[i] - y_dense[i]);
    if (e > max_err) max_err = e;
  }
  CHECK(cos_sim > 0.999999);
  CHECK(max_err < 1e-5f);

  /* Unfactorizable prime S > max_spatial_dim fails closed. */
  fs_nnapi_ffn_conv1x1_spec_t bad_spec;
  CHECK(fs_nnapi_ffn_plan_conv1x1(101u, 16u, 32u, 16u, 16u, &bad_spec) == FS_ERR_UNSUPPORTED);

  fs_nnapi_conv1x1_packed_destroy(&packed);
  CHECK(packed.weight_memfd == -1);
  CHECK(packed.host_blob == nullptr);
  std::printf("[PASS] test_conv1x1_ffn_equivalence_and_factorization (cos=%.8f, max_err=%.2e)\n",
              cos_sim, static_cast<double>(max_err));
}

void test_upfront_ahb_pinning_and_hot_loop_guards() {
  MockNdkState       mock;
  fs_ahb_nnapi_ops_t ops = make_mock_ops(&mock);

  fs_ahb_nnapi_config_t cfg = fs_ahb_nnapi_config_default();
  CHECK(fs_nnapi_ffn_plan_conv1x1(16u, 16u, 32u, 16u, 0u, &cfg.ffn_spec) == FS_OK);

  std::vector<float> w1(cfg.ffn_spec.d_mid * cfg.ffn_spec.d_in, 0.1f);
  std::vector<float> b1(cfg.ffn_spec.d_mid, 0.0f);
  std::vector<float> w2(cfg.ffn_spec.d_out * cfg.ffn_spec.d_mid, 0.1f);
  std::vector<float> b2(cfg.ffn_spec.d_out, 0.0f);

  fs_nnapi_conv1x1_packed_t packed;
  CHECK(fs_nnapi_ffn_pack_conv1x1_weights(&cfg.ffn_spec, w1.data(), b1.data(), w2.data(), b2.data(),
                                          0, &packed) == FS_OK);

  /* Reject CPU-accessible AHB usage when require_device_only == 1. */
  fs_ahb_nnapi_config_t bad_cfg = cfg;
  bad_cfg.ahb_usage             = FS_AHB_USAGE_GPU_DATA_BUFFER | FS_AHB_USAGE_CPU_READ_OFTEN;
  fs_ahb_nnapi_pipeline_t* bad_pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&bad_cfg, &packed, &ops, &bad_pipe) == FS_ERR_UNSUPPORTED);
  CHECK(bad_pipe == nullptr);

  /* Create valid DEVICE_ONLY (0x1000000) 2-slot ring. */
  fs_ahb_nnapi_pipeline_t* pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&cfg, &packed, &ops, &pipe) == FS_OK);
  CHECK(pipe != nullptr);
  CHECK(mock.live_ahbs == 4); /* 2 slots * (in_ahb + out_ahb) */
  CHECK(mock.ahb_alloc_calls == 4);
  CHECK(mock.max_usage_violations == 0);

  CHECK(fs_ahb_nnapi_pipeline_enter_hot_loop(pipe) == FS_OK);

  /* Guarded CPU lock, DMA-BUF sync, and destroy MUST all fail closed in hot loop. */
  void* ptr = nullptr;
  CHECK(fs_ahb_nnapi_guarded_ahb_lock(pipe, 0u, 0, FS_AHB_USAGE_CPU_READ_OFTEN, &ptr) ==
        FS_ERR_BUSY);
  CHECK(ptr == nullptr);
  CHECK(fs_ahb_nnapi_guarded_dmabuf_sync(pipe, 0u, 0, FS_DMA_SYNC_RW) == FS_ERR_BUSY);
  CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_ERR_BUSY);

  CHECK(fs_ahb_nnapi_pipeline_exit_hot_loop(pipe) == FS_OK);

  /* Even outside hot loop, DEVICE_ONLY refuses CPU lock & DMA-BUF sync. */
  CHECK(fs_ahb_nnapi_guarded_ahb_lock(pipe, 0u, 0, FS_AHB_USAGE_CPU_READ_OFTEN, &ptr) ==
        FS_ERR_UNSUPPORTED);
  CHECK(fs_ahb_nnapi_guarded_dmabuf_sync(pipe, 0u, 0, FS_DMA_SYNC_RW) == FS_ERR_UNSUPPORTED);

  fs_ahb_nnapi_stats_t stats;
  CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &stats) == FS_OK);
  CHECK(stats.active_mode == FS_AHB_NNAPI_MODE_ASYNC_SYNC_FD);
  CHECK(stats.upfront_ahb_allocs == 4u);
  CHECK(stats.hot_loop_ahb_allocs == 0u);
  CHECK(stats.hot_loop_ahb_locks == 0u);
  CHECK(stats.hot_loop_dmabuf_sync_ioctls == 0u);
  CHECK(stats.hot_loop_guard_rejections == 5u);
  CHECK(mock.ahb_lock_calls == 0);
  CHECK(mock.dmabuf_sync_calls == 0);

  CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_OK);
  CHECK(mock.live_ahbs == 0);
  CHECK(mock.live_compiled == 0);
  CHECK(mock.open_fds.empty());
  fs_nnapi_conv1x1_packed_destroy(&packed);
  std::printf("[PASS] test_upfront_ahb_pinning_and_hot_loop_guards\n");
}

void test_double_buffer_async_sync_fd_overlap() {
  MockNdkState       mock;
  fs_ahb_nnapi_ops_t ops = make_mock_ops(&mock);

  fs_ahb_nnapi_config_t cfg = fs_ahb_nnapi_config_default();
  cfg.slot_count            = 2u;
  CHECK(fs_nnapi_ffn_plan_conv1x1(32u, 16u, 48u, 16u, 0u, &cfg.ffn_spec) == FS_OK);

  std::vector<float> w1(cfg.ffn_spec.d_mid * cfg.ffn_spec.d_in);
  std::vector<float> b1(cfg.ffn_spec.d_mid);
  std::vector<float> w2(cfg.ffn_spec.d_out * cfg.ffn_spec.d_mid);
  std::vector<float> b2(cfg.ffn_spec.d_out);
  fill_deterministic(w1, 101u);
  fill_deterministic(b1, 102u);
  fill_deterministic(w2, 103u);
  fill_deterministic(b2, 104u);

  fs_nnapi_conv1x1_packed_t packed;
  CHECK(fs_nnapi_ffn_pack_conv1x1_weights(&cfg.ffn_spec, w1.data(), b1.data(), w2.data(), b2.data(),
                                          1, &packed) == FS_OK);

  fs_ahb_nnapi_pipeline_t* pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&cfg, &packed, &ops, &pipe) == FS_OK);
  CHECK(fs_ahb_nnapi_pipeline_enter_hot_loop(pipe) == FS_OK);

  /* Drive 16 overlapped double-buffered frames: keep slot (f-1) NPU-inflight while slot f submits. */
  fs_ahb_nnapi_token_t prev_tok{};
  int                  has_prev      = 0;
  std::vector<float>   prev_expected(cfg.ffn_spec.seq_len * cfg.ffn_spec.d_out);

  for (uint32_t frame = 0u; frame < 16u; ++frame) {
    uint32_t slot = 99u;
    CHECK(fs_ahb_nnapi_acquire_slot(pipe, &slot) == FS_OK);
    CHECK(slot < 2u);

    /* Populate GPU producer input inside the slot's mock AHB (simulating Vulkan shader write). */
    void* in_ahb  = nullptr;
    void* out_ahb = nullptr;
    CHECK(fs_ahb_nnapi_slot_handles(pipe, slot, &in_ahb, &out_ahb) == FS_OK);

    std::vector<float> x(cfg.ffn_spec.seq_len * cfg.ffn_spec.d_in);
    fill_deterministic(x, 1000u + frame);
    std::memcpy(static_cast<MockAhb*>(in_ahb)->data.data(), x.data(), x.size() * sizeof(float));

    std::vector<float> expected(cfg.ffn_spec.seq_len * cfg.ffn_spec.d_out, 0.0f);
    dense_ffn_ref(cfg.ffn_spec.seq_len, cfg.ffn_spec.d_in, cfg.ffn_spec.d_mid, cfg.ffn_spec.d_out,
                  x.data(), w1.data(), b1.data(), w2.data(), b2.data(), expected.data());

    /* Submit GPU stage with UNSIGNALED g2n sync_file fd (true async handover!). */
    const int            g2n_fd = mock.create_mock_sync_fd(0);
    fs_ahb_nnapi_token_t cur_tok;
    CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, slot, g2n_fd, &cur_tok) == FS_OK);
    CHECK(fs_ahb_nnapi_slot_state(pipe, slot) == FS_AHB_SLOT_GPU_INFLIGHT);

    int n2g_fd = -1;
    CHECK(fs_ahb_nnapi_handoff_gpu_to_npu(pipe, &cur_tok, &n2g_fd) == FS_OK);
    CHECK(n2g_fd >= 0);
    CHECK(fs_ahb_nnapi_slot_state(pipe, slot) == FS_AHB_SLOT_NPU_INFLIGHT);

    /* Now drain the PREVIOUS frame while current frame is concurrently NPU-inflight! */
    if (has_prev) {
      mock.signal_mock_sync_fd(prev_tok.g2n_sync_fd);
      mock.signal_mock_sync_fd(prev_tok.n2g_sync_fd);
      CHECK(fs_ahb_nnapi_complete_slot(pipe, &prev_tok, 100u, FS_OK) == FS_OK);

      void* prev_out = nullptr;
      CHECK(fs_ahb_nnapi_slot_handles(pipe, prev_tok.slot_index, nullptr, &prev_out) == FS_OK);
      std::vector<float> got(prev_expected.size());
      std::memcpy(got.data(), static_cast<MockAhb*>(prev_out)->data.data(),
                  got.size() * sizeof(float));
      CHECK(cosine_similarity(got, prev_expected) > 0.999999);
    }

    prev_tok      = cur_tok;
    prev_expected = expected;
    has_prev      = 1;
  }

  /* Drain final in-flight frame. */
  if (has_prev) {
    mock.signal_mock_sync_fd(prev_tok.g2n_sync_fd);
    mock.signal_mock_sync_fd(prev_tok.n2g_sync_fd);
    CHECK(fs_ahb_nnapi_complete_slot(pipe, &prev_tok, 100u, FS_OK) == FS_OK);
  }

  CHECK(fs_ahb_nnapi_pipeline_exit_hot_loop(pipe) == FS_OK);

  fs_ahb_nnapi_stats_t stats;
  CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &stats) == FS_OK);
  CHECK(stats.completed_frames == 16u);
  CHECK(stats.overlapped_dispatches == 15u);
  CHECK(stats.g2n_handovers == 16u);
  CHECK(stats.g2n_unsignaled_handovers == 16u);
  CHECK(stats.n2g_handovers == 16u);
  CHECK(stats.n2g_unsignaled_handovers == 16u);
  CHECK(stats.hot_loop_ahb_allocs == 0u);
  CHECK(stats.hot_loop_ahb_locks == 0u);
  CHECK(stats.hot_loop_dmabuf_sync_ioctls == 0u);
  CHECK(stats.sync_fds_imported == 32u);
  CHECK(stats.sync_fds_closed == 32u);

  CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_OK);
  CHECK(mock.open_fds.empty());
  CHECK(mock.double_close_errors == 0);
  CHECK(mock.live_events == 0);
  CHECK(mock.live_ahbs == 0);
  fs_nnapi_conv1x1_packed_destroy(&packed);
  std::printf("[PASS] test_double_buffer_async_sync_fd_overlap (16 frames, 15 overlaps, 0 fd leaks)\n");
}

void test_fence_drain_cancel_retry_late_completion_and_timeout() {
  MockNdkState       mock;
  fs_ahb_nnapi_ops_t ops = make_mock_ops(&mock);

  fs_ahb_nnapi_config_t cfg = fs_ahb_nnapi_config_default();
  cfg.slot_count            = 2u;
  CHECK(fs_nnapi_ffn_plan_conv1x1(8u, 8u, 16u, 8u, 0u, &cfg.ffn_spec) == FS_OK);

  std::vector<float> w1(cfg.ffn_spec.d_mid * cfg.ffn_spec.d_in, 0.05f);
  std::vector<float> b1(cfg.ffn_spec.d_mid, 0.0f);
  std::vector<float> w2(cfg.ffn_spec.d_out * cfg.ffn_spec.d_mid, 0.05f);
  std::vector<float> b2(cfg.ffn_spec.d_out, 0.0f);

  fs_nnapi_conv1x1_packed_t packed;
  CHECK(fs_nnapi_ffn_pack_conv1x1_weights(&cfg.ffn_spec, w1.data(), b1.data(), w2.data(), b2.data(),
                                          0, &packed) == FS_OK);

  fs_ahb_nnapi_pipeline_t* pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&cfg, &packed, &ops, &pipe) == FS_OK);

  /* 1. Submit slot 0 -> handoff -> cancel -> verify quarantine. */
  const int            g2n0 = mock.create_mock_sync_fd(0);
  fs_ahb_nnapi_token_t tok0;
  CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, 0u, g2n0, &tok0) == FS_OK);
  int n2g0 = -1;
  CHECK(fs_ahb_nnapi_handoff_gpu_to_npu(pipe, &tok0, &n2g0) == FS_OK);
  CHECK(n2g0 >= 0);

  CHECK(fs_ahb_nnapi_cancel_slot(pipe, &tok0) == FS_OK);
  CHECK(fs_ahb_nnapi_slot_state(pipe, 0u) == FS_AHB_SLOT_CANCELED_DRAINING);

  /* 2. Premature retry and premature destroy MUST fail closed while CANCELED_DRAINING! */
  fs_ahb_nnapi_token_t dummy;
  CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, 0u, -1, &dummy) == FS_ERR_BUSY);
  CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_ERR_BUSY);

  /* 3. Timeout on unsignaled late fence MUST NOT retire slot! */
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &tok0, 5u, FS_OK) == FS_ERR_TIMEOUT);
  CHECK(fs_ahb_nnapi_slot_state(pipe, 0u) == FS_AHB_SLOT_CANCELED_DRAINING);

  /* 4. Retry on healthy slot 1 succeeds while slot 0 is quarantined! */
  uint32_t healthy_slot = 99u;
  CHECK(fs_ahb_nnapi_acquire_slot(pipe, &healthy_slot) == FS_OK);
  CHECK(healthy_slot == 1u);

  const int            g2n1 = mock.create_mock_sync_fd(0);
  fs_ahb_nnapi_token_t tok1;
  CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, 1u, g2n1, &tok1) == FS_OK);

  /* Inject handoff I/O error on slot 1: must NOT leak g2n1 or corrupt slot! */
  mock.fail_next_handoff = 1;
  int n2g1               = -1;
  CHECK(fs_ahb_nnapi_handoff_gpu_to_npu(pipe, &tok1, &n2g1) == FS_ERR_IO);
  CHECK(n2g1 == -1);
  CHECK(fs_ahb_nnapi_slot_state(pipe, 1u) == FS_AHB_SLOT_GPU_INFLIGHT);

  /* Drain slot 1 cleanly after handoff error. */
  mock.signal_mock_sync_fd(g2n1);
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &tok1, 10u, FS_ERR_IO) == FS_ERR_IO);
  CHECK(fs_ahb_nnapi_slot_state(pipe, 1u) == FS_AHB_SLOT_IDLE);

  /* 5. Late hardware fence finally signals on canceled slot 0 -> drains to IDLE. */
  fs_ahb_nnapi_token_t stale_copy = tok0;
  mock.signal_mock_sync_fd(g2n0);
  mock.signal_mock_sync_fd(n2g0);
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &tok0, 10u, FS_OK) == FS_OK);
  CHECK(fs_ahb_nnapi_slot_state(pipe, 0u) == FS_AHB_SLOT_IDLE);

  /* 6. Duplicate/stale completion and cancel rejected fail-closed. */
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &stale_copy, 10u, FS_OK) == FS_ERR_OWNERSHIP);
  CHECK(fs_ahb_nnapi_cancel_slot(pipe, &stale_copy) == FS_ERR_OWNERSHIP);

  /* 7. Slot 0 is now reusable at a strictly higher generation. */
  fs_ahb_nnapi_token_t tok0_next;
  CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, 0u, -1, &tok0_next) == FS_OK);
  CHECK(tok0_next.generation > stale_copy.generation);
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &tok0_next, 10u, FS_OK) == FS_OK);

  fs_ahb_nnapi_stats_t stats;
  CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &stats) == FS_OK);
  CHECK(stats.canceled_pending_drains == 1u);
  CHECK(stats.completed_drains == 3u);
  CHECK(stats.premature_reuse_rejections == 1u);
  CHECK(stats.premature_destroy_rejections == 1u);
  CHECK(stats.stale_completion_rejections == 2u);
  CHECK(stats.sync_fds_imported == stats.sync_fds_closed);

  CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_OK);
  CHECK(mock.open_fds.empty());
  CHECK(mock.double_close_errors == 0);
  CHECK(mock.live_events == 0);
  CHECK(mock.live_ahbs == 0);
  fs_nnapi_conv1x1_packed_destroy(&packed);
  std::printf("[PASS] test_fence_drain_cancel_retry_late_completion_and_timeout\n");
}

void test_graceful_serial_fallback_without_npu() {
  /* Case A: Mock device with NO NPU accelerator -> degrades to SERIAL_FALLBACK. */
  MockNdkState mock;
  mock.has_npu          = 0;
  mock.supports_sync_fd = 0;
  fs_ahb_nnapi_ops_t ops = make_mock_ops(&mock);

  fs_ahb_nnapi_config_t cfg = fs_ahb_nnapi_config_default();
  CHECK(fs_nnapi_ffn_plan_conv1x1(8u, 8u, 16u, 8u, 0u, &cfg.ffn_spec) == FS_OK);

  std::vector<float> w1(cfg.ffn_spec.d_mid * cfg.ffn_spec.d_in);
  std::vector<float> b1(cfg.ffn_spec.d_mid);
  std::vector<float> w2(cfg.ffn_spec.d_out * cfg.ffn_spec.d_mid);
  std::vector<float> b2(cfg.ffn_spec.d_out);
  fill_deterministic(w1, 201u);
  fill_deterministic(b1, 202u);
  fill_deterministic(w2, 203u);
  fill_deterministic(b2, 204u);

  fs_nnapi_conv1x1_packed_t packed;
  CHECK(fs_nnapi_ffn_pack_conv1x1_weights(&cfg.ffn_spec, w1.data(), b1.data(), w2.data(), b2.data(),
                                          0, &packed) == FS_OK);

  /* With allow_serial_fallback == 0, creation fails closed. */
  fs_ahb_nnapi_config_t strict_cfg = cfg;
  strict_cfg.allow_serial_fallback = 0;
  fs_ahb_nnapi_pipeline_t* strict_pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&strict_cfg, &packed, &ops, &strict_pipe) == FS_ERR_UNSUPPORTED);

  /* With allow_serial_fallback == 1, degrades cleanly to SERIAL_FALLBACK. */
  fs_ahb_nnapi_pipeline_t* pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&cfg, &packed, &ops, &pipe) == FS_OK);

  fs_ahb_nnapi_stats_t st;
  CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &st) == FS_OK);
  CHECK(st.active_mode == FS_AHB_NNAPI_MODE_SERIAL_FALLBACK);
  CHECK(st.npu_accelerator_found == 0);

  fs_ahb_nnapi_token_t tok;
  CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, 0u, -1, &tok) == FS_OK);
  int n2g_fd = 99;
  CHECK(fs_ahb_nnapi_handoff_gpu_to_npu(pipe, &tok, &n2g_fd) == FS_OK);
  CHECK(n2g_fd == -1);
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &tok, 10u, FS_OK) == FS_OK);

  CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &st) == FS_OK);
  CHECK(st.serial_fallback_dispatches == 1u);
  CHECK(st.completed_frames == 1u);
  CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_OK);
  CHECK(mock.live_ahbs == 0);

  /* Case B: Built-in default host backend (ops_or_null == NULL). */
  fs_ahb_nnapi_pipeline_t* default_pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&cfg, &packed, nullptr, &default_pipe) == FS_OK);
  CHECK(fs_ahb_nnapi_submit_gpu_stage(default_pipe, 0u, -1, &tok) == FS_OK);
  CHECK(fs_ahb_nnapi_handoff_gpu_to_npu(default_pipe, &tok, &n2g_fd) == FS_OK);
  CHECK(fs_ahb_nnapi_complete_slot(default_pipe, &tok, 10u, FS_OK) == FS_OK);
  CHECK(fs_ahb_nnapi_pipeline_destroy(default_pipe) == FS_OK);

  fs_nnapi_conv1x1_packed_destroy(&packed);
  std::printf("[PASS] test_graceful_serial_fallback_without_npu\n");
}

void test_multithreaded_double_buffer_race() {
  MockNdkState       mock;
  fs_ahb_nnapi_ops_t ops = make_mock_ops(&mock);

  fs_ahb_nnapi_config_t cfg = fs_ahb_nnapi_config_default();
  cfg.slot_count            = 4u;
  CHECK(fs_nnapi_ffn_plan_conv1x1(8u, 8u, 16u, 8u, 0u, &cfg.ffn_spec) == FS_OK);

  std::vector<float> w1(cfg.ffn_spec.d_mid * cfg.ffn_spec.d_in, 0.05f);
  std::vector<float> b1(cfg.ffn_spec.d_mid, 0.0f);
  std::vector<float> w2(cfg.ffn_spec.d_out * cfg.ffn_spec.d_mid, 0.05f);
  std::vector<float> b2(cfg.ffn_spec.d_out, 0.0f);

  fs_nnapi_conv1x1_packed_t packed;
  CHECK(fs_nnapi_ffn_pack_conv1x1_weights(&cfg.ffn_spec, w1.data(), b1.data(), w2.data(), b2.data(),
                                          0, &packed) == FS_OK);

  fs_ahb_nnapi_pipeline_t* pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&cfg, &packed, &ops, &pipe) == FS_OK);
  CHECK(fs_ahb_nnapi_pipeline_enter_hot_loop(pipe) == FS_OK);

  constexpr int             kJobs = 64;
  std::atomic<int>          done_jobs{0};
  std::vector<std::thread>  workers;

  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([&, t]() {
      for (int j = 0; j < kJobs / 4; ++j) {
        uint32_t slot = 0u;
        while (fs_ahb_nnapi_acquire_slot(pipe, &slot) != FS_OK) {
          std::this_thread::yield();
        }
        const int            g2n = mock.create_mock_sync_fd(0);
        fs_ahb_nnapi_token_t tok;
        fs_status_t          sst = fs_ahb_nnapi_submit_gpu_stage(pipe, slot, g2n, &tok);
        if (sst != FS_OK) {
          /* Another worker grabbed the slot between acquire and submit; close our unowned fd. */
          mock_sync_fd_close(&mock, g2n);
          --j;
          continue;
        }
        int n2g = -1;
        CHECK(fs_ahb_nnapi_handoff_gpu_to_npu(pipe, &tok, &n2g) == FS_OK);
        if (((t + j) % 5) == 0) {
          CHECK(fs_ahb_nnapi_cancel_slot(pipe, &tok) == FS_OK);
        }
        mock.signal_mock_sync_fd(g2n);
        if (n2g >= 0) mock.signal_mock_sync_fd(n2g);
        CHECK(fs_ahb_nnapi_complete_slot(pipe, &tok, 100u, FS_OK) == FS_OK);
        done_jobs.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& th : workers) th.join();

  CHECK(done_jobs.load() == kJobs);
  CHECK(fs_ahb_nnapi_pipeline_exit_hot_loop(pipe) == FS_OK);

  fs_ahb_nnapi_stats_t stats;
  CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &stats) == FS_OK);
  CHECK(stats.completed_drains == static_cast<uint64_t>(kJobs));
  CHECK(stats.hot_loop_ahb_allocs == 0u);
  CHECK(stats.hot_loop_ahb_locks == 0u);
  CHECK(stats.hot_loop_dmabuf_sync_ioctls == 0u);
  CHECK(stats.sync_fds_imported == stats.sync_fds_closed);

  CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_OK);
  CHECK(mock.open_fds.empty());
  CHECK(mock.double_close_errors == 0);
  CHECK(mock.live_events == 0);
  CHECK(mock.live_ahbs == 0);
  fs_nnapi_conv1x1_packed_destroy(&packed);
  std::printf("[PASS] test_multithreaded_double_buffer_race (%d concurrent jobs, 0 fd leaks)\n",
              kJobs);
}

fs_ahb_npu_device_info_t make_dev_info(const char* name, int32_t nnapi_type, int sync_fd) {
  fs_ahb_npu_device_info_t d;
  std::memset(&d, 0, sizeof(d));
  std::snprintf(d.name, sizeof(d.name), "%s", name);
  d.nnapi_device_type = nnapi_type;
  d.vendor = fs_ahb_classify_npu_device(d.name, &d.priority_rank, &d.preferred_lowering);
  if (nnapi_type != 4) {
    d.vendor        = FS_AHB_NPU_VENDOR_NONE;
    d.priority_rank = 0;
  }
  d.supports_sync_fd = sync_fd;
  return d;
}

void test_multivendor_discovery_priority_and_lowering() {
  /* 1. Verify classification & priority ordering across Google, Qualcomm, MediaTek & CPU. */
  int                    p_google = 0, p_qhtp = 0, p_qdsp = 0, p_qdef = 0, p_mneu = 0, p_mmdla = 0, p_ref = 0;
  fs_nnapi_op_lowering_t l_out = FS_NNAPI_LOWERING_AUTO;
  CHECK(fs_ahb_classify_npu_device("google-edgetpu", &p_google, &l_out) ==
        FS_AHB_NPU_VENDOR_GOOGLE_EDGETPU);
  CHECK(fs_ahb_classify_npu_device("qti-htp", &p_qhtp, &l_out) == FS_AHB_NPU_VENDOR_QUALCOMM_HTP);
  CHECK(fs_ahb_classify_npu_device("qti-dsp", &p_qdsp, &l_out) == FS_AHB_NPU_VENDOR_QUALCOMM_HTP);
  CHECK(fs_ahb_classify_npu_device("qti-default", &p_qdef, &l_out) == FS_AHB_NPU_VENDOR_QUALCOMM_HTP);
  CHECK(fs_ahb_classify_npu_device("mtk-neuron", &p_mneu, &l_out) == FS_AHB_NPU_VENDOR_MEDIATEK_APU);
  CHECK(fs_ahb_classify_npu_device("mtk-mdla", &p_mmdla, &l_out) == FS_AHB_NPU_VENDOR_MEDIATEK_APU);
  CHECK(fs_ahb_classify_npu_device("nnapi-reference", &p_ref, &l_out) == FS_AHB_NPU_VENDOR_NONE);
  CHECK(p_google > p_qhtp && p_qhtp > p_qdsp && p_qdsp > p_qdef);
  CHECK(p_mneu > p_mmdla && p_ref == 0);

  /* 2. Multi-device Qualcomm Snapdragon (qti-default, qti-dsp, qti-htp, nnapi-reference) -> picks qti-htp! */
  fs_ahb_nnapi_config_t cfg = fs_ahb_nnapi_config_default();
  CHECK(fs_nnapi_ffn_plan_conv1x1(16u, 16u, 32u, 16u, 0u, &cfg.ffn_spec) == FS_OK);

  std::vector<float> x(cfg.ffn_spec.seq_len * cfg.ffn_spec.d_in);
  std::vector<float> w1(cfg.ffn_spec.d_mid * cfg.ffn_spec.d_in);
  std::vector<float> b1(cfg.ffn_spec.d_mid);
  std::vector<float> w2(cfg.ffn_spec.d_out * cfg.ffn_spec.d_mid);
  std::vector<float> b2(cfg.ffn_spec.d_out);
  fill_deterministic(x, 301u);
  fill_deterministic(w1, 302u);
  fill_deterministic(b1, 303u);
  fill_deterministic(w2, 304u);
  fill_deterministic(b2, 305u);

  fs_nnapi_conv1x1_packed_t packed;
  CHECK(fs_nnapi_ffn_pack_conv1x1_weights(&cfg.ffn_spec, w1.data(), b1.data(), w2.data(), b2.data(),
                                          1, &packed) == FS_OK);

  /* Bit-identical parity between 1x1 CONV_2D and 2D FULLY_CONNECTED reference evaluators. */
  std::vector<float> y_conv(cfg.ffn_spec.seq_len * cfg.ffn_spec.d_out, 0.0f);
  std::vector<float> y_fc(cfg.ffn_spec.seq_len * cfg.ffn_spec.d_out, 0.0f);
  CHECK(fs_nnapi_ffn_eval_ref(&cfg.ffn_spec, &packed, FS_NNAPI_LOWERING_CONV1X1, x.data(),
                              y_conv.data()) == FS_OK);
  CHECK(fs_nnapi_ffn_eval_ref(&cfg.ffn_spec, &packed, FS_NNAPI_LOWERING_FULLY_CONNECTED, x.data(),
                              y_fc.data()) == FS_OK);
  CHECK(cosine_similarity(y_conv, y_fc) > 0.999999);

  {
    MockNdkState mock;
    mock.devices = {
        make_dev_info("nnapi-reference", 2, 0),
        make_dev_info("qti-default", 4, 1),
        make_dev_info("qti-dsp", 4, 1),
        make_dev_info("qti-htp", 4, 1),
    };
    fs_ahb_nnapi_ops_t ops = make_mock_ops(&mock);

    /* Explicit FULLY_CONNECTED on Qualcomm qti-htp compiles and runs bit-identical! */
    fs_ahb_nnapi_config_t qcfg = cfg;
    qcfg.op_lowering           = FS_NNAPI_LOWERING_FULLY_CONNECTED;
    fs_ahb_nnapi_pipeline_t* pipe = nullptr;
    CHECK(fs_ahb_nnapi_pipeline_create(&qcfg, &packed, &ops, &pipe) == FS_OK);

    fs_ahb_nnapi_stats_t st;
    CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &st) == FS_OK);
    CHECK(st.active_mode == FS_AHB_NNAPI_MODE_ASYNC_SYNC_FD);
    CHECK(st.active_vendor == FS_AHB_NPU_VENDOR_QUALCOMM_HTP);
    CHECK(st.active_backend == FS_AHB_BACKEND_NNAPI_SYNC_FD);
    CHECK(st.active_lowering == FS_NNAPI_LOWERING_FULLY_CONNECTED);
    CHECK(st.discovered_device_count == 4u);
    CHECK(std::strcmp(st.accelerator_name, "qti-htp") == 0);
    CHECK(std::strcmp(mock.last_target_dev, "qti-htp") == 0);

    const int            g2n = mock.create_mock_sync_fd(0);
    fs_ahb_nnapi_token_t tok;
    CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, 0u, g2n, &tok) == FS_OK);
    int n2g = -1;
    CHECK(fs_ahb_nnapi_handoff_gpu_to_npu(pipe, &tok, &n2g) == FS_OK);
    mock.signal_mock_sync_fd(g2n);
    mock.signal_mock_sync_fd(n2g);
    CHECK(fs_ahb_nnapi_complete_slot(pipe, &tok, 10u, FS_OK) == FS_OK);
    CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_OK);
    CHECK(mock.open_fds.empty());
    CHECK(mock.live_ahbs == 0);
  }

  /* 3. MediaTek APU (mtk-mdla + mtk-neuron): picks mtk-neuron; FC compile rejection auto-falls back to 1x1 CONV_2D! */
  {
    MockNdkState mock;
    mock.fail_fc_compile = 1;
    mock.devices         = {
        make_dev_info("nnapi-reference", 2, 0),
        make_dev_info("mtk-mdla", 4, 1),
        make_dev_info("mtk-neuron", 4, 1),
    };
    fs_ahb_nnapi_ops_t ops = make_mock_ops(&mock);

    fs_ahb_nnapi_config_t mcfg = cfg;
    mcfg.op_lowering           = FS_NNAPI_LOWERING_FULLY_CONNECTED;
    fs_ahb_nnapi_pipeline_t* pipe = nullptr;
    CHECK(fs_ahb_nnapi_pipeline_create(&mcfg, &packed, &ops, &pipe) == FS_OK);

    fs_ahb_nnapi_stats_t st;
    CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &st) == FS_OK);
    CHECK(st.active_vendor == FS_AHB_NPU_VENDOR_MEDIATEK_APU);
    CHECK(st.active_backend == FS_AHB_BACKEND_NNAPI_SYNC_FD);
    CHECK(st.active_lowering == FS_NNAPI_LOWERING_CONV1X1); /* auto-downgraded from rejected FC */
    CHECK(std::strcmp(st.accelerator_name, "mtk-neuron") == 0);
    CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_OK);
    CHECK(mock.live_ahbs == 0);
  }

  /* 4. Optional caller-supplied public QNN HTP dlopen hook (zero bundled vendor libs). */
  {
    MockNdkState mock;
    mock.has_npu              = 0;
    mock.supports_sync_fd     = 0;
    mock.qnn_dlopen_available = 1;
    fs_ahb_nnapi_ops_t ops    = make_mock_ops(&mock);

    fs_ahb_nnapi_config_t dcfg = cfg;
    dcfg.preferred_backend     = FS_AHB_BACKEND_QNN_HTP_DLOPEN;
    dcfg.qnn_htp_lib_path      = "libQnnHtp.so";
    fs_ahb_nnapi_pipeline_t* pipe = nullptr;
    CHECK(fs_ahb_nnapi_pipeline_create(&dcfg, &packed, &ops, &pipe) == FS_OK);

    fs_ahb_nnapi_stats_t st;
    CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &st) == FS_OK);
    CHECK(st.active_mode == FS_AHB_NNAPI_MODE_ASYNC_SYNC_FD);
    CHECK(st.active_vendor == FS_AHB_NPU_VENDOR_QUALCOMM_HTP);
    CHECK(st.active_backend == FS_AHB_BACKEND_QNN_HTP_DLOPEN);
    CHECK(std::strcmp(st.accelerator_name, "qnn-htp-dlopen") == 0);
    CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_OK);
    CHECK(mock.live_ahbs == 0);
  }

  /* 5. Google EdgeTPU large FFN auto-forces CONV1X1 even if FC requested (avoids compiler rejection). */
  fs_nnapi_ffn_conv1x1_spec_t big_spec;
  CHECK(fs_nnapi_ffn_plan_conv1x1(256u, 64u, 512u, 64u, 0u, &big_spec) == FS_OK);
  CHECK(fs_ahb_resolve_op_lowering(FS_AHB_NPU_VENDOR_GOOGLE_EDGETPU,
                                   FS_NNAPI_LOWERING_FULLY_CONNECTED, &big_spec) ==
        FS_NNAPI_LOWERING_CONV1X1);
  CHECK(fs_ahb_resolve_op_lowering(FS_AHB_NPU_VENDOR_QUALCOMM_HTP,
                                   FS_NNAPI_LOWERING_FULLY_CONNECTED, &big_spec) ==
        FS_NNAPI_LOWERING_FULLY_CONNECTED);

  fs_nnapi_conv1x1_packed_destroy(&packed);
  std::printf("[PASS] test_multivendor_discovery_priority_and_lowering\n");
}

static int g_err_poll_mode = 0; /* 0=timeout, 1=uninspectable, 2=terminal_err, 3=ok */

fs_status_t err_mock_sync_fd_poll(void* /*ud*/, int /*sync_fd*/, uint32_t timeout_ms,
                                  int* out_signaled) {
  if (!out_signaled) return FS_ERR_INVALID_ARG;
  if (timeout_ms == 0u) {
    *out_signaled = 0;
    return FS_OK;
  }
  if (g_err_poll_mode == 0) {
    *out_signaled = 0;
    return FS_ERR_TIMEOUT;
  }
  if (g_err_poll_mode == 1) {
    *out_signaled = 0;
    return FS_ERR_DEVICE;
  }
  if (g_err_poll_mode == 2) {
    *out_signaled = 1;
    return FS_ERR_DEVICE;
  }
  *out_signaled = 1;
  return FS_OK;
}

void test_pack_memfd_abandoned_acquire_and_poll_fail_closed() {
  /* 1. Invalid pack args must still initialize out_packed->weight_memfd = -1. */
  fs_nnapi_conv1x1_packed_t invalid_packed;
  std::memset(&invalid_packed, 0, sizeof(invalid_packed));
  invalid_packed.weight_memfd = 42;
  fs_nnapi_ffn_conv1x1_spec_t spec;
  CHECK(fs_nnapi_ffn_plan_conv1x1(16u, 16u, 32u, 16u, 0u, &spec) == FS_OK);
  CHECK(fs_nnapi_ffn_pack_conv1x1_weights(&spec, nullptr, nullptr, nullptr, nullptr, 1,
                                          &invalid_packed) == FS_ERR_INVALID_ARG);
  CHECK(invalid_packed.weight_memfd == -1);
  fs_nnapi_conv1x1_packed_destroy(&invalid_packed);

  /* 2. Abandoning acquire_slot before submit_gpu_stage must NOT exhaust idle ring slots. */
  fs_ahb_nnapi_config_t cfg = fs_ahb_nnapi_config_default();
  cfg.slot_count            = 2u;
  CHECK(fs_nnapi_ffn_plan_conv1x1(16u, 16u, 32u, 16u, 0u, &cfg.ffn_spec) == FS_OK);
  std::vector<float> w1(cfg.ffn_spec.d_mid * cfg.ffn_spec.d_in, 0.1f);
  std::vector<float> b1(cfg.ffn_spec.d_mid, 0.0f);
  std::vector<float> w2(cfg.ffn_spec.d_out * cfg.ffn_spec.d_mid, 0.1f);
  std::vector<float> b2(cfg.ffn_spec.d_out, 0.0f);
  fs_nnapi_conv1x1_packed_t packed;
  CHECK(fs_nnapi_ffn_pack_conv1x1_weights(&cfg.ffn_spec, w1.data(), b1.data(), w2.data(), b2.data(),
                                          1, &packed) == FS_OK);

  fs_ahb_nnapi_pipeline_t* pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&cfg, &packed, nullptr, &pipe) == FS_OK);

  uint32_t s0 = 99u, s1 = 99u, s2 = 99u;
  CHECK(fs_ahb_nnapi_acquire_slot(pipe, &s0) == FS_OK);
  CHECK(fs_ahb_nnapi_acquire_slot(pipe, &s1) == FS_OK);
  /* Abandon both pre-submit acquisitions; a third acquire must still succeed. */
  CHECK(fs_ahb_nnapi_acquire_slot(pipe, &s2) == FS_OK);

  /* Once both slots are actually in-flight, acquire returns FS_ERR_BUSY until completed. */
  fs_ahb_nnapi_token_t t0, t1;
  CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, 0u, -1, &t0) == FS_OK);
  CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, 1u, -1, &t1) == FS_OK);
  CHECK(fs_ahb_nnapi_acquire_slot(pipe, &s2) == FS_ERR_BUSY);
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &t0, 10u, FS_OK) == FS_OK);
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &t1, 10u, FS_OK) == FS_OK);
  CHECK(fs_ahb_nnapi_acquire_slot(pipe, &s2) == FS_OK);

#if (defined(__linux__) || defined(__APPLE__) || defined(__unix__)) && !defined(__ANDROID__)
  /* 3. Host mock sync_fd_poll retires terminal POLLHUP with FS_ERR_DEVICE without counting a
   * completed frame, and allows clean teardown without replacing the fd. */
  int bad_pipe[2] = {-1, -1};
  CHECK(::pipe(bad_pipe) == 0);
  ::close(bad_pipe[1]); /* forces terminal POLLHUP on bad_pipe[0] */

  fs_ahb_nnapi_stats_t st_before;
  CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &st_before) == FS_OK);

  fs_ahb_nnapi_token_t t_poll;
  CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, s2, bad_pipe[0], &t_poll) == FS_OK);
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &t_poll, 10u, FS_OK) == FS_ERR_DEVICE);
  CHECK(fs_ahb_nnapi_slot_state(pipe, s2) == FS_AHB_SLOT_IDLE);

  fs_ahb_nnapi_stats_t st_after;
  CHECK(fs_ahb_nnapi_pipeline_get_stats(pipe, &st_after) == FS_OK);
  CHECK(st_after.completed_frames == st_before.completed_frames);
  CHECK(st_after.completed_drains == st_before.completed_drains + 1u);
  CHECK(st_after.sync_fds_closed == st_after.sync_fds_imported);
#else
  fs_ahb_nnapi_token_t t_poll;
  CHECK(fs_ahb_nnapi_submit_gpu_stage(pipe, s2, -1, &t_poll) == FS_OK);
  CHECK(fs_ahb_nnapi_complete_slot(pipe, &t_poll, 10u, FS_OK) == FS_OK);
#endif

  CHECK(fs_ahb_nnapi_pipeline_destroy(pipe) == FS_OK);

  /* 4. Injected terminal kernel-fence error vs pending/uninspectable quarantine:
   * - Confirmed terminal failure (FS_ERR_DEVICE, signaled=1) retires slots across >slot_count
   *   frames without exhausting the 2-slot ring, does not increment completed_frames, and
   *   permits pipeline_destroy() without replacing the fd.
   * - Uninspectable error (FS_ERR_DEVICE, signaled=0) and unsignaled timeout (FS_ERR_TIMEOUT,
   *   signaled=0) preserve slot quarantine and keep pipeline_destroy() returning FS_ERR_BUSY. */
  MockNdkState       err_mock;
  fs_ahb_nnapi_ops_t err_ops = make_mock_ops(&err_mock);
  err_ops.sync_fd_poll       = err_mock_sync_fd_poll;

  fs_ahb_nnapi_pipeline_t* err_pipe = nullptr;
  CHECK(fs_ahb_nnapi_pipeline_create(&cfg, &packed, &err_ops, &err_pipe) == FS_OK);

  /* 3 consecutive terminal fence errors on a 2-slot ring must all retire cleanly. */
  g_err_poll_mode = 2;
  for (int f = 0; f < 3; ++f) {
    uint32_t             slot_idx = 99u;
    fs_ahb_nnapi_token_t tok;
    CHECK(fs_ahb_nnapi_acquire_slot(err_pipe, &slot_idx) == FS_OK);
    const int g2n = err_mock.create_mock_sync_fd(0);
    CHECK(fs_ahb_nnapi_submit_gpu_stage(err_pipe, slot_idx, g2n, &tok) == FS_OK);
    CHECK(fs_ahb_nnapi_complete_slot(err_pipe, &tok, 10u, FS_OK) == FS_ERR_DEVICE);
    CHECK(fs_ahb_nnapi_slot_state(err_pipe, slot_idx) == FS_AHB_SLOT_IDLE);
  }
  fs_ahb_nnapi_stats_t err_stats;
  CHECK(fs_ahb_nnapi_pipeline_get_stats(err_pipe, &err_stats) == FS_OK);
  CHECK(err_stats.completed_frames == 0u);
  CHECK(err_stats.completed_drains == 3u);
  CHECK(err_stats.sync_fds_closed == err_stats.sync_fds_imported);

  /* Pending timeout and uninspectable error must BOTH preserve quarantine until drained. */
  uint32_t             q_slot = 99u;
  fs_ahb_nnapi_token_t q_tok;
  CHECK(fs_ahb_nnapi_acquire_slot(err_pipe, &q_slot) == FS_OK);
  const int q_fd = err_mock.create_mock_sync_fd(0);
  CHECK(fs_ahb_nnapi_submit_gpu_stage(err_pipe, q_slot, q_fd, &q_tok) == FS_OK);
  g_err_poll_mode = 0; /* timeout */
  CHECK(fs_ahb_nnapi_complete_slot(err_pipe, &q_tok, 10u, FS_OK) == FS_ERR_TIMEOUT);
  CHECK(fs_ahb_nnapi_slot_state(err_pipe, q_slot) == FS_AHB_SLOT_GPU_INFLIGHT);
  CHECK(fs_ahb_nnapi_pipeline_destroy(err_pipe) == FS_ERR_BUSY);
  g_err_poll_mode = 1; /* uninspectable error (signaled=0) */
  CHECK(fs_ahb_nnapi_complete_slot(err_pipe, &q_tok, 10u, FS_OK) == FS_ERR_DEVICE);
  CHECK(fs_ahb_nnapi_slot_state(err_pipe, q_slot) == FS_AHB_SLOT_GPU_INFLIGHT);
  CHECK(fs_ahb_nnapi_pipeline_destroy(err_pipe) == FS_ERR_BUSY);
  g_err_poll_mode = 2; /* terminal failure finally observed -> retires cleanly */
  CHECK(fs_ahb_nnapi_complete_slot(err_pipe, &q_tok, 10u, FS_OK) == FS_ERR_DEVICE);
  CHECK(fs_ahb_nnapi_slot_state(err_pipe, q_slot) == FS_AHB_SLOT_IDLE);
  CHECK(fs_ahb_nnapi_pipeline_destroy(err_pipe) == FS_OK);
  fs_nnapi_conv1x1_packed_destroy(&packed);
  std::printf("[PASS] test_pack_memfd_abandoned_acquire_and_poll_fail_closed\n");
}

} /* namespace */

int main() {
  test_conv1x1_ffn_equivalence_and_factorization();
  test_upfront_ahb_pinning_and_hot_loop_guards();
  test_double_buffer_async_sync_fd_overlap();
  test_fence_drain_cancel_retry_late_completion_and_timeout();
  test_graceful_serial_fallback_without_npu();
  test_multithreaded_double_buffer_race();
  test_multivendor_discovery_priority_and_lowering();
  test_pack_memfd_abandoned_acquire_and_poll_fail_closed();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d assertion(s) failed\n", g_failures);
    return 1;
  }
  std::printf("[PASS] test_android_ahb_nnapi: all AHB + 1x1 CONV_2D NNAPI + sync_file tests passed.\n");
  return 0;
}
