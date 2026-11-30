/*
 * Host-only regression guards for freesched core state, fences, and reference bounds.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone: compile this file with the core sources under
 * -fsanitize=address,undefined. It does not touch a device.
 */
#include "freesched.h"
#include "fs_vk_adreno.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

static int g_fails = 0;

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
      ++g_fails;                                                                       \
    }                                                                                  \
  } while (0)

struct fd_probe {
  int fd;
};

static fs_status_t fd_probe_execute(void*               user_data,
                                    const fs_op_desc_t* op,
                                    const fs_fence_t*   wait_fence,
                                    fs_fence_t*         out_signal_fence,
                                    uint64_t*           out_hw_us) {
  (void)op;
  (void)wait_fence;
  auto* probe = static_cast<fd_probe*>(user_data);
  if (out_signal_fence) {
    *out_signal_fence = fs_fence_init(FS_DEV_CPU_NEON);
    fs_fence_signal(out_signal_fence, probe->fd);
    probe->fd = -1;
  }
  if (out_hw_us) {
    *out_hw_us = 1u;
  }
  return FS_OK;
}

static fs_context_t* make_ctx(fs_hw_profile_t profile) {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = profile;
  fs_context_t* ctx = nullptr;
  if (fs_context_create(&cfg, &ctx) != FS_OK) {
    return nullptr;
  }
  return ctx;
}

static fs_dmabuf_t* alloc_buf(fs_context_t* ctx, size_t bytes) {
  fs_dmabuf_t* buf = nullptr;
  if (fs_buffer_alloc(ctx, bytes, FS_DEV_CPU_NEON, 0u, &buf) != FS_OK) {
    return nullptr;
  }
  return buf;
}

static void test_signal_fence_closed(void) {
  std::printf("BEGIN signal_fence_closed\n");
  int fds[2] = {-1, -1};
  CHECK(pipe(fds) == 0);
  fd_probe probe;
  probe.fd = fds[1];

  fs_context_t* ctx = make_ctx(FS_PROFILE_HOST_MOCK);
  CHECK(ctx != nullptr);
  if (!ctx) {
    if (fds[0] >= 0) close(fds[0]);
    if (probe.fd >= 0) close(probe.fd);
    return;
  }

  fs_backend_ops_t ops;
  std::memset(&ops, 0, sizeof(ops));
  ops.struct_size = static_cast<uint32_t>(sizeof(ops));
  ops.dev         = FS_DEV_CPU_NEON;
  ops.name        = "host_fence_probe";
  ops.user_data   = &probe;
  ops.execute_op  = fd_probe_execute;
  CHECK(fs_context_register_backend(ctx, &ops) == FS_OK);

  fs_dmabuf_t* a = alloc_buf(ctx, 16u);
  fs_dmabuf_t* c = alloc_buf(ctx, 16u);
  CHECK(a != nullptr && c != nullptr);
  fs_op_desc_t op;
  std::memset(&op, 0, sizeof(op));
  op.type          = FS_OP_ELEMENTWISE;
  op.m_dim         = 1u;
  op.n_dim         = 1u;
  op.act_dtype     = FS_DTYPE_F32;
  op.weight_dtype  = FS_DTYPE_F32;
  op.route_flags   = FS_ROUTE_FORCE_DEVICE;
  op.preferred_dev = FS_DEV_CPU_NEON;
  op.input_a       = a;
  op.output        = c;

  const fs_status_t st = (a && c) ? fs_execute_op(ctx, &op, nullptr) : FS_ERR_INVALID_ARG;
  CHECK(st == FS_OK);

  errno = 0;
  const int fd_flags = fcntl(fds[1], F_GETFD);
  if (!(fd_flags < 0 && errno == EBADF)) {
    std::fprintf(stderr, "FAIL signal fence fd %d still open (flags=%d errno=%d)\n", fds[1], fd_flags,
                 errno);
  }
  CHECK(fd_flags < 0 && errno == EBADF);
  if (fd_flags >= 0) {
    close(fds[1]);
  }
  if (probe.fd >= 0) {
    close(probe.fd);
  }
  close(fds[0]);
  fs_context_destroy(ctx);
  std::printf("END signal_fence_closed fails=%d\n", g_fails);
}

static void test_vk_caps_idempotent(void) {
  std::printf("BEGIN vk_caps_idempotent\n");
  fs_topology_t laguna;
  CHECK(fs_topology_probe(FS_PROFILE_PIXEL10_LAGUNA, &laguna) == FS_OK);
  CHECK(laguna.devices[FS_DEV_GPU_VK].peak_gflops_fp16 == 2400.0f);
  CHECK(laguna.devices[FS_DEV_GPU_VK].handoff_overhead_us == 10.0f);

  fs_vk_gpu_caps_t coop = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_COOP_MATRIX);
  CHECK(fs_topology_apply_vk_caps(&laguna, &coop) == FS_OK);
  CHECK(laguna.devices[FS_DEV_GPU_VK].peak_gflops_fp16 == 3600.0f);
  CHECK(laguna.devices[FS_DEV_GPU_VK].handoff_overhead_us == 6.5f);
  CHECK(fs_topology_apply_vk_caps(&laguna, &coop) == FS_OK);
  CHECK(laguna.devices[FS_DEV_GPU_VK].peak_gflops_fp16 == 3600.0f);

  fs_vk_gpu_caps_t nodma = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_NO_DMABUF);
  CHECK(fs_topology_apply_vk_caps(&laguna, &nodma) == FS_OK);
  CHECK(laguna.devices[FS_DEV_GPU_VK].peak_gflops_fp16 == 2400.0f);
  CHECK(laguna.devices[FS_DEV_GPU_VK].handoff_overhead_us == 28.0f);
  CHECK(fs_topology_apply_vk_caps(&laguna, &nodma) == FS_OK);
  CHECK(laguna.devices[FS_DEV_GPU_VK].handoff_overhead_us == 28.0f);

  fs_topology_t iq;
  CHECK(fs_topology_probe(FS_PROFILE_QCOM_IQ9075, &iq) == FS_OK);
  CHECK(iq.devices[FS_DEV_GPU_VK].handoff_overhead_us == 8.0f);
  CHECK(fs_topology_apply_vk_caps(&iq, &nodma) == FS_OK);
  CHECK(iq.devices[FS_DEV_GPU_VK].peak_gflops_fp16 == 1536.0f);
  CHECK(iq.devices[FS_DEV_GPU_VK].handoff_overhead_us == 26.0f);
  CHECK(fs_topology_apply_vk_caps(&iq, &nodma) == FS_OK);
  CHECK(iq.devices[FS_DEV_GPU_VK].handoff_overhead_us == 26.0f);

  fs_topology_t host;
  CHECK(fs_topology_probe(FS_PROFILE_HOST_MOCK, &host) == FS_OK);
  fs_vk_gpu_caps_t coop_host = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_COOP_MATRIX);
  CHECK(fs_topology_apply_vk_caps(&host, &coop_host) == FS_OK);
  CHECK(host.devices[FS_DEV_GPU_VK].peak_gflops_fp16 == 5400.0f);
  CHECK(fs_topology_apply_vk_caps(&host, &coop_host) == FS_OK);
  CHECK(host.devices[FS_DEV_GPU_VK].peak_gflops_fp16 == 5400.0f);
  std::printf("END vk_caps_idempotent fails=%d\n", g_fails);
}

static fs_op_desc_t gemm_op(fs_dmabuf_t* a, fs_dmabuf_t* b, fs_dmabuf_t* c, uint32_t m, uint32_t n,
                            uint32_t k) {
  fs_op_desc_t op;
  std::memset(&op, 0, sizeof(op));
  op.type          = FS_OP_GEMM;
  op.m_dim         = m;
  op.n_dim         = n;
  op.k_dim         = k;
  op.act_dtype     = FS_DTYPE_F32;
  op.weight_dtype  = FS_DTYPE_F32;
  op.activation    = FS_ACT_NONE;
  op.route_flags   = FS_ROUTE_FORCE_DEVICE;
  op.preferred_dev = FS_DEV_CPU_NEON;
  op.input_a       = a;
  op.input_b       = b;
  op.output        = c;
  return op;
}

static void test_gemm_bounds(void) {
  std::printf("BEGIN gemm_bounds\n");
  fs_context_t* ctx = make_ctx(FS_PROFILE_HOST_MOCK);
  CHECK(ctx != nullptr);
  if (!ctx) {
    return;
  }

  fs_dmabuf_t* a = alloc_buf(ctx, 256u);
  fs_dmabuf_t* b = alloc_buf(ctx, 256u);
  fs_dmabuf_t* c = alloc_buf(ctx, 256u);
  CHECK(a && b && c);
  if (a && b && c) {
    auto* af = static_cast<float*>(a->host_ptr);
    auto* bf = static_cast<float*>(b->host_ptr);
    for (int i = 0; i < 64; ++i) {
      af[i] = 1.0f;
      bf[i] = 1.0f;
    }
    fs_op_desc_t ok = gemm_op(a, b, c, 8u, 8u, 8u);
    CHECK(fs_execute_op(ctx, &ok, nullptr) == FS_OK);
    CHECK(static_cast<float*>(c->host_ptr)[0] == 8.0f);

    fs_dmabuf_t* tiny_a = alloc_buf(ctx, 4u);
    fs_dmabuf_t* tiny_b = alloc_buf(ctx, 4u);
    fs_dmabuf_t* tiny_c = alloc_buf(ctx, 16u);
    CHECK(tiny_a && tiny_b && tiny_c);
    if (tiny_a && tiny_b && tiny_c) {
      fs_op_desc_t zero_k = gemm_op(tiny_a, tiny_b, tiny_c, 2u, 2u, 0u);
      CHECK(fs_execute_op(ctx, &zero_k, nullptr) == FS_OK);
    }
  }

  unsigned char* raw_a = static_cast<unsigned char*>(std::malloc(4u));
  unsigned char* raw_b = static_cast<unsigned char*>(std::malloc(4u));
  unsigned char* raw_c = static_cast<unsigned char*>(std::malloc(4u));
  CHECK(raw_a && raw_b && raw_c);
  if (raw_a && raw_b && raw_c) {
    std::memset(raw_a, 0x5a, 4u);
    std::memset(raw_b, 0x5a, 4u);
    std::memset(raw_c, 0x5a, 4u);
    fs_dmabuf_t* ia = nullptr;
    fs_dmabuf_t* ib = nullptr;
    fs_dmabuf_t* ic = nullptr;
    CHECK(fs_buffer_import_dmabuf(ctx, -1, 4u, 0u, raw_a, FS_DEV_CPU_NEON, 0u, &ia) == FS_OK);
    CHECK(fs_buffer_import_dmabuf(ctx, -1, 4u, 0u, raw_b, FS_DEV_CPU_NEON, 0u, &ib) == FS_OK);
    CHECK(fs_buffer_import_dmabuf(ctx, -1, 4u, 0u, raw_c, FS_DEV_CPU_NEON, 0u, &ic) == FS_OK);
    if (ia && ib && ic) {
      fs_op_desc_t bad = gemm_op(ia, ib, ic, 8u, 8u, 8u);
      std::printf("BEGIN undersized_gemm\n");
      const fs_status_t st = fs_execute_op(ctx, &bad, nullptr);
      CHECK(st == FS_ERR_OVERFLOW);
      CHECK(std::memcmp(raw_a, "\x5a\x5a\x5a\x5a", 4u) == 0);
      CHECK(std::memcmp(raw_b, "\x5a\x5a\x5a\x5a", 4u) == 0);
      CHECK(std::memcmp(raw_c, "\x5a\x5a\x5a\x5a", 4u) == 0);
      fs_fence_t ho = fs_fence_init(FS_DEV_CPU_NEON);
      ho.state      = FS_FENCE_SIGNALED;
      const fs_status_t hs = fs_buffer_handoff(ctx, ic, FS_DEV_CPU_NEON, FS_DEV_GPU_VK, &ho);
      CHECK(hs == FS_OK);
    }
  }
  std::free(raw_a);
  std::free(raw_b);
  std::free(raw_c);
  fs_context_destroy(ctx);
  std::printf("END gemm_bounds fails=%d\n", g_fails);
}

int main(void) {
  test_signal_fence_closed();
  test_vk_caps_idempotent();
  test_gemm_bounds();
  if (g_fails != 0) {
    std::fprintf(stderr, "FAILED %d checks\n", g_fails);
    return 1;
  }
  std::printf("OK core state machine guards\n");
  return 0;
}
