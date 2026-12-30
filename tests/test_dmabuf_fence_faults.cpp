/*
 * Deterministic DMA-BUF, sync_file, and fence lifecycle fault-injection tests (D9).
 *
 * Covers the exact state-machine boundaries modeled in
 * spec/tla/DmabufFenceOwnership.tla across fs_dmabuf, Vulkan DMA-BUF, and
 * FreeTPU (BUENOS_A0) backends:
 *   1. Failed import rollback preserving & closing dup'd sync_file FDs cleanly
 *   2. Partial import & tiled layout conflict fail-closed guards
 *   3. FD duplication, monotonic fence transfer, stale/error fence rejection
 *   4. Pool reuse resetting attached fence state & closing sync_file FDs
 *   5. Delayed completion, cancellation quarantine, & exactly-once retirement
 *   6. Backend fallback (hw -> mock fallback / offline) & strict fail-closed
 *   7. Concurrent competing consumers (GPU_VK & TPU) + clean teardown accounting
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "freesched.h"
#include "fs_iova_pool.h"
#include "../src/fs_tla_trace.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      ++g_fails;                                                                 \
    }                                                                            \
  } while (0)

int count_open_fds(void) {
  int open_count = 0;
  for (int fd = 3; fd < 1024; ++fd) {
    if (fcntl(fd, F_GETFD) >= 0) {
      ++open_count;
    }
  }
  return open_count;
}

bool fd_is_open(int fd) {
  if (fd < 0) {
    return false;
  }
  errno = 0;
  return fcntl(fd, F_GETFD) >= 0;
}

void make_ready_pipe_fd(int fds[2]) {
  fds[0] = -1;
  fds[1] = -1;
  CHECK(pipe(fds) == 0);
  if (fds[0] >= 0 && fds[1] >= 0) {
    const unsigned char byte = 0x1u;
    const ssize_t       wr   = write(fds[1], &byte, 1u);
    CHECK(wr == 1);
  }
}

void close_pipe_pair(int fds[2]) {
  if (fds[0] >= 0) {
    close(fds[0]);
    fds[0] = -1;
  }
  if (fds[1] >= 0) {
    close(fds[1]);
    fds[1] = -1;
  }
}

struct fault_backend_state {
  fs_dev_t dev;
  int      fail_import;
  int      fail_exec;
  int      export_pipe_fd;
  uint64_t imports;
  uint64_t releases;
  uint64_t execs;
};

fs_status_t fault_import_dmabuf(void* user_data, fs_dmabuf_t* buf) {
  auto* st = static_cast<fault_backend_state*>(user_data);
  if (!st || !buf) {
    return FS_ERR_INVALID_ARG;
  }
  if (st->fail_import) {
    return FS_ERR_DEVICE;
  }
  if (buf->layout == FS_LAYOUT_TILED && st->dev == FS_DEV_TPU) {
    return FS_ERR_UNSUPPORTED;
  }
  if (st->dev == FS_DEV_TPU) {
    buf->tpu_iova = 0x100000000ULL + (buf->buf_id << 20);
  } else if (st->dev == FS_DEV_GPU_VK) {
    buf->vk_device_addr = 0x200000000ULL + (buf->buf_id << 20);
  }
  st->imports++;
  return FS_OK;
}

void fault_release_dmabuf(void* user_data, fs_dmabuf_t* buf) {
  auto* st = static_cast<fault_backend_state*>(user_data);
  if (!st || !buf) {
    return;
  }
  if (st->dev == FS_DEV_TPU) {
    buf->tpu_iova = 0u;
  } else if (st->dev == FS_DEV_GPU_VK) {
    buf->vk_device_addr = 0u;
  }
  st->releases++;
}

fs_status_t fault_execute_op(void*               user_data,
                             const fs_op_desc_t* op,
                             const fs_fence_t*   wait_fence,
                             fs_fence_t*         out_signal_fence,
                             uint64_t*           out_hw_us) {
  auto* st = static_cast<fault_backend_state*>(user_data);
  if (!st || !op) {
    return FS_ERR_INVALID_ARG;
  }
  if (wait_fence) {
    fs_status_t wst = fs_fence_wait(wait_fence, 1000u);
    if (wst != FS_OK) {
      return wst;
    }
  }
  if (st->fail_exec) {
    return FS_ERR_DEVICE;
  }
  st->execs++;
  if (out_hw_us) {
    *out_hw_us = 10u;
  }
  if (out_signal_fence) {
    *out_signal_fence = fs_fence_init(st->dev);
    if (st->export_pipe_fd) {
      int p[2] = {-1, -1};
      make_ready_pipe_fd(p);
      /* Close write end immediately; keep read end as signaled sync_file surrogate. */
      if (p[1] >= 0) {
        close(p[1]);
      }
      fs_fence_signal(out_signal_fence, p[0]);
    } else {
      fs_fence_signal(out_signal_fence, -1);
    }
  }
  return FS_OK;
}

fs_status_t register_fault_backend(fs_context_t* ctx, fault_backend_state* st) {
  fs_backend_ops_t ops;
  std::memset(&ops, 0, sizeof(ops));
  ops.struct_size    = static_cast<uint32_t>(sizeof(ops));
  ops.dev            = st->dev;
  ops.name           = (st->dev == FS_DEV_GPU_VK) ? "fault_vk" : "fault_tpu";
  ops.user_data      = st;
  ops.import_dmabuf  = fault_import_dmabuf;
  ops.release_dmabuf = fault_release_dmabuf;
  ops.execute_op     = fault_execute_op;
  return fs_context_register_backend(ctx, &ops);
}

fs_context_t* make_laguna_mock_ctx(void) {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;
  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);
  return ctx;
}

/* 1. Failed import rollback must keep prev_fence.sync_file_fd open & close new dup'd fd */
void test_failed_import_rollback_sync_fd_safety(void) {
  const int base_fds = count_open_fds();

  fs_context_t* ctx = make_laguna_mock_ctx();
  if (!ctx) return;

  fault_backend_state vk_st{FS_DEV_GPU_VK, 0, 0, 0, 0u, 0u, 0u};
  fault_backend_state tpu_st{FS_DEV_TPU, 0, 0, 0, 0u, 0u, 0u};
  CHECK(register_fault_backend(ctx, &vk_st) == FS_OK);
  CHECK(register_fault_backend(ctx, &tpu_st) == FS_OK);

  fs_dmabuf_t* buf = nullptr;
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_TPU, FS_BUF_NO_POOL | FS_BUF_ZERO_INIT, &buf) == FS_OK);
  CHECK(buf != nullptr);
  if (!buf) {
    fs_context_destroy(ctx);
    return;
  }

  /* Step A: First handoff TPU -> CPU with a signaled pipe sync_file fd. */
  int p1[2] = {-1, -1};
  make_ready_pipe_fd(p1);
  fs_fence_t f1 = fs_fence_init(FS_DEV_TPU);
  CHECK(fs_fence_signal(&f1, p1[0]) == FS_OK);
  CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_TPU, FS_DEV_CPU_NEON, &f1) == FS_OK);
  CHECK(buf->owner_dev == FS_DEV_CPU_NEON);
  CHECK(buf->generation == 2u);
  CHECK(buf->sync_file_fd >= 0);
  CHECK(buf->sync_file_fd != p1[0]); /* Must be dup'd, never aliased */
  const int prev_buf_fd = buf->sync_file_fd;
  CHECK(fd_is_open(prev_buf_fd));

  /* Caller closes its own f1 fd; buffer's dup'd fd must stay open. */
  fs_fence_close(&f1);
  CHECK(!fd_is_open(p1[0]));
  CHECK(fd_is_open(prev_buf_fd));
  if (p1[1] >= 0) close(p1[1]);

  /* Step B: Inject import failure on GPU_VK and hand off CPU -> GPU_VK with a second fd. */
  vk_st.fail_import = 1;
  int p2[2] = {-1, -1};
  make_ready_pipe_fd(p2);
  fs_fence_t f2 = fs_fence_init(FS_DEV_CPU_NEON);
  CHECK(fs_fence_signal(&f2, p2[0]) == FS_OK);

  const int fds_before_fail = count_open_fds();
  CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_CPU_NEON, FS_DEV_GPU_VK, &f2) == FS_ERR_DEVICE);
  const int fds_after_fail = count_open_fds();

  /* Rollback must restore owner, generation, and STILL-OPEN prev_buf_fd, with zero leaked dup fds. */
  CHECK(buf->owner_dev == FS_DEV_CPU_NEON);
  CHECK(buf->generation == 2u);
  CHECK(buf->sync_file_fd == prev_buf_fd);
  CHECK(buf->vk_device_addr == 0u);
  CHECK(fd_is_open(prev_buf_fd));
  CHECK(fds_after_fail == fds_before_fail);

  fs_fence_close(&f2);
  if (p2[1] >= 0) close(p2[1]);

  /* Step C: Clear fault and retry handoff CPU -> GPU_VK -> TPU; previous fd must now close. */
  vk_st.fail_import = 0;
  int p3[2] = {-1, -1};
  make_ready_pipe_fd(p3);
  fs_fence_t f3 = fs_fence_init(FS_DEV_CPU_NEON);
  CHECK(fs_fence_signal(&f3, p3[0]) == FS_OK);
  CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_CPU_NEON, FS_DEV_GPU_VK, &f3) == FS_OK);
  CHECK(buf->owner_dev == FS_DEV_GPU_VK);
  CHECK(buf->generation == 3u);
  CHECK(buf->vk_device_addr != 0u);
  CHECK(!fd_is_open(prev_buf_fd)); /* Pre-handoff fd closed exactly once on commit */
  CHECK(fd_is_open(buf->sync_file_fd));
  const int third_buf_fd = buf->sync_file_fd;

  fs_fence_close(&f3);
  if (p3[1] >= 0) close(p3[1]);

  /* Hand off GPU_VK -> TPU with nullptr fence; third_buf_fd must close cleanly. */
  CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_GPU_VK, FS_DEV_TPU, nullptr) == FS_OK);
  CHECK(buf->owner_dev == FS_DEV_TPU);
  CHECK(buf->generation == 4u);
  CHECK(buf->tpu_iova != 0u);
  CHECK(buf->sync_file_fd == -1);
  CHECK(!fd_is_open(third_buf_fd));

  fs_buffer_release(ctx, buf);
  CHECK(vk_st.imports == 1u && vk_st.releases == 1u);
  CHECK(tpu_st.imports == 1u && tpu_st.releases == 1u);

  fs_context_destroy(ctx);
  CHECK(count_open_fds() == base_fds);
  std::printf("[PASS] test_failed_import_rollback_sync_fd_safety\n");
}

/* 2. Partial import & tiled layout conflicts fail closed without partial state */
void test_partial_import_and_tiled_conflicts(void) {
  const int base_fds = count_open_fds();

  fs_context_t* ctx = make_laguna_mock_ctx();
  if (!ctx) return;

  fs_vulkan_dmabuf_config_t vk_cfg = fs_vulkan_dmabuf_config_default();
  vk_cfg.require_linear_layout     = 1;
  vk_cfg.allow_mock_fallback       = 1;
  CHECK(fs_backend_register_vulkan_dmabuf(ctx, &vk_cfg) == FS_OK);

  fs_freetpu_config_t ft_cfg = fs_freetpu_config_default();
  ft_cfg.allow_mock_fallback = 1;
  CHECK(fs_backend_register_freetpu(ctx, &ft_cfg) == FS_OK);

  /* Tiled GPU buffer must reconcile as zero_copy_compatible=0 against TPU and fail handoff. */
  fs_buf_attr_t attrs[2];
  attrs[0]             = fs_buf_attr_default(FS_DEV_GPU_VK);
  attrs[0].layout      = FS_LAYOUT_TILED;
  attrs[0].layout_mask = FS_LAYOUT_BIT(FS_LAYOUT_TILED);
  attrs[1]             = fs_buf_attr_default(FS_DEV_TPU);

  fs_buf_reconciled_t rec{};
  int                 zc_ok = -1;
  CHECK(fs_dmabuf_reconcile(attrs, 2u, &rec, &zc_ok) == FS_OK);
  CHECK(zc_ok == 0);
  CHECK(rec.zero_copy_compatible == 0);

  /* Tiled buffer without FS_BUF_FORCE_HOST_COPY rejected by both TPU and linear-required Vulkan. */
  fs_buf_attr_t tiled_only = fs_buf_attr_default(FS_DEV_GPU_VK);
  tiled_only.layout        = FS_LAYOUT_TILED;
  tiled_only.layout_mask   = FS_LAYOUT_BIT(FS_LAYOUT_TILED);

  fs_dmabuf_t* tiled_buf = nullptr;
  CHECK(fs_buffer_alloc_reconciled(ctx, 4096u, &tiled_only, 1u, FS_DEV_CPU_NEON,
                                   FS_BUF_NO_POOL, &tiled_buf, nullptr) == FS_OK);
  CHECK(tiled_buf != nullptr);
  if (tiled_buf) {
    CHECK(tiled_buf->layout == FS_LAYOUT_TILED);
    CHECK(fs_buffer_handoff(ctx, tiled_buf, FS_DEV_CPU_NEON, FS_DEV_TPU, nullptr) ==
          FS_ERR_UNSUPPORTED);
    CHECK(tiled_buf->owner_dev == FS_DEV_CPU_NEON);
    CHECK(tiled_buf->tpu_iova == 0u);

    CHECK(fs_buffer_handoff(ctx, tiled_buf, FS_DEV_CPU_NEON, FS_DEV_GPU_VK, nullptr) ==
          FS_ERR_UNSUPPORTED);
    CHECK(tiled_buf->owner_dev == FS_DEV_CPU_NEON);
    CHECK(tiled_buf->vk_device_addr == 0u);
    fs_buffer_release(ctx, tiled_buf);
  }

  /* Partial execute failure on second op: first op imports input_a & output, second fails import. */
  fault_backend_state vk_st{FS_DEV_GPU_VK, 0, 0, 1, 0u, 0u, 0u};
  fault_backend_state tpu_st{FS_DEV_TPU, 1, 0, 1, 0u, 0u, 0u};
  CHECK(register_fault_backend(ctx, &vk_st) == FS_OK);
  CHECK(register_fault_backend(ctx, &tpu_st) == FS_OK);

  fs_dmabuf_t* a = nullptr;
  fs_dmabuf_t* b = nullptr;
  fs_dmabuf_t* c = nullptr;
  CHECK(fs_buffer_alloc(ctx, 64u, FS_DEV_GPU_VK, FS_BUF_ZERO_INIT, &a) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, 64u, FS_DEV_GPU_VK, FS_BUF_ZERO_INIT, &b) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, 64u, FS_DEV_GPU_VK, FS_BUF_ZERO_INIT, &c) == FS_OK);

  fs_op_desc_t op{};
  op.type          = FS_OP_GEMM;
  op.m_dim         = 2u;
  op.k_dim         = 2u;
  op.n_dim         = 2u;
  op.act_dtype     = FS_DTYPE_F32;
  op.weight_dtype  = FS_DTYPE_F32;
  op.route_flags   = FS_ROUTE_FORCE_DEVICE;
  op.preferred_dev = FS_DEV_TPU;
  op.input_a       = a;
  op.input_b       = b;
  op.output        = c;

  CHECK(fs_execute_op(ctx, &op, nullptr) == FS_ERR_DEVICE);
  CHECK(tpu_st.imports == 0u);
  CHECK(a->owner_dev == FS_DEV_GPU_VK);
  CHECK(c->owner_dev == FS_DEV_GPU_VK);

  /* Clear fault and execute on TPU -> succeeds, and signal fence fd is closed by executor. */
  tpu_st.fail_import = 0;
  CHECK(fs_execute_op(ctx, &op, nullptr) == FS_OK);
  CHECK(a->owner_dev == FS_DEV_TPU);
  CHECK(c->owner_dev == FS_DEV_TPU);
  CHECK(tpu_st.execs == 1u);

  fs_buffer_release(ctx, a);
  fs_buffer_release(ctx, b);
  fs_buffer_release(ctx, c);
  fs_context_destroy(ctx);
  CHECK(count_open_fds() == base_fds);
  std::printf("[PASS] test_partial_import_and_tiled_conflicts\n");
}

/* 3. Fence state machine, stale sequence rejection, and FD ownership conservation */
void test_fence_duplication_stale_and_error_guards(void) {
  const int base_fds = count_open_fds();

  fs_context_t* ctx = make_laguna_mock_ctx();
  if (!ctx) return;

  fs_dmabuf_t* buf = nullptr;
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_GPU_VK, FS_BUF_NO_POOL, &buf) == FS_OK);
  CHECK(buf != nullptr);
  if (!buf) {
    fs_context_destroy(ctx);
    return;
  }

  /* Errored fence must be rejected before ownership or generation changes. */
  fs_fence_t err_f = fs_fence_init(FS_DEV_GPU_VK);
  err_f.state      = FS_FENCE_ERROR;
  CHECK(fs_fence_signal(&err_f, -1) == FS_ERR_FENCE);
  CHECK(fs_fence_wait(&err_f, 100u) == FS_ERR_FENCE);
  CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_GPU_VK, FS_DEV_TPU, &err_f) == FS_ERR_FENCE);
  CHECK(buf->owner_dev == FS_DEV_GPU_VK);
  CHECK(buf->generation == 1u);

  /* Export a real/mock fence sequence and hand off GPU_VK -> TPU. */
  fs_fence_t exp_f{};
  CHECK(fs_buffer_export_sync_file(ctx, buf, FS_DMA_SYNC_RW, &exp_f) == FS_OK);
  CHECK(exp_f.state == FS_FENCE_SIGNALED);
  CHECK(exp_f.seq > 0u);
  /* Duplicate signal on already-signaled fence must fail closed. */
  CHECK(fs_fence_signal(&exp_f, -1) == FS_ERR_FENCE);

  fs_fence_t stale_copy = exp_f;
  CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_GPU_VK, FS_DEV_TPU, &exp_f) == FS_OK);
  CHECK(buf->owner_dev == FS_DEV_TPU);
  CHECK(buf->generation == 2u);
  fs_fence_close(&exp_f);

  /* Replaying the same fence sequence (stale_copy.seq <= last_fence.seq) must fail closed. */
  CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_TPU, FS_DEV_GPU_VK, &stale_copy) == FS_ERR_FENCE);
  CHECK(buf->owner_dev == FS_DEV_TPU);
  CHECK(buf->generation == 2u);

  /* Wrong-owner handoff & active-access-lock handoff must fail with FS_ERR_OWNERSHIP. */
  CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_GPU_VK, FS_DEV_CPU_NEON, nullptr) == FS_ERR_OWNERSHIP);
  CHECK(fs_buffer_acquire_access(ctx, buf, FS_DEV_TPU, buf->generation) == FS_OK);
  CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_TPU, FS_DEV_GPU_VK, nullptr) == FS_ERR_OWNERSHIP);
  CHECK(fs_buffer_acquire_access(ctx, buf, FS_DEV_GPU_VK, 0u) == FS_ERR_OWNERSHIP);
  CHECK(fs_buffer_release_access(ctx, buf, FS_DEV_TPU) == FS_OK);
  CHECK(fs_buffer_release_access(ctx, buf, FS_DEV_TPU) == FS_ERR_OWNERSHIP);

  /* Stale generation pin rejected cleanly. */
  CHECK(fs_buffer_acquire_access(ctx, buf, FS_DEV_TPU, 1u) == FS_ERR_OWNERSHIP);

  fs_buffer_release(ctx, buf);
  fs_context_destroy(ctx);
  CHECK(count_open_fds() == base_fds);
  std::printf("[PASS] test_fence_duplication_stale_and_error_guards\n");
}

/* 4. Pool reuse must close attached sync_file FD and reset last_fence metadata */
void test_pool_reuse_resets_fence_and_closes_fd(void) {
  const int base_fds = count_open_fds();

  fs_context_t* ctx = make_laguna_mock_ctx();
  if (!ctx) return;

  fs_dmabuf_t* buf1 = nullptr;
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_GPU_VK, 0u, &buf1) == FS_OK);
  CHECK(buf1 != nullptr);
  if (!buf1) {
    fs_context_destroy(ctx);
    return;
  }

  /* Attach a high-sequence fence + open pipe FD to buf1 before pooling. */
  int p[2] = {-1, -1};
  make_ready_pipe_fd(p);
  fs_fence_t f_hi = fs_fence_init(FS_DEV_GPU_VK);
  f_hi.seq        = 100u;
  CHECK(fs_fence_signal(&f_hi, p[0]) == FS_OK);
  CHECK(fs_buffer_handoff(ctx, buf1, FS_DEV_GPU_VK, FS_DEV_TPU, &f_hi) == FS_OK);
  const int dup_fd = buf1->sync_file_fd;
  CHECK(dup_fd >= 0 && fd_is_open(dup_fd));
  fs_fence_close(&f_hi);
  if (p[1] >= 0) close(p[1]);

  /* Release buf1 to pool: attached dup_fd must close immediately upon entering pool. */
  fs_buffer_release(ctx, buf1);
  CHECK(!fd_is_open(dup_fd));

  size_t pooled_cnt = 0u;
  uint64_t hits = 0u, misses = 0u;
  CHECK(fs_buffer_pool_stats(ctx, nullptr, &pooled_cnt, &hits, &misses) == FS_OK);
  CHECK(pooled_cnt == 1u);

  /* Pop from pool: new allocation must have clean sync_file_fd == -1 and accept seq == 1. */
  fs_dmabuf_t* buf2 = nullptr;
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_TPU, 0u, &buf2) == FS_OK);
  CHECK(buf2 != nullptr);
  CHECK(fs_buffer_pool_stats(ctx, nullptr, &pooled_cnt, &hits, &misses) == FS_OK);
  CHECK(pooled_cnt == 0u && hits >= 1u);
  if (buf2) {
    CHECK(buf2->sync_file_fd == -1);
    CHECK(buf2->generation == 1u);
    fs_fence_t f_low = fs_fence_init(FS_DEV_TPU);
    f_low.seq        = 1u;
    CHECK(fs_fence_signal(&f_low, -1) == FS_OK);
    CHECK(fs_buffer_handoff(ctx, buf2, FS_DEV_TPU, FS_DEV_GPU_VK, &f_low) == FS_OK);
    fs_buffer_release(ctx, buf2);
  }

  fs_context_destroy(ctx);
  CHECK(count_open_fds() == base_fds);
  std::printf("[PASS] test_pool_reuse_resets_fence_and_closes_fd\n");
}

/* 5. Delayed completion, cancellation quarantine, & exactly-once retirement */
void test_delayed_completion_and_cancel_quarantine(void) {
  const int base_fds = count_open_fds();

  fs_context_t* ctx = make_laguna_mock_ctx();
  if (!ctx) return;

  fs_iova_pool_config_t pcfg = fs_iova_pool_config_default();
  pcfg.slot_count            = 2u;
  pcfg.slot_bytes            = 8192u;
  pcfg.initial_owner         = FS_DEV_GPU_VK;
  pcfg.pin_dev_mask          = (1u << FS_DEV_GPU_VK) | (1u << FS_DEV_TPU);
  pcfg.coherency_policy      = FS_COHERENCY_POLICY_DEVICE_ONLY;

  fs_iova_pool_t* pool = nullptr;
  CHECK(fs_iova_pool_create(ctx, &pcfg, &pool) == FS_OK);
  CHECK(pool != nullptr);
  if (!pool) {
    fs_context_destroy(ctx);
    return;
  }

  fs_iova_submission_t sub_tpu{};
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_TPU, &sub_tpu) == FS_OK);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_INFLIGHT);

  /* Cancel does NOT retire physical hardware work; slot enters CANCELED_DRAINING. */
  CHECK(fs_iova_pool_cancel(pool, &sub_tpu) == FS_OK);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_CANCELED_DRAINING);
  /* Idempotent cancel stays CANCELED_DRAINING. */
  CHECK(fs_iova_pool_cancel(pool, &sub_tpu) == FS_OK);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_CANCELED_DRAINING);

  /* Premature reuse, unpin, buffer release, and pool destroy must fail closed. */
  fs_iova_submission_t bad_sub{};
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_GPU_VK, &bad_sub) == FS_ERR_BUSY);
  CHECK(fs_iova_pool_unpin_slot(pool, 0u) == FS_ERR_BUSY);
  CHECK(fs_iova_pool_destroy(pool) == FS_ERR_BUSY);
  fs_dmabuf_t* slot0_buf = fs_iova_pool_slot_buffer(pool, 0u);
  CHECK(slot0_buf != nullptr);
  if (slot0_buf) {
    /* Refusing release while iova_inflight_count > 0 keeps slot0_buf alive. */
    fs_buffer_release(ctx, slot0_buf);
    CHECK(slot0_buf->refcount == 1u);
  }

  /* Delayed completion arrives: Linux polls real sync_file/pipe fd; host mock passes -1. */
  int p[2] = {-1, -1};
  make_ready_pipe_fd(p);
  fs_iova_submission_t dup_sub = sub_tpu;
#ifdef __linux__
  CHECK(fs_iova_pool_signal_fence(pool, &sub_tpu, p[0], FS_OK) == FS_OK);
#else
  CHECK(fs_iova_pool_signal_fence(pool, &sub_tpu, -1, FS_OK) == FS_OK);
#endif
  CHECK(sub_tpu.token_id == 0u);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_IDLE);
  close_pipe_pair(p);

  /* Duplicate retirement must fail with FS_ERR_OWNERSHIP (exactly-once terminal outcome). */
  CHECK(fs_iova_pool_signal_fence(pool, &dup_sub, -1, FS_OK) == FS_ERR_OWNERSHIP);
  CHECK(fs_iova_pool_cancel(pool, &dup_sub) == FS_ERR_OWNERSHIP);

  /* Competing consumer GPU_VK can now safely reuse slot 0 with higher generation. */
  fs_iova_submission_t sub_vk{};
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_GPU_VK, &sub_vk) == FS_OK);
  CHECK(sub_vk.generation > dup_sub.generation);
  CHECK(fs_iova_pool_signal_fence(pool, &sub_vk, -1, FS_OK) == FS_OK);

  fs_iova_pool_stats_t stats{};
  CHECK(fs_iova_pool_get_stats(pool, &stats) == FS_OK);
  CHECK(stats.canceled_pending_drains == 1u);
  CHECK(stats.completed_drains == 2u);
  CHECK(stats.premature_reuse_rejections == 1u);
  CHECK(stats.stale_completion_rejections == 2u);

  CHECK(fs_iova_pool_destroy(pool) == FS_OK);
  fs_context_destroy(ctx);
  CHECK(count_open_fds() == base_fds);
  std::printf("[PASS] test_delayed_completion_and_cancel_quarantine\n");
}

/* 6. Backend fallback (hw -> mock fallback / offline) & strict fail-closed */
void test_backend_fallback_and_strict_fail_closed(void) {
  const int base_fds = count_open_fds();

  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 0;
  cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;
  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);
  if (!ctx) return;

  /* Strict fail-closed with allow_mock_fallback = 0 */
  fs_vulkan_dmabuf_config_t vk_strict = fs_vulkan_dmabuf_config_default();
  vk_strict.loader_path               = "/nonexistent/libvulkan_fault.so";
  vk_strict.allow_mock_fallback       = 0;
  CHECK(fs_backend_register_vulkan_dmabuf(ctx, &vk_strict) == FS_ERR_NO_BACKEND);

  fs_freetpu_config_t ft_strict = fs_freetpu_config_default();
  ft_strict.device_path         = "/nonexistent/edgetpu_fault";
  ft_strict.allow_mock_fallback = 0;
  CHECK(fs_backend_register_freetpu(ctx, &ft_strict) == FS_ERR_NO_BACKEND);

  /* Fallback-enabled registration succeeds and executes degraded when TPU goes offline. */
  fs_vulkan_dmabuf_config_t vk_fb = fs_vulkan_dmabuf_config_default();
  vk_fb.loader_path               = "/nonexistent/libvulkan_fault.so";
  vk_fb.allow_mock_fallback       = 1;
  CHECK(fs_backend_register_vulkan_dmabuf(ctx, &vk_fb) == FS_OK);

  fs_freetpu_config_t ft_fb = fs_freetpu_config_default();
  ft_fb.device_path         = "/nonexistent/edgetpu_fault";
  ft_fb.allow_mock_fallback = 1;
  CHECK(fs_backend_register_freetpu(ctx, &ft_fb) == FS_OK);

  CHECK(fs_context_set_device_enabled(ctx, FS_DEV_TPU, 0) == FS_OK);

  fs_dmabuf_t* a = nullptr;
  fs_dmabuf_t* b = nullptr;
  fs_dmabuf_t* c = nullptr;
  CHECK(fs_buffer_alloc(ctx, 64u * sizeof(float), FS_DEV_TPU, FS_BUF_ZERO_INIT, &a) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, 16u * 64u * sizeof(int8_t), FS_DEV_TPU, FS_BUF_ZERO_INIT, &b) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, 16u * sizeof(float), FS_DEV_TPU, FS_BUF_ZERO_INIT, &c) == FS_OK);

  fs_op_desc_t op{};
  op.type         = FS_OP_DECODE_GEMV;
  op.phase        = FS_PHASE_DECODE;
  op.m_dim        = 1u;
  op.k_dim        = 64u;
  op.n_dim        = 16u;
  op.act_dtype    = FS_DTYPE_F32;
  op.weight_dtype = FS_DTYPE_I8;
  op.input_a      = a;
  op.input_b      = b;
  op.output       = c;

  fs_plan_t* plan = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &plan) == FS_OK);
  CHECK(plan != nullptr);
  if (plan) {
    CHECK(plan->steps[0].assigned_dev == FS_DEV_GPU_VK);
    CHECK(plan->steps[0].degraded == 1);
    CHECK(fs_execute_plan(ctx, plan, &op, 1u) == FS_OK);
    fs_plan_destroy(plan);
  }

  fs_buffer_release(ctx, a);
  fs_buffer_release(ctx, b);
  fs_buffer_release(ctx, c);
  fs_context_destroy(ctx);
  CHECK(count_open_fds() == base_fds);
  std::printf("[PASS] test_backend_fallback_and_strict_fail_closed\n");
}

/* 7. Competing consumers (GPU_VK & TPU) concurrent stress + balanced teardown */
void test_competing_consumers_concurrent_teardown(void) {
  const int base_fds = count_open_fds();

  fs_context_t* ctx = make_laguna_mock_ctx();
  if (!ctx) return;

  fs_vulkan_dmabuf_config_t vk_cfg = fs_vulkan_dmabuf_config_default();
  vk_cfg.allow_mock_fallback       = 1;
  CHECK(fs_backend_register_vulkan_dmabuf(ctx, &vk_cfg) == FS_OK);

  fs_freetpu_config_t ft_cfg = fs_freetpu_config_default();
  ft_cfg.allow_mock_fallback = 1;
  CHECK(fs_backend_register_freetpu(ctx, &ft_cfg) == FS_OK);

  fs_iova_pool_config_t pcfg = fs_iova_pool_config_default();
  pcfg.slot_count            = 4u;
  pcfg.slot_bytes            = 4096u;
  pcfg.initial_owner         = FS_DEV_GPU_VK;
  pcfg.pin_dev_mask          = (1u << FS_DEV_GPU_VK) | (1u << FS_DEV_TPU);
  pcfg.coherency_policy      = FS_COHERENCY_POLICY_DEVICE_ONLY;

  fs_iova_pool_t* pool = nullptr;
  CHECK(fs_iova_pool_create(ctx, &pcfg, &pool) == FS_OK);
  if (!pool) {
    fs_context_destroy(ctx);
    return;
  }

  std::atomic<uint64_t> vk_done{0};
  std::atomic<uint64_t> tpu_done{0};
  std::atomic<int>      thread_errs{0};

  auto worker = [&](fs_dev_t dev, uint32_t base_slot, std::atomic<uint64_t>* done_counter) {
    for (int iter = 0; iter < 50; ++iter) {
      const uint32_t       slot = base_slot + static_cast<uint32_t>(iter & 1);
      fs_iova_submission_t sub{};
      if (fs_iova_pool_submit(pool, slot, dev, &sub) != FS_OK) {
        thread_errs.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      if ((iter % 5) == 0) {
        if (fs_iova_pool_cancel(pool, &sub) != FS_OK) {
          thread_errs.fetch_add(1, std::memory_order_relaxed);
          return;
        }
      }
      if (fs_iova_pool_signal_fence(pool, &sub, -1, FS_OK) != FS_OK) {
        thread_errs.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      done_counter->fetch_add(1, std::memory_order_relaxed);
    }
  };

  /* Also race retain/release + handoff on a separate shared buffer across threads. */
  fs_dmabuf_t* shared_buf = nullptr;
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_GPU_VK, FS_BUF_NO_POOL, &shared_buf) == FS_OK);
  CHECK(shared_buf != nullptr);

  auto ref_worker = [&]() {
    if (!shared_buf) return;
    for (int i = 0; i < 40; ++i) {
      if (fs_buffer_retain(ctx, shared_buf) != FS_OK) {
        thread_errs.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      fs_fence_t f = fs_fence_init(FS_DEV_GPU_VK);
      (void)fs_buffer_handoff(ctx, shared_buf, FS_DEV_GPU_VK, FS_DEV_TPU, &f);
      fs_fence_close(&f);
      fs_buffer_release(ctx, shared_buf);
    }
  };

  std::thread t1(worker, FS_DEV_GPU_VK, 0u, &vk_done);
  std::thread t2(worker, FS_DEV_TPU, 2u, &tpu_done);
  std::thread t3(ref_worker);
  std::thread t4(ref_worker);
  t1.join();
  t2.join();
  t3.join();
  t4.join();

  CHECK(thread_errs.load() == 0);
  CHECK(vk_done.load() == 50u);
  CHECK(tpu_done.load() == 50u);
  if (shared_buf) {
    CHECK(shared_buf->refcount == 1u);
    fs_buffer_release(ctx, shared_buf);
  }

  fs_iova_pool_stats_t stats{};
  CHECK(fs_iova_pool_get_stats(pool, &stats) == FS_OK);
  CHECK(stats.total_submissions == 100u);
  CHECK(stats.completed_drains == 100u);
  CHECK(stats.canceled_pending_drains == 20u);
  CHECK(stats.inflight_slots == 0u);
  CHECK(stats.canceled_draining_slots == 0u);

  CHECK(fs_iova_pool_destroy(pool) == FS_OK);
  fs_context_destroy(ctx);
  CHECK(count_open_fds() == base_fds);
  std::printf("[PASS] test_competing_consumers_concurrent_teardown\n");
}

int begin_tla_trace_if_enabled(const char* filename) {
#if defined(FS_ENABLE_TLA_TRACE) && FS_ENABLE_TLA_TRACE
  const char* trace_dir = std::getenv("FS_TLA_TRACE_DIR");
  if (!trace_dir || trace_dir[0] == '\0') {
    return 0;
  }
  char trace_path[512];
  std::snprintf(trace_path, sizeof(trace_path), "%s/%s", trace_dir, filename);
  return fs_tla_trace_begin(trace_path);
#else
  (void)filename;
  return 0;
#endif
}

/* 8. Opt-in debug trace conformance: IOVA pool submit -> cancel -> drain -> teardown */
void test_tla_trace_conformance_iova_cancel(void) {
  const int base_fds = count_open_fds();
  CHECK(begin_tla_trace_if_enabled("trace_iova_cancel.jsonl") == 0);

  fs_context_t* ctx = make_laguna_mock_ctx();
  if (!ctx) {
    fs_tla_trace_end();
    return;
  }

  fault_backend_state vk_st{FS_DEV_GPU_VK, 0, 0, 0, 0u, 0u, 0u};
  fault_backend_state tpu_st{FS_DEV_TPU, 0, 0, 0, 0u, 0u, 0u};
  CHECK(register_fault_backend(ctx, &vk_st) == FS_OK);
  CHECK(register_fault_backend(ctx, &tpu_st) == FS_OK);

  fs_iova_pool_config_t pcfg = fs_iova_pool_config_default();
  pcfg.slot_count            = 1u;
  pcfg.slot_bytes            = 4096u;
  pcfg.initial_owner         = FS_DEV_CPU_NEON;
  pcfg.pin_dev_mask          = (1u << FS_DEV_GPU_VK) | (1u << FS_DEV_TPU);
  pcfg.coherency_policy      = FS_COHERENCY_POLICY_DEFAULT;

  fs_iova_pool_t* pool = nullptr;
  CHECK(fs_iova_pool_create(ctx, &pcfg, &pool) == FS_OK);
  if (pool) {
    fs_iova_submission_t sub{};
    CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_GPU_VK, &sub) == FS_OK);
    CHECK(fs_iova_pool_cancel(pool, &sub) == FS_OK);
    CHECK(fs_iova_pool_signal_fence(pool, &sub, -1, FS_OK) == FS_OK);
    CHECK(fs_iova_pool_destroy(pool) == FS_OK);
  }

  fs_context_destroy(ctx);
  fs_tla_trace_end();
  CHECK(count_open_fds() == base_fds);
  std::printf("[PASS] test_tla_trace_conformance_iova_cancel\n");
}

/* 9. Opt-in debug trace conformance: handoff rollback -> commit -> pool reuse -> teardown */
void test_tla_trace_conformance_handoff_rollback_pool(void) {
  const int base_fds = count_open_fds();
  CHECK(begin_tla_trace_if_enabled("trace_handoff_rollback_pool.jsonl") == 0);

  fs_context_t* ctx = make_laguna_mock_ctx();
  if (!ctx) {
    fs_tla_trace_end();
    return;
  }

  fault_backend_state vk_st{FS_DEV_GPU_VK, 1, 0, 0, 0u, 0u, 0u};
  fault_backend_state tpu_st{FS_DEV_TPU, 0, 0, 0, 0u, 0u, 0u};
  CHECK(register_fault_backend(ctx, &vk_st) == FS_OK);
  CHECK(register_fault_backend(ctx, &tpu_st) == FS_OK);

  fs_dmabuf_t* buf = nullptr;
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_CPU_NEON, 0u, &buf) == FS_OK);
  if (buf) {
    CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_CPU_NEON, FS_DEV_GPU_VK, nullptr) == FS_ERR_DEVICE);
    vk_st.fail_import = 0;
    CHECK(fs_buffer_handoff(ctx, buf, FS_DEV_CPU_NEON, FS_DEV_GPU_VK, nullptr) == FS_OK);
    fs_buffer_release(ctx, buf);

    fs_dmabuf_t* buf2 = nullptr;
    CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_CPU_NEON, 0u, &buf2) == FS_OK);
    if (buf2) {
      fs_buffer_release(ctx, buf2);
    }
  }

  fs_context_destroy(ctx);
  fs_tla_trace_end();
  CHECK(count_open_fds() == base_fds);
  std::printf("[PASS] test_tla_trace_conformance_handoff_rollback_pool\n");
}

} /* namespace */

int main(void) {
  test_failed_import_rollback_sync_fd_safety();
  test_partial_import_and_tiled_conflicts();
  test_fence_duplication_stale_and_error_guards();
  test_pool_reuse_resets_fence_and_closes_fd();
  test_delayed_completion_and_cancel_quarantine();
  test_backend_fallback_and_strict_fail_closed();
  test_competing_consumers_concurrent_teardown();
  test_tla_trace_conformance_iova_cancel();
  test_tla_trace_conformance_handoff_rollback_pool();

  if (g_fails != 0) {
    std::fprintf(stderr, "FAILED %d checks\n", g_fails);
    return 1;
  }
  std::printf("All 9 DMA-BUF/fence lifecycle fault-injection suites PASSED.\n");
  return 0;
}
