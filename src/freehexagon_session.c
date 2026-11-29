/*
 * freehexagon_session - host-mock dual-HTP session scaffold.
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#define _POSIX_C_SOURCE 200809L

#include "freehexagon.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct fh_session {
  pthread_mutex_t lock; /* guards all mutable state below */
  fh_session_config_t cfg;
  fh_probe_t probe;
  fh_backend_ops_t backend;
  int has_backend;
  fh_buf_reg_t bufs[FH_MAX_REGISTERED_BUFS];
  /* DSP vaddrs live in a parallel array so fh_buf_reg_t stays stable. */
  uint64_t dsp_vaddrs[FH_MAX_REGISTERED_BUFS];
  uint8_t mapped[FH_MAX_REGISTERED_BUFS];
  uint32_t nbufs;
  fh_session_degradation_t deg;
  uint64_t next_reg_id;
  uint64_t next_job_id;
  fh_job_t *queue; /* ring of cfg.queue_depth jobs */
  uint32_t q_head, q_count;
  fh_telemetry_t tel;
};

static int is_pow2_size(size_t v) { return v != 0 && (v & (v - 1u)) == 0; }

static void fill_probe(int mock_mode, uint32_t enable_mask, fh_probe_t *out) {
  static const char *names[FH_HTP_COUNT] = {"CDSP0", "CDSP1"};
  memset(out, 0, sizeof(*out));
  out->struct_size = (uint32_t)sizeof(*out);
  out->profile_value = FH_PROFILE_QCOM_IQ9075_VALUE;
  out->unified_ram_bytes = FH_QCOM_IQ9075_RAM_BYTES;
  out->is_mock = mock_mode ? 1 : 0;
  out->htp_count = FH_HTP_COUNT;
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    fh_htp_info_t *h = &out->htps[i];
    h->id = (fh_htp_id_t)i;
    h->available = (enable_mask == 0 || (enable_mask & (1u << i))) ? 1 : 0;
    h->caps = FH_CAP_HVX_128B | FH_CAP_VLUT4 | FH_CAP_UNSIGNED_PD | FH_CAP_DMABUF_FD |
              FH_CAP_INLINE_ECC | (mock_mode ? (uint32_t)FH_CAP_MOCK : 0u);
    (void)snprintf(h->name, sizeof(h->name), "%s", names[i]);
    h->hvx_vector_bytes = FH_HVX_VECTOR_BYTES;
    h->sram_kb = FH_HTP_SRAM_KB;
    h->max_inflight = FH_HTP_MAX_INFLIGHT;
    h->peak_tops_int8 = FH_HTP_PEAK_TOPS_INT8;
    h->launch_overhead_us = 7.0f;
  }
}

fs_status_t fh_probe(int mock_mode, fh_probe_t *out) {
  if (!out) return FS_ERR_INVALID_ARG;
  fill_probe(mock_mode, 0u, out);
  return FS_OK;
}

fh_session_config_t fh_session_config_default(void) {
  fh_session_config_t c;
  memset(&c, 0, sizeof(c));
  c.struct_size = (uint32_t)sizeof(c);
  c.mock_mode = 1;
  c.pd_type = FH_PD_UNSIGNED;
  c.queue_depth = FH_DEFAULT_QUEUE_DEPTH;
  c.enable_mask = 0u;
  return c;
}

fs_status_t fh_session_create(const fh_session_config_t *cfg, fh_session_t **out) {
  if (!cfg || !out) return FS_ERR_INVALID_ARG;
  *out = NULL;
  if (cfg->pd_type != FH_PD_UNSIGNED && cfg->pd_type != FH_PD_SIGNED)
    return FS_ERR_INVALID_ARG;
  uint32_t depth = cfg->queue_depth ? cfg->queue_depth : FH_DEFAULT_QUEUE_DEPTH;
  if (depth > FH_MAX_QUEUE_DEPTH) return FS_ERR_INVALID_ARG;
  if (cfg->enable_mask & ~((1u << FH_HTP_COUNT) - 1u)) return FS_ERR_INVALID_ARG;
  fh_session_t *s = (fh_session_t *)calloc(1u, sizeof(*s));
  if (!s) return FS_ERR_NO_MEMORY;
  s->queue = (fh_job_t *)calloc(depth, sizeof(fh_job_t));
  if (!s->queue) {
    free(s);
    return FS_ERR_NO_MEMORY;
  }
  {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    if (pthread_mutex_init(&s->lock, &attr) != 0) {
      pthread_mutexattr_destroy(&attr);
      free(s->queue);
      free(s);
      return FS_ERR_NO_MEMORY;
    }
    pthread_mutexattr_destroy(&attr);
  }
  s->cfg = *cfg;
  s->cfg.queue_depth = depth;
  s->next_reg_id = 1u;
  s->next_job_id = 1u;
  fill_probe(cfg->mock_mode, cfg->enable_mask, &s->probe);
  s->deg.struct_size = (uint32_t)sizeof(s->deg);
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    if (s->probe.htps[i].available) s->deg.active_htp_mask |= (1u << i);
    s->deg.effective_pd[i] = cfg->pd_type;
  }
  *out = s;
  return FS_OK;
}

void fh_session_destroy(fh_session_t *s) {
  if (!s) return;
  /* Destroy must not race with other calls, so unmap directly. */
  if (s->has_backend && s->backend.unmap_buf) {
    for (uint32_t i = 0; i < s->nbufs; i++) {
      if (s->mapped[i])
        s->backend.unmap_buf(s->backend.user_data, &s->bufs[i], s->dsp_vaddrs[i]);
    }
  }
  free(s->queue);
  pthread_mutex_destroy(&s->lock);
  free(s);
}

int fh_session_is_mock(const fh_session_t *s) { return (s && s->cfg.mock_mode) ? 1 : 0; }

fs_status_t fh_session_probe_info(const fh_session_t *s, fh_probe_t *out) {
  if (!s || !out) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock((pthread_mutex_t *)&s->lock);
  *out = s->probe;
  pthread_mutex_unlock((pthread_mutex_t *)&s->lock);
  return FS_OK;
}

fs_status_t fh_session_set_backend(fh_session_t *s, const fh_backend_ops_t *ops) {
  if (!s || !ops || !ops->exec) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&s->lock);
  s->backend = *ops;
  s->has_backend = 1;
  pthread_mutex_unlock(&s->lock);
  return FS_OK;
}

fs_status_t fh_session_register_buf(fh_session_t *s, int dmabuf_fd, void *host_ptr,
                                    size_t size, size_t align, fh_htp_id_t owner,
                                    fh_buf_reg_t *out) {
  if (!s || !out || size == 0u || dmabuf_fd < -1) return FS_ERR_INVALID_ARG;
  if (owner != FH_HTP_CDSP0 && owner != FH_HTP_CDSP1 && owner != FH_HTP_ANY)
    return FS_ERR_INVALID_ARG;
  if (align == 0u) align = 1u;
  if (!is_pow2_size(align)) return FS_ERR_INVALID_ARG;
  if (host_ptr && ((uintptr_t)host_ptr % align) != 0u) return FS_ERR_INVALID_ARG;
  if (dmabuf_fd < 0 && !host_ptr) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&s->lock);
  for (uint32_t i = 0; i < s->nbufs; i++) {
    const fh_buf_reg_t *b = &s->bufs[i];
    if (b->dmabuf_fd == dmabuf_fd && b->host_ptr == host_ptr && b->size == size) {
      pthread_mutex_unlock(&s->lock);
      return FS_ERR_OWNERSHIP;
    }
  }
  if (s->nbufs >= FH_MAX_REGISTERED_BUFS) {
    pthread_mutex_unlock(&s->lock);
    return FS_ERR_BUSY;
  }
  fh_buf_reg_t cand;
  memset(&cand, 0, sizeof(cand));
  cand.reg_id = s->next_reg_id;
  cand.dmabuf_fd = dmabuf_fd;
  cand.host_ptr = host_ptr;
  cand.size = size;
  cand.align = align;
  cand.owner = owner;
  /* Map into the DSP before committing; fail closed on error. The
   * map hook runs under the (recursive) session lock, like exec. */
  uint64_t dsp_vaddr = 0u;
  int needs_map = (s->has_backend && s->backend.map_buf && dmabuf_fd >= 0) ? 1 : 0;
  if (needs_map) {
    fs_status_t mst = s->backend.map_buf(s->backend.user_data, &cand, &dsp_vaddr);
    if (mst != FS_OK) {
      pthread_mutex_unlock(&s->lock);
      return mst;
    }
  }
  uint32_t idx = s->nbufs++;
  s->next_reg_id++;
  s->bufs[idx] = cand;
  s->dsp_vaddrs[idx] = dsp_vaddr;
  s->mapped[idx] = (uint8_t)needs_map;
  if (needs_map) s->deg.dmabuf_maps++;
  *out = cand;
  pthread_mutex_unlock(&s->lock);
  return FS_OK;
}

fs_status_t fh_session_unregister_buf(fh_session_t *s, uint64_t reg_id) {
  if (!s || reg_id == 0u) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&s->lock);
  for (uint32_t i = 0; i < s->nbufs; i++) {
    if (s->bufs[i].reg_id == reg_id) {
      if (s->mapped[i] && s->has_backend && s->backend.unmap_buf) {
        s->backend.unmap_buf(s->backend.user_data, &s->bufs[i], s->dsp_vaddrs[i]);
        s->deg.dmabuf_unmaps++;
      }
      uint32_t tail = s->nbufs - i - 1u;
      memmove(&s->bufs[i], &s->bufs[i + 1u], tail * sizeof(fh_buf_reg_t));
      memmove(&s->dsp_vaddrs[i], &s->dsp_vaddrs[i + 1u], tail * sizeof(uint64_t));
      memmove(&s->mapped[i], &s->mapped[i + 1u], tail * sizeof(uint8_t));
      s->nbufs--;
      pthread_mutex_unlock(&s->lock);
      return FS_OK;
    }
  }
  pthread_mutex_unlock(&s->lock);
  return FS_ERR_NOT_FOUND;
}

fs_status_t fh_session_register_fs_dmabuf(fh_session_t *s, const fs_dmabuf_t *buf,
                                          fh_htp_id_t owner, fh_buf_reg_t *out) {
  if (!s || !buf || !out || buf->size == 0u) return FS_ERR_INVALID_ARG;
  size_t align = buf->min_align ? buf->min_align : (size_t)FH_HVX_VECTOR_BYTES;
  if (align < (size_t)FH_HVX_VECTOR_BYTES || !is_pow2_size(align))
    return FS_ERR_INVALID_ARG;
  return fh_session_register_buf(s, buf->dmabuf_fd, buf->host_ptr, buf->size, align,
                                 owner, out);
}

fs_status_t fh_session_degradation(const fh_session_t *s, fh_session_degradation_t *out) {
  if (!s || !out) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock((pthread_mutex_t *)&s->lock);
  *out = s->deg;
  out->struct_size = (uint32_t)sizeof(*out);
  pthread_mutex_unlock((pthread_mutex_t *)&s->lock);
  return FS_OK;
}

static uint64_t u64_max(uint64_t a, uint64_t b) { return a > b ? a : b; }

fs_status_t fh_session_update_runtime(fh_session_t *s, const fh_probe_t *probe,
                                      const fh_session_degradation_t *deg) {
  if (!s || (!probe && !deg)) return FS_ERR_INVALID_ARG;
  if (deg) {
    if (deg->active_htp_mask & ~((1u << FH_HTP_COUNT) - 1u)) return FS_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
      if (deg->effective_pd[i] != FH_PD_UNSIGNED && deg->effective_pd[i] != FH_PD_SIGNED)
        return FS_ERR_INVALID_ARG;
    }
  }
  pthread_mutex_lock(&s->lock);
  if (probe) s->probe = *probe;
  if (deg) {
    s->deg.degrade_flags |= deg->degrade_flags;
    if (deg->active_htp_mask != 0u) s->deg.active_htp_mask = deg->active_htp_mask;
    for (uint32_t i = 0; i < FH_HTP_COUNT; i++) s->deg.effective_pd[i] = deg->effective_pd[i];
    s->deg.single_htp_dispatches =
        u64_max(s->deg.single_htp_dispatches, deg->single_htp_dispatches);
    s->deg.dual_htp_sharded_dispatches =
        u64_max(s->deg.dual_htp_sharded_dispatches, deg->dual_htp_sharded_dispatches);
    s->deg.signed_pd_fallbacks =
        u64_max(s->deg.signed_pd_fallbacks, deg->signed_pd_fallbacks);
    s->deg.host_fallback_dispatches =
        u64_max(s->deg.host_fallback_dispatches, deg->host_fallback_dispatches);
    s->deg.dmabuf_maps = u64_max(s->deg.dmabuf_maps, deg->dmabuf_maps);
    s->deg.dmabuf_unmaps = u64_max(s->deg.dmabuf_unmaps, deg->dmabuf_unmaps);
    if (deg->diag[0] != '\0') {
      memcpy(s->deg.diag, deg->diag, sizeof(s->deg.diag));
      s->deg.diag[sizeof(s->deg.diag) - 1u] = '\0';
    }
  }
  pthread_mutex_unlock(&s->lock);
  return FS_OK;
}

fs_status_t fh_session_record_dispatch(fh_session_t *s, int sharded_dual,
                                       int degraded_single, int host_fallback) {
  if (!s) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&s->lock);
  if (sharded_dual) s->deg.dual_htp_sharded_dispatches++;
  if (degraded_single) {
    s->deg.single_htp_dispatches++;
    s->deg.degrade_flags |= (uint32_t)FH_DEGRADE_SINGLE_HTP;
  }
  if (host_fallback) {
    s->deg.host_fallback_dispatches++;
    s->deg.degrade_flags |= (uint32_t)FH_DEGRADE_HOST_FALLBACK;
  }
  pthread_mutex_unlock(&s->lock);
  return FS_OK;
}

fs_status_t fh_session_find_buf(const fh_session_t *s, uint64_t reg_id, fh_buf_reg_t *out) {
  if (!s || !out || reg_id == 0u) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock((pthread_mutex_t *)&s->lock);
  for (uint32_t i = 0; i < s->nbufs; i++)
    if (s->bufs[i].reg_id == reg_id) {
      *out = s->bufs[i];
      pthread_mutex_unlock((pthread_mutex_t *)&s->lock);
      return FS_OK;
    }
  pthread_mutex_unlock((pthread_mutex_t *)&s->lock);
  return FS_ERR_NOT_FOUND;
}

static fh_htp_id_t pick_htp(const fh_session_t *s, fh_job_t *job) {
  if (job->target == FH_HTP_CDSP0 || job->target == FH_HTP_CDSP1) return job->target;
  uint64_t c0 = s->tel.per_htp_completed[0], c1 = s->tel.per_htp_completed[1];
  fh_htp_id_t pref = (c0 <= c1) ? FH_HTP_CDSP0 : FH_HTP_CDSP1;
  if (!s->probe.htps[pref].available) pref = (fh_htp_id_t)(1u - (uint32_t)pref);
  return pref;
}

static fs_status_t exec_one(fh_session_t *s, fh_job_t *job) {
  fh_htp_id_t htp = pick_htp(s, job);
  if (!s->probe.htps[htp].available) return FS_ERR_DEVICE;
  fs_status_t st;
  if (s->has_backend) {
    st = s->backend.exec(s->backend.user_data, htp, job);
  } else if (job->kind == FH_JOB_NOP) {
    st = FS_OK;
  } else {
    st = FS_ERR_UNSUPPORTED; /* no backend installed for this kind */
  }
  job->target = htp;
  job->status = st;
  job->state = (st == FS_OK) ? FH_JOB_DONE : FH_JOB_ERROR;
  job->mock_exec_us = 7u;
  s->tel.mock_exec_us_total += job->mock_exec_us;
  if (st == FS_OK) {
    s->tel.completed++;
    s->tel.per_htp_completed[htp]++;
  } else {
    s->tel.failed++;
  }
  return st;
}

fs_status_t fh_session_submit(fh_session_t *s, fh_job_t *job) {
  if (!s || !job) return FS_ERR_INVALID_ARG;
  if (job->kind != FH_JOB_NOP && job->kind != FH_JOB_VLUT_GEMV) return FS_ERR_INVALID_ARG;
  if (job->target != FH_HTP_CDSP0 && job->target != FH_HTP_CDSP1 && job->target != FH_HTP_ANY)
    return FS_ERR_INVALID_ARG;
  if (job->kind == FH_JOB_VLUT_GEMV && !job->payload) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&s->lock);
  if (s->q_count >= s->cfg.queue_depth) {
    s->tel.queue_full_rejects++;
    pthread_mutex_unlock(&s->lock);
    return FS_ERR_BUSY;
  }
  job->job_id = s->next_job_id++;
  job->state = FH_JOB_QUEUED;
  job->status = FS_OK;
  job->mock_exec_us = 0u;
  uint32_t tail = (s->q_head + s->q_count) % s->cfg.queue_depth;
  s->queue[tail] = *job; /* queued copy; submit_sync reflects results back */
  s->q_count++;
  s->tel.submitted++;
  pthread_mutex_unlock(&s->lock);
  return FS_OK;
}

fs_status_t fh_session_drain(fh_session_t *s, uint32_t *out_executed) {
  if (!s) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&s->lock);
  uint32_t n = 0;
  fs_status_t first_err = FS_OK;
  while (s->q_count > 0u) {
    fh_job_t job = s->queue[s->q_head];
    s->q_head = (s->q_head + 1u) % s->cfg.queue_depth;
    s->q_count--;
    fs_status_t st = exec_one(s, &job);
    if (st != FS_OK && first_err == FS_OK) first_err = st;
    n++;
  }
  pthread_mutex_unlock(&s->lock);
  if (out_executed) *out_executed = n;
  return first_err;
}

fs_status_t fh_session_submit_sync(fh_session_t *s, fh_job_t *job) {
  if (!s || !job) return FS_ERR_INVALID_ARG;
  /* The whole submit+drain of this job is atomic w.r.t. other
   * sessions API calls on this session (recursive lock lets the
   * submit below re-enter on the same thread). The backend exec
   * runs under the lock, so it may itself re-enter the session on
   * the calling thread but must never block on another thread
   * calling into this session. */
  pthread_mutex_lock(&s->lock);
  fs_status_t st = fh_session_submit(s, job);
  if (st != FS_OK) {
    pthread_mutex_unlock(&s->lock);
    return st;
  }
  /* Execute this job in FIFO order (draining earlier jobs first). */
  uint64_t want = job->job_id;
  fs_status_t result = FS_ERR_NOT_FOUND;
  while (s->q_count > 0u) {
    fh_job_t q = s->queue[s->q_head];
    s->q_head = (s->q_head + 1u) % s->cfg.queue_depth;
    s->q_count--;
    fs_status_t est = exec_one(s, &q);
    if (q.job_id == want) {
      *job = q;
      result = est;
      break;
    }
  }
  pthread_mutex_unlock(&s->lock);
  return result;
}

fs_status_t fh_session_pending(const fh_session_t *s, uint32_t *out_pending) {
  if (!s || !out_pending) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock((pthread_mutex_t *)&s->lock);
  *out_pending = s->q_count;
  pthread_mutex_unlock((pthread_mutex_t *)&s->lock);
  return FS_OK;
}

fs_status_t fh_session_telemetry(const fh_session_t *s, fh_telemetry_t *out) {
  if (!s || !out) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock((pthread_mutex_t *)&s->lock);
  *out = s->tel;
  out->registered_bufs = s->nbufs;
  pthread_mutex_unlock((pthread_mutex_t *)&s->lock);
  return FS_OK;
}

const char *fh_htp_name(fh_htp_id_t id) {
  switch (id) {
    case FH_HTP_CDSP0: return "CDSP0";
    case FH_HTP_CDSP1: return "CDSP1";
    case FH_HTP_ANY: return "ANY";
  }
  return "UNKNOWN";
}

const char *fh_pd_name(fh_pd_type_t pd) {
  return pd == FH_PD_UNSIGNED ? "UNSIGNED_PD" : (pd == FH_PD_SIGNED ? "SIGNED_PD" : "UNKNOWN");
}

void fh_shard_rows(uint32_t n_rows, uint32_t out_begin[FH_HTP_COUNT],
                   uint32_t out_end[FH_HTP_COUNT]) {
  /* ceil(n/2) without the +1 overflow when n == UINT32_MAX. */
  uint32_t half = n_rows / 2u + (n_rows % 2u);
  if (out_begin) {
    out_begin[0] = 0u;
    out_begin[1] = half;
  }
  if (out_end) {
    out_end[0] = half;
    out_end[1] = n_rows;
  }
}
