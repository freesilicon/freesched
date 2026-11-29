/*
 * Hermetic mock-ioctl tests: FreeHexagon FastRPC live transport.
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Deterministic C11 suite over an injectable FastRPC syscall mock.
 * Covers the UAPI ABI, dual-HTP happy path, single-HTP and
 * signed-PD degradation, legacy ENOTTY fallbacks, the fs_dmabuf
 * zero-copy bridge, EINTR/error injection, and concurrent sharded
 * dispatch. No device nodes are touched; runs identically anywhere.
 */
#define _POSIX_C_SOURCE 200809L

#include "freehexagon_fastrpc.h"
#include "freehexagon_vlut.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(fh_fastrpc_alloc_dma_buf_t) == 16u, "alloc_dma_buf 16 B");
_Static_assert(sizeof(fh_fastrpc_invoke_args_t) == 24u, "invoke_args 24 B");
_Static_assert(sizeof(fh_fastrpc_invoke_t) == 16u, "invoke 16 B");
_Static_assert(sizeof(fh_fastrpc_invoke2_t) == 16u, "invoke2 16 B");
_Static_assert(sizeof(fh_fastrpc_init_create_t) == 24u, "init_create 24 B");
_Static_assert(sizeof(fh_fastrpc_req_mmap_t) == 32u, "req_mmap 32 B");
_Static_assert(sizeof(fh_fastrpc_req_munmap_t) == 16u, "req_munmap 16 B");
_Static_assert(sizeof(fh_fastrpc_mem_map_t) == 64u, "mem_map 64 B");
_Static_assert(sizeof(fh_fastrpc_mem_unmap_t) == 48u, "mem_unmap 48 B");
_Static_assert(sizeof(fh_fastrpc_capability_t) == 28u, "capability 28 B");
_Static_assert(FH_FASTRPC_SCALARS(2u, 3u, 1u) == 0x02030100u, "scalars encoding");
_Static_assert(FH_FASTRPC_SCALARS(1u, 0x1FFu, 0u) == 0x01FF0000u, "scalars mask in_bufs");

static int g_fail = 0;
#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      g_fail++;                                                         \
      return;                                                           \
    }                                                                   \
  } while (0)

/* ---------- mock FastRPC kernel ---------- */
typedef struct mock_kernel {
  pthread_mutex_t lock;
  /* scenario knobs (0 = success) */
  int fail_cdsp1_enoent;
  int fail_cdsp0_default_enoent; /* numbered node absent, alt present */
  uint32_t unsigned_supported;
  int init_create_errno;
  int getinfo_errno;
  int memmap_errno;
  int invoke_errno;
  int invoke2_errno;
  unsigned long eintr_req;
  int eintr_times;
  /* bookkeeping */
  int next_fd;
  int live_fds;
  uint32_t next_vaddr;
  uint32_t last_init_create_attrs;
  uint64_t total_ioctls;
  uint64_t n_getinfo, n_init_create, n_init_attach, n_mem_map, n_mmap;
  uint64_t n_mem_unmap, n_munmap, n_invoke, n_invoke2;
} mock_kernel_t;

static void mock_init(mock_kernel_t *m, fh_fastrpc_syscalls_t *sc);

static int mock_open(void *ud, const char *path, int flags) {
  mock_kernel_t *m = (mock_kernel_t *)ud;
  (void)flags;
  pthread_mutex_lock(&m->lock);
  if ((m->fail_cdsp1_enoent && path && strstr(path, "cdsp1")) ||
      (m->fail_cdsp0_default_enoent && path &&
       strcmp(path, FH_FASTRPC_DEVICE_CDSP0) == 0)) {
    pthread_mutex_unlock(&m->lock);
    errno = ENOENT;
    return -1;
  }
  int fd = m->next_fd++;
  m->live_fds++;
  pthread_mutex_unlock(&m->lock);
  return fd;
}

static int mock_close(void *ud, int fd) {
  mock_kernel_t *m = (mock_kernel_t *)ud;
  (void)fd;
  pthread_mutex_lock(&m->lock);
  if (m->live_fds > 0) m->live_fds--;
  pthread_mutex_unlock(&m->lock);
  return 0;
}

static int mock_ioctl(void *ud, int fd, unsigned long request, void *arg) {
  mock_kernel_t *m = (mock_kernel_t *)ud;
  (void)fd;
  pthread_mutex_lock(&m->lock);
  m->total_ioctls++;
  if (m->eintr_times > 0 && request == m->eintr_req) {
    m->eintr_times--;
    pthread_mutex_unlock(&m->lock);
    errno = EINTR;
    return -1;
  }
  int rc = 0;
  int err = 0;
  if (request == (unsigned long)FH_FASTRPC_IOCTL_GET_DSP_INFO) {
    m->n_getinfo++;
    if (m->getinfo_errno) {
      err = m->getinfo_errno;
    } else {
      fh_fastrpc_capability_t *cap = (fh_fastrpc_capability_t *)arg;
      if (!cap) {
        err = EFAULT;
      } else {
        switch ((fh_fastrpc_attr_id_t)cap->attribute_id) {
          case FH_FASTRPC_ATTR_DOMAIN_SUPPORT: cap->capability = 1u; break;
          case FH_FASTRPC_ATTR_UNSIGNED_PD_SUPPORT:
            cap->capability = m->unsigned_supported;
            break;
          case FH_FASTRPC_ATTR_HVX_SUPPORT_128B: cap->capability = 4u; break;
          case FH_FASTRPC_ATTR_VTCM_PAGE: cap->capability = 4194304u; break;
          case FH_FASTRPC_ATTR_VTCM_COUNT: cap->capability = 8u; break;
          case FH_FASTRPC_ATTR_ARCH_VER: cap->capability = 0x79u; break;
          default: cap->capability = 0u; break;
        }
      }
    }
  } else if (request == (unsigned long)FH_FASTRPC_IOCTL_INIT_CREATE) {
    m->n_init_create++;
    fh_fastrpc_init_create_t *req = (fh_fastrpc_init_create_t *)arg;
    if (req) m->last_init_create_attrs = req->attrs;
    err = m->init_create_errno;
  } else if (request == (unsigned long)FH_FASTRPC_IOCTL_INIT_ATTACH) {
    m->n_init_attach++;
  } else if (request == (unsigned long)FH_FASTRPC_IOCTL_MEM_MAP) {
    m->n_mem_map++;
    if (m->memmap_errno) {
      err = m->memmap_errno;
    } else {
      fh_fastrpc_mem_map_t *req = (fh_fastrpc_mem_map_t *)arg;
      if (req) req->vaddrout = 0x70000000ull + (uint64_t)(m->next_vaddr++) * 0x10000ull;
    }
  } else if (request == (unsigned long)FH_FASTRPC_IOCTL_MMAP) {
    m->n_mmap++;
    fh_fastrpc_req_mmap_t *req = (fh_fastrpc_req_mmap_t *)arg;
    if (req) req->vaddrout = 0x71000000ull + (uint64_t)(m->next_vaddr++) * 0x10000ull;
  } else if (request == (unsigned long)FH_FASTRPC_IOCTL_MEM_UNMAP) {
    m->n_mem_unmap++;
  } else if (request == (unsigned long)FH_FASTRPC_IOCTL_MUNMAP) {
    m->n_munmap++;
  } else if (request == (unsigned long)FH_FASTRPC_IOCTL_INVOKE) {
    m->n_invoke++;
    err = m->invoke_errno;
  } else if (request == (unsigned long)FH_FASTRPC_IOCTL_INVOKE2) {
    m->n_invoke2++;
    err = m->invoke2_errno;
  } else if (request == (unsigned long)FH_FASTRPC_IOCTL_ALLOC_DMA_BUFF) {
    fh_fastrpc_alloc_dma_buf_t *req = (fh_fastrpc_alloc_dma_buf_t *)arg;
    if (req) req->fd = 200;
  } else {
    err = ENOTTY;
  }
  if (err) {
    pthread_mutex_unlock(&m->lock);
    errno = err;
    return -1;
  }
  pthread_mutex_unlock(&m->lock);
  return rc;
}

static void mock_init(mock_kernel_t *m, fh_fastrpc_syscalls_t *sc) {
  memset(m, 0, sizeof(*m));
  pthread_mutex_init(&m->lock, NULL);
  m->unsigned_supported = 1u;
  m->next_fd = 10;
  memset(sc, 0, sizeof(*sc));
  sc->user_data = m;
  sc->open_fn = mock_open;
  sc->close_fn = mock_close;
  sc->ioctl_fn = mock_ioctl;
}

static fh_fastrpc_config_t mock_config(const fh_fastrpc_syscalls_t *sc,
                                       fh_pd_policy_t policy, int allow_fallback) {
  fh_fastrpc_config_t c = fh_fastrpc_config_default();
  c.syscalls = sc;
  c.pd_policy = policy;
  c.allow_vlut_host_fallback = allow_fallback;
  return c;
}

static fs_status_t open_live(mock_kernel_t *m, fh_fastrpc_syscalls_t *sc,
                             fh_pd_policy_t policy, int allow_fallback,
                             fh_fastrpc_backend_t **out_be, fh_session_t **out_s) {
  (void)m;
  fh_fastrpc_config_t cfg = mock_config(sc, policy, allow_fallback);
  fs_status_t st = fh_fastrpc_backend_create(&cfg, out_be);
  if (st != FS_OK) return st;
  fh_session_config_t scfg = fh_session_config_default();
  scfg.mock_mode = 0;
  scfg.queue_depth = 64u;
  st = fh_session_create(&scfg, out_s);
  if (st != FS_OK) {
    fh_fastrpc_backend_destroy(*out_be);
    *out_be = NULL;
    return st;
  }
  st = fh_fastrpc_backend_attach_session(*out_be, *out_s);
  if (st != FS_OK) {
    fh_session_destroy(*out_s);
    *out_s = NULL;
    fh_fastrpc_backend_destroy(*out_be);
    *out_be = NULL;
  }
  return st;
}

/* ---------- GEMV fixture ---------- */
typedef struct gemv_fixture {
  fh_codebook_t cb;
  fh_vlut_gemv_desc_t desc;
  uint8_t *packed;
  float *scales;
  float *act;
  float *out_ref;
  float *out_got;
} gemv_fixture_t;

static void gemv_free(gemv_fixture_t *fx) {
  free(fx->packed);
  free(fx->scales);
  free(fx->act);
  free(fx->out_ref);
  free(fx->out_got);
  memset(fx, 0, sizeof(*fx));
}

static int gemv_build(gemv_fixture_t *fx, uint32_t rows, uint32_t cols, uint64_t seed) {
  memset(fx, 0, sizeof(*fx));
  const uint32_t group = 32u;
  size_t rb = fh_packed4_plane_bytes(cols, FH_LUT_NIBBLE_LOW_FIRST);
  uint32_t ngroups = ((cols + group - 1u) / group) * rows;
  fx->packed = (uint8_t *)malloc(rb * rows);
  fx->scales = (float *)malloc((size_t)ngroups * sizeof(float));
  fx->act = (float *)malloc((size_t)cols * sizeof(float));
  fx->out_ref = (float *)malloc((size_t)rows * sizeof(float));
  fx->out_got = (float *)malloc((size_t)rows * sizeof(float));
  uint8_t *idx = (uint8_t *)malloc(cols);
  if (!fx->packed || !fx->scales || !fx->act || !fx->out_ref || !fx->out_got || !idx) {
    free(idx);
    gemv_free(fx);
    return -1;
  }
  uint64_t rng = seed ? seed : 1u;
  fx->cb.kind = FH_CB_FP32;
  for (int i = 0; i < 16; i++) fx->cb.e.f32[i] = fh_rng_range(&rng, -1.0f, 1.0f);
  for (uint32_t r = 0; r < rows; r++) {
    for (uint32_t k = 0; k < cols; k++) idx[k] = (uint8_t)(fh_rng_next(&rng) & 15u);
    if (fh_pack4(idx, cols, FH_LUT_NIBBLE_LOW_FIRST, fx->packed + rb * r, rb) != FS_OK) {
      free(idx);
      gemv_free(fx);
      return -1;
    }
  }
  free(idx);
  for (uint32_t k = 0; k < cols; k++) fx->act[k] = fh_rng_range(&rng, -1.0f, 1.0f);
  for (uint32_t g = 0; g < ngroups; g++) fx->scales[g] = fh_rng_range(&rng, 0.25f, 1.25f);
  memset(&fx->desc, 0, sizeof(fx->desc));
  fx->desc.rows = rows;
  fx->desc.cols = cols;
  fx->desc.group_size = group;
  fx->desc.order = FH_LUT_NIBBLE_LOW_FIRST;
  fx->desc.cb = &fx->cb;
  fx->desc.packed = fx->packed;
  fx->desc.packed_len = rb * rows;
  fx->desc.scales = fx->scales;
  fx->desc.act_f32 = fx->act;
  return (fh_vlut_gemv_ref(&fx->desc, fx->out_ref) == FS_OK) ? 0 : -1;
}

/* ---------- 1. ABI & encodings ---------- */
static void test_abi(void) {
  CHECK((unsigned long)FH_FASTRPC_IOCTL_INVOKE == 0xC0105203ul);
  CHECK((unsigned long)FH_FASTRPC_IOCTL_INIT_ATTACH == 0x5204ul);
  CHECK((unsigned long)FH_FASTRPC_IOCTL_GET_DSP_INFO == 0xC01C520Dul);
  CHECK((unsigned long)FH_FASTRPC_IOCTL_GETINFO ==
        (unsigned long)FH_FASTRPC_IOCTL_GET_DSP_INFO);
  CHECK((unsigned long)FH_FASTRPC_IOCTL_MEM_MAP == 0xC040520Aul);
  CHECK((unsigned long)FH_FASTRPC_IOCTL_INVOKE2 == 0xC010520Eul);
  CHECK(FH_FASTRPC_DOMAIN_CDSP0 == 3u && FH_FASTRPC_DOMAIN_CDSP1 == 4u);
  CHECK(FH_FASTRPC_MODE_UNSIGNED_MODULE == (1u << 3));
  CHECK(FH_FASTRPC_ATTR_ASYNC_FASTRPC_SUPPORT == 9);
  fh_fastrpc_config_t d = fh_fastrpc_config_default();
  CHECK(d.struct_size == sizeof(d));
  CHECK(d.device_paths[0] && strcmp(d.device_paths[0], "/dev/fastrpc-cdsp0") == 0);
  CHECK(d.device_paths[1] && strcmp(d.device_paths[1], "/dev/fastrpc-cdsp1") == 0);
  printf("[PASS] fastrpc ABI + ioctl encodings\n");
}

/* ---------- 2. dual-HTP happy path ---------- */
static void test_dual_happy(void) {
  mock_kernel_t m;
  fh_fastrpc_syscalls_t sc;
  mock_init(&m, &sc);
  fh_fastrpc_backend_t *be = NULL;
  fh_session_t *s = NULL;
  CHECK(open_live(&m, &sc, FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED, 1, &be, &s) == FS_OK);
  CHECK(m.last_init_create_attrs == FH_FASTRPC_MODE_UNSIGNED_MODULE);
  CHECK(m.n_init_attach == 0u);

  fh_fastrpc_probe_report_t rep;
  CHECK(fh_fastrpc_backend_report(be, &rep) == FS_OK);
  CHECK(rep.online_htp_mask == 3u && rep.single_htp_degraded == 0);
  CHECK(rep.signed_pd_degraded == 0);
  for (int i = 0; i < 2; i++) {
    CHECK(rep.htps[i].attached == 1 && rep.htps[i].effective_pd == FH_PD_UNSIGNED);
    CHECK(rep.htps[i].domain_support == 1u && rep.htps[i].unsigned_pd_supported == 1u);
    CHECK(rep.htps[i].hvx_128b_units == 4u);
    CHECK(rep.htps[i].vtcm_page_bytes == 4194304u);
    CHECK(rep.htps[i].arch_ver == 0x79u);
    CHECK(rep.htps[i].getinfo_rc == 0);
  }
  fh_probe_t pr;
  CHECK(fh_session_probe_info(s, &pr) == FS_OK);
  CHECK(pr.is_mock == 0 && pr.htps[0].available && pr.htps[1].available);
  CHECK((pr.htps[0].caps & FH_CAP_FASTRPC_LIVE) != 0u);
  CHECK((pr.htps[0].caps & FH_CAP_UNSIGNED_PD) != 0u);

  /* Direct DMA-BUF map/invoke2/unmap through the modern ioctls. */
  _Alignas(128) static uint8_t mem[4096];
  fh_fastrpc_mapping_t mapping;
  CHECK(fh_fastrpc_map_dmabuf(be, FH_HTP_CDSP0, 42, mem, sizeof(mem),
                              FH_FASTRPC_MAP_FD, &mapping) == FS_OK);
  CHECK(mapping.used_legacy_mmap == 0 && mapping.dsp_vaddr != 0u);
  CHECK(m.n_mem_map == 1u && m.n_mmap == 0u);
  fh_fastrpc_invoke_args_t arg;
  memset(&arg, 0, sizeof(arg));
  arg.fd = -1;
  CHECK(fh_fastrpc_invoke2(be, FH_HTP_CDSP0, 0u, 7u, FH_FASTRPC_SCALARS(1u, 1u, 0u),
                           &arg, 1u) == FS_OK);
  CHECK(fh_fastrpc_invoke(be, FH_HTP_CDSP1, 7u, FH_FASTRPC_SCALARS(0u, 0u, 0u),
                          NULL, 0u) == FS_OK);
  fh_fastrpc_stats_t stats;
  CHECK(fh_fastrpc_backend_stats(be, &stats) == FS_OK);
  CHECK(stats.invoke2_calls == 1u && stats.invoke2_fallbacks == 0u);
  CHECK(stats.active_mappings == 1u);
  CHECK(fh_fastrpc_unmap_dmabuf(be, &mapping) == FS_OK);
  CHECK(m.n_mem_unmap == 1u && m.n_munmap == 0u);
  CHECK(fh_fastrpc_backend_stats(be, &stats) == FS_OK && stats.active_mappings == 0u);

  /* Sharded GEMV: bit-exact vs the scalar oracle, one job per HTP. */
  gemv_fixture_t fx;
  CHECK(gemv_build(&fx, 8u, 64u, 0xD0A1ull) == 0);
  fh_vlut_sharded_result_t shard;
  CHECK(fh_vlut_session_submit_sharded(s, &fx.desc, fx.out_got, &shard) == FS_OK);
  CHECK(memcmp(fx.out_got, fx.out_ref, 8u * sizeof(float)) == 0);
  CHECK(shard.used_dual_htp == 1 && shard.degraded_single_htp == 0);
  CHECK(shard.rows_per_htp[0] == 4u && shard.rows_per_htp[1] == 4u);
  CHECK(shard.active_htp_mask == 3u);
  fh_telemetry_t tel;
  CHECK(fh_session_telemetry(s, &tel) == FS_OK);
  CHECK(tel.per_htp_completed[0] == 1u && tel.per_htp_completed[1] == 1u);
  fh_session_degradation_t deg;
  CHECK(fh_session_degradation(s, &deg) == FS_OK);
  CHECK(deg.dual_htp_sharded_dispatches == 1u && deg.single_htp_dispatches == 0u);
  CHECK(deg.host_fallback_dispatches >= 1u);
  CHECK((deg.degrade_flags & FH_DEGRADE_HOST_FALLBACK) != 0u);
  CHECK((deg.degrade_flags & FH_DEGRADE_SINGLE_HTP) == 0u);
  gemv_free(&fx);

  fh_session_destroy(s);
  fh_fastrpc_backend_destroy(be);
  CHECK(m.live_fds == 0);
  printf("[PASS] dual-HTP happy path\n");
}

/* ---------- 3. single-HTP degradation ---------- */
static void test_single_degraded(void) {
  mock_kernel_t m;
  fh_fastrpc_syscalls_t sc;
  mock_init(&m, &sc);
  m.fail_cdsp1_enoent = 1;
  fh_fastrpc_backend_t *be = NULL;
  fh_session_t *s = NULL;
  CHECK(open_live(&m, &sc, FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED, 1, &be, &s) == FS_OK);
  fh_fastrpc_probe_report_t rep;
  CHECK(fh_fastrpc_backend_report(be, &rep) == FS_OK);
  CHECK(rep.online_htp_mask == 1u && rep.single_htp_degraded == 1);
  CHECK(rep.htps[1].open_errno == ENOENT && rep.htps[1].attached == 0);

  gemv_fixture_t fx;
  CHECK(gemv_build(&fx, 7u, 100u, 0x5116ull) == 0);
  fh_vlut_sharded_result_t shard;
  CHECK(fh_vlut_session_submit_sharded(s, &fx.desc, fx.out_got, &shard) == FS_OK);
  CHECK(memcmp(fx.out_got, fx.out_ref, 7u * sizeof(float)) == 0);
  CHECK(shard.used_dual_htp == 0 && shard.degraded_single_htp == 1);
  CHECK(shard.primary_htp == FH_HTP_CDSP0);
  CHECK(shard.rows_per_htp[0] == 7u && shard.rows_per_htp[1] == 0u);
  fh_session_degradation_t deg;
  CHECK(fh_session_degradation(s, &deg) == FS_OK);
  CHECK(deg.single_htp_dispatches >= 1u);
  CHECK((deg.degrade_flags & FH_DEGRADE_SINGLE_HTP) != 0u);
  CHECK(deg.active_htp_mask == 1u);
  gemv_free(&fx);
  fh_session_destroy(s);
  fh_fastrpc_backend_destroy(be);
  CHECK(m.live_fds == 0);

  /* CDSP0 numbered node absent: the unnumbered alt node is used. */
  mock_init(&m, &sc);
  m.fail_cdsp0_default_enoent = 1;
  fh_fastrpc_config_t cfg = mock_config(&sc, FH_PD_POLICY_UNSIGNED_ONLY, 0);
  fh_fastrpc_probe_report_t prep;
  CHECK(fh_fastrpc_probe(&cfg, &prep) == FS_OK);
  CHECK(prep.online_htp_mask == 3u);
  CHECK(strcmp(prep.htps[0].device_path, FH_FASTRPC_DEVICE_CDSP0_ALT) == 0);
  CHECK(m.live_fds == 0); /* probe closes its fds */
  printf("[PASS] single-HTP degradation + cdsp alt path\n");
}

/* ---------- 4. signed-PD fallback policies ---------- */
static void test_signed_fallback(void) {
  /* Unsigned unsupported + unsigned-only: fail closed, no leaked fds. */
  {
    mock_kernel_t m;
    fh_fastrpc_syscalls_t sc;
    mock_init(&m, &sc);
    m.unsigned_supported = 0u;
    fh_fastrpc_config_t cfg = mock_config(&sc, FH_PD_POLICY_UNSIGNED_ONLY, 0);
    fh_fastrpc_backend_t *be = (fh_fastrpc_backend_t *)0x1;
    CHECK(fh_fastrpc_backend_create(&cfg, &be) == FS_ERR_DEVICE);
    CHECK(be == NULL);
    CHECK(m.live_fds == 0);
  }
  /* INIT_CREATE EPERM + unsigned-only: fail closed too. */
  {
    mock_kernel_t m;
    fh_fastrpc_syscalls_t sc;
    mock_init(&m, &sc);
    m.init_create_errno = EPERM;
    fh_fastrpc_config_t cfg = mock_config(&sc, FH_PD_POLICY_UNSIGNED_ONLY, 0);
    fh_fastrpc_backend_t *be = NULL;
    CHECK(fh_fastrpc_backend_create(&cfg, &be) == FS_ERR_DEVICE && be == NULL);
    CHECK(m.live_fds == 0);
  }
  /* INIT_CREATE EACCES + fallback-signed: degrade to SIGNED_PD. */
  {
    mock_kernel_t m;
    fh_fastrpc_syscalls_t sc;
    mock_init(&m, &sc);
    m.init_create_errno = EACCES;
    fh_fastrpc_backend_t *be = NULL;
    fh_session_t *s = NULL;
    CHECK(open_live(&m, &sc, FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED, 1, &be, &s) ==
          FS_OK);
    fh_fastrpc_probe_report_t rep;
    CHECK(fh_fastrpc_backend_report(be, &rep) == FS_OK);
    CHECK(rep.signed_pd_degraded == 1 && rep.online_htp_mask == 3u);
    CHECK(rep.htps[0].effective_pd == FH_PD_SIGNED);
    CHECK(rep.htps[0].signed_pd_fallback == 1);
    CHECK(strstr(rep.htps[0].diag, "SIGNED_PD") != NULL);
    fh_session_degradation_t deg;
    CHECK(fh_session_degradation(s, &deg) == FS_OK);
    CHECK((deg.degrade_flags & FH_DEGRADE_SIGNED_PD) != 0u);
    CHECK(deg.signed_pd_fallbacks >= 1u && deg.diag[0] != '\0');
    CHECK(deg.effective_pd[0] == FH_PD_SIGNED);
    fh_probe_t pr;
    CHECK(fh_session_probe_info(s, &pr) == FS_OK);
    CHECK((pr.htps[0].caps & FH_CAP_SIGNED_PD) != 0u);
    fh_session_destroy(s);
    fh_fastrpc_backend_destroy(be);
    CHECK(m.live_fds == 0);
  }
  /* Unsigned unsupported + fallback-signed: skip create, go signed. */
  {
    mock_kernel_t m;
    fh_fastrpc_syscalls_t sc;
    mock_init(&m, &sc);
    m.unsigned_supported = 0u;
    fh_fastrpc_backend_t *be = NULL;
    fh_session_t *s = NULL;
    CHECK(open_live(&m, &sc, FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED, 1, &be, &s) ==
          FS_OK);
    CHECK(m.n_init_create == 0u && m.n_init_attach == 2u);
    fh_fastrpc_probe_report_t rep;
    CHECK(fh_fastrpc_backend_report(be, &rep) == FS_OK);
    CHECK(rep.htps[0].effective_pd == FH_PD_SIGNED && rep.signed_pd_degraded == 1);
    fh_session_destroy(s);
    fh_fastrpc_backend_destroy(be);
    CHECK(m.live_fds == 0);
  }
  /* Signed-only policy: attaches signed without counting a fallback. */
  {
    mock_kernel_t m;
    fh_fastrpc_syscalls_t sc;
    mock_init(&m, &sc);
    fh_fastrpc_backend_t *be = NULL;
    fh_session_t *s = NULL;
    CHECK(open_live(&m, &sc, FH_PD_POLICY_SIGNED_ONLY, 1, &be, &s) == FS_OK);
    CHECK(m.n_init_create == 0u);
    fh_fastrpc_probe_report_t rep;
    CHECK(fh_fastrpc_backend_report(be, &rep) == FS_OK);
    CHECK(rep.htps[0].effective_pd == FH_PD_SIGNED);
    CHECK(rep.htps[0].signed_pd_fallback == 0 && rep.signed_pd_degraded == 0);
    fh_session_destroy(s);
    fh_fastrpc_backend_destroy(be);
    CHECK(m.live_fds == 0);
  }
  printf("[PASS] signed-PD fallback policies\n");
}

/* ---------- 5. legacy kernel ENOTTY fallbacks ---------- */
static void test_legacy_enotty(void) {
  mock_kernel_t m;
  fh_fastrpc_syscalls_t sc;
  mock_init(&m, &sc);
  m.memmap_errno = ENOTTY;
  m.invoke2_errno = ENOTTY;
  fh_fastrpc_backend_t *be = NULL;
  fh_session_t *s = NULL;
  CHECK(open_live(&m, &sc, FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED, 1, &be, &s) == FS_OK);

  _Alignas(128) static uint8_t mem[2048];
  fh_fastrpc_mapping_t mapping;
  CHECK(fh_fastrpc_map_dmabuf(be, FH_HTP_CDSP1, 43, mem, sizeof(mem), 0u, &mapping) ==
        FS_OK);
  CHECK(mapping.used_legacy_mmap == 1);
  CHECK(m.n_mem_map == 1u && m.n_mmap == 1u);
  fh_fastrpc_stats_t stats;
  CHECK(fh_fastrpc_backend_stats(be, &stats) == FS_OK);
  CHECK(stats.mem_map_calls == 1u && stats.mmap_fallback_calls == 1u);
  fh_session_degradation_t deg;
  CHECK(fh_session_degradation(s, &deg) == FS_OK);
  CHECK((deg.degrade_flags & FH_DEGRADE_LEGACY_IOCTL) != 0u);
  CHECK(fh_fastrpc_unmap_dmabuf(be, &mapping) == FS_OK);
  CHECK(m.n_munmap == 1u && m.n_mem_unmap == 0u);

  CHECK(fh_fastrpc_invoke2(be, FH_HTP_CDSP0, FH_FASTRPC_INVOKE2_ASYNC, 3u,
                           FH_FASTRPC_SCALARS(0u, 0u, 0u), NULL, 0u) == FS_OK);
  CHECK(fh_fastrpc_backend_stats(be, &stats) == FS_OK);
  CHECK(stats.invoke2_calls == 1u && stats.invoke2_fallbacks == 1u);
  CHECK(stats.invoke_calls >= 1u && m.n_invoke >= 1u);
  fh_session_destroy(s);
  fh_fastrpc_backend_destroy(be);
  CHECK(m.live_fds == 0);

  /* GET_DSP_INFO ENOTTY: recorded gracefully, attach still proceeds. */
  mock_kernel_t m2;
  fh_fastrpc_syscalls_t sc2;
  mock_init(&m2, &sc2);
  m2.getinfo_errno = ENOTTY;
  fh_fastrpc_config_t cfg = mock_config(&sc2, FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED, 0);
  fh_fastrpc_probe_report_t rep;
  CHECK(fh_fastrpc_probe(&cfg, &rep) == FS_OK);
  CHECK(rep.htps[0].getinfo_rc == -1 && rep.htps[0].getinfo_errno == ENOTTY);
  CHECK(rep.htps[0].attached == 1 && rep.online_htp_mask == 3u);
  CHECK(m2.live_fds == 0);
  printf("[PASS] legacy ENOTTY fallbacks\n");
}

/* ---------- 6. zero-copy fs_dmabuf bridge ---------- */
static void test_fs_dmabuf_bridge(void) {
  mock_kernel_t m;
  fh_fastrpc_syscalls_t sc;
  mock_init(&m, &sc);
  fh_fastrpc_backend_t *be = NULL;
  fh_session_t *s = NULL;
  CHECK(open_live(&m, &sc, FH_PD_POLICY_UNSIGNED_ONLY, 1, &be, &s) == FS_OK);

  _Alignas(128) static uint8_t mem[1024];
  fs_dmabuf_t buf;
  memset(&buf, 0, sizeof(buf));
  buf.dmabuf_fd = 42;
  buf.host_ptr = mem;
  buf.size = 256u;
  buf.min_align = 128u;
  fh_buf_reg_t reg;
  uint64_t maps_before = m.n_mem_map;
  CHECK(fh_session_register_fs_dmabuf(s, &buf, FH_HTP_CDSP0, &reg) == FS_OK);
  CHECK(reg.reg_id != 0u && reg.align == 128u);
  CHECK(m.n_mem_map == maps_before + 1u);
  fh_session_degradation_t deg;
  CHECK(fh_session_degradation(s, &deg) == FS_OK && deg.dmabuf_maps == 1u);
  uint64_t unmaps_before = m.n_mem_unmap;
  CHECK(fh_session_unregister_buf(s, reg.reg_id) == FS_OK);
  CHECK(m.n_mem_unmap == unmaps_before + 1u);
  CHECK(fh_session_degradation(s, &deg) == FS_OK && deg.dmabuf_unmaps == 1u);

  /* Re-register, then let session destroy perform the unmap. */
  CHECK(fh_session_register_fs_dmabuf(s, &buf, FH_HTP_ANY, &reg) == FS_OK);
  unmaps_before = m.n_mem_unmap;
  fh_session_destroy(s);
  s = NULL;
  CHECK(m.n_mem_unmap == unmaps_before + 1u);
  fh_fastrpc_stats_t stats;
  CHECK(fh_fastrpc_backend_stats(be, &stats) == FS_OK && stats.active_mappings == 0u);

  /* Misalignment fails closed before any ioctl. */
  fh_session_config_t scfg = fh_session_config_default();
  scfg.mock_mode = 0;
  CHECK(fh_session_create(&scfg, &s) == FS_OK);
  CHECK(fh_fastrpc_backend_attach_session(be, s) == FS_OK);
  fs_dmabuf_t bad = buf;
  bad.min_align = 64u; /* below the 128B HVX contract */
  uint64_t ioctls_before = m.total_ioctls;
  fh_buf_reg_t badreg;
  CHECK(fh_session_register_fs_dmabuf(s, &bad, FH_HTP_CDSP0, &badreg) ==
        FS_ERR_INVALID_ARG);
  CHECK(m.total_ioctls == ioctls_before);
  bad = buf;
  bad.host_ptr = mem + 1; /* misaligned host pointer */
  CHECK(fh_session_register_fs_dmabuf(s, &bad, FH_HTP_CDSP0, &badreg) ==
        FS_ERR_INVALID_ARG);
  CHECK(m.total_ioctls == ioctls_before);
  bad = buf;
  bad.min_align = 192u; /* not a power of two */
  CHECK(fh_session_register_fs_dmabuf(s, &bad, FH_HTP_CDSP0, &badreg) ==
        FS_ERR_INVALID_ARG);
  CHECK(m.total_ioctls == ioctls_before);
  /* min_align 0 defaults to the 128B HVX alignment and succeeds. */
  fs_dmabuf_t dflt = buf;
  dflt.dmabuf_fd = 44;
  dflt.min_align = 0u;
  CHECK(fh_session_register_fs_dmabuf(s, &dflt, FH_HTP_CDSP1, &reg) == FS_OK);
  CHECK(reg.align == (size_t)FH_HVX_VECTOR_BYTES);
  fh_session_destroy(s);
  fh_fastrpc_backend_destroy(be);
  CHECK(m.live_fds == 0);
  printf("[PASS] fs_dmabuf zero-copy bridge\n");
}

/* ---------- 7. EINTR, error injection, invalid args ---------- */
static void test_eintr_and_errors(void) {
  mock_kernel_t m;
  fh_fastrpc_syscalls_t sc;
  mock_init(&m, &sc);
  fh_fastrpc_backend_t *be = NULL;
  fh_session_t *s = NULL;
  CHECK(open_live(&m, &sc, FH_PD_POLICY_UNSIGNED_ONLY, 1, &be, &s) == FS_OK);

  /* EINTR twice on MEM_MAP, then success (wrapper retries). */
  _Alignas(128) static uint8_t mem[512];
  pthread_mutex_lock(&m.lock);
  m.eintr_req = (unsigned long)FH_FASTRPC_IOCTL_MEM_MAP;
  m.eintr_times = 2;
  pthread_mutex_unlock(&m.lock);
  fh_fastrpc_mapping_t mapping;
  CHECK(fh_fastrpc_map_dmabuf(be, FH_HTP_CDSP0, 42, mem, sizeof(mem), 0u, &mapping) ==
        FS_OK);
  fh_fastrpc_stats_t stats;
  CHECK(fh_fastrpc_backend_stats(be, &stats) == FS_OK);
  CHECK(stats.ioctl_errors >= 2u); /* the two interrupted attempts */
  CHECK(fh_fastrpc_unmap_dmabuf(be, &mapping) == FS_OK);

  /* ENOMEM from MEM_MAP surfaces as FS_ERR_NO_MEMORY, nothing tracked. */
  pthread_mutex_lock(&m.lock);
  m.memmap_errno = ENOMEM;
  pthread_mutex_unlock(&m.lock);
  CHECK(fh_fastrpc_map_dmabuf(be, FH_HTP_CDSP0, 42, mem, sizeof(mem), 0u, &mapping) ==
        FS_ERR_NO_MEMORY);
  CHECK(fh_fastrpc_backend_stats(be, &stats) == FS_OK && stats.active_mappings == 0u);
  pthread_mutex_lock(&m.lock);
  m.memmap_errno = 0;
  m.invoke_errno = EFAULT;
  pthread_mutex_unlock(&m.lock);
  CHECK(fh_fastrpc_invoke(be, FH_HTP_CDSP0, 1u, 0u, NULL, 0u) == FS_ERR_IOCTL);
  pthread_mutex_lock(&m.lock);
  m.invoke_errno = 0;
  pthread_mutex_unlock(&m.lock);

  /* Invalid arguments fail closed. */
  fh_fastrpc_probe_report_t rep;
  fh_fastrpc_config_t badcfg = mock_config(&sc, FH_PD_POLICY_UNSIGNED_ONLY, 0);
  CHECK(fh_fastrpc_probe(&badcfg, NULL) == FS_ERR_INVALID_ARG);
  badcfg.enable_mask = 0x10u;
  CHECK(fh_fastrpc_probe(&badcfg, &rep) == FS_ERR_INVALID_ARG);
  badcfg = mock_config(&sc, (fh_pd_policy_t)99, 0);
  fh_fastrpc_backend_t *badbe = NULL;
  CHECK(fh_fastrpc_backend_create(&badcfg, &badbe) == FS_ERR_INVALID_ARG);
  CHECK(badbe == NULL);
  CHECK(fh_fastrpc_backend_create(&badcfg, NULL) == FS_ERR_INVALID_ARG);
  CHECK(fh_fastrpc_map_dmabuf(NULL, FH_HTP_CDSP0, 42, mem, 16u, 0u, &mapping) ==
        FS_ERR_INVALID_ARG);
  CHECK(fh_fastrpc_map_dmabuf(be, FH_HTP_ANY, 42, mem, 16u, 0u, &mapping) ==
        FS_ERR_INVALID_ARG);
  CHECK(fh_fastrpc_map_dmabuf(be, FH_HTP_CDSP0, -1, mem, 16u, 0u, &mapping) ==
        FS_ERR_INVALID_ARG);
  CHECK(fh_fastrpc_map_dmabuf(be, FH_HTP_CDSP0, 42, mem, 0u, 0u, &mapping) ==
        FS_ERR_INVALID_ARG);
  CHECK(fh_fastrpc_map_dmabuf(be, FH_HTP_CDSP0, 42, mem, 16u, 0u, NULL) ==
        FS_ERR_INVALID_ARG);
  CHECK(fh_fastrpc_unmap_dmabuf(be, NULL) == FS_ERR_INVALID_ARG);
  CHECK(fh_fastrpc_invoke(be, FH_HTP_CDSP0, 1u, 0u, NULL, 1u) == FS_ERR_INVALID_ARG);
  CHECK(fh_fastrpc_backend_report(NULL, &rep) == FS_ERR_INVALID_ARG);
  CHECK(fh_fastrpc_backend_stats(be, NULL) == FS_ERR_INVALID_ARG);
  fh_session_degradation_t deg;
  CHECK(fh_session_degradation(NULL, &deg) == FS_ERR_INVALID_ARG);
  CHECK(fh_session_degradation(s, NULL) == FS_ERR_INVALID_ARG);
  CHECK(fh_session_update_runtime(s, NULL, NULL) == FS_ERR_INVALID_ARG);
  CHECK(fh_session_record_dispatch(NULL, 1, 0, 0) == FS_ERR_INVALID_ARG);
  fh_buf_reg_t reg;
  CHECK(fh_session_register_fs_dmabuf(s, NULL, FH_HTP_ANY, &reg) == FS_ERR_INVALID_ARG);

  /* Overflowed GEMV dims: rejected before writing the output. */
  gemv_fixture_t fx;
  CHECK(gemv_build(&fx, 2u, 64u, 0x0B1Cull) == 0);
  float sentinel[2] = {9.0f, 9.0f};
  fh_vlut_gemv_desc_t huge = fx.desc;
  huge.rows = 0xFFFFFFF0u;
  fs_status_t st = fh_vlut_session_submit_sharded(s, &huge, sentinel, NULL);
  CHECK(st == FS_ERR_INVALID_ARG || st == FS_ERR_OVERFLOW);
  CHECK(sentinel[0] == 9.0f && sentinel[1] == 9.0f);
  CHECK(fh_vlut_session_submit_sharded(s, NULL, sentinel, NULL) == FS_ERR_INVALID_ARG);
  CHECK(fh_vlut_session_submit_sharded(s, &fx.desc, NULL, NULL) == FS_ERR_INVALID_ARG);
  CHECK(fh_vlut_session_submit_sharded(NULL, &fx.desc, sentinel, NULL) ==
        FS_ERR_INVALID_ARG);
  /* One row on a dual session: single dispatch, not a degradation. */
  gemv_fixture_t one;
  CHECK(gemv_build(&one, 1u, 33u, 0x07E5ull) == 0);
  fh_vlut_sharded_result_t shard;
  CHECK(fh_vlut_session_submit_sharded(s, &one.desc, one.out_got, &shard) == FS_OK);
  CHECK(shard.used_dual_htp == 0 && shard.degraded_single_htp == 0);
  CHECK(one.out_got[0] == one.out_ref[0]);
  gemv_free(&one);
  gemv_free(&fx);

  /* No HTP online (probe forced offline): DEVICE, output untouched. */
  fh_probe_t offline;
  CHECK(fh_session_probe_info(s, &offline) == FS_OK);
  offline.htps[0].available = 0;
  offline.htps[1].available = 0;
  CHECK(fh_session_update_runtime(s, &offline, NULL) == FS_OK);
  gemv_fixture_t fx2;
  CHECK(gemv_build(&fx2, 2u, 32u, 77ull) == 0);
  float sentinel2[2] = {9.0f, 9.0f};
  CHECK(fh_vlut_session_submit_sharded(s, &fx2.desc, sentinel2, NULL) == FS_ERR_DEVICE);
  CHECK(sentinel2[0] == 9.0f);
  gemv_free(&fx2);

  fh_session_destroy(s);
  fh_fastrpc_backend_destroy(be);
  CHECK(m.live_fds == 0);
  fh_fastrpc_backend_destroy(NULL); /* NULL-safe */
  printf("[PASS] EINTR retry + error injection + invalid args\n");
}

/* ---------- 8. host fallback opt-in honesty ---------- */
static void test_host_fallback_disabled(void) {
  mock_kernel_t m;
  fh_fastrpc_syscalls_t sc;
  mock_init(&m, &sc);
  fh_fastrpc_backend_t *be = NULL;
  fh_session_t *s = NULL;
  CHECK(open_live(&m, &sc, FH_PD_POLICY_UNSIGNED_ONLY, 0, &be, &s) == FS_OK);
  gemv_fixture_t fx;
  CHECK(gemv_build(&fx, 4u, 64u, 0xFACEull) == 0);
  /* Without the opt-in the backend refuses instead of faking DSP work. */
  CHECK(fh_vlut_session_submit_sharded(s, &fx.desc, fx.out_got, NULL) ==
        FS_ERR_UNSUPPORTED);
  fh_fastrpc_stats_t stats;
  CHECK(fh_fastrpc_backend_stats(be, &stats) == FS_OK);
  CHECK(stats.host_fallback_dispatches == 0u);
  gemv_free(&fx);
  fh_session_destroy(s);
  fh_fastrpc_backend_destroy(be);
  CHECK(m.live_fds == 0);
  printf("[PASS] host fallback requires explicit opt-in\n");
}

/* ---------- 9. concurrent sharded dispatch stress ---------- */
struct worker_arg {
  fh_session_t *session;
  gemv_fixture_t fx;
  int failed;
};

static void *worker_sharded(void *p) {
  struct worker_arg *w = (struct worker_arg *)p;
  for (int i = 0; i < 50; i++) {
    if (fh_vlut_session_submit_sharded(w->session, &w->fx.desc, w->fx.out_got, NULL) !=
        FS_OK) {
      w->failed = 1;
      return NULL;
    }
    if (memcmp(w->fx.out_got, w->fx.out_ref, 8u * sizeof(float)) != 0) {
      w->failed = 1;
      return NULL;
    }
  }
  return NULL;
}

static void test_concurrent_sharded(void) {
  mock_kernel_t m;
  fh_fastrpc_syscalls_t sc;
  mock_init(&m, &sc);
  fh_fastrpc_backend_t *be = NULL;
  fh_session_t *s = NULL;
  CHECK(open_live(&m, &sc, FH_PD_POLICY_UNSIGNED_ONLY, 1, &be, &s) == FS_OK);
  enum { NTHREADS = 4 };
  struct worker_arg args[NTHREADS];
  pthread_t th[NTHREADS];
  for (int i = 0; i < NTHREADS; i++) {
    memset(&args[i], 0, sizeof(args[i]));
    args[i].session = s;
    CHECK(gemv_build(&args[i].fx, 8u, 128u, 0x1000ull + (uint64_t)i) == 0);
  }
  for (int i = 0; i < NTHREADS; i++)
    CHECK(pthread_create(&th[i], NULL, worker_sharded, &args[i]) == 0);
  for (int i = 0; i < NTHREADS; i++) {
    CHECK(pthread_join(th[i], NULL) == 0);
    CHECK(args[i].failed == 0);
    gemv_free(&args[i].fx);
  }
  fh_telemetry_t tel;
  CHECK(fh_session_telemetry(s, &tel) == FS_OK);
  CHECK(tel.completed == (uint64_t)NTHREADS * 50u * 2u && tel.failed == 0u);
  fh_session_degradation_t deg;
  CHECK(fh_session_degradation(s, &deg) == FS_OK);
  CHECK(deg.dual_htp_sharded_dispatches == (uint64_t)NTHREADS * 50u);
  fh_session_destroy(s);
  fh_fastrpc_backend_destroy(be);
  CHECK(m.live_fds == 0);
  printf("[PASS] concurrent sharded dispatch (4 threads x 50)\n");
}

int main(void) {
  test_abi();
  test_dual_happy();
  test_single_degraded();
  test_signed_fallback();
  test_legacy_enotty();
  test_fs_dmabuf_bridge();
  test_eintr_and_errors();
  test_host_fallback_disabled();
  test_concurrent_sharded();
  if (g_fail) {
    fprintf(stderr, "[FAIL] test_freehexagon_fastrpc: %d failing groups\n", g_fail);
    return 1;
  }
  printf("[PASS] test_freehexagon_fastrpc: all groups passed.\n");
  return 0;
}
