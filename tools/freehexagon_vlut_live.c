/*
 * freehexagon_vlut_live - standalone live-silicon / mock test tool for
 *                         the dual-HTP FastRPC transport + HVX vlut.
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11, zero external dependencies. Links only the three
 * FreeHexagon translation units so it cross-compiles standalone for
 * aarch64 Linux:
 *   cc -std=c11 -Iinclude tools/freehexagon_vlut_live.c \
 *      src/freehexagon_session.c src/freehexagon_vlut.c \
 *      src/freehexagon_fastrpc.c -lm -lpthread
 *
 * Without --mock it probes the real FastRPC device nodes. GEMV work
 * always runs on the verified host vlut engine behind the live
 * transport (no DSP-side module ships in this tree) and is reported
 * as exec_mode=fastrpc_verified_host_vlut, or as
 * exec_mode=host_vlut_verifier_only when no HTP attaches. This tool
 * never claims on-DSP execution.
 *
 * Exit codes: 0 = pass, 1 = failure, 2 = degraded / no device.
 */
#define _POSIX_C_SOURCE 200809L

#include "freehexagon_fastrpc.h"
#include "freehexagon_vlut.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

static void print_usage(FILE *f) {
  fprintf(f,
          "freehexagon_vlut_live - dual-HTP FastRPC + HVX vlut live test\n"
          "Usage: freehexagon_vlut_live [options]\n"
          "  --help                         show this help\n"
          "  --mock <dual|single|signed-pd|enotty>\n"
          "                                 deterministic mock FastRPC scenario\n"
          "  --device0 <path>               CDSP0 device node\n"
          "  --device1 <path>               CDSP1 device node\n"
          "  --pd-policy <unsigned-only|fallback-signed|signed-only>\n"
          "                                 (default fallback-signed)\n"
          "  --rows <N>                     GEMV rows (default 64, max 4096)\n"
          "  --cols <K>                     GEMV cols (default 256, max 8192)\n"
          "  --iters <N>                    GEMV iterations (default 10, max 10000)\n"
          "  --probe-only                   probe devices and exit\n"
          "  --json                         emit JSON (default key=value lines)\n"
          "Exit codes: 0 pass, 1 failure, 2 degraded/no-device.\n");
}

static int parse_u32(const char *text, uint32_t min_v, uint32_t max_v, uint32_t *out) {
  if (!text || !out || text[0] == '\0') return -1;
  char *end = NULL;
  errno = 0;
  unsigned long v = strtoul(text, &end, 10);
  if (errno != 0 || !end || *end != '\0' || v < min_v || v > max_v) return -1;
  *out = (uint32_t)v;
  return 0;
}

/* ---------- deterministic mock FastRPC syscalls (single-threaded tool) ---------- */
enum mock_mode { MOCK_NONE = 0, MOCK_DUAL, MOCK_SINGLE, MOCK_SIGNED_PD, MOCK_ENOTTY };

struct mock_state {
  enum mock_mode mode;
  int next_fd;
  int live_fds;
  uint32_t next_vaddr;
};

static int mock_open(void *ud, const char *path, int flags) {
  struct mock_state *m = (struct mock_state *)ud;
  (void)flags;
  if (m->mode == MOCK_SINGLE && path && strstr(path, "cdsp1")) {
    errno = ENOENT;
    return -1;
  }
  m->live_fds++;
  return m->next_fd++;
}

static int mock_close(void *ud, int fd) {
  struct mock_state *m = (struct mock_state *)ud;
  (void)fd;
  if (m->live_fds > 0) m->live_fds--;
  return 0;
}

static int mock_ioctl(void *ud, int fd, unsigned long request, void *arg) {
  struct mock_state *m = (struct mock_state *)ud;
  (void)fd;
  if (request == (unsigned long)FH_FASTRPC_IOCTL_GET_DSP_INFO) {
    if (m->mode == MOCK_ENOTTY) {
      errno = ENOTTY;
      return -1;
    }
    fh_fastrpc_capability_t *cap = (fh_fastrpc_capability_t *)arg;
    if (!cap) {
      errno = EFAULT;
      return -1;
    }
    switch ((fh_fastrpc_attr_id_t)cap->attribute_id) {
      case FH_FASTRPC_ATTR_DOMAIN_SUPPORT: cap->capability = 1u; break;
      case FH_FASTRPC_ATTR_UNSIGNED_PD_SUPPORT:
        cap->capability = (m->mode == MOCK_SIGNED_PD) ? 0u : 1u;
        break;
      case FH_FASTRPC_ATTR_HVX_SUPPORT_128B: cap->capability = 4u; break;
      case FH_FASTRPC_ATTR_VTCM_PAGE: cap->capability = 4194304u; break;
      case FH_FASTRPC_ATTR_VTCM_COUNT: cap->capability = 8u; break;
      case FH_FASTRPC_ATTR_ARCH_VER: cap->capability = 0x79u; break;
      default: cap->capability = 0u; break;
    }
    return 0;
  }
  if (request == (unsigned long)FH_FASTRPC_IOCTL_INIT_CREATE) {
    if (m->mode == MOCK_SIGNED_PD) {
      errno = EPERM;
      return -1;
    }
    if (m->mode == MOCK_ENOTTY) {
      errno = ENOTTY;
      return -1;
    }
    return 0;
  }
  if (request == (unsigned long)FH_FASTRPC_IOCTL_INIT_ATTACH) return 0;
  if (request == (unsigned long)FH_FASTRPC_IOCTL_MEM_MAP) {
    if (m->mode == MOCK_ENOTTY) {
      errno = ENOTTY;
      return -1;
    }
    fh_fastrpc_mem_map_t *req = (fh_fastrpc_mem_map_t *)arg;
    if (req) req->vaddrout = 0x60000000ull + (uint64_t)(m->next_vaddr++) * 0x10000ull;
    return 0;
  }
  if (request == (unsigned long)FH_FASTRPC_IOCTL_MMAP) {
    fh_fastrpc_req_mmap_t *req = (fh_fastrpc_req_mmap_t *)arg;
    if (req) req->vaddrout = 0x61000000ull + (uint64_t)(m->next_vaddr++) * 0x10000ull;
    return 0;
  }
  if (request == (unsigned long)FH_FASTRPC_IOCTL_MEM_UNMAP ||
      request == (unsigned long)FH_FASTRPC_IOCTL_MUNMAP ||
      request == (unsigned long)FH_FASTRPC_IOCTL_INVOKE)
    return 0;
  if (request == (unsigned long)FH_FASTRPC_IOCTL_INVOKE2) {
    if (m->mode == MOCK_ENOTTY) {
      errno = ENOTTY;
      return -1;
    }
    return 0;
  }
  if (request == (unsigned long)FH_FASTRPC_IOCTL_ALLOC_DMA_BUFF) {
    fh_fastrpc_alloc_dma_buf_t *req = (fh_fastrpc_alloc_dma_buf_t *)arg;
    if (req) req->fd = 200;
    return 0;
  }
  errno = ENOTTY;
  return -1;
}

static const char *mock_mode_name(enum mock_mode mode) {
  switch (mode) {
    case MOCK_DUAL: return "dual";
    case MOCK_SINGLE: return "single";
    case MOCK_SIGNED_PD: return "signed-pd";
    case MOCK_ENOTTY: return "enotty";
    case MOCK_NONE: break;
  }
  return "none";
}

/* ---------- deterministic GEMV fixture ---------- */
struct fixture {
  fh_codebook_t cb;
  fh_vlut_gemv_desc_t desc;
  uint8_t *packed;
  float *scales;
  float *act;
  float *out_ref;
  float *out_got;
};

static void fixture_free(struct fixture *fx) {
  free(fx->packed);
  free(fx->scales);
  free(fx->act);
  free(fx->out_ref);
  free(fx->out_got);
  memset(fx, 0, sizeof(*fx));
}

static int fixture_build(struct fixture *fx, uint32_t rows, uint32_t cols) {
  memset(fx, 0, sizeof(*fx));
  const uint32_t group = 32u;
  size_t rb = fh_packed4_plane_bytes(cols, FH_LUT_NIBBLE_LOW_FIRST);
  uint32_t groups_per_row = (cols + group - 1u) / group;
  fx->packed = (uint8_t *)malloc(rb * rows);
  fx->scales = (float *)malloc((size_t)groups_per_row * rows * sizeof(float));
  fx->act = (float *)malloc((size_t)cols * sizeof(float));
  fx->out_ref = (float *)malloc((size_t)rows * sizeof(float));
  fx->out_got = (float *)malloc((size_t)rows * sizeof(float));
  uint8_t *idx = (uint8_t *)malloc(cols);
  if (!fx->packed || !fx->scales || !fx->act || !fx->out_ref || !fx->out_got || !idx) {
    free(idx);
    fixture_free(fx);
    return -1;
  }
  uint64_t rng = 0x5EED1234ABCDull;
  fx->cb.kind = FH_CB_FP32;
  for (int i = 0; i < 16; i++) fx->cb.e.f32[i] = fh_rng_range(&rng, -1.0f, 1.0f);
  for (uint32_t r = 0; r < rows; r++) {
    for (uint32_t k = 0; k < cols; k++) idx[k] = (uint8_t)(fh_rng_next(&rng) & 15u);
    if (fh_pack4(idx, cols, FH_LUT_NIBBLE_LOW_FIRST, fx->packed + rb * r, rb) != FS_OK) {
      free(idx);
      fixture_free(fx);
      return -1;
    }
  }
  free(idx);
  for (uint32_t k = 0; k < cols; k++) fx->act[k] = fh_rng_range(&rng, -1.0f, 1.0f);
  for (uint32_t g = 0; g < groups_per_row * rows; g++)
    fx->scales[g] = fh_rng_range(&rng, 0.25f, 1.25f);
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
  return 0;
}

/* ---------- live DMA-BUF roundtrip (Linux only) ---------- */
#ifdef __linux__
struct fh_dma_heap_alloc {
  uint64_t len;
  int32_t fd;
  uint32_t fd_flags;
  uint64_t heap_flags;
};
#define FH_DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0, struct fh_dma_heap_alloc)

/* Returns 1 pass, 0 fail, -1 skipped (no DMA-BUF source available). */
static int live_dmabuf_roundtrip(fh_fastrpc_backend_t *be,
                                 const fh_fastrpc_probe_report_t *rep,
                                 fh_htp_id_t primary) {
  int dmabuf_fd = -1;
  int dev = open(rep->htps[primary].device_path, O_RDWR);
  if (dev >= 0) {
    (void)ioctl(dev, FH_FASTRPC_IOCTL_INIT_ATTACH, (void *)NULL);
    fh_fastrpc_alloc_dma_buf_t alloc_req;
    memset(&alloc_req, 0, sizeof(alloc_req));
    alloc_req.fd = -1;
    alloc_req.size = 4096u;
    if (ioctl(dev, FH_FASTRPC_IOCTL_ALLOC_DMA_BUFF, &alloc_req) == 0 && alloc_req.fd >= 0)
      dmabuf_fd = alloc_req.fd;
  }
  if (dmabuf_fd < 0) {
    int heap = open("/dev/dma_heap/system", O_RDWR);
    if (heap >= 0) {
      struct fh_dma_heap_alloc heap_req;
      memset(&heap_req, 0, sizeof(heap_req));
      heap_req.len = 4096u;
      heap_req.fd = -1;
      heap_req.fd_flags = (uint32_t)O_RDWR;
      if (ioctl(heap, FH_DMA_HEAP_IOCTL_ALLOC, &heap_req) == 0 && heap_req.fd >= 0)
        dmabuf_fd = heap_req.fd;
      (void)close(heap);
    }
  }
  if (dmabuf_fd < 0) {
    if (dev >= 0) (void)close(dev);
    return -1;
  }
  fh_fastrpc_mapping_t mapping;
  int ok = 0;
  if (fh_fastrpc_map_dmabuf(be, primary, dmabuf_fd, NULL, 4096u, FH_FASTRPC_MAP_FD,
                            &mapping) == FS_OK)
    ok = (fh_fastrpc_unmap_dmabuf(be, &mapping) == FS_OK) ? 1 : 0;
  (void)close(dmabuf_fd);
  if (dev >= 0) (void)close(dev);
  return ok;
}
#else
static int live_dmabuf_roundtrip(fh_fastrpc_backend_t *be,
                                 const fh_fastrpc_probe_report_t *rep,
                                 fh_htp_id_t primary) {
  (void)be;
  (void)rep;
  (void)primary;
  return -1;
}
#endif

/* ---------- result reporting ---------- */
struct live_result {
  const char *exec_mode;
  const char *result; /* pass / fail / degraded */
  const char *dmabuf_roundtrip; /* pass / fail / skipped / not_run */
  fh_fastrpc_probe_report_t report;
  int have_report;
  uint32_t golden_passed;
  uint32_t golden_failed;
  int golden_run;
  int parity_bit_exact; /* -1 not run, 0 mismatch, 1 exact */
  fh_vlut_sharded_result_t sharded;
  int have_sharded;
  fh_session_degradation_t degradation;
  int have_degradation;
  fh_fastrpc_stats_t stats;
  int have_stats;
  int mock_open_fds_after_cleanup; /* mock mode only */
  uint32_t rows;
  uint32_t cols;
  uint32_t iters;
};

static void json_string(FILE *f, const char *s) {
  fputc('"', f);
  for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
    switch (*p) {
      case '"': fputs("\\\"", f); break;
      case '\\': fputs("\\\\", f); break;
      case '\n': fputs("\\n", f); break;
      case '\r': fputs("\\r", f); break;
      case '\t': fputs("\\t", f); break;
      default:
        if (*p < 0x20u) fprintf(f, "\\u%04x", (unsigned)*p);
        else fputc(*p, f);
        break;
    }
  }
  fputc('"', f);
}

static void emit_kv(const struct live_result *r, enum mock_mode mode) {
  printf("tool=freehexagon_vlut_live\n");
  printf("mock=%s\n", mock_mode_name(mode));
  printf("exec_mode=%s\n", r->exec_mode);
  printf("result=%s\n", r->result);
  if (r->have_report) {
    printf("fastrpc.online_htp_mask=%u\n", (unsigned)r->report.online_htp_mask);
    printf("fastrpc.single_htp_degraded=%d\n", r->report.single_htp_degraded);
    printf("fastrpc.signed_pd_degraded=%d\n", r->report.signed_pd_degraded);
    for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
      const fh_fastrpc_htp_probe_t *h = &r->report.htps[i];
      printf("fastrpc.htp%u.device_path=%s\n", (unsigned)i, h->device_path);
      printf("fastrpc.htp%u.attached=%d\n", (unsigned)i, h->attached);
      printf("fastrpc.htp%u.effective_pd=%s\n", (unsigned)i,
             fh_pd_name(h->effective_pd));
      printf("fastrpc.htp%u.hvx_128b_units=%u\n", (unsigned)i, (unsigned)h->hvx_128b_units);
      printf("fastrpc.htp%u.arch_ver=%u\n", (unsigned)i, (unsigned)h->arch_ver);
      printf("fastrpc.htp%u.diag=%s\n", (unsigned)i, h->diag);
    }
  }
  printf("golden.run=%d\n", r->golden_run);
  printf("golden.passed=%u\n", (unsigned)r->golden_passed);
  printf("golden.failed=%u\n", (unsigned)r->golden_failed);
  printf("gemv.rows=%u\n", (unsigned)r->rows);
  printf("gemv.cols=%u\n", (unsigned)r->cols);
  printf("gemv.iters=%u\n", (unsigned)r->iters);
  printf("gemv.parity_bit_exact=%d\n", r->parity_bit_exact);
  printf("dmabuf_roundtrip=%s\n", r->dmabuf_roundtrip);
  if (r->have_sharded) {
    printf("sharded.used_dual_htp=%d\n", r->sharded.used_dual_htp);
    printf("sharded.degraded_single_htp=%d\n", r->sharded.degraded_single_htp);
    printf("sharded.primary_htp=%s\n", fh_htp_name(r->sharded.primary_htp));
    printf("sharded.rows_per_htp0=%u\n", (unsigned)r->sharded.rows_per_htp[0]);
    printf("sharded.rows_per_htp1=%u\n", (unsigned)r->sharded.rows_per_htp[1]);
  }
  if (r->have_degradation) {
    printf("degradation.active_htp_mask=%u\n", (unsigned)r->degradation.active_htp_mask);
    printf("degradation.flags=%u\n", (unsigned)r->degradation.degrade_flags);
    printf("degradation.single_htp_dispatches=%llu\n",
           (unsigned long long)r->degradation.single_htp_dispatches);
    printf("degradation.dual_htp_sharded_dispatches=%llu\n",
           (unsigned long long)r->degradation.dual_htp_sharded_dispatches);
    printf("degradation.signed_pd_fallbacks=%llu\n",
           (unsigned long long)r->degradation.signed_pd_fallbacks);
    printf("degradation.host_fallback_dispatches=%llu\n",
           (unsigned long long)r->degradation.host_fallback_dispatches);
    printf("degradation.diag=%s\n", r->degradation.diag);
  }
  if (mode != MOCK_NONE)
    printf("mock.open_fds_after_cleanup=%d\n", r->mock_open_fds_after_cleanup);
}

static void emit_json(const struct live_result *r, enum mock_mode mode) {
  printf("{\"tool\":\"freehexagon_vlut_live\",\"mock\":");
  if (mode == MOCK_NONE) printf("null");
  else json_string(stdout, mock_mode_name(mode));
  printf(",\"exec_mode\":");
  json_string(stdout, r->exec_mode);
  printf(",\"result\":");
  json_string(stdout, r->result);
  printf(",\"fastrpc\":{");
  if (r->have_report) {
    printf("\"online_htp_mask\":%u,\"single_htp_degraded\":%d,\"signed_pd_degraded\":%d,"
           "\"htps\":[",
           (unsigned)r->report.online_htp_mask, r->report.single_htp_degraded,
           r->report.signed_pd_degraded);
    for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
      const fh_fastrpc_htp_probe_t *h = &r->report.htps[i];
      if (i) printf(",");
      printf("{\"device_path\":");
      json_string(stdout, h->device_path);
      printf(",\"attached\":%d,\"effective_pd\":", h->attached);
      json_string(stdout, fh_pd_name(h->effective_pd));
      printf(",\"hvx_128b_units\":%u,\"arch_ver\":%u,\"diag\":",
             (unsigned)h->hvx_128b_units, (unsigned)h->arch_ver);
      json_string(stdout, h->diag);
      printf("}");
    }
    printf("]");
  }
  printf("},\"golden\":{\"run\":%d,\"passed\":%u,\"failed\":%u}", r->golden_run,
         (unsigned)r->golden_passed, (unsigned)r->golden_failed);
  printf(",\"gemv\":{\"rows\":%u,\"cols\":%u,\"iters\":%u,\"parity_bit_exact\":%d}",
         (unsigned)r->rows, (unsigned)r->cols, (unsigned)r->iters,
         r->parity_bit_exact);
  printf(",\"dmabuf_roundtrip\":");
  json_string(stdout, r->dmabuf_roundtrip);
  printf(",\"sharded\":");
  if (r->have_sharded) {
    printf("{\"used_dual_htp\":%d,\"degraded_single_htp\":%d,\"primary_htp\":",
           r->sharded.used_dual_htp, r->sharded.degraded_single_htp);
    json_string(stdout, fh_htp_name(r->sharded.primary_htp));
    printf(",\"rows_per_htp\":[%u,%u]}", (unsigned)r->sharded.rows_per_htp[0],
           (unsigned)r->sharded.rows_per_htp[1]);
  } else {
    printf("null");
  }
  printf(",\"degradation\":");
  if (r->have_degradation) {
    printf("{\"active_htp_mask\":%u,\"flags\":%u,\"single_htp_dispatches\":%llu,"
           "\"dual_htp_sharded_dispatches\":%llu,\"signed_pd_fallbacks\":%llu,"
           "\"host_fallback_dispatches\":%llu,\"diag\":",
           (unsigned)r->degradation.active_htp_mask,
           (unsigned)r->degradation.degrade_flags,
           (unsigned long long)r->degradation.single_htp_dispatches,
           (unsigned long long)r->degradation.dual_htp_sharded_dispatches,
           (unsigned long long)r->degradation.signed_pd_fallbacks,
           (unsigned long long)r->degradation.host_fallback_dispatches);
    json_string(stdout, r->degradation.diag);
    printf("}");
  } else {
    printf("null");
  }
  printf(",\"backend_stats\":");
  if (r->have_stats) {
    printf("{\"ioctl_calls\":%llu,\"ioctl_errors\":%llu,\"mem_map_calls\":%llu,"
           "\"mmap_fallback_calls\":%llu,\"invoke2_fallbacks\":%llu,"
           "\"host_fallback_dispatches\":%llu,\"active_mappings\":%llu}",
           (unsigned long long)r->stats.ioctl_calls,
           (unsigned long long)r->stats.ioctl_errors,
           (unsigned long long)r->stats.mem_map_calls,
           (unsigned long long)r->stats.mmap_fallback_calls,
           (unsigned long long)r->stats.invoke2_fallbacks,
           (unsigned long long)r->stats.host_fallback_dispatches,
           (unsigned long long)r->stats.active_mappings);
  } else {
    printf("null");
  }
  if (mode != MOCK_NONE)
    printf(",\"mock_open_fds_after_cleanup\":%d", r->mock_open_fds_after_cleanup);
  printf("}\n");
}

int main(int argc, char **argv) {
  enum mock_mode mode = MOCK_NONE;
  const char *device0 = NULL;
  const char *device1 = NULL;
  fh_pd_policy_t pd_policy = FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED;
  uint32_t rows = 64u, cols = 256u, iters = 10u;
  int probe_only = 0, as_json = 0;

  for (int i = 1; i < argc; i++) {
    const char *a = argv[i];
    if (strcmp(a, "--help") == 0) {
      print_usage(stdout);
      return 0;
    } else if (strcmp(a, "--mock") == 0) {
      if (++i >= argc) {
        fprintf(stderr, "error: --mock needs a value\n");
        return 1;
      }
      if (strcmp(argv[i], "dual") == 0) mode = MOCK_DUAL;
      else if (strcmp(argv[i], "single") == 0) mode = MOCK_SINGLE;
      else if (strcmp(argv[i], "signed-pd") == 0) mode = MOCK_SIGNED_PD;
      else if (strcmp(argv[i], "enotty") == 0) mode = MOCK_ENOTTY;
      else {
        fprintf(stderr, "error: unknown --mock mode '%s'\n", argv[i]);
        return 1;
      }
    } else if (strcmp(a, "--device0") == 0) {
      if (++i >= argc) {
        fprintf(stderr, "error: --device0 needs a value\n");
        return 1;
      }
      device0 = argv[i];
    } else if (strcmp(a, "--device1") == 0) {
      if (++i >= argc) {
        fprintf(stderr, "error: --device1 needs a value\n");
        return 1;
      }
      device1 = argv[i];
    } else if (strcmp(a, "--pd-policy") == 0) {
      if (++i >= argc) {
        fprintf(stderr, "error: --pd-policy needs a value\n");
        return 1;
      }
      if (strcmp(argv[i], "unsigned-only") == 0) pd_policy = FH_PD_POLICY_UNSIGNED_ONLY;
      else if (strcmp(argv[i], "fallback-signed") == 0)
        pd_policy = FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED;
      else if (strcmp(argv[i], "signed-only") == 0) pd_policy = FH_PD_POLICY_SIGNED_ONLY;
      else {
        fprintf(stderr, "error: unknown --pd-policy '%s'\n", argv[i]);
        return 1;
      }
    } else if (strcmp(a, "--rows") == 0) {
      if (++i >= argc || parse_u32(argv[i], 1u, 4096u, &rows) != 0) {
        fprintf(stderr, "error: --rows needs a value in 1..4096\n");
        return 1;
      }
    } else if (strcmp(a, "--cols") == 0) {
      if (++i >= argc || parse_u32(argv[i], 1u, 8192u, &cols) != 0) {
        fprintf(stderr, "error: --cols needs a value in 1..8192\n");
        return 1;
      }
    } else if (strcmp(a, "--iters") == 0) {
      if (++i >= argc || parse_u32(argv[i], 1u, 10000u, &iters) != 0) {
        fprintf(stderr, "error: --iters needs a value in 1..10000\n");
        return 1;
      }
    } else if (strcmp(a, "--probe-only") == 0) {
      probe_only = 1;
    } else if (strcmp(a, "--json") == 0) {
      as_json = 1;
    } else {
      fprintf(stderr, "error: unknown option '%s'\n", a);
      print_usage(stderr);
      return 1;
    }
  }

  struct live_result res;
  memset(&res, 0, sizeof(res));
  res.exec_mode = "host_vlut_verifier_only";
  res.result = "fail";
  res.dmabuf_roundtrip = "not_run";
  res.parity_bit_exact = -1;
  res.rows = rows;
  res.cols = cols;
  res.iters = iters;
  int exit_code = 1;

  struct mock_state mock;
  memset(&mock, 0, sizeof(mock));
  mock.mode = mode;
  mock.next_fd = 10;
  fh_fastrpc_syscalls_t mock_sc;
  memset(&mock_sc, 0, sizeof(mock_sc));
  mock_sc.user_data = &mock;
  mock_sc.open_fn = mock_open;
  mock_sc.close_fn = mock_close;
  mock_sc.ioctl_fn = mock_ioctl;

  fh_fastrpc_config_t cfg = fh_fastrpc_config_default();
  if (device0) cfg.device_paths[FH_HTP_CDSP0] = device0;
  if (device1) cfg.device_paths[FH_HTP_CDSP1] = device1;
  cfg.pd_policy = pd_policy;
  cfg.allow_vlut_host_fallback = 1;
  cfg.syscalls = (mode != MOCK_NONE) ? &mock_sc : NULL;

  if (fh_fastrpc_probe(&cfg, &res.report) != FS_OK) {
    if (as_json) emit_json(&res, mode);
    else emit_kv(&res, mode);
    return 1;
  }
  res.have_report = 1;

  if (probe_only) {
    res.exec_mode = "probe_only";
    int any = (res.report.online_htp_mask != 0u) ? 1 : 0;
    res.result = any ? "pass" : "degraded";
    exit_code = any ? 0 : 2;
    if (as_json) emit_json(&res, mode);
    else emit_kv(&res, mode);
    return exit_code;
  }

  res.golden_run = 1;
  int golden_ok =
      (fh_golden_verify(&res.golden_passed, &res.golden_failed) == FS_OK &&
       res.golden_failed == 0u)
          ? 1
          : 0;

  struct fixture fx;
  if (fixture_build(&fx, rows, cols) != 0) {
    fprintf(stderr, "error: out of memory building GEMV fixture\n");
    if (as_json) emit_json(&res, mode);
    else emit_kv(&res, mode);
    return 1;
  }
  int ref_ok = (fh_vlut_gemv_ref(&fx.desc, fx.out_ref) == FS_OK) ? 1 : 0;

  fh_fastrpc_backend_t *be = NULL;
  fh_session_t *session = NULL;
  int live_attached = 0;
  if (res.report.online_htp_mask != 0u &&
      fh_fastrpc_backend_create(&cfg, &be) == FS_OK && be) {
    fh_session_config_t scfg = fh_session_config_default();
    scfg.mock_mode = 0;
    scfg.pd_type = (pd_policy == FH_PD_POLICY_SIGNED_ONLY) ? FH_PD_SIGNED
                                                           : FH_PD_UNSIGNED;
    if (fh_session_create(&scfg, &session) == FS_OK &&
        fh_fastrpc_backend_attach_session(be, session) == FS_OK) {
      live_attached = 1;
    }
  }

  if (live_attached) {
    res.exec_mode = "fastrpc_verified_host_vlut";
    fh_htp_id_t primary = (res.report.online_htp_mask & (1u << FH_HTP_CDSP0))
                               ? FH_HTP_CDSP0
                               : FH_HTP_CDSP1;
    int dmabuf_rc;
    if (mode != MOCK_NONE) {
      _Alignas(128) static uint8_t dummy_buf[4096];
      fh_fastrpc_mapping_t mapping;
      dmabuf_rc = 0;
      if (fh_fastrpc_map_dmabuf(be, primary, 42, dummy_buf, sizeof(dummy_buf),
                                FH_FASTRPC_MAP_FD, &mapping) == FS_OK)
        dmabuf_rc = (fh_fastrpc_unmap_dmabuf(be, &mapping) == FS_OK) ? 1 : 0;
    } else {
      dmabuf_rc = live_dmabuf_roundtrip(be, &res.report, primary);
    }
    res.dmabuf_roundtrip = (dmabuf_rc > 0) ? "pass" : ((dmabuf_rc == 0) ? "fail" : "skipped");

    int parity = ref_ok ? 1 : 0;
    for (uint32_t it = 0; it < iters && parity; it++) {
      memset(fx.out_got, 0, (size_t)rows * sizeof(float));
      fh_vlut_sharded_result_t shard;
      if (fh_vlut_session_submit_sharded(session, &fx.desc, fx.out_got, &shard) != FS_OK) {
        parity = 0;
        break;
      }
      res.sharded = shard;
      res.have_sharded = 1;
      if (memcmp(fx.out_got, fx.out_ref, (size_t)rows * sizeof(float)) != 0) parity = 0;
    }
    res.parity_bit_exact = parity;
    if (fh_session_degradation(session, &res.degradation) == FS_OK)
      res.have_degradation = 1;
    if (fh_fastrpc_backend_stats(be, &res.stats) == FS_OK) res.have_stats = 1;
    fh_session_destroy(session);
    session = NULL;
    fh_fastrpc_backend_destroy(be);
    be = NULL;
    res.mock_open_fds_after_cleanup = mock.live_fds;
    int pass = (golden_ok && parity && dmabuf_rc != 0 &&
                res.stats.active_mappings == 0u &&
                (mode == MOCK_NONE || mock.live_fds == 0))
                   ? 1
                   : 0;
    res.result = pass ? "pass" : "fail";
    exit_code = pass ? 0 : 1;
  } else {
    if (session) fh_session_destroy(session);
    if (be) fh_fastrpc_backend_destroy(be);
    res.mock_open_fds_after_cleanup = mock.live_fds;
    /* No HTP attached: still verify the host engines agree bit-exactly. */
    int parity = ref_ok ? 1 : 0;
    for (uint32_t it = 0; it < iters && parity; it++) {
      memset(fx.out_got, 0, (size_t)rows * sizeof(float));
      if (fh_vlut_gemv_hvx(&fx.desc, fx.out_got) != FS_OK) {
        parity = 0;
        break;
      }
      if (memcmp(fx.out_got, fx.out_ref, (size_t)rows * sizeof(float)) != 0) parity = 0;
    }
    res.parity_bit_exact = parity;
    res.result = (golden_ok && parity) ? "degraded" : "fail";
    exit_code = (golden_ok && parity) ? 2 : 1;
  }

  fixture_free(&fx);
  if (as_json) emit_json(&res, mode);
  else emit_kv(&res, mode);
  return exit_code;
}
