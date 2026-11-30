/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * sm8850_v81_tiled_vla_abc.c - SM8850 (Android 16, uid=2000 Enforcing)
 * Shader-Direct Tiled Adreno 840 Vulkan 1.2 <-> Hexagon v81 HMX
 * Zero-Copy AHardwareBuffer VLA Interleaved 3-Arm Benchmark.
 *
 * Eliminates the v1 17.88 ms DDR<->VTCM bottleneck via:
 *   1. Adreno 840 4-row/WG coalesced Vision Stem (f16vec4 RGBA loads +
 *      packHalf2x16 32-bit coalesced F16Crouton_TCM stores directly into
 *      the shared 16 MiB AHardwareBuffer).
 *   2. Persistent DSP VA arena mapping (remote_mem_map -> MAP_ARENA HAP_mmap2
 *      -> RUN_PROJ_VA 64B RPC with ZERO 4 MiB pra marshaling; automatic
 *      RUN_PROJ_PRA fallback if needed).
 *   3. Hexagon v81 128B HVX vmem + l2fetch DDR<->VTCM streaming with full
 *      6-phase 19.2 MHz UTIMER breakdown (inv, a_load, hmx_gemm, c_store,
 *      flush, dsp_total).
 *
 * Security: FAIL-CLOSED if geteuid()==0 in --live mode. Strictly uid=2000.
 * Zero secrets/tokens inspected or logged.
 */
#define _POSIX_C_SOURCE 200809L
#include "freehexagon_v81_tiled_abi.h"
#include "vla_tiled_spirv_embed.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <dlfcn.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#endif

#if defined(__ANDROID__)
#define VK_NO_PROTOTYPES
#include <android/hardware_buffer.h>
#include <sys/system_properties.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>
#endif

#if !defined(__hexagon__)
_Static_assert(sizeof(fh_v81_tiled_remote_arg_t) == 16u,
               "fh_v81_tiled_remote_arg_t must be 16B on 64-bit host");
#endif

/* ------------------------------------------------------------------------- */
/* Constants & 16 MiB Persistent AHardwareBuffer Arena Layout                */
/* ------------------------------------------------------------------------- */

#define VLA_FRAME_W 512u
#define VLA_FRAME_H 512u
#define VLA_FRAME_C 4u
#define VLA_FRAME_BYTES (512u * 512u * 4u * 2u)       /* 2 MiB */
#define VLA_STEM_BYTES  ((1024u * 16u + 1024u) * 2u)  /* 34 KiB */
#define VLA_K 1024u
#define VLA_N 1024u
#define VLA_WPROJ_BYTES (1024u * 1024u * 2u)          /* 2 MiB */
#define VLA_MISMATCH_TOL 2e-3

#define AHB_ARENA_BYTES (16u * 1024u * 1024u)         /* 16 MiB */
#define AHB_SLICE_BYTES (2u * 1024u * 1024u)          /* 2 MiB per tensor */
#define OFF_A_CROUTON   (0u * AHB_SLICE_BYTES)        /* +0 MiB */
#define OFF_C_ARM_A     (1u * AHB_SLICE_BYTES)        /* +2 MiB */
#define OFF_A_ROW       (2u * AHB_SLICE_BYTES)        /* +4 MiB */
#define OFF_A_PACKED    (3u * AHB_SLICE_BYTES)        /* +6 MiB */
#define OFF_C_ARM_B     (4u * AHB_SLICE_BYTES)        /* +8 MiB */
#define OFF_C_ARM_C     (5u * AHB_SLICE_BYTES)        /* +10 MiB */

#define FH_DSPRPC_CONTROL_UNSIGNED_MODULE 8u
#define FH_CDSP_DOMAIN_ID 3
#define FH_FASTRPC_MAP_FD 2

/* ------------------------------------------------------------------------- */
/* Timing, Helpers & FP16 Reference                                          */
/* ------------------------------------------------------------------------- */

static double now_us(void) {
  struct timespec ts;
  (void)clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static void *xalloc128(size_t n) {
  void *p = NULL;
  size_t sz = (n < 128u) ? 128u : n;
  if (posix_memalign(&p, 128u, sz) != 0) return NULL;
  memset(p, 0, sz);
  return p;
}

static void json_escape(const char *src, char *dst, size_t cap) {
  size_t o = 0u;
  if (cap == 0u) return;
  if (src == NULL) { dst[0] = '\0'; return; }
  while (*src && o + 2u < cap) {
    unsigned char c = (unsigned char)*src++;
    if (c == '"' || c == '\\') {
      if (o + 3u >= cap) break;
      dst[o++] = '\\';
      dst[o++] = (char)c;
    } else if (c == '\n') {
      if (o + 3u >= cap) break;
      dst[o++] = '\\';
      dst[o++] = 'n';
    } else if (c < 0x20u) {
      dst[o++] = ' ';
    } else {
      dst[o++] = (char)c;
    }
  }
  dst[o] = '\0';
}

static float f32_from_bits(uint32_t u) { float f; memcpy(&f, &u, 4u); return f; }
static uint32_t bits_from_f32(float f) { uint32_t u; memcpy(&u, &f, 4u); return u; }

static float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
  uint32_t frac = (uint32_t)(h & 0x03FFu);
  if (exp == 0u) {
    if (frac == 0u) return f32_from_bits(sign);
    while ((frac & 0x0400u) == 0u) { frac <<= 1; exp--; }
    exp++;
    frac &= 0x03FFu;
    return f32_from_bits(sign | ((exp + 112u) << 23) | (frac << 13));
  }
  if (exp == 31u) return f32_from_bits(sign | 0x7F800000u | (frac << 13));
  return f32_from_bits(sign | ((exp + 112u) << 23) | (frac << 13));
}

static uint16_t f32_to_f16(float f) {
  uint32_t u = bits_from_f32(f);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127;
  uint32_t frac = u & 0x007FFFFFu;
  if (exp == 128) return (uint16_t)(sign | 0x7C00u | (frac != 0u ? 0x0200u : 0u));
  if (exp > 15) return (uint16_t)(sign | 0x7C00u);
  if (exp < -14) {
    int32_t shift = -14 - exp;
    if (shift > 10) return (uint16_t)sign;
    return (uint16_t)(sign | ((0x00800000u | frac) >> (shift + 13)));
  }
  {
    uint32_t mant = frac >> 13, rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
      mant++;
      if (mant == 0x0400u) {
        mant = 0u;
        exp++;
        if (exp > 15) return (uint16_t)(sign | 0x7C00u);
      }
    }
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | mant);
  }
}

static inline uint32_t crouton_idx(uint32_t m, uint32_t c) {
  return (((m >> 2) & 7u) << 7) | (((m >> 1) & 1u) << 6) |
         ((c & 31u) << 1) | (m & 1u);
}

static void fh_pack_f16_a(const uint16_t *a_mk, uint32_t m, uint32_t k,
                          uint16_t *out) {
  uint32_t m_tiles = (m + 31u) >> 5, k_tiles = (k + 31u) >> 5;
  uint32_t mt, kt, r, c;
  for (mt = 0u; mt < m_tiles; mt++) {
    for (kt = 0u; kt < k_tiles; kt++) {
      uint16_t *tile = out + ((size_t)mt * k_tiles + kt) * 1024u;
      for (r = 0u; r < 32u; r++) {
        uint32_t gm = mt * 32u + r;
        for (c = 0u; c < 32u; c++) {
          uint32_t gk = kt * 32u + c;
          tile[crouton_idx(r, c)] =
              (gm < m && gk < k) ? a_mk[(size_t)gm * k + gk] : 0u;
        }
      }
    }
  }
}

static void fh_unpack_f16_c(const uint16_t *in, uint32_t m, uint32_t n,
                            uint16_t *out) {
  uint32_t m_tiles = (m + 31u) >> 5, n_tiles = (n + 31u) >> 5;
  uint32_t mt, nt, r, oc;
  for (mt = 0u; mt < m_tiles; mt++) {
    for (nt = 0u; nt < n_tiles; nt++) {
      const uint16_t *tile = in + ((size_t)mt * n_tiles + nt) * 1024u;
      for (r = 0u; r < 32u; r++) {
        uint32_t gm = mt * 32u + r;
        if (gm >= m) continue;
        for (oc = 0u; oc < 32u; oc++) {
          uint32_t gn = nt * 32u + oc;
          if (gn < n) out[(size_t)gm * n + gn] = tile[crouton_idx(r, oc)];
        }
      }
    }
  }
}

/* ------------------------------------------------------------------------- */
/* Deterministic Dataset & Independent Scalar FP32 Reference Oracle          */
/* ------------------------------------------------------------------------- */

static uint32_t g_lcg;
static float lcg_range(float lo, float hi) {
  g_lcg = g_lcg * 1664525u + 1013904223u;
  float u = (float)((g_lcg >> 8) & 0xFFFFFFu) / 16777216.0f;
  return lo + (hi - lo) * u;
}

typedef struct {
  uint16_t *frame;
  float *frame_f32;
  uint16_t *stem;
  uint16_t *wproj;
} vla_data_t;

static int data_init(vla_data_t *d) {
  size_t i, nf = (size_t)VLA_FRAME_W * VLA_FRAME_H * VLA_FRAME_C;
  memset(d, 0, sizeof(*d));
  d->frame = (uint16_t *)malloc(nf * 2u);
  d->frame_f32 = (float *)malloc(nf * 4u);
  d->stem = (uint16_t *)malloc(VLA_STEM_BYTES);
  d->wproj = (uint16_t *)malloc(VLA_WPROJ_BYTES);
  if (!d->frame || !d->frame_f32 || !d->stem || !d->wproj) return -1;
  g_lcg = 0x88500001u;
  for (i = 0; i < nf; i++) {
    float v = lcg_range(-0.5f, 0.5f);
    d->frame[i] = f32_to_f16(v);
    d->frame_f32[i] = f16_to_f32(d->frame[i]);
  }
  g_lcg = 0x88500002u;
  for (i = 0; i < 1024u * 16u; i++) d->stem[i] = f32_to_f16(lcg_range(-0.18f, 0.18f));
  for (i = 0; i < 1024u; i++) d->stem[16384u + i] = f32_to_f16(lcg_range(-0.05f, 0.05f));
  g_lcg = 0x88500003u;
  for (i = 0; i < 1024u * 1024u; i++) d->wproj[i] = f32_to_f16(lcg_range(-0.08f, 0.08f));
  return 0;
}

static void data_free(vla_data_t *d) {
  free(d->frame);
  free(d->frame_f32);
  free(d->stem);
  free(d->wproj);
  memset(d, 0, sizeof(*d));
}

static void shape_geom(uint32_t m, uint32_t *grid_w, uint32_t *patch,
                       uint32_t *block) {
  *grid_w = (m == 256u) ? 16u : 32u;
  *patch = (m == 256u) ? 32u : 16u;
  *block = (m == 256u) ? 8u : 4u;
}

static void host_stem(const vla_data_t *d, uint32_t m_total, uint16_t *a_out,
                      int crouton) {
  static const float gain[4] = {1.05f, 0.95f, 1.10f, 0.90f};
  static const float biasv[4] = {0.02f, -0.02f, 0.01f, -0.01f};
  static const float wgt[9] = {1, 2, 1, 2, 4, 2, 1, 2, 1};
  uint32_t grid_w, patch, block, m;
  shape_geom(m_total, &grid_w, &patch, &block);
  for (m = 0u; m < m_total; m++) {
    uint32_t py = m / grid_w, px = m % grid_w, sb, oc;
    float sbuf[64];
    for (sb = 0u; sb < 16u; sb++) {
      uint32_t by = sb >> 2, bx = sb & 3u, c, yy, xx;
      int32_t y0 = (int32_t)(py * patch + by * block);
      int32_t x0 = (int32_t)(px * patch + bx * block);
      for (c = 0u; c < 4u; c++) {
        float sum = 0.0f;
        for (yy = 0u; yy < block; yy++) {
          for (xx = 0u; xx < block; xx++) {
            int32_t y = y0 + (int32_t)yy, x = x0 + (int32_t)xx, dy, dx;
            float acc = 0.0f;
            for (dy = -1; dy <= 1; dy++) {
              for (dx = -1; dx <= 1; dx++) {
                int32_t cy = y + dy < 0 ? 0 : (y + dy > 511 ? 511 : y + dy);
                int32_t cx = x + dx < 0 ? 0 : (x + dx > 511 ? 511 : x + dx);
                acc += wgt[(dy + 1) * 3 + (dx + 1)] *
                       d->frame_f32[((size_t)cy * 512u + (size_t)cx) * 4u + c];
              }
            }
            sum += (acc * (1.0f / 16.0f)) * gain[c] + biasv[c];
          }
        }
        sbuf[sb * 4u + c] = f16_to_f32(f32_to_f16(sum / (float)(block * block)));
      }
    }
    for (oc = 0u; oc < 1024u; oc++) {
      uint32_t g = oc >> 8, j;
      float acc = f16_to_f32(d->stem[16384u + oc]);
      for (j = 0u; j < 16u; j++) {
        acc += sbuf[g * 16u + j] * f16_to_f32(d->stem[oc * 16u + j]);
      }
      if (acc < 0.0f) acc = 0.0f;
      if (crouton) {
        uint16_t *tile = a_out + ((size_t)(m >> 5) * 32u + (oc >> 5)) * 1024u;
        tile[crouton_idx(m & 31u, oc & 31u)] = f32_to_f16(acc);
      } else {
        a_out[(size_t)m * 1024u + oc] = f32_to_f16(acc);
      }
    }
  }
}

static void oracle_proj(const vla_data_t *d, const uint16_t *a_row, uint32_t m,
                        uint16_t *c_row) {
  uint32_t n, r, k;
  float wf[1024];
  float *af = (float *)malloc((size_t)m * 1024u * sizeof(float));
  size_t i, total = (size_t)m * 1024u;
  if (af == NULL) {
    for (i = 0; i < total; i++) c_row[i] = 0u;
    return;
  }
  for (i = 0; i < total; i++) af[i] = f16_to_f32(a_row[i]);
  for (n = 0u; n < 1024u; n++) {
    for (k = 0u; k < 1024u; k++) {
      wf[k] = f16_to_f32(d->wproj[(size_t)n * 1024u + k]);
    }
    for (r = 0u; r < m; r++) {
      const float *ar = af + (size_t)r * 1024u;
      float acc = 0.0f;
      for (k = 0u; k < 1024u; k++) acc += ar[k] * wf[k];
      c_row[(size_t)r * 1024u + n] = f32_to_f16(acc);
    }
  }
  free(af);
}

static void mock_proj_crouton(const vla_data_t *d, const uint16_t *a_row,
                              uint32_t m, uint16_t *c_crouton) {
  uint16_t *tmp = (uint16_t *)malloc((size_t)m * 1024u * 2u);
  uint32_t r, n;
  if (tmp == NULL) return;
  oracle_proj(d, a_row, m, tmp);
  for (r = 0u; r < m; r++) {
    for (n = 0u; n < 1024u; n++) {
      uint16_t *tile = c_crouton + ((size_t)(r >> 5) * 32u + (n >> 5)) * 1024u;
      tile[crouton_idx(r & 31u, n & 31u)] = tmp[(size_t)r * 1024u + n];
    }
  }
  free(tmp);
}

/* ------------------------------------------------------------------------- */
/* Parity & Timing Statistics (including 6-phase DSP UTIMER sub-timers)      */
/* ------------------------------------------------------------------------- */

typedef struct {
  double max_abs_err;
  double nmse;
  uint64_t mismatches;
  uint64_t nan_inf_count;
  int parity_ok;
} parity_t;

static void parity_check(const uint16_t *c_crouton, const uint16_t *ref_row,
                         uint32_t m, parity_t *p) {
  uint16_t *row = (uint16_t *)malloc((size_t)m * 1024u * 2u);
  size_t i, n = (size_t)m * 1024u;
  double se = 0.0, sr = 0.0;
  memset(p, 0, sizeof(*p));
  if (row == NULL) {
    p->parity_ok = 0;
    p->mismatches = n;
    return;
  }
  fh_unpack_f16_c(c_crouton, m, 1024u, row);
  for (i = 0; i < n; i++) {
    float a = f16_to_f32(row[i]);
    float b = f16_to_f32(ref_row[i]);
    double diff;
    if (isnan(a) || isinf(a)) p->nan_inf_count++;
    diff = (double)a - (double)b;
    if (fabs(diff) > p->max_abs_err) p->max_abs_err = fabs(diff);
    if (fabs(diff) > VLA_MISMATCH_TOL) p->mismatches++;
    se += diff * diff;
    sr += (double)b * (double)b;
  }
  p->nmse = (sr > 0.0) ? (se / sr) : se;
  p->parity_ok =
      (p->mismatches == 0u && p->nmse <= 1e-5 && p->nan_inf_count == 0u) ? 1 : 0;
  free(row);
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x < y) ? -1 : ((x > y) ? 1 : 0);
}

static double calc_p50(double *vals, uint32_t n) {
  if (n == 0u) return 0.0;
  qsort(vals, n, sizeof(double), cmp_double);
  return vals[(uint32_t)((n - 1u) * 50u / 100u)];
}

typedef struct {
  int ran;
  double p50_us, p95_us, p99_us, min_us, mean_us, fps;
  double stem_p50_us, handoff_p50_us, proj_p50_us;
  /* 6 mandatory DSP 19.2 MHz UTIMER sub-timers (p50 us) */
  double t_inv_us;
  double t_a_load_us;
  double t_hmx_gemm_us;
  double t_c_store_us;
  double t_flush_us;
  double t_dsp_total_us;
  double t_hmx_pure_us;
  uint64_t host_copy_bytes;
  int hmx_used;
  int sync_fd_used;
  int used_hvx_copy;
  int used_l2fetch;
  uint32_t used_va_mode;
  uint32_t m_strips;
  parity_t par;
} arm_stats_t;

static void stats_fill(double *samples, uint32_t n, arm_stats_t *s) {
  uint32_t i;
  double sum = 0.0;
  if (n == 0u) return;
  qsort(samples, n, sizeof(double), cmp_double);
  for (i = 0u; i < n; i++) sum += samples[i];
  s->min_us = samples[0];
  s->mean_us = sum / (double)n;
  s->p50_us = samples[(uint32_t)((n - 1u) * 50u / 100u)];
  s->p95_us = samples[(uint32_t)((n - 1u) * 95u / 100u)];
  s->p99_us = samples[(uint32_t)((n - 1u) * 99u / 100u)];
  s->fps = (s->mean_us > 0.0) ? (1e6 / s->mean_us) : 0.0;
}

/* ------------------------------------------------------------------------- */
/* DMA-BUF Cache Sync & End-of-Frame Touch                                   */
/* ------------------------------------------------------------------------- */

#if defined(__linux__)
struct fh_dma_buf_sync { uint64_t flags; };
#define FH_DMA_BUF_IOCTL_SYNC _IOW('b', 0, struct fh_dma_buf_sync)
#define FH_DMA_BUF_SYNC_READ  (1ull << 0)
#define FH_DMA_BUF_SYNC_WRITE (2ull << 0)
#define FH_DMA_BUF_SYNC_RW    (FH_DMA_BUF_SYNC_READ | FH_DMA_BUF_SYNC_WRITE)
#define FH_DMA_BUF_SYNC_START (0ull << 2)
#define FH_DMA_BUF_SYNC_END   (1ull << 2)
static void dma_sync_fd(int fd, uint64_t flags) {
  struct fh_dma_buf_sync s;
  if (fd < 0) return;
  s.flags = flags;
  (void)ioctl(fd, FH_DMA_BUF_IOCTL_SYNC, &s);
}
#else
#define FH_DMA_BUF_SYNC_READ  1ull
#define FH_DMA_BUF_SYNC_WRITE 2ull
#define FH_DMA_BUF_SYNC_RW    3ull
#define FH_DMA_BUF_SYNC_START 0ull
#define FH_DMA_BUF_SYNC_END   4ull
static void dma_sync_fd(int fd, uint64_t flags) { (void)fd; (void)flags; }
#endif

static volatile uint32_t g_checksum_sink;
static void frame_sync_touch(int fd, const uint16_t *c_ptr, size_t c_elems) {
  dma_sync_fd(fd, FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_READ);
  if (c_ptr != NULL && c_elems > 0u) {
    g_checksum_sink ^= (uint32_t)c_ptr[0] | ((uint32_t)c_ptr[c_elems - 1u] << 16);
  }
  dma_sync_fd(fd, FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_READ);
}

/* ------------------------------------------------------------------------- */
/* Environment Audit (Strict uid=2000 Enforcing)                             */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t uid;
  uint32_t euid;
  char selinux_enforce[32];
  char ro_build_type[64];
  char ro_build_release[64];
  char ro_soc_model[64];
  char ro_board_platform[64];
} env_audit_t;

static void read_small_file(const char *path, char *out, size_t cap) {
  int fd;
  ssize_t n;
  if (cap == 0u) return;
  out[0] = '\0';
  fd = open(path, O_RDONLY);
  if (fd < 0) { snprintf(out, cap, "err:%d", errno); return; }
  n = read(fd, out, cap - 1u);
  close(fd);
  if (n < 0) { snprintf(out, cap, "err:%d", errno); return; }
  out[n] = '\0';
  while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r')) out[--n] = '\0';
}

static void read_android_prop(const char *key, char *out, size_t cap) {
  if (cap == 0u) return;
  out[0] = '\0';
#if defined(__ANDROID__)
  {
    char val[PROP_VALUE_MAX];
    int len = __system_property_get(key, val);
    if (len > 0) snprintf(out, cap, "%s", val);
  }
#else
  (void)key;
  snprintf(out, cap, "host-mock");
#endif
}

static void collect_env(env_audit_t *e, int mock) {
  memset(e, 0, sizeof(*e));
  e->uid = (uint32_t)getuid();
  e->euid = (uint32_t)geteuid();
  if (mock) {
    snprintf(e->selinux_enforce, sizeof(e->selinux_enforce), "mock");
    snprintf(e->ro_build_type, sizeof(e->ro_build_type), "mock");
    snprintf(e->ro_build_release, sizeof(e->ro_build_release), "mock");
    snprintf(e->ro_soc_model, sizeof(e->ro_soc_model), "SM8850-mock");
    snprintf(e->ro_board_platform, sizeof(e->ro_board_platform), "canoe-mock");
    return;
  }
  read_small_file("/sys/fs/selinux/enforce", e->selinux_enforce,
                  sizeof(e->selinux_enforce));
  read_android_prop("ro.build.type", e->ro_build_type, sizeof(e->ro_build_type));
  read_android_prop("ro.build.version.release", e->ro_build_release,
                    sizeof(e->ro_build_release));
  read_android_prop("ro.soc.model", e->ro_soc_model, sizeof(e->ro_soc_model));
  read_android_prop("ro.board.platform", e->ro_board_platform,
                    sizeof(e->ro_board_platform));
}

/* ------------------------------------------------------------------------- */
/* libcdsprpc.so Dynamic Loader & 3-Tier Zero-Marshaling v81 HMX Session     */
/* ------------------------------------------------------------------------- */

typedef struct { int domain; int enable; } fh_unsigned_req_t;
typedef int (*pfn_sess_ctl_t)(uint32_t req, void *data, uint32_t datalen);
typedef int (*pfn_open64_t)(const char *name, uint64_t *ph);
typedef int (*pfn_invoke64_t)(uint64_t h, uint32_t sc, fh_v81_tiled_remote_arg_t *pra);
typedef int (*pfn_close64_t)(uint64_t h);
typedef int (*pfn_fastrpc_mmap_t)(int domain, int fd, void *addr, int offset,
                                  size_t length, int flags);
typedef int (*pfn_fastrpc_munmap_t)(int domain, int fd, void *addr, size_t length);
typedef void (*pfn_reg_buf_attr_t)(void *buf, int size, int fd, int attr);
typedef int (*pfn_remote_mem_map_t)(int domain, int fd, int flags,
                                    uint64_t vaddrin, size_t size,
                                    uint64_t *vaddrout);
typedef int (*pfn_remote_mem_unmap_t)(int domain, uint64_t vaddrin, size_t size);

typedef struct {
  int mock;
  void *dl;
  char loaded_path[256];
  char uri_used[256];
  pfn_sess_ctl_t session_control;
  pfn_sess_ctl_t handle_control;
  pfn_open64_t handle64_open;
  pfn_invoke64_t handle64_invoke;
  pfn_close64_t handle64_close;
  pfn_fastrpc_mmap_t fastrpc_mmap;
  pfn_fastrpc_munmap_t fastrpc_munmap;
  pfn_reg_buf_attr_t register_buf_attr;
  pfn_remote_mem_map_t remote_mem_map;
  pfn_remote_mem_unmap_t remote_mem_unmap;
  uint64_t handle;
  int unsigned_pd_rc;
  int open_rc;
  int ping_rc;
  int crm_rc;
  int pwr_rc;
  int load_w_rc;
  int remote_mem_map_rc;
  int fastrpc_mmap_rc;
  int map_arena_rc;
  int fastrpc_mapped;
  int remote_mem_mapped;
  int arena_mapped_dsp;
  uint64_t arena_dsp_va;
  /* Active transport: 1=remote_mem_map_va, 2=hap_mmap2_arena_va, 0=pra_fallback */
  int transport_mode;
  char transport_name[64];
  int hmx_ready;
  fh_v81_tiled_ping_out_t ping_out;
  fh_v81_tiled_crm_out_t crm_out;
  fh_v81_tiled_power_out_t pwr_out;
  fh_v81_tiled_load_w_out_t load_w_out;
  fh_v81_tiled_map_arena_out_t map_arena_out;
  fh_v81_tiled_proj_va_in_t *va_in_buf;
  fh_v81_tiled_proj_pra_in_t *pra_in_buf;
  fh_v81_tiled_proj_out_t *pout_buf;
  char err[256];
} dsp_ctx_t;

#if defined(__linux__)
static void prepend_env_path(const char *name, const char *dir) {
  const char *old = getenv(name);
  char buf[2048];
  if (old != NULL && old[0] != '\0') {
    snprintf(buf, sizeof(buf), "%s;%s", dir, old);
  } else {
    snprintf(buf, sizeof(buf),
             "%s;/usr/lib/rfsa/adsp;/dsp;/system/lib/rfsa/adsp",
             dir);
  }
  (void)setenv(name, buf, 1);
}
#endif

static int dsp_invoke(dsp_ctx_t *d, uint32_t sc, fh_v81_tiled_remote_arg_t *pra) {
  if (d->mock) {
    return fh_v81_tiled_skel_handle_invoke(d->handle, sc, pra);
  }
  if (d->handle64_invoke == NULL) return -1;
  return d->handle64_invoke(d->handle, sc, pra);
}

static int dsp_init(dsp_ctx_t *d, int mock, const char *lib_dir,
                    const char *skel_name, const vla_data_t *data) {
  memset(d, 0, sizeof(*d));
  d->mock = mock;
  d->unsigned_pd_rc = -1;
  d->open_rc = -1;
  d->ping_rc = -1;
  d->crm_rc = -1;
  d->pwr_rc = -1;
  d->load_w_rc = -1;
  d->remote_mem_map_rc = -1;
  d->fastrpc_mmap_rc = -1;
  d->map_arena_rc = -1;
  snprintf(d->transport_name, sizeof(d->transport_name), "unmapped");

  d->va_in_buf = (fh_v81_tiled_proj_va_in_t *)xalloc128(sizeof(*d->va_in_buf));
  d->pra_in_buf = (fh_v81_tiled_proj_pra_in_t *)xalloc128(sizeof(*d->pra_in_buf));
  d->pout_buf = (fh_v81_tiled_proj_out_t *)xalloc128(sizeof(*d->pout_buf));
  if (!d->va_in_buf || !d->pra_in_buf || !d->pout_buf) {
    snprintf(d->err, sizeof(d->err), "oom pra buffers");
    return -1;
  }

  if (mock) {
    snprintf(d->loaded_path, sizeof(d->loaded_path), "mock");
    snprintf(d->uri_used, sizeof(d->uri_used), "%s", FH_V81_TILED_URI_UNSIGNED);
    d->unsigned_pd_rc = 0;
    d->open_rc = 0;
    d->handle = 1ull;
  } else {
#if defined(__linux__)
    static const char *const cands[] = {
        "libcdsprpc.so",
        "libcdsprpc.so.1",
        "/usr/lib/libcdsprpc.so.1",
    };
    size_t i;
    prepend_env_path("ADSP_LIBRARY_PATH", lib_dir);
    prepend_env_path("DSP_LIBRARY_PATH", lib_dir);
    for (i = 0u; i < sizeof(cands) / sizeof(cands[0]); i++) {
      d->dl = dlopen(cands[i], RTLD_NOW | RTLD_LOCAL);
      if (d->dl != NULL) {
        snprintf(d->loaded_path, sizeof(d->loaded_path), "%s", cands[i]);
        break;
      }
    }
    if (d->dl == NULL) {
      snprintf(d->err, sizeof(d->err), "dlopen(libcdsprpc.so) failed");
      return -1;
    }
    *(void **)&d->session_control = dlsym(d->dl, "remote_session_control");
    *(void **)&d->handle_control = dlsym(d->dl, "remote_handle_control");
    *(void **)&d->handle64_open = dlsym(d->dl, "remote_handle64_open");
    *(void **)&d->handle64_invoke = dlsym(d->dl, "remote_handle64_invoke");
    *(void **)&d->handle64_close = dlsym(d->dl, "remote_handle64_close");
    *(void **)&d->fastrpc_mmap = dlsym(d->dl, "fastrpc_mmap");
    *(void **)&d->fastrpc_munmap = dlsym(d->dl, "fastrpc_munmap");
    *(void **)&d->register_buf_attr = dlsym(d->dl, "remote_register_buf_attr");
    *(void **)&d->remote_mem_map = dlsym(d->dl, "remote_mem_map");
    *(void **)&d->remote_mem_unmap = dlsym(d->dl, "remote_mem_unmap");
    if (!d->handle64_open || !d->handle64_invoke || !d->handle64_close) {
      snprintf(d->err, sizeof(d->err), "libcdsprpc missing remote_handle64_*");
      return -1;
    }
    {
      fh_unsigned_req_t ureq;
      ureq.domain = FH_CDSP_DOMAIN_ID;
      ureq.enable = 1;
      if (d->session_control != NULL) {
        d->unsigned_pd_rc = d->session_control(
            FH_DSPRPC_CONTROL_UNSIGNED_MODULE, &ureq, (uint32_t)sizeof(ureq));
      } else if (d->handle_control != NULL) {
        d->unsigned_pd_rc = d->handle_control(
            FH_DSPRPC_CONTROL_UNSIGNED_MODULE, &ureq, (uint32_t)sizeof(ureq));
      }
    }
    {
      char uris[3][256];
      size_t u;
      snprintf(uris[0], sizeof(uris[0]),
               "%s:///%s?fh_v81_tiled_skel_handle_invoke&_modver=1.0&_dom=cdsp&_unsignedpd=1",
               "file", skel_name);
      snprintf(uris[1], sizeof(uris[1]),
               "%s:///%s?fh_v81_tiled_skel_handle_invoke&_modver=1.0&_dom=cdsp",
               "file", skel_name);
      snprintf(uris[2], sizeof(uris[2]),
               "%s:///%s?fh_v81_tiled_skel_handle_invoke&_modver=1.0",
               "file", skel_name);
      for (u = 0u; u < 3u; u++) {
        uint64_t h = 0ull;
        d->open_rc = d->handle64_open(uris[u], &h);
        if (d->open_rc == 0 && h != 0ull) {
          d->handle = h;
          snprintf(d->uri_used, sizeof(d->uri_used), "%s", uris[u]);
          break;
        }
      }
      if (d->handle == 0ull) {
        snprintf(d->err, sizeof(d->err), "remote_handle64_open(%s) rc=%d",
                 skel_name, d->open_rc);
        return -1;
      }
    }
#else
    (void)lib_dir; (void)skel_name;
    snprintf(d->err, sizeof(d->err), "live mode requires Android/Linux");
    return -1;
#endif
  }

  /* 1. PING */
  {
    fh_v81_tiled_ping_in_t *in = (fh_v81_tiled_ping_in_t *)xalloc128(sizeof(*in));
    fh_v81_tiled_ping_out_t *out = (fh_v81_tiled_ping_out_t *)xalloc128(sizeof(*out));
    fh_v81_tiled_remote_arg_t pra[2];
    if (!in || !out) { free(in); free(out); return -1; }
    in->magic = FH_V81_TILED_MAGIC;
    in->flags = FH_V81_TILED_PING_F_TURBO | FH_V81_TILED_PING_F_HVX;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = in;  pra[0].len = sizeof(*in);
    pra[1].buf = out; pra[1].len = sizeof(*out);
    d->ping_rc = dsp_invoke(
        d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_PING, 1u, 1u), pra);
    d->ping_out = *out;
    free(in); free(out);
    if (d->ping_rc != 0 || d->ping_out.magic != FH_V81_TILED_MAGIC) {
      snprintf(d->err, sizeof(d->err), "PING failed rc=%d", d->ping_rc);
      return -1;
    }
  }

  /* 2. CRM acquire BEFORE HMX_POWER */
  {
    fh_v81_tiled_crm_in_t *in = (fh_v81_tiled_crm_in_t *)xalloc128(sizeof(*in));
    fh_v81_tiled_crm_out_t *out = (fh_v81_tiled_crm_out_t *)xalloc128(sizeof(*out));
    fh_v81_tiled_remote_arg_t pra[2];
    if (!in || !out) { free(in); free(out); return -1; }
    in->magic = FH_V81_TILED_MAGIC;
    in->vtcm_req_mb = 8u;
    in->timeout_us = 2000000u;
    in->test_lock = 0u;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = in;  pra[0].len = sizeof(*in);
    pra[1].buf = out; pra[1].len = sizeof(*out);
    d->crm_rc = dsp_invoke(
        d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_HMX_CRM, 1u, 1u), pra);
    d->crm_out = *out;
    free(in); free(out);
    if (d->crm_rc != 0 || d->crm_out.status != FH_V81_TILED_OK) {
      snprintf(d->err, sizeof(d->err), "HMX_CRM failed rc=%d status=%d",
               d->crm_rc, (int)d->crm_out.status);
      return -1;
    }
  }

  /* 3. HMX_POWER (HAP_power_set_HMX_v2 on unified power context) */
  {
    fh_v81_tiled_power_in_t *in = (fh_v81_tiled_power_in_t *)xalloc128(sizeof(*in));
    fh_v81_tiled_power_out_t *out = (fh_v81_tiled_power_out_t *)xalloc128(sizeof(*out));
    fh_v81_tiled_remote_arg_t pra[2];
    if (!in || !out) { free(in); free(out); return -1; }
    in->magic = FH_V81_TILED_MAGIC;
    in->flags = FH_V81_TILED_PWR_F_ALL_FALLBACK;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = in;  pra[0].len = sizeof(*in);
    pra[1].buf = out; pra[1].len = sizeof(*out);
    d->pwr_rc = dsp_invoke(
        d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_HMX_POWER, 1u, 1u), pra);
    d->pwr_out = *out;
    free(in); free(out);
    if (d->pwr_rc != 0 || d->pwr_out.status != FH_V81_TILED_OK ||
        d->pwr_out.hmx_mode_used == 0u) {
      snprintf(d->err, sizeof(d->err), "HMX_POWER failed rc=%d status=%d mode=%u",
               d->pwr_rc, (int)d->pwr_out.status, (unsigned)d->pwr_out.hmx_mode_used);
      return -1;
    }
  }

  /* 4. LOAD_W: cache W_proj[1024,1024] + bs256 once in VTCM */
  {
    fh_v81_tiled_load_w_in_t *in = (fh_v81_tiled_load_w_in_t *)xalloc128(sizeof(*in));
    fh_v81_tiled_load_w_out_t *out = (fh_v81_tiled_load_w_out_t *)xalloc128(sizeof(*out));
    void *wb = xalloc128(VLA_WPROJ_BYTES);
    fh_v81_tiled_remote_arg_t pra[3];
    if (!in || !out || !wb) { free(in); free(out); free(wb); return -1; }
    memcpy(wb, data->wproj, VLA_WPROJ_BYTES);
    in->magic = FH_V81_TILED_MAGIC;
    in->n = VLA_N;
    in->k = VLA_K;
    in->flags = 0u;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = in;  pra[0].len = sizeof(*in);
    pra[1].buf = wb;  pra[1].len = VLA_WPROJ_BYTES;
    pra[2].buf = out; pra[2].len = sizeof(*out);
    d->load_w_rc = dsp_invoke(
        d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_LOAD_W, 2u, 1u), pra);
    d->load_w_out = *out;
    free(in); free(out); free(wb);
    if (d->load_w_rc != 0 || d->load_w_out.status != FH_V81_TILED_OK) {
      snprintf(d->err, sizeof(d->err), "LOAD_W failed rc=%d status=%d",
               d->load_w_rc, (int)d->load_w_out.status);
      return -1;
    }
  }

  d->hmx_ready = 1;
  return 0;
}

static int dsp_map_arena(dsp_ctx_t *d, int dmabuf_fd, void *cpu_va, size_t size,
                         int force_pra) {
  if (d->mock) {
    fh_v81_tiled_map_arena_in_t *in =
        (fh_v81_tiled_map_arena_in_t *)xalloc128(sizeof(*in));
    fh_v81_tiled_map_arena_out_t *out =
        (fh_v81_tiled_map_arena_out_t *)xalloc128(sizeof(*out));
    fh_v81_tiled_remote_arg_t pra[2];
    fh_v81_tiled_host_set_mock_arena(cpu_va, size);
    d->fastrpc_mmap_rc = 0;
    if (!force_pra && in && out) {
      in->magic = FH_V81_TILED_MAGIC;
      in->fd = 0u;
      in->size = (uint64_t)size;
      in->prot = FH_V81_HAP_PROT_READ | FH_V81_HAP_PROT_WRITE |
                 FH_V81_HAP_MEM_CACHE_WRITEBACK;
      memset(pra, 0, sizeof(pra));
      pra[0].buf = in;  pra[0].len = sizeof(*in);
      pra[1].buf = out; pra[1].len = sizeof(*out);
      d->map_arena_rc = dsp_invoke(
          d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_MAP_ARENA, 1u, 1u),
          pra);
      d->map_arena_out = *out;
      if (d->map_arena_rc == 0 && d->map_arena_out.status == FH_V81_TILED_OK) {
        d->arena_mapped_dsp = 1;
        d->arena_dsp_va = d->map_arena_out.arena_dsp_va;
        d->transport_mode = 2;
        snprintf(d->transport_name, sizeof(d->transport_name), "mock_arena_va");
      }
    }
    free(in); free(out);
    if (d->transport_mode == 0) {
      snprintf(d->transport_name, sizeof(d->transport_name), "mock_pra");
    }
    return 0;
  }

  if (dmabuf_fd < 0 || cpu_va == NULL) {
    snprintf(d->err, sizeof(d->err), "dsp_map_arena invalid fd/va");
    return -1;
  }

  /* Tier 1: persistent remote_mem_map(3, fd, 0, 0, size, &dsp_va) */
  if (!force_pra && d->remote_mem_map != NULL) {
    uint64_t va = 0ull;
    d->remote_mem_map_rc =
        d->remote_mem_map(FH_CDSP_DOMAIN_ID, dmabuf_fd, 0, 0ull, size, &va);
    if (d->remote_mem_map_rc == 0 && va != 0ull) {
      d->remote_mem_mapped = 1;
      d->arena_dsp_va = va;
      d->transport_mode = 1;
      d->fastrpc_mmap_rc = 0;
      snprintf(d->transport_name, sizeof(d->transport_name), "remote_mem_map_va");
      return 0;
    }
  }

  /* Tier 2 & 3 base: fastrpc_mmap(3, fd, cpu_va, 0, size, FASTRPC_MAP_FD) */
  if (d->fastrpc_mmap != NULL) {
    d->fastrpc_mmap_rc = d->fastrpc_mmap(
        FH_CDSP_DOMAIN_ID, dmabuf_fd, cpu_va, 0, size, FH_FASTRPC_MAP_FD);
    if (d->fastrpc_mmap_rc == 0) {
      d->fastrpc_mapped = 1;
      if (d->register_buf_attr != NULL) {
        d->register_buf_attr(cpu_va, (int)size, dmabuf_fd, 0);
      }
    }
  } else if (d->register_buf_attr != NULL) {
    d->register_buf_attr(cpu_va, (int)size, dmabuf_fd, 0);
    d->fastrpc_mmap_rc = 0;
  }

  if (d->fastrpc_mmap_rc != 0) {
    snprintf(d->err, sizeof(d->err), "fastrpc_mmap failed rc=%d", d->fastrpc_mmap_rc);
    return -1;
  }

  /* Tier 2: DSP-side MAP_ARENA (HAP_mmap2 -> HAP_mmap -> HAP_mmap_get) */
  if (!force_pra) {
    fh_v81_tiled_map_arena_in_t *in =
        (fh_v81_tiled_map_arena_in_t *)xalloc128(sizeof(*in));
    fh_v81_tiled_map_arena_out_t *out =
        (fh_v81_tiled_map_arena_out_t *)xalloc128(sizeof(*out));
    fh_v81_tiled_remote_arg_t pra[2];
    if (in && out) {
      in->magic = FH_V81_TILED_MAGIC;
      in->fd = (uint32_t)dmabuf_fd;
      in->size = (uint64_t)size;
      in->prot = FH_V81_HAP_PROT_READ | FH_V81_HAP_PROT_WRITE |
                 FH_V81_HAP_MEM_CACHE_WRITEBACK;
      memset(pra, 0, sizeof(pra));
      pra[0].buf = in;  pra[0].len = sizeof(*in);
      pra[1].buf = out; pra[1].len = sizeof(*out);
      d->map_arena_rc = dsp_invoke(
          d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_MAP_ARENA, 1u, 1u),
          pra);
      d->map_arena_out = *out;
      if (d->map_arena_rc == 0 && d->map_arena_out.status == FH_V81_TILED_OK &&
          d->map_arena_out.arena_dsp_va != 0ull) {
        d->arena_mapped_dsp = 1;
        d->arena_dsp_va = d->map_arena_out.arena_dsp_va;
        d->transport_mode = 2;
        snprintf(d->transport_name, sizeof(d->transport_name), "hap_mmap_arena_va");
      }
    }
    free(in); free(out);
  }

  /* Tier 3 fallback: RUN_PROJ_PRA (still uses 128B HVX vmem + l2fetch!) */
  if (d->transport_mode == 0) {
    snprintf(d->transport_name, sizeof(d->transport_name), "pra_hvx_l2fetch");
  }
  return 0;
}

static void dsp_unmap_arena(dsp_ctx_t *d, int dmabuf_fd, void *cpu_va, size_t size) {
  if (d->arena_mapped_dsp && d->handle != 0ull) {
    fh_v81_tiled_unmap_arena_in_t *in =
        (fh_v81_tiled_unmap_arena_in_t *)xalloc128(sizeof(*in));
    fh_v81_tiled_unmap_arena_out_t *out =
        (fh_v81_tiled_unmap_arena_out_t *)xalloc128(sizeof(*out));
    if (in && out) {
      fh_v81_tiled_remote_arg_t pra[2];
      in->magic = FH_V81_TILED_MAGIC;
      memset(pra, 0, sizeof(pra));
      pra[0].buf = in;  pra[0].len = sizeof(*in);
      pra[1].buf = out; pra[1].len = sizeof(*out);
      (void)dsp_invoke(
          d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_UNMAP_ARENA, 1u, 1u),
          pra);
    }
    free(in); free(out);
    d->arena_mapped_dsp = 0;
  }
  if (!d->mock && d->remote_mem_mapped && d->remote_mem_unmap != NULL &&
      d->arena_dsp_va != 0ull) {
    (void)d->remote_mem_unmap(FH_CDSP_DOMAIN_ID, d->arena_dsp_va, size);
    d->remote_mem_mapped = 0;
  }
  if (!d->mock && d->fastrpc_mapped && d->fastrpc_munmap != NULL &&
      dmabuf_fd >= 0 && cpu_va != NULL) {
    (void)d->fastrpc_munmap(FH_CDSP_DOMAIN_ID, dmabuf_fd, cpu_va, size);
    d->fastrpc_mapped = 0;
  }
}

static int dsp_run_proj(dsp_ctx_t *d, uint32_t m, uint64_t a_off,
                        uint64_t c_off, uint8_t *arena_va,
                        uint32_t extra_flags, fh_v81_tiled_proj_out_t *out) {
  uint32_t flags = (d->mock ? 0u : FH_V81_TILED_PROJ_F_USE_HW) |
                   FH_V81_TILED_PROJ_F_A_IS_CROUTON |
                   FH_V81_TILED_PROJ_F_C_IS_CROUTON |
                   FH_V81_TILED_PROJ_F_CACHE_BOTH |
                   FH_V81_TILED_PROJ_F_USE_HVX_COPY |
                   FH_V81_TILED_PROJ_F_USE_L2FETCH |
                   extra_flags;
  int rc;

  memset(d->pout_buf, 0, sizeof(*d->pout_buf));

  if (d->transport_mode == 1 || d->transport_mode == 2) {
    fh_v81_tiled_remote_arg_t pra[2];
    memset(d->va_in_buf, 0, sizeof(*d->va_in_buf));
    d->va_in_buf->magic = FH_V81_TILED_MAGIC;
    d->va_in_buf->m = m;
    d->va_in_buf->n = VLA_N;
    d->va_in_buf->k = VLA_K;
    d->va_in_buf->flags = flags;
    d->va_in_buf->cvt_ctrl = FH_V81_TILED_CVT_NOP;
    d->va_in_buf->a_offset = a_off;
    d->va_in_buf->c_offset = c_off;
    if (d->transport_mode == 1) {
      d->va_in_buf->a_dsp_va = d->arena_dsp_va + a_off;
      d->va_in_buf->c_dsp_va = d->arena_dsp_va + c_off;
    } else {
      d->va_in_buf->a_dsp_va = 0ull;
      d->va_in_buf->c_dsp_va = 0ull;
    }
    memset(pra, 0, sizeof(pra));
    pra[0].buf = d->va_in_buf; pra[0].len = sizeof(*d->va_in_buf);
    pra[1].buf = d->pout_buf;  pra[1].len = sizeof(*d->pout_buf);
    rc = dsp_invoke(
        d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_RUN_PROJ_VA, 1u, 1u),
        pra);
  } else {
    fh_v81_tiled_remote_arg_t pra[4];
    size_t bytes = (size_t)m * VLA_K * 2u;
    memset(d->pra_in_buf, 0, sizeof(*d->pra_in_buf));
    d->pra_in_buf->magic = FH_V81_TILED_MAGIC;
    d->pra_in_buf->m = m;
    d->pra_in_buf->n = VLA_N;
    d->pra_in_buf->k = VLA_K;
    d->pra_in_buf->flags = flags;
    d->pra_in_buf->cvt_ctrl = FH_V81_TILED_CVT_NOP;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = d->pra_in_buf;   pra[0].len = sizeof(*d->pra_in_buf);
    pra[1].buf = arena_va + a_off; pra[1].len = bytes;
    pra[2].buf = arena_va + c_off; pra[2].len = bytes;
    pra[3].buf = d->pout_buf;     pra[3].len = sizeof(*d->pout_buf);
    rc = dsp_invoke(
        d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_RUN_PROJ_PRA, 2u, 2u),
        pra);
  }
  *out = *d->pout_buf;
  if (rc != 0 || out->status != FH_V81_TILED_OK) return -1;
  return 0;
}

static void dsp_close(dsp_ctx_t *d) {
  if (d->handle != 0ull) {
    fh_v81_tiled_shutdown_in_t *in =
        (fh_v81_tiled_shutdown_in_t *)xalloc128(sizeof(*in));
    fh_v81_tiled_shutdown_out_t *out =
        (fh_v81_tiled_shutdown_out_t *)xalloc128(sizeof(*out));
    if (in && out) {
      fh_v81_tiled_remote_arg_t pra[2];
      in->magic = FH_V81_TILED_MAGIC;
      memset(pra, 0, sizeof(pra));
      pra[0].buf = in;  pra[0].len = sizeof(*in);
      pra[1].buf = out; pra[1].len = sizeof(*out);
      (void)dsp_invoke(
          d, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_SHUTDOWN, 1u, 1u),
          pra);
    }
    free(in); free(out);
    if (!d->mock && d->handle64_close != NULL) {
      (void)d->handle64_close(d->handle);
    }
    d->handle = 0ull;
  }
  free(d->va_in_buf);  d->va_in_buf = NULL;
  free(d->pra_in_buf); d->pra_in_buf = NULL;
  free(d->pout_buf);   d->pout_buf = NULL;
#if defined(__linux__)
  if (d->dl != NULL) { dlclose(d->dl); d->dl = NULL; }
#endif
}

/* ------------------------------------------------------------------------- */
/* Adreno 840 Vulkan 1.2 + 16 MiB AHardwareBuffer Arena                      */
/* ------------------------------------------------------------------------- */

typedef struct {
  int mock;
  uint8_t *arena_va;
  size_t arena_bytes;
  int dmabuf_fd;
  int ahb_alloc_ok;
  int ahb_num_fds;
  int vk_ahb_import_ok;
  int vk_dmabuf_import_ok;
  int sync_fd_ok;
  int cpu_va_is_mmap;
  char device_name[256];
  uint32_t vendor_id;
  uint32_t device_id;
  uint32_t driver_version;
  uint32_t api_version;
  uint32_t subgroup_size;
  int ext_coop_matrix;
  int ext_int_dot_product;
  int ext_8bit_storage;
  int ext_16bit_storage;
  int ext_f16_i8;
  int ext_ahb;
  int ext_ext_mem_fd;
  int ext_dmabuf;
  int ext_ext_sem_fd;
  char err[256];

#if defined(__ANDROID__)
  void *dl_android;
  void *dl_nw;
  void *dl_vk;
  AHardwareBuffer *ahb;
  void (*fn_ahb_release)(AHardwareBuffer *);
  int (*fn_ahb_unlock)(AHardwareBuffer *, int32_t *);
  PFN_vkGetInstanceProcAddr gipa;
  PFN_vkGetDeviceProcAddr gdpa;
  PFN_vkDestroyInstance destroy_instance;
  PFN_vkDestroyDevice destroy_device;
  PFN_vkGetDeviceQueue get_queue;
  PFN_vkCreateBuffer create_buffer;
  PFN_vkDestroyBuffer destroy_buffer;
  PFN_vkGetBufferMemoryRequirements get_buf_reqs;
  PFN_vkAllocateMemory alloc_mem;
  PFN_vkFreeMemory free_mem;
  PFN_vkBindBufferMemory bind_mem;
  PFN_vkMapMemory map_mem;
  PFN_vkUnmapMemory unmap_mem;
  PFN_vkCreateDescriptorSetLayout create_dsl;
  PFN_vkDestroyDescriptorSetLayout destroy_dsl;
  PFN_vkCreatePipelineLayout create_pl;
  PFN_vkDestroyPipelineLayout destroy_pl;
  PFN_vkCreateDescriptorPool create_pool;
  PFN_vkDestroyDescriptorPool destroy_pool;
  PFN_vkAllocateDescriptorSets alloc_sets;
  PFN_vkUpdateDescriptorSets update_sets;
  PFN_vkCreateShaderModule create_shader;
  PFN_vkDestroyShaderModule destroy_shader;
  PFN_vkCreateComputePipelines create_pipes;
  PFN_vkDestroyPipeline destroy_pipe;
  PFN_vkCreateCommandPool create_cmdpool;
  PFN_vkDestroyCommandPool destroy_cmdpool;
  PFN_vkAllocateCommandBuffers alloc_cmds;
  PFN_vkBeginCommandBuffer begin_cmd;
  PFN_vkEndCommandBuffer end_cmd;
  PFN_vkResetCommandBuffer reset_cmd;
  PFN_vkCmdBindPipeline cmd_bind_pipe;
  PFN_vkCmdBindDescriptorSets cmd_bind_sets;
  PFN_vkCmdPushConstants cmd_push;
  PFN_vkCmdDispatch cmd_dispatch;
  PFN_vkCmdPipelineBarrier cmd_barrier;
  PFN_vkQueueSubmit queue_submit;
  PFN_vkQueueWaitIdle queue_wait_idle;
  PFN_vkCreateSemaphore create_sem;
  PFN_vkDestroySemaphore destroy_sem;
  PFN_vkGetSemaphoreFdKHR get_sem_fd;

  VkInstance inst;
  VkPhysicalDevice phys;
  VkDevice dev;
  VkQueue queue;
  uint32_t qfam;
  VkPhysicalDeviceMemoryProperties mem_props;
  VkBuffer buf_frame, buf_stem, buf_wproj, buf_ahb;
  VkDeviceMemory mem_frame, mem_stem, mem_wproj, mem_ahb;
  VkDescriptorSetLayout dsl;
  VkPipelineLayout pl;
  VkDescriptorPool pool;
  VkDescriptorSet set_stem_c, set_stem_r, set_proj;
  VkShaderModule mod_stem_c, mod_stem_r, mod_proj;
  VkPipeline pipe_stem_c, pipe_stem_r, pipe_proj;
  VkCommandPool cmdpool;
  VkCommandBuffer cb_stem_c, cb_stem_r, cb_gpu_only;
  VkSemaphore sync_sem;
#endif
} gpu_ctx_t;

#if defined(__ANDROID__)
typedef struct {
  int version;
  int numFds;
  int numInts;
  int data[1];
} fh_native_handle_t;

static uint32_t vk_find_mem(const gpu_ctx_t *g, uint32_t bits,
                            VkMemoryPropertyFlags req) {
  uint32_t i;
  for (i = 0u; i < g->mem_props.memoryTypeCount && i < 32u; i++) {
    if ((bits & (1u << i)) != 0u &&
        (g->mem_props.memoryTypes[i].propertyFlags & req) == req) {
      return i;
    }
  }
  return UINT32_MAX;
}

static int vk_create_host_buf(gpu_ctx_t *g, VkDeviceSize size, const void *src,
                              VkBuffer *out_b, VkDeviceMemory *out_m) {
  VkBufferCreateInfo bci;
  VkMemoryRequirements req;
  VkMemoryAllocateInfo mai;
  uint32_t mt;
  memset(&bci, 0, sizeof(bci));
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (g->create_buffer(g->dev, &bci, NULL, out_b) != VK_SUCCESS) return -1;
  g->get_buf_reqs(g->dev, *out_b, &req);
  mt = vk_find_mem(g, req.memoryTypeBits,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  if (mt == UINT32_MAX) return -1;
  memset(&mai, 0, sizeof(mai));
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = mt;
  if (g->alloc_mem(g->dev, &mai, NULL, out_m) != VK_SUCCESS) return -1;
  if (g->bind_mem(g->dev, *out_b, *out_m, 0u) != VK_SUCCESS) return -1;
  if (src != NULL) {
    void *p = NULL;
    if (g->map_mem(g->dev, *out_m, 0u, size, 0u, &p) != VK_SUCCESS) return -1;
    memcpy(p, src, (size_t)size);
    g->unmap_mem(g->dev, *out_m);
  }
  return 0;
}

static VkPipeline vk_make_pipe(gpu_ctx_t *g, const uint32_t *code, size_t bytes,
                               VkShaderModule *mod_out) {
  VkShaderModuleCreateInfo smi;
  VkComputePipelineCreateInfo pci;
  VkPipeline pipe = VK_NULL_HANDLE;
  memset(&smi, 0, sizeof(smi));
  smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smi.codeSize = bytes;
  smi.pCode = code;
  if (g->create_shader(g->dev, &smi, NULL, mod_out) != VK_SUCCESS)
    return VK_NULL_HANDLE;
  memset(&pci, 0, sizeof(pci));
  pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pci.stage.module = *mod_out;
  pci.stage.pName = "main";
  pci.layout = g->pl;
  if (g->create_pipes(g->dev, VK_NULL_HANDLE, 1u, &pci, NULL, &pipe) !=
      VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  return pipe;
}

static void vk_update_3buf(gpu_ctx_t *g, VkDescriptorSet set,
                           VkBuffer b0, VkDeviceSize o0, VkDeviceSize r0,
                           VkBuffer b1, VkDeviceSize o1, VkDeviceSize r1,
                           VkBuffer b2, VkDeviceSize o2, VkDeviceSize r2) {
  VkDescriptorBufferInfo infos[3];
  VkWriteDescriptorSet writes[3];
  uint32_t i;
  memset(infos, 0, sizeof(infos));
  memset(writes, 0, sizeof(writes));
  infos[0].buffer = b0; infos[0].offset = o0; infos[0].range = r0;
  infos[1].buffer = b1; infos[1].offset = o1; infos[1].range = r1;
  infos[2].buffer = b2; infos[2].offset = o2; infos[2].range = r2;
  for (i = 0u; i < 3u; i++) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  g->update_sets(g->dev, 3u, writes, 0u, NULL);
}
#endif

static int gpu_init(gpu_ctx_t *g, int mock, const vla_data_t *data) {
  memset(g, 0, sizeof(*g));
  g->mock = mock;
  g->dmabuf_fd = -1;
  g->arena_bytes = AHB_ARENA_BYTES;

  if (mock) {
    g->arena_va = (uint8_t *)xalloc128(AHB_ARENA_BYTES);
    if (g->arena_va == NULL) {
      snprintf(g->err, sizeof(g->err), "mock arena alloc failed");
      return -1;
    }
    g->ahb_alloc_ok = 1;
    g->ahb_num_fds = 1;
    g->vk_ahb_import_ok = 1;
    g->vk_dmabuf_import_ok = 1;
    g->sync_fd_ok = 1;
    snprintf(g->device_name, sizeof(g->device_name), "Adreno (TM) 840 (mock)");
    g->vendor_id = 0x5143u;
    g->device_id = 0x44050a31u;
    g->subgroup_size = 64u;
    g->ext_coop_matrix = 1;
    g->ext_int_dot_product = 1;
    g->ext_8bit_storage = 1;
    g->ext_16bit_storage = 1;
    g->ext_f16_i8 = 1;
    g->ext_ahb = 1;
    g->ext_ext_mem_fd = 1;
    g->ext_dmabuf = 1;
    g->ext_ext_sem_fd = 1;
    return 0;
  }

#if defined(__ANDROID__)
  {
    typedef int (*pfn_alloc_t)(const AHardwareBuffer_Desc *, AHardwareBuffer **);
    typedef int (*pfn_lock_t)(AHardwareBuffer *, uint64_t, int32_t, const ARect *,
                              void **);
    typedef const fh_native_handle_t *(*pfn_get_nh_t)(const AHardwareBuffer *);
    pfn_alloc_t fn_alloc = NULL;
    pfn_lock_t fn_lock = NULL;
    pfn_get_nh_t fn_get_nh = NULL;
    AHardwareBuffer_Desc desc;
    const fh_native_handle_t *nh = NULL;

    g->dl_android = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    g->dl_nw = dlopen("libnativewindow.so", RTLD_NOW | RTLD_LOCAL);
    if (g->dl_android == NULL) {
      snprintf(g->err, sizeof(g->err), "dlopen(libandroid.so) failed");
      return -1;
    }
    *(void **)&fn_alloc = dlsym(g->dl_android, "AHardwareBuffer_allocate");
    *(void **)&g->fn_ahb_release = dlsym(g->dl_android, "AHardwareBuffer_release");
    *(void **)&fn_lock = dlsym(g->dl_android, "AHardwareBuffer_lock");
    *(void **)&g->fn_ahb_unlock = dlsym(g->dl_android, "AHardwareBuffer_unlock");
    if (g->dl_nw != NULL) {
      *(void **)&fn_get_nh = dlsym(g->dl_nw, "AHardwareBuffer_getNativeHandle");
    }
    if (fn_get_nh == NULL) {
      *(void **)&fn_get_nh = dlsym(g->dl_android, "AHardwareBuffer_getNativeHandle");
    }
    if (!fn_alloc || !g->fn_ahb_release || !fn_get_nh) {
      snprintf(g->err, sizeof(g->err), "AHardwareBuffer symbols missing");
      return -1;
    }
    memset(&desc, 0, sizeof(desc));
    desc.width = AHB_ARENA_BYTES;
    desc.height = 1u;
    desc.layers = 1u;
    desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
    desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                 AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                 AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
    if (fn_alloc(&desc, &g->ahb) != 0 || g->ahb == NULL) {
      snprintf(g->err, sizeof(g->err), "AHardwareBuffer_allocate(16MiB) failed");
      return -1;
    }
    g->ahb_alloc_ok = 1;
    nh = fn_get_nh(g->ahb);
    if (nh == NULL || nh->numFds <= 0 || nh->data[0] < 0) {
      snprintf(g->err, sizeof(g->err), "AHardwareBuffer_getNativeHandle no fd");
      return -1;
    }
    g->ahb_num_fds = nh->numFds;
    g->dmabuf_fd = nh->data[0];

    {
      void *va = mmap(NULL, AHB_ARENA_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED,
                      g->dmabuf_fd, 0);
      if (va != MAP_FAILED) {
        g->arena_va = (uint8_t *)va;
        g->cpu_va_is_mmap = 1;
      } else if (fn_lock != NULL) {
        void *locked = NULL;
        if (fn_lock(g->ahb,
                    AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                        AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
                    -1, NULL, &locked) == 0 &&
            locked != NULL) {
          g->arena_va = (uint8_t *)locked;
        }
      }
      if (g->arena_va == NULL) {
        snprintf(g->err, sizeof(g->err), "CPU mmap/lock of 16MiB AHB failed");
        return -1;
      }
    }
  }

  {
    PFN_vkCreateInstance create_inst = NULL;
    PFN_vkEnumeratePhysicalDevices enum_pdevs = NULL;
    PFN_vkGetPhysicalDeviceProperties get_props = NULL;
    PFN_vkGetPhysicalDeviceProperties2 get_props2 = NULL;
    PFN_vkGetPhysicalDeviceFeatures2 get_feats2 = NULL;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = NULL;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qprops = NULL;
    PFN_vkEnumerateDeviceExtensionProperties enum_dexts = NULL;
    PFN_vkCreateDevice create_dev = NULL;
    VkApplicationInfo app;
    VkInstanceCreateInfo ici;
    VkPhysicalDevice pdevs[4];
    uint32_t pdev_cnt = 0u;
    VkPhysicalDeviceProperties props;
    VkPhysicalDevice16BitStorageFeatures q16;
    VkPhysicalDeviceShaderFloat16Int8Features qf16;
    VkPhysicalDeviceFeatures2 qf2;

    g->dl_vk = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (g->dl_vk == NULL) {
      snprintf(g->err, sizeof(g->err), "dlopen(libvulkan.so) failed");
      return -1;
    }
    *(void **)&g->gipa = dlsym(g->dl_vk, "vkGetInstanceProcAddr");
    if (g->gipa == NULL) {
      snprintf(g->err, sizeof(g->err), "vkGetInstanceProcAddr missing");
      return -1;
    }
    create_inst = (PFN_vkCreateInstance)g->gipa(VK_NULL_HANDLE, "vkCreateInstance");
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "sm8850_v81_tiled_vla_abc";
    app.apiVersion = VK_API_VERSION_1_2;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (!create_inst || create_inst(&ici, NULL, &g->inst) != VK_SUCCESS) {
      snprintf(g->err, sizeof(g->err), "vkCreateInstance failed");
      return -1;
    }
    enum_pdevs = (PFN_vkEnumeratePhysicalDevices)g->gipa(g->inst, "vkEnumeratePhysicalDevices");
    get_props = (PFN_vkGetPhysicalDeviceProperties)g->gipa(g->inst, "vkGetPhysicalDeviceProperties");
    get_props2 = (PFN_vkGetPhysicalDeviceProperties2)g->gipa(g->inst, "vkGetPhysicalDeviceProperties2");
    get_feats2 = (PFN_vkGetPhysicalDeviceFeatures2)g->gipa(g->inst, "vkGetPhysicalDeviceFeatures2");
    get_mem_props = (PFN_vkGetPhysicalDeviceMemoryProperties)g->gipa(g->inst, "vkGetPhysicalDeviceMemoryProperties");
    get_qprops = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)g->gipa(g->inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    enum_dexts = (PFN_vkEnumerateDeviceExtensionProperties)g->gipa(g->inst, "vkEnumerateDeviceExtensionProperties");
    create_dev = (PFN_vkCreateDevice)g->gipa(g->inst, "vkCreateDevice");
    g->gdpa = (PFN_vkGetDeviceProcAddr)g->gipa(g->inst, "vkGetDeviceProcAddr");
    g->destroy_instance = (PFN_vkDestroyInstance)g->gipa(g->inst, "vkDestroyInstance");

    if (!enum_pdevs || enum_pdevs(g->inst, &pdev_cnt, NULL) != VK_SUCCESS ||
        pdev_cnt == 0u) {
      snprintf(g->err, sizeof(g->err), "no Vulkan physical devices");
      return -1;
    }
    if (pdev_cnt > 4u) pdev_cnt = 4u;
    enum_pdevs(g->inst, &pdev_cnt, pdevs);
    g->phys = pdevs[0];

    memset(&props, 0, sizeof(props));
    get_props(g->phys, &props);
    snprintf(g->device_name, sizeof(g->device_name), "%s", props.deviceName);
    g->vendor_id = props.vendorID;
    g->device_id = props.deviceID;
    g->driver_version = props.driverVersion;
    g->api_version = props.apiVersion;

    if (get_props2 != NULL) {
      VkPhysicalDeviceSubgroupProperties sg;
      VkPhysicalDeviceProperties2 p2;
      memset(&sg, 0, sizeof(sg));
      sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
      memset(&p2, 0, sizeof(p2));
      p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      p2.pNext = &sg;
      get_props2(g->phys, &p2);
      g->subgroup_size = sg.subgroupSize;
    }
    get_mem_props(g->phys, &g->mem_props);

    memset(&q16, 0, sizeof(q16));
    q16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    memset(&qf16, 0, sizeof(qf16));
    qf16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    q16.pNext = &qf16;
    memset(&qf2, 0, sizeof(qf2));
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &q16;
    if (get_feats2 != NULL) get_feats2(g->phys, &qf2);
    if (!q16.storageBuffer16BitAccess || !qf16.shaderFloat16) {
      snprintf(g->err, sizeof(g->err),
               "device missing storageBuffer16BitAccess or shaderFloat16");
      return -1;
    }

    {
      uint32_t ext_cnt = 0u;
      if (enum_dexts(g->phys, NULL, &ext_cnt, NULL) == VK_SUCCESS && ext_cnt > 0u) {
        VkExtensionProperties *exts =
            (VkExtensionProperties *)calloc(ext_cnt, sizeof(*exts));
        if (exts != NULL) {
          uint32_t e;
          enum_dexts(g->phys, NULL, &ext_cnt, exts);
          for (e = 0u; e < ext_cnt; e++) {
            const char *nm = exts[e].extensionName;
            if (strcmp(nm, "VK_KHR_cooperative_matrix") == 0) g->ext_coop_matrix = 1;
            else if (strcmp(nm, "VK_KHR_shader_integer_dot_product") == 0) g->ext_int_dot_product = 1;
            else if (strcmp(nm, "VK_KHR_8bit_storage") == 0) g->ext_8bit_storage = 1;
            else if (strcmp(nm, "VK_KHR_16bit_storage") == 0) g->ext_16bit_storage = 1;
            else if (strcmp(nm, "VK_KHR_shader_float16_int8") == 0) g->ext_f16_i8 = 1;
            else if (strcmp(nm, "VK_ANDROID_external_memory_android_hardware_buffer") == 0) g->ext_ahb = 1;
            else if (strcmp(nm, "VK_KHR_external_memory_fd") == 0) g->ext_ext_mem_fd = 1;
            else if (strcmp(nm, "VK_EXT_external_memory_dma_buf") == 0) g->ext_dmabuf = 1;
            else if (strcmp(nm, "VK_KHR_external_semaphore_fd") == 0) g->ext_ext_sem_fd = 1;
          }
          free(exts);
        }
      }
    }
    if (!g->ext_ahb && !(g->ext_ext_mem_fd && g->ext_dmabuf)) {
      snprintf(g->err, sizeof(g->err), "no AHB or DMA-BUF external memory ext");
      return -1;
    }
    if (!g->ext_ext_sem_fd) {
      snprintf(g->err, sizeof(g->err), "VK_KHR_external_semaphore_fd missing");
      return -1;
    }

    {
      uint32_t qf_cnt = 0u, q;
      get_qprops(g->phys, &qf_cnt, NULL);
      if (qf_cnt == 0u) { snprintf(g->err, sizeof(g->err), "no queue families"); return -1; }
      {
        VkQueueFamilyProperties *qfs =
            (VkQueueFamilyProperties *)calloc(qf_cnt, sizeof(*qfs));
        if (!qfs) return -1;
        get_qprops(g->phys, &qf_cnt, qfs);
        g->qfam = UINT32_MAX;
        for (q = 0u; q < qf_cnt; q++) {
          if (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { g->qfam = q; break; }
        }
        free(qfs);
      }
      if (g->qfam == UINT32_MAX) {
        snprintf(g->err, sizeof(g->err), "no compute queue family");
        return -1;
      }
    }

    {
      const char *en_exts[8];
      uint32_t n_en = 0u;
      float prio = 1.0f;
      VkDeviceQueueCreateInfo qci;
      VkPhysicalDevice16BitStorageFeatures en16;
      VkPhysicalDeviceShaderFloat16Int8Features enf16;
      VkPhysicalDeviceFeatures2 enf2;
      VkDeviceCreateInfo dci;
      VkResult vrc;

      if (g->ext_ahb) en_exts[n_en++] = "VK_ANDROID_external_memory_android_hardware_buffer";
      if (g->ext_ext_mem_fd) en_exts[n_en++] = "VK_KHR_external_memory_fd";
      if (g->ext_dmabuf) en_exts[n_en++] = "VK_EXT_external_memory_dma_buf";
      if (g->ext_ext_sem_fd) en_exts[n_en++] = "VK_KHR_external_semaphore_fd";

      memset(&qci, 0, sizeof(qci));
      qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
      qci.queueFamilyIndex = g->qfam;
      qci.queueCount = 1u;
      qci.pQueuePriorities = &prio;

      memset(&enf16, 0, sizeof(enf16));
      enf16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
      enf16.shaderFloat16 = VK_TRUE;
      enf16.shaderInt8 = qf16.shaderInt8;

      memset(&en16, 0, sizeof(en16));
      en16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
      en16.pNext = &enf16;
      en16.storageBuffer16BitAccess = VK_TRUE;
      en16.uniformAndStorageBuffer16BitAccess = q16.uniformAndStorageBuffer16BitAccess;
      en16.storagePushConstant16 = q16.storagePushConstant16;
      en16.storageInputOutput16 = q16.storageInputOutput16;

      memset(&enf2, 0, sizeof(enf2));
      enf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      enf2.pNext = &en16;

      memset(&dci, 0, sizeof(dci));
      dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
      dci.pNext = &enf2;
      dci.queueCreateInfoCount = 1u;
      dci.pQueueCreateInfos = &qci;
      dci.enabledExtensionCount = n_en;
      dci.ppEnabledExtensionNames = en_exts;

      vrc = create_dev(g->phys, &dci, NULL, &g->dev);
      if (vrc != VK_SUCCESS) {
        snprintf(g->err, sizeof(g->err), "vkCreateDevice failed rc=%d", (int)vrc);
        return -1;
      }
    }

#define LOAD_VK(f, n) *(void **)&g->f = g->gdpa(g->dev, n)
    LOAD_VK(destroy_device, "vkDestroyDevice");
    LOAD_VK(get_queue, "vkGetDeviceQueue");
    LOAD_VK(create_buffer, "vkCreateBuffer");
    LOAD_VK(destroy_buffer, "vkDestroyBuffer");
    LOAD_VK(get_buf_reqs, "vkGetBufferMemoryRequirements");
    LOAD_VK(alloc_mem, "vkAllocateMemory");
    LOAD_VK(free_mem, "vkFreeMemory");
    LOAD_VK(bind_mem, "vkBindBufferMemory");
    LOAD_VK(map_mem, "vkMapMemory");
    LOAD_VK(unmap_mem, "vkUnmapMemory");
    LOAD_VK(create_dsl, "vkCreateDescriptorSetLayout");
    LOAD_VK(destroy_dsl, "vkDestroyDescriptorSetLayout");
    LOAD_VK(create_pl, "vkCreatePipelineLayout");
    LOAD_VK(destroy_pl, "vkDestroyPipelineLayout");
    LOAD_VK(create_pool, "vkCreateDescriptorPool");
    LOAD_VK(destroy_pool, "vkDestroyDescriptorPool");
    LOAD_VK(alloc_sets, "vkAllocateDescriptorSets");
    LOAD_VK(update_sets, "vkUpdateDescriptorSets");
    LOAD_VK(create_shader, "vkCreateShaderModule");
    LOAD_VK(destroy_shader, "vkDestroyShaderModule");
    LOAD_VK(create_pipes, "vkCreateComputePipelines");
    LOAD_VK(destroy_pipe, "vkDestroyPipeline");
    LOAD_VK(create_cmdpool, "vkCreateCommandPool");
    LOAD_VK(destroy_cmdpool, "vkDestroyCommandPool");
    LOAD_VK(alloc_cmds, "vkAllocateCommandBuffers");
    LOAD_VK(begin_cmd, "vkBeginCommandBuffer");
    LOAD_VK(end_cmd, "vkEndCommandBuffer");
    LOAD_VK(reset_cmd, "vkResetCommandBuffer");
    LOAD_VK(cmd_bind_pipe, "vkCmdBindPipeline");
    LOAD_VK(cmd_bind_sets, "vkCmdBindDescriptorSets");
    LOAD_VK(cmd_push, "vkCmdPushConstants");
    LOAD_VK(cmd_dispatch, "vkCmdDispatch");
    LOAD_VK(cmd_barrier, "vkCmdPipelineBarrier");
    LOAD_VK(queue_submit, "vkQueueSubmit");
    LOAD_VK(queue_wait_idle, "vkQueueWaitIdle");
    LOAD_VK(create_sem, "vkCreateSemaphore");
    LOAD_VK(destroy_sem, "vkDestroySemaphore");
    LOAD_VK(get_sem_fd, "vkGetSemaphoreFdKHR");
#undef LOAD_VK

    g->get_queue(g->dev, g->qfam, 0u, &g->queue);

    if (g->ext_ahb) {
      PFN_vkGetAndroidHardwareBufferPropertiesANDROID get_ahb_p =
          (PFN_vkGetAndroidHardwareBufferPropertiesANDROID)g->gdpa(
              g->dev, "vkGetAndroidHardwareBufferPropertiesANDROID");
      VkExternalMemoryBufferCreateInfo ext_b;
      VkBufferCreateInfo bci;
      memset(&ext_b, 0, sizeof(ext_b));
      ext_b.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
      ext_b.handleTypes =
          VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
      memset(&bci, 0, sizeof(bci));
      bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      bci.pNext = &ext_b;
      bci.size = AHB_ARENA_BYTES;
      bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      if (get_ahb_p != NULL &&
          g->create_buffer(g->dev, &bci, NULL, &g->buf_ahb) == VK_SUCCESS) {
        VkAndroidHardwareBufferPropertiesANDROID ahb_p;
        VkMemoryRequirements breq;
        uint32_t bits, mtype;
        memset(&ahb_p, 0, sizeof(ahb_p));
        ahb_p.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
        memset(&breq, 0, sizeof(breq));
        g->get_buf_reqs(g->dev, g->buf_ahb, &breq);
        if (get_ahb_p(g->dev, g->ahb, &ahb_p) == VK_SUCCESS) {
          bits = breq.memoryTypeBits & ahb_p.memoryTypeBits;
          if (bits == 0u) bits = ahb_p.memoryTypeBits;
          mtype = vk_find_mem(g, bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
          if (mtype == UINT32_MAX) mtype = vk_find_mem(g, bits, 0u);
          if (mtype != UINT32_MAX) {
            VkImportAndroidHardwareBufferInfoANDROID imp;
            VkMemoryDedicatedAllocateInfo ded;
            VkMemoryAllocateInfo mai;
            memset(&imp, 0, sizeof(imp));
            imp.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
            imp.buffer = g->ahb;
            memset(&ded, 0, sizeof(ded));
            ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
            ded.pNext = &imp;
            ded.buffer = g->buf_ahb;
            memset(&mai, 0, sizeof(mai));
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.pNext = &ded;
            mai.allocationSize = (ahb_p.allocationSize > breq.size)
                                     ? ahb_p.allocationSize
                                     : breq.size;
            mai.memoryTypeIndex = mtype;
            if (g->alloc_mem(g->dev, &mai, NULL, &g->mem_ahb) == VK_SUCCESS &&
                g->bind_mem(g->dev, g->buf_ahb, g->mem_ahb, 0u) == VK_SUCCESS) {
              g->vk_ahb_import_ok = 1;
            }
          }
        }
        if (!g->vk_ahb_import_ok) {
          if (g->mem_ahb != VK_NULL_HANDLE) { g->free_mem(g->dev, g->mem_ahb, NULL); g->mem_ahb = VK_NULL_HANDLE; }
          g->destroy_buffer(g->dev, g->buf_ahb, NULL);
          g->buf_ahb = VK_NULL_HANDLE;
        }
      }
    }

    if (!g->vk_ahb_import_ok && g->ext_ext_mem_fd && g->ext_dmabuf) {
      PFN_vkGetMemoryFdPropertiesKHR get_fd_p =
          (PFN_vkGetMemoryFdPropertiesKHR)g->gdpa(g->dev, "vkGetMemoryFdPropertiesKHR");
      VkExternalMemoryBufferCreateInfo ext_b;
      VkBufferCreateInfo bci;
      memset(&ext_b, 0, sizeof(ext_b));
      ext_b.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
      ext_b.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      memset(&bci, 0, sizeof(bci));
      bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      bci.pNext = &ext_b;
      bci.size = AHB_ARENA_BYTES;
      bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      if (g->create_buffer(g->dev, &bci, NULL, &g->buf_ahb) == VK_SUCCESS) {
        VkMemoryRequirements breq;
        uint32_t bits, mtype;
        int dup_fd = fcntl(g->dmabuf_fd, F_DUPFD_CLOEXEC, 0);
        memset(&breq, 0, sizeof(breq));
        g->get_buf_reqs(g->dev, g->buf_ahb, &breq);
        bits = breq.memoryTypeBits;
        if (get_fd_p != NULL && dup_fd >= 0) {
          VkMemoryFdPropertiesKHR fdp;
          memset(&fdp, 0, sizeof(fdp));
          fdp.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
          if (get_fd_p(g->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                       dup_fd, &fdp) == VK_SUCCESS) {
            bits &= fdp.memoryTypeBits;
          }
        }
        mtype = vk_find_mem(g, bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mtype == UINT32_MAX) mtype = vk_find_mem(g, bits, 0u);
        if (mtype != UINT32_MAX && dup_fd >= 0) {
          VkImportMemoryFdInfoKHR imp;
          VkMemoryAllocateInfo mai;
          memset(&imp, 0, sizeof(imp));
          imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
          imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
          imp.fd = dup_fd;
          memset(&mai, 0, sizeof(mai));
          mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
          mai.pNext = &imp;
          mai.allocationSize = (breq.size > AHB_ARENA_BYTES) ? breq.size : AHB_ARENA_BYTES;
          mai.memoryTypeIndex = mtype;
          if (g->alloc_mem(g->dev, &mai, NULL, &g->mem_ahb) == VK_SUCCESS) {
            dup_fd = -1;
            if (g->bind_mem(g->dev, g->buf_ahb, g->mem_ahb, 0u) == VK_SUCCESS) {
              g->vk_dmabuf_import_ok = 1;
            }
          }
        }
        if (dup_fd >= 0) close(dup_fd);
      }
    }
    if (!g->vk_ahb_import_ok && !g->vk_dmabuf_import_ok) {
      snprintf(g->err, sizeof(g->err), "Vulkan AHB/DMA-BUF import failed");
      return -1;
    }

    if (vk_create_host_buf(g, VLA_FRAME_BYTES, data->frame, &g->buf_frame, &g->mem_frame) != 0 ||
        vk_create_host_buf(g, VLA_STEM_BYTES, data->stem, &g->buf_stem, &g->mem_stem) != 0 ||
        vk_create_host_buf(g, VLA_WPROJ_BYTES, data->wproj, &g->buf_wproj, &g->mem_wproj) != 0) {
      snprintf(g->err, sizeof(g->err), "Vulkan host buffer setup failed");
      return -1;
    }

    {
      VkDescriptorSetLayoutBinding bindings[3];
      VkDescriptorSetLayoutCreateInfo lci;
      VkPushConstantRange pcr;
      VkPipelineLayoutCreateInfo plci;
      VkDescriptorPoolSize psz;
      VkDescriptorPoolCreateInfo dpci;
      VkDescriptorSetLayout layouts[3];
      VkDescriptorSetAllocateInfo dsai;
      VkDescriptorSet sets[3];
      VkCommandPoolCreateInfo cpci;
      VkCommandBufferAllocateInfo cbai;
      VkCommandBuffer cbs[3];
      VkExportSemaphoreCreateInfo esci;
      VkSemaphoreCreateInfo sci;
      uint32_t b;

      for (b = 0u; b < 3u; b++) {
        memset(&bindings[b], 0, sizeof(bindings[b]));
        bindings[b].binding = b;
        bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[b].descriptorCount = 1u;
        bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      }
      memset(&lci, 0, sizeof(lci));
      lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
      lci.bindingCount = 3u;
      lci.pBindings = bindings;
      if (g->create_dsl(g->dev, &lci, NULL, &g->dsl) != VK_SUCCESS) return -1;

      memset(&pcr, 0, sizeof(pcr));
      pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      pcr.offset = 0u;
      pcr.size = 16u;
      memset(&plci, 0, sizeof(plci));
      plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
      plci.setLayoutCount = 1u;
      plci.pSetLayouts = &g->dsl;
      plci.pushConstantRangeCount = 1u;
      plci.pPushConstantRanges = &pcr;
      if (g->create_pl(g->dev, &plci, NULL, &g->pl) != VK_SUCCESS) return -1;

      memset(&psz, 0, sizeof(psz));
      psz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      psz.descriptorCount = 9u;
      memset(&dpci, 0, sizeof(dpci));
      dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      dpci.maxSets = 3u;
      dpci.poolSizeCount = 1u;
      dpci.pPoolSizes = &psz;
      if (g->create_pool(g->dev, &dpci, NULL, &g->pool) != VK_SUCCESS) return -1;

      layouts[0] = layouts[1] = layouts[2] = g->dsl;
      memset(&dsai, 0, sizeof(dsai));
      dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      dsai.descriptorPool = g->pool;
      dsai.descriptorSetCount = 3u;
      dsai.pSetLayouts = layouts;
      if (g->alloc_sets(g->dev, &dsai, sets) != VK_SUCCESS) return -1;
      g->set_stem_c = sets[0];
      g->set_stem_r = sets[1];
      g->set_proj = sets[2];

      vk_update_3buf(g, g->set_stem_c,
                     g->buf_frame, 0u, VLA_FRAME_BYTES,
                     g->buf_stem, 0u, VLA_STEM_BYTES,
                     g->buf_ahb, OFF_A_CROUTON, AHB_SLICE_BYTES);
      vk_update_3buf(g, g->set_stem_r,
                     g->buf_frame, 0u, VLA_FRAME_BYTES,
                     g->buf_stem, 0u, VLA_STEM_BYTES,
                     g->buf_ahb, OFF_A_ROW, AHB_SLICE_BYTES);
      vk_update_3buf(g, g->set_proj,
                     g->buf_ahb, OFF_A_ROW, AHB_SLICE_BYTES,
                     g->buf_wproj, 0u, VLA_WPROJ_BYTES,
                     g->buf_ahb, OFF_C_ARM_C, AHB_SLICE_BYTES);

      g->pipe_stem_c = vk_make_pipe(g, spv_vla_stem_crouton,
                                    spv_vla_stem_crouton_bytes, &g->mod_stem_c);
      g->pipe_stem_r = vk_make_pipe(g, spv_vla_stem_rowmajor,
                                    spv_vla_stem_rowmajor_bytes, &g->mod_stem_r);
      g->pipe_proj = vk_make_pipe(g, spv_vla_proj_crouton,
                                  spv_vla_proj_crouton_bytes, &g->mod_proj);
      if (!g->pipe_stem_c || !g->pipe_stem_r || !g->pipe_proj) {
        snprintf(g->err, sizeof(g->err), "vkCreateComputePipelines failed");
        return -1;
      }

      memset(&cpci, 0, sizeof(cpci));
      cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      cpci.queueFamilyIndex = g->qfam;
      if (g->create_cmdpool(g->dev, &cpci, NULL, &g->cmdpool) != VK_SUCCESS) return -1;

      memset(&cbai, 0, sizeof(cbai));
      cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      cbai.commandPool = g->cmdpool;
      cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cbai.commandBufferCount = 3u;
      if (g->alloc_cmds(g->dev, &cbai, cbs) != VK_SUCCESS) return -1;
      g->cb_stem_c = cbs[0];
      g->cb_stem_r = cbs[1];
      g->cb_gpu_only = cbs[2];

      memset(&esci, 0, sizeof(esci));
      esci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
      esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
      memset(&sci, 0, sizeof(sci));
      sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      sci.pNext = &esci;
      if (g->get_sem_fd == NULL ||
          g->create_sem(g->dev, &sci, NULL, &g->sync_sem) != VK_SUCCESS) {
        snprintf(g->err, sizeof(g->err), "exportable SYNC_FD semaphore failed");
        return -1;
      }
      g->sync_fd_ok = 1;
    }
  }
  return 0;
#else
  (void)data;
  snprintf(g->err, sizeof(g->err), "live Vulkan AHB requires Android");
  return -1;
#endif
}

static int gpu_record_shape(gpu_ctx_t *g, uint32_t m) {
  if (g->mock) return 0;
#if defined(__ANDROID__)
  uint32_t grid_w, patch, block;
  uint32_t pc_stem[4];
  uint32_t pc_proj[4];
  uint32_t stem_wgs = m / 4u; /* 4 rows/workgroup coalesced stem shaders */
  VkCommandBufferBeginInfo bi;
  VkMemoryBarrier flush_bar;
  VkMemoryBarrier comp_bar;

  shape_geom(m, &grid_w, &patch, &block);
  pc_stem[0] = m; pc_stem[1] = grid_w; pc_stem[2] = patch; pc_stem[3] = block;
  pc_proj[0] = m; pc_proj[1] = VLA_N; pc_proj[2] = VLA_K / 4u; pc_proj[3] = 0u;

  memset(&bi, 0, sizeof(bi));
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

  memset(&flush_bar, 0, sizeof(flush_bar));
  flush_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  flush_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  flush_bar.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT;

  memset(&comp_bar, 0, sizeof(comp_bar));
  comp_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  comp_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  comp_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

  /* cb_stem_c (Arm A: coalesced 4-row/WG crouton into AHB+0MiB + L2 flush) */
  if (g->reset_cmd(g->cb_stem_c, 0u) != VK_SUCCESS) return -1;
  if (g->begin_cmd(g->cb_stem_c, &bi) != VK_SUCCESS) return -1;
  g->cmd_bind_pipe(g->cb_stem_c, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipe_stem_c);
  g->cmd_bind_sets(g->cb_stem_c, VK_PIPELINE_BIND_POINT_COMPUTE, g->pl, 0u, 1u,
                   &g->set_stem_c, 0u, NULL);
  g->cmd_push(g->cb_stem_c, g->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, pc_stem);
  g->cmd_dispatch(g->cb_stem_c, stem_wgs, 1u, 1u);
  g->cmd_barrier(g->cb_stem_c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                 0u, 1u, &flush_bar, 0u, NULL, 0u, NULL);
  if (g->end_cmd(g->cb_stem_c) != VK_SUCCESS) return -1;

  /* cb_stem_r (Arm B: coalesced 4-row/WG row-major into AHB+4MiB + L2 flush) */
  if (g->reset_cmd(g->cb_stem_r, 0u) != VK_SUCCESS) return -1;
  if (g->begin_cmd(g->cb_stem_r, &bi) != VK_SUCCESS) return -1;
  g->cmd_bind_pipe(g->cb_stem_r, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipe_stem_r);
  g->cmd_bind_sets(g->cb_stem_r, VK_PIPELINE_BIND_POINT_COMPUTE, g->pl, 0u, 1u,
                   &g->set_stem_r, 0u, NULL);
  g->cmd_push(g->cb_stem_r, g->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, pc_stem);
  g->cmd_dispatch(g->cb_stem_r, stem_wgs, 1u, 1u);
  g->cmd_barrier(g->cb_stem_r, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                 0u, 1u, &flush_bar, 0u, NULL, 0u, NULL);
  if (g->end_cmd(g->cb_stem_r) != VK_SUCCESS) return -1;

  /* cb_gpu_only (Arm C2: identical fast stem -> barrier -> FP32-accum GEMM) */
  if (g->reset_cmd(g->cb_gpu_only, 0u) != VK_SUCCESS) return -1;
  if (g->begin_cmd(g->cb_gpu_only, &bi) != VK_SUCCESS) return -1;
  g->cmd_bind_pipe(g->cb_gpu_only, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipe_stem_r);
  g->cmd_bind_sets(g->cb_gpu_only, VK_PIPELINE_BIND_POINT_COMPUTE, g->pl, 0u, 1u,
                   &g->set_stem_r, 0u, NULL);
  g->cmd_push(g->cb_gpu_only, g->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, pc_stem);
  g->cmd_dispatch(g->cb_gpu_only, stem_wgs, 1u, 1u);
  g->cmd_barrier(g->cb_gpu_only, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &comp_bar,
                 0u, NULL, 0u, NULL);
  g->cmd_bind_pipe(g->cb_gpu_only, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipe_proj);
  g->cmd_bind_sets(g->cb_gpu_only, VK_PIPELINE_BIND_POINT_COMPUTE, g->pl, 0u, 1u,
                   &g->set_proj, 0u, NULL);
  g->cmd_push(g->cb_gpu_only, g->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, pc_proj);
  g->cmd_dispatch(g->cb_gpu_only, VLA_N, (m + 15u) / 16u, 1u);
  g->cmd_barrier(g->cb_gpu_only, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                 0u, 1u, &flush_bar, 0u, NULL, 0u, NULL);
  if (g->end_cmd(g->cb_gpu_only) != VK_SUCCESS) return -1;
  return 0;
#else
  (void)m;
  return -1;
#endif
}

static int gpu_run_stem_crouton_syncfd(gpu_ctx_t *g, const vla_data_t *data,
                                       uint32_t m, double *out_submit_us,
                                       double *out_wait_us, int *out_sync_used) {
  double t0 = now_us();
  if (g->mock) {
    host_stem(data, m, (uint16_t *)(g->arena_va + OFF_A_CROUTON), 1);
    *out_submit_us = now_us() - t0;
    *out_wait_us = 0.0;
    *out_sync_used = 1;
    return 0;
  }
#if defined(__ANDROID__)
  {
    VkSubmitInfo si;
    VkSemaphoreGetFdInfoKHR sgi;
    int sfd = -1;
    double t1;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &g->cb_stem_c;
    si.signalSemaphoreCount = 1u;
    si.pSignalSemaphores = &g->sync_sem;
    if (g->queue_submit(g->queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
      return -1;
    }
    t1 = now_us();
    *out_submit_us = t1 - t0;
    memset(&sgi, 0, sizeof(sgi));
    sgi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    sgi.semaphore = g->sync_sem;
    sgi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    if (g->get_sem_fd(g->dev, &sgi, &sfd) != VK_SUCCESS) return -1;
    if (sfd >= 0) {
      struct pollfd pfd;
      pfd.fd = sfd;
      pfd.events = POLLIN;
      pfd.revents = 0;
      (void)poll(&pfd, 1, 5000);
      close(sfd);
    }
    *out_wait_us = now_us() - t1;
    *out_sync_used = 1;
    return 0;
  }
#else
  (void)data; (void)m; (void)out_submit_us; (void)out_wait_us; (void)out_sync_used;
  return -1;
#endif
}

static int gpu_run_stem_rowmajor(gpu_ctx_t *g, const vla_data_t *data,
                                 uint32_t m, double *out_stem_us) {
  double t0 = now_us();
  if (g->mock) {
    host_stem(data, m, (uint16_t *)(g->arena_va + OFF_A_ROW), 0);
    *out_stem_us = now_us() - t0;
    return 0;
  }
#if defined(__ANDROID__)
  {
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &g->cb_stem_r;
    if (g->queue_submit(g->queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1;
    if (g->queue_wait_idle(g->queue) != VK_SUCCESS) return -1;
    *out_stem_us = now_us() - t0;
    return 0;
  }
#else
  (void)data; (void)m; (void)out_stem_us;
  return -1;
#endif
}

static int gpu_run_only(gpu_ctx_t *g, const vla_data_t *data, uint32_t m,
                        double *out_gpu_us) {
  double t0 = now_us();
  if (g->mock) {
    host_stem(data, m, (uint16_t *)(g->arena_va + OFF_A_ROW), 0);
    mock_proj_crouton(data, (const uint16_t *)(g->arena_va + OFF_A_ROW), m,
                      (uint16_t *)(g->arena_va + OFF_C_ARM_C));
    *out_gpu_us = now_us() - t0;
    return 0;
  }
#if defined(__ANDROID__)
  {
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &g->cb_gpu_only;
    if (g->queue_submit(g->queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1;
    if (g->queue_wait_idle(g->queue) != VK_SUCCESS) return -1;
    *out_gpu_us = now_us() - t0;
    return 0;
  }
#else
  (void)data; (void)m; (void)out_gpu_us;
  return -1;
#endif
}

static void gpu_destroy(gpu_ctx_t *g) {
  if (g->mock) {
    free(g->arena_va);
    g->arena_va = NULL;
    return;
  }
#if defined(__ANDROID__)
  if (g->dev != VK_NULL_HANDLE) {
    if (g->queue != VK_NULL_HANDLE && g->queue_wait_idle != NULL)
      (void)g->queue_wait_idle(g->queue);
    if (g->sync_sem != VK_NULL_HANDLE) g->destroy_sem(g->dev, g->sync_sem, NULL);
    if (g->cmdpool != VK_NULL_HANDLE) g->destroy_cmdpool(g->dev, g->cmdpool, NULL);
    if (g->pipe_stem_c != VK_NULL_HANDLE) g->destroy_pipe(g->dev, g->pipe_stem_c, NULL);
    if (g->pipe_stem_r != VK_NULL_HANDLE) g->destroy_pipe(g->dev, g->pipe_stem_r, NULL);
    if (g->pipe_proj != VK_NULL_HANDLE) g->destroy_pipe(g->dev, g->pipe_proj, NULL);
    if (g->mod_stem_c != VK_NULL_HANDLE) g->destroy_shader(g->dev, g->mod_stem_c, NULL);
    if (g->mod_stem_r != VK_NULL_HANDLE) g->destroy_shader(g->dev, g->mod_stem_r, NULL);
    if (g->mod_proj != VK_NULL_HANDLE) g->destroy_shader(g->dev, g->mod_proj, NULL);
    if (g->pool != VK_NULL_HANDLE) g->destroy_pool(g->dev, g->pool, NULL);
    if (g->pl != VK_NULL_HANDLE) g->destroy_pl(g->dev, g->pl, NULL);
    if (g->dsl != VK_NULL_HANDLE) g->destroy_dsl(g->dev, g->dsl, NULL);
    if (g->buf_frame != VK_NULL_HANDLE) g->destroy_buffer(g->dev, g->buf_frame, NULL);
    if (g->mem_frame != VK_NULL_HANDLE) g->free_mem(g->dev, g->mem_frame, NULL);
    if (g->buf_stem != VK_NULL_HANDLE) g->destroy_buffer(g->dev, g->buf_stem, NULL);
    if (g->mem_stem != VK_NULL_HANDLE) g->free_mem(g->dev, g->mem_stem, NULL);
    if (g->buf_wproj != VK_NULL_HANDLE) g->destroy_buffer(g->dev, g->buf_wproj, NULL);
    if (g->mem_wproj != VK_NULL_HANDLE) g->free_mem(g->dev, g->mem_wproj, NULL);
    if (g->buf_ahb != VK_NULL_HANDLE) g->destroy_buffer(g->dev, g->buf_ahb, NULL);
    if (g->mem_ahb != VK_NULL_HANDLE) g->free_mem(g->dev, g->mem_ahb, NULL);
    g->destroy_device(g->dev, NULL);
  }
  if (g->inst != VK_NULL_HANDLE && g->destroy_instance != NULL)
    g->destroy_instance(g->inst, NULL);
  if (g->arena_va != NULL) {
    if (g->cpu_va_is_mmap) munmap(g->arena_va, g->arena_bytes);
    else if (g->ahb != NULL && g->fn_ahb_unlock != NULL)
      (void)g->fn_ahb_unlock(g->ahb, NULL);
    g->arena_va = NULL;
  }
  if (g->ahb != NULL && g->fn_ahb_release != NULL) g->fn_ahb_release(g->ahb);
  if (g->dl_vk != NULL) dlclose(g->dl_vk);
  if (g->dl_nw != NULL) dlclose(g->dl_nw);
  if (g->dl_android != NULL) dlclose(g->dl_android);
#endif
}

/* ------------------------------------------------------------------------- */
/* Interleaved 3-Arm Shape Benchmark                                         */
/* ------------------------------------------------------------------------- */

typedef struct {
  double *tot, *stem, *hoff, *proj;
  double *inv, *aload, *hmx, *cstore, *flush, *dsptot, *hmxp;
} arm_samples_t;

static int alloc_samples(arm_samples_t *s, uint32_t n) {
  uint32_t c = n ? n : 1u;
  memset(s, 0, sizeof(*s));
  s->tot    = (double *)calloc(c, sizeof(double));
  s->stem   = (double *)calloc(c, sizeof(double));
  s->hoff   = (double *)calloc(c, sizeof(double));
  s->proj   = (double *)calloc(c, sizeof(double));
  s->inv    = (double *)calloc(c, sizeof(double));
  s->aload  = (double *)calloc(c, sizeof(double));
  s->hmx    = (double *)calloc(c, sizeof(double));
  s->cstore = (double *)calloc(c, sizeof(double));
  s->flush  = (double *)calloc(c, sizeof(double));
  s->dsptot = (double *)calloc(c, sizeof(double));
  s->hmxp   = (double *)calloc(c, sizeof(double));
  return (s->tot && s->stem && s->hoff && s->proj && s->inv && s->aload &&
          s->hmx && s->cstore && s->flush && s->dsptot && s->hmxp) ? 0 : -1;
}

static void free_samples(arm_samples_t *s) {
  free(s->tot); free(s->stem); free(s->hoff); free(s->proj);
  free(s->inv); free(s->aload); free(s->hmx); free(s->cstore);
  free(s->flush); free(s->dsptot); free(s->hmxp);
  memset(s, 0, sizeof(*s));
}

static void fill_subtimers(arm_samples_t *s, uint32_t n, arm_stats_t *st) {
  stats_fill(s->tot, n, st);
  st->stem_p50_us    = calc_p50(s->stem, n);
  st->handoff_p50_us = calc_p50(s->hoff, n);
  st->proj_p50_us    = calc_p50(s->proj, n);
  st->t_inv_us       = calc_p50(s->inv, n);
  st->t_a_load_us    = calc_p50(s->aload, n);
  st->t_hmx_gemm_us  = calc_p50(s->hmx, n);
  st->t_c_store_us   = calc_p50(s->cstore, n);
  st->t_flush_us     = calc_p50(s->flush, n);
  st->t_dsp_total_us = calc_p50(s->dsptot, n);
  st->t_hmx_pure_us  = calc_p50(s->hmxp, n);
}

typedef struct {
  uint32_t m, n, k;
  uint32_t warmup, iters;
  arm_stats_t arm_a;
  arm_stats_t arm_b;
  arm_stats_t arm_c;
  double a_vs_b_speedup;
  double a_vs_c_speedup;
  double a_vs_stage_c_baseline_speedup;
  int all_parity_ok;
} shape_res_t;

static int run_shape(shape_res_t *res, gpu_ctx_t *gpu, dsp_ctx_t *dsp,
                     const vla_data_t *data, uint32_t m, uint32_t warmup,
                     uint32_t iters, uint32_t extra_proj_flags) {
  uint16_t *oracle_a = NULL, *oracle_c = NULL;
  arm_samples_t sa, sb;
  double *tc = NULL;
  uint32_t total = warmup + iters, f, k;
  size_t c_elems = (size_t)m * VLA_N;
  int rc = 0;

  memset(res, 0, sizeof(*res));
  memset(&sa, 0, sizeof(sa));
  memset(&sb, 0, sizeof(sb));
  res->m = m;
  res->n = VLA_N;
  res->k = VLA_K;
  res->warmup = warmup;
  res->iters = iters;

  if (gpu_record_shape(gpu, m) != 0) return -1;

  oracle_a = (uint16_t *)malloc((size_t)m * VLA_K * 2u);
  oracle_c = (uint16_t *)malloc(c_elems * 2u);
  tc = (double *)calloc(iters ? iters : 1u, sizeof(double));
  if (!oracle_a || !oracle_c || !tc ||
      alloc_samples(&sa, iters) != 0 || alloc_samples(&sb, iters) != 0) {
    rc = -1;
    goto cleanup;
  }

  host_stem(data, m, oracle_a, 0);
  oracle_proj(data, oracle_a, m, oracle_c);

  res->arm_a.host_copy_bytes = 0u;
  res->arm_b.host_copy_bytes = (uint64_t)m * VLA_K * 2ull * 2ull;
  res->arm_c.host_copy_bytes = 0u;

  for (f = 0u; f < total; f++) {
    for (k = 0u; k < 3u; k++) {
      uint32_t arm = (f + k) % 3u;
      int timed = (f >= warmup);
      uint32_t idx = timed ? (f - warmup) : 0u;

      if (arm == 0u) {
        double s_us = 0.0, w_us = 0.0, p0, p_us;
        int s_used = 0;
        fh_v81_tiled_proj_out_t pout;
        double t0 = now_us();
        if (gpu_run_stem_crouton_syncfd(gpu, data, m, &s_us, &w_us, &s_used) != 0) {
          rc = -1; goto cleanup;
        }
        p0 = now_us();
        if (dsp_run_proj(dsp, m, OFF_A_CROUTON, OFF_C_ARM_A, gpu->arena_va,
                         extra_proj_flags, &pout) != 0) {
          rc = -1; goto cleanup;
        }
        p_us = now_us() - p0;
        frame_sync_touch(gpu->dmabuf_fd,
                         (const uint16_t *)(gpu->arena_va + OFF_C_ARM_A), c_elems);
        {
          double dt = now_us() - t0;
          res->arm_a.ran = 1;
          if (s_used) res->arm_a.sync_fd_used = 1;
          if (pout.used_hmx != 0u) res->arm_a.hmx_used = 1;
          if (pout.used_hvx_copy != 0u) res->arm_a.used_hvx_copy = 1;
          if (pout.used_l2fetch != 0u) res->arm_a.used_l2fetch = 1;
          res->arm_a.used_va_mode = pout.used_va_mode;
          res->arm_a.m_strips = pout.m_strips;
          if (timed) {
            sa.tot[idx]    = dt;
            sa.stem[idx]   = s_us;
            sa.hoff[idx]   = w_us;
            sa.proj[idx]   = p_us;
            sa.inv[idx]    = fh_v81_tiled_utimer_to_us(pout.utimer_inv);
            sa.aload[idx]  = fh_v81_tiled_utimer_to_us(pout.utimer_a_load);
            sa.hmx[idx]    = fh_v81_tiled_utimer_to_us(pout.utimer_hmx_gemm);
            sa.cstore[idx] = fh_v81_tiled_utimer_to_us(pout.utimer_c_store);
            sa.flush[idx]  = fh_v81_tiled_utimer_to_us(pout.utimer_flush);
            sa.dsptot[idx] = fh_v81_tiled_utimer_to_us(pout.utimer_dsp_total);
            sa.hmxp[idx]   = fh_v81_tiled_utimer_to_us(pout.utimer_hmx_pure);
          }
        }
      } else if (arm == 1u) {
        double s_us = 0.0, k0, k_us, p0, p_us;
        fh_v81_tiled_proj_out_t pout;
        double t0 = now_us();
        if (gpu_run_stem_rowmajor(gpu, data, m, &s_us) != 0) {
          rc = -1; goto cleanup;
        }
        k0 = now_us();
        dma_sync_fd(gpu->dmabuf_fd, FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_RW);
        fh_pack_f16_a((const uint16_t *)(gpu->arena_va + OFF_A_ROW), m, VLA_K,
                      (uint16_t *)(gpu->arena_va + OFF_A_PACKED));
        dma_sync_fd(gpu->dmabuf_fd, FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_RW);
        k_us = now_us() - k0;
        p0 = now_us();
        if (dsp_run_proj(dsp, m, OFF_A_PACKED, OFF_C_ARM_B, gpu->arena_va,
                         extra_proj_flags, &pout) != 0) {
          rc = -1; goto cleanup;
        }
        p_us = now_us() - p0;
        frame_sync_touch(gpu->dmabuf_fd,
                         (const uint16_t *)(gpu->arena_va + OFF_C_ARM_B), c_elems);
        {
          double dt = now_us() - t0;
          res->arm_b.ran = 1;
          if (pout.used_hmx != 0u) res->arm_b.hmx_used = 1;
          if (pout.used_hvx_copy != 0u) res->arm_b.used_hvx_copy = 1;
          if (pout.used_l2fetch != 0u) res->arm_b.used_l2fetch = 1;
          res->arm_b.used_va_mode = pout.used_va_mode;
          res->arm_b.m_strips = pout.m_strips;
          if (timed) {
            sb.tot[idx]    = dt;
            sb.stem[idx]   = s_us;
            sb.hoff[idx]   = k_us;
            sb.proj[idx]   = p_us;
            sb.inv[idx]    = fh_v81_tiled_utimer_to_us(pout.utimer_inv);
            sb.aload[idx]  = fh_v81_tiled_utimer_to_us(pout.utimer_a_load);
            sb.hmx[idx]    = fh_v81_tiled_utimer_to_us(pout.utimer_hmx_gemm);
            sb.cstore[idx] = fh_v81_tiled_utimer_to_us(pout.utimer_c_store);
            sb.flush[idx]  = fh_v81_tiled_utimer_to_us(pout.utimer_flush);
            sb.dsptot[idx] = fh_v81_tiled_utimer_to_us(pout.utimer_dsp_total);
            sb.hmxp[idx]   = fh_v81_tiled_utimer_to_us(pout.utimer_hmx_pure);
          }
        }
      } else {
        double g_us = 0.0;
        double t0 = now_us();
        if (gpu_run_only(gpu, data, m, &g_us) != 0) {
          rc = -1; goto cleanup;
        }
        frame_sync_touch(gpu->dmabuf_fd,
                         (const uint16_t *)(gpu->arena_va + OFF_C_ARM_C), c_elems);
        {
          double dt = now_us() - t0;
          res->arm_c.ran = 1;
          if (timed) tc[idx] = dt;
        }
      }
    }
  }

  dma_sync_fd(gpu->dmabuf_fd, FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_READ);
  fill_subtimers(&sa, iters, &res->arm_a);
  parity_check((const uint16_t *)(gpu->arena_va + OFF_C_ARM_A), oracle_c, m,
               &res->arm_a.par);

  fill_subtimers(&sb, iters, &res->arm_b);
  parity_check((const uint16_t *)(gpu->arena_va + OFF_C_ARM_B), oracle_c, m,
               &res->arm_b.par);

  stats_fill(tc, iters, &res->arm_c);
  parity_check((const uint16_t *)(gpu->arena_va + OFF_C_ARM_C), oracle_c, m,
               &res->arm_c.par);
  dma_sync_fd(gpu->dmabuf_fd, FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_READ);

  if (res->arm_a.p50_us > 0.0) {
    res->a_vs_b_speedup = res->arm_b.p50_us / res->arm_a.p50_us;
    res->a_vs_c_speedup = res->arm_c.p50_us / res->arm_a.p50_us;
    {
      double base_us = (m == 256u) ? 4688.646 : 19056.614;
      res->a_vs_stage_c_baseline_speedup = base_us / res->arm_a.p50_us;
    }
  }
  res->all_parity_ok =
      (res->arm_a.par.parity_ok && res->arm_b.par.parity_ok &&
       res->arm_c.par.parity_ok) ? 1 : 0;

cleanup:
  free(oracle_a); free(oracle_c); free(tc);
  free_samples(&sa); free_samples(&sb);
  return rc;
}

/* ------------------------------------------------------------------------- */
/* JSON Writer (structured calibration telemetry)          */
/* ------------------------------------------------------------------------- */

static void write_arm_json(FILE *fp, const char *name, const arm_stats_t *a,
                           int comma) {
  fprintf(fp, "        \"%s\": {\n", name);
  fprintf(fp, "          \"ran\": %s,\n", a->ran ? "true" : "false");
  fprintf(fp, "          \"p50_us\": %.3f,\n", a->p50_us);
  fprintf(fp, "          \"p95_us\": %.3f,\n", a->p95_us);
  fprintf(fp, "          \"p99_us\": %.3f,\n", a->p99_us);
  fprintf(fp, "          \"min_us\": %.3f,\n", a->min_us);
  fprintf(fp, "          \"mean_us\": %.3f,\n", a->mean_us);
  fprintf(fp, "          \"fps\": %.2f,\n", a->fps);
  fprintf(fp, "          \"stem_p50_us\": %.3f,\n", a->stem_p50_us);
  fprintf(fp, "          \"handoff_p50_us\": %.3f,\n", a->handoff_p50_us);
  fprintf(fp, "          \"proj_p50_us\": %.3f,\n", a->proj_p50_us);
  fprintf(fp, "          \"t_inv_us\": %.3f,\n", a->t_inv_us);
  fprintf(fp, "          \"t_a_load_us\": %.3f,\n", a->t_a_load_us);
  fprintf(fp, "          \"t_hmx_gemm_us\": %.3f,\n", a->t_hmx_gemm_us);
  fprintf(fp, "          \"t_c_store_us\": %.3f,\n", a->t_c_store_us);
  fprintf(fp, "          \"t_flush_us\": %.3f,\n", a->t_flush_us);
  fprintf(fp, "          \"t_dsp_total_us\": %.3f,\n", a->t_dsp_total_us);
  fprintf(fp, "          \"t_hmx_pure_us\": %.3f,\n", a->t_hmx_pure_us);
  fprintf(fp, "          \"host_copy_bytes\": %llu,\n",
          (unsigned long long)a->host_copy_bytes);
  fprintf(fp, "          \"hmx_used\": %s,\n", a->hmx_used ? "true" : "false");
  fprintf(fp, "          \"sync_fd_used\": %s,\n",
          a->sync_fd_used ? "true" : "false");
  fprintf(fp, "          \"used_hvx_copy\": %s,\n",
          a->used_hvx_copy ? "true" : "false");
  fprintf(fp, "          \"used_l2fetch\": %s,\n",
          a->used_l2fetch ? "true" : "false");
  fprintf(fp, "          \"used_va_mode\": %u,\n", a->used_va_mode);
  fprintf(fp, "          \"m_strips\": %u,\n", a->m_strips);
  fprintf(fp, "          \"mismatches\": %llu,\n",
          (unsigned long long)a->par.mismatches);
  fprintf(fp, "          \"nan_inf_count\": %llu,\n",
          (unsigned long long)a->par.nan_inf_count);
  fprintf(fp, "          \"max_abs_err\": %.8g,\n", a->par.max_abs_err);
  fprintf(fp, "          \"nmse\": %.8g,\n", a->par.nmse);
  fprintf(fp, "          \"parity_ok\": %s\n",
          a->par.parity_ok ? "true" : "false");
  fprintf(fp, "        }%s\n", comma ? "," : "");
}

static void write_report_json(FILE *fp, int mock, const env_audit_t *env,
                              const gpu_ctx_t *gpu, const dsp_ctx_t *dsp,
                              const shape_res_t *shapes, uint32_t n_shapes,
                              int overall_pass) {
  char e1[512], e2[512];
  uint32_t i;
  int any_hmx = 0, any_sfd = 0;
  for (i = 0u; i < n_shapes; i++) {
    if (shapes[i].arm_a.hmx_used) any_hmx = 1;
    if (shapes[i].arm_a.sync_fd_used) any_sfd = 1;
  }

  fprintf(fp, "{\n");
  fprintf(fp, "  \"probe\": \"sm8850_v81_tiled_vla_abc\",\n");
  fprintf(fp, "  \"mode\": \"%s\",\n", mock ? "mock" : "live");

  fprintf(fp, "  \"env\": {\n");
  fprintf(fp, "    \"uid\": %u,\n", env->uid);
  fprintf(fp, "    \"euid\": %u,\n", env->euid);
  json_escape(env->selinux_enforce, e1, sizeof(e1));
  fprintf(fp, "    \"selinux_enforce\": \"%s\",\n", e1);
  json_escape(env->ro_build_type, e1, sizeof(e1));
  fprintf(fp, "    \"ro_build_type\": \"%s\",\n", e1);
  json_escape(env->ro_build_release, e1, sizeof(e1));
  fprintf(fp, "    \"ro_build_release\": \"%s\",\n", e1);
  json_escape(env->ro_soc_model, e1, sizeof(e1));
  fprintf(fp, "    \"ro_soc_model\": \"%s\",\n", e1);
  json_escape(env->ro_board_platform, e1, sizeof(e1));
  fprintf(fp, "    \"ro_board_platform\": \"%s\"\n", e1);
  fprintf(fp, "  },\n");

  json_escape(gpu->device_name, e1, sizeof(e1));
  fprintf(fp, "  \"device_info\": {\n");
  fprintf(fp, "    \"vulkan_device\": \"%s\",\n", e1);
  fprintf(fp, "    \"vendor_id\": \"0x%x\",\n", gpu->vendor_id);
  fprintf(fp, "    \"device_id\": \"0x%x\",\n", gpu->device_id);
  fprintf(fp, "    \"driver_version\": %u,\n", gpu->driver_version);
  fprintf(fp, "    \"api_version\": \"0x%x\",\n", gpu->api_version);
  fprintf(fp, "    \"subgroup_size\": %u,\n", gpu->subgroup_size);
  fprintf(fp, "    \"ext_cooperative_matrix\": %s,\n", gpu->ext_coop_matrix ? "true" : "false");
  fprintf(fp, "    \"ext_int_dot_product\": %s,\n", gpu->ext_int_dot_product ? "true" : "false");
  fprintf(fp, "    \"ext_8bit_storage\": %s,\n", gpu->ext_8bit_storage ? "true" : "false");
  fprintf(fp, "    \"ext_16bit_storage\": %s,\n", gpu->ext_16bit_storage ? "true" : "false");
  fprintf(fp, "    \"ext_f16_i8\": %s,\n", gpu->ext_f16_i8 ? "true" : "false");
  fprintf(fp, "    \"ext_ahb\": %s,\n", gpu->ext_ahb ? "true" : "false");
  fprintf(fp, "    \"ext_dmabuf\": %s,\n", gpu->ext_dmabuf ? "true" : "false");
  fprintf(fp, "    \"ext_ext_sem_fd\": %s,\n", gpu->ext_ext_sem_fd ? "true" : "false");
  fprintf(fp, "    \"hmx_used\": %s,\n", any_hmx ? "true" : "false");
  fprintf(fp, "    \"sync_fd_used\": %s\n", any_sfd ? "true" : "false");
  fprintf(fp, "  },\n");

  json_escape(gpu->err, e1, sizeof(e1));
  fprintf(fp, "  \"ahb\": {\n");
  fprintf(fp, "    \"arena_bytes\": %zu,\n", gpu->arena_bytes);
  fprintf(fp, "    \"ahb_alloc_ok\": %s,\n", gpu->ahb_alloc_ok ? "true" : "false");
  fprintf(fp, "    \"ahb_num_fds\": %d,\n", gpu->ahb_num_fds);
  fprintf(fp, "    \"vk_ahb_import_ok\": %s,\n", gpu->vk_ahb_import_ok ? "true" : "false");
  fprintf(fp, "    \"vk_dmabuf_import_ok\": %s,\n", gpu->vk_dmabuf_import_ok ? "true" : "false");
  fprintf(fp, "    \"sync_fd_ok\": %s,\n", gpu->sync_fd_ok ? "true" : "false");
  fprintf(fp, "    \"transport_mode\": %d,\n", dsp->transport_mode);
  json_escape(dsp->transport_name, e2, sizeof(e2));
  fprintf(fp, "    \"transport_name\": \"%s\",\n", e2);
  fprintf(fp, "    \"remote_mem_map_rc\": %d,\n", dsp->remote_mem_map_rc);
  fprintf(fp, "    \"cdsp_fastrpc_mmap_rc\": %d,\n", dsp->fastrpc_mmap_rc);
  fprintf(fp, "    \"map_arena_rc\": %d,\n", dsp->map_arena_rc);
  fprintf(fp, "    \"map_method_used\": %u,\n", dsp->map_arena_out.map_method_used);
  fprintf(fp, "    \"arena_dsp_va\": \"0x%llx\",\n",
          (unsigned long long)dsp->arena_dsp_va);
  fprintf(fp, "    \"err\": \"%s\"\n", e1);
  fprintf(fp, "  },\n");

  json_escape(dsp->uri_used, e1, sizeof(e1));
  json_escape(dsp->err, e2, sizeof(e2));
  fprintf(fp, "  \"dsp\": {\n");
  fprintf(fp, "    \"uri_used\": \"%s\",\n", e1);
  fprintf(fp, "    \"unsigned_pd_rc\": %d,\n", dsp->unsigned_pd_rc);
  fprintf(fp, "    \"open_rc\": %d,\n", dsp->open_rc);
  fprintf(fp, "    \"ping_rc\": %d,\n", dsp->ping_rc);
  fprintf(fp, "    \"compiled_arch\": %u,\n", dsp->ping_out.compiled_arch);
  fprintf(fp, "    \"sym_mask\": \"0x%x\",\n", dsp->ping_out.sym_mask);
  fprintf(fp, "    \"eff_mhz\": %.3f,\n", (double)dsp->ping_out.eff_mhz_x1000 / 1000.0);
  fprintf(fp, "    \"vtcm_total_bytes\": %u,\n", dsp->ping_out.vtcm_total_bytes);
  fprintf(fp, "    \"hvx_checksum\": %u,\n", dsp->ping_out.hvx_checksum);
  fprintf(fp, "    \"crm_rc\": %d,\n", dsp->crm_rc);
  fprintf(fp, "    \"crm_ctx_id\": %u,\n", dsp->crm_out.ctx_id);
  fprintf(fp, "    \"crm_vtcm_bytes\": %u,\n", dsp->crm_out.vtcm_bytes);
  fprintf(fp, "    \"pwr_rc\": %d,\n", dsp->pwr_rc);
  fprintf(fp, "    \"hmx_mode_used\": %u,\n", dsp->pwr_out.hmx_mode_used);
  fprintf(fp, "    \"load_w_rc\": %d,\n", dsp->load_w_rc);
  fprintf(fp, "    \"w_vtcm_bytes\": %u,\n", dsp->load_w_out.w_vtcm_bytes);
  fprintf(fp, "    \"hmx_ready\": %s,\n", dsp->hmx_ready ? "true" : "false");
  fprintf(fp, "    \"err\": \"%s\"\n", e2);
  fprintf(fp, "  },\n");

  fprintf(fp, "  \"shapes\": [\n");
  for (i = 0u; i < n_shapes; i++) {
    const shape_res_t *s = &shapes[i];
    fprintf(fp, "    {\n");
    fprintf(fp, "      \"m\": %u,\n", s->m);
    fprintf(fp, "      \"n\": %u,\n", s->n);
    fprintf(fp, "      \"k\": %u,\n", s->k);
    fprintf(fp, "      \"warmup\": %u,\n", s->warmup);
    fprintf(fp, "      \"iters\": %u,\n", s->iters);
    fprintf(fp, "      \"arms\": {\n");
    write_arm_json(fp, "zero_copy_shader_tiled_hmx", &s->arm_a, 1);
    write_arm_json(fp, "cpu_staged_hmx", &s->arm_b, 1);
    write_arm_json(fp, "gpu_only_adreno840", &s->arm_c, 0);
    fprintf(fp, "      },\n");
    fprintf(fp, "      \"ratios\": {\n");
    fprintf(fp, "        \"a_vs_b_speedup\": %.4f,\n", s->a_vs_b_speedup);
    fprintf(fp, "        \"a_vs_c_speedup\": %.4f,\n", s->a_vs_c_speedup);
    fprintf(fp, "        \"a_vs_stage_c_baseline_speedup\": %.4f\n",
            s->a_vs_stage_c_baseline_speedup);
    fprintf(fp, "      },\n");
    fprintf(fp, "      \"all_parity_ok\": %s\n", s->all_parity_ok ? "true" : "false");
    fprintf(fp, "    }%s\n", (i + 1u < n_shapes) ? "," : "");
  }
  fprintf(fp, "  ],\n");
  fprintf(fp, "  \"checksum_sink\": %u,\n", (unsigned)g_checksum_sink);
  fprintf(fp, "  \"pass\": %s\n", overall_pass ? "true" : "false");
  fprintf(fp, "}\n");
}

/* ------------------------------------------------------------------------- */
/* CLI & Main                                                                */
/* ------------------------------------------------------------------------- */

int main(int argc, char **argv) {
#if defined(__ANDROID__)
  int mock = 0;
#else
  int mock = 1;
#endif
  int force_pra = 0;
  uint32_t extra_proj_flags = 0u;
  const char *lib_dir = ".";
  const char *skel_name = "libfreehexagon_v81_hmx_tiled_skel.so";
  const char *json_path = NULL;
  const char *shapes_csv = "256,1024";
  uint32_t warmup = 0u, iters = 0u;
  int warmup_set = 0, iters_set = 0;
  uint32_t shape_ms[4];
  uint32_t n_shapes = 0u;
  int i;

  env_audit_t env;
  vla_data_t data;
  gpu_ctx_t gpu;
  dsp_ctx_t dsp;
  shape_res_t results[4];
  int overall_pass = 0;
  int init_ok = 1;

  for (i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--mock") == 0) {
      mock = 1;
    } else if (strcmp(argv[i], "--live") == 0) {
      mock = 0;
    } else if (strcmp(argv[i], "--force-pra") == 0) {
      force_pra = 1;
    } else if (strcmp(argv[i], "--inline-dcclean") == 0) {
      extra_proj_flags |= FH_V81_TILED_PROJ_F_INLINE_DCCLEAN;
    } else if (strcmp(argv[i], "--lib-dir") == 0 && i + 1 < argc) {
      lib_dir = argv[++i];
    } else if (strcmp(argv[i], "--skel") == 0 && i + 1 < argc) {
      skel_name = argv[++i];
    } else if (strcmp(argv[i], "--shapes") == 0 && i + 1 < argc) {
      shapes_csv = argv[++i];
    } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = (uint32_t)strtoul(argv[++i], NULL, 10);
      warmup_set = 1;
    } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = (uint32_t)strtoul(argv[++i], NULL, 10);
      iters_set = 1;
    } else if (strcmp(argv[i], "--json") == 0) {
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        json_path = argv[++i];
      } else {
        json_path = "-";
      }
    } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
      fprintf(stderr,
              "Usage: %s [--live|--mock] [--lib-dir DIR] [--skel SO]\n"
              "          [--shapes 256,1024] [--warmup N] [--iters N]\n"
              "          [--force-pra] [--inline-dcclean] [--json [PATH|-]]\n",
              argv[0]);
      return 0;
    }
  }

  if (!warmup_set) warmup = mock ? 0u : 20u;
  if (!iters_set) iters = mock ? 1u : 150u;
  if (iters == 0u) iters = 1u;

  /* Security invariant: NEVER execute --live as uid=0! */
  if (!mock && geteuid() == 0) {
    fprintf(stderr, "FAIL_CLOSED: geteuid()==0 forbidden in --live mode (strict uid=2000)\n");
    return 2;
  }

  {
    char tmp[64];
    char *tok, *save = NULL;
    snprintf(tmp, sizeof(tmp), "%s", shapes_csv);
    for (tok = strtok_r(tmp, ",", &save); tok != NULL && n_shapes < 4u;
         tok = strtok_r(NULL, ",", &save)) {
      uint32_t mv = (uint32_t)strtoul(tok, NULL, 10);
      if (mv == 256u || mv == 1024u) shape_ms[n_shapes++] = mv;
    }
    if (n_shapes == 0u) {
      shape_ms[0] = 256u;
      shape_ms[1] = 1024u;
      n_shapes = 2u;
    }
  }

  collect_env(&env, mock);
  memset(&gpu, 0, sizeof(gpu));
  memset(&dsp, 0, sizeof(dsp));
  memset(results, 0, sizeof(results));

  if (data_init(&data) != 0) {
    fprintf(stderr, "FATAL: data_init OOM\n");
    return 1;
  }

  if (gpu_init(&gpu, mock, &data) != 0) {
    fprintf(stderr, "ERROR: gpu_init failed: %s\n", gpu.err);
    init_ok = 0;
  }
  if (init_ok && dsp_init(&dsp, mock, lib_dir, skel_name, &data) != 0) {
    fprintf(stderr, "ERROR: dsp_init failed: %s\n", dsp.err);
    init_ok = 0;
  }
  if (init_ok &&
      dsp_map_arena(&dsp, gpu.dmabuf_fd, gpu.arena_va, gpu.arena_bytes,
                    force_pra) != 0) {
    fprintf(stderr, "ERROR: dsp_map_arena failed: %s\n", dsp.err);
    init_ok = 0;
  }

  if (init_ok) {
    uint32_t s;
    int all_ok = 1;
    for (s = 0u; s < n_shapes; s++) {
      if (run_shape(&results[s], &gpu, &dsp, &data, shape_ms[s], warmup, iters,
                    extra_proj_flags) != 0) {
        fprintf(stderr, "ERROR: run_shape(M=%u) failed\n", shape_ms[s]);
        all_ok = 0;
        break;
      }
      if (!results[s].all_parity_ok) all_ok = 0;
      if (!mock && (!results[s].arm_a.hmx_used || !results[s].arm_a.sync_fd_used)) {
        all_ok = 0;
      }
    }
    overall_pass =
        (all_ok && (gpu.vk_ahb_import_ok || gpu.vk_dmabuf_import_ok) &&
         (dsp.fastrpc_mmap_rc == 0 || dsp.remote_mem_map_rc == 0)) ? 1 : 0;
  }

  if (json_path != NULL && strcmp(json_path, "-") != 0) {
    FILE *fp = fopen(json_path, "w");
    if (fp != NULL) {
      write_report_json(fp, mock, &env, &gpu, &dsp, results, n_shapes, overall_pass);
      fclose(fp);
    } else {
      fprintf(stderr, "ERROR: cannot open json output %s: %s\n", json_path,
              strerror(errno));
    }
  } else {
    write_report_json(stdout, mock, &env, &gpu, &dsp, results, n_shapes, overall_pass);
  }

  dsp_unmap_arena(&dsp, gpu.dmabuf_fd, gpu.arena_va, gpu.arena_bytes);
  dsp_close(&dsp);
  gpu_destroy(&gpu);
  data_free(&data);
  return overall_pass ? 0 : 1;
}
