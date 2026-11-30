/* SPDX-License-Identifier: Apache-2.0 */
/*
 * iq9075_vla_abc_killtest.c - IQ-9075 (QCS9075) 10-Min 3-Arm(+C split)
 * Interleaved A/B/C Vision-to-Projection VLA Kill-Test host runner.
 *
 * All 4 arms compute the EXACT same function (Stage 1a 3x3 Gaussian +
 * pool -> S[M,64]; Stage 1b grouped-4 stem+ReLU -> A[M,1024]; Stage 2
 * C = A x W_proj^T in F16Crouton_TCM byte layout), verified against a
 * scalar CPU reference oracle (nmse <= 1e-5, mismatches == 0):
 *   A  zero_copy : Adreno stem (crouton) -> SYNC_FD poll -> dual-HTP HMX,
 *                  host_copy_bytes = 0 (DMA-BUF pre-mapped into both PDs).
 *   B  cpu_staged: Adreno stem (row-major) -> CPU pack/swizzle -> dual-HTP.
 *   C1 htp_only  : dual-HTP stem (separable) + HMX, zero GPU.
 *   C2 gpu_only  : single Vulkan command buffer stem+GEMM, zero HTP.
 * Arm order rotates every frame: order[(f + k) % 4] over {A,B,C1,C2}.
 * At the end of every timed frame each arm performs DMA_BUF_IOCTL_SYNC
 * (START|READ + END|READ, live) and touches a volatile checksum word.
 *
 * Modes: --mock (CPU-emulated silicon, real skeleton invokes) and --live
 * (Adreno 663 Vulkan 1.2 + cdsp/cdsp1 FastRPC; fails closed without HW).
 * Reuses proven ABIs: self-contained dlopen Vulkan loader with exact
 * VK_STRUCTURE_TYPE_* constants (adreno663_spirv_bench.c), and
 * remote_mem_map(domain, fd, 0, 0, size, &va) with ADSP_LIBRARY_PATH
 * prepended BEFORE dlopen("libcdsprpc.so") (freehexagon_llm_runner.c).
 */
#define _POSIX_C_SOURCE 200809L
#include "freehexagon_vla_abi.h"
#include "vla_spirv_embed.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__linux__)
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

/* ---------------- FP16 helpers (host scalar oracle) ---------------- */
static float f32_from_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t bits_from_f32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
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
  return (((m >> 2) & 7u) << 7) | (((m >> 1) & 1u) << 6) | ((c & 31u) << 1) | (m & 1u);
}
/* Pack row-major A[M,K] -> F16Crouton_TCM tiles (Arm B CPU swizzle). */
static void fh_pack_f16_a(const uint16_t *a_mk, uint32_t m, uint32_t k, uint16_t *out) {
  uint32_t m_tiles = (m + 31u) >> 5, k_tiles = (k + 31u) >> 5;
  uint32_t mt, kt, r, c;
  for (mt = 0u; mt < m_tiles; mt++)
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
static void fh_unpack_f16_c(const uint16_t *in, uint32_t m, uint32_t n, uint16_t *out) {
  uint32_t m_tiles = (m + 31u) >> 5, n_tiles = (n + 31u) >> 5;
  uint32_t mt, nt, r, oc;
  for (mt = 0u; mt < m_tiles; mt++)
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

/* ---------------- deterministic data (LCG) ---------------- */
static uint32_t g_lcg;
static float lcg_range(float lo, float hi) {
  g_lcg = g_lcg * 1664525u + 1013904223u;
  float u = (float)((g_lcg >> 8) & 0xFFFFFFu) / 16777216.0f;
  return lo + (hi - lo) * u;
}
typedef struct {
  uint16_t *frame;   /* [512*512*4] f16 */
  float *frame_f32;  /* preconverted for host oracle/mock stems */
  uint16_t *stem;    /* W_stem[1024*16] | b_stem[1024] */
  uint16_t *wproj;   /* [1024*1024] f16 row-major [N][K] */
} vla_data_t;
static int data_init(vla_data_t *d) {
  size_t i, nf = 512u * 512u * 4u;
  memset(d, 0, sizeof(*d));
  d->frame = (uint16_t *)malloc(nf * 2u);
  d->frame_f32 = (float *)malloc(nf * 4u);
  d->stem = (uint16_t *)malloc(FH_VLA_STEM_BYTES);
  d->wproj = (uint16_t *)malloc(FH_VLA_WPROJ_BYTES);
  if (!d->frame || !d->frame_f32 || !d->stem || !d->wproj) return -1;
  g_lcg = 0x90750001u;
  for (i = 0; i < nf; i++) {
    float v = lcg_range(-0.5f, 0.5f);
    d->frame[i] = f32_to_f16(v);
    d->frame_f32[i] = f16_to_f32(d->frame[i]);
  }
  g_lcg = 0x90750002u;
  for (i = 0; i < 1024u * 16u; i++) d->stem[i] = f32_to_f16(lcg_range(-0.18f, 0.18f));
  for (i = 0; i < 1024u; i++)
    d->stem[16384u + i] = f32_to_f16(lcg_range(-0.05f, 0.05f));
  g_lcg = 0x90750003u;
  for (i = 0; i < 1024u * 1024u; i++) d->wproj[i] = f32_to_f16(lcg_range(-0.08f, 0.08f));
  return 0;
}
static void data_free(vla_data_t *d) {
  free(d->frame); free(d->frame_f32); free(d->stem); free(d->wproj);
  memset(d, 0, sizeof(*d));
}
static void shape_geom(uint32_t m, uint32_t *grid_w, uint32_t *patch, uint32_t *block) {
  *grid_w = (m == 256u) ? 16u : 32u;
  *patch = (m == 256u) ? 32u : 16u;
  *block = (m == 256u) ? 8u : 4u;
}

/* ---- Stage 1a+1b on host (exact shader math; used by oracle + mock GPU
 * stems). Writes A row-major, or crouton when crouton!=0. The 3x3 stencil
 * is never shortcut: every pixel evaluates all 9 taps. ---- */
static void host_stem(const vla_data_t *d, uint32_t m_total, uint16_t *a_out, int crouton) {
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
        for (yy = 0u; yy < block; yy++)
          for (xx = 0u; xx < block; xx++) {
            int32_t y = y0 + (int32_t)yy, x = x0 + (int32_t)xx, dy, dx;
            float acc = 0.0f;
            for (dy = -1; dy <= 1; dy++)
              for (dx = -1; dx <= 1; dx++) {
                int32_t cy = y + dy < 0 ? 0 : (y + dy > 511 ? 511 : y + dy);
                int32_t cx = x + dx < 0 ? 0 : (x + dx > 511 ? 511 : x + dx);
                acc += wgt[(dy + 1) * 3 + (dx + 1)] *
                       d->frame_f32[((size_t)cy * 512u + (size_t)cx) * 4u + c];
              }
            sum += (acc * (1.0f / 16.0f)) * gain[c] + biasv[c];
          }
        sbuf[sb * 4u + c] = f16_to_f32(f32_to_f16(sum / (float)(block * block)));
      }
    }
    for (oc = 0u; oc < 1024u; oc++) {
      uint32_t g = oc >> 8, j;
      float acc = f16_to_f32(d->stem[16384u + oc]);
      for (j = 0u; j < 16u; j++) acc += sbuf[g * 16u + j] * f16_to_f32(d->stem[oc * 16u + j]);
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
/* Scalar CPU reference oracle: C row-major f16 (independent loop order:
 * per-(n,m) dot products over ascending k with FP32 accumulation). */
static void oracle_proj(const vla_data_t *d, const uint16_t *a_row, uint32_t m, uint16_t *c_row) {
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
    for (k = 0u; k < 1024u; k++) wf[k] = f16_to_f32(d->wproj[(size_t)n * 1024u + k]);
    for (r = 0u; r < m; r++) {
      const float *ar = af + (size_t)r * 1024u;
      float acc = 0.0f;
      for (k = 0u; k < 1024u; k++) acc += ar[k] * wf[k];
      c_row[(size_t)r * 1024u + n] = f32_to_f16(acc);
    }
  }
  free(af);
}
/* Mock Arm C2 Stage 2: scalar GEMM writing crouton directly (mirrors
 * vla_proj_crouton.comp subgroup reduction with FP32 accumulation). */
static void mock_proj_crouton(const vla_data_t *d, const uint16_t *a_row,
                              uint32_t m, uint16_t *c_crouton) {
  uint16_t *tmp = (uint16_t *)malloc((size_t)m * 1024u * 2u);
  uint32_t r, n;
  if (tmp == NULL) return;
  oracle_proj(d, a_row, m, tmp);
  for (r = 0u; r < m; r++)
    for (n = 0u; n < 1024u; n++) {
      uint16_t *tile = c_crouton + ((size_t)(r >> 5) * 32u + (n >> 5)) * 1024u;
      tile[crouton_idx(r & 31u, n & 31u)] = tmp[(size_t)r * 1024u + n];
    }
  free(tmp);
}

/* ---------------- parity + timing stats ---------------- */
#define VLA_MISMATCH_TOL 2e-3
typedef struct {
  double max_abs_err, nmse;
  uint64_t mismatches, nan_inf_count;
  int parity_ok;
} parity_t;
static void parity_check(const uint16_t *c_crouton, const uint16_t *ref_row,
                         uint32_t m, parity_t *p) {
  uint16_t *row = (uint16_t *)malloc((size_t)m * 1024u * 2u);
  size_t i, n = (size_t)m * 1024u;
  double se = 0.0, sr = 0.0;
  memset(p, 0, sizeof(*p));
  if (row == NULL) { p->parity_ok = 0; p->mismatches = n; return; }
  fh_unpack_f16_c(c_crouton, m, 1024u, row);
  for (i = 0; i < n; i++) {
    float a = f16_to_f32(row[i]), b = f16_to_f32(ref_row[i]);
    double diff;
    if (isnan(a) || isinf(a)) p->nan_inf_count++;
    diff = (double)a - (double)b;
    if (fabs(diff) > p->max_abs_err) p->max_abs_err = fabs(diff);
    if (fabs(diff) > VLA_MISMATCH_TOL) p->mismatches++;
    se += diff * diff;
    sr += (double)b * (double)b;
  }
  p->nmse = (sr > 0.0) ? se / sr : se;
  p->parity_ok = (p->mismatches == 0u && p->nmse <= 1e-5 && p->nan_inf_count == 0u) ? 1 : 0;
  free(row);
}
static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x < y) ? -1 : (x > y) ? 1 : 0;
}
typedef struct {
  double p50, p95, p99, min_v, mean, fps;
  uint64_t host_copy_bytes, pd_iova_bytes;
  parity_t par;
} arm_stats_t;
static void stats_fill(double *samples, uint32_t n, arm_stats_t *s) {
  uint32_t i;
  double sum = 0.0;
  if (n == 0u) { memset(&s->p50, 0, sizeof(double) * 6); return; }
  qsort(samples, n, sizeof(double), cmp_double);
  for (i = 0u; i < n; i++) sum += samples[i];
  s->min_v = samples[0];
  s->mean = sum / (double)n;
  s->p50 = samples[(uint32_t)((n - 1u) * 50u / 100u)];
  s->p95 = samples[(uint32_t)((n - 1u) * 95u / 100u)];
  s->p99 = samples[(uint32_t)((n - 1u) * 99u / 100u)];
  s->fps = (s->mean > 0.0) ? 1e6 / s->mean : 0.0;
}
static double now_us(void) {
  struct timespec ts;
  (void)clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
static void *xalloc128(size_t n) { /* 128B-aligned heap buffer for pra */
  void *p = NULL;
  if (posix_memalign(&p, 128u, n) != 0) return NULL;
  return p;
}

/* ---------------- DMA-BUF sync + CPU-visible touch ---------------- */
#if defined(__linux__)
struct fh_dma_buf_sync { uint64_t flags; };
#define FH_DMA_BUF_IOCTL_SYNC _IOW('b', 0, struct fh_dma_buf_sync)
#define FH_DMA_BUF_SYNC_READ 1ull
#define FH_DMA_BUF_SYNC_WRITE 2ull
#define FH_DMA_BUF_SYNC_RW 3ull
#define FH_DMA_BUF_SYNC_START 0ull
#define FH_DMA_BUF_SYNC_END 4ull
static void dma_sync_fd(int fd, uint64_t flags) {
  struct fh_dma_buf_sync s;
  if (fd < 0) return;
  s.flags = flags;
  if (ioctl(fd, FH_DMA_BUF_IOCTL_SYNC, &s) != 0) {
    fprintf(stderr, "[vla] DMA_BUF_IOCTL_SYNC fd=%d flags=%llu: %s\n", fd,
            (unsigned long long)flags, strerror(errno));
  }
}
#else
static void dma_sync_fd(int fd, uint64_t flags) { (void)fd; (void)flags; }
#endif
static volatile uint32_t g_checksum_sink;
/* End-of-frame coherence: SYNC START|READ, volatile checksum touch of the
 * first and last output words, SYNC END|READ (every arm, every frame). */
static void frame_sync_touch(int fd, const uint16_t *c_ptr, size_t c_elems) {
#if defined(__linux__)
  dma_sync_fd(fd, FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_READ);
#else
  dma_sync_fd(fd, 1ull);
#endif
  if (c_ptr != NULL && c_elems > 0u) {
    g_checksum_sink ^= (uint32_t)c_ptr[0] | ((uint32_t)c_ptr[c_elems - 1u] << 16);
  }
#if defined(__linux__)
  dma_sync_fd(fd, FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_READ);
#else
  dma_sync_fd(fd, 5ull);
#endif
}

/* ---------------- FastRPC sessions (mock direct / live dlopen) ---------------- */
#if defined(__linux__)
typedef union { struct { void *pv; size_t nLen; } buf; int32_t h; } fh_rpc_arg_t;
_Static_assert(sizeof(fh_rpc_arg_t) == 16u, "remote_arg must be 16B union");
typedef int (*fn_sess_ctl_t)(uint32_t, void *, uint32_t);
typedef int (*fn_open64_t)(const char *, uint64_t *);
typedef int (*fn_invoke64_t)(uint64_t, uint32_t, fh_rpc_arg_t *);
typedef int (*fn_close64_t)(uint64_t);
typedef int (*fn_mem_map_t)(int domain, int fd, int flags, uint64_t vaddrin,
                            size_t size, uint64_t *vaddrout);
typedef int (*fn_mem_unmap_t)(int domain, uint64_t vaddrin, size_t size);
static struct {
  void *dl;
  fn_sess_ctl_t session_control;
  fn_open64_t handle64_open;
  fn_invoke64_t handle64_invoke;
  fn_close64_t handle64_close;
  fn_mem_map_t mem_map;
  fn_mem_unmap_t mem_unmap;
  int loaded;
} g_rpc;
static void prepend_env(const char *name, const char *dir) {
  const char *old = getenv(name);
  char buf[2048];
  if (old != NULL && old[0] != '\0') (void)snprintf(buf, sizeof(buf), "%s;%s", dir, old);
  else (void)snprintf(buf, sizeof(buf), "%s;/usr/lib/rfsa/adsp;/dsp;/usr/lib/dsp", dir);
  (void)setenv(name, buf, 1);
}
static int rpc_load(const char *lib_dir) {
  static const char *const cands[] = {"libcdsprpc.so", "libcdsprpc.so.1",
                                      "/usr/lib/libcdsprpc.so.1"};
  size_t i;
  if (g_rpc.loaded) return 0;
  /* ADSP_LIBRARY_PATH prepended BEFORE dlopen("libcdsprpc.so"). */
  prepend_env("ADSP_LIBRARY_PATH", lib_dir);
  prepend_env("DSP_LIBRARY_PATH", lib_dir);
  for (i = 0u; i < sizeof(cands) / sizeof(cands[0]); i++) {
    g_rpc.dl = dlopen(cands[i], RTLD_NOW);
    if (g_rpc.dl != NULL) break;
  }
  if (g_rpc.dl == NULL) return -1;
  *(void **)&g_rpc.session_control = dlsym(g_rpc.dl, "remote_session_control");
  *(void **)&g_rpc.handle64_open = dlsym(g_rpc.dl, "remote_handle64_open");
  *(void **)&g_rpc.handle64_invoke = dlsym(g_rpc.dl, "remote_handle64_invoke");
  *(void **)&g_rpc.handle64_close = dlsym(g_rpc.dl, "remote_handle64_close");
  *(void **)&g_rpc.mem_map = dlsym(g_rpc.dl, "remote_mem_map");
  *(void **)&g_rpc.mem_unmap = dlsym(g_rpc.dl, "remote_mem_unmap");
  if (!g_rpc.handle64_open || !g_rpc.handle64_invoke || !g_rpc.handle64_close ||
      !g_rpc.mem_map) return -1;
  g_rpc.loaded = 1;
  return 0;
}
#endif

typedef struct {
  int is_live, is_open, domain_id;
  uint32_t rank;
  const char *dom_tag;
  uint64_t handle;
  fh_vla_ping_out_t pout;
  fh_vla_init_out_t iout;
  uint64_t iova_bytes; /* sum of remote_mem_map sizes on this PD */
} vla_sess_t;
static void mk_pra(fh_vla_remote_arg_t *pra, uint32_t i, void *p, uint32_t len) {
  pra[i].buf = p;
  pra[i].len = len;
  pra[i].reserved_pad = 0u;
}
static int sess_invoke(vla_sess_t *s, uint32_t sc, fh_vla_remote_arg_t *pra, uint32_t n) {
  if (!s->is_live) {
    (void)n;
    return freehexagon_vla_skel_handle_invoke(s->handle, sc, pra);
  }
#if defined(__linux__)
  {
    fh_rpc_arg_t ra[8];
    uint32_t i;
    if (n > 8u) return -1;
    memset(ra, 0, sizeof(ra));
    for (i = 0u; i < n; i++) { ra[i].buf.pv = pra[i].buf; ra[i].buf.nLen = (size_t)pra[i].len; }
    return g_rpc.handle64_invoke(s->handle, sc, ra);
  }
#else
  (void)sc; (void)pra; (void)n;
  return -1;
#endif
}
static int sess_open_init(vla_sess_t *s, int is_live, uint32_t rank, const char *lib_dir,
                          const vla_data_t *data) {
  fh_vla_ping_in_t *pin = (fh_vla_ping_in_t *)xalloc128(sizeof(*pin));
  fh_vla_init_in_t *iin = (fh_vla_init_in_t *)xalloc128(sizeof(*iin));
  fh_vla_load_in_t *lin = (fh_vla_load_in_t *)xalloc128(sizeof(*lin));
  void *pout_b = xalloc128(sizeof(fh_vla_ping_out_t));
  void *iout_b = xalloc128(sizeof(fh_vla_init_out_t));
  void *lout_b = xalloc128(sizeof(fh_vla_load_out_t));
  void *w_b = xalloc128(FH_VLA_WPROJ_BYTES);
  fh_vla_remote_arg_t pra[3];
  int rc = -1;
  memset(s, 0, sizeof(*s));
  s->is_live = is_live;
  s->rank = rank;
  s->domain_id = (rank == 0u) ? 3 : 4;
  s->dom_tag = (rank == 0u) ? "cdsp" : "cdsp1";
  s->handle = (uint64_t)(rank + 1u);
  if (pin == NULL || iin == NULL || lin == NULL || pout_b == NULL || iout_b == NULL ||
      lout_b == NULL || w_b == NULL) goto out;
  if (is_live) {
#if defined(__linux__)
    char uri[256];
    struct { int32_t domain; int32_t enable; } ctl;
    if (rpc_load(lib_dir) != 0) goto out;
    if (g_rpc.session_control != NULL) {
      ctl.domain = s->domain_id;
      ctl.enable = 1;
      (void)g_rpc.session_control(2u, &ctl, (uint32_t)sizeof(ctl));
    }
    (void)snprintf(uri, sizeof(uri),
                   "%s:///libfreehexagon_vla_skel.so?"
                   "freehexagon_vla_skel_handle_invoke&_modver=1.0&_dom=%s",
                   "file", s->dom_tag);
    rc = g_rpc.handle64_open(uri, &s->handle);
    if (rc != 0) {
      (void)snprintf(uri, sizeof(uri),
                     "%s:///libfreehexagon_vla_skel.so?"
                     "freehexagon_vla_skel_invoke&_dom=%s",
                     "file", s->dom_tag);
      rc = g_rpc.handle64_open(uri, &s->handle);
    }
    if (rc != 0) {
      fprintf(stderr, "[vla] open(%s) failed rc=%d\n", s->dom_tag, rc);
      rc = -1;
      goto out;
    }
#else
    (void)lib_dir;
    goto out;
#endif
  }
  s->is_open = 1;
  memset(pin, 0, sizeof(*pin));
  pin->magic = FH_VLA_MAGIC;
  memset(pout_b, 0, sizeof(fh_vla_ping_out_t));
  mk_pra(pra, 0u, pin, (uint32_t)sizeof(*pin));
  mk_pra(pra, 1u, pout_b, (uint32_t)sizeof(fh_vla_ping_out_t));
  if (sess_invoke(s, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_PING, 1u, 1u), pra, 2u) != 0) goto out;
  memcpy(&s->pout, pout_b, sizeof(s->pout));
  memset(iin, 0, sizeof(*iin));
  iin->magic = FH_VLA_MAGIC;
  iin->flags = FH_VLA_F_TURBO;
  iin->vtcm_req_mb = 8u;
  iin->timeout_us = 2000000u;
  memset(iout_b, 0, sizeof(fh_vla_init_out_t));
  mk_pra(pra, 0u, iin, (uint32_t)sizeof(*iin));
  mk_pra(pra, 1u, iout_b, (uint32_t)sizeof(fh_vla_init_out_t));
  if (sess_invoke(s, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_INIT, 1u, 1u), pra, 2u) != 0) goto out;
  memcpy(&s->iout, iout_b, sizeof(s->iout));
  if (s->iout.status != FH_VLA_OK) {
    fprintf(stderr, "[vla] init(%s) failed status=%d ctx=%u\n", s->dom_tag,
            (int)s->iout.status, (unsigned)s->iout.ctx_id);
    goto out;
  }
  memcpy(w_b, data->wproj, FH_VLA_WPROJ_BYTES);
  memset(lin, 0, sizeof(*lin));
  lin->magic = FH_VLA_MAGIC;
  lin->n = FH_VLA_N;
  lin->k = FH_VLA_K;
  memset(lout_b, 0, sizeof(fh_vla_load_out_t));
  mk_pra(pra, 0u, lin, (uint32_t)sizeof(*lin));
  mk_pra(pra, 1u, w_b, FH_VLA_WPROJ_BYTES);
  mk_pra(pra, 2u, lout_b, (uint32_t)sizeof(fh_vla_load_out_t));
  if (sess_invoke(s, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_LOAD_WEIGHTS, 2u, 1u), pra, 3u) != 0)
    goto out;
  {
    fh_vla_load_out_t lo;
    memcpy(&lo, lout_b, sizeof(lo));
    if (lo.status != FH_VLA_OK) {
      fprintf(stderr, "[vla] load_weights(%s) failed status=%d\n", s->dom_tag, (int)lo.status);
      goto out;
    }
  }
  fprintf(stderr, "[vla] %s ready: eff_mhz=%.2f vtcm=%uB ctx=%u live_isa=%u sym=0x%x\n",
          s->dom_tag, (double)s->iout.eff_mhz_x1000 / 1000.0,
          (unsigned)s->iout.vtcm_bytes, (unsigned)s->iout.ctx_id,
          (unsigned)s->iout.live_isa_compiled, (unsigned)s->iout.sym_mask);
  rc = 0;
out:
  free(pin); free(iin); free(lin); free(pout_b); free(iout_b); free(lout_b); free(w_b);
  return rc;
}
static void sess_close(vla_sess_t *s) {
  if (!s->is_open) return;
  {
    fh_vla_shutdown_in_t *sin = (fh_vla_shutdown_in_t *)xalloc128(sizeof(*sin));
    void *sout = xalloc128(sizeof(fh_vla_shutdown_out_t));
    if (sin != NULL && sout != NULL) {
      fh_vla_remote_arg_t pra[2];
      memset(sin, 0, sizeof(*sin));
      sin->magic = FH_VLA_MAGIC;
      mk_pra(pra, 0u, sin, (uint32_t)sizeof(*sin));
      mk_pra(pra, 1u, sout, (uint32_t)sizeof(fh_vla_shutdown_out_t));
      (void)sess_invoke(s, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_SHUTDOWN, 1u, 1u), pra, 2u);
    }
    free(sin); free(sout);
  }
#if defined(__linux__)
  if (s->is_live && g_rpc.handle64_close != NULL) (void)g_rpc.handle64_close(s->handle);
#endif
  s->is_open = 0;
}
/* Persistent cdsp1 worker: created ONCE, zero pthread_create in timed loop. */
typedef struct {
  pthread_t th;
  pthread_mutex_t mu;
  pthread_cond_t cv_go, cv_done;
  int has_job, done, quit, started;
  vla_sess_t *sess;
  uint32_t method;
  fh_vla_run_in_t rin;
  fh_vla_run_out_t rout;
  int rc;
  void *rin_b, *rout_b; /* persistent 128B-aligned pra buffers */
} worker_t;
static void *worker_main(void *arg) {
  worker_t *w = (worker_t *)arg;
  for (;;) {
    uint32_t method;
    vla_sess_t *sess;
    (void)pthread_mutex_lock(&w->mu);
    while (!w->has_job && !w->quit) (void)pthread_cond_wait(&w->cv_go, &w->mu);
    if (w->quit && !w->has_job) { (void)pthread_mutex_unlock(&w->mu); break; }
    memcpy(w->rin_b, &w->rin, sizeof(w->rin));
    memset(w->rout_b, 0, sizeof(fh_vla_run_out_t));
    method = w->method;
    sess = w->sess;
    (void)pthread_mutex_unlock(&w->mu);
    {
      fh_vla_remote_arg_t pra[2];
      mk_pra(pra, 0u, w->rin_b, (uint32_t)sizeof(fh_vla_run_in_t));
      mk_pra(pra, 1u, w->rout_b, (uint32_t)sizeof(fh_vla_run_out_t));
      w->rc = sess_invoke(sess, FH_VLA_SCALARS_MAKE(method, 1u, 1u), pra, 2u);
      memcpy(&w->rout, w->rout_b, sizeof(w->rout));
    }
    (void)pthread_mutex_lock(&w->mu);
    w->has_job = 0;
    w->done = 1;
    (void)pthread_cond_signal(&w->cv_done);
    (void)pthread_mutex_unlock(&w->mu);
  }
  return NULL;
}
static int worker_start(worker_t *w) {
  memset(w, 0, sizeof(*w));
  w->rin_b = xalloc128(sizeof(fh_vla_run_in_t));
  w->rout_b = xalloc128(sizeof(fh_vla_run_out_t));
  if (w->rin_b == NULL || w->rout_b == NULL) return -1;
  (void)pthread_mutex_init(&w->mu, NULL);
  (void)pthread_cond_init(&w->cv_go, NULL);
  (void)pthread_cond_init(&w->cv_done, NULL);
  if (pthread_create(&w->th, NULL, worker_main, w) != 0) return -1;
  w->started = 1;
  return 0;
}
static void worker_dispatch(worker_t *w, vla_sess_t *sess, uint32_t method,
                            const fh_vla_run_in_t *rin) {
  (void)pthread_mutex_lock(&w->mu);
  w->sess = sess;
  w->method = method;
  w->rin = *rin;
  w->done = 0;
  w->has_job = 1;
  (void)pthread_cond_signal(&w->cv_go);
  (void)pthread_mutex_unlock(&w->mu);
}
static int worker_wait(worker_t *w, fh_vla_run_out_t *rout) {
  int rc;
  (void)pthread_mutex_lock(&w->mu);
  while (!w->done) (void)pthread_cond_wait(&w->cv_done, &w->mu);
  *rout = w->rout;
  rc = w->rc;
  (void)pthread_mutex_unlock(&w->mu);
  return rc;
}
static void worker_stop(worker_t *w) {
  if (!w->started) return;
  (void)pthread_mutex_lock(&w->mu);
  w->quit = 1;
  (void)pthread_cond_signal(&w->cv_go);
  (void)pthread_mutex_unlock(&w->mu);
  (void)pthread_join(w->th, NULL);
  (void)pthread_mutex_destroy(&w->mu);
  (void)pthread_cond_destroy(&w->cv_go);
  (void)pthread_cond_destroy(&w->cv_done);
  free(w->rin_b); free(w->rout_b);
  w->started = 0;
}
/* Dual-HTP invoke: main thread runs cdsp0, persistent worker runs cdsp1. */
static int dual_invoke(vla_sess_t sess[2], worker_t *w, uint32_t method, uint32_t m,
                       const uint64_t va_a[2], const uint64_t va_c[2],
                       const uint64_t va_frame[2], const uint64_t va_stem[2], int live,
                       void *main_rin_b, void *main_rout_b, int *out_hmx_used) {
  uint32_t m_tiles = m >> 5, half = m_tiles / 2u;
  fh_vla_run_in_t rin0, rin1;
  fh_vla_run_out_t rout0, rout1;
  fh_vla_remote_arg_t pra[2];
  int rc0, rc1;
  uint64_t half_a = (uint64_t)half * 32u * 2048u;
  uint64_t half_c = (uint64_t)half * 32u * 2048u;
  memset(&rin0, 0, sizeof(rin0));
  memset(&rin1, 0, sizeof(rin1));
  rin0.magic = rin1.magic = FH_VLA_MAGIC;
  rin0.m = rin1.m = m;
  rin0.n = rin1.n = FH_VLA_N;
  rin0.k = rin1.k = FH_VLA_K;
  rin0.flags = rin1.flags = live ? FH_VLA_F_USE_HW : 0u;
  rin0.mt_start = 0u; rin0.mt_count = half;
  rin1.mt_start = half; rin1.mt_count = m_tiles - half;
  rin0.dsp_va_a = va_a[0]; rin1.dsp_va_a = (va_a[1] != 0u) ? (va_a[1] + half_a) : 0u;
  rin0.dsp_va_c = va_c[0]; rin1.dsp_va_c = va_c[1] + half_c;
  rin0.dsp_va_frame = va_frame[0]; rin1.dsp_va_frame = va_frame[1];
  rin0.dsp_va_stem = va_stem[0]; rin1.dsp_va_stem = va_stem[1];
  worker_dispatch(w, &sess[1], method, &rin1);
  memcpy(main_rin_b, &rin0, sizeof(rin0));
  memset(main_rout_b, 0, sizeof(fh_vla_run_out_t));
  mk_pra(pra, 0u, main_rin_b, (uint32_t)sizeof(fh_vla_run_in_t));
  mk_pra(pra, 1u, main_rout_b, (uint32_t)sizeof(fh_vla_run_out_t));
  rc0 = sess_invoke(&sess[0], FH_VLA_SCALARS_MAKE(method, 1u, 1u), pra, 2u);
  memcpy(&rout0, main_rout_b, sizeof(rout0));
  rc1 = worker_wait(w, &rout1);
  if (rc0 != 0 || rc1 != 0 || rout0.status != FH_VLA_OK || rout1.status != FH_VLA_OK) {
    fprintf(stderr, "[vla] dual invoke failed rc=%d/%d status=%d/%d\n", rc0, rc1,
            (int)rout0.status, (int)rout1.status);
    return -1;
  }
  if (out_hmx_used != NULL && rout0.used_hmx != 0u && rout1.used_hmx != 0u) {
    *out_hmx_used = 1;
  }
  return 0;
}

/* ===================================================================== */
/* Live Adreno 663 Vulkan 1.2 (Linux only; fails closed elsewhere).      */
/* Self-contained dlopen loader, exact Khronos constants (Adreno bench). */
/* ===================================================================== */
#if defined(__linux__)
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;
typedef void *VkInstance, *VkPhysicalDevice, *VkDevice, *VkQueue, *VkBuffer;
typedef void *VkDeviceMemory, *VkShaderModule, *VkPipeline, *VkPipelineLayout;
typedef void *VkDescriptorSetLayout, *VkDescriptorPool, *VkDescriptorSet;
typedef void *VkCommandPool, *VkCommandBuffer, *VkFence, *VkSemaphore;
#define VK_SUCCESS 0
#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO 5
#define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO 8
#define VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO 9
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12
#define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO 16
#define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
#define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO 29
#define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO 30
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO 33
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO 34
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET 35
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO 39
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO 40
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO 42
#define VK_STRUCTURE_TYPE_MEMORY_BARRIER 46
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 1000059000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 1000059001
#define VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO 1000072000
#define VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR 1000074000
#define VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR 1000074001
#define VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO 1000077000
#define VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR 1000079001
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES 1000082000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES 1000083000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES 1000094000
#define VK_QUEUE_COMPUTE_BIT 0x2u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x20u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x2u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x4u
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x1u
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_SHADER_STAGE_COMPUTE_BIT 0x20u
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 0x800u
#define VK_PIPELINE_STAGE_HOST_BIT 0x4000u
#define VK_PIPELINE_STAGE_ALL_COMMANDS_BIT 0x10000u
#define VK_ACCESS_SHADER_WRITE_BIT 0x40u
#define VK_ACCESS_SHADER_READ_BIT 0x20u
#define VK_ACCESS_HOST_READ_BIT 0x2000u
#define VK_ACCESS_MEMORY_READ_BIT 0x8000u
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT 0x200u
#define VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT 0x10u
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x2u
typedef struct { int32_t sType; const void *pNext; const char *pApplicationName;
  uint32_t applicationVersion; const char *pEngineName; uint32_t engineVersion;
  uint32_t apiVersion; } VkApplicationInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags flags;
  const VkApplicationInfo *pApplicationInfo; uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames; uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames; } VkInstanceCreateInfo;
typedef struct { uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType;
  char deviceName[256]; uint8_t pipelineCacheUUID[16];
  uint32_t limits[59]; uint32_t sparseProperties[5]; } VkPhysicalDeviceLimitsHead;
typedef struct { int32_t sType; void *pNext; uint8_t properties[4096]; }
  VkPhysicalDeviceProperties2Head;
typedef struct { int32_t sType; void *pNext; uint32_t subgroupSize;
  VkFlags supportedStages, supportedOperations;
  VkBool32 subgroupQuadOperationsInAllStages; } VkPhysicalDeviceSubgroupProperties;
typedef struct { VkFlags queueFlags; uint32_t queueCount, timestampValidBits;
  struct { uint32_t width, height, depth; } minImageTransferGranularity; } VkQueueFamilyProperties;
typedef struct { VkFlags propertyFlags; uint32_t heapIndex; } VkMemoryType;
_Static_assert(sizeof(VkMemoryType) == 8u, "VkMemoryType must be 8B");
typedef struct { VkDeviceSize size; VkFlags flags; } VkMemoryHeap;
typedef struct { uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
  uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16]; } VkPhysicalDeviceMemoryProperties;
typedef struct { char extensionName[256]; uint32_t specVersion; } VkExtensionProperties;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; uint32_t queueFamilyIndex;
  uint32_t queueCount; const float *pQueuePriorities; } VkDeviceQueueCreateInfo;
typedef struct { int32_t sType; void *pNext; uint8_t features[512]; }
  VkPhysicalDeviceFeatures2Head;
typedef struct { int32_t sType; void *pNext; VkBool32 storageBuffer16BitAccess;
  VkBool32 uniformAndStorageBuffer16BitAccess, storagePushConstant16;
  VkBool32 storageInputOutput16; } VkPhysicalDevice16BitStorageFeatures;
typedef struct { int32_t sType; void *pNext; VkBool32 shaderFloat16, shaderInt8; }
  VkPhysicalDeviceShaderFloat16Int8Features;
typedef struct { int32_t sType; const void *pNext; VkFlags flags;
  uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo *pQueueCreateInfos;
  uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames;
  const void *pEnabledFeatures; } VkDeviceCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; VkDeviceSize size;
  VkFlags usage; uint32_t sharingMode, queueFamilyIndexCount;
  const uint32_t *pQueueFamilyIndices; } VkBufferCreateInfo;
typedef struct { VkDeviceSize size, alignment; uint32_t memoryTypeBits; } VkMemoryRequirements;
typedef struct { int32_t sType; const void *pNext; VkDeviceSize allocationSize;
  uint32_t memoryTypeIndex; } VkMemoryAllocateInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags handleTypes; }
  VkExternalMemoryBufferCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags handleType; int fd; }
  VkImportMemoryFdInfoKHR;
typedef struct { int32_t sType; void *pNext; uint32_t memoryTypeBits; }
  VkMemoryFdPropertiesKHR;
typedef struct { uint32_t binding, descriptorType, descriptorCount; VkFlags stageFlags;
  const void *pImmutableSamplers; } VkDescriptorSetLayoutBinding;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; uint32_t bindingCount;
  const VkDescriptorSetLayoutBinding *pBindings; } VkDescriptorSetLayoutCreateInfo;
typedef struct { VkFlags stageFlags; uint32_t offset, size; } VkPushConstantRange;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; uint32_t setLayoutCount;
  const VkDescriptorSetLayout *pSetLayouts; uint32_t pushConstantRangeCount;
  const VkPushConstantRange *pPushConstantRanges; } VkPipelineLayoutCreateInfo;
typedef struct { uint32_t type, descriptorCount; } VkDescriptorPoolSize;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; uint32_t maxSets;
  uint32_t poolSizeCount; const VkDescriptorPoolSize *pPoolSizes; } VkDescriptorPoolCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkDescriptorPool descriptorPool;
  uint32_t descriptorSetCount; const VkDescriptorSetLayout *pSetLayouts; }
  VkDescriptorSetAllocateInfo;
typedef struct { VkBuffer buffer; VkDeviceSize offset, range; } VkDescriptorBufferInfo;
typedef struct { int32_t sType; const void *pNext; VkDescriptorSet dstSet;
  uint32_t dstBinding, dstArrayElement, descriptorCount, descriptorType;
  const void *pImageInfo; const VkDescriptorBufferInfo *pBufferInfo;
  const void *pTexelBufferView; } VkWriteDescriptorSet;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; size_t codeSize;
  const uint32_t *pCode; } VkShaderModuleCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; VkFlags stage;
  VkShaderModule module; const char *pName; const void *pSpecializationInfo; }
  VkPipelineShaderStageCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags flags;
  VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout; VkPipeline basePipelineHandle;
  int32_t basePipelineIndex; } VkComputePipelineCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; uint32_t queueFamilyIndex; }
  VkCommandPoolCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkCommandPool commandPool; uint32_t level;
  uint32_t commandBufferCount; } VkCommandBufferAllocateInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; const void *pInheritanceInfo; }
  VkCommandBufferBeginInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags srcAccessMask, dstAccessMask; }
  VkMemoryBarrier;
typedef struct { int32_t sType; const void *pNext; uint32_t waitSemaphoreCount;
  const VkSemaphore *pWaitSemaphores; const VkFlags *pWaitDstStageMask;
  uint32_t commandBufferCount; const VkCommandBuffer *pCommandBuffers;
  uint32_t signalSemaphoreCount; const VkSemaphore *pSignalSemaphores; } VkSubmitInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; } VkFenceCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags flags; } VkSemaphoreCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkFlags handleTypes; }
  VkExportSemaphoreCreateInfo;
typedef struct { int32_t sType; const void *pNext; VkSemaphore semaphore; VkFlags handleType; }
  VkSemaphoreGetFdInfoKHR;
typedef void *(*PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef void *(*PFN_vkGetDeviceProcAddr)(VkDevice, const char *);
/* FH_VK_TYPES_END */
typedef struct {
  PFN_vkGetInstanceProcAddr gipa;
  PFN_vkGetDeviceProcAddr gdpa;
  VkResult (*create_instance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
  VkResult (*enum_phys)(VkInstance, uint32_t *, VkPhysicalDevice *);
  void (*get_phys_props2)(VkPhysicalDevice, VkPhysicalDeviceProperties2Head *);
  void (*get_phys_feats2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2Head *);
  void (*get_queue_fams)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
  void (*get_mem_props)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
  VkResult (*enum_exts)(VkPhysicalDevice, const char *, uint32_t *, VkExtensionProperties *);
  VkResult (*create_device)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
  void (*get_queue)(VkDevice, uint32_t, uint32_t, VkQueue *);
  VkResult (*create_buffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
  void (*get_buf_reqs)(VkDevice, VkBuffer, VkMemoryRequirements *);
  VkResult (*alloc_mem)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
  VkResult (*bind_mem)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
  VkResult (*map_mem)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
  void (*unmap_mem)(VkDevice, VkDeviceMemory);
  VkResult (*get_mem_fd_props)(VkDevice, VkFlags, int, VkMemoryFdPropertiesKHR *);
  VkResult (*create_dsl)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
  VkResult (*create_pl)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
  VkResult (*create_pool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
  VkResult (*alloc_sets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
  void (*update_sets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
  VkResult (*create_shader)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
  VkResult (*create_pipes)(VkDevice, void *, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
  VkResult (*create_cmdpool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
  VkResult (*alloc_cmds)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
  VkResult (*begin_cmd)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
  VkResult (*end_cmd)(VkCommandBuffer);
  VkResult (*reset_cmd)(VkCommandBuffer, VkFlags);
  void (*cmd_bind_pipe)(VkCommandBuffer, uint32_t, VkPipeline);
  void (*cmd_bind_sets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t,
                        const VkDescriptorSet *, uint32_t, const uint32_t *);
  void (*cmd_push)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
  void (*cmd_dispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
  void (*cmd_barrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t,
                      const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
  VkResult (*queue_submit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
  VkResult (*queue_wait_idle)(VkQueue);
  VkResult (*device_wait_idle)(VkDevice);
  VkResult (*create_fence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
  VkResult (*create_sem)(VkDevice, const VkSemaphoreCreateInfo *, const void *, VkSemaphore *);
  VkResult (*get_sem_fd)(VkDevice, const VkSemaphoreGetFdInfoKHR *, int *);
  void (*destroy_sem)(VkDevice, VkSemaphore, const void *);
  void (*destroy_fence)(VkDevice, VkFence, const void *);
  void (*destroy_buffer)(VkDevice, VkBuffer, const void *);
  void (*free_mem)(VkDevice, VkDeviceMemory, const void *);
  void (*destroy_shader)(VkDevice, VkShaderModule, const void *);
  void (*destroy_pipe)(VkDevice, VkPipeline, const void *);
  void (*destroy_pl)(VkDevice, VkPipelineLayout, const void *);
  void (*destroy_dsl)(VkDevice, VkDescriptorSetLayout, const void *);
  void (*destroy_pool)(VkDevice, VkDescriptorPool, const void *);
  void (*destroy_cmdpool)(VkDevice, VkCommandPool, const void *);
  void (*destroy_device)(VkDevice, const void *);
  void (*destroy_instance)(VkInstance, const void *);
} vk_fns_t;
typedef struct { VkBuffer buf; VkDeviceMemory mem; void *mapped; VkDeviceSize size; } vk_buf_t;
typedef struct { int fd; void *ptr; size_t size; uint64_t va[2]; } dmabuf_t;
typedef struct {
  void *dl;
  vk_fns_t vk;
  VkInstance inst;
  VkPhysicalDevice phys;
  VkDevice dev;
  VkQueue queue;
  uint32_t qfam, subgroup_size;
  char device_name[256];
  VkPhysicalDeviceMemoryProperties mem_props;
  int has_ext_mem, has_sync_fd;
  VkDescriptorSetLayout dsl;
  VkPipelineLayout pl;
  VkDescriptorPool pool;
  VkCommandPool cmdpool;
  VkShaderModule mod_stem_c, mod_stem_r, mod_proj;
  VkPipeline pipe_stem_c, pipe_stem_r, pipe_proj;
  VkDescriptorSet set_stem_c, set_stem_r, set_proj;
  VkCommandBuffer cb_stem_c, cb_stem_r, cb_c2;
  VkSemaphore sync_sem;
  int sync_fd_used, sync_fd_ok;
  vk_buf_t b_frame, b_stem, b_wproj, b_a_crouton, b_a_row, b_c_c2;
  dmabuf_t d_frame, d_stem, d_a_crouton, d_a_row, d_a_packed, d_c[4];
  char err[256];
} vk_ctx_t;
static void vk_err(vk_ctx_t *c, const char *msg) {
  (void)snprintf(c->err, sizeof(c->err), "%s", msg);
}
static int ext_supported(const VkExtensionProperties *e, uint32_t n, const char *name) {
  uint32_t i;
  for (i = 0u; i < n; i++) if (strcmp(e[i].extensionName, name) == 0) return 1;
  return 0;
}
static uint32_t find_mem_type(vk_ctx_t *c, uint32_t bits, VkFlags props) {
  uint32_t i;
  for (i = 0u; i < c->mem_props.memoryTypeCount; i++) {
    if ((bits & (1u << i)) != 0u &&
        (c->mem_props.memoryTypes[i].propertyFlags & props) == props) return i;
  }
  return UINT32_MAX;
}
/* DMA heap allocation (system heap) with page-aligned size. */
struct fh_dma_heap_allocation_data { uint64_t len; uint32_t fd; uint32_t fd_flags;
  uint64_t heap_flags; };
#define FH_DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, struct fh_dma_heap_allocation_data)
static int dmabuf_alloc(dmabuf_t *d, size_t size) {
  int heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
  struct fh_dma_heap_allocation_data data;
  size_t aligned = (size + 4095u) & ~(size_t)4095u;
  memset(d, 0, sizeof(*d));
  d->fd = -1;
  if (heap < 0) return -1;
  memset(&data, 0, sizeof(data));
  data.len = aligned;
  data.fd_flags = (uint32_t)(O_RDWR | O_CLOEXEC);
  if (ioctl(heap, FH_DMA_HEAP_IOCTL_ALLOC, &data) != 0) { (void)close(heap); return -1; }
  (void)close(heap);
  d->fd = (int)data.fd;
  d->size = aligned;
  d->ptr = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, d->fd, 0);
  if (d->ptr == MAP_FAILED) { d->ptr = NULL; (void)close(d->fd); d->fd = -1; return -1; }
  return 0;
}
static void dmabuf_free(dmabuf_t *d) {
  if (d->ptr != NULL) (void)munmap(d->ptr, d->size);
  if (d->fd >= 0) (void)close(d->fd);
  memset(d, 0, sizeof(*d));
  d->fd = -1;
}
static int dmabuf_map_dsp(dmabuf_t *d, vla_sess_t sess[2]) {
  int r;
  for (r = 0; r < 2; r++) {
    /* Exact proven form: remote_mem_map(domain, fd, 0, 0, size, &va). */
    int rc = g_rpc.mem_map(sess[r].domain_id, d->fd, 0, 0, d->size, &d->va[r]);
    if (rc != 0) {
      fprintf(stderr, "[vla] remote_mem_map(dom=%d fd=%d size=%zu) rc=%d\n",
              sess[r].domain_id, d->fd, d->size, rc);
      return -1;
    }
    sess[r].iova_bytes += (uint64_t)d->size;
  }
  return 0;
}
static int vk_host_buffer(vk_ctx_t *c, vk_buf_t *b, VkDeviceSize size, const void *src) {
  VkBufferCreateInfo bci;
  VkMemoryRequirements req;
  VkMemoryAllocateInfo mai;
  uint32_t mt;
  memset(&bci, 0, sizeof(bci));
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  if (c->vk.create_buffer(c->dev, &bci, NULL, &b->buf) != VK_SUCCESS) return -1;
  c->vk.get_buf_reqs(c->dev, b->buf, &req);
  mt = find_mem_type(c, req.memoryTypeBits,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  if (mt == UINT32_MAX) return -1;
  memset(&mai, 0, sizeof(mai));
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = mt;
  if (c->vk.alloc_mem(c->dev, &mai, NULL, &b->mem) != VK_SUCCESS) return -1;
  if (c->vk.bind_mem(c->dev, b->buf, b->mem, 0) != VK_SUCCESS) return -1;
  b->size = size;
  if (src != NULL) {
    if (c->vk.map_mem(c->dev, b->mem, 0, size, 0, &b->mapped) != VK_SUCCESS) return -1;
    memcpy(b->mapped, src, (size_t)size);
    c->vk.unmap_mem(c->dev, b->mem);
    b->mapped = NULL;
  }
  return 0;
}
static int vk_dmabuf_buffer(vk_ctx_t *c, vk_buf_t *b, dmabuf_t *d) {
  VkExternalMemoryBufferCreateInfo ext;
  VkBufferCreateInfo bci;
  VkMemoryRequirements req;
  VkMemoryFdPropertiesKHR fd_props;
  VkImportMemoryFdInfoKHR import_info;
  VkMemoryAllocateInfo mai;
  uint32_t mt, bits;
  int dup_fd;
  memset(&ext, 0, sizeof(ext));
  ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  memset(&bci, 0, sizeof(bci));
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.pNext = &ext;
  bci.size = (VkDeviceSize)d->size;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  if (c->vk.create_buffer(c->dev, &bci, NULL, &b->buf) != VK_SUCCESS) return -1;
  c->vk.get_buf_reqs(c->dev, b->buf, &req);
  bits = req.memoryTypeBits;
  if (c->vk.get_mem_fd_props != NULL) {
    memset(&fd_props, 0, sizeof(fd_props));
    fd_props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    if (c->vk.get_mem_fd_props(c->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                               d->fd, &fd_props) == VK_SUCCESS) {
      bits &= fd_props.memoryTypeBits;
    }
  }
  mt = find_mem_type(c, bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (mt == UINT32_MAX) mt = find_mem_type(c, bits, 0u);
  if (mt == UINT32_MAX) return -1;
  dup_fd = dup(d->fd); /* Vulkan import takes ownership of the fd. */
  if (dup_fd < 0) return -1;
  memset(&import_info, 0, sizeof(import_info));
  import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
  import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  import_info.fd = dup_fd;
  memset(&mai, 0, sizeof(mai));
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.pNext = &import_info;
  mai.allocationSize = (req.size > (VkDeviceSize)d->size) ? req.size : (VkDeviceSize)d->size;
  mai.memoryTypeIndex = mt;
  if (c->vk.alloc_mem(c->dev, &mai, NULL, &b->mem) != VK_SUCCESS) {
    (void)close(dup_fd);
    return -1;
  }
  if (c->vk.bind_mem(c->dev, b->buf, b->mem, 0) != VK_SUCCESS) return -1;
  b->size = (VkDeviceSize)d->size;
  return 0;
}
/* FH_VK_HELPERS_END */
#define FH_LOAD_I(field, name) *(void **)&c->vk.field = c->vk.gipa(c->inst, name)
#define FH_LOAD_D(field, name) *(void **)&c->vk.field = c->vk.gdpa(c->dev, name)
static VkPipeline vk_make_pipeline(vk_ctx_t *c, const uint32_t *spv, size_t words,
                                   VkShaderModule *mod_out) {
  VkShaderModuleCreateInfo smi;
  VkComputePipelineCreateInfo pci;
  VkPipeline pipe = NULL;
  memset(&smi, 0, sizeof(smi));
  smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smi.codeSize = words * 4u;
  smi.pCode = spv;
  if (c->vk.create_shader(c->dev, &smi, NULL, mod_out) != VK_SUCCESS) return NULL;
  memset(&pci, 0, sizeof(pci));
  pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pci.stage.module = *mod_out;
  pci.stage.pName = "main";
  pci.layout = c->pl;
  if (c->vk.create_pipes(c->dev, NULL, 1u, &pci, NULL, &pipe) != VK_SUCCESS) return NULL;
  return pipe;
}
static void vk_write_set(vk_ctx_t *c, VkDescriptorSet set, vk_buf_t *b0, vk_buf_t *b1,
                         vk_buf_t *b2) {
  VkDescriptorBufferInfo infos[3];
  VkWriteDescriptorSet writes[3];
  uint32_t i;
  vk_buf_t *bufs[3] = {b0, b1, b2};
  memset(infos, 0, sizeof(infos));
  memset(writes, 0, sizeof(writes));
  for (i = 0u; i < 3u; i++) {
    infos[i].buffer = bufs[i]->buf;
    infos[i].offset = 0;
    infos[i].range = bufs[i]->size;
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  c->vk.update_sets(c->dev, 3u, writes, 0u, NULL);
}
static int vk_init(vk_ctx_t *c, const vla_data_t *data, vla_sess_t sess[2]) {
  static const char *const vk_libs[] = {"libvulkan.so.1", "libvulkan.so"};
  VkApplicationInfo app;
  VkInstanceCreateInfo ici;
  uint32_t nphys = 0u, i;
  VkPhysicalDevice phys_list[4];
  memset(c, 0, sizeof(*c));
  for (i = 0u; i < 4u; i++) c->d_c[i].fd = -1;
  c->d_frame.fd = c->d_stem.fd = c->d_a_crouton.fd = c->d_a_row.fd = c->d_a_packed.fd = -1;
  for (i = 0u; i < 2u; i++) {
    c->dl = dlopen(vk_libs[i], RTLD_NOW);
    if (c->dl != NULL) break;
  }
  if (c->dl == NULL) { vk_err(c, "dlopen(libvulkan.so.1/libvulkan.so) failed"); return -1; }
  *(void **)&c->vk.gipa = dlsym(c->dl, "vkGetInstanceProcAddr");
  if (c->vk.gipa == NULL) { vk_err(c, "vkGetInstanceProcAddr missing"); return -1; }
  *(void **)&c->vk.create_instance = c->vk.gipa(NULL, "vkCreateInstance");
  memset(&app, 0, sizeof(app));
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "iq9075_vla_abc_killtest";
  app.apiVersion = (1u << 22) | (2u << 12); /* Vulkan 1.2 */
  memset(&ici, 0, sizeof(ici));
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  if (c->vk.create_instance == NULL ||
      c->vk.create_instance(&ici, NULL, &c->inst) != VK_SUCCESS) {
    vk_err(c, "vkCreateInstance failed");
    return -1;
  }
  FH_LOAD_I(enum_phys, "vkEnumeratePhysicalDevices");
  FH_LOAD_I(get_phys_props2, "vkGetPhysicalDeviceProperties2");
  FH_LOAD_I(get_phys_feats2, "vkGetPhysicalDeviceFeatures2");
  FH_LOAD_I(get_queue_fams, "vkGetPhysicalDeviceQueueFamilyProperties");
  FH_LOAD_I(get_mem_props, "vkGetPhysicalDeviceMemoryProperties");
  FH_LOAD_I(enum_exts, "vkEnumerateDeviceExtensionProperties");
  FH_LOAD_I(create_device, "vkCreateDevice");
  FH_LOAD_I(gdpa, "vkGetDeviceProcAddr");
  FH_LOAD_I(destroy_instance, "vkDestroyInstance");
  if (c->vk.enum_phys == NULL || c->vk.enum_phys(c->inst, &nphys, NULL) != VK_SUCCESS ||
      nphys == 0u) { vk_err(c, "no Vulkan physical device"); return -1; }
  if (nphys > 4u) nphys = 4u;
  memset(phys_list, 0, sizeof(phys_list));
  if (c->vk.enum_phys(c->inst, &nphys, phys_list) != VK_SUCCESS) {
    vk_err(c, "vkEnumeratePhysicalDevices failed");
    return -1;
  }
  c->phys = phys_list[0];
  {
    VkPhysicalDeviceSubgroupProperties subgroup;
    VkPhysicalDeviceProperties2Head props2;
    memset(&subgroup, 0, sizeof(subgroup));
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    memset(&props2, 0, sizeof(props2));
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup;
    c->vk.get_phys_props2(c->phys, &props2);
    memcpy(c->device_name, props2.properties + 20u, 255u);
    c->device_name[255] = '\0';
    c->subgroup_size = subgroup.subgroupSize;
  }
  c->vk.get_mem_props(c->phys, &c->mem_props);
  {
    uint32_t nfam = 0u, f;
    VkQueueFamilyProperties *fams;
    c->vk.get_queue_fams(c->phys, &nfam, NULL);
    if (nfam == 0u) { vk_err(c, "bad queue family count"); return -1; }
    fams = (VkQueueFamilyProperties *)calloc(nfam, sizeof(*fams));
    if (fams == NULL) { vk_err(c, "oom queue fams"); return -1; }
    c->vk.get_queue_fams(c->phys, &nfam, fams);
    c->qfam = UINT32_MAX;
    for (f = 0u; f < nfam; f++) {
      if ((fams[f].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) { c->qfam = f; break; }
    }
    free(fams);
    if (c->qfam == UINT32_MAX) { vk_err(c, "no compute queue family"); return -1; }
  }
  {
    VkPhysicalDevice16BitStorageFeatures q16;
    VkPhysicalDeviceShaderFloat16Int8Features qf16;
    VkPhysicalDeviceFeatures2Head qfeats;
    uint32_t next = 0u;
    VkExtensionProperties *exts;
    static const char *const want_exts[] = {
        "VK_KHR_external_memory", "VK_KHR_external_memory_fd",
        "VK_EXT_external_memory_dma_buf", "VK_KHR_external_semaphore",
        "VK_KHR_external_semaphore_fd"};
    memset(&q16, 0, sizeof(q16));
    q16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    memset(&qf16, 0, sizeof(qf16));
    qf16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    q16.pNext = &qf16;
    memset(&qfeats, 0, sizeof(qfeats));
    qfeats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qfeats.pNext = &q16;
    if (c->vk.get_phys_feats2 != NULL) {
      c->vk.get_phys_feats2(c->phys, &qfeats);
    }
    if (!q16.storageBuffer16BitAccess || !qf16.shaderFloat16) {
      vk_err(c, "16-bit storage or shaderFloat16 unsupported by device");
      return -1;
    }
    c->vk.enum_exts(c->phys, NULL, &next, NULL);
    exts = (VkExtensionProperties *)calloc(next ? next : 1u, sizeof(*exts));
    if (exts == NULL) { vk_err(c, "oom exts"); return -1; }
    if (next > 0u) c->vk.enum_exts(c->phys, NULL, &next, exts);
    c->has_ext_mem = ext_supported(exts, next, "VK_KHR_external_memory_fd") &&
                     ext_supported(exts, next, "VK_EXT_external_memory_dma_buf");
    c->has_sync_fd = ext_supported(exts, next, "VK_KHR_external_semaphore_fd");
    if (!c->has_ext_mem) {
      free(exts);
      vk_err(c, "VK_KHR_external_memory_fd/VK_EXT_external_memory_dma_buf unsupported");
      return -1;
    }
    if (!c->has_sync_fd) {
      free(exts);
      /* Fail closed on Arm A per spec: never fake SYNC_FD. */
      vk_err(c, "VK_KHR_external_semaphore_fd unsupported (Arm A SYNC_FD fails closed)");
      return -1;
    }
    {
      float prio = 1.0f;
      VkDeviceQueueCreateInfo qci;
      VkPhysicalDevice16BitStorageFeatures en16;
      VkPhysicalDeviceShaderFloat16Int8Features en_f16;
      VkPhysicalDeviceFeatures2Head en_feats;
      VkDeviceCreateInfo dci;
      const char *enabled[8];
      uint32_t n_en = 0u, e;
      VkResult vrc;
      for (e = 0u; e < (uint32_t)(sizeof(want_exts) / sizeof(want_exts[0])); e++) {
        if (ext_supported(exts, next, want_exts[e])) enabled[n_en++] = want_exts[e];
      }
      free(exts);
      memset(&qci, 0, sizeof(qci));
      qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
      qci.queueFamilyIndex = c->qfam;
      qci.queueCount = 1u;
      qci.pQueuePriorities = &prio;
      memset(&en_f16, 0, sizeof(en_f16));
      en_f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
      en_f16.shaderFloat16 = 1u;
      en_f16.shaderInt8 = qf16.shaderInt8;
      memset(&en16, 0, sizeof(en16));
      en16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
      en16.pNext = &en_f16;
      en16.storageBuffer16BitAccess = 1u;
      en16.uniformAndStorageBuffer16BitAccess = q16.uniformAndStorageBuffer16BitAccess;
      en16.storagePushConstant16 = q16.storagePushConstant16;
      en16.storageInputOutput16 = q16.storageInputOutput16;
      memset(&en_feats, 0, sizeof(en_feats));
      en_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      en_feats.pNext = &en16;
      memset(&dci, 0, sizeof(dci));
      dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
      dci.pNext = &en_feats;
      dci.queueCreateInfoCount = 1u;
      dci.pQueueCreateInfos = &qci;
      dci.enabledExtensionCount = n_en;
      dci.ppEnabledExtensionNames = enabled;
      vrc = c->vk.create_device(c->phys, &dci, NULL, &c->dev);
      if (vrc != VK_SUCCESS) {
        (void)snprintf(c->err, sizeof(c->err),
                       "vkCreateDevice failed (rc=%d, u16=%u, f16=%u, exts=%u)",
                       (int)vrc, (unsigned)q16.uniformAndStorageBuffer16BitAccess,
                       (unsigned)qf16.shaderFloat16, (unsigned)n_en);
        return -1;
      }
    }
  }
  FH_LOAD_D(get_queue, "vkGetDeviceQueue");
  FH_LOAD_D(create_buffer, "vkCreateBuffer");
  FH_LOAD_D(get_buf_reqs, "vkGetBufferMemoryRequirements");
  FH_LOAD_D(alloc_mem, "vkAllocateMemory");
  FH_LOAD_D(bind_mem, "vkBindBufferMemory");
  FH_LOAD_D(map_mem, "vkMapMemory");
  FH_LOAD_D(unmap_mem, "vkUnmapMemory");
  FH_LOAD_D(get_mem_fd_props, "vkGetMemoryFdPropertiesKHR");
  FH_LOAD_D(create_dsl, "vkCreateDescriptorSetLayout");
  FH_LOAD_D(create_pl, "vkCreatePipelineLayout");
  FH_LOAD_D(create_pool, "vkCreateDescriptorPool");
  FH_LOAD_D(alloc_sets, "vkAllocateDescriptorSets");
  FH_LOAD_D(update_sets, "vkUpdateDescriptorSets");
  FH_LOAD_D(create_shader, "vkCreateShaderModule");
  FH_LOAD_D(create_pipes, "vkCreateComputePipelines");
  FH_LOAD_D(create_cmdpool, "vkCreateCommandPool");
  FH_LOAD_D(alloc_cmds, "vkAllocateCommandBuffers");
  FH_LOAD_D(begin_cmd, "vkBeginCommandBuffer");
  FH_LOAD_D(end_cmd, "vkEndCommandBuffer");
  FH_LOAD_D(reset_cmd, "vkResetCommandBuffer");
  FH_LOAD_D(cmd_bind_pipe, "vkCmdBindPipeline");
  FH_LOAD_D(cmd_bind_sets, "vkCmdBindDescriptorSets");
  FH_LOAD_D(cmd_push, "vkCmdPushConstants");
  FH_LOAD_D(cmd_dispatch, "vkCmdDispatch");
  FH_LOAD_D(cmd_barrier, "vkCmdPipelineBarrier");
  FH_LOAD_D(queue_submit, "vkQueueSubmit");
  FH_LOAD_D(queue_wait_idle, "vkQueueWaitIdle");
  FH_LOAD_D(device_wait_idle, "vkDeviceWaitIdle");
  FH_LOAD_D(create_fence, "vkCreateFence");
  FH_LOAD_D(create_sem, "vkCreateSemaphore");
  FH_LOAD_D(get_sem_fd, "vkGetSemaphoreFdKHR");
  FH_LOAD_D(destroy_sem, "vkDestroySemaphore");
  FH_LOAD_D(destroy_fence, "vkDestroyFence");
  FH_LOAD_D(destroy_buffer, "vkDestroyBuffer");
  FH_LOAD_D(free_mem, "vkFreeMemory");
  FH_LOAD_D(destroy_shader, "vkDestroyShaderModule");
  FH_LOAD_D(destroy_pipe, "vkDestroyPipeline");
  FH_LOAD_D(destroy_pl, "vkDestroyPipelineLayout");
  FH_LOAD_D(destroy_dsl, "vkDestroyDescriptorSetLayout");
  FH_LOAD_D(destroy_pool, "vkDestroyDescriptorPool");
  FH_LOAD_D(destroy_cmdpool, "vkDestroyCommandPool");
  FH_LOAD_D(destroy_device, "vkDestroyDevice");
  c->vk.get_queue(c->dev, c->qfam, 0u, &c->queue);
  /* DMA-BUFs (persistent, pre-mapped into both PDs where HTP reads them). */
  if (dmabuf_alloc(&c->d_frame, FH_VLA_FRAME_BYTES) != 0 ||
      dmabuf_alloc(&c->d_stem, FH_VLA_STEM_BYTES) != 0 ||
      dmabuf_alloc(&c->d_a_crouton, FH_VLA_WPROJ_BYTES) != 0 ||
      dmabuf_alloc(&c->d_a_row, FH_VLA_WPROJ_BYTES) != 0 ||
      dmabuf_alloc(&c->d_a_packed, FH_VLA_WPROJ_BYTES) != 0) {
    vk_err(c, "/dev/dma_heap/system allocation failed");
    return -1;
  }
  for (i = 0u; i < 4u; i++) {
    if (dmabuf_alloc(&c->d_c[i], FH_VLA_WPROJ_BYTES) != 0) {
      vk_err(c, "/dev/dma_heap/system C allocation failed");
      return -1;
    }
  }
  dma_sync_fd(c->d_frame.fd, FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_WRITE);
  memcpy(c->d_frame.ptr, data->frame, FH_VLA_FRAME_BYTES);
  dma_sync_fd(c->d_frame.fd, FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_WRITE);
  dma_sync_fd(c->d_stem.fd, FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_WRITE);
  memcpy(c->d_stem.ptr, data->stem, FH_VLA_STEM_BYTES);
  dma_sync_fd(c->d_stem.fd, FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_WRITE);
  if (dmabuf_map_dsp(&c->d_frame, sess) != 0 || dmabuf_map_dsp(&c->d_stem, sess) != 0 ||
      dmabuf_map_dsp(&c->d_a_crouton, sess) != 0 ||
      dmabuf_map_dsp(&c->d_a_packed, sess) != 0 ||
      dmabuf_map_dsp(&c->d_c[0], sess) != 0 || dmabuf_map_dsp(&c->d_c[1], sess) != 0 ||
      dmabuf_map_dsp(&c->d_c[2], sess) != 0) {
    vk_err(c, "remote_mem_map of DMA-BUF failed");
    return -1;
  }
  if (vk_host_buffer(c, &c->b_frame, FH_VLA_FRAME_BYTES, data->frame) != 0 ||
      vk_host_buffer(c, &c->b_stem, FH_VLA_STEM_BYTES, data->stem) != 0 ||
      vk_host_buffer(c, &c->b_wproj, FH_VLA_WPROJ_BYTES, data->wproj) != 0 ||
      vk_dmabuf_buffer(c, &c->b_a_crouton, &c->d_a_crouton) != 0 ||
      vk_dmabuf_buffer(c, &c->b_a_row, &c->d_a_row) != 0 ||
      vk_dmabuf_buffer(c, &c->b_c_c2, &c->d_c[3]) != 0) {
    vk_err(c, "Vulkan buffer creation/import failed");
    return -1;
  }
  {
    VkDescriptorSetLayoutBinding bindings[3];
    VkDescriptorSetLayoutCreateInfo lci;
    VkPushConstantRange pcr;
    VkPipelineLayoutCreateInfo plci;
    VkDescriptorPoolSize psz;
    VkDescriptorPoolCreateInfo dpci;
    VkCommandPoolCreateInfo cpci;
    VkDescriptorSetAllocateInfo ai;
    VkDescriptorSetLayout layouts[3];
    VkCommandBufferAllocateInfo cai;
    VkCommandBuffer cbs[3];
    VkExportSemaphoreCreateInfo export_info;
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
    if (c->vk.create_dsl(c->dev, &lci, NULL, &c->dsl) != VK_SUCCESS) {
      vk_err(c, "vkCreateDescriptorSetLayout failed");
      return -1;
    }
    memset(&pcr, 0, sizeof(pcr));
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0u;
    pcr.size = 16u;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &c->dsl;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (c->vk.create_pl(c->dev, &plci, NULL, &c->pl) != VK_SUCCESS) {
      vk_err(c, "vkCreatePipelineLayout failed");
      return -1;
    }
    memset(&psz, 0, sizeof(psz));
    psz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    psz.descriptorCount = 9u;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 3u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &psz;
    if (c->vk.create_pool(c->dev, &dpci, NULL, &c->pool) != VK_SUCCESS) {
      vk_err(c, "vkCreateDescriptorPool failed");
      return -1;
    }
    layouts[0] = layouts[1] = layouts[2] = c->dsl;
    memset(&ai, 0, sizeof(ai));
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = c->pool;
    ai.descriptorSetCount = 3u;
    ai.pSetLayouts = layouts;
    {
      VkDescriptorSet sets[3];
      if (c->vk.alloc_sets(c->dev, &ai, sets) != VK_SUCCESS) {
        vk_err(c, "vkAllocateDescriptorSets failed");
        return -1;
      }
      c->set_stem_c = sets[0];
      c->set_stem_r = sets[1];
      c->set_proj = sets[2];
    }
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c->qfam;
    if (c->vk.create_cmdpool(c->dev, &cpci, NULL, &c->cmdpool) != VK_SUCCESS) {
      vk_err(c, "vkCreateCommandPool failed");
      return -1;
    }
    memset(&cai, 0, sizeof(cai));
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = c->cmdpool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 3u;
    memset(cbs, 0, sizeof(cbs));
    if (c->vk.alloc_cmds(c->dev, &cai, cbs) != VK_SUCCESS) {
      vk_err(c, "vkAllocateCommandBuffers failed");
      return -1;
    }
    c->cb_stem_c = cbs[0];
    c->cb_stem_r = cbs[1];
    c->cb_c2 = cbs[2];
    memset(&export_info, 0, sizeof(export_info));
    export_info.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    export_info.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &export_info;
    if (c->vk.create_sem == NULL ||
        c->vk.create_sem(c->dev, &sci, NULL, &c->sync_sem) != VK_SUCCESS) {
      vk_err(c, "SYNC_FD export semaphore creation failed (Arm A fails closed)");
      return -1;
    }
  }
  c->pipe_stem_c = vk_make_pipeline(c, g_vla_stem_crouton_spv, g_vla_stem_crouton_spv_words,
                                    &c->mod_stem_c);
  c->pipe_stem_r = vk_make_pipeline(c, g_vla_stem_rowmajor_spv, g_vla_stem_rowmajor_spv_words,
                                    &c->mod_stem_r);
  c->pipe_proj = vk_make_pipeline(c, g_vla_proj_crouton_spv, g_vla_proj_crouton_spv_words,
                                  &c->mod_proj);
  if (c->pipe_stem_c == NULL || c->pipe_stem_r == NULL || c->pipe_proj == NULL) {
    vk_err(c, "compute pipeline creation failed");
    return -1;
  }
  vk_write_set(c, c->set_stem_c, &c->b_frame, &c->b_stem, &c->b_a_crouton);
  vk_write_set(c, c->set_stem_r, &c->b_frame, &c->b_stem, &c->b_a_row);
  vk_write_set(c, c->set_proj, &c->b_a_row, &c->b_wproj, &c->b_c_c2);
  fprintf(stderr, "[vla] Vulkan ready: %s subgroup=%u qfam=%u\n", c->device_name,
          (unsigned)c->subgroup_size, (unsigned)c->qfam);
  return 0;
}
#undef FH_LOAD_I
#undef FH_LOAD_D
/* FH_VK_INIT_END */
static int vk_record(vk_ctx_t *c, uint32_t m) {
  uint32_t grid_w, patch, block;
  uint32_t stem_pc[4], proj_pc[4];
  VkCommandBufferBeginInfo bi;
  VkMemoryBarrier bar, flush_bar;
  shape_geom(m, &grid_w, &patch, &block);
  stem_pc[0] = m; stem_pc[1] = grid_w; stem_pc[2] = patch; stem_pc[3] = block;
  proj_pc[0] = m; proj_pc[1] = 1024u; proj_pc[2] = 256u; proj_pc[3] = 0u;
  memset(&bi, 0, sizeof(bi));
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  memset(&flush_bar, 0, sizeof(flush_bar));
  flush_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  flush_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  flush_bar.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT;
  /* Arm A stem (crouton) + GPU L2 flush barrier before SYNC_FD signal. */
  if (c->vk.reset_cmd(c->cb_stem_c, 0u) != VK_SUCCESS ||
      c->vk.begin_cmd(c->cb_stem_c, &bi) != VK_SUCCESS) return -1;
  c->vk.cmd_bind_pipe(c->cb_stem_c, 1u /* VK_PIPELINE_BIND_POINT_COMPUTE */, c->pipe_stem_c);
  c->vk.cmd_bind_sets(c->cb_stem_c, 1u, c->pl, 0u, 1u, &c->set_stem_c, 0u, NULL);
  c->vk.cmd_push(c->cb_stem_c, c->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, stem_pc);
  c->vk.cmd_dispatch(c->cb_stem_c, m, 1u, 1u);
  c->vk.cmd_barrier(c->cb_stem_c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    0u, 1u, &flush_bar, 0u, NULL, 0u, NULL);
  if (c->vk.end_cmd(c->cb_stem_c) != VK_SUCCESS) return -1;
  /* Arm B stem (row-major) + GPU L2 flush barrier before host read. */
  if (c->vk.reset_cmd(c->cb_stem_r, 0u) != VK_SUCCESS ||
      c->vk.begin_cmd(c->cb_stem_r, &bi) != VK_SUCCESS) return -1;
  c->vk.cmd_bind_pipe(c->cb_stem_r, 1u, c->pipe_stem_r);
  c->vk.cmd_bind_sets(c->cb_stem_r, 1u, c->pl, 0u, 1u, &c->set_stem_r, 0u, NULL);
  c->vk.cmd_push(c->cb_stem_r, c->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, stem_pc);
  c->vk.cmd_dispatch(c->cb_stem_r, m, 1u, 1u);
  c->vk.cmd_barrier(c->cb_stem_r, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    0u, 1u, &flush_bar, 0u, NULL, 0u, NULL);
  if (c->vk.end_cmd(c->cb_stem_r) != VK_SUCCESS) return -1;
  /* Arm C2: single command buffer stem -> barrier -> proj -> flush barrier. */
  if (c->vk.reset_cmd(c->cb_c2, 0u) != VK_SUCCESS ||
      c->vk.begin_cmd(c->cb_c2, &bi) != VK_SUCCESS) return -1;
  c->vk.cmd_bind_pipe(c->cb_c2, 1u, c->pipe_stem_r);
  c->vk.cmd_bind_sets(c->cb_c2, 1u, c->pl, 0u, 1u, &c->set_stem_r, 0u, NULL);
  c->vk.cmd_push(c->cb_c2, c->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, stem_pc);
  c->vk.cmd_dispatch(c->cb_c2, m, 1u, 1u);
  memset(&bar, 0, sizeof(bar));
  bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  c->vk.cmd_barrier(c->cb_c2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &bar, 0u, NULL, 0u, NULL);
  c->vk.cmd_bind_pipe(c->cb_c2, 1u, c->pipe_proj);
  c->vk.cmd_bind_sets(c->cb_c2, 1u, c->pl, 0u, 1u, &c->set_proj, 0u, NULL);
  c->vk.cmd_push(c->cb_c2, c->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, proj_pc);
  c->vk.cmd_dispatch(c->cb_c2, 1024u, (m + 15u) / 16u, 1u);
  c->vk.cmd_barrier(c->cb_c2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    0u, 1u, &flush_bar, 0u, NULL, 0u, NULL);
  if (c->vk.end_cmd(c->cb_c2) != VK_SUCCESS) return -1;
  return 0;
}
static int vk_submit_wait_idle(vk_ctx_t *c, VkCommandBuffer cb) {
  VkSubmitInfo si;
  memset(&si, 0, sizeof(si));
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &cb;
  if (c->vk.queue_submit(c->queue, 1u, &si, NULL) != VK_SUCCESS) return -1;
  if (c->vk.queue_wait_idle(c->queue) != VK_SUCCESS) return -1;
  return 0;
}
/* Arm A: submit signalling SYNC_FD semaphore, poll() it (no vkQueueWaitIdle).
 * Any export failure fails closed: sync_fd_used stays false. */
static int vk_submit_sync_fd(vk_ctx_t *c, VkCommandBuffer cb) {
  VkSubmitInfo si;
  VkSemaphoreGetFdInfoKHR get_fd;
  int sync_fd = -1, pr;
  struct pollfd pfd;
  memset(&si, 0, sizeof(si));
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &cb;
  si.signalSemaphoreCount = 1u;
  si.pSignalSemaphores = &c->sync_sem;
  if (c->vk.queue_submit(c->queue, 1u, &si, NULL) != VK_SUCCESS) {
    vk_err(c, "Arm A vkQueueSubmit (SYNC_FD signal) failed");
    return -1;
  }
  memset(&get_fd, 0, sizeof(get_fd));
  get_fd.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
  get_fd.semaphore = c->sync_sem;
  get_fd.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
  if (c->vk.get_sem_fd == NULL ||
      c->vk.get_sem_fd(c->dev, &get_fd, &sync_fd) != VK_SUCCESS || sync_fd < 0) {
    vk_err(c, "VK_KHR_external_semaphore_fd SYNC_FD export failed (fails closed)");
    (void)c->vk.queue_wait_idle(c->queue);
    return -1;
  }
  c->sync_fd_used = 1;
  c->sync_fd_ok = 1;
  memset(&pfd, 0, sizeof(pfd));
  pfd.fd = sync_fd;
  pfd.events = POLLIN;
  do { pr = poll(&pfd, 1, 5000); } while (pr < 0 && errno == EINTR);
  (void)close(sync_fd);
  if (pr <= 0) {
    vk_err(c, "poll on Vulkan SYNC_FD semaphore failed or timed out");
    return -1;
  }
  return 0;
}
static void vk_destroy_buf(vk_ctx_t *c, vk_buf_t *b) {
  if (b->buf != NULL && c->vk.destroy_buffer != NULL) c->vk.destroy_buffer(c->dev, b->buf, NULL);
  if (b->mem != NULL && c->vk.free_mem != NULL) c->vk.free_mem(c->dev, b->mem, NULL);
  b->buf = NULL;
  b->mem = NULL;
}
static void vk_shutdown(vk_ctx_t *c) {
  uint32_t i;
  if (c->dev != NULL && c->vk.device_wait_idle != NULL) (void)c->vk.device_wait_idle(c->dev);
  if (c->sync_sem != NULL) c->vk.destroy_sem(c->dev, c->sync_sem, NULL);
  if (c->pipe_stem_c != NULL) c->vk.destroy_pipe(c->dev, c->pipe_stem_c, NULL);
  if (c->pipe_stem_r != NULL) c->vk.destroy_pipe(c->dev, c->pipe_stem_r, NULL);
  if (c->pipe_proj != NULL) c->vk.destroy_pipe(c->dev, c->pipe_proj, NULL);
  if (c->mod_stem_c != NULL) c->vk.destroy_shader(c->dev, c->mod_stem_c, NULL);
  if (c->mod_stem_r != NULL) c->vk.destroy_shader(c->dev, c->mod_stem_r, NULL);
  if (c->mod_proj != NULL) c->vk.destroy_shader(c->dev, c->mod_proj, NULL);
  vk_destroy_buf(c, &c->b_frame);
  vk_destroy_buf(c, &c->b_stem);
  vk_destroy_buf(c, &c->b_wproj);
  vk_destroy_buf(c, &c->b_a_crouton);
  vk_destroy_buf(c, &c->b_a_row);
  vk_destroy_buf(c, &c->b_c_c2);
  if (c->cmdpool != NULL) c->vk.destroy_cmdpool(c->dev, c->cmdpool, NULL);
  if (c->pool != NULL) c->vk.destroy_pool(c->dev, c->pool, NULL);
  if (c->pl != NULL) c->vk.destroy_pl(c->dev, c->pl, NULL);
  if (c->dsl != NULL) c->vk.destroy_dsl(c->dev, c->dsl, NULL);
  if (c->dev != NULL) c->vk.destroy_device(c->dev, NULL);
  if (c->inst != NULL && c->vk.destroy_instance != NULL) c->vk.destroy_instance(c->inst, NULL);
  dmabuf_free(&c->d_frame);
  dmabuf_free(&c->d_stem);
  dmabuf_free(&c->d_a_crouton);
  dmabuf_free(&c->d_a_row);
  dmabuf_free(&c->d_a_packed);
  for (i = 0u; i < 4u; i++) dmabuf_free(&c->d_c[i]);
}
#endif /* __linux__ */

/* ---------------- arm execution contexts ---------------- */
enum { ARM_A = 0, ARM_B = 1, ARM_C1 = 2, ARM_C2 = 3 };
static const char *const k_arm_names[4] = {"zero_copy", "cpu_staged", "htp_only", "gpu_only"};
typedef struct {
  const vla_data_t *data;
  vla_sess_t sess[2];
  worker_t worker;
  void *main_rin_b, *main_rout_b;
  int is_live;
  int observed_hmx_used;
  /* mock buffers */
  uint16_t *a_crouton, *a_row, *a_packed, *c_mock[4];
#if defined(__linux__)
  vk_ctx_t vk;
#endif
  int vk_ready;
  char err[256];
} exec_ctx_t;
static uint64_t host_va(const void *p) { return (uint64_t)(uintptr_t)p; }
static int run_arm_mock(exec_ctx_t *x, int arm, uint32_t m) {
  size_t a_bytes = (size_t)m * 1024u * 2u;
  if (arm == ARM_A) {
    uint64_t va_a[2] = {host_va(x->a_crouton), host_va(x->a_crouton)};
    uint64_t va_c[2] = {host_va(x->c_mock[0]), host_va(x->c_mock[0])};
    uint64_t zero[2] = {0u, 0u};
    host_stem(x->data, m, x->a_crouton, 1);
    if (dual_invoke(x->sess, &x->worker, FH_VLA_METHOD_RUN_PROJ, m, va_a, va_c, zero,
                    zero, 0, x->main_rin_b, x->main_rout_b, &x->observed_hmx_used) != 0)
      return -1;
    frame_sync_touch(-1, x->c_mock[0], a_bytes / 2u);
    return 0;
  }
  if (arm == ARM_B) {
    uint64_t va_a[2] = {host_va(x->a_packed), host_va(x->a_packed)};
    uint64_t va_c[2] = {host_va(x->c_mock[1]), host_va(x->c_mock[1])};
    uint64_t zero[2] = {0u, 0u};
    host_stem(x->data, m, x->a_row, 0);
    fh_pack_f16_a(x->a_row, m, 1024u, x->a_packed); /* CPU copy + swizzle */
    if (dual_invoke(x->sess, &x->worker, FH_VLA_METHOD_RUN_PROJ, m, va_a, va_c, zero,
                    zero, 0, x->main_rin_b, x->main_rout_b, &x->observed_hmx_used) != 0)
      return -1;
    frame_sync_touch(-1, x->c_mock[1], a_bytes / 2u);
    return 0;
  }
  if (arm == ARM_C1) {
    uint64_t va_a[2] = {0u, 0u};
    uint64_t va_c[2] = {host_va(x->c_mock[2]), host_va(x->c_mock[2])};
    uint64_t va_f[2] = {host_va(x->data->frame), host_va(x->data->frame)};
    uint64_t va_s[2] = {host_va(x->data->stem), host_va(x->data->stem)};
    if (dual_invoke(x->sess, &x->worker, FH_VLA_METHOD_RUN_FULL, m, va_a, va_c, va_f,
                    va_s, 0, x->main_rin_b, x->main_rout_b, &x->observed_hmx_used) != 0)
      return -1;
    frame_sync_touch(-1, x->c_mock[2], a_bytes / 2u);
    return 0;
  }
  host_stem(x->data, m, x->a_row, 0);
  mock_proj_crouton(x->data, x->a_row, m, x->c_mock[3]);
  frame_sync_touch(-1, x->c_mock[3], a_bytes / 2u);
  return 0;
}
static int run_arm_live(exec_ctx_t *x, int arm, uint32_t m) {
#if defined(__linux__)
  vk_ctx_t *c = &x->vk;
  size_t c_elems = (size_t)m * 1024u;
  if (arm == ARM_A) {
    uint64_t va_a[2] = {c->d_a_crouton.va[0], c->d_a_crouton.va[1]};
    uint64_t va_c[2] = {c->d_c[0].va[0], c->d_c[0].va[1]};
    uint64_t zero[2] = {0u, 0u};
    if (vk_submit_sync_fd(c, c->cb_stem_c) != 0) return -1;
    if (dual_invoke(x->sess, &x->worker, FH_VLA_METHOD_RUN_PROJ, m, va_a, va_c, zero,
                    zero, 1, x->main_rin_b, x->main_rout_b, &x->observed_hmx_used) != 0)
      return -1;
    dmabuf_t *out = &c->d_c[0];
    frame_sync_touch(out->fd, (const uint16_t *)out->ptr, c_elems);
    return 0;
  }
  if (arm == ARM_B) {
    uint64_t va_a[2] = {c->d_a_packed.va[0], c->d_a_packed.va[1]};
    uint64_t va_c[2] = {c->d_c[1].va[0], c->d_c[1].va[1]};
    uint64_t zero[2] = {0u, 0u};
    if (vk_submit_wait_idle(c, c->cb_stem_r) != 0) return -1;
    dma_sync_fd(c->d_a_row.fd, FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_READ);
    dma_sync_fd(c->d_a_packed.fd, FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_WRITE);
    fh_pack_f16_a((const uint16_t *)c->d_a_row.ptr, m, 1024u,
                  (uint16_t *)c->d_a_packed.ptr);
    dma_sync_fd(c->d_a_packed.fd, FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_WRITE);
    dma_sync_fd(c->d_a_row.fd, FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_READ);
    if (dual_invoke(x->sess, &x->worker, FH_VLA_METHOD_RUN_PROJ, m, va_a, va_c, zero,
                    zero, 1, x->main_rin_b, x->main_rout_b, &x->observed_hmx_used) != 0)
      return -1;
    dmabuf_t *out = &c->d_c[1];
    frame_sync_touch(out->fd, (const uint16_t *)out->ptr, c_elems);
    return 0;
  }
  if (arm == ARM_C1) {
    uint64_t va_a[2] = {0u, 0u};
    uint64_t va_c[2] = {c->d_c[2].va[0], c->d_c[2].va[1]};
    uint64_t va_f[2] = {c->d_frame.va[0], c->d_frame.va[1]};
    uint64_t va_s[2] = {c->d_stem.va[0], c->d_stem.va[1]};
    if (dual_invoke(x->sess, &x->worker, FH_VLA_METHOD_RUN_FULL, m, va_a, va_c, va_f,
                    va_s, 1, x->main_rin_b, x->main_rout_b, &x->observed_hmx_used) != 0)
      return -1;
    dmabuf_t *out = &c->d_c[2];
    frame_sync_touch(out->fd, (const uint16_t *)out->ptr, c_elems);
    return 0;
  }
  if (vk_submit_wait_idle(c, c->cb_c2) != 0) return -1;
  {
    dmabuf_t *out = &c->d_c[3];
    frame_sync_touch(out->fd, (const uint16_t *)out->ptr, c_elems);
  }
  return 0;
#else
  (void)x; (void)arm; (void)m;
  return -1;
#endif
}
static const uint16_t *exec_c_ptr(exec_ctx_t *x, int arm) {
  if (!x->is_live) return x->c_mock[arm];
#if defined(__linux__)
  return (const uint16_t *)x->vk.d_c[arm].ptr;
#else
  return NULL;
#endif
}
static uint64_t exec_pd_iova(exec_ctx_t *x, int arm) {
  if (!x->is_live) return 0u;
#if defined(__linux__)
  vk_ctx_t *c = &x->vk;
  if (arm == ARM_A) return (uint64_t)(c->d_a_crouton.size + c->d_c[0].size);
  if (arm == ARM_B) return (uint64_t)(c->d_a_packed.size + c->d_c[1].size);
  if (arm == ARM_C1)
    return (uint64_t)(c->d_frame.size + c->d_stem.size + c->d_c[2].size);
  return 0u;
#else
  (void)x; (void)arm;
  return 0u;
#endif
}
/* FH_EXEC_END */

/* ---------------- interleaved benchmark engine ---------------- */
typedef struct {
  uint32_t m;
  arm_stats_t arms[4];
  double ratios_a_over_b_p95, ratios_a_over_c1_p95, ratios_a_over_c2_p95;
  double ratios_a_over_min_c_p95, ratios_a_over_b_p50, ratios_a_over_min_c_p50;
  const char *win_verdict;
  int all_parity_ok;
} shape_result_t;
static double safe_ratio(double num, double den) {
  return (den > 0.0) ? num / den : 0.0;
}
static int run_shape(exec_ctx_t *x, const vla_data_t *data, uint32_t m,
                     uint32_t warmup, uint32_t iters, shape_result_t *res) {
  uint16_t *a_ref = (uint16_t *)calloc((size_t)m * 1024u, 2u);
  uint16_t *c_ref = (uint16_t *)calloc((size_t)m * 1024u, 2u);
  double *samples[4];
  uint32_t total_frames = warmup + iters, f;
  int arm, order[4] = {ARM_A, ARM_B, ARM_C1, ARM_C2};
  int rc = -1;
  if (a_ref == NULL || c_ref == NULL) { free(a_ref); free(c_ref); return -1; }
  for (arm = 0; arm < 4; arm++) {
    samples[arm] = (double *)calloc(iters > 0u ? iters : 1u, sizeof(double));
    if (samples[arm] == NULL) {
      for (f = 0u; (int)f < arm; f++) free(samples[f]);
      free(a_ref); free(c_ref);
      return -1;
    }
    memset(&res->arms[arm], 0, sizeof(res->arms[arm]));
  }
  res->m = m;
  /* Scalar CPU reference oracle for this shape. */
  host_stem(data, m, a_ref, 0);
  oracle_proj(data, a_ref, m, c_ref);
  /* Rotated interleaved order every frame f: order[(f + k) % 4]. */
  for (f = 0u; f < total_frames; f++) {
    uint32_t k;
    for (k = 0u; k < 4u; k++) {
      int a = order[(f + k) % 4u];
      double t0 = now_us();
      int arc = x->is_live ? run_arm_live(x, a, m) : run_arm_mock(x, a, m);
      double dt = now_us() - t0;
      if (arc != 0) {
        fprintf(stderr, "[vla] arm %s failed at frame %u (M=%u)\n", k_arm_names[a], f, m);
        goto out;
      }
      if (f >= warmup) samples[a][f - warmup] = dt;
    }
  }
  for (arm = 0; arm < 4; arm++) {
    arm_stats_t *s = &res->arms[arm];
    const uint16_t *cp = exec_c_ptr(x, arm);
    stats_fill(samples[arm], iters, s);
    s->host_copy_bytes = (arm == ARM_B) ? (uint64_t)m * 1024ull * 2ull : 0ull;
    s->pd_iova_bytes = exec_pd_iova(x, arm);
    if (cp == NULL) { s->par.parity_ok = 0; s->par.mismatches = (uint64_t)m * 1024u; }
    else parity_check(cp, c_ref, m, &s->par);
  }
  res->all_parity_ok = res->arms[0].par.parity_ok && res->arms[1].par.parity_ok &&
                       res->arms[2].par.parity_ok && res->arms[3].par.parity_ok;
  {
    double a95 = res->arms[ARM_A].p95, b95 = res->arms[ARM_B].p95;
    double c195 = res->arms[ARM_C1].p95, c295 = res->arms[ARM_C2].p95;
    double a50 = res->arms[ARM_A].p50, b50 = res->arms[ARM_B].p50;
    double minc95 = c195 < c295 ? c195 : c295;
    double minc50 = res->arms[ARM_C1].p50 < res->arms[ARM_C2].p50
                        ? res->arms[ARM_C1].p50 : res->arms[ARM_C2].p50;
    res->ratios_a_over_b_p95 = safe_ratio(a95, b95);
    res->ratios_a_over_c1_p95 = safe_ratio(a95, c195);
    res->ratios_a_over_c2_p95 = safe_ratio(a95, c295);
    res->ratios_a_over_min_c_p95 = safe_ratio(a95, minc95);
    res->ratios_a_over_b_p50 = safe_ratio(a50, b50);
    res->ratios_a_over_min_c_p50 = safe_ratio(a50, minc50);
    if (res->all_parity_ok && res->arms[ARM_A].par.mismatches == 0u &&
        res->arms[ARM_A].par.nmse <= 1e-5 && res->arms[ARM_A].host_copy_bytes == 0u &&
        res->arms[ARM_A].pd_iova_bytes <= 3221225472ull && a95 <= 0.67 * b95 &&
        a95 <= 0.67 * minc95) {
      res->win_verdict = "PASS";
    } else if (res->all_parity_ok && a95 < b95 && a95 >= 0.67 * minc95) {
      res->win_verdict = "DIAGNOSTIC_SPLIT";
    } else {
      res->win_verdict = "KILL";
    }
  }
  rc = 0;
out:
  for (arm = 0; arm < 4; arm++) free(samples[arm]);
  free(a_ref);
  free(c_ref);
  return rc;
}

/* ---------------- JSON / human output ---------------- */
static void json_escape(FILE *out, const char *s) {
  for (; *s != '\0'; s++) {
    unsigned char ch = (unsigned char)*s;
    if (ch == '"' || ch == '\\') fprintf(out, "\\%c", ch);
    else if (ch < 0x20u) fprintf(out, "\\u%04x", ch);
    else fputc(ch, out);
  }
}
static void print_arm_json(FILE *out, const char *name, const arm_stats_t *s) {
  fprintf(out,
          "\"%s\": {\"p50_us\": %.3f, \"p95_us\": %.3f, \"p99_us\": %.3f, "
          "\"min_us\": %.3f, \"mean_us\": %.3f, \"fps\": %.3f, "
          "\"host_copy_bytes\": %llu, \"pd_iova_bytes\": %llu, "
          "\"max_abs_err\": %.9g, \"nmse\": %.9g, \"mismatches\": %llu, "
          "\"nan_inf_count\": %llu, \"parity_ok\": %s}",
          name, s->p50, s->p95, s->p99, s->min_v, s->mean, s->fps,
          (unsigned long long)s->host_copy_bytes,
          (unsigned long long)s->pd_iova_bytes, s->par.max_abs_err, s->par.nmse,
          (unsigned long long)s->par.mismatches,
          (unsigned long long)s->par.nan_inf_count,
          s->par.parity_ok ? "true" : "false");
}
static int parse_shapes(const char *s, uint32_t *out, uint32_t max_n, uint32_t *n_out) {
  uint32_t n = 0u;
  const char *p = s;
  while (*p != '\0') {
    char *end = NULL;
    long v;
    while (*p == ' ' || *p == ',') p++;
    if (*p == '\0') break;
    errno = 0;
    v = strtol(p, &end, 10);
    if (end == p || errno != 0 || (v != 256 && v != 1024) || n >= max_n) return -1;
    out[n++] = (uint32_t)v;
    p = end;
    while (*p == ' ') p++;
    if (*p == ',') p++;
  }
  if (n == 0u) return -1;
  *n_out = n;
  return 0;
}
static void usage(FILE *out) {
  fprintf(out,
          "usage: iq9075_vla_abc_killtest [--mock|--live] [--lib-dir DIR]\n"
          "  [--shapes 256,1024] [--warmup N] [--iters N] [--json]\n"
          "defaults: --live, --lib-dir ., --shapes 256,1024;\n"
          "  live warmup=20 iters=150; mock warmup=2 iters=4\n");
}
int main(int argc, char **argv) {
  int is_live = 1, mode_set = 0, want_json = 0;
  int have_warmup = 0, have_iters = 0;
  const char *lib_dir = ".";
  uint32_t shapes[4] = {256u, 1024u, 0u, 0u}, n_shapes = 2u;
  uint32_t warmup = 20u, iters = 150u, si;
  int i;
  for (i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--mock") == 0) { is_live = 0; mode_set = 1; }
    else if (strcmp(argv[i], "--live") == 0) { is_live = 1; mode_set = 1; }
    else if (strcmp(argv[i], "--json") == 0) { want_json = 1; }
    else if (strcmp(argv[i], "--lib-dir") == 0 && i + 1 < argc) { lib_dir = argv[++i]; }
    else if (strcmp(argv[i], "--shapes") == 0 && i + 1 < argc) {
      if (parse_shapes(argv[++i], shapes, 4u, &n_shapes) != 0) {
        fprintf(stderr, "[vla] invalid --shapes (only 256,1024)\n");
        usage(stderr);
        return 2;
      }
    } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = (uint32_t)strtoul(argv[++i], NULL, 10);
      have_warmup = 1;
    } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = (uint32_t)strtoul(argv[++i], NULL, 10);
      have_iters = 1;
    } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
      usage(stdout);
      return 0;
    } else {
      fprintf(stderr, "[vla] unknown argument: %s\n", argv[i]);
      usage(stderr);
      return 2;
    }
  }
  (void)mode_set;
  if (!is_live) {
    if (!have_warmup) warmup = 2u;
    if (!have_iters) iters = 4u;
  }
  if (iters == 0u) {
    fprintf(stderr, "[vla] --iters must be >= 1\n");
    return 2;
  }
  {
    vla_data_t data;
    exec_ctx_t *x = (exec_ctx_t *)calloc(1u, sizeof(exec_ctx_t));
    shape_result_t *results = NULL;
    int exit_rc = 1;
    const char *fail_err = NULL;
    char fail_buf[256];
    int all_ok = 0;
    if (x == NULL) return 1;
    memset(&data, 0, sizeof(data));
    fail_buf[0] = '\0';
    if (data_init(&data) != 0) {
      fail_err = "data allocation failed";
      goto done_no_x;
    }
    x->data = &data;
    x->is_live = is_live;
    x->main_rin_b = xalloc128(sizeof(fh_vla_run_in_t));
    x->main_rout_b = xalloc128(sizeof(fh_vla_run_out_t));
    results = (shape_result_t *)calloc(n_shapes, sizeof(shape_result_t));
    if (x->main_rin_b == NULL || x->main_rout_b == NULL || results == NULL) {
      fail_err = "allocation failed";
      goto done;
    }
    if (sess_open_init(&x->sess[0], is_live, 0u, lib_dir, &data) != 0 ||
        sess_open_init(&x->sess[1], is_live, 1u, lib_dir, &data) != 0) {
      fail_err = is_live ? "FastRPC cdsp/cdsp1 session open/init failed (no live DSP?)"
                         : "mock skeleton session init failed";
      goto done;
    }
    if (worker_start(&x->worker) != 0) {
      fail_err = "persistent worker start failed";
      goto done;
    }
    if (is_live) {
#if defined(__linux__)
      if (vk_init(&x->vk, &data, x->sess) != 0) {
        (void)snprintf(fail_buf, sizeof(fail_buf), "%s",
                       x->vk.err[0] != '\0' ? x->vk.err : "Vulkan init failed");
        fail_err = fail_buf;
        goto done;
      }
      x->vk_ready = 1;
#else
      fail_err = "live mode requires Linux (Vulkan + libcdsprpc)";
      goto done;
#endif
    } else {
      int a;
      x->a_crouton = (uint16_t *)calloc(1024u * 1024u, 2u);
      x->a_row = (uint16_t *)calloc(1024u * 1024u, 2u);
      x->a_packed = (uint16_t *)calloc(1024u * 1024u, 2u);
      for (a = 0; a < 4; a++) x->c_mock[a] = (uint16_t *)calloc(1024u * 1024u, 2u);
      if (x->a_crouton == NULL || x->a_row == NULL || x->a_packed == NULL ||
          x->c_mock[0] == NULL || x->c_mock[1] == NULL || x->c_mock[2] == NULL ||
          x->c_mock[3] == NULL) {
        fail_err = "mock buffer allocation failed";
        goto done;
      }
    }
    all_ok = 1;
    for (si = 0u; si < n_shapes; si++) {
#if defined(__linux__)
      if (is_live && vk_record(&x->vk, shapes[si]) != 0) {
        (void)snprintf(fail_buf, sizeof(fail_buf), "%s",
                       x->vk.err[0] != '\0' ? x->vk.err : "Vulkan record failed");
        fail_err = fail_buf;
        all_ok = 0;
        break;
      }
#endif
      if (run_shape(x, &data, shapes[si], warmup, iters, &results[si]) != 0) {
#if defined(__linux__)
        if (is_live && x->vk.err[0] != '\0') {
          (void)snprintf(fail_buf, sizeof(fail_buf), "%s", x->vk.err);
          fail_err = fail_buf;
        } else
#endif
          fail_err = "arm execution failed";
        all_ok = 0;
        break;
      }
      if (!results[si].all_parity_ok) all_ok = 0;
    }
    if (fail_err == NULL && !all_ok) fail_err = "parity check failed";
  done:
    if (want_json) {
      const char *mode = is_live ? "live" : "mock";
      int ok = (fail_err == NULL && all_ok) ? 1 : 0;
      fprintf(stdout, "{\n  \"mode\": \"%s\",\n  \"ok\": %s,\n", mode, ok ? "true" : "false");
      if (!ok && fail_err != NULL) {
        fprintf(stdout, "  \"error\": \"");
        json_escape(stdout, fail_err);
        fprintf(stdout, "\",\n");
      }
      {
        const char *dev_name = "mock";
        uint32_t subgroup = 64u;
        double eff0 = (double)x->sess[0].iout.eff_mhz_x1000 / 1000.0;
        double eff1 = (double)x->sess[1].iout.eff_mhz_x1000 / 1000.0;
        uint32_t vtcm = x->sess[0].iout.vtcm_bytes;
        int hmx_used = x->observed_hmx_used;
        int sync_used = 0;
#if defined(__linux__)
        if (is_live && x->vk_ready) {
          dev_name = x->vk.device_name[0] != '\0' ? x->vk.device_name : "unknown";
          subgroup = x->vk.subgroup_size;
          sync_used = x->vk.sync_fd_used && x->vk.sync_fd_ok;
        }
#endif
        fprintf(stdout, "  \"device_info\": {\"vulkan_device\": \"");
        json_escape(stdout, dev_name);
        fprintf(stdout,
                "\", \"subgroup_size\": %u, \"cdsp0_eff_mhz\": %.3f, "
                "\"cdsp1_eff_mhz\": %.3f, \"vtcm_bytes\": %u, \"hmx_used\": %s, "
                "\"sync_fd_used\": %s},\n",
                (unsigned)subgroup, eff0, eff1, (unsigned)vtcm,
                hmx_used ? "true" : "false", sync_used ? "true" : "false");
      }
      fprintf(stdout, "  \"shapes\": [");
      {
        uint32_t sj;
        int a;
        for (sj = 0u; sj < n_shapes; sj++) {
          shape_result_t *r = (results != NULL) ? &results[sj] : NULL;
          if (r == NULL || r->m == 0u) continue;
          fprintf(stdout, "%s\n    {\"m\": %u, \"n\": 1024, \"k\": 1024, "
                          "\"intermediate_bytes\": %llu, \"warmup\": %u, \"iters\": %u, "
                          "\"arms\": {",
                  sj > 0u ? "," : "", (unsigned)r->m,
                  (unsigned long long)r->m * 1024ull * 2ull, (unsigned)warmup,
                  (unsigned)iters);
          for (a = 0; a < 4; a++) {
            if (a > 0) fprintf(stdout, ", ");
            print_arm_json(stdout, k_arm_names[a], &r->arms[a]);
          }
          fprintf(stdout,
                  "}, \"ratios\": {\"a_over_b_p95\": %.6f, \"a_over_c1_p95\": %.6f, "
                  "\"a_over_c2_p95\": %.6f, \"a_over_min_c_p95\": %.6f, "
                  "\"a_over_b_p50\": %.6f, \"a_over_min_c_p50\": %.6f}, "
                  "\"win_verdict\": \"%s\"}",
                  r->ratios_a_over_b_p95, r->ratios_a_over_c1_p95, r->ratios_a_over_c2_p95,
                  r->ratios_a_over_min_c_p95, r->ratios_a_over_b_p50,
                  r->ratios_a_over_min_c_p50,
                  r->win_verdict != NULL ? r->win_verdict : "KILL");
        }
      }
      fprintf(stdout, "]\n}\n");
    } else if (results != NULL) {
      uint32_t sj;
      int a;
      printf("IQ-9075 VLA kill-test (%s) warmup=%u iters=%u checksum=0x%x\n",
             is_live ? "live" : "mock", (unsigned)warmup, (unsigned)iters,
             (unsigned)g_checksum_sink);
      for (sj = 0u; sj < n_shapes; sj++) {
        shape_result_t *r = &results[sj];
        if (r->m == 0u) continue;
        printf("M=%u N=1024 K=1024 verdict=%s\n", (unsigned)r->m,
               r->win_verdict != NULL ? r->win_verdict : "KILL");
        for (a = 0; a < 4; a++) {
          arm_stats_t *s = &r->arms[a];
          printf("  %-10s p50=%.1fus p95=%.1fus fps=%.1f copy=%llu nmse=%.3g "
                 "mismatches=%llu parity=%s\n",
                 k_arm_names[a], s->p50, s->p95, s->fps,
                 (unsigned long long)s->host_copy_bytes, s->par.nmse,
                 (unsigned long long)s->par.mismatches,
                 s->par.parity_ok ? "OK" : "FAIL");
        }
        printf("  ratios p95 A/B=%.3f A/C1=%.3f A/C2=%.3f A/minC=%.3f\n",
               r->ratios_a_over_b_p95, r->ratios_a_over_c1_p95, r->ratios_a_over_c2_p95,
               r->ratios_a_over_min_c_p95);
      }
      if (fail_err != NULL) printf("FAIL: %s\n", fail_err);
      else printf("ALL ARM PARITY OK (nmse<=1e-5, mismatches=0)\n");
    }
    (void)results;
    (void)si;
    if (x->worker.started) worker_stop(&x->worker);
#if defined(__linux__)
    if (x->vk_ready) vk_shutdown(&x->vk);
#endif
    sess_close(&x->sess[1]);
    sess_close(&x->sess[0]);
    free(x->a_crouton); free(x->a_row); free(x->a_packed);
    { int a; for (a = 0; a < 4; a++) free(x->c_mock[a]); }
    free(x->main_rin_b); free(x->main_rout_b);
    free(results);
    exit_rc = (fail_err == NULL && all_ok) ? 0 : 1;
  done_no_x:
    if (fail_err != NULL && !want_json)
      fprintf(stderr, "[vla] FAIL: %s\n", fail_err);
    data_free(&data);
    free(x);
    (void)g_checksum_sink;
    return exit_rc;
  }
}
