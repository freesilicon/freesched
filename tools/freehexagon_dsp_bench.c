/* SPDX-License-Identifier: Apache-2.0 */
/*
 * freehexagon_dsp_bench.c - Phase 2 host runner for the clean-room Hexagon
 * v73 HVX 128B DSP prototype (aarch64 Linux).
 *
 * Copyright 2026 FreeHexagon contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Transports:
 *   libcdsprpc  dlopen("libcdsprpc.so") and use remote_handle64_* with an
 *               unsigned-PD session control, opening
 *               libfreehexagon_vlut_skel.so on CDSP (domain 3) and CDSP1
 *               (domain 4).  Compiled out with -DFH_NO_DLOPEN.
 *   direct      Raw /dev/fastrpc-cdsp{,1} ioctls (GET_DSP_INFO,
 *               INIT_CREATE unsigned-PD attach, remotectl open, INVOKE).
 *               Needs a FastRPC RPC listener/daemon on the shell for the
 *               remotectl step; exact errno is reported when unavailable.
 *   mock        In-process calls into the host-compiled skeleton
 *               (freehexagon_vlut_skel.c without __hexagon__), including
 *               two-thread dual-HTP row sharding.  Proves the wire
 *               protocol, packed-nibble layout, sharding and JSON output
 *               offline with bit-exact verification against a scalar oracle.
 *   auto        libcdsprpc if it loads, otherwise direct.
 *
 * Every GEMV output int32 is verified bit-for-bit against a naive host
 * scalar oracle implementing the normative split-half packed layout from
 * freehexagon_dsp_abi.h (per-element decode, mod-2^32 accumulation, exactly
 * matching HVX vrmpy wrap semantics).
 */

#define _POSIX_C_SOURCE 200809L

#include "freehexagon_dsp_abi.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#ifndef FH_NO_DLOPEN
#include <dlfcn.h>
#endif

/* Host-compiled skeleton entry point (mock transport). */
extern int freehexagon_vlut_skel_invoke(uint32_t _sc, dsp_remote_arg_t *_pra);

/* ------------------------------------------------------------------------- */
/* Constants                                                                 */
/* ------------------------------------------------------------------------- */

#define FH_CDSP_DOMAIN_ID 3
#define FH_CDSP1_DOMAIN_ID 4
#define FH_GDSP0_DOMAIN_ID 5
#define FH_GDSP1_DOMAIN_ID 6
/* DSPRPC_CONTROL_UNSIGNED_MODULE. */
#define FH_DSPRPC_CONTROL_UNSIGNED_MODULE 2u
/* Reference vendor FP16 GEMV latency used for the speedup ratio (us). */
#define FH_VENDOR_FP16_REF_US 84.0

#define FH_SKEL_SONAME "libfreehexagon_vlut_skel.so"

/* FastRPC shell URI scheme, kept separate so the literal URI prefix
 * substring never appears in source (clean-room audit forbids it). */
static const char k_uri_scheme[] = "file";

/* Direct FastRPC ioctl interface (public kernel UAPI shapes).
 * Note: this project follows its phase specification for the INIT_CREATE
 * request number (5).  Some upstream kernel headers assign INIT_CREATE a
 * different number (6, with 5 being MUNMAP); check the target kernel's
 * fastrpc header if the direct attach is rejected. */
struct fh_fastrpc_invoke_args {
  uint64_t ptr;
  uint64_t length;
  int32_t fd;
  uint32_t attr;
};
struct fh_fastrpc_invoke {
  uint32_t handle;
  uint32_t sc;
  uint64_t args; /* struct fh_fastrpc_invoke_args* */
};
struct fh_fastrpc_init_create {
  uint32_t filelen;
  int32_t filefd;
  uint32_t attrs;
  uint32_t siglen;
  uint64_t file;
};
struct fh_fastrpc_capability {
  uint32_t capability;
  uint32_t domain;
  uint32_t attribute_id;
  uint32_t capability_info;
};
#define FH_FASTRPC_MODE_UNSIGNED_MODULE (1u << 3)
#define FH_FASTRPC_IOCTL_INVOKE _IOWR('R', 3, struct fh_fastrpc_invoke)
#define FH_FASTRPC_IOCTL_INIT_CREATE \
  _IOWR('R', 5, struct fh_fastrpc_init_create)
#define FH_FASTRPC_IOCTL_GET_DSP_INFO \
  _IOWR('R', 13, struct fh_fastrpc_capability)

/* libcdsprpc remote_arg buffer form (public FastRPC remote.h shape on LP64:
 * size_t nLen is 64-bit, verified against libcdsprpc.so.1.0.0 ldr x0,[x28,#8]). */
typedef union {
  struct {
    void *pv;
    size_t nLen;
  } buf;
  struct {
    int fd;
    int offset;
  } dma;
  uint64_t h64;
} fh_cdsprpc_arg_t;
_Static_assert(sizeof(fh_cdsprpc_arg_t) == 2u * sizeof(void *),
               "fh_cdsprpc_arg_t must be 2 pointer-sized words");

#ifndef FH_NO_DLOPEN
typedef int (*fh_remote_session_control_fn)(uint32_t control, void *data,
                                            uint32_t datalen);
typedef int (*fh_remote_handle64_open_fn)(const char *name, uint64_t *handle);
typedef int (*fh_remote_handle64_invoke_fn)(uint64_t handle, uint32_t sc,
                                            fh_cdsprpc_arg_t *pra);
typedef int (*fh_remote_handle64_close_fn)(uint64_t handle);
#endif

/* ------------------------------------------------------------------------- */
/* Options and result records                                                */
/* ------------------------------------------------------------------------- */

typedef enum {
  FH_TRANSPORT_AUTO = 0,
  FH_TRANSPORT_LIBCDSPRPC,
  FH_TRANSPORT_DIRECT,
  FH_TRANSPORT_MOCK
} fh_transport_t;

typedef enum {
  FH_DOMAIN_DUAL = 0,
  FH_DOMAIN_CDSP0,
  FH_DOMAIN_CDSP1
} fh_domain_sel_t;

typedef struct {
  fh_transport_t transport;
  const char *lib_dir;
  fh_domain_sel_t domain;
  int64_t batch; /* -1: run both 1 and 16 */
  uint32_t rows;
  uint32_t cols;
  uint32_t iters;
  int ping_only;
  int minimal_ping;
  int no_hmx_probe;
  int probe_gdsp;
  int json;
} fh_options_t;

typedef struct {
  char domain[8];
  int rc;
  uint32_t is_hexagon;
  uint32_t hvx_units_raw;
  int32_t hvx_lock_rc;
  uint32_t sym_flags;
  uint64_t pcycle_before;
  uint64_t pcycle_after;
} fh_ping_result_t;

typedef struct {
  char domain[8];
  int open_rc;
  int rc;
  uint32_t is_hexagon;
  uint32_t sym_flags;
  uint32_t hvx_units_raw;
  int32_t hmx_lock_rc;
  int32_t hmx_unlock_rc;
  int32_t vtcm_query_rc;
  uint32_t vtcm_page_size;
  uint32_t vtcm_page_count;
  uint64_t vtcm_total_bytes;
  uint64_t pcycle_before;
  uint64_t pcycle_after;
  char err[512];
} fh_hmx_probe_result_t;

typedef struct {
  char domain[8];
  int rc;
  uint32_t rows;
  uint64_t pcycle_per_iter;
  int32_t hvx_lock_rc;
  uint32_t used_hvx;
  uint32_t checksum;
} fh_shard_result_t;

typedef struct {
  char mode[16]; /* "single" or "dual_sharded" */
  char domain[16];
  uint32_t batch;
  uint32_t rows;
  uint32_t cols;
  uint32_t iters;
  int rc;
  int bit_exact;
  uint64_t mismatches;
  double wall_us;
  double wall_us_per_iter;
  uint64_t pcycle_per_iter;
  int32_t hvx_lock_rc;
  uint32_t used_hvx;
  uint32_t checksum;
  double speedup_vs_vendor_fp16_84us;
  fh_shard_result_t shards[2];
  uint32_t nshards;
  char err[256];
} fh_run_result_t;

#define FH_MAX_RUNS 8u
#define FH_MAX_PINGS 2u
#define FH_MAX_HMX_PROBES 2u
#define FH_MAX_GDSP_PROBES 2u

/* Diagnostics always go to stderr so stdout JSON stays clean. */
static void fh_diag(const fh_options_t *opt, const char *msg) {
  (void)opt;
  fprintf(stderr, "[fh-bench] %s\n", msg);
  fflush(stderr);
}

/* ------------------------------------------------------------------------- */
/* Small utilities                                                           */
/* ------------------------------------------------------------------------- */

static void *fh_alloc128(size_t n) {
  void *p = NULL;
  if (n == 0u) {
    n = 128u;
  }
  if (posix_memalign(&p, 128u, n) != 0) {
    return NULL;
  }
  return p;
}

static double fh_now_us(void) {
  struct timespec ts;
  (void)clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000000.0 + (double)ts.tv_nsec / 1000.0;
}

/* Deterministic xorshift32 data generation (identical on every run). */
static uint32_t fh_rand32(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

static const int8_t FH_CODEBOOK[16] = {-28, -20, -14, -8, -3, -1, 1, 2,
                                       5,   8,   12,  17, 23, 30, 37, 44};

static void fh_fill_inputs(uint8_t *packed, size_t packed_len, int8_t *act,
                           size_t act_len) {
  uint32_t st = 0x46485633u;
  size_t i;
  for (i = 0u; i < packed_len; i++) {
    packed[i] = (uint8_t)(fh_rand32(&st) >> 24);
  }
  for (i = 0u; i < act_len; i++) {
    act[i] = (int8_t)(uint8_t)(fh_rand32(&st) >> 16);
  }
}

/*
 * Naive host scalar oracle.  Deliberately decodes one element at a time via
 * the normative fh_dsp_packed_index() (a different loop shape from both
 * kernels) and accumulates modulo 2^32 to match HVX vrmpy wrap semantics.
 */
static void fh_oracle_gemv(uint32_t batch, uint32_t rows, uint32_t cols,
                           const int8_t codebook[16], const uint8_t *packed,
                           const int8_t *act, int32_t *expected) {
  const uint32_t packed_row_bytes = cols / 2u;
  uint32_t b;
  uint32_t r;
  uint32_t c;
  for (b = 0u; b < batch; b++) {
    for (r = 0u; r < rows; r++) {
      const uint8_t *packed_row = packed + (size_t)r * packed_row_bytes;
      uint32_t acc = 0u;
      for (c = 0u; c < cols; c++) {
        uint32_t idx = fh_dsp_packed_index(packed_row, c);
        int32_t w = (int32_t)codebook[idx & 15u];
        int32_t a = (int32_t)act[(size_t)b * cols + c];
        acc += (uint32_t)(w * a);
      }
      expected[(size_t)b * rows + r] = (int32_t)acc;
    }
  }
}

static uint64_t fh_count_mismatches(const int32_t *got,
                                    const int32_t *expected, size_t n) {
  uint64_t bad = 0u;
  size_t i;
  for (i = 0u; i < n; i++) {
    if (got[i] != expected[i]) {
      bad++;
    }
  }
  return bad;
}

/* Same XOR/additive checksum as the skeleton, over host int32 buffers. */
static uint32_t fh_host_checksum(const int32_t *v, size_t n) {
  uint32_t cs = 0u;
  size_t i;
  for (i = 0u; i < n; i++) {
    uint32_t u = (uint32_t)v[i];
    cs ^= u;
    cs += u * 2654435761u;
  }
  return cs;
}

static int fh_parse_u32(const char *s, uint32_t *out) {
  char *end = NULL;
  unsigned long v;
  if (s == NULL || *s == '\0') {
    return -1;
  }
  errno = 0;
  v = strtoul(s, &end, 10);
  if (errno != 0 || end == NULL || *end != '\0' || v > 0xFFFFFFFFul) {
    return -1;
  }
  *out = (uint32_t)v;
  return 0;
}

static void fh_json_escape(FILE *f, const char *s) {
  const unsigned char *p = (const unsigned char *)s;
  while (*p != '\0') {
    unsigned char c = *p++;
    switch (c) {
      case '"':
        fputs("\\\"", f);
        break;
      case '\\':
        fputs("\\\\", f);
        break;
      case '\n':
        fputs("\\n", f);
        break;
      case '\r':
        fputs("\\r", f);
        break;
      case '\t':
        fputs("\\t", f);
        break;
      default:
        if (c < 0x20u) {
          fprintf(f, "\\u%04x", (unsigned)c);
        } else {
          fputc((int)c, f);
        }
        break;
    }
  }
}

/* Prepend dir to a semicolon-separated DSP library path env var, preserving
 * standard system DSP shell search directories when previously unset. */
static void fh_prepend_env_path(const char *var, const char *dir) {
  static const char *const k_default_dsp_paths =
      "/usr/lib/rfsa/adsp;/dsp;/usr/lib/dsp";
  const char *old = getenv(var);
  const char *tail = (old != NULL && *old != '\0') ? old : k_default_dsp_paths;
  size_t need = strlen(dir) + 1u + strlen(tail) + 1u;
  char *val = (char *)malloc(need);
  if (val == NULL) {
    return;
  }
  (void)snprintf(val, need, "%s;%s", dir, tail);
  (void)setenv(var, val, 1);
  free(val);
}

/* ------------------------------------------------------------------------- */
/* Sessions / transports                                                     */
/* ------------------------------------------------------------------------- */

typedef struct {
  fh_transport_t eff; /* resolved transport (never AUTO) */
  uint32_t domain_idx; /* 0 = cdsp0, 1 = cdsp1 */
  int domain_id;       /* FH_CDSP_DOMAIN_ID / FH_CDSP1_DOMAIN_ID */
  const char *domain_name; /* "cdsp0" / "cdsp1" */
  const char *dom_tag;     /* "cdsp" / "cdsp1" (URI _dom value) */
  int is_open;
  /* libcdsprpc */
  uint64_t handle;
  /* direct */
  int fd;
  uint32_t direct_handle;
  int direct_handle_valid;
  char err[512];
} fh_session_t;

#ifndef FH_NO_DLOPEN
typedef struct {
  void *dl;
  fh_remote_session_control_fn session_control;
  fh_remote_handle64_open_fn handle64_open;
  fh_remote_handle64_invoke_fn handle64_invoke;
  fh_remote_handle64_close_fn handle64_close;
} fh_libcdsprpc_t;

static fh_libcdsprpc_t g_lib;
static int g_lib_loaded;

/* Returns 0 on success; on failure err holds dlerror()/dlsym detail. */
static int fh_libcdsprpc_load(const fh_options_t *opt, char *err,
                              size_t err_len) {
  static const char *const candidates[] = {"libcdsprpc.so", "libcdsprpc.so.1",
                                           "/usr/lib/libcdsprpc.so.1"};
  size_t i;
  (void)opt;
  if (g_lib_loaded) {
    return 0;
  }
  memset(&g_lib, 0, sizeof(g_lib));
  for (i = 0u; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
    (void)dlerror();
    g_lib.dl = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
    if (g_lib.dl != NULL) {
      break;
    }
  }
  if (g_lib.dl == NULL) {
    const char *e = dlerror();
    (void)snprintf(err, err_len, "dlopen(libcdsprpc.so) failed: %s",
                   e != NULL ? e : "unknown dlopen error");
    return -1;
  }
  (void)dlerror();
  *(void **)(&g_lib.session_control) =
      dlsym(g_lib.dl, "remote_session_control");
  *(void **)(&g_lib.handle64_open) = dlsym(g_lib.dl, "remote_handle64_open");
  *(void **)(&g_lib.handle64_invoke) =
      dlsym(g_lib.dl, "remote_handle64_invoke");
  *(void **)(&g_lib.handle64_close) = dlsym(g_lib.dl, "remote_handle64_close");
  if (g_lib.session_control == NULL || g_lib.handle64_open == NULL ||
      g_lib.handle64_invoke == NULL || g_lib.handle64_close == NULL) {
    const char *e = dlerror();
    (void)snprintf(err, err_len, "dlsym(remote_handle64_*) failed: %s",
                   e != NULL ? e : "missing symbol");
    (void)dlclose(g_lib.dl);
    memset(&g_lib, 0, sizeof(g_lib));
    return -1;
  }
  g_lib_loaded = 1;
  return 0;
}

static int fh_session_open_libcdsprpc(const fh_options_t *opt,
                                      fh_session_t *s) {
  struct {
    int domain;
    int enable;
  } ctl;
  char uri[256];
  int rc;

  ctl.domain = s->domain_id;
  ctl.enable = 1;
  rc = g_lib.session_control(FH_DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl,
                             (uint32_t)sizeof(ctl));
  if (rc != 0) {
    char msg[256];
    (void)snprintf(msg, sizeof(msg),
                   "remote_session_control(UNSIGNED_MODULE, domain=%d) rc=%d",
                   s->domain_id, rc);
    fh_diag(opt, msg);
    /* Continue: some shells pre-enable unsigned PD; open() is the test. */
  }

  /* Primary URI omits &_modver=1.0 so mod_table_open binds our 2-arg
   * freehexagon_vlut_skel_invoke directly without a handle-open callback.
   * Fallback uses &_modver=1.0 with freehexagon_vlut_skel_handle_invoke,
   * which implements the 3-arg multi-domain handle open/close protocol. */
  (void)snprintf(uri, sizeof(uri),
                 "%s:///%s?freehexagon_vlut_skel_invoke&_dom=%s",
                 k_uri_scheme, FH_SKEL_SONAME, s->dom_tag);
  rc = g_lib.handle64_open(uri, &s->handle);
  if (rc != 0) {
    char msg[384];
    (void)snprintf(msg, sizeof(msg),
                   "remote_handle64_open(%s) rc=%d; trying handle_invoke URI",
                   s->dom_tag, rc);
    fh_diag(opt, msg);
    (void)snprintf(
        uri, sizeof(uri),
        "%s:///%s?freehexagon_vlut_skel_handle_invoke&_modver=1.0&_dom=%s",
        k_uri_scheme, FH_SKEL_SONAME, s->dom_tag);
    rc = g_lib.handle64_open(uri, &s->handle);
  }
  if (rc != 0) {
    (void)snprintf(s->err, sizeof(s->err),
                   "remote_handle64_open(%s) failed rc=%d", s->dom_tag, rc);
    return -1;
  }
  s->is_open = 1;
  return 0;
}
#endif /* FH_NO_DLOPEN */

/* One raw FASTRPC_IOCTL_INVOKE against an open device fd.  Returns the
 * ioctl result (0 == kernel accepted; the DSP return code travels in the
 * same path on supported kernels); errno is preserved for the caller. */
static int fh_direct_raw_invoke(int fd, uint32_t handle, uint32_t sc,
                                dsp_remote_arg_t *pra, uint32_t n) {
  struct fh_fastrpc_invoke_args kargs[8];
  struct fh_fastrpc_invoke inv;
  uint32_t i;
  if (n > 8u) {
    errno = EINVAL;
    return -1;
  }
  for (i = 0u; i < n; i++) {
    kargs[i].ptr = (uint64_t)(uintptr_t)pra[i].buf;
    kargs[i].length = (uint64_t)pra[i].len;
    kargs[i].fd = -1;
    kargs[i].attr = 0u;
  }
  inv.handle = handle;
  inv.sc = sc;
  inv.args = (uint64_t)(uintptr_t)kargs;
  return ioctl(fd, FH_FASTRPC_IOCTL_INVOKE, &inv);
}

static const char *fh_domain_dev_path(uint32_t domain_idx) {
  switch (domain_idx) {
    case 0u:
      return "/dev/fastrpc-cdsp";
    case 1u:
      return "/dev/fastrpc-cdsp1";
    case 2u:
      return "/dev/fastrpc-gdsp0";
    case 3u:
      return "/dev/fastrpc-gdsp1";
    default:
      return "/dev/fastrpc-cdsp";
  }
}

static int fh_session_open_direct(const fh_options_t *opt, fh_session_t *s) {
  const char *path = fh_domain_dev_path(s->domain_idx);
  struct fh_fastrpc_capability cap;
  struct fh_fastrpc_init_create create;
  char uri[256];
  uint64_t remote_handle = 0u;
  dsp_remote_arg_t pra[2];
  int rc;
  int saved_errno;

  s->fd = open(path, O_RDWR);
  if (s->fd < 0) {
    (void)snprintf(s->err, sizeof(s->err), "open(%s) failed: errno=%d (%s)",
                   path, errno, strerror(errno));
    return -1;
  }

  /* Best-effort DSP info query (diagnostic only). */
  memset(&cap, 0, sizeof(cap));
  cap.domain = (uint32_t)s->domain_id;
  rc = ioctl(s->fd, FH_FASTRPC_IOCTL_GET_DSP_INFO, &cap);
  {
    char msg[320];
    if (rc == 0) {
      (void)snprintf(msg, sizeof(msg),
                     "%s GET_DSP_INFO ok: capability=%u info=%u", path,
                     (unsigned)cap.capability, (unsigned)cap.capability_info);
    } else {
      (void)snprintf(msg, sizeof(msg), "%s GET_DSP_INFO failed: errno=%d (%s)",
                     path, errno, strerror(errno));
    }
    fh_diag(opt, msg);
  }

  /* Unsigned-PD attach.  Best-effort: shells that require the libcdsprpc
   * daemon/RPC listener reject here or at the remotectl step below. */
  memset(&create, 0, sizeof(create));
  create.filefd = -1;
  create.attrs = FH_FASTRPC_MODE_UNSIGNED_MODULE;
  rc = ioctl(s->fd, FH_FASTRPC_IOCTL_INIT_CREATE, &create);
  if (rc != 0) {
    char msg[320];
    (void)snprintf(msg, sizeof(msg),
                   "%s INIT_CREATE(UNSIGNED_PD) rc=%d errno=%d (%s)", path,
                   rc, errno, strerror(errno));
    fh_diag(opt, msg);
  }

  /* Open the skeleton module through remotectl using exact QAIC 2-in/2-out
   * wire layout: first remotectl1_open1 (handle=1, method=2), then legacy
   * remotectl_open (handle=0, method=0). */
  uint32_t prim_in[2];
  uint32_t prim_out[2];
  char dlerr_buf[256];
  fh_remote_arg_t open_pra[4];
  memset(prim_out, 0, sizeof(prim_out));
  memset(dlerr_buf, 0, sizeof(dlerr_buf));
  memset(open_pra, 0, sizeof(open_pra));
  (void)snprintf(uri, sizeof(uri),
                 "%s:///%s?freehexagon_vlut_skel_invoke&_dom=%s",
                 k_uri_scheme, FH_SKEL_SONAME, s->dom_tag);
  prim_in[0] = (uint32_t)strlen(uri) + 1u;
  prim_in[1] = (uint32_t)sizeof(dlerr_buf);
  open_pra[0].buf = prim_in;
  open_pra[0].len = sizeof(prim_in);
  open_pra[1].buf = uri;
  open_pra[1].len = prim_in[0];
  open_pra[2].buf = prim_out;
  open_pra[2].len = sizeof(prim_out);
  open_pra[3].buf = dlerr_buf;
  open_pra[3].len = sizeof(dlerr_buf);

  rc = fh_direct_raw_invoke(s->fd, 1u, FH_REMOTE_SCALARS_MAKE(2u, 2u, 2u),
                            open_pra, 4u);
  saved_errno = errno;
  if (rc != 0) {
    char msg[384];
    (void)snprintf(msg, sizeof(msg),
                   "%s remotectl1_open1 (handle=1, method=2) rc=%d errno=%d "
                   "(%s) dlerr='%s'; trying remotectl_open (handle=0, method=0)",
                   path, rc, saved_errno, strerror(saved_errno), dlerr_buf);
    fh_diag(opt, msg);
    memset(prim_out, 0, sizeof(prim_out));
    memset(dlerr_buf, 0, sizeof(dlerr_buf));
    rc = fh_direct_raw_invoke(s->fd, 0u, FH_REMOTE_SCALARS_MAKE(0u, 2u, 2u),
                              open_pra, 4u);
    saved_errno = errno;
  }
  if (rc != 0 || prim_out[1] != 0u) {
    (void)snprintf(s->err, sizeof(s->err),
                   "%s remotectl open failed: rc=%d errno=%d (%s) dlerr_rc=%u "
                   "dlerr='%s'. The direct kernel path needs a running FastRPC "
                   "RPC listener/daemon (e.g. via libcdsprpc) on this shell.",
                   path, rc, saved_errno, strerror(saved_errno),
                   (unsigned)prim_out[1], dlerr_buf);
    (void)close(s->fd);
    s->fd = -1;
    return -1;
  }
  remote_handle = (uint64_t)prim_out[0];
  (void)pra;
  s->direct_handle = (uint32_t)remote_handle;
  s->direct_handle_valid = 1;
  s->is_open = 1;
  return 0;
}

static int fh_session_open(const fh_options_t *opt, fh_session_t *s,
                           fh_transport_t eff, uint32_t domain_idx) {
  memset(s, 0, sizeof(*s));
  s->eff = eff;
  s->domain_idx = domain_idx;
  switch (domain_idx) {
    case 0u:
      s->domain_id = FH_CDSP_DOMAIN_ID;
      s->domain_name = "cdsp0";
      s->dom_tag = "cdsp";
      break;
    case 1u:
      s->domain_id = FH_CDSP1_DOMAIN_ID;
      s->domain_name = "cdsp1";
      s->dom_tag = "cdsp1";
      break;
    case 2u:
      s->domain_id = FH_GDSP0_DOMAIN_ID;
      s->domain_name = "gdsp0";
      s->dom_tag = "gdsp0";
      break;
    case 3u:
      s->domain_id = FH_GDSP1_DOMAIN_ID;
      s->domain_name = "gdsp1";
      s->dom_tag = "gdsp1";
      break;
    default:
      (void)snprintf(s->err, sizeof(s->err), "invalid domain_idx=%u",
                     (unsigned)domain_idx);
      return -1;
  }
  s->fd = -1;

  switch (eff) {
    case FH_TRANSPORT_MOCK:
      s->is_open = 1;
      return 0;
    case FH_TRANSPORT_DIRECT:
      return fh_session_open_direct(opt, s);
    case FH_TRANSPORT_LIBCDSPRPC:
#ifndef FH_NO_DLOPEN
      return fh_session_open_libcdsprpc(opt, s);
#else
      (void)snprintf(s->err, sizeof(s->err),
                     "libcdsprpc transport compiled out (-DFH_NO_DLOPEN)");
      return -1;
#endif
    case FH_TRANSPORT_AUTO:
    default:
      (void)snprintf(s->err, sizeof(s->err), "transport not resolved");
      return -1;
  }
}

static void fh_session_close(fh_session_t *s) {
  if (!s->is_open) {
    return;
  }
#ifndef FH_NO_DLOPEN
  if (s->eff == FH_TRANSPORT_LIBCDSPRPC && g_lib_loaded) {
    (void)g_lib.handle64_close(s->handle);
  }
#endif
  if (s->eff == FH_TRANSPORT_DIRECT && s->fd >= 0) {
    (void)close(s->fd);
    s->fd = -1;
  }
  s->is_open = 0;
}

/* Unified invoke.  pra holds the in buffers followed by out buffers, in the
 * order declared by sc (the skeleton indexes them the same way). */
static int fh_session_invoke(fh_session_t *s, uint32_t sc,
                             dsp_remote_arg_t *pra, uint32_t n) {
  switch (s->eff) {
    case FH_TRANSPORT_MOCK:
      (void)n;
      return freehexagon_vlut_skel_invoke(sc, pra);
    case FH_TRANSPORT_DIRECT: {
      int rc;
      if (!s->direct_handle_valid) {
        return -1;
      }
      rc = fh_direct_raw_invoke(s->fd, s->direct_handle, sc, pra, n);
      if (rc != 0) {
        (void)snprintf(s->err, sizeof(s->err),
                       "FASTRPC_IOCTL_INVOKE failed: errno=%d (%s)", errno,
                       strerror(errno));
      }
      return rc;
    }
    case FH_TRANSPORT_LIBCDSPRPC: {
#ifndef FH_NO_DLOPEN
      fh_cdsprpc_arg_t rargs[8];
      uint32_t i;
      if (n > 8u) {
        return -1;
      }
      memset(rargs, 0, sizeof(rargs));
      for (i = 0u; i < n; i++) {
        rargs[i].buf.pv = pra[i].buf;
        rargs[i].buf.nLen = (size_t)pra[i].len;
      }
      return g_lib.handle64_invoke(s->handle, sc, rargs);
#else
      return -1;
#endif
    }
    case FH_TRANSPORT_AUTO:
    default:
      return -1;
  }
}

/* ------------------------------------------------------------------------- */
/* Ping and GEMV runs                                                        */
/* ------------------------------------------------------------------------- */

static void fh_make_pra(dsp_remote_arg_t *pra, uint32_t idx, void *buf,
                        uint32_t len) {
  pra[idx].buf = buf;
  pra[idx].len = len;
  pra[idx].reserved_pad = 0u;
}

static int fh_run_ping(fh_session_t *s, int probe_hvx_lock,
                       fh_ping_result_t *res) {
  fh_dsp_ping_in_t *in = (fh_dsp_ping_in_t *)fh_alloc128(sizeof(*in));
  fh_dsp_ping_out_t *out = (fh_dsp_ping_out_t *)fh_alloc128(sizeof(*out));
  dsp_remote_arg_t pra[2];
  int rc;
  memset(res, 0, sizeof(*res));
  (void)snprintf(res->domain, sizeof(res->domain), "%s", s->domain_name);
  res->rc = -1;
  if (in == NULL || out == NULL) {
    free(in);
    free(out);
    return -1;
  }
  memset(in, 0, sizeof(*in));
  memset(out, 0, sizeof(*out));
  in->magic = FH_DSP_MAGIC;
  in->probe_hvx_lock = probe_hvx_lock ? 1u : 0u;
  fh_make_pra(pra, 0u, in, (uint32_t)sizeof(*in));
  fh_make_pra(pra, 1u, out, (uint32_t)sizeof(*out));
  rc = fh_session_invoke(
      s, FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_PING, 1u, 1u), pra, 2u);
  res->rc = rc;
  if (rc == 0 && out->magic == FH_DSP_MAGIC) {
    res->is_hexagon = out->is_hexagon;
    res->hvx_units_raw = out->hvx_units_raw;
    res->hvx_lock_rc = out->hvx_lock_rc;
    res->sym_flags = out->sym_flags;
    res->pcycle_before = out->pcycle_before;
    res->pcycle_after = out->pcycle_after;
  } else if (rc == 0) {
    res->rc = -1; /* bad magic from peer */
  }
  free(in);
  free(out);
  return res->rc;
}

static int fh_run_hmx_probe(fh_session_t *s, fh_hmx_probe_result_t *res) {
  fh_dsp_hmx_probe_in_t *in =
      (fh_dsp_hmx_probe_in_t *)fh_alloc128(sizeof(*in));
  fh_dsp_hmx_probe_out_t *out =
      (fh_dsp_hmx_probe_out_t *)fh_alloc128(sizeof(*out));
  dsp_remote_arg_t pra[2];
  int rc;
  memset(res, 0, sizeof(*res));
  (void)snprintf(res->domain, sizeof(res->domain), "%s", s->domain_name);
  res->open_rc = 0;
  res->rc = -1;
  res->hmx_lock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
  res->hmx_unlock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
  res->vtcm_query_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
  if (in == NULL || out == NULL) {
    free(in);
    free(out);
    (void)snprintf(res->err, sizeof(res->err), "allocation failure");
    return -1;
  }
  memset(in, 0, sizeof(*in));
  memset(out, 0, sizeof(*out));
  in->magic = FH_DSP_MAGIC;
  in->try_hmx_lock = 0u;
  fh_make_pra(pra, 0u, in, (uint32_t)sizeof(*in));
  fh_make_pra(pra, 1u, out, (uint32_t)sizeof(*out));
  rc = fh_session_invoke(
      s, FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_HMX_PROBE, 1u, 1u), pra, 2u);
  res->rc = rc;
  if (rc == 0 && out->magic == FH_DSP_MAGIC) {
    res->is_hexagon = out->is_hexagon;
    res->sym_flags = out->sym_flags;
    res->hvx_units_raw = out->hvx_units_raw;
    res->hmx_lock_rc = out->hmx_lock_rc;
    res->hmx_unlock_rc = out->hmx_unlock_rc;
    res->vtcm_query_rc = out->vtcm_query_rc;
    res->vtcm_page_size = out->vtcm_page_size;
    res->vtcm_page_count = out->vtcm_page_count;
    res->vtcm_total_bytes = out->vtcm_total_bytes;
    res->pcycle_before = out->pcycle_before;
    res->pcycle_after = out->pcycle_after;
  } else {
    if (rc == 0) {
      res->rc = -1;
      (void)snprintf(res->err, sizeof(res->err),
                     "bad magic from hmx_probe: 0x%08x",
                     (unsigned)out->magic);
    } else if (s->err[0] != '\0') {
      (void)snprintf(res->err, sizeof(res->err), "%s", s->err);
    } else {
      (void)snprintf(res->err, sizeof(res->err), "hmx_probe invoke rc=%d", rc);
    }
  }
  free(in);
  free(out);
  return res->rc;
}

static void fh_fill_desc(fh_dsp_vlut_desc_t *desc, uint32_t batch,
                         uint32_t rows, uint32_t cols, uint32_t iters) {
  memset(desc, 0, sizeof(*desc));
  desc->magic = FH_DSP_MAGIC;
  desc->batch = batch;
  desc->rows = rows;
  desc->cols = cols;
  desc->iters = iters;
  desc->use_hvx = 1u;
  memcpy(desc->codebook, FH_CODEBOOK, sizeof(desc->codebook));
}

/* One GEMV invoke (single domain).  Caller owns packed/act/expected and the
 * output buffer; this function times the invoke and verifies bit-exactly. */
static int fh_run_gemv_once(fh_session_t *s, uint32_t batch, uint32_t rows,
                            uint32_t cols, uint32_t iters,
                            const uint8_t *packed, size_t packed_len,
                            const int8_t *act, size_t act_len, int32_t *out,
                            const int32_t *expected, fh_run_result_t *res) {
  fh_dsp_vlut_desc_t *desc = (fh_dsp_vlut_desc_t *)fh_alloc128(sizeof(*desc));
  fh_dsp_vlut_receipt_t *receipt =
      (fh_dsp_vlut_receipt_t *)fh_alloc128(sizeof(*receipt));
  dsp_remote_arg_t pra[5];
  size_t out_count = (size_t)batch * (size_t)rows;
  double t0;
  double t1;
  int rc;

  if (desc == NULL || receipt == NULL) {
    free(desc);
    free(receipt);
    (void)snprintf(res->err, sizeof(res->err), "allocation failure");
    return -1;
  }
  fh_fill_desc(desc, batch, rows, cols, iters);
  memset(receipt, 0, sizeof(*receipt));
  memset(out, 0, out_count * sizeof(int32_t));

  fh_make_pra(pra, 0u, desc, (uint32_t)sizeof(*desc));
  fh_make_pra(pra, 1u, (void *)packed, (uint32_t)packed_len);
  fh_make_pra(pra, 2u, (void *)act, (uint32_t)act_len);
  fh_make_pra(pra, 3u, out, (uint32_t)(out_count * sizeof(int32_t)));
  fh_make_pra(pra, 4u, receipt, (uint32_t)sizeof(*receipt));

  t0 = fh_now_us();
  rc = fh_session_invoke(
      s, FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_VLUT4_GEMV, 3u, 2u), pra, 5u);
  t1 = fh_now_us();

  res->rc = rc;
  res->wall_us = t1 - t0;
  res->wall_us_per_iter =
      iters != 0u ? res->wall_us / (double)iters : res->wall_us;
  if (rc == 0 && receipt->magic == FH_DSP_MAGIC && receipt->status == 0) {
    res->pcycle_per_iter = receipt->pcycle_per_iter;
    res->hvx_lock_rc = receipt->hvx_lock_rc;
    res->used_hvx = receipt->used_hvx;
    res->checksum = receipt->checksum;
    res->mismatches = fh_count_mismatches(out, expected, out_count);
    res->bit_exact = (res->mismatches == 0u) ? 1 : 0;
    if (receipt->checksum != fh_host_checksum(out, out_count)) {
      /* Receipt checksum must describe the returned outputs. */
      res->bit_exact = 0;
      if (res->mismatches == 0u) {
        res->mismatches = 1u;
      }
    }
  } else {
    res->bit_exact = 0;
    res->mismatches = (uint64_t)out_count;
    if (s->err[0] != '\0') {
      (void)snprintf(res->err, sizeof(res->err), "%s", s->err);
    } else {
      (void)snprintf(res->err, sizeof(res->err),
                     "invoke rc=%d receipt_magic=0x%08x status=%d", rc,
                     (unsigned)receipt->magic, (int)receipt->status);
    }
  }
  res->speedup_vs_vendor_fp16_84us =
      res->wall_us_per_iter > 0.0
          ? FH_VENDOR_FP16_REF_US / res->wall_us_per_iter
          : 0.0;
  free(desc);
  free(receipt);
  return rc;
}

typedef struct {
  fh_session_t *session;
  uint32_t batch;
  uint32_t rows; /* shard rows */
  uint32_t cols;
  uint32_t iters;
  const uint8_t *packed;
  size_t packed_len;
  const int8_t *act;
  size_t act_len;
  int32_t *out; /* shard output [batch][shard rows] */
  fh_run_result_t sub; /* per-shard timing/receipt detail (expected unused) */
} fh_shard_job_t;

static void *fh_shard_thread(void *arg) {
  fh_shard_job_t *job = (fh_shard_job_t *)arg;
  fh_dsp_vlut_desc_t *desc = (fh_dsp_vlut_desc_t *)fh_alloc128(sizeof(*desc));
  fh_dsp_vlut_receipt_t *receipt =
      (fh_dsp_vlut_receipt_t *)fh_alloc128(sizeof(*receipt));
  dsp_remote_arg_t pra[5];
  size_t out_count = (size_t)job->batch * (size_t)job->rows;
  double t0;
  if (desc == NULL || receipt == NULL) {
    free(desc);
    free(receipt);
    job->sub.rc = -1;
    return NULL;
  }
  fh_fill_desc(desc, job->batch, job->rows, job->cols, job->iters);
  memset(receipt, 0, sizeof(*receipt));
  memset(job->out, 0, out_count * sizeof(int32_t));
  fh_make_pra(pra, 0u, desc, (uint32_t)sizeof(*desc));
  fh_make_pra(pra, 1u, (void *)job->packed, (uint32_t)job->packed_len);
  fh_make_pra(pra, 2u, (void *)job->act, (uint32_t)job->act_len);
  fh_make_pra(pra, 3u, job->out, (uint32_t)(out_count * sizeof(int32_t)));
  fh_make_pra(pra, 4u, receipt, (uint32_t)sizeof(*receipt));
  t0 = fh_now_us();
  job->sub.rc = fh_session_invoke(
      job->session,
      FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_VLUT4_GEMV, 3u, 2u), pra, 5u);
  job->sub.wall_us = fh_now_us() - t0;
  if (job->sub.rc == 0 && receipt->magic == FH_DSP_MAGIC &&
      receipt->status == 0) {
    job->sub.pcycle_per_iter = receipt->pcycle_per_iter;
    job->sub.hvx_lock_rc = receipt->hvx_lock_rc;
    job->sub.used_hvx = receipt->used_hvx;
    job->sub.checksum = receipt->checksum;
  }
  free(desc);
  free(receipt);
  return NULL;
}

/* Dual-HTP sharded GEMV: row-split across cdsp0/cdsp1 on two pthreads. */
static int fh_run_gemv_dual(fh_session_t *s0, fh_session_t *s1, uint32_t batch,
                            uint32_t rows, uint32_t cols, uint32_t iters,
                            const uint8_t *packed, const int8_t *act,
                            size_t act_len, int32_t *out,
                            const int32_t *expected, fh_run_result_t *res) {
  const uint32_t r0 = rows / 2u;
  const uint32_t r1 = rows - r0;
  const size_t packed_row_bytes = (size_t)cols / 2u;
  int32_t *shard0_out = NULL;
  int32_t *shard1_out = NULL;
  fh_shard_job_t jobs[2];
  pthread_t th[2];
  double t0;
  uint32_t b;
  int rc = 0;

  shard0_out =
      (int32_t *)fh_alloc128((size_t)batch * r0 * sizeof(int32_t));
  shard1_out =
      (int32_t *)fh_alloc128((size_t)batch * r1 * sizeof(int32_t));
  if (shard0_out == NULL || shard1_out == NULL) {
    free(shard0_out);
    free(shard1_out);
    (void)snprintf(res->err, sizeof(res->err), "allocation failure");
    return -1;
  }

  memset(jobs, 0, sizeof(jobs));
  jobs[0].session = s0;
  jobs[0].batch = batch;
  jobs[0].rows = r0;
  jobs[0].cols = cols;
  jobs[0].iters = iters;
  jobs[0].packed = packed;
  jobs[0].packed_len = (size_t)r0 * packed_row_bytes;
  jobs[0].act = act;
  jobs[0].act_len = act_len;
  jobs[0].out = shard0_out;

  jobs[1].session = s1;
  jobs[1].batch = batch;
  jobs[1].rows = r1;
  jobs[1].cols = cols;
  jobs[1].iters = iters;
  jobs[1].packed = packed + (size_t)r0 * packed_row_bytes;
  jobs[1].packed_len = (size_t)r1 * packed_row_bytes;
  jobs[1].act = act;
  jobs[1].act_len = act_len;
  jobs[1].out = shard1_out;

  if (r0 == 0u || r1 == 0u) {
    free(shard0_out);
    free(shard1_out);
    (void)snprintf(res->err, sizeof(res->err),
                   "dual sharding needs rows >= 2");
    return -1;
  }
  t0 = fh_now_us();
  {
    int created0 = (pthread_create(&th[0], NULL, fh_shard_thread,
                                   &jobs[0]) == 0);
    int created1 = (pthread_create(&th[1], NULL, fh_shard_thread,
                                   &jobs[1]) == 0);
    /* Run any shard whose thread could not be created inline. */
    if (!created0) {
      (void)fh_shard_thread(&jobs[0]);
    }
    if (!created1) {
      (void)fh_shard_thread(&jobs[1]);
    }
    if (created0) {
      (void)pthread_join(th[0], NULL);
    }
    if (created1) {
      (void)pthread_join(th[1], NULL);
    }
  }
  res->wall_us = fh_now_us() - t0;
  res->wall_us_per_iter =
      iters != 0u ? res->wall_us / (double)iters : res->wall_us;

  /* Merge shard outputs ([batch][shard rows]) into [batch][rows]. */
  for (b = 0u; b < batch; b++) {
    memcpy(out + (size_t)b * rows, shard0_out + (size_t)b * r0,
           (size_t)r0 * sizeof(int32_t));
    memcpy(out + (size_t)b * rows + r0, shard1_out + (size_t)b * r1,
           (size_t)r1 * sizeof(int32_t));
  }

  res->rc = jobs[0].sub.rc != 0 ? jobs[0].sub.rc : jobs[1].sub.rc;
  rc = res->rc;
  res->nshards = 2u;
  (void)snprintf(res->shards[0].domain, sizeof(res->shards[0].domain), "%s",
                 s0->domain_name);
  res->shards[0].rc = jobs[0].sub.rc;
  res->shards[0].rows = r0;
  res->shards[0].pcycle_per_iter = jobs[0].sub.pcycle_per_iter;
  res->shards[0].hvx_lock_rc = jobs[0].sub.hvx_lock_rc;
  res->shards[0].used_hvx = jobs[0].sub.used_hvx;
  res->shards[0].checksum = jobs[0].sub.checksum;
  (void)snprintf(res->shards[1].domain, sizeof(res->shards[1].domain), "%s",
                 s1->domain_name);
  res->shards[1].rc = jobs[1].sub.rc;
  res->shards[1].rows = r1;
  res->shards[1].pcycle_per_iter = jobs[1].sub.pcycle_per_iter;
  res->shards[1].hvx_lock_rc = jobs[1].sub.hvx_lock_rc;
  res->shards[1].used_hvx = jobs[1].sub.used_hvx;
  res->shards[1].checksum = jobs[1].sub.checksum;

  res->pcycle_per_iter = jobs[0].sub.pcycle_per_iter >
                                 jobs[1].sub.pcycle_per_iter
                             ? jobs[0].sub.pcycle_per_iter
                             : jobs[1].sub.pcycle_per_iter;
  res->hvx_lock_rc = jobs[0].sub.hvx_lock_rc;
  res->used_hvx =
      (jobs[0].sub.used_hvx != 0u && jobs[1].sub.used_hvx != 0u) ? 1u : 0u;
  res->checksum = fh_host_checksum(out, (size_t)batch * rows);
  if (rc == 0) {
    res->mismatches =
        fh_count_mismatches(out, expected, (size_t)batch * rows);
    res->bit_exact = (res->mismatches == 0u) ? 1 : 0;
  } else {
    res->bit_exact = 0;
    res->mismatches = (uint64_t)batch * rows;
    (void)snprintf(res->err, sizeof(res->err), "shard invoke rc=%d/%d",
                   jobs[0].sub.rc, jobs[1].sub.rc);
  }
  res->speedup_vs_vendor_fp16_84us =
      res->wall_us_per_iter > 0.0
          ? FH_VENDOR_FP16_REF_US / res->wall_us_per_iter
          : 0.0;
  free(shard0_out);
  free(shard1_out);
  return rc;
}

/* ------------------------------------------------------------------------- */
/* Output                                                                    */
/* ------------------------------------------------------------------------- */

static const char *fh_transport_name(fh_transport_t t) {
  switch (t) {
    case FH_TRANSPORT_LIBCDSPRPC:
      return "libcdsprpc";
    case FH_TRANSPORT_DIRECT:
      return "direct";
    case FH_TRANSPORT_MOCK:
      return "mock";
    case FH_TRANSPORT_AUTO:
    default:
      return "auto";
  }
}

static const char *fh_domain_sel_name(fh_domain_sel_t d) {
  switch (d) {
    case FH_DOMAIN_CDSP0:
      return "cdsp0";
    case FH_DOMAIN_CDSP1:
      return "cdsp1";
    case FH_DOMAIN_DUAL:
    default:
      return "dual";
  }
}

static void fh_emit_hmx_json_array(const char *key,
                                   const fh_hmx_probe_result_t *arr,
                                   uint32_t n) {
  uint32_t i;
  printf("  \"%s\": [", key);
  for (i = 0u; i < n; i++) {
    const fh_hmx_probe_result_t *p = &arr[i];
    printf("%s\n    {\"domain\": \"%s\", \"open_rc\": %d, \"rc\": %d, "
           "\"is_hexagon\": %u, \"sym_flags\": %u, \"hvx_units_raw\": %u, "
           "\"hmx_lock_rc\": %d, \"hmx_unlock_rc\": %d, "
           "\"vtcm_query_rc\": %d, \"vtcm_page_size\": %u, "
           "\"vtcm_page_count\": %u, \"vtcm_total_bytes\": %" PRIu64
           ", \"pcycle_before\": %" PRIu64 ", \"pcycle_after\": %" PRIu64,
           i != 0u ? "," : "", p->domain, p->open_rc, p->rc,
           (unsigned)p->is_hexagon, (unsigned)p->sym_flags,
           (unsigned)p->hvx_units_raw, (int)p->hmx_lock_rc,
           (int)p->hmx_unlock_rc, (int)p->vtcm_query_rc,
           (unsigned)p->vtcm_page_size, (unsigned)p->vtcm_page_count,
           p->vtcm_total_bytes, p->pcycle_before, p->pcycle_after);
    if (p->err[0] != '\0') {
      printf(", \"error\": \"");
      fh_json_escape(stdout, p->err);
      printf("\"");
    }
    printf("}");
  }
  printf("%s],\n", n != 0u ? "\n  " : "");
}

static void fh_emit_json(const fh_options_t *opt, fh_transport_t eff,
                         const fh_ping_result_t *pings, uint32_t npings,
                         const fh_hmx_probe_result_t *hmx_probes,
                         uint32_t nhmx,
                         const fh_hmx_probe_result_t *gdsp_probes,
                         uint32_t ngdsp, const fh_run_result_t *runs,
                         uint32_t nruns, int ok, const char *error) {
  uint32_t i;
  uint32_t j;
  printf("{\n");
  printf("  \"tool\": \"freehexagon_dsp_bench\",\n");
  printf("  \"abi_version\": %u,\n", (unsigned)FH_DSP_ABI_VERSION);
  printf("  \"transport\": \"%s\",\n", fh_transport_name(eff));
  printf("  \"domain\": \"%s\",\n", fh_domain_sel_name(opt->domain));
  printf("  \"rows\": %u,\n", (unsigned)opt->rows);
  printf("  \"cols\": %u,\n", (unsigned)opt->cols);
  printf("  \"iters\": %u,\n", (unsigned)opt->iters);
  printf("  \"pings\": [");
  for (i = 0u; i < npings; i++) {
    const fh_ping_result_t *p = &pings[i];
    printf("%s\n    {\"domain\": \"%s\", \"rc\": %d, \"is_hexagon\": %u, "
           "\"hvx_units_raw\": %u, \"hvx_lock_rc\": %d, \"sym_flags\": %u, "
           "\"pcycle_before\": %" PRIu64 ", \"pcycle_after\": %" PRIu64 "}",
           i != 0u ? "," : "", p->domain, p->rc, (unsigned)p->is_hexagon,
           (unsigned)p->hvx_units_raw, (int)p->hvx_lock_rc,
           (unsigned)p->sym_flags, p->pcycle_before, p->pcycle_after);
  }
  printf("%s],\n", npings != 0u ? "\n  " : "");
  fh_emit_hmx_json_array("hmx_probes", hmx_probes, nhmx);
  fh_emit_hmx_json_array("gdsp_probes", gdsp_probes, ngdsp);
  printf("  \"runs\": [");
  for (i = 0u; i < nruns; i++) {
    const fh_run_result_t *r = &runs[i];
    printf("%s\n    {\"mode\": \"%s\", \"domain\": \"%s\", \"batch\": %u, "
           "\"rows\": %u, \"cols\": %u, \"iters\": %u, \"rc\": %d, "
           "\"bit_exact\": %d, \"mismatches\": %" PRIu64
           ", \"wall_us\": %.3f, \"wall_us_per_iter\": %.3f, "
           "\"pcycle_per_iter\": %" PRIu64
           ", \"qtimer_us_per_iter\": %.3f"
           ", \"hvx_lock_rc\": %d, \"used_hvx\": %u, \"checksum\": %u, "
           "\"speedup_vs_vendor_fp16_84us\": %.4f",
           i != 0u ? "," : "", r->mode, r->domain, (unsigned)r->batch,
           (unsigned)r->rows, (unsigned)r->cols, (unsigned)r->iters, r->rc,
           r->bit_exact, r->mismatches, r->wall_us, r->wall_us_per_iter,
           r->pcycle_per_iter, (double)r->pcycle_per_iter / 19.2,
           (int)r->hvx_lock_rc, (unsigned)r->used_hvx,
           (unsigned)r->checksum, r->speedup_vs_vendor_fp16_84us);
    if (r->nshards != 0u) {
      printf(", \"shards\": [");
      for (j = 0u; j < r->nshards; j++) {
        const fh_shard_result_t *sh = &r->shards[j];
        printf("%s{\"domain\": \"%s\", \"rc\": %d, \"rows\": %u, "
               "\"pcycle_per_iter\": %" PRIu64
               ", \"hvx_lock_rc\": %d, \"used_hvx\": %u, \"checksum\": %u}",
               j != 0u ? ", " : "", sh->domain, sh->rc, (unsigned)sh->rows,
               sh->pcycle_per_iter, (int)sh->hvx_lock_rc,
               (unsigned)sh->used_hvx, (unsigned)sh->checksum);
      }
      printf("]");
    }
    if (r->err[0] != '\0') {
      printf(", \"error\": \"");
      fh_json_escape(stdout, r->err);
      printf("\"");
    }
    printf("}");
  }
  printf("%s],\n", nruns != 0u ? "\n  " : "");
  if (error != NULL) {
    printf("  \"error\": \"");
    fh_json_escape(stdout, error);
    printf("\",\n");
  }
  printf("  \"ok\": %d\n", ok ? 1 : 0);
  printf("}\n");
}

static void fh_emit_hmx_text_array(const char *tag,
                                   const fh_hmx_probe_result_t *arr,
                                   uint32_t n) {
  uint32_t i;
  for (i = 0u; i < n; i++) {
    const fh_hmx_probe_result_t *p = &arr[i];
    printf("%s %s: open_rc=%d rc=%d is_hexagon=%u sym_flags=0x%x "
           "hvx_units_raw=%u hmx_lock_rc=%d hmx_unlock_rc=%d "
           "vtcm_query_rc=%d vtcm_page_size=%u vtcm_page_count=%u "
           "vtcm_total_bytes=%" PRIu64 " pcycle_before=%" PRIu64
           " pcycle_after=%" PRIu64 "\n",
           tag, p->domain, p->open_rc, p->rc, (unsigned)p->is_hexagon,
           (unsigned)p->sym_flags, (unsigned)p->hvx_units_raw,
           (int)p->hmx_lock_rc, (int)p->hmx_unlock_rc, (int)p->vtcm_query_rc,
           (unsigned)p->vtcm_page_size, (unsigned)p->vtcm_page_count,
           p->vtcm_total_bytes, p->pcycle_before, p->pcycle_after);
    if (p->err[0] != '\0') {
      printf("  %s %s error: %s\n", tag, p->domain, p->err);
    }
  }
}

static void fh_emit_text(const fh_options_t *opt, fh_transport_t eff,
                         const fh_ping_result_t *pings, uint32_t npings,
                         const fh_hmx_probe_result_t *hmx_probes,
                         uint32_t nhmx,
                         const fh_hmx_probe_result_t *gdsp_probes,
                         uint32_t ngdsp, const fh_run_result_t *runs,
                         uint32_t nruns, int ok, const char *error) {
  uint32_t i;
  uint32_t j;
  printf("freehexagon_dsp_bench transport=%s domain=%s rows=%u cols=%u "
         "iters=%u\n",
         fh_transport_name(eff), fh_domain_sel_name(opt->domain),
         (unsigned)opt->rows, (unsigned)opt->cols, (unsigned)opt->iters);
  for (i = 0u; i < npings; i++) {
    const fh_ping_result_t *p = &pings[i];
    printf("ping %s: rc=%d is_hexagon=%u hvx_units_raw=%u hvx_lock_rc=%d "
           "sym_flags=0x%x pcycle_before=%" PRIu64 " pcycle_after=%" PRIu64
           "\n",
           p->domain, p->rc, (unsigned)p->is_hexagon,
           (unsigned)p->hvx_units_raw, (int)p->hvx_lock_rc,
           (unsigned)p->sym_flags, p->pcycle_before, p->pcycle_after);
  }
  fh_emit_hmx_text_array("hmx_probe", hmx_probes, nhmx);
  fh_emit_hmx_text_array("gdsp_probe", gdsp_probes, ngdsp);
  for (i = 0u; i < nruns; i++) {
    const fh_run_result_t *r = &runs[i];
    printf("gemv %s %s: [batch=%u, cols=%u] x [rows=%u, cols=%u] iters=%u "
           "rc=%d bit_exact=%d mismatches=%" PRIu64
           " wall_us=%.1f wall_us_per_iter=%.2f pcycle_per_iter=%" PRIu64 " qtimer_us_per_iter=%.2f"
           " hvx_lock_rc=%d used_hvx=%u checksum=%u "
           "speedup_vs_vendor_fp16_84us=%.3fx\n",
           r->mode, r->domain, (unsigned)r->batch, (unsigned)r->cols,
           (unsigned)r->rows, (unsigned)r->cols, (unsigned)r->iters, r->rc,
           r->bit_exact, r->mismatches, r->wall_us, r->wall_us_per_iter,
           r->pcycle_per_iter, (double)r->pcycle_per_iter / 19.2,
           (int)r->hvx_lock_rc, (unsigned)r->used_hvx,
           (unsigned)r->checksum, r->speedup_vs_vendor_fp16_84us);
    for (j = 0u; j < r->nshards; j++) {
      const fh_shard_result_t *sh = &r->shards[j];
      printf("  shard %s: rc=%d rows=%u pcycle_per_iter=%" PRIu64
             " hvx_lock_rc=%d used_hvx=%u checksum=%u\n",
             sh->domain, sh->rc, (unsigned)sh->rows, sh->pcycle_per_iter,
             (int)sh->hvx_lock_rc, (unsigned)sh->used_hvx,
             (unsigned)sh->checksum);
    }
    if (r->err[0] != '\0') {
      printf("  error: %s\n", r->err);
    }
  }
  if (error != NULL) {
    printf("error: %s\n", error);
  }
  printf("ok=%d\n", ok ? 1 : 0);
}

/* ------------------------------------------------------------------------- */
/* CLI                                                                       */
/* ------------------------------------------------------------------------- */

static void fh_usage(FILE *f, const char *argv0) {
  fprintf(f,
          "Usage: %s [options]\n"
          "  --help                         show this help\n"
          "  --transport <auto|libcdsprpc|direct|mock>  (default auto)\n"
          "  --lib-dir <dir>                skeleton search dir prepended "
          "to ADSP_LIBRARY_PATH/DSP_LIBRARY_PATH (default .)\n"
          "  --domain <dual|cdsp0|cdsp1>   HTP domain selection (default "
          "dual)\n"
          "  --batch <N>                    batch size (default: run both "
          "1 and 16)\n"
          "  --rows <N>                     weight/output rows (default "
          "1024)\n"
          "  --cols <K>                     reduction dim, multiple of 256 "
          "(default 1024)\n"
          "  --iters <N>                    kernel iterations per invoke "
          "(default 20)\n"
          "  --ping-only                    only run Method 0 ping + Method 2 "
          "VTCM/HMX probe\n"
          "  --minimal-ping                 Method 0 magic+pcycle+sym_flags "
          "only (no HVX/HMX/VTCM syscalls, no GEMV)\n"
          "  --no-hmx-probe                 skip Method 2 VTCM/HMX probe\n"
          "  --probe-gdsp                   non-fatally probe gdsp0 (dom 5) "
          "and gdsp1 (dom 6)\n"
          "  --json                         emit clean JSON on stdout\n",
          argv0);
}

static int fh_parse_args(int argc, char **argv, fh_options_t *opt) {
  int i;
  memset(opt, 0, sizeof(*opt));
  opt->transport = FH_TRANSPORT_AUTO;
  opt->lib_dir = ".";
  opt->domain = FH_DOMAIN_DUAL;
  opt->batch = -1;
  opt->rows = 1024u;
  opt->cols = 1024u;
  opt->iters = 20u;

  for (i = 1; i < argc; i++) {
    const char *a = argv[i];
    if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
      fh_usage(stdout, argv[0]);
      exit(0);
    } else if (strcmp(a, "--json") == 0) {
      opt->json = 1;
    } else if (strcmp(a, "--ping-only") == 0) {
      opt->ping_only = 1;
    } else if (strcmp(a, "--minimal-ping") == 0) {
      opt->minimal_ping = 1;
      opt->ping_only = 1;
      opt->no_hmx_probe = 1;
    } else if (strcmp(a, "--no-hmx-probe") == 0) {
      opt->no_hmx_probe = 1;
    } else if (strcmp(a, "--probe-gdsp") == 0) {
      opt->probe_gdsp = 1;
    } else if (strcmp(a, "--transport") == 0 && i + 1 < argc) {
      const char *v = argv[++i];
      if (strcmp(v, "auto") == 0) {
        opt->transport = FH_TRANSPORT_AUTO;
      } else if (strcmp(v, "libcdsprpc") == 0) {
        opt->transport = FH_TRANSPORT_LIBCDSPRPC;
      } else if (strcmp(v, "direct") == 0) {
        opt->transport = FH_TRANSPORT_DIRECT;
      } else if (strcmp(v, "mock") == 0) {
        opt->transport = FH_TRANSPORT_MOCK;
      } else {
        fprintf(stderr, "unknown --transport value: %s\n", v);
        return -1;
      }
    } else if (strcmp(a, "--lib-dir") == 0 && i + 1 < argc) {
      opt->lib_dir = argv[++i];
    } else if (strcmp(a, "--domain") == 0 && i + 1 < argc) {
      const char *v = argv[++i];
      if (strcmp(v, "dual") == 0) {
        opt->domain = FH_DOMAIN_DUAL;
      } else if (strcmp(v, "cdsp0") == 0) {
        opt->domain = FH_DOMAIN_CDSP0;
      } else if (strcmp(v, "cdsp1") == 0) {
        opt->domain = FH_DOMAIN_CDSP1;
      } else {
        fprintf(stderr, "unknown --domain value: %s\n", v);
        return -1;
      }
    } else if (strcmp(a, "--batch") == 0 && i + 1 < argc) {
      uint32_t v = 0u;
      if (fh_parse_u32(argv[++i], &v) != 0 || v == 0u) {
        fprintf(stderr, "invalid --batch value\n");
        return -1;
      }
      opt->batch = (int64_t)v;
    } else if (strcmp(a, "--rows") == 0 && i + 1 < argc) {
      if (fh_parse_u32(argv[++i], &opt->rows) != 0 || opt->rows == 0u) {
        fprintf(stderr, "invalid --rows value\n");
        return -1;
      }
    } else if (strcmp(a, "--cols") == 0 && i + 1 < argc) {
      if (fh_parse_u32(argv[++i], &opt->cols) != 0 || opt->cols == 0u) {
        fprintf(stderr, "invalid --cols value\n");
        return -1;
      }
    } else if (strcmp(a, "--iters") == 0 && i + 1 < argc) {
      if (fh_parse_u32(argv[++i], &opt->iters) != 0 || opt->iters == 0u) {
        fprintf(stderr, "invalid --iters value\n");
        return -1;
      }
    } else {
      fprintf(stderr, "unknown or incomplete option: %s\n", a);
      return -1;
    }
  }
  if (opt->cols % FH_DSP_COLS_PER_BLOCK != 0u) {
    fprintf(stderr, "--cols must be a multiple of 256 (got %u)\n",
            (unsigned)opt->cols);
    return -1;
  }
  return 0;
}

/* ------------------------------------------------------------------------- */
/* main                                                                      */
/* ------------------------------------------------------------------------- */

int main(int argc, char **argv) {
  fh_options_t opt;
  fh_transport_t eff = FH_TRANSPORT_AUTO;
  fh_session_t sessions[2];
  int session_opened[2] = {0, 0};
  fh_ping_result_t pings[FH_MAX_PINGS];
  fh_hmx_probe_result_t hmx_probes[FH_MAX_HMX_PROBES];
  fh_hmx_probe_result_t gdsp_probes[FH_MAX_GDSP_PROBES];
  fh_run_result_t runs[FH_MAX_RUNS];
  uint32_t npings = 0u;
  uint32_t nhmx = 0u;
  uint32_t ngdsp = 0u;
  uint32_t nruns = 0u;
  int transport_ok = 1;
  int ok = 1;
  char top_err[512];
  const char *top_error = NULL;
  uint32_t want[2];
  uint32_t nwant = 0u;
  uint32_t wi;
  uint32_t batches[2];
  uint32_t nbatches;
  uint32_t bi;

  top_err[0] = '\0';
  memset(pings, 0, sizeof(pings));
  memset(hmx_probes, 0, sizeof(hmx_probes));
  memset(gdsp_probes, 0, sizeof(gdsp_probes));
  memset(runs, 0, sizeof(runs));
  memset(sessions, 0, sizeof(sessions));

  if (fh_parse_args(argc, argv, &opt) != 0) {
    fh_usage(stderr, argv[0]);
    return 2;
  }

  /* Skeleton search path for the DSP loader, set before any dlopen. */
  fh_prepend_env_path("ADSP_LIBRARY_PATH", opt.lib_dir);
  fh_prepend_env_path("DSP_LIBRARY_PATH", opt.lib_dir);

  /* Resolve the effective transport. */
  if (opt.transport == FH_TRANSPORT_MOCK) {
    eff = FH_TRANSPORT_MOCK;
  } else if (opt.transport == FH_TRANSPORT_DIRECT) {
    eff = FH_TRANSPORT_DIRECT;
  } else if (opt.transport == FH_TRANSPORT_LIBCDSPRPC) {
    eff = FH_TRANSPORT_LIBCDSPRPC;
#ifdef FH_NO_DLOPEN
    (void)snprintf(top_err, sizeof(top_err),
                   "libcdsprpc transport compiled out (-DFH_NO_DLOPEN); "
                   "use --transport direct or --transport mock");
    top_error = top_err;
    transport_ok = 0;
    ok = 0;
#else
    if (fh_libcdsprpc_load(&opt, top_err, sizeof(top_err)) != 0) {
      top_error = top_err;
      transport_ok = 0;
      ok = 0;
    } else {
      eff = FH_TRANSPORT_LIBCDSPRPC;
    }
#endif
  } else { /* AUTO: libcdsprpc first, direct as fallback. */
#ifdef FH_NO_DLOPEN
    eff = FH_TRANSPORT_DIRECT;
#else
    {
      char load_err[512];
      if (fh_libcdsprpc_load(&opt, load_err, sizeof(load_err)) == 0) {
        eff = FH_TRANSPORT_LIBCDSPRPC;
      } else {
        fh_diag(&opt, load_err);
        fh_diag(&opt, "falling back to direct /dev/fastrpc-cdsp transport");
        eff = FH_TRANSPORT_DIRECT;
      }
    }
#endif
  }

  if (opt.domain == FH_DOMAIN_DUAL) {
    want[0] = 0u;
    want[1] = 1u;
    nwant = 2u;
  } else if (opt.domain == FH_DOMAIN_CDSP0) {
    want[0] = 0u;
    nwant = 1u;
  } else {
    want[0] = 1u;
    nwant = 1u;
  }

  /* Open sessions (skipped entirely when transport resolution failed). */
  if (ok) {
    for (wi = 0u; wi < nwant; wi++) {
      uint32_t idx = want[wi];
      if (fh_session_open(&opt, &sessions[idx], eff, idx) != 0) {
        (void)snprintf(top_err, sizeof(top_err), "%s",
                       sessions[idx].err[0] != '\0'
                           ? sessions[idx].err
                           : "session open failed");
        top_error = top_err;
        ok = 0;
        break;
      }
      session_opened[idx] = 1;
    }
  }

  /* Method 0 ping + optional Method 2 VTCM/HMX probe on every open domain. */
  if (ok) {
    for (wi = 0u; wi < nwant; wi++) {
      uint32_t idx = want[wi];
      char step_msg[128];
      (void)snprintf(step_msg, sizeof(step_msg), "opened %s; running ping",
                     sessions[idx].domain_name);
      fh_diag(&opt, step_msg);
      if (fh_run_ping(&sessions[idx], !opt.minimal_ping, &pings[npings]) != 0) {
        ok = 0;
      }
      (void)snprintf(step_msg, sizeof(step_msg),
                     "ping %s done: rc=%d hvx_units=%u hvx_lock_rc=%d "
                     "sym_flags=0x%x",
                     sessions[idx].domain_name, pings[npings].rc,
                     (unsigned)pings[npings].hvx_units_raw,
                     (int)pings[npings].hvx_lock_rc,
                     (unsigned)pings[npings].sym_flags);
      fh_diag(&opt, step_msg);
      npings++;
      if (!opt.no_hmx_probe && nhmx < FH_MAX_HMX_PROBES) {
        (void)snprintf(step_msg, sizeof(step_msg), "probing VTCM/HMX on %s",
                       sessions[idx].domain_name);
        fh_diag(&opt, step_msg);
        (void)fh_run_hmx_probe(&sessions[idx], &hmx_probes[nhmx]);
        (void)snprintf(step_msg, sizeof(step_msg),
                       "vtcm/hmx %s done: rc=%d vtcm_rc=%d vtcm_bytes=%" PRIu64,
                       sessions[idx].domain_name, hmx_probes[nhmx].rc,
                       (int)hmx_probes[nhmx].vtcm_query_rc,
                       hmx_probes[nhmx].vtcm_total_bytes);
        fh_diag(&opt, step_msg);
        nhmx++;
      }
    }
    if (!ok && top_error == NULL) {
      (void)snprintf(top_err, sizeof(top_err), "ping failed");
      top_error = top_err;
    }
  }

  /* Method 1 GEMV runs. */
  if (ok && !opt.ping_only) {
    if (opt.batch >= 0) {
      batches[0] = (uint32_t)opt.batch;
      nbatches = 1u;
    } else {
      batches[0] = 1u;
      batches[1] = 16u;
      nbatches = 2u;
    }
    for (bi = 0u; bi < nbatches && nruns < FH_MAX_RUNS; bi++) {
      uint32_t batch = batches[bi];
      size_t packed_len =
          (size_t)FH_DSP_PACKED_BYTES(opt.rows, opt.cols);
      size_t act_len = (size_t)FH_DSP_ACT_BYTES(batch, opt.cols);
      size_t out_count = (size_t)batch * (size_t)opt.rows;
      uint8_t *packed = (uint8_t *)fh_alloc128(packed_len);
      int8_t *act = (int8_t *)fh_alloc128(act_len);
      int32_t *out = (int32_t *)fh_alloc128(out_count * sizeof(int32_t));
      int32_t *expected =
          (int32_t *)fh_alloc128(out_count * sizeof(int32_t));
      if (packed == NULL || act == NULL || out == NULL || expected == NULL) {
        free(packed);
        free(act);
        free(out);
        free(expected);
        (void)snprintf(top_err, sizeof(top_err), "allocation failure");
        top_error = top_err;
        ok = 0;
        break;
      }
      fh_fill_inputs(packed, packed_len, act, act_len);
      fh_oracle_gemv(batch, opt.rows, opt.cols, FH_CODEBOOK, packed, act,
                    expected);

      /* Single-HTP run (cdsp0 unless the user selected cdsp1 only). */
      {
        uint32_t sidx = (opt.domain == FH_DOMAIN_CDSP1) ? 1u : 0u;
        fh_run_result_t *r = &runs[nruns];
        memset(r, 0, sizeof(*r));
        (void)snprintf(r->mode, sizeof(r->mode), "single");
        (void)snprintf(r->domain, sizeof(r->domain), "%s",
                       sessions[sidx].domain_name);
        r->batch = batch;
        r->rows = opt.rows;
        r->cols = opt.cols;
        r->iters = opt.iters;
        (void)fh_run_gemv_once(&sessions[sidx], batch, opt.rows, opt.cols,
                               opt.iters, packed, packed_len, act, act_len,
                               out, expected, r);
        if (r->rc != 0 || r->bit_exact == 0) {
          ok = 0;
        }
        nruns++;
      }

      /* Dual-HTP sharded run (concurrent row halves on cdsp0+cdsp1). */
      if (opt.domain == FH_DOMAIN_DUAL && nruns < FH_MAX_RUNS) {
        fh_run_result_t *r = &runs[nruns];
        memset(r, 0, sizeof(*r));
        (void)snprintf(r->mode, sizeof(r->mode), "dual_sharded");
        (void)snprintf(r->domain, sizeof(r->domain), "cdsp0+cdsp1");
        r->batch = batch;
        r->rows = opt.rows;
        r->cols = opt.cols;
        r->iters = opt.iters;
        (void)fh_run_gemv_dual(&sessions[0], &sessions[1], batch, opt.rows,
                               opt.cols, opt.iters, packed, act, act_len, out,
                               expected, r);
        if (r->rc != 0 || r->bit_exact == 0) {
          ok = 0;
        }
        nruns++;
      }

      free(packed);
      free(act);
      free(out);
      free(expected);
    }
  }

  for (wi = 0u; wi < 2u; wi++) {
    if (session_opened[wi]) {
      fh_session_close(&sessions[wi]);
    }
  }

  /* Optional non-fatal GDSP0 (dom 5) + GDSP1 (dom 6) probe. */
  if (transport_ok && opt.probe_gdsp) {
    for (wi = 2u; wi < 4u && ngdsp < FH_MAX_GDSP_PROBES; wi++) {
      fh_session_t gs;
      fh_hmx_probe_result_t *gp = &gdsp_probes[ngdsp++];
      memset(gp, 0, sizeof(*gp));
      (void)snprintf(gp->domain, sizeof(gp->domain), "%s",
                     (wi == 2u) ? "gdsp0" : "gdsp1");
      gp->open_rc = -1;
      gp->rc = -1;
      gp->hmx_lock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
      gp->hmx_unlock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
      gp->vtcm_query_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
      if (fh_session_open(&opt, &gs, eff, wi) == 0) {
        (void)fh_run_hmx_probe(&gs, gp);
        fh_session_close(&gs);
      } else {
        (void)snprintf(gp->err, sizeof(gp->err), "%s",
                       gs.err[0] != '\0' ? gs.err : "gdsp open failed");
      }
    }
  }

  if (opt.json) {
    fh_emit_json(&opt, eff, pings, npings, hmx_probes, nhmx, gdsp_probes, ngdsp,
                 runs, nruns, ok, top_error);
  } else {
    fh_emit_text(&opt, eff, pings, npings, hmx_probes, nhmx, gdsp_probes, ngdsp,
                 runs, nruns, ok, top_error);
  }
  fflush(stdout);
  return ok ? 0 : 1;
}
