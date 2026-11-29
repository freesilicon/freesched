/*
 * freehexagon_fastrpc - clean-room Linux FastRPC userspace transport.
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Implements the mainline Linux FastRPC UAPI client side declared in
 * freehexagon_fastrpc.h: capability probing, protection-domain
 * attach with explicit signed-PD degradation, DMA-BUF mapping with
 * legacy-ioctl fallbacks, and generic invokes. No DSP-side module
 * ships here, so VLUT execution on this backend is either refused
 * or, when explicitly enabled, run on the verified host engine and
 * counted as a host fallback - never reported as on-DSP work.
 */
#define _POSIX_C_SOURCE 200809L

#include "freehexagon_fastrpc.h"
#include "freehexagon_vlut.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define FH_FR_MAX_MAPPINGS 128u
#define FH_FR_EINTR_RETRIES 4

struct fh_fastrpc_backend {
  pthread_mutex_t lock; /* recursive; guards everything below */
  fh_fastrpc_config_t cfg; /* resolved (defaults filled in) */
  int fds[FH_HTP_COUNT]; /* -1 when the HTP is not attached */
  fh_fastrpc_probe_report_t report;
  fh_fastrpc_stats_t stats;
  fh_fastrpc_mapping_t mappings[FH_FR_MAX_MAPPINGS];
  uint32_t nmappings;
  fh_session_t *session; /* attached session for degradation sync */
  int has_remote_handle; /* no DSP module ships: always 0 */
  uint32_t remote_handle;
};

/* ---------- syscall wrappers (stats updates need caller locking) ---------- */
static int sys_open(const fh_fastrpc_syscalls_t *sc, const char *path, int flags) {
  if (sc) {
    if (sc->open_fn) return sc->open_fn(sc->user_data, path, flags);
    errno = ENOSYS;
    return -1;
  }
#ifdef __linux__
  return open(path, flags);
#else
  (void)path;
  (void)flags;
  errno = ENOSYS;
  return -1;
#endif
}

static int sys_close(const fh_fastrpc_syscalls_t *sc, int fd) {
  if (sc) {
    if (sc->close_fn) return sc->close_fn(sc->user_data, fd);
    errno = ENOSYS;
    return -1;
  }
#ifdef __linux__
  return close(fd);
#else
  (void)fd;
  errno = ENOSYS;
  return -1;
#endif
}

static int sys_ioctl(const fh_fastrpc_syscalls_t *sc, int fd, unsigned long request,
                     void *arg, fh_fastrpc_stats_t *stats) {
  int retries = 0;
  for (;;) {
    int rc;
    if (sc) {
      if (sc->ioctl_fn) {
        rc = sc->ioctl_fn(sc->user_data, fd, request, arg);
      } else {
        errno = ENOSYS;
        rc = -1;
      }
    } else {
#ifdef __linux__
      rc = ioctl(fd, request, arg);
#else
      (void)fd;
      (void)request;
      (void)arg;
      errno = ENOSYS;
      rc = -1;
#endif
    }
    int saved = errno;
    if (stats) {
      stats->ioctl_calls++;
      if (rc < 0) stats->ioctl_errors++;
    }
    if (rc >= 0) return rc;
    if (saved == EINTR && retries < FH_FR_EINTR_RETRIES) {
      retries++;
      continue;
    }
    errno = saved;
    return -1;
  }
}

static fs_status_t errno_to_status(int e) {
  switch (e) {
    case 0: return FS_OK;
    case EINVAL: return FS_ERR_INVALID_ARG;
    case ENOMEM: return FS_ERR_NO_MEMORY;
    case EBUSY: return FS_ERR_BUSY;
    case EIO: return FS_ERR_IO;
    case ETIMEDOUT: return FS_ERR_TIMEOUT;
    case ENOENT:
    case ENODEV:
    case ENOSYS:
    case ENOTTY:
    case EPERM:
    case EACCES: return FS_ERR_DEVICE;
    default: return FS_ERR_IOCTL;
  }
}

static const char *errno_name(int e) {
  switch (e) {
    case EPERM: return "EPERM";
    case EACCES: return "EACCES";
    case ENOTTY: return "ENOTTY";
    case EINVAL: return "EINVAL";
    case ENOENT: return "ENOENT";
    case ENODEV: return "ENODEV";
    case ENOMEM: return "ENOMEM";
    case EFAULT: return "EFAULT";
    case ENOSYS: return "ENOSYS";
    case EIO: return "EIO";
    case EBUSY: return "EBUSY";
    case EINTR: return "EINTR";
    default: return "ERRNO";
  }
}

static void set_diag(char *dst, size_t dst_size, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  (void)vsnprintf(dst, dst_size, fmt, ap);
  va_end(ap);
}

/* ---------- configuration ---------- */
fh_fastrpc_config_t fh_fastrpc_config_default(void) {
  fh_fastrpc_config_t c;
  memset(&c, 0, sizeof(c));
  c.struct_size = (uint32_t)sizeof(c);
  c.device_paths[FH_HTP_CDSP0] = FH_FASTRPC_DEVICE_CDSP0;
  c.device_paths[FH_HTP_CDSP1] = FH_FASTRPC_DEVICE_CDSP1;
  c.enable_mask = 0u;
  c.pd_policy = FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED;
  c.allow_vlut_host_fallback = 0;
  c.prefer_invoke2 = 1;
  c.syscalls = NULL;
  return c;
}

static fh_fastrpc_config_t resolve_config(const fh_fastrpc_config_t *cfg) {
  fh_fastrpc_config_t c = cfg ? *cfg : fh_fastrpc_config_default();
  if (c.struct_size == 0u) c.struct_size = (uint32_t)sizeof(c);
  if (!c.device_paths[FH_HTP_CDSP0]) c.device_paths[FH_HTP_CDSP0] = FH_FASTRPC_DEVICE_CDSP0;
  if (!c.device_paths[FH_HTP_CDSP1]) c.device_paths[FH_HTP_CDSP1] = FH_FASTRPC_DEVICE_CDSP1;
  return c;
}

static int config_valid(const fh_fastrpc_config_t *c) {
  if (c->enable_mask & ~((1u << FH_HTP_COUNT) - 1u)) return 0;
  if (c->pd_policy != FH_PD_POLICY_UNSIGNED_ONLY &&
      c->pd_policy != FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED &&
      c->pd_policy != FH_PD_POLICY_SIGNED_ONLY)
    return 0;
  return 1;
}

static uint32_t htp_domain(fh_htp_id_t htp) {
  return htp == FH_HTP_CDSP1 ? FH_FASTRPC_DOMAIN_CDSP1 : FH_FASTRPC_DOMAIN_CDSP0;
}

static int htp_enabled(const fh_fastrpc_config_t *c, uint32_t htp) {
  return (c->enable_mask == 0u || (c->enable_mask & (1u << htp))) ? 1 : 0;
}

static uint32_t enabled_count(const fh_fastrpc_config_t *c) {
  uint32_t n = 0u;
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++)
    if (htp_enabled(c, i)) n++;
  return n;
}

/* ---------- per-HTP probe + PD attach ---------- */
static int try_init_create(const fh_fastrpc_syscalls_t *sc, int fd,
                           fh_fastrpc_stats_t *stats, int *out_errno) {
  fh_fastrpc_init_create_t req;
  memset(&req, 0, sizeof(req));
  req.filelen = 0u;
  req.filefd = -1;
  req.attrs = FH_FASTRPC_MODE_UNSIGNED_MODULE;
  req.siglen = 0u;
  req.file = 0u;
  int rc = sys_ioctl(sc, fd, FH_FASTRPC_IOCTL_INIT_CREATE, &req, stats);
  *out_errno = (rc < 0) ? errno : 0;
  return rc;
}

static int try_init_attach(const fh_fastrpc_syscalls_t *sc, int fd,
                           fh_fastrpc_stats_t *stats, int *out_errno) {
  int rc = sys_ioctl(sc, fd, FH_FASTRPC_IOCTL_INIT_ATTACH, NULL, stats);
  *out_errno = (rc < 0) ? errno : 0;
  return rc;
}

static void attach_signed_fallback(const fh_fastrpc_syscalls_t *sc, int fd,
                                   fh_fastrpc_stats_t *stats, int cause_errno,
                                   fh_fastrpc_htp_probe_t *p) {
  int e = 0;
  if (try_init_attach(sc, fd, stats, &e) >= 0) {
    p->attached = 1;
    p->effective_pd = FH_PD_SIGNED;
    p->signed_pd_fallback = 1;
    p->attach_errno = 0;
    set_diag(p->diag, sizeof(p->diag),
             "unsigned PD refused (%s); degraded to SIGNED_PD via INIT_ATTACH",
             errno_name(cause_errno));
  } else {
    p->attach_errno = e;
    set_diag(p->diag, sizeof(p->diag),
             "unsigned PD refused (%s); SIGNED_PD attach failed (%s)",
             errno_name(cause_errno), errno_name(e));
  }
}

static void probe_one(const fh_fastrpc_config_t *cfg, fh_htp_id_t htp,
                      fh_fastrpc_stats_t *stats, int *keep_fd,
                      fh_fastrpc_htp_probe_t *p) {
  const fh_fastrpc_syscalls_t *sc = cfg->syscalls;
  memset(p, 0, sizeof(*p));
  p->effective_pd = FH_PD_UNSIGNED;
  if (keep_fd) *keep_fd = -1;
  const char *path = cfg->device_paths[htp];
  set_diag(p->device_path, sizeof(p->device_path), "%s", path);
  int fd = sys_open(sc, path, O_RDWR);
  if (fd < 0 && errno == ENOENT && htp == FH_HTP_CDSP0 &&
      strcmp(path, FH_FASTRPC_DEVICE_CDSP0) == 0) {
    path = FH_FASTRPC_DEVICE_CDSP0_ALT;
    fd = sys_open(sc, path, O_RDWR);
    if (fd >= 0) set_diag(p->device_path, sizeof(p->device_path), "%s", path);
  }
  if (fd < 0) {
    p->open_errno = errno;
    set_diag(p->diag, sizeof(p->diag), "open %s failed (%s)", p->device_path,
             errno_name(p->open_errno));
    return;
  }
  p->opened = 1;

  /* Capability queries; stop at the first failure (ENOTTY on kernels
   * without the get-info ioctl) and treat the values as unknown. */
  static const fh_fastrpc_attr_id_t wanted[] = {
      FH_FASTRPC_ATTR_DOMAIN_SUPPORT, FH_FASTRPC_ATTR_UNSIGNED_PD_SUPPORT,
      FH_FASTRPC_ATTR_HVX_SUPPORT_128B, FH_FASTRPC_ATTR_VTCM_PAGE,
      FH_FASTRPC_ATTR_VTCM_COUNT, FH_FASTRPC_ATTR_ARCH_VER};
  p->getinfo_rc = 0;
  for (size_t i = 0; i < sizeof(wanted) / sizeof(wanted[0]); i++) {
    fh_fastrpc_capability_t cap;
    memset(&cap, 0, sizeof(cap));
    cap.domain = htp_domain(htp);
    cap.attribute_id = (uint32_t)wanted[i];
    if (sys_ioctl(sc, fd, FH_FASTRPC_IOCTL_GET_DSP_INFO, &cap, stats) < 0) {
      p->getinfo_rc = -1;
      p->getinfo_errno = errno;
      break;
    }
    switch (wanted[i]) {
      case FH_FASTRPC_ATTR_DOMAIN_SUPPORT: p->domain_support = cap.capability; break;
      case FH_FASTRPC_ATTR_UNSIGNED_PD_SUPPORT:
        p->unsigned_pd_supported = cap.capability;
        break;
      case FH_FASTRPC_ATTR_HVX_SUPPORT_128B: p->hvx_128b_units = cap.capability; break;
      case FH_FASTRPC_ATTR_VTCM_PAGE: p->vtcm_page_bytes = cap.capability; break;
      case FH_FASTRPC_ATTR_VTCM_COUNT: p->vtcm_count = cap.capability; break;
      case FH_FASTRPC_ATTR_ARCH_VER: p->arch_ver = cap.capability; break;
      default: break;
    }
  }
  int getinfo_ok = (p->getinfo_rc == 0) ? 1 : 0;
  int unsigned_known_unsupported =
      (getinfo_ok && p->unsigned_pd_supported == 0u) ? 1 : 0;

  if (cfg->pd_policy == FH_PD_POLICY_SIGNED_ONLY) {
    int e = 0;
    if (try_init_attach(sc, fd, stats, &e) >= 0) {
      p->attached = 1;
      p->effective_pd = FH_PD_SIGNED;
      set_diag(p->diag, sizeof(p->diag), "attached SIGNED_PD via INIT_ATTACH");
    } else {
      p->attach_errno = e;
      set_diag(p->diag, sizeof(p->diag), "SIGNED_PD attach failed (%s)",
               errno_name(e));
    }
  } else if (cfg->pd_policy == FH_PD_POLICY_UNSIGNED_ONLY) {
    if (unsigned_known_unsupported) {
      p->attach_errno = EPERM;
      set_diag(p->diag, sizeof(p->diag),
               "unsigned PD not supported; unsigned-only policy fails closed");
    } else {
      int e = 0;
      if (try_init_create(sc, fd, stats, &e) >= 0) {
        p->attached = 1;
        p->effective_pd = FH_PD_UNSIGNED;
        set_diag(p->diag, sizeof(p->diag), "attached UNSIGNED_PD via INIT_CREATE");
      } else if ((e == ENOTTY || e == EINVAL) && getinfo_ok &&
                 p->unsigned_pd_supported == 1u) {
        int e2 = 0;
        if (try_init_attach(sc, fd, stats, &e2) >= 0) {
          p->attached = 1;
          p->effective_pd = FH_PD_UNSIGNED;
          set_diag(p->diag, sizeof(p->diag),
                   "attached UNSIGNED_PD via INIT_ATTACH (INIT_CREATE %s)",
                   errno_name(e));
        } else {
          p->attach_errno = e2;
          set_diag(p->diag, sizeof(p->diag), "unsigned PD attach failed (%s)",
                   errno_name(e2));
        }
      } else {
        p->attach_errno = e;
        set_diag(p->diag, sizeof(p->diag), "unsigned PD attach failed (%s)",
                 errno_name(e));
      }
    }
  } else { /* FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED */
    if (unsigned_known_unsupported) {
      attach_signed_fallback(sc, fd, stats, EPERM, p);
    } else {
      int e = 0;
      if (try_init_create(sc, fd, stats, &e) >= 0) {
        p->attached = 1;
        p->effective_pd = FH_PD_UNSIGNED;
        set_diag(p->diag, sizeof(p->diag), "attached UNSIGNED_PD via INIT_CREATE");
      } else if (e == EPERM || e == EACCES || e == ENOTTY || e == EINVAL) {
        attach_signed_fallback(sc, fd, stats, e, p);
      } else {
        p->attach_errno = e;
        set_diag(p->diag, sizeof(p->diag), "unsigned PD attach failed (%s)",
                 errno_name(e));
      }
    }
  }

  if (keep_fd && p->attached) {
    *keep_fd = fd;
  } else {
    (void)sys_close(sc, fd);
  }
}

static void finish_report(const fh_fastrpc_config_t *cfg,
                          fh_fastrpc_probe_report_t *rep) {
  rep->struct_size = (uint32_t)sizeof(*rep);
  rep->online_htp_mask = 0u;
  rep->signed_pd_degraded = 0;
  uint32_t online = 0u;
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    if (rep->htps[i].attached) {
      rep->online_htp_mask |= (1u << i);
      online++;
    }
    if (rep->htps[i].signed_pd_fallback) rep->signed_pd_degraded = 1;
  }
  rep->single_htp_degraded = (enabled_count(cfg) == FH_HTP_COUNT && online == 1u) ? 1 : 0;
}

fs_status_t fh_fastrpc_probe(const fh_fastrpc_config_t *cfg,
                             fh_fastrpc_probe_report_t *out) {
  if (!out) return FS_ERR_INVALID_ARG;
  fh_fastrpc_config_t c = resolve_config(cfg);
  if (!config_valid(&c)) return FS_ERR_INVALID_ARG;
  fh_fastrpc_probe_report_t rep;
  memset(&rep, 0, sizeof(rep));
  fh_fastrpc_stats_t scratch;
  memset(&scratch, 0, sizeof(scratch));
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    if (!htp_enabled(&c, i)) {
      set_diag(rep.htps[i].diag, sizeof(rep.htps[i].diag), "disabled by enable_mask");
      set_diag(rep.htps[i].device_path, sizeof(rep.htps[i].device_path), "%s",
               c.device_paths[i]);
      continue;
    }
    probe_one(&c, (fh_htp_id_t)i, &scratch, NULL, &rep.htps[i]);
  }
  finish_report(&c, &rep);
  *out = rep;
  return FS_OK;
}

/* ---------- backend lifecycle ---------- */
static void raw_unmap_one(fh_fastrpc_backend_t *be, const fh_fastrpc_mapping_t *m) {
  int fd = be->fds[m->htp];
  if (fd < 0) return;
  if (m->used_legacy_mmap) {
    fh_fastrpc_req_munmap_t req;
    memset(&req, 0, sizeof(req));
    req.vaddrout = m->dsp_vaddr;
    req.size = (uint64_t)m->size;
    (void)sys_ioctl(be->cfg.syscalls, fd, FH_FASTRPC_IOCTL_MUNMAP, &req, &be->stats);
  } else {
    fh_fastrpc_mem_unmap_t req;
    memset(&req, 0, sizeof(req));
    req.version = 0;
    req.fd = m->dmabuf_fd;
    req.vaddr = m->dsp_vaddr;
    req.length = (uint64_t)m->size;
    (void)sys_ioctl(be->cfg.syscalls, fd, FH_FASTRPC_IOCTL_MEM_UNMAP, &req,
                    &be->stats);
  }
}

fs_status_t fh_fastrpc_backend_create(const fh_fastrpc_config_t *cfg,
                                      fh_fastrpc_backend_t **out) {
  if (!out) return FS_ERR_INVALID_ARG;
  *out = NULL;
  fh_fastrpc_config_t c = resolve_config(cfg);
  if (!config_valid(&c)) return FS_ERR_INVALID_ARG;
  fh_fastrpc_backend_t *be = (fh_fastrpc_backend_t *)calloc(1u, sizeof(*be));
  if (!be) return FS_ERR_NO_MEMORY;
  {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    if (pthread_mutex_init(&be->lock, &attr) != 0) {
      pthread_mutexattr_destroy(&attr);
      free(be);
      return FS_ERR_NO_MEMORY;
    }
    pthread_mutexattr_destroy(&attr);
  }
  be->cfg = c;
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) be->fds[i] = -1;
  be->stats.struct_size = (uint32_t)sizeof(be->stats);
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    if (!htp_enabled(&c, i)) {
      set_diag(be->report.htps[i].diag, sizeof(be->report.htps[i].diag),
               "disabled by enable_mask");
      set_diag(be->report.htps[i].device_path,
               sizeof(be->report.htps[i].device_path), "%s", c.device_paths[i]);
      continue;
    }
    probe_one(&c, (fh_htp_id_t)i, &be->stats, &be->fds[i], &be->report.htps[i]);
  }
  finish_report(&c, &be->report);
  if (be->report.online_htp_mask == 0u) {
    /* Fail closed: probe_one already closed every unattached fd. */
    pthread_mutex_destroy(&be->lock);
    free(be);
    return FS_ERR_DEVICE;
  }
  *out = be;
  return FS_OK;
}

void fh_fastrpc_backend_destroy(fh_fastrpc_backend_t *be) {
  if (!be) return;
  while (be->nmappings > 0u) {
    be->nmappings--;
    fh_fastrpc_mapping_t m = be->mappings[be->nmappings];
    be->stats.mem_unmap_calls++;
    raw_unmap_one(be, &m);
  }
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    if (be->fds[i] >= 0) {
      (void)sys_close(be->cfg.syscalls, be->fds[i]);
      be->fds[i] = -1;
    }
  }
  pthread_mutex_destroy(&be->lock);
  free(be);
}

fs_status_t fh_fastrpc_backend_report(const fh_fastrpc_backend_t *be,
                                      fh_fastrpc_probe_report_t *out) {
  if (!be || !out) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock((pthread_mutex_t *)&be->lock);
  *out = be->report;
  pthread_mutex_unlock((pthread_mutex_t *)&be->lock);
  return FS_OK;
}

fs_status_t fh_fastrpc_backend_stats(const fh_fastrpc_backend_t *be,
                                     fh_fastrpc_stats_t *out) {
  if (!be || !out) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock((pthread_mutex_t *)&be->lock);
  *out = be->stats;
  out->struct_size = (uint32_t)sizeof(*out);
  out->active_mappings = be->nmappings;
  pthread_mutex_unlock((pthread_mutex_t *)&be->lock);
  return FS_OK;
}

static void sync_legacy_flag(fh_session_t *s) {
  if (!s) return;
  fh_session_degradation_t d;
  if (fh_session_degradation(s, &d) != FS_OK) return;
  d.degrade_flags |= (uint32_t)FH_DEGRADE_LEGACY_IOCTL;
  (void)fh_session_update_runtime(s, NULL, &d);
}

static int valid_htp(fh_htp_id_t htp) {
  return (htp == FH_HTP_CDSP0 || htp == FH_HTP_CDSP1) ? 1 : 0;
}

/* ---------- DMA-BUF map / unmap ---------- */
fs_status_t fh_fastrpc_map_dmabuf(fh_fastrpc_backend_t *be, fh_htp_id_t htp,
                                  int dmabuf_fd, void *host_ptr, size_t size,
                                  uint32_t flags, fh_fastrpc_mapping_t *out) {
  if (!be || !out || !valid_htp(htp) || dmabuf_fd < 0 || size == 0u)
    return FS_ERR_INVALID_ARG;
  uint32_t mflags = flags ? flags : FH_FASTRPC_MAP_FD;
  pthread_mutex_lock(&be->lock);
  int fd = be->fds[htp];
  if (fd < 0) {
    pthread_mutex_unlock(&be->lock);
    return FS_ERR_DEVICE;
  }
  if (be->nmappings >= FH_FR_MAX_MAPPINGS) {
    pthread_mutex_unlock(&be->lock);
    return FS_ERR_BUSY;
  }
  fh_fastrpc_mem_map_t req;
  memset(&req, 0, sizeof(req));
  req.version = 0;
  req.fd = dmabuf_fd;
  req.offset = 0;
  req.flags = mflags;
  req.vaddrin = (uint64_t)(uintptr_t)host_ptr;
  req.length = (uint64_t)size;
  be->stats.mem_map_calls++;
  int rc = sys_ioctl(be->cfg.syscalls, fd, FH_FASTRPC_IOCTL_MEM_MAP, &req, &be->stats);
  int used_legacy = 0;
  uint64_t dsp_vaddr = req.vaddrout;
  if (rc < 0) {
    int e = errno;
    if (e != ENOTTY) {
      pthread_mutex_unlock(&be->lock);
      return errno_to_status(e);
    }
    be->stats.mmap_fallback_calls++;
    fh_fastrpc_req_mmap_t legacy;
    memset(&legacy, 0, sizeof(legacy));
    legacy.fd = dmabuf_fd;
    legacy.flags = mflags;
    legacy.vaddrin = (uint64_t)(uintptr_t)host_ptr;
    legacy.size = (uint64_t)size;
    rc = sys_ioctl(be->cfg.syscalls, fd, FH_FASTRPC_IOCTL_MMAP, &legacy, &be->stats);
    if (rc < 0) {
      e = errno;
      pthread_mutex_unlock(&be->lock);
      return errno_to_status(e);
    }
    used_legacy = 1;
    dsp_vaddr = legacy.vaddrout;
  }
  fh_fastrpc_mapping_t m;
  memset(&m, 0, sizeof(m));
  m.htp = htp;
  m.dmabuf_fd = dmabuf_fd;
  m.host_ptr = host_ptr;
  m.size = size;
  m.dsp_vaddr = dsp_vaddr;
  m.used_legacy_mmap = used_legacy;
  be->mappings[be->nmappings++] = m;
  fh_session_t *session = be->session;
  pthread_mutex_unlock(&be->lock);
  *out = m;
  if (used_legacy) sync_legacy_flag(session);
  return FS_OK;
}

fs_status_t fh_fastrpc_unmap_dmabuf(fh_fastrpc_backend_t *be,
                                    const fh_fastrpc_mapping_t *mapping) {
  if (!be || !mapping || !valid_htp(mapping->htp)) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&be->lock);
  int fd = be->fds[mapping->htp];
  if (fd < 0) {
    pthread_mutex_unlock(&be->lock);
    return FS_ERR_DEVICE;
  }
  be->stats.mem_unmap_calls++;
  int rc;
  if (mapping->used_legacy_mmap) {
    fh_fastrpc_req_munmap_t req;
    memset(&req, 0, sizeof(req));
    req.vaddrout = mapping->dsp_vaddr;
    req.size = (uint64_t)mapping->size;
    rc = sys_ioctl(be->cfg.syscalls, fd, FH_FASTRPC_IOCTL_MUNMAP, &req, &be->stats);
  } else {
    fh_fastrpc_mem_unmap_t req;
    memset(&req, 0, sizeof(req));
    req.version = 0;
    req.fd = mapping->dmabuf_fd;
    req.vaddr = mapping->dsp_vaddr;
    req.length = (uint64_t)mapping->size;
    rc = sys_ioctl(be->cfg.syscalls, fd, FH_FASTRPC_IOCTL_MEM_UNMAP, &req, &be->stats);
  }
  if (rc < 0) {
    int e = errno;
    pthread_mutex_unlock(&be->lock);
    return errno_to_status(e);
  }
  for (uint32_t i = 0; i < be->nmappings; i++) {
    const fh_fastrpc_mapping_t *t = &be->mappings[i];
    if (t->htp == mapping->htp && t->dmabuf_fd == mapping->dmabuf_fd &&
        t->dsp_vaddr == mapping->dsp_vaddr && t->size == mapping->size) {
      uint32_t tail = be->nmappings - i - 1u;
      memmove(&be->mappings[i], &be->mappings[i + 1u],
              tail * sizeof(fh_fastrpc_mapping_t));
      be->nmappings--;
      break;
    }
  }
  pthread_mutex_unlock(&be->lock);
  return FS_OK;
}

/* ---------- generic invoke ---------- */
fs_status_t fh_fastrpc_invoke(fh_fastrpc_backend_t *be, fh_htp_id_t htp,
                              uint32_t handle, uint32_t sc,
                              fh_fastrpc_invoke_args_t *args, uint32_t num_args) {
  if (!be || !valid_htp(htp) || (num_args > 0u && !args)) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&be->lock);
  int fd = be->fds[htp];
  if (fd < 0) {
    pthread_mutex_unlock(&be->lock);
    return FS_ERR_DEVICE;
  }
  fh_fastrpc_invoke_t inv;
  memset(&inv, 0, sizeof(inv));
  inv.handle = handle;
  inv.sc = sc;
  inv.args = (uint64_t)(uintptr_t)args;
  be->stats.invoke_calls++;
  int rc = sys_ioctl(be->cfg.syscalls, fd, FH_FASTRPC_IOCTL_INVOKE, &inv, &be->stats);
  int e = (rc < 0) ? errno : 0;
  pthread_mutex_unlock(&be->lock);
  return (rc < 0) ? errno_to_status(e) : FS_OK;
}

fs_status_t fh_fastrpc_invoke2(fh_fastrpc_backend_t *be, fh_htp_id_t htp, uint32_t req,
                               uint32_t handle, uint32_t sc,
                               fh_fastrpc_invoke_args_t *args, uint32_t num_args) {
  if (!be || !valid_htp(htp) || (num_args > 0u && !args)) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&be->lock);
  int fd = be->fds[htp];
  if (fd < 0) {
    pthread_mutex_unlock(&be->lock);
    return FS_ERR_DEVICE;
  }
  fh_fastrpc_invoke_t inner;
  memset(&inner, 0, sizeof(inner));
  inner.handle = handle;
  inner.sc = sc;
  inner.args = (uint64_t)(uintptr_t)args;
  fh_fastrpc_invoke2_t outer;
  memset(&outer, 0, sizeof(outer));
  outer.req = req;
  outer.size = (uint32_t)sizeof(inner);
  outer.invparam = (uint64_t)(uintptr_t)&inner;
  be->stats.invoke2_calls++;
  int rc = sys_ioctl(be->cfg.syscalls, fd, FH_FASTRPC_IOCTL_INVOKE2, &outer, &be->stats);
  int e = (rc < 0) ? errno : 0;
  fh_session_t *session = be->session;
  if (rc >= 0) {
    pthread_mutex_unlock(&be->lock);
    return FS_OK;
  }
  if (e != ENOTTY) {
    pthread_mutex_unlock(&be->lock);
    return errno_to_status(e);
  }
  be->stats.invoke2_fallbacks++;
  pthread_mutex_unlock(&be->lock);
  sync_legacy_flag(session);
  return fh_fastrpc_invoke(be, htp, handle, sc, args, num_args);
}

/* ---------- session backend hooks ---------- */
static fs_status_t fastrpc_exec(void *user_data, fh_htp_id_t htp, fh_job_t *job) {
  fh_fastrpc_backend_t *be = (fh_fastrpc_backend_t *)user_data;
  if (!be || !job) return FS_ERR_INVALID_ARG;
  if (!valid_htp(htp)) return FS_ERR_INVALID_ARG;
  pthread_mutex_lock(&be->lock);
  int attached = (be->fds[htp] >= 0) ? 1 : 0;
  int allow_fallback = be->cfg.allow_vlut_host_fallback;
  int has_remote = be->has_remote_handle;
  pthread_mutex_unlock(&be->lock);
  if (!attached) return FS_ERR_DEVICE;
  if (job->kind == FH_JOB_NOP) return FS_OK;
  if (job->kind != FH_JOB_VLUT_GEMV || !job->payload) return FS_ERR_UNSUPPORTED;
  fh_vlut_gemv_job_t *gj = (fh_vlut_gemv_job_t *)job->payload;
  if (!gj->out) return FS_ERR_INVALID_ARG;
  /* No remote DSP module handle ships with this transport, so a
   * VLUT job can only run on the verified host engine - and only
   * when the caller opted in. It is counted as a host fallback in
   * both the backend stats and the session degradation state. */
  if (has_remote) return FS_ERR_UNSUPPORTED; /* no remote ABI bound */
  if (!allow_fallback) return FS_ERR_UNSUPPORTED;
  fs_status_t st = fh_vlut_gemv_hvx(&gj->desc, gj->out);
  if (st == FS_OK) {
    pthread_mutex_lock(&be->lock);
    be->stats.host_fallback_dispatches++;
    fh_session_t *session = be->session;
    pthread_mutex_unlock(&be->lock);
    if (session) (void)fh_session_record_dispatch(session, 0, 0, 1);
  }
  return st;
}

static fh_htp_id_t pick_map_htp(fh_fastrpc_backend_t *be, fh_htp_id_t owner) {
  if (valid_htp(owner)) return owner;
  pthread_mutex_lock(&be->lock);
  fh_htp_id_t pick = FH_HTP_ANY;
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    if (be->fds[i] >= 0) {
      pick = (fh_htp_id_t)i;
      break;
    }
  }
  pthread_mutex_unlock(&be->lock);
  return pick;
}

static fs_status_t fastrpc_map_buf(void *user_data, const fh_buf_reg_t *reg,
                                   uint64_t *out_dsp_vaddr) {
  fh_fastrpc_backend_t *be = (fh_fastrpc_backend_t *)user_data;
  if (!be || !reg || !out_dsp_vaddr || reg->dmabuf_fd < 0) return FS_ERR_INVALID_ARG;
  fh_htp_id_t htp = pick_map_htp(be, reg->owner);
  if (!valid_htp(htp)) return FS_ERR_DEVICE;
  fh_fastrpc_mapping_t m;
  fs_status_t st = fh_fastrpc_map_dmabuf(be, htp, reg->dmabuf_fd, reg->host_ptr,
                                         reg->size, FH_FASTRPC_MAP_FD, &m);
  if (st == FS_OK) *out_dsp_vaddr = m.dsp_vaddr;
  return st;
}

static void fastrpc_unmap_buf(void *user_data, const fh_buf_reg_t *reg,
                              uint64_t dsp_vaddr) {
  fh_fastrpc_backend_t *be = (fh_fastrpc_backend_t *)user_data;
  if (!be || !reg) return;
  /* Recover the tracked mapping so the legacy-unmap choice matches
   * the map path that was actually used. */
  fh_fastrpc_mapping_t m;
  int found = 0;
  memset(&m, 0, sizeof(m));
  pthread_mutex_lock(&be->lock);
  for (uint32_t i = 0; i < be->nmappings; i++) {
    if (be->mappings[i].dsp_vaddr == dsp_vaddr &&
        be->mappings[i].dmabuf_fd == reg->dmabuf_fd &&
        be->mappings[i].size == reg->size) {
      m = be->mappings[i];
      found = 1;
      break;
    }
  }
  pthread_mutex_unlock(&be->lock);
  if (!found) {
    m.htp = pick_map_htp(be, reg->owner);
    if (!valid_htp(m.htp)) return;
    m.dmabuf_fd = reg->dmabuf_fd;
    m.host_ptr = reg->host_ptr;
    m.size = reg->size;
    m.dsp_vaddr = dsp_vaddr;
    m.used_legacy_mmap = 0;
  }
  (void)fh_fastrpc_unmap_dmabuf(be, &m);
}

fs_status_t fh_fastrpc_backend_attach_session(fh_fastrpc_backend_t *be,
                                              fh_session_t *s) {
  if (!be || !s) return FS_ERR_INVALID_ARG;
  fh_fastrpc_probe_report_t rep;
  fs_status_t st = fh_fastrpc_backend_report(be, &rep);
  if (st != FS_OK) return st;

  pthread_mutex_lock(&be->lock);
  be->session = s;
  pthread_mutex_unlock(&be->lock);

  fh_backend_ops_t ops;
  memset(&ops, 0, sizeof(ops));
  ops.struct_size = (uint32_t)sizeof(ops);
  ops.name = "freehexagon-fastrpc";
  ops.user_data = be;
  ops.exec = fastrpc_exec;
  ops.map_buf = fastrpc_map_buf;
  ops.unmap_buf = fastrpc_unmap_buf;
  st = fh_session_set_backend(s, &ops);
  if (st != FS_OK) {
    pthread_mutex_lock(&be->lock);
    if (be->session == s) be->session = NULL;
    pthread_mutex_unlock(&be->lock);
    return st;
  }

  fh_probe_t pr;
  st = fh_probe(0, &pr);
  if (st != FS_OK) return st;
  pr.is_mock = 0;
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    pr.htps[i].available = rep.htps[i].attached ? 1 : 0;
    uint32_t caps = (uint32_t)(FH_CAP_HVX_128B | FH_CAP_VLUT4 | FH_CAP_DMABUF_FD |
                               FH_CAP_INLINE_ECC);
    if (rep.htps[i].attached) {
      caps |= (uint32_t)FH_CAP_FASTRPC_LIVE;
      caps |= (rep.htps[i].effective_pd == FH_PD_UNSIGNED)
                  ? (uint32_t)FH_CAP_UNSIGNED_PD
                  : (uint32_t)FH_CAP_SIGNED_PD;
    }
    pr.htps[i].caps = caps;
  }

  fh_session_degradation_t deg;
  memset(&deg, 0, sizeof(deg));
  deg.struct_size = (uint32_t)sizeof(deg);
  deg.active_htp_mask = rep.online_htp_mask;
  if (rep.single_htp_degraded) deg.degrade_flags |= (uint32_t)FH_DEGRADE_SINGLE_HTP;
  if (rep.signed_pd_degraded) deg.degrade_flags |= (uint32_t)FH_DEGRADE_SIGNED_PD;
  const char *diag = NULL;
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    deg.effective_pd[i] = rep.htps[i].effective_pd;
    if (rep.htps[i].signed_pd_fallback) {
      deg.signed_pd_fallbacks++;
      if (!diag && rep.htps[i].diag[0] != '\0') diag = rep.htps[i].diag;
    }
  }
  if (!diag) {
    for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
      if (rep.htps[i].attached && rep.htps[i].diag[0] != '\0') {
        diag = rep.htps[i].diag;
        break;
      }
    }
  }
  set_diag(deg.diag, sizeof(deg.diag), "%s", diag ? diag : "FastRPC backend attached");
  return fh_session_update_runtime(s, &pr, &deg);
}
