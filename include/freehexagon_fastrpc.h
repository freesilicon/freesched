/*
 * freehexagon_fastrpc - Clean-room Linux FastRPC userspace transport
 *                       for dual Hexagon HTP (CDSP0/CDSP1) sessions.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 header, zero external dependencies. The ABI structs
 * and ioctl numbers below mirror the mainline Linux UAPI
 * (include/uapi/misc/fastrpc.h in the Linux kernel tree), which is
 * the public kernel/userspace contract for the FastRPC character
 * devices. This header ships no DSP-side module: it opens the
 * FastRPC device nodes, probes DSP capabilities, attaches a
 * protection domain (unsigned where possible, with an explicit
 * signed-PD degradation path), maps DMA-BUFs into the DSP, and
 * issues generic invokes. Execution of FreeHexagon VLUT jobs binds
 * through fh_backend_ops_t; with no remote DSP module handle bound,
 * the backend either fails closed or, when explicitly configured,
 * runs the verified host VLUT engine and reports that honestly as a
 * host fallback (see allow_vlut_host_fallback). It never claims
 * on-DSP execution it did not perform.
 *
 * All syscalls go through an injectable vtable so hermetic
 * mock-ioctl tests exercise every kernel scenario (dual-HTP,
 * single-HTP degradation, signed-PD fallback, legacy ENOTTY
 * fallbacks, EINTR) identically on any host OS.
 */
#ifndef FREEHEXAGON_FASTRPC_H_
#define FREEHEXAGON_FASTRPC_H_

#include "freehexagon.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#ifndef FH_STATIC_ASSERT
#define FH_STATIC_ASSERT static_assert
#endif
#else
#ifndef FH_STATIC_ASSERT
#define FH_STATIC_ASSERT _Static_assert
#endif
#endif

/* --- Mainline Linux FastRPC UAPI structs (exact 64-bit ABI) --- */
typedef struct fh_fastrpc_alloc_dma_buf {
  int32_t fd;
  uint32_t flags;
  uint64_t size;
} fh_fastrpc_alloc_dma_buf_t;

typedef struct fh_fastrpc_invoke_args {
  uint64_t ptr;
  uint64_t length;
  int32_t fd;
  uint32_t attr;
} fh_fastrpc_invoke_args_t;

typedef struct fh_fastrpc_invoke {
  uint32_t handle;
  uint32_t sc;
  uint64_t args;
} fh_fastrpc_invoke_t;

typedef struct fh_fastrpc_invoke2 {
  uint32_t req;
  uint32_t size;
  uint64_t invparam;
} fh_fastrpc_invoke2_t;

typedef struct fh_fastrpc_init_create {
  uint32_t filelen;
  int32_t filefd;
  uint32_t attrs;
  uint32_t siglen;
  uint64_t file;
} fh_fastrpc_init_create_t;

typedef struct fh_fastrpc_req_mmap {
  int32_t fd;
  uint32_t flags;
  uint64_t vaddrin;
  uint64_t size;
  uint64_t vaddrout;
} fh_fastrpc_req_mmap_t;

typedef struct fh_fastrpc_req_munmap {
  uint64_t vaddrout;
  uint64_t size;
} fh_fastrpc_req_munmap_t;

typedef struct fh_fastrpc_mem_map {
  int32_t version;
  int32_t fd;
  int32_t offset;
  uint32_t flags;
  uint64_t vaddrin;
  uint64_t length;
  uint64_t vaddrout;
  int32_t attrs;
  int32_t reserved[4];
} fh_fastrpc_mem_map_t;

typedef struct fh_fastrpc_mem_unmap {
  int32_t version;
  int32_t fd;
  uint64_t vaddr;
  uint64_t length;
  int32_t reserved[5];
} fh_fastrpc_mem_unmap_t;

typedef struct fh_fastrpc_capability {
  uint32_t domain;
  uint32_t attribute_id;
  uint32_t capability;
  uint32_t reserved[4];
} fh_fastrpc_capability_t;

#if defined(UINTPTR_MAX) && (UINTPTR_MAX > 0xFFFFFFFFu)
FH_STATIC_ASSERT(sizeof(fh_fastrpc_alloc_dma_buf_t) == 16u, "alloc_dma_buf ABI (16 B)");
FH_STATIC_ASSERT(sizeof(fh_fastrpc_invoke_args_t) == 24u, "invoke_args ABI (24 B)");
FH_STATIC_ASSERT(sizeof(fh_fastrpc_invoke_t) == 16u, "invoke ABI (16 B)");
FH_STATIC_ASSERT(sizeof(fh_fastrpc_invoke2_t) == 16u, "invoke2 ABI (16 B)");
FH_STATIC_ASSERT(sizeof(fh_fastrpc_init_create_t) == 24u, "init_create ABI (24 B)");
FH_STATIC_ASSERT(sizeof(fh_fastrpc_req_mmap_t) == 32u, "req_mmap ABI (32 B)");
FH_STATIC_ASSERT(sizeof(fh_fastrpc_req_munmap_t) == 16u, "req_munmap ABI (16 B)");
FH_STATIC_ASSERT(sizeof(fh_fastrpc_mem_map_t) == 64u, "mem_map ABI (64 B)");
FH_STATIC_ASSERT(sizeof(fh_fastrpc_mem_unmap_t) == 48u, "mem_unmap ABI (48 B)");
FH_STATIC_ASSERT(sizeof(fh_fastrpc_capability_t) == 28u, "capability ABI (28 B)");
#endif

/* --- Ioctl request codes ('R' FastRPC family) --- */
#ifdef __linux__
#include <sys/ioctl.h>
#define FH_FASTRPC_IOCTL_ALLOC_DMA_BUFF _IOWR('R', 1, fh_fastrpc_alloc_dma_buf_t)
#define FH_FASTRPC_IOCTL_FREE_DMA_BUFF _IOWR('R', 2, uint32_t)
#define FH_FASTRPC_IOCTL_INVOKE _IOWR('R', 3, fh_fastrpc_invoke_t)
#define FH_FASTRPC_IOCTL_INIT_ATTACH _IO('R', 4)
#define FH_FASTRPC_IOCTL_INIT_CREATE _IOWR('R', 5, fh_fastrpc_init_create_t)
#define FH_FASTRPC_IOCTL_MMAP _IOWR('R', 6, fh_fastrpc_req_mmap_t)
#define FH_FASTRPC_IOCTL_MUNMAP _IOWR('R', 7, fh_fastrpc_req_munmap_t)
#define FH_FASTRPC_IOCTL_MEM_MAP _IOWR('R', 10, fh_fastrpc_mem_map_t)
#define FH_FASTRPC_IOCTL_MEM_UNMAP _IOWR('R', 11, fh_fastrpc_mem_unmap_t)
#define FH_FASTRPC_IOCTL_GET_DSP_INFO _IOWR('R', 13, fh_fastrpc_capability_t)
#define FH_FASTRPC_IOCTL_INVOKE2 _IOWR('R', 14, fh_fastrpc_invoke2_t)
#else
/* Portable Linux-generic ioctl encodings so request codes (and the
 * hermetic mock tests keyed on them) are bit-identical off Linux:
 * dir[31:30] | size[29:16] | type[15:8] | nr[7:0], _IOWR dir = 3. */
#define FH_IOC_ENCODE(dir, type, nr, size)                        \
  (((unsigned long)(dir) << 30) |                                 \
   (((unsigned long)(size) & 0x3FFFul) << 16) |                   \
   (((unsigned long)(type) & 0xFFul) << 8) |                      \
   ((unsigned long)(nr) & 0xFFul))
#define FH_FASTRPC_IOCTL_ALLOC_DMA_BUFF \
  FH_IOC_ENCODE(3u, 'R', 1u, sizeof(fh_fastrpc_alloc_dma_buf_t))
#define FH_FASTRPC_IOCTL_FREE_DMA_BUFF FH_IOC_ENCODE(3u, 'R', 2u, sizeof(uint32_t))
#define FH_FASTRPC_IOCTL_INVOKE FH_IOC_ENCODE(3u, 'R', 3u, sizeof(fh_fastrpc_invoke_t))
#define FH_FASTRPC_IOCTL_INIT_ATTACH FH_IOC_ENCODE(0u, 'R', 4u, 0u)
#define FH_FASTRPC_IOCTL_INIT_CREATE \
  FH_IOC_ENCODE(3u, 'R', 5u, sizeof(fh_fastrpc_init_create_t))
#define FH_FASTRPC_IOCTL_MMAP FH_IOC_ENCODE(3u, 'R', 6u, sizeof(fh_fastrpc_req_mmap_t))
#define FH_FASTRPC_IOCTL_MUNMAP \
  FH_IOC_ENCODE(3u, 'R', 7u, sizeof(fh_fastrpc_req_munmap_t))
#define FH_FASTRPC_IOCTL_MEM_MAP FH_IOC_ENCODE(3u, 'R', 10u, sizeof(fh_fastrpc_mem_map_t))
#define FH_FASTRPC_IOCTL_MEM_UNMAP \
  FH_IOC_ENCODE(3u, 'R', 11u, sizeof(fh_fastrpc_mem_unmap_t))
#define FH_FASTRPC_IOCTL_GET_DSP_INFO \
  FH_IOC_ENCODE(3u, 'R', 13u, sizeof(fh_fastrpc_capability_t))
#define FH_FASTRPC_IOCTL_INVOKE2 FH_IOC_ENCODE(3u, 'R', 14u, sizeof(fh_fastrpc_invoke2_t))
#endif
#define FH_FASTRPC_IOCTL_GETINFO FH_FASTRPC_IOCTL_GET_DSP_INFO

/* --- Constants & enumerations --- */
#define FH_FASTRPC_DOMAIN_CDSP0 3u
#define FH_FASTRPC_DOMAIN_CDSP1 4u
#define FH_FASTRPC_MODE_UNSIGNED_MODULE (1u << 3)
#define FH_FASTRPC_MAP_STATIC 0u
#define FH_FASTRPC_MAP_FD 2u
#define FH_FASTRPC_MAP_FD_DELAYED 3u
#define FH_FASTRPC_MAP_FD_NOMAP 16u
#define FH_FASTRPC_INVOKE2_ASYNC 1u

#define FH_FASTRPC_DEVICE_CDSP0 "/dev/fastrpc-cdsp0"
#define FH_FASTRPC_DEVICE_CDSP0_ALT "/dev/fastrpc-cdsp"
#define FH_FASTRPC_DEVICE_CDSP1 "/dev/fastrpc-cdsp1"

typedef enum fh_fastrpc_attr_id {
  FH_FASTRPC_ATTR_DOMAIN_SUPPORT = 0,
  FH_FASTRPC_ATTR_UNSIGNED_PD_SUPPORT = 1,
  FH_FASTRPC_ATTR_HVX_SUPPORT_64B = 2,
  FH_FASTRPC_ATTR_HVX_SUPPORT_128B = 3,
  FH_FASTRPC_ATTR_VTCM_PAGE = 4,
  FH_FASTRPC_ATTR_VTCM_COUNT = 5,
  FH_FASTRPC_ATTR_ARCH_VER = 6,
  FH_FASTRPC_ATTR_HMX_SUPPORT_DEPTH = 7,
  FH_FASTRPC_ATTR_HMX_SUPPORT_SPATIAL = 8,
  FH_FASTRPC_ATTR_ASYNC_FASTRPC_SUPPORT = 9
} fh_fastrpc_attr_id_t;

/* FastRPC scalars word: method id plus in/out buffer counts. */
#define FH_FASTRPC_SCALARS(method, in_bufs, out_bufs)              \
  (((uint32_t)(method) << 24) |                                    \
   (((uint32_t)(in_bufs) & 0xFFu) << 16) |                         \
   (((uint32_t)(out_bufs) & 0xFFu) << 8))

typedef enum fh_pd_policy {
  FH_PD_POLICY_UNSIGNED_ONLY = 0,
  FH_PD_POLICY_UNSIGNED_FALLBACK_SIGNED = 1,
  FH_PD_POLICY_SIGNED_ONLY = 2
} fh_pd_policy_t;

/* --- Injectable syscall vtable (NULL = real Linux syscalls) --- */
typedef struct fh_fastrpc_syscalls {
  void *user_data;
  int (*open_fn)(void *user_data, const char *path, int flags);
  int (*close_fn)(void *user_data, int fd);
  int (*ioctl_fn)(void *user_data, int fd, unsigned long request, void *arg);
} fh_fastrpc_syscalls_t;

typedef struct fh_fastrpc_config {
  uint32_t struct_size; /* sizeof(fh_fastrpc_config_t) or 0 */
  /* NULL entry -> default device node (CDSP0 falls back to the
   * unnumbered cdsp node when the numbered one is absent). */
  const char *device_paths[FH_HTP_COUNT];
  uint32_t enable_mask; /* bit (1u<<htp) enables an engine; 0 -> both */
  fh_pd_policy_t pd_policy;
  /* When 1 and no remote DSP module handle is bound, VLUT_GEMV jobs
   * run the verified host engine and count as host fallbacks. */
  int allow_vlut_host_fallback;
  int prefer_invoke2;
  const fh_fastrpc_syscalls_t *syscalls;
} fh_fastrpc_config_t;

typedef struct fh_fastrpc_htp_probe {
  int opened;
  char device_path[64];
  int open_errno; /* errno from the failed open, or 0 */
  int getinfo_rc; /* 0 = capability queries succeeded, -1 = failed */
  int getinfo_errno;
  uint32_t domain_support;
  uint32_t unsigned_pd_supported; /* capability value; 0 when unknown */
  uint32_t hvx_128b_units;
  uint32_t vtcm_page_bytes;
  uint32_t vtcm_count;
  uint32_t arch_ver;
  int attached;
  fh_pd_type_t effective_pd;
  int attach_errno;
  int signed_pd_fallback;
  char diag[128];
} fh_fastrpc_htp_probe_t;

typedef struct fh_fastrpc_probe_report {
  uint32_t struct_size;
  uint32_t online_htp_mask; /* bit (1u<<htp) set per attached HTP */
  int single_htp_degraded; /* 2 enabled, only 1 attached */
  int signed_pd_degraded; /* any HTP degraded to a signed PD */
  fh_fastrpc_htp_probe_t htps[FH_HTP_COUNT];
} fh_fastrpc_probe_report_t;

typedef struct fh_fastrpc_stats {
  uint32_t struct_size;
  uint64_t ioctl_calls;
  uint64_t ioctl_errors;
  uint64_t mem_map_calls;
  uint64_t mmap_fallback_calls;
  uint64_t mem_unmap_calls;
  uint64_t invoke_calls;
  uint64_t invoke2_calls;
  uint64_t invoke2_fallbacks;
  uint64_t host_fallback_dispatches;
  uint64_t active_mappings;
} fh_fastrpc_stats_t;

typedef struct fh_fastrpc_mapping {
  fh_htp_id_t htp;
  int dmabuf_fd;
  void *host_ptr;
  size_t size;
  uint64_t dsp_vaddr;
  int used_legacy_mmap; /* 1 = mapped via legacy MMAP, unmap via MUNMAP */
} fh_fastrpc_mapping_t;

typedef struct fh_fastrpc_backend fh_fastrpc_backend_t;

fh_fastrpc_config_t fh_fastrpc_config_default(void);

/* Probe only: opens each enabled device, queries capabilities,
 * attempts the PD attach per policy, records the outcome, and
 * closes every fd before returning. cfg may be NULL (defaults). */
fs_status_t fh_fastrpc_probe(const fh_fastrpc_config_t *cfg,
                             fh_fastrpc_probe_report_t *out);

/* Create a live backend, keeping attached HTP fds open. Succeeds
 * when at least one enabled HTP attaches; fails closed with
 * FS_ERR_DEVICE (all fds closed) when none do. cfg may be NULL.
 * Destroy attached sessions before destroying the backend. */
fs_status_t fh_fastrpc_backend_create(const fh_fastrpc_config_t *cfg,
                                      fh_fastrpc_backend_t **out);
void fh_fastrpc_backend_destroy(fh_fastrpc_backend_t *be); /* NULL-safe */
fs_status_t fh_fastrpc_backend_attach_session(fh_fastrpc_backend_t *be, fh_session_t *s);
fs_status_t fh_fastrpc_backend_report(const fh_fastrpc_backend_t *be,
                                      fh_fastrpc_probe_report_t *out);
fs_status_t fh_fastrpc_backend_stats(const fh_fastrpc_backend_t *be,
                                     fh_fastrpc_stats_t *out);

/* Map a DMA-BUF fd into an HTP's DSP address space. Tries the
 * mem-map ioctl first and falls back to the legacy mmap ioctl on
 * ENOTTY (recorded in used_legacy_mmap). flags 0 -> FH_FASTRPC_MAP_FD. */
fs_status_t fh_fastrpc_map_dmabuf(fh_fastrpc_backend_t *be, fh_htp_id_t htp,
                                  int dmabuf_fd, void *host_ptr, size_t size,
                                  uint32_t flags, fh_fastrpc_mapping_t *out);
fs_status_t fh_fastrpc_unmap_dmabuf(fh_fastrpc_backend_t *be,
                                    const fh_fastrpc_mapping_t *mapping);

/* Generic FastRPC invoke. fh_fastrpc_invoke2 tries the invoke2
 * ioctl first and falls back to the legacy invoke on ENOTTY. */
fs_status_t fh_fastrpc_invoke(fh_fastrpc_backend_t *be, fh_htp_id_t htp,
                              uint32_t handle, uint32_t sc,
                              fh_fastrpc_invoke_args_t *args, uint32_t num_args);
fs_status_t fh_fastrpc_invoke2(fh_fastrpc_backend_t *be, fh_htp_id_t htp, uint32_t req,
                               uint32_t handle, uint32_t sc,
                               fh_fastrpc_invoke_args_t *args, uint32_t num_args);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FREEHEXAGON_FASTRPC_H_ */
