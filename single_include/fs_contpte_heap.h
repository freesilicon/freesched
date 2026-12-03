/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 FreeSilicon Contributors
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
 */

/*
 * Single-header stb-style ARM64 CONTPTE DMA-BUF heap & silent fallback library.
 *
 * Usage:
 *   #define FS_CONTPTE_HEAP_IMPLEMENTATION
 *   #include "fs_contpte_heap.h"
 *
 * Compatible with C11 (-std=c11 -Wall -Wextra -Werror -Wpedantic) and C++17.
 * On Linux/glibc in strict -std=c11 mode, define -D_POSIX_C_SOURCE=200809L
 * (or include this header before any libc headers) so O_CLOEXEC is exposed.
 */

#ifndef FREESCHED_SINGLE_FS_CONTPTE_HEAP_H
#define FREESCHED_SINGLE_FS_CONTPTE_HEAP_H

#if defined(__linux__) && !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef FS_CONTPTE_HEAP_STATIC
#define FS_CONTPTE_DEF static
#else
#define FS_CONTPTE_DEF
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FS_DMABUF_PAGE_4K ((size_t)4096U)
#define FS_DMABUF_PAGE_CONTPTE ((size_t)65536U)
#define FS_DMABUF_PAGE_2M ((size_t)2097152U)
#define FS_DMABUF_CONTPTE_POOL_MIN_BYTES ((size_t)(512U * 1024U))
#define FS_DMABUF_CONTPTE_RECOMMENDED_BYTES FS_DMABUF_PAGE_2M

#define FS_DMABUF_PROT_READ (1U << 0)
#define FS_DMABUF_PROT_WRITE (1U << 1)
#define FS_DMABUF_MAP_SHARED (1U << 0)

#define FS_DMABUF_FLAG_NONE 0U
#define FS_DMABUF_ALLOW_UNCACHED (1U << 0)
#define FS_DMABUF_FLAG_NO_MMAP (1U << 1)
#define FS_DMABUF_ALIGN_CONTPTE (1U << 2)
#define FS_DMABUF_ALIGN_2M (1U << 3)
#define FS_DMABUF_FLAG_ALLOW_FALLBACK (1U << 4)

typedef enum fs_dmabuf_heap_kind {
    FS_DMABUF_HEAP_SYSTEM = 0,
    FS_DMABUF_HEAP_SYSTEM_UNCACHED = 1
} fs_dmabuf_heap_kind_t;

typedef enum fs_dmabuf_sync_dir {
    FS_DMABUF_SYNC_READ = 1,
    FS_DMABUF_SYNC_WRITE = 2,
    FS_DMABUF_SYNC_RW = 3
} fs_dmabuf_sync_dir_t;

typedef enum fs_dmabuf_err {
    FS_DMABUF_OK = 0,
    FS_DMABUF_ERR_INVALID_ARG = -1,
    FS_DMABUF_ERR_OVERFLOW = -2,
    FS_DMABUF_ERR_UNCACHED_BLOCKED = -3,
    FS_DMABUF_ERR_UNAVAILABLE = -4,
    FS_DMABUF_ERR_OPEN = -5,
    FS_DMABUF_ERR_IOCTL = -6,
    FS_DMABUF_ERR_MMAP = -7,
    FS_DMABUF_ERR_OOM = -8,
    FS_DMABUF_ERR_SYS = -9,
    FS_DMABUF_ERR_SELINUX_DENIED = -10
} fs_dmabuf_err_t;

typedef enum fs_dmabuf_probe_status {
    FS_DMABUF_PROBE_READY = 0,
    FS_DMABUF_PROBE_SELINUX_DENIED = 1,
    FS_DMABUF_PROBE_UNAVAILABLE = 2,
    FS_DMABUF_PROBE_IOCTL_FAILED = 3,
    FS_DMABUF_PROBE_MMAP_FAILED = 4
} fs_dmabuf_probe_status_t;

typedef struct fs_dmabuf_probe_result {
    fs_dmabuf_probe_status_t status;
    bool heap_device_present;
    bool open_ok;
    bool ioctl_ok;
    bool mmap_ok;
    bool selinux_blocked;
    int probe_errno;
    char detail[128];
} fs_dmabuf_probe_result_t;

typedef struct fs_dmabuf_ops {
    void *ctx;
    int (*open_heap)(void *ctx, const char *path, int flags, int *out_errno);
    int (*alloc_dmabuf)(void *ctx,
                        int heap_fd,
                        size_t len,
                        uint32_t fd_flags,
                        uint64_t heap_flags,
                        int *out_buf_fd,
                        int *out_errno);
    int (*sync_dmabuf)(void *ctx, int buf_fd, uint64_t sync_flags, int *out_errno);
    void *(*mmap_buf)(void *ctx,
                      size_t len,
                      uint32_t prot,
                      uint32_t flags,
                      int buf_fd,
                      uint64_t offset,
                      int *out_errno);
    int (*munmap_buf)(void *ctx, void *addr, size_t len, int *out_errno);
    int (*close_fd)(void *ctx, int fd, int *out_errno);
} fs_dmabuf_ops_t;

typedef struct fs_dmabuf_buf {
    void *ptr;
    void *fallback_raw_ptr;
    size_t size;
    size_t requested_size;
    int fd;
    fs_dmabuf_heap_kind_t heap;
    uint32_t flags;
    bool used_fallback;
    fs_dmabuf_probe_status_t fallback_reason;
    int last_errno;
    const fs_dmabuf_ops_t *ops;
} fs_dmabuf_buf_t;

typedef struct fs_dmabuf_arena {
    fs_dmabuf_buf_t backing;
    size_t capacity;
    size_t offset;
    size_t peak_offset;
    uint64_t reset_count;
} fs_dmabuf_arena_t;

FS_CONTPTE_DEF size_t fs_dmabuf_align_up(size_t value, size_t align);
FS_CONTPTE_DEF size_t fs_dmabuf_align_contpte(size_t value);
FS_CONTPTE_DEF size_t fs_dmabuf_align_2m(size_t value);
FS_CONTPTE_DEF bool fs_dmabuf_is_aligned(size_t value, size_t align);
FS_CONTPTE_DEF bool fs_dmabuf_size_qualifies_contpte(size_t size);
FS_CONTPTE_DEF const char *fs_dmabuf_heap_path(fs_dmabuf_heap_kind_t heap);
FS_CONTPTE_DEF const char *fs_dmabuf_strerror(int err);
FS_CONTPTE_DEF const char *fs_dmabuf_probe_status_name(fs_dmabuf_probe_status_t status);
FS_CONTPTE_DEF const fs_dmabuf_ops_t *fs_dmabuf_default_ops(void);
FS_CONTPTE_DEF int fs_dmabuf_probe_contpte(const fs_dmabuf_ops_t *ops,
                                           fs_dmabuf_probe_result_t *out_result);
FS_CONTPTE_DEF int fs_dmabuf_alloc(fs_dmabuf_buf_t *out,
                                   size_t size,
                                   fs_dmabuf_heap_kind_t heap,
                                   uint32_t flags,
                                   const fs_dmabuf_ops_t *ops);
FS_CONTPTE_DEF int fs_dmabuf_contpte_alloc_or_fallback(fs_dmabuf_buf_t *out,
                                                       size_t size,
                                                       fs_dmabuf_heap_kind_t heap,
                                                       uint32_t flags,
                                                       const fs_dmabuf_ops_t *ops);
FS_CONTPTE_DEF void fs_dmabuf_free(fs_dmabuf_buf_t *buf);
FS_CONTPTE_DEF int fs_dmabuf_sync_begin(const fs_dmabuf_buf_t *buf, fs_dmabuf_sync_dir_t dir);
FS_CONTPTE_DEF int fs_dmabuf_sync_end(const fs_dmabuf_buf_t *buf, fs_dmabuf_sync_dir_t dir);

#ifdef __cplusplus
}
#endif

#ifdef FS_CONTPTE_HEAP_IMPLEMENTATION

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__has_include)
#if __has_include(<linux/dma-heap.h>)
#include <linux/dma-heap.h>
#define FS_SINGLE_HAVE_LINUX_DMA_HEAP_H 1
#endif
#if __has_include(<linux/dma-buf.h>)
#include <linux/dma-buf.h>
#define FS_SINGLE_HAVE_LINUX_DMA_BUF_H 1
#endif
#endif

#ifndef FS_SINGLE_HAVE_LINUX_DMA_HEAP_H
struct dma_heap_allocation_data {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
    uint64_t heap_flags;
};
#define DMA_HEAP_IOC_MAGIC 'H'
#define DMA_HEAP_IOCTL_ALLOC \
    _IOWR(DMA_HEAP_IOC_MAGIC, 0x0, struct dma_heap_allocation_data)
#endif

#ifndef FS_SINGLE_HAVE_LINUX_DMA_BUF_H
struct dma_buf_sync {
    uint64_t flags;
};
#define DMA_BUF_SYNC_READ (1ULL << 0)
#define DMA_BUF_SYNC_WRITE (2ULL << 0)
#define DMA_BUF_SYNC_RW (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE)
#define DMA_BUF_SYNC_START (0ULL << 2)
#define DMA_BUF_SYNC_END (1ULL << 2)
#define DMA_BUF_BASE 'b'
#define DMA_BUF_IOCTL_SYNC _IOW(DMA_BUF_BASE, 0, struct dma_buf_sync)
#endif

#if defined(__cplusplus)
static_assert(sizeof(struct dma_heap_allocation_data) == 24,
              "dma_heap_allocation_data ABI size must be 24 bytes");
static_assert(sizeof(struct dma_buf_sync) == 8,
              "dma_buf_sync ABI size must be 8 bytes");
#else
_Static_assert(sizeof(struct dma_heap_allocation_data) == 24,
               "dma_heap_allocation_data ABI size must be 24 bytes");
_Static_assert(sizeof(struct dma_buf_sync) == 8,
               "dma_buf_sync ABI size must be 8 bytes");
#endif
#endif /* __linux__ */

#define FS_SINGLE_SYNC_STAGE_START 0ULL
#define FS_SINGLE_SYNC_STAGE_END (1ULL << 2)
#define FS_SINGLE_SYNC_DIR_MASK 3ULL

#ifdef __cplusplus
extern "C" {
#endif

static bool fs_single_is_pow2(size_t value)
{
    return value != 0U && (value & (value - 1U)) == 0U;
}

static size_t fs_single_resolve_size(size_t requested, uint32_t flags)
{
    if ((flags & FS_DMABUF_ALIGN_2M) != 0U) {
        return fs_dmabuf_align_2m(requested);
    }
    if ((flags & FS_DMABUF_ALIGN_CONTPTE) != 0U) {
        return fs_dmabuf_align_contpte(requested);
    }
    return fs_dmabuf_align_up(requested, FS_DMABUF_PAGE_4K);
}

static int fs_single_alloc_aligned_fallback(size_t aligned_size,
                                            size_t align,
                                            void **out_ptr,
                                            void **out_raw)
{
    void *raw;
    uintptr_t mask;
    uintptr_t addr;

    *out_ptr = NULL;
    *out_raw = NULL;
    if (!fs_single_is_pow2(align) || aligned_size == 0U) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    if (aligned_size > SIZE_MAX - align) {
        return FS_DMABUF_ERR_OVERFLOW;
    }
    raw = calloc(1U, aligned_size + align);
    if (raw == NULL) {
        return FS_DMABUF_ERR_OOM;
    }
    mask = (uintptr_t)(align - 1U);
    addr = ((uintptr_t)raw + mask) & ~mask;
    *out_ptr = (void *)addr;
    *out_raw = raw;
    return FS_DMABUF_OK;
}

#ifdef __linux__
static int fs_single_linux_open_heap(void *ctx, const char *path, int flags, int *out_errno)
{
    int fd;
    (void)ctx;
    (void)flags;
    do {
        fd = open(path, O_RDONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0 && out_errno != NULL) {
        *out_errno = errno;
    }
    return fd;
}

static int fs_single_linux_alloc_dmabuf(void *ctx,
                                        int heap_fd,
                                        size_t len,
                                        uint32_t fd_flags,
                                        uint64_t heap_flags,
                                        int *out_buf_fd,
                                        int *out_errno)
{
    struct dma_heap_allocation_data data;
    int rc;
    (void)ctx;
    (void)fd_flags;
    memset(&data, 0, sizeof(data));
    data.len = (uint64_t)len;
    data.fd_flags = (uint32_t)(O_RDWR | O_CLOEXEC);
    data.heap_flags = heap_flags;
    do {
        rc = ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data);
    } while (rc < 0 && (errno == EINTR || errno == EAGAIN));
    if (rc < 0) {
        if (out_errno != NULL) {
            *out_errno = errno;
        }
        return -1;
    }
    *out_buf_fd = (int)data.fd;
    return 0;
}

static int fs_single_linux_sync_dmabuf(void *ctx, int buf_fd, uint64_t sync_flags, int *out_errno)
{
    struct dma_buf_sync sync_arg;
    int rc;
    (void)ctx;
    sync_arg.flags = sync_flags;
    do {
        rc = ioctl(buf_fd, DMA_BUF_IOCTL_SYNC, &sync_arg);
    } while (rc < 0 && (errno == EINTR || errno == EAGAIN));
    if (rc < 0 && out_errno != NULL) {
        *out_errno = errno;
    }
    return rc < 0 ? -1 : 0;
}

static void *fs_single_linux_mmap_buf(void *ctx,
                                      size_t len,
                                      uint32_t prot,
                                      uint32_t flags,
                                      int buf_fd,
                                      uint64_t offset,
                                      int *out_errno)
{
    int sys_prot = 0;
    int sys_flags = 0;
    void *ptr;
    (void)ctx;
    if ((prot & FS_DMABUF_PROT_READ) != 0U) {
        sys_prot |= PROT_READ;
    }
    if ((prot & FS_DMABUF_PROT_WRITE) != 0U) {
        sys_prot |= PROT_WRITE;
    }
    if ((flags & FS_DMABUF_MAP_SHARED) != 0U) {
        sys_flags |= MAP_SHARED;
    }
    ptr = mmap(NULL, len, sys_prot, sys_flags, buf_fd, (off_t)offset);
    if (ptr == MAP_FAILED) {
        if (out_errno != NULL) {
            *out_errno = errno;
        }
        return NULL;
    }
    return ptr;
}

static int fs_single_linux_munmap_buf(void *ctx, void *addr, size_t len, int *out_errno)
{
    int rc;
    (void)ctx;
    rc = munmap(addr, len);
    if (rc < 0 && out_errno != NULL) {
        *out_errno = errno;
    }
    return rc < 0 ? -1 : 0;
}

static int fs_single_linux_close_fd(void *ctx, int fd, int *out_errno)
{
    int rc;
    (void)ctx;
    rc = close(fd);
    if (rc < 0 && errno == EINTR) {
        rc = 0;
    }
    if (rc < 0 && out_errno != NULL) {
        *out_errno = errno;
    }
    return rc < 0 ? -1 : 0;
}

static const fs_dmabuf_ops_t g_single_linux_ops = {
    NULL,
    fs_single_linux_open_heap,
    fs_single_linux_alloc_dmabuf,
    fs_single_linux_sync_dmabuf,
    fs_single_linux_mmap_buf,
    fs_single_linux_munmap_buf,
    fs_single_linux_close_fd
};
#endif /* __linux__ */

FS_CONTPTE_DEF size_t fs_dmabuf_align_up(size_t value, size_t align)
{
    size_t rem;
    size_t add;
    if (!fs_single_is_pow2(align) || value == 0U) {
        return 0U;
    }
    rem = value & (align - 1U);
    if (rem == 0U) {
        return value;
    }
    add = align - rem;
    if (value > SIZE_MAX - add) {
        return 0U;
    }
    return value + add;
}

FS_CONTPTE_DEF size_t fs_dmabuf_align_contpte(size_t value)
{
    return fs_dmabuf_align_up(value, FS_DMABUF_PAGE_CONTPTE);
}

FS_CONTPTE_DEF size_t fs_dmabuf_align_2m(size_t value)
{
    return fs_dmabuf_align_up(value, FS_DMABUF_PAGE_2M);
}

FS_CONTPTE_DEF bool fs_dmabuf_is_aligned(size_t value, size_t align)
{
    if (!fs_single_is_pow2(align)) {
        return false;
    }
    return (value & (align - 1U)) == 0U;
}

FS_CONTPTE_DEF bool fs_dmabuf_size_qualifies_contpte(size_t size)
{
    return size >= FS_DMABUF_CONTPTE_POOL_MIN_BYTES &&
           fs_dmabuf_align_contpte(size) != 0U;
}

FS_CONTPTE_DEF const char *fs_dmabuf_heap_path(fs_dmabuf_heap_kind_t heap)
{
    switch (heap) {
    case FS_DMABUF_HEAP_SYSTEM:
        return "/dev/dma_heap/system";
    case FS_DMABUF_HEAP_SYSTEM_UNCACHED:
        return "/dev/dma_heap/system-uncached";
    default:
        return NULL;
    }
}

FS_CONTPTE_DEF const char *fs_dmabuf_strerror(int err)
{
    switch (err) {
    case FS_DMABUF_OK:
        return "ok";
    case FS_DMABUF_ERR_INVALID_ARG:
        return "invalid argument";
    case FS_DMABUF_ERR_OVERFLOW:
        return "size alignment overflow";
    case FS_DMABUF_ERR_UNCACHED_BLOCKED:
        return "system-uncached heap blocked by default";
    case FS_DMABUF_ERR_UNAVAILABLE:
        return "dma_heap backend unavailable on host";
    case FS_DMABUF_ERR_OPEN:
        return "failed to open dma_heap device";
    case FS_DMABUF_ERR_IOCTL:
        return "dma_heap/dma_buf ioctl failed";
    case FS_DMABUF_ERR_MMAP:
        return "dma_buf mmap failed";
    case FS_DMABUF_ERR_OOM:
        return "out of memory";
    case FS_DMABUF_ERR_SYS:
        return "system error";
    case FS_DMABUF_ERR_SELINUX_DENIED:
        return "dma_heap access denied by SELinux policy";
    default:
        return "unknown fs_dmabuf error";
    }
}

FS_CONTPTE_DEF const char *fs_dmabuf_probe_status_name(fs_dmabuf_probe_status_t status)
{
    switch (status) {
    case FS_DMABUF_PROBE_READY:
        return "READY";
    case FS_DMABUF_PROBE_SELINUX_DENIED:
        return "SELINUX_DENIED";
    case FS_DMABUF_PROBE_UNAVAILABLE:
        return "UNAVAILABLE";
    case FS_DMABUF_PROBE_IOCTL_FAILED:
        return "IOCTL_FAILED";
    case FS_DMABUF_PROBE_MMAP_FAILED:
        return "MMAP_FAILED";
    default:
        return "UNKNOWN";
    }
}

FS_CONTPTE_DEF const fs_dmabuf_ops_t *fs_dmabuf_default_ops(void)
{
#ifdef __linux__
    return &g_single_linux_ops;
#else
    return NULL;
#endif
}

FS_CONTPTE_DEF int fs_dmabuf_probe_contpte(const fs_dmabuf_ops_t *ops,
                                           fs_dmabuf_probe_result_t *out_result)
{
    const fs_dmabuf_ops_t *active_ops;
    int sys_err = 0;
    int close_err = 0;
    int heap_fd;
    int buf_fd = -1;
    void *mapped;

    if (out_result == NULL) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    memset(out_result, 0, sizeof(*out_result));

    active_ops = (ops != NULL) ? ops : fs_dmabuf_default_ops();
    if (active_ops == NULL || active_ops->open_heap == NULL ||
        active_ops->alloc_dmabuf == NULL || active_ops->mmap_buf == NULL ||
        active_ops->munmap_buf == NULL || active_ops->close_fd == NULL) {
        out_result->status = FS_DMABUF_PROBE_UNAVAILABLE;
        out_result->probe_errno = ENOSYS;
        snprintf(out_result->detail, sizeof(out_result->detail),
                 "dma_heap backend unavailable on host OS");
        return FS_DMABUF_OK;
    }

    heap_fd = active_ops->open_heap(active_ops->ctx, "/dev/dma_heap/system", 0, &sys_err);
    if (heap_fd < 0) {
        out_result->probe_errno = sys_err;
        if (sys_err == EACCES || sys_err == EPERM) {
            out_result->status = FS_DMABUF_PROBE_SELINUX_DENIED;
            out_result->heap_device_present = true;
            out_result->selinux_blocked = true;
            snprintf(out_result->detail, sizeof(out_result->detail),
                     "open(/dev/dma_heap/system) denied (SELinux/EACCES)");
        } else {
            out_result->status = FS_DMABUF_PROBE_UNAVAILABLE;
            out_result->heap_device_present = false;
            snprintf(out_result->detail, sizeof(out_result->detail),
                     "/dev/dma_heap/system unavailable (errno=%d)", sys_err);
        }
        return FS_DMABUF_OK;
    }

    out_result->heap_device_present = true;
    out_result->open_ok = true;
    if (active_ops->alloc_dmabuf(active_ops->ctx, heap_fd, FS_DMABUF_PAGE_CONTPTE,
                                 0U, 0ULL, &buf_fd, &sys_err) < 0 || buf_fd < 0) {
        (void)active_ops->close_fd(active_ops->ctx, heap_fd, &close_err);
        out_result->probe_errno = sys_err;
        if (sys_err == EACCES || sys_err == EPERM) {
            out_result->status = FS_DMABUF_PROBE_SELINUX_DENIED;
            out_result->selinux_blocked = true;
            snprintf(out_result->detail, sizeof(out_result->detail),
                     "DMA_HEAP_IOCTL_ALLOC denied (errno=%d)", sys_err);
        } else {
            out_result->status = FS_DMABUF_PROBE_IOCTL_FAILED;
            snprintf(out_result->detail, sizeof(out_result->detail),
                     "DMA_HEAP_IOCTL_ALLOC failed (errno=%d)", sys_err);
        }
        return FS_DMABUF_OK;
    }
    (void)active_ops->close_fd(active_ops->ctx, heap_fd, &close_err);
    out_result->ioctl_ok = true;

    mapped = active_ops->mmap_buf(
        active_ops->ctx, FS_DMABUF_PAGE_CONTPTE,
        FS_DMABUF_PROT_READ | FS_DMABUF_PROT_WRITE, FS_DMABUF_MAP_SHARED,
        buf_fd, 0ULL, &sys_err);
    if (mapped == NULL) {
        out_result->probe_errno = sys_err;
        out_result->status = FS_DMABUF_PROBE_MMAP_FAILED;
        (void)active_ops->close_fd(active_ops->ctx, buf_fd, &close_err);
        snprintf(out_result->detail, sizeof(out_result->detail),
                 "dma_buf mmap failed (errno=%d)", sys_err);
        return FS_DMABUF_OK;
    }

    out_result->mmap_ok = true;
    (void)active_ops->munmap_buf(active_ops->ctx, mapped, FS_DMABUF_PAGE_CONTPTE, &close_err);
    (void)active_ops->close_fd(active_ops->ctx, buf_fd, &close_err);
    out_result->status = FS_DMABUF_PROBE_READY;
    snprintf(out_result->detail, sizeof(out_result->detail),
             "/dev/dma_heap/system CONTPTE ready");
    return FS_DMABUF_OK;
}

FS_CONTPTE_DEF int fs_dmabuf_alloc(fs_dmabuf_buf_t *out,
                                   size_t size,
                                   fs_dmabuf_heap_kind_t heap,
                                   uint32_t flags,
                                   const fs_dmabuf_ops_t *ops)
{
    const char *path;
    const fs_dmabuf_ops_t *active_ops;
    size_t aligned_size;
    int heap_fd;
    int buf_fd = -1;
    void *mapped = NULL;
    int sys_err = 0;
    int close_err = 0;

    if (out == NULL || size == 0U) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    out->heap = heap;
    out->flags = flags;

    path = fs_dmabuf_heap_path(heap);
    if (path == NULL) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    if (heap == FS_DMABUF_HEAP_SYSTEM_UNCACHED &&
        (flags & FS_DMABUF_ALLOW_UNCACHED) == 0U) {
        return FS_DMABUF_ERR_UNCACHED_BLOCKED;
    }

    aligned_size = fs_single_resolve_size(size, flags);
    if (aligned_size == 0U) {
        return FS_DMABUF_ERR_OVERFLOW;
    }

    active_ops = (ops != NULL) ? ops : fs_dmabuf_default_ops();
    if (active_ops == NULL || active_ops->open_heap == NULL ||
        active_ops->alloc_dmabuf == NULL || active_ops->close_fd == NULL) {
        return FS_DMABUF_ERR_UNAVAILABLE;
    }
    if ((flags & FS_DMABUF_FLAG_NO_MMAP) == 0U &&
        (active_ops->mmap_buf == NULL || active_ops->munmap_buf == NULL)) {
        return FS_DMABUF_ERR_UNAVAILABLE;
    }

    heap_fd = active_ops->open_heap(active_ops->ctx, path, 0, &sys_err);
    if (heap_fd < 0) {
        out->last_errno = sys_err;
        return (sys_err == EACCES || sys_err == EPERM)
            ? FS_DMABUF_ERR_SELINUX_DENIED
            : FS_DMABUF_ERR_OPEN;
    }

    if (active_ops->alloc_dmabuf(active_ops->ctx, heap_fd, aligned_size, 0U, 0ULL,
                                 &buf_fd, &sys_err) < 0) {
        out->last_errno = sys_err;
        (void)active_ops->close_fd(active_ops->ctx, heap_fd, &close_err);
        return FS_DMABUF_ERR_IOCTL;
    }
    (void)active_ops->close_fd(active_ops->ctx, heap_fd, &close_err);
    if (buf_fd < 0) {
        return FS_DMABUF_ERR_IOCTL;
    }

    if ((flags & FS_DMABUF_FLAG_NO_MMAP) == 0U) {
        mapped = active_ops->mmap_buf(
            active_ops->ctx, aligned_size,
            FS_DMABUF_PROT_READ | FS_DMABUF_PROT_WRITE, FS_DMABUF_MAP_SHARED,
            buf_fd, 0ULL, &sys_err);
        if (mapped == NULL) {
            out->last_errno = sys_err;
            (void)active_ops->close_fd(active_ops->ctx, buf_fd, &close_err);
            return FS_DMABUF_ERR_MMAP;
        }
    }

    out->ptr = mapped;
    out->size = aligned_size;
    out->requested_size = size;
    out->fd = buf_fd;
    out->ops = active_ops;
    return FS_DMABUF_OK;
}

FS_CONTPTE_DEF int fs_dmabuf_contpte_alloc_or_fallback(fs_dmabuf_buf_t *out,
                                                       size_t size,
                                                       fs_dmabuf_heap_kind_t heap,
                                                       uint32_t flags,
                                                       const fs_dmabuf_ops_t *ops)
{
    uint32_t eff_flags;
    int rc;
    int saved_errno;
    size_t aligned_size;
    size_t align;
    void *ptr = NULL;
    void *raw = NULL;

    if (out == NULL || size == 0U) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    if (heap == FS_DMABUF_HEAP_SYSTEM_UNCACHED &&
        (flags & FS_DMABUF_ALLOW_UNCACHED) == 0U) {
        memset(out, 0, sizeof(*out));
        out->fd = -1;
        out->heap = heap;
        out->flags = flags;
        return FS_DMABUF_ERR_UNCACHED_BLOCKED;
    }

    eff_flags = ((flags & FS_DMABUF_ALIGN_2M) == 0U)
        ? (flags | FS_DMABUF_ALIGN_CONTPTE)
        : flags;
    rc = fs_dmabuf_alloc(out, size, heap, eff_flags, ops);
    if (rc == FS_DMABUF_OK) {
        return FS_DMABUF_OK;
    }
    if (rc == FS_DMABUF_ERR_INVALID_ARG || rc == FS_DMABUF_ERR_OVERFLOW ||
        rc == FS_DMABUF_ERR_UNCACHED_BLOCKED) {
        return rc;
    }

    saved_errno = out->last_errno;
    aligned_size = fs_single_resolve_size(size, eff_flags);
    if (aligned_size == 0U) {
        return FS_DMABUF_ERR_OVERFLOW;
    }
    align = ((eff_flags & FS_DMABUF_ALIGN_2M) != 0U)
        ? FS_DMABUF_PAGE_2M
        : FS_DMABUF_PAGE_CONTPTE;
    if ((eff_flags & FS_DMABUF_FLAG_NO_MMAP) == 0U) {
        int fb_rc = fs_single_alloc_aligned_fallback(aligned_size, align, &ptr, &raw);
        if (fb_rc != FS_DMABUF_OK) {
            return fb_rc;
        }
    }

    memset(out, 0, sizeof(*out));
    out->ptr = ptr;
    out->fallback_raw_ptr = raw;
    out->size = aligned_size;
    out->requested_size = size;
    out->fd = -1;
    out->heap = heap;
    out->flags = eff_flags;
    out->used_fallback = true;
    out->last_errno = saved_errno;
    if (rc == FS_DMABUF_ERR_SELINUX_DENIED ||
        saved_errno == EACCES || saved_errno == EPERM) {
        out->fallback_reason = FS_DMABUF_PROBE_SELINUX_DENIED;
    } else if (rc == FS_DMABUF_ERR_IOCTL) {
        out->fallback_reason = FS_DMABUF_PROBE_IOCTL_FAILED;
    } else if (rc == FS_DMABUF_ERR_MMAP) {
        out->fallback_reason = FS_DMABUF_PROBE_MMAP_FAILED;
    } else {
        out->fallback_reason = FS_DMABUF_PROBE_UNAVAILABLE;
    }
    return FS_DMABUF_OK;
}

FS_CONTPTE_DEF void fs_dmabuf_free(fs_dmabuf_buf_t *buf)
{
    if (buf == NULL) {
        return;
    }
    if (buf->used_fallback) {
        free(buf->fallback_raw_ptr);
    } else {
        const fs_dmabuf_ops_t *ops =
            (buf->ops != NULL) ? buf->ops : fs_dmabuf_default_ops();
        int sys_err = 0;
        if (buf->ptr != NULL && ops != NULL && ops->munmap_buf != NULL) {
            (void)ops->munmap_buf(ops->ctx, buf->ptr, buf->size, &sys_err);
        }
        if (buf->fd >= 0 && ops != NULL && ops->close_fd != NULL) {
            (void)ops->close_fd(ops->ctx, buf->fd, &sys_err);
        }
    }
    buf->ptr = NULL;
    buf->fallback_raw_ptr = NULL;
    buf->size = 0U;
    buf->requested_size = 0U;
    buf->fd = -1;
    buf->used_fallback = false;
}

static int fs_single_sync_common(const fs_dmabuf_buf_t *buf,
                                 fs_dmabuf_sync_dir_t dir,
                                 uint64_t stage)
{
    const fs_dmabuf_ops_t *ops;
    int sys_err = 0;
    uint64_t flags;

    if (buf == NULL) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    if (dir != FS_DMABUF_SYNC_READ && dir != FS_DMABUF_SYNC_WRITE &&
        dir != FS_DMABUF_SYNC_RW) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    if (buf->used_fallback) {
        return FS_DMABUF_OK;
    }
    if (buf->fd < 0) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    ops = (buf->ops != NULL) ? buf->ops : fs_dmabuf_default_ops();
    if (ops == NULL || ops->sync_dmabuf == NULL) {
        return FS_DMABUF_ERR_UNAVAILABLE;
    }
    flags = ((uint64_t)dir & FS_SINGLE_SYNC_DIR_MASK) | stage;
    if (ops->sync_dmabuf(ops->ctx, buf->fd, flags, &sys_err) < 0) {
        return FS_DMABUF_ERR_IOCTL;
    }
    return FS_DMABUF_OK;
}

FS_CONTPTE_DEF int fs_dmabuf_sync_begin(const fs_dmabuf_buf_t *buf, fs_dmabuf_sync_dir_t dir)
{
    return fs_single_sync_common(buf, dir, FS_SINGLE_SYNC_STAGE_START);
}

FS_CONTPTE_DEF int fs_dmabuf_sync_end(const fs_dmabuf_buf_t *buf, fs_dmabuf_sync_dir_t dir)
{
    return fs_single_sync_common(buf, dir, FS_SINGLE_SYNC_STAGE_END);
}

#ifdef __cplusplus
}
#endif

#endif /* FS_CONTPTE_HEAP_IMPLEMENTATION */

#endif /* FREESCHED_SINGLE_FS_CONTPTE_HEAP_H */
