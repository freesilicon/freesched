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

#ifndef FREESCHED_FS_DMABUF_H
#define FREESCHED_FS_DMABUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Page and ARM64 CONTPTE coalescing geometry constants (bytes). */
#define FS_DMABUF_PAGE_4K ((size_t)4096U)
#define FS_DMABUF_PAGE_CONTPTE ((size_t)65536U)
#define FS_DMABUF_PAGE_2M ((size_t)2097152U)

/** Recommended pool/buffer thresholds for ARM64 CONTPTE coalescing. */
#define FS_DMABUF_CONTPTE_POOL_MIN_BYTES ((size_t)(512U * 1024U))
#define FS_DMABUF_CONTPTE_RECOMMENDED_BYTES FS_DMABUF_PAGE_2M

/** Portable mmap protection and sharing flags passed to fs_dmabuf_ops_t::mmap_buf. */
#define FS_DMABUF_PROT_READ (1U << 0)
#define FS_DMABUF_PROT_WRITE (1U << 1)
#define FS_DMABUF_MAP_SHARED (1U << 0)

/** Allocation flags for fs_dmabuf_alloc / fs_dmabuf_contpte_alloc_or_fallback. */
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

/**
 * Pluggable OS backend for /dev/dma_heap/system and DMA-BUF FD operations.
 * On Linux, pass NULL to use the kernel backend. On non-Linux hosts or in
 * unit tests, supply a mock fs_dmabuf_ops_t table.
 */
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

#define FS_DMABUF_MOCK_MAX_FDS 64

typedef struct fs_dmabuf_mock_slot {
    int in_use;
    int is_heap;
    int mapped;
    void *raw_mem;
    void *mapped_ptr;
    size_t size;
} fs_dmabuf_mock_slot_t;

typedef struct fs_dmabuf_mock {
    int fail_open_errno;
    int fail_ioctl_errno;
    int fail_mmap_errno;
    int fail_sync_errno;
    uint64_t open_calls;
    uint64_t alloc_calls;
    uint64_t sync_begin_calls;
    uint64_t sync_end_calls;
    uint64_t mmap_calls;
    uint64_t munmap_calls;
    uint64_t close_calls;
    int open_fd_count;
    int active_mmap_count;
    char last_heap_path[64];
    fs_dmabuf_mock_slot_t slots[FS_DMABUF_MOCK_MAX_FDS];
    fs_dmabuf_ops_t ops;
} fs_dmabuf_mock_t;

/** Overflow-safe CONTPTE (64 KiB / 2 MiB) alignment helpers. */
size_t fs_dmabuf_align_up(size_t value, size_t align);
size_t fs_dmabuf_align_contpte(size_t value);
size_t fs_dmabuf_align_2m(size_t value);
bool fs_dmabuf_is_aligned(size_t value, size_t align);
bool fs_dmabuf_size_qualifies_contpte(size_t size);

/** Diagnostics & heap paths. */
const char *fs_dmabuf_heap_path(fs_dmabuf_heap_kind_t heap);
const char *fs_dmabuf_strerror(int err);
const char *fs_dmabuf_probe_status_name(fs_dmabuf_probe_status_t status);
const fs_dmabuf_ops_t *fs_dmabuf_default_ops(void);

/**
 * Runtime /dev/dma_heap/system + SELinux + ioctl + mmap probe.
 * Cleanly closes any temporary FDs and mappings before returning.
 */
int fs_dmabuf_probe_contpte(const fs_dmabuf_ops_t *ops,
                            fs_dmabuf_probe_result_t *out_result);

/**
 * Allocate and optionally mmap a DMA-BUF from the chosen heap.
 *
 * Default-ON cliff guard: FS_DMABUF_HEAP_SYSTEM_UNCACHED fails closed with
 * FS_DMABUF_ERR_UNCACHED_BLOCKED (~46.2x BW / ~85.3x latency cliff) unless
 * FS_DMABUF_ALLOW_UNCACHED is explicitly set in flags.
 */
int fs_dmabuf_alloc(fs_dmabuf_buf_t *out,
                    size_t size,
                    fs_dmabuf_heap_kind_t heap,
                    uint32_t flags,
                    const fs_dmabuf_ops_t *ops);

/**
 * Allocate CONTPTE-aligned DMA-BUF or silently fall back to aligned stock
 * host memory when /dev/dma_heap/system is blocked by SELinux or unavailable.
 *
 * Sets `out->used_fallback = true` on fallback. Still fails closed on
 * FS_DMABUF_HEAP_SYSTEM_UNCACHED without FS_DMABUF_ALLOW_UNCACHED.
 */
int fs_dmabuf_contpte_alloc_or_fallback(fs_dmabuf_buf_t *out,
                                        size_t size,
                                        fs_dmabuf_heap_kind_t heap,
                                        uint32_t flags,
                                        const fs_dmabuf_ops_t *ops);

void fs_dmabuf_free(fs_dmabuf_buf_t *buf);

int fs_dmabuf_sync_begin(const fs_dmabuf_buf_t *buf, fs_dmabuf_sync_dir_t dir);
int fs_dmabuf_sync_end(const fs_dmabuf_buf_t *buf, fs_dmabuf_sync_dir_t dir);

/** Reusable pre-pinned bump arena (supports silent stock fallback when flagged). */
int fs_dmabuf_arena_init(fs_dmabuf_arena_t *arena,
                           size_t capacity,
                           fs_dmabuf_heap_kind_t heap,
                           uint32_t flags,
                           const fs_dmabuf_ops_t *ops);
void *fs_dmabuf_arena_alloc(fs_dmabuf_arena_t *arena, size_t size, size_t align);
void fs_dmabuf_arena_reset(fs_dmabuf_arena_t *arena);
void fs_dmabuf_arena_destroy(fs_dmabuf_arena_t *arena);
int fs_dmabuf_arena_sync_begin(const fs_dmabuf_arena_t *arena, fs_dmabuf_sync_dir_t dir);
int fs_dmabuf_arena_sync_end(const fs_dmabuf_arena_t *arena, fs_dmabuf_sync_dir_t dir);

/** Host mock lifecycle helpers. */
void fs_dmabuf_mock_init(fs_dmabuf_mock_t *mock);
void fs_dmabuf_mock_reset_stats(fs_dmabuf_mock_t *mock);
void fs_dmabuf_mock_destroy(fs_dmabuf_mock_t *mock);
const fs_dmabuf_ops_t *fs_dmabuf_mock_ops(fs_dmabuf_mock_t *mock);

#ifdef __cplusplus
}
#endif

#endif /* FREESCHED_FS_DMABUF_H */
