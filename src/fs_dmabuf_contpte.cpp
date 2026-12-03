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

#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "freesched/fs_dmabuf.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __linux__
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__has_include)
#if __has_include(<linux/dma-heap.h>)
#include <linux/dma-heap.h>
#define FS_HAVE_LINUX_DMA_HEAP_H 1
#endif
#if __has_include(<linux/dma-buf.h>)
#include <linux/dma-buf.h>
#define FS_HAVE_LINUX_DMA_BUF_H 1
#endif
#endif

#ifndef FS_HAVE_LINUX_DMA_HEAP_H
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

#ifndef FS_HAVE_LINUX_DMA_BUF_H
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

static_assert(sizeof(struct dma_heap_allocation_data) == 24,
              "dma_heap_allocation_data ABI size must be 24 bytes");
static_assert(sizeof(struct dma_buf_sync) == 8,
              "dma_buf_sync ABI size must be 8 bytes");
#endif /* __linux__ */

namespace {

constexpr uint64_t kSyncStageStart = 0ULL;
constexpr uint64_t kSyncStageEnd = (1ULL << 2);
constexpr uint64_t kSyncDirMask = 3ULL;
constexpr int kMockFdBase = 100;

bool is_pow2(size_t value)
{
    return value != 0U && (value & (value - 1U)) == 0U;
}

size_t resolve_alloc_size(size_t requested, uint32_t flags)
{
    if ((flags & FS_DMABUF_ALIGN_2M) != 0U) {
        return fs_dmabuf_align_2m(requested);
    }
    if ((flags & FS_DMABUF_ALIGN_CONTPTE) != 0U) {
        return fs_dmabuf_align_contpte(requested);
    }
    return fs_dmabuf_align_up(requested, FS_DMABUF_PAGE_4K);
}

int sync_common(const fs_dmabuf_buf_t *buf, fs_dmabuf_sync_dir_t dir, uint64_t stage)
{
    if (buf == nullptr) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    if (dir != FS_DMABUF_SYNC_READ && dir != FS_DMABUF_SYNC_WRITE &&
        dir != FS_DMABUF_SYNC_RW) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    if (buf->used_fallback) {
        /* Host fallback memory is CPU-coherent; DMA-BUF sync is a clean no-op. */
        return FS_DMABUF_OK;
    }
    if (buf->fd < 0) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }

    const fs_dmabuf_ops_t *ops =
        (buf->ops != nullptr) ? buf->ops : fs_dmabuf_default_ops();
    if (ops == nullptr || ops->sync_dmabuf == nullptr) {
        return FS_DMABUF_ERR_UNAVAILABLE;
    }

    int sys_err = 0;
    const uint64_t flags = (static_cast<uint64_t>(dir) & kSyncDirMask) | stage;
    if (ops->sync_dmabuf(ops->ctx, buf->fd, flags, &sys_err) < 0) {
        return FS_DMABUF_ERR_IOCTL;
    }
    return FS_DMABUF_OK;
}

int alloc_aligned_fallback(size_t aligned_size,
                           size_t align,
                           void **out_ptr,
                           void **out_raw)
{
    *out_ptr = nullptr;
    *out_raw = nullptr;

    if (!is_pow2(align) || aligned_size == 0U) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
#if defined(__APPLE__) || (defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L)
    if (align >= sizeof(void *)) {
        void *mem = nullptr;
        if (posix_memalign(&mem, align, aligned_size) != 0 || mem == nullptr) {
            return FS_DMABUF_ERR_OOM;
        }
        std::memset(mem, 0, aligned_size);
        *out_ptr = mem;
        *out_raw = mem;
        return FS_DMABUF_OK;
    }
#endif
    if (aligned_size > SIZE_MAX - align) {
        return FS_DMABUF_ERR_OVERFLOW;
    }
    void *raw = std::calloc(1U, aligned_size + align);
    if (raw == nullptr) {
        return FS_DMABUF_ERR_OOM;
    }
    const uintptr_t mask = static_cast<uintptr_t>(align - 1U);
    const uintptr_t addr = (reinterpret_cast<uintptr_t>(raw) + mask) & ~mask;
    *out_ptr = reinterpret_cast<void *>(addr);
    *out_raw = raw;
    return FS_DMABUF_OK;
}

#ifdef __linux__
int linux_open_heap(void *ctx, const char *path, int flags, int *out_errno)
{
    (void)ctx;
    (void)flags;
    int fd = -1;
    do {
        fd = open(path, O_RDONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);

    if (fd < 0 && out_errno != nullptr) {
        *out_errno = errno;
    }
    return fd;
}

int linux_alloc_dmabuf(void *ctx,
                       int heap_fd,
                       size_t len,
                       uint32_t fd_flags,
                       uint64_t heap_flags,
                       int *out_buf_fd,
                       int *out_errno)
{
    (void)ctx;
    (void)fd_flags;
    struct dma_heap_allocation_data data;
    std::memset(&data, 0, sizeof(data));
    data.len = static_cast<uint64_t>(len);
    data.fd_flags = static_cast<uint32_t>(O_RDWR | O_CLOEXEC);
    data.heap_flags = heap_flags;

    int rc = -1;
    do {
        rc = ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data);
    } while (rc < 0 && (errno == EINTR || errno == EAGAIN));

    if (rc < 0) {
        if (out_errno != nullptr) {
            *out_errno = errno;
        }
        return -1;
    }
    *out_buf_fd = static_cast<int>(data.fd);
    return 0;
}

int linux_sync_dmabuf(void *ctx, int buf_fd, uint64_t sync_flags, int *out_errno)
{
    (void)ctx;
    struct dma_buf_sync sync_arg;
    sync_arg.flags = sync_flags;

    int rc = -1;
    do {
        rc = ioctl(buf_fd, DMA_BUF_IOCTL_SYNC, &sync_arg);
    } while (rc < 0 && (errno == EINTR || errno == EAGAIN));

    if (rc < 0 && out_errno != nullptr) {
        *out_errno = errno;
    }
    return (rc < 0) ? -1 : 0;
}

void *linux_mmap_buf(void *ctx,
                     size_t len,
                     uint32_t prot,
                     uint32_t flags,
                     int buf_fd,
                     uint64_t offset,
                     int *out_errno)
{
    (void)ctx;
    int sys_prot = 0;
    int sys_flags = 0;

    if ((prot & FS_DMABUF_PROT_READ) != 0U) {
        sys_prot |= PROT_READ;
    }
    if ((prot & FS_DMABUF_PROT_WRITE) != 0U) {
        sys_prot |= PROT_WRITE;
    }
    if ((flags & FS_DMABUF_MAP_SHARED) != 0U) {
        sys_flags |= MAP_SHARED;
    }

    void *ptr = mmap(nullptr, len, sys_prot, sys_flags, buf_fd, static_cast<off_t>(offset));
    if (ptr == MAP_FAILED) {
        if (out_errno != nullptr) {
            *out_errno = errno;
        }
        return nullptr;
    }
    return ptr;
}

int linux_munmap_buf(void *ctx, void *addr, size_t len, int *out_errno)
{
    (void)ctx;
    int rc = munmap(addr, len);
    if (rc < 0 && out_errno != nullptr) {
        *out_errno = errno;
    }
    return (rc < 0) ? -1 : 0;
}

int linux_close_fd(void *ctx, int fd, int *out_errno)
{
    (void)ctx;
    int rc = close(fd);
    if (rc < 0 && errno == EINTR) {
        rc = 0;
    }
    if (rc < 0 && out_errno != nullptr) {
        *out_errno = errno;
    }
    return (rc < 0) ? -1 : 0;
}

const fs_dmabuf_ops_t kLinuxOps = {
    nullptr,
    linux_open_heap,
    linux_alloc_dmabuf,
    linux_sync_dmabuf,
    linux_mmap_buf,
    linux_munmap_buf,
    linux_close_fd
};
#endif

fs_dmabuf_mock_slot_t *mock_slot_for_fd(fs_dmabuf_mock_t *mock, int fd)
{
    if (mock == nullptr || fd < kMockFdBase) {
        return nullptr;
    }
    const int idx = fd - kMockFdBase;
    if (idx >= FS_DMABUF_MOCK_MAX_FDS || !mock->slots[idx].in_use) {
        return nullptr;
    }
    return &mock->slots[idx];
}

int mock_alloc_slot(fs_dmabuf_mock_t *mock)
{
    for (int i = 0; i < FS_DMABUF_MOCK_MAX_FDS; ++i) {
        if (!mock->slots[i].in_use) {
            std::memset(&mock->slots[i], 0, sizeof(mock->slots[i]));
            mock->slots[i].in_use = 1;
            mock->open_fd_count += 1;
            return i + kMockFdBase;
        }
    }
    return -1;
}

int mock_open_heap(void *ctx, const char *path, int flags, int *out_errno)
{
    (void)flags;
    auto *mock = static_cast<fs_dmabuf_mock_t *>(ctx);
    if (mock == nullptr || path == nullptr) {
        if (out_errno != nullptr) {
            *out_errno = EINVAL;
        }
        return -1;
    }

    mock->open_calls += 1ULL;
    size_t len = std::strlen(path);
    if (len >= sizeof(mock->last_heap_path)) {
        len = sizeof(mock->last_heap_path) - 1U;
    }
    std::memcpy(mock->last_heap_path, path, len);
    mock->last_heap_path[len] = '\0';

    if (mock->fail_open_errno != 0) {
        if (out_errno != nullptr) {
            *out_errno = mock->fail_open_errno;
        }
        return -1;
    }

    const int fd = mock_alloc_slot(mock);
    if (fd < 0) {
        if (out_errno != nullptr) {
            *out_errno = EMFILE;
        }
        return -1;
    }
    mock->slots[fd - kMockFdBase].is_heap = 1;
    return fd;
}

int mock_alloc_dmabuf(void *ctx,
                      int heap_fd,
                      size_t len,
                      uint32_t fd_flags,
                      uint64_t heap_flags,
                      int *out_buf_fd,
                      int *out_errno)
{
    (void)fd_flags;
    (void)heap_flags;
    auto *mock = static_cast<fs_dmabuf_mock_t *>(ctx);
    if (mock == nullptr || out_buf_fd == nullptr || len == 0U) {
        if (out_errno != nullptr) {
            *out_errno = EINVAL;
        }
        return -1;
    }

    mock->alloc_calls += 1ULL;
    fs_dmabuf_mock_slot_t *heap_slot = mock_slot_for_fd(mock, heap_fd);
    if (heap_slot == nullptr || !heap_slot->is_heap) {
        if (out_errno != nullptr) {
            *out_errno = EBADF;
        }
        return -1;
    }

    if (mock->fail_ioctl_errno != 0) {
        if (out_errno != nullptr) {
            *out_errno = mock->fail_ioctl_errno;
        }
        return -1;
    }

    const int buf_fd = mock_alloc_slot(mock);
    if (buf_fd < 0) {
        if (out_errno != nullptr) {
            *out_errno = EMFILE;
        }
        return -1;
    }
    mock->slots[buf_fd - kMockFdBase].is_heap = 0;
    mock->slots[buf_fd - kMockFdBase].size = len;
    *out_buf_fd = buf_fd;
    return 0;
}

int mock_sync_dmabuf(void *ctx, int buf_fd, uint64_t sync_flags, int *out_errno)
{
    auto *mock = static_cast<fs_dmabuf_mock_t *>(ctx);
    fs_dmabuf_mock_slot_t *slot = mock_slot_for_fd(mock, buf_fd);
    if (slot == nullptr || slot->is_heap) {
        if (out_errno != nullptr) {
            *out_errno = EBADF;
        }
        return -1;
    }
    if (mock->fail_sync_errno != 0) {
        if (out_errno != nullptr) {
            *out_errno = mock->fail_sync_errno;
        }
        return -1;
    }
    if ((sync_flags & kSyncStageEnd) != 0ULL) {
        mock->sync_end_calls += 1ULL;
    } else {
        mock->sync_begin_calls += 1ULL;
    }
    return 0;
}

void *mock_mmap_buf(void *ctx,
                    size_t len,
                    uint32_t prot,
                    uint32_t flags,
                    int buf_fd,
                    uint64_t offset,
                    int *out_errno)
{
    (void)prot;
    (void)flags;
    (void)offset;
    auto *mock = static_cast<fs_dmabuf_mock_t *>(ctx);
    if (mock == nullptr) {
        return nullptr;
    }
    mock->mmap_calls += 1ULL;

    fs_dmabuf_mock_slot_t *slot = mock_slot_for_fd(mock, buf_fd);
    if (slot == nullptr || slot->is_heap || len == 0U || len > slot->size) {
        if (out_errno != nullptr) {
            *out_errno = EINVAL;
        }
        return nullptr;
    }
    if (mock->fail_mmap_errno != 0) {
        if (out_errno != nullptr) {
            *out_errno = mock->fail_mmap_errno;
        }
        return nullptr;
    }

    const size_t pad = FS_DMABUF_PAGE_CONTPTE;
    if (len > SIZE_MAX - pad) {
        if (out_errno != nullptr) {
            *out_errno = ENOMEM;
        }
        return nullptr;
    }
    void *raw = std::calloc(1U, len + pad);
    if (raw == nullptr) {
        if (out_errno != nullptr) {
            *out_errno = ENOMEM;
        }
        return nullptr;
    }
    const uintptr_t aligned_addr =
        (reinterpret_cast<uintptr_t>(raw) + static_cast<uintptr_t>(pad - 1U)) &
        ~static_cast<uintptr_t>(pad - 1U);
    slot->raw_mem = raw;
    slot->mapped_ptr = reinterpret_cast<void *>(aligned_addr);
    slot->mapped = 1;
    mock->active_mmap_count += 1;
    return slot->mapped_ptr;
}

int mock_munmap_buf(void *ctx, void *addr, size_t len, int *out_errno)
{
    (void)len;
    auto *mock = static_cast<fs_dmabuf_mock_t *>(ctx);
    if (mock == nullptr || addr == nullptr) {
        if (out_errno != nullptr) {
            *out_errno = EINVAL;
        }
        return -1;
    }
    mock->munmap_calls += 1ULL;
    for (int i = 0; i < FS_DMABUF_MOCK_MAX_FDS; ++i) {
        if (mock->slots[i].in_use && mock->slots[i].mapped &&
            mock->slots[i].mapped_ptr == addr) {
            std::free(mock->slots[i].raw_mem);
            mock->slots[i].raw_mem = nullptr;
            mock->slots[i].mapped_ptr = nullptr;
            mock->slots[i].mapped = 0;
            mock->active_mmap_count -= 1;
            return 0;
        }
    }
    if (out_errno != nullptr) {
        *out_errno = EINVAL;
    }
    return -1;
}

int mock_close_fd(void *ctx, int fd, int *out_errno)
{
    auto *mock = static_cast<fs_dmabuf_mock_t *>(ctx);
    fs_dmabuf_mock_slot_t *slot = mock_slot_for_fd(mock, fd);
    if (slot == nullptr) {
        if (out_errno != nullptr) {
            *out_errno = EBADF;
        }
        return -1;
    }
    mock->close_calls += 1ULL;
    if (slot->mapped) {
        std::free(slot->raw_mem);
        slot->raw_mem = nullptr;
        slot->mapped_ptr = nullptr;
        slot->mapped = 0;
        mock->active_mmap_count -= 1;
    }
    slot->in_use = 0;
    mock->open_fd_count -= 1;
    return 0;
}

} // namespace

size_t fs_dmabuf_align_up(size_t value, size_t align)
{
    if (!is_pow2(align) || value == 0U) {
        return 0U;
    }
    const size_t rem = value & (align - 1U);
    if (rem == 0U) {
        return value;
    }
    const size_t add = align - rem;
    if (value > SIZE_MAX - add) {
        return 0U;
    }
    return value + add;
}

size_t fs_dmabuf_align_contpte(size_t value)
{
    return fs_dmabuf_align_up(value, FS_DMABUF_PAGE_CONTPTE);
}

size_t fs_dmabuf_align_2m(size_t value)
{
    return fs_dmabuf_align_up(value, FS_DMABUF_PAGE_2M);
}

bool fs_dmabuf_is_aligned(size_t value, size_t align)
{
    if (!is_pow2(align)) {
        return false;
    }
    return (value & (align - 1U)) == 0U;
}

bool fs_dmabuf_size_qualifies_contpte(size_t size)
{
    return size >= FS_DMABUF_CONTPTE_POOL_MIN_BYTES &&
           fs_dmabuf_align_contpte(size) != 0U;
}

const char *fs_dmabuf_heap_path(fs_dmabuf_heap_kind_t heap)
{
    switch (heap) {
    case FS_DMABUF_HEAP_SYSTEM:
        return "/dev/dma_heap/system";
    case FS_DMABUF_HEAP_SYSTEM_UNCACHED:
        return "/dev/dma_heap/system-uncached";
    default:
        return nullptr;
    }
}

const char *fs_dmabuf_strerror(int err)
{
    switch (err) {
    case FS_DMABUF_OK:
        return "ok";
    case FS_DMABUF_ERR_INVALID_ARG:
        return "invalid argument";
    case FS_DMABUF_ERR_OVERFLOW:
        return "size alignment overflow";
    case FS_DMABUF_ERR_UNCACHED_BLOCKED:
        return "system-uncached heap blocked by default (~46.2x BW / ~85.3x latency cliff)";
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

const char *fs_dmabuf_probe_status_name(fs_dmabuf_probe_status_t status)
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

const fs_dmabuf_ops_t *fs_dmabuf_default_ops(void)
{
#ifdef __linux__
    return &kLinuxOps;
#else
    return nullptr;
#endif
}

int fs_dmabuf_probe_contpte(const fs_dmabuf_ops_t *ops,
                            fs_dmabuf_probe_result_t *out_result)
{
    if (out_result == nullptr) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    std::memset(out_result, 0, sizeof(*out_result));

    const fs_dmabuf_ops_t *active_ops =
        (ops != nullptr) ? ops : fs_dmabuf_default_ops();
    if (active_ops == nullptr || active_ops->open_heap == nullptr ||
        active_ops->alloc_dmabuf == nullptr || active_ops->mmap_buf == nullptr ||
        active_ops->munmap_buf == nullptr || active_ops->close_fd == nullptr) {
        out_result->status = FS_DMABUF_PROBE_UNAVAILABLE;
        out_result->probe_errno = ENOSYS;
        std::snprintf(out_result->detail, sizeof(out_result->detail),
                      "dma_heap backend unavailable on host OS");
        return FS_DMABUF_OK;
    }

    int sys_err = 0;
    int close_err = 0;
    const int heap_fd =
        active_ops->open_heap(active_ops->ctx, "/dev/dma_heap/system", 0, &sys_err);
    if (heap_fd < 0) {
        out_result->probe_errno = sys_err;
        if (sys_err == EACCES || sys_err == EPERM) {
            out_result->status = FS_DMABUF_PROBE_SELINUX_DENIED;
            out_result->heap_device_present = true;
            out_result->selinux_blocked = true;
            std::snprintf(out_result->detail, sizeof(out_result->detail),
                          "open(/dev/dma_heap/system) denied (SELinux/EACCES)");
        } else {
            out_result->status = FS_DMABUF_PROBE_UNAVAILABLE;
            out_result->heap_device_present = false;
            std::snprintf(out_result->detail, sizeof(out_result->detail),
                          "/dev/dma_heap/system unavailable (errno=%d)", sys_err);
        }
        return FS_DMABUF_OK;
    }

    out_result->heap_device_present = true;
    out_result->open_ok = true;

    int buf_fd = -1;
    const int alloc_rc = active_ops->alloc_dmabuf(
        active_ops->ctx, heap_fd, FS_DMABUF_PAGE_CONTPTE, 0U, 0ULL, &buf_fd, &sys_err);
    (void)active_ops->close_fd(active_ops->ctx, heap_fd, &close_err);

    if (alloc_rc < 0 || buf_fd < 0) {
        out_result->probe_errno = sys_err;
        if (sys_err == EACCES || sys_err == EPERM) {
            out_result->status = FS_DMABUF_PROBE_SELINUX_DENIED;
            out_result->selinux_blocked = true;
            std::snprintf(out_result->detail, sizeof(out_result->detail),
                          "DMA_HEAP_IOCTL_ALLOC denied (errno=%d)", sys_err);
        } else {
            out_result->status = FS_DMABUF_PROBE_IOCTL_FAILED;
            std::snprintf(out_result->detail, sizeof(out_result->detail),
                          "DMA_HEAP_IOCTL_ALLOC failed (errno=%d)", sys_err);
        }
        return FS_DMABUF_OK;
    }
    out_result->ioctl_ok = true;

    void *mapped = active_ops->mmap_buf(
        active_ops->ctx, FS_DMABUF_PAGE_CONTPTE,
        FS_DMABUF_PROT_READ | FS_DMABUF_PROT_WRITE, FS_DMABUF_MAP_SHARED,
        buf_fd, 0ULL, &sys_err);
    if (mapped == nullptr) {
        out_result->probe_errno = sys_err;
        out_result->status = FS_DMABUF_PROBE_MMAP_FAILED;
        (void)active_ops->close_fd(active_ops->ctx, buf_fd, &close_err);
        std::snprintf(out_result->detail, sizeof(out_result->detail),
                      "dma_buf mmap failed (errno=%d)", sys_err);
        return FS_DMABUF_OK;
    }

    out_result->mmap_ok = true;
    (void)active_ops->munmap_buf(active_ops->ctx, mapped, FS_DMABUF_PAGE_CONTPTE, &close_err);
    (void)active_ops->close_fd(active_ops->ctx, buf_fd, &close_err);
    out_result->status = FS_DMABUF_PROBE_READY;
    std::snprintf(out_result->detail, sizeof(out_result->detail),
                  "/dev/dma_heap/system CONTPTE ready");
    return FS_DMABUF_OK;
}

int fs_dmabuf_alloc(fs_dmabuf_buf_t *out,
                    size_t size,
                    fs_dmabuf_heap_kind_t heap,
                    uint32_t flags,
                    const fs_dmabuf_ops_t *ops)
{
    if (out == nullptr || size == 0U) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }

    std::memset(out, 0, sizeof(*out));
    out->fd = -1;
    out->heap = heap;
    out->flags = flags;

    const char *path = fs_dmabuf_heap_path(heap);
    if (path == nullptr) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }

    /* Fail closed on system-uncached cliff (~46.2x BW / ~85.3x latency). */
    if (heap == FS_DMABUF_HEAP_SYSTEM_UNCACHED &&
        (flags & FS_DMABUF_ALLOW_UNCACHED) == 0U) {
        return FS_DMABUF_ERR_UNCACHED_BLOCKED;
    }

    const size_t aligned_size = resolve_alloc_size(size, flags);
    if (aligned_size == 0U) {
        return FS_DMABUF_ERR_OVERFLOW;
    }

    const fs_dmabuf_ops_t *active_ops =
        (ops != nullptr) ? ops : fs_dmabuf_default_ops();
    if (active_ops == nullptr || active_ops->open_heap == nullptr ||
        active_ops->alloc_dmabuf == nullptr || active_ops->close_fd == nullptr) {
        return FS_DMABUF_ERR_UNAVAILABLE;
    }
    if ((flags & FS_DMABUF_FLAG_NO_MMAP) == 0U &&
        (active_ops->mmap_buf == nullptr || active_ops->munmap_buf == nullptr)) {
        return FS_DMABUF_ERR_UNAVAILABLE;
    }

    int sys_err = 0;
    int close_err = 0;
    const int heap_fd = active_ops->open_heap(active_ops->ctx, path, 0, &sys_err);
    if (heap_fd < 0) {
        out->last_errno = sys_err;
        if (sys_err == EACCES || sys_err == EPERM) {
            return FS_DMABUF_ERR_SELINUX_DENIED;
        }
        return FS_DMABUF_ERR_OPEN;
    }

    int buf_fd = -1;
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

    void *mapped = nullptr;
    if ((flags & FS_DMABUF_FLAG_NO_MMAP) == 0U) {
        mapped = active_ops->mmap_buf(
            active_ops->ctx, aligned_size,
            FS_DMABUF_PROT_READ | FS_DMABUF_PROT_WRITE, FS_DMABUF_MAP_SHARED,
            buf_fd, 0ULL, &sys_err);
        if (mapped == nullptr) {
            out->last_errno = sys_err;
            (void)active_ops->close_fd(active_ops->ctx, buf_fd, &close_err);
            return FS_DMABUF_ERR_MMAP;
        }
    }

    out->ptr = mapped;
    out->fallback_raw_ptr = nullptr;
    out->size = aligned_size;
    out->requested_size = size;
    out->fd = buf_fd;
    out->heap = heap;
    out->flags = flags;
    out->used_fallback = false;
    out->fallback_reason = FS_DMABUF_PROBE_READY;
    out->last_errno = 0;
    out->ops = active_ops;
    return FS_DMABUF_OK;
}

int fs_dmabuf_contpte_alloc_or_fallback(fs_dmabuf_buf_t *out,
                                        size_t size,
                                        fs_dmabuf_heap_kind_t heap,
                                        uint32_t flags,
                                        const fs_dmabuf_ops_t *ops)
{
    if (out == nullptr || size == 0U) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }

    if (heap == FS_DMABUF_HEAP_SYSTEM_UNCACHED &&
        (flags & FS_DMABUF_ALLOW_UNCACHED) == 0U) {
        std::memset(out, 0, sizeof(*out));
        out->fd = -1;
        out->heap = heap;
        out->flags = flags;
        return FS_DMABUF_ERR_UNCACHED_BLOCKED;
    }

    const uint32_t eff_flags =
        ((flags & FS_DMABUF_ALIGN_2M) == 0U)
            ? (flags | FS_DMABUF_ALIGN_CONTPTE)
            : flags;

    const int rc = fs_dmabuf_alloc(out, size, heap, eff_flags, ops);
    if (rc == FS_DMABUF_OK) {
        return FS_DMABUF_OK;
    }
    if (rc == FS_DMABUF_ERR_INVALID_ARG || rc == FS_DMABUF_ERR_OVERFLOW ||
        rc == FS_DMABUF_ERR_UNCACHED_BLOCKED) {
        return rc;
    }

    const int saved_errno = out->last_errno;
    const size_t aligned_size = resolve_alloc_size(size, eff_flags);
    if (aligned_size == 0U) {
        return FS_DMABUF_ERR_OVERFLOW;
    }

    const size_t align =
        ((eff_flags & FS_DMABUF_ALIGN_2M) != 0U)
            ? FS_DMABUF_PAGE_2M
            : FS_DMABUF_PAGE_CONTPTE;

    void *ptr = nullptr;
    void *raw = nullptr;
    if ((eff_flags & FS_DMABUF_FLAG_NO_MMAP) == 0U) {
        const int fb_rc = alloc_aligned_fallback(aligned_size, align, &ptr, &raw);
        if (fb_rc != FS_DMABUF_OK) {
            return fb_rc;
        }
    }

    std::memset(out, 0, sizeof(*out));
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
    out->ops = nullptr;
    return FS_DMABUF_OK;
}

void fs_dmabuf_free(fs_dmabuf_buf_t *buf)
{
    if (buf == nullptr) {
        return;
    }

    if (buf->used_fallback) {
        std::free(buf->fallback_raw_ptr);
    } else {
        const fs_dmabuf_ops_t *ops =
            (buf->ops != nullptr) ? buf->ops : fs_dmabuf_default_ops();
        int sys_err = 0;
        if (buf->ptr != nullptr && ops != nullptr && ops->munmap_buf != nullptr) {
            (void)ops->munmap_buf(ops->ctx, buf->ptr, buf->size, &sys_err);
        }
        if (buf->fd >= 0 && ops != nullptr && ops->close_fd != nullptr) {
            (void)ops->close_fd(ops->ctx, buf->fd, &sys_err);
        }
    }

    buf->ptr = nullptr;
    buf->fallback_raw_ptr = nullptr;
    buf->size = 0U;
    buf->requested_size = 0U;
    buf->fd = -1;
    buf->used_fallback = false;
}

int fs_dmabuf_sync_begin(const fs_dmabuf_buf_t *buf, fs_dmabuf_sync_dir_t dir)
{
    return sync_common(buf, dir, kSyncStageStart);
}

int fs_dmabuf_sync_end(const fs_dmabuf_buf_t *buf, fs_dmabuf_sync_dir_t dir)
{
    return sync_common(buf, dir, kSyncStageEnd);
}

int fs_dmabuf_arena_init(fs_dmabuf_arena_t *arena,
                           size_t capacity,
                           fs_dmabuf_heap_kind_t heap,
                           uint32_t flags,
                           const fs_dmabuf_ops_t *ops)
{
    if (arena == nullptr || capacity == 0U ||
        (flags & FS_DMABUF_FLAG_NO_MMAP) != 0U) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }

    std::memset(arena, 0, sizeof(*arena));
    arena->backing.fd = -1;

    const int rc = ((flags & FS_DMABUF_FLAG_ALLOW_FALLBACK) != 0U)
        ? fs_dmabuf_contpte_alloc_or_fallback(&arena->backing, capacity, heap, flags, ops)
        : fs_dmabuf_alloc(&arena->backing, capacity, heap, flags, ops);
    if (rc != FS_DMABUF_OK) {
        return rc;
    }

    arena->capacity = arena->backing.size;
    arena->offset = 0U;
    arena->peak_offset = 0U;
    arena->reset_count = 0ULL;
    return FS_DMABUF_OK;
}

void *fs_dmabuf_arena_alloc(fs_dmabuf_arena_t *arena, size_t size, size_t align)
{
    if (arena == nullptr || arena->backing.ptr == nullptr || size == 0U) {
        return nullptr;
    }

    const size_t eff_align = (align == 0U) ? 16U : align;
    if (!is_pow2(eff_align) || static_cast<size_t>(static_cast<uintptr_t>(eff_align)) != eff_align) {
        return nullptr;
    }

    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(arena->backing.ptr);
    if (arena->offset > arena->capacity ||
        base_addr > UINTPTR_MAX - static_cast<uintptr_t>(arena->offset)) {
        return nullptr;
    }

    const uintptr_t cur_addr = base_addr + static_cast<uintptr_t>(arena->offset);
    const uintptr_t mask = static_cast<uintptr_t>(eff_align - 1U);
    const uintptr_t rem = cur_addr & mask;
    const uintptr_t pad = (rem == 0U) ? 0U : (static_cast<uintptr_t>(eff_align) - rem);

    if (pad > static_cast<uintptr_t>(arena->capacity - arena->offset)) {
        return nullptr;
    }

    const size_t aligned_off = arena->offset + static_cast<size_t>(pad);
    if (size > arena->capacity - aligned_off) {
        return nullptr;
    }

    void *ptr = static_cast<uint8_t *>(arena->backing.ptr) + aligned_off;
    arena->offset = aligned_off + size;
    if (arena->offset > arena->peak_offset) {
        arena->peak_offset = arena->offset;
    }
    return ptr;
}

void fs_dmabuf_arena_reset(fs_dmabuf_arena_t *arena)
{
    if (arena == nullptr) {
        return;
    }
    arena->offset = 0U;
    arena->reset_count += 1ULL;
}

void fs_dmabuf_arena_destroy(fs_dmabuf_arena_t *arena)
{
    if (arena == nullptr) {
        return;
    }
    fs_dmabuf_free(&arena->backing);
    arena->capacity = 0U;
    arena->offset = 0U;
    arena->peak_offset = 0U;
}

int fs_dmabuf_arena_sync_begin(const fs_dmabuf_arena_t *arena, fs_dmabuf_sync_dir_t dir)
{
    if (arena == nullptr) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    return fs_dmabuf_sync_begin(&arena->backing, dir);
}

int fs_dmabuf_arena_sync_end(const fs_dmabuf_arena_t *arena, fs_dmabuf_sync_dir_t dir)
{
    if (arena == nullptr) {
        return FS_DMABUF_ERR_INVALID_ARG;
    }
    return fs_dmabuf_sync_end(&arena->backing, dir);
}

void fs_dmabuf_mock_init(fs_dmabuf_mock_t *mock)
{
    if (mock == nullptr) {
        return;
    }
    std::memset(mock, 0, sizeof(*mock));
    mock->ops.ctx = mock;
    mock->ops.open_heap = mock_open_heap;
    mock->ops.alloc_dmabuf = mock_alloc_dmabuf;
    mock->ops.sync_dmabuf = mock_sync_dmabuf;
    mock->ops.mmap_buf = mock_mmap_buf;
    mock->ops.munmap_buf = mock_munmap_buf;
    mock->ops.close_fd = mock_close_fd;
}

void fs_dmabuf_mock_reset_stats(fs_dmabuf_mock_t *mock)
{
    if (mock == nullptr) {
        return;
    }
    mock->open_calls = 0ULL;
    mock->alloc_calls = 0ULL;
    mock->sync_begin_calls = 0ULL;
    mock->sync_end_calls = 0ULL;
    mock->mmap_calls = 0ULL;
    mock->munmap_calls = 0ULL;
    mock->close_calls = 0ULL;
}

void fs_dmabuf_mock_destroy(fs_dmabuf_mock_t *mock)
{
    if (mock == nullptr) {
        return;
    }
    for (int i = 0; i < FS_DMABUF_MOCK_MAX_FDS; ++i) {
        if (mock->slots[i].in_use) {
            if (mock->slots[i].raw_mem != nullptr) {
                std::free(mock->slots[i].raw_mem);
            }
            std::memset(&mock->slots[i], 0, sizeof(mock->slots[i]));
        }
    }
    mock->open_fd_count = 0;
    mock->active_mmap_count = 0;
}

const fs_dmabuf_ops_t *fs_dmabuf_mock_ops(fs_dmabuf_mock_t *mock)
{
    return (mock != nullptr) ? &mock->ops : nullptr;
}
