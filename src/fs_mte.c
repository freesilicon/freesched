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

#include "freesched/fs_mte.h"

#include <errno.h>
#include <string.h>

#ifdef __linux__
#include <sys/auxv.h>
#include <sys/prctl.h>
#endif

#ifdef __BIONIC__
#include <malloc.h>
#endif

static int fs_mte_host_prctl(void *ctx,
                             int option,
                             unsigned long arg2,
                             unsigned long arg3,
                             unsigned long arg4,
                             unsigned long arg5,
                             int *out_errno)
{
    (void)ctx;
#ifdef __linux__
    int rc = prctl(option, arg2, arg3, arg4, arg5);
    if (out_errno != NULL) {
        *out_errno = (rc < 0) ? errno : 0;
    }
    return rc;
#else
    (void)option;
    (void)arg2;
    (void)arg3;
    (void)arg4;
    (void)arg5;
    if (out_errno != NULL) {
        *out_errno = ENOSYS;
    }
    return -1;
#endif
}

static unsigned long fs_mte_host_getauxval(void *ctx, unsigned long type)
{
    (void)ctx;
#ifdef __linux__
    return getauxval(type);
#else
    (void)type;
    return 0UL;
#endif
}

static int fs_mte_host_mallopt(void *ctx, int param, int value)
{
    (void)ctx;
#ifdef __BIONIC__
    return mallopt(param, value);
#else
    (void)param;
    (void)value;
    return 0;
#endif
}

void fs_mte_default_ops(fs_mte_ops_t *ops)
{
    if (ops == NULL) {
        return;
    }
    ops->ctx = NULL;
    ops->prctl_fn = fs_mte_host_prctl;
    ops->getauxval_fn = fs_mte_host_getauxval;
    ops->mallopt_fn = fs_mte_host_mallopt;
}

const char *fs_mte_strerror(int err)
{
    switch (err) {
    case FS_MTE_OK:
        return "ok";
    case FS_MTE_ERR_INVALID:
        return "invalid argument";
    case FS_MTE_ERR_SYSCALL:
        return "prctl syscall failed";
    case FS_MTE_ERR_UNSUPPORTED:
        return "MTE/TBI control unsupported on host";
    case FS_MTE_ERR_OPT_IN_REQUIRED:
        return "unsafe thread MTE disable requires compile-time FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE=1";
    case FS_MTE_ERR_VERIFY:
        return "tagged address control readback mismatch";
    default:
        return "unknown fs_mte error";
    }
}

int fs_mte_probe(const fs_mte_ops_t *ops, fs_mte_info_t *out_info)
{
    fs_mte_ops_t def_ops;
    const fs_mte_ops_t *use_ops = ops;
    unsigned long hwcap2 = 0UL;
    int err = 0;
    int rc;

    if (out_info == NULL) {
        return FS_MTE_ERR_INVALID;
    }
    memset(out_info, 0, sizeof(*out_info));

    if (use_ops == NULL) {
        fs_mte_default_ops(&def_ops);
        use_ops = &def_ops;
    }

    if (use_ops->getauxval_fn != NULL) {
        hwcap2 = use_ops->getauxval_fn(use_ops->ctx, FS_AT_HWCAP2);
        out_info->hwcap_mte = ((hwcap2 & FS_HWCAP2_MTE) != 0UL);
        out_info->hwcap_mte3 = ((hwcap2 & FS_HWCAP2_MTE3) != 0UL);
    }

    if (use_ops->prctl_fn == NULL) {
        out_info->last_errno = ENOSYS;
        return FS_MTE_ERR_UNSUPPORTED;
    }

    rc = use_ops->prctl_fn(
        use_ops->ctx, FS_PR_GET_TAGGED_ADDR_CTRL, 0UL, 0UL, 0UL, 0UL, &err);
    if (rc < 0) {
        out_info->last_errno = err;
        return (err == ENOSYS || err == EINVAL)
            ? FS_MTE_ERR_UNSUPPORTED
            : FS_MTE_ERR_SYSCALL;
    }

    out_info->prctl_supported = true;
    out_info->tagged_addr_ctrl = (unsigned long)rc;
    out_info->tagged_addr_enabled =
        ((out_info->tagged_addr_ctrl & FS_PR_TAGGED_ADDR_ENABLE) != 0UL);
    out_info->tcf_mode =
        (out_info->tagged_addr_ctrl & FS_PR_MTE_TCF_MASK) >> 1U;
    out_info->tag_mask = (uint16_t)(
        (out_info->tagged_addr_ctrl & FS_PR_MTE_TAG_MASK) >> FS_PR_MTE_TAG_SHIFT);
    out_info->last_errno = 0;
    return FS_MTE_OK;
}

uintptr_t fs_mte_untag_addr(uintptr_t addr)
{
    uint64_t val = (uint64_t)addr;
    if ((val & (UINT64_C(1) << 55U)) != 0U) {
        val |= UINT64_C(0xFF00000000000000);
    } else {
        val &= UINT64_C(0x00FFFFFFFFFFFFFF);
    }
    return (uintptr_t)val;
}

const void *fs_mte_untag_ptr(const void *ptr)
{
    if (ptr == NULL) {
        return NULL;
    }
    return (const void *)fs_mte_untag_addr((uintptr_t)ptr);
}

uint8_t fs_mte_ptr_tag(const void *ptr)
{
    uint64_t val = (uint64_t)(uintptr_t)ptr;
    return (uint8_t)((val >> 56U) & UINT64_C(0x0F));
}

uint8_t fs_mte_ptr_tbi_byte(const void *ptr)
{
    uint64_t val = (uint64_t)(uintptr_t)ptr;
    return (uint8_t)((val >> 56U) & UINT64_C(0xFF));
}

bool fs_mte_is_granule_aligned(const void *ptr)
{
    uintptr_t untagged = fs_mte_untag_addr((uintptr_t)ptr);
    return (untagged & (uintptr_t)(FS_MTE_GRANULE_BYTES - 1U)) == 0U;
}

size_t fs_mte_granule_align_up(size_t n)
{
    size_t rem;
    size_t add;

    if (n == 0U) {
        return 0U;
    }
    rem = n & (FS_MTE_GRANULE_BYTES - 1U);
    if (rem == 0U) {
        return n;
    }
    add = FS_MTE_GRANULE_BYTES - rem;
    if (n > SIZE_MAX - add) {
        return 0U;
    }
    return n + add;
}

bool fs_mte_ptr_equal_untagged(const void *a, const void *b)
{
    return fs_mte_untag_addr((uintptr_t)a) == fs_mte_untag_addr((uintptr_t)b);
}

uint64_t fs_mte_hash_ptr_untagged(const void *ptr)
{
    uint64_t x = (uint64_t)fs_mte_untag_addr((uintptr_t)ptr);
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27U)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31U);
}

int fs_mte_unsafe_disable_calling_thread(const fs_mte_ops_t *ops,
                                         unsigned long *out_prev_ctrl,
                                         bool also_disable_bionic_heap,
                                         int *out_errno)
{
#if defined(FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE) && (FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE == 1)
    fs_mte_ops_t def_ops;
    const fs_mte_ops_t *use_ops = ops;
    unsigned long prev = 0UL;
    unsigned long readback = 0UL;
    int err = 0;
    int rc;

    if (use_ops == NULL) {
        fs_mte_default_ops(&def_ops);
        use_ops = &def_ops;
    }
    if (use_ops->prctl_fn == NULL) {
        if (out_errno != NULL) {
            *out_errno = ENOSYS;
        }
        return FS_MTE_ERR_UNSUPPORTED;
    }

    rc = use_ops->prctl_fn(
        use_ops->ctx, FS_PR_GET_TAGGED_ADDR_CTRL, 0UL, 0UL, 0UL, 0UL, &err);
    if (rc < 0) {
        if (out_errno != NULL) {
            *out_errno = err;
        }
        return (err == ENOSYS || err == EINVAL)
            ? FS_MTE_ERR_UNSUPPORTED
            : FS_MTE_ERR_SYSCALL;
    }
    prev = (unsigned long)rc;
    if (out_prev_ctrl != NULL) {
        *out_prev_ctrl = prev;
    }

    if (also_disable_bionic_heap && use_ops->mallopt_fn != NULL) {
        (void)use_ops->mallopt_fn(
            use_ops->ctx, FS_M_BIONIC_SET_HEAP_TAGGING_LEVEL, 0);
    }

    err = 0;
    rc = use_ops->prctl_fn(
        use_ops->ctx, FS_PR_SET_TAGGED_ADDR_CTRL, 0UL, 0UL, 0UL, 0UL, &err);
    if (rc < 0) {
        if (out_errno != NULL) {
            *out_errno = err;
        }
        return (err == ENOSYS || err == EINVAL)
            ? FS_MTE_ERR_UNSUPPORTED
            : FS_MTE_ERR_SYSCALL;
    }

    err = 0;
    rc = use_ops->prctl_fn(
        use_ops->ctx, FS_PR_GET_TAGGED_ADDR_CTRL, 0UL, 0UL, 0UL, 0UL, &err);
    if (rc < 0) {
        if (out_errno != NULL) {
            *out_errno = err;
        }
        return FS_MTE_ERR_SYSCALL;
    }
    readback = (unsigned long)rc;
    if (readback != 0UL) {
        return FS_MTE_ERR_VERIFY;
    }
    if (out_errno != NULL) {
        *out_errno = 0;
    }
    return FS_MTE_OK;
#else
    (void)ops;
    (void)out_prev_ctrl;
    (void)also_disable_bionic_heap;
    if (out_errno != NULL) {
        *out_errno = EPERM;
    }
    return FS_MTE_ERR_OPT_IN_REQUIRED;
#endif
}
