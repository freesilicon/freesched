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

#if defined(__linux__) && !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#define FS_MTE_IMPLEMENTATION
#include "fs_mte.h"

#define FS_CONTPTE_HEAP_IMPLEMENTATION
#include "fs_contpte_heap.h"

#include <stdio.h>
#include <stdlib.h>

static int g_failures = 0;

#define CHECK_C(cond)                                                          \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

int main(void)
{
    const uintptr_t base = (uintptr_t)0x0000007a12345000ULL;
    const uintptr_t tagged = (uintptr_t)0xb400007a12345000ULL;
    const uintptr_t kern_base = (uintptr_t)0xffff000012345000ULL;
    const uintptr_t kern_tagged = (uintptr_t)0xb4ff000012345000ULL;
    const void *p_base = (const void *)base;
    const void *p_tagged = (const void *)tagged;
    const void *p_kern_base = (const void *)kern_base;
    const void *p_kern_tagged = (const void *)kern_tagged;
    unsigned long prev_ctrl = 0UL;
    int err = 0;
    fs_dmabuf_probe_result_t probe;
    fs_dmabuf_buf_t buf;

    CHECK_C(fs_mte_untag_ptr(NULL) == NULL);
    CHECK_C(fs_mte_untag_ptr(p_tagged) == p_base);
    CHECK_C(fs_mte_untag_ptr(p_kern_tagged) == p_kern_base);
    CHECK_C(fs_mte_ptr_equal_untagged(p_kern_base, p_kern_tagged));
    CHECK_C(fs_mte_ptr_tag(p_tagged) == 0x04U);
    CHECK_C(fs_mte_ptr_tbi_byte(p_tagged) == 0xB4U);
    CHECK_C(fs_mte_is_granule_aligned(p_tagged));
    CHECK_C(fs_mte_granule_align_up(19U) == 32U);
    CHECK_C(fs_mte_granule_align_up(SIZE_MAX) == 0U);
    CHECK_C(fs_mte_ptr_equal_untagged(p_base, p_tagged));
    CHECK_C(fs_mte_hash_ptr_untagged(p_base) == fs_mte_hash_ptr_untagged(p_tagged));
    CHECK_C(fs_mte_unsafe_disable_calling_thread(NULL, &prev_ctrl, false, &err) ==
            FS_MTE_ERR_OPT_IN_REQUIRED);

    CHECK_C(fs_dmabuf_align_contpte(1U) == FS_DMABUF_PAGE_CONTPTE);
    CHECK_C(fs_dmabuf_align_2m(1U) == FS_DMABUF_PAGE_2M);
    CHECK_C(fs_dmabuf_probe_contpte(NULL, &probe) == FS_DMABUF_OK);
    CHECK_C(fs_dmabuf_contpte_alloc_or_fallback(
                &buf, 65536U, FS_DMABUF_HEAP_SYSTEM_UNCACHED,
                FS_DMABUF_FLAG_NONE, NULL) == FS_DMABUF_ERR_UNCACHED_BLOCKED);

    CHECK_C(fs_dmabuf_contpte_alloc_or_fallback(
                &buf, 70000U, FS_DMABUF_HEAP_SYSTEM,
                FS_DMABUF_FLAG_NONE, NULL) == FS_DMABUF_OK);
    CHECK_C(buf.ptr != NULL);
    CHECK_C(buf.size == 131072U);
    CHECK_C(fs_dmabuf_sync_begin(&buf, FS_DMABUF_SYNC_RW) == FS_DMABUF_OK);
    CHECK_C(fs_dmabuf_sync_end(&buf, FS_DMABUF_SYNC_RW) == FS_DMABUF_OK);
    fs_dmabuf_free(&buf);

    if (g_failures != 0) {
        return 1;
    }
    printf("test_stb_headers PASSED\n");
    return 0;
}
