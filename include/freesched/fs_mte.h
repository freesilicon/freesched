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

#ifndef FREESCHED_FS_MTE_H
#define FREESCHED_FS_MTE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Compile-time escape hatch for legacy code that explicitly opts into mutating
 * PR_SET_TAGGED_ADDR_CTRL to 0 on the calling thread.
 *
 * Defaults to 0 (OFF). Calling prctl(PR_SET_TAGGED_ADDR_CTRL, 0) at runtime is
 * UNSAFE and compiled out by default because:
 *   1. It is thread-local only: sibling threads keep MTE/TBI active, producing
 *      inconsistent tag enforcement across shared heaps.
 *   2. Existing heap pointers remain tagged in bits [59:56]: dereferencing or
 *      comparing them after disabling or across threads still fails or breaks.
 *   3. It breaks tagged-pointer syscalls: the Linux ARM64 ABI requires
 *      PR_TAGGED_ADDR_ENABLE when tagged userland pointers cross into ioctl/mmap.
 *   4. It silently drops hardware memory safety (SYNC/ASYNC MTE tag checks).
 *
 * Guidance for Android apps that need MTE policy control:
 *   - Prefer tag-clean pointer helpers (fs_mte_untag_ptr, fs_mte_ptr_equal_untagged,
 *     fs_mte_hash_ptr_untagged) in allocators, hash tables, and pointer maps.
 *   - For process-wide Android deployment policy, configure
 *     `android:memtagMode="async"|"sync"|"off"` in `AndroidManifest.xml`
 *     (`<application>` or `<process>`), or adjust heap tagging at startup via
 *     Bionic `mallopt(M_BIONIC_SET_HEAP_TAGGING_LEVEL, ...)` before spawning threads.
 */
#ifndef FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE
#define FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE 0
#endif

/** ARM64 Linux prctl constants for tagged-address / MTE control. */
#define FS_PR_SET_TAGGED_ADDR_CTRL 55
#define FS_PR_GET_TAGGED_ADDR_CTRL 56
#define FS_PR_TAGGED_ADDR_ENABLE (1UL << 0)
#define FS_PR_MTE_TCF_NONE (0UL << 1)
#define FS_PR_MTE_TCF_SYNC (1UL << 1)
#define FS_PR_MTE_TCF_ASYNC (2UL << 1)
#define FS_PR_MTE_TCF_MASK (3UL << 1)
#define FS_PR_MTE_TAG_SHIFT 3U
#define FS_PR_MTE_TAG_MASK (0xFFFFUL << 3)

/** Linux auxv AT_HWCAP2 and ARM64 MTE capability bits (bit 18 / bit 29). */
#define FS_AT_HWCAP2 26UL
#define FS_HWCAP2_MTE (1UL << 18)
#define FS_HWCAP2_MTE3 (1UL << 29)

/** Bionic mallopt parameter M_BIONIC_SET_HEAP_TAGGING_LEVEL (-204). */
#define FS_M_BIONIC_SET_HEAP_TAGGING_LEVEL (-204)

/** ARMv8.5-A / ARMv9 MTE allocation granule size (16 bytes). */
#define FS_MTE_GRANULE_BYTES ((size_t)16U)

typedef enum fs_mte_status {
    FS_MTE_OK = 0,
    FS_MTE_ERR_INVALID = -1,
    FS_MTE_ERR_SYSCALL = -2,
    FS_MTE_ERR_UNSUPPORTED = -3,
    FS_MTE_ERR_OPT_IN_REQUIRED = -4,
    FS_MTE_ERR_VERIFY = -5
} fs_mte_status_t;

typedef struct fs_mte_ops {
    void *ctx;
    int (*prctl_fn)(void *ctx,
                    int option,
                    unsigned long arg2,
                    unsigned long arg3,
                    unsigned long arg4,
                    unsigned long arg5,
                    int *out_errno);
    unsigned long (*getauxval_fn)(void *ctx, unsigned long type);
    int (*mallopt_fn)(void *ctx, int param, int value);
} fs_mte_ops_t;

typedef struct fs_mte_info {
    bool hwcap_mte;
    bool hwcap_mte3;
    bool prctl_supported;
    bool tagged_addr_enabled;
    unsigned long tagged_addr_ctrl;
    unsigned long tcf_mode;
    uint16_t tag_mask;
    int last_errno;
} fs_mte_info_t;

/** Populate default runtime ops (Linux prctl/getauxval/Bionic mallopt, ENOSYS on non-Linux). */
void fs_mte_default_ops(fs_mte_ops_t *ops);

/** Return human-readable error string for an fs_mte_status_t code. */
const char *fs_mte_strerror(int err);

/**
 * Read-only runtime detection via PR_GET_TAGGED_ADDR_CTRL (56) and
 * getauxval(AT_HWCAP2) (HWCAP2_MTE bit 18, HWCAP2_MTE3 bit 29).
 * Never mutates PR_SET_TAGGED_ADDR_CTRL.
 */
int fs_mte_probe(const fs_mte_ops_t *ops, fs_mte_info_t *out_info);

/**
 * Pure arithmetic tag-clean pointer helpers (ZERO TCF mutation).
 *
 * Clears bits [63:56] (ARM64 TBI / MTE top byte) so userland address hashing,
 * sorting, and equality checks work safely without touching thread control.
 */
uintptr_t fs_mte_untag_addr(uintptr_t addr);
const void *fs_mte_untag_ptr(const void *ptr);
uint8_t fs_mte_ptr_tag(const void *ptr);
uint8_t fs_mte_ptr_tbi_byte(const void *ptr);
bool fs_mte_is_granule_aligned(const void *ptr);
size_t fs_mte_granule_align_up(size_t n);
bool fs_mte_ptr_equal_untagged(const void *a, const void *b);
uint64_t fs_mte_hash_ptr_untagged(const void *ptr);

/**
 * Strict compile-time opt-in escape hatch.
 *
 * When FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE == 0 (the default), the
 * prctl(PR_SET_TAGGED_ADDR_CTRL, 0, ...) call is compiled out completely and
 * this function returns FS_MTE_ERR_OPT_IN_REQUIRED without touching thread state.
 *
 * Only when compiled with -DFS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE=1 does this
 * attempt prctl(FS_PR_SET_TAGGED_ADDR_CTRL, 0, ...), storing the previous ctrl
 * value into `*out_prev_ctrl` if non-NULL.
 */
int fs_mte_unsafe_disable_calling_thread(const fs_mte_ops_t *ops,
                                         unsigned long *out_prev_ctrl,
                                         bool also_disable_bionic_heap,
                                         int *out_errno);

#ifdef __cplusplus
}
#endif

#endif /* FREESCHED_FS_MTE_H */
