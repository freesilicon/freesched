<!-- SPDX-License-Identifier: Apache-2.0 -->
# Supported Platforms & Guardrails

## Target Matrix

| Surface | Status | Notes |
| --- | --- | --- |
| Android `arm64-v8a` (API 31+, API 33+ ADPF) | Supported | Primary Prefab AAR target (`io.github.freesilicon:freesched-android`). |
| Linux `arm64` / `x86_64` (Clang / GCC) | Supported | Full C11/C++17 build, `/dev/dma_heap/system` probe, and host tests. |
| macOS `arm64` / `x86_64` (Apple Clang) | Supported | Host build, unit tests, `stb` headers, and silent fallback path. |

## Safety & Compatibility Contracts

1. **`fs_mte` (ARMv8.5-A / ARMv9 MTE Safety):**
   - Never mutates `PR_SET_TAGGED_ADDR_CTRL` by default.
   - `FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE` defaults to `0` (compiled out).
   - Pure bit-arithmetic helpers (`fs_mte_untag_ptr`, `fs_mte_ptr_tag`, `fs_mte_ptr_tbi_byte`, `fs_mte_is_granule_aligned`, `fs_mte_granule_align_up`, `fs_mte_ptr_equal_untagged`, `fs_mte_hash_ptr_untagged`) work with zero TCF mutation.

2. **`fs_dmabuf_contpte` (`CONTPTE` 64 KiB / 2 MiB DMA-BUF):**
   - `FS_DMABUF_HEAP_SYSTEM_UNCACHED` is blocked by default (`FS_DMABUF_ERR_UNCACHED_BLOCKED`) to prevent the ~46.2x bandwidth / ~85.3x latency uncached cliff unless `FS_DMABUF_ALLOW_UNCACHED` is passed explicitly.
   - `fs_dmabuf_contpte_alloc_or_fallback` probes `/dev/dma_heap/system` and silently falls back to aligned host memory when SELinux (`EACCES`) or device unavailability (`ENOENT` / non-Linux host) prevents DMA-BUF allocation.

3. **`fs_governor` (Opt-In Experimental Modules):**
   - All 4 modules (`ADPF`, `1 Hz ARR`, `LMKD <= 7.5 GiB` + `O_DIRECT`, and `SVE2-PMULL` / `NEON-AES-CTR` dispatch) are compiled out / disabled by default (`FS_GOV_EXPERIMENTAL=0` and `cfg.experimental_opt_in = false`).
