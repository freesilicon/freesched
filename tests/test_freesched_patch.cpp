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

#include "freesched/fs_dmabuf.h"
#include "freesched/fs_governor.h"
#include "freesched/fs_mte.h"

#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

struct MockMteCtx {
    unsigned long ctrl = 0UL;
    unsigned long auxv_hwcap2 = 0UL;
    uint64_t get_calls = 0ULL;
    uint64_t set_calls = 0ULL;
    uint64_t mallopt_calls = 0ULL;
};

int mock_mte_prctl(void *ctx,
                   int option,
                   unsigned long arg2,
                   unsigned long arg3,
                   unsigned long arg4,
                   unsigned long arg5,
                   int *out_errno)
{
    (void)arg3;
    (void)arg4;
    (void)arg5;
    auto *m = static_cast<MockMteCtx *>(ctx);
    if (option == FS_PR_GET_TAGGED_ADDR_CTRL) {
        ++m->get_calls;
        if (out_errno != nullptr) {
            *out_errno = 0;
        }
        return static_cast<int>(m->ctrl);
    }
    if (option == FS_PR_SET_TAGGED_ADDR_CTRL) {
        ++m->set_calls;
        m->ctrl = arg2;
        if (out_errno != nullptr) {
            *out_errno = 0;
        }
        return 0;
    }
    if (out_errno != nullptr) {
        *out_errno = EINVAL;
    }
    return -1;
}

unsigned long mock_mte_getauxval(void *ctx, unsigned long type)
{
    auto *m = static_cast<MockMteCtx *>(ctx);
    if (type == FS_AT_HWCAP2) {
        return m->auxv_hwcap2;
    }
    return 0UL;
}

int mock_mte_mallopt(void *ctx, int param, int value)
{
    (void)param;
    (void)value;
    auto *m = static_cast<MockMteCtx *>(ctx);
    ++m->mallopt_calls;
    return 1;
}

void test_mte_safety_and_helpers()
{
    MockMteCtx mctx;
    mctx.ctrl = FS_PR_TAGGED_ADDR_ENABLE | FS_PR_MTE_TCF_ASYNC | (0xFFFEUL << 3);
    mctx.auxv_hwcap2 = FS_HWCAP2_MTE | FS_HWCAP2_MTE3;

    fs_mte_ops_t ops{};
    ops.ctx = &mctx;
    ops.prctl_fn = mock_mte_prctl;
    ops.getauxval_fn = mock_mte_getauxval;
    ops.mallopt_fn = mock_mte_mallopt;

    fs_mte_info_t info{};
    CHECK(fs_mte_probe(&ops, &info) == FS_MTE_OK);
    CHECK(info.hwcap_mte);
    CHECK(info.hwcap_mte3);
    CHECK(info.prctl_supported);
    CHECK(info.tagged_addr_enabled);
    CHECK(info.tcf_mode == 2UL);
    CHECK(info.tag_mask == 0xFFFEU);
    /* Must NEVER mutate PR_SET_TAGGED_ADDR_CTRL during probe! */
    CHECK(mctx.set_calls == 0ULL);

    /* Tag-clean pointer arithmetic across tagged 0xb400... / 0x0500... pointers */
    const uintptr_t raw_addr = static_cast<uintptr_t>(0x0000007a12345000ULL);
    const uintptr_t tagged_b4 = static_cast<uintptr_t>(0xb400007a12345000ULL);
    const uintptr_t tagged_05 = static_cast<uintptr_t>(0x0500007a12345000ULL);
    const uintptr_t kern_raw = static_cast<uintptr_t>(0xffff000012345000ULL);
    const uintptr_t kern_tagged = static_cast<uintptr_t>(0xb4ff000012345000ULL);
    const uintptr_t unaligned = static_cast<uintptr_t>(0xb400007a12345008ULL);

    const void *p_raw = reinterpret_cast<const void *>(raw_addr);
    const void *p_b4 = reinterpret_cast<const void *>(tagged_b4);
    const void *p_05 = reinterpret_cast<const void *>(tagged_05);
    const void *p_kern_raw = reinterpret_cast<const void *>(kern_raw);
    const void *p_kern_tagged = reinterpret_cast<const void *>(kern_tagged);
    const void *p_unaligned = reinterpret_cast<const void *>(unaligned);

    CHECK(fs_mte_untag_ptr(nullptr) == nullptr);
    CHECK(fs_mte_untag_ptr(p_b4) == p_raw);
    CHECK(fs_mte_untag_ptr(p_05) == p_raw);
    CHECK(fs_mte_untag_ptr(p_kern_tagged) == p_kern_raw);
    CHECK(fs_mte_untag_addr(kern_tagged) == kern_raw);
    CHECK(fs_mte_ptr_equal_untagged(p_kern_raw, p_kern_tagged));
    CHECK(fs_mte_ptr_tbi_byte(p_b4) == 0xB4U);
    CHECK(fs_mte_ptr_tag(p_b4) == 0x04U);
    CHECK(fs_mte_ptr_tbi_byte(p_05) == 0x05U);
    CHECK(fs_mte_ptr_tag(p_05) == 0x05U);
    CHECK(fs_mte_ptr_tag(p_raw) == 0x00U);

    CHECK(fs_mte_is_granule_aligned(p_b4));
    CHECK(!fs_mte_is_granule_aligned(p_unaligned));
    CHECK(fs_mte_granule_align_up(0U) == 0U);
    CHECK(fs_mte_granule_align_up(1U) == 16U);
    CHECK(fs_mte_granule_align_up(16U) == 16U);
    CHECK(fs_mte_granule_align_up(17U) == 32U);
    CHECK(fs_mte_granule_align_up(SIZE_MAX) == 0U);
    CHECK(fs_mte_granule_align_up(SIZE_MAX - 1U) == 0U);

    CHECK(fs_mte_ptr_equal_untagged(p_raw, p_b4));
    CHECK(fs_mte_ptr_equal_untagged(p_b4, p_05));
    CHECK(!fs_mte_ptr_equal_untagged(p_b4, p_unaligned));
    CHECK(fs_mte_hash_ptr_untagged(p_raw) == fs_mte_hash_ptr_untagged(p_b4));
    CHECK(fs_mte_hash_ptr_untagged(p_b4) == fs_mte_hash_ptr_untagged(p_05));
    CHECK(fs_mte_hash_ptr_untagged(p_b4) != fs_mte_hash_ptr_untagged(p_unaligned));

    /* Default build MUST refuse unsafe thread disable without touching prctl */
    unsigned long prev_ctrl = 0xDEADBEEFUL;
    int err = 0;
    const int dis_rc = fs_mte_unsafe_disable_calling_thread(&ops, &prev_ctrl, true, &err);
#if defined(FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE) && (FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE == 1)
    CHECK(dis_rc == FS_MTE_OK);
    CHECK(mctx.set_calls == 1ULL);
#else
    CHECK(dis_rc == FS_MTE_ERR_OPT_IN_REQUIRED);
    CHECK(mctx.set_calls == 0ULL);
    CHECK(mctx.mallopt_calls == 0ULL);
    CHECK(mctx.ctrl == (FS_PR_TAGGED_ADDR_ENABLE | FS_PR_MTE_TCF_ASYNC | (0xFFFEUL << 3)));
#endif
}

void test_dmabuf_contpte_and_fallback()
{
    CHECK(fs_dmabuf_align_contpte(1U) == FS_DMABUF_PAGE_CONTPTE);
    CHECK(fs_dmabuf_align_2m(1U) == FS_DMABUF_PAGE_2M);
    CHECK(fs_dmabuf_align_contpte(SIZE_MAX) == 0U);
    CHECK(fs_dmabuf_align_2m(SIZE_MAX) == 0U);
    CHECK(fs_dmabuf_size_qualifies_contpte(FS_DMABUF_CONTPTE_POOL_MIN_BYTES));
    CHECK(!fs_dmabuf_size_qualifies_contpte(FS_DMABUF_CONTPTE_POOL_MIN_BYTES - 1U));

    fs_dmabuf_mock_t mock;
    fs_dmabuf_mock_init(&mock);

    /* Uncached cliff guard MUST block both strict alloc and fallback alloc by default */
    fs_dmabuf_buf_t uncached_buf{};
    CHECK(fs_dmabuf_alloc(&uncached_buf, 65536U, FS_DMABUF_HEAP_SYSTEM_UNCACHED,
                          FS_DMABUF_FLAG_NONE, fs_dmabuf_mock_ops(&mock)) ==
          FS_DMABUF_ERR_UNCACHED_BLOCKED);
    CHECK(fs_dmabuf_contpte_alloc_or_fallback(&uncached_buf, 65536U,
                                              FS_DMABUF_HEAP_SYSTEM_UNCACHED,
                                              FS_DMABUF_FLAG_NONE,
                                              fs_dmabuf_mock_ops(&mock)) ==
          FS_DMABUF_ERR_UNCACHED_BLOCKED);
    CHECK(mock.open_calls == 0ULL);

    /* Explicit uncached opt-in succeeds */
    CHECK(fs_dmabuf_alloc(&uncached_buf, 65536U, FS_DMABUF_HEAP_SYSTEM_UNCACHED,
                          FS_DMABUF_ALLOW_UNCACHED, fs_dmabuf_mock_ops(&mock)) ==
          FS_DMABUF_OK);
    CHECK(!uncached_buf.used_fallback);
    fs_dmabuf_free(&uncached_buf);
    CHECK(mock.open_fd_count == 0);
    CHECK(mock.active_mmap_count == 0);

    /* Probe READY */
    fs_dmabuf_probe_result_t probe{};
    CHECK(fs_dmabuf_probe_contpte(fs_dmabuf_mock_ops(&mock), &probe) == FS_DMABUF_OK);
    CHECK(probe.status == FS_DMABUF_PROBE_READY);
    CHECK(probe.open_ok && probe.ioctl_ok && probe.mmap_ok && !probe.selinux_blocked);
    CHECK(mock.open_fd_count == 0);
    CHECK(mock.active_mmap_count == 0);

    /* Probe SELINUX_DENIED + silent stock fallback */
    mock.fail_open_errno = EACCES;
    CHECK(fs_dmabuf_probe_contpte(fs_dmabuf_mock_ops(&mock), &probe) == FS_DMABUF_OK);
    CHECK(probe.status == FS_DMABUF_PROBE_SELINUX_DENIED);
    CHECK(probe.selinux_blocked);

    fs_dmabuf_buf_t fb_buf{};
    CHECK(fs_dmabuf_contpte_alloc_or_fallback(&fb_buf, 100000U, FS_DMABUF_HEAP_SYSTEM,
                                              FS_DMABUF_FLAG_NONE,
                                              fs_dmabuf_mock_ops(&mock)) == FS_DMABUF_OK);
    CHECK(fb_buf.used_fallback);
    CHECK(fb_buf.fallback_reason == FS_DMABUF_PROBE_SELINUX_DENIED);
    CHECK(fb_buf.fd == -1);
    CHECK(fb_buf.ptr != nullptr);
    CHECK(fb_buf.size == 131072U);
    CHECK((reinterpret_cast<uintptr_t>(fb_buf.ptr) & (FS_DMABUF_PAGE_CONTPTE - 1U)) == 0U);
    CHECK(fs_dmabuf_sync_begin(&fb_buf, FS_DMABUF_SYNC_RW) == FS_DMABUF_OK);
    CHECK(fs_dmabuf_sync_end(&fb_buf, FS_DMABUF_SYNC_RW) == FS_DMABUF_OK);
    fs_dmabuf_free(&fb_buf);

    /* Host NULL ops fallback (macOS / non-Android host) */
    CHECK(fs_dmabuf_contpte_alloc_or_fallback(&fb_buf, 70000U, FS_DMABUF_HEAP_SYSTEM,
                                              FS_DMABUF_FLAG_NONE, nullptr) == FS_DMABUF_OK);
    CHECK(fb_buf.used_fallback);
    CHECK(fb_buf.ptr != nullptr);
    fs_dmabuf_free(&fb_buf);

    /* Reusable pre-pinned arena with mock ops */
    mock.fail_open_errno = 0;
    fs_dmabuf_arena_t arena{};
    CHECK(fs_dmabuf_arena_init(&arena, 2U * 1024U * 1024U, FS_DMABUF_HEAP_SYSTEM,
                               FS_DMABUF_ALIGN_CONTPTE, fs_dmabuf_mock_ops(&mock)) ==
          FS_DMABUF_OK);
    void *a1 = fs_dmabuf_arena_alloc(&arena, 4096U, 64U);
    void *a2 = fs_dmabuf_arena_alloc(&arena, 8192U, 4096U);
    CHECK(a1 != nullptr && a2 != nullptr);
    CHECK((reinterpret_cast<uintptr_t>(a2) & 4095U) == 0U);
    fs_dmabuf_arena_reset(&arena);
    CHECK(arena.reset_count == 1ULL);
    fs_dmabuf_arena_destroy(&arena);
    CHECK(mock.open_fd_count == 0);
    CHECK(mock.active_mmap_count == 0);
    fs_dmabuf_mock_destroy(&mock);
}

void test_governor_gating_and_subsystems()
{
    fs_gov_config_t default_cfg;
    fs_gov_config_init_default(&default_cfg);
    CHECK(!default_cfg.experimental_opt_in);

    fs_gov_config_t opt_in_cfg = default_cfg;
    opt_in_cfg.experimental_opt_in = true;

    /* Default runtime cfg (experimental_opt_in=false) MUST always refuse */
    fs_gov_adpf_t adpf_off{};
    fs_gov_arr_t arr_off{};
    fs_gov_meminfo_t mem{};
    fs_gov_vmstat_t vm{};
    fs_gov_lmkd_request_t req{};
    fs_gov_lmkd_decision_t lmkd_dec{};
    fs_gov_isa_caps_t caps{};
    caps.has_neon = true;
    caps.has_aes = true;
    caps.has_pmull = true;
    caps.has_sve2 = true;
    caps.has_sve2_aes = true;
    caps.has_sve2_pmull = true;
    fs_gov_crypto_dispatch_t dispatch{};

    CHECK(fs_gov_adpf_init(&default_cfg, &adpf_off, nullptr, nullptr, 0.25) ==
          FS_GOV_ERR_EXPERIMENTAL_DISABLED);
    CHECK(fs_gov_arr_init(&default_cfg, &arr_off, 120U) ==
          FS_GOV_ERR_EXPERIMENTAL_DISABLED);
    CHECK(fs_gov_lmkd_evaluate_admission(&default_cfg, nullptr, &mem, &vm, &req, &lmkd_dec) ==
          FS_GOV_ERR_EXPERIMENTAL_DISABLED);
    CHECK(fs_gov_crypto_select_dispatch(&default_cfg, FS_GOV_CRYPTO_AES_CTR,
                                        FS_GOV_CLUSTER_PRIME, &caps, &dispatch) ==
          FS_GOV_ERR_EXPERIMENTAL_DISABLED);
    CHECK(dispatch.impl == FS_GOV_CRYPTO_IMPL_SCALAR);

#if !defined(FS_GOV_EXPERIMENTAL) || (FS_GOV_EXPERIMENTAL == 0)
    /* Compile-time FS_GOV_EXPERIMENTAL=0 MUST refuse even when runtime opt-in=true */
    CHECK(!fs_gov_compiled_experimental());
    CHECK(!fs_gov_is_experimental_enabled(&opt_in_cfg));
    CHECK(fs_gov_adpf_init(&opt_in_cfg, &adpf_off, nullptr, nullptr, 0.25) ==
          FS_GOV_ERR_EXPERIMENTAL_DISABLED);
    CHECK(fs_gov_arr_init(&opt_in_cfg, &arr_off, 120U) ==
          FS_GOV_ERR_EXPERIMENTAL_DISABLED);
    CHECK(fs_gov_lmkd_evaluate_admission(&opt_in_cfg, nullptr, &mem, &vm, &req, &lmkd_dec) ==
          FS_GOV_ERR_EXPERIMENTAL_DISABLED);
    CHECK(fs_gov_crypto_select_dispatch(&opt_in_cfg, FS_GOV_CRYPTO_AES_CTR,
                                        FS_GOV_CLUSTER_PRIME, &caps, &dispatch) ==
          FS_GOV_ERR_EXPERIMENTAL_DISABLED);
#else
    CHECK(fs_gov_compiled_experimental());
    CHECK(fs_gov_is_experimental_enabled(&opt_in_cfg));

    /* 1. ADPF curve (T_skin - 15.0)/30.0 + 83.33 ms rate limit + forecast */
    fs_gov_thermal_cfg_t tcfg{};
    fs_gov_thermal_cfg_init_default(&tcfg);
    CHECK(std::fabs(fs_gov_adpf_temp_c_to_headroom(&tcfg, 45.0f) - 1.0f) < 1e-5f);
    CHECK(std::isnan(fs_gov_adpf_temp_c_to_headroom(&tcfg, INFINITY)));
    CHECK(std::isnan(fs_gov_adpf_headroom_to_temp_c(&tcfg, -INFINITY)));

    fs_gov_thermal_cfg_t bad_tcfg = tcfg;
    bad_tcfg.span_c = NAN;
    CHECK(std::isnan(fs_gov_adpf_temp_c_to_headroom(&bad_tcfg, 45.0f)));
    fs_gov_adpf_t bad_adpf{};
    CHECK(fs_gov_adpf_init(&opt_in_cfg, &bad_adpf, &bad_tcfg, nullptr, 0.5) ==
          FS_GOV_ERR_INVALID);
    bad_tcfg = tcfg;
    bad_tcfg.base_c = INFINITY;
    CHECK(fs_gov_adpf_init(&opt_in_cfg, &bad_adpf, &bad_tcfg, nullptr, 0.5) ==
          FS_GOV_ERR_INVALID);

    fs_gov_adpf_t adpf{};
    CHECK(fs_gov_adpf_init(&opt_in_cfg, &adpf, &tcfg, nullptr, 0.5) == FS_GOV_OK);
    const int32_t tids[1] = {101};
    CHECK(fs_gov_adpf_open_session(&adpf, tids, 1U, 16666666LL) == FS_GOV_OK);
    CHECK(fs_gov_adpf_report_actual_work(&adpf, 100000000ULL, 10000000LL) == FS_GOV_OK);
    CHECK(fs_gov_adpf_report_actual_work(&adpf, 120000000ULL, 12000000LL) ==
          FS_GOV_REPORT_COALESCED);
    CHECK(fs_gov_adpf_report_actual_work(&adpf, 190000000ULL, 12000000LL) == FS_GOV_OK);
    CHECK(adpf.reports_sent == 2ULL);
    CHECK(adpf.reports_coalesced == 1ULL);

    CHECK(fs_gov_adpf_record_headroom(&adpf, 1000000000ULL, 0.70f) == FS_GOV_OK);
    CHECK(fs_gov_adpf_record_headroom(&adpf, 11000000000ULL, 0.90f) == FS_GOV_OK);
    fs_gov_adpf_decision_t adpf_dec{};
    CHECK(fs_gov_adpf_evaluate_throttle(&adpf, 10, &adpf_dec) == FS_GOV_OK);
    CHECK(adpf_dec.preemptive_trigger);
    CHECK(adpf_dec.state >= FS_GOV_THROTTLE_SEVERE_PREEMPT);
    fs_gov_adpf_close_session(&adpf);

    /* 2. 1 Hz ARR discrete steps + 80 ms idle + 30 ms/500 ms notifyExpectedPresent */
    const uint32_t *steps = nullptr;
    CHECK(fs_gov_arr_get_discrete_steps(&steps) == 11U);
    CHECK(steps[0] == 120U && steps[10] == 1U);
    CHECK(fs_gov_arr_snap_hz(45U) == 60U);

    fs_gov_arr_t arr{};
    CHECK(fs_gov_arr_init(&opt_in_cfg, &arr, 120U) == FS_GOV_OK);
    uint32_t hz = 0U;
    CHECK(fs_gov_arr_note_activity(&arr, 1000000000ULL, 120U, &hz) == FS_GOV_OK);
    CHECK(hz == 120U);
    CHECK(fs_gov_arr_tick(&arr, 1085000000ULL, &hz) == FS_GOV_OK);
    CHECK(hz == 1U);
    CHECK(arr.psr_active);

    fs_gov_arr_present_decision_t arr_dec{};
    CHECK(fs_gov_arr_decide_notify_expected_present(
              &arr, 1090000000ULL, 1110000000ULL, 60U, true, &arr_dec) == FS_GOV_OK);
    CHECK(arr_dec.send_notify);
    CHECK(arr_dec.early_wakeup);
    CHECK(arr_dec.psr_exit_required);
    CHECK(arr_dec.recommended_hz == 60U);

    /* 3. LMKD <= 7.5 GiB pinned admission oracle + > 8.0 GiB O_DIRECT + 150 MiB filecache */
    const char *meminfo_txt =
        "MemTotal:       16384000 kB\n"
        "MemFree:         2000000 kB\n"
        "MemAvailable:   12000000 kB\n"
        "Active(file):     400000 kB\n"
        "Inactive(file):   200000 kB\n"
        "SwapTotal:       4000000 kB\n"
        "SwapFree:        3000000 kB\n";
    const char *vmstat_txt = "pgscan_direct 0\noom_kill 0\n";
    CHECK(fs_gov_lmkd_parse_meminfo_str(meminfo_txt, std::strlen(meminfo_txt), &mem) ==
          FS_GOV_OK);
    CHECK(fs_gov_lmkd_parse_vmstat_str(vmstat_txt, std::strlen(vmstat_txt), &vm) ==
          FS_GOV_OK);

    fs_gov_lmkd_policy_t pol{};
    fs_gov_lmkd_policy_init_default(&pol);

    req.model_bytes = 6ULL * FS_GOV_LMKD_GIB_BYTES;
    req.scratch_bytes = 512ULL * FS_GOV_LMKD_MIB_BYTES;
    req.pinned_mlock_or_dmabuf = true;
    req.weight_zram_ratio = 1.0f;
    CHECK(fs_gov_lmkd_evaluate_admission(&opt_in_cfg, &pol, &mem, &vm, &req, &lmkd_dec) ==
          FS_GOV_OK);
    CHECK(lmkd_dec.admitted);
    CHECK(!lmkd_dec.recommend_o_direct);

    /* Over 7.5 GiB pinned cap -> rejected, and > 8.0 GiB -> O_DIRECT */
    req.model_bytes = 8ULL * FS_GOV_LMKD_GIB_BYTES + 256ULL * FS_GOV_LMKD_MIB_BYTES;
    CHECK(fs_gov_lmkd_evaluate_admission(&opt_in_cfg, &pol, &mem, &vm, &req, &lmkd_dec) ==
          FS_GOV_OK);
    CHECK(!lmkd_dec.admitted);
    CHECK(lmkd_dec.recommend_o_direct);
    CHECK((lmkd_dec.reason_flags & FS_GOV_LMKD_REASON_EXCEEDS_PINNED_CAP) != 0U);
    CHECK((lmkd_dec.reason_flags & FS_GOV_LMKD_REASON_MODEL_OVER_8G_O_DIRECT) != 0U);

    /* Pinned mlock/DMA-BUF weights cannot be swapped to zRAM, so weight_zram_ratio > 1 must not discount them */
    req.model_bytes = 8ULL * FS_GOV_LMKD_GIB_BYTES;
    req.scratch_bytes = 512ULL * FS_GOV_LMKD_MIB_BYTES;
    req.pinned_mlock_or_dmabuf = true;
    req.weight_zram_ratio = 2.0f;
    CHECK(fs_gov_lmkd_evaluate_admission(&opt_in_cfg, &pol, &mem, &vm, &req, &lmkd_dec) ==
          FS_GOV_OK);
    CHECK(!lmkd_dec.admitted);
    CHECK(lmkd_dec.effective_dram_bytes == req.model_bytes + req.scratch_bytes);
    CHECK((lmkd_dec.reason_flags & FS_GOV_LMKD_REASON_EXCEEDS_PINNED_CAP) != 0U);

    /* Same request unpinned IS discounted by weight_zram_ratio */
    req.pinned_mlock_or_dmabuf = false;
    CHECK(fs_gov_lmkd_evaluate_admission(&opt_in_cfg, &pol, &mem, &vm, &req, &lmkd_dec) ==
          FS_GOV_OK);
    CHECK(lmkd_dec.effective_dram_bytes == (req.model_bytes / 2ULL) + req.scratch_bytes);
    CHECK(lmkd_dec.admitted);

    /* Tiny app_zram_ratio must saturate estimated_zram_backing_kb without UB */
    fs_gov_lmkd_policy_t tiny_zram = pol;
    tiny_zram.app_zram_ratio = 1.0e-30f;
    CHECK(fs_gov_lmkd_evaluate_admission(&opt_in_cfg, &tiny_zram, &mem, &vm, &req, &lmkd_dec) ==
          FS_GOV_OK);
    CHECK(lmkd_dec.estimated_zram_backing_kb == UINT64_MAX);

    /* 4. SVE2-PMULL / NEON-AES-CTR cluster dispatcher */
    CHECK(fs_gov_crypto_select_dispatch(&opt_in_cfg, FS_GOV_CRYPTO_AES_CTR,
                                        FS_GOV_CLUSTER_PRIME, &caps, &dispatch) ==
          FS_GOV_OK);
    CHECK(dispatch.impl == FS_GOV_CRYPTO_IMPL_SVE2_AES_CTR);

    CHECK(fs_gov_crypto_select_dispatch(&opt_in_cfg, FS_GOV_CRYPTO_AES_CTR,
                                        FS_GOV_CLUSTER_MID, &caps, &dispatch) ==
          FS_GOV_OK);
    CHECK(dispatch.impl == FS_GOV_CRYPTO_IMPL_NEON_AES_CTR);

    CHECK(fs_gov_crypto_select_dispatch(&opt_in_cfg, FS_GOV_CRYPTO_AES_CTR,
                                        FS_GOV_CLUSTER_EFFICIENCY, &caps, &dispatch) ==
          FS_GOV_OK);
    CHECK(dispatch.impl == FS_GOV_CRYPTO_IMPL_NEON_AES_CTR);

    CHECK(fs_gov_crypto_select_dispatch(&opt_in_cfg, FS_GOV_CRYPTO_PMULL_GHASH,
                                        FS_GOV_CLUSTER_EFFICIENCY, &caps, &dispatch) ==
          FS_GOV_OK);
    CHECK(dispatch.impl == FS_GOV_CRYPTO_IMPL_SVE2_PMULL);

    CHECK(fs_gov_crypto_select_dispatch(&opt_in_cfg, FS_GOV_CRYPTO_AES_GCM,
                                        FS_GOV_CLUSTER_PRIME, &caps, &dispatch) ==
          FS_GOV_OK);
    CHECK(dispatch.impl == FS_GOV_CRYPTO_IMPL_HYBRID_SVE2_AES_SVE2_PMULL);

    CHECK(fs_gov_crypto_select_dispatch(&opt_in_cfg, FS_GOV_CRYPTO_AES_GCM,
                                        FS_GOV_CLUSTER_MID, &caps, &dispatch) ==
          FS_GOV_OK);
    CHECK(dispatch.impl == FS_GOV_CRYPTO_IMPL_HYBRID_NEON_AES_SVE2_PMULL);
#endif
}

} // namespace

int main()
{
    test_mte_safety_and_helpers();
    test_dmabuf_contpte_and_fallback();
    test_governor_gating_and_subsystems();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_freesched_patch FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_freesched_patch PASSED (experimental=%s)\n",
                fs_gov_compiled_experimental() ? "ON" : "OFF");
    return 0;
}
