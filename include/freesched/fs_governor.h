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

#ifndef FREESCHED_FS_GOVERNOR_H
#define FREESCHED_FS_GOVERNOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Compile-time gate for all 4 experimental governor modules:
 *   1. ADPF thermal headroom curve + APerformanceHint 83.33 ms loop
 *   2. 1 Hz ARR idle scheduler hints (80 ms idle / 30 ms / 500 ms notifyExpectedPresent)
 *   3. LMKD <= 7.5 GiB pinned admission oracle + > 8.0 GiB O_DIRECT guard
 *   4. SVE2-PMULL / NEON-AES-CTR asymmetric cluster crypto dispatcher
 *
 * Defaults to 0 (OFF). Requires BOTH compile-time -DFS_GOV_EXPERIMENTAL=1 AND
 * runtime cfg.experimental_opt_in = true.
 */
#ifndef FS_GOV_EXPERIMENTAL
#define FS_GOV_EXPERIMENTAL 0
#endif

/** ADPF affine thermal curve constants: headroom = (T_skin - 15.0) / 30.0. */
#define FS_GOV_ADPF_DEFAULT_BASE_C 15.0f
#define FS_GOV_ADPF_DEFAULT_SPAN_C 30.0f
#define FS_GOV_ADPF_THRESH_COUNT 6U
#define FS_GOV_ADPF_THRESH_LIGHT 0.800000f
#define FS_GOV_ADPF_THRESH_MODERATE 0.933333f
#define FS_GOV_ADPF_THRESH_SEVERE 1.000000f
#define FS_GOV_ADPF_THRESH_CRITICAL 1.050000f
#define FS_GOV_ADPF_THRESH_EMERGENCY 1.233333f
#define FS_GOV_ADPF_THRESH_SHUTDOWN 1.666667f
#define FS_GOV_ADPF_MAX_FORECAST_S 60
#define FS_GOV_ADPF_HISTORY_CAP 32U
#define FS_GOV_ADPF_PREFERRED_UPDATE_RATE_NS 83333330ULL

/** 1 Hz LTPO / Adaptive Refresh Rate (ARR) constants. */
#define FS_GOV_ARR_STEP_COUNT 11U
#define FS_GOV_ARR_IDLE_TIMER_MS 80U
#define FS_GOV_ARR_HEADS_UP_NS 30000000ULL
#define FS_GOV_ARR_TIMEOUT_NS 500000000ULL

/** LMKD 16 GiB-class admission control constants. */
#define FS_GOV_LMKD_GIB_BYTES (1024ULL * 1024ULL * 1024ULL)
#define FS_GOV_LMKD_MIB_BYTES (1024ULL * 1024ULL)
#define FS_GOV_LMKD_PINNED_CAP_BYTES \
    (7ULL * FS_GOV_LMKD_GIB_BYTES + 512ULL * FS_GOV_LMKD_MIB_BYTES)
#define FS_GOV_LMKD_PINNED_RESERVE_BYTES (2ULL * FS_GOV_LMKD_GIB_BYTES)
#define FS_GOV_LMKD_UNPINNED_CAP_BYTES \
    (8ULL * FS_GOV_LMKD_GIB_BYTES + 512ULL * FS_GOV_LMKD_MIB_BYTES)
#define FS_GOV_LMKD_UNPINNED_RESERVE_BYTES \
    (1ULL * FS_GOV_LMKD_GIB_BYTES + 512ULL * FS_GOV_LMKD_MIB_BYTES)
#define FS_GOV_LMKD_O_DIRECT_THRESHOLD_BYTES (8ULL * FS_GOV_LMKD_GIB_BYTES)
#define FS_GOV_LMKD_DEFAULT_FILECACHE_MIN_KB 153600ULL
#define FS_GOV_LMKD_DEFAULT_APP_ZRAM_RATIO 2.5f
#define FS_GOV_LMKD_DEFAULT_WEIGHT_ZRAM_RATIO 1.0f

typedef enum fs_gov_status {
    FS_GOV_OK = 0,
    FS_GOV_REPORT_COALESCED = 1,
    FS_GOV_ERR_INVALID = -1,
    FS_GOV_ERR_OPS = -2,
    FS_GOV_ERR_PARSE = -3,
    FS_GOV_ERR_IO = -4,
    FS_GOV_ERR_EXPERIMENTAL_DISABLED = -10
} fs_gov_status_t;

typedef struct fs_gov_config {
    bool experimental_opt_in;
} fs_gov_config_t;

typedef enum fs_gov_throttle_state {
    FS_GOV_THROTTLE_NORMAL = 0,
    FS_GOV_THROTTLE_LIGHT = 1,
    FS_GOV_THROTTLE_SEVERE_PREEMPT = 2,
    FS_GOV_THROTTLE_CRITICAL = 3,
    FS_GOV_THROTTLE_EMERGENCY = 4
} fs_gov_throttle_state_t;

typedef struct fs_gov_thermal_cfg {
    float base_c;
    float span_c;
    float thresholds[FS_GOV_ADPF_THRESH_COUNT];
    uint64_t window_ns;
} fs_gov_thermal_cfg_t;

typedef struct fs_gov_thermal_sample {
    uint64_t timestamp_ns;
    float headroom;
} fs_gov_thermal_sample_t;

typedef struct fs_gov_adpf_decision {
    fs_gov_throttle_state_t state;
    float current_headroom;
    float forecast_headroom;
    float slope_per_sec;
    float estimated_skin_c;
    float batch_scale;
    bool prefer_power_efficiency;
    bool preemptive_trigger;
} fs_gov_adpf_decision_t;

typedef struct fs_gov_adpf_ops {
    void *ctx;
    int (*create_session)(void *ctx,
                          const int32_t *tids,
                          size_t num_tids,
                          int64_t initial_target_ns,
                          void **out_session);
    void (*close_session)(void *ctx, void *session);
    int (*report_actual_work_duration)(void *ctx, void *session, int64_t actual_ns);
    int (*update_target_work_duration)(void *ctx, void *session, int64_t target_ns);
    int (*set_prefer_power_efficiency)(void *ctx, void *session, bool prefer_power_efficiency);
    int (*get_preferred_update_rate_ns)(void *ctx, uint64_t *out_rate_ns);
    int (*get_thermal_headroom)(void *ctx, int32_t forecast_s, float *out_headroom);
} fs_gov_adpf_ops_t;

typedef struct fs_gov_adpf {
    bool experimental_active;
    fs_gov_thermal_cfg_t thermal_cfg;
    fs_gov_thermal_sample_t history[FS_GOV_ADPF_HISTORY_CAP];
    size_t history_count;
    size_t history_head;

    fs_gov_adpf_ops_t ops;
    void *session;
    bool session_open;

    uint64_t preferred_update_rate_ns;
    uint64_t last_report_ns;
    bool has_last_report;

    int64_t target_duration_ns;
    double ema_duration_ns;
    double ema_alpha;
    bool has_ema;
    bool prefer_power_efficiency;

    uint64_t reports_sent;
    uint64_t reports_coalesced;
} fs_gov_adpf_t;

typedef struct fs_gov_arr {
    bool experimental_active;
    uint32_t current_hz;
    uint32_t target_hz;
    uint32_t idle_timer_ms;
    uint64_t heads_up_ns;
    uint64_t timeout_ns;
    uint64_t last_activity_ns;
    uint64_t last_notify_ns;
    bool has_activity;
    bool has_notify;
    bool psr_active;
} fs_gov_arr_t;

typedef struct fs_gov_arr_present_decision {
    bool send_notify;
    bool early_wakeup;
    bool psr_exit_required;
    uint32_t recommended_hz;
    uint64_t lead_ns;
    uint64_t defer_until_ns;
} fs_gov_arr_present_decision_t;

typedef enum fs_gov_lmkd_reason_flags {
    FS_GOV_LMKD_REASON_NONE = 0U,
    FS_GOV_LMKD_REASON_EXCEEDS_PINNED_CAP = (1U << 0),
    FS_GOV_LMKD_REASON_EXCEEDS_UNPINNED_CAP = (1U << 1),
    FS_GOV_LMKD_REASON_MODEL_OVER_8G_O_DIRECT = (1U << 2),
    FS_GOV_LMKD_REASON_LOW_FILECACHE = (1U << 3),
    FS_GOV_LMKD_REASON_DIRECT_RECLAIM = (1U << 4),
    FS_GOV_LMKD_REASON_OOM_KILL_OBSERVED = (1U << 5),
    FS_GOV_LMKD_REASON_INCOMPRESSIBLE_WEIGHTS = (1U << 6)
} fs_gov_lmkd_reason_flags_t;

typedef struct fs_gov_meminfo {
    uint64_t mem_total_kb;
    uint64_t mem_free_kb;
    uint64_t mem_available_kb;
    uint64_t buffers_kb;
    uint64_t cached_kb;
    uint64_t swap_cached_kb;
    uint64_t active_file_kb;
    uint64_t inactive_file_kb;
    uint64_t unevictable_kb;
    uint64_t mlocked_kb;
    uint64_t swap_total_kb;
    uint64_t swap_free_kb;
    uint64_t sreclaimable_kb;
    uint64_t sunreclaim_kb;
    uint64_t kreclaimable_kb;
    uint64_t cma_total_kb;
    uint64_t cma_free_kb;
    bool has_mem_total;
    bool has_mem_available;
    bool has_file_counters;
} fs_gov_meminfo_t;

typedef struct fs_gov_vmstat {
    uint64_t pgscan_direct;
    uint64_t pgscan_kswapd;
    uint64_t pgsteal_direct;
    uint64_t pgsteal_kswapd;
    uint64_t pswpin;
    uint64_t pswpout;
    uint64_t oom_kill;
    uint64_t workingset_refault_anon;
    uint64_t workingset_refault_file;
    bool has_pgscan_direct;
} fs_gov_vmstat_t;

typedef struct fs_gov_lmkd_policy {
    uint64_t pinned_cap_bytes;
    uint64_t pinned_reserve_bytes;
    uint64_t unpinned_cap_bytes;
    uint64_t unpinned_reserve_bytes;
    uint64_t o_direct_model_threshold_bytes;
    uint64_t filecache_min_kb;
    uint64_t filecache_margin_kb;
    float app_zram_ratio;
    float weight_zram_ratio;
} fs_gov_lmkd_policy_t;

typedef struct fs_gov_lmkd_request {
    uint64_t model_bytes;
    uint64_t scratch_bytes;
    bool pinned_mlock_or_dmabuf;
    float weight_zram_ratio;
} fs_gov_lmkd_request_t;

typedef struct fs_gov_lmkd_decision {
    bool admitted;
    bool recommend_o_direct;
    bool direct_reclaim_active;
    bool low_filecache;
    uint32_t reason_flags;
    uint64_t safe_pinned_bytes;
    uint64_t safe_unpinned_bytes;
    uint64_t effective_dram_bytes;
    uint64_t filecache_kb;
    uint64_t filecache_headroom_kb;
    uint64_t zram_used_logical_kb;
    uint64_t estimated_zram_backing_kb;
} fs_gov_lmkd_decision_t;

typedef enum fs_gov_cpu_cluster {
    FS_GOV_CLUSTER_EFFICIENCY = 0,
    FS_GOV_CLUSTER_MID = 1,
    FS_GOV_CLUSTER_PRIME = 2
} fs_gov_cpu_cluster_t;

typedef enum fs_gov_crypto_op {
    FS_GOV_CRYPTO_AES_CTR = 0,
    FS_GOV_CRYPTO_PMULL_GHASH = 1,
    FS_GOV_CRYPTO_AES_GCM = 2
} fs_gov_crypto_op_t;

typedef enum fs_gov_crypto_impl {
    FS_GOV_CRYPTO_IMPL_SCALAR = 0,
    FS_GOV_CRYPTO_IMPL_NEON_AES_CTR = 1,
    FS_GOV_CRYPTO_IMPL_SVE2_AES_CTR = 2,
    FS_GOV_CRYPTO_IMPL_NEON_PMULL = 3,
    FS_GOV_CRYPTO_IMPL_SVE2_PMULL = 4,
    FS_GOV_CRYPTO_IMPL_NEON_AES_GCM = 5,
    FS_GOV_CRYPTO_IMPL_HYBRID_SVE2_AES_SVE2_PMULL = 6,
    FS_GOV_CRYPTO_IMPL_HYBRID_NEON_AES_SVE2_PMULL = 7
} fs_gov_crypto_impl_t;

typedef struct fs_gov_isa_caps {
    bool has_neon;
    bool has_aes;
    bool has_pmull;
    bool has_sve2;
    bool has_sve2_aes;
    bool has_sve2_pmull;
    bool has_sme2;
    uint32_t sve_vl_bytes;
    uint32_t sme_svl_bytes;
} fs_gov_isa_caps_t;

typedef struct fs_gov_crypto_dispatch {
    fs_gov_crypto_op_t op;
    fs_gov_cpu_cluster_t cluster;
    fs_gov_crypto_impl_t impl;
    fs_gov_crypto_impl_t aes_stage;
    fs_gov_crypto_impl_t ghash_stage;
    const char *name;
    const char *rationale;
} fs_gov_crypto_dispatch_t;

/** Initialize runtime config with `experimental_opt_in = false` (safe default). */
void fs_gov_config_init_default(fs_gov_config_t *cfg);

/** Returns true ONLY when FS_GOV_EXPERIMENTAL == 1 AND cfg->experimental_opt_in == true. */
bool fs_gov_is_experimental_enabled(const fs_gov_config_t *cfg);
bool fs_gov_compiled_experimental(void);
const char *fs_gov_strerror(int err);

/** Subsystem 1: ADPF thermal headroom curve + APerformanceHint 83.33 ms loop. */
void fs_gov_thermal_cfg_init_default(fs_gov_thermal_cfg_t *cfg);
float fs_gov_adpf_temp_c_to_headroom(const fs_gov_thermal_cfg_t *cfg, float temp_c);
float fs_gov_adpf_headroom_to_temp_c(const fs_gov_thermal_cfg_t *cfg, float headroom);
const char *fs_gov_throttle_state_name(fs_gov_throttle_state_t state);
void fs_gov_adpf_default_ops(fs_gov_adpf_ops_t *ops);

int fs_gov_adpf_init(const fs_gov_config_t *cfg,
                     fs_gov_adpf_t *gov,
                     const fs_gov_thermal_cfg_t *thermal_cfg,
                     const fs_gov_adpf_ops_t *ops,
                     double ema_alpha);
int fs_gov_adpf_open_session(fs_gov_adpf_t *gov,
                             const int32_t *tids,
                             size_t num_tids,
                             int64_t initial_target_ns);
void fs_gov_adpf_close_session(fs_gov_adpf_t *gov);
int fs_gov_adpf_record_headroom(fs_gov_adpf_t *gov, uint64_t timestamp_ns, float headroom);
int fs_gov_adpf_evaluate_throttle(const fs_gov_adpf_t *gov,
                                  int32_t forecast_s,
                                  fs_gov_adpf_decision_t *out_decision);
int fs_gov_adpf_report_actual_work(fs_gov_adpf_t *gov, uint64_t now_ns, int64_t actual_ns);
int fs_gov_adpf_update_target_work_duration(fs_gov_adpf_t *gov, int64_t target_ns);
int fs_gov_adpf_set_prefer_power_efficiency(fs_gov_adpf_t *gov, bool prefer_power_efficiency);

/** Subsystem 2: 1 Hz ARR idle scheduler hints. */
size_t fs_gov_arr_get_discrete_steps(const uint32_t **out_steps);
uint32_t fs_gov_arr_snap_hz(uint32_t requested_hz);
int fs_gov_arr_init(const fs_gov_config_t *cfg, fs_gov_arr_t *sched, uint32_t initial_hz);
int fs_gov_arr_tick(fs_gov_arr_t *sched, uint64_t now_ns, uint32_t *out_hz);
int fs_gov_arr_note_activity(fs_gov_arr_t *sched,
                             uint64_t now_ns,
                             uint32_t requested_hz,
                             uint32_t *out_hz);
int fs_gov_arr_decide_notify_expected_present(fs_gov_arr_t *sched,
                                              uint64_t now_ns,
                                              uint64_t expected_present_ns,
                                              uint32_t desired_hz,
                                              bool commit,
                                              fs_gov_arr_present_decision_t *out_decision);

/** Subsystem 3: LMKD <= 7.5 GiB pinned admission oracle + O_DIRECT threshold. */
void fs_gov_lmkd_policy_init_default(fs_gov_lmkd_policy_t *policy);
int fs_gov_lmkd_parse_meminfo_str(const char *str, size_t len, fs_gov_meminfo_t *out);
int fs_gov_lmkd_parse_vmstat_str(const char *str, size_t len, fs_gov_vmstat_t *out);
int fs_gov_lmkd_sample_proc(const fs_gov_config_t *cfg,
                            fs_gov_meminfo_t *out_mem,
                            fs_gov_vmstat_t *out_vm);
int fs_gov_lmkd_evaluate_admission(const fs_gov_config_t *cfg,
                                   const fs_gov_lmkd_policy_t *policy,
                                   const fs_gov_meminfo_t *mem,
                                   const fs_gov_vmstat_t *vm,
                                   const fs_gov_lmkd_request_t *req,
                                   fs_gov_lmkd_decision_t *out_decision);

/** Subsystem 4: SVE2-PMULL / NEON-AES-CTR cluster dispatcher. */
void fs_gov_probe_isa_caps(fs_gov_isa_caps_t *out_caps);
const char *fs_gov_crypto_impl_name(fs_gov_crypto_impl_t impl);
int fs_gov_crypto_select_dispatch(const fs_gov_config_t *cfg,
                                  fs_gov_crypto_op_t op,
                                  fs_gov_cpu_cluster_t cluster,
                                  const fs_gov_isa_caps_t *caps,
                                  fs_gov_crypto_dispatch_t *out_dispatch);

#ifdef __cplusplus
}
#endif

#endif /* FREESCHED_FS_GOVERNOR_H */
