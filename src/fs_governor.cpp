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

#include "freesched/fs_governor.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

#if defined(__ANDROID__) && defined(__ANDROID_API__) && (__ANDROID_API__ >= 33)
#include <android/performance_hint.h>
#include <android/thermal.h>
#endif

namespace {

constexpr uint32_t kArrDiscreteSteps[FS_GOV_ARR_STEP_COUNT] = {
    120U, 60U, 40U, 30U, 24U, 20U, 15U, 10U, 5U, 2U, 1U
};

bool is_adpf_active(const fs_gov_adpf_t *gov)
{
#if defined(FS_GOV_EXPERIMENTAL) && (FS_GOV_EXPERIMENTAL == 1)
    return (gov != nullptr && gov->experimental_active);
#else
    (void)gov;
    return false;
#endif
}

bool is_arr_active(const fs_gov_arr_t *sched)
{
#if defined(FS_GOV_EXPERIMENTAL) && (FS_GOV_EXPERIMENTAL == 1)
    return (sched != nullptr && sched->experimental_active);
#else
    (void)sched;
    return false;
#endif
}

const fs_gov_thermal_sample_t *history_at(const fs_gov_adpf_t *gov, size_t idx)
{
    const size_t oldest = (gov->history_count < FS_GOV_ADPF_HISTORY_CAP)
        ? 0U
        : gov->history_head;
    return &gov->history[(oldest + idx) % FS_GOV_ADPF_HISTORY_CAP];
}

fs_gov_throttle_state_t classify_headroom(const fs_gov_thermal_cfg_t *cfg, float headroom)
{
    fs_gov_thermal_cfg_t def_cfg;
    const fs_gov_thermal_cfg_t *c = cfg;
    if (c == nullptr) {
        fs_gov_thermal_cfg_init_default(&def_cfg);
        c = &def_cfg;
    }
    if (std::isnan(headroom)) {
        return FS_GOV_THROTTLE_NORMAL;
    }
    if (headroom >= c->thresholds[4]) {
        return FS_GOV_THROTTLE_EMERGENCY;
    }
    if (headroom >= c->thresholds[3]) {
        return FS_GOV_THROTTLE_CRITICAL;
    }
    if (headroom >= c->thresholds[2]) {
        return FS_GOV_THROTTLE_SEVERE_PREEMPT;
    }
    if (headroom >= c->thresholds[0]) {
        return FS_GOV_THROTTLE_LIGHT;
    }
    return FS_GOV_THROTTLE_NORMAL;
}

int forecast_headroom(const fs_gov_adpf_t *gov,
                      int32_t forecast_s,
                      float *out_forecast,
                      float *out_slope_per_sec)
{
    if (gov == nullptr || out_forecast == nullptr ||
        forecast_s < 0 || forecast_s > FS_GOV_ADPF_MAX_FORECAST_S ||
        gov->history_count == 0U) {
        return FS_GOV_ERR_INVALID;
    }

    const fs_gov_thermal_sample_t *latest = history_at(gov, gov->history_count - 1U);
    uint64_t cutoff_ns = 0ULL;
    if (gov->thermal_cfg.window_ns > 0ULL &&
        latest->timestamp_ns > gov->thermal_cfg.window_ns) {
        cutoff_ns = latest->timestamp_ns - gov->thermal_cfg.window_ns;
    }

    uint64_t t0_ns = 0ULL;
    bool has_t0 = false;
    size_t active = 0U;
    double sum_t = 0.0;
    double sum_y = 0.0;
    double sum_tt = 0.0;
    double sum_ty = 0.0;

    for (size_t i = 0U; i < gov->history_count; ++i) {
        const fs_gov_thermal_sample_t *s = history_at(gov, i);
        if (s->timestamp_ns < cutoff_ns) {
            continue;
        }
        if (!has_t0) {
            t0_ns = s->timestamp_ns;
            has_t0 = true;
        }
        const double t_sec = static_cast<double>(s->timestamp_ns - t0_ns) * 1e-9;
        const double y = static_cast<double>(s->headroom);
        sum_t += t_sec;
        sum_y += y;
        sum_tt += t_sec * t_sec;
        sum_ty += t_sec * y;
        ++active;
    }

    double slope = 0.0;
    if (active >= 2U) {
        const double n = static_cast<double>(active);
        const double denom = n * sum_tt - sum_t * sum_t;
        if (denom > 1e-12) {
            slope = (n * sum_ty - sum_t * sum_y) / denom;
        }
    }

    *out_forecast = latest->headroom + static_cast<float>(slope * static_cast<double>(forecast_s));
    if (out_slope_per_sec != nullptr) {
        *out_slope_per_sec = static_cast<float>(slope);
    }
    return FS_GOV_OK;
}

#if defined(__ANDROID__) && defined(__ANDROID_API__) && (__ANDROID_API__ >= 33)
struct android_hint_ctx {
    APerformanceHintManager *hint_mgr;
    AThermalManager *thermal_mgr;
};

int android_create_session(void *ctx,
                           const int32_t *tids,
                           size_t num_tids,
                           int64_t initial_target_ns,
                           void **out_session)
{
    auto *actx = static_cast<android_hint_ctx *>(ctx);
    if (actx == nullptr || tids == nullptr || num_tids == 0U || out_session == nullptr) {
        return -1;
    }
    if (actx->hint_mgr == nullptr) {
        actx->hint_mgr = APerformanceHint_getManager();
        if (actx->hint_mgr == nullptr) {
            return -1;
        }
    }
    APerformanceHintSession *sess =
        APerformanceHint_createSession(actx->hint_mgr, tids, num_tids, initial_target_ns);
    if (sess == nullptr) {
        return -1;
    }
    *out_session = static_cast<void *>(sess);
    return 0;
}

void android_close_session(void *ctx, void *session)
{
    (void)ctx;
    if (session != nullptr) {
        APerformanceHint_closeSession(static_cast<APerformanceHintSession *>(session));
    }
}

int android_report_actual(void *ctx, void *session, int64_t actual_ns)
{
    (void)ctx;
    if (session == nullptr) {
        return -1;
    }
    return APerformanceHint_reportActualWorkDuration(
        static_cast<APerformanceHintSession *>(session), actual_ns);
}

int android_update_target(void *ctx, void *session, int64_t target_ns)
{
    (void)ctx;
    if (session == nullptr) {
        return -1;
    }
    return APerformanceHint_updateTargetWorkDuration(
        static_cast<APerformanceHintSession *>(session), target_ns);
}

int android_set_power_eff(void *ctx, void *session, bool prefer_power_efficiency)
{
    (void)ctx;
    if (session == nullptr) {
        return -1;
    }
#if __ANDROID_API__ >= 35
    return APerformanceHint_setPreferPowerEfficiency(
        static_cast<APerformanceHintSession *>(session), prefer_power_efficiency);
#else
    (void)prefer_power_efficiency;
    return -1;
#endif
}

int android_get_rate(void *ctx, uint64_t *out_rate_ns)
{
    auto *actx = static_cast<android_hint_ctx *>(ctx);
    if (actx == nullptr || out_rate_ns == nullptr) {
        return -1;
    }
    if (actx->hint_mgr == nullptr) {
        actx->hint_mgr = APerformanceHint_getManager();
        if (actx->hint_mgr == nullptr) {
            return -1;
        }
    }
    const int64_t rate = APerformanceHint_getPreferredUpdateRateNanos(actx->hint_mgr);
    if (rate <= 0) {
        return -1;
    }
    *out_rate_ns = static_cast<uint64_t>(rate);
    return 0;
}

int android_get_headroom(void *ctx, int32_t forecast_s, float *out_headroom)
{
    auto *actx = static_cast<android_hint_ctx *>(ctx);
    if (actx == nullptr || out_headroom == nullptr) {
        return -1;
    }
    if (actx->thermal_mgr == nullptr) {
        actx->thermal_mgr = AThermal_acquireManager();
        if (actx->thermal_mgr == nullptr) {
            return -1;
        }
    }
    const float h = AThermal_getThermalHeadroom(actx->thermal_mgr, forecast_s);
    if (std::isnan(h)) {
        return -1;
    }
    *out_headroom = h;
    return 0;
}

android_hint_ctx g_android_ctx = {nullptr, nullptr};
#else
int stub_create_session(void *ctx,
                        const int32_t *tids,
                        size_t num_tids,
                        int64_t initial_target_ns,
                        void **out_session)
{
    (void)ctx;
    (void)tids;
    (void)num_tids;
    (void)initial_target_ns;
    if (out_session == nullptr) {
        return -1;
    }
    *out_session = reinterpret_cast<void *>(static_cast<uintptr_t>(0x1U));
    return 0;
}

void stub_close_session(void *ctx, void *session)
{
    (void)ctx;
    (void)session;
}

int stub_report_actual(void *ctx, void *session, int64_t actual_ns)
{
    (void)ctx;
    (void)session;
    (void)actual_ns;
    return 0;
}

int stub_update_target(void *ctx, void *session, int64_t target_ns)
{
    (void)ctx;
    (void)session;
    (void)target_ns;
    return 0;
}

int stub_set_power_eff(void *ctx, void *session, bool prefer_power_efficiency)
{
    (void)ctx;
    (void)session;
    (void)prefer_power_efficiency;
    return 0;
}

int stub_get_rate(void *ctx, uint64_t *out_rate_ns)
{
    (void)ctx;
    if (out_rate_ns == nullptr) {
        return -1;
    }
    *out_rate_ns = FS_GOV_ADPF_PREFERRED_UPDATE_RATE_NS;
    return 0;
}
#endif

int parse_u64_token(const char *s, const char *end, uint64_t *out_val)
{
    char buf[32];
    size_t len = 0U;

    while (s < end && std::isspace(static_cast<unsigned char>(*s))) {
        ++s;
    }
    if (s >= end || !std::isdigit(static_cast<unsigned char>(*s))) {
        return -1;
    }
    while (s + len < end && std::isdigit(static_cast<unsigned char>(s[len]))) {
        if (len + 1U >= sizeof(buf)) {
            return -1;
        }
        buf[len] = s[len];
        ++len;
    }
    buf[len] = '\0';

    errno = 0;
    char *ep = nullptr;
    const unsigned long long val = std::strtoull(buf, &ep, 10);
    if (errno == ERANGE || ep == buf || *ep != '\0') {
        return -1;
    }
    *out_val = static_cast<uint64_t>(val);
    return 0;
}

int read_proc_text_file(const char *path, char *buf, size_t cap, size_t *out_len)
{
    if (path == nullptr || buf == nullptr || cap < 2U || out_len == nullptr) {
        return FS_GOV_ERR_INVALID;
    }
    FILE *fp = std::fopen(path, "r");
    if (fp == nullptr) {
        return FS_GOV_ERR_IO;
    }
    size_t total = 0U;
    while (total + 1U < cap) {
        const size_t n = std::fread(buf + total, 1U, cap - 1U - total, fp);
        total += n;
        if (n == 0U) {
            break;
        }
    }
    if (std::ferror(fp)) {
        std::fclose(fp);
        return FS_GOV_ERR_IO;
    }
    std::fclose(fp);
    buf[total] = '\0';
    *out_len = total;
    return FS_GOV_OK;
}

uint64_t clamp_sub_cap(uint64_t avail_bytes, uint64_t reserve_bytes, uint64_t cap_bytes)
{
    if (avail_bytes <= reserve_bytes) {
        return 0ULL;
    }
    const uint64_t headroom = avail_bytes - reserve_bytes;
    return (headroom < cap_bytes) ? headroom : cap_bytes;
}

} // namespace

void fs_gov_config_init_default(fs_gov_config_t *cfg)
{
    if (cfg == nullptr) {
        return;
    }
    cfg->experimental_opt_in = false;
}

bool fs_gov_compiled_experimental(void)
{
#if defined(FS_GOV_EXPERIMENTAL) && (FS_GOV_EXPERIMENTAL == 1)
    return true;
#else
    return false;
#endif
}

bool fs_gov_is_experimental_enabled(const fs_gov_config_t *cfg)
{
#if defined(FS_GOV_EXPERIMENTAL) && (FS_GOV_EXPERIMENTAL == 1)
    return (cfg != nullptr && cfg->experimental_opt_in);
#else
    (void)cfg;
    return false;
#endif
}

const char *fs_gov_strerror(int err)
{
    switch (err) {
    case FS_GOV_OK:
        return "ok";
    case FS_GOV_REPORT_COALESCED:
        return "report coalesced within 83.33 ms rate limit";
    case FS_GOV_ERR_INVALID:
        return "invalid argument";
    case FS_GOV_ERR_OPS:
        return "governor backend ops failed";
    case FS_GOV_ERR_PARSE:
        return "failed to parse procfs payload";
    case FS_GOV_ERR_IO:
        return "procfs read failed";
    case FS_GOV_ERR_EXPERIMENTAL_DISABLED:
        return "experimental governor disabled (requires FS_GOV_EXPERIMENTAL=1 and cfg.experimental_opt_in=true)";
    default:
        return "unknown fs_gov error";
    }
}

/* ---------------- 1. ADPF Thermal Curve & APerformanceHint ---------------- */

void fs_gov_thermal_cfg_init_default(fs_gov_thermal_cfg_t *cfg)
{
    if (cfg == nullptr) {
        return;
    }
    cfg->base_c = FS_GOV_ADPF_DEFAULT_BASE_C;
    cfg->span_c = FS_GOV_ADPF_DEFAULT_SPAN_C;
    cfg->thresholds[0] = FS_GOV_ADPF_THRESH_LIGHT;
    cfg->thresholds[1] = FS_GOV_ADPF_THRESH_MODERATE;
    cfg->thresholds[2] = FS_GOV_ADPF_THRESH_SEVERE;
    cfg->thresholds[3] = FS_GOV_ADPF_THRESH_CRITICAL;
    cfg->thresholds[4] = FS_GOV_ADPF_THRESH_EMERGENCY;
    cfg->thresholds[5] = FS_GOV_ADPF_THRESH_SHUTDOWN;
    cfg->window_ns = 60000000000ULL;
}

float fs_gov_adpf_temp_c_to_headroom(const fs_gov_thermal_cfg_t *cfg, float temp_c)
{
    if (cfg == nullptr || !std::isfinite(cfg->span_c) || cfg->span_c <= 0.0f ||
        !std::isfinite(cfg->base_c) || !std::isfinite(temp_c)) {
        return NAN;
    }
    return (temp_c - cfg->base_c) / cfg->span_c;
}

float fs_gov_adpf_headroom_to_temp_c(const fs_gov_thermal_cfg_t *cfg, float headroom)
{
    if (cfg == nullptr || !std::isfinite(cfg->span_c) || cfg->span_c <= 0.0f ||
        !std::isfinite(cfg->base_c) || !std::isfinite(headroom)) {
        return NAN;
    }
    return headroom * cfg->span_c + cfg->base_c;
}

const char *fs_gov_throttle_state_name(fs_gov_throttle_state_t state)
{
    switch (state) {
    case FS_GOV_THROTTLE_NORMAL:
        return "NORMAL";
    case FS_GOV_THROTTLE_LIGHT:
        return "LIGHT_THROTTLE";
    case FS_GOV_THROTTLE_SEVERE_PREEMPT:
        return "SEVERE_PREEMPT";
    case FS_GOV_THROTTLE_CRITICAL:
        return "CRITICAL";
    case FS_GOV_THROTTLE_EMERGENCY:
        return "EMERGENCY";
    default:
        return "UNKNOWN";
    }
}

void fs_gov_adpf_default_ops(fs_gov_adpf_ops_t *ops)
{
    if (ops == nullptr) {
        return;
    }
    std::memset(ops, 0, sizeof(*ops));
#if defined(__ANDROID__) && defined(__ANDROID_API__) && (__ANDROID_API__ >= 33)
    ops->ctx = &g_android_ctx;
    ops->create_session = android_create_session;
    ops->close_session = android_close_session;
    ops->report_actual_work_duration = android_report_actual;
    ops->update_target_work_duration = android_update_target;
    ops->set_prefer_power_efficiency = android_set_power_eff;
    ops->get_preferred_update_rate_ns = android_get_rate;
    ops->get_thermal_headroom = android_get_headroom;
#else
    ops->ctx = nullptr;
    ops->create_session = stub_create_session;
    ops->close_session = stub_close_session;
    ops->report_actual_work_duration = stub_report_actual;
    ops->update_target_work_duration = stub_update_target;
    ops->set_prefer_power_efficiency = stub_set_power_eff;
    ops->get_preferred_update_rate_ns = stub_get_rate;
    ops->get_thermal_headroom = nullptr;
#endif
}

int fs_gov_adpf_init(const fs_gov_config_t *cfg,
                     fs_gov_adpf_t *gov,
                     const fs_gov_thermal_cfg_t *thermal_cfg,
                     const fs_gov_adpf_ops_t *ops,
                     double ema_alpha)
{
    if (gov == nullptr) {
        return FS_GOV_ERR_INVALID;
    }
    std::memset(gov, 0, sizeof(*gov));
    if (!fs_gov_is_experimental_enabled(cfg)) {
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }

    if (ema_alpha <= 0.0 || ema_alpha > 1.0 || std::isnan(ema_alpha)) {
        ema_alpha = 0.25;
    }

    if (thermal_cfg != nullptr) {
        if (!std::isfinite(thermal_cfg->span_c) || thermal_cfg->span_c <= 0.0f ||
            !std::isfinite(thermal_cfg->base_c)) {
            return FS_GOV_ERR_INVALID;
        }
        gov->thermal_cfg = *thermal_cfg;
    } else {
        fs_gov_thermal_cfg_init_default(&gov->thermal_cfg);
    }

    if (ops != nullptr) {
        gov->ops = *ops;
    } else {
        fs_gov_adpf_default_ops(&gov->ops);
    }

    uint64_t rate_ns = FS_GOV_ADPF_PREFERRED_UPDATE_RATE_NS;
    if (gov->ops.get_preferred_update_rate_ns != nullptr) {
        uint64_t probed = 0ULL;
        if (gov->ops.get_preferred_update_rate_ns(gov->ops.ctx, &probed) == 0 &&
            probed > 0ULL) {
            rate_ns = probed;
        }
    }

    gov->experimental_active = true;
    gov->preferred_update_rate_ns = rate_ns;
    gov->ema_alpha = ema_alpha;
    return FS_GOV_OK;
}

int fs_gov_adpf_open_session(fs_gov_adpf_t *gov,
                             const int32_t *tids,
                             size_t num_tids,
                             int64_t initial_target_ns)
{
    if (!is_adpf_active(gov)) {
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (tids == nullptr || num_tids == 0U || initial_target_ns <= 0) {
        return FS_GOV_ERR_INVALID;
    }
    if (gov->session_open) {
        fs_gov_adpf_close_session(gov);
    }
    if (gov->ops.create_session == nullptr) {
        return FS_GOV_ERR_OPS;
    }
    void *sess = nullptr;
    if (gov->ops.create_session(gov->ops.ctx, tids, num_tids, initial_target_ns, &sess) != 0) {
        return FS_GOV_ERR_OPS;
    }
    gov->session = sess;
    gov->session_open = true;
    gov->target_duration_ns = initial_target_ns;
    return FS_GOV_OK;
}

void fs_gov_adpf_close_session(fs_gov_adpf_t *gov)
{
    if (!is_adpf_active(gov) || !gov->session_open) {
        return;
    }
    if (gov->ops.close_session != nullptr) {
        gov->ops.close_session(gov->ops.ctx, gov->session);
    }
    gov->session = nullptr;
    gov->session_open = false;
}

int fs_gov_adpf_record_headroom(fs_gov_adpf_t *gov, uint64_t timestamp_ns, float headroom)
{
    if (!is_adpf_active(gov)) {
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (std::isnan(headroom) || std::isinf(headroom)) {
        return FS_GOV_ERR_INVALID;
    }
    if (gov->history_count > 0U) {
        const fs_gov_thermal_sample_t *latest = history_at(gov, gov->history_count - 1U);
        if (timestamp_ns < latest->timestamp_ns) {
            return FS_GOV_ERR_INVALID;
        }
    }
    gov->history[gov->history_head].timestamp_ns = timestamp_ns;
    gov->history[gov->history_head].headroom = headroom;
    gov->history_head = (gov->history_head + 1U) % FS_GOV_ADPF_HISTORY_CAP;
    if (gov->history_count < FS_GOV_ADPF_HISTORY_CAP) {
        ++gov->history_count;
    }
    return FS_GOV_OK;
}

int fs_gov_adpf_evaluate_throttle(const fs_gov_adpf_t *gov,
                                  int32_t forecast_s,
                                  fs_gov_adpf_decision_t *out_decision)
{
    if (!is_adpf_active(gov)) {
        if (out_decision != nullptr) {
            std::memset(out_decision, 0, sizeof(*out_decision));
            out_decision->state = FS_GOV_THROTTLE_NORMAL;
            out_decision->batch_scale = 1.0f;
        }
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (out_decision == nullptr) {
        return FS_GOV_ERR_INVALID;
    }

    float forecast = 0.0f;
    float slope = 0.0f;
    const int rc = forecast_headroom(gov, forecast_s, &forecast, &slope);
    if (rc != FS_GOV_OK) {
        return rc;
    }

    const fs_gov_thermal_sample_t *latest = history_at(gov, gov->history_count - 1U);
    const fs_gov_throttle_state_t cur_state =
        classify_headroom(&gov->thermal_cfg, latest->headroom);
    const fs_gov_throttle_state_t fc_state =
        classify_headroom(&gov->thermal_cfg, forecast);
    const fs_gov_throttle_state_t eff_state =
        (fc_state > cur_state) ? fc_state : cur_state;

    std::memset(out_decision, 0, sizeof(*out_decision));
    out_decision->state = eff_state;
    out_decision->current_headroom = latest->headroom;
    out_decision->forecast_headroom = forecast;
    out_decision->slope_per_sec = slope;
    out_decision->estimated_skin_c =
        fs_gov_adpf_headroom_to_temp_c(&gov->thermal_cfg, latest->headroom);
    out_decision->preemptive_trigger = (fc_state > cur_state);

    switch (eff_state) {
    case FS_GOV_THROTTLE_NORMAL:
        out_decision->batch_scale = 1.0f;
        out_decision->prefer_power_efficiency = false;
        break;
    case FS_GOV_THROTTLE_LIGHT: {
        const float eff_h =
            (forecast > latest->headroom) ? forecast : latest->headroom;
        out_decision->batch_scale =
            (eff_h >= gov->thermal_cfg.thresholds[1]) ? 0.65f : 0.80f;
        out_decision->prefer_power_efficiency =
            (eff_h >= gov->thermal_cfg.thresholds[1]);
        break;
    }
    case FS_GOV_THROTTLE_SEVERE_PREEMPT:
        out_decision->batch_scale = 0.50f;
        out_decision->prefer_power_efficiency = true;
        break;
    case FS_GOV_THROTTLE_CRITICAL:
        out_decision->batch_scale = 0.25f;
        out_decision->prefer_power_efficiency = true;
        break;
    case FS_GOV_THROTTLE_EMERGENCY:
    default:
        out_decision->batch_scale = 0.0f;
        out_decision->prefer_power_efficiency = true;
        break;
    }
    return FS_GOV_OK;
}

int fs_gov_adpf_report_actual_work(fs_gov_adpf_t *gov, uint64_t now_ns, int64_t actual_ns)
{
    if (!is_adpf_active(gov)) {
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (actual_ns <= 0 || (gov->has_last_report && now_ns < gov->last_report_ns)) {
        return FS_GOV_ERR_INVALID;
    }

    if (!gov->has_ema) {
        gov->ema_duration_ns = static_cast<double>(actual_ns);
        gov->has_ema = true;
    } else {
        gov->ema_duration_ns =
            gov->ema_alpha * static_cast<double>(actual_ns) +
            (1.0 - gov->ema_alpha) * gov->ema_duration_ns;
    }

    if (gov->has_last_report &&
        (now_ns - gov->last_report_ns) < gov->preferred_update_rate_ns) {
        ++gov->reports_coalesced;
        return FS_GOV_REPORT_COALESCED;
    }

    if (gov->session_open && gov->ops.report_actual_work_duration != nullptr) {
        if (gov->ops.report_actual_work_duration(gov->ops.ctx, gov->session, actual_ns) != 0) {
            return FS_GOV_ERR_OPS;
        }
    }

    gov->last_report_ns = now_ns;
    gov->has_last_report = true;
    ++gov->reports_sent;
    return FS_GOV_OK;
}

int fs_gov_adpf_update_target_work_duration(fs_gov_adpf_t *gov, int64_t target_ns)
{
    if (!is_adpf_active(gov)) {
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (target_ns <= 0) {
        return FS_GOV_ERR_INVALID;
    }
    if (gov->session_open && gov->ops.update_target_work_duration != nullptr) {
        if (gov->ops.update_target_work_duration(gov->ops.ctx, gov->session, target_ns) != 0) {
            return FS_GOV_ERR_OPS;
        }
    }
    gov->target_duration_ns = target_ns;
    return FS_GOV_OK;
}

int fs_gov_adpf_set_prefer_power_efficiency(fs_gov_adpf_t *gov, bool prefer_power_efficiency)
{
    if (!is_adpf_active(gov)) {
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (gov->session_open && gov->ops.set_prefer_power_efficiency != nullptr) {
        if (gov->ops.set_prefer_power_efficiency(
                gov->ops.ctx, gov->session, prefer_power_efficiency) != 0) {
            return FS_GOV_ERR_OPS;
        }
    }
    gov->prefer_power_efficiency = prefer_power_efficiency;
    return FS_GOV_OK;
}

/* ---------------- 2. 1 Hz ARR Idle Scheduler ---------------- */

size_t fs_gov_arr_get_discrete_steps(const uint32_t **out_steps)
{
    if (out_steps != nullptr) {
        *out_steps = kArrDiscreteSteps;
    }
    return FS_GOV_ARR_STEP_COUNT;
}

uint32_t fs_gov_arr_snap_hz(uint32_t requested_hz)
{
    if (requested_hz <= 1U) {
        return 1U;
    }
    if (requested_hz >= 120U) {
        return 120U;
    }
    for (size_t i = FS_GOV_ARR_STEP_COUNT; i > 0U; --i) {
        const uint32_t step = kArrDiscreteSteps[i - 1U];
        if (step >= requested_hz) {
            return step;
        }
    }
    return 120U;
}

int fs_gov_arr_init(const fs_gov_config_t *cfg, fs_gov_arr_t *sched, uint32_t initial_hz)
{
    if (sched == nullptr) {
        return FS_GOV_ERR_INVALID;
    }
    std::memset(sched, 0, sizeof(*sched));
    if (!fs_gov_is_experimental_enabled(cfg)) {
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    const uint32_t snapped = fs_gov_arr_snap_hz(initial_hz);
    sched->experimental_active = true;
    sched->current_hz = snapped;
    sched->target_hz = snapped;
    sched->idle_timer_ms = FS_GOV_ARR_IDLE_TIMER_MS;
    sched->heads_up_ns = FS_GOV_ARR_HEADS_UP_NS;
    sched->timeout_ns = FS_GOV_ARR_TIMEOUT_NS;
    sched->psr_active = (snapped == 1U);
    return FS_GOV_OK;
}

int fs_gov_arr_tick(fs_gov_arr_t *sched, uint64_t now_ns, uint32_t *out_hz)
{
    if (!is_arr_active(sched)) {
        if (out_hz != nullptr) {
            *out_hz = 0U;
        }
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (!sched->has_activity) {
        sched->last_activity_ns = now_ns;
        sched->has_activity = true;
        if (out_hz != nullptr) {
            *out_hz = sched->current_hz;
        }
        return FS_GOV_OK;
    }
    const uint64_t idle_ns =
        (now_ns > sched->last_activity_ns) ? (now_ns - sched->last_activity_ns) : 0ULL;
    const uint64_t idle_thresh_ns =
        static_cast<uint64_t>(sched->idle_timer_ms) * 1000000ULL;
    if (idle_ns >= idle_thresh_ns) {
        sched->current_hz = 1U;
        sched->psr_active = true;
    } else {
        sched->current_hz = sched->target_hz;
        sched->psr_active = (sched->current_hz == 1U);
    }
    if (out_hz != nullptr) {
        *out_hz = sched->current_hz;
    }
    return FS_GOV_OK;
}

int fs_gov_arr_note_activity(fs_gov_arr_t *sched,
                             uint64_t now_ns,
                             uint32_t requested_hz,
                             uint32_t *out_hz)
{
    if (!is_arr_active(sched)) {
        if (out_hz != nullptr) {
            *out_hz = 0U;
        }
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    const uint32_t snapped = fs_gov_arr_snap_hz(requested_hz);
    sched->target_hz = snapped;
    sched->current_hz = snapped;
    sched->last_activity_ns = now_ns;
    sched->has_activity = true;
    sched->psr_active = (snapped == 1U);
    if (out_hz != nullptr) {
        *out_hz = sched->current_hz;
    }
    return FS_GOV_OK;
}

int fs_gov_arr_decide_notify_expected_present(fs_gov_arr_t *sched,
                                              uint64_t now_ns,
                                              uint64_t expected_present_ns,
                                              uint32_t desired_hz,
                                              bool commit,
                                              fs_gov_arr_present_decision_t *out_decision)
{
    if (!is_arr_active(sched)) {
        if (out_decision != nullptr) {
            std::memset(out_decision, 0, sizeof(*out_decision));
        }
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (out_decision == nullptr || expected_present_ns < now_ns) {
        return FS_GOV_ERR_INVALID;
    }

    const uint32_t snapped = fs_gov_arr_snap_hz(desired_hz);
    const uint64_t lead_ns = expected_present_ns - now_ns;
    const bool timed_out = !sched->has_notify ||
        (now_ns >= sched->last_notify_ns &&
         (now_ns - sched->last_notify_ns) >= sched->timeout_ns);
    const bool low_refresh = (sched->current_hz < snapped) || sched->psr_active;

    std::memset(out_decision, 0, sizeof(*out_decision));
    out_decision->recommended_hz = snapped;
    out_decision->lead_ns = lead_ns;
    out_decision->psr_exit_required = sched->psr_active && (snapped > 1U);

    if (lead_ns > sched->timeout_ns) {
        out_decision->send_notify = false;
        out_decision->early_wakeup = false;
        out_decision->defer_until_ns = expected_present_ns - sched->timeout_ns;
        return FS_GOV_OK;
    }

    if (low_refresh || timed_out) {
        out_decision->send_notify = true;
        out_decision->early_wakeup = (lead_ns < sched->heads_up_ns) || sched->psr_active;
        out_decision->defer_until_ns = now_ns;
        if (commit) {
            sched->last_notify_ns = now_ns;
            sched->has_notify = true;
            sched->last_activity_ns = now_ns;
            sched->has_activity = true;
            sched->target_hz = snapped;
            sched->current_hz = snapped;
            sched->psr_active = (snapped == 1U);
        }
    } else {
        out_decision->send_notify = false;
        out_decision->early_wakeup = false;
        out_decision->defer_until_ns = now_ns;
    }
    return FS_GOV_OK;
}

/* ---------------- 3. LMKD Admission Oracle ---------------- */

void fs_gov_lmkd_policy_init_default(fs_gov_lmkd_policy_t *policy)
{
    if (policy == nullptr) {
        return;
    }
    policy->pinned_cap_bytes = FS_GOV_LMKD_PINNED_CAP_BYTES;
    policy->pinned_reserve_bytes = FS_GOV_LMKD_PINNED_RESERVE_BYTES;
    policy->unpinned_cap_bytes = FS_GOV_LMKD_UNPINNED_CAP_BYTES;
    policy->unpinned_reserve_bytes = FS_GOV_LMKD_UNPINNED_RESERVE_BYTES;
    policy->o_direct_model_threshold_bytes = FS_GOV_LMKD_O_DIRECT_THRESHOLD_BYTES;
    policy->filecache_min_kb = FS_GOV_LMKD_DEFAULT_FILECACHE_MIN_KB;
    policy->filecache_margin_kb = 65536ULL;
    policy->app_zram_ratio = FS_GOV_LMKD_DEFAULT_APP_ZRAM_RATIO;
    policy->weight_zram_ratio = FS_GOV_LMKD_DEFAULT_WEIGHT_ZRAM_RATIO;
}

int fs_gov_lmkd_parse_meminfo_str(const char *str, size_t len, fs_gov_meminfo_t *out)
{
    if (str == nullptr || out == nullptr) {
        return FS_GOV_ERR_INVALID;
    }
    std::memset(out, 0, sizeof(*out));
    const char *cur = str;
    const char *const end = str + len;
    bool has_active_file = false;
    bool has_inactive_file = false;

    while (cur < end) {
        const auto *nl = static_cast<const char *>(
            std::memchr(cur, '\n', static_cast<size_t>(end - cur)));
        const char *line_end = (nl != nullptr) ? nl : end;
        const auto *colon = static_cast<const char *>(
            std::memchr(cur, ':', static_cast<size_t>(line_end - cur)));

        if (colon != nullptr && colon > cur) {
            const size_t key_len = static_cast<size_t>(colon - cur);
            uint64_t val = 0ULL;
            if (parse_u64_token(colon + 1, line_end, &val) == 0) {
                if (key_len == 8U && std::memcmp(cur, "MemTotal", 8U) == 0) {
                    out->mem_total_kb = val;
                    out->has_mem_total = true;
                } else if (key_len == 7U && std::memcmp(cur, "MemFree", 7U) == 0) {
                    out->mem_free_kb = val;
                } else if (key_len == 12U && std::memcmp(cur, "MemAvailable", 12U) == 0) {
                    out->mem_available_kb = val;
                    out->has_mem_available = true;
                } else if (key_len == 7U && std::memcmp(cur, "Buffers", 7U) == 0) {
                    out->buffers_kb = val;
                } else if (key_len == 6U && std::memcmp(cur, "Cached", 6U) == 0) {
                    out->cached_kb = val;
                } else if (key_len == 10U && std::memcmp(cur, "SwapCached", 10U) == 0) {
                    out->swap_cached_kb = val;
                } else if (key_len == 12U && std::memcmp(cur, "Active(file)", 12U) == 0) {
                    out->active_file_kb = val;
                    has_active_file = true;
                } else if (key_len == 14U && std::memcmp(cur, "Inactive(file)", 14U) == 0) {
                    out->inactive_file_kb = val;
                    has_inactive_file = true;
                } else if (key_len == 11U && std::memcmp(cur, "Unevictable", 11U) == 0) {
                    out->unevictable_kb = val;
                } else if (key_len == 7U && std::memcmp(cur, "Mlocked", 7U) == 0) {
                    out->mlocked_kb = val;
                } else if (key_len == 9U && std::memcmp(cur, "SwapTotal", 9U) == 0) {
                    out->swap_total_kb = val;
                } else if (key_len == 8U && std::memcmp(cur, "SwapFree", 8U) == 0) {
                    out->swap_free_kb = val;
                } else if (key_len == 12U && std::memcmp(cur, "SReclaimable", 12U) == 0) {
                    out->sreclaimable_kb = val;
                } else if (key_len == 10U && std::memcmp(cur, "SUnreclaim", 10U) == 0) {
                    out->sunreclaim_kb = val;
                } else if (key_len == 12U && std::memcmp(cur, "KReclaimable", 12U) == 0) {
                    out->kreclaimable_kb = val;
                } else if (key_len == 8U && std::memcmp(cur, "CmaTotal", 8U) == 0) {
                    out->cma_total_kb = val;
                } else if (key_len == 7U && std::memcmp(cur, "CmaFree", 7U) == 0) {
                    out->cma_free_kb = val;
                }
            }
        }
        cur = (nl != nullptr) ? (nl + 1) : end;
    }

    out->has_file_counters = (has_active_file || has_inactive_file);
    if (!out->has_mem_total || !out->has_mem_available) {
        return FS_GOV_ERR_PARSE;
    }
    return FS_GOV_OK;
}

int fs_gov_lmkd_parse_vmstat_str(const char *str, size_t len, fs_gov_vmstat_t *out)
{
    if (str == nullptr || out == nullptr) {
        return FS_GOV_ERR_INVALID;
    }
    std::memset(out, 0, sizeof(*out));
    const char *cur = str;
    const char *const end = str + len;
    size_t parsed_lines = 0U;

    while (cur < end) {
        const auto *nl = static_cast<const char *>(
            std::memchr(cur, '\n', static_cast<size_t>(end - cur)));
        const char *line_end = (nl != nullptr) ? nl : end;
        const char *key_start = cur;
        while (key_start < line_end && std::isspace(static_cast<unsigned char>(*key_start))) {
            ++key_start;
        }
        const char *key_end = key_start;
        while (key_end < line_end && !std::isspace(static_cast<unsigned char>(*key_end))) {
            ++key_end;
        }

        uint64_t val = 0ULL;
        if (key_end > key_start && parse_u64_token(key_end, line_end, &val) == 0) {
            const size_t key_len = static_cast<size_t>(key_end - key_start);
            ++parsed_lines;
            if (key_len == 13U && std::memcmp(key_start, "pgscan_direct", 13U) == 0) {
                out->pgscan_direct = val;
                out->has_pgscan_direct = true;
            } else if (key_len == 13U && std::memcmp(key_start, "pgscan_kswapd", 13U) == 0) {
                out->pgscan_kswapd = val;
            } else if (key_len == 14U && std::memcmp(key_start, "pgsteal_direct", 14U) == 0) {
                out->pgsteal_direct = val;
            } else if (key_len == 14U && std::memcmp(key_start, "pgsteal_kswapd", 14U) == 0) {
                out->pgsteal_kswapd = val;
            } else if (key_len == 6U && std::memcmp(key_start, "pswpin", 6U) == 0) {
                out->pswpin = val;
            } else if (key_len == 7U && std::memcmp(key_start, "pswpout", 7U) == 0) {
                out->pswpout = val;
            } else if (key_len == 8U && std::memcmp(key_start, "oom_kill", 8U) == 0) {
                out->oom_kill = val;
            } else if (key_len == 23U &&
                       std::memcmp(key_start, "workingset_refault_anon", 23U) == 0) {
                out->workingset_refault_anon = val;
            } else if (key_len == 23U &&
                       std::memcmp(key_start, "workingset_refault_file", 23U) == 0) {
                out->workingset_refault_file = val;
            }
        }
        cur = (nl != nullptr) ? (nl + 1) : end;
    }

    return (parsed_lines == 0U) ? FS_GOV_ERR_PARSE : FS_GOV_OK;
}

int fs_gov_lmkd_sample_proc(const fs_gov_config_t *cfg,
                            fs_gov_meminfo_t *out_mem,
                            fs_gov_vmstat_t *out_vm)
{
    if (!fs_gov_is_experimental_enabled(cfg)) {
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (out_mem == nullptr || out_vm == nullptr) {
        return FS_GOV_ERR_INVALID;
    }
    char mem_buf[16384];
    char vm_buf[32768];
    size_t mem_len = 0U;
    size_t vm_len = 0U;
    int rc = read_proc_text_file("/proc/meminfo", mem_buf, sizeof(mem_buf), &mem_len);
    if (rc != FS_GOV_OK) {
        return rc;
    }
    rc = fs_gov_lmkd_parse_meminfo_str(mem_buf, mem_len, out_mem);
    if (rc != FS_GOV_OK) {
        return rc;
    }
    rc = read_proc_text_file("/proc/vmstat", vm_buf, sizeof(vm_buf), &vm_len);
    if (rc != FS_GOV_OK) {
        return rc;
    }
    return fs_gov_lmkd_parse_vmstat_str(vm_buf, vm_len, out_vm);
}

int fs_gov_lmkd_evaluate_admission(const fs_gov_config_t *cfg,
                                   const fs_gov_lmkd_policy_t *policy,
                                   const fs_gov_meminfo_t *mem,
                                   const fs_gov_vmstat_t *vm,
                                   const fs_gov_lmkd_request_t *req,
                                   fs_gov_lmkd_decision_t *out_decision)
{
    if (!fs_gov_is_experimental_enabled(cfg)) {
        if (out_decision != nullptr) {
            std::memset(out_decision, 0, sizeof(*out_decision));
        }
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }
    if (mem == nullptr || req == nullptr || out_decision == nullptr) {
        return FS_GOV_ERR_INVALID;
    }

    fs_gov_lmkd_policy_t def_pol;
    const fs_gov_lmkd_policy_t *p = policy;
    if (p == nullptr) {
        fs_gov_lmkd_policy_init_default(&def_pol);
        p = &def_pol;
    }

    std::memset(out_decision, 0, sizeof(*out_decision));

    const uint64_t avail_bytes = (mem->mem_available_kb > (UINT64_MAX / 1024ULL))
        ? UINT64_MAX
        : (mem->mem_available_kb * 1024ULL);
    const uint64_t safe_pinned =
        clamp_sub_cap(avail_bytes, p->pinned_reserve_bytes, p->pinned_cap_bytes);
    const uint64_t safe_unpinned =
        clamp_sub_cap(avail_bytes, p->unpinned_reserve_bytes, p->unpinned_cap_bytes);

    uint64_t filecache_kb = 0ULL;
    if (mem->has_file_counters) {
        filecache_kb = (mem->active_file_kb > UINT64_MAX - mem->inactive_file_kb)
            ? UINT64_MAX
            : (mem->active_file_kb + mem->inactive_file_kb);
    } else {
        filecache_kb = mem->cached_kb;
    }
    const uint64_t filecache_headroom_kb =
        (filecache_kb > p->filecache_min_kb) ? (filecache_kb - p->filecache_min_kb) : 0ULL;

    uint64_t zram_used_kb = 0ULL;
    if (mem->swap_total_kb >= mem->swap_free_kb) {
        zram_used_kb = mem->swap_total_kb - mem->swap_free_kb;
    }
    uint64_t zram_backing_kb = 0ULL;
    if (std::isfinite(p->app_zram_ratio) && p->app_zram_ratio > 0.0f) {
        const double backing =
            static_cast<double>(zram_used_kb) / static_cast<double>(p->app_zram_ratio);
        /* 2^64 is exact in IEEE-754 double; clamp before uint64_t conversion. */
        if (!std::isfinite(backing) || backing >= 18446744073709551616.0) {
            zram_backing_kb = UINT64_MAX;
        } else if (backing > 0.0) {
            zram_backing_kb = static_cast<uint64_t>(backing);
        }
    }

    float w_ratio = (std::isfinite(req->weight_zram_ratio) && req->weight_zram_ratio > 0.0f)
        ? req->weight_zram_ratio
        : p->weight_zram_ratio;
    if (!std::isfinite(w_ratio) || w_ratio <= 0.0f) {
        w_ratio = 1.0f;
    }
    if (w_ratio < 1.5f && req->model_bytes > 0ULL) {
        out_decision->reason_flags |= FS_GOV_LMKD_REASON_INCOMPRESSIBLE_WEIGHTS;
    }

    const uint64_t eff_model_bytes = (req->pinned_mlock_or_dmabuf || w_ratio <= 1.05f)
        ? req->model_bytes
        : static_cast<uint64_t>(static_cast<double>(req->model_bytes) / static_cast<double>(w_ratio));
    const uint64_t total_eff_bytes =
        (eff_model_bytes > UINT64_MAX - req->scratch_bytes)
            ? UINT64_MAX
            : (eff_model_bytes + req->scratch_bytes);

    out_decision->safe_pinned_bytes = safe_pinned;
    out_decision->safe_unpinned_bytes = safe_unpinned;
    out_decision->effective_dram_bytes = total_eff_bytes;
    out_decision->filecache_kb = filecache_kb;
    out_decision->filecache_headroom_kb = filecache_headroom_kb;
    out_decision->zram_used_logical_kb = zram_used_kb;
    out_decision->estimated_zram_backing_kb = zram_backing_kb;
    out_decision->admitted = true;

    if (req->pinned_mlock_or_dmabuf) {
        if (total_eff_bytes > safe_pinned) {
            out_decision->admitted = false;
            out_decision->reason_flags |= FS_GOV_LMKD_REASON_EXCEEDS_PINNED_CAP;
        }
    } else {
        if (total_eff_bytes > safe_unpinned) {
            out_decision->admitted = false;
            out_decision->reason_flags |= FS_GOV_LMKD_REASON_EXCEEDS_UNPINNED_CAP;
        }
    }

    if (req->model_bytes > p->o_direct_model_threshold_bytes) {
        out_decision->recommend_o_direct = true;
        out_decision->reason_flags |= FS_GOV_LMKD_REASON_MODEL_OVER_8G_O_DIRECT;
    }

    if (filecache_kb <= p->filecache_min_kb ||
        filecache_headroom_kb <= p->filecache_margin_kb) {
        out_decision->low_filecache = true;
        out_decision->recommend_o_direct = true;
        out_decision->reason_flags |= FS_GOV_LMKD_REASON_LOW_FILECACHE;
        if (filecache_kb <= p->filecache_min_kb) {
            out_decision->admitted = false;
        }
    }

    if (vm != nullptr) {
        if (vm->pgscan_direct > 0ULL) {
            out_decision->direct_reclaim_active = true;
            out_decision->recommend_o_direct = true;
            out_decision->reason_flags |= FS_GOV_LMKD_REASON_DIRECT_RECLAIM;
        }
        if (vm->oom_kill > 0ULL) {
            out_decision->admitted = false;
            out_decision->reason_flags |= FS_GOV_LMKD_REASON_OOM_KILL_OBSERVED;
        }
    }
    return FS_GOV_OK;
}

/* ---------------- 4. SVE2-PMULL / NEON-AES-CTR Dispatcher ---------------- */

void fs_gov_probe_isa_caps(fs_gov_isa_caps_t *out_caps)
{
    if (out_caps == nullptr) {
        return;
    }
    std::memset(out_caps, 0, sizeof(*out_caps));
#if defined(__linux__) && defined(__aarch64__)
    const unsigned long hwcap = getauxval(AT_HWCAP);
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
#ifdef HWCAP_ASIMD
    out_caps->has_neon = ((hwcap & HWCAP_ASIMD) != 0UL);
#else
    out_caps->has_neon = true;
#endif
#ifdef HWCAP_AES
    out_caps->has_aes = ((hwcap & HWCAP_AES) != 0UL);
#endif
#ifdef HWCAP_PMULL
    out_caps->has_pmull = ((hwcap & HWCAP_PMULL) != 0UL);
#endif
#ifdef HWCAP2_SVE2
    out_caps->has_sve2 = ((hwcap2 & HWCAP2_SVE2) != 0UL);
#endif
#ifdef HWCAP2_SVEAES
    out_caps->has_sve2_aes = ((hwcap2 & HWCAP2_SVEAES) != 0UL);
#endif
#ifdef HWCAP2_SVEPMULL
    out_caps->has_sve2_pmull = ((hwcap2 & HWCAP2_SVEPMULL) != 0UL);
#endif
#ifdef HWCAP2_SME2
    out_caps->has_sme2 = ((hwcap2 & HWCAP2_SME2) != 0UL);
#endif
    if (out_caps->has_sve2) {
        out_caps->sve_vl_bytes = 16U;
    }
    if (out_caps->has_sme2) {
        out_caps->sme_svl_bytes = 64U;
    }
#elif defined(__APPLE__) && defined(__aarch64__)
    out_caps->has_neon = true;
    out_caps->has_aes = true;
    out_caps->has_pmull = true;
#endif
}

const char *fs_gov_crypto_impl_name(fs_gov_crypto_impl_t impl)
{
    switch (impl) {
    case FS_GOV_CRYPTO_IMPL_SCALAR:
        return "SCALAR";
    case FS_GOV_CRYPTO_IMPL_NEON_AES_CTR:
        return "NEON-AES-CTR";
    case FS_GOV_CRYPTO_IMPL_SVE2_AES_CTR:
        return "SVE2-AES-CTR";
    case FS_GOV_CRYPTO_IMPL_NEON_PMULL:
        return "NEON-PMULL";
    case FS_GOV_CRYPTO_IMPL_SVE2_PMULL:
        return "SVE2-PMULL";
    case FS_GOV_CRYPTO_IMPL_NEON_AES_GCM:
        return "NEON-AES-GCM";
    case FS_GOV_CRYPTO_IMPL_HYBRID_SVE2_AES_SVE2_PMULL:
        return "HYBRID-SVE2-AES+SVE2-PMULL";
    case FS_GOV_CRYPTO_IMPL_HYBRID_NEON_AES_SVE2_PMULL:
        return "HYBRID-NEON-AES+SVE2-PMULL";
    default:
        return "UNKNOWN";
    }
}

int fs_gov_crypto_select_dispatch(const fs_gov_config_t *cfg,
                                  fs_gov_crypto_op_t op,
                                  fs_gov_cpu_cluster_t cluster,
                                  const fs_gov_isa_caps_t *caps,
                                  fs_gov_crypto_dispatch_t *out_dispatch)
{
    if (!fs_gov_is_experimental_enabled(cfg)) {
        if (out_dispatch != nullptr) {
            std::memset(out_dispatch, 0, sizeof(*out_dispatch));
            out_dispatch->op = op;
            out_dispatch->cluster = cluster;
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->aes_stage = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->ghash_stage = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->name = fs_gov_crypto_impl_name(FS_GOV_CRYPTO_IMPL_SCALAR);
            out_dispatch->rationale = "Experimental governor disabled; scalar stock passthrough";
        }
        return FS_GOV_ERR_EXPERIMENTAL_DISABLED;
    }

    if (caps == nullptr || out_dispatch == nullptr) {
        return FS_GOV_ERR_INVALID;
    }
    if (cluster != FS_GOV_CLUSTER_EFFICIENCY &&
        cluster != FS_GOV_CLUSTER_MID &&
        cluster != FS_GOV_CLUSTER_PRIME) {
        return FS_GOV_ERR_INVALID;
    }

    std::memset(out_dispatch, 0, sizeof(*out_dispatch));
    out_dispatch->op = op;
    out_dispatch->cluster = cluster;

    switch (op) {
    case FS_GOV_CRYPTO_AES_CTR:
        if (cluster == FS_GOV_CLUSTER_PRIME && caps->has_sve2 && caps->has_sve2_aes) {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_SVE2_AES_CTR;
            out_dispatch->aes_stage = FS_GOV_CRYPTO_IMPL_SVE2_AES_CTR;
            out_dispatch->rationale = "P-core selects SVE2-AES-CTR";
        } else if (caps->has_neon && caps->has_aes) {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_NEON_AES_CTR;
            out_dispatch->aes_stage = FS_GOV_CRYPTO_IMPL_NEON_AES_CTR;
            out_dispatch->rationale = (cluster == FS_GOV_CLUSTER_PRIME)
                ? "P-core fallback to NEON-AES-CTR (SVE2-AES unavailable)"
                : "M/E-cores select NEON-AES-CTR";
        } else {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->aes_stage = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->rationale = "Scalar fallback (NEON/AES ISA flags absent)";
        }
        out_dispatch->ghash_stage = FS_GOV_CRYPTO_IMPL_SCALAR;
        break;

    case FS_GOV_CRYPTO_PMULL_GHASH:
        if (caps->has_sve2 && caps->has_sve2_pmull) {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_SVE2_PMULL;
            out_dispatch->ghash_stage = FS_GOV_CRYPTO_IMPL_SVE2_PMULL;
            out_dispatch->rationale = "SVE2-PMULL selected across all clusters (P/M/E)";
        } else if (caps->has_neon && caps->has_pmull) {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_NEON_PMULL;
            out_dispatch->ghash_stage = FS_GOV_CRYPTO_IMPL_NEON_PMULL;
            out_dispatch->rationale = "Fallback to NEON-PMULL (SVE2-PMULL unavailable)";
        } else {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->ghash_stage = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->rationale = "Scalar fallback (PMULL ISA flags absent)";
        }
        out_dispatch->aes_stage = FS_GOV_CRYPTO_IMPL_SCALAR;
        break;

    case FS_GOV_CRYPTO_AES_GCM: {
        const bool has_sve2_aes_p = (cluster == FS_GOV_CLUSTER_PRIME) &&
                                    caps->has_sve2 && caps->has_sve2_aes;
        const bool has_neon_aes = caps->has_neon && caps->has_aes;
        const bool has_sve2_pmull = caps->has_sve2 && caps->has_sve2_pmull;
        const bool has_neon_pmull = caps->has_neon && caps->has_pmull;

        if (has_sve2_aes_p && has_sve2_pmull) {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_HYBRID_SVE2_AES_SVE2_PMULL;
            out_dispatch->aes_stage = FS_GOV_CRYPTO_IMPL_SVE2_AES_CTR;
            out_dispatch->ghash_stage = FS_GOV_CRYPTO_IMPL_SVE2_PMULL;
            out_dispatch->rationale = "P-core AES-GCM hybrid: SVE2-AES + SVE2-PMULL";
        } else if (has_neon_aes && has_sve2_pmull) {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_HYBRID_NEON_AES_SVE2_PMULL;
            out_dispatch->aes_stage = FS_GOV_CRYPTO_IMPL_NEON_AES_CTR;
            out_dispatch->ghash_stage = FS_GOV_CRYPTO_IMPL_SVE2_PMULL;
            out_dispatch->rationale = (cluster == FS_GOV_CLUSTER_PRIME)
                ? "P-core fallback AES-GCM: NEON-AES + SVE2-PMULL"
                : "M/E-core AES-GCM hybrid: NEON-AES + SVE2-PMULL";
        } else if (has_neon_aes && has_neon_pmull) {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_NEON_AES_GCM;
            out_dispatch->aes_stage = FS_GOV_CRYPTO_IMPL_NEON_AES_CTR;
            out_dispatch->ghash_stage = FS_GOV_CRYPTO_IMPL_NEON_PMULL;
            out_dispatch->rationale = "Fallback to NEON AES-GCM (SVE2 crypto unavailable)";
        } else {
            out_dispatch->impl = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->aes_stage = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->ghash_stage = FS_GOV_CRYPTO_IMPL_SCALAR;
            out_dispatch->rationale = "Scalar AES-GCM fallback (AES/PMULL flags absent)";
        }
        break;
    }

    default:
        return FS_GOV_ERR_INVALID;
    }

    out_dispatch->name = fs_gov_crypto_impl_name(out_dispatch->impl);
    return FS_GOV_OK;
}
