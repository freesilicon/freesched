/*
 * Public Android Thermal Dispatch Calendar: bounded queue depth,
 * hysteresis controller, rate-limited sampler, phase-aware CPU caps,
 * and headroom -> thermal-status public-signal fallback.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_thermal_calendar.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(__ANDROID__) && defined(__ANDROID_API__) && (__ANDROID_API__ >= 31)
#include <android/thermal.h>
#endif

namespace {

uint64_t steady_now_ms() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

bool threshold_usable(float v) { return std::isfinite(v) && v > 0.0f; }

uint32_t budget_field_or(uint32_t v, uint32_t fallback) { return v == 0u ? fallback : v; }

/* Ceiling for any configured CPU thread budget: absurd caps from a
 * garbage config can never reach a dispatcher. */
constexpr uint32_t kMaxThreads = 1024u;

uint32_t budget_clamped(uint32_t v, uint32_t fallback) {
  const uint32_t r = budget_field_or(v, fallback);
  return (r > kMaxThreads) ? kMaxThreads : r;
}

struct CalendarState {
  fs_thermal_calendar_config_t cfg;
  fs_thermal_sensors_t         sensors;
  int                          has_sensors = 0;

  fs_thermal_pressure_t pressure      = FS_PRESSURE_NORMAL;
  uint64_t              state_since_ms = 0u;

  /* Pending-transition dwell counters. */
  fs_thermal_pressure_t pending_target = FS_PRESSURE_NORMAL;
  int                   has_pending    = 0;
  uint32_t              pending_count  = 0u;

  fs_thermal_decision_t decision;
  int                   has_sample = 0;
  uint64_t              last_sample_ms = 0u;
};

fs_phase_thread_budget_t threads_for(const fs_thermal_calendar_config_t& cfg,
                                     fs_thermal_pressure_t               pressure) {
  switch (pressure) {
    case FS_PRESSURE_SEVERE: return cfg.threads_severe;
    case FS_PRESSURE_THROTTLED: return cfg.threads_throttled;
    case FS_PRESSURE_NORMAL:
    default: return cfg.threads_normal;
  }
}

uint32_t depth_midpoint(const fs_thermal_calendar_config_t& cfg) {
  /* Overflow-safe midpoint: min + (max - min) / 2. (Validated configs
   * guarantee queue_depth_min <= queue_depth_max.) */
  return cfg.queue_depth_min + (cfg.queue_depth_max - cfg.queue_depth_min) / 2u;
}

uint32_t queue_depth_for(const fs_thermal_calendar_config_t& cfg, fs_thermal_pressure_t pressure,
                         float headroom, int headroom_valid) {
  if (pressure == FS_PRESSURE_NORMAL) return cfg.queue_depth_max;
  if (pressure == FS_PRESSURE_SEVERE) return cfg.queue_depth_min;
  /* THROTTLED: ramp smoothly from max at enter_throttled to min at
   * enter_severe using the last valid headroom sample. All math is
   * done in double so extreme queue-depth bounds cannot overflow. */
  if (!headroom_valid || cfg.queue_depth_max <= cfg.queue_depth_min) {
    return (cfg.queue_depth_max <= cfg.queue_depth_min) ? cfg.queue_depth_min
                                                        : depth_midpoint(cfg);
  }
  const double lo = static_cast<double>(cfg.enter_throttled_headroom);
  const double hi = static_cast<double>(cfg.enter_severe_headroom);
  if (!(hi > lo)) return depth_midpoint(cfg);
  double t = (static_cast<double>(headroom) - lo) / (hi - lo);
  if (t < 0.0) t = 0.0;
  if (t > 1.0) t = 1.0;
  const double span = static_cast<double>(cfg.queue_depth_max - cfg.queue_depth_min);
  /* t * span <= span < 2^32, exactly representable here; cast is in range. */
  const uint32_t drop = static_cast<uint32_t>(t * span + 0.5);
  const uint32_t depth = cfg.queue_depth_max - drop;
  if (depth < cfg.queue_depth_min) return cfg.queue_depth_min;
  if (depth > cfg.queue_depth_max) return cfg.queue_depth_max;
  return depth;
}

void refresh_outputs(CalendarState* s, float headroom, int headroom_valid) {
  s->decision.pressure        = s->pressure;
  s->decision.queue_depth_cap = queue_depth_for(s->cfg, s->pressure, headroom, headroom_valid);
  s->decision.cpu_threads     = threads_for(s->cfg, s->pressure);
}

void clear_pending(CalendarState* s) {
  s->has_pending   = 0;
  s->pending_count = 0u;
}

void set_pressure(CalendarState* s, fs_thermal_pressure_t next, uint64_t now_ms) {
  if (next != s->pressure) {
    s->pressure         = next;
    s->state_since_ms   = now_ms;
    s->decision.state_changes += 1u;
  }
  clear_pending(s);
}

bool dwell_time_satisfied(const CalendarState* s, uint64_t now_ms) {
  if (s->cfg.min_state_dwell_ms == 0u) return true;
  if (now_ms < s->state_since_ms) return false;
  return (now_ms - s->state_since_ms) >= s->cfg.min_state_dwell_ms;
}

/*
 * Requests a transition to `target`. Upgrades need enter_dwell_samples
 * consecutive requests; downgrades need exit_dwell_samples plus the
 * minimum state-dwell time. `immediate` bypasses both (safety path:
 * headroom >= 1.0 or status >= CRITICAL). Downgrades step one level at
 * a time so recovery cannot jump SEVERE -> NORMAL on a single sample.
 */
void request_transition(CalendarState* s, fs_thermal_pressure_t target, uint64_t now_ms,
                        bool immediate) {
  if (target == s->pressure) {
    clear_pending(s);
    return;
  }
  if (immediate) {
    set_pressure(s, target, now_ms);
    return;
  }
  fs_thermal_pressure_t step = target;
  if (target < s->pressure) {
    step = static_cast<fs_thermal_pressure_t>(static_cast<int>(s->pressure) - 1);
  }
  const bool upgrading = (step > s->pressure);
  const uint32_t needed =
      upgrading ? s->cfg.enter_dwell_samples : s->cfg.exit_dwell_samples;
  if (s->has_pending && upgrading && s->pending_target > s->pressure) {
    /* Consecutive upgrade samples (e.g. THROTTLED followed by SEVERE) keep
     * accumulating toward the lowest agreed raised level so rising or
     * oscillating hot samples cannot starve throttling in NORMAL. */
    if (step < s->pending_target) {
      s->pending_target = step;
    }
    if (s->pending_count < needed) {
      s->pending_count += 1u;
    }
  } else if (!s->has_pending || s->pending_target != step) {
    s->has_pending    = 1;
    s->pending_target = step;
    s->pending_count  = 1u;
  } else if (s->pending_count < needed) {
    /* Capped at `needed`: further samples cannot overflow the counter,
     * and a count already at `needed` stays valid while the
     * minimum state-dwell time is still open. */
    s->pending_count += 1u;
  }
  if (s->pending_count < needed) return;
  if (!upgrading && !dwell_time_satisfied(s, now_ms)) return;
  set_pressure(s, s->pending_target, now_ms);
}

/* Instantaneous (pre-hysteresis) target implied by one valid sample. */
fs_thermal_pressure_t headroom_target(const fs_thermal_calendar_config_t& cfg,
                                      fs_thermal_pressure_t current, float headroom) {
  if (headroom >= cfg.enter_severe_headroom) return FS_PRESSURE_SEVERE;
  if (current == FS_PRESSURE_SEVERE && headroom > cfg.exit_severe_headroom) {
    return FS_PRESSURE_SEVERE;
  }
  if (headroom >= cfg.enter_throttled_headroom) return FS_PRESSURE_THROTTLED;
  if (current == FS_PRESSURE_SEVERE && headroom > cfg.exit_throttled_headroom) {
    return FS_PRESSURE_THROTTLED;
  }
  if (current == FS_PRESSURE_THROTTLED && headroom > cfg.exit_throttled_headroom) {
    return FS_PRESSURE_THROTTLED;
  }
  return FS_PRESSURE_NORMAL;
}

void apply_sample(CalendarState* s, float headroom, fs_thermal_status_t status, uint64_t now_ms) {
  /* Fail-closed: a status outside the defined ordinals (only possible
   * via a sensor callback or a bad cast) is treated as SHUTDOWN. */
  if (static_cast<int>(status) < static_cast<int>(FS_THERMAL_STATUS_NONE) ||
      static_cast<int>(status) > static_cast<int>(FS_THERMAL_STATUS_SHUTDOWN)) {
    status = FS_THERMAL_STATUS_SHUTDOWN;
  }
  const int valid = fs_thermal_headroom_valid(headroom);
  s->decision.headroom       = headroom;
  s->decision.status         = status;
  s->decision.sample_ms      = now_ms;
  s->decision.sampled_fresh  = 1;
  s->decision.fresh_samples += 1u;
  s->last_sample_ms          = now_ms;
  s->has_sample              = 1;

  if (valid) {
    s->decision.source      = FS_THERMAL_SOURCE_HEADROOM;
    s->decision.in_fallback = 0;
    if (headroom >= 1.0f) {
      request_transition(s, FS_PRESSURE_SEVERE, now_ms, true);
    } else {
      request_transition(s, headroom_target(s->cfg, s->pressure, headroom), now_ms, false);
    }
  } else {
    s->decision.source      = FS_THERMAL_SOURCE_STATUS_FALLBACK;
    s->decision.in_fallback = 1;
    const fs_thermal_pressure_t target = fs_thermal_status_to_pressure(status);
    const bool emergency = static_cast<int>(status) >= static_cast<int>(FS_THERMAL_STATUS_CRITICAL);
    request_transition(s, target, now_ms, emergency);
  }
  refresh_outputs(s, headroom, valid);
  s->decision.pressure = s->pressure;
}

void init_default_decision(CalendarState* s) {
  std::memset(&s->decision, 0, sizeof(s->decision));
  s->decision.pressure = FS_PRESSURE_NORMAL;
  s->decision.source   = FS_THERMAL_SOURCE_HEADROOM;
  s->decision.headroom = NAN;
  s->decision.status   = FS_THERMAL_STATUS_NONE;
  refresh_outputs(s, NAN, 0);
}

void resolve_config(const fs_thermal_calendar_config_t* in, fs_thermal_calendar_config_t* out) {
  const fs_thermal_calendar_config_t def = fs_thermal_calendar_config_default();
  *out = def;
  if (in == nullptr) return;
  const bool zeroed_dwell = (in->min_state_dwell_ms == 0u) &&
                            (in->min_poll_interval_ms == 0u) && (in->struct_size == 0u);
  out->queue_depth_max = budget_field_or(in->queue_depth_max, def.queue_depth_max);
  out->queue_depth_min = budget_field_or(in->queue_depth_min, def.queue_depth_min);
  out->enter_throttled_headroom =
      threshold_usable(in->enter_throttled_headroom) ? in->enter_throttled_headroom
                                                     : def.enter_throttled_headroom;
  out->exit_throttled_headroom =
      threshold_usable(in->exit_throttled_headroom) ? in->exit_throttled_headroom
                                                    : def.exit_throttled_headroom;
  out->enter_severe_headroom =
      threshold_usable(in->enter_severe_headroom) ? in->enter_severe_headroom
                                                  : def.enter_severe_headroom;
  out->exit_severe_headroom =
      threshold_usable(in->exit_severe_headroom) ? in->exit_severe_headroom : def.exit_severe_headroom;
  out->enter_dwell_samples = budget_field_or(in->enter_dwell_samples, def.enter_dwell_samples);
  out->exit_dwell_samples  = budget_field_or(in->exit_dwell_samples, def.exit_dwell_samples);
  /* A fully zeroed struct gets defaults; an explicit default-derived
   * config may legitimately carry 0 for these two fields. */
  out->min_state_dwell_ms   = zeroed_dwell ? def.min_state_dwell_ms : in->min_state_dwell_ms;
  out->min_poll_interval_ms = zeroed_dwell ? def.min_poll_interval_ms : in->min_poll_interval_ms;
  out->forecast_seconds     = (in->forecast_seconds > 0) ? in->forecast_seconds : def.forecast_seconds;
  out->threads_normal.prefill =
      budget_clamped(in->threads_normal.prefill, def.threads_normal.prefill);
  out->threads_normal.decode_compute_bound =
      budget_clamped(in->threads_normal.decode_compute_bound, def.threads_normal.decode_compute_bound);
  out->threads_normal.decode_bandwidth_bound = budget_clamped(
      in->threads_normal.decode_bandwidth_bound, def.threads_normal.decode_bandwidth_bound);
  out->threads_throttled.prefill =
      budget_clamped(in->threads_throttled.prefill, def.threads_throttled.prefill);
  out->threads_throttled.decode_compute_bound = budget_clamped(
      in->threads_throttled.decode_compute_bound, def.threads_throttled.decode_compute_bound);
  out->threads_throttled.decode_bandwidth_bound = budget_clamped(
      in->threads_throttled.decode_bandwidth_bound, def.threads_throttled.decode_bandwidth_bound);
  out->threads_severe.prefill =
      budget_clamped(in->threads_severe.prefill, def.threads_severe.prefill);
  out->threads_severe.decode_compute_bound =
      budget_clamped(in->threads_severe.decode_compute_bound, def.threads_severe.decode_compute_bound);
  out->threads_severe.decode_bandwidth_bound = budget_clamped(
      in->threads_severe.decode_bandwidth_bound, def.threads_severe.decode_bandwidth_bound);
}

bool config_is_valid(const fs_thermal_calendar_config_t& c) {
  if (c.queue_depth_min == 0u || c.queue_depth_min > c.queue_depth_max) return false;
  if (!(c.exit_throttled_headroom < c.enter_throttled_headroom)) return false;
  if (!(c.enter_throttled_headroom <= c.exit_severe_headroom)) return false;
  if (!(c.exit_severe_headroom < c.enter_severe_headroom)) return false;
  if (c.enter_dwell_samples == 0u || c.exit_dwell_samples == 0u) return false;
  if (c.forecast_seconds < 0) return false;
  return true;
}

CalendarState* as_state(fs_thermal_calendar_t* p) {
  return reinterpret_cast<CalendarState*>(p);
}
const CalendarState* as_state(const fs_thermal_calendar_t* p) {
  return reinterpret_cast<const CalendarState*>(p);
}

} /* namespace */

fs_thermal_calendar_config_t fs_thermal_calendar_config_default(void) {
  fs_thermal_calendar_config_t c;
  std::memset(&c, 0, sizeof(c));
  c.struct_size                 = static_cast<uint32_t>(sizeof(c));
  c.queue_depth_max             = 8u;
  c.queue_depth_min             = 1u;
  c.enter_throttled_headroom    = 0.70f;
  c.exit_throttled_headroom     = 0.55f;
  c.enter_severe_headroom       = 0.95f;
  c.exit_severe_headroom        = 0.85f;
  c.enter_dwell_samples         = 2u;
  c.exit_dwell_samples          = 3u;
  c.min_state_dwell_ms          = 5000u;
  c.min_poll_interval_ms        = 1000u;
  c.forecast_seconds            = 10;
  c.threads_normal.prefill                = 8u;
  c.threads_normal.decode_compute_bound   = 6u;
  c.threads_normal.decode_bandwidth_bound = 3u;
  c.threads_throttled.prefill                = 6u;
  c.threads_throttled.decode_compute_bound   = 4u;
  c.threads_throttled.decode_bandwidth_bound = 2u;
  c.threads_severe.prefill                = 4u;
  c.threads_severe.decode_compute_bound   = 2u;
  c.threads_severe.decode_bandwidth_bound = 1u;
  return c;
}

fs_status_t fs_thermal_calendar_create(const fs_thermal_calendar_config_t* cfg,
                                       const fs_thermal_sensors_t*         sensors,
                                       fs_thermal_calendar_t**             out_calendar) {
  if (out_calendar == nullptr) return FS_ERR_INVALID_ARG;
  *out_calendar = nullptr;
  if (sensors != nullptr && sensors->get_thermal_headroom == nullptr) return FS_ERR_INVALID_ARG;

  fs_thermal_calendar_config_t resolved;
  resolve_config(cfg, &resolved);
  if (!config_is_valid(resolved)) return FS_ERR_INVALID_ARG;

  CalendarState* s = new (std::nothrow) CalendarState();
  if (s == nullptr) return FS_ERR_NO_MEMORY;
  s->cfg = resolved;
  if (sensors != nullptr) {
    s->sensors     = *sensors;
    s->has_sensors = 1;
  }
  init_default_decision(s);
  *out_calendar = reinterpret_cast<fs_thermal_calendar_t*>(s);
  return FS_OK;
}

void fs_thermal_calendar_destroy(fs_thermal_calendar_t* calendar) {
  delete as_state(calendar);
}

void fs_thermal_calendar_reset(fs_thermal_calendar_t* calendar) {
  CalendarState* s = as_state(calendar);
  if (s == nullptr) return;
  s->pressure       = FS_PRESSURE_NORMAL;
  s->state_since_ms = 0u;
  clear_pending(s);
  s->has_sample     = 0;
  s->last_sample_ms = 0u;
  init_default_decision(s);
}

fs_status_t fs_thermal_calendar_poll(fs_thermal_calendar_t* calendar,
                                     fs_thermal_decision_t* out_decision) {
  CalendarState* s = as_state(calendar);
  if (s == nullptr || !s->has_sensors) return FS_ERR_INVALID_ARG;
  const uint64_t now_ms =
      (s->sensors.now_ms != nullptr) ? s->sensors.now_ms(s->sensors.user_data) : steady_now_ms();

  if (s->has_sample && s->cfg.min_poll_interval_ms > 0u && now_ms >= s->last_sample_ms &&
      (now_ms - s->last_sample_ms) < s->cfg.min_poll_interval_ms) {
    s->decision.sampled_fresh = 0;
    if (out_decision != nullptr) *out_decision = s->decision;
    return FS_OK;
  }

  const float headroom =
      s->sensors.get_thermal_headroom(s->cfg.forecast_seconds, s->sensors.user_data);
  fs_thermal_status_t status = s->decision.status;
  if (!fs_thermal_headroom_valid(headroom)) {
    if (s->sensors.get_thermal_status == nullptr) return FS_ERR_UNSUPPORTED;
    status = s->sensors.get_thermal_status(s->sensors.user_data);
  } else if (s->sensors.get_thermal_status != nullptr) {
    status = s->sensors.get_thermal_status(s->sensors.user_data);
  }
  apply_sample(s, headroom, status, now_ms);
  if (out_decision != nullptr) *out_decision = s->decision;
  return FS_OK;
}

fs_status_t fs_thermal_calendar_observe(fs_thermal_calendar_t* calendar, float headroom,
                                        fs_thermal_status_t status, uint64_t now_ms,
                                        fs_thermal_decision_t* out_decision) {
  CalendarState* s = as_state(calendar);
  if (s == nullptr) return FS_ERR_INVALID_ARG;
  if (static_cast<int>(status) < 0 ||
      static_cast<int>(status) > static_cast<int>(FS_THERMAL_STATUS_SHUTDOWN)) {
    return FS_ERR_INVALID_ARG;
  }
  apply_sample(s, headroom, status, now_ms);
  if (out_decision != nullptr) *out_decision = s->decision;
  return FS_OK;
}

fs_status_t fs_thermal_calendar_decision(const fs_thermal_calendar_t* calendar,
                                         fs_thermal_decision_t*       out_decision) {
  const CalendarState* s = as_state(calendar);
  if (s == nullptr || out_decision == nullptr) return FS_ERR_INVALID_ARG;
  *out_decision = s->decision;
  return FS_OK;
}

uint32_t fs_thermal_calendar_queue_depth_cap(const fs_thermal_calendar_t* calendar) {
  const CalendarState* s = as_state(calendar);
  return (s == nullptr) ? 0u : s->decision.queue_depth_cap;
}

uint32_t fs_thermal_calendar_cpu_threads(const fs_thermal_calendar_t* calendar,
                                         fs_dispatch_phase_t          phase) {
  const CalendarState* s = as_state(calendar);
  if (s == nullptr) return 0u;
  switch (phase) {
    case FS_PHASE_TC_PREFILL: return s->decision.cpu_threads.prefill;
    case FS_PHASE_TC_DECODE_COMPUTE_BOUND: return s->decision.cpu_threads.decode_compute_bound;
    case FS_PHASE_TC_DECODE_BANDWIDTH_BOUND: return s->decision.cpu_threads.decode_bandwidth_bound;
    default: return 0u;
  }
}

int fs_thermal_headroom_valid(float headroom) {
  return (std::isfinite(headroom) && headroom >= 0.0f) ? 1 : 0;
}

fs_thermal_pressure_t fs_thermal_status_to_pressure(fs_thermal_status_t status) {
  switch (status) {
    case FS_THERMAL_STATUS_MODERATE: return FS_PRESSURE_THROTTLED;
    case FS_THERMAL_STATUS_SEVERE:
    case FS_THERMAL_STATUS_CRITICAL:
    case FS_THERMAL_STATUS_EMERGENCY:
    case FS_THERMAL_STATUS_SHUTDOWN: return FS_PRESSURE_SEVERE;
    case FS_THERMAL_STATUS_NONE:
    case FS_THERMAL_STATUS_LIGHT: return FS_PRESSURE_NORMAL;
    default:
      /* Unknown ordinals fail closed to the most severe pressure. */
      return FS_PRESSURE_SEVERE;
  }
}

const char* fs_thermal_status_name(fs_thermal_status_t status) {
  switch (status) {
    case FS_THERMAL_STATUS_NONE: return "NONE";
    case FS_THERMAL_STATUS_LIGHT: return "LIGHT";
    case FS_THERMAL_STATUS_MODERATE: return "MODERATE";
    case FS_THERMAL_STATUS_SEVERE: return "SEVERE";
    case FS_THERMAL_STATUS_CRITICAL: return "CRITICAL";
    case FS_THERMAL_STATUS_EMERGENCY: return "EMERGENCY";
    case FS_THERMAL_STATUS_SHUTDOWN: return "SHUTDOWN";
  }
  return "UNKNOWN";
}

const char* fs_thermal_pressure_name(fs_thermal_pressure_t pressure) {
  switch (pressure) {
    case FS_PRESSURE_NORMAL: return "NORMAL";
    case FS_PRESSURE_THROTTLED: return "THROTTLED";
    case FS_PRESSURE_SEVERE: return "SEVERE";
  }
  return "UNKNOWN";
}

const char* fs_thermal_signal_source_name(fs_thermal_signal_source_t source) {
  switch (source) {
    case FS_THERMAL_SOURCE_HEADROOM: return "HEADROOM";
    case FS_THERMAL_SOURCE_STATUS_FALLBACK: return "STATUS_FALLBACK";
  }
  return "UNKNOWN";
}

const char* fs_dispatch_phase_name(fs_dispatch_phase_t phase) {
  switch (phase) {
    case FS_PHASE_TC_PREFILL: return "PREFILL";
    case FS_PHASE_TC_DECODE_COMPUTE_BOUND: return "DECODE_COMPUTE_BOUND";
    case FS_PHASE_TC_DECODE_BANDWIDTH_BOUND: return "DECODE_BANDWIDTH_BOUND";
    default: return "UNKNOWN";
  }
}

/* =========================================================================
 * Optional Android NDK adapter
 * ========================================================================= */

#if defined(__ANDROID__) && defined(__ANDROID_API__) && (__ANDROID_API__ >= 31)
namespace {
struct AndroidThermalCtx {
  AThermalManager* manager;
};

float android_headroom(int32_t forecast_seconds, void* user_data) {
  AndroidThermalCtx* ctx = static_cast<AndroidThermalCtx*>(user_data);
  if (ctx == nullptr || ctx->manager == nullptr) return NAN;
  return AThermal_getThermalHeadroom(ctx->manager, static_cast<int>(forecast_seconds));
}

fs_thermal_status_t android_status(void* user_data) {
  AndroidThermalCtx* ctx = static_cast<AndroidThermalCtx*>(user_data);
  if (ctx == nullptr || ctx->manager == nullptr) return FS_THERMAL_STATUS_NONE;
  switch (AThermal_getCurrentThermalStatus(ctx->manager)) {
    case ATHERMAL_STATUS_LIGHT: return FS_THERMAL_STATUS_LIGHT;
    case ATHERMAL_STATUS_MODERATE: return FS_THERMAL_STATUS_MODERATE;
    case ATHERMAL_STATUS_SEVERE: return FS_THERMAL_STATUS_SEVERE;
    case ATHERMAL_STATUS_CRITICAL: return FS_THERMAL_STATUS_CRITICAL;
    case ATHERMAL_STATUS_EMERGENCY: return FS_THERMAL_STATUS_EMERGENCY;
    case ATHERMAL_STATUS_SHUTDOWN: return FS_THERMAL_STATUS_SHUTDOWN;
    case ATHERMAL_STATUS_NONE:
    default: return FS_THERMAL_STATUS_NONE;
  }
}
} /* namespace */

fs_status_t fs_thermal_calendar_android_sensors(fs_thermal_sensors_t* out_sensors) {
  if (out_sensors == nullptr) return FS_ERR_INVALID_ARG;
  AThermalManager* manager = AThermal_acquireManager();
  if (manager == nullptr) return FS_ERR_UNSUPPORTED;
  AndroidThermalCtx* ctx = static_cast<AndroidThermalCtx*>(std::malloc(sizeof(AndroidThermalCtx)));
  if (ctx == nullptr) {
    AThermal_releaseManager(manager);
    return FS_ERR_NO_MEMORY;
  }
  ctx->manager = manager;
  std::memset(out_sensors, 0, sizeof(*out_sensors));
  out_sensors->get_thermal_headroom = &android_headroom;
  out_sensors->get_thermal_status   = &android_status;
  out_sensors->now_ms               = nullptr;
  out_sensors->user_data            = ctx;
  return FS_OK;
}

void fs_thermal_calendar_android_sensors_release(fs_thermal_sensors_t* sensors) {
  if (sensors == nullptr || sensors->user_data == nullptr) return;
  AndroidThermalCtx* ctx = static_cast<AndroidThermalCtx*>(sensors->user_data);
  if (ctx->manager != nullptr) AThermal_releaseManager(ctx->manager);
  std::free(ctx);
  std::memset(sensors, 0, sizeof(*sensors));
}
#else
fs_status_t fs_thermal_calendar_android_sensors(fs_thermal_sensors_t* out_sensors) {
  if (out_sensors == nullptr) return FS_ERR_INVALID_ARG;
  return FS_ERR_UNSUPPORTED;
}

void fs_thermal_calendar_android_sensors_release(fs_thermal_sensors_t* sensors) {
  (void)sensors;
}
#endif
