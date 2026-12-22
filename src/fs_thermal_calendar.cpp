/*
 * Public Android Thermal Dispatch Calendar: bounded queue depth,
 * hysteresis controller, rate-limited sampler, phase-aware CPU caps,
 * and headroom -> thermal-status public-signal fallback.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_internal.h"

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

constexpr size_t   kMaxScheduleBytes = 64u * 1024u;
constexpr uint32_t kMaxScheduleRows  = 64u;
constexpr uint32_t kMaxPromptTokens  = 1u << 20;
constexpr uint32_t kMaxChunkTokens   = 1u << 16;
constexpr double   kMaxGmac          = 1e6;

/* Ordered cool to hot. */
enum ThermalState : uint32_t { kNominal = 0, kLight = 1, kModerate = 2, kSevere = 3 };
enum Objective : uint32_t { kAnyObjective = 0, kSpeed = 1, kLowPower = 2 };

struct ScheduleRow {
  uint32_t           state;
  fs_phase_t         phase;
  uint32_t           objective;
  uint32_t           min_tokens;
  double             min_gmac_per_chunk;
  fs_dispatch_hint_t hint;
};

struct Schedule {
  fs_hw_profile_t target;
  uint32_t        excluded; /* Bitmask of (1u << fs_dev_t) */
  uint32_t        num_rows;
  ScheduleRow     rows[kMaxScheduleRows];
};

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

  Schedule schedule;
  bool     has_schedule = false;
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

/* -------------------------------------------------------------------------
 * Schedule table parser
 *
 * Schema-directed, so nesting is fixed and nothing recurses. Strings are
 * only ever compared with known names; escapes are therefore not needed and
 * are rejected.
 * ------------------------------------------------------------------------- */

struct Text {
  const char* data;
  size_t      len;
  bool is(const char* s) const { return std::strlen(s) == len && std::memcmp(s, data, len) == 0; }
};

struct Reader {
  const char* p;
  const char* end;

  void skip_ws() {
    while (p != end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }
  bool take(char c) {
    skip_ws();
    if (p == end || *p != c) return false;
    ++p;
    return true;
  }
  bool text(Text* out) {
    if (!take('"')) return false;
    out->data = p;
    while (p != end && *p != '"') {
      if (static_cast<unsigned char>(*p) < 0x20u || *p == '\\') return false;
      ++p;
    }
    if (p == end) return false;
    out->len = static_cast<size_t>(p - out->data);
    ++p;
    return true;
  }
  bool digit() const { return p != end && *p >= '0' && *p <= '9'; }

  /* Non-negative JSON number. Hand-written because strtod depends on the locale. */
  bool number(double* out) {
    skip_ws();
    if (!digit()) return false;
    const bool leading_zero = (*p == '0');
    double     v            = 0.0;
    int        digits       = 0;
    int        scale        = 0;
    for (; digit(); ++p, ++digits) v = v * 10.0 + (*p - '0');
    if (leading_zero && digits > 1) return false;
    if (p != end && *p == '.') {
      ++p;
      if (!digit()) return false;
      for (; digit(); ++p, ++digits, --scale) v = v * 10.0 + (*p - '0');
    }
    if (p != end && (*p == 'e' || *p == 'E')) {
      ++p;
      const bool negative = (p != end && *p == '-');
      if (p != end && (*p == '-' || *p == '+')) ++p;
      if (!digit()) return false;
      int exponent = 0;
      for (; digit(); ++p) exponent = exponent < 1000 ? exponent * 10 + (*p - '0') : exponent;
      scale += negative ? -exponent : exponent;
    }
    if (digits > 32) return false;
    v = scale < 0 ? v / std::pow(10.0, -scale) : v * std::pow(10.0, scale);
    if (!std::isfinite(v)) return false;
    *out = v;
    return true;
  }
  bool integer(uint32_t lo, uint32_t hi, uint32_t* out) {
    double v = 0.0;
    if (!number(&v) || v < static_cast<double>(lo) || v > static_cast<double>(hi)) return false;
    *out = static_cast<uint32_t>(v);
    return static_cast<double>(*out) == v;
  }
  template <size_t N>
  bool name(const char* const (&names)[N], uint32_t* out) {
    Text t;
    if (!text(&t)) return false;
    for (uint32_t i = 0; i < N; ++i) {
      if (t.is(names[i])) {
        *out = i;
        return true;
      }
    }
    return false;
  }
  bool engine(fs_dev_t* out) {
    static const char* const kNames[] = {"tpu", "gpu_vk", "cpu_neon", "cpu_sme2", "htp0", "htp1"};
    static const fs_dev_t kDevs[] = {FS_DEV_TPU,      FS_DEV_GPU_VK, FS_DEV_CPU_NEON,
                                     FS_DEV_CPU_SME2, FS_DEV_HTP0,   FS_DEV_HTP1};
    uint32_t i = 0u;
    if (!name(kNames, &i)) return false;
    *out = kDevs[i];
    return true;
  }
  /* Reads `"key":` and rejects unknown and repeated keys. */
  template <size_t N>
  bool key(const char* const (&names)[N], uint32_t* seen, uint32_t* out) {
    if (!name(names, out) || !take(':') || (*seen & (1u << *out)) != 0u) return false;
    *seen |= 1u << *out;
    return true;
  }
};

bool cpu_dev(fs_dev_t dev) { return dev == FS_DEV_CPU_NEON || dev == FS_DEV_CPU_SME2; }

bool parse_row(Reader* r, ScheduleRow* row) {
  static const char* const kKeys[] = {"thermal_state", "phase", "objective", "min_tokens",
                                      "min_gmac_per_chunk", "ffn_engine", "ffn_dtype",
                                      "companion_engine", "chunk_tokens", "cpu_threads", "cpu_tier"};
  static const char* const kStates[]     = {"nominal", "light", "moderate", "severe"};
  static const char* const kPhases[]     = {"prefill", "decode"};
  static const char* const kObjectives[] = {"any", "speed", "low_power"};
  static const char* const kDtypes[]     = {"f32", "f16", "i8"};
  static const char* const kTiers[]      = {"any", "little", "mid", "prime"};
  constexpr uint32_t       kAllKeys      = (1u << (sizeof(kKeys) / sizeof(kKeys[0]))) - 1u;

  std::memset(row, 0, sizeof(*row));
  if (!r->take('{')) return false;
  uint32_t seen = 0u;
  do {
    uint32_t k = 0u;
    uint32_t v = 0u;
    if (!r->key(kKeys, &seen, &k)) return false;
    bool ok = false;
    switch (k) {
      case 0u: ok = r->name(kStates, &row->state); break;
      case 1u:
        ok         = r->name(kPhases, &v);
        row->phase = v == 0u ? FS_PHASE_PREFILL : FS_PHASE_DECODE;
        break;
      case 2u: ok = r->name(kObjectives, &row->objective); break;
      case 3u: ok = r->integer(1u, kMaxPromptTokens, &row->min_tokens); break;
      case 4u: ok = r->number(&row->min_gmac_per_chunk) && row->min_gmac_per_chunk <= kMaxGmac; break;
      case 5u: ok = r->engine(&row->hint.ffn_dev); break;
      case 6u:
        ok                  = r->name(kDtypes, &v);
        row->hint.ffn_dtype = v == 0u ? FS_DTYPE_F32 : v == 1u ? FS_DTYPE_F16 : FS_DTYPE_I8;
        break;
      case 7u: ok = r->engine(&row->hint.companion_dev); break;
      case 8u: ok = r->integer(0u, kMaxChunkTokens, &row->hint.chunk_tokens); break;
      case 9u: ok = r->integer(1u, kMaxThreads, &row->hint.cpu_threads); break;
      case 10u:
        ok                 = r->name(kTiers, &v);
        row->hint.cpu_tier = static_cast<fs_core_tier_t>(v);
        break;
      default: break;
    }
    if (!ok) return false;
  } while (r->take(','));
  if (!r->take('}') || seen != kAllKeys) return false;

  const bool split = row->hint.ffn_dev != row->hint.companion_dev;
  if (split != (row->hint.chunk_tokens != 0u)) return false;
  /* A split overlaps an accelerator with the calling CPU thread. */
  if (split && (cpu_dev(row->hint.ffn_dev) || !cpu_dev(row->hint.companion_dev))) return false;
  return row->hint.cpu_tier == FS_CORE_TIER_ANY || cpu_dev(row->hint.companion_dev);
}

bool parse_schedule(const char* json, size_t len, Schedule* out) {
  static const char* const kKeys[] = {"schema", "target", "exclude_engines", "entries"};
  static const fs_hw_profile_t kTargets[] = {FS_PROFILE_HOST_MOCK, FS_PROFILE_PIXEL10_LAGUNA,
                                             FS_PROFILE_PIXEL11_MALIBU, FS_PROFILE_QCOM_IQ9075};
  std::memset(out, 0, sizeof(*out));
  Reader   r    = {json, json + len};
  uint32_t seen = 0u;
  if (!r.take('{')) return false;
  do {
    uint32_t k = 0u;
    Text     t;
    if (!r.key(kKeys, &seen, &k)) return false;
    if (k == 0u) {
      if (!r.text(&t) || !t.is("fs_thermal_calendar.v1")) return false;
    } else if (k == 1u) {
      if (!r.text(&t)) return false;
      for (fs_hw_profile_t target : kTargets) {
        if (t.is(fs_profile_name(target))) out->target = target;
      }
      if (out->target == FS_PROFILE_AUTO) return false;
    } else {
      if (!r.take('[')) return false;
      if (k == 2u && r.take(']')) continue;
      do {
        if (k == 2u) {
          fs_dev_t dev = FS_DEV_NONE;
          if (!r.engine(&dev)) return false;
          out->excluded |= 1u << static_cast<uint32_t>(dev);
        } else if (out->num_rows == kMaxScheduleRows ||
                   !parse_row(&r, &out->rows[out->num_rows++])) {
          return false;
        }
      } while (r.take(','));
      if (!r.take(']')) return false;
    }
  } while (r.take(','));
  if (!r.take('}') || seen != 0xFu) return false;
  r.skip_ws();
  if (r.p != r.end) return false;
  for (uint32_t i = 0; i < out->num_rows; ++i) {
    const fs_dispatch_hint_t& h = out->rows[i].hint;
    const uint32_t used = (1u << static_cast<uint32_t>(h.ffn_dev)) | (1u << static_cast<uint32_t>(h.companion_dev));
    if ((used & out->excluded) != 0u) return false;
  }
  return true;
}

/* The hotter of the reported status and the hysteresis state wins. */
uint32_t thermal_state(const fs_thermal_decision_t& d) {
  uint32_t by_status = kSevere;
  switch (d.status) {
    case FS_THERMAL_STATUS_NONE: by_status = kNominal; break;
    case FS_THERMAL_STATUS_LIGHT: by_status = kLight; break;
    case FS_THERMAL_STATUS_MODERATE: by_status = kModerate; break;
    default: break;
  }
  const uint32_t by_pressure = d.pressure == FS_PRESSURE_NORMAL      ? kNominal
                               : d.pressure == FS_PRESSURE_THROTTLED ? kLight
                                                                     : kSevere;
  return by_status > by_pressure ? by_status : by_pressure;
}

} /* namespace */

fs_phase_t fs_calendar_phase_internal(const fs_op_desc_t* op, uint32_t prefill_threshold) {
  if (op->phase != FS_PHASE_AUTO) {
    return op->phase == FS_PHASE_PREFILL || op->phase == FS_PHASE_DECODE ? op->phase : FS_PHASE_AUTO;
  }
  switch (op->type) {
    case FS_OP_PREFILL_GEMM: return FS_PHASE_PREFILL;
    case FS_OP_DECODE_GEMV: return FS_PHASE_DECODE;
    case FS_OP_GEMM:
    case FS_OP_SWIGLU: return op->m_dim >= prefill_threshold ? FS_PHASE_PREFILL : FS_PHASE_DECODE;
    default: return FS_PHASE_AUTO;
  }
}

double fs_op_gmac_internal(const fs_op_desc_t* op) {
  const double m = op->m_dim, k = op->k_dim, n = op->n_dim;
  const double h = op->h_dim > 0u ? op->h_dim : n;
  switch (op->type) {
    case FS_OP_SWIGLU: return m * (2.0 * k * h + h * n) / 1e9;
    case FS_OP_GEMM:
    case FS_OP_PREFILL_GEMM:
    case FS_OP_DECODE_GEMV: return m * k * n / 1e9;
    default: return 0.0;
  }
}

bool fs_calendar_active_internal(const fs_thermal_calendar_t* calendar, fs_hw_profile_t profile) {
  const CalendarState* s = as_state(calendar);
  return s != nullptr && s->has_schedule && s->schedule.target == profile;
}

bool fs_calendar_targets_other_internal(const fs_thermal_calendar_t* calendar, fs_hw_profile_t profile) {
  const CalendarState* s = as_state(calendar);
  return s != nullptr && s->has_schedule && s->schedule.target != profile;
}

bool fs_calendar_excludes_internal(const fs_thermal_calendar_t* calendar, fs_dev_t dev) {
  const CalendarState* s = as_state(calendar);
  return s != nullptr && s->has_schedule &&
         (s->schedule.excluded & (1u << static_cast<uint32_t>(dev))) != 0u;
}

bool fs_calendar_lookup_internal(const fs_thermal_calendar_t* calendar, const fs_op_desc_t* op,
                                 fs_phase_t phase, fs_calendar_match_t match,
                                 fs_dispatch_hint_t* out_hint) {
  const CalendarState* s = as_state(calendar);
  if (s == nullptr || !s->has_schedule || op->m_dim == 0u) return false;
  const uint32_t state = thermal_state(s->decision);
  const uint32_t want  = (op->route_flags & FS_ROUTE_PREFER_LOW_POWER) != 0u ? kLowPower : kSpeed;
  const double   gmac  = fs_op_gmac_internal(op);
  for (uint32_t i = 0; i < s->schedule.num_rows; ++i) {
    const ScheduleRow& row   = s->schedule.rows[i];
    const uint32_t     chunk = row.hint.chunk_tokens;
    if (row.state != state || row.phase != phase) continue;
    if (row.objective != kAnyObjective && row.objective != want) continue;
    double gmac_per_chunk = gmac;
    if (chunk != 0u && match == FS_CALENDAR_CHUNK) {
      if (op->m_dim > chunk) continue; /* Longer than the calibrated chunk */
    } else if (chunk != 0u) {
      /* One chunk has nothing to overlap with. */
      if (match == FS_CALENDAR_SINGLE || op->m_dim < row.min_tokens || op->m_dim / 2u < chunk) continue;
      gmac_per_chunk = gmac * chunk / op->m_dim;
    } else if (op->m_dim < row.min_tokens) {
      continue;
    }
    if (gmac_per_chunk < row.min_gmac_per_chunk) continue;
    *out_hint = row.hint;
    const uint32_t budget = phase == FS_PHASE_PREFILL ? s->decision.cpu_threads.prefill
                                                      : s->decision.cpu_threads.decode_compute_bound;
    if (out_hint->cpu_threads > budget) out_hint->cpu_threads = budget;
    return true;
  }
  return false;
}

fs_status_t fs_thermal_calendar_load_schedule(fs_thermal_calendar_t* calendar, const char* json,
                                              size_t json_len) {
  CalendarState* s = as_state(calendar);
  if (s == nullptr) return FS_ERR_INVALID_ARG;
  if (json == nullptr && json_len == 0u) {
    s->has_schedule = false;
    return FS_OK;
  }
  if (json == nullptr || json_len > kMaxScheduleBytes) return FS_ERR_INVALID_ARG;
  Schedule* parsed = new (std::nothrow) Schedule();
  if (parsed == nullptr) return FS_ERR_NO_MEMORY;
  const bool ok = parse_schedule(json, json_len, parsed);
  if (ok) {
    s->schedule     = *parsed;
    s->has_schedule = true;
  }
  delete parsed;
  return ok ? FS_OK : FS_ERR_INVALID_ARG;
}

fs_status_t fs_thermal_calendar_route(const fs_thermal_calendar_t* calendar, const fs_op_desc_t* op,
                                      fs_dispatch_hint_t* out_hint) {
  if (calendar == nullptr || op == nullptr || out_hint == nullptr) return FS_ERR_INVALID_ARG;
  std::memset(out_hint, 0, sizeof(*out_hint));
  const fs_phase_t phase = fs_calendar_phase_internal(op, FS_DEFAULT_PREFILL_M);
  if (phase == FS_PHASE_AUTO ||
      !fs_calendar_lookup_internal(calendar, op, phase, FS_CALENDAR_WHOLE, out_hint)) {
    return FS_ERR_NOT_FOUND;
  }
  return FS_OK;
}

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
