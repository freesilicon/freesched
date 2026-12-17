/*
 * Synthetic host tests for the Public Android Thermal Dispatch Calendar
 * (freesilicon/freesched#22). No device access: all thermal readings are
 * injected synthetic samples / callbacks.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_thermal_calendar.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

struct FakeSensor {
  float               headroom        = 0.30f;
  fs_thermal_status_t status          = FS_THERMAL_STATUS_NONE;
  uint64_t            now             = 0u;
  uint64_t            headroom_calls  = 0u;
  uint64_t            status_calls    = 0u;
  int32_t             last_forecast_s = -1;
};

float fake_headroom(int32_t forecast_seconds, void* user_data) {
  FakeSensor* f = static_cast<FakeSensor*>(user_data);
  f->headroom_calls += 1u;
  f->last_forecast_s = forecast_seconds;
  return f->headroom;
}

fs_thermal_status_t fake_status(void* user_data) {
  FakeSensor* f = static_cast<FakeSensor*>(user_data);
  f->status_calls += 1u;
  return f->status;
}

uint64_t fake_now(void* user_data) {
  return static_cast<FakeSensor*>(user_data)->now;
}

fs_thermal_sensors_t make_sensors(FakeSensor* f) {
  fs_thermal_sensors_t s;
  std::memset(&s, 0, sizeof(s));
  s.get_thermal_headroom = &fake_headroom;
  s.get_thermal_status   = &fake_status;
  s.now_ms               = &fake_now;
  s.user_data            = f;
  return s;
}

/* Default-derived config with the time-based dwell disabled so tests can
 * isolate sample-count hysteresis (time dwell has its own test). */
fs_thermal_calendar_config_t fast_config() {
  fs_thermal_calendar_config_t c = fs_thermal_calendar_config_default();
  c.min_state_dwell_ms           = 0u;
  return c;
}

bool observe_n(fs_thermal_calendar_t* cal, float headroom, fs_thermal_status_t status,
               uint64_t start_ms, uint64_t step_ms, int count, fs_thermal_decision_t* out) {
  fs_thermal_decision_t d;
  std::memset(&d, 0, sizeof(d));
  for (int i = 0; i < count; ++i) {
    if (fs_thermal_calendar_observe(cal, headroom, status,
                                    start_ms + static_cast<uint64_t>(i) * step_ms, &d) != FS_OK) {
      return false;
    }
  }
  if (out != nullptr) *out = d;
  return true;
}

/* 0. Defaults, helper mappings, validation, host Android-adapter stub. */
bool test_defaults_and_helpers() {
  fs_thermal_calendar_config_t def = fs_thermal_calendar_config_default();
  CHECK(def.queue_depth_max == 8u && def.queue_depth_min == 1u);
  CHECK(def.min_poll_interval_ms == 1000u && def.forecast_seconds == 10);
  CHECK(def.threads_normal.prefill > def.threads_normal.decode_compute_bound);
  CHECK(def.threads_normal.decode_compute_bound > def.threads_normal.decode_bandwidth_bound);

  CHECK(fs_thermal_headroom_valid(0.0f) == 1);
  CHECK(fs_thermal_headroom_valid(1.0f) == 1);
  CHECK(fs_thermal_headroom_valid(NAN) == 0);
  CHECK(fs_thermal_headroom_valid(-0.01f) == 0);
  CHECK(fs_thermal_headroom_valid(INFINITY) == 0);

  CHECK(fs_thermal_status_to_pressure(FS_THERMAL_STATUS_NONE) == FS_PRESSURE_NORMAL);
  CHECK(fs_thermal_status_to_pressure(FS_THERMAL_STATUS_LIGHT) == FS_PRESSURE_NORMAL);
  CHECK(fs_thermal_status_to_pressure(FS_THERMAL_STATUS_MODERATE) == FS_PRESSURE_THROTTLED);
  CHECK(fs_thermal_status_to_pressure(FS_THERMAL_STATUS_SEVERE) == FS_PRESSURE_SEVERE);
  CHECK(fs_thermal_status_to_pressure(FS_THERMAL_STATUS_CRITICAL) == FS_PRESSURE_SEVERE);
  CHECK(fs_thermal_status_to_pressure(FS_THERMAL_STATUS_EMERGENCY) == FS_PRESSURE_SEVERE);
  CHECK(fs_thermal_status_to_pressure(FS_THERMAL_STATUS_SHUTDOWN) == FS_PRESSURE_SEVERE);
  CHECK(std::strcmp(fs_thermal_status_name(FS_THERMAL_STATUS_MODERATE), "MODERATE") == 0);
  CHECK(std::strcmp(fs_thermal_pressure_name(FS_PRESSURE_SEVERE), "SEVERE") == 0);
  CHECK(std::strcmp(fs_dispatch_phase_name(FS_PHASE_TC_PREFILL), "PREFILL") == 0);
  CHECK(std::strcmp(fs_dispatch_phase_name(FS_PHASE_TC_DECODE_COMPUTE_BOUND),
                    "DECODE_COMPUTE_BOUND") == 0);
  CHECK(std::strcmp(fs_dispatch_phase_name(FS_PHASE_TC_DECODE_BANDWIDTH_BOUND),
                    "DECODE_BANDWIDTH_BOUND") == 0);

  /* Zeroed config selects defaults; bad thresholds are rejected. */
  fs_thermal_calendar_config_t zero;
  std::memset(&zero, 0, sizeof(zero));
  fs_thermal_calendar_t* cal = nullptr;
  CHECK(fs_thermal_calendar_create(&zero, nullptr, &cal) == FS_OK && cal != nullptr);
  fs_thermal_decision_t d;
  CHECK(fs_thermal_calendar_decision(cal, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_NORMAL && d.queue_depth_cap == 8u);
  CHECK(fs_thermal_calendar_poll(cal, &d) == FS_ERR_INVALID_ARG); /* observe-only */
  fs_thermal_calendar_destroy(cal);

  fs_thermal_calendar_config_t bad = fs_thermal_calendar_config_default();
  bad.exit_throttled_headroom      = bad.enter_throttled_headroom;
  cal                              = nullptr;
  CHECK(fs_thermal_calendar_create(&bad, nullptr, &cal) == FS_ERR_INVALID_ARG);
  CHECK(cal == nullptr);
  CHECK(fs_thermal_calendar_create(nullptr, nullptr, nullptr) == FS_ERR_INVALID_ARG);
  CHECK(fs_thermal_calendar_observe(nullptr, 0.3f, FS_THERMAL_STATUS_NONE, 0u, &d) ==
        FS_ERR_INVALID_ARG);

#ifndef __ANDROID__
  fs_thermal_sensors_t sensors;
  std::memset(&sensors, 0, sizeof(sensors));
  CHECK(fs_thermal_calendar_android_sensors(&sensors) == FS_ERR_UNSUPPORTED);
#endif
  return true;
}

/* 1. Safe backoff at headroom >= 1.0: minimum queue, severe thread caps. */
bool test_severe_backoff_at_headroom_one() {
  fs_thermal_calendar_config_t cfg = fast_config();
  fs_thermal_calendar_t*       cal = nullptr;
  CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);

  fs_thermal_decision_t d;
  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, 0u, 1000u, 1, &d));
  CHECK(d.pressure == FS_PRESSURE_NORMAL && d.queue_depth_cap == cfg.queue_depth_max);

  /* A single sample at exactly 1.0 must trip SEVERE immediately. */
  CHECK(fs_thermal_calendar_observe(cal, 1.0f, FS_THERMAL_STATUS_SEVERE, 1000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_SEVERE);
  CHECK(d.source == FS_THERMAL_SOURCE_HEADROOM && d.in_fallback == 0);
  CHECK(d.queue_depth_cap == cfg.queue_depth_min);
  CHECK(fs_thermal_calendar_queue_depth_cap(cal) == cfg.queue_depth_min);
  CHECK(d.cpu_threads.prefill == cfg.threads_severe.prefill);
  CHECK(d.cpu_threads.decode_compute_bound == cfg.threads_severe.decode_compute_bound);
  CHECK(d.cpu_threads.decode_bandwidth_bound == cfg.threads_severe.decode_bandwidth_bound);
  CHECK(d.cpu_threads.prefill < cfg.threads_normal.prefill);
  CHECK(d.cpu_threads.decode_compute_bound < cfg.threads_normal.decode_compute_bound);
  CHECK(d.cpu_threads.decode_bandwidth_bound < cfg.threads_normal.decode_bandwidth_bound);

  /* Above 1.0 stays clamped. */
  CHECK(fs_thermal_calendar_observe(cal, 1.20f, FS_THERMAL_STATUS_SEVERE, 2000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_SEVERE && d.queue_depth_cap == cfg.queue_depth_min);
  fs_thermal_calendar_destroy(cal);
  return true;
}

/* 2. Hysteresis: oscillating traces around the trip must not flap. */
bool test_hysteresis_anti_flapping() {
  fs_thermal_calendar_config_t cfg = fast_config();
  fs_thermal_calendar_t*       cal = nullptr;
  CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);
  fs_thermal_decision_t d;

  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, 0u, 1000u, 1, &d));
  /* One noisy spike above enter_throttled (dwell=2) must not raise pressure. */
  CHECK(fs_thermal_calendar_observe(cal, 0.80f, FS_THERMAL_STATUS_MODERATE, 1000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_NORMAL);
  CHECK(fs_thermal_calendar_observe(cal, 0.30f, FS_THERMAL_STATUS_NONE, 2000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_NORMAL && d.state_changes == 0u);

  /* Two consecutive samples above enter raise pressure once. */
  CHECK(observe_n(cal, 0.80f, FS_THERMAL_STATUS_MODERATE, 3000u, 1000u, 2, &d));
  CHECK(d.pressure == FS_PRESSURE_THROTTLED && d.state_changes == 1u);

  /* Oscillation across the enter threshold but inside the hysteresis
   * band (exit 0.55 < h < enter 0.70 landing zone) holds THROTTLED. */
  uint64_t t = 5000u;
  for (int i = 0; i < 20; ++i) {
    const float h = (i % 2 == 0) ? 0.60f : 0.80f;
    CHECK(fs_thermal_calendar_observe(cal, h, FS_THERMAL_STATUS_MODERATE, t, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_THROTTLED);
    t += 1000u;
  }
  CHECK(d.state_changes == 1u);

  /* One dip below exit (dwell=3) must not drop pressure... */
  CHECK(fs_thermal_calendar_observe(cal, 0.30f, FS_THERMAL_STATUS_NONE, t, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_THROTTLED);
  CHECK(fs_thermal_calendar_observe(cal, 0.80f, FS_THERMAL_STATUS_MODERATE, t + 1000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_THROTTLED && d.state_changes == 1u);

  /* ...but three consecutive samples below exit recover to NORMAL. */
  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, t + 2000u, 1000u, 3, &d));
  CHECK(d.pressure == FS_PRESSURE_NORMAL && d.state_changes == 2u);
  fs_thermal_calendar_destroy(cal);
  return true;
}

/* 2b. Minimum state-dwell (cooldown) time gates step-down. */
bool test_min_state_dwell_time() {
  fs_thermal_calendar_config_t cfg = fs_thermal_calendar_config_default(); /* dwell 5000 ms */
  fs_thermal_calendar_t*       cal = nullptr;
  CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);
  fs_thermal_decision_t d;
  CHECK(observe_n(cal, 0.80f, FS_THERMAL_STATUS_MODERATE, 1000u, 1000u, 2, &d));
  CHECK(d.pressure == FS_PRESSURE_THROTTLED); /* entered at t=2000 */

  /* Exit dwell count is met quickly, but the cooldown window is not. */
  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, 3000u, 1000u, 3, &d));
  CHECK(d.pressure == FS_PRESSURE_THROTTLED);
  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, 6000u, 1000u, 1, &d));
  CHECK(d.pressure == FS_PRESSURE_THROTTLED); /* 4 s elapsed < 5 s */
  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, 7000u, 1000u, 1, &d));
  CHECK(d.pressure == FS_PRESSURE_NORMAL); /* 5 s elapsed */
  fs_thermal_calendar_destroy(cal);
  return true;
}

/* 3. NaN / invalid headroom -> status fallback, then clean recovery. */
bool test_nan_fallback_and_recovery() {
  fs_thermal_calendar_config_t cfg = fast_config();
  fs_thermal_calendar_t*       cal = nullptr;
  CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);
  fs_thermal_decision_t d;

  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, 0u, 1000u, 1, &d));
  CHECK(d.source == FS_THERMAL_SOURCE_HEADROOM && d.in_fallback == 0);

  /* First NaN switches the signal source immediately. */
  CHECK(fs_thermal_calendar_observe(cal, NAN, FS_THERMAL_STATUS_MODERATE, 1000u, &d) == FS_OK);
  CHECK(d.source == FS_THERMAL_SOURCE_STATUS_FALLBACK && d.in_fallback == 1);
  CHECK(std::isnan(d.headroom));
  /* MODERATE maps to THROTTLED once the enter dwell is satisfied. */
  CHECK(fs_thermal_calendar_observe(cal, NAN, FS_THERMAL_STATUS_MODERATE, 2000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_THROTTLED);
  CHECK(d.queue_depth_cap < cfg.queue_depth_max && d.queue_depth_cap >= cfg.queue_depth_min);

  CHECK(observe_n(cal, NAN, FS_THERMAL_STATUS_SEVERE, 3000u, 1000u, 2, &d));
  CHECK(d.pressure == FS_PRESSURE_SEVERE && d.queue_depth_cap == cfg.queue_depth_min);

  /* Valid headroom resumes: source recovers at once, pressure steps
   * down only after the exit dwell (no SEVERE -> NORMAL jump). */
  CHECK(fs_thermal_calendar_observe(cal, 0.30f, FS_THERMAL_STATUS_NONE, 5000u, &d) == FS_OK);
  CHECK(d.source == FS_THERMAL_SOURCE_HEADROOM && d.in_fallback == 0);
  CHECK(d.pressure == FS_PRESSURE_SEVERE);
  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, 6000u, 1000u, 2, &d));
  CHECK(d.pressure == FS_PRESSURE_THROTTLED);
  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, 8000u, 1000u, 3, &d));
  CHECK(d.pressure == FS_PRESSURE_NORMAL && d.queue_depth_cap == cfg.queue_depth_max);
  fs_thermal_calendar_destroy(cal);

  /* Negative / infinite headroom is equally unusable; CRITICAL+ status
   * under fallback trips SEVERE without waiting for the dwell. */
  CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);
  CHECK(fs_thermal_calendar_observe(cal, -1.0f, FS_THERMAL_STATUS_LIGHT, 0u, &d) == FS_OK);
  CHECK(d.source == FS_THERMAL_SOURCE_STATUS_FALLBACK && d.pressure == FS_PRESSURE_NORMAL);
  CHECK(fs_thermal_calendar_observe(cal, INFINITY, FS_THERMAL_STATUS_EMERGENCY, 1000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_SEVERE && d.queue_depth_cap == cfg.queue_depth_min);
  fs_thermal_calendar_destroy(cal);
  return true;
}

/* 4. Rate limiting: cached decision inside the min-poll window. */
bool test_rate_limit_enforcement() {
  FakeSensor                   fake;
  fs_thermal_sensors_t         sensors = make_sensors(&fake);
  fs_thermal_calendar_config_t cfg     = fs_thermal_calendar_config_default();
  cfg.min_state_dwell_ms               = 0u;
  fs_thermal_calendar_t* cal           = nullptr;
  CHECK(fs_thermal_calendar_create(&cfg, &sensors, &cal) == FS_OK);
  fs_thermal_decision_t d;

  fake.now = 0u;
  CHECK(fs_thermal_calendar_poll(cal, &d) == FS_OK);
  CHECK(d.sampled_fresh == 1 && d.pressure == FS_PRESSURE_NORMAL);
  CHECK(fake.headroom_calls == 1u && fake.last_forecast_s == cfg.forecast_seconds);

  /* Sensor now reports severe, but polls inside 1000 ms must be cached. */
  fake.headroom = 1.0f;
  fake.status   = FS_THERMAL_STATUS_SEVERE;
  fake.now      = 100u;
  CHECK(fs_thermal_calendar_poll(cal, &d) == FS_OK);
  CHECK(d.sampled_fresh == 0 && d.pressure == FS_PRESSURE_NORMAL);
  CHECK(fake.headroom_calls == 1u);
  fake.now = 999u;
  CHECK(fs_thermal_calendar_poll(cal, &d) == FS_OK);
  CHECK(d.sampled_fresh == 0 && fake.headroom_calls == 1u);

  fake.now = 1000u;
  CHECK(fs_thermal_calendar_poll(cal, &d) == FS_OK);
  CHECK(d.sampled_fresh == 1 && d.pressure == FS_PRESSURE_SEVERE);
  CHECK(fake.headroom_calls == 2u);

  /* NaN through poll() consults the status callback for fallback. */
  fs_thermal_calendar_reset(cal);
  fake.headroom       = NAN;
  fake.status         = FS_THERMAL_STATUS_MODERATE;
  fake.now            = 5000u;
  const uint64_t before = fake.status_calls;
  CHECK(fs_thermal_calendar_poll(cal, &d) == FS_OK);
  CHECK(d.source == FS_THERMAL_SOURCE_STATUS_FALLBACK && fake.status_calls > before);
  fs_thermal_calendar_destroy(cal);
  return true;
}

/* 5. Distinct phase-aware thread caps at every pressure level. */
bool test_distinct_phase_thread_caps() {
  fs_thermal_calendar_config_t cfg = fast_config();
  /* Deliberately non-default budgets to prove configurability. */
  cfg.threads_normal    = {8u, 5u, 2u};
  cfg.threads_throttled = {6u, 3u, 2u};
  cfg.threads_severe    = {3u, 2u, 1u};
  fs_thermal_calendar_t* cal = nullptr;
  CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);
  fs_thermal_decision_t d;

  const fs_phase_thread_budget_t want[3] = {cfg.threads_normal, cfg.threads_throttled,
                                            cfg.threads_severe};
  /* NORMAL, then THROTTLED (2 samples at 0.8), then SEVERE (1.0). */
  CHECK(observe_n(cal, 0.30f, FS_THERMAL_STATUS_NONE, 0u, 1000u, 1, &d));
  for (int lvl = 0; lvl < 3; ++lvl) {
    if (lvl == 1) CHECK(observe_n(cal, 0.80f, FS_THERMAL_STATUS_MODERATE, 1000u, 1000u, 2, &d));
    if (lvl == 2) {
      CHECK(fs_thermal_calendar_observe(cal, 1.0f, FS_THERMAL_STATUS_SEVERE, 3000u, &d) == FS_OK);
    }
    CHECK(static_cast<int>(d.pressure) == lvl);
    CHECK(d.cpu_threads.prefill == want[lvl].prefill);
    CHECK(d.cpu_threads.decode_compute_bound == want[lvl].decode_compute_bound);
    CHECK(d.cpu_threads.decode_bandwidth_bound == want[lvl].decode_bandwidth_bound);
    CHECK(fs_thermal_calendar_cpu_threads(cal, FS_PHASE_TC_PREFILL) == want[lvl].prefill);
    CHECK(fs_thermal_calendar_cpu_threads(cal, FS_PHASE_TC_DECODE_COMPUTE_BOUND) ==
          want[lvl].decode_compute_bound);
    CHECK(fs_thermal_calendar_cpu_threads(cal, FS_PHASE_TC_DECODE_BANDWIDTH_BOUND) ==
          want[lvl].decode_bandwidth_bound);
    /* Bandwidth-bound decode never keeps the compute-bound budget. */
    CHECK(d.cpu_threads.decode_bandwidth_bound <= d.cpu_threads.decode_compute_bound);
    CHECK(d.cpu_threads.decode_compute_bound <= d.cpu_threads.prefill);
    if (lvl == 0) {
      CHECK(d.cpu_threads.decode_bandwidth_bound < d.cpu_threads.decode_compute_bound);
      CHECK(d.cpu_threads.decode_compute_bound < d.cpu_threads.prefill);
    }
  }
  /* Smooth backoff: budgets are monotonically non-increasing with pressure. */
  CHECK(want[2].prefill < want[1].prefill && want[1].prefill < want[0].prefill);
  CHECK(fs_thermal_calendar_cpu_threads(cal, FS_PHASE_TC_COUNT) == 0u);
  CHECK(fs_thermal_calendar_cpu_threads(nullptr, FS_PHASE_TC_PREFILL) == 0u);
  fs_thermal_calendar_destroy(cal);
  return true;
}

/* 6. Simulated 10-minute synthetic trace: calendar vs unbounded dispatch. */
struct TraceMetrics {
  double sustained_tok_s   = 0.0;
  double p95_latency_ms    = 0.0;
  double severe_seconds    = 0.0;
  double total_tokens      = 0.0;
};

fs_thermal_status_t status_from_headroom(double h) {
  if (h >= 1.0) return FS_THERMAL_STATUS_SEVERE;
  if (h >= 0.70) return FS_THERMAL_STATUS_MODERATE;
  if (h >= 0.40) return FS_THERMAL_STATUS_LIGHT;
  return FS_THERMAL_STATUS_NONE;
}

/*
 * Toy coupled model (1 s steps, 600 s): dispatch power heats the device,
 * headroom rises, the kernel steps frequency down at the trip, and any
 * deep uncommitted queue drains at that reduced frequency (latency
 * penalty proportional to queue depth). Unbounded keeps queue=16 and
 * 8 decode threads forever; the calendar obeys its live caps.
 */
bool simulate_trace(bool use_calendar, TraceMetrics* out) {
  fs_thermal_calendar_t* cal = nullptr;
  if (use_calendar) {
    fs_thermal_calendar_config_t cfg = fast_config();
    if (fs_thermal_calendar_create(&cfg, nullptr, &cal) != FS_OK) return false;
  }
  double              headroom = 0.25;
  std::vector<double> latencies;
  double              tokens        = 0.0;
  double              severe_seconds = 0.0;

  for (int sec = 0; sec < 600; ++sec) {
    uint32_t queue_depth   = 16u;
    uint32_t decode_threads = 8u;
    if (use_calendar) {
      fs_thermal_decision_t d;
      if (fs_thermal_calendar_observe(cal, static_cast<float>(headroom),
                                      status_from_headroom(headroom),
                                      static_cast<uint64_t>(sec) * 1000u, &d) != FS_OK) {
        fs_thermal_calendar_destroy(cal);
        return false;
      }
      queue_depth    = d.queue_depth_cap;
      decode_threads = d.cpu_threads.decode_bandwidth_bound;
    }
    if (headroom >= 1.0) severe_seconds += 1.0;

    const double freq = (headroom >= 1.0) ? 0.45 : (headroom >= 0.85) ? 0.65
                        : (headroom >= 0.70) ? 0.85 : 1.0;
    const double drain_ms = (headroom >= 0.70)
        ? static_cast<double>(queue_depth - 1u) * 4.0 / freq
        : static_cast<double>(queue_depth - 1u) * 0.5;
    const double latency_ms = 40.0 / freq + drain_ms;
    const double tok_this_sec = 1000.0 / latency_ms;
    tokens += tok_this_sec;
    const int samples = static_cast<int>(tok_this_sec);
    for (int i = 0; i < samples; ++i) latencies.push_back(latency_ms);

    const double ambient = 0.6 * (static_cast<double>(sec) / 600.0);
    const double power_w = 1.0 + 0.22 * static_cast<double>(decode_threads) +
                           0.18 * static_cast<double>(queue_depth) + ambient;
    headroom += 0.008 * (power_w - 2.5) - 0.002 * (headroom - 0.15);
    if (headroom < 0.0) headroom = 0.0;
    if (headroom > 1.25) headroom = 1.25;
  }
  fs_thermal_calendar_destroy(cal);

  if (latencies.empty()) return false;
  std::sort(latencies.begin(), latencies.end());
  const size_t p95_idx =
      static_cast<size_t>(std::ceil(0.95 * static_cast<double>(latencies.size()))) - 1u;
  out->sustained_tok_s = tokens / 600.0;
  out->p95_latency_ms  = latencies[p95_idx];
  out->severe_seconds  = severe_seconds;
  out->total_tokens    = tokens;
  return true;
}

bool test_ten_minute_synthetic_trace() {
  TraceMetrics unbounded, calendar;
  CHECK(simulate_trace(false, &unbounded));
  CHECK(simulate_trace(true, &calendar));
  std::fprintf(stdout,
               "[10min synthetic] unbounded: %.2f tok/s, p95 %.1f ms, severe %.0f s | "
               "calendar: %.2f tok/s, p95 %.1f ms, severe %.0f s\n",
               unbounded.sustained_tok_s, unbounded.p95_latency_ms, unbounded.severe_seconds,
               calendar.sustained_tok_s, calendar.p95_latency_ms, calendar.severe_seconds);
  CHECK(unbounded.severe_seconds > 60.0);              /* trace really trips */
  CHECK(calendar.severe_seconds < unbounded.severe_seconds);
  CHECK(calendar.p95_latency_ms < unbounded.p95_latency_ms);
  CHECK(calendar.sustained_tok_s > unbounded.sustained_tok_s);
  return true;
}

bool test_upgrade_hysteresis_mixed_and_oscillating() {
  fs_thermal_calendar_config_t cfg = fs_thermal_calendar_config_default();
  cfg.enter_dwell_samples          = 2u;
  cfg.exit_dwell_samples           = 2u;
  cfg.min_state_dwell_ms           = 0u;

  fs_thermal_calendar_t* cal = nullptr;
  CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);
  fs_thermal_decision_t d;

  /* Rising (THROTTLED -> SEVERE) and falling (SEVERE -> THROTTLED) keep dwell count. */
  CHECK(fs_thermal_calendar_observe(cal, 0.80f, FS_THERMAL_STATUS_MODERATE, 1000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_NORMAL);
  CHECK(fs_thermal_calendar_observe(cal, 0.97f, FS_THERMAL_STATUS_SEVERE, 2000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_THROTTLED);

  fs_thermal_calendar_reset(cal);
  CHECK(fs_thermal_calendar_observe(cal, 0.97f, FS_THERMAL_STATUS_SEVERE, 1000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_NORMAL);
  CHECK(fs_thermal_calendar_observe(cal, 0.80f, FS_THERMAL_STATUS_MODERATE, 2000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_THROTTLED);

  /* Two consecutive SEVERE samples still step directly to SEVERE. */
  fs_thermal_calendar_reset(cal);
  CHECK(fs_thermal_calendar_observe(cal, 0.97f, FS_THERMAL_STATUS_SEVERE, 1000u, &d) == FS_OK);
  CHECK(fs_thermal_calendar_observe(cal, 0.97f, FS_THERMAL_STATUS_SEVERE, 2000u, &d) == FS_OK);
  CHECK(d.pressure == FS_PRESSURE_SEVERE);

  /* Oscillating THROTTLED/SEVERE trace must step out of NORMAL instead of resetting pending_count. */
  fs_thermal_calendar_reset(cal);
  for (uint32_t i = 0; i < 6u; ++i) {
    const float h = (i % 2u == 0u) ? 0.80f : 0.97f;
    CHECK(fs_thermal_calendar_observe(cal, h, FS_THERMAL_STATUS_MODERATE, (i + 1u) * 1000ULL, &d) ==
          FS_OK);
    if (i >= 1u) {
      CHECK(d.pressure >= FS_PRESSURE_THROTTLED);
    }
  }

  fs_thermal_calendar_destroy(cal);
  return true;
}

} /* namespace */

int main() {
  struct {
    const char* name;
    bool (*fn)();
  } tests[] = {
      {"defaults_and_helpers", &test_defaults_and_helpers},
      {"severe_backoff_at_headroom_one", &test_severe_backoff_at_headroom_one},
      {"hysteresis_anti_flapping", &test_hysteresis_anti_flapping},
      {"min_state_dwell_time", &test_min_state_dwell_time},
      {"nan_fallback_and_recovery", &test_nan_fallback_and_recovery},
      {"rate_limit_enforcement", &test_rate_limit_enforcement},
      {"distinct_phase_thread_caps", &test_distinct_phase_thread_caps},
      {"ten_minute_synthetic_trace", &test_ten_minute_synthetic_trace},
      {"upgrade_hysteresis_mixed_and_oscillating", &test_upgrade_hysteresis_mixed_and_oscillating},
  };
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
    if (!tests[i].fn()) {
      std::fprintf(stderr, "test_thermal_calendar: FAILED: %s\n", tests[i].name);
      return 1;
    }
    std::fprintf(stdout, "[ok] %s\n", tests[i].name);
  }
  std::fprintf(stdout, "test_thermal_calendar: all tests passed\n");
  return 0;
}
