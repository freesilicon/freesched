/*
 * Deterministic adversarial fuzz harness for the Public Android Thermal
 * Dispatch Calendar (freesilicon/freesched#22). No device access.
 *
 * Drives random configs and chaotic sample streams (NaN/Inf/negative/
 * huge/subnormal headroom, non-monotonic and wraparound timestamps,
 * extreme thread caps and queue depths, rapid phase flips) through both
 * observe() and poll(), asserting decision invariants after every call.
 * The seeded PRNG makes every failure reproducible: pass the printed
 * seed back in to re-run. Built to run under ASan+UBSan (and TSan):
 * any sanitizer report is a failure of this test.
 *
 * Note: statuses are always valid ordinals here because constructing
 * an out-of-range C++ enum value is itself UB at the call site (strict
 * UBSan flags the load before library code runs); the library still
 * normalizes such values to SHUTDOWN for C callers.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_thermal_calendar.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FUZZ FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

uint64_t g_rng_state = 0xF22u;

uint64_t rng_next() {
  /* splitmix64 */
  uint64_t z = (g_rng_state += 0x9E3779B97F4A7C15u);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
  return z ^ (z >> 31);
}

uint32_t rng_u32() { return static_cast<uint32_t>(rng_next() >> 32); }

template <typename T>
T rng_pick(const T* pool, size_t n) {
  return pool[rng_u32() % n];
}

float float_from_bits(uint32_t b) {
  float f;
  std::memcpy(&f, &b, sizeof(f));
  return f;
}

float fuzz_headroom() {
  static const float pool[] = {
      NAN, INFINITY, -INFINITY, -3.0e38f, -1.0f, -0.0f, 0.0f, 1e-45f, 0.30f, 0.54f, 0.55f,
      0.56f, 0.69f, 0.70f, 0.71f, 0.80f, 0.84f, 0.85f, 0.86f, 0.94f, 0.95f, 0.96f,
      0.999f, 1.0f, 1.5f, 1e30f, 3.0e38f, FLT_MAX,
  };
  if ((rng_u32() & 3u) == 0u) return float_from_bits(rng_u32()); /* arbitrary bits */
  return pool[rng_u32() % (sizeof(pool) / sizeof(pool[0]))];
}

fs_thermal_status_t fuzz_status() {
  static const fs_thermal_status_t pool[] = {
      FS_THERMAL_STATUS_NONE, FS_THERMAL_STATUS_LIGHT, FS_THERMAL_STATUS_MODERATE,
      FS_THERMAL_STATUS_SEVERE, FS_THERMAL_STATUS_CRITICAL, FS_THERMAL_STATUS_EMERGENCY,
      FS_THERMAL_STATUS_SHUTDOWN,
  };
  return pool[rng_u32() % (sizeof(pool) / sizeof(pool[0]))];
}

uint64_t fuzz_timestamp(uint64_t base, uint64_t& next) {
  const uint32_t mode = rng_u32() % 10u;
  if (mode < 7u) {
    next = base + (rng_u32() % 2000u); /* normal forward */
  } else if (mode == 7u) {
    next = (base > 5000u) ? base - (rng_u32() % 5000u) : base; /* backwards jump */
  } else if (mode == 8u) {
    next = base + (rng_u32() % 100000000u); /* forward leap */
  } else {
    next = base; /* same tick: zero delta */
  }
  return next;
}

struct ResolvedBounds {
  uint32_t qmin;
  uint32_t qmax;
};

fs_thermal_calendar_config_t fuzz_config(ResolvedBounds* bounds, bool* valid_bounds) {
  fs_thermal_calendar_config_t cfg = fs_thermal_calendar_config_default();
  static const uint32_t queue_pool[] = {0u, 1u, 2u, 8u, 64u, 1024u, 0x7FFFFFFFu, 0xFFFFFFFFu};
  static const uint32_t dwell_pool[] = {0u, 1u, 2u, 3u, 100u, 0xFFFFFFFFu};
  static const uint32_t thread_pool[] = {0u, 1u, 2u, 8u, 64u, 1023u, 1024u, 1025u, 0xFFFFFFFFu};
  static const int32_t forecast_pool[] = {-100, -1, 0, 1, 10, INT32_MAX};

  cfg.queue_depth_max = rng_pick(queue_pool, sizeof(queue_pool) / sizeof(queue_pool[0]));
  cfg.queue_depth_min = rng_pick(queue_pool, sizeof(queue_pool) / sizeof(queue_pool[0]));
  /* Thresholds: usually a valid ordered set (to exercise the state
   * machine deeply), occasionally garbage that must resolve to
   * defaults (non-positive / non-finite fields) or be rejected. */
  const uint32_t thr_mode = rng_u32() % 4u;
  if (thr_mode < 2u) {
    static const float ordered[] = {0.10f, 0.30f, 0.45f, 0.55f, 0.60f, 0.70f, 0.75f, 0.85f, 0.90f, 0.95f};
    size_t a = rng_u32() % 4u;                                     /* exit_t    */
    size_t b = a + 1u + (rng_u32() % 2u);                          /* enter_t   */
    size_t c = b + (rng_u32() % 2u);                               /* exit_s    */
    size_t d = c + 1u + (rng_u32() % 2u);                          /* enter_s   */
    cfg.exit_throttled_headroom = ordered[a];
    cfg.enter_throttled_headroom = ordered[b];
    if (c != d) cfg.exit_severe_headroom = ordered[c];
    cfg.enter_severe_headroom = ordered[d];
  } else {
    static const float thr_pool[] = {0.0f, 0.10f, 0.55f, 0.60f, 0.70f, 0.80f, 0.85f,
                                     0.90f, 0.95f, 1.50f, NAN, INFINITY, -1.0f};
    cfg.exit_throttled_headroom = rng_pick(thr_pool, sizeof(thr_pool) / sizeof(thr_pool[0]));
    cfg.enter_throttled_headroom = rng_pick(thr_pool, sizeof(thr_pool) / sizeof(thr_pool[0]));
    cfg.exit_severe_headroom = rng_pick(thr_pool, sizeof(thr_pool) / sizeof(thr_pool[0]));
    cfg.enter_severe_headroom = rng_pick(thr_pool, sizeof(thr_pool) / sizeof(thr_pool[0]));
  }
  cfg.enter_dwell_samples = rng_pick(dwell_pool, sizeof(dwell_pool) / sizeof(dwell_pool[0]));
  cfg.exit_dwell_samples = rng_pick(dwell_pool, sizeof(dwell_pool) / sizeof(dwell_pool[0]));
  cfg.min_state_dwell_ms = rng_pick(dwell_pool, sizeof(dwell_pool) / sizeof(dwell_pool[0])) == 0u
                               ? 0u
                               : (rng_u32() % 3u == 0u ? 0xFFFFFFFFFFFFFFFFu : 5000u);
  cfg.min_poll_interval_ms = (rng_u32() % 2u == 0u) ? 0u : 1000u;
  cfg.forecast_seconds = rng_pick(forecast_pool, sizeof(forecast_pool) / sizeof(forecast_pool[0]));
  cfg.threads_normal.prefill = rng_pick(thread_pool, sizeof(thread_pool) / sizeof(thread_pool[0]));
  cfg.threads_normal.decode_compute_bound =
      rng_pick(thread_pool, sizeof(thread_pool) / sizeof(thread_pool[0]));
  cfg.threads_normal.decode_bandwidth_bound =
      rng_pick(thread_pool, sizeof(thread_pool) / sizeof(thread_pool[0]));
  cfg.threads_throttled.prefill = rng_pick(thread_pool, sizeof(thread_pool) / sizeof(thread_pool[0]));
  cfg.threads_throttled.decode_compute_bound =
      rng_pick(thread_pool, sizeof(thread_pool) / sizeof(thread_pool[0]));
  cfg.threads_throttled.decode_bandwidth_bound =
      rng_pick(thread_pool, sizeof(thread_pool) / sizeof(thread_pool[0]));
  cfg.threads_severe.prefill = rng_pick(thread_pool, sizeof(thread_pool) / sizeof(thread_pool[0]));
  cfg.threads_severe.decode_compute_bound =
      rng_pick(thread_pool, sizeof(thread_pool) / sizeof(thread_pool[0]));
  cfg.threads_severe.decode_bandwidth_bound =
      rng_pick(thread_pool, sizeof(thread_pool) / sizeof(thread_pool[0]));

  /* Documented resolution for queue bounds (0 selects the default). */
  bounds->qmin = (cfg.queue_depth_min == 0u) ? 1u : cfg.queue_depth_min;
  bounds->qmax = (cfg.queue_depth_max == 0u) ? 8u : cfg.queue_depth_max;
  *valid_bounds = (bounds->qmin <= bounds->qmax);
  return cfg;
}

bool check_decision(const fs_thermal_calendar_t* cal, const fs_thermal_decision_t& d,
                    const ResolvedBounds& b, bool have_sample, uint64_t prev_fresh,
                    uint64_t prev_changes) {
  CHECK(d.pressure == FS_PRESSURE_NORMAL || d.pressure == FS_PRESSURE_THROTTLED ||
        d.pressure == FS_PRESSURE_SEVERE);
  CHECK(d.source == FS_THERMAL_SOURCE_HEADROOM || d.source == FS_THERMAL_SOURCE_STATUS_FALLBACK);
  CHECK(d.in_fallback == 0 || d.in_fallback == 1);
  CHECK(d.sampled_fresh == 0 || d.sampled_fresh == 1);
  CHECK(d.queue_depth_cap >= b.qmin && d.queue_depth_cap <= b.qmax);
  CHECK(d.cpu_threads.prefill >= 1u && d.cpu_threads.prefill <= 1024u);
  CHECK(d.cpu_threads.decode_compute_bound >= 1u && d.cpu_threads.decode_compute_bound <= 1024u);
  CHECK(d.cpu_threads.decode_bandwidth_bound >= 1u &&
        d.cpu_threads.decode_bandwidth_bound <= 1024u);
  if (d.pressure == FS_PRESSURE_NORMAL) CHECK(d.queue_depth_cap == b.qmax);
  if (d.pressure == FS_PRESSURE_SEVERE) CHECK(d.queue_depth_cap == b.qmin);
  if (have_sample) {
    if (fs_thermal_headroom_valid(d.headroom)) {
      CHECK(d.source == FS_THERMAL_SOURCE_HEADROOM && d.in_fallback == 0);
    } else {
      CHECK(d.source == FS_THERMAL_SOURCE_STATUS_FALLBACK && d.in_fallback == 1);
    }
    CHECK(d.fresh_samples >= prev_fresh && d.state_changes >= prev_changes);
    CHECK(fs_thermal_calendar_queue_depth_cap(cal) == d.queue_depth_cap);
    CHECK(fs_thermal_calendar_cpu_threads(cal, FS_PHASE_TC_PREFILL) == d.cpu_threads.prefill);
    CHECK(fs_thermal_calendar_cpu_threads(cal, FS_PHASE_TC_DECODE_COMPUTE_BOUND) ==
          d.cpu_threads.decode_compute_bound);
    CHECK(fs_thermal_calendar_cpu_threads(cal, FS_PHASE_TC_DECODE_BANDWIDTH_BOUND) ==
          d.cpu_threads.decode_bandwidth_bound);
    CHECK(fs_thermal_calendar_cpu_threads(cal, FS_PHASE_TC_COUNT) == 0u);
  }
  return true;
}

struct SensorBox {
  float headroom = 0.30f;
  fs_thermal_status_t status = FS_THERMAL_STATUS_NONE;
  uint64_t now = 0u;
};

float sensor_headroom(int32_t /*forecast_seconds*/, void* user_data) {
  return static_cast<SensorBox*>(user_data)->headroom;
}

fs_thermal_status_t sensor_status(void* user_data) {
  return static_cast<SensorBox*>(user_data)->status;
}

uint64_t sensor_now(void* user_data) { return static_cast<SensorBox*>(user_data)->now; }

bool run_fuzz(uint64_t seed, unsigned iterations) {
  g_rng_state = seed;
  uint64_t total_samples = 0u;
  for (unsigned iter = 0u; iter < iterations; ++iter) {
    ResolvedBounds bounds;
    bool valid_bounds = false;
    const fs_thermal_calendar_config_t cfg = fuzz_config(&bounds, &valid_bounds);
    fs_thermal_calendar_t* cal = nullptr;
    const fs_status_t rc = fs_thermal_calendar_create(&cfg, nullptr, &cal);
    if (rc != FS_OK) {
      /* Invalid configs must be rejected cleanly with no calendar. */
      CHECK(rc == FS_ERR_INVALID_ARG || rc == FS_ERR_NO_MEMORY);
      CHECK(cal == nullptr);
      continue;
    }
    CHECK(valid_bounds); /* resolved queue bounds must be ordered */

    uint64_t now = (iter % 17u == 0u) ? 0xFFFFFFFFFFFF0000u : (rng_u32() % 100000u);
    uint64_t prev_fresh = 0u, prev_changes = 0u;
    bool have_sample = false;
    const unsigned steps = 24u + (rng_u32() % 40u);
    for (unsigned i = 0u; i < steps; ++i) {
      /* Rapid phase flips: alternate cool/hot every sample on some runs. */
      const float h = ((iter % 5u == 0u) && (i % 2u == 0u)) ? 0.0f : fuzz_headroom();
      const fs_thermal_status_t st = fuzz_status();
      now = fuzz_timestamp(now, now);
      fs_thermal_decision_t d;
      std::memset(&d, 0, sizeof(d));
      CHECK(fs_thermal_calendar_observe(cal, h, st, now, &d) == FS_OK);
      have_sample = true;
      total_samples += 1u;
      CHECK(check_decision(cal, d, bounds, have_sample, prev_fresh, prev_changes));
      prev_fresh = d.fresh_samples;
      prev_changes = d.state_changes;
      /* Periodic reset exercises the reset path mid-stream. */
      if (i % 31u == 30u) {
        fs_thermal_calendar_reset(cal);
        have_sample = false;
        prev_fresh = 0u;
        prev_changes = 0u;
      }
    }
    CHECK(fs_thermal_calendar_decision(cal, nullptr) == FS_ERR_INVALID_ARG);
    CHECK(fs_thermal_calendar_queue_depth_cap(nullptr) == 0u);
    fs_thermal_calendar_destroy(cal);
  }

  /* poll() path with fake sensors, including missing status callback. */
  for (unsigned iter = 0u; iter < iterations / 4u + 1u; ++iter) {
    SensorBox box;
    fs_thermal_sensors_t sensors;
    std::memset(&sensors, 0, sizeof(sensors));
    sensors.get_thermal_headroom = &sensor_headroom;
    sensors.get_thermal_status = (iter % 3u == 0u) ? nullptr : &sensor_status;
    sensors.now_ms = &sensor_now;
    sensors.user_data = &box;

    ResolvedBounds bounds{1u, 8u};
    bool valid_bounds = false;
    const fs_thermal_calendar_config_t cfg = fuzz_config(&bounds, &valid_bounds);
    fs_thermal_calendar_t* cal = nullptr;
    if (fs_thermal_calendar_create(&cfg, &sensors, &cal) != FS_OK) {
      CHECK(cal == nullptr);
      continue;
    }
    CHECK(valid_bounds);
    uint64_t prev_fresh = 0u, prev_changes = 0u;
    bool have_sample = false;
    const unsigned steps = 8u + (rng_u32() % 16u);
    for (unsigned i = 0u; i < steps; ++i) {
      box.headroom = fuzz_headroom();
      box.status = fuzz_status();
      box.now = fuzz_timestamp(box.now, box.now);
      fs_thermal_decision_t d;
      std::memset(&d, 0, sizeof(d));
      const fs_status_t prc = fs_thermal_calendar_poll(cal, &d);
      if (prc == FS_ERR_UNSUPPORTED) {
        /* No status callback and unusable headroom: clean failure. */
        CHECK(sensors.get_thermal_status == nullptr);
        CHECK(fs_thermal_headroom_valid(box.headroom) == 0);
        continue;
      }
      CHECK(prc == FS_OK);
      if (d.sampled_fresh == 1) have_sample = true;
      total_samples += 1u;
      CHECK(check_decision(cal, d, bounds, have_sample, prev_fresh, prev_changes));
      prev_fresh = d.fresh_samples;
      prev_changes = d.state_changes;
    }
    fs_thermal_calendar_destroy(cal);
  }

  std::printf("fuzz_thermal_calendar: PASS seed=%llu iters=%u samples=%llu\n",
              static_cast<unsigned long long>(seed), iterations,
              static_cast<unsigned long long>(total_samples));
  return true;
}

} /* namespace */

int main(int argc, char** argv) {
  const uint64_t seed = (argc > 1) ? std::strtoull(argv[1], nullptr, 10) : 0xF22u;
  const unsigned iterations =
      (argc > 2) ? static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10)) : 2000u;
  if (!run_fuzz(seed, iterations)) {
    std::fprintf(stderr, "fuzz_thermal_calendar: FAILED (re-run with seed %llu)\n",
                 static_cast<unsigned long long>(seed));
    return 1;
  }
  return 0;
}
