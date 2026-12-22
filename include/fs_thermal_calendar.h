/*
 * fs_thermal_calendar - Public Android Thermal Dispatch Calendar
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 header (zero external dependencies).
 * Implements freesilicon/freesched#22:
 *
 *   A passively cooled phone steps kernel frequencies down once it crosses a
 *   thermal trip. Deep uncommitted GPU / I/O queues cannot react inside that
 *   step, so in-flight work drains at the reduced frequency and p95
 *   inter-token latency spikes. This calendar bounds that exposure ahead of
 *   the trip using PUBLIC Android signals only:
 *
 *     - AThermal_getThermalHeadroom() / PowerManager.getThermalHeadroom()
 *       (1.0 means severe throttling is expected within the forecast
 *       horizon; NaN means the sample is unusable)
 *     - AThermal_getCurrentThermalStatus() / PowerManager.getThermalStatus()
 *       (NONE / LIGHT / MODERATE / SEVERE / CRITICAL / EMERGENCY / SHUTDOWN)
 *
 *   No other thermal source is consulted. The controller provides:
 *     1. A configurable submission queue-depth cap bounding uncommitted work.
 *     2. A hysteresis controller (distinct enter/exit thresholds, consecutive
 *        sample dwells, and a minimum state-dwell time) so one noisy sample
 *        cannot flap the dispatch policy.
 *     3. A rate-limited sampler: the headroom callback is never invoked more
 *        often than the configured minimum poll interval; polls inside the
 *        window return the cached decision.
 *     4. Phase-aware CPU thread budgets: PREFILL, DECODE_COMPUTE_BOUND, and
 *        DECODE_BANDWIDTH_BOUND carry distinct caps at every pressure level
 *        so bandwidth-bound decode never keeps the compute-bound thread
 *        count under rising thermal pressure.
 *     5. Public-signal fallback: a NaN / negative / non-finite headroom
 *        sample switches the decision source to the thermal-status signal;
 *        valid finite headroom samples restore headroom-driven mode, with
 *        pressure step-down still gated by the hysteresis dwell.
 *
 *   Sensor access is injectable. Host tests drive the calendar with
 *   synthetic callbacks; an Android app may either feed Java/Kotlin
 *   PowerManager readings through fs_thermal_calendar_observe() (e.g. over
 *   JNI) or use the optional NDK adapter (fs_thermal_calendar_android_*,
 *   implemented only under __ANDROID__ with <android/thermal.h>).
 */
#ifndef FS_THERMAL_CALENDAR_H_
#define FS_THERMAL_CALENDAR_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Public Android thermal signals
 * ========================================================================= */

/* Mirrors AThermalStatus / PowerManager thermal status (same ordinals). */
typedef enum fs_thermal_status {
  FS_THERMAL_STATUS_NONE      = 0,
  FS_THERMAL_STATUS_LIGHT     = 1,
  FS_THERMAL_STATUS_MODERATE  = 2,
  FS_THERMAL_STATUS_SEVERE    = 3,
  FS_THERMAL_STATUS_CRITICAL  = 4,
  FS_THERMAL_STATUS_EMERGENCY = 5,
  FS_THERMAL_STATUS_SHUTDOWN  = 6
} fs_thermal_status_t;

/* Which public signal produced the current decision. */
typedef enum fs_thermal_signal_source {
  FS_THERMAL_SOURCE_HEADROOM        = 0, /* getThermalHeadroom() sample */
  FS_THERMAL_SOURCE_STATUS_FALLBACK = 1  /* getThermalStatus() fallback */
} fs_thermal_signal_source_t;

/* Controller pressure levels (hysteresis state machine states). */
typedef enum fs_thermal_pressure {
  FS_PRESSURE_NORMAL    = 0,
  FS_PRESSURE_THROTTLED = 1,
  FS_PRESSURE_SEVERE    = 2
} fs_thermal_pressure_t;

/* Dispatch phases with distinct CPU thread budgets. */
typedef enum fs_dispatch_phase {
  FS_PHASE_TC_PREFILL               = 0,
  FS_PHASE_TC_DECODE_COMPUTE_BOUND  = 1,
  FS_PHASE_TC_DECODE_BANDWIDTH_BOUND = 2,
  FS_PHASE_TC_COUNT                 = 3
} fs_dispatch_phase_t;

/* =========================================================================
 * Configuration
 * ========================================================================= */

/* CPU thread caps per dispatch phase at one pressure level. */
typedef struct fs_phase_thread_budget {
  uint32_t prefill;
  uint32_t decode_compute_bound;
  uint32_t decode_bandwidth_bound;
} fs_phase_thread_budget_t;

typedef struct fs_thermal_calendar_config {
  uint32_t struct_size; /* Optional: sizeof(fs_thermal_calendar_config_t) or 0 */

  /* Submission queue-depth cap bounds (uncommitted GPU / I/O work).
   * The active cap equals queue_depth_max at NORMAL pressure, ramps down
   * across THROTTLED, and is clamped to queue_depth_min at SEVERE.
   * 0 selects the default (max 8, min 1). */
  uint32_t queue_depth_max;
  uint32_t queue_depth_min;

  /* Hysteresis thresholds on the headroom signal. Required ordering:
   *   0 <= exit_throttled < enter_throttled <= exit_severe < enter_severe
   * Any non-positive (or NaN) field selects its default:
   *   enter_throttled 0.70, exit_throttled 0.55,
   *   enter_severe    0.95, exit_severe    0.85.
   * A headroom sample >= 1.0 always enters SEVERE immediately. */
  float enter_throttled_headroom;
  float exit_throttled_headroom;
  float enter_severe_headroom;
  float exit_severe_headroom;

  /* Consecutive fresh samples required to raise / lower pressure.
   * 0 selects the default (enter 2, exit 3). */
  uint32_t enter_dwell_samples;
  uint32_t exit_dwell_samples;

  /* Minimum milliseconds spent in a raised pressure state before a
   * step-down is allowed (cooldown window). 0 disables the time gate
   * only when struct_size is set and this field is explicitly 0 via
   * fs_thermal_calendar_config_default() override; see create docs.
   * Default: 5000 ms. (A zeroed config struct gets the default.) */
  uint64_t min_state_dwell_ms;

  /* Minimum interval between two invocations of the headroom callback.
   * Android rate-limits getThermalHeadroom() internally and frequent
   * polling wastes power, so polls inside this window return the cached
   * decision without re-querying. Default: 1000 ms. (A zeroed config
   * struct gets the default; set explicitly after
   * fs_thermal_calendar_config_default() to use a smaller value.) */
  uint64_t min_poll_interval_ms;

  /* Forecast horizon (seconds) passed to getThermalHeadroom().
   * 0 selects the default (10 s). */
  int32_t forecast_seconds;

  /* Phase-aware CPU thread budgets per pressure level. Any zero field
   * selects its default:
   *   normal:    prefill 8, decode-cmp 6, decode-bw 3
   *   throttled: prefill 6, decode-cmp 4, decode-bw 2
   *   severe:    prefill 4, decode-cmp 2, decode-bw 1
   * Every non-zero budget is clamped to at most 1024 threads, so an
   * absurd value can never reach a dispatcher. */
  fs_phase_thread_budget_t threads_normal;
  fs_phase_thread_budget_t threads_throttled;
  fs_phase_thread_budget_t threads_severe;
} fs_thermal_calendar_config_t;

/* =========================================================================
 * Injectable public sensor callbacks
 * ========================================================================= */

/*
 * Returns a getThermalHeadroom()-style sample for the given forecast
 * horizon. Return NaN (or any negative / non-finite value) when the
 * reading is unusable; the calendar then falls back to the status signal.
 */
typedef float (*fs_thermal_headroom_fn)(int32_t forecast_seconds, void* user_data);

/* Returns a getThermalStatus()-style status. */
typedef fs_thermal_status_t (*fs_thermal_status_fn)(void* user_data);

/*
 * Monotonic millisecond clock. Optional: when NULL the implementation
 * uses a steady monotonic host clock. Host tests inject a fake clock to
 * make rate limiting and dwell windows deterministic.
 */
typedef uint64_t (*fs_thermal_now_ms_fn)(void* user_data);

typedef struct fs_thermal_sensors {
  fs_thermal_headroom_fn get_thermal_headroom; /* Required for poll() */
  fs_thermal_status_fn   get_thermal_status;   /* Required for poll() fallback; may be NULL if observe()-only */
  fs_thermal_now_ms_fn   now_ms;               /* Optional (NULL -> steady clock) */
  void*                  user_data;
} fs_thermal_sensors_t;

/* =========================================================================
 * Decision snapshot
 * ========================================================================= */

typedef struct fs_thermal_decision {
  fs_thermal_pressure_t      pressure;
  fs_thermal_signal_source_t source;        /* Signal behind this decision */
  float                      headroom;      /* Last headroom sample as reported (NaN if unusable/never sampled) */
  fs_thermal_status_t        status;        /* Last status sample */
  uint32_t                   queue_depth_cap;
  fs_phase_thread_budget_t   cpu_threads;   /* Active caps for the 3 phases */
  int                        in_fallback;   /* 1 while headroom is unusable */
  int                        sampled_fresh; /* 1 if this call queried a sensor */
  uint64_t                   sample_ms;     /* Monotonic time of last fresh sample */
  uint64_t                   fresh_samples; /* Total fresh samples taken */
  uint64_t                   state_changes; /* Total pressure transitions */
} fs_thermal_decision_t;

/* =========================================================================
 * Calendar API
 * ========================================================================= */

typedef struct fs_thermal_calendar fs_thermal_calendar_t;

fs_thermal_calendar_config_t fs_thermal_calendar_config_default(void);

/*
 * Creates a calendar. `cfg` may be NULL (all defaults). Zero-valued config
 * fields select the documented defaults; start from
 * fs_thermal_calendar_config_default() to override any field explicitly
 * (including setting min_state_dwell_ms / min_poll_interval_ms to 0).
 * `sensors` may be NULL only when the caller drives the calendar
 * exclusively through fs_thermal_calendar_observe().
 * Not thread-safe: the caller must serialize all calls on one calendar.
 */
fs_status_t fs_thermal_calendar_create(const fs_thermal_calendar_config_t* cfg,
                                       const fs_thermal_sensors_t*         sensors,
                                       fs_thermal_calendar_t**             out_calendar);
void        fs_thermal_calendar_destroy(fs_thermal_calendar_t* calendar);
void        fs_thermal_calendar_reset(fs_thermal_calendar_t* calendar);

/*
 * Rate-limited poll. Invokes the headroom callback at most once per
 * min_poll_interval_ms; a poll inside the window copies the cached
 * decision (sampled_fresh == 0) without touching any sensor callback.
 * `out_decision` may be NULL.
 */
fs_status_t fs_thermal_calendar_poll(fs_thermal_calendar_t* calendar,
                                     fs_thermal_decision_t* out_decision);

/*
 * Feeds one externally obtained public reading (e.g. from Java/Kotlin
 * PowerManager over JNI) at monotonic time `now_ms`. Shares the exact
 * hysteresis / fallback logic with poll(); the rate limit does not apply
 * because the caller already holds a fresh sample.
 */
fs_status_t fs_thermal_calendar_observe(fs_thermal_calendar_t* calendar,
                                        float                  headroom,
                                        fs_thermal_status_t    status,
                                        uint64_t               now_ms,
                                        fs_thermal_decision_t* out_decision);

/* Copies the last decision without sampling. Before any sample this is
 * the NORMAL-pressure default decision (headroom NaN, sampled_fresh 0). */
fs_status_t fs_thermal_calendar_decision(const fs_thermal_calendar_t* calendar,
                                         fs_thermal_decision_t*       out_decision);

/* Current caps. cpu_threads returns 0 for a NULL calendar / bad phase. */
uint32_t fs_thermal_calendar_queue_depth_cap(const fs_thermal_calendar_t* calendar);
uint32_t fs_thermal_calendar_cpu_threads(const fs_thermal_calendar_t* calendar,
                                         fs_dispatch_phase_t          phase);

/* =========================================================================
 * Calibrated schedule table (optional)
 *
 * A calendar may carry a JSON table that maps (thermal state, phase,
 * objective, workload size) to an engine route. Format and matching rules:
 * docs/THERMAL_DISPATCH_CALENDAR.md, schemas/fs_thermal_calendar.schema.json.
 * Without a table, or when no row matches, routing is unchanged.
 * ========================================================================= */

/* CPU core class, resolved from the kernel's per-CPU capacity at run time. */
typedef enum fs_core_tier {
  FS_CORE_TIER_ANY    = 0, /* Do not pin */
  FS_CORE_TIER_LITTLE = 1,
  FS_CORE_TIER_MID    = 2,
  FS_CORE_TIER_PRIME  = 3
} fs_core_tier_t;

typedef struct fs_dispatch_hint {
  fs_dev_t       ffn_dev;       /* Engine for the fused FFN (FS_OP_SWIGLU) */
  fs_dtype_t     ffn_dtype;     /* Precision the FFN was calibrated at */
  fs_dev_t       companion_dev; /* Engine for every other op in the phase */
  uint32_t       chunk_tokens;  /* > 0: split the prompt into chunks this long and overlap
                                 * the FFN of one chunk with companion ops of the next.
                                 * 0: single engine, no chunking. */
  uint32_t       cpu_threads;   /* Advisory; already capped by the active thread budget */
  fs_core_tier_t cpu_tier;      /* Core class for CPU ops */
} fs_dispatch_hint_t;

/*
 * Parses `json` (not NUL-terminated, `json_len` bytes) and replaces the
 * table. The parser is strict: unknown, missing or repeated keys, unknown
 * names, non-finite or out-of-range numbers and trailing bytes all return
 * FS_ERR_INVALID_ARG and leave the previous table in place. json == NULL
 * with json_len == 0 removes the table. The table survives
 * fs_thermal_calendar_reset().
 */
fs_status_t fs_thermal_calendar_load_schedule(fs_thermal_calendar_t* calendar,
                                              const char*            json,
                                              size_t                 json_len);

/*
 * Route for a whole, not yet chunked op at the current thermal state. Ask
 * with the fused FFN op: its GMAC selects the size bucket, and
 * FS_ROUTE_PREFER_LOW_POWER selects the low_power objective. Returns
 * FS_ERR_NOT_FOUND when there is no table or no matching row.
 */
fs_status_t fs_thermal_calendar_route(const fs_thermal_calendar_t* calendar,
                                      const fs_op_desc_t*          op,
                                      fs_dispatch_hint_t*          out_hint);

/*
 * Makes fs_plan_create() and fs_execute_plan() follow the calendar's table.
 * NULL detaches. The context borrows the calendar: keep it alive, and
 * serialize polling and loading with planning and execution on `ctx`.
 * Returns FS_ERR_UNSUPPORTED if the loaded table targets another SoC profile;
 * a mismatching table loaded later is ignored.
 *
 * An overlapped row is used only when the op list is chunked so that a fused
 * FFN is followed by an op that shares no buffer with it. Those two then run
 * concurrently. Otherwise the plan uses the matching single-engine row,
 * because the same split run back to back is slower than one engine.
 */
fs_status_t fs_context_set_thermal_calendar(fs_context_t*                ctx,
                                            const fs_thermal_calendar_t* calendar);

/* =========================================================================
 * Helpers
 * ========================================================================= */

/* 1 when a headroom sample is usable (finite and >= 0). */
int fs_thermal_headroom_valid(float headroom);

/* Maps a thermal status to its fallback pressure level:
 * NONE/LIGHT -> NORMAL, MODERATE -> THROTTLED, SEVERE+ -> SEVERE.
 * Unknown ordinals fail closed to SEVERE. */
fs_thermal_pressure_t fs_thermal_status_to_pressure(fs_thermal_status_t status);

const char* fs_thermal_status_name(fs_thermal_status_t status);
const char* fs_thermal_pressure_name(fs_thermal_pressure_t pressure);
const char* fs_thermal_signal_source_name(fs_thermal_signal_source_t source);
const char* fs_dispatch_phase_name(fs_dispatch_phase_t phase);

/* =========================================================================
 * Optional Android NDK adapter (<android/thermal.h>, __ANDROID__ only)
 * ========================================================================= */

/*
 * Fills `out_sensors` with callbacks backed by the public NDK thermal
 * manager (AThermal_getThermalHeadroom / AThermal_getCurrentThermalStatus,
 * API level 30+ headers). Returns FS_ERR_UNSUPPORTED on non-Android hosts.
 * Pair a successful call with fs_thermal_calendar_android_sensors_release()
 * once the calendar using the sensors has been destroyed.
 */
fs_status_t fs_thermal_calendar_android_sensors(fs_thermal_sensors_t* out_sensors);
void        fs_thermal_calendar_android_sensors_release(fs_thermal_sensors_t* sensors);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_THERMAL_CALENDAR_H_ */
