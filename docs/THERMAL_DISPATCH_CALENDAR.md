# Public Android Thermal Dispatch Calendar

Implements freesilicon/freesched issue 22. Header:
`include/fs_thermal_calendar.h`, implementation:
`src/fs_thermal_calendar.cpp`, host tests:
`tests/test_thermal_calendar.cpp`, `tests/test_calendar_schedule.cpp`.

## Problem

A passively cooled phone steps kernel frequencies down once it crosses a
thermal trip. Work that is already committed to deep GPU and I/O queues
cannot react inside that step: it drains at the reduced frequency, and
p95 inter-token latency spikes even though average throughput looks fine.
The fix is to bound what is *uncommitted* ahead of the trip, using only
the signals a stock Android device exposes to any app.

## Public signals only

The calendar consumes exactly two public Android signals:

| Signal | NDK | Java/Kotlin | Meaning used here |
| --- | --- | --- | --- |
| Thermal headroom | `AThermal_getThermalHeadroom(manager, forecastSeconds)` | `PowerManager.getThermalHeadroom(forecastSeconds)` | `1.0` means severe throttling is expected within the forecast horizon; `NaN` (or any negative / non-finite value) means the sample is unusable |
| Thermal status | `AThermal_getCurrentThermalStatus(manager)` | `PowerManager.getThermalStatus()` | `NONE`, `LIGHT`, `MODERATE`, `SEVERE`, `CRITICAL`, `EMERGENCY`, `SHUTDOWN` |

Nothing else is consulted: no kernel thermal files, no CPU/GPU clock
reads or writes, no device-specific libraries. Sensor access is injected
through `fs_thermal_sensors_t` callbacks, so the same controller runs
against NDK readings, JNI-bridged `PowerManager` readings, or synthetic
host traces.

## What the controller decides

Each poll produces one `fs_thermal_decision_t`:

- **Submission queue-depth cap** — the maximum number of uncommitted
  GPU/I/O submissions a dispatcher may keep in flight. It equals
  `queue_depth_max` (default 8) at NORMAL pressure, ramps down linearly
  with headroom across THROTTLED, and is clamped to `queue_depth_min`
  (default 1) at SEVERE.
- **Phase-aware CPU thread caps** — distinct budgets for `PREFILL`,
  `DECODE_COMPUTE_BOUND`, and `DECODE_BANDWIDTH_BOUND` at each pressure
  level. Defaults (NORMAL / THROTTLED / SEVERE): prefill 8/6/4,
  compute-bound decode 6/4/2, bandwidth-bound decode 3/2/1.
  Bandwidth-bound decode is mostly memory-system bound, so extra threads
  add heat without tokens; it backs off first and hardest.
- **Pressure, source, and freshness** — the hysteresis state, whether the
  decision came from headroom or the status fallback, and whether this
  call actually sampled a sensor.

## Hysteresis

Headroom is noisy and forecast-based, so a single sample must not flap
the dispatch policy. Pressure is a three-state machine
(NORMAL, THROTTLED, SEVERE) guarded by three independent mechanisms:

1. **Distinct enter/exit thresholds** (defaults: enter throttled 0.70,
   exit throttled 0.55, enter severe 0.95, exit severe 0.85). Between an
   enter and its exit threshold the current state simply holds.
2. **Consecutive-sample dwells** (defaults: 2 samples to raise pressure,
   3 to lower it). Step-downs move one level at a time.
3. **Minimum state-dwell time** (default 5000 ms): after pressure rises,
   it cannot fall again until this cooldown window elapses.

Two safety shortcuts bypass the dwell because waiting would be the wrong
trade: a headroom sample `>= 1.0` enters SEVERE immediately, and a
fallback status of `CRITICAL` or worse does the same.

## Rate-limited sampling

Android rate-limits headroom queries internally and polling burns power,
so `fs_thermal_calendar_poll()` never invokes the headroom callback more
than once per `min_poll_interval_ms` (default 1000 ms). Polls inside the
window return the cached decision with `sampled_fresh == 0` and touch no
sensor. The forecast horizon (`forecast_seconds`, default 10) is passed
through to the callback so an NDK adapter can forward it verbatim.

Callers that already hold a fresh reading (for example a JNI bridge fed
by `PowerManager`) use `fs_thermal_calendar_observe()`, which shares the
hysteresis and fallback logic without the poll gate.

## NaN fallback and recovery

When headroom is unusable (`NaN`, negative, or non-finite — which on
stock Android also happens when the platform withholds a fresh forecast),
the source switches to the thermal-status signal on that same sample:

| Status | Fallback pressure |
| --- | --- |
| `NONE`, `LIGHT` | NORMAL |
| `MODERATE` | THROTTLED |
| `SEVERE`, `CRITICAL`, `EMERGENCY`, `SHUTDOWN` | SEVERE |

The decision reports `source == FS_THERMAL_SOURCE_STATUS_FALLBACK` and
`in_fallback == 1` for the whole episode. When valid finite headroom
samples resume, the source returns to headroom immediately, but pressure
only steps down after the normal exit dwell — recovery is deliberately
asymmetric so one cool-looking sample cannot reopen the queues right
before a trip.

## Calibrated schedule tables

The calendar decides *how hot* the device is. A schedule table adds *where
the work should run* at that heat. It is a JSON file produced by an external
calibration tool and loaded at run time, so routing policy can change without
rebuilding. Without a table, freesched routes exactly as before.

```c
fs_thermal_calendar_load_schedule(cal, json, json_len);
fs_context_set_thermal_calendar(ctx, cal);   /* plans and execution now follow it */

fs_dispatch_hint_t hint;                     /* or ask directly, before chunking a prompt */
if (fs_thermal_calendar_route(cal, &swiglu_op, &hint) == FS_OK && hint.chunk_tokens > 0) {
  /* split the prompt into hint.chunk_tokens rows per op */
}
```

Format: [schemas/fs_thermal_calendar.schema.json](../schemas/fs_thermal_calendar.schema.json).
Example: [tests/fixtures/malibu_thermal_calendar.json](../tests/fixtures/malibu_thermal_calendar.json).
In the example, the `nominal` and `light` rows are backed by on-device runs. The
`moderate` and `severe` rows are conservative extrapolations. The three-thread
`nominal` rows (prompts of 256 tokens or more) rest on one on-device comparison
at 512 tokens, where a third mid core used less energy at about the same p95 latency.

**Matching.** Rows are tried in order and the first match wins. A row matches
on thermal state, phase, objective (`low_power` when the op sets
`FS_ROUTE_PREFER_LOW_POWER`, otherwise `speed`), prompt length, and fused-FFN
GMAC per chunk. If no row matches, the built-in cost model decides.

| State | Applies when (the hottest match wins) |
| --- | --- |
| `nominal` | status `NONE` and pressure NORMAL |
| `light` | status `LIGHT`, or pressure THROTTLED |
| `moderate` | status `MODERATE` |
| `severe` | status `SEVERE` or above, or pressure SEVERE |

**Overlapped rows.** A row with two different engines runs the FFN of one
chunk on the accelerator while the CPU works on the next chunk. Run back to
back, the same split can be slower than one engine, so freesched uses such a
row only when the ops really can overlap: a fused FFN must be followed by an
op that shares no buffer with it. Order the ops
`attention(c0) ffn(c0) attention(c1) ffn(c1) ...` with one state buffer per
chunk. `fs_execute_plan()` then runs the FFN on a helper thread and joins it
before any dependent op. An unchunked op list falls through to the
single-engine row. State that freesched cannot see, such as a KV cache outside
the op buffers, must also be safe to use from the two ops at once.

**Core tiers.** `little`, `mid` and `prime` are resolved from the kernel's
per-CPU capacity. The calling thread is pinned for each CPU op and restored
afterwards. A tier is a hint: it never leaves the process cpuset, and it does
nothing on uniform cores or outside Linux and Android. `cpu_threads` is
advisory, because the built-in CPU backends use one thread. It is capped by the
thread budget above.

**Excluded engines** are skipped for prefill and decode ops unless nothing else
can run them. Vision ops and `FS_ROUTE_FORCE_DEVICE` are unaffected.

**Bad tables fail closed.** Unknown, missing or repeated keys, unknown names,
NaN, infinities, out-of-range numbers, more than 64 rows or 64 KiB, and
trailing bytes all return `FS_ERR_INVALID_ARG`. The previous table stays
active. A table for another SoC profile is never applied.

## Android integration

Two supported shapes, both public-API only:

1. **NDK (native apps, API level 30+ headers):**
   `fs_thermal_calendar_android_sensors()` fills an
   `fs_thermal_sensors_t` backed by `<android/thermal.h>`
   (`AThermal_acquireManager`, `AThermal_getThermalHeadroom`,
   `AThermal_getCurrentThermalStatus`). It is implemented only under
   `#ifdef __ANDROID__` and returns `FS_ERR_UNSUPPORTED` on hosts.
   Release it with `fs_thermal_calendar_android_sensors_release()` after
   destroying the calendar.
2. **Java/Kotlin bridge:** read `PowerManager.getThermalHeadroom()` /
   `getThermalStatus()` on the app side (optionally reacting to
   `OnThermalStatusChangedListener`) and feed each reading through
   `fs_thermal_calendar_observe()` with a monotonic millisecond clock.

A dispatcher then applies the decision before submitting work: never let
in-flight uncommitted submissions exceed `queue_depth_cap`, and size the
CPU worker pool for the current phase from `cpu_threads`.

## Host tests and the simulated 10-minute trace

`tests/test_thermal_calendar.cpp` is fully synthetic (no device): severe
backoff at headroom `>= 1.0`, anti-flapping across oscillating traces,
the dwell-time gate, NaN fallback and recovery, rate-limit enforcement
with a fake clock, distinct per-phase caps, and a simulated 10-minute
(600 one-second steps) coupled thermal trace. The trace model heats the
device in proportion to dispatch power (threads + queue depth), steps
frequency down as headroom rises, and charges a drain penalty
proportional to uncommitted queue depth at reduced frequency. It reports
three paired metrics for unbounded dispatch vs. the calendar:

- sustained tokens/second over the full 600 s,
- p95 inter-token latency (ms),
- cumulative seconds spent at severe headroom (`>= 1.0`).

Example host output (toy model, indicative only):

```text
[10min synthetic] unbounded: 5.08 tok/s, p95 222.2 ms, severe 569 s | calendar: 16.41 tok/s, p95 75.3 ms, severe 0 s
```

## Separate device lane (not covered by host tests)

Physical validation remains a separate device lane and is **not** claimed
by this change: paired 10-minute runs on a stock, unrooted Android device
(same build, same prompt set, calendar enabled vs. disabled, cool-down
between runs), sampling `getThermalHeadroom()` at the configured poll
interval and recording sustained tok/s, p95/p99 inter-token latency, and
cumulative seconds in `SEVERE`+ thermal status from
`PowerManager.getThermalStatus()`. Only those paired on-device numbers
can confirm the host model's direction and magnitude.
