# Proof: Prefix-Affinity + KV-Pressure Cell Router & Prefill/Decode Disaggregation

## Scope & Honest Measurement Labeling

`[SIMULATED CELL / CALIBRATED MULTI-PROCESS HTTP HARNESS]` — This proof packet validates the clean-room `fs_cell_router` library (`include/freesched/fs_cell_router.h`, `src/fs_cell_router.cpp`), unit/concurrency suite (`tests/test_cell_router.cpp`), and 4-replica multi-process HTTP/1.1 benchmark harness (`tools/fs_cell_bench.cpp`) on host macOS/Linux.

- **Real multi-process transport:** `fs_cell_bench` forks 4 independent OS replica server processes (`--serve`) with bounded 16-thread worker pools and 10s socket I/O deadlines communicating over loopback TCP sockets (`GET /health`, chunked streaming `POST /v1/infer` with `first_token` + `done` events, `POST /reset`, `POST /shutdown`), real per-replica bounded LRU KV block caches (syncing evictions back via `evicted_hashes`), and exclusive accelerator execution queues.
- **Equivalent TTFT milestone across arms:** Both hybrid (`round_robin`, `prefix_affinity`) and `disaggregated` (`2P+2D` / `1P+3D`) arms measure TTFT from the exact same `req_start_us` through routing, queueing, prefill, any KV handoff, decode queueing/launch, and the **first generated token** (`first_token` chunked event).
- **Calibrated latency profiles (not live on-device hardware execution):** Replica compute/decode timing uses calibrated hardware profiles (`tensor_g5`, and **Target Architecture (Gated)** `cloud_tpu_v5e` / `cloud_tpu_v6e`) scaled by `--time-scale` (`0.04` / `0.25` / `0.02` in these 3-repeat captures) and reported in profile-calibrated milliseconds and `tok/s/node`. Live on-device USB-C/ADB mini-cell measurements on Pixel 10 (`laguna`) or Cloud TPU slices were **not** executed in this host PR; `--endpoints url0,url1,url2,url3` is ready for pluggable live HTTP/USB-C endpoints with zero code changes. Cloud TPU serving remains **Target Architecture (Gated)** until steady-state hardware benchmark gates pass; in that target architecture, **ICI is intra-slice** (`SparseCore` is compute/gather for paged-KV indexing, never a transport) and **Spot preemption KV failover evacuates over host NICs/DRAM** to a standby slice with fenced epoch IDs (`fs_cell_router_advance_node_epoch`).

## Verified Architecture & Features

1. **Deterministic Chained Prefix-Block Hashing + Contiguous Residency + Fenced Epoch IDs (`fs_cell_router`)**
   - `fs_cell_hash_tokens()` / `fs_cell_hash_prompt_bytes()` produce monotonic chained 64-bit hashes per `block_tokens` (`16` tokens default).
   - Warm-replica affinity table (`max_affinity_entries`, bounded LRU) verifies **contiguous** block residency starting from block `0` (never crediting suffix blocks past an evicted earlier block), with monotonic `affinity_ttl_ms` expiration and worker-synced `fs_cell_router_evict_node_blocks()`.
   - Fenced `epoch_id` (`fs_cell_router_advance_node_epoch`) rejects stale pre-failover warm-block, telemetry, eviction, and rollback upsert updates with `FS_ERR_OWNERSHIP`.
2. **Projected KV-Capacity Admission & Spillover**
   - Soft (`kv_soft_watermark = 0.75`) and hard (`kv_hard_watermark = 0.90`) watermarks use projected occupancy (`kv_used_blocks + estimated_new_blocks`) to spill hot traffic to cooler replicas (`FS_CELL_REASON_KV_SPILLOVER`).
   - Enforces hard `kv_capacity_blocks` (`FS_ERR_NO_MEMORY`) and `max_inflight_per_node` (`FS_ERR_BUSY`) fail-closed when all nodes saturate.
3. **Prefill / Decode Role Pinning (`FS_CELL_POLICY_DISAGGREGATED`)**
   - Separates `FS_CELL_ROLE_PREFILL` and `FS_CELL_ROLE_DECODE` pools with configurable `allow_role_fallback` (`FS_CELL_REASON_DEGRADED_FALLBACK` when enabled, `FS_ERR_NO_BACKEND` when disabled).
   - Eliminates mixed `pp512` + `tg128` 1.5 GiB DMA-BUF working-set weight-cache thrashing (`weight_thrash_events == 0`).
4. **5-Class Miss Attribution & `client_prefix_mutation`**
   - Distinguishes `cold`, `server_routing`, `server_eviction_or_spill`, `server_alignment`, and `client_prefix_mutation` (tracking per-session prefix history and reporting exact `divergence_block_idx`, `divergence_token_offset`, and `client_invalidated_blocks`).

## Matched-Arm Multi-Process Benchmark Results (`n = 3` Repeats, Median by p95 TTFT)

Workload (`agent_multi_turn`): `4` replicas, `44` multi-turn requests (`11` sessions × `4` turns, `384`-token base + `64` tokens/turn, `gen_tokens = 24` unless noted), `concurrency = 8`, `kv_cap_blocks = 256` per replica. `transport_errors == 0` and `oom_rejections == 0` across every run.

### 1. Tensor G5 (`laguna` Calibrated Profile, `2P + 2D` Disaggregated, `--time-scale 0.04`, `n=3`)

Source: [`tensor_g5_agent_3rep.json`](tensor_g5_agent_3rep.json)

| Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | KV Spillovers | DMA-BUF Thrash Events | OOM / Xport Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` (4H) | `18.45%` | `0.00%` | `7784.14` | `13007.52` | `108.41` | `4.58` | `0` | `30` | `0 / 0` |
| `prefix_affinity` (4H) | **`72.19%`** | **`65.90%`** | **`4280.65`** (`1.82x` faster) | **`7865.75`** (`1.65x` faster) | **`167.57`** (`1.55x`) | **`7.08`** | `0` | `18` | `0 / 0` |
| `disaggregated` (2P+2D) | `71.39%` | `64.92%` | `5180.40` (`1.50x` faster) | `11054.43` (`1.18x` faster) | `136.30` (`1.26x`) | `5.76` | `14` | **`0`** | `0 / 0` |

Phase breakdown averages (non-overlapping):
- `round_robin`: `hash_us=3.68`, `route_us=3.93`, `queue_wait_ms=4541.46`, `prefill_ms=2966.31`, `kv_handoff_ms=0.00`, `decode_ms=1968.69`
- `prefix_affinity`: `hash_us=3.68`, `route_us=3.39`, `queue_wait_ms=3320.17`, `prefill_ms=1025.80`, `kv_handoff_ms=0.00`, `decode_ms=1816.98`
- `disaggregated`: `hash_us=3.68`, `route_us=6.18`, `queue_wait_ms=4879.33`, `prefill_ms=1037.41`, `kv_handoff_ms=6.00`, `decode_ms=1591.40`

### 2. Cloud TPU `v5e` & `v6e` — Target Architecture (Gated) Calibrated Profiles (`2P + 2D` Disaggregated, `--time-scale 0.25`, `n=3`)

Sources: [`cloud_tpu_v5e_agent_3rep.json`](cloud_tpu_v5e_agent_3rep.json), [`cloud_tpu_v6e_agent_3rep.json`](cloud_tpu_v6e_agent_3rep.json)

| Profile | Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | OOM / Xport Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud_tpu_v5e` | `round_robin` | `18.45%` | `0.00%` | `539.68` | `809.06` | `1646.01` | `69.55` | `0 / 0` |
| `cloud_tpu_v5e` | `prefix_affinity` | `71.93%` | `65.57%` | **`230.36`** (`2.34x` faster) | **`562.71`** (`1.44x` faster) | **`2333.28`** (`1.42x`) | **`98.59`** | `0 / 0` |
| `cloud_tpu_v5e` | `disaggregated` | **`73.80%`** | **`67.87%`** | `473.84` | `1054.50` | `1425.86` | `60.25` | `0 / 0` |
| `cloud_tpu_v6e` | `round_robin` | `14.97%` | `0.00%` | `296.76` | `458.23` | `2883.69` | `121.85` | `0 / 0` |
| `cloud_tpu_v6e` | `prefix_affinity` | `72.19%` | `67.30%` | **`170.29`** (`1.74x` faster) | **`301.89`** (`1.52x` faster) | **`4139.60`** (`1.44x`) | **`174.91`** | `0 / 0` |
| `cloud_tpu_v6e` | `disaggregated` | **`73.80%`** | **`69.18%`** | `267.86` | `452.51` | `2884.51` | `121.88` | `0 / 0` |

### 3. Mixed `pp512 + tg128` Tensor G5 (`1P + 3D`, `--gen-tokens 128`, `--time-scale 0.02`, `n=3`)

Source: [`tensor_g5_pp512_tg128_3rep.json`](tensor_g5_pp512_tg128_3rep.json)

| Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | KV Spillovers | DMA-BUF Thrash Events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` (4H) | `12.83%` | `0.00%` | `15418.45` | `26575.95` | `47.46` | `9.04` | `0` | `30` |
| `prefix_affinity` (4H) | **`71.66%`** | **`67.48%`** | **`12775.45`** | **`24659.90`** | **`54.67`** (`1.15x`) | **`10.41`** | `1` | `16` |
| `disaggregated` (1P+3D) | `19.52%` | `7.67%` | `15456.95` | `50944.86` | `38.63` | `7.36` | `31` | **`0`** |

Note on `1P+3D` KV capacity boundary: when a single `PREFILL` node holds `256` KV blocks against a `440`-block multi-turn working set, `31` requests spill due to prefill KV capacity (`kv_spillovers=31`), dropping prefill cache hit rate to `19.52%` and queueing prefills behind cold recomputes, while eliminating all `30` DMA-BUF weight-cache thrash events. Keeping `>= 2` prefill nodes (or sizing prefill KV capacity to match the working set) preserves both `>70%` cache hits and `0` DMA-BUF thrashing.

### 4. Prefix-Break Attribution (`--client-mutation-pct 15`, Tensor G5, `n=3`)

Source: [`tensor_g5_client_mutation_3rep.json`](tensor_g5_client_mutation_3rep.json)

| Policy | Cache Hit % | Cold | Server Routing | Server Evict/Spill | Server Align | Client Prefix Mutation | Invalidated Blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | `11.36%` | `11` | `23` | `0` | `0` | **`10`** | **`320`** |
| `prefix_affinity` | **`60.43%`** | `11` | **`0`** | `2` | `0` | **`10`** | **`320`** |
| `disaggregated` | `55.21%` | `10` | **`0`** | `8` | `0` | **`10`** | **`320`** |

Under `15%` mid-chat prefix mutation injection at block `2` (token offset `32`), `fs_cell_router` cleanly attributes all `10` client-broken turns (`320` invalidated blocks) to `client_prefix_mutation` while `prefix_affinity` eliminates all `23` `server_routing` misses (`23 -> 0`).

## Unit, Sanitizer & Boundary Verification

- Strict C11 / C++17 headers (`-pedantic -Wall -Wextra -Werror`): `make verify-headers` PASS
- Unit & concurrency suite (`tests/test_cell_router.cpp` — 8/8 test groups including deterministic hashing, TTL expiry, KV-pressure spillover, P/D disaggregation + degraded fallback, multi-threaded routing, 5-class miss attribution with exact `divergence_block_idx`, fenced `epoch_id` Spot failover + stale-epoch rejection, projected `estimated_kv_blocks` + `max_inflight_per_node` fail-closed bounds, contiguous prefix eviction sync, and bounded `endpoint_url` copy): PASS under Release and Clang ASan+UBSan (`make sanitize`)
- CMake + CTest (`ctest --test-dir build-cmake --output-on-failure`): **70/70 PASS**
- Clean-room & async-ring audits (`./scripts/clean-room-audit.sh`, `./scripts/audit-no-async-ring.sh`): PASS (`0` errors)
