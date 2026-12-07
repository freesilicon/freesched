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
| `round_robin` (4H) | `12.83%` | `0.00%` | `7993.39` | `14753.20` | `106.24` | `4.49` | `0` | `30` | `0 / 0` |
| `prefix_affinity` (4H) | `71.66%` | `67.48%` | **`3933.75`** (`2.03x` faster) | **`7842.52`** (`1.88x` faster) | **`166.04`** (`1.56x`) | **`7.02`** | `1` | `16` | `0 / 0` |
| `disaggregated` (2P+2D) | **`73.80%`** | **`69.94%`** | `5523.06` (`1.45x` faster) | `9596.96` (`1.54x` faster) | `143.94` (`1.35x`) | `6.08` | `0` | **`0`** | `0 / 0` |

Phase breakdown averages (non-overlapping):
- `round_robin`: `hash_us=3.91`, `route_us=8.18`, `queue_wait_ms=4748.15`, `prefill_ms=3167.85`, `kv_handoff_ms=0.00`, `decode_ms=1968.69`
- `prefix_affinity`: `hash_us=3.91`, `route_us=10.36`, `queue_wait_ms=3158.92`, `prefill_ms=1043.08`, `kv_handoff_ms=0.00`, `decode_ms=1791.69`
- `disaggregated`: `hash_us=3.91`, `route_us=18.45`, `queue_wait_ms=4655.10`, `prefill_ms=951.03`, `kv_handoff_ms=6.00`, `decode_ms=1591.40`

### 2. Cloud TPU `v5e` & `v6e` — Target Architecture (Gated) Calibrated Profiles (`2P + 2D` Disaggregated, `--time-scale 0.25`, `n=3`)

Sources: [`cloud_tpu_v5e_agent_3rep.json`](cloud_tpu_v5e_agent_3rep.json), [`cloud_tpu_v6e_agent_3rep.json`](cloud_tpu_v6e_agent_3rep.json)

| Profile | Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | OOM / Xport Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud_tpu_v5e` | `round_robin` | `12.83%` | `0.00%` | `564.30` | `912.96` | `1558.90` | `65.87` | `0 / 0` |
| `cloud_tpu_v5e` | `prefix_affinity` | `72.19%` | `68.10%` | **`307.20`** (`1.84x` faster) | **`559.33`** (`1.63x` faster) | **`2339.78`** (`1.50x`) | **`98.86`** | `0 / 0` |
| `cloud_tpu_v5e` | `disaggregated` | **`73.80%`** | **`69.94%`** | `447.48` (`1.26x` faster) | `704.22` (`1.30x` faster) | `1748.17` (`1.12x`) | `73.87` | `0 / 0` |
| `cloud_tpu_v6e` | `round_robin` | `16.84%` | `0.00%` | `292.85` | `489.11` | `2812.54` | `118.84` | `0 / 0` |
| `cloud_tpu_v6e` | `prefix_affinity` | `72.19%` | `66.56%` | **`179.36`** (`1.63x` faster) | **`306.24`** (`1.60x` faster) | **`4047.40`** (`1.44x`) | **`171.02`** | `0 / 0` |
| `cloud_tpu_v6e` | `disaggregated` | **`73.80%`** | **`68.49%`** | `271.05` (`1.08x` faster) | `374.28` (`1.31x` faster) | `2936.66` (`1.04x`) | `124.08` | `0 / 0` |

### 3. Mixed `pp512 + tg128` Tensor G5 (`1P + 3D`, `--gen-tokens 128`, `--time-scale 0.02`, `n=3`)

Source: [`tensor_g5_pp512_tg128_3rep.json`](tensor_g5_pp512_tg128_3rep.json)

| Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | KV Spillovers | DMA-BUF Thrash Events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` (4H) | `12.83%` | `0.00%` | `15465.08` | `25652.10` | `47.43` | `9.03` | `0` | `30` |
| `prefix_affinity` (4H) | **`72.19%`** | **`68.10%`** | **`13034.72`** (`1.19x` faster) | `24842.79` (`1.03x` faster) | **`54.26`** (`1.14x`) | **`10.33`** | `0` | `12` |
| `disaggregated` (1P+3D) | `17.65%` | `5.52%` | `17128.47` | **`21246.32`** (`1.21x` faster) | `50.65` (`1.07x`) | `9.65` | `1` | **`0`** |

Note on `1P+3D` KV capacity boundary: when a single `PREFILL` node holds `256` KV blocks against a multi-turn working set exceeding single-node KV capacity, prefill LRU eviction occurs (`server_eviction_or_spill=6`, `kv_spillovers=1`), dropping prefill cache hit rate to `17.65%` while still cutting `p95 TTFT` (`21246.32 ms` vs `25652.10 ms` RR / `24842.79 ms` PA) and eliminating all `30` DMA-BUF weight-cache thrash events. Keeping `>= 2` prefill nodes (or sizing prefill KV capacity to match the working set) preserves both `>70%` cache hits and `0` DMA-BUF thrashing.

### 4. Prefix-Break Attribution (`--client-mutation-pct 15`, Tensor G5, `n=3`)

Source: [`tensor_g5_client_mutation_3rep.json`](tensor_g5_client_mutation_3rep.json)

| Policy | Cache Hit % | Cold | Server Routing | Server Evict/Spill | Server Align | Client Prefix Mutation | Invalidated Blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | `11.36%` | `10` | `23` | `0` | `0` | **`10`** | **`320`** |
| `prefix_affinity` | **`60.56%`** | `10` | **`0`** | `2` | `0` | **`10`** | **`320`** |
| `disaggregated` | `55.88%` | `10` | **`0`** | `0` | `0` | **`10`** | **`320`** |

Under `15%` mid-chat prefix mutation injection at block `2` (token offset `32`), `fs_cell_router` cleanly attributes all `10` client-broken turns (`320` invalidated blocks) to `client_prefix_mutation` while `prefix_affinity` eliminates all `23` `server_routing` misses (`23 -> 0`).

## Unit, Sanitizer & Boundary Verification

- Strict C11 / C++17 headers (`-pedantic -Wall -Wextra -Werror`): `make verify-headers` PASS
- Unit & concurrency suite (`tests/test_cell_router.cpp` — 9/9 test groups including deterministic hashing, TTL expiry, KV-pressure spillover, P/D disaggregation + stale `preferred_epoch_id` transfer check + degraded fallback, multi-threaded routing, 5-class miss attribution with exact `divergence_block_idx`, fenced `epoch_id` Spot failover + stale-epoch rejection, overflow-safe projected `estimated_kv_blocks` + `max_inflight_per_node` fail-closed bounds across both `prefix_affinity` and `round_robin`, extreme negative score tie-breaking, contiguous prefix eviction sync, and bounded `endpoint_url` copy): PASS under Release and Clang ASan+UBSan (`make sanitize`)
- CMake + CTest (`ctest --test-dir build-cmake --output-on-failure`): **70/70 PASS**
- Clean-room & async-ring audits (`./scripts/clean-room-audit.sh`, `./scripts/audit-no-async-ring.sh`): PASS (`0` errors)
