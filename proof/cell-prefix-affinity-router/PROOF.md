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
| `round_robin` (4H) | `12.83%` | `0.00%` | `8062.34` | `14612.96` | `105.81` | `4.47` | `0` | `30` | `0 / 0` |
| `prefix_affinity` (4H) | `72.19%` | `68.10%` | **`4772.86`** (`1.69x` faster) | **`7841.58`** (`1.86x` faster) | **`167.08`** (`1.58x`) | **`7.06`** | `0` | `18` | `0 / 0` |
| `disaggregated` (2P+2D) | **`73.80%`** | **`69.94%`** | `5191.61` (`1.55x` faster) | `9717.06` (`1.50x` faster) | `142.93` (`1.35x`) | `6.04` | `0` | **`0`** | `0 / 0` |

Phase breakdown averages (non-overlapping):
- `round_robin`: `hash_us=3.91`, `route_us=10.75`, `queue_wait_ms=4755.19`, `prefill_ms=3167.85`, `kv_handoff_ms=0.00`, `decode_ms=1968.69`
- `prefix_affinity`: `hash_us=3.91`, `route_us=10.20`, `queue_wait_ms=3335.11`, `prefill_ms=1025.80`, `kv_handoff_ms=0.00`, `decode_ms=1816.98`
- `disaggregated`: `hash_us=3.91`, `route_us=22.11`, `queue_wait_ms=4622.03`, `prefill_ms=951.03`, `kv_handoff_ms=6.00`, `decode_ms=1591.40`

### 2. Cloud TPU `v5e` & `v6e` — Target Architecture (Gated) Calibrated Profiles (`2P + 2D` Disaggregated, `--time-scale 0.25`, `n=3`)

Sources: [`cloud_tpu_v5e_agent_3rep.json`](cloud_tpu_v5e_agent_3rep.json), [`cloud_tpu_v6e_agent_3rep.json`](cloud_tpu_v6e_agent_3rep.json)

| Profile | Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | OOM / Xport Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud_tpu_v5e` | `round_robin` | `18.45%` | `0.00%` | `531.17` | `826.67` | `1617.10` | `68.33` | `0 / 0` |
| `cloud_tpu_v5e` | `prefix_affinity` | `72.19%` | `65.90%` | **`311.55`** (`1.70x` faster) | **`563.60`** (`1.47x` faster) | **`2303.85`** (`1.42x`) | **`97.35`** | `0 / 0` |
| `cloud_tpu_v5e` | `disaggregated` | **`73.80%`** | **`67.87%`** | `454.58` (`1.17x` faster) | `690.84` (`1.20x` faster) | `1706.32` (`1.06x`) | `72.10` | `0 / 0` |
| `cloud_tpu_v6e` | `round_robin` | `20.59%` | `0.00%` | `261.46` | `481.04` | `2901.75` | `122.61` | `0 / 0` |
| `cloud_tpu_v6e` | `prefix_affinity` | `70.32%` | `62.63%` | **`152.86`** (`1.71x` faster) | **`310.33`** (`1.55x` faster) | **`4092.44`** (`1.41x`) | **`172.92`** | `0 / 0` |
| `cloud_tpu_v6e` | `disaggregated` | **`73.80%`** | **`67.00%`** | `273.45` | `400.34` (`1.20x` faster) | `2964.95` (`1.02x`) | `125.28` | `0 / 0` |

### 3. Mixed `pp512 + tg128` Tensor G5 (`1P + 3D`, `--gen-tokens 128`, `--time-scale 0.02`, `n=3`)

Source: [`tensor_g5_pp512_tg128_3rep.json`](tensor_g5_pp512_tg128_3rep.json)

| Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | KV Spillovers | DMA-BUF Thrash Events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` (4H) | `16.58%` | `0.00%` | `15194.00` | `27074.78` | `47.53` | `9.05` | `0` | `30` |
| `prefix_affinity` (4H) | **`73.80%`** | **`68.59%`** | **`13467.63`** (`1.13x` faster) | `25075.18` (`1.08x` faster) | **`54.21`** (`1.14x`) | **`10.33`** | `0` | `12` |
| `disaggregated` (1P+3D) | `19.52%` | `3.53%` | `16840.17` | **`19567.76`** (`1.38x` faster) | `51.18` (`1.08x`) | `9.75` | `0` | **`0`** |

Note on `1P+3D` KV capacity boundary: when a single `PREFILL` node holds `256` KV blocks against a multi-turn working set exceeding single-node KV capacity, prefill LRU eviction occurs (`server_eviction_or_spill=16`), dropping prefill cache hit rate to `19.52%` while cutting `p95 TTFT` to `19567.76 ms` (`1.38x` faster than `round_robin`) and eliminating all `30` DMA-BUF weight-cache thrash events. Keeping `>= 2` prefill nodes (or sizing prefill KV capacity to match the working set) preserves both `>70%` cache hits and `0` DMA-BUF thrashing.

### 4. Prefix-Break Attribution (`--client-mutation-pct 15`, Tensor G5, `n=3`)

Source: [`tensor_g5_client_mutation_3rep.json`](tensor_g5_client_mutation_3rep.json)

| Policy | Cache Hit % | Cold | Server Routing | Server Evict/Spill | Server Align | Client Prefix Mutation | Invalidated Blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | `11.36%` | `11` | `23` | `0` | `0` | **`10`** | **`320`** |
| `prefix_affinity` | **`58.69%`** | `11` | **`0`** | `2` | `0` | **`10`** | **`320`** |
| `disaggregated` | `55.88%` | `10` | **`0`** | `0` | `0` | **`10`** | **`320`** |

Under `15%` mid-chat prefix mutation injection at block `2` (token offset `32`), `fs_cell_router` cleanly attributes all `10` client-broken turns (`320` invalidated blocks) to `client_prefix_mutation` while `prefix_affinity` eliminates all `23` `server_routing` misses (`23 -> 0`).

## Unit, Sanitizer & Boundary Verification

- Strict C11 / C++17 headers (`-pedantic -Wall -Wextra -Werror`): `make verify-headers` PASS
- Unit & concurrency suite (`tests/test_cell_router.cpp` — 10/10 test groups including deterministic hashing, TTL expiry, KV-pressure spillover, P/D disaggregation + named-source epoch ownership validation + degraded fallback, multi-threaded routing, 5-class miss attribution with exact `divergence_block_idx` + deferred session history commit on hard admission, fenced `epoch_id` Spot failover + stale-epoch rejection, overflow-safe projected KV admission without discounting generation blocks + `max_inflight_per_node` fail-closed bounds across both `prefix_affinity` and `round_robin`, extreme negative score tie-breaking, contiguous prefix eviction sync, and bounded `endpoint_url` copy): PASS under Release and Clang ASan+UBSan (`make sanitize`)
- CMake + CTest (`ctest --test-dir build-cmake --output-on-failure`): **70/70 PASS**
- Clean-room & async-ring audits (`./scripts/clean-room-audit.sh`, `./scripts/audit-no-async-ring.sh`): PASS (`0` errors)
