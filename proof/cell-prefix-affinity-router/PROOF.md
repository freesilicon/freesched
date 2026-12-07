# Proof: Prefix-Affinity + KV-Pressure Cell Router & Prefill/Decode Disaggregation

## Scope & Honest Measurement Labeling

`[SIMULATED CELL / CALIBRATED MULTI-PROCESS HTTP HARNESS]` — This proof packet validates the clean-room `fs_cell_router` library (`include/freesched/fs_cell_router.h`, `src/fs_cell_router.cpp`), unit/concurrency suite (`tests/test_cell_router.cpp`), and 4-replica multi-process HTTP/1.1 benchmark harness (`tools/fs_cell_bench.cpp`) on host macOS/Linux.

- **Real multi-process transport:** `fs_cell_bench` forks 4 independent OS replica server processes (`--serve`) communicating over loopback TCP sockets (`GET /health`, `POST /v1/infer` with streaming chunked `first_token` + `done` events, `POST /reset`, `POST /shutdown`) with real per-replica bounded LRU KV block caches and exclusive accelerator execution queues.
- **Calibrated latency profiles (not live on-device hardware execution):** Replica compute/decode timing uses calibrated hardware profiles (`tensor_g5`, and **Target Architecture (Gated)** `cloud_tpu_v5e` / `cloud_tpu_v6e`) scaled by `--time-scale` (`0.04` / `0.25` / `0.02` in these 3-repeat captures) and reported in profile-calibrated milliseconds and `tok/s/node`. Live on-device USB-C/ADB mini-cell measurements on Pixel 10 (`laguna`) or Cloud TPU slices were **not** executed in this host PR; `--endpoints url0,url1,url2,url3` is ready for pluggable live HTTP/USB-C endpoints with zero code changes. Cloud TPU serving remains **Target Architecture (Gated)** until steady-state hardware benchmark gates pass; in that target architecture, **ICI is intra-slice** (`SparseCore` is compute/gather for paged-KV indexing, never a transport) and **Spot preemption KV failover evacuates over host NICs/DRAM** to a standby slice with fenced epoch IDs (`fs_cell_router_advance_node_epoch`).

## Verified Architecture & Features

1. **Deterministic Chained Prefix-Block Hashing + TTL Affinity (`fs_cell_router`)**
   - `fs_cell_hash_tokens()` / `fs_cell_hash_prompt_bytes()` produce monotonic chained 64-bit hashes per `block_tokens` (`16` tokens default).
   - Warm-replica affinity table (`max_affinity_entries`, bounded LRU) with deterministic monotonic `affinity_ttl_ms` expiry (`fs_cell_router_expire_ttl` + lazy check on `fs_cell_router_select`).
2. **KV-Pressure-Aware Spillover**
   - Soft watermark (`kv_soft_watermark = 0.75`) begins penalizing hot replicas; hard watermark (`kv_hard_watermark = 0.90`) or `max_inflight_per_node` spills requests to the best alternate replica below hard watermark (`spilled_over = 1`, `FS_CELL_REASON_KV_SPILLOVER`), avoiding OOM/eviction thrashing (`oom_rejections == 0`).
   - Fail-safe: when all eligible nodes exceed `kv_hard_watermark`, selects the lowest-pressure healthy node instead of dropping traffic.
3. **Prefill / Decode Role Pinning (`FS_CELL_POLICY_DISAGGREGATED`)**
   - Separates `FS_CELL_ROLE_PREFILL` and `FS_CELL_ROLE_DECODE` pools with configurable `allow_role_fallback` (`FS_CELL_REASON_DEGRADED_FALLBACK` when enabled, `FS_ERR_NO_BACKEND` when disabled).
   - Directly eliminates mixed `pp512` + `tg128` 1.5 GiB DMA-BUF working-set weight-cache thrashing (`weight_thrash_events == 0`) and decouples prefill TTFT from decode head-of-line blocking.
4. **5-Class Miss Attribution & `client_prefix_mutation`**
   - Distinguishes `cold`, `server_routing`, `server_eviction_or_spill`, `server_alignment`, and `client_prefix_mutation` (tracking per-session prefix history and reporting exact `divergence_block_idx`, `divergence_token_offset`, and `client_invalidated_blocks`).

## Matched-Arm Multi-Process Benchmark Results (`n = 3` Repeats, Median by p95 TTFT)

Workload (`agent_multi_turn`): `4` replicas, `44` multi-turn requests (`11` sessions × `4` turns, `384`-token base + `64` tokens/turn, `gen_tokens = 24` unless noted), `concurrency = 8`, `kv_cap_blocks = 256` per replica.

### 1. Tensor G5 (`laguna` Calibrated Profile, `2P + 2D` Disaggregated, `--time-scale 0.04`, `n=3`)

Source: [`tensor_g5_agent_3rep.json`](tensor_g5_agent_3rep.json)

| Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | KV Spillovers | DMA-BUF Thrash Events | OOM Rejects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` (4H) | `12.83%` | `0.00%` | `7950.26` | `14791.59` | `105.43` | `4.45` | `0` | `30` | `0` |
| `prefix_affinity` (4H) | `68.45%` | **`63.80%`** | `3503.32` | `10838.71` | **`137.86`** (`1.31x`) | **`5.82`** | `1` | `22` | `0` |
| `disaggregated` (2P+2D) | **`73.80%`** | **`69.94%`** | **`555.67`** (`14.31x` faster) | **`9664.85`** (`1.53x` faster) | `122.22` (`1.16x`) | `5.16` | `0` | **`0`** | `0` |

Phase breakdown averages (non-overlapping):
- `round_robin`: `hash_us=3.68`, `route_us=3.80`, `queue_wait_ms=4785.53`, `prefill_ms=3167.85`, `kv_handoff_ms=0.00`, `decode_ms=1968.69`
- `prefix_affinity`: `hash_us=3.68`, `route_us=4.80`, `queue_wait_ms=3799.12`, `prefill_ms=1163.98`, `kv_handoff_ms=0.00`, `decode_ms=1867.55`
- `disaggregated`: `hash_us=3.68`, `route_us=7.59`, `queue_wait_ms=5468.29`, `prefill_ms=951.03`, `kv_handoff_ms=6.00`, `decode_ms=1591.40`

### 2. Cloud TPU `v5e` & `v6e` — Target Architecture (Gated) Calibrated Profiles (`2P + 2D` Disaggregated, `--time-scale 0.25`, `n=3`)

Sources: [`cloud_tpu_v5e_agent_3rep.json`](cloud_tpu_v5e_agent_3rep.json), [`cloud_tpu_v6e_agent_3rep.json`](cloud_tpu_v6e_agent_3rep.json)

| Profile | Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | OOM Rejects |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud_tpu_v5e` | `round_robin` | `16.84%` | `0.00%` | `539.28` | `790.74` | `1622.18` | `68.54` | `0` |
| `cloud_tpu_v5e` | `prefix_affinity` | **`72.19%`** | **`66.56%`** | `258.84` | **`555.29`** (`1.42x` faster) | **`2291.14`** (`1.41x`) | **`96.81`** | `0` |
| `cloud_tpu_v5e` | `disaggregated` | `71.39%` | `65.59%` | **`37.62`** (`14.34x` faster) | `651.33` | `1578.95` | `66.72` | `0` |
| `cloud_tpu_v6e` | `round_robin` | `12.83%` | `0.00%` | `314.83` | `507.01` | `2767.32` | `116.93` | `0` |
| `cloud_tpu_v6e` | `prefix_affinity` | `70.32%` | `65.95%` | `184.79` | **`319.41`** (`1.59x` faster) | **`4033.14`** (`1.46x`) | **`170.41`** | `0` |
| `cloud_tpu_v6e` | `disaggregated` | **`71.39%`** | **`67.18%`** | **`19.71`** (`15.97x` faster) | `328.20` (`1.54x` faster) | `2914.79` | `123.16` | `0` |

### 3. Mixed `pp512 + tg128` Tensor G5 (`1P + 3D`, `--gen-tokens 128`, `--time-scale 0.02`, `n=3`)

Source: [`tensor_g5_pp512_tg128_3rep.json`](tensor_g5_pp512_tg128_3rep.json)

| Policy | Cache Hit % | Miss-Rate Reduction | p50 TTFT (ms) | p95 TTFT (ms) | Effective tok/s/node | Decode tok/s/node | KV Spillovers | DMA-BUF Thrash Events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` (4H) | `12.83%` | `0.00%` | `15446.05` | `26804.54` | `47.22` | `9.00` | `0` | `30` |
| `prefix_affinity` (4H) | **`72.19%`** | **`68.10%`** | `12818.55` | `24836.17` | **`54.00`** (`1.14x`) | **`10.29`** | `0` | `12` |
| `disaggregated` (1P+3D) | `19.52%` | `7.67%` | **`11205.42`** | **`16928.55`** (`1.58x` faster) | `35.29` | `6.72` | `31` | **`0`** |

Note on `1P+3D` KV capacity boundary: when a single `PREFILL` node holds `256` KV blocks against a `440`-block multi-turn working set, `31` requests spill due to prefill KV capacity (`kv_spillovers=31`), dropping prefill cache hit rate to `19.52%` while still cutting `p95 TTFT` (`1.58x`) and eliminating all `30` DMA-BUF weight-cache thrash events. Keeping `>= 2` prefill nodes (or sizing prefill KV capacity to match the working set) preserves both `>70%` cache hits and `0` DMA-BUF thrashing.

### 4. Prefix-Break Attribution (`--client-mutation-pct 15`, Tensor G5, `n=3`)

Source: [`tensor_g5_client_mutation_3rep.json`](tensor_g5_client_mutation_3rep.json)

| Policy | Cache Hit % | Cold | Server Routing | Server Evict/Spill | Server Align | Client Prefix Mutation | Invalidated Blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | `17.38%` | `10` | `21` | `0` | `0` | **`10`** | **`320`** |
| `prefix_affinity` | **`60.56%`** | `11` | **`0`** | `1` | `0` | **`10`** | **`320`** |
| `disaggregated` | `49.47%` | `10` | **`0`** | `17` | `0` | **`10`** | **`320`** |

Under `15%` mid-chat prefix mutation injection at block `2` (token offset `32`), `fs_cell_router` cleanly attributes all `10` client-broken turns (`320` invalidated blocks) to `client_prefix_mutation` while `prefix_affinity` eliminates all `21` `server_routing` misses (`21 -> 0`).

## Unit, Sanitizer & Boundary Verification

- Strict C11 / C++17 headers (`-pedantic -Wall -Wextra -Werror`): `make verify-headers` PASS
- Unit & concurrency suite (`tests/test_cell_router.cpp` — 7/7 test groups including deterministic hashing, TTL expiry, KV-pressure spillover, P/D disaggregation + degraded fallback, multi-threaded routing, 5-class miss attribution with exact `divergence_block_idx`, and fenced `epoch_id` Spot failover): PASS under Release and Clang ASan+UBSan (`make sanitize`)
- Clean-room & async-ring audits (`./scripts/clean-room-audit.sh`, `./scripts/audit-no-async-ring.sh`): PASS (`0` errors)
