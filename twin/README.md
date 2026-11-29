# FreeSilicon Offline Functional & ABI Smoke Validator (`twin/`)

Unified offline functional & ABI smoke verifier coordinating:
- **FreeSched (built-in)**: Cross-accelerator GPU + EdgeTPU + ARMv9/SME2 CPU `DMA-BUF` schedule verification & native `bench_heterogeneous` proof.
- **FreePVR Volcanic GPU** (`FREEPVR_TWIN_DIR` / `--freepvr-dir` / sibling `../freepvr`): `freecs-validate` & `freeusc-sim`.
- **FreeTPU / FreeTile** (`FREETILE_TWIN_BIN` / `--freetile-bin` / sibling `../freetpu`): `freetile-twin` & `.dgc0` validation.

## Quickstart

```sh
# Standalone self-test (works out of the box with zero phone & zero pip installs)
./twin/freesilicon-twin self-test

# Evaluate Layer 2 heterogeneous schedules against native compiled bench_heterogeneous
make bench
./twin/freesilicon-twin sched --target laguna --native --pretty
./twin/freesilicon-twin sched --target malibu --native --pretty

# Combined throughput smoke benchmark
./twin/freesilicon-twin bench
```

## Plugging In Sibling Hardware Validators

Dependencies stay strictly one-way — point the CLI at local `freepvr` / `freetpu` builds via env vars or flags:

```sh
export FREEPVR_TWIN_DIR="../freepvr/freepvr-twin"
export FREETILE_TWIN_BIN="../freetpu/build/freetile-twin"
./twin/freesilicon-twin self-test
```
