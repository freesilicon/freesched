# Contributing to `freesilicon/freesched`

We welcome clean-room contributions from systems, kernel/DMA-BUF, compiler, and edge-AI engineers.

## 1. Strict Clean-Room Policy (Mandatory)

- **Zero proprietary blobs or vendor source:** Never commit vendor `.so`/`.bin`/firmware files, decompiled vendor code, or proprietary SDK headers (`QNN`, `QAIRT`, `DDK`, `HailoRT`).
- **One-way dependencies:** `freesched` maintains `DT_NEEDED=0` against vendor runtimes and binds hardware backends solely through the frozen C11 `fs_backend_ops_t` vtable.
- **Automated gate:** Every PR must pass `./scripts/clean-room-audit.sh` with zero violations.

## 2. 60-Second Offline Verification

Before opening a PR, run the full offline check suite on macOS or Linux (no phone required):

```bash
make verify
```

`make verify` enforces strict `-std=c11 -Wall -Wextra -Werror` and `-std=c++17 -Wall -Wextra -Werror` header checks, C11 ABI parity, `DMA-BUF` ownership/fence tests, MoE streaming tests, offline smoke validation, and the clean-room audit.

## 3. High-Signal Issues, Bounties & Collaboration

- Look for issues tagged **`[Screener]`** or **`good-first-silicon`** — these are self-contained, high-signal tasks designed to test real systems/ABI/compiler depth.
- Standout contributors shipping clean PRs on new silicon targets, `DMA-BUF` scheduling, or `ggml` integration are prioritized for **paid chip bring-up bounties** and core collaboration. Open a PR or reach out via GitHub Discussions/Issues with your verified `make verify` output.
