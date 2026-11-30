#!/usr/bin/env bash
# Host-verifiable smoke for docs/ANDROID_PLAYBOOK.md (freesilicon/freesched#17).
#
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Runs the playbook's documented host/host-mock CLI commands with small
# synthetic workloads, checks every relative Markdown link in the playbook
# resolves, and asserts the playbook still covers its required topics.
# Zero USB/phone access; device lanes are exercised only via --help.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PLAYBOOK="docs/ANDROID_PLAYBOOK.md"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/android-playbook-smoke.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
step() { echo "==> $*"; }

[[ -f "$PLAYBOOK" ]] || fail "missing $PLAYBOOK"

step "Playbook covers required Tier 1 / Tier 2 / release topics"
for needle in \
  "Tier 1" "Tier 2" "fs_fspack_open_fd" "fs_android_sdk.h" "getNoBackupFilesDir" "ContentResolver" \
  "AThermal_getThermalHeadroom" "getThermalHeadroom" "getThermalStatus" "fs_thermal_calendar.h" \
  "spinlock" "FS_IO_PREAD_BUFFERED" \
  "/dev/edgetpu-soc" "/dev/dma_heap/system" "EDGETPU_MAP_DMABUF" \
  "libopenbuenos" "DSpark" "SELinux" "lmkd" "FUSE" \
  "max-page-size=16384" "verify-android-16k-aar.sh" "audit-no-async-ring.sh" \
  "proof/sm8850-v81-hmx/PROOF.md" "proof/sm8850-v81-tiled-vla/PROOF.md" \
  "readelf -l" "readelf -d" "DT_NEEDED" \
  "make android-arm64" "io_uring_probed" "host-mock"; do
  grep -qF "$needle" "$PLAYBOOK" || fail "playbook missing required topic: $needle"
done

step "Relative Markdown links in $PLAYBOOK resolve"
python3 - "$PLAYBOOK" <<'PY'
import re, sys
from pathlib import Path
doc = Path(sys.argv[1])
text = doc.read_text(encoding="utf-8")
links = re.findall(r"\]\(([^)]+)\)", text)
bad = []
for link in links:
    target = link.split("#")[0].strip().strip("<>")
    if not target or "://" in target or target.startswith("mailto:"):
        continue
    if not (doc.parent / target).exists():
        bad.append(link)
if bad:
    print("FAIL: broken relative links:", *bad, sep="\n  ", file=sys.stderr)
    sys.exit(1)
print(f"    {len(links)} links checked, 0 broken")
PY

step "Host binaries present (building once if needed)"
if [[ ! -x build/fsbench || ! -x build/fs_route_replay || \
      ! -x build/freesched_moe_bench || ! -x build/freesched_dmabuf_smoke ]]; then
  make all >/dev/null
fi
for bin in fsbench fs_route_replay freesched_moe_bench freesched_dmabuf_smoke; do
  [[ -x "build/$bin" ]] || fail "missing build/$bin after build"
done

step "fsbench --help + synthetic pread card (playbook section 0/2.1)"
./build/fsbench --help >/dev/null 2>&1 || fail "fsbench --help failed"
./build/fsbench --synthetic --experts 32 --expert-kib 16 --top-k 4 --slots 12 \
  --io-threads 4 --io-op pread --tokens 24 --verify-restart \
  --out-json "$TMP_DIR/fsbench.json" --out-md "$TMP_DIR/fsbench.md" >/dev/null
grep -q '"io_uring_probed": false' "$TMP_DIR/fsbench.json" || fail "fsbench card must assert io_uring_probed=false"
grep -q '"drain_violations": 0' "$TMP_DIR/fsbench.json" || fail "fsbench card must assert drain_violations=0"
grep -q '# fsbench Result Card' "$TMP_DIR/fsbench.md" || fail "fsbench markdown card missing header"

step "fsbench synthetic preadv + fadvise_dontneed card"
./build/fsbench --synthetic --experts 32 --expert-kib 16 --top-k 4 --slots 12 \
  --io-threads 2 --io-op preadv --cache-state fadvise_dontneed \
  --seed 99887766 --tokens 32 --json >"$TMP_DIR/fsbench2.json"
grep -q '"io_uring_probed": false' "$TMP_DIR/fsbench2.json" || fail "preadv card must assert io_uring_probed=false"

step "fs_route_replay fixture + replay (playbook section 2.1)"
./build/fs_route_replay --generate-fixture "$TMP_DIR/fx" --experts 64 \
  --expert-kib 64 --tokens 64 --top-k 8 --slots 24 >/dev/null
./build/fs_route_replay --fspack "$TMP_DIR/fx/layer0.fspack" \
  --trace "$TMP_DIR/fx/route_trace.txt" --slots 24 --io-threads 4 \
  --io-op preadv --lane host_cli --storage-class host_path \
  --out-json "$TMP_DIR/replay.json"
grep -q '"drain_violations": 0' "$TMP_DIR/replay.json" || fail "replay must assert drain_violations=0"

step "freesched_moe_bench + DMA-BUF smoke (host-mock, playbook section 0/3.2)"
./build/freesched_moe_bench --experts 80 --expert-kib 256 --steps 16 >/dev/null
./build/freesched_dmabuf_smoke --profile laguna --json >/dev/null
./build/freesched_dmabuf_smoke --profile malibu --mock --json >/dev/null

step "Android helper is device-free with --help and refuses mixed lanes"
./scripts/fsbench-android.sh --help >/dev/null
if ./scripts/fsbench-android.sh --lane bogus >/dev/null 2>&1; then
  fail "fsbench-android.sh must reject an unknown lane"
fi

step "Android ELF checks (only when an NDK build already exists)"
if [[ -x build/android-arm64/fsbench ]] && command -v readelf >/dev/null 2>&1; then
  readelf -l build/android-arm64/fsbench | grep -A1 'LOAD' | grep -q '0x4000' \
    || fail "android-arm64 fsbench LOAD alignment is not 16 KiB (0x4000)"
  echo "    16 KiB LOAD alignment OK; DT_NEEDED:"
  readelf -d build/android-arm64/fsbench | grep 'NEEDED' || true
else
  echo "    SKIP: no build/android-arm64/fsbench (run: NDK=<path> make android-arm64)"
fi

step "Async-ring & clean-room audits"
./scripts/audit-no-async-ring.sh
./scripts/clean-room-audit.sh

echo "PASS: Android playbook smoke (host-mock) — all checks green"
