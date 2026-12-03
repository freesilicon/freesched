#!/usr/bin/env python3
"""Capture the Tensor G6 token-loop proof packet from ONE device binary.

  token_loop_capture.py --serial <adb serial> --build <arm64 build dir> --out <proof dir>
                        [--lock /tmp/kodiak-pixel11-adb.lock] [--device-dir /data/local/tmp/fs59g6]

Holds an exclusive flock on the adb lock for the whole session, pushes
volcanic_tpu_token_loop_bench + test_token_loop_riif once, re-hashes the device
binary before EVERY run, writes each run's raw stdout to <out>/<file> and a
machine-readable session manifest <out>/session.json (per-run argv, uid, exit
code, expected exit code, device binary SHA-256, stdout SHA-256; HAL pids,
kernel-log / crash-buffer deltas, /dev/iif open watch, cleanup). receipt.json
and the PROOF.md tables are then generated from these files only
(scripts/token_loop_receipt.py write|check); nothing is hand-copied.

Only the session directory under /data/local/tmp is created and removed;
pre-existing /data/local/tmp entries are never touched (session.json keeps
only their count and a SHA-256 of the sorted listing, before and after).

Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

BENCH = "volcanic_tpu_token_loop_bench"
UNIT = "test_token_loop_riif"
HAL = "android.hardware.neuralnetworks@service-darwinn-aidl"
LIVE_L4 = ["--live", "--layers", "4", "--tokens", "8", "--warmup", "2", "--d", "512", "--min-cos", "0.995"]
HOSTILE_DEV = '/data/local/tmp/iif"\\test'
SUBSYS_RE = re.compile(r"pvr|powervr|rogue|volcanic|edgetpu|darwinn|\biif\b|gxp|mali|kgsl|dma.?buf|dma_heap",
                       re.IGNORECASE)
FAULT_RE = re.compile(r"fault|mmu|hwr|lockup|hang|time.?out|timed out|reset|crash|error|\berr\b|fail|panic|oops|bug:|"
                      r"watchdog|warning:|call trace|unable to handle|internal error", re.IGNORECASE)


def classify_kernel_log(new: list[str]) -> dict:
    """Every new kernel line is classified (no cap on fault lines): SELinux denials, subsystem fault/error lines,
    other subsystem lines and generic kernel fault lines."""
    avc, sub_fault, sub_info, gen_fault = {}, [], [], []
    for ln in new:
        if "avc:" in ln:
            m = re.search(r"scontext=(\S+).*?tcontext=(\S+)", ln)
            key = f"{m.group(1)} -> {m.group(2)}" if m else "?"
            avc[key] = avc.get(key, 0) + 1
        elif SUBSYS_RE.search(ln):
            (sub_fault if FAULT_RE.search(ln) else sub_info).append(ln)
        elif re.search(r"unable to handle|internal error|kernel panic|bug:|call trace|watchdog|lockup", ln, re.I):
            gen_fault.append(ln)
    return {"new_lines": len(new), "selinux_avc_denials": avc, "subsystem_fault_lines": sub_fault,
            "generic_kernel_fault_lines": gen_fault, "subsystem_info_line_count": len(sub_info),
            "subsystem_info_lines_head": sub_info[:20]}

# (file, uid, args, expected exit code, /dev/iif open watch: None | "zero" | "nonzero")
RUNS = [
    ("smoke-L4-T8-d512.json", "root", [*LIVE_L4, "--require-iif", "--json"], 0, None),
    *[(f"bench-L12-T64-d{d}.json", "root",
       ["--live", "--layers", "12", "--tokens", "64", "--warmup", "4", "--d", str(d), "--min-cos", "0.995",
        "--require-iif", "--json"], 0, None) for d in (512, 1024, 2048)],
    ("w8a16-cpu-tpu-L12-T16-d512.json", "root",
     ["--live", "--tpu-backend", "cpu", "--layers", "12", "--tokens", "16", "--warmup", "2", "--d", "512",
      "--require-iif", "--json"], 0, None),
    ("neg-swfallback-require-iif-L4-T8-d512.json", "root",
     [*LIVE_L4, "--arms", "r_iif", "--iif-dev", "/dev/nonexistent-iif", "--iif-sw-fallback", "--require-iif",
      "--json"], 1, None),
    ("nobridge-ungated-L4-T8-d512.json", "root", [*LIVE_L4, "--iif-ioctl-bridge", "0x8004697f", "--json"], 0, None),
    ("neg-nobridge-require-iif-L4-T8-d512.json", "root",
     [*LIVE_L4, "--iif-ioctl-bridge", "0x8004697f", "--require-iif", "--json"], 1, None),
    ("edgetpu-dmabuf-fenced-blocked-L4-T8-d512.json", "root", [*LIVE_L4, "--nnapi-mem", "dmabuf", "--json"], 0,
     None),
    ("iif-probe-only.json", "root", ["--iif-probe-only"], 0, "nonzero"),
    ("iif-probe-only-hostile-dev.json", "shell", ["--iif-probe-only", "--iif-dev", HOSTILE_DEV], 0, None),
    ("smoke-shell-uid-L4-T8-d512.json", "shell", [*LIVE_L4, "--json"], 0, None),
    ("mock-root-L4-T8-d512.json", "root",
     ["--mock", "--layers", "4", "--tokens", "8", "--warmup", "2", "--d", "512", "--require-iif", "--json"], 0,
     "zero"),
    ("mock-root-fault-recovery-L4-T8-d512.json", "root",
     ["--mock", "--layers", "4", "--tokens", "8", "--warmup", "2", "--d", "512", "--arms", "sync_file_poll,r_iif",
      "--fault-inject-gpu-fence", "sync_file_poll:3:2", "--require-iif", "--json"], 1, "zero"),
    ("mock-root-fault-tainted-L4-T8-d512.json", "root",
     ["--mock", "--layers", "4", "--tokens", "8", "--warmup", "2", "--d", "512", "--arms", "sync_file_poll,r_iif",
      "--fault-inject-gpu-fence", "sync_file_poll:3:2", "--fault-inject-quiesce-fail", "--json"], 1, "zero"),
]
UNIT_RUNS = [("uid shell (adb shell), TMPDIR unset", "shell", ""),
             ("uid shell, TMPDIR=<session dir>", "shell", "TMPDIR={D} "),
             ("uid 0 (su)", "root", "")]


def listing_digest(names: list[str]) -> dict:
    """Pre-existing /data/local/tmp entries belong to other work: record only count + digest, never names."""
    names = sorted(names)
    return {"count": len(names), "sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Device:
    def __init__(self, serial: str, d: str):
        self.serial = serial
        self.d = d

    def adb(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        p = subprocess.run(["adb", "-s", self.serial, *args], capture_output=True, check=False)
        if check and p.returncode != 0:
            raise RuntimeError(f"adb {args}: rc={p.returncode} {p.stderr.decode(errors='replace')}")
        return p

    def sh(self, cmd: str, uid: str = "shell", check: bool = False) -> subprocess.CompletedProcess:
        remote = cmd if uid == "shell" else "su -c " + shlex.quote(cmd)
        return self.adb("shell", remote, check=check)

    def text(self, cmd: str, uid: str = "shell") -> str:
        return self.sh(cmd, uid).stdout.decode(errors="replace").replace("\r", "")

    def sha(self, name: str) -> str:
        return self.text(f"sha256sum {self.d}/{name}").split()[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock", default="/tmp/kodiak-pixel11-adb.lock")
    ap.add_argument("--device-dir", default="/data/local/tmp/fs59g6")
    a = ap.parse_args()
    bench, unit = os.path.join(a.build, BENCH), os.path.join(a.build, UNIT)
    host_bench_sha, host_unit_sha = sha256_file(bench), sha256_file(unit)
    os.makedirs(a.out, exist_ok=True)
    lock = open(a.lock, "a")
    t_lock = time.time()
    fcntl.flock(lock, fcntl.LOCK_EX)
    dev = Device(a.serial, a.device_dir)
    D = a.device_dir
    m: dict = {"schema": "freesched.proof.token_loop_session/v1",
               "lock": {"path": a.lock, "mode": "fcntl.flock LOCK_EX", "waited_s": round(time.time() - t_lock, 1)},
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    prop = lambda k: dev.text(f"getprop {k}").strip()
    m["device"] = {"model": prop("ro.product.model"), "product": prop("ro.product.device"),
                   "android_release": prop("ro.build.version.release"),
                   "security_patch": prop("ro.build.version.security_patch"),
                   "soc_model": prop("ro.soc.model")}
    tmp_before = dev.text("ls /data/local/tmp", "root").split()
    assert os.path.basename(D) not in tmp_before, "session dir already exists"
    m["tmp_before"] = listing_digest(tmp_before)
    hal = {"before": dev.text(f"pidof {HAL}").strip()}
    klog0 = dev.text("dmesg", "root").splitlines()
    crash0 = dev.text("logcat -b crash -d").splitlines()
    dev.sh(f"mkdir -p {D}", check=True)
    dev.adb("push", bench, unit, D + "/")
    dev.sh(f"chmod 755 {D}/{BENCH} {D}/{UNIT}", check=True)
    m["binary"] = {"bench_sha256_host": host_bench_sha, "bench_sha256_device": dev.sha(BENCH),
                   "unit_test_sha256_host": host_unit_sha, "unit_test_sha256_device": dev.sha(UNIT)}
    runs = []
    for fname, uid, args, want, watch in RUNS:
        if fname.startswith("edgetpu-dmabuf"):
            hal["before_dmabuf_guard"] = dev.text(f"pidof {HAL}").strip()
        pre_sha = dev.sha(BENCH)
        cmd = f"cd {D} && unset LD_LIBRARY_PATH && ./{BENCH} " + " ".join(shlex.quote(x) for x in args)
        if watch:
            cmd = (f"inotifyd - /dev/iif:r > {D}/iif-watch.txt 2>/dev/null & W=$!; sleep 0.5; ({cmd}); rc=$?; "
                   f"sleep 0.5; kill $W; exit $rc")
        t0 = time.time()
        p = dev.sh(cmd, uid)
        dt = time.time() - t0
        with open(os.path.join(a.out, fname), "wb") as f:
            f.write(p.stdout)
        run = {"file": fname, "uid": uid, "args": args, "exit_code": p.returncode, "expected_exit_code": want,
               "binary_sha256": pre_sha, "stdout_sha256": hashlib.sha256(p.stdout).hexdigest(),
               "wall_s": round(dt, 1)}
        if watch:
            ev = [ln for ln in dev.text(f"cat {D}/iif-watch.txt", "root").splitlines() if ln.strip()]
            run["iif_dev_open_events"] = len(ev)
            run["iif_dev_open_watch_expect"] = watch
            dev.sh(f"rm -f {D}/iif-watch.txt", "root")
        if fname.startswith("edgetpu-dmabuf"):
            hal["after_dmabuf_guard"] = dev.text(f"pidof {HAL}").strip()
        print(f"{fname}: rc={p.returncode} (want {want}) {dt:.1f}s", flush=True)
        runs.append(run)
    m["runs"] = runs
    unit_txt = []
    for title, uid, env in UNIT_RUNS:
        p = dev.sh(f"cd {D} && {env.format(D=D)}./{UNIT} 2>&1", uid)
        unit_txt.append(f"## {title}\n" + p.stdout.decode(errors="replace").replace("\r", "") +
                        f"[exit code {p.returncode}]\n")
    with open(os.path.join(a.out, "unit-test-device.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(unit_txt))
    m["unit_test_runs"] = [{"title": t, "uid": u} for t, u, _ in UNIT_RUNS]
    m["binary"]["bench_sha256_device_at_end"] = dev.sha(BENCH)
    hal["end"] = dev.text(f"pidof {HAL}").strip()
    m["hal_pids"] = hal
    klog1 = dev.text("dmesg", "root").splitlines()
    seen = set(klog0)  # the whole pre-session buffer: only lines logged during the session count as new
    new = [ln for ln in klog1 if ln not in seen]
    m["kernel_log"] = classify_kernel_log(new)
    crash1 = dev.text("logcat -b crash -d").splitlines()
    m["crash_buffer"] = {"lines_before": len(crash0), "lines_after": len(crash1),
                         "new_lines": max(0, len(crash1) - len(crash0))}
    m["leftover_processes"] = dev.text(f"pidof {BENCH} {UNIT}", "root").strip()
    dev.sh(f"rm -rf {D}", "root")
    m["cleanup"] = {"removed": D, "ls_after": dev.text(f"ls -d {D} 2>&1").strip()}
    m["tmp_after"] = listing_digest(dev.text("ls /data/local/tmp", "root").split())
    m["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(a.out, "session.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, sort_keys=True)
        f.write("\n")
    fcntl.flock(lock, fcntl.LOCK_UN)
    bad = [r["file"] for r in runs if r["exit_code"] != r["expected_exit_code"]]
    shas = {r["binary_sha256"] for r in runs} | {m["binary"]["bench_sha256_device"],
                                                 m["binary"]["bench_sha256_device_at_end"], host_bench_sha}
    print(json.dumps({"unexpected_exit": bad, "distinct_bench_sha256": sorted(shas)}))
    return 0 if not bad and len(shas) == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
