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
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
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
HAL_SNAPSHOT_KEYS = ("before", "before_dmabuf_guard", "after_dmabuf_guard", "end")
HAL_PIDS_RE = re.compile(r"^[1-9][0-9]*(?: [1-9][0-9]*)*$")
LOGCAT_TS_RE = re.compile(r"^\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}$")
LOGCAT_HEADER_RE = re.compile(r"^-{5,}\s+beginning of\b")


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


def parse_hal_pids(raw: object) -> tuple[int, ...] | None:
    """Parse a space-separated list of one or more positive integer PIDs."""
    if not isinstance(raw, str) or not HAL_PIDS_RE.fullmatch(raw):
        return None
    pids = tuple(int(tok) for tok in raw.split(" "))
    return pids if pids and all(pid > 0 for pid in pids) else None


def normalize_logcat_timestamp(raw: str) -> str:
    """Normalize device date '+%m-%d %H:%M:%S.%N' output to Android logcat -T MM-DD HH:MM:SS.mmm."""
    s = raw.strip()
    m = re.fullmatch(r"(\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.(\d{3})\d*", s)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    m2 = re.fullmatch(r"(\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.%[0-9]*N)?", s)
    if m2:
        return f"{m2.group(1)}.000"
    raise RuntimeError(f"unexpected device date output for logcat cursor: {raw!r}")


def filter_crash_log_lines(lines: list[str]) -> list[str]:
    """Drop blank lines and '--------- beginning of ...' logcat section headers."""
    return [ln for ln in lines if ln.strip() and not LOGCAT_HEADER_RE.match(ln)]


def health_gate(hal: dict, kernel_log: dict, crash_buffer: dict, hal_exit_codes: dict | None = None) -> dict:
    """Clean-session gate: no new kernel faults, no new crash entries, valid unchanged HAL pids."""
    faults = len(kernel_log.get("subsystem_fault_lines") or []) + len(kernel_log.get("generic_kernel_fault_lines") or [])
    crashes = int((crash_buffer or {}).get("new_lines") or 0)
    parsed: list[tuple[int, ...]] = []
    hal_ok = isinstance(hal, dict)
    if hal_ok:
        for k in HAL_SNAPSHOT_KEYS:
            if k not in hal:
                hal_ok = False
                break
            if hal_exit_codes is not None and hal_exit_codes.get(k) != 0:
                hal_ok = False
                break
            pids = parse_hal_pids(hal[k])
            if pids is None:
                hal_ok = False
                break
            parsed.append(tuple(sorted(pids)))
    unchanged = hal_ok and len(parsed) == len(HAL_SNAPSHOT_KEYS) and all(p == parsed[0] for p in parsed)
    return {"new_kernel_faults": faults, "new_crash_entries": crashes, "hal_pids_unchanged": unchanged}


def create_staging_dir(out_dir: str, explicit_staging: str | None = None) -> str:
    """Create a fresh staging directory outside out_dir so existing captures stay untouched until publish."""
    out_abs = os.path.abspath(out_dir)
    parent = os.path.dirname(out_abs) or "."
    os.makedirs(parent, exist_ok=True)
    if explicit_staging is not None:
        stage_abs = os.path.abspath(explicit_staging)
        if stage_abs == out_abs or os.path.commonpath([out_abs, stage_abs]) == out_abs:
            raise ValueError(f"--staging-dir {explicit_staging!r} must be outside --out {out_dir!r}")
        os.makedirs(os.path.dirname(stage_abs) or ".", exist_ok=True)
        os.makedirs(stage_abs, exist_ok=False)
        return stage_abs
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base = os.path.basename(out_abs) or "capture"
    return tempfile.mkdtemp(prefix=f".{base}.staging-{ts}-{os.getpid()}-", dir=parent)


def _write_staged_bytes(path: str, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def publish_staged_capture(stage_dir: str, out_dir: str, filenames: list[str]) -> None:
    """Atomically replace out_dir capture artifacts from stage_dir (session.json last), rolling back on error."""
    for name in filenames:
        src = os.path.join(stage_dir, name)
        if not os.path.isfile(src):
            raise RuntimeError(f"staged capture artifact missing before publish: {src}")
    os.makedirs(out_dir, exist_ok=True)
    out_abs = os.path.abspath(out_dir)
    parent = os.path.dirname(out_abs) or "."
    base = os.path.basename(out_abs) or "capture"
    backup_dir = tempfile.mkdtemp(prefix=f".{base}.backup-{os.getpid()}-", dir=parent)
    backed_up: set[str] = set()
    replaced: list[str] = []
    try:
        for name in filenames:
            dst = os.path.join(out_dir, name)
            if os.path.exists(dst):
                bak = os.path.join(backup_dir, name)
                try:
                    os.link(dst, bak)
                except OSError:
                    shutil.copy2(dst, bak)
                backed_up.add(name)
        ordered = [n for n in filenames if n != "session.json"]
        if "session.json" in filenames:
            ordered.append("session.json")
        for name in ordered:
            os.replace(os.path.join(stage_dir, name), os.path.join(out_dir, name))
            replaced.append(name)
    except Exception:
        for name in reversed(replaced):
            dst = os.path.join(out_dir, name)
            bak = os.path.join(backup_dir, name)
            try:
                if name in backed_up and os.path.exists(bak):
                    os.replace(bak, dst)
                elif os.path.exists(dst):
                    os.unlink(dst)
            except OSError:
                pass
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)
    shutil.rmtree(stage_dir, ignore_errors=True)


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


def validate_device_dir(raw: str) -> str:
    """Require an exclusive single-level session directory directly under /data/local/tmp."""
    if not isinstance(raw, str) or not raw.startswith("/") or re.search(r"\s", raw):
        raise ValueError(f"invalid --device-dir {raw!r}: must be an absolute path without whitespace")
    if ".." in raw.split("/"):
        raise ValueError(f"invalid --device-dir {raw!r}: '..' path segments are forbidden")
    norm = posixpath.normpath(raw)
    base = posixpath.basename(norm)
    if (posixpath.dirname(norm) != "/data/local/tmp" or not base or base.startswith((".", "-"))
            or not re.fullmatch(r"[A-Za-z0-9._-]+", base)):
        raise ValueError(f"invalid --device-dir {raw!r}: must name /data/local/tmp/<dir> ([A-Za-z0-9._-]+)")
    return norm


class Device:
    def __init__(self, serial: str, d: str):
        self.serial = serial
        self.d = d
        self.qd = shlex.quote(d)

    def adb(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        p = subprocess.run(["adb", "-s", self.serial, *args], capture_output=True, check=False)
        if check and p.returncode != 0:
            out = (p.stderr or p.stdout).decode(errors="replace").strip()
            raise RuntimeError(f"adb {args}: rc={p.returncode} {out}")
        return p

    def sh(self, cmd: str, uid: str = "shell", check: bool = False) -> subprocess.CompletedProcess:
        remote = cmd if uid == "shell" else "su -c " + shlex.quote(cmd)
        return self.adb("shell", remote, check=check)

    def text(self, cmd: str, uid: str = "shell", *, check: bool = True) -> str:
        return self.sh(cmd, uid, check=check).stdout.decode(errors="replace").replace("\r", "")

    def sha(self, name: str) -> str:
        out = self.text(f"sha256sum {self.qd}/{shlex.quote(name)}").split()
        if not out or not re.fullmatch(r"[0-9a-f]{64}", out[0]):
            raise RuntimeError(f"unexpected sha256sum output for {name}: {out!r}")
        return out[0]


def capture_hal_snapshot(dev: Device) -> tuple[str, int]:
    p = dev.sh(f"pidof {HAL}", check=False)
    raw = " ".join(p.stdout.decode(errors="replace").replace("\r", "").split())
    return raw, p.returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--staging-dir", default=None)
    ap.add_argument("--lock", default="/tmp/kodiak-pixel11-adb.lock")
    ap.add_argument("--device-dir", default="/data/local/tmp/fs59g6")
    a = ap.parse_args(argv[1:] if argv is not None else None)
    try:
        D = validate_device_dir(a.device_dir)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    bench, unit = os.path.join(a.build, BENCH), os.path.join(a.build, UNIT)
    host_bench_sha, host_unit_sha = sha256_file(bench), sha256_file(unit)
    lock = open(a.lock, "a")
    t_lock = time.time()
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        try:
            stage_dir = create_staging_dir(a.out, a.staging_dir)
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        dev = Device(a.serial, D)
        qd = dev.qd
        created_device_dir = False
        try:
            m: dict = {"schema": "freesched.proof.token_loop_session/v1",
                       "lock": {"path": a.lock, "mode": "fcntl.flock LOCK_EX",
                                "waited_s": round(time.time() - t_lock, 1)},
                       "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            prop = lambda k: dev.text(f"getprop {k}").strip()
            m["device"] = {"model": prop("ro.product.model"), "product": prop("ro.product.device"),
                           "android_release": prop("ro.build.version.release"),
                           "security_patch": prop("ro.build.version.security_patch"),
                           "soc_model": prop("ro.soc.model")}
            tmp_before = dev.text("ls /data/local/tmp", "root").split()
            if posixpath.basename(D) in tmp_before:
                raise RuntimeError(f"session dir already exists: {D}")
            m["tmp_before"] = listing_digest(tmp_before)
            hal: dict[str, str] = {}
            hal_rc: dict[str, int] = {}
            hal["before"], hal_rc["before"] = capture_hal_snapshot(dev)
            klog0 = dev.text("dmesg", "root").splitlines()
            crash_start_ts = normalize_logcat_timestamp(dev.text("date '+%m-%d %H:%M:%S.%N'"))
            crash_before_raw = dev.text(f"logcat -b crash -T {shlex.quote(crash_start_ts)} -d").splitlines()
            crash0 = filter_crash_log_lines(crash_before_raw)
            dev.sh(f"mkdir -- {qd}", check=True)
            created_device_dir = True
            dev.adb("push", bench, unit, D + "/")
            dev.sh(f"chmod 755 {qd}/{BENCH} {qd}/{UNIT}", check=True)
            m["binary"] = {"bench_sha256_host": host_bench_sha, "bench_sha256_device": dev.sha(BENCH),
                           "unit_test_sha256_host": host_unit_sha, "unit_test_sha256_device": dev.sha(UNIT)}
            runs = []
            for fname, uid, args, want, watch in RUNS:
                if fname.startswith("edgetpu-dmabuf"):
                    hal["before_dmabuf_guard"], hal_rc["before_dmabuf_guard"] = capture_hal_snapshot(dev)
                pre_sha = dev.sha(BENCH)
                cmd = f"cd {qd} && unset LD_LIBRARY_PATH && ./{BENCH} " + " ".join(shlex.quote(x) for x in args)
                if watch:
                    cmd = (f"inotifyd - /dev/iif:r > {qd}/iif-watch.txt 2>/dev/null & W=$!; sleep 0.5; ({cmd}); rc=$?; "
                           f"sleep 0.5; kill $W; exit $rc")
                t0 = time.time()
                p = dev.sh(cmd, uid)
                dt = time.time() - t0
                _write_staged_bytes(os.path.join(stage_dir, fname), p.stdout)
                run = {"file": fname, "uid": uid, "args": args, "exit_code": p.returncode, "expected_exit_code": want,
                       "binary_sha256": pre_sha, "stdout_sha256": hashlib.sha256(p.stdout).hexdigest(),
                       "wall_s": round(dt, 1)}
                if watch:
                    ev = [ln for ln in dev.text(f"cat {qd}/iif-watch.txt", "root").splitlines() if ln.strip()]
                    run["iif_dev_open_events"] = len(ev)
                    run["iif_dev_open_watch_expect"] = watch
                    dev.sh(f"rm -f -- {qd}/iif-watch.txt", "root", check=True)
                if fname.startswith("edgetpu-dmabuf"):
                    hal["after_dmabuf_guard"], hal_rc["after_dmabuf_guard"] = capture_hal_snapshot(dev)
                print(f"{fname}: rc={p.returncode} (want {want}) {dt:.1f}s", flush=True)
                runs.append(run)
            m["runs"] = runs
            unit_txt = []
            unit_runs = []
            for title, uid, env in UNIT_RUNS:
                pre_unit_sha = dev.sha(UNIT)
                p = dev.sh(f"cd {qd} && {env.format(D=qd)}./{UNIT} 2>&1", uid)
                out_s = p.stdout.decode(errors="replace").replace("\r", "")
                unit_txt.append(f"## {title}\n{out_s}[exit code {p.returncode}]\n")
                passed = p.returncode == 0 and "test_token_loop_riif: all checks passed" in out_s
                unit_runs.append({"title": title, "uid": uid, "exit_code": p.returncode, "expected_exit_code": 0,
                                  "all_checks_passed": passed, "binary_sha256": pre_unit_sha})
                print(f"unit ({title}): rc={p.returncode} pass={passed}", flush=True)
            _write_staged_bytes(os.path.join(stage_dir, "unit-test-device.txt"),
                                ("\n".join(unit_txt)).encode("utf-8"))
            m["unit_test_runs"] = unit_runs
            m["binary"]["bench_sha256_device_at_end"] = dev.sha(BENCH)
            hal["end"], hal_rc["end"] = capture_hal_snapshot(dev)
            m["hal_pids"] = hal
            m["hal_pid_exit_codes"] = hal_rc
            klog1 = dev.text("dmesg", "root").splitlines()
            seen = set(klog0)  # the whole pre-session buffer: only lines logged during the session count as new
            new = [ln for ln in klog1 if ln not in seen]
            m["kernel_log"] = {**classify_kernel_log(new), "before_exit_code": 0, "after_exit_code": 0}
            crash_after_raw = dev.text(f"logcat -b crash -T {shlex.quote(crash_start_ts)} -d").splitlines()
            crash1 = filter_crash_log_lines(crash_after_raw)
            crash_seen = set(crash0)
            new_crashes = [ln for ln in crash1 if ln not in crash_seen]
            m["crash_buffer"] = {"cursor_mode": "logcat_T", "start_timestamp": crash_start_ts,
                                 "lines_before": len(crash0), "lines_after": len(crash1),
                                 "new_lines": len(new_crashes), "new_entries_head": new_crashes[:20],
                                 "before_exit_code": 0, "after_exit_code": 0}
            m["leftover_processes"] = dev.text(f"pidof {BENCH} {UNIT}", "root", check=False).strip()
            if created_device_dir:
                dev.sh(f"rm -rf -- {qd}", "root", check=True)
                created_device_dir = False
            p_ls = dev.sh(f"ls -d -- {qd} 2>&1", check=False)
            if p_ls.returncode == 0:
                raise RuntimeError(f"cleanup failed: {D} still exists after rm -rf")
            m["cleanup"] = {"removed": D, "ls_after": p_ls.stdout.decode(errors="replace").replace("\r", "").strip()}
            m["tmp_after"] = listing_digest(dev.text("ls /data/local/tmp", "root").split())
            m["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            bad = [r["file"] for r in runs if r["exit_code"] != r["expected_exit_code"]]
            bad_unit = [u["title"] for u in unit_runs
                        if u["exit_code"] != u["expected_exit_code"] or not u["all_checks_passed"]]
            shas = {r["binary_sha256"] for r in runs} | {m["binary"]["bench_sha256_device"],
                                                         m["binary"]["bench_sha256_device_at_end"], host_bench_sha}
            unit_shas = {u["binary_sha256"] for u in unit_runs} | {m["binary"]["unit_test_sha256_device"],
                                                                   host_unit_sha}
            hg = health_gate(m["hal_pids"], m["kernel_log"], m["crash_buffer"], m["hal_pid_exit_codes"])
            m["health_gate"] = hg
            health_ok = (hg["new_kernel_faults"] == 0 and hg["new_crash_entries"] == 0
                         and hg["hal_pids_unchanged"] is True)
            overall_ok = (not bad and not bad_unit and len(shas) == 1 and len(unit_shas) == 1
                          and m["tmp_before"] == m["tmp_after"] and not m["leftover_processes"] and health_ok)
            m["overall_ok"] = overall_ok
            _write_staged_bytes(os.path.join(stage_dir, "session.json"),
                                (json.dumps(m, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            staged_files = [*[r["file"] for r in runs], "unit-test-device.txt", "session.json"]
            if overall_ok:
                publish_staged_capture(stage_dir, a.out, staged_files)
            else:
                print(f"CAPTURE FAILED: previous {a.out} preserved; failed staging retained at {stage_dir}",
                      file=sys.stderr)
            print(json.dumps({"unexpected_exit": bad, "failed_unit_tests": bad_unit,
                              "distinct_bench_sha256": sorted(shas), "health_gate": hg,
                              "overall_ok": overall_ok, "published": overall_ok,
                              "staging_dir": None if overall_ok else stage_dir}))
            return 0 if overall_ok else 1
        except RuntimeError as exc:
            print(f"ERROR: {exc} (failed staging retained at {stage_dir})", file=sys.stderr)
            return 1
        finally:
            if created_device_dir:
                dev.sh(f"rm -rf -- {qd}", "root", check=False)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    sys.exit(main())
