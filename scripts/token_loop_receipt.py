#!/usr/bin/env python3
"""Generate / verify the token-loop proof receipt from the checked-in raw files.

  token_loop_receipt.py write <proof dir>
      Regenerate every measured field of receipt.json and every
      <!-- GENERATED:<name> --> block of PROOF.md from the raw run outputs
      (*.json), session.json (capture manifest), unit-test-device.txt and
      host-verification.json.
  token_loop_receipt.py check <proof dir>
      Fail unless receipt.json and PROOF.md are exactly what `write` produces,
      and:
        * every raw file's SHA-256 equals its session.json stdout_sha256;
        * every run used ONE bench binary (per-run device SHA-256, push-time
          device SHA-256, end-of-session SHA-256 and host SHA-256 identical);
        * every run's exit code equals its expected exit code;
        * hand-written prose (PROOF.md outside generated blocks, receipt.json
          narrative keys) carries no measured value: no decimal number, ratio,
          percentage, SHA-256 or >= 3-digit integer except the allowlist.
  token_loop_receipt.py host-verify <proof dir> --host-build D --a64-ob D --a64-noob D --ndk D [--asan-build D]
      Run the host checks (ctest without this reconciliation test, ASan/UBSan
      token-loop ctest, clean-room audit, arm64 compile matrix) and record them
      in host-verification.json.

Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile

ARMS = ("host_staged", "sync_file_poll", "r_iif")
SWEEP = (512, 1024, 2048)
# Filename -> (layers, tokens, d_model) configured for that capture.
FILE_DIMS = {
    "smoke-L4-T8-d512.json": (4, 8, 512),
    "bench-L12-T64-d512.json": (12, 64, 512),
    "bench-L12-T64-d1024.json": (12, 64, 1024),
    "bench-L12-T64-d2048.json": (12, 64, 2048),
    "w8a16-cpu-tpu-L12-T16-d512.json": (12, 16, 512),
}
GEN_KEYS = ("device", "binary", "runs", "iif_probe", "nnapi", "vk_shared_tensor_ownership", "iova_pool",
            "executor_state", "iif_requirement", "arms_max_abs_diff", "all_pass", "min_cos_gate", "results",
            "supplementary_runs", "iif_open_watch", "health", "on_device_unit_test", "host_verification",
            "sync_fd_handoff_check", "observed_failures")
# What each run must show; expectations are structural (no measured values).
EXPECT = {
    "smoke-L4-T8-d512.json": "PASS: live smoke of the sweep binary (all three arms, --require-iif).",
    "bench-L12-T64-d512.json": "PASS: sweep, d = 512.",
    "bench-L12-T64-d1024.json": "PASS: sweep, d = 1024.",
    "bench-L12-T64-d2048.json": "PASS: sweep, d = 2048.",
    "w8a16-cpu-tpu-L12-T16-d512.json":
        "PASS: W8A16 with the CPU-emulated TPU. Only the GPU -> CPU hop has an asynchronous producer (Vulkan) "
        "fence: both fenced arms report fence_handoffs_per_tok = L and synchronous_cpu_hops_per_tok = L; every arm "
        "counts 2L host copies. sync_file_poll waits through FdWaiter (L cross-thread wakeups/tok on both the CPU "
        "and synchronous libopenbuenos W8A16 backends; libopenbuenos reports synchronous_tpu_hops_per_tok = L). "
        "r_iif skips poll when g2t == -1.",
    "neg-swfallback-require-iif-L4-T8-d512.json":
        "FAIL (exit 1): software IIF fallback with 0 kernel IIF fences must not satisfy --require-iif.",
    "nobridge-ungated-L4-T8-d512.json":
        "PASS without --require-iif: raw kernel /dev/iif works but the bridge request fails (bridge_dma_ok = "
        "false), so the NNAPI r_iif arm runs the ungated sync-fence chain (gpu_gate = false, 0 IIF fences).",
    "neg-nobridge-require-iif-L4-T8-d512.json":
        "FAIL (exit 1): the ungated chain records 0 IIF fences, so --require-iif rejects it.",
    "edgetpu-dmabuf-fenced-blocked-L4-T8-d512.json":
        "PASS: google-edgetpu x dmabuf_fd x fenced execution is refused before dispatch; both fenced arms are "
        "skipped (nnapi_fenced_dmabuf_unavailable_on_edgetpu), exec_start_calls = 0, host_staged passes and the "
        "EdgeTPU HAL pids are unchanged.",
    "iif-probe-only.json": "/dev/iif usable and the FS_IIF_FENCE_BRIDGE_DMA bridge signals (bridge_dma_ok = true); "
                           "the open watch sees the probe open the node.",
    "iif-probe-only-hostile-dev.json":
        "Strict JSON: the caller-supplied path with a quote and a backslash decodes to exactly the argument; ENOENT.",
    "smoke-shell-uid-L4-T8-d512.json":
        "PASS as uid shell: real sync_files answer SYNC_IOC_FILE_INFO, so the status-checked sync_file_poll arm "
        "passes; /dev/iif is EACCES, so r_iif runs ungated.",
    "mock-root-L4-T8-d512.json":
        "PASS as root: --mock uses only the software fence backend; the IIF node is never opened (dev_open_calls = "
        "0, probe not run, 0 inotify open events on /dev/iif).",
    "mock-root-fault-recovery-L4-T8-d512.json":
        "FAIL (exit 1) by design: an injected GPU fence failure leaves the sync_file_poll mid slot INFLIGHT; the "
        "executor drains and retires it (recovery = drained_retired) and r_iif then runs and passes; 0 IIF opens.",
    "mock-root-fault-tainted-L4-T8-d512.json":
        "FAIL (exit 1) by design: the same failure with a drain that cannot prove the device idle taints the "
        "executor; r_iif is skipped (executor_tainted) before it runs; 0 IIF opens.",
}
ARM_KEYS = ("ran", "pass", "skip_reason", "error", "recovery", "tok_per_s", "cos", "fence_handoffs_per_tok",
            "synchronous_cpu_hops_per_tok", "synchronous_tpu_hops_per_tok", "iif_fences_per_tok",
            "sync_files_exported_per_tok",
            "sync_files_imported_per_tok", "userspace_fence_polls_per_tok", "userspace_wakeups_per_tok",
            "inter_ip_host_copies_per_tok", "nnapi_event_checks_per_tok", "tpu_hw_us_per_tok",
            "nnapi_sync_call_us_per_tok")
# Prose allowlist (never measurements): model sizes / limits, the year, the NDK version, the min-cos gates,
# "SHA-256", the U+2212 code point and the literal malformed CLI value "12x".
PROSE_ALLOW = {"512", "1024", "1536", "2048", "4096", "2026", "27.3", "0.995", "0.9999", "256", "2212", "12x"}
GEN_RE = re.compile(r"<!-- GENERATED:([a-z_0-9]+) -->\n(.*?)<!-- /GENERATED:\1 -->\n", re.S)
NUM_RE = re.compile(r"(?<![\w.])(\d+\.\d+|\d+(?:\.\d+)?x\b|\d+(?:\.\d+)?%|[0-9a-f]{64}|\d{3,})(?![\w.])")
HAL_SNAPSHOT_KEYS = ("before", "before_dmabuf_guard", "after_dmabuf_guard", "end")
HAL_PIDS_RE = re.compile(r"^[1-9][0-9]*(?: [1-9][0-9]*)*$")
LOGCAT_TS_RE = re.compile(r"^\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}$")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def j(v):
    """Exact JSON spelling of a raw value (floats round-trip)."""
    return "null" if v is None else json.dumps(v)


def arm(doc, name):
    return next(a for a in doc["arms"] if a["arm"] == name)


def _check_plain_filename(fname: str, where: str) -> None:
    if not isinstance(fname, str) or os.path.basename(fname) != fname or fname in ("", ".", "..", "session.json"):
        raise ValueError(f"{where}: invalid raw filename {fname!r}")


def parse_unit_test_sections(unit_text: str) -> list[dict]:
    sections = []
    for block in unit_text.split("## ")[1:]:
        title, _, body = block.partition("\n")
        m = re.search(r"\[exit code (-?\d+)\]", body)
        sections.append({"title": title.strip(), "exit_code": int(m.group(1)) if m else None,
                         "all_checks_passed": "test_token_loop_riif: all checks passed" in body})
    return sections


class Packet:
    def __init__(self, d, *, require_host: bool = True):
        self.d = d
        self.session = _load(os.path.join(d, "session.json"))
        for r in self.session["runs"]:
            _check_plain_filename(r["file"], "session.json")
        self.raw = {r["file"]: _load(os.path.join(d, r["file"])) for r in self.session["runs"]}
        host_path = os.path.join(d, "host-verification.json")
        if require_host or os.path.isfile(host_path):
            self.host = _load(host_path)
        else:
            self.host = None
        with open(os.path.join(d, "unit-test-device.txt"), encoding="utf-8") as f:
            self.unit = f.read()
        self.bench = {d_: self.raw[f"bench-L12-T64-d{d_}.json"] for d_ in SWEEP}
        # Failures seen in archived sessions are kept, hash-verified and reported, never dropped.
        self.failures = []
        fdir = os.path.join(d, "observed-failures")
        for sub in sorted(os.listdir(fdir)) if os.path.isdir(fdir) else []:
            sdir = os.path.join(fdir, sub)
            if not os.path.isdir(sdir):
                raise ValueError(f"observed-failures/{sub}: expected an archived session directory")
            sp = os.path.join(sdir, "session.json")
            if not os.path.isfile(sp):
                raise ValueError(f"observed-failures/{sub}: missing session.json")
            sess = _load(sp)
            sess_shas = {x["binary_sha256"] for x in sess["runs"]} | {
                sess["binary"][k] for k in ("bench_sha256_host", "bench_sha256_device", "bench_sha256_device_at_end")
            }
            if len(sess_shas) != 1:
                raise ValueError(f"observed-failures/{sub}: bench binaries differ across runs: {sorted(sess_shas)}")
            listed_sub = set()
            for r in sess["runs"]:
                _check_plain_filename(r["file"], f"observed-failures/{sub}/session.json")
                listed_sub.add(r["file"])
                unexpected = (r["exit_code"] != r["expected_exit_code"]
                              or (r["expected_exit_code"] == 0 and r.get("pass") is False))
                path = os.path.join(sdir, r["file"])
                exists = os.path.isfile(path)
                if unexpected and not exists:
                    raise ValueError(f"observed-failures/{sub}/{r['file']}: missing raw output for unexpected exit "
                                     f"({r['exit_code']} != expected {r['expected_exit_code']})")
                if exists:
                    if _sha(path) != r["stdout_sha256"]:
                        raise ValueError(
                            f"observed-failures/{sub}/{r['file']}: SHA-256 differs from its session manifest")
                    byte_count = os.path.getsize(path)
                    doc = None
                    json_parsed = False
                    parse_error = None
                    try:
                        parsed = _load(path)
                        if isinstance(parsed, dict):
                            doc = parsed
                            json_parsed = True
                        else:
                            parse_error = f"expected JSON object, got {type(parsed).__name__}"
                    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                        parse_error = str(exc)
                    if unexpected or not json_parsed or (r["expected_exit_code"] == 0 and doc.get("pass") is False):
                        meta = {"json_parsed": json_parsed, "byte_count": byte_count, "parse_error": parse_error}
                        self.failures.append((sub, sess, r, path, doc, meta))
            for fn in sorted(os.listdir(sdir)):
                if fn != "session.json" and fn not in listed_sub:
                    raise ValueError(f"observed-failures/{sub}/{fn}: raw file not listed in archived session.json")

    def run(self, fname):
        return next(r for r in self.session["runs"] if r["file"] == fname)

    # ------------------------------------------------------------------ receipt
    def generated(self):
        s, b512 = self.session, self.bench[512]
        g = {}
        g["device"] = {**s["device"], "gpu": b512["gpu"], "tpu_nnapi_device": b512["nnapi"]["device"],
                       "iif_dev": self.raw["iif-probe-only.json"]["dev"], "iif_backend": b512["iif"]["backend"],
                       "iif_signaler_ip": b512["iif"]["signaler_ip"]}
        b = s["binary"]
        g["binary"] = {"sha256": b["bench_sha256_host"], "unit_test_sha256": b["unit_test_sha256_host"],
                       "bench_sha256_device_after_push": b["bench_sha256_device"],
                       "bench_sha256_device_at_end": b["bench_sha256_device_at_end"],
                       "unit_test_sha256_device": b["unit_test_sha256_device"],
                       "distinct_bench_sha256_across_runs": sorted({r["binary_sha256"] for r in s["runs"]})}
        g["runs"] = s["runs"]
        g["iif_probe"] = self.raw["iif-probe-only.json"]
        g["nnapi"] = {str(k): v["nnapi"] for k, v in self.bench.items()}
        g["vk_shared_tensor_ownership"] = {str(k): v["vk_shared_tensor_ownership"] for k, v in self.bench.items()}
        g["iova_pool"] = {str(k): v["iova_pool"] for k, v in self.bench.items()}
        g["executor_state"] = {str(k): v["executor_state"] for k, v in self.bench.items()}
        g["iif_requirement"] = {str(k): {x: v["iif"][x] for x in ("backend", "signal_path", "gpu_gate",
                                                                   "bridge_dma_ok", "require_iif",
                                                                   "requirement_met", "dev_open_calls")}
                                for k, v in self.bench.items()}
        g["arms_max_abs_diff"] = {str(k): v["arms_max_abs_diff"] for k, v in self.bench.items()}
        g["all_pass"] = all(v["pass"] for v in self.bench.values())
        g["min_cos_gate"] = sorted({v["min_cos"] for v in self.bench.values()})
        g["sync_fd_handoff_check"] = sorted({v["sync_fd_handoff_check"] for v in self.bench.values()})
        g["results"] = [{"d_model": k, "layers": v["layers"], "tokens": v["tokens"], "warmup": v["warmup"],
                         **{x: y for x, y in a.items()}} for k, v in self.bench.items() for a in v["arms"]]
        sup = []
        for r in s["runs"]:
            f = r["file"]
            if f.startswith("bench-L12"):
                continue
            doc = self.raw[f]
            obs = {"uid": r["uid"], "exit_code": r["exit_code"], "expected_exit_code": r["expected_exit_code"]}
            if "arms" in doc:
                obs.update({"pass": doc["pass"], "mode": doc["mode"], "executor": doc["executor"],
                            "tpu_backend": doc["tpu_backend"], "layers": doc["layers"], "tokens": doc["tokens"],
                            "d_model": doc["d_model"], "iif": {k: v for k, v in doc["iif"].items() if k != "probe"},
                            "iif_probe": {k: doc["iif"]["probe"][k] for k in ("probed", "usable", "bridge_dma_ok",
                                                                               "bridge_errno", "reason")},
                            "nnapi": {k: doc["nnapi"][k] for k in ("shared_mem", "fenced_dmabuf_policy",
                                                                    "exec_start_calls", "fenced_dmabuf_refusals")},
                            "iova_observation_scope": doc["iova_pool"]["iova_observation_scope"],
                            "vk_shared_tensor_ownership": doc["vk_shared_tensor_ownership"],
                            "executor_state": doc["executor_state"], "arms_max_abs_diff": doc["arms_max_abs_diff"],
                            "arms": {a["arm"]: {k: a[k] for k in ARM_KEYS if k in a} for a in doc["arms"]}})
            else:
                obs.update({"probe": doc})
            if "iif_dev_open_events" in r:
                obs["iif_dev_open_events"] = r["iif_dev_open_events"]
            sup.append({"file": f, "args": r["args"], "expected": EXPECT[f], "observed": obs})
        g["supplementary_runs"] = sup
        g["iif_open_watch"] = {r["file"]: {"events": r["iif_dev_open_events"], "expect": r["iif_dev_open_watch_expect"]}
                               for r in s["runs"] if "iif_dev_open_events" in r}
        kl = s["kernel_log"]
        g["health"] = {"hal_pids": s["hal_pids"], "hal_pid_exit_codes": s.get("hal_pid_exit_codes"),
                       "kernel_log_new_lines": kl["new_lines"],
                       "kernel_log_selinux_avc_denials": kl["selinux_avc_denials"],
                       "kernel_log_subsystem_fault_lines": kl["subsystem_fault_lines"],
                       "kernel_log_generic_fault_lines": kl["generic_kernel_fault_lines"],
                       "kernel_log_subsystem_info_lines": kl["subsystem_info_line_count"],
                       "crash_buffer": s["crash_buffer"], "leftover_processes": s["leftover_processes"],
                       "cleanup": s["cleanup"], "tmp_entries_before": s["tmp_before"]["count"],
                       "tmp_unchanged": s["tmp_before"] == s["tmp_after"], "lock": s["lock"],
                       "started_utc": s["started_utc"], "finished_utc": s["finished_utc"]}
        sections = parse_unit_test_sections(self.unit)
        g["on_device_unit_test"] = {"transcript": "unit-test-device.txt", "sections": sections}
        g["host_verification"] = self.host
        obs_failures = []
        for sub, sess, r, path, doc, meta in self.failures:
            entry = {
                "dir": f"observed-failures/{sub}",
                "file": r["file"],
                "session_started_utc": sess["started_utc"],
                "args": r["args"],
                "uid": r["uid"],
                "exit_code": r["exit_code"],
                "expected_exit_code": r["expected_exit_code"],
                "binary_sha256": r["binary_sha256"],
                "stdout_sha256": r["stdout_sha256"],
                "session_unexpected_exits": [x["file"] for x in sess["runs"]
                                             if x["exit_code"] != x["expected_exit_code"]],
                "json_parsed": meta["json_parsed"],
            }
            if meta["json_parsed"] and isinstance(doc, dict) and "arms" in doc:
                entry["pass"] = doc.get("pass")
                entry["executor_state"] = doc.get("executor_state")
                entry["arms"] = {
                    a["arm"]: {k: a[k] for k in ("ran", "pass", "cos", "cos_min_tok", "max_abs_err", "error")
                               if k in a}
                    for a in doc["arms"]
                }
            else:
                entry["stdout_bytes"] = meta["byte_count"]
                entry["json_parse_error"] = meta["parse_error"] or "missing arms array"
                entry["pass"] = False
                entry["executor_state"] = None
                entry["arms"] = {}
            obs_failures.append(entry)
        g["observed_failures"] = obs_failures
        return g

    # ------------------------------------------------------------------ PROOF.md blocks
    def blocks(self, *, include_host: bool = True):
        s, g = self.session, self.generated()
        out = {}
        bn = g["binary"]
        out["binary"] = (
            f"- Bench binary SHA-256 `{bn['sha256']}` (host build tree, after streaming to device, before every one of the "
            f"{len(s['runs'])} runs and at the end of the session: {len(bn['distinct_bench_sha256_across_runs'])} "
            f"distinct value). Unit test SHA-256 `{bn['unit_test_sha256']}`.\n"
            f"- Device: {s['device']['model']} (`{s['device']['product']}`, {s['device']['soc_model']}), Android "
            f"{s['device']['android_release']}, security patch {s['device']['security_patch']}. Session "
            f"{s['started_utc']} -> {s['finished_utc']} under `{s['lock']['mode']}` on `{s['lock']['path']}`.\n")
        out["repro"] = repro_command_block(self.run("bench-L12-T64-d512.json")["args"])
        rows = ["| d | arm | tok/s | ms/tok p50 | ms/tok p99 | vol. ctx-sw/tok | userspace polls/tok | "
                "cross-thread wakeups/tok | host copies/tok | IIF fences/tok | imported sync_files/tok | "
                "NNAPI event checks/tok | cos | GPU J/tok | EdgeTPU J/tok | VSYS J/tok |",
                ("| ---: | --- | " + "---: | " * 14).rstrip()]
        trows = ["| d | arm | `host_wait_us_per_tok` | `dispatch_submit_us_per_tok` | `nnapi_start_block_us_per_tok` | "
                 "`nnapi_dep_event_create_us_per_tok` | `pipelined_chain_us_per_tok` |",
                 "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
        for d_, doc in self.bench.items():
            for a in doc["arms"]:
                rows.append(f"| {d_} | `{a['arm']}` | " + " | ".join(j(a[k]) for k in (
                    "tok_per_s", "ms_per_tok_p50", "ms_per_tok_p99", "voluntary_ctxt_switches_per_tok",
                    "userspace_fence_polls_per_tok", "userspace_wakeups_per_tok", "inter_ip_host_copies_per_tok",
                    "iif_fences_per_tok", "sync_files_imported_per_tok", "nnapi_event_checks_per_tok", "cos",
                    "j_per_tok_gpu", "j_per_tok_tpu", "j_per_tok_vsys")) + " |")
                trows.append(f"| {d_} | `{a['arm']}` | " + " | ".join(j(a[k]) for k in (
                    "host_wait_us_per_tok", "dispatch_submit_us_per_tok", "nnapi_start_block_us_per_tok",
                    "nnapi_dep_event_create_us_per_tok", "pipelined_chain_us_per_tok")) + " |")
        out["results"] = "\n".join(rows) + "\n"
        out["timing"] = "\n".join(trows) + "\n"
        facts = []
        for d_, doc in self.bench.items():
            facts.append(f"- d = {d_}: top-level `pass` = {j(doc['pass'])}, `arms_max_abs_diff` = "
                         f"{j(doc['arms_max_abs_diff'])}, `hot_loop_map_count` = {doc['iova_pool']['hot_loop_map_count']}"
                         f", `hot_loop_unmap_count` = {doc['iova_pool']['hot_loop_unmap_count']}, `total_submissions` = "
                         f"`completed_drains` = {doc['iova_pool']['total_submissions']} / "
                         f"{doc['iova_pool']['completed_drains']}, IIF `{doc['iif']['backend']}` (`gpu_gate` = "
                         f"{j(doc['iif']['gpu_gate'])}, `bridge_dma_ok` = {j(doc['iif']['bridge_dma_ok'])}, "
                         f"`requirement_met` = {j(doc['iif']['requirement_met'])}), ownership barriers recorded = "
                         f"{doc['vk_shared_tensor_ownership']['release_acquire_barriers_recorded']} "
                         f"(`{doc['vk_shared_tensor_ownership']['queue_family']}`), `executor_state.failure_recoveries` "
                         f"= {doc['executor_state']['failure_recoveries']}.")
        out["sweep_facts"] = "\n".join(facts) + "\n"
        obs = []
        for d_, doc in self.bench.items():
            hs, sf, ri = (arm(doc, x) for x in ARMS)
            obs.append(f"- d = {d_}: `r_iif` / `host_staged` throughput = {ri['tok_per_s'] / hs['tok_per_s']:.2f}x, "
                       f"`r_iif` / `sync_file_poll` = {ri['tok_per_s'] / sf['tok_per_s']:.2f}x; `r_iif` VSYS J/tok vs. "
                       f"`host_staged` = {100.0 * (ri['j_per_tok_vsys'] / hs['j_per_tok_vsys'] - 1.0):+.1f}%; "
                       f"host wait `r_iif` {ri['host_wait_us_per_tok'] / 1e3:.1f} ms vs. `sync_file_poll` "
                       f"{sf['host_wait_us_per_tok'] / 1e3:.1f} ms per token.")
        out["observations"] = "\n".join(obs) + "\n"
        sup = ["| file | uid | exit (expected) | top-level pass | arms (ran / pass / skip) | key observation |",
               "| --- | --- | --- | --- | --- | --- |"]
        for r in s["runs"]:
            f = r["file"]
            if f.startswith("bench-L12"):
                continue
            doc = self.raw[f]
            if "arms" in doc:
                arms_s = ", ".join(f"`{a['arm']}` " + ("ran/" + ("pass" if a["pass"] else "FAIL") if a["ran"]
                                                       else "skip: " + a.get("skip_reason", ""))
                                   for a in doc["arms"])
                key = (f"iif `{doc['iif']['backend']}` / `{doc['iif']['signal_path']}`, requirement_met "
                       f"{j(doc['iif']['requirement_met'])}, dev_open_calls {doc['iif']['dev_open_calls']}, "
                       f"exec_start_calls {doc['nnapi']['exec_start_calls']}, recoveries "
                       f"{doc['executor_state']['failure_recoveries']}, tainted {j(doc['executor_state']['tainted'])}")
                top = j(doc["pass"])
            else:
                arms_s, top = "-", "-"
                key = (f"dev {j(doc['dev'])}, usable {j(doc['usable'])}, bridge_dma_ok {j(doc['bridge_dma_ok'])}, "
                       f"reason {j(doc['reason'])}")
            if "iif_dev_open_events" in r:
                key += f"; inotify /dev/iif open events {r['iif_dev_open_events']}"
            sup.append(f"| `{f}` | {r['uid']} | {r['exit_code']} ({r['expected_exit_code']}) | {top} | {arms_s} | "
                       f"{key} |")
        out["supplementary"] = "\n".join(sup) + "\n"
        w = self.raw["w8a16-cpu-tpu-L12-T16-d512.json"]
        wr = ["| arm | tok/s | fence handoffs/tok | synchronous CPU hops/tok | polls/tok | wakeups/tok | "
              "SYNC_FD exports/tok | IIF fences/tok | host copies/tok | cos |", ("| --- | " + "---: | " * 9).rstrip()]
        for a in w["arms"]:
            wr.append(f"| `{a['arm']}` | " + " | ".join(j(a[k]) for k in (
                "tok_per_s", "fence_handoffs_per_tok", "synchronous_cpu_hops_per_tok", "userspace_fence_polls_per_tok",
                "userspace_wakeups_per_tok", "sync_files_exported_per_tok", "iif_fences_per_tok",
                "inter_ip_host_copies_per_tok", "cos")) + " |")
        out["w8a16"] = "\n".join(wr) + "\n"
        rec = []
        for f in ("mock-root-fault-recovery-L4-T8-d512.json", "mock-root-fault-tainted-L4-T8-d512.json"):
            doc, r = self.raw[f], self.run(f)
            st = doc["executor_state"]
            rec.append(f"- `{f}` (exit {r['exit_code']}): " + "; ".join(
                f"`{a['arm']}` " + (("ran, pass = " + j(a["pass"])) if a["ran"] else
                                    (f"not run ({a.get('skip_reason')})" +
                                     (f", recovery = `{a['recovery']}`" if "recovery" in a else "")))
                for a in doc["arms"] if a.get("skip_reason") != "not_selected") +
                f"; `executor_state` = {j(st)}.")
        out["recovery"] = "\n".join(rec) + "\n"
        watch = [f"- `{f}`: {v['events']} open event(s) (expected {v['expect']})" for f, v in g["iif_open_watch"].items()]
        m = self.raw["mock-root-L4-T8-d512.json"]
        watch.append(f"- `mock-root-L4-T8-d512.json`: `iif.backend` = {j(m['iif']['backend'])}, `dev_open_calls` = "
                     f"{m['iif']['dev_open_calls']}, `probe.probed` = {j(m['iif']['probe']['probed'])}, "
                     f"`probe.reason` = {j(m['iif']['probe']['reason'])}; live sweep runs report `dev_open_calls` = "
                     f"{self.bench[512]['iif']['dev_open_calls']} (probe + kept device fd).")
        out["mock_iif"] = "\n".join(watch) + "\n"
        h = g["health"]
        dm = self.raw["edgetpu-dmabuf-fenced-blocked-L4-T8-d512.json"]
        out["health"] = (
            f"- NNAPI EdgeTPU HAL pids: before `{h['hal_pids']['before']}`, before the DMA-BUF guard run "
            f"`{h['hal_pids']['before_dmabuf_guard']}`, after it `{h['hal_pids']['after_dmabuf_guard']}`, at the end "
            f"`{h['hal_pids']['end']}`. DMA-BUF guard run: `shared_mem` = {j(dm['nnapi']['shared_mem'])}, "
            f"`fenced_dmabuf_policy` = {j(dm['nnapi']['fenced_dmabuf_policy'])}, `exec_start_calls` = "
            f"{dm['nnapi']['exec_start_calls']}.\n"
            f"- Kernel log ({h['kernel_log_new_lines']} new lines, every line classified): GPU / EdgeTPU / IIF / DMA-BUF "
            f"fault or error lines: {len(h['kernel_log_subsystem_fault_lines'])}; generic kernel fault lines: "
            f"{len(h['kernel_log_generic_fault_lines'])}; other subsystem lines (e.g. EdgeTPU power up/down): "
            f"{h['kernel_log_subsystem_info_lines']}; SELinux denials: "
            + (", ".join(f"`{k}` x{v}" for k, v in sorted(h["kernel_log_selinux_avc_denials"].items())) or "none")
            + (f". Crash buffer (since `{h['crash_buffer']['start_timestamp']}`): "
               f"{h['crash_buffer']['new_lines']} new entries.\n"
               if h["crash_buffer"].get("start_timestamp")
               else f". Crash buffer: {h['crash_buffer']['new_lines']} new lines.\n")
            + f"- Leftover bench/test processes: {j(h['leftover_processes'])}. Session directory "
            f"`{h['cleanup']['removed']}` removed (`{h['cleanup']['ls_after']}`)"
            + (f"; root execution directory `{h['cleanup']['root_removed']}` removed "
               f"(`{h['cleanup']['root_ls_after']}`)"
               if h["cleanup"].get("root_removed") else "")
            + f"; the {h['tmp_entries_before']} pre-existing `/data/local/tmp` entries are unchanged: "
            f"{j(h['tmp_unchanged'])}.\n")
        ut = [f"- {x['title']}: exit {x['exit_code']}, all checks passed = {j(x['all_checks_passed'])}"
              for x in g["on_device_unit_test"]["sections"]]
        out["unit"] = "\n".join(ut) + "\n"
        if include_host:
            hv = self.host
            hr = ["| Check | Result |", "| --- | --- |"]
            for item in hv["checks"]:
                hr.append(f"| {item['check']} | {item['result']} |")
            out["host"] = "\n".join(hr) + "\n"
        fl = []
        for f in g["observed_failures"]:
            same = "same " if f["binary_sha256"] == bn["sha256"] else "archived "
            if f.get("json_parsed", True) and f.get("arms"):
                arms_s = "; ".join(f"`{k}` pass = {j(v['pass'])}, cos = {j(v.get('cos'))}, cos_min_tok = "
                                   f"{j(v.get('cos_min_tok'))}, max_abs_err = {j(v.get('max_abs_err'))}"
                                   for k, v in f["arms"].items())
                detail = f"{arms_s}; `executor_state` = {j(f['executor_state'])}"
            else:
                detail = (f"no valid JSON (`json_parsed` = false, `stdout_bytes` = {f.get('stdout_bytes', 0)}, "
                          f"`json_parse_error` = {j(f.get('json_parse_error'))})")
            fl.append(f"- `{f['dir']}/{f['file']}` (session {f['session_started_utc']}, {same}bench SHA-256 "
                      f"`{f['binary_sha256']}`, exit {f['exit_code']}, expected {f['expected_exit_code']}; unexpected "
                      f"exits in that session: {', '.join(f'`{x}`' for x in f['session_unexpected_exits'])}): "
                      f"{detail}.")
        out["observed_failures"] = ("\n".join(fl) if fl else "- none") + "\n"
        return out


def repro_command_block(args: list) -> str:
    """Sweep reproduction command. `--tpu-backend nnapi` is an explicit request, not a fallback."""
    if not _has_cli_flag_value(args, "--tpu-backend", "nnapi"):
        raise ValueError(f"sweep reproduction command must explicitly request --tpu-backend nnapi (got {args!r})")
    shown: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--d" and i + 1 < len(args):
            shown.extend(["--d", "<d>"])
            i += 2
            continue
        shown.append(str(args[i]))
        i += 1
    body = "unset LD_LIBRARY_PATH; volcanic_tpu_token_loop_bench " + " ".join(shown)
    return (
        "- Command (per `d`): `" + body + "`.\n"
        "- Build/backend: `--tpu-backend nnapi` was explicitly requested (not an automatic fallback).\n"
    )


def dimension_errors(fname: str, doc: object) -> list[str]:
    """Reported layers/tokens/d_model must match the dimensions encoded in the filename."""
    want = FILE_DIMS.get(fname)
    if want is None:
        return []
    if not isinstance(doc, dict):
        return [f"{fname}: missing JSON object for dimension check"]
    layers, tokens, d_model = want
    errors = []
    for key, exp in (("layers", layers), ("tokens", tokens), ("d_model", d_model)):
        got = doc.get(key)
        if got != exp:
            errors.append(f"{fname}: reported {key}={got!r} != configured {exp}")
    return errors


def render_proof(text, blocks):
    def sub(m):
        name = m.group(1)
        if name not in blocks:
            raise KeyError(f"unknown generated block {name}")
        return f"<!-- GENERATED:{name} -->\n{blocks[name]}<!-- /GENERATED:{name} -->\n"
    return GEN_RE.sub(sub, text)


def prose_violations(text):
    bad = []
    for ln, line in enumerate(text.splitlines(), 1):
        for tok in NUM_RE.findall(line):
            if tok not in PROSE_ALLOW:
                bad.append((ln, tok, line.strip()[:120]))
    return bad


def narrative_strings(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from narrative_strings(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from narrative_strings(v, f"{path}[{i}]")
    elif isinstance(o, str):
        yield path, o


def parse_hal_pids(raw: object) -> tuple[int, ...] | None:
    """Parse a space-separated list of one or more positive integer PIDs."""
    if not isinstance(raw, str) or not HAL_PIDS_RE.fullmatch(raw):
        return None
    pids = tuple(int(tok) for tok in raw.split(" "))
    return pids if pids and all(pid > 0 for pid in pids) else None


def session_health_gate(session: dict) -> dict:
    """Same gate as token_loop_capture.health_gate: faults, crash entries, valid unchanged HAL pids."""
    kl = session.get("kernel_log") or {}
    faults = len(kl.get("subsystem_fault_lines") or []) + len(kl.get("generic_kernel_fault_lines") or [])
    cb = session.get("crash_buffer") or {}
    raw_crashes = cb.get("new_lines")
    crashes = raw_crashes if isinstance(raw_crashes, int) and not isinstance(raw_crashes, bool) else -1
    hal = session.get("hal_pids")
    hal_rc = session.get("hal_pid_exit_codes")
    parsed: list[tuple[int, ...]] = []
    hal_ok = isinstance(hal, dict) and isinstance(hal_rc, dict)
    if hal_ok:
        for k in HAL_SNAPSHOT_KEYS:
            if k not in hal or hal_rc.get(k) != 0:
                hal_ok = False
                break
            pids = parse_hal_pids(hal[k])
            if pids is None:
                hal_ok = False
                break
            parsed.append(tuple(sorted(pids)))
    unchanged = hal_ok and len(parsed) == len(HAL_SNAPSHOT_KEYS) and all(p == parsed[0] for p in parsed)
    return {"new_kernel_faults": faults, "new_crash_entries": crashes, "hal_pids_unchanged": unchanged}


def _arm_doc(doc: dict, name: str) -> dict:
    return next(a for a in doc["arms"] if a["arm"] == name)


def _is_finite_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _has_cli_flag_value(args: object, flag: str, value: str) -> bool:
    if not isinstance(args, list):
        return False
    for i in range(len(args) - 1):
        if args[i] == flag and args[i + 1] == value:
            return True
    return False


def _validate_nnapi_edgetpu_proof_run(fname: str, run: dict, doc: dict) -> list[str]:
    """Require GPU-NNAPI EdgeTPU zero-copy AHB + kernel IIF gate on the main proof sweep and smoke."""
    errors: list[str] = []
    if not _has_cli_flag_value(run.get("args"), "--tpu-backend", "nnapi"):
        errors.append(f"{fname}: args must explicitly pin '--tpu-backend nnapi' (got {run.get('args')!r})")
    if not isinstance(doc, dict):
        return [*errors, f"{fname}: expected JSON object"]
    if doc.get("tpu_backend") != "nnapi":
        errors.append(f"{fname}: expected tpu_backend='nnapi', got {doc.get('tpu_backend')!r}")
    if doc.get("tpu_backend_requested") != "nnapi":
        errors.append(f"{fname}: expected tpu_backend_requested='nnapi', got {doc.get('tpu_backend_requested')!r}")
    if doc.get("executor") != "live_vulkan_nnapi":
        errors.append(f"{fname}: expected executor='live_vulkan_nnapi', got {doc.get('executor')!r}")
    nn = doc.get("nnapi")
    if not isinstance(nn, dict):
        errors.append(f"{fname}: missing nnapi metadata object")
    else:
        dev_name = nn.get("device")
        if not isinstance(dev_name, str) or "google-edgetpu" not in dev_name.lower():
            errors.append(f"{fname}: expected nnapi.device matching 'google-edgetpu', got {dev_name!r}")
        fl = nn.get("device_feature_level")
        if not isinstance(fl, int) or isinstance(fl, bool) or fl < 30:
            errors.append(f"{fname}: expected nnapi.device_feature_level >= 30, got {fl!r}")
        if nn.get("shared_mem") != "ahb_blob_gpu_data_buffer":
            errors.append(f"{fname}: expected nnapi.shared_mem='ahb_blob_gpu_data_buffer', got {nn.get('shared_mem')!r}")
        if nn.get("fenced_api") is not True:
            errors.append(f"{fname}: expected nnapi.fenced_api=true, got {nn.get('fenced_api')!r}")
    iif = doc.get("iif")
    if not isinstance(iif, dict):
        errors.append(f"{fname}: missing iif metadata object")
    else:
        if iif.get("backend") != "kernel":
            errors.append(f"{fname}: expected iif.backend='kernel', got {iif.get('backend')!r}")
        if iif.get("gpu_gate") is not True:
            errors.append(f"{fname}: expected iif.gpu_gate=true, got {iif.get('gpu_gate')!r}")
        if iif.get("bridge_dma_ok") is not True:
            errors.append(f"{fname}: expected iif.bridge_dma_ok=true, got {iif.get('bridge_dma_ok')!r}")
        if iif.get("requirement_met") is not True:
            errors.append(f"{fname}: expected iif.requirement_met=true, got {iif.get('requirement_met')!r}")
    arms = doc.get("arms")
    if isinstance(arms, list):
        ri = next((a for a in arms if isinstance(a, dict) and a.get("arm") == "r_iif"), None)
        if ri is None:
            errors.append(f"{fname}: missing r_iif arm")
        else:
            fences = ri.get("iif_fences_per_tok")
            if not _is_finite_number(fences) or fences <= 0:
                errors.append(f"{fname}: r_iif expected iif_fences_per_tok > 0, got {fences!r}")
            unf = ri.get("nnapi_unfenced_hops_per_tok")
            if not _is_finite_number(unf) or unf != 0:
                errors.append(f"{fname}: r_iif expected nnapi_unfenced_hops_per_tok == 0, got {unf!r}")
    return errors


def negative_run_errors(fname: str, doc: dict) -> list[str]:
    """Structured reason for each negative / guard proof, not just the process exit code."""
    errors = []

    def bad(msg: str) -> None:
        errors.append(f"{fname}: {msg}")

    if "arms" not in doc:
        bad("negative proof has no arms array")
        return errors
    try:
        if fname == "neg-swfallback-require-iif-L4-T8-d512.json":
            ri = _arm_doc(doc, "r_iif")
            if doc.get("pass") is not False:
                bad("overall pass must be false because requirement_met is false")
            iif = doc["iif"]
            if iif.get("require_iif") is not True or iif.get("requirement_met") is not False:
                bad(f"require-iif gate not the failure cause: {iif.get('require_iif')}/{iif.get('requirement_met')}")
            if iif.get("backend") != "sw_emulated":
                bad(f"software fallback backend is {iif.get('backend')!r}")
            if ri.get("ran") is not True or ri.get("pass") is not True:
                bad("software r_iif arm itself must pass while --require-iif rejects the run")
        elif fname == "neg-nobridge-require-iif-L4-T8-d512.json":
            ri = _arm_doc(doc, "r_iif")
            if doc.get("pass") is not False:
                bad("overall pass must be false")
            iif = doc["iif"]
            if iif.get("require_iif") is not True or iif.get("requirement_met") is not False:
                bad(f"require-iif gate not the failure cause: {iif.get('require_iif')}/{iif.get('requirement_met')}")
            if iif.get("gpu_gate") is not False or iif.get("bridge_dma_ok") is not False:
                bad("ungated run still reports a GPU IIF gate or a working bridge")
            if ri.get("ran") is not True or ri.get("pass") is not True:
                bad("ungated r_iif arm itself must pass")
            if ri.get("iif_fences_per_tok") not in (0, 0.0):
                bad(f"ungated arm recorded IIF fences: {ri.get('iif_fences_per_tok')!r}")
            for a in doc["arms"]:
                if a.get("ran") and a.get("pass") is not True:
                    bad(f"{a.get('arm')} failed; overall failure would not be the IIF requirement alone")
        elif fname == "edgetpu-dmabuf-fenced-blocked-L4-T8-d512.json":
            if doc.get("pass") is not True:
                bad("host-staged guard run must pass")
            hs = _arm_doc(doc, "host_staged")
            if hs.get("ran") is not True or hs.get("pass") is not True:
                bad("host_staged must pass")
            for name in ("sync_file_poll", "r_iif"):
                a = _arm_doc(doc, name)
                if a.get("ran") is not False or a.get("skip_reason") != "nnapi_fenced_dmabuf_unavailable_on_edgetpu":
                    bad(f"{name} skip_reason is {a.get('skip_reason')!r}, want nnapi_fenced_dmabuf_unavailable_on_edgetpu")
            nn = doc.get("nnapi") or {}
            if nn.get("shared_mem") != "dmabuf_fd":
                bad(f"shared_mem is {nn.get('shared_mem')!r}")
            if nn.get("exec_start_calls") != 0:
                bad(f"fenced arms were not skipped before dispatch (exec_start_calls={nn.get('exec_start_calls')})")
        elif fname == "mock-root-fault-recovery-L4-T8-d512.json":
            if doc.get("pass") is not False:
                bad("injected fence failure must fail the run")
            sf = _arm_doc(doc, "sync_file_poll")
            ri = _arm_doc(doc, "r_iif")
            if sf.get("ran") is not False or sf.get("recovery") != "drained_retired":
                bad(f"sync_file_poll recovery is {sf.get('recovery')!r}")
            if ri.get("ran") is not True or ri.get("pass") is not True:
                bad("r_iif must run and pass after the drain")
            st = doc.get("executor_state") or {}
            if st.get("tainted") is not False or st.get("ledger_inflight_at_exit") != 0:
                bad(f"executor was not drained clean: {st}")
        elif fname == "mock-root-fault-tainted-L4-T8-d512.json":
            if doc.get("pass") is not False:
                bad("tainted executor must fail the run")
            sf = _arm_doc(doc, "sync_file_poll")
            ri = _arm_doc(doc, "r_iif")
            if sf.get("recovery") != "tainted":
                bad(f"sync_file_poll recovery is {sf.get('recovery')!r}")
            if ri.get("ran") is not False or ri.get("skip_reason") != "executor_tainted":
                bad(f"r_iif was not skipped as executor_tainted ({ri.get('skip_reason')!r})")
            st = doc.get("executor_state") or {}
            if st.get("tainted") is not True or st.get("submissions_retired_after_drain") != 0:
                bad("in-flight slots were retired after a failed drain")
            if st.get("ledger_inflight_at_exit") in (0, None):
                bad("quarantined slot was dropped from the ledger")
    except (KeyError, StopIteration, TypeError) as exc:
        bad(f"malformed negative proof ({exc})")
    return errors


def validate_capture(p: Packet, d: str, *, check_overall_ok: bool = True) -> list[str]:
    """Hashes, exit codes, unit tests, health, and structured run outcomes. Does not touch proof files."""
    errors: list[str] = []
    s = p.session
    seen_files = {r["file"] for r in s["runs"]}
    missing_runs = sorted(set(EXPECT) - seen_files)
    if missing_runs:
        errors.append(f"session.json missing expected runs: {missing_runs}")
    for r in s["runs"]:
        fname = r["file"]
        doc = p.raw[fname]
        if _sha(os.path.join(d, fname)) != r["stdout_sha256"]:
            errors.append(f"{fname}: SHA-256 differs from the captured stdout")
        if r["exit_code"] != r["expected_exit_code"]:
            errors.append(f"{fname}: exit {r['exit_code']} != expected {r['expected_exit_code']}")
        watch_expect = r.get("iif_dev_open_watch_expect")
        if watch_expect in ("zero", "nonzero") and r.get("watcher_active") is not True:
            errors.append(f"{fname}: watcher_active must be true (got {r.get('watcher_active')!r})")
        if watch_expect == "zero":
            if r.get("iif_dev_open_events") != 0:
                errors.append(f"{fname}: /dev/iif opened during a --mock run")
        elif watch_expect == "nonzero":
            ev = r.get("iif_dev_open_events")
            if not isinstance(ev, int) or ev <= 0:
                errors.append(f"{fname}: open watch positive control saw nothing")
        errors.extend(dimension_errors(fname, doc))
        if fname in (
            "neg-swfallback-require-iif-L4-T8-d512.json",
            "neg-nobridge-require-iif-L4-T8-d512.json",
            "edgetpu-dmabuf-fenced-blocked-L4-T8-d512.json",
            "mock-root-fault-recovery-L4-T8-d512.json",
            "mock-root-fault-tainted-L4-T8-d512.json",
        ):
            errors.extend(negative_run_errors(fname, doc))
        elif fname == "iif-probe-only.json":
            if doc.get("probed") is not True or doc.get("usable") is not True or doc.get("bridge_dma_ok") is not True:
                errors.append(f"{fname}: probe did not confirm usable /dev/iif with bridge_dma_ok=true")
        elif fname == "iif-probe-only-hostile-dev.json":
            args = r.get("args") or []
            want_dev = args[args.index("--iif-dev") + 1] if "--iif-dev" in args and args.index("--iif-dev") + 1 < len(args) else None
            if doc.get("probed") is not True or doc.get("usable") is not False:
                errors.append(f"{fname}: hostile probe unexpected state: {doc}")
            if want_dev is not None and doc.get("dev") != want_dev:
                errors.append(f"{fname}: hostile probe dev {doc.get('dev')!r} != {want_dev!r}")
        elif r["expected_exit_code"] == 0:
            if not isinstance(doc, dict) or doc.get("pass") is not True:
                errors.append(f"{fname}: expected pass=true, got {doc.get('pass') if isinstance(doc, dict) else type(doc).__name__!r}")
            if "--require-iif" in (r.get("args") or []):
                iif_obj = doc.get("iif") if isinstance(doc, dict) else None
                if not isinstance(iif_obj, dict) or iif_obj.get("requirement_met") is not True:
                    errors.append(f"{fname}: --require-iif run did not report iif.requirement_met=true")
            if fname == "smoke-L4-T8-d512.json" or fname in {f"bench-L12-T64-d{d_}.json" for d_ in SWEEP}:
                errors.extend(_validate_nnapi_edgetpu_proof_run(fname, r, doc))
        if fname.startswith("mock-root-"):
            iif_obj = doc.get("iif") if isinstance(doc, dict) else None
            probe_obj = iif_obj.get("probe") if isinstance(iif_obj, dict) else None
            if not isinstance(iif_obj, dict) or iif_obj.get("dev_open_calls") != 0:
                errors.append(f"{fname}: --mock run reported dev_open_calls={iif_obj.get('dev_open_calls') if isinstance(iif_obj, dict) else None!r}")
            if not isinstance(probe_obj, dict) or probe_obj.get("probed") is not False:
                errors.append(f"{fname}: --mock run reported probe.probed != false")
    shas = {r["binary_sha256"] for r in s["runs"]} | {s["binary"][k] for k in (
        "bench_sha256_host", "bench_sha256_device", "bench_sha256_device_at_end")}
    if len(shas) != 1:
        errors.append(f"bench binaries differ across runs: {sorted(shas)}")
    if s["binary"]["unit_test_sha256_host"] != s["binary"]["unit_test_sha256_device"]:
        errors.append("unit test binary hash differs host vs device")
    kl, cb = s["kernel_log"], s["crash_buffer"]
    if kl.get("before_exit_code") != 0 or kl.get("after_exit_code") != 0:
        errors.append(f"kernel_log snapshot read failed: {kl.get('before_exit_code')}/{kl.get('after_exit_code')}")
    if cb.get("before_exit_code") != 0 or cb.get("after_exit_code") != 0:
        errors.append(f"crash_buffer snapshot read failed: {cb.get('before_exit_code')}/{cb.get('after_exit_code')}")
    if cb.get("cursor_mode") != "logcat_T":
        errors.append(f"crash_buffer must use cursor_mode='logcat_T', got {cb.get('cursor_mode')!r}")
    cb_ts = cb.get("start_timestamp")
    if not isinstance(cb_ts, str) or not LOGCAT_TS_RE.fullmatch(cb_ts):
        errors.append(f"crash_buffer start_timestamp invalid: {cb_ts!r}")
    cb_new = cb.get("new_lines")
    if not isinstance(cb_new, int) or isinstance(cb_new, bool) or cb_new < 0:
        errors.append(f"crash_buffer new_lines invalid: {cb_new!r}")
    hal = s.get("hal_pids")
    hal_rc = s.get("hal_pid_exit_codes")
    if not isinstance(hal, dict) or not isinstance(hal_rc, dict):
        errors.append("session.json missing hal_pids or hal_pid_exit_codes mapping")
    else:
        for k in HAL_SNAPSHOT_KEYS:
            if hal_rc.get(k) != 0:
                errors.append(f"hal_pid_exit_codes[{k!r}]={hal_rc.get(k)!r}, expected 0")
            if parse_hal_pids(hal.get(k)) is None:
                errors.append(f"hal_pids[{k!r}]={hal.get(k)!r} is not a non-empty numeric PID list")
    hg = session_health_gate(s)
    if hg["new_kernel_faults"] != 0:
        errors.append(f"health gate: new_kernel_faults={hg['new_kernel_faults']}")
    if hg["new_crash_entries"] != 0:
        errors.append(f"health gate: new_crash_entries={hg['new_crash_entries']}")
    if hg["hal_pids_unchanged"] is not True:
        errors.append(f"health gate: hal_pids_unchanged={hg['hal_pids_unchanged']!r}")
    recorded = s.get("health_gate")
    if recorded is not None and recorded != hg:
        errors.append(f"session health_gate {recorded} does not match kernel/crash/hal snapshots {hg}")
    if s.get("tmp_before") != s.get("tmp_after"):
        errors.append("session.json tmp_before != tmp_after")
    if s.get("leftover_processes"):
        errors.append(f"session.json leftover_processes={s.get('leftover_processes')!r}")
    if check_overall_ok and s.get("overall_ok") is not True:
        errors.append(f"session.json overall_ok is {s.get('overall_ok')!r}, expected True")
    ut_manifest = s.get("unit_test_runs", [])
    ut_sections = parse_unit_test_sections(p.unit)
    if not ut_manifest or len(ut_manifest) != len(ut_sections):
        errors.append("unit_test_runs count differs from unit-test-device.txt sections")
    for ur, sec in zip(ut_manifest, ut_sections):
        if "exit_code" not in ur or ur["exit_code"] != ur.get("expected_exit_code", 0) or ur["exit_code"] != 0:
            errors.append(f"unit test {ur.get('title')!r}: manifest exit_code={ur.get('exit_code')!r}")
        if ur.get("all_checks_passed") is not True:
            errors.append(f"unit test {ur.get('title')!r}: manifest all_checks_passed is not True")
        if sec["title"] != ur.get("title") or sec["exit_code"] != ur.get("exit_code") or not sec["all_checks_passed"]:
            errors.append(f"unit test {sec['title']!r}: transcript disagrees with manifest or failed")
        if "binary_sha256" in ur and ur["binary_sha256"] != s["binary"]["unit_test_sha256_host"]:
            errors.append(f"unit test {ur.get('title')!r}: binary SHA-256 differs from host unit test binary")
    for sub, sess, r, path, _doc, _meta in p.failures:
        if _sha(path) != r["stdout_sha256"]:
            errors.append(f"observed-failures/{sub}/{r['file']}: SHA-256 differs from its session manifest")
        if r["binary_sha256"] != sess["binary"]["bench_sha256_host"]:
            errors.append(f"observed-failures/{sub}/{r['file']}: produced by a different bench binary")
    listed = {r["file"] for r in s["runs"]}
    for f in os.listdir(d):
        if f.endswith(".json") and f not in listed | {"receipt.json", "session.json", "host-verification.json"}:
            errors.append(f"{f}: raw file not produced by the capture session")
    if not missing_runs:
        for d_ in SWEEP:
            fname = f"bench-L12-T64-d{d_}.json"
            doc = p.bench[d_]
            arms = doc.get("arms") if isinstance(doc, dict) else None
            if not isinstance(arms, list):
                errors.append(f"{fname}: missing arms array")
                continue
            by_arm = {a.get("arm"): a for a in arms if isinstance(a, dict)}
            for name in ARMS:
                a = by_arm.get(name)
                if a is None:
                    errors.append(f"{fname}: missing required arm {name!r}")
                    continue
                if a.get("ran") is not True or a.get("pass") is not True:
                    errors.append(f"{fname}: arm {name!r} did not run and pass "
                                  f"(ran={a.get('ran')!r}, pass={a.get('pass')!r}, "
                                  f"skip_reason={a.get('skip_reason')!r})")
                    continue
                tps = a.get("tok_per_s")
                if not _is_finite_number(tps) or tps <= 0:
                    errors.append(f"{fname}: arm {name!r} invalid tok_per_s={tps!r}")
                if name == "host_staged":
                    vsys = a.get("j_per_tok_vsys")
                    if not _is_finite_number(vsys) or vsys <= 0:
                        errors.append(f"{fname}: arm 'host_staged' invalid j_per_tok_vsys={vsys!r}")
                elif name == "r_iif":
                    vsys = a.get("j_per_tok_vsys")
                    if not _is_finite_number(vsys):
                        errors.append(f"{fname}: arm 'r_iif' invalid j_per_tok_vsys={vsys!r}")
                if name in ("sync_file_poll", "r_iif"):
                    hw = a.get("host_wait_us_per_tok")
                    if not _is_finite_number(hw):
                        errors.append(f"{fname}: arm {name!r} invalid host_wait_us_per_tok={hw!r}")
        try:
            gen = p.generated()
            json.dumps(gen, allow_nan=False)
            blks = p.blocks(include_host=p.host is not None)
            tpl = "".join(f"<!-- GENERATED:{k} -->\n<!-- /GENERATED:{k} -->\n" for k in blks)
            render_proof(tpl, blks)
        except (KeyError, StopIteration, TypeError, ValueError, ZeroDivisionError) as exc:
            errors.append(f"receipt/proof render failed: {exc}")
    return errors


def validate_staged_capture(stage_dir: str) -> list[str]:
    """Validate a freshly staged capture directory before publishing into --out."""
    try:
        p = Packet(stage_dir, require_host=False)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return [f"staged capture load failed: {exc}"]
    return validate_capture(p, stage_dir, check_overall_ok=False)


def _atomic_write(path: str, text: str) -> None:
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def cmd_write(d):
    try:
        p = Packet(d)
    except (OSError, ValueError, KeyError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        return 1
    errors = validate_capture(p, d)
    if errors:
        for e in errors:
            print("ERROR:", e, file=sys.stderr)
        return 1
    try:
        gen = p.generated()
        blks = p.blocks()
        rp = os.path.join(d, "receipt.json")
        pp = os.path.join(d, "PROOF.md")
        receipt = _load(rp)
        with open(pp, encoding="utf-8") as f:
            rendered = render_proof(f.read(), blks)
    except (OSError, ValueError, KeyError, StopIteration, TypeError, ZeroDivisionError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        return 1
    receipt.update(gen)
    body = json.dumps(receipt, indent=2) + "\n"
    _atomic_write(rp, body)
    _atomic_write(pp, rendered)
    print("receipt.json and PROOF.md regenerated from raw files")
    return cmd_check(d)


def cmd_check(d):
    errors = []
    try:
        p = Packet(d)
    except (OSError, ValueError, KeyError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        return 1
    s = p.session
    errors.extend(validate_capture(p, d))
    shas = {r["binary_sha256"] for r in s["runs"]} | {s["binary"][k] for k in (
        "bench_sha256_host", "bench_sha256_device", "bench_sha256_device_at_end")}
    receipt = _load(os.path.join(d, "receipt.json"))
    names: list[str] = []
    try:
        gen = p.generated()
        blks = p.blocks()
        for k in GEN_KEYS:
            if receipt.get(k) != gen[k]:
                errors.append(f"receipt.json[{k}] is not the value generated from the raw files")
        for path, sval in narrative_strings({k: v for k, v in receipt.items() if k not in GEN_KEYS}):
            for ln, tok, _ in prose_violations(sval):
                errors.append(f"receipt.json{path}: hand-written measured value {tok!r}")
        with open(os.path.join(d, "PROOF.md"), encoding="utf-8") as f:
            text = f.read()
        names = [m.group(1) for m in GEN_RE.finditer(text)]
        missing = set(blks) - set(names)
        if missing:
            errors.append(f"PROOF.md lacks generated blocks {sorted(missing)}")
        if render_proof(text, blks) != text:
            errors.append("PROOF.md generated blocks are stale (run token_loop_receipt.py write)")
        for ln, tok, line in prose_violations(GEN_RE.sub("", text)):
            errors.append(f"PROOF.md prose (outside generated blocks): measured value {tok!r} in: {line}")
    except (OSError, KeyError, StopIteration, TypeError, ValueError, ZeroDivisionError) as exc:
        if not any("receipt/proof render failed:" in e for e in errors):
            errors.append(f"receipt/proof render failed: {exc}")
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    if errors:
        return 1
    print(f"receipt reconciled: {len(s['runs'])} raw files, 1 bench binary {next(iter(shas))[:16]}..., "
          f"{len(GEN_KEYS)} generated receipt keys, {len(names)} generated PROOF.md blocks, prose clean")
    return 0


def _run(cmd, cwd=None, env=None):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    return p.returncode, p.stdout + p.stderr


def _ctest_summary(out):
    m = re.search(r"\d+% tests passed, (\d+) tests? failed out of (\d+)", out)
    if m:
        total, failed = int(m.group(2)), int(m.group(1))
        return total - failed, total
    m = re.search(r"100% tests passed out of (\d+)", out)
    if m:
        return int(m.group(1)), int(m.group(1))
    raise RuntimeError("no ctest summary in output:\n" + out[-2000:])


def ndk_prebuilt_name(platform_name: str, machine: str) -> str | None:
    """Host triple directory under <ndk>/toolchains/llvm/prebuilt."""
    mach = machine.lower()
    arm = mach in ("arm64", "aarch64")
    if platform_name == "darwin":
        return "darwin-arm64" if arm else "darwin-x86_64"
    if platform_name.startswith("linux"):
        return "linux-aarch64" if arm else "linux-x86_64"
    return None


def resolve_ndk_cxx(ndk: str, override: str | None = None, platform_name: str | None = None,
                    machine: str | None = None) -> str:
    """clang++ for this host: --ndk-cxx, else the matching prebuilt, else any prebuilt that has one."""
    if override:
        if not os.path.isfile(override):
            raise RuntimeError(f"--ndk-cxx is not a file: {override}")
        return override
    platform_name = sys.platform if platform_name is None else platform_name
    machine = platform.machine() if machine is None else machine
    prebuilt = os.path.join(ndk, "toolchains", "llvm", "prebuilt")
    preferred = ndk_prebuilt_name(platform_name, machine)
    names: list[str] = []
    if os.path.isdir(prebuilt):
        names = sorted(n for n in os.listdir(prebuilt) if os.path.isdir(os.path.join(prebuilt, n)))
    ordered: list[str] = []
    if preferred:
        ordered.append(preferred)
    for name in names:
        if name not in ordered:
            ordered.append(name)
    for name in ordered:
        cxx = os.path.join(prebuilt, name, "bin", "clang++")
        if os.path.isfile(cxx):
            return cxx
    raise RuntimeError(f"no NDK clang++ under {prebuilt} for host {preferred or platform_name}")


def parse_cmake_cache(cache_path: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    with open(cache_path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith(("//", "#")):
                continue
            eq = line.find("=")
            if eq <= 0:
                continue
            lhs, val = line[:eq], line[eq + 1:]
            key = lhs.split(":", 1)[0].strip()
            entries[key] = val.strip()
    return entries


def is_elf_aarch64(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            hdr = f.read(20)
    except OSError:
        return False
    return (len(hdr) >= 20 and hdr[:4] == b"\x7fELF" and hdr[4] == 2 and hdr[5] == 1
            and int.from_bytes(hdr[18:20], "little") == 183)


def verify_arm64_build_dir(bdir: str, want_openbuenos: bool, ndk: str, repo: str) -> tuple[bool, str, str | None]:
    cache_p = os.path.join(bdir, "CMakeCache.txt")
    if not os.path.isfile(cache_p):
        return False, f"FAIL: missing CMakeCache.txt in {bdir}", None
    cache = parse_cmake_cache(cache_p)
    home = cache.get("CMAKE_HOME_DIRECTORY", "")
    if not home or os.path.realpath(home) != os.path.realpath(repo):
        return False, f"FAIL: CMakeCache CMAKE_HOME_DIRECTORY {home!r} does not match repo {repo!r}", None
    abi = cache.get("ANDROID_ABI", "")
    sysname = cache.get("CMAKE_SYSTEM_NAME", "")
    if abi != "arm64-v8a" or (sysname and sysname != "Android"):
        return False, f"FAIL: expected Android arm64-v8a, got CMAKE_SYSTEM_NAME={sysname!r} ANDROID_ABI={abi!r}", None
    ndk_real = os.path.realpath(ndk)
    ndk_base = os.path.basename(ndk_real)
    ndk_refs = [cache.get(k, "") for k in ("ANDROID_NDK", "CMAKE_TOOLCHAIN_FILE", "CMAKE_CXX_COMPILER")]
    if not any(r and (os.path.realpath(r).startswith(ndk_real) or ndk_base in r) for r in ndk_refs):
        return False, f"FAIL: build dir {bdir} does not reference NDK {ndk_base!r}", None
    ob_dir = cache.get("FREESCHED_OPENBUENOS_DIR", "")
    ob_inc = cache.get("_FREESCHED_OB_INCLUDE", "")
    ob_lib = cache.get("_FREESCHED_OB_LIB", "")
    has_ob = (bool(ob_dir) and bool(ob_inc) and not ob_inc.endswith("-NOTFOUND")
              and bool(ob_lib) and not ob_lib.endswith("-NOTFOUND"))
    if want_openbuenos and not has_ob:
        return False, (f"FAIL: expected libopenbuenos enabled (FREESCHED_OPENBUENOS_DIR={ob_dir!r}, "
                       f"_FREESCHED_OB_LIB={ob_lib!r})"), None
    if not want_openbuenos and (ob_dir or has_ob):
        return False, (f"FAIL: expected libopenbuenos disabled, but FREESCHED_OPENBUENOS_DIR={ob_dir!r} "
                       f"_FREESCHED_OB_LIB={ob_lib!r}"), None
    rc, out = _run(["cmake", "--build", bdir, "--target", "volcanic_tpu_token_loop_bench", "test_token_loop_riif"])
    if rc != 0:
        return False, "FAIL: cmake --build failed: " + out.strip()[-200:], None
    b, u = (os.path.join(bdir, x) for x in ("volcanic_tpu_token_loop_bench", "test_token_loop_riif"))
    for label_bin, bp in (("bench", b), ("unit test", u)):
        if not os.path.isfile(bp):
            return False, f"FAIL: missing built {label_bin} binary {bp}", None
        if not is_elf_aarch64(bp):
            return False, f"FAIL: {label_bin} binary is not an ELF64 AArch64 executable: {bp}", None
    bsha = _sha(b)
    return True, f"PASS: bench `{bsha}`, unit test `{_sha(u)}`", bsha


def verify_arm64_matrix(a64_ob: str, a64_noob: str, ndk: str, repo: str) -> list[tuple[str, str]]:
    if os.path.realpath(a64_ob) == os.path.realpath(a64_noob):
        msg = "FAIL: --a64-ob and --a64-noob resolve to the same build directory"
        return [("with", msg), ("without", msg)]
    ok_ob, res_ob, sha_ob = verify_arm64_build_dir(a64_ob, True, ndk, repo)
    ok_no, res_no, sha_no = verify_arm64_build_dir(a64_noob, False, ndk, repo)
    if ok_ob and ok_no and sha_ob == sha_no:
        msg = f"FAIL: with/without libopenbuenos produced identical bench SHA-256 {sha_ob}"
        return [("with", msg), ("without", msg)]
    return [("with", res_ob), ("without", res_no)]


# Compiler-inserted instrumentation call symbols (never linked runtime library names or bare __asan_init).
ASAN_SYM_RE = re.compile(r"__asan_report_")
UBSAN_SYM_RE = re.compile(r"__ubsan_handle_")
SANITIZER_TARGETS = ("volcanic_tpu_token_loop_bench", "test_token_loop_riif")


def _parse_sanitizer_flags(text: str) -> set[str]:
    enabled: set[str] = set()
    for m in re.finditer(r"-f(no-)?sanitize=([A-Za-z0-9_,+-]+)", text):
        neg = bool(m.group(1))
        for tok in m.group(2).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if neg:
                enabled.discard(tok)
            else:
                enabled.add(tok)
    return enabled


def _extract_sanitizers_from_cache(cache: dict[str, str]) -> set[str]:
    """Extract active compilation sanitizers from CMake CXX compile flags only (never linker-only flags)."""
    build_type = cache.get("CMAKE_BUILD_TYPE", "").upper()
    keys = ["CMAKE_CXX_FLAGS"]
    if build_type:
        keys.append(f"CMAKE_CXX_FLAGS_{build_type}")
    combined = " ".join(cache.get(k, "") for k in keys)
    return _parse_sanitizer_flags(combined)


def _verify_target_compile_flags(asan_build: str, target: str) -> tuple[bool, str]:
    """If flags.make or compile_commands.json is present, verify compilation flags for target carry ASan+UBSan."""
    flags_make = os.path.join(asan_build, "CMakeFiles", f"{target}.dir", "flags.make")
    if os.path.isfile(flags_make):
        cxx_lines: list[str] = []
        with open(flags_make, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.lstrip().startswith("CXX_FLAGS"):
                    cxx_lines.append(line)
        sans = _parse_sanitizer_flags(" ".join(cxx_lines))
        missing = [s for s in ("address", "undefined") if s not in sans]
        if missing:
            return False, f"FAIL: {flags_make} missing compile -fsanitize for {missing} (found {sorted(sans)})"
    cc_path = os.path.join(asan_build, "compile_commands.json")
    if os.path.isfile(cc_path):
        try:
            entries = _load(cc_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return False, f"FAIL: invalid compile_commands.json in {asan_build}: {exc}"
        src_suffix = "volcanic_tpu_token_loop_bench.cpp" if target == "volcanic_tpu_token_loop_bench" else "test_token_loop_riif.cpp"
        matched = [e for e in entries if isinstance(e, dict) and str(e.get("file", "")).endswith(src_suffix)]
        if matched:
            for e in matched:
                cmd_str = e.get("command") if isinstance(e.get("command"), str) else " ".join(e.get("arguments") or [])
                sans = _parse_sanitizer_flags(cmd_str)
                missing = [s for s in ("address", "undefined") if s not in sans]
                if missing:
                    return False, f"FAIL: compile_commands.json for {src_suffix} missing -fsanitize for {missing}"
    return True, "ok"


def inspect_binary_sanitizers(bin_path: str) -> tuple[bool, bool, str]:
    """Inspect compiled binary symbol tables for actual compiler-inserted ASan and UBSan instrumentation calls."""
    if not os.path.isfile(bin_path):
        return False, False, f"missing binary {bin_path}"
    probes: list[list[str]] = []
    if shutil.which("nm"):
        probes.append(["nm", "-u", bin_path])
        probes.append(["nm", bin_path])
    if shutil.which("readelf"):
        probes.append(["readelf", "-Ws", bin_path])
    if not probes:
        return False, False, "no binary symbol inspector (nm/readelf) available"
    combined: list[str] = []
    ran_ok = False
    for cmd in probes:
        rc, out = _run(cmd)
        if rc == 0:
            ran_ok = True
            combined.append(out)
    if not ran_ok:
        return False, False, f"symbol inspection commands failed for {bin_path}"
    blob = "\n".join(combined)
    has_asan = bool(ASAN_SYM_RE.search(blob))
    has_ubsan = bool(UBSAN_SYM_RE.search(blob))
    return has_asan, has_ubsan, ""


def verify_asan_ubsan_build_dir(asan_build: str, host_build: str, repo: str) -> tuple[bool, str]:
    """Verify --asan-build is distinct from --host-build and compiled (not merely linked) with ASan and UBSan."""
    if os.path.realpath(asan_build) == os.path.realpath(host_build):
        return False, "FAIL: --asan-build resolves to the same directory as --host-build"
    cache_p = os.path.join(asan_build, "CMakeCache.txt")
    if not os.path.isfile(cache_p):
        return False, f"FAIL: missing CMakeCache.txt in {asan_build}"
    cache = parse_cmake_cache(cache_p)
    home = cache.get("CMAKE_HOME_DIRECTORY", "")
    if not home or os.path.realpath(home) != os.path.realpath(repo):
        return False, f"FAIL: ASan CMakeCache CMAKE_HOME_DIRECTORY {home!r} does not match repo {repo!r}"
    sans = _extract_sanitizers_from_cache(cache)
    missing_flags = [s for s in ("address", "undefined") if s not in sans]
    if missing_flags:
        return False, f"FAIL: {cache_p} missing CXX compile -fsanitize flags for {missing_flags} (found {sorted(sans)})"
    for target in SANITIZER_TARGETS:
        ok_cf, err_cf = _verify_target_compile_flags(asan_build, target)
        if not ok_cf:
            return False, err_cf
    rc, out = _run(["cmake", "--build", asan_build])
    if rc != 0:
        return False, "FAIL: cmake --build failed: " + out.strip()[-200:]
    for target in SANITIZER_TARGETS:
        bp = os.path.join(asan_build, target)
        has_asan, has_ubsan, err = inspect_binary_sanitizers(bp)
        if err:
            return False, f"FAIL: {target}: {err}"
        if not has_asan or not has_ubsan:
            return False, (f"FAIL: {target} lacks sanitizer instrumentation calls "
                           f"(asan_report={has_asan}, ubsan_handle={has_ubsan})")
    return True, "ok"


def prepare_host_build(host_build: str, repo: str) -> tuple[bool, str]:
    """Require this repo's Release cache, then rebuild before ctest records a pass."""
    cache_p = os.path.join(host_build, "CMakeCache.txt")
    if not os.path.isfile(cache_p):
        return False, f"FAIL: missing CMakeCache.txt in {host_build}"
    cache = parse_cmake_cache(cache_p)
    home = cache.get("CMAKE_HOME_DIRECTORY", "")
    if not home or os.path.realpath(home) != os.path.realpath(repo):
        return False, f"FAIL: CMakeCache CMAKE_HOME_DIRECTORY {home!r} does not match repo {repo!r}"
    build_type = cache.get("CMAKE_BUILD_TYPE", "")
    if build_type != "Release":
        return False, f"FAIL: --host-build CMAKE_BUILD_TYPE is {build_type!r}, expected 'Release'"
    rc, out = _run(["cmake", "--build", host_build])
    if rc != 0:
        return False, "FAIL: cmake --build failed: " + out.strip()[-200:]
    return True, "ok"


def cmd_host_verify(a):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checks = []
    host_ok, host_msg = prepare_host_build(a.host_build, repo)
    if not host_ok:
        checks.append({"check": "`--host-build` CMake cache + rebuild before `ctest`", "result": host_msg})
    else:
        rc, out = _run(["ctest", "-E", "token_loop_proof_receipt_reconciled"], cwd=a.host_build)
        ok, tot = _ctest_summary(out)
        checks.append({"check": "`ctest` (host, Release; all tests except this reconciliation test, which checks the "
                                "file it would be recorded in)", "result": f"{'PASS' if rc == 0 else 'FAIL'}, {ok}/{tot}"})
    if a.asan_build:
        san_ok, san_msg = verify_asan_ubsan_build_dir(a.asan_build, a.host_build, repo)
        if not san_ok:
            checks.append({"check": "ASan + UBSan `ctest -R token_loop` (`halt_on_error=1`)",
                           "result": san_msg})
        else:
            env = dict(os.environ, ASAN_OPTIONS="halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
            rc, out = _run(["ctest", "-R", "token_loop", "-E", "token_loop_proof_receipt_reconciled"],
                           cwd=a.asan_build, env=env)
            ok, tot = _ctest_summary(out)
            checks.append({"check": "ASan + UBSan `ctest -R token_loop` (`halt_on_error=1`)",
                           "result": f"{'PASS' if rc == 0 else 'FAIL'}, {ok}/{tot}"})
    rc, out = _run(["./scripts/clean-room-audit.sh"], cwd=repo)
    m = re.search(r"(\d+) error", out)
    checks.append({"check": "`./scripts/clean-room-audit.sh`",
                   "result": f"{'PASS' if rc == 0 else 'FAIL'}, {m.group(1) if m else '?'} errors"})
    a64_results = verify_arm64_matrix(a.a64_ob, a.a64_noob, a.ndk, repo)
    for label, result in a64_results:
        checks.append({"check": f"`arm64-v8a` CMake build {label} `libopenbuenos` (NDK `{os.path.basename(a.ndk)}`, "
                                "`-Wall -Wextra -Werror`)",
                       "result": result})
    try:
        cxx = resolve_ndk_cxx(a.ndk, getattr(a, "ndk_cxx", None))
    except RuntimeError as exc:
        checks.append({"check": "NDK clang++ for this host", "result": "FAIL: " + str(exc)})
        cxx = ""
    base = [cxx, "--target=aarch64-linux-android35", "-U__ANDROID__", "-std=c++17", "-fsyntax-only", "-Wall",
            "-Wextra", "-Werror", "-Wunused-parameter", "-Wunused-variable", "-Wunused-but-set-variable",
            "-fno-exceptions", "-fno-rtti", f"-I{repo}/include", f"-I{repo}/tools"]
    variants = [("bench", [], "tools/volcanic_tpu_token_loop_bench.cpp"),
                ("bench + `FREESCHED_HAVE_LIBOPENBUENOS`", ["-DFREESCHED_HAVE_LIBOPENBUENOS=1",
                                                          f"-I{a.ob_include}"], "tools/volcanic_tpu_token_loop_bench.cpp"),
                ("unit test", [], "tests/test_token_loop_riif.cpp")]
    for label, extra, src in variants:
        rc, out = _run([*base, *extra, os.path.join(repo, src)])
        checks.append({"check": f"Non-Android Linux `-fsyntax-only` ({label}; NDK clang, `__ANDROID__` undefined)",
                       "result": "PASS" if rc == 0 else "FAIL: " + out[:200]})
    path = os.path.join(a.proof_dir, "host-verification.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"schema": "freesched.proof.host_verification/v1", "checks": checks}, f, indent=2)
        f.write("\n")
    for c in checks:
        print(c["check"], "->", c["result"])
    return 0 if all(c["result"].startswith("PASS") for c in checks) else 1


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("write", "check"):
        sp.add_parser(c).add_argument("proof_dir")
    hv = sp.add_parser("host-verify")
    hv.add_argument("proof_dir")
    for opt in ("--host-build", "--a64-ob", "--a64-noob", "--ndk", "--ob-include"):
        hv.add_argument(opt, required=True)
    hv.add_argument("--asan-build")
    hv.add_argument("--ndk-cxx", help="clang++ to use instead of the host NDK prebuilt")
    a = ap.parse_args(argv[1:])
    if a.cmd == "write":
        return cmd_write(a.proof_dir)
    if a.cmd == "check":
        return cmd_check(a.proof_dir)
    return cmd_host_verify(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
