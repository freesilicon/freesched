# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""AlphaEvolve-style evolutionary runner over the freesilicon-twin SQLite MAP-Elites archive."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .map_elites import FeatureAxis, MapElitesArchive, default_mutate_spec
from .receipt import SolarReceipt
from .roofline import score_kernel

_SEARCH_REPLACE_RE = re.compile(
    r"<<<SEARCH\r?\n(.*?)\r?\n===\r?\n(.*?)\r?\n>>>REPLACE",
    re.DOTALL,
)


def apply_diff_blocks(source: str, diff_text: str) -> str:
    """Apply AlphaEvolve-style SEARCH/REPLACE blocks deterministically; fail closed on mismatch."""
    blocks = _SEARCH_REPLACE_RE.findall(diff_text)
    if not blocks:
        raise ValueError("No <<<SEARCH ... === ... >>>REPLACE blocks found in diff output")
    updated = source
    for search_block, replace_block in blocks:
        count = updated.count(search_block)
        if count != 1:
            raise ValueError(f"Search block must match exactly once (matched {count} times)")
        updated = updated.replace(search_block, replace_block, 1)
    return updated


def _render_candidate(spec: Dict[str, Any]) -> str:
    if isinstance(spec.get("code"), str):
        return spec["code"]
    return json.dumps(spec, sort_keys=True, indent=2)


def _default_spec_crossover(
    parent_a: Dict[str, Any],
    parent_b: Dict[str, Any],
    rng: random.Random,
    target: str,
) -> Dict[str, Any]:
    """Uniform dict-level crossover + one exploration perturbation for JSON kernel specs."""
    child: Dict[str, Any] = {}
    keys = sorted(set(parent_a.keys()) | set(parent_b.keys()))
    for k in keys:
        if k in parent_a and k in parent_b:
            child[k] = copy.deepcopy(parent_a[k] if rng.random() < 0.5 else parent_b[k])
        elif k in parent_a:
            child[k] = copy.deepcopy(parent_a[k])
        else:
            child[k] = copy.deepcopy(parent_b[k])
    return default_mutate_spec(child, rng, island_id=1)


def _sb_escape(path_str: str) -> str:
    return path_str.replace("\\", "\\\\").replace('"', '\\"')


_LINUX_SYSTEM_RO_PATHS = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/lib32",
    "/opt",
    "/etc/alternatives",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
)


def _collect_sandbox_reads(
    command: Sequence[str],
    ro_paths: Sequence[str],
    real_home: Path,
    *,
    include_tmp: bool = False,
) -> Tuple[List[Path], List[Path]]:
    """Collect read-only (dirs, files) in masked roots needed to execute command inside sandbox."""
    dirs: List[Path] = []
    files: List[Path] = []
    masked_roots = [real_home.resolve()]
    if include_tmp:
        for tmp_root in ("/tmp", "/var/tmp"):
            tp = Path(tmp_root)
            if tp.exists():
                masked_roots.extend([tp, tp.resolve()])
    masked_roots = list(dict.fromkeys(masked_roots))

    def _under_masked(p: Path) -> bool:
        for root in masked_roots:
            try:
                p.relative_to(root)
                if p != root:
                    return True
            except ValueError:
                continue
        return False

    def _add_runtime_prefix(exe_path: Path) -> None:
        prefix = exe_path.parent.parent if exe_path.parent.name == "bin" else exe_path.parent
        if _under_masked(prefix):
            dirs.append(prefix)
        elif _under_masked(exe_path):
            files.append(exe_path)

    for idx, item in enumerate(command):
        located = Path(item) if Path(item).exists() else (Path(shutil.which(item)) if shutil.which(item) else None)
        if located is None:
            continue
        abs_p = Path(os.path.abspath(str(located)))
        res_p = located.resolve()
        if idx == 0:
            _add_runtime_prefix(abs_p)
            if res_p != abs_p:
                _add_runtime_prefix(res_p)
        else:
            for cand in (abs_p, res_p):
                if _under_masked(cand):
                    (dirs if cand.is_dir() else files).append(cand)

    for rp in ro_paths:
        p = Path(rp)
        if p.exists():
            for cand in (Path(os.path.abspath(str(p))), p.resolve()):
                if _under_masked(cand):
                    (dirs if cand.is_dir() else files).append(cand)

    return list(dict.fromkeys(dirs)), list(dict.fromkeys(files))


def _build_seatbelt_profile(
    work: Path,
    real_home: Path,
    command: Sequence[str],
    ro_paths: Sequence[str],
) -> str:
    wd = _sb_escape(str(work.resolve()))
    hm = _sb_escape(str(real_home.resolve()))
    ro_dirs, ro_files = _collect_sandbox_reads(command, ro_paths, real_home, include_tmp=False)
    extra_reads: List[str] = [f'(subpath "{wd}")']
    for d in ro_dirs:
        extra_reads.append(f'(subpath "{_sb_escape(str(d))}")')
    for f in ro_files:
        extra_reads.append(f'(literal "{_sb_escape(str(f))}")')
    return (
        "(version 1)"
        "(allow default)"
        "(deny network*)"
        "(deny file-write*)"
        f'(allow file-write* (subpath "{wd}") (literal "/dev/null"))'
        f'(deny file-read* (subpath "{hm}"))'
        "(allow file-read-metadata)"
        f'(allow file-read* {" ".join(extra_reads)})'
    )


def _linux_sandbox_backend() -> Optional[str]:
    bwrap = shutil.which("bwrap")
    if bwrap:
        probe_cmd = [bwrap, "--unshare-all"]
        for sys_p in ("/usr", "/bin", "/lib", "/lib64"):
            sp = Path(sys_p)
            if sp.is_symlink():
                probe_cmd.extend(["--symlink", os.readlink(sys_p), sys_p])
            elif sp.exists():
                probe_cmd.extend(["--ro-bind", sys_p, sys_p])
        probe_cmd.extend(["--tmpfs", "/run", "--dev", "/dev", "--proc", "/proc", "true"])
        probe = subprocess.run(probe_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if probe.returncode == 0:
            return "bwrap"
    return None


@dataclass
class SubprocessEvaluator:
    """Isolated subprocess benchmark/verifier runner returning SolarReceipt outcomes."""

    command: Sequence[str]
    timeout_s: float = 15.0
    code_filename: str = "candidate.ts"
    spec_key: str = "code"
    sandbox_mode: str = "strict"
    ro_paths: Sequence[str] = ()
    env_allowlist: Sequence[str] = ("PATH",)
    env_extra: Dict[str, str] = field(default_factory=dict)

    def _build_env(self, work: Path, cand_file: Path, target: str) -> Dict[str, str]:
        env: Dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(work),
            "TMPDIR": str(work),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
        for key in self.env_allowlist:
            if key in os.environ and key not in ("HOME", "TMPDIR"):
                env[key] = os.environ[key]
        env.update(self.env_extra)
        env["FREESILICON_CANDIDATE_FILE"] = str(cand_file)
        env["FREESILICON_SPEC_FILE"] = str(work / "spec.json")
        env["FREESILICON_TARGET"] = target
        return env

    def _wrap_command(self, work: Path) -> Tuple[Optional[List[str]], Optional[str]]:
        mode = self.sandbox_mode.strip().lower()
        if mode not in ("strict", "auto", "none"):
            return None, f"INVALID_SANDBOX_MODE: {self.sandbox_mode!r}"
        base_cmd = list(self.command)
        if mode == "none":
            return base_cmd, None

        real_home = Path.home().resolve()
        if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
            profile = _build_seatbelt_profile(work, real_home, base_cmd, self.ro_paths)
            return ["/usr/bin/sandbox-exec", "-p", profile, *base_cmd], None

        if sys.platform.startswith("linux"):
            backend = _linux_sandbox_backend()
            if backend == "bwrap":
                ro_dirs, ro_files = _collect_sandbox_reads(base_cmd, self.ro_paths, real_home, include_tmp=True)
                cmd = ["bwrap", "--unshare-all", "--die-with-parent"]
                for sys_p in _LINUX_SYSTEM_RO_PATHS:
                    sp = Path(sys_p)
                    if sp.is_symlink():
                        cmd.extend(["--symlink", os.readlink(sys_p), sys_p])
                    elif sp.exists():
                        cmd.extend(["--ro-bind", sys_p, sys_p])
                cmd.extend(
                    [
                        "--tmpfs",
                        "/run",
                        "--tmpfs",
                        "/tmp",
                        "--tmpfs",
                        str(real_home),
                        "--dev",
                        "/dev",
                        "--proc",
                        "/proc",
                    ]
                )
                for p in [*ro_dirs, *ro_files]:
                    cmd.extend(["--ro-bind", str(p), str(p)])
                cmd.extend(["--bind", str(work), str(work)])
                return [*cmd, *base_cmd], None

        if mode == "strict":
            return None, f"SANDBOX_UNAVAILABLE: no OS sandbox boundary available on {sys.platform}"
        return base_cmd, None

    def _apply_rlimits(self) -> None:
        cpu_limit = max(1, int(math.ceil(self.timeout_s)) + 1)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        fsize_limit = 64 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_limit, fsize_limit))

    def __call__(self, spec: Dict[str, Any], target: str) -> SolarReceipt:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="fs_eval_") as tmp_dir:
            work = Path(tmp_dir).resolve()
            cand_file = work / self.code_filename
            if isinstance(spec.get(self.spec_key), str):
                cand_file.write_text(spec[self.spec_key], encoding="utf-8")
            else:
                cand_file.write_text(json.dumps(spec, sort_keys=True, indent=2), encoding="utf-8")
            (work / "spec.json").write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")

            wrapped_cmd, sb_err = self._wrap_command(work)
            if wrapped_cmd is None:
                return SolarReceipt(
                    latency_us=1e9,
                    sol_pct=0.0,
                    valid=False,
                    reward=-1.0,
                    target=target,
                    domain="freesched",
                    workload=str(spec.get("workload", "subprocess")),
                    fault_reason=sb_err or "SANDBOX_UNAVAILABLE",
                    eval_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    checks={"pass": False, "sandbox_isolated": False},
                )

            env = self._build_env(work, cand_file, target)
            proc = subprocess.Popen(
                wrapped_cmd,
                cwd=str(work),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                preexec_fn=self._apply_rlimits if os.name == "posix" else None,
            )
            try:
                stdout_bytes, stderr_bytes = proc.communicate(timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()
                return SolarReceipt(
                    latency_us=1e9,
                    sol_pct=0.0,
                    valid=False,
                    reward=-1.0,
                    target=target,
                    domain="freesched",
                    workload=str(spec.get("workload", "subprocess")),
                    fault_reason=f"EVAL_TIMEOUT_{self.timeout_s}S",
                    eval_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    checks={"pass": False, "timeout": True},
                )

            raw_lines = [ln.strip() for ln in stdout_bytes.decode("utf-8", errors="replace").splitlines() if ln.strip()]
            payload: Optional[Dict[str, Any]] = None
            for ln in reversed(raw_lines):
                if ln.startswith("{") and ln.endswith("}"):
                    try:
                        payload = json.loads(ln)
                        break
                    except json.JSONDecodeError:
                        continue
            if payload is None:
                err_tail = stderr_bytes.decode("utf-8", errors="replace")[-240:]
                return SolarReceipt(
                    latency_us=1e9,
                    sol_pct=0.0,
                    valid=False,
                    reward=-1.0,
                    target=target,
                    domain="freesched",
                    workload=str(spec.get("workload", "subprocess")),
                    fault_reason=f"EVAL_PARSE_ERROR: rc={proc.returncode} {err_tail}",
                    eval_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    checks={"pass": False, "returncode": proc.returncode},
                )

            passed = bool(payload.get("pass", proc.returncode == 0))
            fitness = float(payload.get("fitness", payload.get("reward", 1.0 if passed else -1.0)))
            latency_us = float(payload.get("latency_us", 0.0))
            sram_bytes = int(payload.get("sram_bytes", 0))
            pct_sol = float(payload.get("pct_sol", 0.0))
            checks = dict(payload.get("checks") or {})
            for feat_k, feat_v in dict(payload.get("features") or {}).items():
                checks[str(feat_k)] = feat_v
            return SolarReceipt(
                latency_us=latency_us,
                sol_pct=round(pct_sol * 100.0, 4),
                valid=passed,
                reward=fitness,
                target=target,
                domain="freesched",
                workload=str(payload.get("workload", spec.get("workload", "subprocess"))),
                pct_sol=pct_sol,
                sram_bytes=sram_bytes,
                sram_limit_bytes=int(payload.get("sram_limit_bytes", max(sram_bytes, 1))),
                fault_reason=None if passed else str(payload.get("fault_reason") or "EVAL_FAILED"),
                eval_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                checks=checks,
            )


class OpenAICompatDiffMutator:
    """Zero-dependency OpenAI-compatible chat-completions diff/patch mutator."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "",
        timeout_s: float = 30.0,
        temperature: float = 0.6,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.temperature = temperature

    def propose(self, prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            token = os.environ.get(self.api_key_env, "")
            if token:
                headers["Authorization"] = f"Bearer {token}"
        body = json.dumps(
            {
                "model": self.model,
                "temperature": self.temperature,
                "messages": [
                    {
                        "role": "system",
                        "content": "Propose a minimal verified improvement using <<<SEARCH / === / >>>REPLACE blocks or valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])


class DpoTraceExporter:
    """Append verified (parent_rejected, child_chosen, fitness_delta, niche) JSONL pairs."""

    def __init__(self, out_path: str | Path, *, min_delta: float = 1e-6) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_delta = min_delta
        self.count = 0

    def maybe_record(
        self,
        *,
        target: str,
        island_id: int,
        niche: str,
        tier: str,
        parent_spec: Dict[str, Any],
        parent_fitness: float,
        child_spec: Dict[str, Any],
        child_fitness: float,
    ) -> Optional[Dict[str, Any]]:
        delta = child_fitness - parent_fitness
        if delta <= self.min_delta:
            return None
        record = {
            "schema_version": "freesilicon.dpo_trace.v1",
            "target": target,
            "island_id": island_id,
            "niche": niche,
            "tier": tier,
            "parent_fitness": round(parent_fitness, 6),
            "child_fitness": round(child_fitness, 6),
            "fitness_delta": round(delta, 6),
            "prompt": f"Optimize target={target} niche={niche} while passing all deterministic verification gates.\n\nBaseline:\n{_render_candidate(parent_spec)}",
            "chosen": _render_candidate(child_spec),
            "rejected": _render_candidate(parent_spec),
        }
        with self.out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.count += 1
        return record


CheapMutateFn = Callable[[Dict[str, Any], random.Random, int], Dict[str, Any]]
FrontierCrossoverFn = Callable[[Dict[str, Any], Dict[str, Any], random.Random, int], Dict[str, Any]]


class EnsembleMutator:
    """Breadth-first cheap mutator with stagnation-triggered frontier crossover escalation."""

    def __init__(
        self,
        *,
        target: str,
        cheap_fn: Optional[CheapMutateFn] = None,
        frontier_fn: Optional[FrontierCrossoverFn] = None,
    ) -> None:
        self.target = target
        self._cheap_fn = cheap_fn or (lambda spec, rng, isl: default_mutate_spec(spec, rng, island_id=isl))
        self._frontier_fn = frontier_fn or (lambda a, b, rng, _isl: _default_spec_crossover(a, b, rng, self.target))
        self.cheap_calls = 0
        self.frontier_calls = 0

    def mutate_cheap(self, parent: Dict[str, Any], rng: random.Random, island_id: int) -> Dict[str, Any]:
        self.cheap_calls += 1
        return self._cheap_fn(copy.deepcopy(parent), rng, island_id)

    def crossover_frontier(
        self, parent_a: Dict[str, Any], parent_b: Dict[str, Any], rng: random.Random, island_id: int
    ) -> Dict[str, Any]:
        self.frontier_calls += 1
        return self._frontier_fn(copy.deepcopy(parent_a), copy.deepcopy(parent_b), rng, island_id)


class AlphaEvolveRunner:
    """Coordinator linking SQLite MAP-Elites, sandboxed evaluator, ensemble mutator, and DPO export."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        target: str = "iq9075",
        axes: Optional[Sequence[FeatureAxis]] = None,
        num_islands: int = 4,
        migration_interval: int = 12,
        stagnation_threshold: int = 6,
        seed: int = 42,
        evaluator: Optional[Callable[[Dict[str, Any], str], SolarReceipt]] = None,
        mutator: Optional[EnsembleMutator] = None,
        dpo_exporter: Optional[DpoTraceExporter] = None,
    ) -> None:
        self.eval_fn = evaluator or (lambda spec, tgt: score_kernel(spec, target=tgt))
        self.mutator = mutator or EnsembleMutator(target=target)
        self.dpo_exporter = dpo_exporter
        self.archive = MapElitesArchive(
            db_path,
            target=target,
            axes=axes,
            num_islands=num_islands,
            migration_interval=migration_interval,
            stagnation_threshold=stagnation_threshold,
            seed=seed,
            eval_fn=self.eval_fn,
        )

    def close(self) -> None:
        self.archive.close()

    def __enter__(self) -> "AlphaEvolveRunner":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def run(self, seeds: Sequence[Dict[str, Any]], *, budget: int = 30) -> Dict[str, Any]:
        if not seeds:
            raise ValueError("seeds must contain at least one candidate")
        t0 = time.perf_counter()
        pending_escalations: Dict[int, Dict[str, Any]] = {}
        stagnation_signals: List[Dict[str, Any]] = []
        migrations: List[Dict[str, Any]] = []
        initial_best: Optional[float] = max((e["fitness"] for e in self.archive.elites()), default=None)
        evals_done = 0

        if self.archive.total_evals == 0:
            for seed_spec in seeds:
                if evals_done >= budget:
                    break
                isl = self.archive.total_evals % self.archive.num_islands
                res = self.archive.evaluate_and_insert(seed_spec, island_id=isl)
                evals_done += 1
                if res["valid"] and (initial_best is None or res["fitness"] > initial_best):
                    initial_best = float(res["fitness"])
                if res["stagnation_signal"] is not None:
                    sig = res["stagnation_signal"]
                    stagnation_signals.append(sig)
                    pending_escalations[isl] = sig

        while evals_done < budget:
            isl = self.archive.total_evals % self.archive.num_islands
            elites = self.archive.elites(island_id=isl)
            if isl in pending_escalations and len(pending_escalations[isl].get("parents", [])) >= 1:
                sig = pending_escalations.pop(isl)
                parents = sig["parents"]
                p_a = parents[0]
                p_b = parents[1] if len(parents) > 1 else parents[0]
                parent_spec = p_a["spec"]
                parent_fitness = float(p_a["fitness"])
                child_spec = self.mutator.crossover_frontier(p_a["spec"], p_b["spec"], self.archive.rng, isl)
                tier = "frontier_crossover"
            elif elites:
                chosen_elite = self.archive.rng.choice(elites)
                parent_spec = chosen_elite["spec"]
                parent_fitness = float(chosen_elite["fitness"])
                child_spec = self.mutator.mutate_cheap(parent_spec, self.archive.rng, isl)
                tier = "cheap"
            else:
                parent_spec = copy.deepcopy(seeds[self.archive.rng.randrange(len(seeds))])
                parent_fitness = float("-inf")
                child_spec = self.mutator.mutate_cheap(parent_spec, self.archive.rng, isl)
                tier = "cheap"

            res = self.archive.evaluate_and_insert(child_spec, island_id=isl)
            evals_done += 1
            if res["valid"] and self.dpo_exporter is not None and parent_fitness > float("-inf"):
                self.dpo_exporter.maybe_record(
                    target=self.archive.target,
                    island_id=isl,
                    niche=str(res["cell_key"]),
                    tier=tier,
                    parent_spec=parent_spec,
                    parent_fitness=parent_fitness,
                    child_spec=child_spec,
                    child_fitness=float(res["fitness"]),
                )
            if res["stagnation_signal"] is not None:
                sig = res["stagnation_signal"]
                stagnation_signals.append(sig)
                pending_escalations[isl] = sig
            if self.archive.total_evals % self.archive.migration_interval == 0:
                self.archive.generation += 1
                migs = self.archive.migrate_ring()
                if migs:
                    migrations.extend(migs)

        summary = self.archive.export_json(stagnation_signals=stagnation_signals, migrations=migrations)
        all_elites = self.archive.elites()
        final_best = max((e["fitness"] for e in all_elites), default=None)
        summary["runner"] = {
            "initial_best_fitness": round(initial_best, 6) if initial_best is not None else None,
            "final_best_fitness": round(final_best, 6) if final_best is not None else None,
            "improvement_delta": round(final_best - initial_best, 6) if (initial_best is not None and final_best is not None) else None,
            "cheap_calls": self.mutator.cheap_calls,
            "frontier_calls": self.mutator.frontier_calls,
            "stagnation_escalations": len(stagnation_signals),
            "dpo_pairs_exported": self.dpo_exporter.count if self.dpo_exporter is not None else 0,
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        return summary
