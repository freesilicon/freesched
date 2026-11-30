# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""SQLite WAL-backed MAP-Elites + multi-island evolutionary archive for freesilicon-twin."""

from __future__ import annotations

import bisect
import copy
import json
import random
import sqlite3
import time
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .receipt import SolarReceipt
from .roofline import score_kernel

EvalFn = Callable[[Dict[str, Any], str], SolarReceipt]
FitnessFn = Callable[[Dict[str, Any], SolarReceipt], float]
MutateFn = Callable[[Dict[str, Any], random.Random, int], Dict[str, Any]]
FeatureExtractor = Callable[[Dict[str, Any], SolarReceipt], float]

_DEFAULT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS islands (
    island_id INTEGER PRIMARY KEY,
    best_fitness REAL NOT NULL,
    evals_count INTEGER NOT NULL,
    evals_since_improvement INTEGER NOT NULL,
    stagnant INTEGER NOT NULL,
    last_escalation_eval INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS elites (
    island_id INTEGER NOT NULL,
    cell_key TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    verdict_json TEXT NOT NULL,
    fitness REAL NOT NULL,
    latency_us REAL NOT NULL,
    sram_bytes INTEGER NOT NULL,
    pct_sol REAL NOT NULL,
    features_json TEXT NOT NULL,
    generation INTEGER NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (island_id, cell_key)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    eval_index INTEGER NOT NULL,
    island_id INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _spec_hash(spec: Dict[str, Any]) -> str:
    return sha256(_canonical_json(spec).encode("utf-8")).hexdigest()[:16]


def _extract_metric(spec: Dict[str, Any], receipt: SolarReceipt, metric: str) -> float:
    """Resolve a scalar behavioral feature from receipt, checks, or candidate spec."""
    if metric == "sram_ratio":
        limit = receipt.sram_limit_bytes or 1
        sram = receipt.sram_bytes or 0
        return float(sram) / float(max(limit, 1))
    if hasattr(receipt, metric):
        val = getattr(receipt, metric)
        if val is not None and not isinstance(val, bool):
            return float(val)
    if metric in receipt.checks and not isinstance(receipt.checks[metric], bool):
        return float(receipt.checks[metric])
    if metric in spec and not isinstance(spec[metric], bool):
        return float(spec[metric])
    raise KeyError(f"Metric {metric!r} not found in receipt, checks, or spec")


@dataclass(frozen=True)
class FeatureAxis:
    """One behavioral dimension partitioned into discrete MAP-Elites bins."""

    name: str
    edges: Tuple[float, ...]
    metric: Optional[str] = None
    extractor: Optional[FeatureExtractor] = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if tuple(sorted(self.edges)) != tuple(self.edges):
            raise ValueError(f"FeatureAxis {self.name!r} edges must be sorted ascending")
        if self.metric is None and self.extractor is None:
            object.__setattr__(self, "metric", self.name)

    def bin_index(self, spec: Dict[str, Any], receipt: SolarReceipt) -> Tuple[int, float]:
        val = self.extractor(spec, receipt) if self.extractor is not None else _extract_metric(spec, receipt, self.metric or self.name)
        return bisect.bisect_right(self.edges, float(val)), float(val)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "edges": list(self.edges), "metric": self.metric or self.name}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureAxis":
        return cls(name=str(data["name"]), edges=tuple(float(x) for x in data["edges"]), metric=str(data.get("metric") or data["name"]))


@dataclass(frozen=True)
class StagnationSignal:
    """Escalation signal emitted when an island stalls without niche improvement."""

    island_id: int
    evals_since_improvement: int
    best_fitness: float
    parents: List[Dict[str, Any]]
    action: str = "escalate_to_frontier_crossover"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "island_id": self.island_id,
            "status": "stagnant",
            "action": self.action,
            "evals_since_improvement": self.evals_since_improvement,
            "best_fitness": round(self.best_fitness, 6),
            "parents": list(self.parents),
        }


def default_axes() -> List[FeatureAxis]:
    """Default 2D behavioral grid: SRAM footprint ratio x Speed-of-Light attainment."""
    return [
        FeatureAxis(name="sram_ratio", edges=(0.05, 0.25, 0.50, 0.75), metric="sram_ratio"),
        FeatureAxis(name="pct_sol", edges=(0.20, 0.40, 0.60, 0.80), metric="pct_sol"),
    ]


def default_mutate_spec(spec: Dict[str, Any], rng: random.Random, island_id: int = 0) -> Dict[str, Any]:
    """Deterministic hardware-schedule mutator across QCS9075, Tensor G5, Volcanic, and TPU profiles."""
    cand = copy.deepcopy(spec)
    target = str(cand.get("target", "")).lower()
    is_iq = target in ("iq9075", "iq-9075", "qcs9075", "qcom_iq9075", "qcom-iq9075") or "htp_count" in cand or "use_vtcm" in cand

    if is_iq:
        engine = str(cand.get("engine", "htp")).lower()
        knob = rng.choice(["htp_count", "dsp_threads", "use_vtcm", "clock_mode", "batch_dispatches", "engine"])
        if knob == "engine" and island_id % 2 == 1:
            engine = rng.choice(["htp", "adreno_vk"])
            cand["engine"] = engine
            knob = rng.choice(["htp_count", "dsp_threads", "use_vtcm", "clock_mode", "batch_dispatches"])
        if engine == "adreno_vk":
            cand["dtype"] = rng.choice(["INT8", "FP16"])
            cand.pop("use_vtcm", None)
            cand.pop("htp_count", None)
            cand.pop("dsp_threads", None)
        else:
            cand["engine"] = "htp"
            if knob == "htp_count":
                cand["htp_count"] = rng.choice([1, 2])
            elif knob == "dsp_threads":
                cand["dsp_threads"] = rng.choice([1, 2, 3, 4])
            elif knob == "use_vtcm":
                cand["use_vtcm"] = not bool(cand.get("use_vtcm", True))
            elif knob == "clock_mode":
                cand["clock_mode"] = rng.choice(["default", "turbo_plus"])
            elif knob == "batch_dispatches":
                cand["batch_dispatches"] = rng.choice([1, 2, 4, 8])
        return cand

    knob = rng.choice(["chained_in_sram", "num_chunks", "dtype", "prefill_m_threshold", "m_prefill"])
    if knob == "chained_in_sram":
        cand["chained_in_sram"] = not bool(cand.get("chained_in_sram", True))
    elif knob == "num_chunks":
        cand["num_chunks"] = rng.choice([1, 2, 4, 8, 11, 16])
    elif knob == "dtype":
        cand["dtype"] = rng.choice(["Q4_0", "INT8", "Q8_0", "FP16"])
    elif knob == "prefill_m_threshold":
        cand["prefill_m_threshold"] = rng.choice([16, 32, 64, 128, 256])
    else:
        cand["m_prefill"] = rng.choice([64, 128, 256, 512])
    return cand


class MapElitesArchive:
    """SQLite WAL-backed MAP-Elites + multi-island archive bolted onto freesilicon-twin."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        target: str = "iq9075",
        axes: Optional[Sequence[FeatureAxis]] = None,
        num_islands: int = 4,
        migration_interval: int = 16,
        migration_count: int = 2,
        stagnation_threshold: int = 12,
        seed: int = 42,
        eval_fn: Optional[EvalFn] = None,
        fitness_fn: Optional[FitnessFn] = None,
        mutate_fn: Optional[MutateFn] = None,
    ) -> None:
        if num_islands < 1:
            raise ValueError("num_islands must be >= 1")
        if migration_interval < 1 or migration_count < 1:
            raise ValueError("migration_interval and migration_count must be >= 1")
        if stagnation_threshold < 1:
            raise ValueError("stagnation_threshold must be >= 1")

        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_DEFAULT_SCHEMA_SQL)

        self.eval_fn: EvalFn = eval_fn or (lambda spec, tgt: score_kernel(spec, target=tgt))
        self.fitness_fn: FitnessFn = fitness_fn or (lambda _spec, rec: float(rec.reward))
        self.mutate_fn: MutateFn = mutate_fn or (lambda spec, rng, isl: default_mutate_spec(spec, rng, island_id=isl))

        existing_target = self._get_meta("target")
        if existing_target is None:
            self.target = target
            self.axes = list(axes) if axes is not None else default_axes()
            self.num_islands = num_islands
            self.migration_interval = migration_interval
            self.migration_count = migration_count
            self.stagnation_threshold = stagnation_threshold
            self.seed = seed
            self.total_evals = 0
            self.generation = 0
            self.rng = random.Random(seed)
            with self._conn:
                for isl in range(self.num_islands):
                    self._conn.execute(
                        "INSERT INTO islands(island_id, best_fitness, evals_count, evals_since_improvement, stagnant, last_escalation_eval) "
                        "VALUES (?, ?, 0, 0, 0, -1)",
                        (isl, float("-inf")),
                    )
                self._save_meta()
        else:
            self.target = existing_target
            axes_raw = json.loads(self._get_meta("axes_json") or "[]")
            self.axes = list(axes) if axes is not None else [FeatureAxis.from_dict(x) for x in axes_raw]
            self.num_islands = int(self._get_meta("num_islands") or num_islands)
            self.migration_interval = int(self._get_meta("migration_interval") or migration_interval)
            self.migration_count = int(self._get_meta("migration_count") or migration_count)
            self.stagnation_threshold = int(self._get_meta("stagnation_threshold") or stagnation_threshold)
            self.seed = int(self._get_meta("seed") or seed)
            self.total_evals = int(self._get_meta("total_evals") or 0)
            self.generation = int(self._get_meta("generation") or 0)
            self.rng = random.Random(self.seed)
            saved_rng = self._get_meta("rng_state_json")
            if saved_rng:
                version, internal, gauss = json.loads(saved_rng)
                self.rng.setstate((version, tuple(internal), gauss))

    def close(self) -> None:
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> "MapElitesArchive":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _get_meta(self, key: str) -> Optional[str]:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else None

    def _save_meta(self) -> None:
        version, internal, gauss = self.rng.getstate()
        pairs = {
            "target": self.target,
            "axes_json": _canonical_json([ax.to_dict() for ax in self.axes]),
            "num_islands": str(self.num_islands),
            "migration_interval": str(self.migration_interval),
            "migration_count": str(self.migration_count),
            "stagnation_threshold": str(self.stagnation_threshold),
            "seed": str(self.seed),
            "total_evals": str(self.total_evals),
            "generation": str(self.generation),
            "rng_state_json": json.dumps([version, list(internal), gauss]),
        }
        self._conn.executemany(
            "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            list(pairs.items()),
        )

    def _cell_for(self, spec: Dict[str, Any], receipt: SolarReceipt) -> Tuple[str, Dict[str, float]]:
        bins: List[int] = []
        feats: Dict[str, float] = {}
        for ax in self.axes:
            idx, val = ax.bin_index(spec, receipt)
            bins.append(idx)
            feats[ax.name] = round(val, 6)
        return ",".join(str(b) for b in bins), feats

    def _row_to_elite(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "island_id": int(row["island_id"]),
            "cell_key": str(row["cell_key"]),
            "spec_hash": str(row["spec_hash"]),
            "spec": json.loads(row["spec_json"]),
            "verdict": json.loads(row["verdict_json"]),
            "fitness": float(row["fitness"]),
            "latency_us": float(row["latency_us"]),
            "sram_bytes": int(row["sram_bytes"]),
            "pct_sol": float(row["pct_sol"]),
            "features": json.loads(row["features_json"]),
            "generation": int(row["generation"]),
        }

    def evaluate_and_insert(self, spec: Dict[str, Any], *, island_id: int = 0) -> Dict[str, Any]:
        """Evaluate one candidate deterministically via freesilicon-twin and update its island niche."""
        if not (0 <= island_id < self.num_islands):
            raise ValueError(f"island_id {island_id} out of range 0..{self.num_islands - 1}")
        cand = copy.deepcopy(spec)
        cand.setdefault("target", self.target)
        receipt = self.eval_fn(cand, self.target)
        fitness = float(self.fitness_fn(cand, receipt))
        cell_key, feats = self._cell_for(cand, receipt)
        shash = _spec_hash(cand)
        now = time.time()
        inserted = False
        improved_island = False

        with self._conn:
            self.total_evals += 1
            isl = self._conn.execute("SELECT * FROM islands WHERE island_id = ?", (island_id,)).fetchone()
            best_fit = float(isl["best_fitness"])
            evals_count = int(isl["evals_count"]) + 1
            since_imp = int(isl["evals_since_improvement"])
            last_esc = int(isl["last_escalation_eval"])

            if receipt.valid:
                existing = self._conn.execute(
                    "SELECT fitness FROM elites WHERE island_id = ? AND cell_key = ?",
                    (island_id, cell_key),
                ).fetchone()
                if existing is None or fitness > float(existing["fitness"]) + 1e-9:
                    inserted = True
                    self._conn.execute(
                        "INSERT INTO elites(island_id, cell_key, spec_hash, spec_json, verdict_json, fitness, latency_us, sram_bytes, pct_sol, features_json, generation, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(island_id, cell_key) DO UPDATE SET "
                        "spec_hash=excluded.spec_hash, spec_json=excluded.spec_json, verdict_json=excluded.verdict_json, "
                        "fitness=excluded.fitness, latency_us=excluded.latency_us, sram_bytes=excluded.sram_bytes, "
                        "pct_sol=excluded.pct_sol, features_json=excluded.features_json, generation=excluded.generation, updated_at=excluded.updated_at",
                        (
                            island_id,
                            cell_key,
                            shash,
                            _canonical_json(cand),
                            _canonical_json(receipt.to_verdict()),
                            fitness,
                            float(receipt.latency_us),
                            int(receipt.sram_bytes or 0),
                            float(receipt.pct_sol),
                            _canonical_json(feats),
                            self.generation,
                            now,
                        ),
                    )
                if fitness > best_fit + 1e-9:
                    best_fit = fitness
                    since_imp = 0
                    improved_island = True
                else:
                    since_imp += 1
            else:
                since_imp += 1

            stagnant = 1 if since_imp >= self.stagnation_threshold else 0
            self._conn.execute(
                "UPDATE islands SET best_fitness=?, evals_count=?, evals_since_improvement=?, stagnant=? WHERE island_id=?",
                (best_fit, evals_count, since_imp, stagnant, island_id),
            )
            self._save_meta()

        signal: Optional[StagnationSignal] = None
        if stagnant and last_esc < self.total_evals - self.stagnation_threshold:
            signal = self.check_stagnation(island_id, record_event=True)
        return {
            "island_id": island_id,
            "cell_key": cell_key,
            "features": feats,
            "valid": receipt.valid,
            "fitness": fitness,
            "latency_us": receipt.latency_us,
            "sram_bytes": int(receipt.sram_bytes or 0),
            "inserted": inserted,
            "improved_island": improved_island,
            "stagnation_signal": signal.to_dict() if signal is not None else None,
        }

    def select_diverse_parents(self, island_id: int, k: int = 2) -> List[Dict[str, Any]]:
        """Pick top-k elites maximizing fitness plus niche-cell diversity for frontier crossover."""
        rows = self._conn.execute(
            "SELECT * FROM elites WHERE island_id = ? ORDER BY fitness DESC, latency_us ASC",
            (island_id,),
        ).fetchall()
        if len(rows) < k:
            rows = self._conn.execute(
                "SELECT * FROM elites ORDER BY fitness DESC, latency_us ASC"
            ).fetchall()
        elites = [self._row_to_elite(r) for r in rows]
        if not elites:
            return []

        selected: List[Dict[str, Any]] = [elites[0]]
        used_hashes = {elites[0]["spec_hash"]}
        while len(selected) < k:
            best_cand: Optional[Dict[str, Any]] = None
            best_score = float("-inf")
            for cand in elites:
                if cand["spec_hash"] in used_hashes:
                    continue
                c_coords = [int(x) for x in cand["cell_key"].split(",")]
                min_dist = min(
                    sum(abs(a - b) for a, b in zip(c_coords, [int(x) for x in sel["cell_key"].split(",")]))
                    for sel in selected
                )
                score = cand["fitness"] + 0.15 * float(min_dist)
                if score > best_score:
                    best_score = score
                    best_cand = cand
            if best_cand is None:
                break
            selected.append(best_cand)
            used_hashes.add(best_cand["spec_hash"])
        return selected

    def check_stagnation(self, island_id: int, *, record_event: bool = False) -> Optional[StagnationSignal]:
        """Return a frontier-crossover escalation signal if the island has crossed stagnation_threshold."""
        isl = self._conn.execute("SELECT * FROM islands WHERE island_id = ?", (island_id,)).fetchone()
        if isl is None or not int(isl["stagnant"]):
            return None
        parents = self.select_diverse_parents(island_id, k=2)
        sig = StagnationSignal(
            island_id=island_id,
            evals_since_improvement=int(isl["evals_since_improvement"]),
            best_fitness=float(isl["best_fitness"]),
            parents=parents,
        )
        if record_event:
            with self._conn:
                self._conn.execute(
                    "UPDATE islands SET last_escalation_eval = ? WHERE island_id = ?",
                    (self.total_evals, island_id),
                )
                self._conn.execute(
                    "INSERT INTO events(eval_index, island_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                    (self.total_evals, island_id, "stagnation_escalation", _canonical_json(sig.to_dict()), time.time()),
                )
        return sig

    def migrate_ring(self) -> List[Dict[str, Any]]:
        """Periodic ring migration (island i -> (i + 1) % N) of top elites."""
        if self.num_islands < 2:
            return []
        migrations: List[Dict[str, Any]] = []
        snapshots: List[List[sqlite3.Row]] = [
            self._conn.execute(
                "SELECT * FROM elites WHERE island_id = ? ORDER BY fitness DESC, latency_us ASC LIMIT ?",
                (isl, self.migration_count),
            ).fetchall()
            for isl in range(self.num_islands)
        ]
        now = time.time()
        with self._conn:
            for src, rows in enumerate(snapshots):
                dst = (src + 1) % self.num_islands
                dst_isl = self._conn.execute("SELECT best_fitness FROM islands WHERE island_id = ?", (dst,)).fetchone()
                dst_best = float(dst_isl["best_fitness"])
                for row in rows:
                    existing = self._conn.execute(
                        "SELECT fitness FROM elites WHERE island_id = ? AND cell_key = ?",
                        (dst, row["cell_key"]),
                    ).fetchone()
                    fit = float(row["fitness"])
                    if existing is None or fit > float(existing["fitness"]) + 1e-9:
                        self._conn.execute(
                            "INSERT INTO elites(island_id, cell_key, spec_hash, spec_json, verdict_json, fitness, latency_us, sram_bytes, pct_sol, features_json, generation, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                            "ON CONFLICT(island_id, cell_key) DO UPDATE SET "
                            "spec_hash=excluded.spec_hash, spec_json=excluded.spec_json, verdict_json=excluded.verdict_json, "
                            "fitness=excluded.fitness, latency_us=excluded.latency_us, sram_bytes=excluded.sram_bytes, "
                            "pct_sol=excluded.pct_sol, features_json=excluded.features_json, generation=excluded.generation, updated_at=excluded.updated_at",
                            (
                                dst,
                                row["cell_key"],
                                row["spec_hash"],
                                row["spec_json"],
                                row["verdict_json"],
                                fit,
                                row["latency_us"],
                                row["sram_bytes"],
                                row["pct_sol"],
                                row["features_json"],
                                self.generation,
                                now,
                            ),
                        )
                        if fit > dst_best + 1e-9:
                            dst_best = fit
                            self._conn.execute(
                                "UPDATE islands SET best_fitness=?, evals_since_improvement=0, stagnant=0 WHERE island_id=?",
                                (dst_best, dst),
                            )
                        migrations.append({"from_island": src, "to_island": dst, "cell_key": str(row["cell_key"]), "fitness": fit})
            if migrations:
                self._conn.execute(
                    "INSERT INTO events(eval_index, island_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                    (self.total_evals, -1, "ring_migration", _canonical_json(migrations), now),
                )
            self._save_meta()
        return migrations

    def run(self, seeds: Sequence[Dict[str, Any]], *, budget: int = 40) -> Dict[str, Any]:
        """Run bounded evolutionary search across islands with deterministic RNG and periodic migration."""
        if not seeds:
            raise ValueError("seeds must contain at least one candidate spec")
        stagnation_signals: List[Dict[str, Any]] = []
        migrations_log: List[Dict[str, Any]] = []
        evals_done = 0

        if self.total_evals == 0:
            for seed_spec in seeds:
                if evals_done >= budget:
                    break
                isl = self.total_evals % self.num_islands
                res = self.evaluate_and_insert(seed_spec, island_id=isl)
                evals_done += 1
                if res["stagnation_signal"] is not None:
                    stagnation_signals.append(res["stagnation_signal"])

        while evals_done < budget:
            isl = self.total_evals % self.num_islands
            rows = self._conn.execute("SELECT spec_json FROM elites WHERE island_id = ? ORDER BY cell_key", (isl,)).fetchall()
            if rows:
                parent = json.loads(self.rng.choice(rows)["spec_json"])
            else:
                parent = copy.deepcopy(seeds[self.rng.randrange(len(seeds))])
            child = self.mutate_fn(parent, self.rng, isl)
            res = self.evaluate_and_insert(child, island_id=isl)
            evals_done += 1
            if res["stagnation_signal"] is not None:
                stagnation_signals.append(res["stagnation_signal"])
            if self.total_evals % self.migration_interval == 0:
                self.generation += 1
                migs = self.migrate_ring()
                if migs:
                    migrations_log.extend(migs)
                with self._conn:
                    self._save_meta()

        return self.export_json(stagnation_signals=stagnation_signals, migrations=migrations_log)

    def elites(self, island_id: Optional[int] = None) -> List[Dict[str, Any]]:
        if island_id is None:
            rows = self._conn.execute("SELECT * FROM elites ORDER BY island_id, fitness DESC, latency_us ASC").fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM elites WHERE island_id = ? ORDER BY fitness DESC, latency_us ASC", (island_id,)).fetchall()
        return [self._row_to_elite(r) for r in rows]

    def pareto_front(
        self,
        objectives: Tuple[str, ...] = ("latency_us", "sram_bytes"),
        minimize: Tuple[bool, ...] = (True, True),
    ) -> List[Dict[str, Any]]:
        """Compute non-dominated Pareto front across all valid archive elites."""
        dedup: Dict[str, Dict[str, Any]] = {}
        for item in self.elites():
            sh = item["spec_hash"]
            if sh not in dedup or item["fitness"] > dedup[sh]["fitness"]:
                dedup[sh] = item
        pool = list(dedup.values())

        def vals(entry: Dict[str, Any]) -> Tuple[float, ...]:
            out: List[float] = []
            for key, is_min in zip(objectives, minimize):
                raw = float(entry[key]) if key in entry else float(entry["verdict"].get(key, 0.0))
                out.append(raw if is_min else -raw)
            return tuple(out)

        front: List[Dict[str, Any]] = []
        for cand in pool:
            cv = vals(cand)
            dominated = False
            for other in pool:
                if other["spec_hash"] == cand["spec_hash"]:
                    continue
                ov = vals(other)
                if all(o <= c for o, c in zip(ov, cv)) and any(o < c for o, c in zip(ov, cv)):
                    dominated = True
                    break
            if not dominated:
                front.append(cand)
        front.sort(key=vals)
        return front

    def export_json(
        self,
        out_path: Optional[str | Path] = None,
        *,
        stagnation_signals: Optional[List[Dict[str, Any]]] = None,
        migrations: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Build (and optionally write) a JSON summary with islands, elites, and Pareto front."""
        islands_rows = self._conn.execute("SELECT * FROM islands ORDER BY island_id").fetchall()
        all_elites = self.elites()
        payload: Dict[str, Any] = {
            "schema_version": "freesilicon.map_elites.v1",
            "target": self.target,
            "seed": self.seed,
            "total_evals": self.total_evals,
            "generation": self.generation,
            "num_islands": self.num_islands,
            "axes": [ax.to_dict() for ax in self.axes],
            "elites_count": len(all_elites),
            "unique_niches_global": len({e["cell_key"] for e in all_elites}),
            "islands": [
                {
                    "island_id": int(r["island_id"]),
                    "best_fitness": None if r["best_fitness"] == float("-inf") else round(float(r["best_fitness"]), 6),
                    "evals_count": int(r["evals_count"]),
                    "evals_since_improvement": int(r["evals_since_improvement"]),
                    "stagnant": bool(r["stagnant"]),
                }
                for r in islands_rows
            ],
            "pareto_front": self.pareto_front(),
            "stagnation_signals": list(stagnation_signals or []),
            "migrations": list(migrations or []),
        }
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
