#!/usr/bin/env python3
"""Controlled convergence and runtime audit for the Hilbert--Schmidt radius.

For small systems the script compares matrix-free power iteration with an
explicit SVD of the transport Jacobian. For larger systems it compares shorter
runs with an 800-iteration matrix-free reference. It reports iteration count,
absolute/relative error, and wall-clock time. No project data are read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--small-sizes", default="8,16,32,64")
    p.add_argument("--large-sizes", default="128,256,512")
    p.add_argument("--iterations", default="5,10,20,50,100,200,400")
    p.add_argument("--reference-iterations", type=int, default=800)
    p.add_argument("--replicates", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260724)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows: raise RuntimeError("No rows")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def spectral_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.svd(matrix, compute_uv=False)[0])


def normalize(vector: np.ndarray) -> np.ndarray:
    value = float(np.linalg.norm(vector))
    if value <= 1e-18: raise RuntimeError("zero vector")
    return vector / value


@dataclass
class System:
    l_prev: np.ndarray
    l_cur: np.ndarray
    task: np.ndarray
    state: np.ndarray
    nu: float

    @property
    def q(self) -> np.ndarray:
        return self.l_prev @ self.state

    @property
    def a(self) -> np.ndarray:
        # A = nu L_cur^T Pi L_cur.
        return self.nu * self.l_cur.T @ self.task @ self.l_cur

    @property
    def b(self) -> np.ndarray:
        # B = nu L_cur^T Pi.
        return self.nu * self.l_cur.T @ self.task

    def j(self, error: np.ndarray) -> np.ndarray:
        return self.a @ (error @ self.state) - self.b @ (error @ self.q)

    def j_star(self, direction: np.ndarray) -> np.ndarray:
        return (
            np.outer(self.a.T @ direction, self.state)
            - np.outer(self.b.T @ direction, self.q)
        )

    def jj_star(self, direction: np.ndarray) -> np.ndarray:
        # Apply J J* without materializing the n-by-n adjoint matrix.
        av = self.a.T @ direction
        bv = self.b.T @ direction
        x = self.state
        q = self.q
        ex = av * float(x @ x) - bv * float(q @ x)
        eq = av * float(x @ q) - bv * float(q @ q)
        return self.a @ ex - self.b @ eq

    def explicit(self) -> np.ndarray:
        # Row-major vec(E): for E_ij, J(E_ij)=x_j A[:,i]-q_j B[:,i].
        blocks = [
            np.outer(self.a[:, i], self.state)
            - np.outer(self.b[:, i], self.q)
            for i in range(self.l_cur.shape[0])
        ]
        return np.concatenate(blocks, axis=1)


def make_system(rng: np.random.Generator, n: int) -> System:
    lp = rng.normal(size=(n, n)); lc = rng.normal(size=(n, n))
    lp /= max(spectral_norm(lp), 1e-12); lc /= max(spectral_norm(lc), 1e-12)
    factor = rng.normal(size=(n, min(n, 8)))
    task = factor @ factor.T; task /= max(spectral_norm(task), 1e-12)
    state = normalize(rng.normal(size=n))
    return System(lp, lc, task, state, float(rng.uniform(0.5, 1.5)))


def power_radius(system: System, start: np.ndarray, iterations: int) -> tuple[float, float]:
    direction = normalize(start.copy())
    t0 = time.perf_counter_ns(); eigenvalue = 0.0
    for _ in range(iterations):
        pushed = system.jj_star(direction)
        mag = float(np.linalg.norm(pushed))
        if mag <= 1e-18:
            return 0.0, (time.perf_counter_ns() - t0) / 1e6
        direction = pushed / mag
        eigenvalue = float(direction @ system.jj_star(direction))
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    return math.sqrt(max(eigenvalue, 0.0)), elapsed_ms


def quantiles(values):
    a = np.asarray(values, float)
    return {"median": float(np.median(a)), "q95": float(np.quantile(a, .95)), "max": float(np.max(a))}


def main() -> None:
    args = parse_args()
    small = [int(x) for x in args.small_sizes.split(",") if x]
    large = [int(x) for x in args.large_sizes.split(",") if x]
    iterations = [int(x) for x in args.iterations.split(",") if x]
    if max(iterations) > args.reference_iterations:
        raise ValueError("reference iterations must be >= tested iterations")
    out = args.out_dir.resolve(); tmp = out.with_name(out.name + ".tmp")
    for path in (out, tmp):
        if path.exists():
            if not args.overwrite: raise FileExistsError(path)
            shutil.rmtree(path)
    tmp.mkdir(parents=True)

    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    for n in small + large:
        for rep in range(args.replicates):
            system = make_system(rng, n)
            start = rng.normal(size=n)
            _ = system.jj_star(normalize(start))  # untimed BLAS/cache warm-up
            explicit_value = None; explicit_ms = None
            if n in small:
                t0 = time.perf_counter_ns(); explicit = system.explicit(); explicit_value = spectral_norm(explicit); explicit_ms = (time.perf_counter_ns()-t0)/1e6
                reference = explicit_value; reference_type = "explicit_svd"
            else:
                reference, reference_ms = power_radius(system, start, args.reference_iterations)
                explicit_ms = reference_ms; reference_type = f"power_{args.reference_iterations}"
            for it in iterations:
                estimate, elapsed_ms = power_radius(system, start, it)
                abs_err = abs(estimate - reference)
                rel_err = abs_err / max(abs(reference), 1e-18)
                rows.append({
                    "nodes": n,
                    "replicate": rep,
                    "iterations": it,
                    "reference_type": reference_type,
                    "reference_radius": reference,
                    "estimated_radius": estimate,
                    "absolute_error": abs_err,
                    "relative_error": rel_err,
                    "power_runtime_ms": elapsed_ms,
                    "reference_runtime_ms": explicit_ms,
                })
    write_csv(tmp / "replicate_level_results.csv", rows)

    grouped: list[dict[str, Any]] = []
    for n in small + large:
        for it in iterations:
            group = [r for r in rows if r["nodes"] == n and r["iterations"] == it]
            grouped.append({
                "nodes": n,
                "iterations": it,
                "reference_type": group[0]["reference_type"],
                "relative_error_median": quantiles([r["relative_error"] for r in group])["median"],
                "relative_error_q95": quantiles([r["relative_error"] for r in group])["q95"],
                "absolute_error_max": quantiles([r["absolute_error"] for r in group])["max"],
                "runtime_ms_median": quantiles([r["power_runtime_ms"] for r in group])["median"],
                "runtime_ms_q95": quantiles([r["power_runtime_ms"] for r in group])["q95"],
                "reference_runtime_ms_median": quantiles([r["reference_runtime_ms"] for r in group])["median"],
            })
    write_csv(tmp / "convergence_runtime_summary.csv", grouped)

    audit_iteration = 100 if 100 in iterations else max(iterations)
    target_rows = [r for r in grouped if r["iterations"] == audit_iteration]
    small_target_rows = [r for r in target_rows if r["nodes"] in small]
    checks = {
        "all_values_finite": bool(np.isfinite(np.asarray([[r["reference_radius"], r["estimated_radius"], r["relative_error"], r["power_runtime_ms"]] for r in rows])).all()),
        "small_system_target_rows_present": bool(len(small_target_rows) == len(small)),
        "small_target_iter_q95_relative_error_below_1e-6": bool(
            small_target_rows and all(r["relative_error_q95"] <= 1e-6 for r in small_target_rows)
        ),
        "runtime_positive": bool(all(r["runtime_ms_median"] > 0 for r in grouped)),
    }
    result = {
        "created_utc": utc_now(),
        "decision": "PASS_EXACT_RADIUS_CONVERGENCE_RUNTIME_AUDIT" if all(checks.values()) else "REVIEW_EXACT_RADIUS_CONVERGENCE_RUNTIME_AUDIT",
        "scope": "controlled matrix-free Hilbert--Schmidt radius convergence/runtime audit; no project performance data",
        "small_sizes": small,
        "large_sizes": large,
        "iterations": iterations,
        "reference_iterations": args.reference_iterations,
        "audit_iteration": audit_iteration,
        "replicates": args.replicates,
        "hard_checks": checks,
        "grouped_file": "convergence_runtime_summary.csv",
    }
    write_json(tmp / "summary.json", result)
    write_json(tmp / "environment.json", {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "thread_environment": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    })
    (tmp / "FROZEN_STATUS.md").write_text(
        "# Exact radius convergence/runtime audit v1\n\n"
        f"Decision: **{result['decision']}**\n\n"
        "Small systems use explicit SVD; large systems use an 800-iteration matrix-free reference.\n",
        encoding="utf-8",
    )
    manifest = {p.name: sha256_file(p) for p in sorted(tmp.iterdir()) if p.is_file() and p.name != "output_sha256_manifest.json"}
    write_json(tmp / "output_sha256_manifest.json", manifest)
    os.replace(tmp, out)
    print(json.dumps(result, indent=2)); print("Output:", out)


if __name__ == "__main__":
    main()
