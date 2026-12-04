#!/usr/bin/env python3
"""Exact synthetic validation for RouteCert Theory V9.

The suite reads no project data.  It verifies the affine transport-gradient
identity, the rank-two adjoint, the exact Hilbert--Schmidt induced radius,
matrix-free power iteration, minimality, the product-norm fallback, a
task-null looseness construction, and robust posterior coverage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


TOL_IDENTITY = 2.0e-10
TOL_RADIUS = 2.0e-8
TOL_BOUND = 2.0e-10


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def spectral_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.svd(matrix, compute_uv=False)[0])


def normalize(vector: np.ndarray) -> np.ndarray:
    value = float(np.linalg.norm(vector))
    if value == 0.0:
        raise ValueError("Cannot normalize a zero vector")
    return vector / value


@dataclass
class System:
    l_previous: np.ndarray
    l_current: np.ndarray
    task: np.ndarray
    state: np.ndarray
    nu: float

    @property
    def q(self) -> np.ndarray:
        return self.l_previous @ self.state

    def z(self, transport: np.ndarray) -> np.ndarray:
        residual = (
            self.l_current @ transport @ self.state
            - transport @ self.q
        )
        return self.nu * self.l_current.T @ self.task @ residual

    def apply_j(self, error: np.ndarray) -> np.ndarray:
        return self.nu * self.l_current.T @ self.task @ (
            self.l_current @ error @ self.state - error @ self.q
        )

    def apply_j_star(self, direction: np.ndarray) -> np.ndarray:
        first = self.l_current.T @ self.task @ self.l_current @ direction
        second = self.task @ self.l_current @ direction
        return self.nu * (
            np.outer(first, self.state) - np.outer(second, self.q)
        )

    def explicit_jacobian(self) -> np.ndarray:
        target = self.l_current.shape[0]
        source = self.l_previous.shape[0]
        columns = []
        for row in range(target):
            for column in range(source):
                basis = np.zeros((target, source), dtype=np.float64)
                basis[row, column] = 1.0
                columns.append(self.apply_j(basis))
        return np.column_stack(columns)

    def product_relaxation(self) -> float:
        return (
            self.nu
            * spectral_norm(self.l_current)
            * spectral_norm(self.task)
            * (
                spectral_norm(self.l_current)
                + spectral_norm(self.l_previous)
            )
            * float(np.linalg.norm(self.state))
        )


def make_system(rng: np.random.Generator, source: int, target: int) -> System:
    raw_previous = rng.normal(size=(source, source))
    raw_current = rng.normal(size=(target, target))
    l_previous = raw_previous / max(spectral_norm(raw_previous), 1.0e-12)
    l_current = raw_current / max(spectral_norm(raw_current), 1.0e-12)
    task_factor = rng.normal(size=(target, target))
    task = task_factor.T @ task_factor
    task /= max(spectral_norm(task), 1.0e-12)
    state = normalize(rng.normal(size=source))
    nu = float(rng.uniform(0.2, 1.5))
    return System(l_previous, l_current, task, state, nu)


def power_radius(
    system: System,
    rng: np.random.Generator,
    iterations: int = 400,
) -> float:
    target = system.l_current.shape[0]
    direction = normalize(rng.normal(size=target))
    eigenvalue = 0.0
    for _ in range(iterations):
        pushed = system.apply_j(system.apply_j_star(direction))
        magnitude = float(np.linalg.norm(pushed))
        if magnitude <= 1.0e-18:
            return 0.0
        direction = pushed / magnitude
        eigenvalue = float(
            direction @ system.apply_j(system.apply_j_star(direction))
        )
    return math.sqrt(max(eigenvalue, 0.0))


def task_null_check() -> dict[str, float | bool]:
    l_current = np.diag([1.0, 0.0])
    l_previous = np.eye(2)
    task = np.diag([0.0, 1.0])
    state = np.array([1.0, 0.0])
    system = System(l_previous, l_current, task, state, 1.0)
    exact = spectral_norm(system.explicit_jacobian())
    product = system.product_relaxation()
    return {
        "exact_radius": exact,
        "product_relaxation": product,
        "exact_zero": exact <= TOL_IDENTITY,
        "product_positive": product > 0.5,
    }


def one_replicate(
    replicate: int,
    rng: np.random.Generator,
) -> dict[str, float | int | bool]:
    source = int(rng.integers(3, 8))
    target = int(rng.integers(3, 9))
    system = make_system(rng, source, target)
    point = rng.normal(size=(target, source))
    error = rng.normal(size=(target, source))
    probe = rng.normal(size=target)

    affine_error = float(
        np.linalg.norm(
            system.z(point + error)
            - system.z(point)
            - system.apply_j(error)
        )
    )
    adjoint_error = abs(
        float(probe @ system.apply_j(error))
        - float(np.sum(system.apply_j_star(probe) * error))
    )

    explicit = system.explicit_jacobian()
    left, singular_values, right_transpose = np.linalg.svd(
        explicit, full_matrices=False
    )
    del left
    exact_radius = float(singular_values[0])
    power = power_radius(system, rng)
    power_error = abs(power - exact_radius)

    maximizing_error = right_transpose[0].reshape(target, source)
    attainment_error = abs(
        float(np.linalg.norm(system.apply_j(maximizing_error)))
        - exact_radius
    )

    radius = float(rng.uniform(0.01, 0.5))
    sampled_error = normalize(rng.normal(size=(target, source)).ravel())
    sampled_error = radius * sampled_error.reshape(target, source)
    sampled_shift = float(np.linalg.norm(system.apply_j(sampled_error)))
    exact_budget = radius * exact_radius
    product_budget = radius * system.product_relaxation()

    z_point = system.z(point)
    z_true = system.z(point + sampled_error)
    task_gradient_slack = (
        float(np.linalg.norm(z_point)) + exact_budget
        - float(np.linalg.norm(z_true))
    )

    hessian_factor = rng.normal(size=(target, target))
    hessian = hessian_factor.T @ hessian_factor + 0.5 * np.eye(target)
    eigenvalues = np.linalg.eigvalsh(hessian)
    curvature = float(eigenvalues[0])
    displacement = np.linalg.solve(hessian, z_true)
    posterior_bound = (
        float(np.linalg.norm(z_point)) + exact_budget
    ) / curvature
    posterior_slack = posterior_bound - float(np.linalg.norm(displacement))

    return {
        "replicate": replicate,
        "source_nodes": source,
        "target_nodes": target,
        "affine_error": affine_error,
        "adjoint_error": adjoint_error,
        "exact_hs_radius": exact_radius,
        "power_hs_radius": power,
        "power_radius_error": power_error,
        "attainment_error": attainment_error,
        "product_relaxation": system.product_relaxation(),
        "product_to_exact_ratio": (
            system.product_relaxation() / max(exact_radius, 1.0e-18)
        ),
        "sample_radius": radius,
        "sample_shift": sampled_shift,
        "exact_budget": exact_budget,
        "product_budget": product_budget,
        "exact_radius_violation": sampled_shift > exact_budget + TOL_BOUND,
        "product_bound_violation": sampled_shift > product_budget + TOL_BOUND,
        "task_gradient_slack": task_gradient_slack,
        "task_gradient_bound_violation": task_gradient_slack < -TOL_BOUND,
        "curvature_lower": curvature,
        "posterior_slack": posterior_slack,
        "posterior_bound_violation": posterior_slack < -TOL_BOUND,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--replicates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_path = Path(__file__).resolve()
    script_digest = sha256(script_path)
    replicates = args.replicates or (20 if args.mode == "smoke" else 500)
    out_dir = args.out_dir.resolve()
    if out_dir == Path("/") or len(out_dir.parts) < 4:
        raise RuntimeError(f"Unsafe output directory: {out_dir}")
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(out_dir)
        shutil.rmtree(out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    log_path = temporary / "audit.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    logger = logging.getLogger("routecert-v9")
    logger.info(
        "Theory V9 exact transport geometry start: mode=%s replicates=%d seed=%d",
        args.mode,
        replicates,
        args.seed,
    )

    rng = np.random.default_rng(args.seed)
    rows = [one_replicate(index, rng) for index in range(replicates)]
    null_check = task_null_check()

    count = lambda key: sum(bool(row[key]) for row in rows)
    summary = {
        "created_utc": utc_now(),
        "scope": "exact synthetic Theory V9 validation only; no project data read",
        "mode": args.mode,
        "replicates": replicates,
        "seed": args.seed,
        "script": str(script_path),
        "script_sha256": script_digest,
        "rows": len(rows),
        "maximum_affine_error": max(float(row["affine_error"]) for row in rows),
        "maximum_adjoint_error": max(float(row["adjoint_error"]) for row in rows),
        "maximum_power_radius_error": max(
            float(row["power_radius_error"]) for row in rows
        ),
        "maximum_attainment_error": max(
            float(row["attainment_error"]) for row in rows
        ),
        "exact_radius_violations": count("exact_radius_violation"),
        "product_bound_violations": count("product_bound_violation"),
        "task_gradient_bound_violations": count(
            "task_gradient_bound_violation"
        ),
        "posterior_bound_violations": count("posterior_bound_violation"),
        "median_product_to_exact_ratio": float(
            np.median([float(row["product_to_exact_ratio"]) for row in rows])
        ),
        "maximum_product_to_exact_ratio": max(
            float(row["product_to_exact_ratio"]) for row in rows
        ),
        "task_null_construction": null_check,
    }
    checks = {
        "affine_identity": summary["maximum_affine_error"] <= TOL_IDENTITY,
        "adjoint_identity": summary["maximum_adjoint_error"] <= TOL_IDENTITY,
        "matrix_free_radius": summary["maximum_power_radius_error"] <= TOL_RADIUS,
        "minimal_radius_attained": summary["maximum_attainment_error"] <= TOL_RADIUS,
        "zero_exact_radius_violations": summary["exact_radius_violations"] == 0,
        "zero_product_bound_violations": summary["product_bound_violations"] == 0,
        "zero_task_gradient_bound_violations": (
            summary["task_gradient_bound_violations"] == 0
        ),
        "zero_posterior_bound_violations": (
            summary["posterior_bound_violations"] == 0
        ),
        "task_null_exact_radius_zero": bool(null_check["exact_zero"]),
        "task_null_product_relaxation_positive": bool(
            null_check["product_positive"]
        ),
    }
    summary["checks"] = checks
    summary["passed"] = all(checks.values())

    write_csv(temporary / "replicate_level_results.csv", rows)
    (temporary / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    seed_manifest = {
        "seed": args.seed,
        "numpy_version": np.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "pid": os.getpid(),
        "script": str(script_path),
        "script_sha256": script_digest,
    }
    (temporary / "seed_manifest.json").write_text(
        json.dumps(seed_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status = "PASS" if summary["passed"] else "FAIL"
    report = f"""# RouteCert Theory V9 exact transport geometry

Created at: {summary['created_utc']}

Decision: **{status}**

- Replicates: {replicates}
- Maximum affine error: {summary['maximum_affine_error']:.12g}
- Maximum adjoint error: {summary['maximum_adjoint_error']:.12g}
- Maximum matrix-free radius error: {summary['maximum_power_radius_error']:.12g}
- Exact-radius violations: {summary['exact_radius_violations']}
- Product-bound violations: {summary['product_bound_violations']}
- Posterior-bound violations: {summary['posterior_bound_violations']}
- Median product/exact ratio: {summary['median_product_to_exact_ratio']:.6g}
- Task-null exact radius: {null_check['exact_radius']:.12g}
- Task-null product relaxation: {null_check['product_relaxation']:.12g}

This is exact synthetic theorem-to-code validation. It is not a natural-domain
performance experiment.
"""
    (temporary / "FROZEN_STATUS.md").write_text(report, encoding="utf-8")

    manifest = {}
    for path in sorted(temporary.iterdir()):
        if path.is_file():
            manifest[path.name] = sha256(path)
    (temporary / "output_sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    temporary.rename(out_dir)
    logger.info("Theory V9 suite decision: %s", status)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Output: {out_dir}")
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
