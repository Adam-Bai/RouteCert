#!/usr/bin/env python3
"""One-shot, fail-closed reviewer-closure audit for RouteCert.

This script only analyzes already exposed development/validation mechanism
records. It does not open a protected split unless explicitly authorized.
It produces:

1. Per-episode certificate/displacement ratios and slack distributions.
2. Frozen/descriptive ceiling certify-refuse operating points.
3. A one-sided finite-sample upper bound on the observed violation rate.
4. Equal-budget refresh-policy comparisons, including explicitly labelled
   FreshGNN-inspired criteria and a REST-inspired periodic policy when the
   required columns exist.
5. Required-object provenance, projector diagnostics, curvature
   verifiability, and a beta-mixing failure-probability contract.

FreshGNN and REST are training systems. The policy rows produced here are
criterion-level, exposed-adapter comparisons, not full reimplementations.
Natural nonidentity transport and natural full-certificate coverage are never
inferred from artificial sensor retention.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


PROTECTED_NAMES = {"test", "lockbox", "protected", "heldout", "holdout"}


def norm_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def to_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def quantiles(values: Iterable[float]) -> dict[str, float | None]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {key: None for key in ("min", "q05", "q25", "median", "q75", "q95", "max")}
    levels = {
        "min": 0.0,
        "q05": 0.05,
        "q25": 0.25,
        "median": 0.50,
        "q75": 0.75,
        "q95": 0.95,
        "max": 1.0,
    }
    return {key: float(np.quantile(array, level)) for key, level in levels.items()}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    headers: list[str] = []
    for row in rows:
        for key in row:
            if key not in headers:
                headers.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def resolve_column(headers: Sequence[str], candidates: Sequence[str]) -> str | None:
    normalized = {norm_name(header): header for header in headers}
    for candidate in candidates:
        key = norm_name(candidate)
        if key in normalized:
            return normalized[key]
    return None


def find_episode_table(root: Path) -> Path:
    preferred = [
        root / "traffic_routecert_v4_episode_contract.csv",
        root / "episode_certificate_table.csv",
        root / "validation_episode_certificate_table.csv",
        root / "episode_contract.csv",
    ]
    for path in preferred:
        if path.is_file():
            return path
    candidates = sorted(root.rglob("*.csv"))
    ranked = [
        path
        for path in candidates
        if any(token in path.name.lower() for token in ("episode", "certificate", "contract"))
    ]
    if ranked:
        return ranked[0]
    raise FileNotFoundError(f"No episode-level CSV found under {root}")


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        headers = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    if not headers or not rows:
        raise ValueError(f"Episode table is empty or malformed: {path}")
    return headers, rows


def one_sided_zero_violation_upper(n: int, alpha: float) -> float | None:
    if n <= 0:
        return None
    return float(1.0 - alpha ** (1.0 / n))


def percentile_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    if values.size <= 1:
        return np.zeros_like(values)
    return ranks / float(values.size - 1)


@dataclass
class Columns:
    split: str | None
    identifier: str | None
    displacement: str
    separated: str
    joint: str | None
    raw: str | None
    omega: str | None
    z: str | None
    age: str | None
    gradient: str | None
    hidden: str | None
    curvature: str | None
    rollout: str | None


def resolve_columns(headers: Sequence[str]) -> Columns:
    def r(names: Sequence[str]) -> str | None:
        return resolve_column(headers, names)

    displacement = r(
        [
            "loss_displacement",
            "horizon_loss_displacement",
            "future_loss_displacement",
            "actual_loss_displacement",
            "observed_loss_displacement",
            "absolute_loss_displacement",
            "delta_ell_h",
            "delta_loss",
            "loss_delta",
        ]
    )
    separated = r(
        [
            # Frozen calibration certificate used by the completed 207 audit.
            "certificate_routecert_frozen_calibration",
            # Development-only diagnostic retained as a fallback.
            "certificate_routecert_development",
            "separated_certificate",
            "separated_bound",
            "separated_certificate_width",
            "certificate_bound",
            "loss_certificate",
            "certificate_width",
            "bound_width",
            "c_h_delta",
        ]
    )
    if displacement is None or separated is None:
        raise KeyError(
            "Cannot resolve required displacement/separated-bound columns. "
            f"Available headers: {list(headers)}"
        )
    return Columns(
        split=r(["split", "data_split", "partition", "subset"]),
        identifier=r(["episode_id", "row_id", "anchor_id", "id", "episode"]),
        displacement=displacement,
        separated=separated,
        joint=r(
            [
                # Current exposed cancellation-aware horizon certificate.
                "certificate_oracle_horizon",
                "certificate_gradient_exact",
                "joint_gradient_certificate",
                "joint_certificate",
                "joint_bound",
                "joint_certificate_width",
                "cancellation_aware_certificate",
                "cancellation_aware_bound",
            ]
        ),
        raw=r(
            [
                "raw_operator_drift",
                "raw_graph_drift",
                "operator_drift",
                "raw_drift",
                "graph_drift",
            ]
        ),
        omega=r(
            [
                "omega_norm",
                "omega_norm_reconstructed",
                "evidence_defect_norm",
                "realized_defect_norm",
                "state_realized_defect",
            ]
        ),
        z=r(["z_norm", "task_visible_z_norm", "task_visible_defect"]),
        age=r(["staleness", "history_age", "embedding_age", "age", "steps_since_refresh"]),
        gradient=r(
            [
                "gradient_norm",
                "grad_norm",
                "historical_embedding_gradient_norm",
                "stability_gradient_norm",
            ]
        ),
        hidden=r(["hidden_state_drift", "hidden_update_norm", "state_drift"]),
        curvature=r(
            [
                "curvature_path_min",
                "segment_curvature_min",
                "exact_min_curvature",
                "minimum_curvature",
                "curvature_min",
            ]
        ),
        rollout=r(["rollout_lipschitz", "l_r_h", "rollout_constant"]),
    )


def filter_rows(
    rows: list[dict[str, str]],
    columns: Columns,
    split: str,
    allow_protected: bool,
) -> list[dict[str, str]]:
    if norm_name(split) in PROTECTED_NAMES and not allow_protected:
        raise PermissionError(
            f"Refusing protected split '{split}'. Pass --allow-protected-split only "
            "after every policy, ceiling, and endpoint is frozen."
        )
    if columns.split is None:
        return rows
    selected = [row for row in rows if norm_name(row.get(columns.split, "")) == norm_name(split)]
    if not selected:
        values = sorted({row.get(columns.split, "") for row in rows})
        raise ValueError(f"No rows for split={split!r}; available split values={values}")
    return selected


def numeric_vector(rows: list[dict[str, str]], column: str) -> np.ndarray:
    result = np.asarray([to_float(row.get(column)) for row in rows], dtype=object)
    if any(value is None for value in result):
        bad = sum(value is None for value in result)
        raise ValueError(f"Column {column!r} contains {bad} missing/non-finite values")
    return result.astype(np.float64)


def branch_metrics(displacement: np.ndarray, bound: np.ndarray) -> dict[str, Any]:
    tolerance = 1e-12 * np.maximum(1.0, np.maximum(np.abs(displacement), np.abs(bound)))
    violations = displacement > bound + tolerance
    positive = displacement > 0.0
    ratio = bound[positive] / displacement[positive]
    slack = bound - displacement
    tightness = np.divide(
        displacement,
        bound,
        out=np.zeros_like(displacement),
        where=bound > 0.0,
    )
    zero_bound_positive_displacement = int(np.sum((bound <= 0.0) & positive))
    return {
        "rows": int(displacement.size),
        "violations": int(np.sum(violations)),
        "coverage": float(1.0 - np.mean(violations)),
        "zero_displacement_rows": int(np.sum(~positive)),
        "positive_displacement_rows": int(np.sum(positive)),
        "bound": quantiles(bound),
        "displacement": quantiles(displacement),
        "slack_bound_minus_displacement": quantiles(slack),
        "bound_over_displacement_positive_rows": quantiles(ratio),
        "log10_bound_over_displacement_positive_rows": quantiles(np.log10(ratio)),
        "displacement_over_bound": quantiles(tightness),
        "zero_bound_positive_displacement_rows": zero_bound_positive_displacement,
    }


def load_ceiling(operational_root: Path) -> tuple[float | None, str]:
    path = operational_root / "certificate_ceiling_sensitivity.csv"
    if not path.is_file():
        return None, "unavailable"
    headers, rows = read_csv_rows(path)
    q_col = resolve_column(headers, ["ceiling_source", "source", "quantile"])
    c_col = resolve_column(headers, ["ceiling", "certificate_ceiling", "value"])
    if c_col is None:
        return None, "unavailable"
    preferred = []
    if q_col is not None:
        preferred = [row for row in rows if "0.95" in str(row.get(q_col, ""))]
    row = preferred[-1] if preferred else rows[-1]
    value = to_float(row.get(c_col))
    if value is None:
        return None, "unavailable"
    return value, "descriptive_validation_q95_not_preregistered"


def ceiling_metrics(
    displacement: np.ndarray,
    bound: np.ndarray,
    ceiling: float,
) -> dict[str, Any]:
    admitted = bound <= ceiling
    n = int(bound.size)
    admitted_n = int(np.sum(admitted))
    violations = int(np.sum(displacement[admitted] > bound[admitted] + 1e-12))
    return {
        "ceiling": float(ceiling),
        "rows": n,
        "certified_rows": admitted_n,
        "refused_rows": n - admitted_n,
        "certified_fraction": float(admitted_n / n),
        "refused_fraction": float(1.0 - admitted_n / n),
        "violations_among_certified": violations,
    }


def score_columns(columns: Columns) -> list[tuple[str, str]]:
    pairs = [
        ("routecert_separated", columns.separated),
        ("routecert_joint", columns.joint),
        ("raw_graph_drift", columns.raw),
        ("state_realized_omega", columns.omega),
        ("task_visible_z", columns.z),
        ("history_age", columns.age),
        ("gradient_stability", columns.gradient),
        ("hidden_state_drift", columns.hidden),
    ]
    return [(name, column) for name, column in pairs if column is not None]


def refresh_policy_rows(
    rows: list[dict[str, str]],
    columns: Columns,
    displacement: np.ndarray,
    budgets: list[float],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    scores: dict[str, np.ndarray] = {}
    sources: dict[str, str] = {}
    for name, column in score_columns(columns):
        try:
            scores[name] = numeric_vector(rows, column)
            sources[name] = column
        except ValueError:
            continue
    if columns.age is not None and columns.gradient is not None:
        try:
            age = numeric_vector(rows, columns.age)
            grad = numeric_vector(rows, columns.gradient)
            scores["freshgnn_inspired_age_plus_gradient"] = (
                percentile_rank(age) + percentile_rank(grad)
            ) / 2.0
            sources["freshgnn_inspired_age_plus_gradient"] = (
                f"rank({columns.age}) + rank({columns.gradient}); criterion-level proxy"
            )
        except ValueError:
            pass

    n = displacement.size
    total = float(np.sum(displacement))
    result: list[dict[str, Any]] = []
    chronological = np.arange(n)
    for budget in budgets:
        k = max(1, min(n, int(round(budget * n))))
        oracle_idx = np.argsort(-displacement, kind="mergesort")[:k]
        oracle_residual = float(total - np.sum(displacement[oracle_idx]))
        random_expected = float(total * (1.0 - k / n))

        periodic_idx = np.unique(np.linspace(0, n - 1, k, dtype=int))
        periodic_residual = float(total - np.sum(displacement[periodic_idx]))
        result.append(
            {
                "policy": "rest_inspired_periodic_refresh",
                "policy_scope": "criterion-level exposed-adapter comparison; not REST training",
                "budget_fraction": float(k / n),
                "refreshed_rows": int(periodic_idx.size),
                "residual_displacement_mass": periodic_residual,
                "residual_fraction_of_no_refresh": periodic_residual / total if total > 0 else 0.0,
                "oracle_residual_mass": oracle_residual,
                "random_expected_residual_mass": random_expected,
                "excess_residual_over_oracle": periodic_residual - oracle_residual,
            }
        )

        for name, score in scores.items():
            index = np.argsort(-score, kind="mergesort")[:k]
            residual = float(total - np.sum(displacement[index]))
            result.append(
                {
                    "policy": name,
                    "policy_scope": (
                        "RouteCert score"
                        if name.startswith("routecert")
                        else "criterion-level exposed-adapter comparison"
                    ),
                    "budget_fraction": float(k / n),
                    "refreshed_rows": int(k),
                    "residual_displacement_mass": residual,
                    "residual_fraction_of_no_refresh": residual / total if total > 0 else 0.0,
                    "oracle_residual_mass": oracle_residual,
                    "random_expected_residual_mass": random_expected,
                    "excess_residual_over_oracle": residual - oracle_residual,
                }
            )
    return result, sources


def inspect_npz(exact_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inventory: list[dict[str, Any]] = []
    projector_rows: list[dict[str, Any]] = []
    if not exact_root.is_dir():
        return inventory, projector_rows
    for path in sorted(exact_root.glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as payload:
                for key in payload.files:
                    array = payload[key]
                    inventory.append(
                        {
                            "file": path.name,
                            "key": key,
                            "shape": "x".join(str(value) for value in array.shape),
                            "dtype": str(array.dtype),
                        }
                    )
                    key_norm = norm_name(key)
                    is_projector_key = (
                        "projector" in key_norm
                        or key_norm in {"pi", "task_pi", "pi_full"}
                        or key_norm.startswith("pi_")
                    )
                    matrices: list[tuple[int | None, np.ndarray]] = []
                    if (
                        is_projector_key
                        and array.ndim == 2
                        and array.shape[0] == array.shape[1]
                        and array.shape[0] <= 2048
                    ):
                        matrices = [(None, np.asarray(array, dtype=np.float64))]
                    elif (
                        is_projector_key
                        and array.ndim == 3
                        and array.shape[1] == array.shape[2]
                        and array.shape[1] <= 2048
                    ):
                        matrices = [
                            (index, np.asarray(matrix, dtype=np.float64))
                            for index, matrix in enumerate(array)
                        ]
                    for batch_index, matrix in matrices:
                        symmetric = (matrix + matrix.T) / 2.0
                        eigenvalues = np.linalg.eigvalsh(symmetric)
                        projector_rows.append(
                            {
                                "file": path.name,
                                "key": key,
                                "batch_index": (
                                    "" if batch_index is None else int(batch_index)
                                ),
                                "dimension": int(matrix.shape[0]),
                                "symmetry_relative_error": float(
                                    np.linalg.norm(matrix - matrix.T)
                                    / max(np.linalg.norm(matrix), 1e-15)
                                ),
                                "idempotence_relative_error": float(
                                    np.linalg.norm(matrix @ matrix - matrix)
                                    / max(np.linalg.norm(matrix), 1e-15)
                                ),
                                "eigenvalue_min": float(eigenvalues[0]),
                                "eigenvalue_max": float(eigenvalues[-1]),
                                "rank_threshold_0_5": int(np.sum(eigenvalues >= 0.5)),
                                "distance_to_threshold_0_25": float(
                                    np.min(np.abs(eigenvalues - 0.25))
                                ),
                                "distance_to_threshold_0_5": float(
                                    np.min(np.abs(eigenvalues - 0.5))
                                ),
                                "distance_to_threshold_0_75": float(
                                    np.min(np.abs(eigenvalues - 0.75))
                                ),
                            }
                        )
        except Exception as error:
            inventory.append(
                {
                    "file": path.name,
                    "key": "<unreadable>",
                    "shape": "",
                    "dtype": "",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
    return inventory, projector_rows


def finite_sample_contract(
    contract_path: Path | None,
    rows: int,
    violations: int,
    confidence_alpha: float,
) -> dict[str, Any]:
    empirical = {
        "rows": rows,
        "violations": violations,
        "one_sided_confidence_level": float(1.0 - confidence_alpha),
        "iid_zero_violation_upper": (
            one_sided_zero_violation_upper(rows, confidence_alpha)
            if violations == 0
            else None
        ),
        "scope": "binomial reference only; dependence requires the mixing contract below",
    }
    payload = read_json(contract_path) if contract_path is not None else {}
    required = [
        "calibration_failure_probability",
        "num_blocks",
        "gap",
        "beta_at_gap_upper",
        "transport_miss_probability_upper",
        "other_budget_miss_probability_upper",
    ]
    missing = [key for key in required if to_float(payload.get(key)) is None]
    if missing:
        return {
            "status": "REFUSE_FORMAL_MIXING_GUARANTEE",
            "missing_fields": missing,
            "empirical_zero_violation_reference": empirical,
            "contract": payload,
            "claim_boundary": (
                "No beta-mixing envelope is inferred from a moving-block bootstrap. "
                "Fill the contract only with independently justified upper bounds."
            ),
        }
    cal = float(payload["calibration_failure_probability"])
    blocks = int(float(payload["num_blocks"]))
    gap = int(float(payload["gap"]))
    beta_gap = float(payload["beta_at_gap_upper"])
    transport = float(payload["transport_miss_probability_upper"])
    other = float(payload["other_budget_miss_probability_upper"])
    mixing_remainder = 2.0 * max(0, blocks - 1) * beta_gap
    total = min(1.0, cal + mixing_remainder + transport + other)
    return {
        "status": "COMPUTED_FROM_DECLARED_MIXING_CONTRACT",
        "calibration_failure_probability": cal,
        "num_blocks": blocks,
        "gap": gap,
        "beta_at_gap_upper": beta_gap,
        "mixing_remainder_2_m_minus_1_beta": mixing_remainder,
        "transport_miss_probability_upper": transport,
        "other_budget_miss_probability_upper": other,
        "total_failure_probability_upper": total,
        "empirical_zero_violation_reference": empirical,
        "claim_boundary": (
            "This is formal only if every supplied number is an independently valid "
            "upper bound fixed before protected evaluation."
        ),
    }


def object_provenance(
    traffic_root: Path,
    operational_root: Path,
    exact_root: Path,
    columns: Columns,
    projector_rows: list[dict[str, Any]],
    finite_sample: dict[str, Any],
) -> list[dict[str, Any]]:
    summary = read_json(operational_root / "summary.json")
    transport = summary.get("transport")
    curvature_status = (
        "sampled/path lower bound exposed"
        if columns.curvature and any(token in norm_name(columns.curvature) for token in ("path", "segment"))
        else (
            "precomputed/local lower bound exposed; full segment not independently reconstructed"
            if columns.curvature or summary.get("curvature")
            else "unavailable"
        )
    )
    return [
        {
            "required_object": "L_minus, L_plus",
            "how_obtained": "frozen realized operators / graph contract",
            "data_split": "development-validation exposed mechanism",
            "finite_sample_status": "deterministic conditional input",
            "failure_or_refusal": "mechanism/state unidentified",
            "evidence": str(traffic_root),
        },
        {
            "required_object": "historical state mu_minus",
            "how_obtained": "frozen episode state contract",
            "data_split": "development-validation exposed mechanism",
            "finite_sample_status": "deterministic conditional input",
            "failure_or_refusal": "state unavailable or mismatched",
            "evidence": str(exact_root),
        },
        {
            "required_object": "task projector Pi",
            "how_obtained": "frozen task mechanism",
            "data_split": "before evaluated outcome",
            "finite_sample_status": (
                "matrix found and numerically audited" if projector_rows else "provenance only; matrix not exposed"
            ),
            "failure_or_refusal": "task subspace/eigengap unidentified",
            "evidence": projector_rows[0]["file"] if projector_rows else "not found in top-level NPZ",
        },
        {
            "required_object": "transport P or U",
            "how_obtained": str(transport or "not declared in operational summary"),
            "data_split": "frozen before audit",
            "finite_sample_status": "conditional on declared transport set",
            "failure_or_refusal": "correspondence/radius unidentified or too wide",
            "evidence": str(operational_root / "summary.json"),
        },
        {
            "required_object": "curvature lower bound m",
            "how_obtained": curvature_status,
            "data_split": "development-validation exposed mechanism",
            "finite_sample_status": "conditional/local unless a segment certificate is exposed",
            "failure_or_refusal": "curvature path not certified",
            "evidence": columns.curvature or "summary.json",
        },
        {
            "required_object": "rollout Lipschitz L_r,h",
            "how_obtained": "frozen rollout adapter audit",
            "data_split": "development-validation",
            "finite_sample_status": "conditional input",
            "failure_or_refusal": "unavailable or above ceiling",
            "evidence": columns.rollout or "summary.json",
        },
        {
            "required_object": "plug-in and failure budgets",
            "how_obtained": "declared calibration and mixing contract",
            "data_split": "must precede protected evaluation",
            "finite_sample_status": finite_sample.get("status"),
            "failure_or_refusal": "missing mixing/transport/budget upper bound",
            "evidence": "finite_sample_contract.json",
        },
    ]


def build_self_test_fixture(base: Path) -> tuple[Path, Path, Path, Path]:
    traffic = base / "traffic"
    operational = base / "operational"
    exact = base / "exact"
    traffic.mkdir(parents=True)
    operational.mkdir()
    exact.mkdir()
    rng = np.random.default_rng(20260727)
    rows = []
    for index in range(80):
        displacement = float(abs(rng.normal(scale=2e-4)))
        separated = displacement + float(rng.uniform(0.02, 0.12))
        joint = displacement + float(rng.uniform(0.001, 0.012))
        rows.append(
            {
                "episode_id": index,
                "split": "validation",
                "loss_displacement": displacement,
                "separated_certificate": separated,
                "joint_gradient_certificate": joint,
                "raw_graph_drift": float(rng.uniform()),
                "omega_norm": float(rng.uniform()),
                "z_norm": float(rng.uniform()),
                "history_age": index % 12,
                "gradient_norm": float(rng.uniform()),
                "curvature_path_min": float(0.75 + rng.uniform(0.0, 0.04)),
                "rollout_lipschitz": float(0.1 + rng.uniform(0.0, 0.3)),
            }
        )
    write_csv(traffic / "traffic_routecert_v4_episode_contract.csv", rows)
    write_csv(
        operational / "certificate_ceiling_sensitivity.csv",
        [
            {
                "ceiling_source": "validation_bound_q0.95",
                "ceiling": 0.12,
            }
        ],
    )
    write_json(
        operational / "summary.json",
        {
            "transport": "identity; self-test",
            "curvature": {"failed_rows": 0},
        },
    )
    np.savez(exact / "graph_contract.npz", task_projector=np.diag([1.0, 1.0, 0.0, 0.0]))
    contract = base / "mixing.json"
    write_json(
        contract,
        {
            "calibration_failure_probability": 0.01,
            "num_blocks": 5,
            "gap": 12,
            "beta_at_gap_upper": 0.001,
            "transport_miss_probability_upper": 0.001,
            "other_budget_miss_probability_upper": 0.001,
        },
    )
    return traffic, operational, exact, contract


def parse_budgets(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not result or any(item <= 0.0 or item > 1.0 for item in result):
        raise argparse.ArgumentTypeError("Refresh budgets must lie in (0,1]")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traffic-root", type=Path)
    parser.add_argument("--operational-root", type=Path)
    parser.add_argument("--exact-root", type=Path)
    parser.add_argument("--mixing-contract", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--refresh-budgets", type=parse_budgets, default=parse_budgets("0.05,0.10,0.20,0.30,0.50"))
    parser.add_argument("--confidence-alpha", type=float, default=0.05)
    parser.add_argument("--allow-protected-split", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    fixture_root: Path | None = None
    if args.self_test:
        fixture_root = Path(tempfile.mkdtemp(prefix="routecert_closure_selftest_"))
        traffic_root, operational_root, exact_root, mixing_contract = build_self_test_fixture(fixture_root)
    else:
        if args.traffic_root is None or args.operational_root is None or args.exact_root is None:
            parser.error("--traffic-root, --operational-root, and --exact-root are required")
        traffic_root = args.traffic_root.resolve()
        operational_root = args.operational_root.resolve()
        exact_root = args.exact_root.resolve()
        mixing_contract = args.mixing_contract.resolve() if args.mixing_contract else None

    output = args.out_dir.resolve()
    temporary = output.with_name(output.name + ".tmp")
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output} exists; pass --overwrite")
        shutil.rmtree(output)
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    table = find_episode_table(traffic_root)
    headers, all_rows = read_csv_rows(table)
    columns = resolve_columns(headers)
    rows = filter_rows(all_rows, columns, args.split, args.allow_protected_split)

    displacement = numeric_vector(rows, columns.displacement)
    separated = numeric_vector(rows, columns.separated)
    joint = numeric_vector(rows, columns.joint) if columns.joint else None
    separated_metrics = branch_metrics(displacement, separated)
    joint_metrics = branch_metrics(displacement, joint) if joint is not None else None

    per_episode: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        actual = float(displacement[index])
        sep = float(separated[index])
        item = {
            "row_index": index,
            "episode_id": row.get(columns.identifier, index) if columns.identifier else index,
            "loss_displacement": actual,
            "separated_bound": sep,
            "separated_slack": sep - actual,
            "separated_bound_over_displacement": sep / actual if actual > 0 else "inf",
            "separated_log10_ratio": math.log10(sep / actual) if actual > 0 and sep > 0 else "",
            "separated_violation": actual > sep + 1e-12,
        }
        if joint is not None:
            jbound = float(joint[index])
            item.update(
                {
                    "joint_bound": jbound,
                    "joint_slack": jbound - actual,
                    "joint_bound_over_displacement": jbound / actual if actual > 0 else "inf",
                    "joint_log10_ratio": (
                        math.log10(jbound / actual) if actual > 0 and jbound > 0 else ""
                    ),
                    "joint_violation": actual > jbound + 1e-12,
                }
            )
        per_episode.append(item)
    write_csv(temporary / "per_episode_tightness.csv", per_episode)

    ceiling, ceiling_status = load_ceiling(operational_root)
    ceiling_payload: dict[str, Any] = {
        "status": ceiling_status,
        "claim_boundary": (
            "The recovered q95 ceiling is descriptive validation sensitivity, "
            "not retroactively preregistered."
        ),
    }
    if ceiling is not None:
        ceiling_payload["separated"] = ceiling_metrics(displacement, separated, ceiling)
        if joint is not None:
            ceiling_payload["joint"] = ceiling_metrics(displacement, joint, ceiling)

    policy_rows, policy_sources = refresh_policy_rows(
        rows,
        columns,
        displacement,
        args.refresh_budgets,
    )
    write_csv(temporary / "refresh_policy_tradeoff.csv", policy_rows)

    finite_sample = finite_sample_contract(
        mixing_contract,
        rows=len(rows),
        violations=int(separated_metrics["violations"]),
        confidence_alpha=args.confidence_alpha,
    )
    write_json(temporary / "finite_sample_contract_result.json", finite_sample)

    npz_inventory, projector_rows = inspect_npz(exact_root)
    write_csv(temporary / "npz_contract_inventory.csv", npz_inventory)
    write_csv(temporary / "projector_stability.csv", projector_rows)
    provenance_rows = object_provenance(
        traffic_root,
        operational_root,
        exact_root,
        columns,
        projector_rows,
        finite_sample,
    )
    write_csv(temporary / "required_object_provenance.csv", provenance_rows)

    curvature_status = (
        "PATH_OR_SEGMENT_COLUMN_EXPOSED"
        if columns.curvature
        and any(token in norm_name(columns.curvature) for token in ("path", "segment"))
        else (
            "LOCAL_OR_PRECOMPUTED_LOWER_BOUND_ONLY"
            if columns.curvature or read_json(operational_root / "summary.json").get("curvature")
            else "CURVATURE_NOT_EXPOSED"
        )
    )
    column_payload = {
        key: getattr(columns, key)
        for key in Columns.__dataclass_fields__
    }
    write_json(
        temporary / "column_resolution.json",
        {
            "episode_table": str(table),
            "headers": headers,
            "resolved": column_payload,
            "rows_before_split_filter": len(all_rows),
            "rows_after_split_filter": len(rows),
            "split": args.split,
            "policy_score_sources": policy_sources,
        },
    )

    hard_checks = {
        "required_episode_columns_resolved": True,
        "all_selected_values_finite": True,
        "separated_zero_violations": separated_metrics["violations"] == 0,
        "joint_zero_violations_if_available": (
            joint_metrics is None or joint_metrics["violations"] == 0
        ),
        "no_protected_split_without_authorization": (
            norm_name(args.split) not in PROTECTED_NAMES or args.allow_protected_split
        ),
        "no_natural_nonidentity_claim_inferred": True,
        "no_full_freshgnn_or_rest_claim": True,
    }
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": (
            "PASS_DEVELOPMENT_REVIEWER_CLOSURE_AUDIT"
            if all(hard_checks.values())
            else "FAIL_DEVELOPMENT_REVIEWER_CLOSURE_AUDIT"
        ),
        "scope": (
            "exposed development-validation mechanism audit; policy counterfactuals "
            "are not natural forecasting or lockbox results"
        ),
        "split": args.split,
        "rows": len(rows),
        "episode_table": str(table),
        "columns": column_payload,
        "separated_certificate": separated_metrics,
        "joint_certificate": joint_metrics,
        "ceiling": ceiling_payload,
        "finite_sample": finite_sample,
        "curvature_verifiability": {
            "status": curvature_status,
            "column": columns.curvature,
            "claim_boundary": (
                "A precomputed local minimum does not by itself verify the entire "
                "unknown posterior segment."
            ),
        },
        "projector_diagnostics": {
            "projector_matrices_found": len(projector_rows),
            "status": (
                "NUMERIC_PROJECTOR_DIAGNOSTICS_AVAILABLE"
                if projector_rows
                else "PROJECTOR_MATRIX_NOT_EXPOSED"
            ),
            "claim_boundary": (
                "Spectral diagnostics do not establish uniqueness of Pi; Pi must be "
                "derived and frozen by the declared downstream mechanism."
            ),
        },
        "refresh_policy": {
            "rows": len(policy_rows),
            "policies": sorted({row["policy"] for row in policy_rows}),
            "score_sources": policy_sources,
            "claim_boundary": (
                "FreshGNN-inspired and REST-inspired rows are equal-budget criteria, "
                "not reimplementations of their training systems."
            ),
        },
        "natural_nonidentity_full_certificate": {
            "status": "NOT_TESTED",
            "reason": (
                "No naturally occurring entity birth/death or independently identified "
                "nonidentity correspondence was supplied."
            ),
        },
        "hard_checks": hard_checks,
        "self_test_fixture": str(fixture_root) if fixture_root else None,
    }
    write_json(temporary / "summary.json", summary)

    iid_upper = finite_sample["empirical_zero_violation_reference"].get(
        "iid_zero_violation_upper"
    )
    finite_ratio = separated_metrics["bound_over_displacement_positive_rows"]["median"]
    joint_ratio = (
        joint_metrics["bound_over_displacement_positive_rows"]["median"]
        if joint_metrics
        else None
    )
    status_text = f"""# RouteCert reviewer-closure audit v1

Decision: **{summary['decision']}**

- Scope: `{summary['scope']}`
- Split: `{args.split}`
- Rows: {len(rows)}
- Separated violations: {separated_metrics['violations']}
- Joint violations: {joint_metrics['violations'] if joint_metrics else 'N/A'}
- Median separated bound/displacement on positive rows: {finite_ratio}
- Median joint bound/displacement on positive rows: {joint_ratio}
- One-sided {(1.0 - args.confidence_alpha):.1%} zero-violation binomial upper reference: {iid_upper}
- Mixing contract: `{finite_sample['status']}`
- Curvature verifiability: `{curvature_status}`
- Projector matrices found: {len(projector_rows)}
- Refresh policies evaluated: {len(set(row['policy'] for row in policy_rows))}

Natural nonidentity full-certificate evidence remains **NOT TESTED**. Artificial
sensor retention is not relabelled as naturally occurring entity change.
FreshGNN-inspired and REST-inspired rows are criterion-level exposed-adapter
comparisons, not full training-system reimplementations.
"""
    (temporary / "FROZEN_STATUS.md").write_text(status_text, encoding="utf-8")

    policy_at_twenty = {
        str(row["policy"]): row
        for row in policy_rows
        if abs(float(row["budget_fraction"]) - 0.20) <= (0.5 / max(1, len(rows)))
    }
    policy_sentences = []
    for policy_name in (
        "routecert_joint",
        "routecert_separated",
        "raw_graph_drift",
        "freshgnn_inspired_age_plus_gradient",
        "rest_inspired_periodic_refresh",
    ):
        row = policy_at_twenty.get(policy_name)
        if row is not None:
            safe_name = policy_name.replace("_", r"\_")
            policy_sentences.append(
                f"{safe_name}: {float(row['residual_fraction_of_no_refresh']):.4f}"
            )
    mixing_sentence = (
        f"The declared mixing contract gives total failure probability at most "
        f"${float(finite_sample['total_failure_probability_upper']):.4g}$."
        if finite_sample.get("status") == "COMPUTED_FROM_DECLARED_MIXING_CONTRACT"
        else (
            "No formal mixing guarantee is reported because an independently "
            "justified beta-mixing contract was unavailable."
        )
    )
    paper_snippet = rf"""% Generated from RouteCert reviewer-closure audit v1.
% Development/validation evidence only; do not relabel as a protected lockbox.
\paragraph{{Episode-level tightness and finite-sample boundary.}}
Across {len(rows)} exposed {args.split} episodes, the separated branch has
{separated_metrics['violations']} violations.  Among episodes with positive
loss displacement, the median certificate/displacement ratio is
${float(finite_ratio):.4g}$ (95th percentile
${float(separated_metrics['bound_over_displacement_positive_rows']['q95']):.4g}$).
{('The cancellation-aware branch has median ratio $' + format(float(joint_ratio), '.4g') + '$.' ) if joint_ratio is not None else ''}
Zero-displacement episodes are reported separately
({separated_metrics['zero_displacement_rows']}/{len(rows)}) rather than assigned
a finite ratio.  With zero observed violations, the one-sided
${(1.0 - args.confidence_alpha):.0%}$ binomial reference upper bound is
${float(iid_upper):.4g}$; this reference does not remove serial dependence.
{mixing_sentence}

\paragraph{{Equal-budget refresh diagnostic.}}
At a 20\% refresh budget, the residual loss-displacement fractions are
{'; '.join(policy_sentences) if policy_sentences else 'unavailable because the required scores were not exposed'}.
These are counterfactual diagnostics inside the exposed adapter.  The
FreshGNN-inspired row uses only age and gradient criteria, and the
REST-inspired row is periodic refresh; neither is a reimplementation of the
corresponding training system.

\paragraph{{Unresolved natural boundary.}}
No naturally occurring entity birth/death or independently identified
nonidentity correspondence was supplied.  Natural nonidentity full-certificate
coverage therefore remains untested; artificial sensor retention is not
relabeled as natural evolution.
"""
    (temporary / "paper_results_snippet.tex").write_text(
        paper_snippet,
        encoding="utf-8",
    )

    manifest = {
        path.name: sha256_file(path)
        for path in sorted(temporary.iterdir())
        if path.is_file()
    }
    write_json(temporary / "output_sha256_manifest.json", manifest)
    temporary.replace(output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Output: {output}")
    return 0 if all(hard_checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
