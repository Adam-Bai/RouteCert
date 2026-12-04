#!/usr/bin/env python3
"""Read-only audit and final freeze of the PEMS-BAY field-risk lockbox.

This program never opens the raw HDF5 signal, refits a model, changes a
threshold, or reruns the sealed executor.  It verifies hashes and open markers,
recomputes both primary estimands and their frozen moving-block bootstrap from
the exported lockbox rows, and freezes the exact paper claim boundary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCKBOX = ROOT / "results" / "pems_bay_field_risk_lockbox_once_v1"
DEFAULT_SEAL = ROOT / "results" / "pems_bay_field_risk_lockbox_execution_seal_v1"
DEFAULT_OUT = ROOT / "results" / "pems_bay_field_risk_lockbox_final_frozen_v1"

EXPECTED_SOURCE_DECISION = (
    "BOUNDARY_PEMS_BAY_STRUCTURAL_FIELD_RISK_LOCKBOX_NOT_CONFIRMED"
)
FINAL_DECISION = "FROZEN_PEMS_BAY_NATURAL_LOCKBOX_L1_CONFIRMED_L2_NOT_CONFIRMED"
EXPECTED_SEAL_SHA256 = "b708a01316005c982c3d883e18fc53e144bed985220d3080299f1196ecc48948"
EXPECTED_EXECUTOR_SHA256 = (
    "506470557d6ed2e444051be2b3f5c34afdf52bd791d39a24cdbdcf42277be31c"
)
EXPECTED_ROWS = 431
EXPECTED_ANCHORS = 433
EXPECTED_STATISTICS = {
    "block_length": 12,
    "bootstrap_replicates": 10000,
    "bootstrap_seed": 20260724,
    "family_alpha": 0.05,
    "multiplicity": "Holm over L1/L2",
}
PRIMARY_NAMES = (
    "L1_calibrated_risk_mse_gain",
    "L2_risk_coverage_aurc_reduction",
)
NUMERIC_TOLERANCE = 5.0e-13


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit and freeze the completed PEMS-BAY lockbox result."
    )
    parser.add_argument("--lockbox-root", type=Path, default=DEFAULT_LOCKBOX)
    parser.add_argument("--seal-root", type=Path, default=DEFAULT_SEAL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write empty CSV")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def output_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def validate_manifest(root: Path) -> tuple[bool, list[str]]:
    manifest_path = root / "output_sha256_manifest.json"
    if not manifest_path.is_file():
        return False, ["missing:output_sha256_manifest.json"]
    expected = read_json(manifest_path)
    errors: list[str] = []
    for relative, digest in expected.items():
        target = root / relative
        if not target.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(target) != digest:
            errors.append(f"sha256:{relative}")
    return not errors, errors


def load_rows(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = (
        "future_raw_mae",
        "baseline_calibrated_risk",
        "augmented_calibrated_risk",
    )
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} rows, found {len(rows)}")
    if not all(name in rows[0] for name in required):
        raise RuntimeError("Lockbox row table lacks a primary field")
    return {
        name: np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        for name in required
    }


def risk_metrics(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    order = np.argsort(predicted, kind="stable")
    ordered = observed[order]
    cumulative = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    return {
        "mse": float(np.mean(np.square(predicted - observed))),
        "aurc": float(np.mean(cumulative)),
    }


def moving_block_draws(n: int) -> np.ndarray:
    block_length = int(EXPECTED_STATISTICS["block_length"])
    replicates = int(EXPECTED_STATISTICS["bootstrap_replicates"])
    seed = int(EXPECTED_STATISTICS["bootstrap_seed"])
    rng = np.random.default_rng(seed)
    allowed = np.arange(n - block_length + 1)
    block_count = int(math.ceil(n / block_length))
    draws = np.empty((replicates, n), dtype=np.int32)
    for replicate in range(replicates):
        starts = rng.choice(allowed, size=block_count, replace=True)
        draws[replicate] = np.concatenate(
            [np.arange(start, start + block_length) for start in starts]
        )[:n]
    return draws


def summarize(samples: np.ndarray, point: float) -> dict[str, float]:
    return {
        "point": float(point),
        "ci_lower_95": float(np.quantile(samples, 0.025)),
        "ci_upper_95": float(np.quantile(samples, 0.975)),
        "favorable_fraction": float(np.mean(samples > 0.0)),
        "p_one_sided": float(
            (1 + np.sum(samples <= 0.0)) / (len(samples) + 1)
        ),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    total = len(ordered)
    running = 0.0
    result: dict[str, float] = {}
    for position, name in enumerate(ordered):
        running = max(running, min(1.0, (total - position) * p_values[name]))
        result[name] = running
    return result


def recompute_primary(arrays: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    observed = arrays["future_raw_mae"]
    baseline = arrays["baseline_calibrated_risk"]
    augmented = arrays["augmented_calibrated_risk"]
    baseline_metrics = risk_metrics(baseline, observed)
    augmented_metrics = risk_metrics(augmented, observed)
    draws = moving_block_draws(len(observed))
    mse_samples = np.empty(len(draws), dtype=np.float64)
    aurc_samples = np.empty(len(draws), dtype=np.float64)
    for index, draw in enumerate(draws):
        y = observed[draw]
        base = baseline[draw]
        aug = augmented[draw]
        mse_samples[index] = np.mean(np.square(base - y)) - np.mean(
            np.square(aug - y)
        )
        aurc_samples[index] = risk_metrics(base, y)["aurc"] - risk_metrics(
            aug, y
        )["aurc"]
    result = {
        PRIMARY_NAMES[0]: summarize(
            mse_samples, baseline_metrics["mse"] - augmented_metrics["mse"]
        ),
        PRIMARY_NAMES[1]: summarize(
            aurc_samples, baseline_metrics["aurc"] - augmented_metrics["aurc"]
        ),
    }
    adjusted = holm_adjust(
        {name: value["p_one_sided"] for name, value in result.items()}
    )
    for name, value in adjusted.items():
        result[name]["holm_p"] = value
    return result


def summaries_match(
    frozen: dict[str, dict[str, float]], recomputed: dict[str, dict[str, float]]
) -> tuple[bool, float]:
    maximum = 0.0
    for name in PRIMARY_NAMES:
        if set(frozen.get(name, {})) != set(recomputed.get(name, {})):
            return False, float("inf")
        for metric, value in recomputed[name].items():
            error = abs(float(frozen[name][metric]) - float(value))
            maximum = max(maximum, error)
    return maximum <= NUMERIC_TOLERANCE, maximum


def main() -> None:
    args = parse_args()
    lockbox_root = resolve(args.lockbox_root)
    seal_root = resolve(args.seal_root)
    out_dir = resolve(args.out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Final freeze already exists: {out_dir}")

    lockbox_manifest = validate_manifest(lockbox_root)
    seal_manifest = validate_manifest(seal_root)
    summary_path = lockbox_root / "summary.json"
    summary = read_json(summary_path)
    snapshot = read_json(lockbox_root / "paper_evidence_snapshot.json")
    result_marker = read_json(lockbox_root / "LOCKBOX_OPEN_MARKER.json")
    seal_marker = read_json(seal_root / "LOCKBOX_OPEN_MARKER.json")
    seal_path = seal_root / "LOCKBOX_EXECUTION_SEAL.json"
    seal = read_json(seal_path)
    recorded_seal_hash = (
        (seal_root / "LOCKBOX_EXECUTION_SEAL.sha256")
        .read_text(encoding="utf-8")
        .split()[0]
    )
    arrays = load_rows(lockbox_root / "lockbox_risk_rows.csv")
    recomputed = recompute_primary(arrays)
    recomputation_matches, maximum_recomputation_error = summaries_match(
        summary["primary_bootstrap"], recomputed
    )

    hard_checks = {
        "lockbox_output_manifest_valid": lockbox_manifest[0],
        "seal_output_manifest_valid": seal_manifest[0],
        "seal_sha256_file_valid": sha256_file(seal_path) == recorded_seal_hash,
        "seal_sha256_expected": sha256_file(seal_path) == EXPECTED_SEAL_SHA256,
        "executor_sha256_expected": seal.get("executor_script_sha256")
        == EXPECTED_EXECUTOR_SHA256,
        "source_decision_exact": summary.get("decision")
        == EXPECTED_SOURCE_DECISION,
        "source_hard_checks_all_passed": bool(summary.get("hard_checks"))
        and all(bool(value) for value in summary["hard_checks"].values()),
        "source_timing_checks_all_passed": bool(summary.get("timing_checks"))
        and all(bool(value) for value in summary["timing_checks"].values()),
        "source_signal_access_checks_all_passed": bool(
            summary.get("signal_access_checks")
        )
        and all(bool(value) for value in summary["signal_access_checks"].values()),
        "open_markers_identical": result_marker == seal_marker,
        "open_marker_executor_matches": result_marker.get("executor_sha256")
        == EXPECTED_EXECUTOR_SHA256,
        "open_marker_seal_matches": result_marker.get("seal_sha256")
        == EXPECTED_SEAL_SHA256,
        "rows_exact": int(summary.get("lockbox_risk_rows", -1)) == EXPECTED_ROWS,
        "anchors_exact": int(summary.get("lockbox_anchors", -1))
        == EXPECTED_ANCHORS,
        "statistics_exact": summary.get("statistics") == EXPECTED_STATISTICS,
        "primary_names_exact": set(summary.get("primary_bootstrap", {}))
        == set(PRIMARY_NAMES),
        "L1_confirmed": summary.get("primary_checks", {}).get(PRIMARY_NAMES[0])
        is True,
        "L2_not_confirmed": summary.get("primary_checks", {}).get(PRIMARY_NAMES[1])
        is False,
        "joint_gate_not_relabelled": snapshot.get("decision")
        == EXPECTED_SOURCE_DECISION,
        "primary_recomputation_exact": recomputation_matches,
    }
    if not all(hard_checks.values()):
        failures = [name for name, value in hard_checks.items() if not value]
        raise RuntimeError(f"Final freeze audit failed: {failures}")

    baseline_mse = float(summary["baseline_metrics"]["mse"])
    augmented_mse = float(summary["augmented_metrics"]["mse"])
    l1 = summary["primary_bootstrap"][PRIMARY_NAMES[0]]
    l2 = summary["primary_bootstrap"][PRIMARY_NAMES[1]]
    relative_mse_gain = float(l1["point"] / baseline_mse)
    paper_claim = {
        "claim_status": "one-time natural lockbox partial confirmation",
        "allowed_claim": (
            "On a one-time PEMS-BAY lockbox, structural graph-field features "
            "improved calibrated future-error MSE beyond the frozen baseline; "
            "the preregistered AURC improvement was not confirmed."
        ),
        "L1": {
            "status": "confirmed",
            "baseline_mse": baseline_mse,
            "augmented_mse": augmented_mse,
            "absolute_gain": float(l1["point"]),
            "relative_gain": relative_mse_gain,
            "ci_95": [float(l1["ci_lower_95"]), float(l1["ci_upper_95"])],
            "holm_p": float(l1["holm_p"]),
        },
        "L2": {
            "status": "not confirmed",
            "baseline_aurc": float(summary["baseline_metrics"]["aurc"]),
            "augmented_aurc": float(summary["augmented_metrics"]["aurc"]),
            "reduction": float(l2["point"]),
            "ci_95": [float(l2["ci_lower_95"]), float(l2["ci_upper_95"])],
            "holm_p": float(l2["holm_p"]),
        },
        "forbidden_claims": [
            "the preregistered joint L1/L2 lockbox gate passed",
            "structural graph-field features improved selective risk on PEMS-BAY",
            "ROUTECERT improved the traffic forecaster's point predictions",
            "the empirical conformal diagnostic is an exchangeability guarantee",
            "the result establishes deployment readiness",
        ],
        "secondary_descriptive_only": {
            "augmented_severe_auc": summary["severe_failure_metrics"][
                "augmented_auc"
            ],
            "baseline_severe_auc": summary["severe_failure_metrics"][
                "baseline_auc"
            ],
            "augmented_ucb_empirical_coverage": summary["conformal"][
                "augmented_empirical_coverage"
            ],
        },
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    final = {
        "created_utc": utc_now(),
        "decision": FINAL_DECISION,
        "scope": "read-only final audit of the one-time sealed natural lockbox",
        "source_lockbox": str(lockbox_root),
        "source_seal": str(seal_root),
        "source_summary_sha256": sha256_file(summary_path),
        "source_seal_sha256": sha256_file(seal_path),
        "hard_checks": hard_checks,
        "manifest_errors": {
            "lockbox": lockbox_manifest[1],
            "seal": seal_manifest[1],
        },
        "maximum_primary_recomputation_error": maximum_recomputation_error,
        "paper_claim": paper_claim,
        "claim_boundary": (
            "L1 is a confirmed natural proper-score increment. L2 is not "
            "confirmed, so the joint gate remains failed and cannot be retuned."
        ),
    }
    write_json(out_dir / "summary.json", final)
    write_json(out_dir / "FROZEN_PAPER_CLAIM.json", paper_claim)
    paper_rows = [
        {
            "endpoint": "L1 calibrated future-error MSE gain",
            "status": "confirmed",
            "baseline": baseline_mse,
            "augmented": augmented_mse,
            "favorable_delta": float(l1["point"]),
            "ci_lower_95": float(l1["ci_lower_95"]),
            "ci_upper_95": float(l1["ci_upper_95"]),
            "holm_p": float(l1["holm_p"]),
        },
        {
            "endpoint": "L2 AURC reduction",
            "status": "not_confirmed",
            "baseline": float(summary["baseline_metrics"]["aurc"]),
            "augmented": float(summary["augmented_metrics"]["aurc"]),
            "favorable_delta": float(l2["point"]),
            "ci_lower_95": float(l2["ci_lower_95"]),
            "ci_upper_95": float(l2["ci_upper_95"]),
            "holm_p": float(l2["holm_p"]),
        },
    ]
    write_csv(out_dir / "paper_evidence.csv", paper_rows)
    write_json(
        out_dir / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = f"""# PEMS-BAY natural field-risk lockbox final freeze v1

Frozen at: {final['created_utc']}

Decision: **{FINAL_DECISION}**

- L1 future-error MSE gain: {float(l1['point']):.12g}
- L1 relative MSE gain: {100.0 * relative_mse_gain:.6g}%
- L1 moving-block 95% CI: [{float(l1['ci_lower_95']):.12g}, {float(l1['ci_upper_95']):.12g}]
- L1 Holm-adjusted p: {float(l1['holm_p']):.12g}
- L2 AURC reduction: {float(l2['point']):.12g}
- L2 moving-block 95% CI: [{float(l2['ci_lower_95']):.12g}, {float(l2['ci_upper_95']):.12g}]
- L2 Holm-adjusted p: {float(l2['holm_p']):.12g}
- Maximum independent recomputation error: {maximum_recomputation_error:.3e}

The one-time natural lockbox confirms L1 but not L2. The preregistered joint
gate was not met. No retuning, selective endpoint substitution, or rerun is
permitted.
"""
    (out_dir / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    audit_lines = [
        f"created_utc={final['created_utc']}",
        f"decision={FINAL_DECISION}",
        f"maximum_primary_recomputation_error={maximum_recomputation_error:.17g}",
    ]
    audit_lines.extend(
        f"hard_check.{name}={str(value).lower()}"
        for name, value in hard_checks.items()
    )
    (out_dir / "audit.log").write_text(
        "\n".join(audit_lines) + "\n", encoding="utf-8"
    )
    write_json(out_dir / "output_sha256_manifest.json", output_manifest(out_dir))
    print(status)
    print(json.dumps(paper_claim, indent=2, sort_keys=True))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
