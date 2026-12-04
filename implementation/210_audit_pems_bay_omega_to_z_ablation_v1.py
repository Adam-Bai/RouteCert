#!/usr/bin/env python3
"""Adapter-fit-only Omega -> z mechanism ablation for PEMS-BAY.

The script reads the already frozen adapter-fit mechanism export and compares
four nested, label-free mechanism quantities against the exposed hidden update:
operator defect, realized forcing Omega, posterior pullback z, and task-projected
z. No future forecasting target, adapter validation, calibration, lockbox, or
performance endpoint is read. Moving-block bootstrap intervals are descriptive.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ALLOWED = {
    "GO_REUSE_PEMS_BAY_NATIVE_POSTERIOR_ADAPTER_FIT_ONLY",
    "GO_BUILD_PEMS_BAY_COMPATIBILITY_POSTERIOR_ADAPTER_FIT_ONLY",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mechanism-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--block-length", type=int, default=12)
    p.add_argument("--bootstrap-replicates", type=int, default=5000)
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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        if not rows:
            raise RuntimeError("No rows")
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def verify_manifest(root: Path) -> tuple[bool, list[str]]:
    path = root / "output_sha256_manifest.json"
    if not path.is_file():
        return False, ["missing:output_sha256_manifest.json"]
    payload = read_json(path)
    expected = payload if isinstance(payload, dict) else {str(x["file"]): str(x["sha256"]) for x in payload}
    errors: list[str] = []
    for rel, digest in expected.items():
        target = root / rel
        if not target.is_file(): errors.append(f"missing:{rel}")
        elif sha256_file(target) != str(digest): errors.append(f"sha256:{rel}")
    return not errors, errors


def fro_rows(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float64)
    return np.linalg.norm(array.reshape(len(array), -1), axis=1)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    xr = rankdata(np.asarray(x, float), method="average")
    yr = rankdata(np.asarray(y, float), method="average")
    if np.std(xr) <= 0 or np.std(yr) <= 0:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    chosen: list[int] = []
    while len(chosen) < n:
        start = int(rng.integers(0, n))
        chosen.extend(((start + np.arange(block)) % n).tolist())
    return np.asarray(chosen[:n], dtype=np.int64)


def bootstrap_corrs(features: dict[str, np.ndarray], target: np.ndarray, block: int, reps: int, seed: int):
    rng = np.random.default_rng(seed)
    draws = {name: np.empty(reps, dtype=float) for name in features}
    for r in range(reps):
        idx = circular_block_indices(len(target), block, rng)
        for name, values in features.items():
            draws[name][r] = spearman(values[idx], target[idx])
    return draws


def interval(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, float); values = values[np.isfinite(values)]
    return {
        "median": float(np.median(values)),
        "ci_lower_95": float(np.quantile(values, 0.025)),
        "ci_upper_95": float(np.quantile(values, 0.975)),
    }


def main() -> None:
    args = parse_args(); source = args.mechanism_root.resolve(); out = args.out_dir.resolve(); tmp = out.with_name(out.name + ".tmp")
    for path in (out, tmp):
        if path.exists():
            if not args.overwrite: raise FileExistsError(path)
            shutil.rmtree(path)
    tmp.mkdir(parents=True)

    manifest_ok, manifest_errors = verify_manifest(source)
    summary = read_json(source / "summary.json")
    if summary.get("decision") not in ALLOWED:
        raise RuntimeError(f"Source mechanism is not admitted: {summary.get('decision')}")
    access = summary.get("signal_access", {})
    required_boundary = (
        access.get("role") == "adapter_fit"
        and not access.get("adapter_validation_signal_read", True)
        and not access.get("adapter_calibration_signal_read", True)
        and not access.get("lockbox_signal_read", True)
        and not access.get("future_forecasting_target_constructed", True)
        and not access.get("performance_endpoint_evaluated", True)
    )
    if not required_boundary:
        raise RuntimeError(f"Source boundary is not adapter-fit only: {access}")

    with np.load(source / "adapter_fit_mechanism_contract.npz", allow_pickle=False) as a:
        arrays = {key: np.asarray(a[key]) for key in a.files}
    required = [
        "operator_weight_previous", "operator_weight_current", "omega_prior",
        "structural_gradient_z", "hidden_update", "task_projected_z",
        "task_projected_hidden_update",
    ]
    missing = [name for name in required if name not in arrays]
    if missing: raise RuntimeError(f"Missing arrays: {missing}")

    operator_defect = fro_rows(arrays["operator_weight_current"] - arrays["operator_weight_previous"])
    omega = fro_rows(arrays["omega_prior"])
    z = fro_rows(arrays["structural_gradient_z"])
    task_z = fro_rows(arrays["task_projected_z"])
    hidden = fro_rows(arrays["hidden_update"])
    task_hidden = fro_rows(arrays["task_projected_hidden_update"])

    features_hidden = {
        "operator_defect": operator_defect,
        "omega": omega,
        "z": z,
    }
    features_task = {
        "operator_defect": operator_defect,
        "omega": omega,
        "z": z,
        "task_z": task_z,
    }
    point_hidden = {name: spearman(values, hidden) for name, values in features_hidden.items()}
    point_task = {name: spearman(values, task_hidden) for name, values in features_task.items()}
    boot_hidden = bootstrap_corrs(features_hidden, hidden, args.block_length, args.bootstrap_replicates, args.seed)
    boot_task = bootstrap_corrs(features_task, task_hidden, args.block_length, args.bootstrap_replicates, args.seed + 1)

    hierarchy_rows: list[dict[str, Any]] = []
    for name in features_task:
        hierarchy_rows.append({
            "feature": name,
            "hidden_update_spearman": point_hidden.get(name, float("nan")),
            "task_hidden_update_spearman": point_task[name],
            "task_bootstrap_median": interval(boot_task[name])["median"],
            "task_ci_lower_95": interval(boot_task[name])["ci_lower_95"],
            "task_ci_upper_95": interval(boot_task[name])["ci_upper_95"],
        })
    write_csv(tmp / "hierarchy_alignment.csv", hierarchy_rows)

    differences = {
        "z_minus_omega_task_spearman": boot_task["z"] - boot_task["omega"],
        "task_z_minus_z_task_spearman": boot_task["task_z"] - boot_task["z"],
        "z_minus_operator_task_spearman": boot_task["z"] - boot_task["operator_defect"],
    }
    difference_rows = []
    for name, values in differences.items():
        item = interval(values); item["comparison"] = name; item["point_difference"] = {
            "z_minus_omega_task_spearman": point_task["z"] - point_task["omega"],
            "task_z_minus_z_task_spearman": point_task["task_z"] - point_task["z"],
            "z_minus_operator_task_spearman": point_task["z"] - point_task["operator_defect"],
        }[name]
        difference_rows.append(item)
    write_csv(tmp / "paired_block_bootstrap_differences.csv", difference_rows)

    rows = []
    for i in range(len(hidden)):
        rows.append({
            "pair_index": i,
            "operator_defect_fro": operator_defect[i],
            "omega_fro": omega[i],
            "z_fro": z[i],
            "task_z_fro": task_z[i],
            "hidden_update_fro": hidden[i],
            "task_hidden_update_fro": task_hidden[i],
        })
    write_csv(tmp / "adapter_fit_rows.csv", rows)

    checks = {
        "source_manifest_valid": manifest_ok,
        "source_decision_admitted": summary.get("decision") in ALLOWED,
        "adapter_fit_only": required_boundary,
        "no_future_target_or_performance_read": True,
        "all_values_finite": bool(np.isfinite(np.column_stack([operator_defect, omega, z, task_z, hidden, task_hidden])).all()),
    }
    result = {
        "created_utc": utc_now(),
        "decision": "PASS_PEMS_BAY_ADAPTER_FIT_OMEGA_TO_Z_ABLATION" if all(checks.values()) else "BLOCKED_PEMS_BAY_ADAPTER_FIT_OMEGA_TO_Z_ABLATION",
        "scope": "adapter-fit-only natural mechanism ablation; no forecast target, validation, calibration, lockbox, or performance endpoint",
        "rows": int(len(hidden)),
        "point_hidden_update_spearman": point_hidden,
        "point_task_hidden_update_spearman": point_task,
        "paired_block_bootstrap_differences": {row["comparison"]: row for row in difference_rows},
        "statistics": {"block_length": args.block_length, "bootstrap_replicates": args.bootstrap_replicates, "seed": args.seed},
        "hard_checks": checks,
        "source_manifest_errors": manifest_errors,
        "claim_boundary": "Mechanism hierarchy ablation only; not future-risk or forecasting evidence.",
    }
    write_json(tmp / "summary.json", result)
    write_json(tmp / "environment.json", {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "script": str(Path(__file__).resolve()), "script_sha256": sha256_file(Path(__file__).resolve())})
    (tmp / "FROZEN_STATUS.md").write_text(
        "# PEMS-BAY adapter-fit Omega-to-z ablation v1\n\n"
        f"Decision: **{result['decision']}**\n\n"
        "This is a label-free adapter-fit mechanism ablation, not a protected performance result.\n",
        encoding="utf-8",
    )
    manifest = {p.name: sha256_file(p) for p in sorted(tmp.iterdir()) if p.is_file() and p.name != "output_sha256_manifest.json"}
    write_json(tmp / "output_sha256_manifest.json", manifest)
    os.replace(tmp, out)
    print(json.dumps(result, indent=2))
    print("Output:", out)


if __name__ == "__main__":
    main()
