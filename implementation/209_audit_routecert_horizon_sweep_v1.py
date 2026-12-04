#!/usr/bin/env python3
"""Development-only horizon sweep for RouteCert on exposed METR-LA mechanisms.

This script recomputes the horizon loss displacement and horizon-local rollout
constant for predeclared horizons using the compact validation mechanism. It
never reads a protected split, fits a model, or changes a certificate budget.
A single descriptive width ceiling is frozen from the longest requested
horizon at the requested quantile and then applied to every shorter horizon.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EPS = 1e-12
PROTECTED = ("test", "lockbox", "outer", "untouched", "confirmatory")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--traffic-root", type=Path, required=True)
    p.add_argument("--exact-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--split", default="validation")
    p.add_argument("--horizons", default="1,3,6,12")
    p.add_argument("--ceiling-quantile", type=float, default=0.95)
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
    if not rows:
        raise RuntimeError("No rows to write")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def q(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(values)),
        "median": float(np.quantile(values, 0.50)),
        "q95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def restore_graph(diagonal, edge_values, edge_target, edge_source, n_nodes):
    graph = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    graph[edge_target, edge_source] = edge_values
    np.fill_diagonal(graph, diagonal)
    graph = np.maximum(graph, 0.0)
    return graph / np.maximum(graph.sum(axis=1, keepdims=True), EPS)


def bounded_absolute(value: float) -> float:
    return float(min(abs(value), 1.0))


def horizon_quantities(graph, head, reference, star, future, horizon: int):
    ref = reference.copy(); cur = star.copy(); row = head.copy()
    ref_loss: list[float] = []; star_loss: list[float] = []; lips: list[float] = []
    for step in range(horizon):
        ref = graph @ ref; cur = graph @ cur; row = row @ graph
        target = float(head @ future[step])
        ref_loss.append(bounded_absolute(float(head @ ref) - target))
        star_loss.append(bounded_absolute(float(head @ cur) - target))
        lips.append(float(np.linalg.norm(row)))
    return (
        abs(float(np.mean(star_loss)) - float(np.mean(ref_loss))),
        float(np.mean(lips)),
    )


def main() -> None:
    args = parse_args()
    split = str(args.split)
    if any(token in split.lower() for token in PROTECTED):
        raise RuntimeError(f"Refusing protected split: {split}")
    horizons = sorted({int(x) for x in args.horizons.split(",") if x.strip()})
    if not horizons or min(horizons) <= 0:
        raise ValueError("Horizons must be positive")
    if not (0.0 < args.ceiling_quantile < 1.0):
        raise ValueError("ceiling quantile must lie in (0,1)")

    traffic_root = args.traffic_root.resolve(); exact_root = args.exact_root.resolve()
    out = args.out_dir.resolve(); tmp = out.with_name(out.name + ".tmp")
    for path in (out, tmp):
        if path.exists():
            if not args.overwrite:
                raise FileExistsError(path)
            shutil.rmtree(path)
    tmp.mkdir(parents=True)

    frame = pd.read_csv(traffic_root / "traffic_routecert_v4_episode_contract.csv")
    if any(any(t in str(v).lower() for t in PROTECTED) for v in frame["split"].unique()):
        raise RuntimeError("Traffic contract contains a protected split")
    selected = frame.loc[frame["split"].astype(str).eq(split)].reset_index(drop=True)
    if selected.empty:
        raise RuntimeError(f"No rows for split={split}")
    required = ["z_norm_reconstructed", "gradient_norm_reconstructed", "m_exact_reconstructed"]
    missing = [name for name in required if name not in selected]
    if missing:
        raise RuntimeError(f"Missing traffic columns: {missing}")

    summary = read_json(traffic_root / "summary.json")
    constants = summary["calibration_constants"]
    b_upper = float(constants["B_frozen_calibration_block_bootstrap_max_upper"])
    epsilon_z = float(constants["epsilon_z_numeric_conditional"])
    m_lower = float(constants["m_lower_configured"])

    manifest = read_json(exact_root / "manifest.json")
    with np.load(exact_root / "graph_contract.npz", allow_pickle=False) as g:
        edge_target = np.asarray(g["edge_target"], dtype=np.int64)
        edge_source = np.asarray(g["edge_source"], dtype=np.int64)
    with np.load(exact_root / f"{split}_episodes_compact.npz", allow_pickle=False) as c:
        arrays = {key: np.asarray(c[key]) for key in c.files}
    needed = ["true_diag", "true_edges", "mu_transport", "mu_star", "prediction_head", "future_target_residual"]
    missing = [name for name in needed if name not in arrays]
    if missing:
        raise RuntimeError(f"Compact contract missing arrays: {missing}")
    if len(selected) != len(arrays["mu_star"]):
        raise RuntimeError("Compact/table row mismatch")
    max_available = int(arrays["future_target_residual"].shape[1])
    if max(horizons) > max_available:
        raise ValueError(f"Requested horizon {max(horizons)} exceeds stored future length {max_available}")

    n_nodes = int(manifest["n_nodes"])
    z_norm = selected["z_norm_reconstructed"].to_numpy(float)
    gradient_norm = selected["gradient_norm_reconstructed"].to_numpy(float)
    curvature = selected["m_exact_reconstructed"].to_numpy(float)
    if np.any(curvature + 1e-12 < m_lower):
        raise RuntimeError("Frozen curvature lower bound fails on selected split")

    detailed: list[dict[str, Any]] = []
    for index in range(len(selected)):
        graph = restore_graph(
            arrays["true_diag"][index], arrays["true_edges"][index],
            edge_target, edge_source, n_nodes,
        )
        for horizon in horizons:
            displacement, rollout = horizon_quantities(
                graph,
                np.asarray(arrays["prediction_head"][index], dtype=np.float64),
                np.asarray(arrays["mu_transport"][index], dtype=np.float64),
                np.asarray(arrays["mu_star"][index], dtype=np.float64),
                np.asarray(arrays["future_target_residual"][index], dtype=np.float64),
                horizon,
            )
            sep = rollout * (b_upper + z_norm[index] + epsilon_z) / m_lower
            joint = rollout * (gradient_norm[index] + epsilon_z) / m_lower
            detailed.append({
                "episode_id": int(selected.iloc[index]["episode_id"]),
                "split": split,
                "horizon": horizon,
                "loss_displacement": displacement,
                "rollout_lipschitz": rollout,
                "separated_width": sep,
                "joint_width": joint,
                "separated_violation": bool(displacement > sep + 1e-12),
                "joint_violation": bool(displacement > joint + 1e-12),
                "curvature_minimum": float(curvature[index]),
            })
    detail = pd.DataFrame(detailed)
    longest = max(horizons)
    ceiling = float(np.quantile(
        detail.loc[detail["horizon"].eq(longest), "separated_width"],
        args.ceiling_quantile,
    ))

    grouped: list[dict[str, Any]] = []
    for horizon, group in detail.groupby("horizon", sort=True):
        admitted = group["separated_width"].to_numpy(float) <= ceiling
        grouped.append({
            "horizon": int(horizon),
            "rows": int(len(group)),
            "rollout_median": q(group["rollout_lipschitz"].to_numpy(float))["median"],
            "rollout_q95": q(group["rollout_lipschitz"].to_numpy(float))["q95"],
            "displacement_median": q(group["loss_displacement"].to_numpy(float))["median"],
            "displacement_q95": q(group["loss_displacement"].to_numpy(float))["q95"],
            "separated_width_median": q(group["separated_width"].to_numpy(float))["median"],
            "separated_width_q95": q(group["separated_width"].to_numpy(float))["q95"],
            "joint_width_median": q(group["joint_width"].to_numpy(float))["median"],
            "joint_width_q95": q(group["joint_width"].to_numpy(float))["q95"],
            "median_joint_over_separated": float(np.median(group["joint_width"] / np.maximum(group["separated_width"], EPS))),
            "separated_violations": int(group["separated_violation"].sum()),
            "joint_violations": int(group["joint_violation"].sum()),
            "curvature_failures": int(np.sum(group["curvature_minimum"].to_numpy(float) + 1e-12 < m_lower)),
            "frozen_width_ceiling": ceiling,
            "certified_rows": int(admitted.sum()),
            "refused_rows": int((~admitted).sum()),
            "certified_fraction": float(np.mean(admitted)),
            "ceiling_source": f"h={longest} {split} q{args.ceiling_quantile:.2f}; descriptive development-only",
        })

    detail.to_csv(tmp / "horizon_episode_rows.csv", index=False)
    write_csv(tmp / "horizon_summary.csv", grouped)
    checks = {
        "development_only_split": not any(t in split.lower() for t in PROTECTED),
        "no_protected_split_in_contract": not any(any(t in str(v).lower() for t in PROTECTED) for v in frame["split"].unique()),
        "all_values_finite": bool(np.isfinite(detail.select_dtypes(include=[np.number]).to_numpy()).all()),
        "zero_separated_violations": bool(not detail["separated_violation"].any()),
        "zero_joint_violations": bool(not detail["joint_violation"].any()),
        "zero_curvature_failures": bool(np.all(curvature + 1e-12 >= m_lower)),
    }
    result = {
        "created_utc": utc_now(),
        "decision": "PASS_DEVELOPMENT_HORIZON_SWEEP" if all(checks.values()) else "BLOCKED_DEVELOPMENT_HORIZON_SWEEP",
        "scope": "development/validation-only horizon dependence; no model, threshold, or protected endpoint selection",
        "split": split,
        "horizons": horizons,
        "rows_per_horizon": int(len(selected)),
        "maximum_available_horizon": max_available,
        "frozen_descriptive_ceiling": ceiling,
        "ceiling_quantile": args.ceiling_quantile,
        "grouped": grouped,
        "hard_checks": checks,
    }
    write_json(tmp / "summary.json", result)
    write_json(tmp / "environment.json", {
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    })
    source_files = [
        traffic_root / "traffic_routecert_v4_episode_contract.csv",
        traffic_root / "summary.json",
        exact_root / "manifest.json",
        exact_root / "graph_contract.npz",
        exact_root / f"{split}_episodes_compact.npz",
    ]
    write_json(tmp / "source_inputs.json", {
        "inputs": [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in source_files
        ]
    })
    (tmp / "FROZEN_STATUS.md").write_text(
        "# RouteCert development-only horizon sweep v1\n\n"
        f"Decision: **{result['decision']}**\n\n"
        f"Horizons: {horizons}\n\n"
        "This is a descriptive development-only sensitivity analysis. It does not retune a lockbox threshold.\n",
        encoding="utf-8",
    )
    manifest_out = {p.name: sha256_file(p) for p in sorted(tmp.iterdir()) if p.is_file() and p.name != "output_sha256_manifest.json"}
    write_json(tmp / "output_sha256_manifest.json", manifest_out)
    os.replace(tmp, out)
    print(json.dumps(result, indent=2))
    print("Output:", out)


if __name__ == "__main__":
    main()
