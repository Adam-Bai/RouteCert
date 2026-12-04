#!/usr/bin/env python3
"""Development-only operational audit for ROUTECERT.

This script answers reviewer questions that a correctness theorem alone cannot:
is the certified region nonempty, how tight is the bound, which term dominates,
how does a frozen width ceiling change the certify/refuse fraction, and what is
the matrix-free online overhead on the actual METR-LA compact contract?

The script never fits a model or changes a threshold.  By default it reads only
the named development/validation split and refuses protected split names.
Ceiling sweeps are explicitly descriptive sensitivity analyses.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


EPS = 1.0e-12
PROTECTED_TOKENS = ("test", "lockbox", "outer", "untouched", "confirmatory")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit ROUTECERT nonvacuity, decomposition, refusal, and latency."
    )
    parser.add_argument("--traffic-root", type=Path, required=True)
    parser.add_argument("--robust-root", type=Path)
    parser.add_argument("--exact-root", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--ceiling-quantiles", default="0.50,0.75,0.90,0.95")
    parser.add_argument("--latency-samples", type=int, default=64)
    parser.add_argument("--latency-repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def output_manifest(root: Path) -> dict[str, str]:
    return {
        path.name: sha256_file(path)
        for path in sorted(root.iterdir())
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def protected_name(value: str) -> bool:
    lowered = value.lower()
    return any(token in lowered for token in PROTECTED_TOKENS)


def finite_quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {}
    return {
        "min": float(np.min(values)),
        "q05": float(np.quantile(values, 0.05)),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.quantile(values, 0.50)),
        "q75": float(np.quantile(values, 0.75)),
        "q95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def find_robust_summary(root: Path) -> tuple[dict[str, Any], Path]:
    candidates = (
        root / "E11_A_robust_transport_set" / "summary.json",
        root / "summary.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        payload = read_json(path)
        if "admitted_rows" in payload:
            return payload, path
        if isinstance(payload.get("E11_A"), dict):
            return payload["E11_A"], path
    raise FileNotFoundError(f"Cannot resolve robust transport summary under {root}")


def restore_graph(
    diagonal: np.ndarray,
    edge_values: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    graph = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    graph[edge_target, edge_source] = edge_values
    np.fill_diagonal(graph, diagonal)
    graph = np.maximum(graph, 0.0)
    return graph / np.maximum(graph.sum(axis=1, keepdims=True), EPS)


def normalized_laplacian(graph: np.ndarray) -> np.ndarray:
    adjacency = np.maximum(0.5 * (graph + graph.T), 0.0)
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    positive = degree > EPS
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    normalized = inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    laplacian = np.eye(graph.shape[0], dtype=np.float64) - normalized
    return 0.5 * (laplacian + laplacian.T)


def benchmark_online_route(
    exact_root: Path,
    split: str,
    nu: float,
    samples: int,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    manifest = read_json(exact_root / "manifest.json")
    graph_path = exact_root / "graph_contract.npz"
    compact_path = exact_root / f"{split}_episodes_compact.npz"
    if not graph_path.is_file() or not compact_path.is_file():
        raise FileNotFoundError(
            f"Latency inputs missing: {graph_path} or {compact_path}"
        )
    with np.load(graph_path, allow_pickle=False) as graph:
        edge_target = np.asarray(graph["edge_target"], dtype=np.int64)
        edge_source = np.asarray(graph["edge_source"], dtype=np.int64)
    with np.load(compact_path, allow_pickle=False) as compact:
        old_diag = np.asarray(compact["old_diag"])
        old_edges = np.asarray(compact["old_edges"])
        true_diag = np.asarray(compact["true_diag"])
        true_edges = np.asarray(compact["true_edges"])
        mu_prev = np.asarray(compact["mu_prev"])
    n_nodes = int(manifest["n_nodes"])
    count = min(int(samples), len(mu_prev))
    if count <= 0:
        raise RuntimeError("No compact episodes available for latency audit")
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(mu_prev), size=count, replace=False))
    cases: list[tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]] = []
    for index in indices:
        old = restore_graph(
            old_diag[index], old_edges[index], edge_target, edge_source, n_nodes
        )
        current = restore_graph(
            true_diag[index], true_edges[index], edge_target, edge_source, n_nodes
        )
        cases.append(
            (
                sparse.csr_matrix(normalized_laplacian(old)),
                sparse.csr_matrix(normalized_laplacian(current)),
                np.asarray(mu_prev[index], dtype=np.float64),
            )
        )

    # Warm-up excludes graph reconstruction: the audited online path receives
    # realized operators and state and never forms dense D.
    for l_prev, l_current, state in cases:
        omega = l_current @ state - l_prev @ state
        _ = nu * l_current.T @ omega
    timings = np.empty(int(repeats), dtype=np.float64)
    checksum = 0.0
    for repeat in range(int(repeats)):
        start = time.perf_counter_ns()
        for l_prev, l_current, state in cases:
            omega = l_current @ state - l_prev @ state
            z = nu * l_current.T @ omega
            checksum += float(np.linalg.norm(z))
        stop = time.perf_counter_ns()
        timings[repeat] = (stop - start) / (1.0e3 * len(cases))
    return {
        "scope": (
            "CSR matrix-free TwoRoute and task pullback; dense D and operator "
            "construction excluded"
        ),
        "nodes": n_nodes,
        "channels": int(mu_prev.shape[2]) if mu_prev.ndim == 3 else 1,
        "operator_nnz": finite_quantiles(
            np.asarray(
                [old.nnz + current.nnz for old, current, _ in cases],
                dtype=np.float64,
            )
        ),
        "sampled_episodes": count,
        "repeats": int(repeats),
        "microseconds_per_episode": finite_quantiles(timings),
        "checksum": checksum,
    }


def main() -> None:
    args = parse_args()
    split = str(args.split)
    if protected_name(split):
        raise RuntimeError(f"Refusing protected split name: {split}")
    traffic_root = args.traffic_root.resolve()
    output = args.out_dir.resolve()
    temporary = output.with_name(output.name + ".tmp")
    if output.exists() or temporary.exists():
        if not args.overwrite:
            raise FileExistsError(output if output.exists() else temporary)
        if output.exists():
            shutil.rmtree(output)
        if temporary.exists():
            shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    table_path = traffic_root / "traffic_routecert_v4_episode_contract.csv"
    summary_path = traffic_root / "summary.json"
    table = pd.read_csv(table_path)
    summary = read_json(summary_path)
    if "split" not in table:
        raise RuntimeError("Traffic contract lacks split column")
    available_splits = sorted(set(table["split"].astype(str)))
    if any(protected_name(value) for value in available_splits):
        raise RuntimeError(f"Traffic contract contains protected splits: {available_splits}")
    selected = table.loc[table["split"].astype(str).eq(split)].copy()
    if selected.empty:
        raise RuntimeError(f"No rows for split={split}; available={available_splits}")

    required = (
        "horizon_loss_displacement",
        "certificate_routecert_frozen_calibration",
        "rollout_lipschitz",
        "z_norm_reconstructed",
        "gradient_norm_reconstructed",
        "m_exact_reconstructed",
    )
    missing = [name for name in required if name not in selected]
    if missing:
        raise RuntimeError(f"Traffic contract missing columns: {missing}")
    constants = summary["calibration_constants"]
    b_upper = float(constants["B_frozen_calibration_block_bootstrap_max_upper"])
    epsilon_z = float(constants["epsilon_z_numeric_conditional"])
    m_lower = float(constants["m_lower_configured"])
    observed = selected["horizon_loss_displacement"].to_numpy(dtype=np.float64)
    separated = selected[
        "certificate_routecert_frozen_calibration"
    ].to_numpy(dtype=np.float64)
    rollout = selected["rollout_lipschitz"].to_numpy(dtype=np.float64)
    z_norm = selected["z_norm_reconstructed"].to_numpy(dtype=np.float64)
    gradient_norm = selected["gradient_norm_reconstructed"].to_numpy(dtype=np.float64)
    joint = rollout * (gradient_norm + epsilon_z) / m_lower
    sep_ratio = observed / np.maximum(separated, EPS)
    joint_ratio = observed / np.maximum(joint, EPS)
    sep_numerator = b_upper + z_norm + epsilon_z
    budget_rows = [
        {
            "component": "nuisance_B",
            "median_fraction": float(np.median(b_upper / sep_numerator)),
            "q05_fraction": float(np.quantile(b_upper / sep_numerator, 0.05)),
            "q95_fraction": float(np.quantile(b_upper / sep_numerator, 0.95)),
        },
        {
            "component": "task_visible_z",
            "median_fraction": float(np.median(z_norm / sep_numerator)),
            "q05_fraction": float(np.quantile(z_norm / sep_numerator, 0.05)),
            "q95_fraction": float(np.quantile(z_norm / sep_numerator, 0.95)),
        },
        {
            "component": "numeric_epsilon_z",
            "median_fraction": float(np.median(epsilon_z / sep_numerator)),
            "q05_fraction": float(np.quantile(epsilon_z / sep_numerator, 0.05)),
            "q95_fraction": float(np.quantile(epsilon_z / sep_numerator, 0.95)),
        },
        {
            "component": "transport_radius",
            "median_fraction": 0.0,
            "q05_fraction": 0.0,
            "q95_fraction": 0.0,
        },
    ]
    write_csv(temporary / "budget_component_decomposition.csv", budget_rows)

    quantiles = [float(item) for item in args.ceiling_quantiles.split(",") if item]
    if not quantiles or any(value <= 0.0 or value >= 1.0 for value in quantiles):
        raise ValueError("Ceiling quantiles must be inside (0,1)")
    sensitivity_rows: list[dict[str, Any]] = []
    for quantile in quantiles:
        ceiling = float(np.quantile(separated, quantile))
        admitted = separated <= ceiling
        sensitivity_rows.append(
            {
                "ceiling_source": f"{split}_bound_q{quantile:.2f}",
                "ceiling": ceiling,
                "rows": int(len(selected)),
                "certified_rows": int(admitted.sum()),
                "refused_rows": int((~admitted).sum()),
                "certified_fraction": float(np.mean(admitted)),
                "bound_violations_among_certified": int(
                    np.sum(observed[admitted] > separated[admitted] + 1.0e-12)
                ),
                "median_tightness_among_certified": float(
                    np.median(sep_ratio[admitted])
                ),
                "status": "descriptive development sensitivity; not a retuned threshold",
            }
        )
    write_csv(temporary / "certificate_ceiling_sensitivity.csv", sensitivity_rows)

    robust_payload: dict[str, Any] | None = None
    robust_path: Path | None = None
    if args.robust_root is not None:
        robust_payload, robust_path = find_robust_summary(args.robust_root.resolve())

    latency: dict[str, Any] | None = None
    if args.exact_root is not None:
        latency = benchmark_online_route(
            args.exact_root.resolve(),
            split,
            float(constants["nu"]),
            args.latency_samples,
            args.latency_repeats,
            args.seed,
        )
        write_json(temporary / "online_latency_profile.json", latency)

    diagnostics = {
        "created_utc": utc_now(),
        "scope": (
            f"development-only {split} operational diagnostic; no threshold or "
            "model selection and no protected performance access"
        ),
        "traffic_root": str(traffic_root),
        "split": split,
        "rows": int(len(selected)),
        "transport": "identity; transport radius equals zero",
        "separated_certificate": {
            "bound_violations": int(np.sum(observed > separated + 1.0e-12)),
            "coverage": float(np.mean(observed <= separated + 1.0e-12)),
            "bound_width": finite_quantiles(separated),
            "loss_displacement": finite_quantiles(observed),
            "tightness_displacement_over_bound": finite_quantiles(sep_ratio),
        },
        "cancellation_aware_exact_internal_diagnostic": {
            "availability": (
                "b+z is exactly reconstructed in this exposed semi-real mechanism"
            ),
            "bound_violations": int(np.sum(observed > joint + 1.0e-12)),
            "coverage": float(np.mean(observed <= joint + 1.0e-12)),
            "bound_width": finite_quantiles(joint),
            "tightness_displacement_over_bound": finite_quantiles(joint_ratio),
            "median_width_ratio_joint_over_separated": float(
                np.median(joint / np.maximum(separated, EPS))
            ),
        },
        "curvature": {
            "configured_lower_bound": m_lower,
            "exact_minimums": finite_quantiles(
                selected["m_exact_reconstructed"].to_numpy(dtype=np.float64)
            ),
            "failed_rows": int(
                np.sum(
                    selected["m_exact_reconstructed"].to_numpy(dtype=np.float64)
                    + 1.0e-12
                    < m_lower
                )
            ),
        },
        "rollout_lipschitz": finite_quantiles(rollout),
        "budget_components": budget_rows,
        "ceiling_sensitivity_file": "certificate_ceiling_sensitivity.csv",
        "natural_pems_boundary": (
            "The PEMS-BAY study is a frozen feature-complementarity risk model, "
            "not a full ROUTECERT bound; certificate coverage and refusal are N/A."
        ),
        "robust_transport": None,
        "latency": latency,
        "hard_checks": {
            "selected_split_not_protected": not protected_name(split),
            "no_protected_split_in_contract": not any(
                protected_name(value) for value in available_splits
            ),
            "all_required_columns_present": not missing,
            "all_values_finite": bool(
                np.isfinite(
                    np.concatenate(
                        [observed, separated, joint, rollout, z_norm, gradient_norm]
                    )
                ).all()
            ),
            "separated_bound_zero_violations": bool(
                np.all(observed <= separated + 1.0e-12)
            ),
            "joint_bound_zero_violations": bool(
                np.all(observed <= joint + 1.0e-12)
            ),
            "curvature_lower_bound_valid": bool(
                np.all(
                    selected["m_exact_reconstructed"].to_numpy(dtype=np.float64)
                    + 1.0e-12
                    >= m_lower
                )
            ),
        },
    }
    if robust_payload is not None:
        total = int(robust_payload["rows"])
        diagnostics["robust_transport"] = {
            "source": str(robust_path),
            "rows": total,
            "certified_rows": int(robust_payload["admitted_rows"]),
            "refused_rows": int(robust_payload["refused_rows"]),
            "certified_fraction": float(robust_payload["admitted_rows"] / total),
            "refused_fraction": float(robust_payload["refused_rows"] / total),
            "robust_certificate_violations": int(
                robust_payload["robust_certificate_violations"]
            ),
            "point_transport_violations": int(
                robust_payload["naive_certificate_violations"]
            ),
        }
    if not all(diagnostics["hard_checks"].values()):
        decision = "BLOCKED_OPERATIONAL_NONVACUITY_AUDIT"
    else:
        decision = "PASS_DEVELOPMENT_OPERATIONAL_NONVACUITY_AUDIT"
    diagnostics["decision"] = decision
    write_json(temporary / "summary.json", diagnostics)
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = [
        "# ROUTECERT operational nonvacuity audit v1",
        "",
        f"Created at: {diagnostics['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Split: `{split}` (development/validation only)",
        f"- Rows: {len(selected)}",
        f"- Separated-bound violations: {diagnostics['separated_certificate']['bound_violations']}",
        f"- Joint-gradient-bound violations: {diagnostics['cancellation_aware_exact_internal_diagnostic']['bound_violations']}",
        f"- Curvature failures: {diagnostics['curvature']['failed_rows']}",
        (
            "- Median joint/separated width ratio: "
            f"{diagnostics['cancellation_aware_exact_internal_diagnostic']['median_width_ratio_joint_over_separated']:.6g}"
        ),
        "",
        "PEMS-BAY is explicitly N/A for certificate coverage/refusal because its",
        "natural experiment evaluates frozen structural features in a risk model,",
        "not the full conditional certificate.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    write_json(
        temporary / "output_sha256_manifest.json", output_manifest(temporary)
    )
    os.replace(temporary, output)
    print(json.dumps(diagnostics, indent=2, sort_keys=True, default=str))
    print("Output:", output)


if __name__ == "__main__":
    main()
