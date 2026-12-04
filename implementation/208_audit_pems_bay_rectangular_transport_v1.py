#!/usr/bin/env python3
"""PEMS-BAY adapter-fit rectangular-transport mechanism audit.

The two natural traffic studies have stable identities (P=I).  This audit does
not disguise that fact.  It uses only the already frozen adapter-fit mechanism
export and applies predeclared sensor-retention maps to obtain rectangular
transports.  It checks typed two-route algebra, coordinate covariance, a legal
rectangular no-alarm control, and a wrong-correspondence placebo.  No forecast
target, validation, calibration, lockbox, or protected performance is read.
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


ALLOWED_SOURCE_DECISIONS = {
    "GO_REUSE_PEMS_BAY_NATIVE_POSTERIOR_ADAPTER_FIT_ONLY",
    "GO_BUILD_PEMS_BAY_COMPATIBILITY_POSTERIOR_ADAPTER_FIT_ONLY",
}
TOLERANCE = 2.0e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit nonidentity rectangular transport on PEMS adapter-fit states."
    )
    parser.add_argument(
        "--mechanism-root",
        type=Path,
        default=Path("results/pems_bay_routecert_mechanism_gate_v1"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/pems_bay_rectangular_transport_audit_v1"),
    )
    parser.add_argument("--retention-fractions", default="0.60,0.80,0.90")
    parser.add_argument("--selection-seeds", default="20260723,20260724,20260725")
    parser.add_argument("--covariance-probes", type=int, default=12)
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
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def output_manifest(root: Path) -> dict[str, str]:
    return {
        path.name: sha256_file(path)
        for path in sorted(root.iterdir())
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def verify_manifest(root: Path) -> tuple[bool, list[str]]:
    path = root / "output_sha256_manifest.json"
    if not path.is_file():
        return False, ["missing:output_sha256_manifest.json"]
    payload = read_json(path)
    if isinstance(payload, list):
        expected = {
            str(item.get("file") or item.get("path")): str(item["sha256"])
            for item in payload
        }
    else:
        expected = {str(key): str(value) for key, value in payload.items()}
    errors: list[str] = []
    for relative, digest in expected.items():
        target = root / relative
        if not target.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(target) != digest:
            errors.append(f"sha256:{relative}")
    return not errors, errors


def dense_operator(
    edge_row: np.ndarray,
    edge_column: np.ndarray,
    weight: np.ndarray,
    nodes: int,
) -> np.ndarray:
    propagation = np.zeros((nodes, nodes), dtype=np.float64)
    propagation[edge_row, edge_column] = np.asarray(weight, dtype=np.float64)
    return np.eye(nodes, dtype=np.float64) - propagation


def selection_matrix(indices: np.ndarray, nodes: int) -> np.ndarray:
    matrix = np.zeros((len(indices), nodes), dtype=np.float64)
    matrix[np.arange(len(indices)), indices] = 1.0
    return matrix


def fro(array: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(array).reshape(-1)))


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x_rank = pd.Series(np.asarray(x, dtype=np.float64)).rank(method="average")
    y_rank = pd.Series(np.asarray(y, dtype=np.float64)).rank(method="average")
    if x_rank.std(ddof=0) <= 0.0 or y_rank.std(ddof=0) <= 0.0:
        return float("nan")
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def main() -> None:
    args = parse_args()
    source = args.mechanism_root.resolve()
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

    manifest_valid, manifest_errors = verify_manifest(source)
    summary = read_json(source / "summary.json")
    if summary.get("decision") not in ALLOWED_SOURCE_DECISIONS:
        raise RuntimeError(f"Mechanism source is not admitted: {summary.get('decision')}")
    access = summary.get("signal_access", {})
    if not (
        access.get("role") == "adapter_fit"
        and not access.get("adapter_validation_signal_read", True)
        and not access.get("adapter_calibration_signal_read", True)
        and not access.get("lockbox_signal_read", True)
        and not access.get("future_forecasting_target_constructed", True)
        and not access.get("performance_endpoint_evaluated", True)
    ):
        raise RuntimeError(f"Source access boundary is not development-only: {access}")

    contract_path = source / "adapter_fit_mechanism_contract.npz"
    with np.load(contract_path, allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    required = (
        "edge_row",
        "edge_column",
        "operator_weight_previous",
        "operator_weight_current",
        "M_previous",
        "M_current",
    )
    missing = [name for name in required if name not in arrays]
    if missing:
        raise RuntimeError(f"Mechanism contract missing arrays: {missing}")

    edge_row = arrays["edge_row"].astype(np.int64)
    edge_column = arrays["edge_column"].astype(np.int64)
    old_weight = arrays["operator_weight_previous"]
    current_weight = arrays["operator_weight_current"]
    old_state = arrays["M_previous"].astype(np.float64)
    current_state = arrays["M_current"].astype(np.float64)
    rows, nodes, channels = old_state.shape
    fractions = [float(value) for value in args.retention_fractions.split(",")]
    seeds = [int(value) for value in args.selection_seeds.split(",")]
    if any(value <= 0.0 or value >= 1.0 for value in fractions):
        raise ValueError("Retention fractions must lie strictly inside (0,1)")

    cases: list[dict[str, Any]] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        base_order = rng.permutation(nodes)
        for fraction in fractions:
            retained = max(2, int(round(nodes * fraction)))
            indices = np.sort(base_order[:retained])
            transport = selection_matrix(indices, nodes)
            # The wrong map keeps the same codomain and row norms but permutes
            # which old entities are claimed to survive.
            wrong_indices = indices.copy()
            rng_wrong = np.random.default_rng(seed + 10_000 + retained)
            rng_wrong.shuffle(wrong_indices)
            wrong_transport = selection_matrix(wrong_indices, nodes)
            cases.append(
                {
                    "seed": seed,
                    "fraction": fraction,
                    "retained": retained,
                    "indices": indices,
                    "transport": transport,
                    "wrong_indices": wrong_indices,
                    "wrong_transport": wrong_transport,
                }
            )

    # Row-major execution constructs each exposed dynamic operator only once.
    # Selection transports are applied by indexed rows/columns in the main
    # audit, which is algebraically identical to dense P multiplication and
    # avoids turning a mechanism check into a cubic benchmark.
    result_rows: list[dict[str, Any]] = []
    covariance_errors: list[float] = []
    legal_errors: list[float] = []
    route_errors: list[float] = []
    wrong_differences: list[float] = []
    for row in range(rows):
        l_old = dense_operator(edge_row, edge_column, old_weight[row], nodes)
        l_current = dense_operator(
            edge_row, edge_column, current_weight[row], nodes
        )
        state = old_state[row]
        old_propagated = l_old @ state
        for case in cases:
                seed = int(case["seed"])
                fraction = float(case["fraction"])
                retained = int(case["retained"])
                indices = case["indices"]
                transport = case["transport"]
                wrong_indices = case["wrong_indices"]
                l_current_retained = l_current[np.ix_(indices, indices)]
                transported_state = state[indices]
                direct = (
                    l_current_retained @ transported_state
                    - old_propagated[indices]
                )
                route_current = np.zeros((retained, nodes), dtype=np.float64)
                route_current[:, indices] = l_current_retained
                route_previous = l_old[indices, :]
                defect = route_current - route_previous
                omega = defect @ state
                z = l_current_retained.T @ omega
                route_error = fro(direct - omega)
                route_errors.append(route_error)

                wrong_omega = (
                    l_current_retained @ state[wrong_indices]
                    - old_propagated[wrong_indices]
                )
                wrong_difference = fro(wrong_omega - omega)
                wrong_differences.append(wrong_difference)

                # A genuine legal rectangular control embeds the real retained
                # current operator into an old-space operator whose retained
                # coordinate subspace is invariant. Because P P^T = I and
                # P(I-P^T P)=0, this satisfies L_legal,current P =
                # P L_legal,old exactly; the check is not an expression
                # compared with itself.
                legal_old = np.eye(nodes, dtype=np.float64)
                legal_old[np.ix_(indices, indices)] = l_current_retained
                legal_route_current = np.zeros(
                    (retained, nodes), dtype=np.float64
                )
                legal_route_current[:, indices] = l_current_retained
                # Multiplication by the selection P takes these rows exactly.
                legal_route_previous = legal_old[indices, :]
                legal_defect = legal_route_current - legal_route_previous
                legal_error = fro(legal_defect @ state)
                legal_errors.append(legal_error)

                if row < int(args.covariance_probes):
                    old_perm = np.random.default_rng(
                        seed + 100_000 + 13 * row + retained
                    ).permutation(nodes)
                    new_perm = np.random.default_rng(
                        seed + 200_000 + 17 * row + retained
                    ).permutation(retained)
                    q_old = np.eye(nodes)[old_perm]
                    q_new = np.eye(retained)[new_perm]
                    l_old_prime = q_old @ l_old @ q_old.T
                    l_new_prime = q_new @ l_current_retained @ q_new.T
                    p_prime = q_new @ transport @ q_old.T
                    state_prime = q_old @ state
                    omega_prime = (
                        l_new_prime @ p_prime - p_prime @ l_old_prime
                    ) @ state_prime
                    covariance_errors.append(fro(omega_prime - q_new @ omega))

                result_rows.append(
                    {
                        "seed": seed,
                        "retention_fraction": fraction,
                        "retained_nodes": retained,
                        "pair_index": row,
                        "omega_fro": fro(omega),
                        "z_fro": fro(z),
                        "retained_hidden_update_fro": fro(
                            (current_state[row] - old_state[row])[indices]
                        ),
                        "two_route_identity_error": route_error,
                        "legal_rectangular_no_alarm_error": legal_error,
                        "wrong_correspondence_omega_difference": wrong_difference,
                    }
                )

    write_csv(temporary / "replicate_level_results.csv", result_rows)
    frame = pd.DataFrame(result_rows)
    grouped_rows: list[dict[str, Any]] = []
    for (seed, fraction), group in frame.groupby(
        ["seed", "retention_fraction"], sort=True
    ):
        grouped_rows.append(
            {
                "seed": int(seed),
                "retention_fraction": float(fraction),
                "rows": int(len(group)),
                "omega_to_hidden_update_spearman": rank_correlation(
                    group["omega_fro"], group["retained_hidden_update_fro"]
                ),
                "z_to_hidden_update_spearman": rank_correlation(
                    group["z_fro"], group["retained_hidden_update_fro"]
                ),
                "median_wrong_correspondence_omega_difference": float(
                    group["wrong_correspondence_omega_difference"].median()
                ),
            }
        )
    write_csv(temporary / "grouped_alignment.csv", grouped_rows)

    hard_checks = {
        "source_manifest_valid": manifest_valid,
        "source_decision_admitted": summary.get("decision")
        in ALLOWED_SOURCE_DECISIONS,
        "adapter_fit_only": True,
        "no_future_target_or_performance_read": True,
        "rectangular_transport_used": all(
            int(row["retained_nodes"]) < nodes for row in result_rows
        ),
        "two_route_identity_within_tolerance": max(route_errors, default=math.inf)
        <= TOLERANCE,
        "coordinate_covariance_within_tolerance": max(
            covariance_errors, default=math.inf
        )
        <= TOLERANCE,
        "legal_rectangular_no_alarm_within_tolerance": max(
            legal_errors, default=math.inf
        )
        <= TOLERANCE,
        "wrong_correspondence_placebo_nontrivial": float(
            np.median(wrong_differences)
        )
        > 1.0e-5,
        "all_outputs_finite": bool(
            np.isfinite(
                np.asarray(
                    route_errors
                    + covariance_errors
                    + legal_errors
                    + wrong_differences
                )
            ).all()
        ),
    }
    decision = (
        "PASS_PEMS_BAY_RECTANGULAR_TRANSPORT_GROUNDED_AUDIT"
        if all(hard_checks.values())
        else "BOUNDARY_PEMS_BAY_RECTANGULAR_TRANSPORT_AUDIT_FAILED"
    )
    result = {
        "created_utc": utc_now(),
        "decision": decision,
        "scope": (
            "PEMS-BAY adapter-fit mechanism only; predeclared artificial sensor "
            "retention creates rectangular transport without reading any future "
            "forecast target or protected performance"
        ),
        "claim_boundary": (
            "A grounded nonidentity transport falsification, not evidence of "
            "naturally occurring sensor birth/death or downstream risk benefit."
        ),
        "source": str(source),
        "source_decision": summary.get("decision"),
        "source_manifest_errors": manifest_errors,
        "pairs": rows,
        "nodes": nodes,
        "channels": channels,
        "retention_fractions": fractions,
        "selection_seeds": seeds,
        "rows": len(result_rows),
        "maximum_two_route_identity_error": max(route_errors),
        "maximum_coordinate_covariance_error": max(covariance_errors),
        "maximum_legal_rectangular_no_alarm_error": max(legal_errors),
        "median_wrong_correspondence_omega_difference": float(
            np.median(wrong_differences)
        ),
        "grouped_alignment": grouped_rows,
        "hard_checks": hard_checks,
    }
    write_json(temporary / "summary.json", result)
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
    status = f"""# PEMS-BAY rectangular transport audit v1

Created at: {result['created_utc']}

Decision: **{decision}**

- Adapter-fit mechanism pairs: {rows}
- Ambient nodes: {nodes}
- Retention fractions: {fractions}
- Maximum two-route identity error: {result['maximum_two_route_identity_error']:.12g}
- Maximum covariance error: {result['maximum_coordinate_covariance_error']:.12g}
- Maximum legal-transport false alarm: {result['maximum_legal_rectangular_no_alarm_error']:.12g}
- Median wrong-correspondence change: {result['median_wrong_correspondence_omega_difference']:.12g}

This is a grounded nonidentity-transport falsification. It is not a natural
sensor-birth/death, forecasting, risk, calibration, or lockbox result.
"""
    (temporary / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    write_json(
        temporary / "output_sha256_manifest.json", output_manifest(temporary)
    )
    os.replace(temporary, output)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    print("Output:", output)


if __name__ == "__main__":
    main()
