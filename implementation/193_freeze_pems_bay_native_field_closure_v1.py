#!/usr/bin/env python3
"""Fit and freeze the PEMS-BAY native graph-field closure on adapter_fit.

No raw HDF5 signal is opened.  The script consumes the stage-192 adapter-fit
mechanism contract and selects a shared permutation-equivariant equation

    q_{t+1} = a q_t + b z_t + sum_{k=1}^K c_k L_t^k q_t + residual

using a chronological prefix/tail split contained entirely inside adapter_fit.
The smallest graph order within one block standard error of the fit-only best
is selected, then refitted on all adapter-fit transitions.  Adapter-validation,
calibration, and lockbox remain unopened.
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
from scipy.sparse import csr_matrix


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MECHANISM = ROOT / "results" / "pems_bay_routecert_mechanism_gate_v1"
DEFAULT_OUT = ROOT / "results" / "pems_bay_native_field_closure_v1"
SOURCE_DECISION = "GO_REUSE_PEMS_BAY_NATIVE_POSTERIOR_ADAPTER_FIT_ONLY"
OUTPUT_DECISION = "FROZEN_PEMS_BAY_NATIVE_FIELD_CLOSURE_ADAPTER_FIT_ONLY"


def parse_number_list(text: str, kind: type) -> list[Any]:
    values = [kind(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected a nonempty comma-separated list")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select and freeze a PEMS-BAY native graph-field equation."
    )
    parser.add_argument("--mechanism-root", type=Path, default=DEFAULT_MECHANISM)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--orders", default="0,1,2,3,4")
    parser.add_argument("--ridge-grid", default="0,1e-8,1e-6,1e-4,1e-2,1,100")
    parser.add_argument("--inner-fit-fraction", type=float, default=0.80)
    parser.add_argument("--block-length", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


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
    path = root / "output_sha256_manifest.json"
    if not path.is_file():
        return False, ["missing:output_sha256_manifest.json"]
    expected = read_json(path)
    errors: list[str] = []
    for relative, digest in expected.items():
        target = root / relative
        if not target.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(target) != digest:
            errors.append(f"sha256:{relative}")
    return not errors, errors


def refuse_protected_output(path: Path) -> None:
    forbidden = {"test", "testing", "lockbox", "protected"}
    if any(part.lower() in forbidden for part in path.parts):
        raise RuntimeError(f"Refusing protected output path: {path}")


def propagate(
    state: np.ndarray,
    weight: np.ndarray,
    row: np.ndarray,
    column: np.ndarray,
) -> np.ndarray:
    if state.ndim != 3 or weight.ndim != 2 or len(state) != len(weight):
        raise ValueError("Invalid batched sparse propagation arrays")
    output = np.empty_like(state, dtype=np.float32)
    nodes = state.shape[1]
    for index in range(len(state)):
        operator = csr_matrix(
            (weight[index].astype(np.float64), (row, column)),
            shape=(nodes, nodes),
        )
        output[index] = operator.dot(state[index]).astype(np.float32)
    return output


def laplacian_power_library(
    q: np.ndarray,
    weight: np.ndarray,
    row: np.ndarray,
    column: np.ndarray,
    maximum_order: int,
) -> list[np.ndarray]:
    powers: list[np.ndarray] = []
    current = q.astype(np.float32, copy=True)
    for _ in range(maximum_order):
        current = current - propagate(current, weight, row, column)
        powers.append(current.astype(np.float32, copy=True))
    return powers


def feature_scales(features: list[np.ndarray], indices: np.ndarray) -> np.ndarray:
    scales = []
    for feature in features:
        value = float(np.sqrt(np.mean(np.square(feature[indices], dtype=np.float64))))
        scales.append(max(value, 1.0e-12))
    return np.asarray(scales, dtype=np.float64)


def normal_equations(
    features: list[np.ndarray],
    target: np.ndarray,
    indices: np.ndarray,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    count = int(np.prod(target[indices].shape))
    gram = np.empty((len(features), len(features)), dtype=np.float64)
    cross = np.empty(len(features), dtype=np.float64)
    normalized = [
        feature[indices].astype(np.float64, copy=False) / scales[position]
        for position, feature in enumerate(features)
    ]
    target_values = target[indices].astype(np.float64, copy=False)
    for left in range(len(features)):
        cross[left] = float(np.sum(normalized[left] * target_values) / count)
        for right in range(left, len(features)):
            value = float(np.sum(normalized[left] * normalized[right]) / count)
            gram[left, right] = value
            gram[right, left] = value
    return gram, cross, count


def fit_shared_equation(
    features: list[np.ndarray],
    target: np.ndarray,
    indices: np.ndarray,
    ridge: float,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    gram, cross, _ = normal_equations(features, target, indices, scales)
    system = gram + ridge * np.eye(len(features), dtype=np.float64)
    normalized_coefficient = np.linalg.pinv(system, rcond=1.0e-12) @ cross
    coefficient = normalized_coefficient / scales
    stationarity = float(np.linalg.norm(system @ normalized_coefficient - cross))
    return coefficient, normalized_coefficient, stationarity


def predict(features: list[np.ndarray], coefficient: np.ndarray) -> np.ndarray:
    output = np.zeros_like(features[0], dtype=np.float64)
    for value, feature in zip(coefficient, features):
        output += float(value) * feature
    return output.astype(np.float32)


def time_errors(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.mean(
        np.square(prediction.astype(np.float64) - target.astype(np.float64)),
        axis=(1, 2),
    )


def normalized_mse(prediction: np.ndarray, target: np.ndarray) -> float:
    denominator = float(np.mean(np.square(target.astype(np.float64))))
    if denominator <= 0.0:
        raise RuntimeError("Degenerate field target")
    return float(np.mean(time_errors(prediction, target)) / denominator)


def block_standard_error(errors: np.ndarray, block_length: int) -> float:
    means = [
        float(np.mean(errors[start : min(start + block_length, len(errors))]))
        for start in range(0, len(errors), block_length)
        if len(errors[start : min(start + block_length, len(errors))]) > 0
    ]
    if len(means) < 2:
        return float("inf")
    return float(np.std(means, ddof=1) / math.sqrt(len(means)))


def feature_names(order: int) -> list[str]:
    return ["field", "structural_gradient"] + [
        f"L_power_{value}_field" for value in range(1, order + 1)
    ]


def main() -> None:
    args = parse_args()
    mechanism_root = resolve(args.mechanism_root)
    output = resolve(args.out_dir)
    refuse_protected_output(output)
    temporary = output.with_name(output.name + ".tmp")
    if output.exists() or temporary.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {output}, {temporary}")
        if output.exists():
            shutil.rmtree(output)
        if temporary.exists():
            shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)

    orders = sorted(set(parse_number_list(args.orders, int)))
    ridge_grid = sorted(set(parse_number_list(args.ridge_grid, float)))
    if orders[0] != 0 or any(value < 0 for value in orders):
        raise ValueError("orders must include zero and be nonnegative")
    if orders != list(range(orders[-1] + 1)):
        raise ValueError("orders must be contiguous from zero")
    if ridge_grid[0] < 0.0 or args.block_length <= 1:
        raise ValueError("Invalid ridge grid or block length")
    if not 0.60 <= args.inner_fit_fraction <= 0.90:
        raise ValueError("inner-fit-fraction must lie in [0.60,0.90]")

    summary_source = read_json(mechanism_root / "summary.json")
    manifest_valid, manifest_errors = validate_manifest(mechanism_root)
    if summary_source.get("decision") != SOURCE_DECISION:
        raise RuntimeError(f"Unexpected source decision: {summary_source.get('decision')}")
    if not manifest_valid:
        raise RuntimeError(f"Source manifest failed: {manifest_errors}")
    if not summary_source.get("backend_passed") or not summary_source.get(
        "native_posterior_passed"
    ):
        raise RuntimeError("Source gate does not authorize native posterior reuse")
    if not all(bool(value) for value in summary_source["hard_checks"].values()):
        raise RuntimeError("Source mechanism audit has a failed hard check")

    contract_path = mechanism_root / "adapter_fit_mechanism_contract.npz"
    tensors = np.load(contract_path, allow_pickle=False)
    q_all = np.asarray(tensors["hidden_update"], dtype=np.float32)
    z_all = np.asarray(tensors["structural_gradient_z"], dtype=np.float32)
    weight_all = np.asarray(tensors["operator_weight_current"], dtype=np.float32)
    row = np.asarray(tensors["edge_row"], dtype=np.int64)
    column = np.asarray(tensors["edge_column"], dtype=np.int64)
    source_index = np.asarray(tensors["current_source_index"], dtype=np.int64)
    if not (len(q_all) == len(z_all) == len(weight_all) == len(source_index)):
        raise RuntimeError("Mechanism tensor rows are not aligned")
    if len(q_all) < 20:
        raise RuntimeError("Too few field rows")

    q = q_all[:-1]
    z = z_all[:-1]
    target = q_all[1:]
    weight = weight_all[:-1]
    transition_source = source_index[:-1]
    target_source = source_index[1:]
    maximum_order = orders[-1]
    powers = laplacian_power_library(q, weight, row, column, maximum_order)
    full_features = [q, z] + powers

    transition_rows = len(target)
    selection_start = int(math.floor(args.inner_fit_fraction * transition_rows))
    fit_end = selection_start - 1
    fit_indices = np.arange(0, fit_end, dtype=np.int64)
    selection_indices = np.arange(selection_start, transition_rows, dtype=np.int64)
    if len(fit_indices) == 0 or len(selection_indices) < args.block_length:
        raise RuntimeError("Empty or undersized fit-only selection split")
    # One field-step embargo: the final prefix target cannot become the first
    # selection input.
    embargo_source_index = int(target_source[fit_end - 1])

    selection_rows: list[dict[str, Any]] = []
    fitted: dict[tuple[int, float], tuple[np.ndarray, np.ndarray, float]] = {}
    prediction_cache: dict[tuple[int, float], np.ndarray] = {}
    for order in orders:
        features = full_features[: 2 + order]
        scales = feature_scales(features, fit_indices)
        for ridge in ridge_grid:
            coefficient, normalized_coefficient, stationarity = fit_shared_equation(
                features, target, fit_indices, ridge, scales
            )
            prediction = predict(features, coefficient)
            errors = time_errors(
                prediction[selection_indices], target[selection_indices]
            )
            n_mse = normalized_mse(
                prediction[selection_indices], target[selection_indices]
            )
            row_result = {
                "order": order,
                "ridge": ridge,
                "fit_rows": int(len(fit_indices)),
                "selection_rows": int(len(selection_indices)),
                "selection_mse": float(np.mean(errors)),
                "selection_normalized_mse": n_mse,
                "selection_block_standard_error_mse": block_standard_error(
                    errors, args.block_length
                ),
                "stationarity_error": stationarity,
                "coefficient_l2": float(np.linalg.norm(coefficient)),
            }
            selection_rows.append(row_result)
            fitted[(order, ridge)] = (
                coefficient,
                normalized_coefficient,
                stationarity,
            )
            prediction_cache[(order, ridge)] = prediction

    best = min(selection_rows, key=lambda item: item["selection_mse"])
    best_limit = float(
        best["selection_mse"] + best["selection_block_standard_error_mse"]
    )
    eligible = [row_item for row_item in selection_rows if row_item["selection_mse"] <= best_limit]
    selected = min(
        eligible,
        key=lambda item: (
            int(item["order"]),
            float(item["selection_mse"]),
            -float(item["ridge"]),
        ),
    )
    selected_order = int(selected["order"])
    selected_ridge = float(selected["ridge"])
    scalar_rows = [item for item in selection_rows if int(item["order"]) == 0]
    scalar_selected = min(scalar_rows, key=lambda item: item["selection_mse"])
    scalar_ridge = float(scalar_selected["ridge"])
    selected_prediction = prediction_cache[(selected_order, selected_ridge)]
    scalar_prediction = prediction_cache[(0, scalar_ridge)]
    selected_gain_over_zero = float(
        1.0
        - normalized_mse(
            selected_prediction[selection_indices], target[selection_indices]
        )
    )
    selected_gain_over_scalar_mse = float(
        np.mean(
            time_errors(
                scalar_prediction[selection_indices], target[selection_indices]
            )
            - time_errors(
                selected_prediction[selection_indices], target[selection_indices]
            )
        )
    )

    all_indices = np.arange(transition_rows, dtype=np.int64)
    selected_features = full_features[: 2 + selected_order]
    selected_scales = feature_scales(selected_features, all_indices)
    selected_coefficient, selected_normalized, selected_stationarity = fit_shared_equation(
        selected_features,
        target,
        all_indices,
        selected_ridge,
        selected_scales,
    )
    scalar_features = full_features[:2]
    scalar_scales = feature_scales(scalar_features, all_indices)
    scalar_coefficient, scalar_normalized, scalar_stationarity = fit_shared_equation(
        scalar_features,
        target,
        all_indices,
        scalar_ridge,
        scalar_scales,
    )
    selected_model = {
        "equation": "q_next = a*q + b*z + sum_k c_k*L^k*q",
        "operator": "L=I-S using the frozen model's actual dynamic symmetric propagation",
        "transport": "stable identity",
        "order": selected_order,
        "ridge": selected_ridge,
        "feature_names": feature_names(selected_order),
        "feature_scales_full_adapter_fit": selected_scales.tolist(),
        "coefficients_raw_geometry": {
            name: float(value)
            for name, value in zip(
                feature_names(selected_order), selected_coefficient
            )
        },
        "coefficients_normalized_geometry": selected_normalized.tolist(),
        "stationarity_error": selected_stationarity,
        "fit_transition_rows": transition_rows,
        "source_index_min": int(transition_source.min()),
        "target_index_max": int(target_source.max()),
    }
    scalar_model = {
        "equation": "q_next = a*q + b*z",
        "order": 0,
        "ridge": scalar_ridge,
        "feature_names": feature_names(0),
        "feature_scales_full_adapter_fit": scalar_scales.tolist(),
        "coefficients_raw_geometry": {
            name: float(value)
            for name, value in zip(feature_names(0), scalar_coefficient)
        },
        "coefficients_normalized_geometry": scalar_normalized.tolist(),
        "stationarity_error": scalar_stationarity,
    }
    write_json(temporary / "FROZEN_FIELD_MODEL.json", selected_model)
    write_json(temporary / "FROZEN_SCALAR_CONTROL.json", scalar_model)
    write_csv(temporary / "fit_only_selection_grid.csv", selection_rows)

    selected_order_at_upper_boundary = selected_order == orders[-1]
    selected_ridge_at_upper_boundary = selected_ridge == ridge_grid[-1]
    scalar_ridge_at_upper_boundary = scalar_ridge == ridge_grid[-1]
    hard_checks = {
        "source_decision_authorizes_native_reuse": True,
        "source_manifest_valid": manifest_valid,
        "source_backend_and_native_posterior_passed": True,
        "adapter_fit_contract_only": True,
        "no_raw_hdf_or_later_role_read": True,
        "chronological_selection_prefix_only": True,
        "one_field_step_embargo_applied": bool(
            int(transition_source[selection_start]) > embargo_source_index
        ),
        "orders_contiguous_from_zero": True,
        "all_grid_metrics_finite": bool(
            all(
                np.isfinite(float(value))
                for item in selection_rows
                for value in item.values()
            )
        ),
        "selected_model_stationarity_finite": bool(
            np.isfinite(selected_stationarity)
        ),
        "scalar_model_stationarity_finite": bool(np.isfinite(scalar_stationarity)),
    }
    grid_closed = bool(
        not selected_order_at_upper_boundary
        and not selected_ridge_at_upper_boundary
        and not scalar_ridge_at_upper_boundary
    )
    if not all(hard_checks.values()):
        decision = "BLOCKED_PEMS_BAY_FIELD_CLOSURE_TECHNICAL_AUDIT"
        next_action = "Repair the technical audit without opening adapter-validation."
    elif not grid_closed:
        decision = "BLOCKED_PEMS_BAY_FIELD_CLOSURE_GRID_NOT_CLOSED"
        next_action = "Expand only the boundary grid on adapter_fit; adapter-validation remains closed."
    else:
        decision = OUTPUT_DECISION
        next_action = (
            "Evaluate this exact selected equation and scalar control once on "
            "adapter-validation without retuning."
        )

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "PEMS-BAY adapter_fit mechanism contract only; no raw HDF, "
            "adapter-validation, calibration, lockbox, or task performance read"
        ),
        "decision": decision,
        "source_decision": summary_source["decision"],
        "transition_rows": transition_rows,
        "fit_prefix_rows": int(len(fit_indices)),
        "fit_selection_rows": int(len(selection_indices)),
        "field_step_embargo_rows": 1,
        "selection_rule": (
            "smallest graph order within one nonoverlapping-block standard error "
            "of the adapter-fit chronological-tail best"
        ),
        "best_grid_point": best,
        "selected_order": selected_order,
        "selected_ridge": selected_ridge,
        "selected_order_at_upper_boundary": selected_order_at_upper_boundary,
        "selected_ridge_at_upper_boundary": selected_ridge_at_upper_boundary,
        "scalar_ridge": scalar_ridge,
        "scalar_ridge_at_upper_boundary": scalar_ridge_at_upper_boundary,
        "grid_closed": grid_closed,
        "fit_only_selected_normalized_mse": float(
            selected["selection_normalized_mse"]
        ),
        "fit_only_scalar_normalized_mse": float(
            scalar_selected["selection_normalized_mse"]
        ),
        "fit_only_gain_over_zero_normalized_mse": selected_gain_over_zero,
        "fit_only_graph_gain_over_scalar_mse": selected_gain_over_scalar_mse,
        "selected_model": selected_model,
        "scalar_control": scalar_model,
        "hard_checks": hard_checks,
        "next_action": next_action,
        "claim_boundary": (
            "This freezes a field equation using adapter_fit only. Its graph-specific "
            "increment and task visibility have not yet been evaluated."
        ),
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            **vars(args),
            "mechanism_root": str(mechanism_root),
            "out_dir": str(output),
            "orders_parsed": orders,
            "ridge_grid_parsed": ridge_grid,
        },
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy_sparse_backend": "csr_matrix",
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "source_summary_sha256": sha256_file(mechanism_root / "summary.json"),
            "source_contract_sha256": sha256_file(contract_path),
        },
    )
    status = f"""# PEMS-BAY native graph-field closure v1

Created at: {summary['created_utc']}

Decision: **{decision}**

- Adapter-fit field transitions: {transition_rows}
- Selected graph order: {selected_order}
- Selected ridge: {selected_ridge:.12g}
- Selected order at upper boundary: {selected_order_at_upper_boundary}
- Selected ridge at upper boundary: {selected_ridge_at_upper_boundary}
- Fit-only selected normalized MSE: {summary['fit_only_selected_normalized_mse']:.12g}
- Fit-only scalar normalized MSE: {summary['fit_only_scalar_normalized_mse']:.12g}
- Fit-only graph gain over scalar MSE: {selected_gain_over_scalar_mse:.12g}

The equation and scalar control are now immutable. Adapter-validation,
calibration, task loss, and lockbox evidence remain unopened.
"""
    (temporary / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    audit_lines = [
        f"created_utc={summary['created_utc']}",
        f"decision={decision}",
        f"source_summary_sha256={sha256_file(mechanism_root / 'summary.json')}",
        f"source_contract_sha256={sha256_file(contract_path)}",
        f"selected_order={selected_order}",
        f"selected_ridge={selected_ridge:.17g}",
        f"grid_closed={str(grid_closed).lower()}",
    ]
    audit_lines.extend(
        f"hard_check.{key}={str(value).lower()}" for key, value in hard_checks.items()
    )
    (temporary / "audit.log").write_text(
        "\n".join(audit_lines) + "\n", encoding="utf-8"
    )
    write_json(temporary / "output_sha256_manifest.json", output_manifest(temporary))
    os.replace(temporary, output)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    print("Output:", output)


if __name__ == "__main__":
    main()
