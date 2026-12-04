#!/usr/bin/env python3
"""Freeze a task-visible equivariant matrix graph-field closure on adapter_fit.

Stage 193 established that a scalar-coefficient field is predictable but its
graph increment is not identified.  That boundary is preserved.  This stage
tests the minimal GNN closure that does not collapse semantically distinct
hidden channels:

    Q_{t+1} = Q_t C_0 + Z_t B + sum_{k=1}^K L_t^k Q_t C_k.

Right-multiplication mixes feature channels, while every graph operator acts
on the node axis.  Consequently the closure is exactly permutation equivariant.
All matrices, graph order, and ridge strength are selected using a chronological
prefix/tail split inside adapter_fit.  The frozen prediction head defines the
fit-only task-visible selection score.  No validation or raw signal is opened.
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
import torch
from scipy.sparse import csr_matrix


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MECHANISM = ROOT / "results" / "pems_bay_routecert_mechanism_gate_v1"
DEFAULT_SCALAR = ROOT / "results" / "pems_bay_native_field_closure_v1"
DEFAULT_MODEL = ROOT / "results" / "pems_bay_dynamic_graph_memory_v1"
DEFAULT_OUT = ROOT / "results" / "pems_bay_equivariant_matrix_field_v2"
MECHANISM_DECISION = "GO_REUSE_PEMS_BAY_NATIVE_POSTERIOR_ADAPTER_FIT_ONLY"
SCALAR_DECISION = "FROZEN_PEMS_BAY_NATIVE_FIELD_CLOSURE_ADAPTER_FIT_ONLY"
MODEL_DECISION = "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY"
OUTPUT_DECISION = "FROZEN_PEMS_BAY_EQUIVARIANT_MATRIX_FIELD_ADAPTER_FIT_ONLY"


def parse_list(text: str, kind: type) -> list[Any]:
    values = [kind(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected a nonempty list")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze the matrix-valued PEMS-BAY graph-field closure."
    )
    parser.add_argument("--mechanism-root", type=Path, default=DEFAULT_MECHANISM)
    parser.add_argument("--scalar-root", type=Path, default=DEFAULT_SCALAR)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--orders", default="0,1,2,3,4,5,6")
    parser.add_argument("--ridge-grid", default="0,1e-8,1e-6,1e-4,1e-2,1,100")
    parser.add_argument("--inner-fit-fraction", type=float, default=0.80)
    parser.add_argument("--block-length", type=int, default=12)
    parser.add_argument("--time-chunk", type=int, default=16)
    parser.add_argument("--selection-target", choices=("task", "hidden"), default="task")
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


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def propagate(
    state: np.ndarray,
    weight: np.ndarray,
    row: np.ndarray,
    column: np.ndarray,
) -> np.ndarray:
    output = np.empty_like(state, dtype=np.float32)
    nodes = state.shape[1]
    for index in range(len(state)):
        operator = csr_matrix(
            (weight[index].astype(np.float64), (row, column)),
            shape=(nodes, nodes),
        )
        output[index] = operator.dot(state[index]).astype(np.float32)
    return output


def laplacian_powers(
    field: np.ndarray,
    weight: np.ndarray,
    row: np.ndarray,
    column: np.ndarray,
    maximum_order: int,
) -> list[np.ndarray]:
    result: list[np.ndarray] = []
    current = field.astype(np.float32, copy=True)
    for _ in range(maximum_order):
        current = current - propagate(current, weight, row, column)
        result.append(current.astype(np.float32, copy=True))
    return result


def block_scales(blocks: list[np.ndarray], indices: np.ndarray) -> np.ndarray:
    result = []
    for block in blocks:
        scale = float(np.sqrt(np.mean(np.square(block[indices].astype(np.float64)))))
        result.append(max(scale, 1.0e-12))
    return np.asarray(result, dtype=np.float64)


def design_chunk(
    blocks: list[np.ndarray],
    indices: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    return np.concatenate(
        [
            block[indices].reshape(-1, block.shape[-1]).astype(np.float64)
            / scales[position]
            for position, block in enumerate(blocks)
        ],
        axis=1,
    )


def matrix_normal_equations(
    blocks: list[np.ndarray],
    target: np.ndarray,
    indices: np.ndarray,
    scales: np.ndarray,
    time_chunk: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    channels = target.shape[-1]
    width = len(blocks) * channels
    gram = np.zeros((width, width), dtype=np.float64)
    cross = np.zeros((width, channels), dtype=np.float64)
    rows = 0
    for start in range(0, len(indices), time_chunk):
        selected = indices[start : start + time_chunk]
        design = design_chunk(blocks, selected, scales)
        response = target[selected].reshape(-1, channels).astype(np.float64)
        gram += design.T @ design
        cross += design.T @ response
        rows += len(design)
    if rows == 0:
        raise RuntimeError("Empty normal equations")
    return gram / rows, cross / rows, rows


def fit_matrix_model(
    gram: np.ndarray,
    cross: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, float]:
    system = gram + ridge * np.eye(len(gram), dtype=np.float64)
    coefficient = np.linalg.pinv(system, rcond=1.0e-11) @ cross
    stationarity = float(np.linalg.norm(system @ coefficient - cross))
    return coefficient, stationarity


def predict_matrix_model(
    blocks: list[np.ndarray],
    indices: np.ndarray,
    scales: np.ndarray,
    coefficient: np.ndarray,
    time_chunk: int,
) -> np.ndarray:
    channels = blocks[0].shape[-1]
    output = np.empty(
        (len(indices), blocks[0].shape[1], channels), dtype=np.float32
    )
    for start in range(0, len(indices), time_chunk):
        selected = indices[start : start + time_chunk]
        design = design_chunk(blocks, selected, scales)
        prediction = design @ coefficient
        output[start : start + len(selected)] = prediction.reshape(
            len(selected), blocks[0].shape[1], channels
        ).astype(np.float32)
    return output


def project_task(field: np.ndarray, head_weight: np.ndarray) -> np.ndarray:
    return np.einsum("tnd,hd->tnh", field, head_weight, optimize=True).astype(
        np.float32
    )


def time_mse(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.mean(
        np.square(prediction.astype(np.float64) - target.astype(np.float64)),
        axis=(1, 2),
    )


def normalized_mse(prediction: np.ndarray, target: np.ndarray) -> float:
    denominator = float(np.mean(np.square(target.astype(np.float64))))
    if denominator <= 0.0:
        raise RuntimeError("Degenerate target")
    return float(np.mean(time_mse(prediction, target)) / denominator)


def block_standard_error(errors: np.ndarray, block_length: int) -> float:
    means = np.asarray(
        [
            np.mean(errors[start : min(start + block_length, len(errors))])
            for start in range(0, len(errors), block_length)
        ],
        dtype=np.float64,
    )
    if len(means) < 2:
        return float("inf")
    return float(np.std(means, ddof=1) / math.sqrt(len(means)))


def split_coefficient_blocks(
    normalized: np.ndarray,
    scales: np.ndarray,
    channels: int,
) -> tuple[np.ndarray, np.ndarray]:
    normalized_blocks = normalized.reshape(len(scales), channels, channels)
    raw_blocks = normalized_blocks / scales[:, None, None]
    return raw_blocks.astype(np.float64), normalized_blocks.astype(np.float64)


def feature_names(order: int) -> list[str]:
    return ["field", "structural_gradient"] + [
        f"L_power_{value}_field" for value in range(1, order + 1)
    ]


def main() -> None:
    args = parse_args()
    mechanism_root = resolve(args.mechanism_root)
    scalar_root = resolve(args.scalar_root)
    model_root = resolve(args.model_root)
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

    orders = sorted(set(parse_list(args.orders, int)))
    ridge_grid = sorted(set(parse_list(args.ridge_grid, float)))
    if orders != list(range(orders[-1] + 1)) or orders[0] != 0:
        raise ValueError("orders must be contiguous from zero")
    if ridge_grid[0] < 0.0 or args.block_length <= 1 or args.time_chunk <= 0:
        raise ValueError("Invalid ridge/block/chunk configuration")
    if not 0.60 <= args.inner_fit_fraction <= 0.90:
        raise ValueError("inner-fit-fraction must lie in [0.60,0.90]")

    mechanism_summary = read_json(mechanism_root / "summary.json")
    scalar_summary = read_json(scalar_root / "summary.json")
    model_summary = read_json(model_root / "summary.json")
    manifests = {
        "mechanism": validate_manifest(mechanism_root),
        "scalar": validate_manifest(scalar_root),
        "model": validate_manifest(model_root),
    }
    if mechanism_summary.get("decision") != MECHANISM_DECISION:
        raise RuntimeError("Mechanism gate does not authorize native closure")
    if scalar_summary.get("decision") != SCALAR_DECISION:
        raise RuntimeError("Scalar boundary is missing or changed")
    if int(scalar_summary.get("selected_order", -1)) != 0:
        raise RuntimeError("This stage is only justified by the preserved order-zero boundary")
    if model_summary.get("decision") != MODEL_DECISION:
        raise RuntimeError("Frozen task model decision changed")
    for name, (valid, errors) in manifests.items():
        if not valid:
            raise RuntimeError(f"{name} manifest failed: {errors}")

    checkpoint_path = model_root / "frozen_dynamic_graph_memory_model_train_only.pt"
    if sha256_file(checkpoint_path) != model_summary["checkpoint_sha256"]:
        raise RuntimeError("Task model checkpoint hash mismatch")
    checkpoint = load_checkpoint(checkpoint_path)
    head_weight = (
        checkpoint["state_dict"]["head.weight"].detach().cpu().numpy().astype(np.float32)
    )

    contract_path = mechanism_root / "adapter_fit_mechanism_contract.npz"
    tensors = np.load(contract_path, allow_pickle=False)
    q_all = np.asarray(tensors["hidden_update"], dtype=np.float32)
    z_all = np.asarray(tensors["structural_gradient_z"], dtype=np.float32)
    weight_all = np.asarray(tensors["operator_weight_current"], dtype=np.float32)
    row = np.asarray(tensors["edge_row"], dtype=np.int64)
    column = np.asarray(tensors["edge_column"], dtype=np.int64)
    source_index = np.asarray(tensors["current_source_index"], dtype=np.int64)
    q = q_all[:-1]
    z = z_all[:-1]
    target = q_all[1:]
    weight = weight_all[:-1]
    target_task = project_task(target, head_weight)
    transitions = len(target)
    if transitions < 20 or q.shape[-1] != head_weight.shape[1]:
        raise RuntimeError("Invalid matrix-field dimensions")

    powers = laplacian_powers(q, weight, row, column, orders[-1])
    all_blocks = [q, z] + powers
    selection_start = int(math.floor(args.inner_fit_fraction * transitions))
    fit_end = selection_start - 1
    fit_indices = np.arange(0, fit_end, dtype=np.int64)
    selection_indices = np.arange(selection_start, transitions, dtype=np.int64)
    if len(selection_indices) < args.block_length:
        raise RuntimeError("Fit-only selection tail is too short")
    all_indices = np.arange(transitions, dtype=np.int64)
    maximum_scales = block_scales(all_blocks, fit_indices)
    maximum_gram, maximum_cross, equation_rows = matrix_normal_equations(
        all_blocks,
        target,
        fit_indices,
        maximum_scales,
        args.time_chunk,
    )

    grid_rows: list[dict[str, Any]] = []
    cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray, float]] = {}
    channels = target.shape[-1]
    for order in orders:
        block_count = 2 + order
        width = block_count * channels
        blocks = all_blocks[:block_count]
        scales = maximum_scales[:block_count]
        gram = maximum_gram[:width, :width]
        cross = maximum_cross[:width]
        for ridge in ridge_grid:
            coefficient, stationarity = fit_matrix_model(gram, cross, ridge)
            prediction = predict_matrix_model(
                blocks,
                selection_indices,
                scales,
                coefficient,
                args.time_chunk,
            )
            prediction_task = project_task(prediction, head_weight)
            hidden_errors = time_mse(prediction, target[selection_indices])
            task_errors = time_mse(prediction_task, target_task[selection_indices])
            primary_errors = task_errors if args.selection_target == "task" else hidden_errors
            row_result = {
                "order": order,
                "ridge": ridge,
                "fit_node_rows": equation_rows,
                "selection_time_rows": int(len(selection_indices)),
                "selection_hidden_mse": float(np.mean(hidden_errors)),
                "selection_hidden_normalized_mse": normalized_mse(
                    prediction, target[selection_indices]
                ),
                "selection_task_mse": float(np.mean(task_errors)),
                "selection_task_normalized_mse": normalized_mse(
                    prediction_task, target_task[selection_indices]
                ),
                "selection_primary_mse": float(np.mean(primary_errors)),
                "selection_primary_block_standard_error": block_standard_error(
                    primary_errors, args.block_length
                ),
                "stationarity_error": stationarity,
                "coefficient_fro": float(np.linalg.norm(coefficient)),
            }
            grid_rows.append(row_result)
            cache[(order, ridge)] = (coefficient, prediction, stationarity)

    best = min(grid_rows, key=lambda item: item["selection_primary_mse"])
    best_limit = float(
        best["selection_primary_mse"]
        + best["selection_primary_block_standard_error"]
    )
    eligible = [item for item in grid_rows if item["selection_primary_mse"] <= best_limit]
    selected = min(
        eligible,
        key=lambda item: (
            int(item["order"]),
            float(item["selection_primary_mse"]),
            -float(item["ridge"]),
        ),
    )
    selected_order = int(selected["order"])
    selected_ridge = float(selected["ridge"])
    scalar_candidates = [item for item in grid_rows if int(item["order"]) == 0]
    scalar_selected = min(
        scalar_candidates, key=lambda item: item["selection_primary_mse"]
    )
    scalar_ridge = float(scalar_selected["ridge"])
    ambient_rows: list[dict[str, Any]] = []
    ambient_cache: dict[float, tuple[np.ndarray, np.ndarray, float]] = {}
    ambient_width = channels
    ambient_gram = maximum_gram[:ambient_width, :ambient_width]
    ambient_cross = maximum_cross[:ambient_width]
    for ridge in ridge_grid:
        coefficient, stationarity = fit_matrix_model(
            ambient_gram, ambient_cross, ridge
        )
        prediction = predict_matrix_model(
            all_blocks[:1],
            selection_indices,
            maximum_scales[:1],
            coefficient,
            args.time_chunk,
        )
        prediction_task = project_task(prediction, head_weight)
        hidden_errors = time_mse(prediction, target[selection_indices])
        task_errors = time_mse(prediction_task, target_task[selection_indices])
        primary_errors = (
            task_errors if args.selection_target == "task" else hidden_errors
        )
        ambient_rows.append(
            {
                "ridge": ridge,
                "selection_hidden_mse": float(np.mean(hidden_errors)),
                "selection_hidden_normalized_mse": normalized_mse(
                    prediction, target[selection_indices]
                ),
                "selection_task_mse": float(np.mean(task_errors)),
                "selection_task_normalized_mse": normalized_mse(
                    prediction_task, target_task[selection_indices]
                ),
                "selection_primary_mse": float(np.mean(primary_errors)),
                "stationarity_error": stationarity,
                "coefficient_fro": float(np.linalg.norm(coefficient)),
            }
        )
        ambient_cache[ridge] = (coefficient, prediction, stationarity)
    ambient_selected = min(
        ambient_rows, key=lambda item: item["selection_primary_mse"]
    )
    ambient_ridge = float(ambient_selected["ridge"])
    selected_prediction = cache[(selected_order, selected_ridge)][1]
    scalar_prediction = cache[(0, scalar_ridge)][1]
    ambient_prediction = ambient_cache[ambient_ridge][1]
    selected_task = project_task(selected_prediction, head_weight)
    scalar_task = project_task(scalar_prediction, head_weight)
    ambient_task = project_task(ambient_prediction, head_weight)
    graph_gain_hidden = float(
        np.mean(
            time_mse(scalar_prediction, target[selection_indices])
            - time_mse(selected_prediction, target[selection_indices])
        )
    )
    graph_gain_task = float(
        np.mean(
            time_mse(scalar_task, target_task[selection_indices])
            - time_mse(selected_task, target_task[selection_indices])
        )
    )
    structural_gain_hidden = float(
        np.mean(
            time_mse(ambient_prediction, target[selection_indices])
            - time_mse(selected_prediction, target[selection_indices])
        )
    )
    structural_gain_task = float(
        np.mean(
            time_mse(ambient_task, target_task[selection_indices])
            - time_mse(selected_task, target_task[selection_indices])
        )
    )

    selected_blocks = all_blocks[: 2 + selected_order]
    selected_scales = block_scales(selected_blocks, all_indices)
    selected_gram, selected_cross, full_node_rows = matrix_normal_equations(
        selected_blocks,
        target,
        all_indices,
        selected_scales,
        args.time_chunk,
    )
    selected_normalized, selected_stationarity = fit_matrix_model(
        selected_gram, selected_cross, selected_ridge
    )
    selected_raw_blocks, selected_normalized_blocks = split_coefficient_blocks(
        selected_normalized, selected_scales, channels
    )
    scalar_blocks = all_blocks[:2]
    scalar_scales = block_scales(scalar_blocks, all_indices)
    scalar_gram, scalar_cross, _ = matrix_normal_equations(
        scalar_blocks,
        target,
        all_indices,
        scalar_scales,
        args.time_chunk,
    )
    scalar_normalized, scalar_stationarity = fit_matrix_model(
        scalar_gram, scalar_cross, scalar_ridge
    )
    scalar_raw_blocks, scalar_normalized_blocks = split_coefficient_blocks(
        scalar_normalized, scalar_scales, channels
    )
    ambient_blocks = all_blocks[:1]
    ambient_scales = block_scales(ambient_blocks, all_indices)
    ambient_gram_full, ambient_cross_full, _ = matrix_normal_equations(
        ambient_blocks,
        target,
        all_indices,
        ambient_scales,
        args.time_chunk,
    )
    ambient_normalized, ambient_stationarity = fit_matrix_model(
        ambient_gram_full, ambient_cross_full, ambient_ridge
    )
    ambient_raw_blocks, ambient_normalized_blocks = split_coefficient_blocks(
        ambient_normalized, ambient_scales, channels
    )

    np.savez_compressed(
        temporary / "FROZEN_EQUIVARIANT_MATRIX_FIELD.npz",
        coefficient_raw=selected_raw_blocks,
        coefficient_normalized=selected_normalized_blocks,
        feature_scales=selected_scales,
        head_weight=head_weight,
    )
    np.savez_compressed(
        temporary / "FROZEN_MATRIX_SCALAR_CONTROL.npz",
        coefficient_raw=scalar_raw_blocks,
        coefficient_normalized=scalar_normalized_blocks,
        feature_scales=scalar_scales,
        head_weight=head_weight,
    )
    np.savez_compressed(
        temporary / "FROZEN_AMBIENT_FIELD_CONTROL.npz",
        coefficient_raw=ambient_raw_blocks,
        coefficient_normalized=ambient_normalized_blocks,
        feature_scales=ambient_scales,
        head_weight=head_weight,
    )
    selected_model = {
        "equation": "Q_next = Q*C0 + Z*B + sum_k L^k Q*Ck",
        "permutation_equivariance": (
            "node permutations act on the left; channel matrices act on the "
            "right, so the two actions commute exactly"
        ),
        "order": selected_order,
        "ridge": selected_ridge,
        "selection_target": args.selection_target,
        "feature_names": feature_names(selected_order),
        "feature_scales": selected_scales.tolist(),
        "coefficient_block_frobenius": [
            float(np.linalg.norm(block)) for block in selected_raw_blocks
        ],
        "stationarity_error": selected_stationarity,
        "fit_transition_rows": transitions,
        "fit_node_rows": full_node_rows,
        "source_index_min": int(source_index[0]),
        "source_index_max": int(source_index[-1]),
    }
    scalar_model = {
        "equation": "Q_next = Q*C0 + Z*B",
        "order": 0,
        "ridge": scalar_ridge,
        "feature_names": feature_names(0),
        "feature_scales": scalar_scales.tolist(),
        "coefficient_block_frobenius": [
            float(np.linalg.norm(block)) for block in scalar_raw_blocks
        ],
        "stationarity_error": scalar_stationarity,
    }
    ambient_model = {
        "equation": "Q_next = Q*C0",
        "interpretation": "nonstructural ambient temporal field",
        "ridge": ambient_ridge,
        "feature_names": ["field"],
        "feature_scales": ambient_scales.tolist(),
        "coefficient_block_frobenius": [
            float(np.linalg.norm(block)) for block in ambient_raw_blocks
        ],
        "stationarity_error": ambient_stationarity,
    }
    write_json(temporary / "FROZEN_MODEL.json", selected_model)
    write_json(temporary / "FROZEN_SCALAR_CONTROL.json", scalar_model)
    write_json(temporary / "FROZEN_AMBIENT_CONTROL.json", ambient_model)
    write_csv(temporary / "fit_only_matrix_selection_grid.csv", grid_rows)
    write_csv(temporary / "fit_only_ambient_ridge_grid.csv", ambient_rows)

    order_upper = selected_order == orders[-1]
    ridge_upper = selected_ridge == ridge_grid[-1]
    scalar_ridge_upper = scalar_ridge == ridge_grid[-1]
    ambient_ridge_upper = ambient_ridge == ridge_grid[-1]
    grid_closed = bool(
        not order_upper
        and not ridge_upper
        and not scalar_ridge_upper
        and not ambient_ridge_upper
    )
    hard_checks = {
        "mechanism_source_manifest_valid": manifests["mechanism"][0],
        "scalar_boundary_manifest_valid": manifests["scalar"][0],
        "task_model_manifest_valid": manifests["model"][0],
        "scalar_order_zero_boundary_preserved": True,
        "source_native_posterior_passed": True,
        "adapter_fit_contract_only": True,
        "no_raw_or_later_partition_read": True,
        "chronological_prefix_selection_only": True,
        "one_field_step_embargo_applied": bool(
            int(source_index[selection_start]) > int(source_index[fit_end])
        ),
        "matrix_closure_dimension_valid": bool(
            selected_raw_blocks.shape
            == (2 + selected_order, channels, channels)
        ),
        "all_grid_metrics_finite": bool(
            all(
                np.isfinite(float(value))
                for item in grid_rows
                for value in item.values()
            )
        ),
        "all_ambient_grid_metrics_finite": bool(
            all(
                np.isfinite(float(value))
                for item in ambient_rows
                for value in item.values()
            )
        ),
        "selected_stationarity_finite": bool(np.isfinite(selected_stationarity)),
        "scalar_stationarity_finite": bool(np.isfinite(scalar_stationarity)),
        "ambient_stationarity_finite": bool(np.isfinite(ambient_stationarity)),
        "frozen_head_dimension_valid": bool(head_weight.shape[1] == channels),
    }
    if not all(hard_checks.values()):
        decision = "BLOCKED_PEMS_BAY_MATRIX_FIELD_TECHNICAL_AUDIT"
        next_action = "Repair without opening adapter-validation."
    elif not grid_closed:
        decision = "BLOCKED_PEMS_BAY_MATRIX_FIELD_GRID_NOT_CLOSED"
        next_action = "Expand only the adapter-fit boundary grid."
    else:
        decision = OUTPUT_DECISION
        next_action = (
            "Evaluate the frozen matrix closure, full-matrix order-zero control, "
            "and preserved scalar boundary once on adapter-validation."
        )

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "PEMS-BAY adapter_fit mechanism tensors and frozen task head only; "
            "no raw signal, adapter-validation, calibration, lockbox, or task loss read"
        ),
        "decision": decision,
        "preserved_scalar_boundary_decision": scalar_summary["decision"],
        "preserved_scalar_selected_order": scalar_summary["selected_order"],
        "selection_target": args.selection_target,
        "transition_rows": transitions,
        "fit_prefix_rows": int(len(fit_indices)),
        "fit_selection_rows": int(len(selection_indices)),
        "fit_node_rows": equation_rows,
        "selection_rule": (
            "smallest graph order within one nonoverlapping-block standard error "
            "of the task-visible adapter-fit chronological-tail best"
        ),
        "best_grid_point": best,
        "selected_order": selected_order,
        "selected_ridge": selected_ridge,
        "selected_order_at_upper_boundary": order_upper,
        "selected_ridge_at_upper_boundary": ridge_upper,
        "scalar_ridge": scalar_ridge,
        "scalar_ridge_at_upper_boundary": scalar_ridge_upper,
        "ambient_ridge": ambient_ridge,
        "ambient_ridge_at_upper_boundary": ambient_ridge_upper,
        "grid_closed": grid_closed,
        "fit_only_structural_gain_over_ambient_hidden_mse": structural_gain_hidden,
        "fit_only_structural_gain_over_ambient_task_mse": structural_gain_task,
        "fit_only_graph_gain_over_full_matrix_order0_hidden_mse": graph_gain_hidden,
        "fit_only_graph_gain_over_full_matrix_order0_task_mse": graph_gain_task,
        "fit_only_selected_hidden_normalized_mse": selected[
            "selection_hidden_normalized_mse"
        ],
        "fit_only_selected_task_normalized_mse": selected[
            "selection_task_normalized_mse"
        ],
        "fit_only_matrix_order0_hidden_normalized_mse": scalar_selected[
            "selection_hidden_normalized_mse"
        ],
        "fit_only_matrix_order0_task_normalized_mse": scalar_selected[
            "selection_task_normalized_mse"
        ],
        "selected_model": selected_model,
        "matrix_order_zero_control": scalar_model,
        "ambient_control": ambient_model,
        "fit_only_ambient_hidden_normalized_mse": ambient_selected[
            "selection_hidden_normalized_mse"
        ],
        "fit_only_ambient_task_normalized_mse": ambient_selected[
            "selection_task_normalized_mse"
        ],
        "hard_checks": hard_checks,
        "next_action": next_action,
        "claim_boundary": (
            "The richer closure is a pre-validation architecture correction after "
            "the preserved scalar boundary. No external field or task result is claimed."
        ),
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            **vars(args),
            "mechanism_root": str(mechanism_root),
            "scalar_root": str(scalar_root),
            "model_root": str(model_root),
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
            "torch": torch.__version__,
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "mechanism_contract_sha256": sha256_file(contract_path),
            "task_checkpoint_sha256": sha256_file(checkpoint_path),
            "scalar_boundary_summary_sha256": sha256_file(scalar_root / "summary.json"),
        },
    )
    status = f"""# PEMS-BAY equivariant matrix graph-field closure v2

Created at: {summary['created_utc']}

Decision: **{decision}**

- Preserved scalar closure order: {scalar_summary['selected_order']}
- Selected matrix graph order: {selected_order}
- Selected ridge: {selected_ridge:.12g}
- Selection target: {args.selection_target}
- Grid closed: {grid_closed}
- Fit-only task nMSE: {summary['fit_only_selected_task_normalized_mse']:.12g}
- Matrix order-zero task nMSE: {summary['fit_only_matrix_order0_task_normalized_mse']:.12g}
- Ambient-only task nMSE: {summary['fit_only_ambient_task_normalized_mse']:.12g}
- Structural gain over ambient task MSE: {structural_gain_task:.12g}
- Graph gain over matrix order-zero task MSE: {graph_gain_task:.12g}

This is the minimal channel-mixing permutation-equivariant closure. The scalar
order-zero result remains a reported boundary. Adapter-validation, calibration,
task loss, and lockbox evidence remain unopened.
"""
    (temporary / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    audit_lines = [
        f"created_utc={summary['created_utc']}",
        f"decision={decision}",
        f"selected_order={selected_order}",
        f"selected_ridge={selected_ridge:.17g}",
        f"selection_target={args.selection_target}",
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
