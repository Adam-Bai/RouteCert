#!/usr/bin/env python3
"""One-time PEMS-BAY adapter-validation field evaluation.

All model, geometry, channel matrices, graph order, ridge strengths, comparison
family, block length, bootstrap count, and success directions are frozen before
this program reads an adapter-validation speed value.  A preflight mode verifies
the complete contract without opening the HDF5 value dataset.  The execution
mode creates a durable open marker and deliberately provides no overwrite path.

Primary questions:
G1. Is the task-visible field predictable beyond the zero predictor?
G2. Does the structural forcing z improve over the ambient Q-only field?
G3. Does the frozen field recover the next task-visible state update beyond
    persistence?

No traffic forecasting target, calibration signal, or lockbox signal is read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import h5py
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "results" / "pems_bay_frozen_data_contract_v1"
DEFAULT_MODEL = ROOT / "results" / "pems_bay_dynamic_graph_memory_v1"
DEFAULT_MODEL_SCRIPT = ROOT / "implementation" / "191_train_pems_bay_dynamic_graph_memory_v1.py"
DEFAULT_MECHANISM = ROOT / "results" / "pems_bay_routecert_mechanism_gate_v1"
DEFAULT_SCALAR = ROOT / "results" / "pems_bay_native_field_closure_v1"
DEFAULT_CLOSURE = ROOT / "results" / "pems_bay_equivariant_matrix_field_v2"
DEFAULT_RAW = ROOT / "data" / "traffic_real" / "pems_bay_routecert_v1" / "raw"
DEFAULT_OUT = ROOT / "results" / "pems_bay_field_validation_once_v1"

DATA_DECISION = "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT"
MODEL_DECISION = "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY"
MECHANISM_DECISION = "GO_REUSE_PEMS_BAY_NATIVE_POSTERIOR_ADAPTER_FIT_ONLY"
SCALAR_DECISION = "FROZEN_PEMS_BAY_NATIVE_FIELD_CLOSURE_ADAPTER_FIT_ONLY"
CLOSURE_DECISION = "FROZEN_PEMS_BAY_EQUIVARIANT_MATRIX_FIELD_ADAPTER_FIT_ONLY"

BLOCK_LENGTH = 12
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260723
PRIMARY_ALPHA = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen PEMS-BAY field once on adapter-validation."
    )
    parser.add_argument("--data-contract-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--model-script", type=Path, default=DEFAULT_MODEL_SCRIPT)
    parser.add_argument("--mechanism-root", type=Path, default=DEFAULT_MECHANISM)
    parser.add_argument("--scalar-root", type=Path, default=DEFAULT_SCALAR)
    parser.add_argument("--closure-root", type=Path, default=DEFAULT_CLOSURE)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--preflight-only", action="store_true")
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


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("pems_stage_191_frozen", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "DynamicGraphMemory"):
        raise RuntimeError("Frozen model class missing")
    return module


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def select_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def role_row(summary: dict[str, Any], role: str) -> dict[str, Any]:
    rows = [item for item in summary["split_contract"] if item["role"] == role]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one {role} split")
    return rows[0]


def normalized_history(
    raw: np.ndarray,
    local_anchor: int,
    history_steps: int,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    history = raw[local_anchor - history_steps : local_anchor]
    valid = np.isfinite(history) & (history > 0.0)
    filled = np.where(valid, history, mean[None, :])
    return (((filled - mean[None, :]) / scale[None, :]).T).astype(np.float32)


def propagate_numpy(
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
    order: int,
) -> list[np.ndarray]:
    result: list[np.ndarray] = []
    current = field.astype(np.float32, copy=True)
    for _ in range(order):
        current = current - propagate_numpy(current, weight, row, column)
        result.append(current.astype(np.float32, copy=True))
    return result


def predict_matrix(blocks: list[np.ndarray], coefficient: np.ndarray) -> np.ndarray:
    if coefficient.shape[0] != len(blocks):
        raise RuntimeError("Coefficient/feature block count mismatch")
    output = np.zeros_like(blocks[0], dtype=np.float64)
    for block, matrix in zip(blocks, coefficient):
        output += block.astype(np.float64) @ matrix.astype(np.float64)
    return output.astype(np.float32)


def predict_scalar(
    q: np.ndarray, z: np.ndarray, coefficient: dict[str, float]
) -> np.ndarray:
    return (
        float(coefficient["field"]) * q
        + float(coefficient["structural_gradient"]) * z
    ).astype(np.float32)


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
        raise RuntimeError("Degenerate field target")
    return float(np.mean(time_mse(prediction, target)) / denominator)


def spearman_norm(prediction: np.ndarray, target: np.ndarray) -> float:
    left = np.linalg.norm(prediction.reshape(len(prediction), -1), axis=1)
    right = np.linalg.norm(target.reshape(len(target), -1), axis=1)
    left_rank = rankdata(left, method="average")
    right_rank = rankdata(right, method="average")
    left_rank -= left_rank.mean()
    right_rank -= right_rank.mean()
    denominator = float(np.linalg.norm(left_rank) * np.linalg.norm(right_rank))
    return float(np.dot(left_rank, right_rank) / denominator) if denominator > 0 else float("nan")


def moving_block_draws(n: int) -> np.ndarray:
    if n < BLOCK_LENGTH:
        raise RuntimeError("Validation series shorter than frozen block length")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    possible = np.arange(0, n - BLOCK_LENGTH + 1)
    blocks = int(math.ceil(n / BLOCK_LENGTH))
    draws = np.empty((BOOTSTRAP_REPLICATES, n), dtype=np.int32)
    for replicate in range(BOOTSTRAP_REPLICATES):
        starts = rng.choice(possible, size=blocks, replace=True)
        draws[replicate] = np.concatenate(
            [np.arange(start, start + BLOCK_LENGTH) for start in starts]
        )[:n]
    return draws


def bootstrap_gain(values: np.ndarray, draws: np.ndarray) -> dict[str, Any]:
    samples = np.mean(values[draws], axis=1)
    p_one_sided = float((1 + np.sum(samples <= 0.0)) / (len(samples) + 1))
    return {
        "point": float(np.mean(values)),
        "ci_lower_95": float(np.quantile(samples, 0.025)),
        "ci_upper_95": float(np.quantile(samples, 0.975)),
        "favorable_fraction": float(np.mean(samples > 0.0)),
        "p_one_sided": p_one_sided,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for position, name in enumerate(ordered):
        candidate = min(1.0, (total - position) * p_values[name])
        running = max(running, candidate)
        adjusted[name] = running
    return adjusted


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    roots = {
        "data": resolve(args.data_contract_root),
        "model": resolve(args.model_root),
        "mechanism": resolve(args.mechanism_root),
        "scalar": resolve(args.scalar_root),
        "closure": resolve(args.closure_root),
    }
    summaries = {name: read_json(root / "summary.json") for name, root in roots.items()}
    expected = {
        "data": DATA_DECISION,
        "model": MODEL_DECISION,
        "mechanism": MECHANISM_DECISION,
        "scalar": SCALAR_DECISION,
        "closure": CLOSURE_DECISION,
    }
    decisions_ok = {
        name: summaries[name].get("decision") == decision
        for name, decision in expected.items()
    }
    manifests = {name: validate_manifest(root) for name, root in roots.items()}
    model_script = resolve(args.model_script)
    raw_dir = resolve(args.raw_dir)
    model_environment = read_json(roots["model"] / "environment.json")
    checkpoint_path = roots["model"] / "frozen_dynamic_graph_memory_model_train_only.pt"
    graph_path = roots["data"] / "graph_contract.npz"
    hdf_path = raw_dir / "pems_bay.h5"
    closure_model = np.load(
        roots["closure"] / "FROZEN_EQUIVARIANT_MATRIX_FIELD.npz",
        allow_pickle=False,
    )
    ambient_model = np.load(
        roots["closure"] / "FROZEN_AMBIENT_FIELD_CONTROL.npz",
        allow_pickle=False,
    )
    structural_zero_model = np.load(
        roots["closure"] / "FROZEN_MATRIX_SCALAR_CONTROL.npz",
        allow_pickle=False,
    )
    selected_order = int(summaries["closure"]["selected_order"])
    hidden_dim = int(summaries["model"]["model"]["hidden_dim"])
    source_hard_checks = {
        name: bool(summary.get("hard_checks"))
        and all(bool(value) for value in summary["hard_checks"].values())
        for name, summary in summaries.items()
    }
    checks = {
        "all_source_decisions_match": all(decisions_ok.values()),
        "all_source_manifests_valid": all(value[0] for value in manifests.values()),
        "all_source_hard_checks_passed": all(source_hard_checks.values()),
        "closure_grid_closed": bool(summaries["closure"]["grid_closed"]),
        "model_script_hash_matches": bool(
            sha256_file(model_script) == model_environment["script_sha256"]
        ),
        "checkpoint_hash_matches": bool(
            sha256_file(checkpoint_path) == summaries["model"]["checkpoint_sha256"]
        ),
        "graph_hash_matches": bool(
            sha256_file(graph_path) == summaries["model"]["graph_contract_sha256"]
        ),
        "raw_hdf_exists_and_hash_matches": bool(
            hdf_path.is_file()
            and sha256_file(hdf_path)
            == summaries["data"]["archive"]["members"]["pems_bay.h5"]["sha256"]
        ),
        "selected_matrix_shape_valid": bool(
            closure_model["coefficient_raw"].shape
            == (2 + selected_order, hidden_dim, hidden_dim)
        ),
        "ambient_matrix_shape_valid": bool(
            ambient_model["coefficient_raw"].shape == (1, hidden_dim, hidden_dim)
        ),
        "structural_zero_matrix_shape_valid": bool(
            structural_zero_model["coefficient_raw"].shape
            == (2, hidden_dim, hidden_dim)
        ),
        "validation_not_previously_opened_by_sources": bool(
            "adapter-validation" in summaries["closure"]["scope"]
            and "no raw signal" in summaries["closure"]["scope"]
        ),
        "frozen_anchor_stride_equals_horizon": bool(
            int(summaries["mechanism"]["anchor_stride"])
            == int(summaries["model"]["model"]["prediction_horizon_steps"])
        ),
        "statistics_frozen_in_code": True,
    }
    return {
        "created_utc": utc_now(),
        "status": "PREFLIGHT_PASS" if all(checks.values()) else "PREFLIGHT_BLOCKED",
        "checks": checks,
        "decisions": {name: summaries[name].get("decision") for name in summaries},
        "source_hard_checks": source_hard_checks,
        "manifest_errors": {name: value[1] for name, value in manifests.items()},
        "selected_order": selected_order,
        "block_length": BLOCK_LENGTH,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "paths": {name: str(path) for name, path in roots.items()},
    }


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, args.cpu_threads))
    output = resolve(args.out_dir)
    refuse_protected_output(output)
    preflight_result = preflight(args)
    print(json.dumps(preflight_result, indent=2, sort_keys=True))
    if preflight_result["status"] != "PREFLIGHT_PASS":
        raise RuntimeError("Preflight did not pass")
    if args.preflight_only:
        return
    if output.exists():
        raise FileExistsError(
            f"One-time validation output already exists; rerun forbidden: {output}"
        )
    output.mkdir(parents=True, exist_ok=False)
    marker = {
        "opened_utc": utc_now(),
        "status": "ADAPTER_VALIDATION_OPENED_ONCE",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "source_paths": preflight_result["paths"],
        "source_decisions": preflight_result["decisions"],
        "block_length": BLOCK_LENGTH,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "no_overwrite_or_rerun_path": True,
    }
    write_json(output / "ADAPTER_VALIDATION_OPEN_MARKER.json", marker)

    try:
        data_root = resolve(args.data_contract_root)
        model_root = resolve(args.model_root)
        mechanism_root = resolve(args.mechanism_root)
        scalar_root = resolve(args.scalar_root)
        closure_root = resolve(args.closure_root)
        raw_dir = resolve(args.raw_dir)
        data_summary = read_json(data_root / "summary.json")
        model_summary = read_json(model_root / "summary.json")
        mechanism_summary = read_json(mechanism_root / "summary.json")
        closure_summary = read_json(closure_root / "summary.json")
        scalar_model = read_json(scalar_root / "FROZEN_FIELD_MODEL.json")
        device = select_device(args.device)
        checkpoint_path = model_root / "frozen_dynamic_graph_memory_model_train_only.pt"
        checkpoint = load_checkpoint(checkpoint_path, device)
        architecture = checkpoint["architecture"]
        graph = np.load(data_root / "graph_contract.npz", allow_pickle=False)
        adjacency = np.asarray(graph["adjacency"], dtype=np.float32)
        module = load_module(resolve(args.model_script))
        model = module.DynamicGraphMemory(
            static_adjacency=adjacency,
            history=int(architecture["history_steps"]),
            horizon=int(architecture["prediction_horizon_steps"]),
            hidden_dim=int(architecture["hidden_dim"]),
            attention_dim=int(architecture["attention_dim"]),
            edge_floor=float(architecture["edge_floor"]),
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        mean = checkpoint["sensor_mean"].detach().cpu().numpy().astype(np.float32)
        scale = checkpoint["sensor_scale"].detach().cpu().numpy().astype(np.float32)
        history_steps = int(architecture["history_steps"])
        anchor_stride = int(mechanism_summary["anchor_stride"])

        validation = role_row(data_summary, "adapter_validation")
        nominal_start = int(validation["nominal_index_start_inclusive"])
        usable_start = int(validation["usable_source_index_start_inclusive"])
        usable_end = int(validation["usable_source_index_end_exclusive"])
        anchors = np.arange(usable_start, usable_end, anchor_stride, dtype=np.int64)
        if len(anchors) < 3:
            raise RuntimeError("Too few adapter-validation anchors")
        signal_end = int(anchors[-1])
        hdf_path = raw_dir / "pems_bay.h5"
        expected_hash = data_summary["archive"]["members"]["pems_bay.h5"]["sha256"]
        if sha256_file(hdf_path) != expected_hash:
            raise RuntimeError("HDF hash mismatch after validation open")
        expected_shape = tuple(
            int(value) for value in data_summary["hdf_inventory"]["value_shape"]
        )
        with h5py.File(hdf_path, "r") as handle:
            dataset = handle[str(data_summary["hdf_inventory"]["hdf_group"]).strip("/")][
                "block0_values"
            ]
            if tuple(int(value) for value in dataset.shape) != expected_shape:
                raise RuntimeError("HDF shape changed")
            raw = np.asarray(dataset[nominal_start:signal_end, :], dtype=np.float32)
        signal_access = {
            "role": "adapter_validation",
            "global_slice_start_inclusive": nominal_start,
            "global_slice_end_exclusive": signal_end,
            "maximum_signal_index_read": signal_end - 1,
            "field_next_state_target_constructed": True,
            "traffic_forecasting_target_constructed": False,
            "traffic_performance_endpoint_evaluated": False,
            "adapter_calibration_signal_read": False,
            "lockbox_signal_read": False,
        }

        weight_parts: list[np.ndarray] = []
        state_parts: list[np.ndarray] = []
        for start in range(0, len(anchors), args.batch_size):
            batch_anchor = anchors[start : start + args.batch_size]
            histories = np.stack(
                [
                    normalized_history(
                        raw,
                        int(anchor - nominal_start),
                        history_steps,
                        mean,
                        scale,
                    )
                    for anchor in batch_anchor
                ]
            )
            history_tensor = torch.from_numpy(histories).to(device)
            with torch.no_grad():
                _, state, _, dense_operator = model(
                    history_tensor, return_mechanism=True
                )
            weights = dense_operator[:, model.edge_row, model.edge_column]
            weight_parts.append(weights.detach().cpu().numpy().astype(np.float32))
            state_parts.append(state.detach().cpu().numpy().astype(np.float32))
        weights = np.concatenate(weight_parts, axis=0)
        states = np.concatenate(state_parts, axis=0)
        edge_row = model.edge_row.detach().cpu().numpy().astype(np.int64)
        edge_column = model.edge_column.detach().cpu().numpy().astype(np.int64)

        previous_state = torch.from_numpy(states[:-1]).to(device)
        current_state = torch.from_numpy(states[1:]).to(device)
        previous_weight = torch.from_numpy(weights[:-1]).to(device)
        current_weight = torch.from_numpy(weights[1:]).to(device)
        omega_parts: list[np.ndarray] = []
        z_parts: list[np.ndarray] = []
        update_parts: list[np.ndarray] = []
        pair_rows = len(anchors) - 1
        for start in range(0, pair_rows, args.batch_size):
            end = min(start + args.batch_size, pair_rows)
            with torch.no_grad():
                omega = model.propagate(
                    previous_state[start:end], previous_weight[start:end]
                ) - model.propagate(
                    previous_state[start:end], current_weight[start:end]
                )
                z = omega - model.propagate(omega, current_weight[start:end])
                update = current_state[start:end] - previous_state[start:end]
            omega_parts.append(omega.cpu().numpy().astype(np.float32))
            z_parts.append(z.cpu().numpy().astype(np.float32))
            update_parts.append(update.cpu().numpy().astype(np.float32))
        omega = np.concatenate(omega_parts, axis=0)
        z_all = np.concatenate(z_parts, axis=0)
        q_all = np.concatenate(update_parts, axis=0)

        q = q_all[:-1]
        z = z_all[:-1]
        target = q_all[1:]
        transition_weight = weights[1:-1]
        selected_order = int(closure_summary["selected_order"])
        powers = laplacian_powers(
            q,
            transition_weight,
            edge_row,
            edge_column,
            selected_order,
        )
        selected_blocks = [q, z] + powers
        selected_frozen = np.load(
            closure_root / "FROZEN_EQUIVARIANT_MATRIX_FIELD.npz",
            allow_pickle=False,
        )
        structural_zero_frozen = np.load(
            closure_root / "FROZEN_MATRIX_SCALAR_CONTROL.npz",
            allow_pickle=False,
        )
        ambient_frozen = np.load(
            closure_root / "FROZEN_AMBIENT_FIELD_CONTROL.npz",
            allow_pickle=False,
        )
        head_weight = np.asarray(selected_frozen["head_weight"], dtype=np.float32)
        prediction = predict_matrix(
            selected_blocks,
            np.asarray(selected_frozen["coefficient_raw"], dtype=np.float64),
        )
        structural_zero_prediction = predict_matrix(
            [q, z],
            np.asarray(structural_zero_frozen["coefficient_raw"], dtype=np.float64),
        )
        ambient_prediction = predict_matrix(
            [q],
            np.asarray(ambient_frozen["coefficient_raw"], dtype=np.float64),
        )
        scalar_prediction = predict_scalar(
            q,
            z,
            scalar_model["coefficients_raw_geometry"],
        )
        zero_prediction = np.zeros_like(target)
        persistence_prediction = q.copy()

        predictions = {
            "zero": zero_prediction,
            "persistence": persistence_prediction,
            "preserved_shared_scalar": scalar_prediction,
            "ambient_matrix": ambient_prediction,
            "structural_matrix_order0": structural_zero_prediction,
            "selected_structural_field": prediction,
        }
        target_task = project_task(target, head_weight)
        hidden_metrics: dict[str, Any] = {}
        task_metrics: dict[str, Any] = {}
        hidden_errors: dict[str, np.ndarray] = {}
        task_errors: dict[str, np.ndarray] = {}
        for name, value in predictions.items():
            value_task = project_task(value, head_weight)
            hidden_errors[name] = time_mse(value, target)
            task_errors[name] = time_mse(value_task, target_task)
            hidden_metrics[name] = {
                "mse": float(np.mean(hidden_errors[name])),
                "normalized_mse": normalized_mse(value, target),
                "norm_spearman": spearman_norm(value, target),
            }
            task_metrics[name] = {
                "mse": float(np.mean(task_errors[name])),
                "normalized_mse": normalized_mse(value_task, target_task),
                "norm_spearman": spearman_norm(value_task, target_task),
            }

        draws = moving_block_draws(len(target))
        primary_values = {
            "G1_zero_minus_selected_task_mse": (
                task_errors["zero"] - task_errors["selected_structural_field"]
            ),
            "G2_ambient_minus_selected_task_mse": (
                task_errors["ambient_matrix"]
                - task_errors["selected_structural_field"]
            ),
            "G3_persistence_minus_selected_task_mse": (
                task_errors["persistence"]
                - task_errors["selected_structural_field"]
            ),
        }
        bootstrap = {
            name: bootstrap_gain(values, draws)
            for name, values in primary_values.items()
        }
        adjusted = holm_adjust(
            {name: value["p_one_sided"] for name, value in bootstrap.items()}
        )
        for name, value in adjusted.items():
            bootstrap[name]["holm_p"] = value
        primary_checks = {
            "G1_absolute_task_field_predictability": bool(
                task_metrics["selected_structural_field"]["normalized_mse"] < 1.0
                and bootstrap["G1_zero_minus_selected_task_mse"]["ci_lower_95"] > 0.0
                and bootstrap["G1_zero_minus_selected_task_mse"]["holm_p"]
                < PRIMARY_ALPHA
            ),
            "G2_structural_forcing_increment_over_ambient": bool(
                bootstrap["G2_ambient_minus_selected_task_mse"]["ci_lower_95"]
                > 0.0
                and bootstrap["G2_ambient_minus_selected_task_mse"]["holm_p"]
                < PRIMARY_ALPHA
            ),
            "G3_task_visible_dynamic_observability": bool(
                bootstrap[
                    "G3_persistence_minus_selected_task_mse"
                ]["ci_lower_95"]
                > 0.0
                and bootstrap["G3_persistence_minus_selected_task_mse"]["holm_p"]
                < PRIMARY_ALPHA
            ),
        }
        hard_checks = {
            "preflight_passed_before_validation_open": True,
            "open_marker_exists": (output / "ADAPTER_VALIDATION_OPEN_MARKER.json").is_file(),
            "only_adapter_validation_signal_read": True,
            "no_traffic_forecasting_target_constructed": True,
            "no_calibration_or_lockbox_signal_read": True,
            "frozen_selected_order_used": bool(
                len(selected_blocks) == 2 + selected_order
            ),
            "all_predictions_finite": bool(
                all(np.isfinite(value).all() for value in predictions.values())
            ),
            "all_primary_bootstrap_values_finite": bool(
                all(
                    np.isfinite(float(number))
                    for value in bootstrap.values()
                    for number in value.values()
                )
            ),
            "validation_rows_nonoverlapping": bool(
                anchor_stride >= int(architecture["prediction_horizon_steps"])
            ),
        }
        if not all(hard_checks.values()):
            decision = "BLOCKED_PEMS_BAY_FIELD_VALIDATION_TECHNICAL_AUDIT"
        elif all(primary_checks.values()):
            decision = "GO_PEMS_BAY_TASK_VISIBLE_STRUCTURAL_FIELD_VALIDATION"
        elif (
            primary_checks["G1_absolute_task_field_predictability"]
            and primary_checks["G2_structural_forcing_increment_over_ambient"]
        ):
            decision = (
                "BOUNDARY_PEMS_BAY_STRUCTURAL_FIELD_NOT_BEYOND_PERSISTENCE"
            )
        elif primary_checks["G1_absolute_task_field_predictability"]:
            decision = "BOUNDARY_PEMS_BAY_FIELD_PREDICTABLE_NO_STRUCTURAL_INCREMENT"
        else:
            decision = "BOUNDARY_PEMS_BAY_FIELD_NOT_VALIDATION_PREDICTABLE"

        row_table: list[dict[str, Any]] = []
        for index in range(len(target)):
            item: dict[str, Any] = {
                "transition_index": index,
                "field_source_index": int(anchors[index + 1]),
                "target_source_index": int(anchors[index + 2]),
                "omega_fro": float(np.linalg.norm(omega[index])),
                "z_fro": float(np.linalg.norm(z[index])),
                "target_update_fro": float(np.linalg.norm(target[index])),
            }
            for name in predictions:
                item[f"hidden_mse_{name}"] = float(hidden_errors[name][index])
                item[f"task_mse_{name}"] = float(task_errors[name][index])
            row_table.append(item)
        write_csv(output / "validation_field_rows.csv", row_table)
        np.savez_compressed(
            output / "validation_field_predictions.npz",
            field_source_index=anchors[1:-1],
            target_source_index=anchors[2:],
            q_current=q,
            z_current=z,
            q_next_target=target,
            selected_prediction=prediction,
            ambient_prediction=ambient_prediction,
            structural_order0_prediction=structural_zero_prediction,
        )
        summary = {
            "created_utc": utc_now(),
            "decision": decision,
            "scope": (
                "one-time PEMS-BAY adapter-validation field evaluation; no traffic "
                "forecasting target, calibration signal, or lockbox signal read"
            ),
            "validation_anchors": int(len(anchors)),
            "validation_field_transitions": int(len(target)),
            "anchor_stride": anchor_stride,
            "selected_order": selected_order,
            "selected_ridge": closure_summary["selected_ridge"],
            "structural_interpretation": (
                "z=L^*Omega is the graph-specific forcing; selected order zero "
                "means no additional L^k Q propagation was retained"
            ),
            "hidden_metrics": hidden_metrics,
            "task_metrics": task_metrics,
            "descriptive_task_mse_gains": {
                "selected_over_preserved_shared_scalar": float(
                    np.mean(
                        task_errors["preserved_shared_scalar"]
                        - task_errors["selected_structural_field"]
                    )
                ),
                "selected_over_structural_matrix_order0": float(
                    np.mean(
                        task_errors["structural_matrix_order0"]
                        - task_errors["selected_structural_field"]
                    )
                ),
            },
            "primary_bootstrap": bootstrap,
            "primary_checks": primary_checks,
            "hard_checks": hard_checks,
            "signal_access": signal_access,
            "statistics": {
                "block_length": BLOCK_LENGTH,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "multiplicity": "Holm over G1/G2/G3",
                "alpha": PRIMARY_ALPHA,
            },
            "next_action": (
                "If all primary gates pass, evaluate the frozen field as a risk "
                "feature against actual adapter-validation forecasting loss, then "
                "freeze calibration before any lockbox access."
                if all(primary_checks.values())
                else "Preserve this boundary; do not retune on adapter-validation."
            ),
            "claim_boundary": (
                "This validates field dynamics and task-visible state evolution, "
                "not yet future forecasting risk or selective risk."
            ),
        }
        write_json(output / "summary.json", summary)
        write_json(output / "preflight.json", preflight_result)
        write_json(output / "signal_access_audit.json", signal_access)
        write_json(
            output / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "h5py": h5py.__version__,
                "script": str(Path(__file__).resolve()),
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "task_checkpoint_sha256": sha256_file(checkpoint_path),
                "closure_summary_sha256": sha256_file(closure_root / "summary.json"),
            },
        )
        status = f"""# PEMS-BAY one-time field validation v1

Opened at: {marker['opened_utc']}
Completed at: {summary['created_utc']}

Decision: **{decision}**

- Validation field transitions: {len(target)}
- Selected graph order: {selected_order}
- Selected task nMSE: {task_metrics['selected_structural_field']['normalized_mse']:.12g}
- Ambient task nMSE: {task_metrics['ambient_matrix']['normalized_mse']:.12g}
- Persistence task nMSE: {task_metrics['persistence']['normalized_mse']:.12g}
- G1 absolute field predictability: {primary_checks['G1_absolute_task_field_predictability']}
- G2 structural forcing increment: {primary_checks['G2_structural_forcing_increment_over_ambient']}
- G3 task-visible observability: {primary_checks['G3_task_visible_dynamic_observability']}

The adapter-validation field endpoint was opened once. No retuning or rerun is
permitted. Traffic forecasting loss, calibration, and lockbox remain unopened.
"""
        (output / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
        audit_lines = [
            f"opened_utc={marker['opened_utc']}",
            f"completed_utc={summary['created_utc']}",
            f"decision={decision}",
        ]
        audit_lines.extend(
            f"primary_check.{name}={str(value).lower()}"
            for name, value in primary_checks.items()
        )
        audit_lines.extend(
            f"hard_check.{name}={str(value).lower()}"
            for name, value in hard_checks.items()
        )
        (output / "audit.log").write_text(
            "\n".join(audit_lines) + "\n", encoding="utf-8"
        )
        write_json(output / "output_sha256_manifest.json", output_manifest(output))
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        print("Output:", output)
    except Exception:
        (output / "FAILED_AFTER_ADAPTER_VALIDATION_OPEN.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise


if __name__ == "__main__":
    main()
