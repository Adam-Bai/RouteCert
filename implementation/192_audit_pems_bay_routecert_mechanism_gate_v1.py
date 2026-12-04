#!/usr/bin/env python3
"""Audit the frozen PEMS-BAY model on adapter_fit signal only.

The script exports nonoverlapping mechanism snapshots from the task-trained
dynamic graph model and separates two gates:

* backend gate: the actual intertwining defect must align with observed node
  state evolution; and
* native-posterior gate: the pulled-back structural gradient must align with
  that evolution strongly enough to reuse the native update.

Failure of the second gate authorizes a separately fitted strong-convex
compatibility posterior.  It does not invalidate the frozen forecasting
backend.  No future forecasting target, adapter-validation, calibration, or
lockbox signal/performance is read here.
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
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import h5py
import numpy as np
import torch
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_CONTRACT = ROOT / "results" / "pems_bay_frozen_data_contract_v1"
DEFAULT_MODEL_ROOT = ROOT / "results" / "pems_bay_dynamic_graph_memory_v1"
DEFAULT_MODEL_SCRIPT = ROOT / "implementation" / "191_train_pems_bay_dynamic_graph_memory_v1.py"
DEFAULT_RAW = ROOT / "data" / "traffic_real" / "pems_bay_routecert_v1" / "raw"
DEFAULT_OUT = ROOT / "results" / "pems_bay_routecert_mechanism_gate_v1"
SOURCE_DATA_DECISION = "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT"
SOURCE_MODEL_DECISION = "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit PEMS-BAY defect/state alignment using adapter_fit only."
    )
    parser.add_argument("--data-contract-root", type=Path, default=DEFAULT_DATA_CONTRACT)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--model-script", type=Path, default=DEFAULT_MODEL_SCRIPT)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-stride", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-length", type=int, default=12)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260722)
    parser.add_argument("--alignment-threshold", type=float, default=0.10)
    parser.add_argument("--positive-block-fraction", type=float, default=0.60)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=8)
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


def select_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("pems_stage_191_frozen", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "DynamicGraphMemory"):
        raise RuntimeError("Frozen model script lacks DynamicGraphMemory")
    return module


def role_row(summary: dict[str, Any], role: str) -> dict[str, Any]:
    rows = [row for row in summary["split_contract"] if row["role"] == role]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one {role} row")
    return rows[0]


def load_adapter_fit_signal(
    path: Path,
    group_name: str,
    start: int,
    end: int,
    expected_shape: tuple[int, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    if not 0 <= start < end <= expected_shape[0]:
        raise RuntimeError("Invalid adapter_fit signal interval")
    with h5py.File(path, "r") as handle:
        dataset = handle[group_name.strip("/")]["block0_values"]
        if tuple(int(value) for value in dataset.shape) != expected_shape:
            raise RuntimeError("HDF shape differs from frozen contract")
        values = np.asarray(dataset[start:end, :], dtype=np.float32)
    return values, {
        "dataset": f"/{group_name.strip('/')}/block0_values",
        "global_slice_start_inclusive": start,
        "global_slice_end_exclusive": end,
        "maximum_signal_index_read": end - 1,
        "role": "adapter_fit",
        "model_train_signal_read": False,
        "adapter_validation_signal_read": False,
        "adapter_calibration_signal_read": False,
        "lockbox_signal_read": False,
        "future_forecasting_target_constructed": False,
        "performance_endpoint_evaluated": False,
    }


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


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return float("nan")
    x_rank = rankdata(x[valid], method="average")
    y_rank = rankdata(y[valid], method="average")
    x_centered = x_rank - x_rank.mean()
    y_centered = y_rank - y_rank.mean()
    denominator = float(np.linalg.norm(x_centered) * np.linalg.norm(y_centered))
    if denominator <= 0.0:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denominator)


def block_correlations(
    x: np.ndarray, y: np.ndarray, block_length: int
) -> tuple[list[float], float]:
    values: list[float] = []
    for start in range(0, len(x), block_length):
        end = min(start + block_length, len(x))
        value = spearman(x[start:end], y[start:end])
        if np.isfinite(value):
            values.append(value)
    fraction = float(np.mean(np.asarray(values) > 0.0)) if values else 0.0
    return values, fraction


def moving_block_bootstrap_correlation(
    x: np.ndarray,
    y: np.ndarray,
    block_length: int,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    n = len(x)
    if n < block_length or block_length <= 0:
        raise ValueError("Invalid bootstrap block length")
    rng = np.random.default_rng(seed)
    possible = np.arange(0, n - block_length + 1)
    values = np.empty(replicates, dtype=np.float64)
    blocks_needed = int(math.ceil(n / block_length))
    for replicate in range(replicates):
        starts = rng.choice(possible, size=blocks_needed, replace=True)
        indices = np.concatenate(
            [np.arange(start, start + block_length) for start in starts]
        )[:n]
        values[replicate] = spearman(x[indices], y[indices])
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise RuntimeError("All bootstrap correlations are nonfinite")
    return {
        "replicates_requested": replicates,
        "replicates_finite": int(values.size),
        "block_length": block_length,
        "seed": seed,
        "mean": float(values.mean()),
        "ci_lower_95": float(np.quantile(values, 0.025)),
        "ci_upper_95": float(np.quantile(values, 0.975)),
        "positive_fraction": float(np.mean(values > 0.0)),
    }


def vector_norm(array: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(array, dim=(1, 2))


def cosine_rows(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    numerator = torch.sum(left * right, dim=(1, 2))
    denominator = vector_norm(left) * vector_norm(right)
    return numerator / denominator.clamp_min(1.0e-12)


def main() -> None:
    args = parse_args()
    if args.anchor_stride <= 0 or args.block_length <= 2:
        raise ValueError("anchor-stride must be positive and block-length > 2")
    torch.set_num_threads(max(1, args.cpu_threads))
    data_root = resolve(args.data_contract_root)
    model_root = resolve(args.model_root)
    model_script = resolve(args.model_script)
    raw_dir = resolve(args.raw_dir)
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

    data_summary = read_json(data_root / "summary.json")
    model_summary = read_json(model_root / "summary.json")
    model_environment = read_json(model_root / "environment.json")
    data_manifest_valid, data_manifest_errors = validate_manifest(data_root)
    model_manifest_valid, model_manifest_errors = validate_manifest(model_root)
    if data_summary.get("decision") != SOURCE_DATA_DECISION:
        raise RuntimeError(f"Unexpected data decision: {data_summary.get('decision')}")
    if model_summary.get("decision") != SOURCE_MODEL_DECISION:
        raise RuntimeError(f"Unexpected model decision: {model_summary.get('decision')}")
    if not data_manifest_valid:
        raise RuntimeError(f"Data manifest failed: {data_manifest_errors}")
    if not model_manifest_valid:
        raise RuntimeError(f"Model manifest failed: {model_manifest_errors}")
    if not all(bool(value) for value in model_summary["hard_checks"].values()):
        raise RuntimeError("Frozen model has a failed hard check")
    model_script_hash_matches = bool(
        sha256_file(model_script) == model_environment["script_sha256"]
    )
    if not model_script_hash_matches:
        raise RuntimeError("Stage-191 implementation hash mismatch")

    checkpoint_path = model_root / "frozen_dynamic_graph_memory_model_train_only.pt"
    if sha256_file(checkpoint_path) != model_summary["checkpoint_sha256"]:
        raise RuntimeError("Frozen model checkpoint hash mismatch")
    graph_path = data_root / "graph_contract.npz"
    if sha256_file(graph_path) != model_summary["graph_contract_sha256"]:
        raise RuntimeError("Frozen graph hash mismatch")
    graph = np.load(graph_path, allow_pickle=False)
    adjacency = np.asarray(graph["adjacency"], dtype=np.float32)

    device = select_device(args.device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    architecture = checkpoint["architecture"]
    module = load_module(model_script)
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

    adapter_fit = role_row(data_summary, "adapter_fit")
    nominal_start = int(adapter_fit["nominal_index_start_inclusive"])
    usable_start = int(adapter_fit["usable_source_index_start_inclusive"])
    usable_end = int(adapter_fit["usable_source_index_end_exclusive"])
    anchors = np.arange(
        usable_start, usable_end, args.anchor_stride, dtype=np.int64
    )
    if len(anchors) < 3:
        raise RuntimeError("Too few adapter_fit anchors")
    signal_end = int(anchors[-1])
    hdf_path = raw_dir / "pems_bay.h5"
    expected_hdf_hash = data_summary["archive"]["members"]["pems_bay.h5"]["sha256"]
    if sha256_file(hdf_path) != expected_hdf_hash:
        raise RuntimeError("HDF hash mismatch")
    expected_shape = tuple(
        int(value) for value in data_summary["hdf_inventory"]["value_shape"]
    )
    raw, access_audit = load_adapter_fit_signal(
        hdf_path,
        str(data_summary["hdf_inventory"]["hdf_group"]),
        nominal_start,
        signal_end,
        expected_shape,
    )

    weight_parts: list[np.ndarray] = []
    state_parts: list[np.ndarray] = []
    prediction_parts: list[np.ndarray] = []
    no_graph_parts: list[np.ndarray] = []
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
            prediction, state, _, dense_operator = model(
                history_tensor, return_mechanism=True
            )
            prediction_no_graph = model(history_tensor, graph_scale=0.0)[0]
        weight = dense_operator[:, model.edge_row, model.edge_column]
        weight_parts.append(weight.detach().cpu().numpy().astype(np.float32))
        state_parts.append(state.detach().cpu().numpy().astype(np.float32))
        prediction_parts.append(prediction.detach().cpu().numpy().astype(np.float32))
        no_graph_parts.append(
            prediction_no_graph.detach().cpu().numpy().astype(np.float32)
        )

    weights = np.concatenate(weight_parts, axis=0)
    states = np.concatenate(state_parts, axis=0)
    predictions = np.concatenate(prediction_parts, axis=0)
    predictions_no_graph = np.concatenate(no_graph_parts, axis=0)
    edge_row = model.edge_row.detach().cpu().numpy().astype(np.int64)
    edge_column = model.edge_column.detach().cpu().numpy().astype(np.int64)

    omega_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []
    update_parts: list[np.ndarray] = []
    task_z_parts: list[np.ndarray] = []
    task_update_parts: list[np.ndarray] = []
    operator_defect_parts: list[np.ndarray] = []
    cosine_parts: list[np.ndarray] = []
    head_weight = model.head.weight.detach()
    pair_rows = len(anchors) - 1
    for start in range(0, pair_rows, args.batch_size):
        end = min(start + args.batch_size, pair_rows)
        previous_state = torch.from_numpy(states[start:end]).to(device)
        current_state = torch.from_numpy(states[start + 1 : end + 1]).to(device)
        previous_weight = torch.from_numpy(weights[start:end]).to(device)
        current_weight = torch.from_numpy(weights[start + 1 : end + 1]).to(device)
        with torch.no_grad():
            # L = I-S, P=I: (L_t-L_{t-1})M_{t-1}=(S_{t-1}-S_t)M_{t-1}.
            omega = model.propagate(previous_state, previous_weight) - model.propagate(
                previous_state, current_weight
            )
            # Pi=I and nu=1; S_t is symmetric, hence L_t^*=L_t.
            z = omega - model.propagate(omega, current_weight)
            update = current_state - previous_state
            task_z = torch.einsum("bnd,hd->bnh", z, head_weight)
            task_update = torch.einsum("bnd,hd->bnh", update, head_weight)
            defect = torch.linalg.vector_norm(
                current_weight - previous_weight, dim=1
            )
            cosine = cosine_rows(z, update)
        omega_parts.append(omega.cpu().numpy().astype(np.float32))
        z_parts.append(z.cpu().numpy().astype(np.float32))
        update_parts.append(update.cpu().numpy().astype(np.float32))
        task_z_parts.append(task_z.cpu().numpy().astype(np.float32))
        task_update_parts.append(task_update.cpu().numpy().astype(np.float32))
        operator_defect_parts.append(defect.cpu().numpy().astype(np.float32))
        cosine_parts.append(cosine.cpu().numpy().astype(np.float32))

    omega = np.concatenate(omega_parts, axis=0)
    z = np.concatenate(z_parts, axis=0)
    update = np.concatenate(update_parts, axis=0)
    task_z = np.concatenate(task_z_parts, axis=0)
    task_update = np.concatenate(task_update_parts, axis=0)
    operator_defect = np.concatenate(operator_defect_parts, axis=0)
    z_update_cosine = np.concatenate(cosine_parts, axis=0)
    omega_norm = np.linalg.norm(omega.reshape(pair_rows, -1), axis=1)
    z_norm = np.linalg.norm(z.reshape(pair_rows, -1), axis=1)
    update_norm = np.linalg.norm(update.reshape(pair_rows, -1), axis=1)
    task_z_norm = np.linalg.norm(task_z.reshape(pair_rows, -1), axis=1)
    task_update_norm = np.linalg.norm(task_update.reshape(pair_rows, -1), axis=1)
    graph_effect = np.mean(
        np.abs(predictions[1:] - predictions_no_graph[1:]), axis=(1, 2)
    )

    omega_hidden = spearman(omega_norm, update_norm)
    z_hidden = spearman(z_norm, update_norm)
    task_alignment = spearman(task_z_norm, task_update_norm)
    omega_blocks, omega_positive_fraction = block_correlations(
        omega_norm, update_norm, args.block_length
    )
    z_blocks, z_positive_fraction = block_correlations(
        z_norm, update_norm, args.block_length
    )
    task_blocks, task_positive_fraction = block_correlations(
        task_z_norm, task_update_norm, args.block_length
    )
    bootstrap = {
        "omega_to_hidden": moving_block_bootstrap_correlation(
            omega_norm,
            update_norm,
            args.block_length,
            args.bootstrap_replicates,
            args.bootstrap_seed,
        ),
        "z_to_hidden": moving_block_bootstrap_correlation(
            z_norm,
            update_norm,
            args.block_length,
            args.bootstrap_replicates,
            args.bootstrap_seed + 1,
        ),
        "task_z_to_task_update": moving_block_bootstrap_correlation(
            task_z_norm,
            task_update_norm,
            args.block_length,
            args.bootstrap_replicates,
            args.bootstrap_seed + 2,
        ),
    }

    metadata_rows: list[dict[str, Any]] = []
    for index in range(pair_rows):
        metadata_rows.append(
            {
                "pair_index": index,
                "previous_source_index": int(anchors[index]),
                "current_source_index": int(anchors[index + 1]),
                "source_step_difference": int(anchors[index + 1] - anchors[index]),
                "operator_defect_fro": float(operator_defect[index]),
                "omega_fro": float(omega_norm[index]),
                "z_fro": float(z_norm[index]),
                "hidden_update_fro": float(update_norm[index]),
                "task_z_fro": float(task_z_norm[index]),
                "task_hidden_update_fro": float(task_update_norm[index]),
                "z_hidden_cosine": float(z_update_cosine[index]),
                "graph_prediction_mean_abs_effect": float(graph_effect[index]),
            }
        )
    write_csv(temporary / "adapter_fit_mechanism_rows.csv", metadata_rows)
    np.savez_compressed(
        temporary / "adapter_fit_mechanism_contract.npz",
        previous_source_index=anchors[:-1],
        current_source_index=anchors[1:],
        edge_row=edge_row,
        edge_column=edge_column,
        operator_weight_previous=weights[:-1],
        operator_weight_current=weights[1:],
        M_previous=states[:-1],
        M_current=states[1:],
        omega_prior=omega,
        structural_gradient_z=z,
        hidden_update=update,
        task_projected_z=task_z,
        task_projected_hidden_update=task_update,
        forecast_current=predictions[1:],
        forecast_without_graph_current=predictions_no_graph[1:],
    )
    write_json(temporary / "signal_access_audit.json", access_audit)

    backend_checks = {
        "source_model_passed": True,
        "actual_operator_and_state_exported": True,
        "material_graph_counterfactual_effect": bool(np.median(graph_effect) > 1.0e-3),
        "defect_hidden_pooled_alignment": bool(
            np.isfinite(omega_hidden) and omega_hidden >= args.alignment_threshold
        ),
        "defect_hidden_block_consistency": bool(
            omega_positive_fraction >= args.positive_block_fraction
        ),
    }
    native_posterior_checks = {
        "pullback_hidden_pooled_alignment": bool(
            np.isfinite(z_hidden) and z_hidden >= args.alignment_threshold
        ),
        "pullback_hidden_block_consistency": bool(
            z_positive_fraction >= args.positive_block_fraction
        ),
    }
    hard_checks = {
        "source_data_manifest_valid": data_manifest_valid,
        "source_model_manifest_valid": model_manifest_valid,
        "source_model_script_hash_matches": model_script_hash_matches,
        "source_checkpoint_hash_matches": True,
        "source_graph_hash_matches": True,
        "only_adapter_fit_signal_read": bool(
            access_audit["role"] == "adapter_fit"
            and not access_audit["model_train_signal_read"]
            and not access_audit["adapter_validation_signal_read"]
            and not access_audit["adapter_calibration_signal_read"]
            and not access_audit["lockbox_signal_read"]
        ),
        "no_future_target_or_performance_evaluated": bool(
            not access_audit["future_forecasting_target_constructed"]
            and not access_audit["performance_endpoint_evaluated"]
        ),
        "nonoverlapping_anchor_stride_not_shorter_than_horizon": bool(
            args.anchor_stride >= int(architecture["prediction_horizon_steps"])
        ),
        "all_exported_arrays_finite": bool(
            all(
                np.isfinite(array).all()
                for array in (
                    weights,
                    states,
                    predictions,
                    omega,
                    z,
                    update,
                    task_z,
                    task_update,
                )
            )
        ),
        "exact_algebra_dimensions_valid": bool(
            omega.shape == z.shape == update.shape
            and omega.shape[0] == pair_rows
            and omega.shape[1:] == (adjacency.shape[0], int(architecture["hidden_dim"]))
        ),
    }
    backend_passed = all(backend_checks.values())
    native_posterior_passed = all(native_posterior_checks.values())
    if not all(hard_checks.values()) or not backend_passed:
        decision = "BOUNDARY_PEMS_BAY_MECHANISM_BACKEND_NOT_PASSED"
        next_action = "Stop before compatibility-posterior or performance evaluation."
    elif native_posterior_passed:
        decision = "GO_REUSE_PEMS_BAY_NATIVE_POSTERIOR_ADAPTER_FIT_ONLY"
        next_action = (
            "Freeze the native posterior geometry, then evaluate field closure on "
            "adapter_validation without retuning."
        )
    else:
        decision = "GO_BUILD_PEMS_BAY_COMPATIBILITY_POSTERIOR_ADAPTER_FIT_ONLY"
        next_action = (
            "Fit a strong-convex compatibility posterior on adapter_fit only; "
            "adapter_validation remains closed until its grid is frozen."
        )

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "PEMS-BAY adapter_fit-only mechanism audit; no future target, "
            "adapter-validation, calibration, lockbox signal, or performance read"
        ),
        "decision": decision,
        "source_model_decision_preserved": model_summary["decision"],
        "anchors": int(len(anchors)),
        "mechanism_pairs": pair_rows,
        "anchor_stride": args.anchor_stride,
        "operator": "actual learned symmetric dynamic propagation; L=I-S",
        "transport": "stable sensor identity P=I",
        "state": "frozen task model node_state",
        "geometry": "Pi=I and nu=1 for the mechanism gate",
        "alignment": {
            "omega_to_hidden_update_spearman": omega_hidden,
            "z_to_hidden_update_spearman": z_hidden,
            "task_z_to_task_hidden_update_spearman": task_alignment,
            "omega_hidden_positive_block_fraction": omega_positive_fraction,
            "z_hidden_positive_block_fraction": z_positive_fraction,
            "task_alignment_positive_block_fraction": task_positive_fraction,
            "omega_hidden_valid_blocks": len(omega_blocks),
            "z_hidden_valid_blocks": len(z_blocks),
            "task_alignment_valid_blocks": len(task_blocks),
            "z_hidden_cosine_median": float(np.median(z_update_cosine)),
        },
        "descriptive": {
            "operator_defect_median_fro": float(np.median(operator_defect)),
            "omega_median_fro": float(np.median(omega_norm)),
            "z_median_fro": float(np.median(z_norm)),
            "hidden_update_median_fro": float(np.median(update_norm)),
            "graph_prediction_median_abs_effect": float(np.median(graph_effect)),
        },
        "bootstrap": bootstrap,
        "thresholds": {
            "pooled_spearman": args.alignment_threshold,
            "positive_block_fraction": args.positive_block_fraction,
            "block_length": args.block_length,
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.bootstrap_seed,
        },
        "backend_checks": backend_checks,
        "native_posterior_checks": native_posterior_checks,
        "backend_passed": backend_passed,
        "native_posterior_passed": native_posterior_passed,
        "hard_checks": hard_checks,
        "signal_access": access_audit,
        "next_action": next_action,
        "claim_boundary": (
            "This is a mechanism gate, not a forecasting, risk, selective-risk, "
            "or protected-lockbox result."
        ),
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            **vars(args),
            "data_contract_root": str(data_root),
            "model_root": str(model_root),
            "model_script": str(model_script),
            "raw_dir": str(raw_dir),
            "out_dir": str(output),
        },
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "h5py": h5py.__version__,
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "source_model_script_sha256": sha256_file(model_script),
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
        },
    )
    status = f"""# PEMS-BAY ROUTECERT mechanism gate v1

Created at: {summary['created_utc']}

Decision: **{decision}**

- Adapter-fit mechanism pairs: {pair_rows}
- Anchor stride: {args.anchor_stride} five-minute steps
- Backend mechanism passed: {backend_passed}
- Native posterior mechanism passed: {native_posterior_passed}
- Omega-to-hidden Spearman: {omega_hidden:.12g}
- Pullback-to-hidden Spearman: {z_hidden:.12g}
- Task-projected alignment Spearman: {task_alignment:.12g}
- Omega/hidden positive block fraction: {omega_positive_fraction:.12g}
- Pullback/hidden positive block fraction: {z_positive_fraction:.12g}

No forecasting target or performance endpoint was constructed. Adapter-validation,
calibration, and lockbox signal remain unopened.
"""
    (temporary / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    audit_lines = [
        f"created_utc={summary['created_utc']}",
        f"decision={decision}",
        f"source_model_sha256={sha256_file(model_root / 'summary.json')}",
        f"adapter_fit_signal_slice=[{nominal_start},{signal_end})",
        f"mechanism_pairs={pair_rows}",
    ]
    audit_lines.extend(
        f"hard_check.{key}={str(value).lower()}" for key, value in hard_checks.items()
    )
    audit_lines.extend(
        f"backend_check.{key}={str(value).lower()}" for key, value in backend_checks.items()
    )
    audit_lines.extend(
        f"native_posterior_check.{key}={str(value).lower()}"
        for key, value in native_posterior_checks.items()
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
