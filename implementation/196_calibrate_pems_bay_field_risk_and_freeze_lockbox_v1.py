#!/usr/bin/env python3
"""Calibrate frozen PEMS-BAY field risk and seal the lockbox protocol.

This is a calibration stage, not another model-selection stage.  The complete
baseline and structural risk models (features, alpha values, coefficients) were
selected on adapter_fit and evaluated once on adapter_validation by Stage 195.
Stage 196 first reconstructs their missing standardization parameters using
adapter_fit only.  Only after that reconstruction passes does it open
adapter_calibration once to fit nonnegative affine risk maps, one-sided
split-conformal upper residuals, fixed score thresholds, and a severe-risk
threshold.  No field, feature, ridge, horizon, endpoint, or success direction
is selected on calibration.

The output freezes the exact lockbox estimands.  It does not read lockbox signal
or performance and deliberately has no overwrite or rerun path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "results" / "pems_bay_frozen_data_contract_v1"
DEFAULT_MODEL = ROOT / "results" / "pems_bay_dynamic_graph_memory_v1"
DEFAULT_MODEL_SCRIPT = ROOT / "implementation" / "191_train_pems_bay_dynamic_graph_memory_v1.py"
DEFAULT_MECHANISM = ROOT / "results" / "pems_bay_routecert_mechanism_gate_v1"
DEFAULT_CLOSURE = ROOT / "results" / "pems_bay_equivariant_matrix_field_v2"
DEFAULT_FIELD = ROOT / "results" / "pems_bay_field_validation_once_v1"
DEFAULT_RISK = ROOT / "results" / "pems_bay_field_risk_validation_once_v1"
DEFAULT_RISK_SCRIPT = ROOT / "implementation" / "195_evaluate_pems_bay_field_risk_validation_once_v1.py"
DEFAULT_RAW = ROOT / "data" / "traffic_real" / "pems_bay_routecert_v1" / "raw"
DEFAULT_OUT = ROOT / "results" / "pems_bay_field_risk_calibration_v1"

DATA_DECISION = "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT"
MODEL_DECISION = "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY"
MECHANISM_DECISION = "GO_REUSE_PEMS_BAY_NATIVE_POSTERIOR_ADAPTER_FIT_ONLY"
CLOSURE_DECISION = "FROZEN_PEMS_BAY_EQUIVARIANT_MATRIX_FIELD_ADAPTER_FIT_ONLY"
FIELD_DECISION = "GO_PEMS_BAY_TASK_VISIBLE_STRUCTURAL_FIELD_VALIDATION"
RISK_DECISION = "GO_PEMS_BAY_STRUCTURAL_FIELD_RISK_VALIDATION"

CONFORMAL_DELTA = 0.05
SEVERE_QUANTILE = 0.90
FIXED_COVERAGES = (0.20, 0.50, 0.80)
LOCKBOX_BLOCK_LENGTH = 12
LOCKBOX_BOOTSTRAP_REPLICATES = 10_000
LOCKBOX_BOOTSTRAP_SEED = 20260724
LOCKBOX_FAMILY_ALPHA = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate PEMS-BAY field risk and freeze lockbox protocol."
    )
    parser.add_argument("--data-contract-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--model-script", type=Path, default=DEFAULT_MODEL_SCRIPT)
    parser.add_argument("--mechanism-root", type=Path, default=DEFAULT_MECHANISM)
    parser.add_argument("--closure-root", type=Path, default=DEFAULT_CLOSURE)
    parser.add_argument("--field-root", type=Path, default=DEFAULT_FIELD)
    parser.add_argument("--risk-root", type=Path, default=DEFAULT_RISK)
    parser.add_argument("--risk-script", type=Path, default=DEFAULT_RISK_SCRIPT)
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


def load_external(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def role_row(summary: dict[str, Any], role: str) -> dict[str, Any]:
    rows = [item for item in summary["split_contract"] if item["role"] == role]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one {role} row")
    return rows[0]


def select_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def serialize_ridge(model: dict[str, Any], features: tuple[str, ...]) -> dict[str, Any]:
    return {
        "features": list(features),
        "alpha": float(model["alpha"]),
        "x_mean": np.asarray(model["x_mean"], dtype=np.float64).tolist(),
        "x_scale": np.asarray(model["x_scale"], dtype=np.float64).tolist(),
        "y_mean": float(model["y_mean"]),
        "coefficient_standardized": np.asarray(
            model["coefficient"], dtype=np.float64
        ).tolist(),
    }


def deserialize_ridge(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "alpha": float(value["alpha"]),
        "x_mean": np.asarray(value["x_mean"], dtype=np.float64),
        "x_scale": np.asarray(value["x_scale"], dtype=np.float64),
        "y_mean": float(value["y_mean"]),
        "coefficient": np.asarray(value["coefficient_standardized"], dtype=np.float64),
    }


def reconstruct_fit_models(
    args: argparse.Namespace,
    stage195: ModuleType,
    roots: dict[str, Path],
    summaries: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    risk_frozen = read_json(roots["risk"] / "FROZEN_RISK_MODEL.json")
    checkpoint_path = roots["model"] / "frozen_dynamic_graph_memory_model_train_only.pt"
    checkpoint = load_checkpoint(checkpoint_path, torch.device("cpu"))
    mean = checkpoint["sensor_mean"].detach().cpu().numpy().astype(np.float32)
    scale = checkpoint["sensor_scale"].detach().cpu().numpy().astype(np.float32)
    history = int(summaries["model"]["model"]["history_steps"])
    horizon = int(summaries["model"]["model"]["prediction_horizon_steps"])
    hdf_path = resolve(args.raw_dir) / "pems_bay.h5"
    expected_shape = tuple(
        int(value) for value in summaries["data"]["hdf_inventory"]["value_shape"]
    )
    fit_role = role_row(summaries["data"], "adapter_fit")

    contract = np.load(
        roots["mechanism"] / "adapter_fit_mechanism_contract.npz",
        allow_pickle=False,
    )
    q_all = np.asarray(contract["hidden_update"], dtype=np.float32)
    z_all = np.asarray(contract["structural_gradient_z"], dtype=np.float32)
    weight_all = np.asarray(contract["operator_weight_current"], dtype=np.float32)
    q = q_all[:-1]
    z = z_all[:-1]
    field_target = q_all[1:]
    risk_anchors = np.asarray(contract["current_source_index"], dtype=np.int64)[1:]
    forecasts = np.asarray(contract["forecast_current"], dtype=np.float32)[1:]
    states = np.asarray(contract["M_current"], dtype=np.float32)[1:]
    operator_previous = weight_all[:-1]
    operator_current = weight_all[1:]
    edge_row = np.asarray(contract["edge_row"], dtype=np.int64)
    edge_column = np.asarray(contract["edge_column"], dtype=np.int64)

    selected = np.load(
        roots["closure"] / "FROZEN_EQUIVARIANT_MATRIX_FIELD.npz",
        allow_pickle=False,
    )
    ambient = np.load(
        roots["closure"] / "FROZEN_AMBIENT_FIELD_CONTROL.npz",
        allow_pickle=False,
    )
    selected_order = int(summaries["closure"]["selected_order"])
    powers = stage195.laplacian_powers(
        q, weight_all[:-1], edge_row, edge_column, selected_order
    )
    field_selected = stage195.predict_matrix(
        [q, z] + powers,
        np.asarray(selected["coefficient_raw"], dtype=np.float64),
    )
    field_ambient = stage195.predict_matrix(
        [q], np.asarray(ambient["coefficient_raw"], dtype=np.float64)
    )
    raw, raw_start, access = stage195.load_role_signal(
        hdf_path,
        str(summaries["data"]["hdf_inventory"]["hdf_group"]),
        expected_shape,
        fit_role,
        int(risk_anchors[-1]),
        horizon,
    )
    histories = stage195.normalized_histories(
        raw, raw_start, risk_anchors, history, mean, scale
    )
    target, mask = stage195.future_targets(
        raw, raw_start, risk_anchors, horizon, mean, scale
    )
    losses = stage195.forecast_losses(forecasts, target, mask, scale)
    features = stage195.build_features(
        histories,
        forecasts,
        states,
        operator_previous,
        operator_current,
        field_target,
        field_selected,
        field_ambient,
        z,
        np.asarray(selected["head_weight"], dtype=np.float32),
    )
    risk_target = np.asarray(losses["future_raw_mae"], dtype=np.float64)
    baseline_features = tuple(risk_frozen["baseline_features"])
    augmented_features = tuple(risk_frozen["augmented_features"])
    baseline_x = np.column_stack([features[name] for name in baseline_features])
    augmented_x = np.column_stack([features[name] for name in augmented_features])
    baseline_model = stage195.fit_ridge(
        baseline_x, risk_target, float(risk_frozen["baseline_alpha"])
    )
    augmented_model = stage195.fit_ridge(
        augmented_x, risk_target, float(risk_frozen["augmented_alpha"])
    )
    baseline_error = float(
        np.max(
            np.abs(
                np.asarray(baseline_model["coefficient"])
                - np.asarray(risk_frozen["baseline_coefficient"])
            )
        )
    )
    augmented_error = float(
        np.max(
            np.abs(
                np.asarray(augmented_model["coefficient"])
                - np.asarray(risk_frozen["augmented_coefficient"])
            )
        )
    )
    models = {
        "baseline": serialize_ridge(baseline_model, baseline_features),
        "augmented": serialize_ridge(augmented_model, augmented_features),
    }
    audit = {
        "adapter_fit_rows": int(len(risk_target)),
        "baseline_coefficient_reconstruction_max_abs_error": baseline_error,
        "augmented_coefficient_reconstruction_max_abs_error": augmented_error,
        "risk_target": "future_raw_mae",
        "adapter_fit_signal_access": access,
        "calibration_signal_read": False,
        "lockbox_signal_read": False,
    }
    return models, audit


def nonnegative_affine(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    centered_prediction = prediction - np.mean(prediction)
    centered_target = target - np.mean(target)
    denominator = float(np.dot(centered_prediction, centered_prediction))
    unconstrained = (
        float(np.dot(centered_prediction, centered_target) / denominator)
        if denominator > 1.0e-15
        else 0.0
    )
    slope = max(0.0, unconstrained)
    intercept = float(np.mean(target) - slope * np.mean(prediction))
    return {
        "intercept": intercept,
        "slope": slope,
        "unconstrained_slope": unconstrained,
    }


def apply_affine(value: dict[str, float], prediction: np.ndarray) -> np.ndarray:
    return float(value["intercept"]) + float(value["slope"]) * prediction


def finite_sample_upper_quantile(residual: np.ndarray, delta: float) -> dict[str, Any]:
    n = len(residual)
    rank = min(n, max(1, int(math.ceil((n + 1) * (1.0 - delta)))))
    sorted_residual = np.sort(residual.astype(np.float64))
    return {
        "delta": delta,
        "coverage_target": 1.0 - delta,
        "finite_sample_rank": rank,
        "rows": n,
        "upper_residual": float(sorted_residual[rank - 1]),
        "rule": "ceil((n+1)*(1-delta))-th order statistic, clipped to n",
    }


def empirical_quantile(values: np.ndarray, probability: float) -> float:
    n = len(values)
    rank = min(n, max(1, int(math.ceil(probability * n))))
    return float(np.sort(values.astype(np.float64))[rank - 1])


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, args.cpu_threads))
    output = resolve(args.out_dir)
    refuse_protected_output(output)
    roots = {
        "data": resolve(args.data_contract_root),
        "model": resolve(args.model_root),
        "mechanism": resolve(args.mechanism_root),
        "closure": resolve(args.closure_root),
        "field": resolve(args.field_root),
        "risk": resolve(args.risk_root),
    }
    summaries = {name: read_json(root / "summary.json") for name, root in roots.items()}
    expected = {
        "data": DATA_DECISION,
        "model": MODEL_DECISION,
        "mechanism": MECHANISM_DECISION,
        "closure": CLOSURE_DECISION,
        "field": FIELD_DECISION,
        "risk": RISK_DECISION,
    }
    manifests = {name: validate_manifest(root) for name, root in roots.items()}
    risk_script = resolve(args.risk_script)
    risk_environment = read_json(roots["risk"] / "environment.json")
    model_script = resolve(args.model_script)
    model_environment = read_json(roots["model"] / "environment.json")
    checkpoint_path = roots["model"] / "frozen_dynamic_graph_memory_model_train_only.pt"
    graph_path = roots["data"] / "graph_contract.npz"
    stage195 = load_external(risk_script, "pems_stage_195_frozen_for_calibration")
    raw_hdf = resolve(args.raw_dir) / "pems_bay.h5"
    models, reconstruction = reconstruct_fit_models(
        args, stage195, roots, summaries
    )
    risk_access = summaries["risk"]["signal_access"]
    checks = {
        "all_source_decisions_match": all(
            summaries[name].get("decision") == decision
            for name, decision in expected.items()
        ),
        "all_source_manifests_valid": all(value[0] for value in manifests.values()),
        "all_source_hard_checks_passed": all(
            bool(summary.get("hard_checks"))
            and all(bool(value) for value in summary["hard_checks"].values())
            for summary in summaries.values()
        ),
        "risk_primary_checks_all_passed": all(
            bool(value) for value in summaries["risk"]["primary_checks"].values()
        ),
        "risk_timing_checks_all_passed": all(
            bool(value) for value in summaries["risk"]["timing_checks"].values()
        ),
        "risk_script_hash_matches": bool(
            sha256_file(risk_script) == risk_environment["script_sha256"]
        ),
        "model_script_hash_matches": bool(
            sha256_file(model_script) == model_environment["script_sha256"]
        ),
        "checkpoint_hash_matches": bool(
            sha256_file(checkpoint_path) == summaries["model"]["checkpoint_sha256"]
        ),
        "graph_hash_matches": bool(
            sha256_file(graph_path) == summaries["model"]["graph_contract_sha256"]
        ),
        "raw_hdf_hash_matches": bool(
            raw_hdf.is_file()
            and sha256_file(raw_hdf)
            == summaries["data"]["archive"]["members"]["pems_bay.h5"]["sha256"]
        ),
        "baseline_model_exactly_reconstructed": bool(
            reconstruction["baseline_coefficient_reconstruction_max_abs_error"]
            <= 1.0e-12
        ),
        "augmented_model_exactly_reconstructed": bool(
            reconstruction["augmented_coefficient_reconstruction_max_abs_error"]
            <= 1.0e-12
        ),
        "calibration_not_previously_read": bool(
            not risk_access["adapter_calibration_signal_read"]
        ),
        "lockbox_not_previously_read": bool(not risk_access["lockbox_signal_read"]),
        "calibration_method_frozen_in_code": True,
        "lockbox_primary_family_frozen_in_code": True,
    }
    preflight = {
        "created_utc": utc_now(),
        "status": "PREFLIGHT_PASS" if all(checks.values()) else "PREFLIGHT_BLOCKED",
        "checks": checks,
        "decisions": {name: value.get("decision") for name, value in summaries.items()},
        "manifest_errors": {name: value[1] for name, value in manifests.items()},
        "reconstruction": reconstruction,
        "frozen_risk_models": models,
        "conformal_delta": CONFORMAL_DELTA,
        "severe_quantile": SEVERE_QUANTILE,
        "fixed_coverages": FIXED_COVERAGES,
        "lockbox_block_length": LOCKBOX_BLOCK_LENGTH,
        "lockbox_bootstrap_replicates": LOCKBOX_BOOTSTRAP_REPLICATES,
        "lockbox_bootstrap_seed": LOCKBOX_BOOTSTRAP_SEED,
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }
    print(json.dumps(preflight, indent=2, sort_keys=True, default=str))
    if preflight["status"] != "PREFLIGHT_PASS":
        raise RuntimeError("Calibration preflight did not pass")
    if args.preflight_only:
        return
    if output.exists():
        raise FileExistsError(f"One-time calibration output already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    marker = {
        "opened_utc": utc_now(),
        "status": "ADAPTER_CALIBRATION_OPENED_ONCE",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "no_overwrite_or_rerun_path": True,
        "lockbox_signal_read": False,
        "lockbox_performance_read": False,
    }
    write_json(output / "ADAPTER_CALIBRATION_OPEN_MARKER.json", marker)

    try:
        checkpoint_path = roots["model"] / "frozen_dynamic_graph_memory_model_train_only.pt"
        device = select_device(args.device)
        checkpoint = load_checkpoint(checkpoint_path, device)
        mean = checkpoint["sensor_mean"].detach().cpu().numpy().astype(np.float32)
        scale = checkpoint["sensor_scale"].detach().cpu().numpy().astype(np.float32)
        architecture = checkpoint["architecture"]
        history = int(summaries["model"]["model"]["history_steps"])
        horizon = int(summaries["model"]["model"]["prediction_horizon_steps"])
        graph = np.load(roots["data"] / "graph_contract.npz", allow_pickle=False)
        adjacency = np.asarray(graph["adjacency"], dtype=np.float32)
        model_module = load_external(resolve(args.model_script), "pems_stage_191_calibration")
        model = model_module.DynamicGraphMemory(
            static_adjacency=adjacency,
            history=history,
            horizon=horizon,
            hidden_dim=int(architecture["hidden_dim"]),
            attention_dim=int(architecture["attention_dim"]),
            edge_floor=float(architecture["edge_floor"]),
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()

        calibration_role = role_row(summaries["data"], "adapter_calibration")
        anchor_stride = int(summaries["mechanism"]["anchor_stride"])
        usable_start = int(calibration_role["usable_source_index_start_inclusive"])
        usable_end = int(calibration_role["usable_source_index_end_exclusive"])
        anchors = np.arange(usable_start, usable_end, anchor_stride, dtype=np.int64)
        if len(anchors) < 3:
            raise RuntimeError("Too few calibration anchors")
        expected_shape = tuple(
            int(value) for value in summaries["data"]["hdf_inventory"]["value_shape"]
        )
        raw, raw_start, access = stage195.load_role_signal(
            raw_hdf,
            str(summaries["data"]["hdf_inventory"]["hdf_group"]),
            expected_shape,
            calibration_role,
            int(anchors[-1]),
            horizon,
        )
        all_histories = stage195.normalized_histories(
            raw, raw_start, anchors, history, mean, scale
        )
        forecast_parts: list[np.ndarray] = []
        state_parts: list[np.ndarray] = []
        weight_parts: list[np.ndarray] = []
        for start in range(0, len(anchors), args.batch_size):
            history_tensor = torch.from_numpy(
                all_histories[start : start + args.batch_size]
            ).to(device)
            with torch.no_grad():
                forecast, state, _, dense_operator = model(
                    history_tensor, return_mechanism=True
                )
            weight = dense_operator[:, model.edge_row, model.edge_column]
            forecast_parts.append(forecast.cpu().numpy().astype(np.float32))
            state_parts.append(state.cpu().numpy().astype(np.float32))
            weight_parts.append(weight.cpu().numpy().astype(np.float32))
        forecasts_all = np.concatenate(forecast_parts)
        states_all = np.concatenate(state_parts)
        weights_all = np.concatenate(weight_parts)

        previous_state = torch.from_numpy(states_all[:-1]).to(device)
        current_state = torch.from_numpy(states_all[1:]).to(device)
        previous_weight_tensor = torch.from_numpy(weights_all[:-1]).to(device)
        current_weight_tensor = torch.from_numpy(weights_all[1:]).to(device)
        omega_parts: list[np.ndarray] = []
        z_parts: list[np.ndarray] = []
        q_parts: list[np.ndarray] = []
        pair_rows = len(anchors) - 1
        for start in range(0, pair_rows, args.batch_size):
            end = min(pair_rows, start + args.batch_size)
            with torch.no_grad():
                omega = model.propagate(
                    previous_state[start:end], previous_weight_tensor[start:end]
                ) - model.propagate(
                    previous_state[start:end], current_weight_tensor[start:end]
                )
                z_value = omega - model.propagate(
                    omega, current_weight_tensor[start:end]
                )
                q_value = current_state[start:end] - previous_state[start:end]
            omega_parts.append(omega.cpu().numpy().astype(np.float32))
            z_parts.append(z_value.cpu().numpy().astype(np.float32))
            q_parts.append(q_value.cpu().numpy().astype(np.float32))
        q_all = np.concatenate(q_parts)
        z_all = np.concatenate(z_parts)
        q = q_all[:-1]
        z = z_all[:-1]
        field_target = q_all[1:]
        risk_anchors = anchors[2:]
        field_source = anchors[1:-1]
        selected = np.load(
            roots["closure"] / "FROZEN_EQUIVARIANT_MATRIX_FIELD.npz",
            allow_pickle=False,
        )
        ambient = np.load(
            roots["closure"] / "FROZEN_AMBIENT_FIELD_CONTROL.npz",
            allow_pickle=False,
        )
        selected_order = int(summaries["closure"]["selected_order"])
        edge_row = model.edge_row.detach().cpu().numpy().astype(np.int64)
        edge_column = model.edge_column.detach().cpu().numpy().astype(np.int64)
        powers = stage195.laplacian_powers(
            q, weights_all[1:-1], edge_row, edge_column, selected_order
        )
        field_selected = stage195.predict_matrix(
            [q, z] + powers,
            np.asarray(selected["coefficient_raw"], dtype=np.float64),
        )
        field_ambient = stage195.predict_matrix(
            [q], np.asarray(ambient["coefficient_raw"], dtype=np.float64)
        )
        histories = all_histories[2:]
        forecasts = forecasts_all[2:]
        states = states_all[2:]
        operator_previous = weights_all[1:-1]
        operator_current = weights_all[2:]
        target, mask = stage195.future_targets(
            raw, raw_start, risk_anchors, horizon, mean, scale
        )
        losses = stage195.forecast_losses(forecasts, target, mask, scale)
        features = stage195.build_features(
            histories,
            forecasts,
            states,
            operator_previous,
            operator_current,
            field_target,
            field_selected,
            field_ambient,
            z,
            np.asarray(selected["head_weight"], dtype=np.float32),
        )
        observed = np.asarray(losses["future_raw_mae"], dtype=np.float64)
        baseline_serialized = models["baseline"]
        augmented_serialized = models["augmented"]
        baseline_model = deserialize_ridge(baseline_serialized)
        augmented_model = deserialize_ridge(augmented_serialized)
        baseline_x = np.column_stack(
            [features[name] for name in baseline_serialized["features"]]
        )
        augmented_x = np.column_stack(
            [features[name] for name in augmented_serialized["features"]]
        )
        baseline_raw = stage195.predict_ridge(baseline_model, baseline_x)
        augmented_raw = stage195.predict_ridge(augmented_model, augmented_x)
        baseline_affine = nonnegative_affine(baseline_raw, observed)
        augmented_affine = nonnegative_affine(augmented_raw, observed)
        baseline_calibrated = apply_affine(baseline_affine, baseline_raw)
        augmented_calibrated = apply_affine(augmented_affine, augmented_raw)
        baseline_conformal = finite_sample_upper_quantile(
            observed - baseline_calibrated, CONFORMAL_DELTA
        )
        augmented_conformal = finite_sample_upper_quantile(
            observed - augmented_calibrated, CONFORMAL_DELTA
        )
        score_thresholds = {
            f"coverage_{int(coverage * 100)}": empirical_quantile(
                augmented_calibrated, coverage
            )
            for coverage in FIXED_COVERAGES
        }
        severe_threshold = empirical_quantile(observed, SEVERE_QUANTILE)
        baseline_metrics = stage195.risk_metrics(baseline_calibrated, observed)
        augmented_metrics = stage195.risk_metrics(augmented_calibrated, observed)

        timing_checks = {
            "field_residual_mature_before_forecast_target": bool(
                np.all(field_source < risk_anchors)
                and np.all(risk_anchors - field_source == horizon)
            ),
            "forecast_targets_within_calibration_role": bool(
                int(risk_anchors[-1] + horizon)
                <= int(calibration_role["nominal_index_end_exclusive"])
            ),
            "risk_rows_nonoverlapping": bool(
                np.all(np.diff(risk_anchors) >= horizon)
            ),
        }
        hard_checks = {
            "preflight_passed_before_calibration_open": True,
            "calibration_open_marker_exists": (
                output / "ADAPTER_CALIBRATION_OPEN_MARKER.json"
            ).is_file(),
            "only_adapter_calibration_opened_new": True,
            "no_lockbox_signal_or_performance_read": True,
            "frozen_fit_risk_models_used": True,
            "no_calibration_model_selection": True,
            "nonnegative_affine_slopes": bool(
                baseline_affine["slope"] >= 0.0
                and augmented_affine["slope"] >= 0.0
            ),
            "all_timing_checks_passed": all(timing_checks.values()),
            "all_features_losses_predictions_finite": bool(
                all(np.isfinite(value).all() for value in features.values())
                and all(np.isfinite(value).all() for value in losses.values())
                and np.isfinite(baseline_calibrated).all()
                and np.isfinite(augmented_calibrated).all()
            ),
            "lockbox_protocol_constants_frozen": True,
        }
        if not all(hard_checks.values()):
            decision = "BLOCKED_PEMS_BAY_FIELD_RISK_CALIBRATION_TECHNICAL_AUDIT"
        else:
            decision = "FROZEN_PEMS_BAY_FIELD_RISK_CALIBRATION_DO_NOT_RETUNE"

        calibration_rows: list[dict[str, Any]] = []
        for index, anchor in enumerate(risk_anchors):
            calibration_rows.append(
                {
                    "row_index": index,
                    "risk_source_index": int(anchor),
                    "forecast_target_start_inclusive": int(anchor),
                    "forecast_target_end_exclusive": int(anchor + horizon),
                    "future_raw_mae": float(observed[index]),
                    "baseline_raw_risk": float(baseline_raw[index]),
                    "augmented_raw_risk": float(augmented_raw[index]),
                    "baseline_calibrated_risk": float(baseline_calibrated[index]),
                    "augmented_calibrated_risk": float(augmented_calibrated[index]),
                    "augmented_upper_risk": float(
                        augmented_calibrated[index]
                        + augmented_conformal["upper_residual"]
                    ),
                    **{name: float(value[index]) for name, value in features.items()},
                }
            )
        write_csv(output / "calibration_risk_rows.csv", calibration_rows)
        write_json(
            output / "FROZEN_COMPLETE_RISK_MODELS.json",
            {
                "risk_target": "future_raw_mae",
                "baseline": baseline_serialized,
                "augmented": augmented_serialized,
                "source_stage_195_sha256": sha256_file(
                    roots["risk"] / "FROZEN_RISK_MODEL.json"
                ),
            },
        )
        calibration_contract = {
            "baseline_affine": baseline_affine,
            "augmented_affine": augmented_affine,
            "baseline_conformal": baseline_conformal,
            "augmented_conformal": augmented_conformal,
            "score_thresholds": score_thresholds,
            "severe_future_raw_mae_threshold": severe_threshold,
            "severe_quantile": SEVERE_QUANTILE,
            "calibration_rows": int(len(observed)),
        }
        write_json(output / "FROZEN_CALIBRATION_CONTRACT.json", calibration_contract)

        lockbox_role = role_row(summaries["data"], "lockbox")
        lockbox_anchors = np.arange(
            int(lockbox_role["usable_source_index_start_inclusive"]),
            int(lockbox_role["usable_source_index_end_exclusive"]),
            anchor_stride,
            dtype=np.int64,
        )
        expected_lockbox_rows = max(0, len(lockbox_anchors) - 2)
        lockbox_protocol = {
            "status": "FROZEN_PRE_LOCKBOX_DO_NOT_RETUNE",
            "created_utc": utc_now(),
            "source_calibration_decision": decision,
            "source_script_sha256": sha256_file(Path(__file__).resolve()),
            "expected_lockbox_anchors": int(len(lockbox_anchors)),
            "expected_lockbox_risk_rows": int(expected_lockbox_rows),
            "lockbox_usable_source_start": int(lockbox_anchors[0]),
            "lockbox_usable_source_last": int(lockbox_anchors[-1]),
            "forecast_horizon_steps": horizon,
            "anchor_stride": anchor_stride,
            "primary_family": {
                "L1_calibrated_risk_mse_gain": (
                    "baseline calibrated MSE minus augmented calibrated MSE"
                ),
                "L2_risk_coverage_aurc_reduction": (
                    "baseline AURC minus augmented AURC"
                ),
            },
            "primary_success_rule": (
                "both point estimates positive, moving-block 95% lower bounds "
                "positive, and Holm-adjusted one-sided p values below 0.05"
            ),
            "secondary_endpoints": {
                "risk_at_coverages": list(FIXED_COVERAGES),
                "augmented_upper_risk_coverage": 1.0 - CONFORMAL_DELTA,
                "severe_future_mae_threshold": severe_threshold,
            },
            "statistics": {
                "block_length": LOCKBOX_BLOCK_LENGTH,
                "bootstrap_replicates": LOCKBOX_BOOTSTRAP_REPLICATES,
                "bootstrap_seed": LOCKBOX_BOOTSTRAP_SEED,
                "family_alpha": LOCKBOX_FAMILY_ALPHA,
                "multiplicity": "Holm over L1/L2",
            },
            "forbidden": [
                "retune operator, state, field, features, alpha, affine map, or UCB",
                "change horizon, coverages, block length, endpoint, or success sign",
                "rerun or overwrite a lockbox execution",
            ],
            "lockbox_signal_read": False,
            "lockbox_performance_read": False,
        }
        write_json(output / "FROZEN_LOCKBOX_PROTOCOL.json", lockbox_protocol)

        summary = {
            "created_utc": utc_now(),
            "decision": decision,
            "scope": (
                "PEMS-BAY adapter_calibration-only risk calibration; lockbox signal "
                "and performance remain unopened"
            ),
            "calibration_rows": int(len(observed)),
            "baseline_calibration_metrics_descriptive_only": baseline_metrics,
            "augmented_calibration_metrics_descriptive_only": augmented_metrics,
            "calibration_contract": calibration_contract,
            "risk_model_reconstruction": reconstruction,
            "timing_checks": timing_checks,
            "hard_checks": hard_checks,
            "signal_access": {
                "adapter_calibration": access,
                "lockbox_signal_read": False,
                "lockbox_performance_read": False,
            },
            "expected_lockbox_rows": int(expected_lockbox_rows),
            "next_action": (
                "Create an immutable execution seal, then run the frozen lockbox once."
                if all(hard_checks.values())
                else "Stop before lockbox."
            ),
            "claim_boundary": (
                "Calibration metrics are descriptive and cannot add or remove a "
                "primary claim. Only the one-time lockbox may confirm L1/L2."
            ),
        }
        write_json(output / "summary.json", summary)
        write_json(output / "preflight.json", preflight)
        write_json(
            output / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "h5py": h5py.__version__,
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "risk_script_sha256": sha256_file(risk_script),
                "checkpoint_sha256": sha256_file(checkpoint_path),
            },
        )
        status = f"""# PEMS-BAY field-risk calibration v1

Opened at: {marker['opened_utc']}
Completed at: {summary['created_utc']}

Decision: **{decision}**

- Calibration rows: {len(observed)}
- Baseline affine slope: {baseline_affine['slope']:.12g}
- Augmented affine slope: {augmented_affine['slope']:.12g}
- Augmented one-sided 95% residual: {augmented_conformal['upper_residual']:.12g}
- Severe future-MAE threshold: {severe_threshold:.12g}
- Expected lockbox rows: {expected_lockbox_rows}
- Lockbox signal read: False
- Lockbox performance read: False

Calibration is frozen. Its descriptive performance cannot change the lockbox
claim family. No retuning or calibration rerun is permitted.
"""
        (output / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
        audit_lines = [
            f"opened_utc={marker['opened_utc']}",
            f"completed_utc={summary['created_utc']}",
            f"decision={decision}",
        ]
        audit_lines.extend(
            f"timing_check.{name}={str(value).lower()}"
            for name, value in timing_checks.items()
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
        (output / "FAILED_AFTER_ADAPTER_CALIBRATION_OPEN.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise


if __name__ == "__main__":
    main()
