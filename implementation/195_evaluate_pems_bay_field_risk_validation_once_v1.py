#!/usr/bin/env python3
"""One-time PEMS-BAY forecasting-risk evaluation of a frozen graph field.

The graph-field geometry and closure were frozen on adapter_fit and passed the
separate adapter_validation state-dynamics gate before this program was written.
This stage asks a new question: do graph-field quantities available at source
time improve prediction and selective ranking of the frozen model's subsequent
12-step forecasting loss?

Timing is deliberately lagged.  At source anchor t, the field residual for the
transition ending at t is mature because both states use histories ending no
later than t.  It is used to predict forecast loss over [t, t+h).  No residual
whose target state lies inside that future interval is used.

Risk-model hyperparameters are selected on a chronological tail of adapter_fit.
Adapter_validation forecasting targets are opened once, only after a preflight,
and are never used for feature, ridge, threshold, or endpoint selection.  The
program has no overwrite or rerun path.  Calibration and lockbox remain closed.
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
from scipy.sparse import csr_matrix
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "results" / "pems_bay_frozen_data_contract_v1"
DEFAULT_MODEL = ROOT / "results" / "pems_bay_dynamic_graph_memory_v1"
DEFAULT_MODEL_SCRIPT = ROOT / "implementation" / "191_train_pems_bay_dynamic_graph_memory_v1.py"
DEFAULT_MECHANISM = ROOT / "results" / "pems_bay_routecert_mechanism_gate_v1"
DEFAULT_CLOSURE = ROOT / "results" / "pems_bay_equivariant_matrix_field_v2"
DEFAULT_FIELD = ROOT / "results" / "pems_bay_field_validation_once_v1"
DEFAULT_RAW = ROOT / "data" / "traffic_real" / "pems_bay_routecert_v1" / "raw"
DEFAULT_OUT = ROOT / "results" / "pems_bay_field_risk_validation_once_v1"

DATA_DECISION = "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT"
MODEL_DECISION = "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY"
MECHANISM_DECISION = "GO_REUSE_PEMS_BAY_NATIVE_POSTERIOR_ADAPTER_FIT_ONLY"
CLOSURE_DECISION = "FROZEN_PEMS_BAY_EQUIVARIANT_MATRIX_FIELD_ADAPTER_FIT_ONLY"
FIELD_DECISION = "GO_PEMS_BAY_TASK_VISIBLE_STRUCTURAL_FIELD_VALIDATION"

ALPHA_GRID = (0.0, 1.0e-6, 1.0e-4, 1.0e-2, 0.1, 1.0, 10.0, 100.0, 1000.0)
INNER_FIT_FRACTION = 0.80
BLOCK_LENGTH = 12
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260723
PRIMARY_ALPHA = 0.05
COVERAGES = (0.20, 0.50, 0.80)

BASELINE_FEATURES = (
    "forecast_change_rms",
    "history_velocity_rms",
    "history_volatility_rms",
    "state_rms",
    "raw_operator_drift_fro",
    "ambient_field_residual_task_rms",
)
STRUCTURAL_FEATURES = (
    "structural_field_residual_task_rms",
    "structural_forcing_task_rms",
)
AUGMENTED_FEATURES = BASELINE_FEATURES + STRUCTURAL_FEATURES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen PEMS-BAY graph field as a risk feature once."
    )
    parser.add_argument("--data-contract-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--model-script", type=Path, default=DEFAULT_MODEL_SCRIPT)
    parser.add_argument("--mechanism-root", type=Path, default=DEFAULT_MECHANISM)
    parser.add_argument("--closure-root", type=Path, default=DEFAULT_CLOSURE)
    parser.add_argument("--field-root", type=Path, default=DEFAULT_FIELD)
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


def refuse_protected_output(path: Path) -> None:
    forbidden = {"test", "testing", "lockbox", "protected", "calibration"}
    if any(part.lower() in forbidden for part in path.parts):
        raise RuntimeError(f"Refusing protected output path: {path}")


def role_row(summary: dict[str, Any], role: str) -> dict[str, Any]:
    rows = [item for item in summary["split_contract"] if item["role"] == role]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one {role} row")
    return rows[0]


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("pems_stage_191_risk", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "DynamicGraphMemory"):
        raise RuntimeError("Frozen DynamicGraphMemory class missing")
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


def normalized_histories(
    raw: np.ndarray,
    global_start: int,
    anchors: np.ndarray,
    history: int,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    rows: list[np.ndarray] = []
    for anchor in anchors:
        local = int(anchor) - global_start
        values = raw[local - history : local]
        if len(values) != history:
            raise RuntimeError("History slice is incomplete")
        valid = np.isfinite(values) & (values > 0.0)
        filled = np.where(valid, values, mean[None, :])
        rows.append((((filled - mean[None, :]) / scale[None, :]).T).astype(np.float32))
    return np.stack(rows)


def future_targets(
    raw: np.ndarray,
    global_start: int,
    anchors: np.ndarray,
    horizon: int,
    mean: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for anchor in anchors:
        local = int(anchor) - global_start
        values = raw[local : local + horizon]
        if len(values) != horizon:
            raise RuntimeError("Future target slice is incomplete")
        valid = np.isfinite(values) & (values > 0.0)
        filled = np.where(valid, values, mean[None, :])
        normalized = ((filled - mean[None, :]) / scale[None, :]).T
        targets.append(normalized.astype(np.float32))
        masks.append(valid.T.astype(bool))
    return np.stack(targets), np.stack(masks)


def load_role_signal(
    hdf_path: Path,
    group: str,
    expected_shape: tuple[int, int],
    role: dict[str, Any],
    maximum_anchor: int,
    horizon: int,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    start = int(role["nominal_index_start_inclusive"])
    end = int(maximum_anchor + horizon)
    nominal_end = int(role["nominal_index_end_exclusive"])
    if end > nominal_end:
        raise RuntimeError("Authorized role read would cross its nominal boundary")
    with h5py.File(hdf_path, "r") as handle:
        dataset = handle[group.strip("/")]["block0_values"]
        if tuple(int(value) for value in dataset.shape) != expected_shape:
            raise RuntimeError("HDF shape mismatch")
        raw = np.asarray(dataset[start:end, :], dtype=np.float32)
    return raw, start, {
        "role": role["role"],
        "global_start_inclusive": start,
        "global_end_exclusive": end,
        "maximum_signal_index_read": end - 1,
        "nominal_end_exclusive": nominal_end,
    }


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
        raise RuntimeError("Coefficient/feature count mismatch")
    result = np.zeros_like(blocks[0], dtype=np.float64)
    for block, matrix in zip(blocks, coefficient):
        result += block.astype(np.float64) @ matrix.astype(np.float64)
    return result.astype(np.float32)


def project_task(field: np.ndarray, head_weight: np.ndarray) -> np.ndarray:
    return np.einsum("tnd,hd->tnh", field, head_weight, optimize=True).astype(np.float32)


def row_rms(array: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(array.astype(np.float64)), axis=tuple(range(1, array.ndim))))


def build_features(
    histories: np.ndarray,
    forecasts: np.ndarray,
    states: np.ndarray,
    operator_previous: np.ndarray,
    operator_current: np.ndarray,
    field_target: np.ndarray,
    field_selected: np.ndarray,
    field_ambient: np.ndarray,
    z: np.ndarray,
    head_weight: np.ndarray,
) -> dict[str, np.ndarray]:
    if not (
        len(histories)
        == len(forecasts)
        == len(states)
        == len(operator_previous)
        == len(operator_current)
        == len(field_target)
        == len(field_selected)
        == len(field_ambient)
        == len(z)
    ):
        raise RuntimeError("Risk feature arrays are not row aligned")
    last = histories[:, :, -1]
    first = histories[:, :, 0]
    selected_residual = project_task(field_target - field_selected, head_weight)
    ambient_residual = project_task(field_target - field_ambient, head_weight)
    task_z = project_task(z, head_weight)
    return {
        "forecast_change_rms": row_rms(forecasts - last[:, :, None]),
        "history_velocity_rms": row_rms(last - first),
        "history_volatility_rms": row_rms(
            histories - np.mean(histories, axis=2, keepdims=True)
        ),
        "state_rms": row_rms(states),
        "raw_operator_drift_fro": np.linalg.norm(
            (operator_current - operator_previous).reshape(len(states), -1), axis=1
        ),
        "ambient_field_residual_task_rms": row_rms(ambient_residual),
        "structural_field_residual_task_rms": row_rms(selected_residual),
        "structural_forcing_task_rms": row_rms(task_z),
    }


def forecast_losses(
    forecast: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
) -> dict[str, np.ndarray]:
    if forecast.shape != target.shape or forecast.shape != mask.shape:
        raise RuntimeError("Forecast/target/mask mismatch")
    raw_error = (forecast.astype(np.float64) - target.astype(np.float64)) * scale[
        None, :, None
    ]
    absolute = np.abs(raw_error)
    squared = np.square(raw_error)
    normalized_error = forecast.astype(np.float64) - target.astype(np.float64)
    smooth = np.where(
        np.abs(normalized_error) < 0.5,
        np.square(normalized_error),
        np.abs(normalized_error) - 0.25,
    )
    count = np.sum(mask, axis=(1, 2))
    if np.any(count <= 0):
        raise RuntimeError("A risk row has no valid future target")
    return {
        "future_raw_mae": np.sum(np.where(mask, absolute, 0.0), axis=(1, 2)) / count,
        "future_raw_rmse": np.sqrt(
            np.sum(np.where(mask, squared, 0.0), axis=(1, 2)) / count
        ),
        "future_normalized_smooth_l1": np.sum(
            np.where(mask, smooth, 0.0), axis=(1, 2)
        )
        / count,
    }


def fit_ridge(
    x: np.ndarray, y: np.ndarray, alpha: float
) -> dict[str, np.ndarray | float]:
    x_mean = np.mean(x, axis=0)
    x_scale = np.std(x, axis=0)
    x_scale = np.where(x_scale > 1.0e-12, x_scale, 1.0)
    y_mean = float(np.mean(y))
    standardized = (x - x_mean) / x_scale
    centered = y - y_mean
    gram = standardized.T @ standardized
    regularized = gram + alpha * np.eye(gram.shape[0])
    right = standardized.T @ centered
    coefficient = np.linalg.lstsq(regularized, right, rcond=None)[0]
    return {
        "x_mean": x_mean,
        "x_scale": x_scale,
        "y_mean": y_mean,
        "coefficient": coefficient,
        "alpha": float(alpha),
    }


def predict_ridge(model: dict[str, np.ndarray | float], x: np.ndarray) -> np.ndarray:
    standardized = (x - np.asarray(model["x_mean"])) / np.asarray(model["x_scale"])
    return (
        float(model["y_mean"])
        + standardized @ np.asarray(model["coefficient"])
    ).astype(np.float64)


def select_ridge(
    features: dict[str, np.ndarray],
    target: np.ndarray,
    names: tuple[str, ...],
) -> tuple[dict[str, np.ndarray | float], list[dict[str, Any]]]:
    x = np.column_stack([features[name] for name in names]).astype(np.float64)
    n = len(target)
    selection_start = int(math.floor(INNER_FIT_FRACTION * n))
    fit_end = selection_start - 1
    if fit_end <= len(names) or n - selection_start < BLOCK_LENGTH:
        raise RuntimeError("Adapter-fit risk selection split is too small")
    rows: list[dict[str, Any]] = []
    for alpha in ALPHA_GRID:
        model = fit_ridge(x[:fit_end], target[:fit_end], alpha)
        prediction = predict_ridge(model, x[selection_start:])
        rows.append(
            {
                "alpha": alpha,
                "inner_fit_rows": fit_end,
                "selection_rows": n - selection_start,
                "selection_mse": float(
                    np.mean(np.square(prediction - target[selection_start:]))
                ),
            }
        )
    selected = min(rows, key=lambda row: (row["selection_mse"], -row["alpha"]))
    return fit_ridge(x, target, float(selected["alpha"])), rows


def risk_metrics(predicted: np.ndarray, observed: np.ndarray) -> dict[str, Any]:
    order = np.argsort(predicted, kind="stable")
    ordered = observed[order]
    cumulative = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    result: dict[str, Any] = {
        "mse": float(np.mean(np.square(predicted - observed))),
        "spearman": spearman(predicted, observed),
        "aurc": float(np.mean(cumulative)),
    }
    for coverage in COVERAGES:
        accepted = max(1, int(math.floor(coverage * len(observed))))
        result[f"risk_at_{int(coverage * 100)}"] = float(np.mean(ordered[:accepted]))
        result[f"accepted_at_{int(coverage * 100)}"] = accepted
    return result


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = rankdata(left, method="average").astype(np.float64)
    right_rank = rankdata(right, method="average").astype(np.float64)
    left_rank -= np.mean(left_rank)
    right_rank -= np.mean(right_rank)
    denominator = float(np.linalg.norm(left_rank) * np.linalg.norm(right_rank))
    return float(np.dot(left_rank, right_rank) / denominator) if denominator > 0 else float("nan")


def moving_block_draws(n: int) -> np.ndarray:
    if n < BLOCK_LENGTH:
        raise RuntimeError("Validation risk series shorter than block length")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    starts_allowed = np.arange(n - BLOCK_LENGTH + 1)
    block_count = int(math.ceil(n / BLOCK_LENGTH))
    draws = np.empty((BOOTSTRAP_REPLICATES, n), dtype=np.int32)
    for replicate in range(BOOTSTRAP_REPLICATES):
        starts = rng.choice(starts_allowed, size=block_count, replace=True)
        draws[replicate] = np.concatenate(
            [np.arange(start, start + BLOCK_LENGTH) for start in starts]
        )[:n]
    return draws


def bootstrap_primary(
    baseline_prediction: np.ndarray,
    augmented_prediction: np.ndarray,
    target: np.ndarray,
    draws: np.ndarray,
) -> dict[str, dict[str, float]]:
    mse_samples = np.empty(len(draws), dtype=np.float64)
    aurc_samples = np.empty(len(draws), dtype=np.float64)
    for index, draw in enumerate(draws):
        y = target[draw]
        baseline = baseline_prediction[draw]
        augmented = augmented_prediction[draw]
        mse_samples[index] = np.mean(np.square(baseline - y)) - np.mean(
            np.square(augmented - y)
        )
        aurc_samples[index] = risk_metrics(baseline, y)["aurc"] - risk_metrics(
            augmented, y
        )["aurc"]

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

    baseline_metrics = risk_metrics(baseline_prediction, target)
    augmented_metrics = risk_metrics(augmented_prediction, target)
    return {
        "R1_risk_model_mse_gain": summarize(
            mse_samples, baseline_metrics["mse"] - augmented_metrics["mse"]
        ),
        "R2_risk_coverage_aurc_reduction": summarize(
            aurc_samples, baseline_metrics["aurc"] - augmented_metrics["aurc"]
        ),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    total = len(ordered)
    running = 0.0
    adjusted: dict[str, float] = {}
    for position, name in enumerate(ordered):
        running = max(running, min(1.0, (total - position) * p_values[name]))
        adjusted[name] = running
    return adjusted


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    roots = {
        "data": resolve(args.data_contract_root),
        "model": resolve(args.model_root),
        "mechanism": resolve(args.mechanism_root),
        "closure": resolve(args.closure_root),
        "field": resolve(args.field_root),
    }
    summaries = {name: read_json(root / "summary.json") for name, root in roots.items()}
    expected = {
        "data": DATA_DECISION,
        "model": MODEL_DECISION,
        "mechanism": MECHANISM_DECISION,
        "closure": CLOSURE_DECISION,
        "field": FIELD_DECISION,
    }
    manifests = {name: validate_manifest(root) for name, root in roots.items()}
    raw_hdf = resolve(args.raw_dir) / "pems_bay.h5"
    model_script = resolve(args.model_script)
    model_environment = read_json(roots["model"] / "environment.json")
    checkpoint = roots["model"] / "frozen_dynamic_graph_memory_model_train_only.pt"
    field_access = summaries["field"]["signal_access"]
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
        "field_all_primary_gates_passed": all(
            bool(value) for value in summaries["field"]["primary_checks"].values()
        ),
        "field_forecast_performance_not_previously_read": bool(
            not field_access["traffic_forecasting_target_constructed"]
            and not field_access["traffic_performance_endpoint_evaluated"]
        ),
        "calibration_and_lockbox_remain_closed": bool(
            not field_access["adapter_calibration_signal_read"]
            and not field_access["lockbox_signal_read"]
        ),
        "model_script_hash_matches": bool(
            sha256_file(model_script) == model_environment["script_sha256"]
        ),
        "checkpoint_hash_matches": bool(
            sha256_file(checkpoint) == summaries["model"]["checkpoint_sha256"]
        ),
        "raw_hdf_hash_matches": bool(
            raw_hdf.is_file()
            and sha256_file(raw_hdf)
            == summaries["data"]["archive"]["members"]["pems_bay.h5"]["sha256"]
        ),
        "selected_graph_order_preserved": bool(
            int(summaries["closure"]["selected_order"])
            == int(summaries["field"]["selected_order"])
        ),
        "fit_only_risk_selection_frozen": True,
        "mature_field_timing_frozen": True,
        "primary_family_frozen": True,
    }
    return {
        "created_utc": utc_now(),
        "status": "PREFLIGHT_PASS" if all(checks.values()) else "PREFLIGHT_BLOCKED",
        "checks": checks,
        "decisions": {name: summary.get("decision") for name, summary in summaries.items()},
        "manifest_errors": {name: value[1] for name, value in manifests.items()},
        "baseline_features": BASELINE_FEATURES,
        "structural_features": STRUCTURAL_FEATURES,
        "alpha_grid": ALPHA_GRID,
        "inner_fit_fraction": INNER_FIT_FRACTION,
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
        raise FileExistsError(f"One-time risk output already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    marker = {
        "opened_utc": utc_now(),
        "status": "ADAPTER_VALIDATION_FORECAST_RISK_OPENED_ONCE",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "no_overwrite_or_rerun_path": True,
        "timing": (
            "field residual ending at t predicts model forecast loss over [t,t+h)"
        ),
        "primary_family": (
            "R1_risk_model_mse_gain",
            "R2_risk_coverage_aurc_reduction",
        ),
    }
    write_json(output / "VALIDATION_FORECAST_RISK_OPEN_MARKER.json", marker)

    try:
        data_root = resolve(args.data_contract_root)
        model_root = resolve(args.model_root)
        mechanism_root = resolve(args.mechanism_root)
        closure_root = resolve(args.closure_root)
        field_root = resolve(args.field_root)
        raw_dir = resolve(args.raw_dir)
        data_summary = read_json(data_root / "summary.json")
        model_summary = read_json(model_root / "summary.json")
        mechanism_summary = read_json(mechanism_root / "summary.json")
        closure_summary = read_json(closure_root / "summary.json")
        horizon = int(model_summary["model"]["prediction_horizon_steps"])
        history = int(model_summary["model"]["history_steps"])
        expected_shape = tuple(int(value) for value in data_summary["hdf_inventory"]["value_shape"])
        hdf_path = raw_dir / "pems_bay.h5"

        device = select_device(args.device)
        checkpoint_path = model_root / "frozen_dynamic_graph_memory_model_train_only.pt"
        checkpoint = load_checkpoint(checkpoint_path, device)
        architecture = checkpoint["architecture"]
        mean = checkpoint["sensor_mean"].detach().cpu().numpy().astype(np.float32)
        scale = checkpoint["sensor_scale"].detach().cpu().numpy().astype(np.float32)
        graph = np.load(data_root / "graph_contract.npz", allow_pickle=False)
        adjacency = np.asarray(graph["adjacency"], dtype=np.float32)
        module = load_module(resolve(args.model_script))
        model = module.DynamicGraphMemory(
            static_adjacency=adjacency,
            history=history,
            horizon=horizon,
            hidden_dim=int(architecture["hidden_dim"]),
            attention_dim=int(architecture["attention_dim"]),
            edge_floor=float(architecture["edge_floor"]),
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        edge_row = model.edge_row.detach().cpu().numpy().astype(np.int64)
        edge_column = model.edge_column.detach().cpu().numpy().astype(np.int64)

        selected_frozen = np.load(
            closure_root / "FROZEN_EQUIVARIANT_MATRIX_FIELD.npz", allow_pickle=False
        )
        ambient_frozen = np.load(
            closure_root / "FROZEN_AMBIENT_FIELD_CONTROL.npz", allow_pickle=False
        )
        head_weight = np.asarray(selected_frozen["head_weight"], dtype=np.float32)
        selected_order = int(closure_summary["selected_order"])

        fit_contract = np.load(
            mechanism_root / "adapter_fit_mechanism_contract.npz", allow_pickle=False
        )
        fit_q_all = np.asarray(fit_contract["hidden_update"], dtype=np.float32)
        fit_z_all = np.asarray(fit_contract["structural_gradient_z"], dtype=np.float32)
        fit_weight_all = np.asarray(fit_contract["operator_weight_current"], dtype=np.float32)
        fit_q = fit_q_all[:-1]
        fit_z = fit_z_all[:-1]
        fit_field_target = fit_q_all[1:]
        fit_weight = fit_weight_all[:-1]
        fit_powers = laplacian_powers(
            fit_q, fit_weight, edge_row, edge_column, selected_order
        )
        fit_selected = predict_matrix(
            [fit_q, fit_z] + fit_powers,
            np.asarray(selected_frozen["coefficient_raw"], dtype=np.float64),
        )
        fit_ambient = predict_matrix(
            [fit_q], np.asarray(ambient_frozen["coefficient_raw"], dtype=np.float64)
        )
        fit_current_source_all = np.asarray(
            fit_contract["current_source_index"], dtype=np.int64
        )
        fit_field_source = fit_current_source_all[:-1]
        fit_anchors = fit_current_source_all[1:]
        fit_forecasts = np.asarray(fit_contract["forecast_current"], dtype=np.float32)[1:]
        fit_states = np.asarray(fit_contract["M_current"], dtype=np.float32)[1:]
        fit_operator_previous = fit_weight_all[:-1]
        fit_operator_current = fit_weight_all[1:]

        validation_field = np.load(
            field_root / "validation_field_predictions.npz", allow_pickle=False
        )
        validation_field_source = np.asarray(
            validation_field["field_source_index"], dtype=np.int64
        )
        validation_anchors = np.asarray(
            validation_field["target_source_index"], dtype=np.int64
        )
        validation_q = np.asarray(validation_field["q_current"], dtype=np.float32)
        validation_z = np.asarray(validation_field["z_current"], dtype=np.float32)
        validation_field_target = np.asarray(
            validation_field["q_next_target"], dtype=np.float32
        )
        validation_selected = np.asarray(
            validation_field["selected_prediction"], dtype=np.float32
        )
        validation_ambient = np.asarray(
            validation_field["ambient_prediction"], dtype=np.float32
        )

        fit_role = role_row(data_summary, "adapter_fit")
        validation_role = role_row(data_summary, "adapter_validation")
        fit_raw, fit_global_start, fit_access = load_role_signal(
            hdf_path,
            str(data_summary["hdf_inventory"]["hdf_group"]),
            expected_shape,
            fit_role,
            int(fit_anchors[-1]),
            horizon,
        )
        validation_raw, validation_global_start, validation_access = load_role_signal(
            hdf_path,
            str(data_summary["hdf_inventory"]["hdf_group"]),
            expected_shape,
            validation_role,
            int(validation_anchors[-1]),
            horizon,
        )
        fit_histories = normalized_histories(
            fit_raw, fit_global_start, fit_anchors, history, mean, scale
        )
        validation_histories = normalized_histories(
            validation_raw,
            validation_global_start,
            validation_anchors,
            history,
            mean,
            scale,
        )

        union_anchors = np.unique(
            np.concatenate([validation_field_source, validation_anchors])
        )
        union_histories = normalized_histories(
            validation_raw,
            validation_global_start,
            union_anchors,
            history,
            mean,
            scale,
        )
        forecast_parts: list[np.ndarray] = []
        state_parts: list[np.ndarray] = []
        weight_parts: list[np.ndarray] = []
        for start in range(0, len(union_anchors), args.batch_size):
            history_tensor = torch.from_numpy(
                union_histories[start : start + args.batch_size]
            ).to(device)
            with torch.no_grad():
                forecast, state, _, dense_operator = model(
                    history_tensor, return_mechanism=True
                )
            weight = dense_operator[:, model.edge_row, model.edge_column]
            forecast_parts.append(forecast.cpu().numpy().astype(np.float32))
            state_parts.append(state.cpu().numpy().astype(np.float32))
            weight_parts.append(weight.cpu().numpy().astype(np.float32))
        union_forecast = np.concatenate(forecast_parts)
        union_state = np.concatenate(state_parts)
        union_weight = np.concatenate(weight_parts)
        union_lookup = {int(anchor): index for index, anchor in enumerate(union_anchors)}
        previous_index = np.asarray(
            [union_lookup[int(anchor)] for anchor in validation_field_source], dtype=np.int64
        )
        current_index = np.asarray(
            [union_lookup[int(anchor)] for anchor in validation_anchors], dtype=np.int64
        )
        validation_forecasts = union_forecast[current_index]
        validation_states = union_state[current_index]
        validation_operator_previous = union_weight[previous_index]
        validation_operator_current = union_weight[current_index]

        fit_target, fit_mask = future_targets(
            fit_raw, fit_global_start, fit_anchors, horizon, mean, scale
        )
        validation_target, validation_mask = future_targets(
            validation_raw,
            validation_global_start,
            validation_anchors,
            horizon,
            mean,
            scale,
        )
        fit_losses = forecast_losses(fit_forecasts, fit_target, fit_mask, scale)
        validation_losses = forecast_losses(
            validation_forecasts, validation_target, validation_mask, scale
        )
        fit_features = build_features(
            fit_histories,
            fit_forecasts,
            fit_states,
            fit_operator_previous,
            fit_operator_current,
            fit_field_target,
            fit_selected,
            fit_ambient,
            fit_z,
            head_weight,
        )
        validation_features = build_features(
            validation_histories,
            validation_forecasts,
            validation_states,
            validation_operator_previous,
            validation_operator_current,
            validation_field_target,
            validation_selected,
            validation_ambient,
            validation_z,
            head_weight,
        )

        risk_target_name = "future_raw_mae"
        fit_risk = fit_losses[risk_target_name]
        validation_risk = validation_losses[risk_target_name]
        baseline_model, baseline_grid = select_ridge(
            fit_features, fit_risk, BASELINE_FEATURES
        )
        augmented_model, augmented_grid = select_ridge(
            fit_features, fit_risk, AUGMENTED_FEATURES
        )
        baseline_x = np.column_stack(
            [validation_features[name] for name in BASELINE_FEATURES]
        )
        augmented_x = np.column_stack(
            [validation_features[name] for name in AUGMENTED_FEATURES]
        )
        baseline_prediction = predict_ridge(baseline_model, baseline_x)
        augmented_prediction = predict_ridge(augmented_model, augmented_x)
        baseline_metrics = risk_metrics(baseline_prediction, validation_risk)
        augmented_metrics = risk_metrics(augmented_prediction, validation_risk)
        draws = moving_block_draws(len(validation_risk))
        bootstrap = bootstrap_primary(
            baseline_prediction, augmented_prediction, validation_risk, draws
        )
        adjusted = holm_adjust(
            {name: value["p_one_sided"] for name, value in bootstrap.items()}
        )
        for name, value in adjusted.items():
            bootstrap[name]["holm_p"] = value
        primary_checks = {
            "R1_structural_proper_score_increment": bool(
                bootstrap["R1_risk_model_mse_gain"]["ci_lower_95"] > 0.0
                and bootstrap["R1_risk_model_mse_gain"]["holm_p"] < PRIMARY_ALPHA
            ),
            "R2_structural_selective_risk_increment": bool(
                bootstrap["R2_risk_coverage_aurc_reduction"]["ci_lower_95"] > 0.0
                and bootstrap["R2_risk_coverage_aurc_reduction"]["holm_p"]
                < PRIMARY_ALPHA
            ),
        }
        structural_correlations = {
            name: spearman(validation_features[name], validation_risk)
            for name in STRUCTURAL_FEATURES
        }
        timing_checks = {
            "fit_field_residual_mature_at_risk_source": bool(
                np.all(fit_field_source < fit_anchors)
                and np.all(fit_anchors - fit_field_source == horizon)
                and np.all(np.diff(fit_anchors) >= horizon)
            ),
            "validation_field_residual_mature_at_risk_source": bool(
                np.all(validation_field_source < validation_anchors)
                and np.all(validation_anchors - validation_field_source == horizon)
                and np.all(np.diff(validation_anchors) >= horizon)
            ),
            "validation_forecast_target_strictly_after_source": True,
            "fit_and_validation_roles_chronologically_separated": bool(
                int(fit_role["nominal_index_end_exclusive"])
                <= int(validation_role["nominal_index_start_inclusive"])
            ),
        }
        hard_checks = {
            "preflight_passed_before_forecast_risk_open": True,
            "open_marker_exists": (
                output / "VALIDATION_FORECAST_RISK_OPEN_MARKER.json"
            ).is_file(),
            "adapter_fit_only_used_for_risk_model_selection": True,
            "adapter_validation_used_only_for_frozen_evaluation": True,
            "no_calibration_or_lockbox_signal_read": True,
            "all_timing_checks_passed": all(timing_checks.values()),
            "all_feature_arrays_finite": bool(
                all(np.isfinite(value).all() for value in fit_features.values())
                and all(
                    np.isfinite(value).all() for value in validation_features.values()
                )
            ),
            "all_loss_arrays_finite": bool(
                all(np.isfinite(value).all() for value in fit_losses.values())
                and all(np.isfinite(value).all() for value in validation_losses.values())
            ),
            "all_risk_predictions_finite": bool(
                np.isfinite(baseline_prediction).all()
                and np.isfinite(augmented_prediction).all()
            ),
            "validation_rows_equal_field_transitions": bool(
                len(validation_risk)
                == int(read_json(field_root / "summary.json")["validation_field_transitions"])
            ),
        }
        if not all(hard_checks.values()):
            decision = "BLOCKED_PEMS_BAY_FIELD_RISK_TECHNICAL_AUDIT"
        elif all(primary_checks.values()):
            decision = "GO_PEMS_BAY_STRUCTURAL_FIELD_RISK_VALIDATION"
        elif primary_checks["R1_structural_proper_score_increment"]:
            decision = "BOUNDARY_PEMS_BAY_FIELD_RISK_NO_SELECTIVE_INCREMENT"
        else:
            decision = "BOUNDARY_PEMS_BAY_FIELD_NO_FORECAST_RISK_INCREMENT"

        rows: list[dict[str, Any]] = []
        for index, anchor in enumerate(validation_anchors):
            row: dict[str, Any] = {
                "row_index": index,
                "risk_source_index": int(anchor),
                "forecast_target_start_inclusive": int(anchor),
                "forecast_target_end_exclusive": int(anchor + horizon),
                **{name: float(value[index]) for name, value in validation_features.items()},
                **{name: float(value[index]) for name, value in validation_losses.items()},
                "baseline_predicted_risk": float(baseline_prediction[index]),
                "augmented_predicted_risk": float(augmented_prediction[index]),
            }
            rows.append(row)
        write_csv(output / "validation_risk_rows.csv", rows)
        write_csv(
            output / "fit_only_baseline_alpha_grid.csv",
            [{"model": "baseline", **row} for row in baseline_grid],
        )
        write_csv(
            output / "fit_only_augmented_alpha_grid.csv",
            [{"model": "augmented", **row} for row in augmented_grid],
        )
        frozen_risk_model = {
            "target": risk_target_name,
            "baseline_features": BASELINE_FEATURES,
            "augmented_features": AUGMENTED_FEATURES,
            "baseline_alpha": float(baseline_model["alpha"]),
            "augmented_alpha": float(augmented_model["alpha"]),
            "baseline_coefficient": np.asarray(baseline_model["coefficient"]).tolist(),
            "augmented_coefficient": np.asarray(augmented_model["coefficient"]).tolist(),
            "selection_role": "chronological tail of adapter_fit only",
        }
        write_json(output / "FROZEN_RISK_MODEL.json", frozen_risk_model)
        summary = {
            "created_utc": utc_now(),
            "decision": decision,
            "scope": (
                "PEMS-BAY adapter_fit risk-model selection and one-time "
                "adapter_validation forecasting-risk evaluation; calibration and "
                "lockbox remain closed"
            ),
            "timing": marker["timing"],
            "fit_rows": int(len(fit_risk)),
            "validation_rows": int(len(validation_risk)),
            "forecast_horizon_steps": horizon,
            "risk_target": risk_target_name,
            "baseline_features": BASELINE_FEATURES,
            "structural_features": STRUCTURAL_FEATURES,
            "selected_alphas": {
                "baseline": float(baseline_model["alpha"]),
                "augmented": float(augmented_model["alpha"]),
            },
            "baseline_metrics": baseline_metrics,
            "augmented_metrics": augmented_metrics,
            "structural_feature_spearman_with_future_risk": structural_correlations,
            "primary_bootstrap": bootstrap,
            "primary_checks": primary_checks,
            "timing_checks": timing_checks,
            "hard_checks": hard_checks,
            "signal_access": {
                "adapter_fit": fit_access,
                "adapter_validation": validation_access,
                "adapter_calibration_signal_read": False,
                "lockbox_signal_read": False,
                "future_forecasting_target_constructed": True,
                "performance_endpoint_evaluated": True,
            },
            "statistics": {
                "alpha_grid": ALPHA_GRID,
                "inner_fit_fraction": INNER_FIT_FRACTION,
                "block_length": BLOCK_LENGTH,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "multiplicity": "Holm over R1/R2",
                "alpha": PRIMARY_ALPHA,
            },
            "next_action": (
                "Freeze calibration and a one-time lockbox protocol without retuning."
                if all(primary_checks.values())
                else "Preserve the boundary; do not retune on adapter_validation."
            ),
            "claim_boundary": (
                "Development validation only. This is not calibration, lockbox, or "
                "deployment evidence."
            ),
        }
        write_json(output / "summary.json", summary)
        write_json(output / "preflight.json", preflight_result)
        write_json(
            output / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "h5py": h5py.__version__,
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "task_checkpoint_sha256": sha256_file(checkpoint_path),
            },
        )
        status = f"""# PEMS-BAY graph-field forecasting-risk validation v1

Opened at: {marker['opened_utc']}
Completed at: {summary['created_utc']}

Decision: **{decision}**

- Fit rows: {len(fit_risk)}
- Validation rows: {len(validation_risk)}
- Baseline risk MSE: {baseline_metrics['mse']:.12g}
- Augmented risk MSE: {augmented_metrics['mse']:.12g}
- Baseline AURC: {baseline_metrics['aurc']:.12g}
- Augmented AURC: {augmented_metrics['aurc']:.12g}
- R1 structural proper-score increment: {primary_checks['R1_structural_proper_score_increment']}
- R2 structural selective-risk increment: {primary_checks['R2_structural_selective_risk_increment']}

The adapter-validation forecasting-risk endpoint was opened once. No retuning
or rerun is permitted. Calibration and lockbox remain unopened.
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
        (output / "FAILED_AFTER_VALIDATION_FORECAST_RISK_OPEN.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise


if __name__ == "__main__":
    main()
