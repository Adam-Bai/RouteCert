#!/usr/bin/env python3
"""Execute the sealed PEMS-BAY field-risk lockbox exactly once.

The executor has no model-selection, calibration, overwrite, or alternate-output
path.  It verifies the Stage-197 seal and every frozen source hash before it
creates a durable open marker and reads any lockbox speed value.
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
DEFAULT_SEAL = ROOT / "results" / "pems_bay_field_risk_lockbox_execution_seal_v1"
EXPECTED_PRIMARY_FAMILY = {
    "L1_calibrated_risk_mse_gain": (
        "baseline calibrated MSE minus augmented calibrated MSE"
    ),
    "L2_risk_coverage_aurc_reduction": "baseline AURC minus augmented AURC",
}
EXPECTED_STATISTICS = {
    "block_length": 12,
    "bootstrap_replicates": 10000,
    "bootstrap_seed": 20260724,
    "family_alpha": 0.05,
    "multiplicity": "Holm over L1/L2",
}
EXPECTED_EXECUTION_PARAMETERS = {
    "batch_size": 16,
    "device": "cpu",
    "cpu_threads": 8,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute sealed PEMS-BAY field-risk lockbox once."
    )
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


def write_json_exclusive(path: Path, value: Any) -> None:
    payload = (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n"
    )
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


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


def load_external(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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


def role_row(summary: dict[str, Any], role: str) -> dict[str, Any]:
    rows = [item for item in summary["split_contract"] if item["role"] == role]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one {role} row")
    return rows[0]


def deserialize_ridge(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "alpha": float(value["alpha"]),
        "x_mean": np.asarray(value["x_mean"], dtype=np.float64),
        "x_scale": np.asarray(value["x_scale"], dtype=np.float64),
        "y_mean": float(value["y_mean"]),
        "coefficient": np.asarray(value["coefficient_standardized"], dtype=np.float64),
    }


def apply_affine(value: dict[str, float], prediction: np.ndarray) -> np.ndarray:
    return float(value["intercept"]) + float(value["slope"]) * prediction


def moving_block_draws(
    n: int, block_length: int, replicates: int, seed: int
) -> np.ndarray:
    if n < block_length:
        raise RuntimeError("Lockbox series shorter than sealed block length")
    rng = np.random.default_rng(seed)
    allowed = np.arange(n - block_length + 1)
    block_count = int(math.ceil(n / block_length))
    draws = np.empty((replicates, n), dtype=np.int32)
    for replicate in range(replicates):
        starts = rng.choice(allowed, size=block_count, replace=True)
        draws[replicate] = np.concatenate(
            [np.arange(start, start + block_length) for start in starts]
        )[:n]
    return draws


def summarize_bootstrap(samples: np.ndarray, point: float) -> dict[str, float]:
    return {
        "point": float(point),
        "ci_lower_95": float(np.quantile(samples, 0.025)),
        "ci_upper_95": float(np.quantile(samples, 0.975)),
        "favorable_fraction": float(np.mean(samples > 0.0)),
        "p_one_sided": float(
            (1 + np.sum(samples <= 0.0)) / (len(samples) + 1)
        ),
    }


def bootstrap_primary(
    stage195: ModuleType,
    baseline: np.ndarray,
    augmented: np.ndarray,
    target: np.ndarray,
    draws: np.ndarray,
) -> dict[str, dict[str, float]]:
    mse_samples = np.empty(len(draws), dtype=np.float64)
    aurc_samples = np.empty(len(draws), dtype=np.float64)
    for index, draw in enumerate(draws):
        y = target[draw]
        baseline_draw = baseline[draw]
        augmented_draw = augmented[draw]
        mse_samples[index] = np.mean(np.square(baseline_draw - y)) - np.mean(
            np.square(augmented_draw - y)
        )
        aurc_samples[index] = (
            stage195.risk_metrics(baseline_draw, y)["aurc"]
            - stage195.risk_metrics(augmented_draw, y)["aurc"]
        )
    baseline_metrics = stage195.risk_metrics(baseline, target)
    augmented_metrics = stage195.risk_metrics(augmented, target)
    return {
        "L1_calibrated_risk_mse_gain": summarize_bootstrap(
            mse_samples, baseline_metrics["mse"] - augmented_metrics["mse"]
        ),
        "L2_risk_coverage_aurc_reduction": summarize_bootstrap(
            aurc_samples, baseline_metrics["aurc"] - augmented_metrics["aurc"]
        ),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    total = len(ordered)
    running = 0.0
    result: dict[str, float] = {}
    for position, name in enumerate(ordered):
        running = max(running, min(1.0, (total - position) * p_values[name]))
        result[name] = running
    return result


def binary_auc(score: np.ndarray, label: np.ndarray) -> float | None:
    positives = int(np.sum(label))
    negatives = len(label) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score), dtype=np.float64)
    position = 0
    while position < len(score):
        end = position + 1
        while end < len(score) and score[order[end]] == score[order[position]]:
            end += 1
        ranks[order[position:end]] = 0.5 * (position + 1 + end)
        position = end
    positive_rank_sum = float(np.sum(ranks[label]))
    return float(
        (positive_rank_sum - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def main() -> None:
    args = parse_args()
    seal_root = resolve(DEFAULT_SEAL)
    seal_path = seal_root / "LOCKBOX_EXECUTION_SEAL.json"
    seal_hash_path = seal_root / "LOCKBOX_EXECUTION_SEAL.sha256"
    seal = read_json(seal_path)
    expected_seal_hash = seal_hash_path.read_text(encoding="utf-8").split()[0]
    source_roots = {
        name: Path(path).resolve() for name, path in seal["source_paths"].items()
    }
    calibration_root = source_roots["calibration"]
    calibration_summary = read_json(calibration_root / "summary.json")
    calibration_contract_path = calibration_root / "FROZEN_CALIBRATION_CONTRACT.json"
    risk_models_path = calibration_root / "FROZEN_COMPLETE_RISK_MODELS.json"
    calibration_contract = read_json(calibration_contract_path)
    risk_models = read_json(risk_models_path)
    data_summary = read_json(source_roots["data"] / "summary.json")
    model_summary = read_json(source_roots["model"] / "summary.json")
    mechanism_summary = read_json(source_roots["mechanism"] / "summary.json")
    closure_summary = read_json(source_roots["closure"] / "summary.json")
    raw_hdf = Path(seal["raw_hdf"]).resolve()
    executor_path = Path(__file__).resolve()
    output = Path(seal["lockbox_output"]).resolve()
    open_marker = Path(seal["open_marker"]).resolve()
    execution = seal.get("execution_parameters", {})
    batch_size = int(execution.get("batch_size", -1))
    cpu_threads = int(execution.get("cpu_threads", -1))
    device_name = str(execution.get("device", ""))
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
    checkpoint_path = (
        source_roots["model"] / "frozen_dynamic_graph_memory_model_train_only.pt"
    )
    graph_path = source_roots["data"] / "graph_contract.npz"
    source_manifest_checks = {
        name: validate_manifest(root) for name, root in source_roots.items()
    }
    source_hash_checks = {
        name: bool(
            sha256_file(root / "summary.json")
            == seal["source_summary_sha256"][name]
            and sha256_file(root / "output_sha256_manifest.json")
            == seal["source_output_manifest_sha256"][name]
        )
        for name, root in source_roots.items()
    }
    checks = {
        "seal_status_valid": seal.get("status") == "SEALED_PRE_LOCKBOX_DO_NOT_RETUNE",
        "seal_sha256_valid": sha256_file(seal_path) == expected_seal_hash,
        "seal_manifest_valid": validate_manifest(seal_root)[0],
        "executor_sha256_valid": sha256_file(executor_path)
        == seal["executor_script_sha256"],
        "model_script_sha256_valid": sha256_file(Path(seal["model_script"]))
        == seal["model_script_sha256"],
        "risk_script_sha256_valid": sha256_file(Path(seal["risk_script"]))
        == seal["risk_script_sha256"],
        "model_checkpoint_sha256_valid": sha256_file(checkpoint_path)
        == seal["model_checkpoint_sha256"],
        "graph_contract_sha256_valid": sha256_file(graph_path)
        == seal["graph_contract_sha256"],
        "all_source_manifests_valid": all(
            value[0] for value in source_manifest_checks.values()
        ),
        "all_source_summary_and_manifest_hashes_valid": all(
            source_hash_checks.values()
        ),
        "calibration_protocol_sha256_valid": sha256_file(
            calibration_root / "FROZEN_LOCKBOX_PROTOCOL.json"
        )
        == seal["calibration_protocol_sha256"],
        "calibration_contract_sha256_valid": sha256_file(
            calibration_contract_path
        )
        == seal["calibration_contract_sha256"],
        "complete_risk_models_sha256_valid": sha256_file(risk_models_path)
        == seal["complete_risk_models_sha256"],
        "calibration_decision_valid": calibration_summary.get("decision")
        == "FROZEN_PEMS_BAY_FIELD_RISK_CALIBRATION_DO_NOT_RETUNE",
        "raw_hdf_sha256_valid": sha256_file(raw_hdf) == seal["raw_hdf_sha256"],
        "primary_family_matches_executor": seal.get("primary_family")
        == EXPECTED_PRIMARY_FAMILY,
        "statistics_match_executor": seal.get("statistics") == EXPECTED_STATISTICS,
        "execution_parameters_match_executor": execution
        == EXPECTED_EXECUTION_PARAMETERS,
        "open_marker_absent": not open_marker.exists(),
        "lockbox_output_absent": not output.exists(),
        "lockbox_not_read_by_sealer": not any(seal["data_access"].values()),
    }
    preflight = {
        "created_utc": utc_now(),
        "status": "PREFLIGHT_PASS" if all(checks.values()) else "PREFLIGHT_BLOCKED",
        "checks": checks,
        "source_manifest_errors": {
            name: value[1] for name, value in source_manifest_checks.items()
        },
        "source_hash_checks": source_hash_checks,
        "expected_lockbox_rows": seal["expected_lockbox_rows"],
        "executor_sha256": sha256_file(executor_path),
        "seal_sha256": sha256_file(seal_path),
        "lockbox_signal_read": False,
        "lockbox_performance_read": False,
    }
    print(json.dumps(preflight, indent=2, sort_keys=True))
    if preflight["status"] != "PREFLIGHT_PASS":
        raise RuntimeError("Lockbox execution preflight did not pass")
    if args.preflight_only:
        return

    output.mkdir(parents=True, exist_ok=False)
    marker = {
        "opened_utc": utc_now(),
        "status": "PEMS_BAY_LOCKBOX_OPENED_ONCE",
        "executor_sha256": sha256_file(executor_path),
        "seal_sha256": sha256_file(seal_path),
        "lockbox_output": str(output),
        "no_overwrite_or_rerun_path": True,
    }
    write_json_exclusive(open_marker, marker)
    write_json_exclusive(output / "LOCKBOX_OPEN_MARKER.json", marker)

    try:
        stage195 = load_external(
            Path(seal["risk_script"]), "pems_stage_195_frozen_for_lockbox"
        )
        model_module = load_external(
            Path(seal["model_script"]), "pems_stage_191_frozen_for_lockbox"
        )
        device = select_device(device_name)
        checkpoint = load_checkpoint(checkpoint_path, device)
        architecture = checkpoint["architecture"]
        mean = checkpoint["sensor_mean"].detach().cpu().numpy().astype(np.float32)
        scale = checkpoint["sensor_scale"].detach().cpu().numpy().astype(np.float32)
        history = int(model_summary["model"]["history_steps"])
        horizon = int(model_summary["model"]["prediction_horizon_steps"])
        graph = np.load(
            graph_path, allow_pickle=False
        )
        adjacency = np.asarray(graph["adjacency"], dtype=np.float32)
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

        lockbox_role = role_row(data_summary, "lockbox")
        anchor_stride = int(mechanism_summary["anchor_stride"])
        anchors = np.arange(
            int(lockbox_role["usable_source_index_start_inclusive"]),
            int(lockbox_role["usable_source_index_end_exclusive"]),
            anchor_stride,
            dtype=np.int64,
        )
        if len(anchors) != int(seal["expected_lockbox_anchors"]):
            raise RuntimeError("Lockbox anchor count differs from seal")
        expected_shape = tuple(
            int(value) for value in data_summary["hdf_inventory"]["value_shape"]
        )
        raw, raw_start, access = stage195.load_role_signal(
            raw_hdf,
            str(data_summary["hdf_inventory"]["hdf_group"]),
            expected_shape,
            lockbox_role,
            int(anchors[-1]),
            horizon,
        )
        all_histories = stage195.normalized_histories(
            raw, raw_start, anchors, history, mean, scale
        )
        forecast_parts: list[np.ndarray] = []
        state_parts: list[np.ndarray] = []
        weight_parts: list[np.ndarray] = []
        for start in range(0, len(anchors), batch_size):
            history_tensor = torch.from_numpy(
                all_histories[start : start + batch_size]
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
        z_parts: list[np.ndarray] = []
        q_parts: list[np.ndarray] = []
        pair_rows = len(anchors) - 1
        for start in range(0, pair_rows, batch_size):
            end = min(pair_rows, start + batch_size)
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
            source_roots["closure"] / "FROZEN_EQUIVARIANT_MATRIX_FIELD.npz",
            allow_pickle=False,
        )
        ambient = np.load(
            source_roots["closure"] / "FROZEN_AMBIENT_FIELD_CONTROL.npz",
            allow_pickle=False,
        )
        selected_order = int(closure_summary["selected_order"])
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
        if len(observed) != int(seal["expected_lockbox_rows"]):
            raise RuntimeError("Lockbox risk-row count differs from seal")

        baseline_spec = risk_models["baseline"]
        augmented_spec = risk_models["augmented"]
        baseline_x = np.column_stack(
            [features[name] for name in baseline_spec["features"]]
        )
        augmented_x = np.column_stack(
            [features[name] for name in augmented_spec["features"]]
        )
        baseline_raw = stage195.predict_ridge(
            deserialize_ridge(baseline_spec), baseline_x
        )
        augmented_raw = stage195.predict_ridge(
            deserialize_ridge(augmented_spec), augmented_x
        )
        baseline = apply_affine(calibration_contract["baseline_affine"], baseline_raw)
        augmented = apply_affine(
            calibration_contract["augmented_affine"], augmented_raw
        )
        baseline_metrics = stage195.risk_metrics(baseline, observed)
        augmented_metrics = stage195.risk_metrics(augmented, observed)
        statistics = seal["statistics"]
        draws = moving_block_draws(
            len(observed),
            int(statistics["block_length"]),
            int(statistics["bootstrap_replicates"]),
            int(statistics["bootstrap_seed"]),
        )
        bootstrap = bootstrap_primary(
            stage195, baseline, augmented, observed, draws
        )
        adjusted = holm_adjust(
            {name: value["p_one_sided"] for name, value in bootstrap.items()}
        )
        for name, value in adjusted.items():
            bootstrap[name]["holm_p"] = value
        alpha = float(statistics["family_alpha"])
        primary_checks = {
            name: bool(
                value["point"] > 0.0
                and value["ci_lower_95"] > 0.0
                and value["holm_p"] < alpha
            )
            for name, value in bootstrap.items()
        }

        baseline_upper = baseline + float(
            calibration_contract["baseline_conformal"]["upper_residual"]
        )
        augmented_upper = augmented + float(
            calibration_contract["augmented_conformal"]["upper_residual"]
        )
        conformal = {
            "target_coverage": float(
                calibration_contract["augmented_conformal"]["coverage_target"]
            ),
            "baseline_empirical_coverage": float(np.mean(observed <= baseline_upper)),
            "augmented_empirical_coverage": float(np.mean(observed <= augmented_upper)),
            "baseline_mean_upper_slack": float(np.mean(baseline_upper - observed)),
            "augmented_mean_upper_slack": float(np.mean(augmented_upper - observed)),
        }
        threshold_metrics: dict[str, Any] = {}
        for name, threshold in calibration_contract["score_thresholds"].items():
            accepted = augmented <= float(threshold)
            threshold_metrics[name] = {
                "threshold": float(threshold),
                "accepted": int(np.sum(accepted)),
                "empirical_coverage": float(np.mean(accepted)),
                "accepted_risk": (
                    float(np.mean(observed[accepted]))
                    if np.any(accepted)
                    else None
                ),
            }
        severe = observed >= float(
            calibration_contract["severe_future_raw_mae_threshold"]
        )
        severe_metrics = {
            "threshold": float(
                calibration_contract["severe_future_raw_mae_threshold"]
            ),
            "positive_rows": int(np.sum(severe)),
            "positive_fraction": float(np.mean(severe)),
            "baseline_auc": binary_auc(baseline, severe),
            "augmented_auc": binary_auc(augmented, severe),
        }
        timing_checks = {
            "field_residual_mature_before_forecast_target": bool(
                np.all(field_source < risk_anchors)
                and np.all(risk_anchors - field_source == horizon)
            ),
            "forecast_targets_within_lockbox_role": bool(
                int(risk_anchors[-1] + horizon)
                <= int(lockbox_role["nominal_index_end_exclusive"])
            ),
            "risk_rows_nonoverlapping": bool(
                np.all(np.diff(risk_anchors) >= horizon)
            ),
        }
        signal_access_checks = {
            "only_lockbox_role_read": access.get("role") == "lockbox",
            "read_starts_at_lockbox_nominal_start": int(
                access.get("global_start_inclusive", -1)
            )
            == int(lockbox_role["nominal_index_start_inclusive"]),
            "read_ends_at_last_required_target": int(
                access.get("global_end_exclusive", -1)
            )
            == int(risk_anchors[-1] + horizon),
            "read_does_not_cross_lockbox_boundary": int(
                access.get("global_end_exclusive", -1)
            )
            <= int(lockbox_role["nominal_index_end_exclusive"]),
        }
        hard_checks = {
            "preflight_passed_before_lockbox_open": True,
            "seal_open_marker_created": open_marker.is_file(),
            "output_open_marker_created": (
                output / "LOCKBOX_OPEN_MARKER.json"
            ).is_file(),
            "exact_sealed_output_path_used": str(output) == seal["lockbox_output"],
            "expected_anchor_and_risk_rows_reproduced": bool(
                len(anchors) == int(seal["expected_lockbox_anchors"])
                and len(observed) == int(seal["expected_lockbox_rows"])
            ),
            "frozen_models_and_calibration_used": True,
            "no_model_selection_or_recalibration": True,
            "all_timing_checks_passed": all(timing_checks.values()),
            "only_authorized_lockbox_signal_read": all(
                signal_access_checks.values()
            ),
            "all_features_losses_predictions_finite": bool(
                all(np.isfinite(value).all() for value in features.values())
                and all(np.isfinite(value).all() for value in losses.values())
                and np.isfinite(baseline).all()
                and np.isfinite(augmented).all()
            ),
            "all_primary_metrics_finite": bool(
                all(
                    np.isfinite(float(value))
                    for metrics in (baseline_metrics, augmented_metrics)
                    for value in metrics.values()
                    if isinstance(value, (int, float))
                )
            ),
            "all_bootstrap_outputs_finite": bool(
                all(
                    np.isfinite(float(number))
                    for value in bootstrap.values()
                    for number in value.values()
                )
            ),
        }
        if not all(hard_checks.values()):
            decision = "BLOCKED_PEMS_BAY_FIELD_RISK_LOCKBOX_TECHNICAL_AUDIT"
        elif all(primary_checks.values()):
            decision = "CONFIRMED_PEMS_BAY_STRUCTURAL_FIELD_RISK_LOCKBOX"
        else:
            decision = "BOUNDARY_PEMS_BAY_STRUCTURAL_FIELD_RISK_LOCKBOX_NOT_CONFIRMED"

        rows: list[dict[str, Any]] = []
        for index, anchor in enumerate(risk_anchors):
            rows.append(
                {
                    "row_index": index,
                    "risk_source_index": int(anchor),
                    "forecast_target_start_inclusive": int(anchor),
                    "forecast_target_end_exclusive": int(anchor + horizon),
                    "future_raw_mae": float(observed[index]),
                    "baseline_calibrated_risk": float(baseline[index]),
                    "augmented_calibrated_risk": float(augmented[index]),
                    "baseline_upper_risk": float(baseline_upper[index]),
                    "augmented_upper_risk": float(augmented_upper[index]),
                    "severe_failure": bool(severe[index]),
                    **{name: float(value[index]) for name, value in features.items()},
                }
            )
        write_csv(output / "lockbox_risk_rows.csv", rows)
        summary = {
            "created_utc": utc_now(),
            "opened_utc": marker["opened_utc"],
            "decision": decision,
            "scope": (
                "one-time sealed PEMS-BAY natural lockbox; no retuning, "
                "recalibration, overwrite, or rerun"
            ),
            "lockbox_anchors": int(len(anchors)),
            "lockbox_risk_rows": int(len(observed)),
            "forecast_horizon_steps": horizon,
            "baseline_metrics": baseline_metrics,
            "augmented_metrics": augmented_metrics,
            "primary_bootstrap": bootstrap,
            "primary_checks": primary_checks,
            "conformal": conformal,
            "fixed_threshold_metrics": threshold_metrics,
            "severe_failure_metrics": severe_metrics,
            "timing_checks": timing_checks,
            "signal_access_checks": signal_access_checks,
            "hard_checks": hard_checks,
            "signal_access": {
                "lockbox": access,
                "lockbox_signal_read": True,
                "lockbox_performance_read": True,
            },
            "statistics": statistics,
            "execution_parameters": execution,
            "claim_boundary": (
                "This confirms or rejects the predeclared natural PEMS-BAY risk "
                "claims only. It is not a deployment guarantee and does not show "
                "that ROUTECERT changes the traffic forecaster's point accuracy."
            ),
            "limitations": [
                "The conformal upper residual is a frozen empirical time-series "
                "diagnostic; no exchangeability-based finite-sample guarantee is "
                "claimed for the dependent stream.",
                "Calibration performance was descriptive and was not used to "
                "cancel, alter, or select the lockbox claim family.",
            ],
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
                "executor_sha256": sha256_file(executor_path),
                "seal_sha256": sha256_file(seal_path),
                "checkpoint_sha256": sha256_file(checkpoint_path),
            },
        )
        paper_snapshot = {
            "decision": decision,
            "rows": int(len(observed)),
            "baseline_mse": baseline_metrics["mse"],
            "augmented_mse": augmented_metrics["mse"],
            "mse_gain": bootstrap["L1_calibrated_risk_mse_gain"]["point"],
            "mse_gain_ci_95": [
                bootstrap["L1_calibrated_risk_mse_gain"]["ci_lower_95"],
                bootstrap["L1_calibrated_risk_mse_gain"]["ci_upper_95"],
            ],
            "baseline_aurc": baseline_metrics["aurc"],
            "augmented_aurc": augmented_metrics["aurc"],
            "aurc_reduction": bootstrap["L2_risk_coverage_aurc_reduction"]["point"],
            "aurc_reduction_ci_95": [
                bootstrap["L2_risk_coverage_aurc_reduction"]["ci_lower_95"],
                bootstrap["L2_risk_coverage_aurc_reduction"]["ci_upper_95"],
            ],
            "primary_checks": primary_checks,
        }
        write_json(output / "paper_evidence_snapshot.json", paper_snapshot)
        status = f"""# PEMS-BAY sealed field-risk lockbox v1

Opened at: {marker['opened_utc']}
Completed at: {summary['created_utc']}

Decision: **{decision}**

- Lockbox risk rows: {len(observed)}
- Baseline MSE: {baseline_metrics['mse']:.12g}
- Augmented MSE: {augmented_metrics['mse']:.12g}
- L1 MSE gain: {bootstrap['L1_calibrated_risk_mse_gain']['point']:.12g}
- Baseline AURC: {baseline_metrics['aurc']:.12g}
- Augmented AURC: {augmented_metrics['aurc']:.12g}
- L2 AURC reduction: {bootstrap['L2_risk_coverage_aurc_reduction']['point']:.12g}
- L1 confirmed: {primary_checks['L1_calibrated_risk_mse_gain']}
- L2 confirmed: {primary_checks['L2_risk_coverage_aurc_reduction']}
- Augmented 95% UCB empirical coverage: {conformal['augmented_empirical_coverage']:.12g}

The lockbox was opened once under the immutable Stage-197 seal. No rerun or
retuning is permitted, regardless of outcome.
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
        (output / "FAILED_AFTER_LOCKBOX_OPEN.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise


if __name__ == "__main__":
    main()
