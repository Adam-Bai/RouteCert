#!/usr/bin/env python3
"""Development-only EEG covariant structural-field predictability gate.

The program reads only safe metadata columns and mechanism tensors from the
existing EEG development/validation contract.  It never reads future loss,
label, test, or lockbox performance columns.  It reconstructs the frozen
posterior response field q_t = M_t^star - M_{t-1} and asks whether its next
non-overlapping value is predictable beyond persistence.

This is a field-dynamics gate, not a natural future-risk evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "results" / "eeg_mechanism_aligned_contract_v1"
DEFAULT_ADAPTER = ROOT / "results" / "eeg_convex_routecert_adapter_v1"
DEFAULT_OUT = ROOT / "results" / "eeg_covariant_field_predictability_v1"
SAFE_COLUMNS = (
    "tensor_index",
    "analysis_scope",
    "patient",
    "recording",
    "run_number",
    "sequence_id",
    "anchor_cache_index",
    "window_index",
    "horizon_windows",
    "relative_recording_position",
    "development_role",
    "operator_type",
    "state_type",
)
RIDGE_GRID = (0.0, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0, 100.0)
GRAPH_ORDERS = (0, 1, 2)
EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit a development-only EEG structural-field dynamics gate using "
            "safe mechanism tensors and no future-risk labels."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--adapter-root", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--inner-fit-fraction", type=float, default=0.80)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260722)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected_path(path: Path, label: str) -> None:
    lowered = [part.lower() for part in path.parts]
    if any(part in {"test", "testing", "lockbox"} for part in lowered):
        raise RuntimeError(f"Refusing protected {label}: {path}")
    name = path.name.lower()
    if name.startswith("test_") or "lockbox" in name or "test_predictions" in name:
        raise RuntimeError(f"Refusing protected {label}: {path}")


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def configure_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("eeg_covariant_field_predictability_v1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def reconstruct_fields(
    tensors: dict[str, np.ndarray],
    lam: float,
    nu: float,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(tensors["M_prev"])
    responses: list[np.ndarray] = []
    forces: list[np.ndarray] = []
    for index in range(rows):
        m_prev = np.asarray(tensors["M_prev"][index], dtype=np.float64)
        u_current = np.asarray(tensors["U_current_reset"][index], dtype=np.float64)
        l_previous = np.asarray(tensors["L_prev"][index], dtype=np.float64)
        l_current = np.asarray(tensors["L_current"][index], dtype=np.float64)
        target = l_previous @ m_prev
        omega = l_current @ m_prev - target
        force = nu * l_current.T @ omega
        nodes = l_current.shape[0]
        hessian = (1.0 + lam) * np.eye(nodes) + nu * l_current.T @ l_current
        rhs = u_current + lam * m_prev + nu * l_current.T @ target
        star = np.linalg.solve(hessian, rhs)
        responses.append(star - m_prev)
        forces.append(force)
    return (
        np.stack(responses, axis=0),
        np.stack(forces, axis=0),
    )


def make_transitions(contract: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = [
        "patient",
        "recording",
        "run_number",
        "sequence_id",
        "horizon_windows",
    ]
    for keys, group in contract.groupby(group_columns, sort=True):
        group = group.sort_values("anchor_cache_index", kind="mergesort")
        records = group.to_dict(orient="records")
        for source, target in zip(records[:-1], records[1:]):
            horizon = int(source["horizon_windows"])
            gap = int(target["anchor_cache_index"] - source["anchor_cache_index"])
            if gap != horizon:
                continue
            if str(source["development_role"]) != str(target["development_role"]):
                continue
            patient, recording, run_number, sequence_id, horizon_windows = keys
            rows.append(
                {
                    "transition_id": len(rows),
                    "patient": str(patient),
                    "recording": str(recording),
                    "run_number": int(run_number),
                    "sequence_id": str(sequence_id),
                    "horizon_windows": int(horizon_windows),
                    "development_role": str(source["development_role"]),
                    "source_tensor_index": int(source["tensor_index"]),
                    "target_tensor_index": int(target["tensor_index"]),
                    "source_anchor_cache_index": int(source["anchor_cache_index"]),
                    "target_anchor_cache_index": int(target["anchor_cache_index"]),
                    "source_relative_position": float(source["relative_recording_position"]),
                    "target_relative_position": float(target["relative_recording_position"]),
                }
            )
    return pd.DataFrame(rows)


def transition_key(frame: pd.DataFrame) -> pd.Series:
    return frame["patient"].astype(str) + "|" + frame["recording"].astype(str)


def pair_weights(frame: pd.DataFrame) -> np.ndarray:
    keys = transition_key(frame)
    counts = keys.map(keys.value_counts()).to_numpy(dtype=np.float64)
    weights = 1.0 / np.maximum(counts, 1.0)
    return weights / max(float(weights.mean()), EPS)


def feature_tensor(
    response: np.ndarray,
    force: np.ndarray,
    operator: np.ndarray,
    order: int,
) -> np.ndarray:
    features = [response, force]
    propagated = response
    for _ in range(order):
        propagated = operator @ propagated
        features.append(propagated)
    return np.stack(features, axis=-1)


def fit_graph_model(
    transitions: pd.DataFrame,
    responses: np.ndarray,
    forces: np.ndarray,
    operators: np.ndarray,
    order: int,
    alpha: float,
) -> dict[str, Any]:
    if transitions.empty:
        raise RuntimeError("Cannot fit a field model with no transitions")
    dimension = 2 + order
    gram = np.zeros((dimension, dimension), dtype=np.float64)
    rhs = np.zeros(dimension, dtype=np.float64)
    feature_energy = np.zeros(dimension, dtype=np.float64)
    total_weight = 0.0
    weights = pair_weights(transitions)
    cached: list[tuple[np.ndarray, np.ndarray, float]] = []
    for (_, row), weight in zip(transitions.iterrows(), weights):
        source = int(row["source_tensor_index"])
        target = int(row["target_tensor_index"])
        features = feature_tensor(
            responses[source],
            forces[source],
            operators[source],
            order,
        ).reshape(-1, dimension)
        target_values = responses[target].reshape(-1)
        cached.append((features, target_values, float(weight)))
        feature_energy += weight * np.sum(features**2, axis=0)
        total_weight += weight * len(target_values)
    scale = np.sqrt(feature_energy / max(total_weight, EPS))
    scale = np.maximum(scale, 1.0e-10)
    for features, target_values, weight in cached:
        standardized = features / scale[None, :]
        gram += weight * standardized.T @ standardized
        rhs += weight * standardized.T @ target_values
    normalization = max(total_weight, EPS)
    regularized_gram = gram / normalization + alpha * np.eye(dimension)
    regularized_rhs = rhs / normalization
    # A candidate graph/force feature may be identically zero on fit data.
    # The minimum-norm solution is the correct safe fallback at alpha=0.
    coefficient_standardized = np.linalg.lstsq(
        regularized_gram,
        regularized_rhs,
        rcond=None,
    )[0]
    coefficient = coefficient_standardized / scale
    return {
        "order": int(order),
        "alpha": float(alpha),
        "scale": scale,
        "coefficient": coefficient,
    }


def predict_graph_model(
    model: dict[str, Any],
    source_index: int,
    responses: np.ndarray,
    forces: np.ndarray,
    operators: np.ndarray,
) -> np.ndarray:
    features = feature_tensor(
        responses[source_index],
        forces[source_index],
        operators[source_index],
        int(model["order"]),
    )
    return features @ np.asarray(model["coefficient"], dtype=np.float64)


def fit_stable_scalar(
    transitions: pd.DataFrame,
    responses: np.ndarray,
) -> float:
    numerator = 0.0
    denominator = 0.0
    for _, row in transitions.iterrows():
        source = responses[int(row["source_tensor_index"])]
        target = responses[int(row["target_tensor_index"])]
        numerator += float(np.sum(source * target))
        denominator += float(np.sum(source * source))
    coefficient = numerator / max(denominator, EPS)
    return float(np.clip(coefficient, -0.999, 0.999))


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= EPS:
        return float("nan")
    return float(np.sum(left * right) / denominator)


def evaluate_model(
    transitions: pd.DataFrame,
    responses: np.ndarray,
    predictor: Any,
    name: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for _, row in transitions.iterrows():
        source = int(row["source_tensor_index"])
        target = int(row["target_tensor_index"])
        target_field = responses[target]
        prediction = np.asarray(predictor(source), dtype=np.float64)
        squared_error = float(np.sum((prediction - target_field) ** 2))
        target_energy = float(np.sum(target_field**2))
        rows.append(
            {
                "transition_id": int(row["transition_id"]),
                "patient": str(row["patient"]),
                "recording": str(row["recording"]),
                "horizon_windows": int(row["horizon_windows"]),
                "development_role": str(row["development_role"]),
                "model": name,
                "squared_error": squared_error,
                "target_energy": target_energy,
                "normalized_mse": squared_error / max(target_energy, EPS),
                "prediction_target_cosine": cosine(prediction, target_field),
            }
        )
    frame = pd.DataFrame(rows)
    recording = (
        frame.groupby(["patient", "recording"], sort=True)
        .agg(
            squared_error=("squared_error", "sum"),
            target_energy=("target_energy", "sum"),
            cosine=("prediction_target_cosine", "mean"),
            transitions=("transition_id", "size"),
        )
        .reset_index()
    )
    recording["normalized_mse"] = recording["squared_error"] / np.maximum(
        recording["target_energy"], EPS
    )
    metrics = {
        "model": name,
        "transitions": int(len(frame)),
        "recordings": int(len(recording)),
        "pooled_normalized_mse": float(frame["squared_error"].sum() / max(frame["target_energy"].sum(), EPS)),
        "macro_recording_normalized_mse": float(recording["normalized_mse"].mean()),
        "macro_recording_cosine": float(recording["cosine"].mean()),
    }
    return metrics, recording


def model_to_json(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "order": int(model["order"]),
        "alpha": float(model["alpha"]),
        "scale": np.asarray(model["scale"]).tolist(),
        "coefficient": np.asarray(model["coefficient"]).tolist(),
        "feature_order": ["response", "force"]
        + [f"L_power_{index}_response" for index in range(1, int(model["order"]) + 1)],
    }


def bootstrap_recording_gain(
    persistence: pd.DataFrame,
    selected: pd.DataFrame,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    merged = persistence.merge(
        selected,
        on=["patient", "recording"],
        suffixes=("_persistence", "_selected"),
        validate="one_to_one",
    )
    gains = (
        merged["normalized_mse_persistence"]
        - merged["normalized_mse_selected"]
    ).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        indices = rng.integers(0, len(gains), size=len(gains))
        draws[replicate] = float(gains[indices].mean())
    return {
        "recordings": int(len(gains)),
        "point_macro_gain": float(gains.mean()),
        "positive_recording_fraction": float(np.mean(gains > 0.0)),
        "ci_lower_95": float(np.quantile(draws, 0.025)),
        "ci_upper_95": float(np.quantile(draws, 0.975)),
        "favorable_bootstrap_fraction": float(np.mean(draws > 0.0)),
        "replicates": int(replicates),
        "seed": int(seed),
    }


def main() -> None:
    args = parse_args()
    if not 0.5 <= args.inner_fit_fraction < 1.0:
        raise ValueError("inner-fit-fraction must lie in [0.5, 1)")
    if args.bootstrap_replicates <= 0:
        raise ValueError("bootstrap-replicates must be positive")
    contract_root = resolve(args.contract_root)
    adapter_root = resolve(args.adapter_root)
    output = resolve(args.out_dir)
    for label, path in (
        ("contract root", contract_root),
        ("adapter root", adapter_root),
        ("output", output),
    ):
        refuse_protected_path(path, label)

    contract_path = contract_root / "validation_mechanism_contract.csv"
    tensor_path = contract_root / "mechanism_anchor_tensors.npz"
    adapter_summary_path = adapter_root / "summary.json"
    for path in (contract_path, tensor_path, adapter_summary_path):
        if not path.exists():
            raise FileNotFoundError(path)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    logger = configure_logger(output / "run.log")
    logger.info("Read safe metadata columns only: %s", list(SAFE_COLUMNS))

    contract = pd.read_csv(contract_path, usecols=list(SAFE_COLUMNS))
    contract = contract.sort_values("tensor_index", kind="mergesort").reset_index(drop=True)
    if not contract["analysis_scope"].eq("development_validation_only").all():
        raise RuntimeError("Contract contains a non-development analysis scope")
    forbidden_roles = {"test", "testing", "lockbox", "protected"}
    roles = set(contract["development_role"].astype(str).str.lower().unique())
    if roles & forbidden_roles:
        raise RuntimeError(f"Protected role found in contract: {sorted(roles & forbidden_roles)}")
    adapter_summary = read_json(adapter_summary_path)
    if "test" in str(adapter_summary.get("scope", "")).lower() and "no test" not in str(adapter_summary.get("scope", "")).lower():
        raise RuntimeError("Adapter summary does not declare a safe development scope")
    lam = float(adapter_summary["selected_lambda"])
    nu = float(adapter_summary["selected_nu"])
    logger.info("Frozen adapter parameters: lambda=%g nu=%g", lam, nu)

    with np.load(tensor_path, allow_pickle=False) as archive:
        required = {"M_prev", "U_current_reset", "L_prev", "L_current"}
        if not required.issubset(archive.files):
            raise KeyError(f"Missing tensor keys: {sorted(required - set(archive.files))}")
        tensors = {
            name: np.asarray(archive[name], dtype=np.float64)
            for name in required
        }
    if any(len(value) != len(contract) for value in tensors.values()):
        raise RuntimeError("Tensor rows do not align with safe metadata")
    responses, forces = reconstruct_fields(tensors, lam, nu)
    operators = tensors["L_current"]
    transitions = make_transitions(contract)
    if transitions.empty:
        raise RuntimeError("No legal within-role non-overlapping transitions")
    transitions["source_response_norm"] = [
        float(np.linalg.norm(responses[index]))
        for index in transitions["source_tensor_index"]
    ]
    transitions["target_response_norm"] = [
        float(np.linalg.norm(responses[index]))
        for index in transitions["target_tensor_index"]
    ]
    transitions["true_field_cosine"] = [
        cosine(responses[source], responses[target])
        for source, target in zip(
            transitions["source_tensor_index"],
            transitions["target_tensor_index"],
        )
    ]
    logger.info(
        "Transitions: total=%d by role=%s",
        len(transitions),
        transitions["development_role"].value_counts().to_dict(),
    )

    fit = transitions.loc[transitions["development_role"].eq("adapter_fit")].copy()
    validation = transitions.loc[
        transitions["development_role"].eq("adapter_validation")
    ].copy()
    calibration = transitions.loc[
        transitions["development_role"].eq("adapter_calibration")
    ].copy()
    if fit.empty or validation.empty:
        raise RuntimeError("Fit and validation transitions are required")

    inner_train_rows: list[pd.DataFrame] = []
    inner_validation_rows: list[pd.DataFrame] = []
    group_columns = ["patient", "recording", "run_number", "sequence_id", "horizon_windows"]
    for _, group in fit.groupby(group_columns, sort=True):
        group = group.sort_values("source_anchor_cache_index", kind="mergesort")
        cut = max(1, min(len(group) - 1, int(math.floor(args.inner_fit_fraction * len(group)))))
        if len(group) < 2:
            inner_train_rows.append(group)
        else:
            inner_train_rows.append(group.iloc[:cut])
            inner_validation_rows.append(group.iloc[cut:])
    inner_train = pd.concat(inner_train_rows, ignore_index=True)
    inner_validation = pd.concat(inner_validation_rows, ignore_index=True)
    if inner_validation.empty:
        raise RuntimeError("No chronological inner-fit validation transitions")

    tuning_rows: list[dict[str, Any]] = []
    for order in GRAPH_ORDERS:
        for alpha in RIDGE_GRID:
            model = fit_graph_model(
                inner_train,
                responses,
                forces,
                operators,
                order,
                alpha,
            )
            metrics, _ = evaluate_model(
                inner_validation,
                responses,
                lambda source, current=model: predict_graph_model(
                    current,
                    source,
                    responses,
                    forces,
                    operators,
                ),
                "candidate",
            )
            tuning_rows.append(
                {
                    "order": order,
                    "alpha": alpha,
                    **metrics,
                }
            )
    tuning = pd.DataFrame(tuning_rows).sort_values(
        ["macro_recording_normalized_mse", "order", "alpha"],
        kind="mergesort",
    )
    selected_order = int(tuning.iloc[0]["order"])
    selected_alpha = float(tuning.iloc[0]["alpha"])
    selected_model = fit_graph_model(
        fit,
        responses,
        forces,
        operators,
        selected_order,
        selected_alpha,
    )
    scalar = fit_stable_scalar(fit, responses)
    logger.info(
        "Selected graph field model: order=%d alpha=%g; stable scalar=%g",
        selected_order,
        selected_alpha,
        scalar,
    )

    predictors = {
        "zero": lambda source: np.zeros_like(responses[source]),
        "persistence": lambda source: responses[source],
        "stable_scalar": lambda source: scalar * responses[source],
        "selected_graph_field": lambda source: predict_graph_model(
            selected_model,
            source,
            responses,
            forces,
            operators,
        ),
    }
    validation_metrics: list[dict[str, Any]] = []
    recording_results: dict[str, pd.DataFrame] = {}
    for name, predictor in predictors.items():
        metrics, recording = evaluate_model(validation, responses, predictor, name)
        validation_metrics.append(metrics)
        recording_results[name] = recording
    validation_frame = pd.DataFrame(validation_metrics)
    persistence_metrics = next(
        row for row in validation_metrics if row["model"] == "persistence"
    )
    selected_metrics = next(
        row for row in validation_metrics if row["model"] == "selected_graph_field"
    )
    pooled_gain = (
        float(persistence_metrics["pooled_normalized_mse"])
        - float(selected_metrics["pooled_normalized_mse"])
    )
    macro_gain = (
        float(persistence_metrics["macro_recording_normalized_mse"])
        - float(selected_metrics["macro_recording_normalized_mse"])
    )
    bootstrap = bootstrap_recording_gain(
        recording_results["persistence"],
        recording_results["selected_graph_field"],
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    point_gate = bool(
        pooled_gain > 0.0
        and macro_gain > 0.0
        and bootstrap["positive_recording_fraction"] >= 0.60
    )
    block_stable = bool(bootstrap["ci_lower_95"] > 0.0)
    if point_gate and block_stable:
        decision = "GO_EEG_FIELD_PREDICTABLE_DEVELOPMENT_ONLY"
    elif point_gate:
        decision = "BOUNDARY_EEG_FIELD_POINT_GAIN_NOT_BLOCK_STABLE"
    else:
        decision = "BOUNDARY_EEG_FIELD_NOT_PREDICTABLE"

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "EEG mechanism-field development/validation predictability only; "
            "safe metadata and tensors read, no future-loss column, test, or "
            "lockbox performance read"
        ),
        "decision": decision,
        "field_definition": "q_t = frozen convex posterior M_star - M_prev",
        "frozen_lambda": lam,
        "frozen_nu": nu,
        "transport": "stable Core18 identity within recording/run",
        "transitions": int(len(transitions)),
        "role_transition_counts": {
            str(key): int(value)
            for key, value in transitions["development_role"].value_counts().items()
        },
        "selected_graph_order": selected_order,
        "selected_alpha": selected_alpha,
        "selected_on": "chronological tail of adapter_fit transitions only",
        "stable_scalar": scalar,
        "validation_metrics": validation_metrics,
        "selected_gain_over_persistence": {
            "pooled_normalized_mse": pooled_gain,
            "macro_recording_normalized_mse": macro_gain,
        },
        "field_coherence_diagnostic": {
            "validation_true_field_cosine_median": float(validation["true_field_cosine"].median()),
            "validation_true_field_cosine_positive_fraction": float(
                np.mean(validation["true_field_cosine"] > 0.0)
            ),
        },
        "recording_bootstrap": bootstrap,
        "hard_checks": {
            "development_scope_only": True,
            "safe_metadata_columns_only": True,
            "future_loss_columns_not_read": True,
            "test_or_lockbox_performance_not_read": True,
            "frozen_adapter_parameters_used": True,
            "legal_nonoverlapping_within_run_transitions_only": True,
            "model_selected_inner_fit_only": True,
            "calibration_performance_not_evaluated": True,
        },
        "empirical_checks": {
            "pooled_gain_over_persistence_positive": pooled_gain > 0.0,
            "macro_gain_over_persistence_positive": macro_gain > 0.0,
            "positive_recording_fraction_at_least_0_60": bootstrap[
                "positive_recording_fraction"
            ]
            >= 0.60,
            "recording_bootstrap_ci_lower_positive": block_stable,
        },
        "claim_boundary": (
            "This gate tests whether the mathematically defined structural "
            "response field has learnable temporal dynamics. It does not test "
            "future clinical risk and cannot revise the opened EEG V1 result."
        ),
    }

    transitions.to_csv(output / "field_transition_manifest.csv", index=False)
    tuning.to_csv(output / "inner_fit_model_tuning.csv", index=False)
    validation_frame.to_csv(output / "validation_model_metrics.csv", index=False)
    recording_frames = []
    for name, frame in recording_results.items():
        copy = frame.copy()
        copy.insert(0, "model", name)
        recording_frames.append(copy)
    pd.concat(recording_frames, ignore_index=True).to_csv(
        output / "validation_recording_metrics.csv",
        index=False,
    )
    write_json(output / "selected_field_model.json", model_to_json(selected_model))
    write_json(output / "summary.json", summary)
    write_json(
        output / "config.json",
        {
            "safe_columns": list(SAFE_COLUMNS),
            "ridge_grid": list(RIDGE_GRID),
            "graph_orders": list(GRAPH_ORDERS),
            "inner_fit_fraction": args.inner_fit_fraction,
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.bootstrap_seed,
        },
    )
    write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "cwd": os.getcwd(),
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    source_manifest = {
        "contract_metadata": sha256_file(contract_path),
        "mechanism_tensors": sha256_file(tensor_path),
        "adapter_summary": sha256_file(adapter_summary_path),
    }
    write_json(output / "source_sha256.json", source_manifest)
    status = f"""# EEG covariant field predictability v1

Created at: {summary['created_utc']}

Decision: **{decision}**

Data boundary: safe development/validation metadata and mechanism tensors only.
No future-loss CSV column, opened EEG test replay, or lockbox performance was read.

- Transitions: {len(transitions)}
- Selected graph order: {selected_order}
- Selected alpha: {selected_alpha:.12g}
- Stable scalar coefficient: {scalar:.12g}
- Pooled normalized-MSE gain over persistence: {pooled_gain:.12g}
- Macro-recording normalized-MSE gain over persistence: {macro_gain:.12g}
- Recording bootstrap 95% CI: [{bootstrap['ci_lower_95']:.12g}, {bootstrap['ci_upper_95']:.12g}]
- Positive recording fraction: {bootstrap['positive_recording_fraction']:.12g}

This is a field-predictability gate, not a natural clinical-risk result. The
opened EEG V1 boundary remains unchanged and cannot be retuned.
"""
    (output / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    logger.info("Decision=%s pooled_gain=%.6g macro_gain=%.6g", decision, pooled_gain, macro_gain)
    manifest: dict[str, str] = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            manifest[path.name] = sha256_file(path)
    write_json(output / "output_sha256_manifest.json", manifest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
