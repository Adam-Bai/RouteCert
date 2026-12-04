#!/usr/bin/env python3
"""Audit whether the frozen EEG graph field is dynamically observable.

The graph-field closure is frozen by stage 185 before this program examines two
new mechanism endpoints:

* the next frozen retrieve hidden-state update; and
* the next frozen retrieve-logit update.

Hidden-state observability is tested directly in the model's 18x64 node-memory
space.  Logit observability is tested through one shared, permutation-invariant
probe fitted only on ``adapter_fit``.  The probe uses no EEG label or future
loss; it predicts the frozen model's own logit displacement from a field.

This is a model-mechanism audit, not a clinical-risk evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "results" / "eeg_mechanism_aligned_contract_v1"
DEFAULT_FIELD_ROOT = ROOT / "results" / "eeg_covariant_field_predictability_v1"
DEFAULT_CLOSURE_ROOT = ROOT / "results" / "eeg_graph_field_grid_closure_v1"
DEFAULT_FIELD_SCRIPT = ROOT / "implementation" / "183_fit_eeg_covariant_field_predictability_v1.py"
DEFAULT_OUT = ROOT / "results" / "eeg_field_dynamic_observability_v1"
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
    "historical_retrieve_probability",
    "current_retrieve_probability",
)
RIDGE_GRID = (0.0, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0, 100.0, 1.0e4)
SOURCE_FIELD_GO = "GO_EEG_FIELD_PREDICTABLE_DEVELOPMENT_ONLY"
SOURCE_CLOSURE_GO = "GO_EEG_GRAPH_FIELD_GRID_CLOSED_DEVELOPMENT_ONLY"
EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Test hidden-state and logit observability of the frozen EEG "
            "graph-field closure without labels or future loss."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--field-root", type=Path, default=DEFAULT_FIELD_ROOT)
    parser.add_argument("--closure-root", type=Path, default=DEFAULT_CLOSURE_ROOT)
    parser.add_argument("--field-script", type=Path, default=DEFAULT_FIELD_SCRIPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--inner-fit-fraction", type=float, default=0.80)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260722)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected_path(path: Path, label: str) -> None:
    parts = [part.lower() for part in path.parts]
    if any(part in {"test", "testing", "lockbox", "protected"} for part in parts):
        raise RuntimeError(f"Refusing protected {label}: {path}")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def validate_manifest(root: Path) -> tuple[bool, list[str]]:
    manifest_path = root / "output_sha256_manifest.json"
    if not manifest_path.exists():
        return False, ["output_sha256_manifest.json missing"]
    manifest = read_json(manifest_path)
    errors: list[str] = []
    for name, expected in manifest.items():
        path = root / str(name)
        if not path.exists():
            errors.append(f"missing: {name}")
        elif sha256_file(path) != str(expected):
            errors.append(f"sha256 mismatch: {name}")
    return not errors, errors


def load_field_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("routecert_field_stage_183_obs", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = (
        "reconstruct_fields",
        "make_transitions",
        "predict_graph_model",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(f"Stage 183 implementation missing: {missing}")
    return module


def configure_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("eeg_field_dynamic_observability_v1")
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


def chronological_inner_split(
    fit: pd.DataFrame,
    fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    groups = [
        "patient",
        "recording",
        "run_number",
        "sequence_id",
        "horizon_windows",
    ]
    for _, group in fit.groupby(groups, sort=True):
        group = group.sort_values("source_anchor_cache_index", kind="mergesort")
        if len(group) < 2:
            train_parts.append(group)
            continue
        cut = max(1, min(len(group) - 1, int(math.floor(fraction * len(group)))))
        train_parts.append(group.iloc[:cut])
        validation_parts.append(group.iloc[cut:])
    if not train_parts or not validation_parts:
        raise RuntimeError("Empty chronological inner-fit split")
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(validation_parts, ignore_index=True),
    )


def logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(np.asarray(probability, dtype=np.float64), 1.0e-6, 1 - 1.0e-6)
    return np.log(probability) - np.log1p(-probability)


def invariant_field_features(field: np.ndarray) -> np.ndarray:
    """Permutation-invariant, channel-wise summaries of an 18xd node field."""
    field = np.asarray(field, dtype=np.float64)
    if field.ndim != 2:
        raise ValueError(f"Expected node-by-channel field, got {field.shape}")
    return np.concatenate(
        [
            np.mean(field, axis=0),
            np.mean(np.abs(field), axis=0),
            np.sqrt(np.mean(np.square(field), axis=0) + EPS),
        ]
    )


def fit_ridge_probe(
    fields: list[np.ndarray],
    targets: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    design = np.stack([invariant_field_features(field) for field in fields], axis=0)
    target = np.asarray(targets, dtype=np.float64)
    mean = design.mean(axis=0)
    scale = design.std(axis=0)
    scale = np.maximum(scale, 1.0e-8)
    standardized = (design - mean[None, :]) / scale[None, :]
    target_mean = float(target.mean())
    centered = target - target_mean
    gram = standardized.T @ standardized / max(len(standardized), 1)
    rhs = standardized.T @ centered / max(len(standardized), 1)
    coefficient = np.linalg.lstsq(
        gram + alpha * np.eye(gram.shape[0]), rhs, rcond=None
    )[0]
    return {
        "alpha": float(alpha),
        "feature_mean": mean,
        "feature_scale": scale,
        "target_mean": target_mean,
        "coefficient": coefficient,
    }


def predict_probe(model: dict[str, Any], field: np.ndarray) -> float:
    features = invariant_field_features(field)
    standardized = (
        features - np.asarray(model["feature_mean"], dtype=np.float64)
    ) / np.asarray(model["feature_scale"], dtype=np.float64)
    return float(
        model["target_mean"]
        + standardized @ np.asarray(model["coefficient"], dtype=np.float64)
    )


def probe_to_json(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "alpha": float(model["alpha"]),
        "feature_definition": "concat(node_mean, node_mean_abs, node_rms) per channel",
        "feature_mean": np.asarray(model["feature_mean"]).tolist(),
        "feature_scale": np.asarray(model["feature_scale"]).tolist(),
        "target_mean": float(model["target_mean"]),
        "coefficient": np.asarray(model["coefficient"]).tolist(),
    }


def target_indices(frame: pd.DataFrame) -> np.ndarray:
    return frame["target_tensor_index"].to_numpy(dtype=np.int64)


def tune_probe(
    inner_train: pd.DataFrame,
    inner_validation: pd.DataFrame,
    responses: np.ndarray,
    logit_update: np.ndarray,
) -> tuple[dict[str, Any], pd.DataFrame]:
    train_index = target_indices(inner_train)
    validation_index = target_indices(inner_validation)
    train_fields = [responses[index] for index in train_index]
    train_targets = logit_update[train_index]
    rows: list[dict[str, Any]] = []
    models: dict[float, dict[str, Any]] = {}
    validation_keys = (
        inner_validation["patient"].astype(str)
        + "|"
        + inner_validation["recording"].astype(str)
    ).to_numpy()
    for alpha in RIDGE_GRID:
        model = fit_ridge_probe(train_fields, train_targets, alpha)
        models[alpha] = model
        predictions = np.asarray(
            [predict_probe(model, responses[index]) for index in validation_index]
        )
        squared = np.square(predictions - logit_update[validation_index])
        recording_mse = pd.DataFrame(
            {"recording": validation_keys, "squared_error": squared}
        ).groupby("recording", sort=True)["squared_error"].mean()
        rows.append(
            {
                "alpha": float(alpha),
                "pooled_mse": float(squared.mean()),
                "macro_recording_mse": float(recording_mse.mean()),
                "recording_mse_sem": (
                    float(recording_mse.std(ddof=1) / math.sqrt(len(recording_mse)))
                    if len(recording_mse) > 1
                    else 0.0
                ),
            }
        )
    tuning = pd.DataFrame(rows).sort_values(
        ["macro_recording_mse", "alpha"], kind="mergesort"
    )
    selected_alpha = float(tuning.iloc[0]["alpha"])
    return models[selected_alpha], tuning


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= EPS:
        return float("nan")
    return float(np.sum(left * right) / denominator)


def evaluate_hidden(
    transitions: pd.DataFrame,
    hidden_update: np.ndarray,
    predictor: Callable[[int], np.ndarray],
    name: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for _, row in transitions.iterrows():
        source = int(row["source_tensor_index"])
        target = int(row["target_tensor_index"])
        prediction = np.asarray(predictor(source), dtype=np.float64)
        actual = hidden_update[target]
        squared_error = float(np.sum(np.square(prediction - actual)))
        target_energy = float(np.sum(np.square(actual)))
        rows.append(
            {
                "patient": str(row["patient"]),
                "recording": str(row["recording"]),
                "squared_error": squared_error,
                "target_energy": target_energy,
                "cosine": cosine(prediction, actual),
            }
        )
    frame = pd.DataFrame(rows)
    recording = (
        frame.groupby(["patient", "recording"], sort=True)
        .agg(
            squared_error=("squared_error", "sum"),
            target_energy=("target_energy", "sum"),
            cosine=("cosine", "mean"),
            transitions=("squared_error", "size"),
        )
        .reset_index()
    )
    recording["normalized_mse"] = recording["squared_error"] / np.maximum(
        recording["target_energy"], EPS
    )
    metrics = {
        "model": name,
        "rows": int(len(frame)),
        "pooled_normalized_mse": float(
            frame["squared_error"].sum() / max(frame["target_energy"].sum(), EPS)
        ),
        "macro_recording_normalized_mse": float(recording["normalized_mse"].mean()),
        "macro_recording_cosine": float(recording["cosine"].mean()),
    }
    return metrics, recording


def evaluate_logit(
    transitions: pd.DataFrame,
    logit_update: np.ndarray,
    field_predictor: Callable[[int], np.ndarray],
    probe: dict[str, Any],
    name: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for _, row in transitions.iterrows():
        source = int(row["source_tensor_index"])
        target = int(row["target_tensor_index"])
        prediction = predict_probe(probe, field_predictor(source))
        actual = float(logit_update[target])
        rows.append(
            {
                "patient": str(row["patient"]),
                "recording": str(row["recording"]),
                "prediction": prediction,
                "target": actual,
                "squared_error": float((prediction - actual) ** 2),
            }
        )
    frame = pd.DataFrame(rows)
    recording = (
        frame.groupby(["patient", "recording"], sort=True)
        .agg(
            mse=("squared_error", "mean"),
            transitions=("squared_error", "size"),
        )
        .reset_index()
    )
    metrics = {
        "model": name,
        "rows": int(len(frame)),
        "pooled_mse": float(frame["squared_error"].mean()),
        "macro_recording_mse": float(recording["mse"].mean()),
        "prediction_target_correlation": (
            float(np.corrcoef(frame["prediction"], frame["target"])[0, 1])
            if frame["prediction"].std() > EPS and frame["target"].std() > EPS
            else float("nan")
        ),
    }
    return metrics, recording


def paired_bootstrap(
    baseline: pd.DataFrame,
    augmented: pd.DataFrame,
    metric: str,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    paired = baseline.merge(
        augmented,
        on=["patient", "recording"],
        suffixes=("_baseline", "_augmented"),
        validate="one_to_one",
    )
    gain = (
        paired[f"{metric}_baseline"] - paired[f"{metric}_augmented"]
    ).to_numpy(dtype=np.float64)
    if len(gain) == 0 or not np.isfinite(gain).all():
        raise RuntimeError(f"Invalid paired values for {metric}")
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        index = rng.integers(0, len(gain), size=len(gain))
        draws[replicate] = float(gain[index].mean())
    paired[f"{metric}_gain"] = gain
    result = {
        "recordings": int(len(gain)),
        "point_macro_gain": float(gain.mean()),
        "median_gain": float(np.median(gain)),
        "minimum_gain": float(gain.min()),
        "maximum_gain": float(gain.max()),
        "positive_recording_fraction": float(np.mean(gain > 0.0)),
        "ci_lower_95": float(np.quantile(draws, 0.025)),
        "ci_upper_95": float(np.quantile(draws, 0.975)),
        "favorable_bootstrap_fraction": float(np.mean(draws > 0.0)),
        "replicates": int(replicates),
        "seed": int(seed),
    }
    return paired, result


def main() -> None:
    args = parse_args()
    if not 0.5 <= args.inner_fit_fraction < 1.0:
        raise ValueError("inner-fit-fraction must lie in [0.5, 1)")
    if args.bootstrap_replicates <= 0:
        raise ValueError("bootstrap-replicates must be positive")
    contract_root = resolve(args.contract_root)
    field_root = resolve(args.field_root)
    closure_root = resolve(args.closure_root)
    field_script = resolve(args.field_script)
    output = resolve(args.out_dir)
    for label, path in (
        ("contract root", contract_root),
        ("field root", field_root),
        ("closure root", closure_root),
        ("field script", field_script),
        ("output", output),
    ):
        refuse_protected_path(path, label)

    contract_path = contract_root / "validation_mechanism_contract.csv"
    tensor_path = contract_root / "mechanism_anchor_tensors.npz"
    required_paths = (
        contract_path,
        tensor_path,
        field_root / "summary.json",
        field_root / "environment.json",
        closure_root / "summary.json",
        closure_root / "selected_graph_field_model.json",
        field_script,
    )
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    logger = configure_logger(output / "run.log")

    field_summary = read_json(field_root / "summary.json")
    field_environment = read_json(field_root / "environment.json")
    closure_summary = read_json(closure_root / "summary.json")
    frozen_model_json = read_json(closure_root / "selected_graph_field_model.json")
    field_manifest_valid, field_manifest_errors = validate_manifest(field_root)
    closure_manifest_valid, closure_manifest_errors = validate_manifest(closure_root)
    if field_summary.get("decision") != SOURCE_FIELD_GO:
        raise RuntimeError(f"Unexpected stage 183 decision: {field_summary.get('decision')}")
    if closure_summary.get("decision") != SOURCE_CLOSURE_GO:
        raise RuntimeError(f"Unexpected stage 185 decision: {closure_summary.get('decision')}")
    if not field_manifest_valid:
        raise RuntimeError(f"Stage 183 manifest failed: {field_manifest_errors}")
    if not closure_manifest_valid:
        raise RuntimeError(f"Stage 185 manifest failed: {closure_manifest_errors}")
    if not all(bool(value) for value in closure_summary["hard_checks"].values()):
        raise RuntimeError("Stage 185 hard checks are incomplete")
    implementation_hash_matches = bool(
        sha256_file(field_script) == str(field_environment.get("script_sha256", ""))
    )
    if not implementation_hash_matches:
        raise RuntimeError("Stage 183 implementation hash mismatch")
    module = load_field_module(field_script)

    contract = pd.read_csv(contract_path, usecols=list(SAFE_COLUMNS))
    contract = contract.sort_values("tensor_index", kind="mergesort").reset_index(drop=True)
    if not contract["analysis_scope"].eq("development_validation_only").all():
        raise RuntimeError("Contract contains non-development rows")
    if contract["tensor_index"].duplicated().any():
        raise RuntimeError("tensor_index is not unique")
    if not np.array_equal(
        contract["tensor_index"].to_numpy(dtype=np.int64), np.arange(len(contract))
    ):
        raise RuntimeError("tensor_index is not contiguous and row-aligned")
    roles = set(contract["development_role"].astype(str).str.lower().unique())
    if roles & {"test", "testing", "lockbox", "protected"}:
        raise RuntimeError("Protected role found")
    probabilities = contract[
        ["historical_retrieve_probability", "current_retrieve_probability"]
    ].to_numpy(dtype=np.float64)
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Retrieve probabilities contain non-finite values")
    logit_update = logit(probabilities[:, 1]) - logit(probabilities[:, 0])

    with np.load(tensor_path, allow_pickle=False) as archive:
        required_tensors = {
            "M_prev",
            "M_retrieve_current",
            "U_current_reset",
            "L_prev",
            "L_current",
        }
        if not required_tensors.issubset(archive.files):
            raise KeyError(
                f"Missing tensors: {sorted(required_tensors - set(archive.files))}"
            )
        tensors = {
            name: np.asarray(archive[name], dtype=np.float64)
            for name in required_tensors
        }
    if any(len(value) != len(contract) for value in tensors.values()):
        raise RuntimeError("Tensor/metadata alignment failed")
    lam = float(closure_summary["frozen_adapter"]["lambda"])
    nu = float(closure_summary["frozen_adapter"]["nu"])
    responses, forces = module.reconstruct_fields(tensors, lam, nu)
    hidden_update = tensors["M_retrieve_current"] - tensors["M_prev"]
    operators = tensors["L_current"]
    transitions = module.make_transitions(contract)
    fit = transitions.loc[transitions["development_role"].eq("adapter_fit")].copy()
    calibration = transitions.loc[
        transitions["development_role"].eq("adapter_calibration")
    ].copy()
    if fit.empty or calibration.empty:
        raise RuntimeError("Fit and calibration transitions are required")

    frozen_model = {
        "order": int(frozen_model_json["order"]),
        "alpha": float(frozen_model_json["alpha"]),
        "scale": np.asarray(frozen_model_json["scale"], dtype=np.float64),
        "coefficient": np.asarray(
            frozen_model_json["coefficient"], dtype=np.float64
        ),
    }
    stable_scalar = float(closure_summary["stable_scalar"])
    field_predictors: dict[str, Callable[[int], np.ndarray]] = {
        "persistence": lambda source: responses[source],
        "stable_scalar": lambda source: stable_scalar * responses[source],
        "selected_graph_field": lambda source: module.predict_graph_model(
            frozen_model, source, responses, forces, operators
        ),
    }

    inner_train, inner_validation = chronological_inner_split(
        fit, args.inner_fit_fraction
    )
    inner_probe, probe_tuning = tune_probe(
        inner_train, inner_validation, responses, logit_update
    )
    selected_probe_alpha = float(inner_probe["alpha"])
    probe = fit_ridge_probe(
        [responses[index] for index in target_indices(fit)],
        logit_update[target_indices(fit)],
        selected_probe_alpha,
    )
    probe_alpha_at_upper_boundary = selected_probe_alpha == max(RIDGE_GRID)
    logger.info(
        "Frozen observability probe: alpha=%g fit=%d calibration=%d",
        selected_probe_alpha,
        len(fit),
        len(calibration),
    )

    hidden_metrics: list[dict[str, Any]] = []
    hidden_recordings: dict[str, pd.DataFrame] = {}
    logit_metrics: list[dict[str, Any]] = []
    logit_recordings: dict[str, pd.DataFrame] = {}
    for name in ("persistence", "stable_scalar", "selected_graph_field"):
        metrics, recording = evaluate_hidden(
            calibration, hidden_update, field_predictors[name], name
        )
        hidden_metrics.append(metrics)
        hidden_recordings[name] = recording
        metrics, recording = evaluate_logit(
            calibration,
            logit_update,
            field_predictors[name],
            probe,
            name,
        )
        logit_metrics.append(metrics)
        logit_recordings[name] = recording

    # Oracle ceilings use the actual target posterior field, not a source-time
    # prediction.  They are descriptive and never enter the GO decision.
    # Evaluate oracle rows explicitly because a source index can in principle
    # occur in more than one transition outside this frozen construction.
    oracle_hidden_rows: list[dict[str, Any]] = []
    oracle_logit_rows: list[dict[str, Any]] = []
    for _, row in calibration.iterrows():
        target = int(row["target_tensor_index"])
        field = responses[target]
        actual_hidden = hidden_update[target]
        oracle_hidden_rows.append(
            {
                "squared_error": float(np.sum(np.square(field - actual_hidden))),
                "target_energy": float(np.sum(np.square(actual_hidden))),
                "cosine": cosine(field, actual_hidden),
            }
        )
        prediction = predict_probe(probe, field)
        oracle_logit_rows.append(
            {
                "squared_error": float((prediction - logit_update[target]) ** 2),
                "prediction": prediction,
                "target": float(logit_update[target]),
            }
        )
    oracle_hidden_frame = pd.DataFrame(oracle_hidden_rows)
    oracle_logit_frame = pd.DataFrame(oracle_logit_rows)
    oracle_ceiling = {
        "posterior_field_to_hidden_pooled_normalized_mse": float(
            oracle_hidden_frame["squared_error"].sum()
            / max(oracle_hidden_frame["target_energy"].sum(), EPS)
        ),
        "posterior_field_to_hidden_cosine_mean": float(
            oracle_hidden_frame["cosine"].mean()
        ),
        "posterior_field_probe_to_logit_mse": float(
            oracle_logit_frame["squared_error"].mean()
        ),
        "posterior_field_probe_to_logit_correlation": (
            float(
                np.corrcoef(
                    oracle_logit_frame["prediction"], oracle_logit_frame["target"]
                )[0, 1]
            )
            if oracle_logit_frame["prediction"].std() > EPS
            and oracle_logit_frame["target"].std() > EPS
            else float("nan")
        ),
        "status": "descriptive ceiling; excluded from GO decision",
    }

    hidden_paired, hidden_bootstrap = paired_bootstrap(
        hidden_recordings["stable_scalar"],
        hidden_recordings["selected_graph_field"],
        "normalized_mse",
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    logit_paired, logit_bootstrap = paired_bootstrap(
        logit_recordings["stable_scalar"],
        logit_recordings["selected_graph_field"],
        "mse",
        args.bootstrap_replicates,
        args.bootstrap_seed + 1,
    )

    def row_by_name(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
        return next(row for row in rows if row["model"] == name)

    hidden_scalar = row_by_name(hidden_metrics, "stable_scalar")
    hidden_graph = row_by_name(hidden_metrics, "selected_graph_field")
    logit_scalar = row_by_name(logit_metrics, "stable_scalar")
    logit_graph = row_by_name(logit_metrics, "selected_graph_field")
    hidden_pooled_gain = float(
        hidden_scalar["pooled_normalized_mse"]
        - hidden_graph["pooled_normalized_mse"]
    )
    hidden_macro_gain = float(
        hidden_scalar["macro_recording_normalized_mse"]
        - hidden_graph["macro_recording_normalized_mse"]
    )
    logit_pooled_gain = float(logit_scalar["pooled_mse"] - logit_graph["pooled_mse"])
    logit_macro_gain = float(
        logit_scalar["macro_recording_mse"] - logit_graph["macro_recording_mse"]
    )
    hidden_pass = bool(
        hidden_pooled_gain > 0.0
        and hidden_macro_gain > 0.0
        and hidden_bootstrap["positive_recording_fraction"] >= 0.60
        and hidden_bootstrap["ci_lower_95"] > 0.0
    )
    logit_pass = bool(
        logit_pooled_gain > 0.0
        and logit_macro_gain > 0.0
        and logit_bootstrap["positive_recording_fraction"] >= 0.60
        and logit_bootstrap["ci_lower_95"] > 0.0
        and not probe_alpha_at_upper_boundary
    )
    if hidden_pass and logit_pass:
        decision = "GO_EEG_FIELD_DYNAMICALLY_OBSERVABLE_DEVELOPMENT_ONLY"
    elif hidden_pass:
        decision = "GO_EEG_FIELD_STATE_OBSERVABLE_LOGIT_BOUNDARY"
    elif logit_pass:
        decision = "BOUNDARY_EEG_FIELD_LOGIT_PROBE_ONLY_STATE_NOT_OBSERVABLE"
    else:
        decision = "BOUNDARY_EEG_FIELD_NOT_DYNAMICALLY_OBSERVABLE"

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "Frozen EEG graph-field dynamic-observability audit on actual model "
            "hidden and logit updates; development roles only, no label, future "
            "loss, opened test, or lockbox performance read"
        ),
        "decision": decision,
        "source_field_decision": field_summary["decision"],
        "source_closure_decision": closure_summary["decision"],
        "frozen_field_equation": {
            "order": frozen_model["order"],
            "coefficient": frozen_model["coefficient"].tolist(),
            "feature_order": frozen_model_json["feature_order"],
        },
        "observability_endpoints": {
            "hidden": "target M_retrieve_current - target M_prev, shape 18x64",
            "logit": "target current retrieve logit - target historical retrieve logit",
            "probe": (
                "shared fit-only permutation-invariant ridge map from posterior "
                "field summaries to the frozen model logit update"
            ),
        },
        "transition_counts": {
            "adapter_fit": int(len(fit)),
            "inner_train": int(len(inner_train)),
            "inner_validation": int(len(inner_validation)),
            "adapter_calibration": int(len(calibration)),
        },
        "probe": {
            "selected_alpha": selected_probe_alpha,
            "alpha_grid": list(RIDGE_GRID),
            "alpha_at_upper_grid_boundary": probe_alpha_at_upper_boundary,
            "selection_role": "chronological inner split of adapter_fit only",
            "permutation_invariant": True,
        },
        "hidden_metrics": hidden_metrics,
        "logit_metrics": logit_metrics,
        "oracle_observability_ceiling": oracle_ceiling,
        "hidden_graph_increment_over_scalar": {
            "pooled_normalized_mse": hidden_pooled_gain,
            "macro_recording_normalized_mse": hidden_macro_gain,
            "recording_bootstrap": hidden_bootstrap,
        },
        "logit_graph_increment_over_scalar": {
            "pooled_mse": logit_pooled_gain,
            "macro_recording_mse": logit_macro_gain,
            "recording_bootstrap": logit_bootstrap,
        },
        "hard_checks": {
            "source_field_decision_go": True,
            "source_closure_decision_go": True,
            "source_field_manifest_valid": field_manifest_valid,
            "source_closure_manifest_valid": closure_manifest_valid,
            "stage_183_implementation_hash_matches": implementation_hash_matches,
            "frozen_stage_185_field_model_reused": True,
            "observability_probe_selected_adapter_fit_only": True,
            "observability_probe_permutation_invariant": True,
            "adapter_validation_endpoint_not_evaluated": True,
            "calibration_not_used_for_probe_selection": True,
            "eeg_label_not_read": True,
            "future_loss_not_read": True,
            "opened_test_or_lockbox_performance_not_read": True,
        },
        "empirical_checks": {
            "hidden_graph_increment_block_stable": hidden_pass,
            "logit_graph_increment_block_stable": logit_pass,
            "probe_alpha_not_at_upper_boundary": not probe_alpha_at_upper_boundary,
        },
        "claim_boundary": (
            "A positive result shows that the frozen graph-field dynamics are "
            "visible in the frozen model's state and output evolution. It does "
            "not establish seizure-risk improvement or revise the opened EEG V1 "
            "clinical boundary."
        ),
    }

    probe_tuning.to_csv(output / "fit_only_logit_probe_tuning.csv", index=False)
    hidden_paired.to_csv(output / "calibration_hidden_paired_recordings.csv", index=False)
    logit_paired.to_csv(output / "calibration_logit_paired_recordings.csv", index=False)
    pd.DataFrame(hidden_metrics).to_csv(output / "calibration_hidden_metrics.csv", index=False)
    pd.DataFrame(logit_metrics).to_csv(output / "calibration_logit_metrics.csv", index=False)
    write_json(output / "frozen_logit_observability_probe.json", probe_to_json(probe))
    write_json(output / "summary.json", summary)
    write_json(
        output / "config.json",
        {
            "ridge_grid": list(RIDGE_GRID),
            "inner_fit_fraction": args.inner_fit_fraction,
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.bootstrap_seed,
            "field_feature": "concat(node_mean, node_mean_abs, node_rms)",
        },
    )
    write_json(
        output / "source_sha256.json",
        {
            "contract_metadata": sha256_file(contract_path),
            "mechanism_tensors": sha256_file(tensor_path),
            "stage_183_summary": sha256_file(field_root / "summary.json"),
            "stage_185_summary": sha256_file(closure_root / "summary.json"),
            "stage_185_model": sha256_file(
                closure_root / "selected_graph_field_model.json"
            ),
            "stage_183_implementation": sha256_file(field_script),
        },
    )
    write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = f"""# EEG graph-field dynamic observability v1

Created at: {summary['created_utc']}

Decision: **{decision}**

The stage-185 field equation was frozen before examining the actual next
retrieve hidden-state and logit-update endpoints.  The logit probe was selected
only on `adapter_fit` and is permutation invariant.  No EEG label, future loss,
opened test, or lockbox performance was read.

- Hidden graph increment over scalar, pooled nMSE: {hidden_pooled_gain:.12g}
- Hidden recording-bootstrap 95% CI: [{hidden_bootstrap['ci_lower_95']:.12g}, {hidden_bootstrap['ci_upper_95']:.12g}]
- Hidden positive recording fraction: {hidden_bootstrap['positive_recording_fraction']:.12g}
- Logit graph increment over scalar, pooled MSE: {logit_pooled_gain:.12g}
- Logit recording-bootstrap 95% CI: [{logit_bootstrap['ci_lower_95']:.12g}, {logit_bootstrap['ci_upper_95']:.12g}]
- Logit positive recording fraction: {logit_bootstrap['positive_recording_fraction']:.12g}
- Selected logit-probe alpha: {selected_probe_alpha:.12g}

This is a model-mechanism observability result, not natural seizure-risk or
fresh-lockbox evidence.  The opened EEG V1 clinical boundary is unchanged.
"""
    (output / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    logger.info(
        "Decision=%s hidden_gain=%.6g logit_gain=%.6g",
        decision,
        hidden_pooled_gain,
        logit_pooled_gain,
    )
    manifest: dict[str, str] = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            manifest[path.name] = sha256_file(path)
    write_json(output / "output_sha256_manifest.json", manifest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
