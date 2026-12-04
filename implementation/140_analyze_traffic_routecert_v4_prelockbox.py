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
DEFAULT_CONTRACT_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_prelockbox_n1440"
)
DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_prelockbox_analysis_n1440"
)

EPS = 1e-12
COVERAGES = (0.2, 0.5, 0.8)
RIDGE_GRID = (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0)
LOGISTIC_L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
BASELINE_FEATURES = (
    "confidence_risk",
    "log_raw_graph_drift",
    "log_current_error",
    "log_history_fit_normalized",
    "log_forecast_disagreement",
)
AUGMENTED_FEATURES = BASELINE_FEATURES + ("log_development_routecert",)
PRIMARY_DELTAS = (
    "delta_mse_augmented_minus_baseline",
    "delta_aurc_augmented_minus_baseline",
    "delta_risk50_augmented_minus_baseline",
    "delta_brier_augmented_minus_baseline",
)
PROTECTED_SPLITS = ("lockbox", "test", "heldout", "held_out", "outer", "untouched")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze Traffic ROUTECERT V4 on inner-train/validation only. "
            "Model selection is nested inside inner-train; validation is replayed "
            "once with a paired moving-block bootstrap. Calibration performance and "
            "protected splits are not read."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=DEFAULT_CONTRACT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260719)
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
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def configure_logging(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("traffic_routecert_v4_prelockbox_analysis")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(out_dir / "audit.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def add_features(table: pd.DataFrame) -> pd.DataFrame:
    output = table.copy()
    output["confidence_risk"] = 1.0 - np.clip(
        output["confidence_ensemble"].to_numpy(dtype=np.float64), 0.0, 1.0
    )
    nonnegative_logs = {
        "log_raw_graph_drift": "raw_graph_drift",
        "log_current_error": "current_error",
        "log_history_fit_normalized": "history_fit_normalized",
        "log_forecast_disagreement": "forecast_disagreement",
        "log_development_routecert": "certificate_routecert_development",
    }
    for target, source in nonnegative_logs.items():
        output[target] = np.log1p(
            np.maximum(output[source].to_numpy(dtype=np.float64), 0.0)
        )
    return output


def fit_standardizer(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(matrix, axis=0)
    scale = np.std(matrix, axis=0)
    scale = np.where(scale > EPS, scale, 1.0)
    return mean, scale


def standardize(matrix: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (matrix - mean) / scale


def fit_ridge(
    matrix: np.ndarray,
    target: np.ndarray,
    alpha: float,
) -> dict[str, np.ndarray | float]:
    mean, scale = fit_standardizer(matrix)
    transformed = standardize(matrix, mean, scale)
    target_mean = float(np.mean(target))
    centered_target = target - target_mean
    gram = transformed.T @ transformed
    penalty = alpha * np.eye(transformed.shape[1], dtype=np.float64)
    coefficient = np.linalg.solve(gram + penalty + 1e-12 * np.eye(len(gram)), transformed.T @ centered_target)
    return {
        "mean": mean,
        "scale": scale,
        "coefficient": coefficient,
        "intercept": target_mean,
        "alpha": float(alpha),
    }


def predict_ridge(model: dict[str, Any], matrix: np.ndarray) -> np.ndarray:
    transformed = standardize(matrix, model["mean"], model["scale"])
    prediction = float(model["intercept"]) + transformed @ model["coefficient"]
    return np.clip(prediction, 0.0, 1.0)


def sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def fit_logistic(
    matrix: np.ndarray,
    target: np.ndarray,
    l2: float,
    max_iterations: int = 100,
) -> dict[str, Any]:
    mean, scale = fit_standardizer(matrix)
    transformed = standardize(matrix, mean, scale)
    design = np.column_stack([np.ones(len(transformed)), transformed])
    prevalence = float(np.clip(np.mean(target), 1e-6, 1.0 - 1e-6))
    coefficient = np.zeros(design.shape[1], dtype=np.float64)
    coefficient[0] = math.log(prevalence / (1.0 - prevalence))
    penalty = np.eye(design.shape[1], dtype=np.float64) * float(l2)
    penalty[0, 0] = 0.0
    for _ in range(max_iterations):
        probability = sigmoid(design @ coefficient)
        weight = np.maximum(probability * (1.0 - probability), 1e-8)
        gradient = design.T @ (probability - target) + penalty @ coefficient
        hessian = design.T @ (weight[:, None] * design) + penalty
        step = np.linalg.solve(hessian + 1e-10 * np.eye(len(hessian)), gradient)
        coefficient_next = coefficient - step
        if float(np.linalg.norm(step)) <= 1e-9 * (1.0 + float(np.linalg.norm(coefficient))):
            coefficient = coefficient_next
            break
        coefficient = coefficient_next
    return {
        "mean": mean,
        "scale": scale,
        "coefficient": coefficient[1:],
        "intercept": float(coefficient[0]),
        "l2": float(l2),
    }


def predict_logistic(model: dict[str, Any], matrix: np.ndarray) -> np.ndarray:
    transformed = standardize(matrix, model["mean"], model["scale"])
    return sigmoid(float(model["intercept"]) + transformed @ model["coefficient"])


def mse(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.square(target - prediction)))


def brier(target: np.ndarray, probability: np.ndarray) -> float:
    return float(np.mean(np.square(target - probability)))


def log_loss(target: np.ndarray, probability: np.ndarray) -> float:
    probability = np.clip(probability, 1e-9, 1.0 - 1e-9)
    return float(
        -np.mean(target * np.log(probability) + (1.0 - target) * np.log(1.0 - probability))
    )


def rank_average(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average").to_numpy(dtype=np.float64)


def spearman(target: np.ndarray, score: np.ndarray) -> float:
    left = rank_average(target)
    right = rank_average(score)
    if np.std(left) <= EPS or np.std(right) <= EPS:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def roc_auc(target: np.ndarray, score: np.ndarray) -> float:
    target = np.asarray(target, dtype=np.int64)
    positives = int(target.sum())
    negatives = int(len(target) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rank_average(score)
    rank_sum = float(ranks[target == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision(target: np.ndarray, score: np.ndarray) -> float:
    target = np.asarray(target, dtype=np.int64)
    positives = int(target.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    ordered_target = target[order]
    precision = np.cumsum(ordered_target) / np.arange(1, len(target) + 1)
    return float(np.sum(precision * ordered_target) / positives)


def selective_metrics(target: np.ndarray, score: np.ndarray) -> dict[str, float | int]:
    order = np.lexsort((np.arange(len(score)), score))
    ordered_target = target[order]
    cumulative = np.cumsum(ordered_target) / np.arange(1, len(ordered_target) + 1)
    coverage = np.arange(1, len(ordered_target) + 1) / len(ordered_target)
    trapezoid = getattr(np, "trapezoid", np.trapz)
    output: dict[str, float | int] = {
        "aurc": float(trapezoid(cumulative, coverage)),
        "spearman": spearman(target, score),
    }
    for value in COVERAGES:
        count = max(1, int(math.ceil(value * len(target))))
        suffix = int(value * 100)
        output[f"risk_at_{suffix}"] = float(cumulative[count - 1])
        output[f"accepted_at_{suffix}"] = count
    return output


def continuous_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    return {"mse": mse(target, prediction), **selective_metrics(target, prediction)}


def binary_metrics(target: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return {
        "brier": brier(target, probability),
        "log_loss": log_loss(target, probability),
        "auc": roc_auc(target, probability),
        "average_precision": average_precision(target, probability),
    }


def chronological_selection_indices(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(table["anchor_index"].to_numpy(dtype=np.int64), kind="mergesort")
    cut = max(1, min(len(order) - 1, int(math.floor(0.70 * len(order)))))
    return order[:cut], order[cut:]


def select_ridge(
    table: pd.DataFrame,
    features: tuple[str, ...],
    target_name: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    matrix = table.loc[:, features].to_numpy(dtype=np.float64)
    target = table[target_name].to_numpy(dtype=np.float64)
    fit_index, selection_index = chronological_selection_indices(table)
    rows = []
    for alpha in RIDGE_GRID:
        model = fit_ridge(matrix[fit_index], target[fit_index], alpha)
        prediction = predict_ridge(model, matrix[selection_index])
        rows.append({"alpha": alpha, "selection_mse": mse(target[selection_index], prediction)})
    selection = pd.DataFrame(rows).sort_values(["selection_mse", "alpha"]).reset_index(drop=True)
    selected_alpha = float(selection.iloc[0]["alpha"])
    return fit_ridge(matrix, target, selected_alpha), selection


def select_logistic(
    table: pd.DataFrame,
    features: tuple[str, ...],
    target: np.ndarray,
) -> tuple[dict[str, Any], pd.DataFrame]:
    matrix = table.loc[:, features].to_numpy(dtype=np.float64)
    fit_index, selection_index = chronological_selection_indices(table)
    rows = []
    for l2 in LOGISTIC_L2_GRID:
        model = fit_logistic(matrix[fit_index], target[fit_index], l2)
        probability = predict_logistic(model, matrix[selection_index])
        rows.append({"l2": l2, "selection_log_loss": log_loss(target[selection_index], probability)})
    selection = pd.DataFrame(rows).sort_values(["selection_log_loss", "l2"]).reset_index(drop=True)
    selected_l2 = float(selection.iloc[0]["l2"])
    return fit_logistic(matrix, target, selected_l2), selection


def moving_block_indices(
    length: int,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    possible_starts = np.arange(max(1, length - block_length + 1))
    sampled: list[int] = []
    while len(sampled) < length:
        start = int(rng.choice(possible_starts))
        sampled.extend(range(start, min(start + block_length, length)))
    return np.asarray(sampled[:length], dtype=np.int64)


def bootstrap_delta_row(
    target: np.ndarray,
    severe: np.ndarray,
    baseline_prediction: np.ndarray,
    augmented_prediction: np.ndarray,
    baseline_probability: np.ndarray,
    augmented_probability: np.ndarray,
    confidence_score: np.ndarray,
    routecert_score: np.ndarray,
    index: np.ndarray,
) -> dict[str, float]:
    y = target[index]
    s = severe[index]
    baseline = continuous_metrics(y, baseline_prediction[index])
    augmented = continuous_metrics(y, augmented_prediction[index])
    baseline_binary = binary_metrics(s, baseline_probability[index])
    augmented_binary = binary_metrics(s, augmented_probability[index])
    confidence = selective_metrics(y, confidence_score[index])
    routecert = selective_metrics(y, routecert_score[index])
    return {
        "delta_mse_augmented_minus_baseline": augmented["mse"] - baseline["mse"],
        "delta_spearman_augmented_minus_baseline": augmented["spearman"] - baseline["spearman"],
        "delta_aurc_augmented_minus_baseline": augmented["aurc"] - baseline["aurc"],
        "delta_risk50_augmented_minus_baseline": augmented["risk_at_50"] - baseline["risk_at_50"],
        "delta_brier_augmented_minus_baseline": augmented_binary["brier"] - baseline_binary["brier"],
        "delta_logloss_augmented_minus_baseline": augmented_binary["log_loss"] - baseline_binary["log_loss"],
        "delta_auc_augmented_minus_baseline": augmented_binary["auc"] - baseline_binary["auc"],
        "delta_ap_augmented_minus_baseline": augmented_binary["average_precision"] - baseline_binary["average_precision"],
        "delta_aurc_routecert_minus_confidence": routecert["aurc"] - confidence["aurc"],
        "delta_risk50_routecert_minus_confidence": routecert["risk_at_50"] - confidence["risk_at_50"],
    }


def favorable_direction(column: str) -> str:
    if any(token in column for token in ("mse", "aurc", "risk50", "brier", "logloss")):
        return "negative"
    return "positive"


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    names = list(p_values)
    order = sorted(range(len(names)), key=lambda index: p_values[names[index]])
    adjusted = np.zeros(len(names), dtype=np.float64)
    running = 0.0
    total = len(names)
    for rank, original_index in enumerate(order):
        value = min(1.0, (total - rank) * p_values[names[original_index]])
        running = max(running, value)
        adjusted[original_index] = running
    return {name: float(adjusted[index]) for index, name in enumerate(names)}


def summarize_bootstrap(replicates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    primary_p: dict[str, float] = {}
    for column in [name for name in replicates.columns if name != "replicate"]:
        values = pd.to_numeric(replicates[column], errors="coerce").dropna().to_numpy(dtype=np.float64)
        direction = favorable_direction(column)
        if direction == "negative":
            unfavorable = int(np.sum(values >= 0.0))
            favorable = values < 0.0
        else:
            unfavorable = int(np.sum(values <= 0.0))
            favorable = values > 0.0
        p_value = float((unfavorable + 1) / (len(values) + 1))
        if column in PRIMARY_DELTAS:
            primary_p[column] = p_value
        rows.append(
            {
                "comparison": column,
                "family": "primary" if column in PRIMARY_DELTAS else "secondary",
                "direction": direction,
                "n_valid": len(values),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "ci_lower_95": float(np.quantile(values, 0.025)),
                "ci_upper_95": float(np.quantile(values, 0.975)),
                "favorable_fraction": float(np.mean(favorable)),
                "p_one_sided": p_value,
            }
        )
    holm = holm_adjust(primary_p)
    for row in rows:
        row["holm_primary_p"] = holm.get(row["comparison"])
    return pd.DataFrame(rows)


def serializable_model(model: dict[str, Any], features: tuple[str, ...]) -> dict[str, Any]:
    return {
        "features": list(features),
        "mean": np.asarray(model["mean"]).tolist(),
        "scale": np.asarray(model["scale"]).tolist(),
        "coefficient": np.asarray(model["coefficient"]).tolist(),
        "intercept": float(model["intercept"]),
        **({"alpha": float(model["alpha"])} if "alpha" in model else {}),
        **({"l2": float(model["l2"])} if "l2" in model else {}),
    }


def main() -> None:
    args = parse_args()
    contract_root = resolve(args.contract_root)
    out_dir = resolve(args.out_dir)
    source_path = contract_root / "traffic_routecert_v4_episode_contract.csv"
    source_summary_path = contract_root / "summary.json"
    constants_path = contract_root / "calibration_constants.json"
    for path in (source_path, source_summary_path, constants_path):
        if not path.exists():
            raise FileNotFoundError(path)

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {out_dir}; use --overwrite")
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(temporary)

    source_summary = read_json(source_summary_path)
    if not bool(source_summary.get("passed")):
        raise RuntimeError("Source ROUTECERT reconstruction did not pass")
    calibration_constants = read_json(constants_path)
    raw = pd.read_csv(source_path)
    observed_splits = set(raw["split"].astype(str).str.lower().unique())
    if any(split in observed_splits for split in PROTECTED_SPLITS):
        raise RuntimeError(f"Protected split present: {sorted(observed_splits)}")
    if not {"inner_train", "validation", "calibration"}.issubset(observed_splits):
        raise RuntimeError(f"Missing expected development split: {sorted(observed_splits)}")

    # Calibration rows are deliberately excluded from every performance object.
    performance = add_features(raw.loc[raw["split"].isin(["inner_train", "validation"])].copy())
    inner = performance.loc[performance["split"].eq("inner_train")].sort_values("anchor_index").reset_index(drop=True)
    validation = performance.loc[performance["split"].eq("validation")].sort_values("anchor_index").reset_index(drop=True)
    target_name = "horizon_loss_displacement"
    required = set(BASELINE_FEATURES + AUGMENTED_FEATURES + (target_name, "episode_id", "anchor_index"))
    missing = sorted(required - set(performance.columns))
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    if not np.isfinite(performance.loc[:, sorted(required - {"episode_id"})].to_numpy(dtype=np.float64)).all():
        raise RuntimeError("Non-finite development value")

    logger.info("Rows: inner_train=%d validation=%d calibration_performance_used=0", len(inner), len(validation))
    baseline_ridge, baseline_ridge_selection = select_ridge(inner, BASELINE_FEATURES, target_name)
    augmented_ridge, augmented_ridge_selection = select_ridge(inner, AUGMENTED_FEATURES, target_name)
    severe_threshold = float(inner[target_name].quantile(0.90))
    inner_severe = (inner[target_name].to_numpy(dtype=np.float64) >= severe_threshold).astype(np.int64)
    validation_target = validation[target_name].to_numpy(dtype=np.float64)
    validation_severe = (validation_target >= severe_threshold).astype(np.int64)
    baseline_logistic, baseline_logistic_selection = select_logistic(inner, BASELINE_FEATURES, inner_severe)
    augmented_logistic, augmented_logistic_selection = select_logistic(inner, AUGMENTED_FEATURES, inner_severe)

    baseline_matrix = validation.loc[:, BASELINE_FEATURES].to_numpy(dtype=np.float64)
    augmented_matrix = validation.loc[:, AUGMENTED_FEATURES].to_numpy(dtype=np.float64)
    baseline_prediction = predict_ridge(baseline_ridge, baseline_matrix)
    augmented_prediction = predict_ridge(augmented_ridge, augmented_matrix)
    baseline_probability = predict_logistic(baseline_logistic, baseline_matrix)
    augmented_probability = predict_logistic(augmented_logistic, augmented_matrix)
    confidence_score = validation["confidence_risk"].to_numpy(dtype=np.float64)
    routecert_score = validation["certificate_routecert_development"].to_numpy(dtype=np.float64)

    metric_rows = []
    for name, prediction in (("baseline_ridge", baseline_prediction), ("augmented_ridge", augmented_prediction)):
        metric_rows.append({"model": name, "endpoint": "continuous_displacement", **continuous_metrics(validation_target, prediction)})
    direct_scores = {
        "confidence": confidence_score,
        "raw_graph_drift": validation["raw_graph_drift"].to_numpy(dtype=np.float64),
        "omega": validation["omega_norm_reconstructed"].to_numpy(dtype=np.float64),
        "z": validation["z_norm_reconstructed"].to_numpy(dtype=np.float64),
        "oracle_horizon_certificate": validation["certificate_oracle_horizon"].to_numpy(dtype=np.float64),
        "development_routecert": routecert_score,
    }
    for name, score in direct_scores.items():
        metric_rows.append({"model": name, "endpoint": "continuous_displacement", "mse": mse(validation_target, np.clip(score, 0.0, 1.0)), **selective_metrics(validation_target, score)})
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(temporary / "validation_continuous_metrics.csv", index=False)

    binary = {
        "baseline_logistic": binary_metrics(validation_severe, baseline_probability),
        "augmented_logistic": binary_metrics(validation_severe, augmented_probability),
    }
    write_json(temporary / "validation_binary_metrics.json", binary)

    predictions = validation[["episode_id", "anchor_index", "intended_regime", target_name]].copy()
    predictions["severe_failure"] = validation_severe
    predictions["baseline_prediction"] = baseline_prediction
    predictions["augmented_prediction"] = augmented_prediction
    predictions["baseline_probability"] = baseline_probability
    predictions["augmented_probability"] = augmented_probability
    predictions["confidence_score"] = confidence_score
    predictions["routecert_score"] = routecert_score
    predictions.to_csv(temporary / "validation_predictions.csv", index=False)

    block_length = max(2, int(math.ceil(math.sqrt(len(inner)))))
    rng = np.random.default_rng(args.seed)
    bootstrap_rows = []
    for replicate in range(args.bootstrap_replicates):
        index = moving_block_indices(len(validation), block_length, rng)
        row = bootstrap_delta_row(
            validation_target,
            validation_severe,
            baseline_prediction,
            augmented_prediction,
            baseline_probability,
            augmented_probability,
            confidence_score,
            routecert_score,
            index,
        )
        row["replicate"] = replicate
        bootstrap_rows.append(row)
        if replicate == 0 or (replicate + 1) % 1000 == 0 or replicate + 1 == args.bootstrap_replicates:
            logger.info("Bootstrap %d/%d", replicate + 1, args.bootstrap_replicates)
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(temporary / "paired_block_bootstrap_replicates.csv", index=False)
    bootstrap_summary = summarize_bootstrap(bootstrap)
    bootstrap_summary.to_csv(temporary / "paired_block_bootstrap_summary.csv", index=False)

    for name, frame in (
        ("baseline_ridge", baseline_ridge_selection),
        ("augmented_ridge", augmented_ridge_selection),
        ("baseline_logistic", baseline_logistic_selection),
        ("augmented_logistic", augmented_logistic_selection),
    ):
        frame.insert(0, "model", name)
    pd.concat(
        [baseline_ridge_selection, augmented_ridge_selection, baseline_logistic_selection, augmented_logistic_selection],
        ignore_index=True,
        sort=False,
    ).to_csv(temporary / "inner_train_model_selection.csv", index=False)

    summary_lookup = bootstrap_summary.set_index("comparison")
    mse_ci_upper = float(summary_lookup.loc["delta_mse_augmented_minus_baseline", "ci_upper_95"])
    aurc_ci_upper = float(summary_lookup.loc["delta_aurc_augmented_minus_baseline", "ci_upper_95"])
    brier_ci_upper = float(summary_lookup.loc["delta_brier_augmented_minus_baseline", "ci_upper_95"])
    risk50_ci_upper = float(summary_lookup.loc["delta_risk50_augmented_minus_baseline", "ci_upper_95"])
    mse_holm = float(summary_lookup.loc["delta_mse_augmented_minus_baseline", "holm_primary_p"])
    aurc_holm = float(summary_lookup.loc["delta_aurc_augmented_minus_baseline", "holm_primary_p"])
    brier_holm = float(summary_lookup.loc["delta_brier_augmented_minus_baseline", "holm_primary_p"])
    risk50_holm = float(summary_lookup.loc["delta_risk50_augmented_minus_baseline", "holm_primary_p"])
    success = {
        "continuous_proper_score_gain": mse_ci_upper < 0.0 and mse_holm < 0.05,
        "risk_coverage_aurc_gain": aurc_ci_upper < 0.0 and aurc_holm < 0.05,
        "risk_at_50_gain": risk50_ci_upper < 0.0 and risk50_holm < 0.05,
        "binary_brier_gain": brier_ci_upper < 0.0 and brier_holm < 0.05,
    }
    success["primary_continuous_and_aurc_pass"] = bool(
        success["continuous_proper_score_gain"] and success["risk_coverage_aurc_gain"]
    )

    models = {
        "baseline_ridge": serializable_model(baseline_ridge, BASELINE_FEATURES),
        "augmented_ridge": serializable_model(augmented_ridge, AUGMENTED_FEATURES),
        "baseline_logistic": serializable_model(baseline_logistic, BASELINE_FEATURES),
        "augmented_logistic": serializable_model(augmented_logistic, AUGMENTED_FEATURES),
    }
    write_json(temporary / "development_models.json", models)
    summary = {
        "created_utc": utc_now(),
        "scope": "inner-train selection and validation replay only; calibration performance not used and protected splits absent",
        "evidence_status": "pre-lockbox development evidence; not a fresh lockbox claim",
        "rows": {"inner_train": len(inner), "validation": len(validation), "calibration_performance_used": 0},
        "endpoint": target_name,
        "severe_threshold_inner_train_q90": severe_threshold,
        "validation_severe_count": int(validation_severe.sum()),
        "validation_severe_fraction": float(validation_severe.mean()),
        "block_bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "block_length": block_length,
            "selection_rule": "ceil(sqrt(inner_train_rows))",
        },
        "features": {"baseline": list(BASELINE_FEATURES), "augmented": list(AUGMENTED_FEATURES)},
        "success": success,
        "calibration_constants_carried_without_performance_evaluation": calibration_constants,
        "limitations": [
            "The exact-v2 benchmark is METR-LA-grounded semi-real mechanism evidence.",
            "The certificate uses exact model-internal L and mu conditional on the frozen generator; only numeric epsilon_z is budgeted.",
            "Validation is development evidence. No claim is fresh until a frozen certificate is evaluated once on untouched episodes.",
            "The direct certificate is a safety bound and need not be the pointwise-optimal ranking score.",
        ],
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            "ridge_grid": list(RIDGE_GRID),
            "logistic_l2_grid": list(LOGISTIC_L2_GRID),
            "coverages": list(COVERAGES),
            "primary_deltas": list(PRIMARY_DELTAS),
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
        },
    )
    status = [
        "# Traffic ROUTECERT V4 pre-lockbox analysis",
        "",
        f"Frozen at: {summary['created_utc']}",
        "",
        f"Decision: **{'PASS' if success['primary_continuous_and_aurc_pass'] else 'NO_INCREMENTAL_PASS'}**",
        "",
        f"- Inner-train rows: {len(inner)}",
        f"- Validation rows: {len(validation)}",
        "- Calibration performance rows used: 0",
        f"- Continuous proper-score CI upper: {mse_ci_upper:.12g}",
        f"- AURC delta CI upper: {aurc_ci_upper:.12g}",
        f"- Risk@50 delta CI upper: {risk50_ci_upper:.12g}",
        f"- Binary Brier delta CI upper: {brier_ci_upper:.12g}",
        "",
        "This is development evidence only. The calibration partition supplied frozen certificate constants but was not used as a performance evaluation set.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text("\n".join(status) + "\n", encoding="utf-8")

    write_json(
        temporary / "source_manifest.json",
        {
            "contract_root": str(contract_root),
            "episode_contract_sha256": sha256_file(source_path),
            "source_summary_sha256": sha256_file(source_summary_path),
            "calibration_constants_sha256": sha256_file(constants_path),
        },
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    output_manifest = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            output_manifest.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    pd.DataFrame(output_manifest).to_csv(temporary / "output_sha256.csv", index=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
