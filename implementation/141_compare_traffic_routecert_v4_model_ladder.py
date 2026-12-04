from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
DEFAULT_ANALYSIS_MODULE = ROOT / "implementation" / "140_analyze_traffic_routecert_v4_prelockbox.py"
DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_model_ladder_n1440"
)

CORE_FEATURES = (
    "confidence_risk",
    "log_current_error",
    "log_history_fit_normalized",
    "log_forecast_disagreement",
)
MODEL_FEATURES = {
    "core": CORE_FEATURES,
    "core_plus_raw_drift": CORE_FEATURES + ("log_raw_graph_drift",),
    "core_plus_omega": CORE_FEATURES + ("log_omega",),
    "core_plus_z": CORE_FEATURES + ("log_z",),
    "core_plus_routecert": CORE_FEATURES + ("log_development_routecert",),
}
CANDIDATES = tuple(name for name in MODEL_FEATURES if name != "core")
PRIMARY_COLUMNS = (
    "delta_mse_core_plus_routecert_minus_core",
    "delta_aurc_core_plus_routecert_minus_core",
    "delta_risk50_core_plus_routecert_minus_core",
    "delta_brier_core_plus_routecert_minus_core",
)
PROTECTED_SPLITS = {"lockbox", "test", "heldout", "held_out", "outer", "untouched"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a frozen Traffic V4 model ladder on development validation: "
            "confidence/current controls, then raw drift, omega, z, or ROUTECERT. "
            "Calibration performance and protected splits are not used."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=DEFAULT_CONTRACT_ROOT)
    parser.add_argument("--analysis-module", type=Path, default=DEFAULT_ANALYSIS_MODULE)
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


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def load_analysis_module(path: Path):
    spec = importlib.util.spec_from_file_location("traffic_routecert_analysis140", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_logging(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("traffic_routecert_model_ladder")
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


def direction(column: str) -> str:
    if any(token in column for token in ("mse", "aurc", "risk50", "brier", "logloss")):
        return "negative"
    return "positive"


def summarize_bootstrap(replicates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    primary_p: dict[str, float] = {}
    for column in [value for value in replicates.columns if value != "replicate"]:
        values = pd.to_numeric(replicates[column], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(values) == 0:
            continue
        expected = direction(column)
        if expected == "negative":
            unfavorable = int(np.sum(values >= 0.0))
            favorable = values < 0.0
        else:
            unfavorable = int(np.sum(values <= 0.0))
            favorable = values > 0.0
        p_value = float((unfavorable + 1) / (len(values) + 1))
        if column in PRIMARY_COLUMNS:
            primary_p[column] = p_value
        rows.append(
            {
                "comparison": column,
                "family": "primary" if column in PRIMARY_COLUMNS else "secondary",
                "direction": expected,
                "n_valid": len(values),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "ci_lower_95": float(np.quantile(values, 0.025)),
                "ci_upper_95": float(np.quantile(values, 0.975)),
                "favorable_fraction": float(np.mean(favorable)),
                "p_one_sided": p_value,
            }
        )
    adjusted = holm_adjust(primary_p)
    for row in rows:
        row["holm_primary_p"] = adjusted.get(row["comparison"])
    return pd.DataFrame(rows)


def add_ladder_features(module, table: pd.DataFrame) -> pd.DataFrame:
    output = module.add_features(table)
    output["log_omega"] = np.log1p(
        np.maximum(output["omega_norm_reconstructed"].to_numpy(dtype=np.float64), 0.0)
    )
    output["log_z"] = np.log1p(
        np.maximum(output["z_norm_reconstructed"].to_numpy(dtype=np.float64), 0.0)
    )
    return output


def metric_rows_for_models(
    module,
    target: np.ndarray,
    severe: np.ndarray,
    continuous_predictions: dict[str, np.ndarray],
    binary_probabilities: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    continuous_rows = []
    binary_rows = []
    for name in MODEL_FEATURES:
        continuous_rows.append(
            {
                "model": name,
                **module.continuous_metrics(target, continuous_predictions[name]),
            }
        )
        binary_rows.append(
            {
                "model": name,
                **module.binary_metrics(severe, binary_probabilities[name]),
            }
        )
    return pd.DataFrame(continuous_rows), pd.DataFrame(binary_rows)


def main() -> None:
    args = parse_args()
    contract_root = resolve(args.contract_root)
    analysis_module_path = resolve(args.analysis_module)
    out_dir = resolve(args.out_dir)
    source_path = contract_root / "traffic_routecert_v4_episode_contract.csv"
    source_summary_path = contract_root / "summary.json"
    for path in (analysis_module_path, source_path, source_summary_path):
        if not path.exists():
            raise FileNotFoundError(path)

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {out_dir}; use --overwrite")
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(temporary)
    module = load_analysis_module(analysis_module_path)

    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    if not bool(source_summary.get("passed")):
        raise RuntimeError("Source ROUTECERT reconstruction did not pass")
    raw = pd.read_csv(source_path)
    splits = set(raw["split"].astype(str).str.lower().unique())
    if splits & PROTECTED_SPLITS:
        raise RuntimeError(f"Protected split present: {sorted(splits)}")
    if not {"inner_train", "validation", "calibration"}.issubset(splits):
        raise RuntimeError(f"Missing development split: {sorted(splits)}")

    development = add_ladder_features(
        module,
        raw.loc[raw["split"].isin(["inner_train", "validation"])].copy(),
    )
    inner = development.loc[development["split"].eq("inner_train")].sort_values("anchor_index").reset_index(drop=True)
    validation = development.loc[development["split"].eq("validation")].sort_values("anchor_index").reset_index(drop=True)
    target_name = "horizon_loss_displacement"
    inner_target = inner[target_name].to_numpy(dtype=np.float64)
    validation_target = validation[target_name].to_numpy(dtype=np.float64)
    severe_threshold = float(np.quantile(inner_target, 0.90))
    inner_severe = (inner_target >= severe_threshold).astype(np.int64)
    validation_severe = (validation_target >= severe_threshold).astype(np.int64)
    logger.info(
        "Model ladder start: inner=%d validation=%d calibration_performance_used=0",
        len(inner),
        len(validation),
    )

    ridge_models: dict[str, dict[str, Any]] = {}
    logistic_models: dict[str, dict[str, Any]] = {}
    continuous_predictions: dict[str, np.ndarray] = {}
    binary_probabilities: dict[str, np.ndarray] = {}
    selection_frames = []
    for name, features in MODEL_FEATURES.items():
        ridge_model, ridge_selection = module.select_ridge(inner, features, target_name)
        logistic_model, logistic_selection = module.select_logistic(inner, features, inner_severe)
        ridge_models[name] = ridge_model
        logistic_models[name] = logistic_model
        validation_matrix = validation.loc[:, features].to_numpy(dtype=np.float64)
        continuous_predictions[name] = module.predict_ridge(ridge_model, validation_matrix)
        binary_probabilities[name] = module.predict_logistic(logistic_model, validation_matrix)
        ridge_selection.insert(0, "model", name)
        ridge_selection.insert(1, "endpoint", "continuous")
        logistic_selection.insert(0, "model", name)
        logistic_selection.insert(1, "endpoint", "binary")
        selection_frames.extend([ridge_selection, logistic_selection])
    pd.concat(selection_frames, ignore_index=True, sort=False).to_csv(
        temporary / "inner_train_model_selection.csv", index=False
    )

    continuous_metrics, binary_metrics = metric_rows_for_models(
        module,
        validation_target,
        validation_severe,
        continuous_predictions,
        binary_probabilities,
    )
    continuous_metrics.to_csv(temporary / "validation_continuous_model_ladder.csv", index=False)
    binary_metrics.to_csv(temporary / "validation_binary_model_ladder.csv", index=False)

    direct_scores = {
        "confidence": validation["confidence_risk"].to_numpy(dtype=np.float64),
        "raw_graph_drift": validation["raw_graph_drift"].to_numpy(dtype=np.float64),
        "omega": validation["omega_norm_reconstructed"].to_numpy(dtype=np.float64),
        "z": validation["z_norm_reconstructed"].to_numpy(dtype=np.float64),
        "oracle_horizon_certificate": validation["certificate_oracle_horizon"].to_numpy(dtype=np.float64),
        "development_routecert": validation["certificate_routecert_development"].to_numpy(dtype=np.float64),
    }
    direct_rows = []
    for name, score in direct_scores.items():
        direct_rows.append({"score": name, **module.selective_metrics(validation_target, score)})
    pd.DataFrame(direct_rows).to_csv(temporary / "validation_direct_score_ladder.csv", index=False)

    predictions = validation[["episode_id", "anchor_index", "intended_regime", target_name]].copy()
    predictions["severe_failure"] = validation_severe
    for name in MODEL_FEATURES:
        predictions[f"continuous_{name}"] = continuous_predictions[name]
        predictions[f"probability_{name}"] = binary_probabilities[name]
    for name, score in direct_scores.items():
        predictions[f"direct_{name}"] = score
    predictions.to_csv(temporary / "validation_predictions.csv", index=False)

    rng = np.random.default_rng(args.seed)
    block_length = max(2, int(math.ceil(math.sqrt(len(inner)))))
    bootstrap_rows = []
    for replicate in range(args.bootstrap_replicates):
        index = module.moving_block_indices(len(validation), block_length, rng)
        target = validation_target[index]
        severe = validation_severe[index]
        core_continuous = module.continuous_metrics(target, continuous_predictions["core"][index])
        core_binary = module.binary_metrics(severe, binary_probabilities["core"][index])
        row: dict[str, float | int] = {"replicate": replicate}
        for candidate in CANDIDATES:
            candidate_continuous = module.continuous_metrics(target, continuous_predictions[candidate][index])
            candidate_binary = module.binary_metrics(severe, binary_probabilities[candidate][index])
            row[f"delta_mse_{candidate}_minus_core"] = candidate_continuous["mse"] - core_continuous["mse"]
            row[f"delta_spearman_{candidate}_minus_core"] = candidate_continuous["spearman"] - core_continuous["spearman"]
            row[f"delta_aurc_{candidate}_minus_core"] = candidate_continuous["aurc"] - core_continuous["aurc"]
            row[f"delta_risk50_{candidate}_minus_core"] = candidate_continuous["risk_at_50"] - core_continuous["risk_at_50"]
            row[f"delta_brier_{candidate}_minus_core"] = candidate_binary["brier"] - core_binary["brier"]
            row[f"delta_logloss_{candidate}_minus_core"] = candidate_binary["log_loss"] - core_binary["log_loss"]
            row[f"delta_auc_{candidate}_minus_core"] = candidate_binary["auc"] - core_binary["auc"]
            row[f"delta_ap_{candidate}_minus_core"] = candidate_binary["average_precision"] - core_binary["average_precision"]
        direct_confidence = module.selective_metrics(target, direct_scores["confidence"][index])
        direct_raw = module.selective_metrics(target, direct_scores["raw_graph_drift"][index])
        direct_routecert = module.selective_metrics(target, direct_scores["development_routecert"][index])
        row["delta_direct_aurc_routecert_minus_confidence"] = direct_routecert["aurc"] - direct_confidence["aurc"]
        row["delta_direct_risk50_routecert_minus_confidence"] = direct_routecert["risk_at_50"] - direct_confidence["risk_at_50"]
        row["delta_direct_aurc_routecert_minus_raw_drift"] = direct_routecert["aurc"] - direct_raw["aurc"]
        row["delta_direct_risk50_routecert_minus_raw_drift"] = direct_routecert["risk_at_50"] - direct_raw["risk_at_50"]
        bootstrap_rows.append(row)
        if replicate == 0 or (replicate + 1) % 1000 == 0 or replicate + 1 == args.bootstrap_replicates:
            logger.info("Bootstrap %d/%d", replicate + 1, args.bootstrap_replicates)
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(temporary / "paired_block_bootstrap_replicates.csv", index=False)
    bootstrap_summary = summarize_bootstrap(bootstrap)
    bootstrap_summary.to_csv(temporary / "paired_block_bootstrap_summary.csv", index=False)

    lookup = bootstrap_summary.set_index("comparison")
    success: dict[str, bool] = {}
    for metric in ("mse", "aurc", "risk50", "brier"):
        column = f"delta_{metric}_core_plus_routecert_minus_core"
        success[f"routecert_{metric}_gain"] = bool(
            float(lookup.loc[column, "ci_upper_95"]) < 0.0
            and float(lookup.loc[column, "holm_primary_p"]) < 0.05
        )
    success["confidence_complementarity_pass"] = bool(
        success["routecert_mse_gain"] and success["routecert_aurc_gain"]
    )

    serialized_models = {}
    for name, features in MODEL_FEATURES.items():
        serialized_models[name] = {
            "features": list(features),
            "ridge": module.serializable_model(ridge_models[name], features),
            "logistic": module.serializable_model(logistic_models[name], features),
        }
    write_json(temporary / "development_model_ladder.json", serialized_models)
    summary = {
        "created_utc": utc_now(),
        "scope": "inner-train model selection and validation comparison; calibration performance used=0; protected splits absent",
        "evidence_status": "development model-selection evidence; not a fresh lockbox result",
        "rows": {"inner_train": len(inner), "validation": len(validation), "calibration_performance_used": 0},
        "model_features": {name: list(features) for name, features in MODEL_FEATURES.items()},
        "severe_threshold_inner_q90": severe_threshold,
        "validation_severe_count": int(validation_severe.sum()),
        "bootstrap": {"replicates": args.bootstrap_replicates, "seed": args.seed, "block_length": block_length},
        "success": success,
        "interpretation_rules": {
            "core_plus_routecert_vs_core": "primary confidence/current-control complementarity",
            "core_plus_raw_drift_vs_core": "competing structural baseline increment",
            "direct_routecert_vs_raw_drift": "secondary head-to-head selective ranking",
            "routecert_beyond_raw_drift": "reported by experiment 140 and must remain labeled no incremental pass",
        },
    }
    write_json(temporary / "summary.json", summary)
    status_lines = [
        "# Traffic ROUTECERT V4 model ladder",
        "",
        f"Frozen at: {summary['created_utc']}",
        "",
        f"Decision: **{'CONFIDENCE_COMPLEMENTARITY_PASS' if success['confidence_complementarity_pass'] else 'NO_CONFIDENCE_COMPLEMENTARITY_PASS'}**",
        "",
        f"- Inner-train rows: {len(inner)}",
        f"- Validation rows: {len(validation)}",
        "- Calibration performance rows used: 0",
        f"- ROUTECERT continuous proper-score gain: {success['routecert_mse_gain']}",
        f"- ROUTECERT AURC gain: {success['routecert_aurc_gain']}",
        f"- ROUTECERT risk@50 gain: {success['routecert_risk50_gain']}",
        f"- ROUTECERT binary Brier gain: {success['routecert_brier_gain']}",
        "",
        "Experiment 140 remains the frozen stronger-baseline result: ROUTECERT did not add significantly beyond a baseline already containing raw graph drift.",
        "This ladder is development model selection and cannot be called a fresh lockbox result.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text("\n".join(status_lines) + "\n", encoding="utf-8")
    write_json(
        temporary / "source_manifest.json",
        {
            "contract_root": str(contract_root),
            "episode_contract_sha256": sha256_file(source_path),
            "source_summary_sha256": sha256_file(source_summary_path),
            "analysis_module": str(analysis_module_path),
            "analysis_module_sha256": sha256_file(analysis_module_path),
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
    manifest = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    pd.DataFrame(manifest).to_csv(temporary / "output_sha256.csv", index=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
