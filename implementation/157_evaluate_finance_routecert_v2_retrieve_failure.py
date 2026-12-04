from __future__ import annotations

import argparse
import hashlib
import json
import logging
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
DEFAULT_ROUTECERT = (
    ROOT
    / "reports_full"
    / "finance_routecert_v2_positive_subspace_expanded_grid"
)
DEFAULT_VALIDATION_AUDIT = (
    ROOT
    / "reports_full"
    / "finance_routecert_v2_validation_block_audit"
)
DEFAULT_OUT = (
    ROOT
    / "reports_full"
    / "finance_routecert_v2_retrieve_failure_validation"
)
ROLES = ("adapter_fit", "adapter_validation")
CHANNELS = ("total", "downside", "idiosyncratic")
EPS = 1e-12
PROTECTED_TOKENS = {
    "lockbox",
    "untouched",
    "outer",
    "heldout",
    "held_out",
    "holdout",
    "confirmatory",
    "final_test",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Frozen development validation of finance ROUTECERT v2 for the "
            "predeclared fixed-Retrieve absolute future-risk endpoint. Fits "
            "risk models on adapter_fit only and evaluates adapter_validation "
            "proper-score and selective-risk complementarity."
        )
    )
    parser.add_argument("--routecert-root", type=Path, default=DEFAULT_ROUTECERT)
    parser.add_argument(
        "--validation-audit-root", type=Path, default=DEFAULT_VALIDATION_AUDIT
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--alpha-grid", type=str, default="0,0.01,0.1,1,10,100"
    )
    parser.add_argument("--inner-validation-fraction", type=float, default=0.2)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260721)
    parser.add_argument("--bootstrap-block-length", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize(value: str) -> str:
    import re

    return re.sub(
        r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value.lower())
    ).strip("_")


def path_is_protected(path: Path) -> bool:
    value = normalize(str(path))
    return any(token in value for token in PROTECTED_TOKENS)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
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


def setup_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("finance_routecert_retrieve_failure")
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


def parse_grid(value: str) -> list[float]:
    result = sorted(
        {float(item.strip()) for item in value.split(",") if item.strip()}
    )
    if not result or min(result) < 0.0:
        raise ValueError(f"Invalid alpha grid: {value}")
    return result


def rankdata(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average").to_numpy(dtype=np.float64)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(np.asarray(x, dtype=np.float64))
    ry = rankdata(np.asarray(y, dtype=np.float64))
    if np.std(rx) <= EPS or np.std(ry) <= EPS:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def risk_metrics(
    target: np.ndarray,
    score: np.ndarray,
) -> dict[str, float]:
    target = np.asarray(target, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if len(target) != len(score) or len(target) < 2:
        raise ValueError("Risk metrics require at least two aligned rows")
    tie_breaker = np.arange(len(target), dtype=np.int64)
    order = np.lexsort((tie_breaker, score))
    ordered_target = target[order]
    cumulative = np.cumsum(ordered_target) / np.arange(1, len(target) + 1)
    coverage = np.arange(1, len(target) + 1, dtype=np.float64) / len(target)
    aurc = float(np.trapz(cumulative, coverage) / (coverage[-1] - coverage[0]))
    result = {
        "n": int(len(target)),
        "mse": float(np.mean((score - target) ** 2)),
        "spearman": spearman(score, target),
        "aurc": aurc,
    }
    for value in (0.2, 0.5, 0.8):
        count = max(1, int(np.ceil(value * len(target))))
        result[f"risk_at_{int(100 * value)}"] = float(
            np.mean(ordered_target[:count])
        )
        result[f"accepted_at_{int(100 * value)}"] = count
    return result


def fit_ridge(
    features: np.ndarray,
    target: np.ndarray,
    alpha: float,
) -> dict[str, np.ndarray | float]:
    features = np.asarray(features, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    median = np.nanmedian(features, axis=0)
    filled = np.where(np.isfinite(features), features, median[None, :])
    mean = np.mean(filled, axis=0)
    scale = np.std(filled, axis=0)
    scale = np.maximum(scale, EPS)
    design = (filled - mean) / scale
    target_mean = float(np.mean(target))
    centered = target - target_mean
    if alpha <= EPS:
        # The frozen feature ladder intentionally contains correlated controls.
        # At alpha=0, use the unique minimum-norm least-squares prediction
        # instead of requiring an invertible Gram matrix.
        coefficient = np.linalg.lstsq(
            design,
            centered,
            rcond=None,
        )[0]
    else:
        gram = design.T @ design + alpha * np.eye(design.shape[1])
        right_hand_side = design.T @ centered
        try:
            coefficient = np.linalg.solve(gram, right_hand_side)
        except np.linalg.LinAlgError:
            # Defensive numerical fallback; the ridge objective and alpha are
            # unchanged.  This branch should be rare for alpha>0.
            coefficient = np.linalg.lstsq(
                gram,
                right_hand_side,
                rcond=None,
            )[0]
    return {
        "median": median,
        "mean": mean,
        "scale": scale,
        "target_mean": target_mean,
        "coefficient": coefficient,
        "alpha": float(alpha),
    }


def predict_ridge(
    model: dict[str, np.ndarray | float],
    features: np.ndarray,
) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    median = np.asarray(model["median"], dtype=np.float64)
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    coefficient = np.asarray(model["coefficient"], dtype=np.float64)
    filled = np.where(np.isfinite(features), features, median[None, :])
    design = (filled - mean) / scale
    return design @ coefficient + float(model["target_mean"])


def select_alpha_chronologically(
    table: pd.DataFrame,
    features: list[str],
    target_name: str,
    alpha_grid: list[float],
    inner_validation_fraction: float,
) -> tuple[float, pd.DataFrame]:
    ordered = table.sort_values("source_time", kind="mergesort").reset_index(
        drop=True
    )
    split = int(np.floor((1.0 - inner_validation_fraction) * len(ordered)))
    split = min(max(split, 2), len(ordered) - 2)
    train = ordered.iloc[:split]
    validation = ordered.iloc[split:]
    rows: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        model = fit_ridge(
            train[features].to_numpy(dtype=np.float64),
            train[target_name].to_numpy(dtype=np.float64),
            alpha,
        )
        prediction = predict_ridge(
            model, validation[features].to_numpy(dtype=np.float64)
        )
        mse = float(
            np.mean((prediction - validation[target_name].to_numpy()) ** 2)
        )
        rows.append(
            {
                "alpha": alpha,
                "inner_train_dates": len(train),
                "inner_validation_dates": len(validation),
                "inner_validation_mse": mse,
            }
        )
    results = pd.DataFrame(rows).sort_values(
        ["inner_validation_mse", "alpha"], kind="mergesort"
    )
    return float(results.iloc[0]["alpha"]), results


def circular_indices(
    rng: np.random.Generator,
    length: int,
    block_length: int,
) -> np.ndarray:
    pieces: list[np.ndarray] = []
    count = 0
    while count < length:
        start = int(rng.integers(0, length))
        block = (start + np.arange(block_length)) % length
        pieces.append(block)
        count += len(block)
    return np.concatenate(pieces)[:length]


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for index, name in enumerate(ordered):
        value = min(1.0, (total - index) * p_values[name])
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def aggregate_daily(entity: pd.DataFrame) -> pd.DataFrame:
    for channel in CHANNELS:
        entity[f"retrieve_sq_{channel}"] = (
            entity[f"memory_{channel}"] - entity[f"target_{channel}"]
        ) ** 2
    entity["retrieve_future_mse"] = entity[
        [f"retrieve_sq_{channel}" for channel in CHANNELS]
    ].mean(axis=1)
    mean_columns = [
        "b_norm",
        "omega_norm",
        "z_norm",
        "conditional_certificate",
        *[f"memory_{channel}" for channel in CHANNELS],
        *[f"current_{channel}" for channel in CHANNELS],
    ]
    grouped = entity.groupby(
        ["source_time", "development_role"], sort=True, observed=True
    )
    means = grouped[mean_columns + ["retrieve_future_mse"]].mean()
    means = means.rename(
        columns={column: f"{column}_mean" for column in mean_columns}
    )
    means = means.rename(columns={"retrieve_future_mse": "target_retrieve_mse"})
    standard = grouped[
        [f"memory_{channel}" for channel in CHANNELS]
        + [f"current_{channel}" for channel in CHANNELS]
    ].std(ddof=0)
    standard = standard.add_suffix("_std")
    quantile_columns = [
        "b_norm",
        "omega_norm",
        "z_norm",
        "conditional_certificate",
    ]
    quantiles = grouped[quantile_columns].quantile(0.90).add_suffix("_q90")
    counts = grouped.agg(
        entity_rows=("entity_id", "size"),
        retained_fraction=("retained", "mean"),
    )
    result = (
        means.join(standard)
        .join(quantiles)
        .join(counts)
        .reset_index()
    )
    for column in (
        "b_norm_mean",
        "omega_norm_mean",
        "z_norm_mean",
        "conditional_certificate_mean",
        "b_norm_q90",
        "omega_norm_q90",
        "z_norm_q90",
        "conditional_certificate_q90",
        "entity_rows",
    ):
        result[f"log1p_{column}"] = np.log1p(np.maximum(result[column], 0.0))
    return result


def main() -> None:
    args = parse_args()
    routecert_root = resolve(args.routecert_root)
    audit_root = resolve(args.validation_audit_root)
    out_dir = resolve(args.out_dir)
    if any(path_is_protected(path) for path in (routecert_root, audit_root, out_dir)):
        raise RuntimeError("Protected path refused")
    if args.bootstrap_block_length < 5:
        raise ValueError("Block length cannot be shorter than the five-session horizon")
    if not 0.1 <= args.inner_validation_fraction <= 0.4:
        raise ValueError("Inner validation fraction must lie in [0.1, 0.4]")
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_dir}; use --overwrite")
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(temporary / "audit.log")
    source_summary = json.loads(
        (routecert_root / "summary.json").read_text(encoding="utf-8")
    )
    validation_audit = json.loads(
        (audit_root / "summary.json").read_text(encoding="utf-8")
    )
    if source_summary.get("final_rank") != 1:
        raise RuntimeError("Frozen rank must equal one")
    if not np.isclose(source_summary.get("final_lambda"), 0.0):
        raise RuntimeError("Frozen lambda must equal zero")
    if not np.isclose(source_summary.get("final_nu"), 0.3):
        raise RuntimeError("Frozen nu must equal 0.3")
    if validation_audit.get("decision") != "BOUNDARY_VALIDATION_GAIN_NOT_BLOCK_STABLE":
        raise RuntimeError("Unexpected posterior validation-audit decision")
    expected_hash = validation_audit.get("source_summary_sha256")
    actual_hash = sha256_file(routecert_root / "summary.json")
    if expected_hash != actual_hash:
        raise RuntimeError("Validation audit does not match the ROUTECERT source")
    logger.info("Load fit/validation entity certificate only")
    entity_path = routecert_root / "selected_entity_certificate.parquet"
    columns = [
        "source_time",
        "development_role",
        "entity_id",
        "retained",
        "b_norm",
        "omega_norm",
        "z_norm",
        "conditional_certificate",
        *[f"memory_{channel}" for channel in CHANNELS],
        *[f"current_{channel}" for channel in CHANNELS],
        *[f"target_{channel}" for channel in CHANNELS],
    ]
    entity = pd.read_parquet(
        entity_path,
        columns=columns,
        filters=[("development_role", "in", list(ROLES))],
    )
    entity["source_time"] = pd.to_datetime(entity["source_time"]).dt.normalize()
    roles = set(entity["development_role"].astype(str).unique())
    if roles != set(ROLES):
        raise RuntimeError(f"Unexpected role set: {roles}")
    if not entity["retained"].map(bool).all():
        entity = entity.loc[entity["retained"].map(bool)].copy()
    daily = aggregate_daily(entity)
    del entity
    mechanism = pd.read_csv(
        routecert_root / "selected_daily_mechanism.csv",
        usecols=[
            "source_time",
            "development_role",
            "operator_defect_fro",
        ],
        parse_dates=["source_time"],
    )
    mechanism = mechanism.loc[
        mechanism["development_role"].astype(str).isin(ROLES)
    ].copy()
    if mechanism.duplicated(["source_time", "development_role"]).any():
        raise RuntimeError("Daily mechanism key is not unique")
    mechanism["log1p_operator_defect_fro"] = np.log1p(
        np.maximum(mechanism["operator_defect_fro"], 0.0)
    )
    daily = daily.merge(
        mechanism,
        on=["source_time", "development_role"],
        how="left",
        validate="one_to_one",
    ).sort_values("source_time", kind="mergesort")
    control_features = [
        *[f"memory_{channel}_mean" for channel in CHANNELS],
        *[f"current_{channel}_mean" for channel in CHANNELS],
        *[f"memory_{channel}_std" for channel in CHANNELS],
        *[f"current_{channel}_std" for channel in CHANNELS],
        "log1p_b_norm_mean",
        "log1p_b_norm_q90",
        "retained_fraction",
        "log1p_entity_rows",
    ]
    model_features = {
        "current_controls": control_features,
        "controls_raw_drift": control_features + ["log1p_operator_defect_fro"],
        "controls_omega": control_features
        + ["log1p_omega_norm_mean", "log1p_omega_norm_q90"],
        "controls_z": control_features
        + ["log1p_z_norm_mean", "log1p_z_norm_q90"],
        "controls_routecert": control_features
        + [
            "log1p_omega_norm_mean",
            "log1p_omega_norm_q90",
            "log1p_z_norm_mean",
            "log1p_z_norm_q90",
            "log1p_conditional_certificate_mean",
            "log1p_conditional_certificate_q90",
        ],
    }
    fit = daily.loc[daily["development_role"] == "adapter_fit"].copy()
    validation = daily.loc[
        daily["development_role"] == "adapter_validation"
    ].copy()
    if len(validation) != 68:
        raise RuntimeError(f"Expected 68 validation dates, got {len(validation)}")
    if not np.isfinite(
        daily["target_retrieve_mse"].to_numpy(dtype=np.float64)
    ).all():
        raise RuntimeError("Non-finite fixed-Retrieve endpoint")
    all_features = sorted(
        {item for values in model_features.values() for item in values}
    )
    for feature in all_features:
        if not np.isfinite(fit[feature].to_numpy(dtype=np.float64)).any():
            raise RuntimeError(f"Feature has no finite fit value: {feature}")
    alpha_grid = parse_grid(args.alpha_grid)
    predictions = validation[
        ["source_time", "development_role", "target_retrieve_mse"]
    ].copy()
    alpha_rows: list[pd.DataFrame] = []
    metrics_rows: list[dict[str, Any]] = []
    for model_name, features in model_features.items():
        selected_alpha, alpha_table = select_alpha_chronologically(
            fit,
            features,
            "target_retrieve_mse",
            alpha_grid,
            args.inner_validation_fraction,
        )
        alpha_table.insert(0, "model", model_name)
        alpha_table["selected"] = np.isclose(alpha_table["alpha"], selected_alpha)
        alpha_rows.append(alpha_table)
        model = fit_ridge(
            fit[features].to_numpy(dtype=np.float64),
            fit["target_retrieve_mse"].to_numpy(dtype=np.float64),
            selected_alpha,
        )
        score = predict_ridge(
            model, validation[features].to_numpy(dtype=np.float64)
        )
        predictions[model_name] = score
        metrics = risk_metrics(
            validation["target_retrieve_mse"].to_numpy(dtype=np.float64), score
        )
        metrics_rows.append(
            {
                "model": model_name,
                "selected_alpha": selected_alpha,
                "feature_count": len(features),
                **metrics,
            }
        )
        logger.info(
            "%s alpha=%.6g MSE=%.10g AURC=%.10g risk50=%.10g",
            model_name,
            selected_alpha,
            metrics["mse"],
            metrics["aurc"],
            metrics["risk_at_50"],
        )
    alpha_results = pd.concat(alpha_rows, ignore_index=True)
    metric_table = pd.DataFrame(metrics_rows)
    target = validation["target_retrieve_mse"].to_numpy(dtype=np.float64)
    comparisons = {
        "routecert_minus_controls": ("controls_routecert", "current_controls"),
        "routecert_minus_raw_drift": ("controls_routecert", "controls_raw_drift"),
    }
    rng = np.random.default_rng(args.bootstrap_seed)
    bootstrap_rows: list[dict[str, Any]] = []
    for replicate in range(args.bootstrap_replicates):
        indices = circular_indices(
            rng, len(validation), args.bootstrap_block_length
        )
        row: dict[str, Any] = {"replicate": replicate}
        for prefix, (routecert_name, baseline_name) in comparisons.items():
            routecert_score = predictions[routecert_name].to_numpy()[indices]
            baseline_score = predictions[baseline_name].to_numpy()[indices]
            sampled_target = target[indices]
            routecert_metrics = risk_metrics(sampled_target, routecert_score)
            baseline_metrics = risk_metrics(sampled_target, baseline_score)
            for metric_name in ("mse", "aurc", "risk_at_50"):
                row[f"{prefix}_{metric_name}"] = (
                    routecert_metrics[metric_name] - baseline_metrics[metric_name]
                )
        bootstrap_rows.append(row)
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap_summary: list[dict[str, Any]] = []
    p_values: dict[str, float] = {}
    for column in [item for item in bootstrap.columns if item != "replicate"]:
        values = bootstrap[column].to_numpy(dtype=np.float64)
        p_value = float((np.sum(values >= 0.0) + 1) / (len(values) + 1))
        p_values[column] = p_value
        bootstrap_summary.append(
            {
                "comparison": column,
                "mean_delta": float(np.mean(values)),
                "ci_lower_95": float(np.quantile(values, 0.025)),
                "ci_upper_95": float(np.quantile(values, 0.975)),
                "favorable_fraction": float(np.mean(values < 0.0)),
                "p_one_sided": p_value,
            }
        )
    primary_names = [
        f"routecert_minus_controls_{metric}"
        for metric in ("mse", "aurc", "risk_at_50")
    ]
    adjusted = holm_adjust({name: p_values[name] for name in primary_names})
    for row in bootstrap_summary:
        row["holm_primary_p"] = adjusted.get(row["comparison"], np.nan)
    bootstrap_summary_frame = pd.DataFrame(bootstrap_summary)
    summary_lookup = bootstrap_summary_frame.set_index("comparison")
    primary_checks = {}
    for name in primary_names:
        primary_checks[f"{name}_ci_upper_below_zero"] = bool(
            summary_lookup.loc[name, "ci_upper_95"] < 0.0
        )
        primary_checks[f"{name}_holm_below_0_05"] = bool(
            summary_lookup.loc[name, "holm_primary_p"] < 0.05
        )
    hard_checks = {
        "frozen_rank_lambda_nu_verified": True,
        "adapter_fit_only_model_fitting": True,
        "adapter_validation_dates_equal_68": len(validation) == 68,
        "block_length_not_shorter_than_horizon": args.bootstrap_block_length >= 5,
        "no_calibration_or_lockbox_role_used": set(daily["development_role"].unique())
        == set(ROLES),
        **primary_checks,
    }
    if all(hard_checks.values()):
        decision = "PASS_RETRIEVE_FAILURE_COMPLEMENTARITY_DEVELOPMENT_ONLY"
    else:
        decision = "BOUNDARY_RETRIEVE_FAILURE_COMPLEMENTARITY_NOT_ESTABLISHED"
    alpha_results.to_csv(temporary / "fit_only_alpha_selection.csv", index=False)
    daily.to_csv(temporary / "fit_validation_daily_contract.csv", index=False)
    predictions.to_csv(temporary / "validation_predictions.csv", index=False)
    metric_table.to_csv(temporary / "validation_metrics.csv", index=False)
    bootstrap.to_csv(temporary / "validation_block_bootstrap.csv", index=False)
    bootstrap_summary_frame.to_csv(
        temporary / "validation_block_bootstrap_summary.csv", index=False
    )
    summary = {
        "created_utc": utc_now(),
        "decision": decision,
        "scope": (
            "Development-only predeclared fixed-Retrieve future-MSE reliability "
            "evaluation. Risk models and alpha selection use adapter_fit only; "
            "adapter_validation is evaluated once; calibration and lockbox are unused."
        ),
        "endpoint": (
            "daily mean across retained entities and total/downside/idiosyncratic "
            "channels of fixed-Retrieve five-session future squared error"
        ),
        "fit_dates": int(len(fit)),
        "validation_dates": int(len(validation)),
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_block_length": args.bootstrap_block_length,
        "model_features": model_features,
        "validation_metrics": metric_table.to_dict(orient="records"),
        "bootstrap_summary": bootstrap_summary_frame.to_dict(orient="records"),
        "hard_checks": hard_checks,
        "source_routecert_summary_sha256": actual_hash,
        "source_validation_audit_sha256": sha256_file(audit_root / "summary.json"),
        "limitations": [
            "Development validation only; no fresh prospective lockbox exists.",
            "The point-risk forecaster has no native predictive interval, so current/history controls replace a native confidence baseline.",
            "The three-risk state is a safe retrofit rather than the final d>3 graph-memory encoder.",
            "This evaluates reliability of fixed Retrieve, not return direction, portfolio utility, or action selection.",
        ],
    }
    write_json(temporary / "summary.json", summary)
    status_lines = [
        "# Finance ROUTECERT v2 fixed-Retrieve failure validation",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "Evidence status: **DEVELOPMENT VALIDATION ONLY; NO FRESH LOCKBOX**",
        "",
        f"- Fit dates: {len(fit)}",
        f"- Validation dates: {len(validation)}",
        f"- Bootstrap replicates: {args.bootstrap_replicates}",
        f"- Moving-block length: {args.bootstrap_block_length}",
        "",
        "The primary family compares controls plus ROUTECERT with frozen current/history controls for future fixed-Retrieve MSE prediction, AURC, and risk at 50% coverage. All three CI and Holm conditions must pass.",
        "",
        "This is not calibration, not a lockbox, and not a trading result.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    write_json(
        temporary / "environment.json",
        {
            "created_utc": utc_now(),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    manifest: list[dict[str, Any]] = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(manifest).to_csv(temporary / "output_sha256.csv", index=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
