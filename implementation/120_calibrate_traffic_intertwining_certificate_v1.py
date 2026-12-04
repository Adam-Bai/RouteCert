from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from scipy.stats import spearmanr

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_prelockbox"
    / "episode_certificate_analysis_table.csv"
)

DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_certificate_calibration_v1"
)

SEED = 20260717

TARGET = "future_log_excess_ratio"

BASELINE_FEATURES = [
    "negative_confidence",
    "log_current_error",
]

AUGMENTED_FEATURES = [
    "negative_confidence",
    "log_current_error",
    "log_structural_certificate",
]

RIDGE_ALPHAS = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0,
]

COVERAGE_GRID = np.asarray(
    [
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        1.00,
    ],
    dtype=np.float64,
)

OPERATING_COVERAGES = [
    0.20,
    0.50,
    0.80,
]

SEVERE_FAILURE_QUANTILE = 0.80

EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate and freeze the pre-lockbox traffic "
            "intertwining reliability certificate."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(
                1024 * 1024
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def write_json(
    path: Path,
    payload: Any,
) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def safe_spearman(
    y_true: np.ndarray,
    score: np.ndarray,
) -> float:
    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    score = np.asarray(
        score,
        dtype=np.float64,
    )

    mask = (
        np.isfinite(y_true)
        & np.isfinite(score)
    )

    y_true = y_true[mask]
    score = score[mask]

    if (
        len(y_true) < 3
        or np.std(y_true) <= EPS
        or np.std(score) <= EPS
    ):
        return float("nan")

    return float(
        spearmanr(
            y_true,
            score,
        ).statistic
    )


def risk_coverage_curve(
    y_true: np.ndarray,
    risk_score: np.ndarray,
    coverage_grid: np.ndarray = COVERAGE_GRID,
) -> pd.DataFrame:
    """
    Lower predicted risk is accepted first.

    At coverage c, retain the lowest-risk ceil(c*n) episodes
    and report their mean realized continuous risk.
    """
    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    risk_score = np.asarray(
        risk_score,
        dtype=np.float64,
    )

    if len(y_true) != len(risk_score):
        raise ValueError(
            "Target and score lengths differ."
        )

    order = np.argsort(
        risk_score,
        kind="mergesort",
    )

    sorted_risk = y_true[order]

    rows = []

    for coverage in coverage_grid:
        count = max(
            1,
            int(
                np.ceil(
                    coverage
                    * len(sorted_risk)
                )
            ),
        )

        accepted = sorted_risk[:count]

        rows.append(
            {
                "coverage": float(
                    coverage
                ),
                "accepted_count": int(
                    count
                ),
                "selective_risk_mean": float(
                    np.mean(
                        accepted
                    )
                ),
                "selective_risk_median": float(
                    np.median(
                        accepted
                    )
                ),
                "selective_risk_q90": float(
                    np.quantile(
                        accepted,
                        0.90,
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def normalized_aurc(
    curve: pd.DataFrame,
) -> float:
    coverage = curve[
        "coverage"
    ].to_numpy(
        dtype=np.float64
    )

    risk = curve[
        "selective_risk_mean"
    ].to_numpy(
        dtype=np.float64
    )

    if hasattr(
        np,
        "trapezoid",
    ):
        area = float(
            np.trapezoid(
                risk,
                coverage,
            )
        )

    else:
        area = float(
            np.trapz(
                risk,
                coverage,
            )
        )

    width = float(
        coverage[-1]
        - coverage[0]
    )

    return area / max(
        width,
        EPS,
    )


def make_ridge_model(
    alpha: float,
    features: list[str],
) -> Pipeline:
    del features

    return Pipeline(
        steps=[
            (
                "scale",
                StandardScaler(),
            ),
            (
                "ridge",
                Ridge(
                    alpha=alpha,
                ),
            ),
        ]
    )


def evaluate_continuous_score(
    *,
    split_name: str,
    score_name: str,
    y_true: np.ndarray,
    score: np.ndarray,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
]:
    curve = risk_coverage_curve(
        y_true,
        score,
    )

    curve.insert(
        0,
        "split",
        split_name,
    )

    curve.insert(
        1,
        "score_name",
        score_name,
    )

    metrics = {
        "split": split_name,
        "score_name": score_name,
        "n": int(
            len(y_true)
        ),
        "spearman": safe_spearman(
            y_true,
            score,
        ),
        "mse": float(
            mean_squared_error(
                y_true,
                score,
            )
        ),
        "aurc": normalized_aurc(
            curve
        ),
        "risk_at_20": float(
            curve.loc[
                np.isclose(
                    curve["coverage"],
                    0.20,
                ),
                "selective_risk_mean",
            ].iloc[0]
        ),
        "risk_at_50": float(
            curve.loc[
                np.isclose(
                    curve["coverage"],
                    0.50,
                ),
                "selective_risk_mean",
            ].iloc[0]
        ),
        "risk_at_80": float(
            curve.loc[
                np.isclose(
                    curve["coverage"],
                    0.80,
                ),
                "selective_risk_mean",
            ].iloc[0]
        ),
    }

    return metrics, curve


def tune_ridge(
    *,
    name: str,
    features: list[str],
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[
    float,
    pd.DataFrame,
]:
    rows = []

    x_train = train[
        features
    ]

    y_train = train[
        TARGET
    ].to_numpy(
        dtype=np.float64
    )

    x_validation = validation[
        features
    ]

    y_validation = validation[
        TARGET
    ].to_numpy(
        dtype=np.float64
    )

    for alpha in RIDGE_ALPHAS:
        model = make_ridge_model(
            alpha,
            features,
        )

        model.fit(
            x_train,
            y_train,
        )

        prediction = np.maximum(
            model.predict(
                x_validation
            ),
            0.0,
        )

        curve = risk_coverage_curve(
            y_validation,
            prediction,
        )

        rows.append(
            {
                "model_name": name,
                "alpha": alpha,
                "validation_aurc": (
                    normalized_aurc(
                        curve
                    )
                ),
                "validation_spearman": (
                    safe_spearman(
                        y_validation,
                        prediction,
                    )
                ),
                "validation_mse": float(
                    mean_squared_error(
                        y_validation,
                        prediction,
                    )
                ),
            }
        )

    results = pd.DataFrame(
        rows
    )

    # Primary selection criterion: minimum validation AURC.
    # Tie-breakers: larger Spearman, then lower MSE, then
    # stronger regularization.
    results = results.sort_values(
        by=[
            "validation_aurc",
            "validation_spearman",
            "validation_mse",
            "alpha",
        ],
        ascending=[
            True,
            False,
            True,
            False,
        ],
    ).reset_index(
        drop=True
    )

    selected_alpha = float(
        results.loc[
            0,
            "alpha",
        ]
    )

    results[
        "selected"
    ] = False

    results.loc[
        0,
        "selected",
    ] = True

    return (
        selected_alpha,
        results,
    )


def fit_final_model(
    *,
    features: list[str],
    alpha: float,
    development: pd.DataFrame,
) -> Pipeline:
    model = make_ridge_model(
        alpha,
        features,
    )

    model.fit(
        development[
            features
        ],
        development[
            TARGET
        ],
    )

    return model


def calibration_operating_thresholds(
    calibrated_score: np.ndarray,
) -> dict[str, float]:
    thresholds = {}

    for coverage in OPERATING_COVERAGES:
        thresholds[
            f"coverage_{int(100 * coverage)}"
        ] = float(
            np.quantile(
                calibrated_score,
                coverage,
                method="linear",
            )
        )

    return thresholds


def binary_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
) -> dict[str, float | None]:
    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )

    probability = np.clip(
        np.asarray(
            probability,
            dtype=np.float64,
        ),
        1e-6,
        1.0 - 1e-6,
    )

    if len(np.unique(y_true)) < 2:
        return {
            "auc": None,
            "average_precision": None,
            "log_loss": None,
        }

    return {
        "auc": float(
            roc_auc_score(
                y_true,
                probability,
            )
        ),
        "average_precision": float(
            average_precision_score(
                y_true,
                probability,
            )
        ),
        "log_loss": float(
            log_loss(
                y_true,
                probability,
            )
        ),
    }


def main() -> None:
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            args.input
        )

    if (
        args.out_dir.exists()
        and any(
            args.out_dir.iterdir()
        )
        and not args.overwrite
    ):
        raise FileExistsError(
            f"{args.out_dir} is non-empty. "
            "Use --overwrite or a new directory."
        )

    args.out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    table = pd.read_csv(
        args.input
    )

    required_columns = set(
        [
            "split",
            "episode_id",
            "anchor_index",
            "timestamp_ns",
            TARGET,
            "negative_confidence",
            "log_current_error",
            "log_structural_certificate",
            "log_raw_graph_drift",
            "log_operator_defect",
            "log_evidence_defect",
            "certificate_structural_only",
        ]
    )

    missing = sorted(
        required_columns
        - set(table.columns)
    )

    if missing:
        raise KeyError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    expected_splits = {
        "inner_train",
        "validation",
        "calibration",
    }

    actual_splits = set(
        table["split"]
    )

    if actual_splits != expected_splits:
        raise RuntimeError(
            "Pre-lockbox input must contain exactly "
            f"{sorted(expected_splits)}, got "
            f"{sorted(actual_splits)}."
        )

    if "lockbox" in actual_splits:
        raise RuntimeError(
            "Lockbox data detected. Calibration aborted."
        )

    if len(table) != 1440:
        raise RuntimeError(
            f"Expected 1440 rows, got {len(table)}."
        )

    if not table["episode_id"].is_unique:
        raise RuntimeError(
            "episode_id is not unique."
        )

    if not table["anchor_index"].is_unique:
        raise RuntimeError(
            "anchor_index is not unique."
        )

    numeric_columns = sorted(
        required_columns
        - {
            "split",
        }
    )

    finite = np.isfinite(
        table[
            numeric_columns
        ].to_numpy(
            dtype=np.float64
        )
    )

    if not finite.all():
        raise RuntimeError(
            "Non-finite values detected."
        )

    train = table.loc[
        table["split"]
        .eq("inner_train")
    ].copy()

    validation = table.loc[
        table["split"]
        .eq("validation")
    ].copy()

    calibration = table.loc[
        table["split"]
        .eq("calibration")
    ].copy()

    development = pd.concat(
        [
            train,
            validation,
        ],
        axis=0,
        ignore_index=True,
    )

    # ========================================================
    # Model selection: inner_train -> validation
    # ========================================================

    baseline_alpha, baseline_tuning = tune_ridge(
        name="baseline_ridge",
        features=BASELINE_FEATURES,
        train=train,
        validation=validation,
    )

    augmented_alpha, augmented_tuning = tune_ridge(
        name="augmented_ridge",
        features=AUGMENTED_FEATURES,
        train=train,
        validation=validation,
    )

    tuning = pd.concat(
        [
            baseline_tuning,
            augmented_tuning,
        ],
        axis=0,
        ignore_index=True,
    )

    tuning.to_csv(
        args.out_dir
        / "ridge_validation_tuning.csv",
        index=False,
    )

    # ========================================================
    # Validation diagnostics
    # ========================================================

    baseline_validation_model = fit_final_model(
        features=BASELINE_FEATURES,
        alpha=baseline_alpha,
        development=train,
    )

    augmented_validation_model = fit_final_model(
        features=AUGMENTED_FEATURES,
        alpha=augmented_alpha,
        development=train,
    )

    validation_scores = {
        "negative_confidence":
            validation[
                "negative_confidence"
            ].to_numpy(
                dtype=np.float64
            ),

        "current_error":
            validation[
                "log_current_error"
            ].to_numpy(
                dtype=np.float64
            ),

        "raw_graph_drift":
            validation[
                "log_raw_graph_drift"
            ].to_numpy(
                dtype=np.float64
            ),

        "operator_defect":
            validation[
                "log_operator_defect"
            ].to_numpy(
                dtype=np.float64
            ),

        "evidence_defect":
            validation[
                "log_evidence_defect"
            ].to_numpy(
                dtype=np.float64
            ),

        "structural_certificate":
            validation[
                "log_structural_certificate"
            ].to_numpy(
                dtype=np.float64
            ),

        "baseline_ridge":
            np.maximum(
                baseline_validation_model.predict(
                    validation[
                        BASELINE_FEATURES
                    ]
                ),
                0.0,
            ),

        "augmented_ridge":
            np.maximum(
                augmented_validation_model.predict(
                    validation[
                        AUGMENTED_FEATURES
                    ]
                ),
                0.0,
            ),
    }

    validation_metric_rows = []
    validation_curves = []

    y_validation = validation[
        TARGET
    ].to_numpy(
        dtype=np.float64
    )

    for score_name, score in (
        validation_scores.items()
    ):
        metrics, curve = evaluate_continuous_score(
            split_name="validation",
            score_name=score_name,
            y_true=y_validation,
            score=score,
        )

        validation_metric_rows.append(
            metrics
        )

        validation_curves.append(
            curve
        )

    validation_metrics = pd.DataFrame(
        validation_metric_rows
    ).sort_values(
        by=[
            "aurc",
            "spearman",
        ],
        ascending=[
            True,
            False,
        ],
    )

    validation_metrics.to_csv(
        args.out_dir
        / "validation_continuous_metrics.csv",
        index=False,
    )

    pd.concat(
        validation_curves,
        axis=0,
        ignore_index=True,
    ).to_csv(
        args.out_dir
        / "validation_risk_coverage_curves.csv",
        index=False,
    )

    # ========================================================
    # Refit selected models on inner_train + validation.
    # Calibration is not used to fit predictor coefficients.
    # ========================================================

    baseline_model = fit_final_model(
        features=BASELINE_FEATURES,
        alpha=baseline_alpha,
        development=development,
    )

    augmented_model = fit_final_model(
        features=AUGMENTED_FEATURES,
        alpha=augmented_alpha,
        development=development,
    )

    baseline_calibration_raw = np.maximum(
        baseline_model.predict(
            calibration[
                BASELINE_FEATURES
            ]
        ),
        0.0,
    )

    augmented_calibration_raw = np.maximum(
        augmented_model.predict(
            calibration[
                AUGMENTED_FEATURES
            ]
        ),
        0.0,
    )

    certificate_calibration_raw = calibration[
        "log_structural_certificate"
    ].to_numpy(
        dtype=np.float64
    )

    y_calibration = calibration[
        TARGET
    ].to_numpy(
        dtype=np.float64
    )

    # ========================================================
    # Calibration-only monotone mapping.
    #
    # This mapping is frozen here and evaluated only once on
    # the future lockbox.
    # ========================================================

    baseline_isotonic = IsotonicRegression(
        y_min=0.0,
        increasing=True,
        out_of_bounds="clip",
    )

    augmented_isotonic = IsotonicRegression(
        y_min=0.0,
        increasing=True,
        out_of_bounds="clip",
    )

    certificate_isotonic = IsotonicRegression(
        y_min=0.0,
        increasing=True,
        out_of_bounds="clip",
    )

    baseline_isotonic.fit(
        baseline_calibration_raw,
        y_calibration,
    )

    augmented_isotonic.fit(
        augmented_calibration_raw,
        y_calibration,
    )

    certificate_isotonic.fit(
        certificate_calibration_raw,
        y_calibration,
    )

    baseline_calibrated = (
        baseline_isotonic.predict(
            baseline_calibration_raw
        )
    )

    augmented_calibrated = (
        augmented_isotonic.predict(
            augmented_calibration_raw
        )
    )

    certificate_calibrated = (
        certificate_isotonic.predict(
            certificate_calibration_raw
        )
    )

    # ========================================================
    # Freeze severe-failure endpoint.
    # ========================================================

    severe_threshold = float(
        np.quantile(
            y_calibration,
            SEVERE_FAILURE_QUANTILE,
            method="linear",
        )
    )

    y_severe_calibration = (
        y_calibration
        >= severe_threshold
    ).astype(
        np.int64
    )

    baseline_platt = LogisticRegression(
        max_iter=5000,
        random_state=SEED,
    )

    augmented_platt = LogisticRegression(
        max_iter=5000,
        random_state=SEED,
    )

    certificate_platt = LogisticRegression(
        max_iter=5000,
        random_state=SEED,
    )

    baseline_platt.fit(
        baseline_calibration_raw.reshape(
            -1,
            1,
        ),
        y_severe_calibration,
    )

    augmented_platt.fit(
        augmented_calibration_raw.reshape(
            -1,
            1,
        ),
        y_severe_calibration,
    )

    certificate_platt.fit(
        certificate_calibration_raw.reshape(
            -1,
            1,
        ),
        y_severe_calibration,
    )

    baseline_probability = (
        baseline_platt.predict_proba(
            baseline_calibration_raw.reshape(
                -1,
                1,
            )
        )[:, 1]
    )

    augmented_probability = (
        augmented_platt.predict_proba(
            augmented_calibration_raw.reshape(
                -1,
                1,
            )
        )[:, 1]
    )

    certificate_probability = (
        certificate_platt.predict_proba(
            certificate_calibration_raw.reshape(
                -1,
                1,
            )
        )[:, 1]
    )

    # These are calibration diagnostics only and must not be
    # reported as held-out performance.
    calibration_binary_diagnostics = {
        "baseline":
            binary_metrics(
                y_severe_calibration,
                baseline_probability,
            ),

        "augmented":
            binary_metrics(
                y_severe_calibration,
                augmented_probability,
            ),

        "certificate_only":
            binary_metrics(
                y_severe_calibration,
                certificate_probability,
            ),
    }

    calibration_export = calibration[
        [
            "episode_id",
            "anchor_index",
            "timestamp_ns",
            "intended_regime",
            TARGET,
        ]
    ].copy()

    calibration_export[
        "baseline_raw"
    ] = baseline_calibration_raw

    calibration_export[
        "augmented_raw"
    ] = augmented_calibration_raw

    calibration_export[
        "certificate_raw"
    ] = certificate_calibration_raw

    calibration_export[
        "baseline_calibrated"
    ] = baseline_calibrated

    calibration_export[
        "augmented_calibrated"
    ] = augmented_calibrated

    calibration_export[
        "certificate_calibrated"
    ] = certificate_calibrated

    calibration_export[
        "severe_failure"
    ] = y_severe_calibration

    calibration_export[
        "baseline_probability"
    ] = baseline_probability

    calibration_export[
        "augmented_probability"
    ] = augmented_probability

    calibration_export[
        "certificate_probability"
    ] = certificate_probability

    calibration_export.to_csv(
        args.out_dir
        / "calibration_predictions_diagnostic_only.csv",
        index=False,
    )

    # ========================================================
    # Freeze operational thresholds.
    # ========================================================

    operating_thresholds = {
        "baseline":
            calibration_operating_thresholds(
                baseline_calibrated
            ),

        "augmented":
            calibration_operating_thresholds(
                augmented_calibrated
            ),

        "certificate_only":
            calibration_operating_thresholds(
                certificate_calibrated
            ),
    }

    # ========================================================
    # Save deployable objects.
    # ========================================================

    artifacts = {
        "baseline_model":
            baseline_model,

        "augmented_model":
            augmented_model,

        "baseline_isotonic":
            baseline_isotonic,

        "augmented_isotonic":
            augmented_isotonic,

        "certificate_isotonic":
            certificate_isotonic,

        "baseline_platt":
            baseline_platt,

        "augmented_platt":
            augmented_platt,

        "certificate_platt":
            certificate_platt,
    }

    joblib.dump(
        artifacts,
        args.out_dir
        / "frozen_calibration_artifacts.joblib",
    )

    protocol = {
        "created_utc": utc_now(),
        "seed": SEED,

        "input_path": str(
            args.input.resolve()
        ),

        "input_sha256": sha256_file(
            args.input
        ),

        "n_total": int(
            len(table)
        ),

        "split_counts": (
            table["split"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),

        "lockbox_status":
            "not present and not accessed",

        "primary_continuous_endpoint":
            TARGET,

        "endpoint_definition":
            (
                "log(max((loss_retrieve+eps)/"
                "(loss_oracle_mean+eps), 1))"
            ),

        "severe_failure_quantile":
            SEVERE_FAILURE_QUANTILE,

        "severe_failure_threshold":
            severe_threshold,

        "severe_failure_calibration_count":
            int(
                y_severe_calibration.sum()
            ),

        "baseline_features":
            BASELINE_FEATURES,

        "augmented_features":
            AUGMENTED_FEATURES,

        "selected_baseline_alpha":
            baseline_alpha,

        "selected_augmented_alpha":
            augmented_alpha,

        "primary_certificate":
            "log_structural_certificate",

        "primary_selective_metric":
            "normalized area under mean-risk coverage curve",

        "primary_comparison":
            (
                "augmented ridge versus baseline ridge"
            ),

        "secondary_direct_scores": [
            "negative_confidence",
            "log_current_error",
            "log_raw_graph_drift",
            "log_operator_defect",
            "log_evidence_defect",
            "log_structural_certificate",
        ],

        "coverage_grid":
            COVERAGE_GRID.tolist(),

        "operating_coverages":
            OPERATING_COVERAGES,

        "operating_thresholds":
            operating_thresholds,

        "lockbox_primary_success_rule": {
            "rule_1":
                (
                    "augmented AURC < baseline AURC"
                ),

            "rule_2":
                (
                    "augmented risk at 50% coverage "
                    "< baseline risk at 50% coverage"
                ),

            "rule_3":
                (
                    "certificate or augmented Spearman "
                    "> confidence Spearman"
                ),
        },

        "lockbox_secondary_metrics": [
            "risk at 20%, 50%, and 80% coverage",
            "Spearman correlation",
            "severe-failure ROC-AUC",
            "severe-failure average precision",
            "severe-failure log loss",
        ],

        "bootstrap": {
            "unit":
                "calendar date derived from timestamp_ns",

            "replicates":
                2000,

            "seed":
                20260731,

            "confidence_level":
                0.95,

            "comparison":
                "paired day-block bootstrap",
        },

        "multiple_testing": {
            "method":
                "Benjamini-Hochberg",

            "families": [
                "continuous selective risk",
                "severe failure classification",
                "stable versus anonymous",
                "utility negative controls",
            ],
        },

        "calibration_binary_diagnostics_only":
            calibration_binary_diagnostics,

        "warning":
            (
                "Calibration performance is not held-out "
                "evidence and must not be reported as the "
                "final result."
            ),
    }

    write_json(
        args.out_dir
        / "frozen_protocol.json",
        protocol,
    )

    write_json(
        args.out_dir
        / "operating_thresholds.json",
        operating_thresholds,
    )

    summary_lines = [
        "# Traffic certificate calibration freeze",
        "",
        f"- Created: {protocol['created_utc']}",
        f"- Input rows: {len(table)}",
        "- Lockbox present: no",
        f"- Baseline alpha: {baseline_alpha}",
        f"- Augmented alpha: {augmented_alpha}",
        (
            "- Severe failure threshold: "
            f"{severe_threshold:.12f}"
        ),
        (
            "- Severe failures in calibration: "
            f"{int(y_severe_calibration.sum())}/"
            f"{len(y_severe_calibration)}"
        ),
        "",
        "## Primary endpoint",
        "",
        (
            "`future_log_excess_ratio = "
            "log(max((loss_retrieve + eps) / "
            "(loss_oracle_mean + eps), 1))`"
        ),
        "",
        "## Primary lockbox comparison",
        "",
        (
            "Augmented ridge "
            "(confidence + current error + certificate) "
            "versus baseline ridge "
            "(confidence + current error)."
        ),
        "",
        "## Primary metric",
        "",
        (
            "Normalized area under the mean-risk "
            "coverage curve; lower is better."
        ),
        "",
        "## Status",
        "",
        (
            "All models, transformations, calibration maps, "
            "failure threshold, coverage grid, and operating "
            "thresholds are frozen before lockbox access."
        ),
    ]

    (
        args.out_dir
        / "CALIBRATION_FREEZE.md"
    ).write_text(
        "\n".join(
            summary_lines
        )
        + "\n",
        encoding="utf-8",
    )

    print("=" * 78)
    print("CALIBRATION FREEZE COMPLETE")
    print("=" * 78)

    print(
        "Input:",
        args.input,
    )

    print(
        "Output:",
        args.out_dir,
    )

    print(
        "Baseline alpha:",
        baseline_alpha,
    )

    print(
        "Augmented alpha:",
        augmented_alpha,
    )

    print(
        "Severe threshold:",
        severe_threshold,
    )

    print(
        "Calibration severe count:",
        int(
            y_severe_calibration.sum()
        ),
        "/",
        len(
            y_severe_calibration
        ),
    )

    print("\nValidation metrics:")

    print(
        validation_metrics[
            [
                "score_name",
                "spearman",
                "aurc",
                "risk_at_20",
                "risk_at_50",
                "risk_at_80",
                "mse",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nLOCKBOX REMAINS UNACCESSED"
    )


if __name__ == "__main__":
    main()
