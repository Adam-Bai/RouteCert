from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from scipy.stats import spearmanr

from sklearn.base import clone
from sklearn.calibration import calibration_curve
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


ROOT = (
    Path(__file__).resolve().parents[1]
)

CONTRACT_ROOT = (
    ROOT
    / "results"
    / "eeg_intertwining_contract_v1"
)

VALIDATION_PATH = (
    CONTRACT_ROOT
    / "validation_intertwining_contract.csv"
)

TEST_PATH = (
    CONTRACT_ROOT
    / "test_intertwining_contract.csv"
)

CONTRACT_PROTOCOL_PATH = (
    CONTRACT_ROOT
    / "eeg_intertwining_protocol.json"
)

STATE_DEFINITION_PATH = (
    CONTRACT_ROOT
    / "train_only_state_definition.npz"
)

CONTRACT_SCRIPT_PATH = (
    ROOT
    / "implementation"
    / "126_build_eeg_intertwining_contract_v1.py"
)

DEFAULT_OUT = (
    ROOT
    / "results"
    / "eeg_intertwining_calibration_v1"
)

TARGET = (
    "future_log_excess_ratio_h5"
)

GROUP_COLUMNS = [
    "patient",
    "recording",
]

BASELINE_FEATURES = [
    "prediction_uncertainty",
    "branch_disagreement",
]

STRUCTURAL_CANDIDATES = [
    "log_evidence_pc1_raw",
    "log_evidence_pc1_relative",
]

DIRECT_SCORE_COLUMNS = {
    "prediction_uncertainty":
        "prediction_uncertainty",

    "branch_disagreement":
        "branch_disagreement",

    "operator_defect":
        "log_operator_defect",

    "evidence_pc1_raw":
        "log_evidence_pc1_raw",

    "evidence_pc1_relative":
        "log_evidence_pc1_relative",

    "evidence_activity_raw":
        "log_evidence_activity_raw",

    "evidence_activity_relative":
        "log_evidence_activity_relative",

    "raw_adjacency_drift":
        "raw_adjacency_drift_fro",

    # Label-dependent diagnostic controls.
    "current_retrieve_brier_diagnostic":
        "current_retrieve_brier",

    "current_signed_excess_diagnostic":
        "current_signed_excess",
}

ALPHAS = [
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

SEVERE_QUANTILE = 0.90
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validation-only calibration of the CHB-MIT "
            "EEG intertwining certificate."
        )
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
            block = handle.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(
                block
            )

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
            default=str,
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

    valid = (
        np.isfinite(
            y_true
        )
        & np.isfinite(
            score
        )
    )

    y_true = y_true[
        valid
    ]

    score = score[
        valid
    ]

    if (
        len(
            y_true
        )
        < 3
        or np.std(
            y_true
        )
        <= EPS
        or np.std(
            score
        )
        <= EPS
    ):
        return float(
            "nan"
        )

    result = spearmanr(
        y_true,
        score,
    )

    if hasattr(
        result,
        "statistic",
    ):
        return float(
            result.statistic
        )

    return float(
        result.correlation
    )


def make_tie_breaker(
    table: pd.DataFrame,
) -> np.ndarray:
    """
    Outcome-independent deterministic tie breaker.

    It prevents constant or discretized scores from inheriting the
    existing CSV order when selective-risk curves are computed.
    """
    values = []

    for row in table[
        [
            "patient",
            "recording",
            "window_index",
        ]
    ].itertuples(
        index=False,
        name=None,
    ):
        text = (
            f"{row[0]}|"
            f"{row[1]}|"
            f"{int(row[2])}"
        )

        digest = hashlib.sha256(
            text.encode(
                "utf-8"
            )
        ).digest()

        values.append(
            int.from_bytes(
                digest[:8],
                byteorder="big",
                signed=False,
            )
        )

    return np.asarray(
        values,
        dtype=np.uint64,
    )


def risk_coverage_curve(
    y_true: np.ndarray,
    risk_score: np.ndarray,
    tie_breaker: np.ndarray,
) -> pd.DataFrame:
    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    risk_score = np.asarray(
        risk_score,
        dtype=np.float64,
    )

    tie_breaker = np.asarray(
        tie_breaker,
        dtype=np.uint64,
    )

    if not (
        len(
            y_true
        )
        == len(
            risk_score
        )
        == len(
            tie_breaker
        )
    ):
        raise ValueError(
            "Risk-coverage inputs have different lengths."
        )

    # np.lexsort uses the final key as the primary key.
    order = np.lexsort(
        (
            tie_breaker,
            risk_score,
        )
    )

    sorted_target = y_true[
        order
    ]

    rows = []

    for coverage in COVERAGE_GRID:
        accepted_count = max(
            1,
            int(
                np.ceil(
                    coverage
                    * len(
                        sorted_target
                    )
                )
            ),
        )

        accepted = sorted_target[
            :accepted_count
        ]

        rows.append(
            {
                "coverage":
                    float(
                        coverage
                    ),

                "accepted_count":
                    int(
                        accepted_count
                    ),

                "selective_risk_mean":
                    float(
                        np.mean(
                            accepted
                        )
                    ),

                "selective_risk_median":
                    float(
                        np.median(
                            accepted
                        )
                    ),

                "selective_risk_q90":
                    float(
                        np.quantile(
                            accepted,
                            0.90,
                        )
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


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

    return area / max(
        float(
            coverage[-1]
            - coverage[0]
        ),
        EPS,
    )


def risk_at_coverage(
    curve: pd.DataFrame,
    coverage: float,
) -> float:
    return float(
        curve.loc[
            np.isclose(
                curve[
                    "coverage"
                ],
                coverage,
            ),
            "selective_risk_mean",
        ].iloc[
            0
        ]
    )


def continuous_metrics(
    *,
    y_true: np.ndarray,
    score: np.ndarray,
    tie_breaker: np.ndarray,
) -> tuple[
    dict[str, float],
    pd.DataFrame,
]:
    curve = risk_coverage_curve(
        y_true,
        score,
        tie_breaker,
    )

    metrics = {
        "n":
            int(
                len(
                    y_true
                )
            ),

        "spearman":
            safe_spearman(
                y_true,
                score,
            ),

        "aurc":
            normalized_aurc(
                curve
            ),

        "risk_at_20":
            risk_at_coverage(
                curve,
                0.20,
            ),

        "risk_at_50":
            risk_at_coverage(
                curve,
                0.50,
            ),

        "risk_at_80":
            risk_at_coverage(
                curve,
                0.80,
            ),

        "mse":
            float(
                mean_squared_error(
                    y_true,
                    score,
                )
            ),
    }

    return (
        metrics,
        curve,
    )


def macro_recording_metrics(
    *,
    table: pd.DataFrame,
    y_true: np.ndarray,
    score: np.ndarray,
    tie_breaker: np.ndarray,
) -> dict[str, float]:
    rows = []

    grouped_indices = table.groupby(
        GROUP_COLUMNS,
        sort=True,
    ).indices

    for (
        patient,
        recording,
    ), indices in grouped_indices.items():
        indices = np.asarray(
            indices,
            dtype=np.int64,
        )

        metrics, _ = continuous_metrics(
            y_true=y_true[
                indices
            ],
            score=score[
                indices
            ],
            tie_breaker=tie_breaker[
                indices
            ],
        )

        rows.append(
            {
                "patient":
                    patient,

                "recording":
                    recording,

                "n":
                    len(
                        indices
                    ),

                **metrics,
            }
        )

    frame = pd.DataFrame(
        rows
    )

    return {
        "macro_recording_aurc":
            float(
                frame[
                    "aurc"
                ].mean()
            ),

        "macro_recording_risk_at_50":
            float(
                frame[
                    "risk_at_50"
                ].mean()
            ),

        "macro_recording_spearman":
            float(
                frame[
                    "spearman"
                ].dropna().mean()
            )
            if frame[
                "spearman"
            ].notna().any()
            else float(
                "nan"
            ),
    }


def make_ridge(
    alpha: float,
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "ridge",
                Ridge(
                    alpha=float(
                        alpha
                    )
                ),
            ),
        ]
    )


def recording_oof_predictions(
    *,
    table: pd.DataFrame,
    features: list[str],
    alpha: float,
) -> np.ndarray:
    groups = (
        table[
            "patient"
        ].astype(
            str
        )
        + "/"
        + table[
            "recording"
        ].astype(
            str
        )
    ).to_numpy()

    unique_groups = sorted(
        np.unique(
            groups
        )
    )

    if len(
        unique_groups
    ) < 3:
        raise RuntimeError(
            "At least three recording groups are required."
        )

    x = table[
        features
    ].to_numpy(
        dtype=np.float64
    )

    y = table[
        TARGET
    ].to_numpy(
        dtype=np.float64
    )

    predictions = np.full(
        len(
            table
        ),
        np.nan,
        dtype=np.float64,
    )

    for held_group in unique_groups:
        test_mask = (
            groups
            == held_group
        )

        train_mask = (
            ~test_mask
        )

        model = make_ridge(
            alpha
        )

        model.fit(
            x[
                train_mask
            ],
            y[
                train_mask
            ],
        )

        predictions[
            test_mask
        ] = model.predict(
            x[
                test_mask
            ]
        )

    if not np.isfinite(
        predictions
    ).all():
        raise RuntimeError(
            "Non-finite OOF Ridge predictions."
        )

    return predictions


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
        1.0
        - 1e-6,
    )

    if len(
        np.unique(
            y_true
        )
    ) < 2:
        return {
            "auc":
                None,

            "average_precision":
                None,

            "log_loss":
                None,
        }

    return {
        "auc":
            float(
                roc_auc_score(
                    y_true,
                    probability,
                )
            ),

        "average_precision":
            float(
                average_precision_score(
                    y_true,
                    probability,
                )
            ),

        "log_loss":
            float(
                log_loss(
                    y_true,
                    probability,
                )
            ),
    }


def fit_platt(
    score: np.ndarray,
    binary_target: np.ndarray,
) -> LogisticRegression:
    score = np.asarray(
        score,
        dtype=np.float64,
    ).reshape(
        -1,
        1,
    )

    binary_target = np.asarray(
        binary_target,
        dtype=np.int64,
    )

    if len(
        np.unique(
            binary_target
        )
    ) != 2:
        raise RuntimeError(
            "Severe target has fewer than two classes."
        )

    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=5000,
        random_state=20260718,
    )

    model.fit(
        score,
        binary_target,
    )

    return model


def operating_thresholds(
    calibrated_score: np.ndarray,
) -> dict[str, float]:
    calibrated_score = np.asarray(
        calibrated_score,
        dtype=np.float64,
    )

    return {
        f"coverage_{int(coverage * 100)}":
            float(
                np.quantile(
                    calibrated_score,
                    coverage,
                    method="higher",
                )
            )
        for coverage in OPERATING_COVERAGES
    }


def main() -> None:
    args = parse_args()

    required_files = [
        VALIDATION_PATH,
        TEST_PATH,
        CONTRACT_PROTOCOL_PATH,
        STATE_DEFINITION_PATH,
        CONTRACT_SCRIPT_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                path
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
            "Use --overwrite."
        )

    args.out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    table = pd.read_csv(
        VALIDATION_PATH
    )

    required_columns = {
        "analysis_split",
        "patient",
        "recording",
        "window_index",
        "contract_eligible",
        TARGET,
        *BASELINE_FEATURES,
        *STRUCTURAL_CANDIDATES,
        *DIRECT_SCORE_COLUMNS.values(),
    }

    missing = sorted(
        required_columns
        - set(
            table.columns
        )
    )

    if missing:
        raise KeyError(
            "Validation contract missing columns: "
            + ", ".join(
                missing
            )
        )

    table = table.loc[
        table[
            "contract_eligible"
        ].astype(
            bool
        )
    ].copy()

    table = table.sort_values(
        [
            "patient",
            "recording",
            "window_index",
        ]
    ).reset_index(
        drop=True
    )

    if not table[
        "analysis_split"
    ].astype(
        str
    ).eq(
        "validation"
    ).all():
        raise RuntimeError(
            "Calibration input contains non-validation rows."
        )

    if table.duplicated(
        [
            "patient",
            "recording",
            "window_index",
        ]
    ).any():
        raise RuntimeError(
            "Validation key is not unique."
        )

    numeric_columns = [
        TARGET,
        *BASELINE_FEATURES,
        *STRUCTURAL_CANDIDATES,
        *DIRECT_SCORE_COLUMNS.values(),
    ]

    if not np.isfinite(
        table[
            numeric_columns
        ].to_numpy(
            dtype=np.float64
        )
    ).all():
        raise RuntimeError(
            "Validation calibration columns contain "
            "non-finite values."
        )

    recording_count = table[
        GROUP_COLUMNS
    ].drop_duplicates().shape[
        0
    ]

    if recording_count != 8:
        raise RuntimeError(
            f"Expected 8 validation recordings, "
            f"got {recording_count}."
        )

    y_true = table[
        TARGET
    ].to_numpy(
        dtype=np.float64
    )

    tie_breaker = make_tie_breaker(
        table
    )

    # ========================================================
    # Baseline alpha tuning
    # ========================================================

    tuning_rows = []
    baseline_oof_by_alpha = {}

    for alpha in ALPHAS:
        oof = recording_oof_predictions(
            table=table,
            features=BASELINE_FEATURES,
            alpha=alpha,
        )

        baseline_oof_by_alpha[
            alpha
        ] = oof

        pooled, _ = continuous_metrics(
            y_true=y_true,
            score=oof,
            tie_breaker=tie_breaker,
        )

        macro = macro_recording_metrics(
            table=table,
            y_true=y_true,
            score=oof,
            tie_breaker=tie_breaker,
        )

        tuning_rows.append(
            {
                "model_family":
                    "baseline",

                "structural_candidate":
                    "",

                "alpha":
                    alpha,

                **pooled,
                **macro,
            }
        )

    baseline_tuning = pd.DataFrame(
        [
            row
            for row in tuning_rows
            if row[
                "model_family"
            ]
            == "baseline"
        ]
    ).sort_values(
        by=[
            "aurc",
            "macro_recording_aurc",
            "risk_at_50",
            "alpha",
        ],
        ascending=[
            True,
            True,
            True,
            True,
        ],
    ).reset_index(
        drop=True
    )

    baseline_alpha = float(
        baseline_tuning.iloc[
            0
        ][
            "alpha"
        ]
    )

    baseline_oof = baseline_oof_by_alpha[
        baseline_alpha
    ]

    # ========================================================
    # Structural candidate and augmented alpha tuning
    # ========================================================

    augmented_oof_lookup = {}

    for candidate in STRUCTURAL_CANDIDATES:
        features = [
            *BASELINE_FEATURES,
            candidate,
        ]

        for alpha in ALPHAS:
            oof = recording_oof_predictions(
                table=table,
                features=features,
                alpha=alpha,
            )

            augmented_oof_lookup[
                (
                    candidate,
                    alpha,
                )
            ] = oof

            pooled, _ = continuous_metrics(
                y_true=y_true,
                score=oof,
                tie_breaker=tie_breaker,
            )

            macro = macro_recording_metrics(
                table=table,
                y_true=y_true,
                score=oof,
                tie_breaker=tie_breaker,
            )

            tuning_rows.append(
                {
                    "model_family":
                        "augmented",

                    "structural_candidate":
                        candidate,

                    "alpha":
                        alpha,

                    **pooled,
                    **macro,
                }
            )

    tuning = pd.DataFrame(
        tuning_rows
    )

    augmented_tuning = tuning.loc[
        tuning[
            "model_family"
        ].eq(
            "augmented"
        )
    ].sort_values(
        by=[
            "aurc",
            "macro_recording_aurc",
            "risk_at_50",
            "spearman",
            "alpha",
            "structural_candidate",
        ],
        ascending=[
            True,
            True,
            True,
            False,
            True,
            True,
        ],
    ).reset_index(
        drop=True
    )

    selected_candidate = str(
        augmented_tuning.iloc[
            0
        ][
            "structural_candidate"
        ]
    )

    augmented_alpha = float(
        augmented_tuning.iloc[
            0
        ][
            "alpha"
        ]
    )

    augmented_features = [
        *BASELINE_FEATURES,
        selected_candidate,
    ]

    augmented_oof = augmented_oof_lookup[
        (
            selected_candidate,
            augmented_alpha,
        )
    ]

    selected_direct_score = table[
        selected_candidate
    ].to_numpy(
        dtype=np.float64
    )

    # ========================================================
    # OOF validation metrics
    # ========================================================

    metric_rows = []
    curve_frames = []

    score_payload = {
        "baseline_ridge_oof":
            baseline_oof,

        "augmented_ridge_oof":
            augmented_oof,

        "selected_certificate_direct":
            selected_direct_score,
    }

    for score_name, score in (
        score_payload.items()
    ):
        metrics, curve = continuous_metrics(
            y_true=y_true,
            score=score,
            tie_breaker=tie_breaker,
        )

        macro = macro_recording_metrics(
            table=table,
            y_true=y_true,
            score=score,
            tie_breaker=tie_breaker,
        )

        metric_rows.append(
            {
                "score_name":
                    score_name,

                **metrics,
                **macro,
            }
        )

        curve.insert(
            0,
            "score_name",
            score_name,
        )

        curve_frames.append(
            curve
        )

    # Direct ablations.
    direct_metric_rows = []

    for score_name, column in (
        DIRECT_SCORE_COLUMNS.items()
    ):
        score = table[
            column
        ].to_numpy(
            dtype=np.float64
        )

        metrics, curve = continuous_metrics(
            y_true=y_true,
            score=score,
            tie_breaker=tie_breaker,
        )

        macro = macro_recording_metrics(
            table=table,
            y_true=y_true,
            score=score,
            tie_breaker=tie_breaker,
        )

        direct_metric_rows.append(
            {
                "score_name":
                    score_name,

                "column":
                    column,

                "deployable_without_current_label":
                    not score_name.endswith(
                        "_diagnostic"
                    ),

                **metrics,
                **macro,
            }
        )

        curve.insert(
            0,
            "score_name",
            score_name,
        )

        curve_frames.append(
            curve
        )

    validation_metrics = pd.DataFrame(
        metric_rows
    ).sort_values(
        [
            "aurc",
            "risk_at_50",
        ]
    ).reset_index(
        drop=True
    )

    direct_metrics = pd.DataFrame(
        direct_metric_rows
    ).sort_values(
        [
            "aurc",
            "risk_at_50",
        ]
    ).reset_index(
        drop=True
    )

    risk_curves = pd.concat(
        curve_frames,
        axis=0,
        ignore_index=True,
    )

    # ========================================================
    # Severe-failure definition and calibration
    # ========================================================

    severe_threshold = float(
        np.quantile(
            y_true,
            SEVERE_QUANTILE,
        )
    )

    severe_target = (
        y_true
        >= severe_threshold
    ).astype(
        np.int64
    )

    severe_count = int(
        severe_target.sum()
    )

    expected_min = int(
        0.08
        * len(
            table
        )
    )

    expected_max = int(
        0.12
        * len(
            table
        )
    )

    if not (
        expected_min
        <= severe_count
        <= expected_max
    ):
        raise RuntimeError(
            "Unexpected severe-failure count: "
            f"{severe_count}/{len(table)}"
        )

    baseline_isotonic = IsotonicRegression(
        out_of_bounds="clip",
        increasing=True,
    )

    baseline_isotonic.fit(
        baseline_oof,
        y_true,
    )

    augmented_isotonic = IsotonicRegression(
        out_of_bounds="clip",
        increasing=True,
    )

    augmented_isotonic.fit(
        augmented_oof,
        y_true,
    )

    certificate_isotonic = IsotonicRegression(
        out_of_bounds="clip",
        increasing=True,
    )

    certificate_isotonic.fit(
        selected_direct_score,
        y_true,
    )

    baseline_platt = fit_platt(
        baseline_oof,
        severe_target,
    )

    augmented_platt = fit_platt(
        augmented_oof,
        severe_target,
    )

    certificate_platt = fit_platt(
        selected_direct_score,
        severe_target,
    )

    baseline_calibrated = (
        baseline_isotonic.predict(
            baseline_oof
        )
    )

    augmented_calibrated = (
        augmented_isotonic.predict(
            augmented_oof
        )
    )

    certificate_calibrated = (
        certificate_isotonic.predict(
            selected_direct_score
        )
    )

    baseline_probability = (
        baseline_platt.predict_proba(
            baseline_oof.reshape(
                -1,
                1,
            )
        )[
            :,
            1,
        ]
    )

    augmented_probability = (
        augmented_platt.predict_proba(
            augmented_oof.reshape(
                -1,
                1,
            )
        )[
            :,
            1,
        ]
    )

    certificate_probability = (
        certificate_platt.predict_proba(
            selected_direct_score.reshape(
                -1,
                1,
            )
        )[
            :,
            1,
        ]
    )

    binary_validation = {
        "baseline":
            binary_metrics(
                severe_target,
                baseline_probability,
            ),

        "augmented":
            binary_metrics(
                severe_target,
                augmented_probability,
            ),

        "certificate_only":
            binary_metrics(
                severe_target,
                certificate_probability,
            ),
    }

    thresholds = {
        "baseline":
            operating_thresholds(
                baseline_calibrated
            ),

        "augmented":
            operating_thresholds(
                augmented_calibrated
            ),

        "certificate_only":
            operating_thresholds(
                certificate_calibrated
            ),
    }

    # ========================================================
    # Refit final frozen models on all validation rows
    # ========================================================

    baseline_model = make_ridge(
        baseline_alpha
    )

    baseline_model.fit(
        table[
            BASELINE_FEATURES
        ],
        y_true,
    )

    augmented_model = make_ridge(
        augmented_alpha
    )

    augmented_model.fit(
        table[
            augmented_features
        ],
        y_true,
    )

    final_baseline_validation_score = (
        baseline_model.predict(
            table[
                BASELINE_FEATURES
            ]
        )
    )

    final_augmented_validation_score = (
        augmented_model.predict(
            table[
                augmented_features
            ]
        )
    )

    # ========================================================
    # Save artifacts
    # ========================================================

    validation_predictions = table[
        [
            "patient",
            "recording",
            "window_index",
            "window_start_sec",
            "window_end_sec",
            "sequence_id",
            "label",
            TARGET,
        ]
    ].copy()

    validation_predictions[
        "severe_failure"
    ] = severe_target

    validation_predictions[
        "tie_breaker"
    ] = tie_breaker.astype(
        str
    )

    validation_predictions[
        "baseline_oof_raw"
    ] = baseline_oof

    validation_predictions[
        "augmented_oof_raw"
    ] = augmented_oof

    validation_predictions[
        "certificate_raw"
    ] = selected_direct_score

    validation_predictions[
        "baseline_oof_calibrated"
    ] = baseline_calibrated

    validation_predictions[
        "augmented_oof_calibrated"
    ] = augmented_calibrated

    validation_predictions[
        "certificate_calibrated"
    ] = certificate_calibrated

    validation_predictions[
        "baseline_probability"
    ] = baseline_probability

    validation_predictions[
        "augmented_probability"
    ] = augmented_probability

    validation_predictions[
        "certificate_probability"
    ] = certificate_probability

    validation_predictions[
        "baseline_final_in_sample_raw_diagnostic"
    ] = final_baseline_validation_score

    validation_predictions[
        "augmented_final_in_sample_raw_diagnostic"
    ] = final_augmented_validation_score

    tuning.to_csv(
        args.out_dir
        / "validation_recording_oof_tuning.csv",
        index=False,
    )

    validation_metrics.to_csv(
        args.out_dir
        / "validation_oof_primary_metrics.csv",
        index=False,
    )

    direct_metrics.to_csv(
        args.out_dir
        / "validation_direct_score_metrics.csv",
        index=False,
    )

    risk_curves.to_csv(
        args.out_dir
        / "validation_risk_coverage_curves.csv",
        index=False,
    )

    validation_predictions.to_csv(
        args.out_dir
        / "validation_oof_predictions.csv",
        index=False,
    )

    write_json(
        args.out_dir
        / "validation_binary_metrics.json",
        binary_validation,
    )

    write_json(
        args.out_dir
        / "operating_thresholds.json",
        thresholds,
    )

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

        "baseline_features":
            BASELINE_FEATURES,

        "augmented_features":
            augmented_features,

        "selected_structural_candidate":
            selected_candidate,

        "baseline_alpha":
            baseline_alpha,

        "augmented_alpha":
            augmented_alpha,

        "target":
            TARGET,

        "severe_threshold":
            severe_threshold,

        "coverage_grid":
            COVERAGE_GRID,

        "operating_thresholds":
            thresholds,

        "tie_breaker_definition":
            (
                "SHA256(patient|recording|window_index), "
                "first 8 bytes."
            ),
    }

    joblib.dump(
        artifacts,
        args.out_dir
        / "frozen_calibration_artifacts.joblib",
    )

    source_hashes = {
        "validation_contract_sha256":
            sha256_file(
                VALIDATION_PATH
            ),

        # Seals the already-existing held-out source without
        # reading any test performance in this calibration script.
        "test_contract_sha256":
            sha256_file(
                TEST_PATH
            ),

        "contract_protocol_sha256":
            sha256_file(
                CONTRACT_PROTOCOL_PATH
            ),

        "state_definition_sha256":
            sha256_file(
                STATE_DEFINITION_PATH
            ),

        "contract_script_sha256":
            sha256_file(
                CONTRACT_SCRIPT_PATH
            ),

        "calibration_script_sha256":
            sha256_file(
                Path(
                    __file__
                )
            ),
    }

    protocol = {
        "created_utc":
            utc_now(),

        "input_rows":
            int(
                len(
                    table
                )
            ),

        "validation_recordings":
            int(
                recording_count
            ),

        "test_rows_accessed_for_performance":
            0,

        "test_status":
            (
                "Previously analyzed held-out replay; "
                "sealed but not evaluated during calibration."
            ),

        "target":
            TARGET,

        "target_definition":
            (
                "Five-window strictly future log excess "
                "Brier ratio: retrieve versus reset."
            ),

        "primary_metric":
            (
                "Normalized area under the mean-risk "
                "coverage curve; lower is better."
            ),

        "cross_validation":
            (
                "Leave-one-recording-out over the eight "
                "validation recordings."
            ),

        "tie_handling":
            (
                "Outcome-independent SHA256 key is used "
                "as a secondary ordering key."
            ),

        "baseline_features":
            BASELINE_FEATURES,

        "structural_candidates":
            STRUCTURAL_CANDIDATES,

        "selected_structural_candidate":
            selected_candidate,

        "augmented_features":
            augmented_features,

        "alpha_grid":
            ALPHAS,

        "baseline_alpha":
            baseline_alpha,

        "augmented_alpha":
            augmented_alpha,

        "severe_quantile":
            SEVERE_QUANTILE,

        "severe_failure_threshold":
            severe_threshold,

        "severe_failure_count":
            severe_count,

        "severe_failure_fraction":
            float(
                severe_target.mean()
            ),

        "coverage_grid":
            COVERAGE_GRID.tolist(),

        "operating_coverages":
            OPERATING_COVERAGES,

        "operating_thresholds":
            thresholds,

        "primary_test_comparison":
            (
                "Augmented Ridge versus baseline Ridge "
                "using raw frozen model outputs."
            ),

        "primary_test_success_rules": {
            "rule_1":
                (
                    "Augmented pooled AURC is lower "
                    "than baseline pooled AURC."
                ),

            "rule_2":
                (
                    "Augmented risk at 50% coverage is "
                    "lower than baseline risk at 50%."
                ),

            "rule_3":
                (
                    "Selected direct certificate or "
                    "augmented Ridge has higher Spearman "
                    "than prediction uncertainty."
                ),
        },

        "test_bootstrap":
            (
                "Paired recording-block bootstrap, "
                "2000 replicates, seed 20260731."
            ),

        "direct_ablations":
            DIRECT_SCORE_COLUMNS,

        "evidence_boundary":
            (
                "Operational relational evidence compatibility "
                "only; no exact posterior curvature claim."
            ),

        "source_hashes":
            source_hashes,
    }

    write_json(
        args.out_dir
        / "frozen_protocol.json",
        protocol,
    )

    selected_row = augmented_tuning.iloc[
        0
    ]

    baseline_row = baseline_tuning.iloc[
        0
    ]

    freeze_report = [
        "# EEG intertwining calibration freeze",
        "",
        f"- Created: {protocol['created_utc']}",
        f"- Validation rows: {len(table)}",
        f"- Validation recordings: {recording_count}",
        "- Test performance accessed: no",
        "",
        "## Frozen target",
        "",
        f"`{TARGET}`",
        "",
        (
            "- Severe threshold "
            f"(validation q{int(SEVERE_QUANTILE * 100)}): "
            f"{severe_threshold:.12f}"
        ),
        (
            "- Severe count: "
            f"{severe_count}/{len(table)}"
        ),
        "",
        "## Frozen models",
        "",
        (
            "- Baseline features: "
            f"`{BASELINE_FEATURES}`"
        ),
        (
            "- Baseline alpha: "
            f"{baseline_alpha}"
        ),
        (
            "- Selected structural candidate: "
            f"`{selected_candidate}`"
        ),
        (
            "- Augmented features: "
            f"`{augmented_features}`"
        ),
        (
            "- Augmented alpha: "
            f"{augmented_alpha}"
        ),
        "",
        "## Validation leave-one-recording-out results",
        "",
        (
            "- Baseline AURC: "
            f"{float(baseline_row['aurc']):.8f}"
        ),
        (
            "- Augmented AURC: "
            f"{float(selected_row['aurc']):.8f}"
        ),
        (
            "- Baseline risk@50: "
            f"{float(baseline_row['risk_at_50']):.8f}"
        ),
        (
            "- Augmented risk@50: "
            f"{float(selected_row['risk_at_50']):.8f}"
        ),
        (
            "- Baseline Spearman: "
            f"{float(baseline_row['spearman']):.6f}"
        ),
        (
            "- Augmented Spearman: "
            f"{float(selected_row['spearman']):.6f}"
        ),
        "",
        "## Status",
        "",
        (
            "All feature definitions, structural candidate, "
            "alphas, target, severe threshold, calibration maps, "
            "coverage grid, operating thresholds, test metrics, "
            "and bootstrap rules are frozen before test replay."
        ),
    ]

    (
        args.out_dir
        / "CALIBRATION_FREEZE.md"
    ).write_text(
        "\n".join(
            freeze_report
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 88)
    print("EEG CALIBRATION FREEZE COMPLETE")
    print("=" * 88)

    print(
        "Validation rows:",
        len(
            table
        ),
    )

    print(
        "Validation recordings:",
        recording_count,
    )

    print(
        "Selected structural candidate:",
        selected_candidate,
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
        "Severe count:",
        severe_count,
        "/",
        len(
            table
        ),
    )

    print()
    print(
        "Primary OOF metrics:"
    )

    print(
        validation_metrics[
            [
                "score_name",
                "spearman",
                "aurc",
                "risk_at_20",
                "risk_at_50",
                "risk_at_80",
                "macro_recording_aurc",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "Direct validation scores:"
    )

    print(
        direct_metrics[
            [
                "score_name",
                "deployable_without_current_label",
                "spearman",
                "aurc",
                "risk_at_50",
                "macro_recording_aurc",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "Validation severe-failure metrics:"
    )

    print(
        json.dumps(
            binary_validation,
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print(
        "TEST PERFORMANCE REMAINS UNEVALUATED "
        "BY THIS SCRIPT"
    )

    print(
        "Output:",
        args.out_dir,
    )


if __name__ == "__main__":
    main()
