from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT = (
    Path(__file__).resolve().parents[1]
)

CONTRACT_ROOT = (
    ROOT
    / "results"
    / "eeg_intertwining_contract_v1"
)

TEST_PATH = (
    CONTRACT_ROOT
    / "test_intertwining_contract.csv"
)

CALIBRATION_ROOT = (
    ROOT
    / "results"
    / "eeg_intertwining_calibration_v1"
)

PROTOCOL_PATH = (
    CALIBRATION_ROOT
    / "frozen_protocol.json"
)

ARTIFACT_PATH = (
    CALIBRATION_ROOT
    / "frozen_calibration_artifacts.joblib"
)

CALIBRATION_SCRIPT = (
    ROOT
    / "implementation"
    / "127_calibrate_eeg_intertwining_certificate_v1.py"
)

DEFAULT_OUT = (
    ROOT
    / "results"
    / "eeg_intertwining_test_replay_v1"
)

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260731
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply the frozen EEG intertwining calibration "
            "to the previously analyzed held-out test replay."
        )
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
    )

    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=BOOTSTRAP_REPLICATES,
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


def read_json(path: Path) -> Any:
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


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


def load_calibration_module():
    spec = importlib.util.spec_from_file_location(
        "eeg_calibration_frozen",
        CALIBRATION_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {CALIBRATION_SCRIPT}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    return module


def verify_frozen_inputs(
    protocol: dict[str, Any],
) -> dict[str, str]:
    required = [
        TEST_PATH,
        PROTOCOL_PATH,
        ARTIFACT_PATH,
        CALIBRATION_SCRIPT,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    frozen_hashes = protocol[
        "source_hashes"
    ]

    current = {
        "test_contract_sha256":
            sha256_file(
                TEST_PATH
            ),

        "calibration_script_sha256":
            sha256_file(
                CALIBRATION_SCRIPT
            ),
    }

    for key, value in current.items():
        expected = frozen_hashes[
            key
        ]

        if value != expected:
            raise RuntimeError(
                f"Frozen hash mismatch for {key}: "
                f"expected {expected}, got {value}"
            )

    if int(
        protocol[
            "test_rows_accessed_for_performance"
        ]
    ) != 0:
        raise RuntimeError(
            "Frozen calibration protocol does not state "
            "zero test-performance access."
        )

    return current


def bh_adjust(
    p_values: dict[str, float],
) -> dict[str, float]:
    names = list(
        p_values
    )

    values = np.asarray(
        [
            p_values[name]
            for name in names
        ],
        dtype=np.float64,
    )

    order = np.argsort(
        values
    )

    ranked = values[
        order
    ]

    m = len(
        ranked
    )

    adjusted_ranked = np.empty(
        m,
        dtype=np.float64,
    )

    running = 1.0

    for index in range(
        m - 1,
        -1,
        -1,
    ):
        rank = (
            index
            + 1
        )

        candidate = (
            ranked[
                index
            ]
            * m
            / rank
        )

        running = min(
            running,
            candidate,
        )

        adjusted_ranked[
            index
        ] = min(
            running,
            1.0,
        )

    adjusted = np.empty(
        m,
        dtype=np.float64,
    )

    adjusted[
        order
    ] = adjusted_ranked

    return {
        name: float(
            adjusted[
                index
            ]
        )
        for index, name in enumerate(
            names
        )
    }


def probability_from_platt(
    model,
    score: np.ndarray,
) -> np.ndarray:
    return model.predict_proba(
        np.asarray(
            score,
            dtype=np.float64,
        ).reshape(
            -1,
            1,
        )
    )[
        :,
        1,
    ]


def evaluate_continuous_scores(
    *,
    calibration,
    table: pd.DataFrame,
    target: np.ndarray,
    tie_breaker: np.ndarray,
    scores: dict[str, np.ndarray],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    metric_rows = []
    curves = []

    for score_name, score in scores.items():
        metrics, curve = (
            calibration.continuous_metrics(
                y_true=target,
                score=score,
                tie_breaker=tie_breaker,
            )
        )

        macro = (
            calibration.macro_recording_metrics(
                table=table,
                y_true=target,
                score=score,
                tie_breaker=tie_breaker,
            )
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

        curves.append(
            curve
        )

    metrics = pd.DataFrame(
        metric_rows
    ).sort_values(
        [
            "aurc",
            "risk_at_50",
        ]
    ).reset_index(
        drop=True
    )

    curves_frame = pd.concat(
        curves,
        axis=0,
        ignore_index=True,
    )

    return (
        metrics,
        curves_frame,
    )


def evaluate_operating_points(
    *,
    target: np.ndarray,
    severe: np.ndarray,
    calibrated_scores: dict[
        str,
        np.ndarray,
    ],
    thresholds: dict[
        str,
        dict[str, float],
    ],
) -> pd.DataFrame:
    rows = []

    for model_name, score in (
        calibrated_scores.items()
    ):
        for coverage_name, threshold in (
            thresholds[
                model_name
            ].items()
        ):
            accepted = (
                score
                <= float(
                    threshold
                )
            )

            accepted_count = int(
                accepted.sum()
            )

            if accepted_count == 0:
                mean_risk = None
                median_risk = None
                severe_rate = None

            else:
                mean_risk = float(
                    target[
                        accepted
                    ].mean()
                )

                median_risk = float(
                    np.median(
                        target[
                            accepted
                        ]
                    )
                )

                severe_rate = float(
                    severe[
                        accepted
                    ].mean()
                )

            rows.append(
                {
                    "model":
                        model_name,

                    "frozen_coverage_name":
                        coverage_name,

                    "frozen_threshold":
                        float(
                            threshold
                        ),

                    "accepted_count":
                        accepted_count,

                    "realized_coverage":
                        float(
                            accepted.mean()
                        ),

                    "selective_risk_mean":
                        mean_risk,

                    "selective_risk_median":
                        median_risk,

                    "severe_failure_rate":
                        severe_rate,
                }
            )

    return pd.DataFrame(
        rows
    )


def bootstrap_once(
    *,
    calibration,
    table: pd.DataFrame,
    target: np.ndarray,
    severe: np.ndarray,
    tie_breaker: np.ndarray,
    scores: dict[str, np.ndarray],
    probabilities: dict[str, np.ndarray],
    sampled_indices: np.ndarray,
) -> dict[str, float]:
    index = sampled_indices

    metrics = {}

    for score_name in [
        "baseline_ridge",
        "augmented_ridge",
        "certificate_only",
        "prediction_uncertainty",
    ]:
        score_metrics, _ = (
            calibration.continuous_metrics(
                y_true=target[
                    index
                ],
                score=scores[
                    score_name
                ][
                    index
                ],
                tie_breaker=tie_breaker[
                    index
                ],
            )
        )

        metrics[
            score_name
        ] = score_metrics

    binary = {}

    for model_name in [
        "baseline",
        "augmented",
        "certificate_only",
    ]:
        binary[
            model_name
        ] = calibration.binary_metrics(
            severe[
                index
            ],
            probabilities[
                model_name
            ][
                index
            ],
        )

    output = {
        "delta_aurc_augmented_minus_baseline":
            (
                metrics[
                    "augmented_ridge"
                ][
                    "aurc"
                ]
                - metrics[
                    "baseline_ridge"
                ][
                    "aurc"
                ]
            ),

        "delta_risk50_augmented_minus_baseline":
            (
                metrics[
                    "augmented_ridge"
                ][
                    "risk_at_50"
                ]
                - metrics[
                    "baseline_ridge"
                ][
                    "risk_at_50"
                ]
            ),

        "delta_spearman_augmented_minus_uncertainty":
            (
                metrics[
                    "augmented_ridge"
                ][
                    "spearman"
                ]
                - metrics[
                    "prediction_uncertainty"
                ][
                    "spearman"
                ]
            ),

        "delta_spearman_certificate_minus_uncertainty":
            (
                metrics[
                    "certificate_only"
                ][
                    "spearman"
                ]
                - metrics[
                    "prediction_uncertainty"
                ][
                    "spearman"
                ]
            ),

        "delta_aurc_certificate_minus_uncertainty":
            (
                metrics[
                    "certificate_only"
                ][
                    "aurc"
                ]
                - metrics[
                    "prediction_uncertainty"
                ][
                    "aurc"
                ]
            ),
    }

    for metric_name in [
        "auc",
        "average_precision",
        "log_loss",
    ]:
        baseline_value = binary[
            "baseline"
        ][
            metric_name
        ]

        augmented_value = binary[
            "augmented"
        ][
            metric_name
        ]

        if (
            baseline_value is None
            or augmented_value is None
        ):
            value = float(
                "nan"
            )

        else:
            value = float(
                augmented_value
                - baseline_value
            )

        short_name = {
            "auc":
                "auc",

            "average_precision":
                "ap",

            "log_loss":
                "logloss",
        }[
            metric_name
        ]

        output[
            f"delta_{short_name}_augmented_minus_baseline"
        ] = value

    return output


def summarize_bootstrap(
    replicates: pd.DataFrame,
) -> pd.DataFrame:
    directions = {
        "delta_aurc_augmented_minus_baseline":
            "negative",

        "delta_risk50_augmented_minus_baseline":
            "negative",

        "delta_spearman_augmented_minus_uncertainty":
            "positive",

        "delta_spearman_certificate_minus_uncertainty":
            "positive",

        "delta_aurc_certificate_minus_uncertainty":
            "negative",

        "delta_auc_augmented_minus_baseline":
            "positive",

        "delta_ap_augmented_minus_baseline":
            "positive",

        "delta_logloss_augmented_minus_baseline":
            "negative",
    }

    rows = []
    p_values = {}

    for column, direction in (
        directions.items()
    ):
        values = pd.to_numeric(
            replicates[
                column
            ],
            errors="coerce",
        ).dropna().to_numpy(
            dtype=np.float64
        )

        if len(
            values
        ) == 0:
            raise RuntimeError(
                f"No valid bootstrap values for {column}"
            )

        if direction == "negative":
            favorable = (
                values
                < 0.0
            )

            unfavorable_count = int(
                np.sum(
                    values
                    >= 0.0
                )
            )

        else:
            favorable = (
                values
                > 0.0
            )

            unfavorable_count = int(
                np.sum(
                    values
                    <= 0.0
                )
            )

        p_value = float(
            (
                unfavorable_count
                + 1
            )
            / (
                len(
                    values
                )
                + 1
            )
        )

        p_values[
            column
        ] = p_value

        rows.append(
            {
                "comparison":
                    column,

                "n_valid":
                    int(
                        len(
                            values
                        )
                    ),

                "mean_delta":
                    float(
                        np.mean(
                            values
                        )
                    ),

                "median_delta":
                    float(
                        np.median(
                            values
                        )
                    ),

                "ci_lower_95":
                    float(
                        np.quantile(
                            values,
                            0.025,
                        )
                    ),

                "ci_upper_95":
                    float(
                        np.quantile(
                            values,
                            0.975,
                        )
                    ),

                "favorable_direction":
                    direction,

                "favorable_fraction":
                    float(
                        favorable.mean()
                    ),

                "p_one_sided":
                    p_value,
            }
        )

    q_values = bh_adjust(
        p_values
    )

    for row in rows:
        row[
            "bh_q_value"
        ] = q_values[
            row[
                "comparison"
            ]
        ]

    return pd.DataFrame(
        rows
    )


def main() -> None:
    args = parse_args()

    # Resolve the output path once at startup. This prevents a relative
    # temporary path from becoming invalid if any imported component
    # changes process-level path state.
    args.out_dir = args.out_dir.expanduser()

    if not args.out_dir.is_absolute():
        args.out_dir = (
            Path.cwd()
            / args.out_dir
        ).resolve()
    else:
        args.out_dir = args.out_dir.resolve()

    args.out_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Resolved output directory:",
        args.out_dir,
    )

    protocol = read_json(
        PROTOCOL_PATH
    )

    verified_hashes = verify_frozen_inputs(
        protocol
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

    temporary_out = args.out_dir.with_name(
        args.out_dir.name
        + ".tmp"
    )

    if temporary_out.exists():
        shutil.rmtree(
            temporary_out
        )

    temporary_out.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Temporary output directory:",
        temporary_out,
    )

    if not temporary_out.is_dir():
        raise RuntimeError(
            f"Failed to create temporary directory: {temporary_out}"
        )

    calibration = (
        load_calibration_module()
    )

    artifacts = joblib.load(
        ARTIFACT_PATH
    )

    table = pd.read_csv(
        TEST_PATH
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
        "test"
    ).all():
        raise RuntimeError(
            "Test replay contains non-test rows."
        )

    if table.duplicated(
        [
            "patient",
            "recording",
            "window_index",
        ]
    ).any():
        raise RuntimeError(
            "Test replay key is not unique."
        )

    target_name = str(
        artifacts[
            "target"
        ]
    )

    baseline_features = list(
        artifacts[
            "baseline_features"
        ]
    )

    augmented_features = list(
        artifacts[
            "augmented_features"
        ]
    )

    selected_candidate = str(
        artifacts[
            "selected_structural_candidate"
        ]
    )

    severe_threshold = float(
        artifacts[
            "severe_threshold"
        ]
    )

    required_columns = {
        target_name,
        selected_candidate,
        "prediction_uncertainty",
        "branch_disagreement",
        "log_operator_defect",
        "log_evidence_pc1_raw",
        "log_evidence_pc1_relative",
        *baseline_features,
        *augmented_features,
    }

    missing = sorted(
        required_columns
        - set(
            table.columns
        )
    )

    if missing:
        raise KeyError(
            "Test replay missing columns: "
            + ", ".join(
                missing
            )
        )

    if not np.isfinite(
        table[
            list(
                required_columns
            )
        ].to_numpy(
            dtype=np.float64
        )
    ).all():
        raise RuntimeError(
            "Non-finite values in test replay."
        )

    target = table[
        target_name
    ].to_numpy(
        dtype=np.float64
    )

    severe = (
        target
        >= severe_threshold
    ).astype(
        np.int64
    )

    tie_breaker = (
        calibration.make_tie_breaker(
            table
        )
    )

    baseline_score = artifacts[
        "baseline_model"
    ].predict(
        table[
            baseline_features
        ]
    )

    augmented_score = artifacts[
        "augmented_model"
    ].predict(
        table[
            augmented_features
        ]
    )

    certificate_score = table[
        selected_candidate
    ].to_numpy(
        dtype=np.float64
    )

    scores = {
        "baseline_ridge":
            baseline_score,

        "augmented_ridge":
            augmented_score,

        "certificate_only":
            certificate_score,

        "prediction_uncertainty":
            table[
                "prediction_uncertainty"
            ].to_numpy(
                dtype=np.float64
            ),

        "branch_disagreement":
            table[
                "branch_disagreement"
            ].to_numpy(
                dtype=np.float64
            ),

        "operator_defect":
            table[
                "log_operator_defect"
            ].to_numpy(
                dtype=np.float64
            ),

        "evidence_pc1_raw":
            table[
                "log_evidence_pc1_raw"
            ].to_numpy(
                dtype=np.float64
            ),

        "evidence_pc1_relative":
            table[
                "log_evidence_pc1_relative"
            ].to_numpy(
                dtype=np.float64
            ),
    }

    continuous_metrics, curves = (
        evaluate_continuous_scores(
            calibration=calibration,
            table=table,
            target=target,
            tie_breaker=tie_breaker,
            scores=scores,
        )
    )

    probabilities = {
        "baseline":
            probability_from_platt(
                artifacts[
                    "baseline_platt"
                ],
                baseline_score,
            ),

        "augmented":
            probability_from_platt(
                artifacts[
                    "augmented_platt"
                ],
                augmented_score,
            ),

        "certificate_only":
            probability_from_platt(
                artifacts[
                    "certificate_platt"
                ],
                certificate_score,
            ),
    }

    binary_metrics = {
        model_name:
            calibration.binary_metrics(
                severe,
                probability,
            )
        for model_name, probability in (
            probabilities.items()
        )
    }

    calibrated_scores = {
        "baseline":
            artifacts[
                "baseline_isotonic"
            ].predict(
                baseline_score
            ),

        "augmented":
            artifacts[
                "augmented_isotonic"
            ].predict(
                augmented_score
            ),

        "certificate_only":
            artifacts[
                "certificate_isotonic"
            ].predict(
                certificate_score
            ),
    }

    operating_points = (
        evaluate_operating_points(
            target=target,
            severe=severe,
            calibrated_scores=(
                calibrated_scores
            ),
            thresholds=artifacts[
                "operating_thresholds"
            ],
        )
    )

    # ========================================================
    # Paired recording-block bootstrap
    # ========================================================

    grouped_indices = table.groupby(
        [
            "patient",
            "recording",
        ],
        sort=True,
    ).indices

    group_names = list(
        grouped_indices
    )

    group_arrays = [
        np.asarray(
            grouped_indices[
                group_name
            ],
            dtype=np.int64,
        )
        for group_name in group_names
    ]

    if len(
        group_arrays
    ) != 64:
        raise RuntimeError(
            f"Expected 64 test recordings, "
            f"got {len(group_arrays)}."
        )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    bootstrap_rows = []

    for replicate in range(
        args.bootstrap_replicates
    ):
        sampled_group_indices = rng.integers(
            low=0,
            high=len(
                group_arrays
            ),
            size=len(
                group_arrays
            ),
        )

        sampled_rows = np.concatenate(
            [
                group_arrays[
                    group_index
                ]
                for group_index in (
                    sampled_group_indices
                )
            ]
        )

        row = bootstrap_once(
            calibration=calibration,
            table=table,
            target=target,
            severe=severe,
            tie_breaker=tie_breaker,
            scores=scores,
            probabilities=probabilities,
            sampled_indices=sampled_rows,
        )

        row[
            "replicate"
        ] = replicate

        bootstrap_rows.append(
            row
        )

        if (
            replicate == 0
            or (replicate + 1) % 250 == 0
            or replicate + 1
            == args.bootstrap_replicates
        ):
            print(
                "Bootstrap:",
                replicate + 1,
                "/",
                args.bootstrap_replicates,
            )

    bootstrap_replicates = pd.DataFrame(
        bootstrap_rows
    )

    bootstrap_summary = summarize_bootstrap(
        bootstrap_replicates
    )

    metric_lookup = continuous_metrics.set_index(
        "score_name"
    )

    baseline_metrics = metric_lookup.loc[
        "baseline_ridge"
    ]

    augmented_metrics = metric_lookup.loc[
        "augmented_ridge"
    ]

    certificate_metrics = metric_lookup.loc[
        "certificate_only"
    ]

    uncertainty_metrics = metric_lookup.loc[
        "prediction_uncertainty"
    ]

    success_rules = {
        "augmented_aurc_better":
            bool(
                augmented_metrics[
                    "aurc"
                ]
                < baseline_metrics[
                    "aurc"
                ]
            ),

        "augmented_risk50_better":
            bool(
                augmented_metrics[
                    "risk_at_50"
                ]
                < baseline_metrics[
                    "risk_at_50"
                ]
            ),

        "certificate_or_augmented_spearman_better_than_uncertainty":
            bool(
                max(
                    augmented_metrics[
                        "spearman"
                    ],
                    certificate_metrics[
                        "spearman"
                    ],
                )
                > uncertainty_metrics[
                    "spearman"
                ]
            ),
    }

    success_rules[
        "all_primary_rules_pass"
    ] = bool(
        all(
            success_rules.values()
        )
    )

    output_table = table[
        [
            "patient",
            "recording",
            "window_index",
            "window_start_sec",
            "window_end_sec",
            "sequence_id",
            "label",
            target_name,
        ]
    ].copy()

    output_table[
        "severe_failure"
    ] = severe

    output_table[
        "baseline_raw"
    ] = baseline_score

    output_table[
        "augmented_raw"
    ] = augmented_score

    output_table[
        "certificate_raw"
    ] = certificate_score

    output_table[
        "prediction_uncertainty"
    ] = scores[
        "prediction_uncertainty"
    ]

    output_table[
        "baseline_calibrated"
    ] = calibrated_scores[
        "baseline"
    ]

    output_table[
        "augmented_calibrated"
    ] = calibrated_scores[
        "augmented"
    ]

    output_table[
        "certificate_calibrated"
    ] = calibrated_scores[
        "certificate_only"
    ]

    output_table[
        "baseline_probability"
    ] = probabilities[
        "baseline"
    ]

    output_table[
        "augmented_probability"
    ] = probabilities[
        "augmented"
    ]

    output_table[
        "certificate_probability"
    ] = probabilities[
        "certificate_only"
    ]

    # Defensive recreation immediately before persistence.
    # This changes no statistical computation.
    temporary_out.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not temporary_out.is_dir():
        raise RuntimeError(
            f"Temporary output directory disappeared: {temporary_out}"
        )

    # Persist the bootstrap outputs first. If a later formatting or
    # reporting step fails, the expensive 2000-replicate computation
    # remains available for audit.
    bootstrap_replicates.to_csv(
        temporary_out
        / "test_bootstrap_replicates.csv",
        index=False,
    )

    bootstrap_summary.to_csv(
        temporary_out
        / "test_bootstrap_summary.csv",
        index=False,
    )

    output_table.to_csv(
        temporary_out
        / "test_replay_predictions.csv",
        index=False,
    )

    continuous_metrics.to_csv(
        temporary_out
        / "test_continuous_metrics.csv",
        index=False,
    )

    curves.to_csv(
        temporary_out
        / "test_risk_coverage_curves.csv",
        index=False,
    )

    operating_points.to_csv(
        temporary_out
        / "test_operating_points.csv",
        index=False,
    )

    bootstrap_replicates.to_csv(
        temporary_out
        / "test_bootstrap_replicates.csv",
        index=False,
    )

    bootstrap_summary.to_csv(
        temporary_out
        / "test_bootstrap_summary.csv",
        index=False,
    )

    write_json(
        temporary_out
        / "test_binary_metrics.json",
        binary_metrics,
    )

    report_payload = {
        "created_utc":
            utc_now(),

        "status":
            (
                "Previously analyzed held-out test replay; "
                "not a fresh lockbox."
            ),

        "test_rows":
            int(
                len(
                    table
                )
            ),

        "test_recordings":
            int(
                len(
                    group_arrays
                )
            ),

        "severe_threshold":
            severe_threshold,

        "severe_count":
            int(
                severe.sum()
            ),

        "severe_fraction":
            float(
                severe.mean()
            ),

        "selected_structural_candidate":
            selected_candidate,

        "baseline_features":
            baseline_features,

        "augmented_features":
            augmented_features,

        "primary_results": {
            "baseline_aurc":
                float(
                    baseline_metrics[
                        "aurc"
                    ]
                ),

            "augmented_aurc":
                float(
                    augmented_metrics[
                        "aurc"
                    ]
                ),

            "certificate_aurc":
                float(
                    certificate_metrics[
                        "aurc"
                    ]
                ),

            "uncertainty_aurc":
                float(
                    uncertainty_metrics[
                        "aurc"
                    ]
                ),

            "baseline_risk_at_50":
                float(
                    baseline_metrics[
                        "risk_at_50"
                    ]
                ),

            "augmented_risk_at_50":
                float(
                    augmented_metrics[
                        "risk_at_50"
                    ]
                ),

            "baseline_spearman":
                float(
                    baseline_metrics[
                        "spearman"
                    ]
                ),

            "augmented_spearman":
                float(
                    augmented_metrics[
                        "spearman"
                    ]
                ),

            "certificate_spearman":
                float(
                    certificate_metrics[
                        "spearman"
                    ]
                ),

            "uncertainty_spearman":
                float(
                    uncertainty_metrics[
                        "spearman"
                    ]
                ),
        },

        "binary_metrics":
            binary_metrics,

        "success_rules":
            success_rules,

        "bootstrap_replicates":
            int(
                args.bootstrap_replicates
            ),

        "bootstrap_seed":
            BOOTSTRAP_SEED,

        "verified_frozen_hashes":
            verified_hashes,

        "evidence_boundary":
            (
                "This evaluates future branch-relative route regret. "
                "It is not a fresh lockbox and is not an exact "
                "posterior-curvature experiment."
            ),
    }

    write_json(
        temporary_out
        / "final_test_replay_report.json",
        report_payload,
    )

    report_lines = [
        "# EEG intertwining held-out test replay",
        "",
        (
            "This is a previously analyzed held-out replay, "
            "not a fresh lockbox."
        ),
        "",
        f"- Test rows: {len(table)}",
        f"- Test recordings: {len(group_arrays)}",
        (
            "- Severe failures: "
            f"{int(severe.sum())}/{len(table)}"
        ),
        "",
        "## Primary continuous results",
        "",
        (
            "- Baseline AURC: "
            f"{float(baseline_metrics['aurc']):.10f}"
        ),
        (
            "- Augmented AURC: "
            f"{float(augmented_metrics['aurc']):.10f}"
        ),
        (
            "- Certificate-only AURC: "
            f"{float(certificate_metrics['aurc']):.10f}"
        ),
        (
            "- Prediction-uncertainty AURC: "
            f"{float(uncertainty_metrics['aurc']):.10f}"
        ),
        (
            "- Baseline risk@50: "
            f"{float(baseline_metrics['risk_at_50']):.10f}"
        ),
        (
            "- Augmented risk@50: "
            f"{float(augmented_metrics['risk_at_50']):.10f}"
        ),
        (
            "- Baseline Spearman: "
            f"{float(baseline_metrics['spearman']):.6f}"
        ),
        (
            "- Augmented Spearman: "
            f"{float(augmented_metrics['spearman']):.6f}"
        ),
        (
            "- Certificate Spearman: "
            f"{float(certificate_metrics['spearman']):.6f}"
        ),
        (
            "- Prediction-uncertainty Spearman: "
            f"{float(uncertainty_metrics['spearman']):.6f}"
        ),
        "",
        "## Frozen success rules",
        "",
        (
            "- Augmented AURC better: "
            f"{success_rules['augmented_aurc_better']}"
        ),
        (
            "- Augmented risk@50 better: "
            f"{success_rules['augmented_risk50_better']}"
        ),
        (
            "- Certificate/augmented Spearman better than "
            "uncertainty: "
            f"{success_rules['certificate_or_augmented_spearman_better_than_uncertainty']}"
        ),
        (
            "- All primary rules pass: "
            f"{success_rules['all_primary_rules_pass']}"
        ),
        "",
        (
            "No post-calibration model, score, endpoint, "
            "horizon, or threshold change was performed."
        ),
    ]

    (
        temporary_out
        / "TEST_REPLAY_REPORT.md"
    ).write_text(
        "\n".join(
            report_lines
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = {}

    for path in sorted(
        temporary_out.iterdir()
    ):
        if path.is_file():
            manifest[
                path.name
            ] = sha256_file(
                path
            )

    write_json(
        temporary_out
        / "output_sha256_manifest.json",
        manifest,
    )

    if args.out_dir.exists():
        shutil.rmtree(
            args.out_dir
        )

    os.replace(
        temporary_out,
        args.out_dir,
    )

    print()
    print("=" * 88)
    print("EEG HELD-OUT TEST REPLAY COMPLETE")
    print("=" * 88)

    print(
        continuous_metrics[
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
        "Binary metrics:"
    )

    print(
        json.dumps(
            binary_metrics,
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print(
        "Success rules:"
    )

    print(
        json.dumps(
            success_rules,
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print(
        "Output:",
        args.out_dir,
    )


if __name__ == "__main__":
    main()
