from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from scipy.stats import spearmanr

from sklearn.metrics import (
    average_precision_score,
    log_loss,
    mean_squared_error,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]

GENERATOR_PATH = (
    ROOT
    / "implementation"
    / "119_build_traffic_intertwining_exact_benchmark_v2.py"
)

PRELOCKBOX_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_prelockbox"
)

PRELOCKBOX_ANALYSIS = (
    PRELOCKBOX_ROOT
    / "episode_certificate_analysis_table.csv"
)

PROTOCOL_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_protocol"
)

FROZEN_GENERATOR_HASH_PATH = (
    PROTOCOL_ROOT
    / "script_sha256_before_prelockbox.txt"
)

READOUT_CLARIFICATION = (
    PROTOCOL_ROOT
    / "LOCKBOX_READOUT_CLARIFICATION.md"
)

CALIBRATION_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_certificate_calibration_v1"
)

FROZEN_PROTOCOL_PATH = (
    CALIBRATION_ROOT
    / "frozen_protocol.json"
)

FROZEN_ARTIFACT_PATH = (
    CALIBRATION_ROOT
    / "frozen_calibration_artifacts.joblib"
)

OPERATING_THRESHOLDS_PATH = (
    CALIBRATION_ROOT
    / "operating_thresholds.json"
)

DEFAULT_OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_lockbox_final"
)

OPENING_FLAG = (
    PROTOCOL_ROOT
    / "LOCKBOX_OPENING_IN_PROGRESS.json"
)

OPENED_FLAG = (
    PROTOCOL_ROOT
    / "LOCKBOX_OPENED.json"
)

EPS = 1e-12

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

CONTINUOUS_SCORE_COLUMNS = {
    "negative_confidence":
        "negative_confidence",

    "current_error":
        "log_current_error",

    "raw_graph_drift":
        "log_raw_graph_drift",

    "operator_defect":
        "log_operator_defect",

    "evidence_defect":
        "log_evidence_defect",

    "structural_certificate":
        "log_structural_certificate",

    "baseline_raw":
        "baseline_raw",

    "augmented_raw":
        "augmented_raw",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Open the frozen traffic lockbox exactly once, "
            "evaluate the frozen certificate, and write an "
            "atomic final report."
        )
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
    )

    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=2000,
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
        )
        + "\n",
        encoding="utf-8",
    )


def load_generator(path: Path):
    spec = importlib.util.spec_from_file_location(
        "traffic_intertwining_v2_frozen",
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import generator: {path}"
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


def parse_frozen_hash(path: Path) -> str:
    content = path.read_text(
        encoding="utf-8"
    ).strip()

    if not content:
        raise RuntimeError(
            f"Empty hash file: {path}"
        )

    return content.split()[0]


def create_exclusive_flag(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    descriptor = os.open(
        path,
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL,
        0o644,
    )

    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                payload,
                handle,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )

            handle.write("\n")
            handle.flush()
            os.fsync(
                handle.fileno()
            )

    except Exception:
        try:
            os.close(
                descriptor
            )
        except OSError:
            pass

        raise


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
) -> pd.DataFrame:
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
            "Target and risk score lengths differ."
        )

    order = np.argsort(
        risk_score,
        kind="mergesort",
    )

    sorted_risk = y_true[
        order
    ]

    rows = []

    for coverage in COVERAGE_GRID:
        accepted_count = max(
            1,
            int(
                np.ceil(
                    coverage
                    * len(sorted_risk)
                )
            ),
        )

        accepted = sorted_risk[
            :accepted_count
        ]

        rows.append(
            {
                "coverage": float(
                    coverage
                ),
                "accepted_count": int(
                    accepted_count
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


def continuous_metrics(
    y_true: np.ndarray,
    score: np.ndarray,
) -> tuple[
    dict[str, float],
    pd.DataFrame,
]:
    curve = risk_coverage_curve(
        y_true,
        score,
    )

    def risk_at(
        coverage: float,
    ) -> float:
        return float(
            curve.loc[
                np.isclose(
                    curve["coverage"],
                    coverage,
                ),
                "selective_risk_mean",
            ].iloc[0]
        )

    metrics = {
        "n": int(
            len(y_true)
        ),
        "spearman": safe_spearman(
            y_true,
            score,
        ),
        "aurc": normalized_aurc(
            curve
        ),
        "risk_at_20": risk_at(
            0.20
        ),
        "risk_at_50": risk_at(
            0.50
        ),
        "risk_at_80": risk_at(
            0.80
        ),
    }

    return metrics, curve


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


def bh_adjust(
    p_values: dict[str, float],
) -> dict[str, float]:
    items = sorted(
        p_values.items(),
        key=lambda item: item[1],
    )

    m = len(items)

    adjusted = {}

    running = 1.0

    for reverse_index in range(
        m - 1,
        -1,
        -1,
    ):
        name, p_value = items[
            reverse_index
        ]

        rank = reverse_index + 1

        candidate = min(
            1.0,
            p_value
            * m
            / rank,
        )

        running = min(
            running,
            candidate,
        )

        adjusted[name] = running

    return adjusted


def add_analysis_columns(
    table: pd.DataFrame,
) -> pd.DataFrame:
    table = table.copy()

    eps = 1e-10

    table[
        "future_log_excess_ratio"
    ] = np.log(
        np.maximum(
            (
                table["loss_retrieve"]
                + eps
            )
            / (
                table["loss_oracle_mean"]
                + eps
            ),
            1.0,
        )
    )

    table[
        "future_relative_excess"
    ] = np.maximum(
        (
            table["loss_retrieve"]
            - table["loss_oracle_mean"]
        )
        / (
            table["loss_oracle_mean"]
            + eps
        ),
        0.0,
    )

    table[
        "negative_confidence"
    ] = (
        -table[
            "confidence_ensemble"
        ]
    )

    table[
        "log_current_error"
    ] = np.log1p(
        np.maximum(
            table["current_error"],
            0.0,
        )
    )

    table[
        "log_raw_graph_drift"
    ] = np.log1p(
        np.maximum(
            table["raw_graph_drift"],
            0.0,
        )
    )

    table[
        "log_operator_defect"
    ] = np.log1p(
        np.maximum(
            table["operator_defect_fro"],
            0.0,
        )
    )

    table[
        "log_evidence_defect"
    ] = np.log1p(
        np.maximum(
            table["evidence_defect_norm"],
            0.0,
        )
    )

    table[
        "log_structural_certificate"
    ] = np.log1p(
        np.maximum(
            table[
                "certificate_structural_only"
            ],
            0.0,
        )
    )

    timestamp = pd.to_datetime(
        table["timestamp_ns"],
        unit="ns",
        utc=True,
        errors="coerce",
    )

    if timestamp.isna().any():
        raise RuntimeError(
            "Invalid lockbox timestamps."
        )

    table[
        "calendar_date"
    ] = timestamp.dt.strftime(
        "%Y-%m-%d"
    )

    return table


def generate_lockbox(
    generator,
) -> tuple[
    pd.DataFrame,
    dict[str, np.ndarray],
    dict[str, Any],
]:
    config = generator.Config(
        seed=20260717,
        episodes_per_split_per_regime=160,
    )

    contract = generator.load_contract(
        generator.CONTRACT_PATH,
        generator.METADATA_PATH,
        config,
    )

    static_graph = contract[
        "static_graph"
    ]

    edge_target, edge_source = (
        generator.edge_support(
            static_graph
        )
    )

    split_ranges = (
        generator.make_split_ranges(
            contract["train_end"],
            config,
        )
    )

    all_jobs = generator.build_job_list(
        split_ranges,
        config,
        max_total_episodes=None,
    )

    indexed_lockbox_jobs = [
        (
            episode_id,
            split,
            regime,
            anchor,
        )
        for episode_id, (
            split,
            regime,
            anchor,
        )
        in enumerate(all_jobs)
        if split == "lockbox"
    ]

    if len(all_jobs) != 1920:
        raise RuntimeError(
            f"Expected 1920 global jobs, got "
            f"{len(all_jobs)}."
        )

    if len(indexed_lockbox_jobs) != 480:
        raise RuntimeError(
            f"Expected 480 lockbox jobs, got "
            f"{len(indexed_lockbox_jobs)}."
        )

    global_ids = [
        item[0]
        for item in indexed_lockbox_jobs
    ]

    if global_ids != list(
        range(
            1440,
            1920,
        )
    ):
        raise RuntimeError(
            "Unexpected lockbox global episode IDs."
        )

    scalar_rows = []
    compact_arrays = []

    for position, (
        episode_id,
        split,
        regime,
        anchor,
    ) in enumerate(
        indexed_lockbox_jobs,
        start=1,
    ):
        episode_seed = (
            config.seed
            + 1_000_003
            * (
                episode_id
                + 1
            )
            + 10_007
            * (
                generator.SPLITS.index(
                    split
                )
                + 1
            )
            + 101
            * (
                generator.REGIMES.index(
                    regime
                )
                + 1
            )
        )

        rng = np.random.default_rng(
            episode_seed
        )

        scalar, arrays = (
            generator.make_episode(
                episode_id=episode_id,
                split=split,
                regime=regime,
                anchor=anchor,
                residual=contract[
                    "residual"
                ],
                innovation=contract[
                    "innovation"
                ],
                timestamps_ns=contract[
                    "timestamps_ns"
                ],
                static_graph=static_graph,
                edge_target=edge_target,
                edge_source=edge_source,
                rng=rng,
                config=config,
                save_full_matrices=False,
            )
        )

        scalar[
            "episode_seed"
        ] = episode_seed

        scalar[
            "full_matrix_audit_saved"
        ] = 0

        scalar_rows.append(
            scalar
        )

        compact_arrays.append(
            arrays
        )

        if (
            position == 1
            or position % 40 == 0
            or position == 480
        ):
            print(
                f"Generated lockbox "
                f"{position:3d}/480"
            )

    table = pd.DataFrame(
        scalar_rows
    )

    generator.validate_hard_contract(
        table
    )

    if set(table["split"]) != {
        "lockbox"
    }:
        raise RuntimeError(
            "Generated rows are not lockbox-only."
        )

    if not table[
        "episode_id"
    ].is_unique:
        raise RuntimeError(
            "Lockbox episode_id is not unique."
        )

    if not table[
        "anchor_index"
    ].is_unique:
        raise RuntimeError(
            "Lockbox anchor_index is not unique."
        )

    stacked = generator.stack_arrays(
        compact_arrays
    )

    generation_manifest = {
        "n_global_jobs": int(
            len(all_jobs)
        ),
        "n_lockbox_jobs": int(
            len(table)
        ),
        "global_episode_id_min": int(
            table["episode_id"].min()
        ),
        "global_episode_id_max": int(
            table["episode_id"].max()
        ),
        "lockbox_anchor_min": int(
            table["anchor_index"].min()
        ),
        "lockbox_anchor_max": int(
            table["anchor_index"].max()
        ),
        "split_ranges": {
            name: {
                "start": int(
                    bounds[0]
                ),
                "end": int(
                    bounds[1]
                ),
            }
            for name, bounds
            in split_ranges.items()
        },
        "contract_sources": contract[
            "sources"
        ],
        "n_nodes": int(
            static_graph.shape[0]
        ),
        "n_road_edges": int(
            len(edge_target)
        ),
    }

    return (
        table,
        stacked,
        generation_manifest,
    )


def add_frozen_predictions(
    table: pd.DataFrame,
    protocol: dict[str, Any],
    artifacts: dict[str, Any],
) -> pd.DataFrame:
    table = table.copy()

    baseline_features = protocol[
        "baseline_features"
    ]

    augmented_features = protocol[
        "augmented_features"
    ]

    table[
        "baseline_raw"
    ] = np.maximum(
        artifacts[
            "baseline_model"
        ].predict(
            table[
                baseline_features
            ]
        ),
        0.0,
    )

    table[
        "augmented_raw"
    ] = np.maximum(
        artifacts[
            "augmented_model"
        ].predict(
            table[
                augmented_features
            ]
        ),
        0.0,
    )

    table[
        "certificate_raw"
    ] = table[
        "log_structural_certificate"
    ]

    table[
        "baseline_calibrated"
    ] = artifacts[
        "baseline_isotonic"
    ].predict(
        table[
            "baseline_raw"
        ].to_numpy()
    )

    table[
        "augmented_calibrated"
    ] = artifacts[
        "augmented_isotonic"
    ].predict(
        table[
            "augmented_raw"
        ].to_numpy()
    )

    table[
        "certificate_calibrated"
    ] = artifacts[
        "certificate_isotonic"
    ].predict(
        table[
            "certificate_raw"
        ].to_numpy()
    )

    table[
        "baseline_probability"
    ] = artifacts[
        "baseline_platt"
    ].predict_proba(
        table[
            "baseline_raw"
        ].to_numpy().reshape(
            -1,
            1,
        )
    )[:, 1]

    table[
        "augmented_probability"
    ] = artifacts[
        "augmented_platt"
    ].predict_proba(
        table[
            "augmented_raw"
        ].to_numpy().reshape(
            -1,
            1,
        )
    )[:, 1]

    table[
        "certificate_probability"
    ] = artifacts[
        "certificate_platt"
    ].predict_proba(
        table[
            "certificate_raw"
        ].to_numpy().reshape(
            -1,
            1,
        )
    )[:, 1]

    severe_threshold = float(
        protocol[
            "severe_failure_threshold"
        ]
    )

    table[
        "severe_failure"
    ] = (
        table[
            "future_log_excess_ratio"
        ]
        >= severe_threshold
    ).astype(
        np.int64
    )

    return table


def evaluate_continuous(
    table: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    y_true = table[
        "future_log_excess_ratio"
    ].to_numpy(
        dtype=np.float64
    )

    metric_rows = []
    curve_rows = []

    for score_name, column in (
        CONTINUOUS_SCORE_COLUMNS.items()
    ):
        metrics, curve = continuous_metrics(
            y_true,
            table[column].to_numpy(
                dtype=np.float64
            ),
        )

        metric_rows.append(
            {
                "score_name": score_name,
                **metrics,
            }
        )

        curve.insert(
            0,
            "score_name",
            score_name,
        )

        curve_rows.append(
            curve
        )

    metrics = pd.DataFrame(
        metric_rows
    ).sort_values(
        by=[
            "aurc",
            "spearman",
        ],
        ascending=[
            True,
            False,
        ],
    ).reset_index(
        drop=True
    )

    curves = pd.concat(
        curve_rows,
        axis=0,
        ignore_index=True,
    )

    return metrics, curves


def evaluate_binary(
    table: pd.DataFrame,
) -> dict[str, Any]:
    y_true = table[
        "severe_failure"
    ].to_numpy(
        dtype=np.int64
    )

    return {
        "n": int(
            len(y_true)
        ),
        "positive_count": int(
            y_true.sum()
        ),
        "positive_fraction": float(
            y_true.mean()
        ),
        "baseline":
            binary_metrics(
                y_true,
                table[
                    "baseline_probability"
                ],
            ),
        "augmented":
            binary_metrics(
                y_true,
                table[
                    "augmented_probability"
                ],
            ),
        "certificate_only":
            binary_metrics(
                y_true,
                table[
                    "certificate_probability"
                ],
            ),
    }


def evaluate_operating_points(
    table: pd.DataFrame,
    thresholds: dict[str, Any],
) -> pd.DataFrame:
    rows = []

    score_columns = {
        "baseline":
            "baseline_calibrated",

        "augmented":
            "augmented_calibrated",

        "certificate_only":
            "certificate_calibrated",
    }

    for model_name, column in (
        score_columns.items()
    ):
        for operating_name, threshold in (
            thresholds[
                model_name
            ].items()
        ):
            accepted = (
                table[column]
                <= float(
                    threshold
                )
            )

            accepted_count = int(
                accepted.sum()
            )

            if accepted_count:
                accepted_frame = table.loc[
                    accepted
                ]

                mean_risk = float(
                    accepted_frame[
                        "future_log_excess_ratio"
                    ].mean()
                )

                median_risk = float(
                    accepted_frame[
                        "future_log_excess_ratio"
                    ].median()
                )

                severe_rate = float(
                    accepted_frame[
                        "severe_failure"
                    ].mean()
                )

            else:
                mean_risk = float(
                    "nan"
                )

                median_risk = float(
                    "nan"
                )

                severe_rate = float(
                    "nan"
                )

            rows.append(
                {
                    "model_name":
                        model_name,

                    "operating_name":
                        operating_name,

                    "threshold": float(
                        threshold
                    ),

                    "accepted_count":
                        accepted_count,

                    "realized_coverage": float(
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


def bootstrap_lockbox(
    table: pd.DataFrame,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(
        seed
    )

    dates = np.asarray(
        sorted(
            table[
                "calendar_date"
            ].unique()
        ),
        dtype=object,
    )

    date_indices = {
        date: np.flatnonzero(
            table[
                "calendar_date"
            ].to_numpy()
            == date
        )
        for date in dates
    }

    rows = []

    for replicate in range(
        replicates
    ):
        sampled_dates = rng.choice(
            dates,
            size=len(dates),
            replace=True,
        )

        indices = np.concatenate(
            [
                date_indices[date]
                for date in sampled_dates
            ]
        )

        sample = table.iloc[
            indices
        ]

        y_true = sample[
            "future_log_excess_ratio"
        ].to_numpy(
            dtype=np.float64
        )

        baseline_metrics, _ = (
            continuous_metrics(
                y_true,
                sample[
                    "baseline_raw"
                ].to_numpy(
                    dtype=np.float64
                ),
            )
        )

        augmented_metrics, _ = (
            continuous_metrics(
                y_true,
                sample[
                    "augmented_raw"
                ].to_numpy(
                    dtype=np.float64
                ),
            )
        )

        certificate_metrics, _ = (
            continuous_metrics(
                y_true,
                sample[
                    "log_structural_certificate"
                ].to_numpy(
                    dtype=np.float64
                ),
            )
        )

        confidence_metrics, _ = (
            continuous_metrics(
                y_true,
                sample[
                    "negative_confidence"
                ].to_numpy(
                    dtype=np.float64
                ),
            )
        )

        evidence_metrics, _ = (
            continuous_metrics(
                y_true,
                sample[
                    "log_evidence_defect"
                ].to_numpy(
                    dtype=np.float64
                ),
            )
        )

        y_binary = sample[
            "severe_failure"
        ].to_numpy(
            dtype=np.int64
        )

        binary_valid = (
            len(
                np.unique(
                    y_binary
                )
            )
            == 2
        )

        if binary_valid:
            baseline_binary = binary_metrics(
                y_binary,
                sample[
                    "baseline_probability"
                ],
            )

            augmented_binary = binary_metrics(
                y_binary,
                sample[
                    "augmented_probability"
                ],
            )

            delta_auc = (
                float(
                    augmented_binary[
                        "auc"
                    ]
                )
                - float(
                    baseline_binary[
                        "auc"
                    ]
                )
            )

            delta_ap = (
                float(
                    augmented_binary[
                        "average_precision"
                    ]
                )
                - float(
                    baseline_binary[
                        "average_precision"
                    ]
                )
            )

            delta_logloss = (
                float(
                    augmented_binary[
                        "log_loss"
                    ]
                )
                - float(
                    baseline_binary[
                        "log_loss"
                    ]
                )
            )

        else:
            delta_auc = float(
                "nan"
            )

            delta_ap = float(
                "nan"
            )

            delta_logloss = float(
                "nan"
            )

        rows.append(
            {
                "replicate":
                    replicate,

                "n_rows": int(
                    len(sample)
                ),

                "n_dates": int(
                    len(dates)
                ),

                "delta_aurc_augmented_minus_baseline":
                    (
                        augmented_metrics[
                            "aurc"
                        ]
                        - baseline_metrics[
                            "aurc"
                        ]
                    ),

                "delta_risk50_augmented_minus_baseline":
                    (
                        augmented_metrics[
                            "risk_at_50"
                        ]
                        - baseline_metrics[
                            "risk_at_50"
                        ]
                    ),

                "delta_spearman_augmented_minus_confidence":
                    (
                        augmented_metrics[
                            "spearman"
                        ]
                        - confidence_metrics[
                            "spearman"
                        ]
                    ),

                "delta_spearman_certificate_minus_confidence":
                    (
                        certificate_metrics[
                            "spearman"
                        ]
                        - confidence_metrics[
                            "spearman"
                        ]
                    ),

                "delta_aurc_certificate_minus_confidence":
                    (
                        certificate_metrics[
                            "aurc"
                        ]
                        - confidence_metrics[
                            "aurc"
                        ]
                    ),

                "delta_aurc_evidence_minus_certificate":
                    (
                        evidence_metrics[
                            "aurc"
                        ]
                        - certificate_metrics[
                            "aurc"
                        ]
                    ),

                "delta_auc_augmented_minus_baseline":
                    delta_auc,

                "delta_ap_augmented_minus_baseline":
                    delta_ap,

                "delta_logloss_augmented_minus_baseline":
                    delta_logloss,
            }
        )

        if (
            replicate == 0
            or (replicate + 1) % 250 == 0
            or replicate + 1 == replicates
        ):
            print(
                f"Bootstrap "
                f"{replicate + 1:4d}/"
                f"{replicates}"
            )

    return pd.DataFrame(
        rows
    )


def summarize_bootstrap(
    replicates: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    lower_better = {
        "delta_aurc_augmented_minus_baseline",
        "delta_risk50_augmented_minus_baseline",
        "delta_aurc_certificate_minus_confidence",
        "delta_aurc_evidence_minus_certificate",
        "delta_logloss_augmented_minus_baseline",
    }

    higher_better = {
        "delta_spearman_augmented_minus_confidence",
        "delta_spearman_certificate_minus_confidence",
        "delta_auc_augmented_minus_baseline",
        "delta_ap_augmented_minus_baseline",
    }

    raw_p_values = {}

    for column in [
        item
        for item in replicates.columns
        if item.startswith(
            "delta_"
        )
    ]:
        values = replicates[
            column
        ].dropna().to_numpy(
            dtype=np.float64
        )

        if len(values) == 0:
            continue

        if column in lower_better:
            favorable_fraction = float(
                np.mean(
                    values < 0.0
                )
            )

            p_one_sided = float(
                (
                    1
                    + np.sum(
                        values >= 0.0
                    )
                )
                / (
                    len(values)
                    + 1
                )
            )

            favorable_direction = (
                "negative"
            )

        elif column in higher_better:
            favorable_fraction = float(
                np.mean(
                    values > 0.0
                )
            )

            p_one_sided = float(
                (
                    1
                    + np.sum(
                        values <= 0.0
                    )
                )
                / (
                    len(values)
                    + 1
                )
            )

            favorable_direction = (
                "positive"
            )

        else:
            favorable_fraction = float(
                "nan"
            )

            p_one_sided = float(
                "nan"
            )

            favorable_direction = (
                "not_predeclared"
            )

        raw_p_values[
            column
        ] = p_one_sided

        rows.append(
            {
                "comparison":
                    column,

                "n_valid":
                    int(
                        len(values)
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
                    favorable_direction,

                "favorable_fraction":
                    favorable_fraction,

                "p_one_sided":
                    p_one_sided,
            }
        )

    valid_p_values = {
        key: value
        for key, value in (
            raw_p_values.items()
        )
        if np.isfinite(
            value
        )
    }

    adjusted = bh_adjust(
        valid_p_values
    )

    summary = pd.DataFrame(
        rows
    )

    summary[
        "bh_q_value"
    ] = summary[
        "comparison"
    ].map(
        adjusted
    )

    return summary


def main() -> None:
    args = parse_args()

    required_files = [
        GENERATOR_PATH,
        PRELOCKBOX_ANALYSIS,
        FROZEN_GENERATOR_HASH_PATH,
        READOUT_CLARIFICATION,
        FROZEN_PROTOCOL_PATH,
        FROZEN_ARTIFACT_PATH,
        OPERATING_THRESHOLDS_PATH,
    ]

    missing_files = [
        path
        for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing required frozen files:\n"
            + "\n".join(
                str(path)
                for path in missing_files
            )
        )

    if OPENED_FLAG.exists():
        raise RuntimeError(
            "Lockbox has already been opened:\n"
            f"{OPENED_FLAG}"
        )

    if OPENING_FLAG.exists():
        raise RuntimeError(
            "A previous lockbox-opening attempt exists:\n"
            f"{OPENING_FLAG}\n"
            "Do not silently rerun. Audit the previous "
            "attempt first."
        )

    if args.out_dir.exists():
        raise FileExistsError(
            "Final lockbox output already exists:\n"
            f"{args.out_dir}"
        )

    frozen_generator_hash = (
        parse_frozen_hash(
            FROZEN_GENERATOR_HASH_PATH
        )
    )

    current_generator_hash = (
        sha256_file(
            GENERATOR_PATH
        )
    )

    if (
        current_generator_hash
        != frozen_generator_hash
    ):
        raise RuntimeError(
            "Generator hash differs from the "
            "pre-lockbox frozen hash.\n"
            f"Frozen:  {frozen_generator_hash}\n"
            f"Current: {current_generator_hash}"
        )

    protocol = read_json(
        FROZEN_PROTOCOL_PATH
    )

    current_input_hash = sha256_file(
        PRELOCKBOX_ANALYSIS
    )

    if (
        current_input_hash
        != protocol[
            "input_sha256"
        ]
    ):
        raise RuntimeError(
            "Pre-lockbox analysis table hash differs "
            "from frozen_protocol.json."
        )

    if (
        protocol[
            "lockbox_status"
        ]
        != "not present and not accessed"
    ):
        raise RuntimeError(
            "Frozen protocol does not certify an "
            "unaccessed lockbox."
        )

    opening_payload = {
        "opened_attempt_utc":
            utc_now(),

        "generator_path":
            str(
                GENERATOR_PATH.resolve()
            ),

        "generator_sha256":
            current_generator_hash,

        "frozen_protocol_path":
            str(
                FROZEN_PROTOCOL_PATH.resolve()
            ),

        "frozen_protocol_sha256":
            sha256_file(
                FROZEN_PROTOCOL_PATH
            ),

        "frozen_artifacts_sha256":
            sha256_file(
                FROZEN_ARTIFACT_PATH
            ),

        "operating_thresholds_sha256":
            sha256_file(
                OPERATING_THRESHOLDS_PATH
            ),

        "readout_clarification_sha256":
            sha256_file(
                READOUT_CLARIFICATION
            ),

        "prelockbox_analysis_sha256":
            current_input_hash,

        "status":
            "opening_in_progress",
    }

    create_exclusive_flag(
        OPENING_FLAG,
        opening_payload,
    )

    temporary_out = (
        args.out_dir.parent
        / (
            args.out_dir.name
            + f".tmp_{os.getpid()}"
        )
    )

    if temporary_out.exists():
        shutil.rmtree(
            temporary_out
        )

    temporary_out.mkdir(
        parents=True,
        exist_ok=False,
    )

    try:
        generator = load_generator(
            GENERATOR_PATH
        )

        table, stacked_arrays, generation_manifest = (
            generate_lockbox(
                generator
            )
        )

        prelockbox = pd.read_csv(
            PRELOCKBOX_ANALYSIS
        )

        if not (
            table[
                "anchor_index"
            ].min()
            > prelockbox[
                "anchor_index"
            ].max()
        ):
            raise RuntimeError(
                "Lockbox anchors are not strictly later "
                "than all pre-lockbox anchors."
            )

        table = add_analysis_columns(
            table
        )

        artifacts = joblib.load(
            FROZEN_ARTIFACT_PATH
        )

        thresholds = read_json(
            OPERATING_THRESHOLDS_PATH
        )

        table = add_frozen_predictions(
            table,
            protocol,
            artifacts,
        )

        continuous, curves = (
            evaluate_continuous(
                table
            )
        )

        binary = evaluate_binary(
            table
        )

        operating = (
            evaluate_operating_points(
                table,
                thresholds,
            )
        )

        bootstrap_replicates = (
            bootstrap_lockbox(
                table,
                replicates=(
                    args.bootstrap_replicates
                ),
                seed=20260731,
            )
        )

        bootstrap_summary = (
            summarize_bootstrap(
                bootstrap_replicates
            )
        )

        continuous_lookup = (
            continuous
            .set_index(
                "score_name"
            )
        )

        rule_1 = bool(
            continuous_lookup.loc[
                "augmented_raw",
                "aurc",
            ]
            < continuous_lookup.loc[
                "baseline_raw",
                "aurc",
            ]
        )

        rule_2 = bool(
            continuous_lookup.loc[
                "augmented_raw",
                "risk_at_50",
            ]
            < continuous_lookup.loc[
                "baseline_raw",
                "risk_at_50",
            ]
        )

        confidence_spearman = float(
            continuous_lookup.loc[
                "negative_confidence",
                "spearman",
            ]
        )

        augmented_spearman = float(
            continuous_lookup.loc[
                "augmented_raw",
                "spearman",
            ]
        )

        certificate_spearman = float(
            continuous_lookup.loc[
                "structural_certificate",
                "spearman",
            ]
        )

        rule_3 = bool(
            max(
                augmented_spearman,
                certificate_spearman,
            )
            > confidence_spearman
        )

        final_summary = {
            "created_utc":
                utc_now(),

            "lockbox_n":
                int(
                    len(table)
                ),

            "lockbox_date_count":
                int(
                    table[
                        "calendar_date"
                    ].nunique()
                ),

            "lockbox_anchor_min":
                int(
                    table[
                        "anchor_index"
                    ].min()
                ),

            "lockbox_anchor_max":
                int(
                    table[
                        "anchor_index"
                    ].max()
                ),

            "severe_threshold":
                float(
                    protocol[
                        "severe_failure_threshold"
                    ]
                ),

            "severe_count":
                int(
                    table[
                        "severe_failure"
                    ].sum()
                ),

            "severe_fraction":
                float(
                    table[
                        "severe_failure"
                    ].mean()
                ),

            "primary_success_rules": {
                "augmented_aurc_better_than_baseline":
                    rule_1,

                "augmented_risk50_better_than_baseline":
                    rule_2,

                "certificate_or_augmented_spearman_better_than_confidence":
                    rule_3,

                "all_primary_rules_pass":
                    bool(
                        rule_1
                        and rule_2
                        and rule_3
                    ),
            },

            "primary_metrics": {
                "baseline_aurc":
                    float(
                        continuous_lookup.loc[
                            "baseline_raw",
                            "aurc",
                        ]
                    ),

                "augmented_aurc":
                    float(
                        continuous_lookup.loc[
                            "augmented_raw",
                            "aurc",
                        ]
                    ),

                "baseline_risk_at_50":
                    float(
                        continuous_lookup.loc[
                            "baseline_raw",
                            "risk_at_50",
                        ]
                    ),

                "augmented_risk_at_50":
                    float(
                        continuous_lookup.loc[
                            "augmented_raw",
                            "risk_at_50",
                        ]
                    ),

                "confidence_spearman":
                    confidence_spearman,

                "augmented_spearman":
                    augmented_spearman,

                "structural_certificate_spearman":
                    certificate_spearman,

                "evidence_defect_aurc":
                    float(
                        continuous_lookup.loc[
                            "evidence_defect",
                            "aurc",
                        ]
                    ),

                "structural_certificate_aurc":
                    float(
                        continuous_lookup.loc[
                            "structural_certificate",
                            "aurc",
                        ]
                    ),
            },

            "binary_metrics":
                binary,

            "generation_manifest":
                generation_manifest,

            "frozen_hashes":
                opening_payload,
        }

        table.to_csv(
            temporary_out
            / "lockbox_episode_predictions.csv",
            index=False,
        )

        continuous.to_csv(
            temporary_out
            / "lockbox_continuous_metrics.csv",
            index=False,
        )

        curves.to_csv(
            temporary_out
            / "lockbox_risk_coverage_curves.csv",
            index=False,
        )

        operating.to_csv(
            temporary_out
            / "lockbox_operating_points.csv",
            index=False,
        )

        bootstrap_replicates.to_csv(
            temporary_out
            / "lockbox_bootstrap_replicates.csv",
            index=False,
        )

        bootstrap_summary.to_csv(
            temporary_out
            / "lockbox_bootstrap_summary.csv",
            index=False,
        )

        np.savez_compressed(
            temporary_out
            / "lockbox_episodes_compact.npz",
            **stacked_arrays,
        )

        write_json(
            temporary_out
            / "lockbox_binary_metrics.json",
            binary,
        )

        write_json(
            temporary_out
            / "final_lockbox_report.json",
            final_summary,
        )

        write_json(
            temporary_out
            / "generation_manifest.json",
            generation_manifest,
        )

        report_lines = [
            "# Final traffic lockbox report",
            "",
            (
                "- Opened and evaluated: "
                f"{final_summary['created_utc']}"
            ),
            (
                "- Episodes: "
                f"{final_summary['lockbox_n']}"
            ),
            (
                "- Calendar dates: "
                f"{final_summary['lockbox_date_count']}"
            ),
            (
                "- Severe failures: "
                f"{final_summary['severe_count']}/"
                f"{final_summary['lockbox_n']}"
            ),
            "",
            "## Primary results",
            "",
            (
                "- Baseline AURC: "
                f"{final_summary['primary_metrics']['baseline_aurc']:.8f}"
            ),
            (
                "- Augmented AURC: "
                f"{final_summary['primary_metrics']['augmented_aurc']:.8f}"
            ),
            (
                "- Baseline risk at 50%: "
                f"{final_summary['primary_metrics']['baseline_risk_at_50']:.8f}"
            ),
            (
                "- Augmented risk at 50%: "
                f"{final_summary['primary_metrics']['augmented_risk_at_50']:.8f}"
            ),
            (
                "- Confidence Spearman: "
                f"{final_summary['primary_metrics']['confidence_spearman']:.6f}"
            ),
            (
                "- Augmented Spearman: "
                f"{final_summary['primary_metrics']['augmented_spearman']:.6f}"
            ),
            (
                "- Structural certificate Spearman: "
                f"{final_summary['primary_metrics']['structural_certificate_spearman']:.6f}"
            ),
            "",
            "## Frozen success rules",
            "",
            (
                "- Augmented AURC better: "
                f"{rule_1}"
            ),
            (
                "- Augmented risk@50 better: "
                f"{rule_2}"
            ),
            (
                "- Certificate/augmented Spearman better than confidence: "
                f"{rule_3}"
            ),
            (
                "- All primary rules pass: "
                f"{rule_1 and rule_2 and rule_3}"
            ),
            "",
            "No post-lockbox model selection or parameter change was performed.",
        ]

        (
            temporary_out
            / "LOCKBOX_REPORT.md"
        ).write_text(
            "\n".join(
                report_lines
            )
            + "\n",
            encoding="utf-8",
        )

        output_hashes = {}

        for path in sorted(
            temporary_out.iterdir()
        ):
            if path.is_file():
                output_hashes[
                    path.name
                ] = sha256_file(
                    path
                )

        write_json(
            temporary_out
            / "output_sha256_manifest.json",
            output_hashes,
        )

        os.replace(
            temporary_out,
            args.out_dir,
        )

        opened_payload = {
            **opening_payload,
            "status":
                "opened_and_evaluated",

            "completed_utc":
                utc_now(),

            "output_dir":
                str(
                    args.out_dir.resolve()
                ),

            "final_report_sha256":
                sha256_file(
                    args.out_dir
                    / "final_lockbox_report.json"
                ),

            "all_primary_rules_pass":
                bool(
                    rule_1
                    and rule_2
                    and rule_3
                ),
        }

        write_json(
            OPENED_FLAG,
            opened_payload,
        )

        OPENING_FLAG.unlink()

        print()
        print("=" * 78)
        print("LOCKBOX OPENED AND EVALUATED")
        print("=" * 78)

        print(
            continuous[
                [
                    "score_name",
                    "spearman",
                    "aurc",
                    "risk_at_20",
                    "risk_at_50",
                    "risk_at_80",
                ]
            ].to_string(
                index=False
            )
        )

        print()
        print(
            "Primary rules:",
            final_summary[
                "primary_success_rules"
            ],
        )

        print()
        print(
            "Final output:",
            args.out_dir,
        )

    except Exception:
        if temporary_out.exists():
            shutil.rmtree(
                temporary_out
            )

        raise


if __name__ == "__main__":
    main()
