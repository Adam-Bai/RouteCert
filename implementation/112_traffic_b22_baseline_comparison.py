from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

B2_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_tqr3_b2_belief_value_v1"
)

B22_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b22_hierarchical_policy_audit_v1"
)

CERT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b21_unrepairability_certificate_v1"
)

B2_CALIBRATION_PATH = B2_DIR / "calibration_policy.csv"
B2_EVALUATION_PATH = B2_DIR / "evaluation_policy.csv"

B22_EVALUATION_PATH = (
    B22_DIR / "evaluation_hierarchical_policy.csv"
)

CERT_FEATURE_PATH = (
    CERT_DIR / "certificate_features_all.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b22_baseline_comparison_v1"
)

SEED = 20261212

CALIBRATION_BOOTSTRAP_REPEATS = 2500
EVALUATION_BOOTSTRAP_REPEATS = 5000

ACTIONS = ["retrieve", "repair", "reset"]

EPS = 1e-8


def day_block_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    repeats: int,
    seed: int,
) -> dict:
    daily = (
        frame.groupby("calendar_date", sort=True)[metric]
        .mean()
        .to_numpy(dtype=np.float64)
    )

    if len(daily) < 5:
        raise RuntimeError(
            f"Need at least five day blocks, got {len(daily)}."
        )

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    boot = np.empty(repeats, dtype=np.float64)

    for index in range(repeats):
        sample = rng.integers(
            0,
            n_days,
            size=n_days,
        )
        boot[index] = daily[sample].mean()

    lower, upper = np.quantile(
        boot,
        [0.025, 0.975],
    )

    return {
        "metric": metric,
        "mean_anchor_level": float(frame[metric].mean()),
        "median_anchor_level": float(frame[metric].median()),
        "mean_day_level": float(daily.mean()),
        "bootstrap_ci_95_lower": float(lower),
        "bootstrap_ci_95_upper": float(upper),
        "n_anchors": int(len(frame)),
        "n_day_blocks": int(n_days),
        "bootstrap_repeats": int(repeats),
    }


def add_policy_metrics(
    frame: pd.DataFrame,
    action_column: str,
    prefix: str,
) -> pd.DataFrame:
    output = frame.copy()

    output[f"{prefix}_chosen_loss"] = np.select(
        [
            output[action_column].eq("retrieve"),
            output[action_column].eq("repair"),
        ],
        [
            output["loss_retrieve"],
            output["loss_repair"],
        ],
        default=output["loss_reset"],
    )

    output[f"{prefix}_oracle_loss"] = np.minimum.reduce(
        [
            output["loss_retrieve"],
            output["loss_repair"],
            output["loss_reset"],
        ]
    )

    output[f"{prefix}_policy_minus_reset"] = (
        output[f"{prefix}_chosen_loss"]
        - output["loss_reset"]
    )

    output[f"{prefix}_policy_regret"] = (
        output[f"{prefix}_chosen_loss"]
        - output[f"{prefix}_oracle_loss"]
    )

    return output


def policy_summary(
    frame: pd.DataFrame,
    action_column: str,
    prefix: str,
) -> dict:
    counts = (
        frame[action_column]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    reset_mask = frame["oracle_action"].eq("reset")
    nonreset_mask = ~reset_mask

    return {
        "policy": prefix,
        "n": int(len(frame)),
        "mean_policy_minus_reset": float(
            frame[f"{prefix}_policy_minus_reset"].mean()
        ),
        "mean_policy_regret": float(
            frame[f"{prefix}_policy_regret"].mean()
        ),
        "action_accuracy": float(
            np.mean(
                frame[action_column]
                == frame["oracle_action"]
            )
        ),
        "retrieve_fraction": float(
            counts["retrieve"] / len(frame)
        ),
        "repair_fraction": float(
            counts["repair"] / len(frame)
        ),
        "reset_fraction": float(
            counts["reset"] / len(frame)
        ),
        "reset_recall": float(
            np.mean(
                frame.loc[
                    reset_mask,
                    action_column,
                ].eq("reset")
            )
        ),
        "false_reset_rate": float(
            np.mean(
                frame.loc[
                    nonreset_mask,
                    action_column,
                ].eq("reset")
            )
        ),
    }


def select_threshold(
    calibration: pd.DataFrame,
    score_column: str,
    baseline_action_column: str,
    direction: str,
    seed_offset: int,
) -> tuple[float, pd.DataFrame]:
    """
    Select a scalar threshold only on calibration data.

    direction='high_to_reset':
        score >= threshold -> Reset

    The fallback action is frozen Flat-B2 action.
    """
    score = calibration[score_column].to_numpy(
        dtype=np.float64
    )

    quantiles = np.linspace(0.0, 1.0, 31)
    thresholds = np.unique(
        np.quantile(score, quantiles)
    )

    rows = []

    for index, threshold in enumerate(thresholds):
        if direction != "high_to_reset":
            raise ValueError(direction)

        predicted = np.where(
            calibration[score_column].to_numpy()
            >= threshold,
            "reset",
            calibration[baseline_action_column].to_numpy(),
        )

        local = calibration.copy()
        local["candidate_action"] = predicted

        local = add_policy_metrics(
            local,
            action_column="candidate_action",
            prefix="candidate",
        )

        bootstrap = day_block_bootstrap(
            local,
            metric="candidate_policy_minus_reset",
            repeats=CALIBRATION_BOOTSTRAP_REPEATS,
            seed=SEED + seed_offset + index,
        )

        rows.append(
            {
                "threshold": float(threshold),
                "mean_policy_minus_reset": float(
                    local[
                        "candidate_policy_minus_reset"
                    ].mean()
                ),
                "upper_ci_95": float(
                    bootstrap["bootstrap_ci_95_upper"]
                ),
                "nonreset_fraction": float(
                    np.mean(
                        local["candidate_action"] != "reset"
                    )
                ),
                "retrieve_fraction": float(
                    np.mean(
                        local["candidate_action"] == "retrieve"
                    )
                ),
                "repair_fraction": float(
                    np.mean(
                        local["candidate_action"] == "repair"
                    )
                ),
            }
        )

    table = pd.DataFrame(rows)

    safe = table[
        table["upper_ci_95"] <= 0.0
    ].copy()

    if len(safe) == 0:
        selected = table.sort_values(
            [
                "mean_policy_minus_reset",
                "threshold",
            ],
            ascending=[True, True],
        ).iloc[0]
    else:
        selected = safe.sort_values(
            [
                "mean_policy_minus_reset",
                "nonreset_fraction",
                "threshold",
            ],
            ascending=[True, True, True],
        ).iloc[0]

    threshold = float(selected["threshold"])

    table["selected"] = np.isclose(
        table["threshold"],
        threshold,
    )

    return threshold, table


def create_threshold_policy(
    frame: pd.DataFrame,
    score_column: str,
    baseline_action_column: str,
    threshold: float,
    output_action_column: str,
) -> pd.DataFrame:
    output = frame.copy()

    output[output_action_column] = np.where(
        output[score_column].to_numpy() >= threshold,
        "reset",
        output[baseline_action_column].to_numpy(),
    )

    return output


def selected_action_uncertainty(
    frame: pd.DataFrame,
    action_column: str,
) -> np.ndarray:
    action = frame[action_column].to_numpy()

    uncertainty = np.zeros(len(frame), dtype=np.float64)

    retrieve_mask = action == "retrieve"
    repair_mask = action == "repair"
    reset_mask = action == "reset"

    uncertainty[retrieve_mask] = frame.loc[
        retrieve_mask,
        "risk_std_retrieve",
    ].to_numpy(dtype=np.float64)

    uncertainty[repair_mask] = frame.loc[
        repair_mask,
        "risk_std_repair",
    ].to_numpy(dtype=np.float64)

    uncertainty[reset_mask] = frame.loc[
        reset_mask,
        "risk_std_reset",
    ].to_numpy(dtype=np.float64)

    return uncertainty


def main() -> None:
    required = [
        B2_CALIBRATION_PATH,
        B2_EVALUATION_PATH,
        B22_EVALUATION_PATH,
        CERT_FEATURE_PATH,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    b2_calibration = pd.read_csv(
        B2_CALIBRATION_PATH
    )

    b2_evaluation = pd.read_csv(
        B2_EVALUATION_PATH
    )

    b22_evaluation = pd.read_csv(
        B22_EVALUATION_PATH
    )

    certificate_feature = pd.read_csv(
        CERT_FEATURE_PATH
    )

    # Only development splits are used.
    cert_calibration = certificate_feature[
        certificate_feature["split"].eq("calibration")
    ].copy()

    cert_evaluation = certificate_feature[
        certificate_feature["split"].eq("evaluation")
    ].copy()

    needed_b2 = {
        "episode_id",
        "calendar_date",
        "oracle_action",
        "predicted_action",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
        "risk_std_retrieve",
        "risk_std_repair",
        "risk_std_reset",
    }

    missing = needed_b2 - set(b2_calibration.columns)

    if missing:
        raise RuntimeError(
            "B2 calibration file missing columns: "
            f"{sorted(missing)}"
        )

    for table_name, table in [
        ("certificate calibration", cert_calibration),
        ("certificate evaluation", cert_evaluation),
    ]:
        required_cert = {
            "episode_id",
            "delta_rz_norm",
        }
        missing_cert = required_cert - set(table.columns)

        if missing_cert:
            raise RuntimeError(
                f"{table_name} missing columns: "
                f"{sorted(missing_cert)}"
            )

    # --------------------------------------------------------
    # Merge B2 with raw drift feature.
    # --------------------------------------------------------
    calibration = b2_calibration.merge(
        cert_calibration[
            [
                "episode_id",
                "delta_rz_norm",
            ]
        ],
        on="episode_id",
        how="inner",
        validate="one_to_one",
    )

    evaluation = b2_evaluation.merge(
        cert_evaluation[
            [
                "episode_id",
                "delta_rz_norm",
            ]
        ],
        on="episode_id",
        how="inner",
        validate="one_to_one",
    )

    if len(calibration) != len(b2_calibration):
        raise RuntimeError("Calibration drift merge incomplete.")

    if len(evaluation) != len(b2_evaluation):
        raise RuntimeError("Evaluation drift merge incomplete.")

    calibration["flat_b2_action"] = (
        calibration["predicted_action"]
    )

    evaluation["flat_b2_action"] = (
        evaluation["predicted_action"]
    )

    calibration["selected_action_uncertainty"] = (
        selected_action_uncertainty(
            calibration,
            action_column="flat_b2_action",
        )
    )

    evaluation["selected_action_uncertainty"] = (
        selected_action_uncertainty(
            evaluation,
            action_column="flat_b2_action",
        )
    )

    # --------------------------------------------------------
    # Calibration-only threshold selection.
    # --------------------------------------------------------
    drift_threshold, drift_grid = select_threshold(
        calibration=calibration,
        score_column="delta_rz_norm",
        baseline_action_column="flat_b2_action",
        direction="high_to_reset",
        seed_offset=1000,
    )

    uncertainty_threshold, uncertainty_grid = select_threshold(
        calibration=calibration,
        score_column="selected_action_uncertainty",
        baseline_action_column="flat_b2_action",
        direction="high_to_reset",
        seed_offset=4000,
    )

    calibration = create_threshold_policy(
        calibration,
        score_column="delta_rz_norm",
        baseline_action_column="flat_b2_action",
        threshold=drift_threshold,
        output_action_column="drift_threshold_action",
    )

    evaluation = create_threshold_policy(
        evaluation,
        score_column="delta_rz_norm",
        baseline_action_column="flat_b2_action",
        threshold=drift_threshold,
        output_action_column="drift_threshold_action",
    )

    calibration = create_threshold_policy(
        calibration,
        score_column="selected_action_uncertainty",
        baseline_action_column="flat_b2_action",
        threshold=uncertainty_threshold,
        output_action_column="uncertainty_only_action",
    )

    evaluation = create_threshold_policy(
        evaluation,
        score_column="selected_action_uncertainty",
        baseline_action_column="flat_b2_action",
        threshold=uncertainty_threshold,
        output_action_column="uncertainty_only_action",
    )

    # --------------------------------------------------------
    # Import final frozen B2.2 action for fair development comparison.
    # --------------------------------------------------------
    required_b22 = {
        "episode_id",
        "b22_action",
    }

    missing_b22 = required_b22 - set(
        b22_evaluation.columns
    )

    if missing_b22:
        raise RuntimeError(
            "B2.2 evaluation file missing columns: "
            f"{sorted(missing_b22)}"
        )

    evaluation = evaluation.merge(
        b22_evaluation[
            [
                "episode_id",
                "b22_action",
            ]
        ],
        on="episode_id",
        how="inner",
        validate="one_to_one",
    )

    if len(evaluation) != len(b2_evaluation):
        raise RuntimeError("B2.2 merge incomplete.")

    # Constant baselines.
    evaluation["always_retrieve_action"] = "retrieve"
    evaluation["always_repair_action"] = "repair"
    evaluation["always_reset_action"] = "reset"

    # Recompute all policy losses inside one common frame.
    policy_columns = {
        "always_retrieve": "always_retrieve_action",
        "always_repair": "always_repair_action",
        "always_reset": "always_reset_action",
        "flat_b2": "flat_b2_action",
        "drift_threshold": "drift_threshold_action",
        "uncertainty_only": "uncertainty_only_action",
        "full_b22": "b22_action",
    }

    for policy, action_column in policy_columns.items():
        evaluation = add_policy_metrics(
            evaluation,
            action_column=action_column,
            prefix=policy,
        )

    # --------------------------------------------------------
    # Summaries.
    # --------------------------------------------------------
    policy_rows = []
    bootstrap_rows = []
    regime_rows = []
    confusion_rows = []

    for policy_index, (
        policy,
        action_column,
    ) in enumerate(policy_columns.items()):
        row = policy_summary(
            evaluation,
            action_column=action_column,
            prefix=policy,
        )

        row["policy"] = policy
        policy_rows.append(row)

        for metric in [
            f"{policy}_policy_minus_reset",
            f"{policy}_policy_regret",
        ]:
            bootstrap = day_block_bootstrap(
                evaluation,
                metric=metric,
                repeats=EVALUATION_BOOTSTRAP_REPEATS,
                seed=SEED + 100 * policy_index + len(bootstrap_rows),
            )

            bootstrap["policy"] = policy
            bootstrap_rows.append(bootstrap)

        for regime, subset in evaluation.groupby(
            "oracle_action",
            sort=True,
        ):
            regime_rows.append(
                {
                    "policy": policy,
                    "oracle_regime": regime,
                    "n": int(len(subset)),
                    "action_accuracy": float(
                        np.mean(
                            subset[action_column]
                            == subset["oracle_action"]
                        )
                    ),
                    "mean_policy_minus_reset": float(
                        subset[
                            f"{policy}_policy_minus_reset"
                        ].mean()
                    ),
                    "mean_policy_regret": float(
                        subset[
                            f"{policy}_policy_regret"
                        ].mean()
                    ),
                    "predicted_reset_fraction": float(
                        np.mean(
                            subset[action_column].eq("reset")
                        )
                    ),
                }
            )

        confusion = pd.crosstab(
            evaluation["oracle_action"],
            evaluation[action_column],
        ).reindex(
            index=ACTIONS,
            columns=ACTIONS,
            fill_value=0,
        )

        confusion = confusion.reset_index(
            names="oracle_action"
        ).melt(
            id_vars="oracle_action",
            var_name="predicted_action",
            value_name="count",
        )

        confusion["policy"] = policy
        confusion_rows.append(confusion)

    policy_summary_table = pd.DataFrame(policy_rows)
    bootstrap_table = pd.DataFrame(bootstrap_rows)
    regime_table = pd.DataFrame(regime_rows)
    confusion_table = pd.concat(
        confusion_rows,
        ignore_index=True,
    )

    drift_grid["baseline"] = "drift_threshold"
    uncertainty_grid["baseline"] = "uncertainty_only"

    selection_table = pd.concat(
        [
            drift_grid,
            uncertainty_grid,
        ],
        ignore_index=True,
    )

    policy_summary_table.to_csv(
        OUT_DIR / "development_baseline_policy_summary.csv",
        index=False,
    )

    bootstrap_table.to_csv(
        OUT_DIR / "development_baseline_bootstrap.csv",
        index=False,
    )

    regime_table.to_csv(
        OUT_DIR / "development_baseline_regime_profile.csv",
        index=False,
    )

    confusion_table.to_csv(
        OUT_DIR / "development_baseline_confusions.csv",
        index=False,
    )

    selection_table.to_csv(
        OUT_DIR / "calibration_only_baseline_thresholds.csv",
        index=False,
    )

    evaluation.to_csv(
        OUT_DIR / "development_baseline_predictions.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Development-only baseline comparison. "
            "No confirmatory episodes accessed."
        ),
        "fixed_final_method": (
            "B2.2 full hierarchical policy from frozen "
            "development evaluation."
        ),
        "threshold_baselines": {
            "raw_drift": {
                "score": "delta_rz_norm",
                "rule": (
                    "High raw local-vs-old graph drift -> Reset; "
                    "otherwise Flat-B2 action."
                ),
                "threshold_selection": "calibration only",
                "selected_threshold": float(drift_threshold),
            },
            "uncertainty_only": {
                "score": (
                    "B2 selected-action calibrated risk standard deviation"
                ),
                "rule": (
                    "High selected-action uncertainty -> Reset; "
                    "otherwise Flat-B2 action."
                ),
                "threshold_selection": "calibration only",
                "selected_threshold": float(
                    uncertainty_threshold
                ),
            },
        },
        "constant_baselines": [
            "always_retrieve",
            "always_repair",
            "always_reset",
        ],
        "primary_metric": (
            "mean policy loss minus Always Reset loss"
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== BASELINE CALIBRATION SELECTION =====")
    print(
        selection_table[
            selection_table["selected"]
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC DEVELOPMENT BASELINE SUMMARY =====")
    print(
        policy_summary_table
        .sort_values(
            "mean_policy_minus_reset",
            ascending=True,
        )
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC DEVELOPMENT BASELINE BOOTSTRAP =====")
    print(
        bootstrap_table[
            bootstrap_table["metric"].str.contains(
                "policy_minus_reset"
            )
        ]
        .sort_values(
            "mean_anchor_level",
            ascending=True,
        )
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC DEVELOPMENT RESET-REGIME PROFILE =====")
    print(
        regime_table[
            regime_table["oracle_regime"].eq("reset")
        ]
        .sort_values(
            "mean_policy_minus_reset",
            ascending=True,
        )
        .round(6)
        .to_string(index=False)
    )

    print(
        f"\n[OK] Results written to: {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
