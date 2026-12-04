from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

CERT_FEATURE_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b21_unrepairability_certificate_v1"
    / "certificate_features_all.csv"
)

B2_EVAL_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_tqr3_b2_belief_value_v1"
    / "evaluation_policy.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b22_certificate_ablation_v1"
)

SEED = 20261208

THRESHOLD_GRID = np.linspace(0.05, 0.95, 19)

CALIBRATION_BOOTSTRAP_REPEATS = 2500
EVALUATION_BOOTSTRAP_REPEATS = 5000

ACTIONS = ["retrieve", "repair", "reset"]


# ============================================================
# Feature groups
#
# No confirmatory data is used anywhere in this script.
# ============================================================

GRAPH_DRIFT_FEATURES = [
    "delta_rp_norm",
    "delta_rz_norm",
    "delta_pz_norm",
    "repair_explanation_ratio",
    "unexplained_ratio",
    "rz_topk_energy",
    "pz_topk_energy",
    "rz_edge_abs_mean",
    "rz_edge_abs_std",
    "pz_edge_abs_mean",
    "pz_edge_abs_std",
]

DYNAMICS_FEATURES = [
    "local_std_mean",
    "local_abs_mean",
    "innovation_std_mean",
    "innovation_abs_mean",
    "dyn_old",
    "dyn_repair",
    "dyn_local",
    "dyn_repair_minus_local",
    "dyn_old_minus_local",
    "dyn_old_minus_repair",
    "innovation_dyn_old",
    "innovation_dyn_repair",
    "innovation_dyn_local",
    "innovation_repair_minus_local",
    "innovation_old_minus_local",
]

REPAIRABILITY_GEOMETRY_FEATURES = [
    "delta_rp_norm",
    "delta_rz_norm",
    "delta_pz_norm",
    "repair_explanation_ratio",
    "unexplained_ratio",
    "rz_topk_energy",
    "pz_topk_energy",
    "rz_rank8_energy",
    "rz_lowrank_residual",
    "rz_effective_rank",
    "pz_rank8_energy",
    "pz_lowrank_residual",
    "pz_effective_rank",
]

ABLATIONS = {
    "graph_drift_only": GRAPH_DRIFT_FEATURES,
    "dynamics_only": DYNAMICS_FEATURES,
    "repairability_geometry_only": REPAIRABILITY_GEOMETRY_FEATURES,
    "full_certificate": sorted(
        set(
            GRAPH_DRIFT_FEATURES
            + DYNAMICS_FEATURES
            + REPAIRABILITY_GEOMETRY_FEATURES
        )
    ),
}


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
            f"Need >=5 day blocks, got {len(daily)}."
        )

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    boot = np.empty(repeats, dtype=np.float64)

    for index in range(repeats):
        sampled = rng.integers(
            0,
            n_days,
            size=n_days,
        )
        boot[index] = daily[sampled].mean()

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
        "n_day_blocks": int(len(daily)),
        "bootstrap_repeats": int(repeats),
    }


def make_certificate_model(
    random_state: int,
) -> Pipeline:
    return Pipeline(
        [
            (
                "scale",
                StandardScaler(),
            ),
            (
                "certificate",
                HistGradientBoostingClassifier(
                    learning_rate=0.06,
                    max_iter=260,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def choose_threshold(
    calibration: pd.DataFrame,
    seed_offset: int,
) -> tuple[float, pd.DataFrame]:
    rows = []

    for index, threshold in enumerate(THRESHOLD_GRID):
        prediction = (
            calibration["reset_probability"]
            >= threshold
        ).astype(int)

        reset_mask = calibration["is_reset"].eq(1)
        nonreset_mask = ~reset_mask

        reset_recall = float(
            np.mean(prediction[reset_mask] == 1)
        )

        false_reset_rate = float(
            np.mean(prediction[nonreset_mask] == 1)
        )

        balanced = balanced_accuracy_score(
            calibration["is_reset"],
            prediction,
        )

        rows.append(
            {
                "threshold": float(threshold),
                "balanced_accuracy": float(balanced),
                "reset_recall": reset_recall,
                "false_reset_rate": false_reset_rate,
                "reset_fraction": float(prediction.mean()),
            }
        )

    table = pd.DataFrame(rows)

    feasible = table[
        (table["reset_recall"] >= 0.75)
        & (table["false_reset_rate"] <= 0.20)
    ].copy()

    if len(feasible) == 0:
        selected = table.sort_values(
            ["balanced_accuracy", "reset_recall"],
            ascending=[False, False],
        ).iloc[0]
    else:
        selected = feasible.sort_values(
            [
                "balanced_accuracy",
                "false_reset_rate",
                "threshold",
            ],
            ascending=[False, True, True],
        ).iloc[0]

    threshold = float(selected["threshold"])

    table["selected"] = np.isclose(
        table["threshold"],
        threshold,
    )

    return threshold, table


def certificate_metrics(
    frame: pd.DataFrame,
    split_name: str,
) -> dict:
    y_true = frame["is_reset"].to_numpy()
    y_pred = frame["predicted_reset"].to_numpy()
    probability = frame["reset_probability"].to_numpy()

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            zero_division=0,
        )
    )

    return {
        "split": split_name,
        "n": int(len(frame)),
        "reset_auc": float(
            roc_auc_score(y_true, probability)
        ),
        "reset_average_precision": float(
            average_precision_score(y_true, probability)
        ),
        "reset_accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "reset_balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "reset_precision": float(precision),
        "reset_recall": float(recall),
        "reset_f1": float(f1),
        "predicted_reset_fraction": float(y_pred.mean()),
    }


def add_hierarchical_policy(
    merged: pd.DataFrame,
) -> pd.DataFrame:
    output = merged.copy()

    output["b2_action"] = output["predicted_action"]

    output["hierarchical_action"] = np.where(
        output["predicted_reset"].eq(1),
        "reset",
        output["b2_action"],
    )

    output["b2_chosen_loss"] = np.select(
        [
            output["b2_action"].eq("retrieve"),
            output["b2_action"].eq("repair"),
        ],
        [
            output["loss_retrieve"],
            output["loss_repair"],
        ],
        default=output["loss_reset"],
    )

    output["hierarchical_chosen_loss"] = np.select(
        [
            output["hierarchical_action"].eq("retrieve"),
            output["hierarchical_action"].eq("repair"),
        ],
        [
            output["loss_retrieve"],
            output["loss_repair"],
        ],
        default=output["loss_reset"],
    )

    output["oracle_loss"] = np.minimum.reduce(
        [
            output["loss_retrieve"],
            output["loss_repair"],
            output["loss_reset"],
        ]
    )

    output["b2_policy_minus_reset"] = (
        output["b2_chosen_loss"]
        - output["loss_reset"]
    )

    output["hierarchical_policy_minus_reset"] = (
        output["hierarchical_chosen_loss"]
        - output["loss_reset"]
    )

    output["b2_policy_regret"] = (
        output["b2_chosen_loss"]
        - output["oracle_loss"]
    )

    output["hierarchical_policy_regret"] = (
        output["hierarchical_chosen_loss"]
        - output["oracle_loss"]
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


def main() -> None:
    for path in [
        CERT_FEATURE_PATH,
        B2_EVAL_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    feature = pd.read_csv(CERT_FEATURE_PATH)
    b2_eval = pd.read_csv(B2_EVAL_PATH)

    required_base = {
        "episode_id",
        "split",
        "calendar_date",
        "is_reset",
        "oracle_action",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
    }

    missing_base = required_base - set(feature.columns)

    if missing_base:
        raise RuntimeError(
            "Certificate feature file missing columns: "
            f"{sorted(missing_base)}"
        )

    if "predicted_action" not in b2_eval.columns:
        raise RuntimeError(
            "B2 evaluation file has no predicted_action."
        )

    train = feature[
        feature["split"].eq("train")
    ].copy()

    calibration = feature[
        feature["split"].eq("calibration")
    ].copy()

    evaluation = feature[
        feature["split"].eq("evaluation")
    ].copy()

    b2_eval = b2_eval[
        [
            "episode_id",
            "predicted_action",
        ]
    ].copy()

    all_certificate_rows = []
    all_threshold_rows = []
    all_policy_rows = []
    all_bootstrap_rows = []
    all_regime_rows = []
    all_eval_predictions = []

    for ablation_index, (
        ablation_name,
        columns,
    ) in enumerate(ABLATIONS.items()):
        missing = [
            column
            for column in columns
            if column not in feature.columns
        ]

        if missing:
            raise RuntimeError(
                f"{ablation_name} missing columns: {missing}"
            )

        print(
            f"\n===== RUNNING ABLATION: {ablation_name} ====="
        )
        print(
            f"feature_count={len(columns)}"
        )

        model = make_certificate_model(
            random_state=SEED + ablation_index
        )

        model.fit(
            train[columns],
            train["is_reset"],
        )

        for table in [
            train,
            calibration,
            evaluation,
        ]:
            table[
                f"{ablation_name}_reset_probability"
            ] = model.predict_proba(
                table[columns]
            )[:, 1]

        calibration_local = calibration[
            [
                "episode_id",
                "calendar_date",
                "is_reset",
                f"{ablation_name}_reset_probability",
            ]
        ].copy()

        calibration_local = calibration_local.rename(
            columns={
                f"{ablation_name}_reset_probability":
                "reset_probability"
            }
        )

        threshold, threshold_table = choose_threshold(
            calibration_local,
            seed_offset=ablation_index,
        )

        threshold_table["ablation"] = ablation_name
        threshold_table["feature_count"] = len(columns)

        all_threshold_rows.append(threshold_table)

        split_tables = {
            "train": train,
            "calibration": calibration,
            "evaluation": evaluation,
        }

        for split_name, source_table in split_tables.items():
            local = source_table[
                [
                    "episode_id",
                    "calendar_date",
                    "is_reset",
                    "oracle_action",
                    "loss_retrieve",
                    "loss_repair",
                    "loss_reset",
                    f"{ablation_name}_reset_probability",
                ]
            ].copy()

            local = local.rename(
                columns={
                    f"{ablation_name}_reset_probability":
                    "reset_probability"
                }
            )

            local["predicted_reset"] = (
                local["reset_probability"] >= threshold
            ).astype(int)

            metric = certificate_metrics(
                local,
                split_name=split_name,
            )

            metric["ablation"] = ablation_name
            metric["feature_count"] = len(columns)
            metric["selected_threshold"] = threshold

            all_certificate_rows.append(metric)

            if split_name == "evaluation":
                local = local.merge(
                    b2_eval,
                    on="episode_id",
                    how="inner",
                    validate="one_to_one",
                )

                if len(local) != len(b2_eval):
                    raise RuntimeError(
                        f"{ablation_name}: incomplete B2 merge."
                    )

                local = add_hierarchical_policy(local)

                local["ablation"] = ablation_name
                local["selected_threshold"] = threshold

                all_eval_predictions.append(local)

                baseline_summary = policy_summary(
                    local,
                    action_column="b2_action",
                    prefix="b2",
                )

                baseline_summary["ablation"] = ablation_name
                baseline_summary["feature_count"] = len(columns)
                baseline_summary["selected_threshold"] = threshold

                hierarchical_summary = policy_summary(
                    local,
                    action_column="hierarchical_action",
                    prefix="hierarchical",
                )

                hierarchical_summary["ablation"] = ablation_name
                hierarchical_summary["feature_count"] = len(columns)
                hierarchical_summary[
                    "selected_threshold"
                ] = threshold

                all_policy_rows.extend(
                    [
                        baseline_summary,
                        hierarchical_summary,
                    ]
                )

                for metric_name, policy_prefix in [
                    (
                        "b2_policy_minus_reset",
                        "b2",
                    ),
                    (
                        "hierarchical_policy_minus_reset",
                        "hierarchical",
                    ),
                    (
                        "b2_policy_regret",
                        "b2",
                    ),
                    (
                        "hierarchical_policy_regret",
                        "hierarchical",
                    ),
                ]:
                    result = day_block_bootstrap(
                        local,
                        metric=metric_name,
                        repeats=EVALUATION_BOOTSTRAP_REPEATS,
                        seed=(
                            SEED
                            + 1000 * ablation_index
                            + len(all_bootstrap_rows)
                        ),
                    )

                    result["ablation"] = ablation_name
                    result["policy"] = policy_prefix
                    result["feature_count"] = len(columns)
                    result["selected_threshold"] = threshold

                    all_bootstrap_rows.append(result)

                for regime, subset in local.groupby(
                    "oracle_action",
                    sort=True,
                ):
                    for action_column, prefix in [
                        ("b2_action", "b2"),
                        (
                            "hierarchical_action",
                            "hierarchical",
                        ),
                    ]:
                        all_regime_rows.append(
                            {
                                "ablation": ablation_name,
                                "policy": prefix,
                                "oracle_regime": regime,
                                "n": int(len(subset)),
                                "feature_count": len(columns),
                                "selected_threshold": threshold,
                                "action_accuracy": float(
                                    np.mean(
                                        subset[action_column]
                                        == subset["oracle_action"]
                                    )
                                ),
                                "mean_policy_minus_reset": float(
                                    subset[
                                        f"{prefix}_policy_minus_reset"
                                    ].mean()
                                ),
                                "mean_policy_regret": float(
                                    subset[
                                        f"{prefix}_policy_regret"
                                    ].mean()
                                ),
                                "predicted_reset_fraction": float(
                                    np.mean(
                                        subset[action_column].eq(
                                            "reset"
                                        )
                                    )
                                ),
                            }
                        )

    certificate_summary = pd.DataFrame(
        all_certificate_rows
    )

    threshold_summary = pd.concat(
        all_threshold_rows,
        ignore_index=True,
    )

    policy_summary_table = pd.DataFrame(
        all_policy_rows
    )

    bootstrap_summary = pd.DataFrame(
        all_bootstrap_rows
    )

    regime_summary = pd.DataFrame(
        all_regime_rows
    )

    evaluation_predictions = pd.concat(
        all_eval_predictions,
        ignore_index=True,
    )

    feature_manifest = pd.DataFrame(
        [
            {
                "ablation": name,
                "feature_count": len(columns),
                "features": ", ".join(columns),
            }
            for name, columns in ABLATIONS.items()
        ]
    )

    certificate_summary.to_csv(
        OUT_DIR / "certificate_ablation_summary.csv",
        index=False,
    )

    threshold_summary.to_csv(
        OUT_DIR / "certificate_ablation_thresholds.csv",
        index=False,
    )

    policy_summary_table.to_csv(
        OUT_DIR / "hierarchical_policy_ablation_summary.csv",
        index=False,
    )

    bootstrap_summary.to_csv(
        OUT_DIR / "hierarchical_policy_ablation_bootstrap.csv",
        index=False,
    )

    regime_summary.to_csv(
        OUT_DIR / "hierarchical_policy_ablation_regime.csv",
        index=False,
    )

    evaluation_predictions.to_csv(
        OUT_DIR / "evaluation_ablation_predictions.csv",
        index=False,
    )

    feature_manifest.to_csv(
        OUT_DIR / "feature_group_manifest.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Development-only ablation. "
            "No confirmatory episodes are accessed."
        ),
        "certificate_training": (
            "Train split only."
        ),
        "certificate_threshold_selection": (
            "Calibration split only."
        ),
        "hierarchical_policy": (
            "Frozen B2 evaluation action overwritten by each "
            "ablation-specific reset certificate."
        ),
        "comparisons": list(ABLATIONS.keys()),
        "primary_metrics": [
            "evaluation reset AUC",
            "evaluation reset AP",
            "evaluation reset recall",
            "evaluation false reset rate",
            "hierarchical policy minus reset",
            "hierarchical policy regret",
        ],
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== B2.2 CERTIFICATE FEATURE GROUPS =====")
    print(feature_manifest.to_string(index=False))

    print("\n===== B2.2 CERTIFICATE ABLATION SUMMARY =====")
    print(
        certificate_summary[
            certificate_summary["split"].eq("evaluation")
        ]
        .sort_values("reset_balanced_accuracy", ascending=False)
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2.2 HIERARCHICAL POLICY ABLATION =====")
    print(
        policy_summary_table[
            policy_summary_table["policy"].eq("hierarchical")
        ]
        .sort_values(
            "mean_policy_minus_reset",
            ascending=True,
        )
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2.2 HIERARCHICAL BOOTSTRAP ABLATION =====")
    print(
        bootstrap_summary[
            (
                bootstrap_summary["policy"].eq(
                    "hierarchical"
                )
            )
            & (
                bootstrap_summary["metric"].eq(
                    "hierarchical_policy_minus_reset"
                )
            )
        ]
        .sort_values(
            "mean_anchor_level",
            ascending=True,
        )
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2.2 RESET-REGIME ABLATION =====")
    print(
        regime_summary[
            (
                regime_summary["policy"].eq(
                    "hierarchical"
                )
            )
            & (
                regime_summary["oracle_regime"].eq(
                    "reset"
                )
            )
        ]
        .sort_values(
            "mean_policy_minus_reset",
            ascending=True,
        )
        .round(6)
        .to_string(index=False)
    )

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
