from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

C2_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c2_residual_operator_rpr_innertrain_v2_inversefixed"
)

C0_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c0_contextual_action_value_trainonly_v1"
)

C3_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c3_structured_relation_memory_tq_r3_v1"
)

C31_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c3_1_joint_action_aware_tq_r3_v1"
)

FORENSIC_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c3_forensic_action_value_audit_v1"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_natural_identifiability_dossier_v1"
)

ACTIONS = ["retrieve", "repair", "reset"]
EPS = 1e-12


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def day_block_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    repeats: int = 5000,
    seed: int = 20261230,
) -> dict:
    daily = (
        frame.groupby("calendar_date", sort=True)[metric]
        .mean()
        .to_numpy(dtype=np.float64)
    )

    if len(daily) < 5:
        raise RuntimeError(
            f"Need >=5 day blocks for {metric}, got {len(daily)}."
        )

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    values = np.empty(repeats, dtype=np.float64)

    for index in range(repeats):
        sample = rng.integers(
            0,
            n_days,
            size=n_days,
        )
        values[index] = daily[sample].mean()

    lower, upper = np.quantile(
        values,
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


def action_from_losses(frame: pd.DataFrame) -> pd.Series:
    losses = frame[
        [
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].to_numpy(dtype=np.float64)

    index = np.argmin(losses, axis=1)

    return pd.Series(
        np.asarray(ACTIONS, dtype=object)[index],
        index=frame.index,
    )


def add_landscape_columns(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()

    if "oracle_action" not in output.columns:
        output["oracle_action"] = action_from_losses(output)

    output["oracle_loss"] = np.minimum.reduce(
        [
            output["loss_retrieve"],
            output["loss_repair"],
            output["loss_reset"],
        ]
    )

    values = np.sort(
        output[
            [
                "loss_retrieve",
                "loss_repair",
                "loss_reset",
            ]
        ].to_numpy(dtype=np.float64),
        axis=1,
    )

    output["oracle_margin_recomputed"] = (
        values[:, 1] - values[:, 0]
    )

    output["retrieve_minus_reset"] = (
        output["loss_retrieve"]
        - output["loss_reset"]
    )

    output["repair_minus_reset"] = (
        output["loss_repair"]
        - output["loss_reset"]
    )

    output["best_nonreset_minus_reset"] = np.minimum(
        output["retrieve_minus_reset"],
        output["repair_minus_reset"],
    )

    output["repair_advantage_vs_endpoints_recomputed"] = (
        np.minimum(
            output["loss_retrieve"],
            output["loss_reset"],
        )
        - output["loss_repair"]
    )

    return output


def summarize_landscape(
    frame: pd.DataFrame,
    source: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    profile = (
        frame.groupby("oracle_action", dropna=False)
        .agg(
            n=("oracle_action", "size"),
            fraction=("oracle_action", "size"),
            mean_retrieve_loss=("loss_retrieve", "mean"),
            mean_repair_loss=("loss_repair", "mean"),
            mean_reset_loss=("loss_reset", "mean"),
            mean_oracle_margin=(
                "oracle_margin_recomputed",
                "mean",
            ),
            mean_retrieve_minus_reset=(
                "retrieve_minus_reset",
                "mean",
            ),
            mean_repair_minus_reset=(
                "repair_minus_reset",
                "mean",
            ),
            mean_repair_advantage=(
                "repair_advantage_vs_endpoints_recomputed",
                "mean",
            ),
        )
        .reset_index()
    )

    profile["fraction"] = (
        profile["fraction"] / len(frame)
    )
    profile["source"] = source

    day_rows = []

    for metric_index, metric in enumerate(
        [
            "retrieve_minus_reset",
            "repair_minus_reset",
            "best_nonreset_minus_reset",
            "repair_advantage_vs_endpoints_recomputed",
        ]
    ):
        row = day_block_bootstrap(
            frame,
            metric=metric,
            seed=20261230 + metric_index,
        )
        row["source"] = source
        day_rows.append(row)

    return profile, pd.DataFrame(day_rows)


def policy_summary_from_oof(
    frame: pd.DataFrame,
    source: str,
    action_column: str,
    loss_column: str,
    regret_column: str,
    minus_reset_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = frame.copy()

    if "calendar_date" not in output.columns:
        output["calendar_date"] = pd.to_datetime(
            output["timestamp"]
        ).dt.normalize()

    counts = (
        output[action_column]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    reset_mask = output["oracle_action"].eq("reset")
    nonreset_mask = ~reset_mask

    summary = pd.DataFrame(
        [
            {
                "source": source,
                "n": int(len(output)),
                "mean_policy_minus_reset": float(
                    output[minus_reset_column].mean()
                ),
                "mean_policy_regret": float(
                    output[regret_column].mean()
                ),
                "action_accuracy": float(
                    np.mean(
                        output[action_column]
                        == output["oracle_action"]
                    )
                ),
                "retrieve_fraction": float(
                    counts["retrieve"] / len(output)
                ),
                "repair_fraction": float(
                    counts["repair"] / len(output)
                ),
                "reset_fraction": float(
                    counts["reset"] / len(output)
                ),
                "reset_recall": float(
                    np.mean(
                        output.loc[
                            reset_mask,
                            action_column,
                        ].eq("reset")
                    )
                ),
                "false_reset_rate": float(
                    np.mean(
                        output.loc[
                            nonreset_mask,
                            action_column,
                        ].eq("reset")
                    )
                ),
            }
        ]
    )

    bootstrap = pd.DataFrame(
        [
            {
                "source": source,
                **day_block_bootstrap(
                    output,
                    metric=minus_reset_column,
                    seed=20261320,
                ),
            },
            {
                "source": source,
                **day_block_bootstrap(
                    output,
                    metric=regret_column,
                    seed=20261321,
                ),
            },
        ]
    )

    return summary, bootstrap


def build_value_identifiability_summary(
    forensic: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = forensic.copy()

    output["actual_best_nonreset_minus_reset"] = np.minimum(
        output["actual_retrieve_minus_reset"],
        output["actual_repair_minus_reset"],
    )

    output["predicted_best_nonreset_minus_reset"] = np.minimum(
        output["q_retrieve_minus_reset"],
        output["q_repair_minus_reset"],
    )

    rows = []

    for value_name, predicted, actual in [
        (
            "retrieve_vs_reset",
            "q_retrieve_minus_reset",
            "actual_retrieve_minus_reset",
        ),
        (
            "repair_vs_reset",
            "q_repair_minus_reset",
            "actual_repair_minus_reset",
        ),
        (
            "best_nonreset_vs_reset",
            "predicted_best_nonreset_minus_reset",
            "actual_best_nonreset_minus_reset",
        ),
    ]:
        valid = output[
            [predicted, actual]
        ].dropna()

        corr = valid[predicted].corr(
            valid[actual],
            method="pearson",
        )

        sign_accuracy = float(
            np.mean(
                np.sign(valid[predicted])
                == np.sign(valid[actual])
            )
        )

        rows.append(
            {
                "value_target": value_name,
                "n": int(len(valid)),
                "pearson_correlation": float(corr),
                "sign_accuracy": sign_accuracy,
                "predicted_mean": float(
                    valid[predicted].mean()
                ),
                "actual_mean": float(
                    valid[actual].mean()
                ),
                "predicted_std": float(
                    valid[predicted].std()
                ),
                "actual_std": float(
                    valid[actual].std()
                ),
            }
        )

    fold_rows = []

    for fold, subset in output.groupby(
        "fold",
        sort=True,
    ):
        for value_name, predicted, actual in [
            (
                "retrieve_vs_reset",
                "q_retrieve_minus_reset",
                "actual_retrieve_minus_reset",
            ),
            (
                "repair_vs_reset",
                "q_repair_minus_reset",
                "actual_repair_minus_reset",
            ),
        ]:
            valid = subset[
                [predicted, actual]
            ].dropna()

            fold_rows.append(
                {
                    "fold": str(fold),
                    "value_target": value_name,
                    "n": int(len(valid)),
                    "pearson_correlation": float(
                        valid[predicted].corr(
                            valid[actual],
                            method="pearson",
                        )
                    ),
                    "sign_accuracy": float(
                        np.mean(
                            np.sign(valid[predicted])
                            == np.sign(valid[actual])
                        )
                    ),
                }
            )

    return (
        pd.DataFrame(rows),
        pd.DataFrame(fold_rows),
    )


def build_safety_coverage(
    forensic: pd.DataFrame,
) -> pd.DataFrame:
    output = forensic.copy()

    output["calendar_date"] = pd.to_datetime(
        output["calendar_date"]
    )

    rows = []

    # Positive predicted advantage means policy expects non-reset
    # to be worse than Reset. Negative means it expects gain.
    thresholds = np.quantile(
        output["predicted_best_nonreset_minus_reset"],
        np.linspace(0.05, 0.95, 19),
    )

    for threshold in np.unique(thresholds):
        accepted = output[
            output[
                "predicted_best_nonreset_minus_reset"
            ] <= threshold
        ].copy()

        if len(accepted) == 0:
            continue

        actual_gain = (
            accepted[
                "actual_best_nonreset_minus_reset"
            ] < 0.0
        )

        unsafe = (
            accepted[
                "actual_best_nonreset_minus_reset"
            ] > 0.0
        )

        rows.append(
            {
                "predicted_advantage_threshold": float(
                    threshold
                ),
                "coverage": float(
                    len(accepted) / len(output)
                ),
                "n_accepted": int(len(accepted)),
                "actual_nonreset_benefit_fraction": float(
                    actual_gain.mean()
                ),
                "unsafe_nonreset_fraction": float(
                    unsafe.mean()
                ),
                "mean_actual_best_nonreset_minus_reset": float(
                    accepted[
                        "actual_best_nonreset_minus_reset"
                    ].mean()
                ),
                "mean_predicted_best_nonreset_minus_reset": float(
                    accepted[
                        "predicted_best_nonreset_minus_reset"
                    ].mean()
                ),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    c2_path = (
        C2_DIR
        / "inner_dev_residual_operator_landscape.csv"
    )

    c0_path = (
        C0_DIR
        / "rolling_oof_action_value_predictions.csv"
    )

    c3_path = (
        C3_DIR
        / "rolling_oof_policy.csv"
    )

    c31_path = (
        C31_DIR
        / "rolling_oof_policy.csv"
    )

    forensic_path = (
        FORENSIC_DIR
        / "oof_action_value_forensic_table.csv"
    )

    for path in [
        c2_path,
        c0_path,
        c3_path,
        c31_path,
        forensic_path,
    ]:
        require(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    c2 = pd.read_csv(c2_path)
    c2["calendar_date"] = pd.to_datetime(
        c2["calendar_date"]
    )

    c2 = add_landscape_columns(c2)

    c2_profile, c2_bootstrap = summarize_landscape(
        c2,
        source="C2_residual_operator_inner_dev",
    )

    c0 = pd.read_csv(c0_path)
    c0["calendar_date"] = pd.to_datetime(
        c0["calendar_date"]
    )

    c3 = pd.read_csv(c3_path)
    c3["calendar_date"] = pd.to_datetime(
        c3["calendar_date"]
    )

    c31 = pd.read_csv(c31_path)
    c31["calendar_date"] = pd.to_datetime(
        c31["calendar_date"]
    )

    c0_summary, c0_bootstrap = policy_summary_from_oof(
        c0,
        source="C0_contextual_action_value",
        action_column="predicted_action",
        loss_column="chosen_loss",
        regret_column="adapter_regret",
        minus_reset_column="adapter_minus_reset_loss",
    )

    c3_summary, c3_bootstrap = policy_summary_from_oof(
        c3,
        source="C3_structured_relation_memory",
        action_column="predicted_action",
        loss_column="chosen_loss",
        regret_column="policy_regret",
        minus_reset_column="policy_minus_reset_loss",
    )

    c31_summary, c31_bootstrap = policy_summary_from_oof(
        c31,
        source="C3_1_joint_action_aware",
        action_column="predicted_action",
        loss_column="chosen_loss",
        regret_column="policy_regret",
        minus_reset_column="policy_minus_reset_loss",
    )

    forensic = pd.read_csv(forensic_path)

    identifiability, fold_identifiability = (
        build_value_identifiability_summary(forensic)
    )

    safety_coverage = build_safety_coverage(forensic)

    policy_summary = pd.concat(
        [
            c0_summary,
            c3_summary,
            c31_summary,
        ],
        ignore_index=True,
    )

    policy_bootstrap = pd.concat(
        [
            c0_bootstrap,
            c3_bootstrap,
            c31_bootstrap,
        ],
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Decision rubric:
    #
    # Outer test is admissible only if:
    # 1. C2 has genuine conditional R/P/Z geometry;
    # 2. at least one rolling policy has negative day-block CI;
    # 3. value sign prediction materially exceeds chance;
    # 4. a nontrivial safe non-reset coverage exists.
    # --------------------------------------------------------
    c2_counts = (
        c2["oracle_action"]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    c2_has_all_actions = bool(
        np.all(c2_counts.to_numpy() > 0)
    )

    c2_repair_advantage = float(
        c2[
            "repair_advantage_vs_endpoints_recomputed"
        ].mean()
    )

    policy_gain_rows = policy_bootstrap[
        policy_bootstrap["metric"].str.contains(
            "minus_reset",
            case=False,
            na=False,
        )
    ].copy()

    any_rolling_gain = bool(
        (
            policy_gain_rows[
                "bootstrap_ci_95_upper"
            ]
            < 0.0
        ).any()
    )

    best_identifiability = float(
        identifiability[
            "pearson_correlation"
        ].max()
    )

    best_sign_accuracy = float(
        identifiability[
            "sign_accuracy"
        ].max()
    )

    viable_coverage = safety_coverage[
        (
            safety_coverage["coverage"] >= 0.15
        )
        & (
            safety_coverage[
                "actual_nonreset_benefit_fraction"
            ]
            >= 0.60
        )
        & (
            safety_coverage[
                "unsafe_nonreset_fraction"
            ]
            <= 0.35
        )
    ]

    outer_test_admissible = bool(
        c2_has_all_actions
        and c2_repair_advantage > 0.0
        and any_rolling_gain
        and best_identifiability >= 0.25
        and best_sign_accuracy >= 0.58
        and len(viable_coverage) > 0
    )

    decision = {
        "outer_test_admissible_now": outer_test_admissible,
        "c2_has_all_rpz_actions": c2_has_all_actions,
        "c2_oracle_counts": {
            key: int(value)
            for key, value in c2_counts.items()
        },
        "c2_mean_repair_advantage_vs_endpoints": (
            c2_repair_advantage
        ),
        "any_rolling_policy_with_negative_day_ci": (
            any_rolling_gain
        ),
        "best_relative_value_correlation": (
            best_identifiability
        ),
        "best_relative_value_sign_accuracy": (
            best_sign_accuracy
        ),
        "safe_nonreset_coverage_candidates": int(
            len(viable_coverage)
        ),
        "decision_rule": (
            "Outer test is allowed only when natural action geometry, "
            "rolling policy gain, relative-value identifiability, and "
            "safe non-reset coverage all hold simultaneously."
        ),
        "recommended_next_step": (
            "Prepare a frozen natural selective policy for outer-test "
            "evaluation."
            if outer_test_admissible
            else
            "Do not touch outer test. Report natural-data "
            "identifiability boundary and retain Reset fallback."
        ),
    }

    c2.to_csv(
        OUT_DIR / "c2_inner_dev_landscape_enriched.csv",
        index=False,
    )

    c2_profile.to_csv(
        OUT_DIR / "c2_landscape_profile.csv",
        index=False,
    )

    c2_bootstrap.to_csv(
        OUT_DIR / "c2_landscape_day_block_bootstrap.csv",
        index=False,
    )

    policy_summary.to_csv(
        OUT_DIR / "natural_rolling_policy_summary.csv",
        index=False,
    )

    policy_bootstrap.to_csv(
        OUT_DIR / "natural_rolling_policy_bootstrap.csv",
        index=False,
    )

    identifiability.to_csv(
        OUT_DIR / "relative_value_identifiability.csv",
        index=False,
    )

    fold_identifiability.to_csv(
        OUT_DIR / "relative_value_identifiability_by_fold.csv",
        index=False,
    )

    safety_coverage.to_csv(
        OUT_DIR / "safe_nonreset_coverage_curve.csv",
        index=False,
    )

    (
        OUT_DIR / "natural_outer_test_decision.json"
    ).write_text(
        json.dumps(decision, indent=2),
        encoding="utf-8",
    )

    print(
        "\n===== NATURAL C2 R/P/Z ACTION LANDSCAPE ====="
    )
    print(
        c2_profile
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n===== NATURAL C2 DAY-BLOCK ADVANTAGE TESTS ====="
    )
    print(
        c2_bootstrap
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n===== NATURAL ROLLING POLICY COMPARISON ====="
    )
    print(
        policy_summary
        .sort_values(
            "mean_policy_minus_reset",
            ascending=True,
        )
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n===== NATURAL ROLLING POLICY BOOTSTRAP ====="
    )
    print(
        policy_bootstrap[
            policy_bootstrap["metric"].str.contains(
                "minus_reset",
                case=False,
                na=False,
            )
        ]
        .sort_values(
            "mean_anchor_level",
            ascending=True,
        )
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n===== NATURAL RELATIVE-VALUE IDENTIFIABILITY ====="
    )
    print(
        identifiability
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n===== NATURAL SAFE NON-RESET COVERAGE ====="
    )
    print(
        safety_coverage
        .sort_values(
            "predicted_advantage_threshold"
        )
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n===== OUTER-TEST ADMISSION DECISION ====="
    )
    print(
        json.dumps(
            decision,
            indent=2,
        )
    )

    print(
        f"\n[OK] Dossier written to: {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
