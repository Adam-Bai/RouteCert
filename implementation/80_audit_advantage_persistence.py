from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CONTRACT_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_raw_contract.npz"
)

METADATA_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_data_contract_metadata.json"
)

ACTION_SCRIPT = (
    ROOT
    / "implementation"
    / "73_audit_metr_la_rpr_action_landscape_valonly.py"
)

PREDICTION_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "rolling_origin_advantage_robustness_v1"
    / "fold_policy_predictions.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "advantage_persistence_audit_v1"
)

# ------------------------------------------------------------
# Diagnostic only:
# - no learned model
# - no threshold tuning
# - no outer validation
# - no frozen test
# ------------------------------------------------------------
HORIZON = 3
OLDER_HISTORY_STEPS = 576
LOCAL_STEPS = 48
LOCAL_ADAPT_STEPS = 32
LOCAL_CHECK_STEPS = 16
EPS = 1e-8

# All historical pseudo-anchors are strictly before current anchor.
LAGS = [16, 32, 48, 64]

FOLDS = {
    "fold_1": 0.50,
    "fold_2": 0.60,
    "fold_3": 0.70,
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import action module: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def mean_branch_loss(
    action_module,
    operator: np.ndarray,
    x_block: np.ndarray,
    y_block: np.ndarray,
) -> float:
    values = [
        action_module.action_loss(operator, x, y)
        for x, y in zip(x_block, y_block)
    ]

    return float(np.mean(values))


def prequential_advantages(
    action_module,
    normalized: np.ndarray,
    pseudo_anchor: int,
) -> tuple[float, float]:
    """
    At pseudo-anchor s:
      - 32 local pairs adapt Reset/Repair;
      - 16 later local pairs check them;
      - every check target is strictly before s.
    """
    local_end = pseudo_anchor - HORIZON
    local_start = local_end - LOCAL_STEPS

    adapt_start = local_start
    adapt_end = local_end - LOCAL_CHECK_STEPS

    check_start = adapt_end
    check_end = local_end

    older_end = local_start
    older_start = older_end - OLDER_HISTORY_STEPS

    if older_start < 0:
        raise RuntimeError("Insufficient causal history.")

    if adapt_end - adapt_start != LOCAL_ADAPT_STEPS:
        raise RuntimeError("Unexpected adaptation length.")

    if check_end - check_start != LOCAL_CHECK_STEPS:
        raise RuntimeError("Unexpected check length.")

    # check y ends at pseudo_anchor - 1
    if check_end + HORIZON > pseudo_anchor:
        raise RuntimeError("Historical check leaks into pseudo-anchor future.")

    old_x, old_y = action_module.make_pair_block(
        normalized,
        older_start,
        older_end,
    )

    adapt_x, adapt_y = action_module.make_pair_block(
        normalized,
        adapt_start,
        adapt_end,
    )

    check_x, check_y = action_module.make_pair_block(
        normalized,
        check_start,
        check_end,
    )

    retrieve = action_module.ridge_operator(
        old_x,
        old_y,
        action_module.RIDGE,
    )

    reset = action_module.ridge_operator(
        adapt_x,
        adapt_y,
        action_module.RIDGE,
    )

    repair, _ = action_module.low_rank_repair(
        retrieve=retrieve,
        x_local=adapt_x,
        y_local=adapt_y,
    )

    loss_r = mean_branch_loss(
        action_module,
        retrieve,
        check_x,
        check_y,
    )

    loss_p = mean_branch_loss(
        action_module,
        repair,
        check_x,
        check_y,
    )

    loss_z = mean_branch_loss(
        action_module,
        reset,
        check_x,
        check_y,
    )

    return (
        float(loss_z - loss_r),
        float(loss_z - loss_p),
    )


def trajectory_stats(values: np.ndarray) -> dict[str, float]:
    """
    values are ordered from most recent to oldest:
    [G(t-16), G(t-32), G(t-48), G(t-64)].

    Slope is fitted against recency index:
    x = [0, 1, 2, 3].
    Positive slope means advantage tends to be larger further in the past,
    i.e. it is decaying toward the present.
    """
    x = np.arange(len(values), dtype=np.float64)

    if len(values) < 2:
        slope = 0.0
    else:
        slope = float(np.polyfit(x, values, deg=1)[0])

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values, ddof=0)),
        "positive_fraction": float(np.mean(values > 0.0)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "slope_old_to_recent": slope,
        "most_recent": float(values[0]),
    }


def sign_accuracy(
    predictor: pd.Series,
    target: pd.Series,
) -> float:
    pred_sign = predictor.to_numpy() > 0.0
    true_sign = target.to_numpy() > 0.0

    return float(np.mean(pred_sign == true_sign))


def summarize_action(
    frame: pd.DataFrame,
    action: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_col = f"true_advantage_{action}"
    prefix = f"history_{action}"

    metrics = []

    for fold, group in frame.groupby("fold"):
        for feature in [
            f"{prefix}_mean",
            f"{prefix}_median",
            f"{prefix}_most_recent",
            f"{prefix}_positive_fraction",
            f"{prefix}_slope_old_to_recent",
            f"{prefix}_std",
        ]:
            rho = group[feature].corr(
                group[target_col],
                method="spearman",
            )

            metrics.append(
                {
                    "fold": fold,
                    "action": action,
                    "historical_feature": feature,
                    "spearman_with_future_advantage": float(rho)
                    if pd.notna(rho)
                    else np.nan,
                    "sign_accuracy_vs_future_positive": sign_accuracy(
                        group[feature],
                        group[target_col],
                    )
                    if feature
                    in [
                        f"{prefix}_mean",
                        f"{prefix}_median",
                        f"{prefix}_most_recent",
                    ]
                    else np.nan,
                }
            )

    metrics_frame = pd.DataFrame(metrics)

    bins = []

    for fold, group in frame.groupby("fold"):
        for threshold_name, mask in {
            "all_history_positive": (
                group[f"{prefix}_positive_fraction"] == 1.0
            ),
            "majority_history_positive": (
                group[f"{prefix}_positive_fraction"] >= 0.75
            ),
            "history_mean_positive": (
                group[f"{prefix}_mean"] > 0.0
            ),
            "history_mean_nonpositive": (
                group[f"{prefix}_mean"] <= 0.0
            ),
        }.items():
            subset = group.loc[mask]

            bins.append(
                {
                    "fold": fold,
                    "action": action,
                    "group": threshold_name,
                    "n": int(len(subset)),
                    "future_advantage_positive_rate": float(
                        np.mean(subset[target_col] > 0.0)
                    )
                    if len(subset)
                    else np.nan,
                    "mean_future_advantage": float(
                        subset[target_col].mean()
                    )
                    if len(subset)
                    else np.nan,
                    "median_future_advantage": float(
                        subset[target_col].median()
                    )
                    if len(subset)
                    else np.nan,
                }
            )

    return metrics_frame, pd.DataFrame(bins)


def main() -> None:
    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
        ACTION_SCRIPT,
        PREDICTION_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(PREDICTION_PATH)

    required_columns = [
        "fold",
        "anchor_index",
        "timestamp",
        "model",
        "oracle_action",
        "oracle_loss",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
    ]

    missing = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing:
        raise RuntimeError(
            f"Prediction file missing columns: {missing}"
        )

    # Use each rolling-origin dev anchor once.
    anchors = (
        predictions[
            predictions["model"].eq("always_reset")
        ]
        .copy()
        .sort_values(["fold", "anchor_index"])
        .reset_index(drop=True)
    )

    if len(anchors) == 0:
        raise RuntimeError("No rolling-origin dev anchors found.")

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    split = metadata["split_boundaries"]
    train_start = int(split["train_start"])
    train_end = int(split["train_end"])

    values = contract["values"][
        train_start:train_end
    ].astype(np.float64)

    action_module = load_module(
        ACTION_SCRIPT,
        "causal_action_module",
    )

    total_steps = len(values)
    normalized_by_fold = {}

    for fold, fit_fraction in FOLDS.items():
        fit_end = int(np.floor(total_steps * fit_fraction))

        fit_values = values[:fit_end]
        fold_mean = fit_values.mean(axis=0)
        fold_std = np.maximum(
            fit_values.std(axis=0),
            EPS,
        )

        normalized_by_fold[fold] = (
            values - fold_mean
        ) / fold_std

    print("\n===== ADVANTAGE PERSISTENCE AUDIT =====")
    print(
        "Only original train data and rolling-origin dev anchors are used."
    )
    print(
        "No learned model, no threshold tuning, no outer validation, no test."
    )
    print(f"Historical lags: {LAGS}")

    rows = []

    for count, (_, row) in enumerate(
        anchors.iterrows(),
        start=1,
    ):
        fold = row["fold"]
        anchor = int(row["anchor_index"])

        if fold not in normalized_by_fold:
            raise RuntimeError(f"Unknown fold: {fold}")

        normalized = normalized_by_fold[fold]

        retrieve_history = []
        repair_history = []

        for lag in LAGS:
            pseudo_anchor = anchor - lag

            gain_r, gain_p = prequential_advantages(
                action_module=action_module,
                normalized=normalized,
                pseudo_anchor=pseudo_anchor,
            )

            retrieve_history.append(gain_r)
            repair_history.append(gain_p)

        retrieve_stats = trajectory_stats(
            np.asarray(retrieve_history, dtype=np.float64)
        )

        repair_stats = trajectory_stats(
            np.asarray(repair_history, dtype=np.float64)
        )

        output = row.to_dict()

        output["true_advantage_retrieve"] = float(
            row["loss_reset"] - row["loss_retrieve"]
        )

        output["true_advantage_repair"] = float(
            row["loss_reset"] - row["loss_repair"]
        )

        for lag, value in zip(LAGS, retrieve_history):
            output[f"history_retrieve_gain_lag_{lag}"] = value

        for lag, value in zip(LAGS, repair_history):
            output[f"history_repair_gain_lag_{lag}"] = value

        for key, value in retrieve_stats.items():
            output[f"history_retrieve_{key}"] = value

        for key, value in repair_stats.items():
            output[f"history_repair_{key}"] = value

        rows.append(output)

        if count % 50 == 0 or count == len(anchors):
            print(f"[OK] Processed {count}/{len(anchors)} anchors")

    result = pd.DataFrame(rows)

    retrieve_metrics, retrieve_bins = summarize_action(
        result,
        action="retrieve",
    )

    repair_metrics, repair_bins = summarize_action(
        result,
        action="repair",
    )

    metrics = pd.concat(
        [retrieve_metrics, repair_metrics],
        ignore_index=True,
    )

    bins = pd.concat(
        [retrieve_bins, repair_bins],
        ignore_index=True,
    )

    aggregate_metrics = (
        metrics.groupby(
            ["action", "historical_feature"],
            as_index=False,
        )
        .agg(
            mean_spearman=(
                "spearman_with_future_advantage",
                "mean",
            ),
            median_spearman=(
                "spearman_with_future_advantage",
                "median",
            ),
            mean_sign_accuracy=(
                "sign_accuracy_vs_future_positive",
                "mean",
            ),
        )
        .sort_values(
            ["action", "mean_spearman"],
            ascending=[True, False],
        )
    )

    result.to_csv(
        OUT_DIR / "advantage_persistence_anchor_table.csv",
        index=False,
    )

    metrics.to_csv(
        OUT_DIR / "advantage_persistence_fold_metrics.csv",
        index=False,
    )

    aggregate_metrics.to_csv(
        OUT_DIR / "advantage_persistence_aggregate_metrics.csv",
        index=False,
    )

    bins.to_csv(
        OUT_DIR / "advantage_persistence_groups.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Diagnostic only. Original chronological train data and "
            "rolling-origin dev anchors only."
        ),
        "outer_validation_usage": "None",
        "frozen_test_usage": "None",
        "historical_lags": LAGS,
        "historical_check": {
            "adapt_pairs": LOCAL_ADAPT_STEPS,
            "check_pairs": LOCAL_CHECK_STEPS,
            "rule": (
                "Every historical check target is strictly before "
                "its pseudo-anchor, which is strictly before the "
                "current anchor."
            ),
        },
        "purpose": (
            "Assess whether historical advantage trajectory contains "
            "predictive information about future action advantage."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== PERSISTENCE-FUTURE ASSOCIATION =====")
    print(
        metrics.sort_values(
            [
                "action",
                "fold",
                "spearman_with_future_advantage",
            ],
            ascending=[True, True, False],
        ).to_string(index=False)
    )

    print("\n===== AGGREGATE PERSISTENCE METRICS =====")
    print(aggregate_metrics.to_string(index=False))

    print("\n===== POSITIVE-HISTORY GROUP ANALYSIS =====")
    print(
        bins.sort_values(["action", "fold", "group"])
        .to_string(index=False)
    )

    print("\n===== INTERPRETATION RULE =====")
    print(
        "- Persistence is promising only if historical mean / "
        "recent advantage has consistent positive association with "
        "future advantage across folds."
    )
    print(
        "- A high positive-history future-positive rate in only one "
        "fold is insufficient for a new Gate module."
    )
    print(
        "- This audit does not choose thresholds or create a new "
        "policy; it tests whether persistence is even a valid state."
    )

    print(
        "\n[OK] Anchor table: "
        f"{OUT_DIR / 'advantage_persistence_anchor_table.csv'}"
    )
    print(
        "[OK] Fold metrics: "
        f"{OUT_DIR / 'advantage_persistence_fold_metrics.csv'}"
    )
    print(
        "[OK] Aggregate metrics: "
        f"{OUT_DIR / 'advantage_persistence_aggregate_metrics.csv'}"
    )
    print(
        "[OK] Group analysis: "
        f"{OUT_DIR / 'advantage_persistence_groups.csv'}"
    )


if __name__ == "__main__":
    main()
