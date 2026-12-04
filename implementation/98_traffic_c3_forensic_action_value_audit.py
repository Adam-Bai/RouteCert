from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c3_structured_relation_memory_tq_r3_v1"
    / "rolling_oof_policy.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c3_forensic_action_value_audit_v1"
)

ACTIONS = ["retrieve", "repair", "reset"]
EPS = 1e-12


def safe_corr(x: pd.Series, y: pd.Series) -> float:
    x_value = x.to_numpy(dtype=np.float64)
    y_value = y.to_numpy(dtype=np.float64)

    if (
        len(x_value) < 3
        or np.std(x_value) < EPS
        or np.std(y_value) < EPS
    ):
        return np.nan

    return float(np.corrcoef(x_value, y_value)[0, 1])


def calibration_line(
    prediction: pd.Series,
    target: pd.Series,
) -> tuple[float, float]:
    x = prediction.to_numpy(dtype=np.float64)
    y = target.to_numpy(dtype=np.float64)

    if len(x) < 3 or np.std(x) < EPS:
        return np.nan, np.nan

    slope, intercept = np.polyfit(x, y, deg=1)

    return float(intercept), float(slope)


def quantile_calibration(
    frame: pd.DataFrame,
    prediction_column: str,
    target_column: str,
    action_name: str,
) -> pd.DataFrame:
    local = frame[
        [
            "fold",
            prediction_column,
            target_column,
        ]
    ].copy()

    local = local.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    n_bins = min(6, max(2, len(local) // 40))

    local["bin"] = pd.qcut(
        local[prediction_column],
        q=n_bins,
        duplicates="drop",
    )

    output = (
        local.groupby(["fold", "bin"], observed=False)
        .agg(
            n=(prediction_column, "size"),
            predicted_mean=(prediction_column, "mean"),
            observed_mean=(target_column, "mean"),
            observed_median=(target_column, "median"),
            observed_std=(target_column, "std"),
        )
        .reset_index()
    )

    output["action"] = action_name

    return output


def main() -> None:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(SOURCE_PATH)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    frame = pd.read_csv(SOURCE_PATH)

    required = {
        "fold",
        "calendar_date",
        "oracle_action",
        "predicted_action",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
        "q_retrieve_minus_reset",
        "q_repair_minus_reset",
        "policy_minus_reset_loss",
        "policy_regret",
        "gamma_mean",
    }

    missing = required - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"Missing columns: {sorted(missing)}"
        )

    frame["actual_retrieve_minus_reset"] = (
        frame["loss_retrieve"]
        - frame["loss_reset"]
    )

    frame["actual_repair_minus_reset"] = (
        frame["loss_repair"]
        - frame["loss_reset"]
    )

    frame["actual_best_nonreset_minus_reset"] = np.minimum(
        frame["actual_retrieve_minus_reset"],
        frame["actual_repair_minus_reset"],
    )

    frame["predicted_best_nonreset_minus_reset"] = np.minimum(
        frame["q_retrieve_minus_reset"],
        frame["q_repair_minus_reset"],
    )

    frame["predicted_nonreset"] = (
        frame["predicted_action"] != "reset"
    )

    frame["actual_chosen_minus_reset"] = np.select(
        [
            frame["predicted_action"].eq("retrieve"),
            frame["predicted_action"].eq("repair"),
        ],
        [
            frame["actual_retrieve_minus_reset"],
            frame["actual_repair_minus_reset"],
        ],
        default=0.0,
    )

    frame["unsafe_nonreset"] = (
        frame["predicted_nonreset"]
        & (frame["actual_chosen_minus_reset"] > 0)
    )

    frame["safe_nonreset"] = (
        frame["predicted_nonreset"]
        & (frame["actual_chosen_minus_reset"] < 0)
    )

    summary_rows = []

    for fold_name, subset in frame.groupby("fold", sort=True):
        for action, q_column, actual_column in [
            (
                "retrieve",
                "q_retrieve_minus_reset",
                "actual_retrieve_minus_reset",
            ),
            (
                "repair",
                "q_repair_minus_reset",
                "actual_repair_minus_reset",
            ),
        ]:
            intercept, slope = calibration_line(
                subset[q_column],
                subset[actual_column],
            )

            summary_rows.append(
                {
                    "fold": fold_name,
                    "action_value": action,
                    "n": int(len(subset)),
                    "q_mean": float(subset[q_column].mean()),
                    "actual_relative_loss_mean": float(
                        subset[actual_column].mean()
                    ),
                    "q_actual_correlation": safe_corr(
                        subset[q_column],
                        subset[actual_column],
                    ),
                    "calibration_intercept": intercept,
                    "calibration_slope": slope,
                    "q_mae": float(
                        np.mean(
                            np.abs(
                                subset[q_column]
                                - subset[actual_column]
                            )
                        )
                    ),
                }
            )

    value_summary = pd.DataFrame(summary_rows)

    action_behavior = (
        frame.groupby(
            ["fold", "predicted_action"],
            dropna=False,
        )
        .agg(
            n=("predicted_action", "size"),
            mean_policy_minus_reset=(
                "policy_minus_reset_loss",
                "mean",
            ),
            median_policy_minus_reset=(
                "policy_minus_reset_loss",
                "median",
            ),
            mean_actual_retrieve_minus_reset=(
                "actual_retrieve_minus_reset",
                "mean",
            ),
            mean_actual_repair_minus_reset=(
                "actual_repair_minus_reset",
                "mean",
            ),
            mean_predicted_q_retrieve=(
                "q_retrieve_minus_reset",
                "mean",
            ),
            mean_predicted_q_repair=(
                "q_repair_minus_reset",
                "mean",
            ),
            unsafe_fraction=("unsafe_nonreset", "mean"),
            safe_fraction=("safe_nonreset", "mean"),
            mean_gamma=("gamma_mean", "mean"),
        )
        .reset_index()
    )

    nonreset_summary = (
        frame.groupby("fold", dropna=False)
        .agg(
            n=("fold", "size"),
            predicted_nonreset_fraction=(
                "predicted_nonreset",
                "mean",
            ),
            actual_nonreset_benefit_fraction=(
                "actual_best_nonreset_minus_reset",
                lambda x: float(np.mean(x < 0)),
            ),
            safe_nonreset_fraction=(
                "safe_nonreset",
                "mean",
            ),
            unsafe_nonreset_fraction=(
                "unsafe_nonreset",
                "mean",
            ),
            mean_best_nonreset_minus_reset=(
                "actual_best_nonreset_minus_reset",
                "mean",
            ),
            mean_policy_minus_reset=(
                "policy_minus_reset_loss",
                "mean",
            ),
        )
        .reset_index()
    )

    calibration = pd.concat(
        [
            quantile_calibration(
                frame,
                "q_retrieve_minus_reset",
                "actual_retrieve_minus_reset",
                "retrieve",
            ),
            quantile_calibration(
                frame,
                "q_repair_minus_reset",
                "actual_repair_minus_reset",
                "repair",
            ),
        ],
        ignore_index=True,
    )

    confusion = pd.crosstab(
        frame["oracle_action"],
        frame["predicted_action"],
        dropna=False,
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    oracle_relative = (
        frame.groupby(
            ["fold", "oracle_action"],
            dropna=False,
        )
        .agg(
            n=("oracle_action", "size"),
            mean_actual_retrieve_minus_reset=(
                "actual_retrieve_minus_reset",
                "mean",
            ),
            mean_actual_repair_minus_reset=(
                "actual_repair_minus_reset",
                "mean",
            ),
            mean_pred_q_retrieve=(
                "q_retrieve_minus_reset",
                "mean",
            ),
            mean_pred_q_repair=(
                "q_repair_minus_reset",
                "mean",
            ),
            mean_gamma=("gamma_mean", "mean"),
        )
        .reset_index()
    )

    frame.to_csv(
        OUT_DIR / "oof_action_value_forensic_table.csv",
        index=False,
    )

    value_summary.to_csv(
        OUT_DIR / "value_calibration_summary.csv",
        index=False,
    )

    action_behavior.to_csv(
        OUT_DIR / "predicted_action_behavior.csv",
        index=False,
    )

    nonreset_summary.to_csv(
        OUT_DIR / "nonreset_safety_summary.csv",
        index=False,
    )

    calibration.to_csv(
        OUT_DIR / "quantile_value_calibration.csv",
        index=False,
    )

    confusion.to_csv(
        OUT_DIR / "action_confusion.csv"
    )

    oracle_relative.to_csv(
        OUT_DIR / "oracle_relative_value_profile.csv",
        index=False,
    )

    print("\n===== C3 ACTION-VALUE CALIBRATION SUMMARY =====")
    print(value_summary.round(6).to_string(index=False))

    print("\n===== C3 NON-RESET SAFETY SUMMARY =====")
    print(nonreset_summary.round(6).to_string(index=False))

    print("\n===== C3 PREDICTED-ACTION BEHAVIOR =====")
    print(action_behavior.round(6).to_string(index=False))

    print("\n===== C3 QUANTILE VALUE CALIBRATION =====")
    print(calibration.round(6).to_string(index=False))

    print("\n===== C3 ORACLE RELATIVE-VALUE PROFILE =====")
    print(oracle_relative.round(6).to_string(index=False))

    print("\n===== C3 ACTION CONFUSION =====")
    print(confusion.to_string())

    print("\n===== INTERPRETATION =====")
    print(
        "- High q/actual correlation with systematic optimism "
        "suggests calibration and risk control are the bottleneck."
    )
    print(
        "- Near-zero or unstable q/actual correlation suggests "
        "the frozen forecast representation is not action-aware."
    )
    print(
        "- This audit does not select a new policy. It only "
        "determines whether C3.1 should emphasize uncertainty "
        "calibration or joint action-aware representation learning."
    )

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
