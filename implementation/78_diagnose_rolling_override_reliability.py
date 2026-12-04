from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "rolling_origin_advantage_robustness_v1"
)

DEV_PATH = RESULT_DIR / "fold_dev_action_landscapes.csv"
PRED_PATH = RESULT_DIR / "fold_policy_predictions.csv"

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "rolling_override_diagnosis_v1"
)

ACTIONS = ["retrieve", "repair", "reset"]
MODELS = [
    "always_reset",
    "raw_unweighted_classifier",
    "conservative_advantage_gate",
]


def check_columns(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise RuntimeError(f"{name} missing columns: {missing}")


def main() -> None:
    for path in [DEV_PATH, PRED_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev = pd.read_csv(DEV_PATH)
    pred = pd.read_csv(PRED_PATH)

    check_columns(
        dev,
        [
            "fold",
            "anchor_index",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
            "oracle_action",
            "oracle_loss",
        ],
        "dev landscape",
    )

    check_columns(
        pred,
        [
            "fold",
            "anchor_index",
            "model",
            "predicted_action",
            "triage_regret",
        ],
        "policy predictions",
    )

    pred = pred[pred["model"].isin(MODELS)].copy()

    # Script 77 already writes the oracle losses and all branch
    # losses into fold_policy_predictions.csv. Re-merging would
    # duplicate columns as oracle_loss_x / oracle_loss_y.
    merged = pred.copy()

    required_prediction_fields = [
        "fold",
        "anchor_index",
        "timestamp",
        "oracle_action",
        "oracle_loss",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
        "model",
        "predicted_action",
        "triage_regret",
    ]

    missing_prediction_fields = [
        column
        for column in required_prediction_fields
        if column not in merged.columns
    ]

    if missing_prediction_fields:
        raise RuntimeError(
            "fold_policy_predictions.csv is missing fields: "
            f"{missing_prediction_fields}"
        )

    action_to_loss = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    merged["chosen_loss"] = [
        row[action_to_loss[action]]
        for _, row in merged.iterrows()
        for action in [row["predicted_action"]]
    ]

    alt_best_loss = np.minimum(
        merged["loss_retrieve"].to_numpy(),
        merged["loss_repair"].to_numpy(),
    )

    merged["override"] = (
        merged["predicted_action"] != "reset"
    )

    merged["oracle_override_available"] = (
        merged["oracle_action"] != "reset"
    )

    # Positive = the policy is better than retaining Reset.
    merged["selected_gain_vs_reset"] = (
        merged["loss_reset"] - merged["chosen_loss"]
    )

    merged["best_possible_override_gain"] = (
        merged["loss_reset"] - alt_best_loss
    )

    merged["selected_override_is_profitable"] = (
        merged["selected_gain_vs_reset"] > 0.0
    )

    merged["missed_profitable_override"] = (
        (~merged["override"])
        & (merged["best_possible_override_gain"] > 0.0)
    )

    merged["wrong_override"] = (
        merged["override"]
        & (merged["selected_gain_vs_reset"] < 0.0)
    )

    rows = []

    for (fold, model), group in merged.groupby(["fold", "model"]):
        override = group[group["override"]].copy()
        reset_kept = group[~group["override"]].copy()

        rows.append(
            {
                "fold": fold,
                "model": model,
                "n_anchors": int(len(group)),
                "override_fraction": float(group["override"].mean()),
                "oracle_override_available_fraction": float(
                    group["oracle_override_available"].mean()
                ),
                "mean_policy_gain_vs_reset": float(
                    group["selected_gain_vs_reset"].mean()
                ),
                "mean_oracle_available_gain_vs_reset": float(
                    (
                        group["loss_reset"]
                        - group["oracle_loss"]
                    ).mean()
                ),
                "selected_override_win_rate": float(
                    override["selected_override_is_profitable"].mean()
                )
                if len(override)
                else np.nan,
                "mean_selected_override_gain": float(
                    override["selected_gain_vs_reset"].mean()
                )
                if len(override)
                else np.nan,
                "mean_wrong_override_loss": float(
                    -override.loc[
                        override["selected_gain_vs_reset"] < 0.0,
                        "selected_gain_vs_reset",
                    ].mean()
                )
                if (override["selected_gain_vs_reset"] < 0.0).any()
                else 0.0,
                "wrong_override_fraction": float(
                    group["wrong_override"].mean()
                ),
                "missed_profitable_override_fraction": float(
                    group["missed_profitable_override"].mean()
                ),
                "mean_missed_gain_when_reset_kept": float(
                    reset_kept.loc[
                        reset_kept["best_possible_override_gain"] > 0.0,
                        "best_possible_override_gain",
                    ].mean()
                )
                if (
                    reset_kept["best_possible_override_gain"] > 0.0
                ).any()
                else 0.0,
            }
        )

    summary = pd.DataFrame(rows).sort_values(
        ["fold", "model"]
    )

    action_breakdown = (
        merged.groupby(
            [
                "fold",
                "model",
                "predicted_action",
                "oracle_action",
            ],
            as_index=False,
        )
        .agg(
            n=("anchor_index", "size"),
            mean_gain_vs_reset=(
                "selected_gain_vs_reset",
                "mean",
            ),
            mean_regret=("triage_regret", "mean"),
        )
        .sort_values(
            ["fold", "model", "predicted_action", "oracle_action"]
        )
    )

    gate_overrides = merged[
        merged["model"].eq("conservative_advantage_gate")
        & merged["override"]
    ].copy()

    gate_overrides = gate_overrides[
        [
            "fold",
            "anchor_index",
            "timestamp",
            "predicted_action",
            "oracle_action",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
            "chosen_loss",
            "selected_gain_vs_reset",
            "triage_regret",
        ]
    ].sort_values(["fold", "anchor_index"])

    summary.to_csv(
        OUT_DIR / "override_reliability_summary.csv",
        index=False,
    )

    action_breakdown.to_csv(
        OUT_DIR / "action_override_breakdown.csv",
        index=False,
    )

    gate_overrides.to_csv(
        OUT_DIR / "advantage_gate_override_cases.csv",
        index=False,
    )

    print("\n===== OVERRIDE RELIABILITY SUMMARY =====")
    print(summary.to_string(index=False))

    print("\n===== ADVANTAGE GATE OVERRIDE CASES =====")
    if len(gate_overrides) == 0:
        print("No advantage-gate overrides were made.")
    else:
        print(
            gate_overrides.to_string(
                index=False,
                max_rows=50,
            )
        )

    print("\n===== INTERPRETATION RULE =====")
    print(
        "- High selected_override_win_rate with unstable coverage "
        "suggests a calibration or threshold problem."
    )
    print(
        "- Low selected_override_win_rate in failed folds means "
        "the present diagnostics do not safely identify overrides."
    )
    print(
        "- Large missed_profitable_override_fraction means the "
        "gate lacks evidence for real Retrieve/Repair opportunities."
    )
    print(
        "- This script does not retrain models, tune thresholds, "
        "or load outer validation/test."
    )

    print(f"\n[OK] Summary: {OUT_DIR / 'override_reliability_summary.csv'}")
    print(f"[OK] Breakdown: {OUT_DIR / 'action_override_breakdown.csv'}")
    print(f"[OK] Cases: {OUT_DIR / 'advantage_gate_override_cases.csv'}")


if __name__ == "__main__":
    main()
