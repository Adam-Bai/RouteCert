from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULT_ROOT = (
    ROOT
    / "results"
    / "shared_retrieve_reset_v1"
)

OUT_DIR = (
    ROOT
    / "results"
    / "shared_rr_counterfactual_v1"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]
SEED = 20260622
EPS = 1e-6


def binary_log_loss(
    y: np.ndarray,
    probability: np.ndarray,
) -> np.ndarray:
    probability = np.clip(probability, EPS, 1.0 - EPS)

    return -(
        y * np.log(probability)
        + (1.0 - y) * np.log(1.0 - probability)
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    patient_rows = []
    all_rows = []

    for patient in PATIENTS:
        path = (
            RESULT_ROOT
            / patient
            / f"seed_{SEED}"
            / "test_predictions.csv"
        )

        if not path.exists():
            raise FileNotFoundError(f"Missing prediction file: {path}")

        frame = pd.read_csv(path).copy()

        required = {
            "patient",
            "recording",
            "recording_index",
            "window_index",
            "window_start_sec",
            "window_end_sec",
            "sequence_id",
            "label",
            "p_reset",
            "p_retrieve",
        }

        missing = required - set(frame.columns)

        if missing:
            raise RuntimeError(
                f"{patient} prediction table missing columns: {sorted(missing)}"
            )

        y = frame["label"].to_numpy(dtype=np.float64)

        frame["loss_reset"] = binary_log_loss(
            y,
            frame["p_reset"].to_numpy(dtype=np.float64),
        )

        frame["loss_retrieve"] = binary_log_loss(
            y,
            frame["p_retrieve"].to_numpy(dtype=np.float64),
        )

        frame["loss_gap_reset_minus_retrieve"] = (
            frame["loss_reset"] - frame["loss_retrieve"]
        )

        frame["oracle_action_rr"] = np.where(
            frame["loss_reset"] < frame["loss_retrieve"],
            "reset",
            "retrieve",
        )

        frame["oracle_loss_rr"] = np.minimum(
            frame["loss_reset"],
            frame["loss_retrieve"],
        )

        frame["reset_regret_rr"] = (
            frame["loss_reset"] - frame["oracle_loss_rr"]
        )

        frame["retrieve_regret_rr"] = (
            frame["loss_retrieve"] - frame["oracle_loss_rr"]
        )

        reset_oracle = frame["oracle_action_rr"].eq("reset")
        positive = frame["label"].eq(1)
        negative = frame["label"].eq(0)

        patient_rows.append(
            {
                "patient": patient,
                "n_test_windows": len(frame),
                "n_positive_windows": int(positive.sum()),
                "reset_oracle_fraction": float(reset_oracle.mean()),
                "reset_oracle_fraction_positive": float(
                    reset_oracle[positive].mean()
                ),
                "reset_oracle_fraction_negative": float(
                    reset_oracle[negative].mean()
                ),
                "mean_reset_regret": float(
                    frame["reset_regret_rr"].mean()
                ),
                "mean_retrieve_regret": float(
                    frame["retrieve_regret_rr"].mean()
                ),
                "mean_loss_reset": float(frame["loss_reset"].mean()),
                "mean_loss_retrieve": float(
                    frame["loss_retrieve"].mean()
                ),
            }
        )

        all_rows.append(frame)

    full = pd.concat(all_rows, ignore_index=True)
    patient_summary = pd.DataFrame(patient_rows)

    recording_summary = (
        full.groupby(
            ["patient", "recording", "recording_index"],
            as_index=False,
        )
        .agg(
            n_windows=("label", "size"),
            n_positive_windows=("label", "sum"),
            reset_oracle_fraction=(
                "oracle_action_rr",
                lambda x: float((x == "reset").mean()),
            ),
            mean_loss_reset=("loss_reset", "mean"),
            mean_loss_retrieve=("loss_retrieve", "mean"),
            mean_reset_regret=("reset_regret_rr", "mean"),
            mean_retrieve_regret=("retrieve_regret_rr", "mean"),
            max_retrieve_regret=("retrieve_regret_rr", "max"),
        )
    )

    positive_only = (
        full[full["label"] == 1]
        .groupby(
            ["patient", "recording", "recording_index"],
            as_index=False,
        )
        .agg(
            reset_oracle_fraction_positive=(
                "oracle_action_rr",
                lambda x: float((x == "reset").mean()),
            ),
            mean_reset_regret_positive=("reset_regret_rr", "mean"),
            mean_retrieve_regret_positive=(
                "retrieve_regret_rr",
                "mean",
            ),
        )
    )

    recording_summary = recording_summary.merge(
        positive_only,
        on=["patient", "recording", "recording_index"],
        how="left",
    )

    recording_summary = recording_summary.sort_values(
        [
            "mean_retrieve_regret",
            "reset_oracle_fraction_positive",
            "max_retrieve_regret",
        ],
        ascending=False,
    ).reset_index(drop=True)

    full.to_csv(
        OUT_DIR / "test_window_shared_rr_counterfactual.csv",
        index=False,
    )

    patient_summary.to_csv(
        OUT_DIR / "patient_shared_rr_counterfactual_summary.csv",
        index=False,
    )

    recording_summary.to_csv(
        OUT_DIR / "recording_shared_rr_counterfactual_summary.csv",
        index=False,
    )

    print("\n===== SHARED RETRIEVE--RESET COUNTERFACTUAL ANALYSIS =====")
    print(patient_summary.to_string(index=False))

    print("\n===== GLOBAL SUMMARY =====")
    reset_oracle = full["oracle_action_rr"].eq("reset")
    positive = full["label"].eq(1)
    negative = full["label"].eq(0)

    print(f"n_windows: {len(full)}")
    print(f"n_positive_windows: {int(positive.sum())}")
    print(f"reset_oracle_fraction: {float(reset_oracle.mean()):.6f}")
    print(
        "reset_oracle_fraction_positive: "
        f"{float(reset_oracle[positive].mean()):.6f}"
    )
    print(
        "reset_oracle_fraction_negative: "
        f"{float(reset_oracle[negative].mean()):.6f}"
    )
    print(
        "mean_reset_regret: "
        f"{float(full['reset_regret_rr'].mean()):.6f}"
    )
    print(
        "mean_retrieve_regret: "
        f"{float(full['retrieve_regret_rr'].mean()):.6f}"
    )

    print("\n===== TOP RETRIEVE-FAILURE RECORDINGS =====")
    print(
        recording_summary[
            [
                "patient",
                "recording",
                "n_positive_windows",
                "reset_oracle_fraction",
                "reset_oracle_fraction_positive",
                "mean_retrieve_regret",
                "max_retrieve_regret",
            ]
        ]
        .head(12)
        .to_string(index=False)
    )

    cols = [
        "patient",
        "recording",
        "window_start_sec",
        "window_end_sec",
        "label",
        "p_reset",
        "p_retrieve",
        "loss_reset",
        "loss_retrieve",
        "loss_gap_reset_minus_retrieve",
    ]

    print("\n===== LARGEST RESET-ADVANTAGE WINDOWS =====")
    print(
        full.sort_values(
            "loss_gap_reset_minus_retrieve",
            ascending=True,
        )[cols]
        .head(20)
        .to_string(index=False)
    )

    print("\n===== LARGEST RETRIEVE-ADVANTAGE WINDOWS =====")
    print(
        full.sort_values(
            "loss_gap_reset_minus_retrieve",
            ascending=False,
        )[cols]
        .head(20)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved analysis under: {OUT_DIR}")


if __name__ == "__main__":
    main()
