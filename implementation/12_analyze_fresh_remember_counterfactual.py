from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FRESH_ROOT = (
    ROOT
    / "results"
    / "memory_extremes_v1"
    / "fresh"
)

REMEMBER_ROOT = (
    ROOT
    / "results"
    / "memory_extremes_v1"
    / "remember"
)

OUT_DIR = ROOT / "results" / "fresh_remember_counterfactual_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

EPS = 1e-6


def binary_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def main() -> None:
    all_rows = []
    patient_rows = []

    for patient in PATIENTS:
        fresh_path = (
            FRESH_ROOT
            / patient
            / "seed_20260622"
            / "test_predictions.csv"
        )

        remember_path = (
            REMEMBER_ROOT
            / patient
            / "seed_20260622"
            / "test_predictions.csv"
        )

        fresh = pd.read_csv(fresh_path).rename(
            columns={"probability": "p_fresh"}
        )

        remember = pd.read_csv(remember_path).rename(
            columns={"probability": "p_remember"}
        )

        keys = [
            "patient",
            "recording",
            "recording_index",
            "window_index",
            "window_start_sec",
            "window_end_sec",
            "sequence_id",
            "label",
        ]

        merged = fresh[keys + ["p_fresh"]].merge(
            remember[keys + ["p_remember"]],
            on=keys,
            how="inner",
            validate="one_to_one",
        )

        if len(merged) != len(fresh) or len(merged) != len(remember):
            raise RuntimeError(
                f"Prediction alignment mismatch for {patient}: "
                f"fresh={len(fresh)}, remember={len(remember)}, "
                f"merged={len(merged)}"
            )

        y = merged["label"].to_numpy(dtype=np.float64)

        merged["loss_fresh"] = binary_log_loss(
            y,
            merged["p_fresh"].to_numpy(dtype=np.float64),
        )

        merged["loss_remember"] = binary_log_loss(
            y,
            merged["p_remember"].to_numpy(dtype=np.float64),
        )

        merged["loss_gap_fresh_minus_remember"] = (
            merged["loss_fresh"] - merged["loss_remember"]
        )

        merged["oracle_action_2way"] = np.where(
            merged["loss_fresh"] < merged["loss_remember"],
            "fresh",
            "remember",
        )

        merged["oracle_loss_2way"] = np.minimum(
            merged["loss_fresh"],
            merged["loss_remember"],
        )

        merged["fresh_regret_2way"] = (
            merged["loss_fresh"] - merged["oracle_loss_2way"]
        )

        merged["remember_regret_2way"] = (
            merged["loss_remember"] - merged["oracle_loss_2way"]
        )

        fresh_win = merged["oracle_action_2way"].eq("fresh")

        patient_rows.append(
            {
                "patient": patient,
                "n_test_windows": len(merged),
                "n_positive_windows": int(merged["label"].sum()),
                "fresh_oracle_fraction": float(fresh_win.mean()),
                "fresh_oracle_fraction_positive": float(
                    fresh_win[merged["label"] == 1].mean()
                ),
                "fresh_oracle_fraction_negative": float(
                    fresh_win[merged["label"] == 0].mean()
                ),
                "mean_fresh_regret": float(
                    merged["fresh_regret_2way"].mean()
                ),
                "mean_remember_regret": float(
                    merged["remember_regret_2way"].mean()
                ),
                "mean_loss_fresh": float(merged["loss_fresh"].mean()),
                "mean_loss_remember": float(
                    merged["loss_remember"].mean()
                ),
            }
        )

        all_rows.append(merged)

    full = pd.concat(all_rows, ignore_index=True)
    summary = pd.DataFrame(patient_rows)

    full.to_csv(
        OUT_DIR / "test_window_counterfactual_actions.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "patient_counterfactual_summary.csv",
        index=False,
    )

    print("\n===== FRESH VS REMEMBER COUNTERFACTUAL ANALYSIS =====")
    print(summary.to_string(index=False))

    print("\n===== GLOBAL SUMMARY =====")
    fresh_win = full["oracle_action_2way"].eq("fresh")

    global_summary = {
        "n_windows": len(full),
        "n_positive_windows": int(full["label"].sum()),
        "fresh_oracle_fraction": float(fresh_win.mean()),
        "fresh_oracle_fraction_positive": float(
            fresh_win[full["label"] == 1].mean()
        ),
        "fresh_oracle_fraction_negative": float(
            fresh_win[full["label"] == 0].mean()
        ),
        "mean_fresh_regret": float(full["fresh_regret_2way"].mean()),
        "mean_remember_regret": float(
            full["remember_regret_2way"].mean()
        ),
    }

    for key, value in global_summary.items():
        print(f"{key}: {value}")

    print("\n===== LARGEST FRESH-ADVANTAGE WINDOWS =====")
    cols = [
        "patient",
        "recording",
        "window_start_sec",
        "window_end_sec",
        "label",
        "p_fresh",
        "p_remember",
        "loss_fresh",
        "loss_remember",
        "loss_gap_fresh_minus_remember",
    ]

    print(
        full.sort_values(
            "loss_gap_fresh_minus_remember",
            ascending=True,
        )[cols]
        .head(20)
        .to_string(index=False)
    )

    print("\n===== LARGEST REMEMBER-ADVANTAGE WINDOWS =====")
    print(
        full.sort_values(
            "loss_gap_fresh_minus_remember",
            ascending=False,
        )[cols]
        .head(20)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved results under: {OUT_DIR}")


if __name__ == "__main__":
    main()
