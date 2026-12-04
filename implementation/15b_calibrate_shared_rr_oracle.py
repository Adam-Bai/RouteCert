from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, log_loss


ROOT = Path(__file__).resolve().parents[1]

INPUT_ROOT = (
    ROOT
    / "results"
    / "shared_retrieve_reset_v1"
)

OUT_DIR = (
    ROOT
    / "results"
    / "shared_rr_counterfactual_v1"
    / "temperature_calibrated"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]
SEED = 20260622
EPS = 1e-6


def logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(probability, EPS, 1.0 - EPS)
    return np.log(probability / (1.0 - probability))


def sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-value))


def temperature_scale(probability: np.ndarray, temperature: float) -> np.ndarray:
    return sigmoid(logit(probability) / temperature)


def fit_temperature(
    y: np.ndarray,
    probability: np.ndarray,
) -> float:
    """
    Fit one positive scalar temperature on validation data only.

    A bounded scalar avoids unstable calibration with the small validation
    event count. T=1 means no change.
    """
    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        calibrated = temperature_scale(probability, temperature)

        return float(
            log_loss(
                y,
                calibrated,
                labels=[0, 1],
            )
        )

    result = minimize_scalar(
        objective,
        bounds=(np.log(0.25), np.log(4.0)),
        method="bounded",
        options={"xatol": 1e-5},
    )

    return float(np.exp(result.x))


def binary_nll(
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
    test_rows = []

    for patient in PATIENTS:
        root = INPUT_ROOT / patient / f"seed_{SEED}"

        val_path = root / "val_predictions.csv"
        test_path = root / "test_predictions.csv"

        if not val_path.exists() or not test_path.exists():
            raise FileNotFoundError(
                f"Missing predictions for {patient}: {root}"
            )

        val = pd.read_csv(val_path)
        test = pd.read_csv(test_path)

        y_val = val["label"].to_numpy(dtype=np.int64)
        y_test = test["label"].to_numpy(dtype=np.int64)

        t_reset = fit_temperature(
            y_val,
            val["p_reset"].to_numpy(dtype=np.float64),
        )

        t_retrieve = fit_temperature(
            y_val,
            val["p_retrieve"].to_numpy(dtype=np.float64),
        )

        test = test.copy()

        test["p_reset_cal"] = temperature_scale(
            test["p_reset"].to_numpy(dtype=np.float64),
            t_reset,
        )

        test["p_retrieve_cal"] = temperature_scale(
            test["p_retrieve"].to_numpy(dtype=np.float64),
            t_retrieve,
        )

        test["loss_reset_cal"] = binary_nll(
            y_test.astype(np.float64),
            test["p_reset_cal"].to_numpy(dtype=np.float64),
        )

        test["loss_retrieve_cal"] = binary_nll(
            y_test.astype(np.float64),
            test["p_retrieve_cal"].to_numpy(dtype=np.float64),
        )

        test["loss_gap_reset_minus_retrieve_cal"] = (
            test["loss_reset_cal"] - test["loss_retrieve_cal"]
        )

        test["oracle_action_rr_cal"] = np.where(
            test["loss_reset_cal"] < test["loss_retrieve_cal"],
            "reset",
            "retrieve",
        )

        test["oracle_loss_rr_cal"] = np.minimum(
            test["loss_reset_cal"],
            test["loss_retrieve_cal"],
        )

        test["reset_regret_rr_cal"] = (
            test["loss_reset_cal"] - test["oracle_loss_rr_cal"]
        )

        test["retrieve_regret_rr_cal"] = (
            test["loss_retrieve_cal"] - test["oracle_loss_rr_cal"]
        )

        reset_oracle = test["oracle_action_rr_cal"].eq("reset")
        positive = test["label"].eq(1)
        negative = test["label"].eq(0)

        patient_rows.append(
            {
                "patient": patient,
                "temperature_reset": t_reset,
                "temperature_retrieve": t_retrieve,
                "val_reset_brier_raw": brier_score_loss(
                    y_val,
                    val["p_reset"],
                ),
                "val_reset_brier_cal": brier_score_loss(
                    y_val,
                    temperature_scale(
                        val["p_reset"].to_numpy(dtype=np.float64),
                        t_reset,
                    ),
                ),
                "val_retrieve_brier_raw": brier_score_loss(
                    y_val,
                    val["p_retrieve"],
                ),
                "val_retrieve_brier_cal": brier_score_loss(
                    y_val,
                    temperature_scale(
                        val["p_retrieve"].to_numpy(dtype=np.float64),
                        t_retrieve,
                    ),
                ),
                "n_test_windows": len(test),
                "n_positive_windows": int(positive.sum()),
                "reset_oracle_fraction_cal": float(reset_oracle.mean()),
                "reset_oracle_fraction_positive_cal": float(
                    reset_oracle[positive].mean()
                ),
                "reset_oracle_fraction_negative_cal": float(
                    reset_oracle[negative].mean()
                ),
                "mean_reset_regret_cal": float(
                    test["reset_regret_rr_cal"].mean()
                ),
                "mean_retrieve_regret_cal": float(
                    test["retrieve_regret_rr_cal"].mean()
                ),
                "mean_loss_reset_cal": float(
                    test["loss_reset_cal"].mean()
                ),
                "mean_loss_retrieve_cal": float(
                    test["loss_retrieve_cal"].mean()
                ),
            }
        )

        test_rows.append(test)

    full = pd.concat(test_rows, ignore_index=True)
    summary = pd.DataFrame(patient_rows)

    full.to_csv(
        OUT_DIR / "test_window_shared_rr_temperature_calibrated.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "patient_temperature_calibrated_summary.csv",
        index=False,
    )

    recording_summary = (
        full.groupby(
            ["patient", "recording", "recording_index"],
            as_index=False,
        )
        .agg(
            n_windows=("label", "size"),
            n_positive_windows=("label", "sum"),
            reset_oracle_fraction_cal=(
                "oracle_action_rr_cal",
                lambda x: float((x == "reset").mean()),
            ),
            mean_reset_regret_cal=(
                "reset_regret_rr_cal",
                "mean",
            ),
            mean_retrieve_regret_cal=(
                "retrieve_regret_rr_cal",
                "mean",
            ),
            max_retrieve_regret_cal=(
                "retrieve_regret_rr_cal",
                "max",
            ),
        )
    )

    positive_summary = (
        full[full["label"] == 1]
        .groupby(
            ["patient", "recording", "recording_index"],
            as_index=False,
        )
        .agg(
            reset_oracle_fraction_positive_cal=(
                "oracle_action_rr_cal",
                lambda x: float((x == "reset").mean()),
            ),
        )
    )

    recording_summary = recording_summary.merge(
        positive_summary,
        on=["patient", "recording", "recording_index"],
        how="left",
    )

    recording_summary = recording_summary.sort_values(
        [
            "mean_retrieve_regret_cal",
            "reset_oracle_fraction_positive_cal",
            "max_retrieve_regret_cal",
        ],
        ascending=False,
    ).reset_index(drop=True)

    recording_summary.to_csv(
        OUT_DIR / "recording_temperature_calibrated_summary.csv",
        index=False,
    )

    print("\n===== TEMPERATURE-CALIBRATED SHARED R--R ORACLE =====")
    print(summary.to_string(index=False))

    reset_oracle = full["oracle_action_rr_cal"].eq("reset")
    positive = full["label"].eq(1)
    negative = full["label"].eq(0)

    print("\n===== GLOBAL CALIBRATED SUMMARY =====")
    print(f"n_windows: {len(full)}")
    print(f"n_positive_windows: {int(positive.sum())}")
    print(
        "reset_oracle_fraction_cal: "
        f"{float(reset_oracle.mean()):.6f}"
    )
    print(
        "reset_oracle_fraction_positive_cal: "
        f"{float(reset_oracle[positive].mean()):.6f}"
    )
    print(
        "reset_oracle_fraction_negative_cal: "
        f"{float(reset_oracle[negative].mean()):.6f}"
    )
    print(
        "mean_reset_regret_cal: "
        f"{float(full['reset_regret_rr_cal'].mean()):.6f}"
    )
    print(
        "mean_retrieve_regret_cal: "
        f"{float(full['retrieve_regret_rr_cal'].mean()):.6f}"
    )

    print("\n===== TOP CALIBRATED RETRIEVE-FAILURE RECORDINGS =====")
    print(
        recording_summary[
            [
                "patient",
                "recording",
                "n_positive_windows",
                "reset_oracle_fraction_cal",
                "reset_oracle_fraction_positive_cal",
                "mean_retrieve_regret_cal",
                "max_retrieve_regret_cal",
            ]
        ]
        .head(12)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved calibrated oracle analysis under: {OUT_DIR}")


if __name__ == "__main__":
    main()
