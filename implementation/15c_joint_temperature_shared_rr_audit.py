from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, log_loss


ROOT = Path(__file__).resolve().parents[1]

INPUT_ROOT = ROOT / "results" / "shared_retrieve_reset_v1"
OUT_DIR = (
    ROOT
    / "results"
    / "shared_rr_counterfactual_v1"
    / "joint_temperature_audit"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]
SEED = 20260622
EPS = 1e-6

T_MIN = 0.25
T_MAX = 4.0


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def apply_temperature(p: np.ndarray, temperature: float) -> np.ndarray:
    return sigmoid(logit(p) / temperature)


def binary_nll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def fit_joint_temperature(
    y: np.ndarray,
    p_reset: np.ndarray,
    p_retrieve: np.ndarray,
) -> float:
    """
    Fit one shared temperature across both action paths.

    This alters global confidence but does not allow the two actions to
    acquire separate probability scales.
    """

    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))

        p_reset_cal = apply_temperature(p_reset, temperature)
        p_retrieve_cal = apply_temperature(p_retrieve, temperature)

        loss_reset = log_loss(y, p_reset_cal, labels=[0, 1])
        loss_retrieve = log_loss(y, p_retrieve_cal, labels=[0, 1])

        return float(0.5 * (loss_reset + loss_retrieve))

    result = minimize_scalar(
        objective,
        bounds=(np.log(T_MIN), np.log(T_MAX)),
        method="bounded",
        options={"xatol": 1e-5},
    )

    return float(np.exp(result.x))


def oracle_summary(frame: pd.DataFrame, suffix: str) -> dict[str, float]:
    reset_col = f"loss_reset{suffix}"
    retrieve_col = f"loss_retrieve{suffix}"

    reset_oracle = frame[reset_col] < frame[retrieve_col]
    positive = frame["label"] == 1
    negative = frame["label"] == 0

    oracle_loss = np.minimum(frame[reset_col], frame[retrieve_col])

    return {
        f"reset_oracle_fraction{suffix}": float(reset_oracle.mean()),
        f"reset_oracle_fraction_positive{suffix}": float(
            reset_oracle[positive].mean()
        ),
        f"reset_oracle_fraction_negative{suffix}": float(
            reset_oracle[negative].mean()
        ),
        f"mean_reset_regret{suffix}": float(
            (frame[reset_col] - oracle_loss).mean()
        ),
        f"mean_retrieve_regret{suffix}": float(
            (frame[retrieve_col] - oracle_loss).mean()
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    patient_rows = []
    full_test = []

    for patient in PATIENTS:
        patient_dir = INPUT_ROOT / patient / f"seed_{SEED}"

        val_path = patient_dir / "val_predictions.csv"
        test_path = patient_dir / "test_predictions.csv"

        if not val_path.exists() or not test_path.exists():
            raise FileNotFoundError(
                f"Missing predictions for {patient}: {patient_dir}"
            )

        val = pd.read_csv(val_path)
        test = pd.read_csv(test_path).copy()

        y_val = val["label"].to_numpy(dtype=np.int64)
        y_test = test["label"].to_numpy(dtype=np.int64)

        joint_t = fit_joint_temperature(
            y=y_val,
            p_reset=val["p_reset"].to_numpy(dtype=np.float64),
            p_retrieve=val["p_retrieve"].to_numpy(dtype=np.float64),
        )

        for action in ["reset", "retrieve"]:
            p_raw = test[f"p_{action}"].to_numpy(dtype=np.float64)

            test[f"p_{action}_jointcal"] = apply_temperature(
                p_raw,
                joint_t,
            )

            test[f"loss_{action}_raw"] = binary_nll(
                y_test.astype(np.float64),
                p_raw,
            )

            test[f"loss_{action}_jointcal"] = binary_nll(
                y_test.astype(np.float64),
                test[f"p_{action}_jointcal"].to_numpy(
                    dtype=np.float64
                ),
            )

        test["oracle_action_raw"] = np.where(
            test["loss_reset_raw"] < test["loss_retrieve_raw"],
            "reset",
            "retrieve",
        )

        test["oracle_action_jointcal"] = np.where(
            test["loss_reset_jointcal"]
            < test["loss_retrieve_jointcal"],
            "reset",
            "retrieve",
        )

        raw = oracle_summary(test, "_raw")
        jointcal = oracle_summary(test, "_jointcal")

        row = {
            "patient": patient,
            "joint_temperature": joint_t,
            "joint_temperature_at_lower_bound": bool(
                abs(joint_t - T_MIN) < 1e-3
            ),
            "joint_temperature_at_upper_bound": bool(
                abs(joint_t - T_MAX) < 1e-3
            ),
            "val_brier_reset_raw": brier_score_loss(
                y_val,
                val["p_reset"],
            ),
            "val_brier_reset_jointcal": brier_score_loss(
                y_val,
                apply_temperature(
                    val["p_reset"].to_numpy(dtype=np.float64),
                    joint_t,
                ),
            ),
            "val_brier_retrieve_raw": brier_score_loss(
                y_val,
                val["p_retrieve"],
            ),
            "val_brier_retrieve_jointcal": brier_score_loss(
                y_val,
                apply_temperature(
                    val["p_retrieve"].to_numpy(dtype=np.float64),
                    joint_t,
                ),
            ),
            "n_test_windows": len(test),
            "n_positive_windows": int(test["label"].sum()),
        }

        row.update(raw)
        row.update(jointcal)

        patient_rows.append(row)
        full_test.append(test)

    test_df = pd.concat(full_test, ignore_index=True)
    summary = pd.DataFrame(patient_rows)

    test_df.to_csv(
        OUT_DIR / "test_window_shared_rr_joint_temperature.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "patient_joint_temperature_summary.csv",
        index=False,
    )

    recording_rows = []

    for (patient, recording, recording_index), group in test_df.groupby(
        ["patient", "recording", "recording_index"],
        sort=True,
    ):
        positive = group["label"] == 1

        recording_rows.append(
            {
                "patient": patient,
                "recording": recording,
                "recording_index": recording_index,
                "n_windows": len(group),
                "n_positive_windows": int(positive.sum()),
                "reset_oracle_fraction_raw": float(
                    group["oracle_action_raw"].eq("reset").mean()
                ),
                "reset_oracle_fraction_jointcal": float(
                    group["oracle_action_jointcal"].eq("reset").mean()
                ),
                "reset_oracle_fraction_positive_raw": float(
                    group.loc[positive, "oracle_action_raw"]
                    .eq("reset")
                    .mean()
                )
                if positive.any()
                else np.nan,
                "reset_oracle_fraction_positive_jointcal": float(
                    group.loc[positive, "oracle_action_jointcal"]
                    .eq("reset")
                    .mean()
                )
                if positive.any()
                else np.nan,
                "mean_retrieve_regret_raw": float(
                    np.maximum(
                        group["loss_retrieve_raw"]
                        - np.minimum(
                            group["loss_reset_raw"],
                            group["loss_retrieve_raw"],
                        ),
                        0.0,
                    ).mean()
                ),
                "mean_retrieve_regret_jointcal": float(
                    np.maximum(
                        group["loss_retrieve_jointcal"]
                        - np.minimum(
                            group["loss_reset_jointcal"],
                            group["loss_retrieve_jointcal"],
                        ),
                        0.0,
                    ).mean()
                ),
            }
        )

    recording_summary = pd.DataFrame(recording_rows).sort_values(
        "mean_retrieve_regret_jointcal",
        ascending=False,
    )

    recording_summary.to_csv(
        OUT_DIR / "recording_joint_temperature_summary.csv",
        index=False,
    )

    print("\n===== JOINT-TEMPERATURE SHARED R--R AUDIT =====")
    print(
        summary[
            [
                "patient",
                "joint_temperature",
                "reset_oracle_fraction_raw",
                "reset_oracle_fraction_jointcal",
                "reset_oracle_fraction_positive_raw",
                "reset_oracle_fraction_positive_jointcal",
                "mean_retrieve_regret_raw",
                "mean_retrieve_regret_jointcal",
            ]
        ].to_string(index=False)
    )

    print("\n===== GLOBAL RAW VS JOINT-TEMPERATURE ORACLE =====")

    for label, reset_col, loss_reset_col, loss_retrieve_col in [
        (
            "raw",
            "oracle_action_raw",
            "loss_reset_raw",
            "loss_retrieve_raw",
        ),
        (
            "jointcal",
            "oracle_action_jointcal",
            "loss_reset_jointcal",
            "loss_retrieve_jointcal",
        ),
    ]:
        reset = test_df[reset_col].eq("reset")
        positive = test_df["label"].eq(1)
        negative = test_df["label"].eq(0)

        oracle_loss = np.minimum(
            test_df[loss_reset_col],
            test_df[loss_retrieve_col],
        )

        print(f"\n[{label}]")
        print(f"reset_fraction: {float(reset.mean()):.6f}")
        print(
            "reset_fraction_positive: "
            f"{float(reset[positive].mean()):.6f}"
        )
        print(
            "reset_fraction_negative: "
            f"{float(reset[negative].mean()):.6f}"
        )
        print(
            "mean_retrieve_regret: "
            f"{float((test_df[loss_retrieve_col] - oracle_loss).mean()):.6f}"
        )

    print("\n===== TOP JOINT-CAL RETRIEVE-FAILURE RECORDINGS =====")
    print(
        recording_summary[
            [
                "patient",
                "recording",
                "n_positive_windows",
                "reset_oracle_fraction_jointcal",
                "reset_oracle_fraction_positive_jointcal",
                "mean_retrieve_regret_jointcal",
            ]
        ]
        .head(12)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved audit under: {OUT_DIR}")


if __name__ == "__main__":
    main()
