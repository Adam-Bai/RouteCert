from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

PREDICTION_PATH = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "loo_direction_magnitude_compatibility"
    / "val_test_full_trajectory_predictions.csv"
)

LOCAL_METRIC_PATH = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "loo_direction_magnitude_compatibility"
    / "loo_direction_magnitude_metrics.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "loo_direction_magnitude_compatibility"
)


def safe_auroc(y: np.ndarray, score: np.ndarray) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")

    return float(roc_auc_score(y, score))


def safe_auprc(y: np.ndarray, score: np.ndarray) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")

    return float(average_precision_score(y, score))


def summarize(
    frame: pd.DataFrame,
    score_name: str,
) -> dict:
    valid = frame[
        np.isfinite(frame[score_name])
    ].copy()

    y = valid["label"].to_numpy(dtype=np.int8)
    score = valid[score_name].to_numpy(dtype=np.float64)

    pos = score[y == 1]
    neg = score[y == 0]

    return {
        "n_windows": int(len(valid)),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
        "positive_prevalence": float(y.mean()),
        "auroc": safe_auroc(y, score),
        "auprc": safe_auprc(y, score),
        "positive_mean_score": float(pos.mean()),
        "negative_mean_score": float(neg.mean()),
        "positive_minus_negative": float(pos.mean() - neg.mean()),
    }


def main() -> None:
    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(f"Missing: {PREDICTION_PATH}")

    predictions = pd.read_csv(PREDICTION_PATH)

    scores = [
        "causal_compatibility",
        "causal_compat_x_magnitude",
    ]

    rows = []

    for split in ["val", "test"]:
        split_frame = predictions[
            predictions["split"].eq(split)
            & predictions["eval_include"].astype(bool)
        ].copy()

        for patient, patient_frame in split_frame.groupby(
            "patient",
            sort=True,
        ):
            for score_name in scores:
                rows.append(
                    {
                        "split": split,
                        "patient": patient,
                        "scope": "patient_all_recordings",
                        "score_name": score_name,
                        **summarize(patient_frame, score_name),
                    }
                )

        for score_name in scores:
            rows.append(
                {
                    "split": split,
                    "patient": "ALL",
                    "scope": "global_all_patients",
                    "score_name": score_name,
                    **summarize(split_frame, score_name),
                }
            )

    aggregated = pd.DataFrame(rows)

    output_path = OUT_DIR / "aggregated_val_test_full_trajectory_metrics.csv"
    aggregated.to_csv(output_path, index=False)

    print("\n===== AGGREGATED FULL-TRAJECTORY METRICS =====")
    print(
        aggregated.sort_values(
            ["split", "scope", "patient", "score_name"]
        ).to_string(index=False)
    )

    print("\n===== TEST COMPARISON: DIRECTION VS DIRECTION × MAGNITUDE =====")
    test = aggregated[
        (aggregated["split"] == "test")
        & (aggregated["scope"] == "patient_all_recordings")
    ].copy()

    comparison = test.pivot(
        index="patient",
        columns="score_name",
        values=["auroc", "auprc", "positive_minus_negative"],
    )

    comparison.columns = [
        f"{metric}__{score}"
        for metric, score in comparison.columns
    ]

    comparison = comparison.reset_index()

    comparison["auroc_gain_direction_minus_magnitude"] = (
        comparison["auroc__causal_compatibility"]
        - comparison["auroc__causal_compat_x_magnitude"]
    )

    comparison["auprc_gain_direction_minus_magnitude"] = (
        comparison["auprc__causal_compatibility"]
        - comparison["auprc__causal_compat_x_magnitude"]
    )

    print(comparison.to_string(index=False))

    if LOCAL_METRIC_PATH.exists():
        local = pd.read_csv(LOCAL_METRIC_PATH)

        test_local = local[
            (local["split"] == "test")
            & local["scope"].eq("event_local_0_30_vs_60_600")
        ].copy()

        summary = (
            test_local.groupby("score_name", as_index=False)
            .agg(
                n_events=("recording", "size"),
                n_scored_events=(
                    "auroc",
                    lambda x: int(np.isfinite(x).sum()),
                ),
                mean_auroc=("auroc", "mean"),
                median_auroc=("auroc", "median"),
                mean_auprc=("auprc", "mean"),
                mean_margin=("positive_minus_negative", "mean"),
                n_positive_margin=(
                    "positive_minus_negative",
                    lambda x: int((x > 0).sum()),
                ),
            )
        )

        local_output = (
            OUT_DIR / "aggregated_test_event_local_summary.csv"
        )

        summary.to_csv(local_output, index=False)

        print("\n===== AGGREGATED TEST EVENT-LOCAL SUMMARY =====")
        print(summary.to_string(index=False))

        print(f"\n[OK] Saved: {local_output}")

    print(f"[OK] Saved: {output_path}")


if __name__ == "__main__":
    main()
