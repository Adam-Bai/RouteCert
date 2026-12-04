from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

V42_RUN_DIR = (
    ROOT
    / "results"
    / "shared_rr_v4_2_origin_event_batch"
    / "seed_20260701"
)

V42_VAL_PREDICTION_PATH = (
    V42_RUN_DIR / "val_predictions.csv"
)

COMPATIBILITY_PATH = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "loo_direction_magnitude_compatibility"
    / "val_test_full_trajectory_predictions.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "v42_val_compatibility_action_alignment"
)

EPS = 1e-8


def binary_nll(
    y: np.ndarray,
    p: np.ndarray,
) -> np.ndarray:
    p = np.clip(p.astype(np.float64), EPS, 1.0 - EPS)

    return -(
        y * np.log(p)
        + (1.0 - y) * np.log(1.0 - p)
    )


def safe_auroc(
    y: np.ndarray,
    score: np.ndarray,
) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")

    return float(roc_auc_score(y, score))


def safe_auprc(
    y: np.ndarray,
    score: np.ndarray,
) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")

    return float(average_precision_score(y, score))


def safe_rank_correlation(
    x: pd.Series,
    y: pd.Series,
) -> float:
    valid = x.notna() & y.notna()

    if int(valid.sum()) < 3:
        return float("nan")

    return float(
        x.loc[valid].rank().corr(
            y.loc[valid].rank(),
            method="pearson",
        )
    )


def summarize_scope(
    frame: pd.DataFrame,
    scope: str,
    patient: str,
) -> dict:
    valid = frame[
        np.isfinite(frame["causal_compatibility"])
        & np.isfinite(frame["action_advantage_retrieve"])
    ].copy()

    if len(valid) == 0:
        return {
            "scope": scope,
            "patient": patient,
            "n_windows": 0,
        }

    retrieve_better = valid[
        "retrieve_better_oracle"
    ].to_numpy(dtype=np.int8)

    compatibility = valid[
        "causal_compatibility"
    ].to_numpy(dtype=np.float64)

    advantage = valid[
        "action_advantage_retrieve"
    ].to_numpy(dtype=np.float64)

    abs_gap = valid[
        "abs_probability_gap"
    ].to_numpy(dtype=np.float64)

    positive = valid[
        valid["label"].eq(1)
    ].copy()

    negative = valid[
        valid["label"].eq(0)
    ].copy()

    return {
        "scope": scope,
        "patient": patient,
        "n_windows": int(len(valid)),
        "n_positive": int(valid["label"].sum()),
        "n_negative": int((valid["label"] == 0).sum()),
        "retrieve_oracle_fraction": float(
            retrieve_better.mean()
        ),
        "mean_action_advantage_retrieve": float(
            advantage.mean()
        ),
        "median_action_advantage_retrieve": float(
            np.median(advantage)
        ),
        "compat_vs_action_advantage_spearman": (
            safe_rank_correlation(
                valid["causal_compatibility"],
                valid["action_advantage_retrieve"],
            )
        ),
        "compat_predicts_retrieve_better_auroc": safe_auroc(
            retrieve_better,
            compatibility,
        ),
        "compat_predicts_retrieve_better_auprc": safe_auprc(
            retrieve_better,
            compatibility,
        ),
        "mean_abs_probability_gap": float(abs_gap.mean()),
        "median_abs_probability_gap": float(
            np.median(abs_gap)
        ),
        "p95_abs_probability_gap": float(
            np.quantile(abs_gap, 0.95)
        ),
        "positive_n": int(len(positive)),
        "positive_retrieve_oracle_fraction": (
            float(
                positive["retrieve_better_oracle"].mean()
            )
            if len(positive)
            else float("nan")
        ),
        "positive_mean_action_advantage_retrieve": (
            float(
                positive[
                    "action_advantage_retrieve"
                ].mean()
            )
            if len(positive)
            else float("nan")
        ),
        "positive_compat_vs_advantage_spearman": (
            safe_rank_correlation(
                positive["causal_compatibility"],
                positive["action_advantage_retrieve"],
            )
            if len(positive) >= 3
            else float("nan")
        ),
        "negative_n": int(len(negative)),
        "negative_retrieve_oracle_fraction": (
            float(
                negative["retrieve_better_oracle"].mean()
            )
            if len(negative)
            else float("nan")
        ),
    }


def make_quintiles(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    work = frame[
        np.isfinite(frame["causal_compatibility"])
        & np.isfinite(frame["action_advantage_retrieve"])
    ].copy()

    if len(work) < 10:
        return pd.DataFrame()

    try:
        work["compatibility_quintile"] = pd.qcut(
            work["causal_compatibility"],
            q=5,
            duplicates="drop",
        )
    except ValueError:
        return pd.DataFrame()

    return (
        work.groupby(
            "compatibility_quintile",
            observed=False,
        )
        .agg(
            n_windows=("label", "size"),
            positive_rate=("label", "mean"),
            mean_compatibility=(
                "causal_compatibility",
                "mean",
            ),
            mean_retrieve_advantage=(
                "action_advantage_retrieve",
                "mean",
            ),
            median_retrieve_advantage=(
                "action_advantage_retrieve",
                "median",
            ),
            retrieve_oracle_fraction=(
                "retrieve_better_oracle",
                "mean",
            ),
            mean_abs_probability_gap=(
                "abs_probability_gap",
                "mean",
            ),
        )
        .reset_index()
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in [
        V42_VAL_PREDICTION_PATH,
        COMPATIBILITY_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing: {path}")

    v42 = pd.read_csv(V42_VAL_PREDICTION_PATH)

    compat = pd.read_csv(COMPATIBILITY_PATH)

    compat = compat[
        compat["split"].eq("val")
    ].copy()

    keys = [
        "patient",
        "recording",
        "window_index",
    ]

    for name, frame in [
        ("V4.2 validation predictions", v42),
        ("causal compatibility predictions", compat),
    ]:
        duplicated = frame.duplicated(keys).sum()

        if duplicated:
            raise RuntimeError(
                f"{name} has {duplicated} duplicated merge keys."
            )

    needed_v42 = set(
        keys + ["label", "p_reset", "p_retrieve"]
    )

    needed_compat = set(
        keys + ["causal_compatibility"]
    )

    missing_v42 = needed_v42.difference(v42.columns)
    missing_compat = needed_compat.difference(compat.columns)

    if missing_v42:
        raise RuntimeError(
            f"Missing V4.2 columns: {sorted(missing_v42)}"
        )

    if missing_compat:
        raise RuntimeError(
            f"Missing compatibility columns: "
            f"{sorted(missing_compat)}"
        )

    merged = v42.merge(
        compat[
            keys
            + [
                "causal_compatibility",
                "causal_innovation_magnitude",
                "causal_magnitude_ratio",
                "causal_compat_x_magnitude",
            ]
        ],
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(v42):
        missing = len(v42) - len(merged)

        raise RuntimeError(
            "Compatibility merge did not preserve every V4.2 "
            f"validation prediction. Missing rows: {missing}"
        )

    y = merged["label"].to_numpy(dtype=np.float64)

    reset_loss = binary_nll(
        y,
        merged["p_reset"].to_numpy(dtype=np.float64),
    )

    retrieve_loss = binary_nll(
        y,
        merged["p_retrieve"].to_numpy(dtype=np.float64),
    )

    # Positive means Retrieve has smaller loss than Reset.
    merged["action_advantage_retrieve"] = (
        reset_loss - retrieve_loss
    )

    merged["retrieve_better_oracle"] = (
        merged["action_advantage_retrieve"] > 0.0
    ).astype(np.int8)

    merged["abs_probability_gap"] = np.abs(
        merged["p_retrieve"]
        - merged["p_reset"]
    )

    merged["branch_prediction_agreement"] = (
        (
            merged["p_retrieve"] >= 0.5
        )
        == (
            merged["p_reset"] >= 0.5
        )
    ).astype(np.int8)

    merged.to_csv(
        OUT_DIR / "v42_val_action_alignment_windows.csv",
        index=False,
    )

    summary_rows = []

    summary_rows.append(
        summarize_scope(
            merged,
            scope="all_validation_patients",
            patient="ALL",
        )
    )

    for patient, patient_frame in merged.groupby(
        "patient",
        sort=True,
    ):
        summary_rows.append(
            summarize_scope(
                patient_frame,
                scope="patient_validation",
                patient=str(patient),
            )
        )

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUT_DIR / "v42_val_action_alignment_summary.csv",
        index=False,
    )

    quintile_frames = []

    global_quintiles = make_quintiles(merged)

    if len(global_quintiles):
        global_quintiles.insert(
            0,
            "scope",
            "all_validation_patients",
        )

        global_quintiles.insert(1, "patient", "ALL")

        quintile_frames.append(global_quintiles)

    for patient, patient_frame in merged.groupby(
        "patient",
        sort=True,
    ):
        patient_quintiles = make_quintiles(patient_frame)

        if len(patient_quintiles):
            patient_quintiles.insert(
                0,
                "scope",
                "patient_validation",
            )

            patient_quintiles.insert(
                1,
                "patient",
                str(patient),
            )

            quintile_frames.append(patient_quintiles)

    quintiles = (
        pd.concat(quintile_frames, ignore_index=True)
        if quintile_frames
        else pd.DataFrame()
    )

    quintiles.to_csv(
        OUT_DIR / "v42_val_compatibility_quintiles.csv",
        index=False,
    )

    print("\n===== V4.2 VALIDATION ACTION ALIGNMENT =====")
    print(
        summary[
            [
                "scope",
                "patient",
                "n_windows",
                "n_positive",
                "retrieve_oracle_fraction",
                "mean_action_advantage_retrieve",
                "compat_vs_action_advantage_spearman",
                "compat_predicts_retrieve_better_auroc",
                "compat_predicts_retrieve_better_auprc",
                "mean_abs_probability_gap",
                "p95_abs_probability_gap",
                "positive_retrieve_oracle_fraction",
                "positive_mean_action_advantage_retrieve",
                "positive_compat_vs_advantage_spearman",
            ]
        ].to_string(index=False)
    )

    print("\n===== GLOBAL COMPATIBILITY QUINTILES =====")

    global_q = quintiles[
        quintiles["scope"].eq(
            "all_validation_patients"
        )
    ]

    if len(global_q):
        print(global_q.to_string(index=False))
    else:
        print("[No usable compatibility quintiles]")

    print(
        "\n[OK] Saved: "
        f"{OUT_DIR / 'v42_val_action_alignment_windows.csv'}"
    )

    print(
        "[OK] Saved: "
        f"{OUT_DIR / 'v42_val_action_alignment_summary.csv'}"
    )

    print(
        "[OK] Saved: "
        f"{OUT_DIR / 'v42_val_compatibility_quintiles.csv'}"
    )


if __name__ == "__main__":
    main()
