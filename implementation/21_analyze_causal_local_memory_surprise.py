from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT
    / "results"
    / "post_inference_memory_defects_v1"
    / "window_level_post_inference_diagnostics.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "causal_local_memory_surprise_v1"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

# 2 seconds/window × 60 windows = 120 seconds history.
LOOKBACK_WINDOWS = 60
MIN_HISTORY_WINDOWS = 30
MAD_SCALE = 1.4826
EPS = 1e-8
CLIP_Z = 12.0

BASE_SIGNALS = [
    "post_memory_commutator",
    "memory_transport_mismatch",
    "post_inference_innovation",
    "retrieve_state_velocity",
]


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)

    if mask.sum() < 5:
        return float("nan")

    if np.std(x[mask]) < EPS or np.std(y[mask]) < EPS:
        return float("nan")

    return float(spearmanr(x[mask], y[mask]).statistic)


def safe_auroc(y: np.ndarray, score: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(score)
    y = y[mask]
    score = score[mask]

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(roc_auc_score(y, score))


def safe_auprc(y: np.ndarray, score: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(score)
    y = y[mask]
    score = score[mask]

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(average_precision_score(y, score))


def rolling_mad(values: np.ndarray) -> float:
    median = np.median(values)
    return float(np.median(np.abs(values - median)))


def causal_robust_zscore(series: pd.Series) -> pd.DataFrame:
    """
    Causal local normalization:
      baseline at t uses only windows [t-W, ..., t-1].

    The result is intentionally undefined until there are enough
    historical windows in the same contiguous sequence.
    """
    history = series.shift(1)

    median = history.rolling(
        window=LOOKBACK_WINDOWS,
        min_periods=MIN_HISTORY_WINDOWS,
    ).median()

    mad = history.rolling(
        window=LOOKBACK_WINDOWS,
        min_periods=MIN_HISTORY_WINDOWS,
    ).apply(
        rolling_mad,
        raw=True,
    )

    robust_scale = MAD_SCALE * mad

    z = (series - median) / robust_scale.clip(lower=EPS)
    z = z.clip(lower=-CLIP_Z, upper=CLIP_Z)

    return pd.DataFrame(
        {
            "causal_median": median,
            "causal_mad": mad,
            "causal_robust_z": z,
        },
        index=series.index,
    )


def summarize(
    frame: pd.DataFrame,
    score_column: str,
    scope: str,
) -> dict[str, object]:
    score = frame[score_column].to_numpy(dtype=np.float64)
    target = frame["reset_oracle"].to_numpy(dtype=np.int8)
    regret = frame["retrieve_regret_rr"].to_numpy(dtype=np.float64)

    reset_mask = frame["reset_oracle"].eq(1)
    retrieve_mask = frame["reset_oracle"].eq(0)

    return {
        "scope": scope,
        "score": score_column,
        "n": int(len(frame)),
        "reset_rate": float(target.mean()),
        "spearman_with_retrieve_regret": safe_spearman(
            score,
            regret,
        ),
        "auroc_reset_oracle": safe_auroc(target, score),
        "auprc_reset_oracle": safe_auprc(target, score),
        "mean_score_reset": float(
            frame.loc[reset_mask, score_column].mean()
        ),
        "mean_score_retrieve": float(
            frame.loc[retrieve_mask, score_column].mean()
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing: {INPUT_PATH}")

    frame = pd.read_csv(INPUT_PATH).copy()

    required = {
        "patient",
        "recording",
        "sequence_id",
        "window_index",
        "label",
        "oracle_action_rr",
        "retrieve_regret_rr",
        "valid_transition",
        *BASE_SIGNALS,
    }

    missing = required - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"Input missing required columns: {sorted(missing)}"
        )

    frame = frame[frame["valid_transition"].astype(bool)].copy()

    frame["reset_oracle"] = (
        frame["oracle_action_rr"] == "reset"
    ).astype(np.int8)

    frame = frame.sort_values(
        [
            "patient",
            "recording",
            "sequence_id",
            "window_index",
        ]
    ).reset_index(drop=True)

    # The transport-specific incremental quantity:
    # positive means local transport explains H_t better than simply
    # retaining H_{t-1} without transport.
    frame["transport_explanation_gain"] = (
        frame["retrieve_state_velocity"]
        - frame["memory_transport_mismatch"]
    )

    analysis_signals = BASE_SIGNALS + [
        "transport_explanation_gain",
    ]

    causal_parts = []

    for _, sequence in frame.groupby(
        ["patient", "recording", "sequence_id"],
        sort=False,
    ):
        sequence = sequence.copy()

        for signal in analysis_signals:
            local = causal_robust_zscore(sequence[signal])

            sequence[f"{signal}_causal_median"] = (
                local["causal_median"]
            )

            sequence[f"{signal}_causal_mad"] = (
                local["causal_mad"]
            )

            sequence[f"{signal}_causal_z"] = (
                local["causal_robust_z"]
            )

        causal_parts.append(sequence)

    result = pd.concat(causal_parts, ignore_index=True)

    valid_local = result[
        result["memory_transport_mismatch_causal_z"].notna()
    ].copy()

    result.to_csv(
        OUT_DIR / "window_level_causal_local_surprise.csv",
        index=False,
    )

    rows = []

    for signal in analysis_signals:
        z_col = f"{signal}_causal_z"

        rows.append(
            summarize(
                valid_local,
                z_col,
                "global_causal_local",
            )
        )

        for patient in PATIENTS:
            patient_frame = valid_local[
                valid_local["patient"] == patient
            ]

            if len(patient_frame) == 0:
                continue

            rows.append(
                summarize(
                    patient_frame,
                    z_col,
                    f"patient_{patient}",
                )
            )

        for label_value, label_name in [
            (0, "negative"),
            (1, "positive"),
        ]:
            sub = valid_local[
                valid_local["label"] == label_value
            ]

            if len(sub) > 0:
                rows.append(
                    summarize(
                        sub,
                        z_col,
                        f"label_{label_name}",
                    )
                )

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUT_DIR / "causal_local_surprise_summary.csv",
        index=False,
    )

    recording_rows = []

    for (patient, recording), group in valid_local.groupby(
        ["patient", "recording"],
        sort=True,
    ):
        for signal in analysis_signals:
            z_col = f"{signal}_causal_z"

            recording_rows.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "signal": signal,
                    "n": int(len(group)),
                    "n_positive_windows": int(group["label"].sum()),
                    "reset_oracle_fraction": float(
                        group["reset_oracle"].mean()
                    ),
                    "spearman_with_retrieve_regret": safe_spearman(
                        group[z_col].to_numpy(dtype=np.float64),
                        group[
                            "retrieve_regret_rr"
                        ].to_numpy(dtype=np.float64),
                    ),
                    "auroc_reset_oracle": safe_auroc(
                        group["reset_oracle"].to_numpy(dtype=np.int8),
                        group[z_col].to_numpy(dtype=np.float64),
                    ),
                    "auprc_reset_oracle": safe_auprc(
                        group["reset_oracle"].to_numpy(dtype=np.int8),
                        group[z_col].to_numpy(dtype=np.float64),
                    ),
                    "mean_score_reset": float(
                        group.loc[
                            group["reset_oracle"] == 1,
                            z_col,
                        ].mean()
                    ),
                    "mean_score_retrieve": float(
                        group.loc[
                            group["reset_oracle"] == 0,
                            z_col,
                        ].mean()
                    ),
                }
            )

    recording_summary = pd.DataFrame(recording_rows)

    recording_summary.to_csv(
        OUT_DIR / "recording_causal_local_surprise_summary.csv",
        index=False,
    )

    print("\n===== CAUSAL LOCAL MEMORY-SURPRISE AUDIT =====")
    print(
        f"All valid transitions: {len(frame)} | "
        f"transitions with >= {MIN_HISTORY_WINDOWS} historical windows: "
        f"{len(valid_local)}"
    )

    print(
        "Reset-favorable fraction in locally evaluable windows: "
        f"{valid_local['reset_oracle'].mean():.6f}"
    )

    print("\n===== GLOBAL CAUSAL-LOCAL COMPARISON =====")
    print(
        summary[
            summary["scope"] == "global_causal_local"
        ][
            [
                "score",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_score_reset",
                "mean_score_retrieve",
            ]
        ].to_string(index=False)
    )

    print("\n===== PATIENT-LEVEL: POST-INFERENCE INNOVATION =====")
    print(
        summary[
            (summary["score"] == "post_inference_innovation_causal_z")
            & summary["scope"].str.startswith("patient_")
        ][
            [
                "scope",
                "n",
                "reset_rate",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_score_reset",
                "mean_score_retrieve",
            ]
        ].to_string(index=False)
    )

    print("\n===== PATIENT-LEVEL: TRANSPORT EXPLANATION GAIN =====")
    print(
        summary[
            (summary["score"] == "transport_explanation_gain_causal_z")
            & summary["scope"].str.startswith("patient_")
        ][
            [
                "scope",
                "n",
                "reset_rate",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_score_reset",
                "mean_score_retrieve",
            ]
        ].to_string(index=False)
    )

    print(
        "\n===== TOP RECORDINGS: CAUSAL POST-INFERENCE "
        "INNOVATION / RETRIEVE REGRET ====="
    )

    print(
        recording_summary[
            recording_summary["signal"]
            == "post_inference_innovation"
        ]
        .sort_values(
            "spearman_with_retrieve_regret",
            ascending=False,
        )[
            [
                "patient",
                "recording",
                "n_positive_windows",
                "reset_oracle_fraction",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_score_reset",
                "mean_score_retrieve",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved outputs under: {OUT_DIR}")


if __name__ == "__main__":
    main()
