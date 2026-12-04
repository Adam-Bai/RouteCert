from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

DEFECT_ROOT = (
    ROOT
    / "processed"
    / "core18_transport_defects_v1"
    / "seed_20260622"
)

COUNTERFACTUAL_PATH = (
    ROOT
    / "results"
    / "shared_rr_counterfactual_v1"
    / "test_window_shared_rr_counterfactual.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "transport_defect_alignment_v1"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

SIGNALS = [
    "task_defect",
    "operator_defect",
    "innovation_residual",
    "graph_drift",
]

EPS = 1e-12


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


def load_defect_frame(patient: str, recording_stem: str) -> pd.DataFrame:
    path = DEFECT_ROOT / patient / f"{recording_stem}.npz"

    if not path.exists():
        raise FileNotFoundError(f"Missing defect file: {path}")

    with np.load(path, allow_pickle=False) as z:
        frame = pd.DataFrame(
            {
                "window_index": z["window_index"].astype(np.int32),
                "sequence_id": z["sequence_id"].astype(np.int32),
                "valid_transition": z["valid_transition"].astype(bool),
                "task_defect": z["task_defect"].astype(np.float64),
                "operator_defect": z["operator_defect"].astype(np.float64),
                "innovation_residual": z[
                    "innovation_residual"
                ].astype(np.float64),
                "graph_drift": z["graph_drift"].astype(np.float64),
                "transport_self_mass": z[
                    "transport_self_mass"
                ].astype(np.float64),
                "transport_entropy": z[
                    "transport_entropy"
                ].astype(np.float64),
            }
        )

    return frame


def within_group_rank(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame.groupby(
        ["patient", "recording", "sequence_id"],
        group_keys=False,
    )[column].rank(
        method="average",
        pct=True,
    )


def summarize_scope(
    frame: pd.DataFrame,
    scope_name: str,
) -> list[dict[str, object]]:
    rows = []

    for signal in SIGNALS:
        x = frame[signal].to_numpy(dtype=np.float64)
        reset_target = frame["reset_oracle"].to_numpy(dtype=np.int8)
        retrieve_regret = frame[
            "retrieve_regret_rr"
        ].to_numpy(dtype=np.float64)

        rows.append(
            {
                "scope": scope_name,
                "signal": signal,
                "n": int(len(frame)),
                "reset_rate": float(reset_target.mean()),
                "spearman_with_retrieve_regret": safe_spearman(
                    x,
                    retrieve_regret,
                ),
                "auroc_reset_oracle": safe_auroc(
                    reset_target,
                    x,
                ),
                "auprc_reset_oracle": safe_auprc(
                    reset_target,
                    x,
                ),
                "mean_signal_reset": float(
                    frame.loc[
                        frame["reset_oracle"] == 1,
                        signal,
                    ].mean()
                ),
                "mean_signal_retrieve": float(
                    frame.loc[
                        frame["reset_oracle"] == 0,
                        signal,
                    ].mean()
                ),
            }
        )

    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not COUNTERFACTUAL_PATH.exists():
        raise FileNotFoundError(
            f"Missing counterfactual table: {COUNTERFACTUAL_PATH}"
        )

    counterfactual = pd.read_csv(COUNTERFACTUAL_PATH).copy()

    required = {
        "patient",
        "recording",
        "window_index",
        "sequence_id",
        "label",
        "oracle_action_rr",
        "retrieve_regret_rr",
    }

    missing = required - set(counterfactual.columns)

    if missing:
        raise RuntimeError(
            f"Counterfactual table missing columns: {sorted(missing)}"
        )

    merged_parts = []

    for (patient, recording), group in counterfactual.groupby(
        ["patient", "recording"],
        sort=True,
    ):
        recording_stem = Path(str(recording)).stem

        defect = load_defect_frame(
            patient=str(patient),
            recording_stem=recording_stem,
        )

        keep = group[
            [
                "patient",
                "recording",
                "window_index",
                "sequence_id",
                "label",
                "oracle_action_rr",
                "retrieve_regret_rr",
                "loss_reset",
                "loss_retrieve",
            ]
        ].copy()

        merged = keep.merge(
            defect,
            on=["window_index", "sequence_id"],
            how="inner",
            validate="one_to_one",
        )

        if len(merged) != len(keep):
            raise RuntimeError(
                f"Alignment mismatch in {patient}/{recording}: "
                f"counterfactual={len(keep)}, merged={len(merged)}"
            )

        merged_parts.append(merged)

    frame = pd.concat(merged_parts, ignore_index=True)

    frame = frame[frame["valid_transition"]].copy()

    frame["reset_oracle"] = (
        frame["oracle_action_rr"] == "reset"
    ).astype(np.int8)

    # Ranking inside each contiguous recording sequence removes simple
    # patient/recording scale shifts and tests local temporal association.
    for signal in SIGNALS:
        frame[f"{signal}_within_sequence_rank"] = within_group_rank(
            frame,
            signal,
        )

    frame.to_csv(
        OUT_DIR / "window_level_defect_alignment.csv",
        index=False,
    )

    all_rows = []

    # Raw global relation
    all_rows.extend(
        summarize_scope(
            frame,
            "global_raw",
        )
    )

    # Local rank relation, immune to between-recording scale shifts.
    for signal in SIGNALS:
        rank_col = f"{signal}_within_sequence_rank"

        all_rows.append(
            {
                "scope": "global_within_sequence_rank",
                "signal": signal,
                "n": int(len(frame)),
                "reset_rate": float(frame["reset_oracle"].mean()),
                "spearman_with_retrieve_regret": safe_spearman(
                    frame[rank_col].to_numpy(dtype=np.float64),
                    frame["retrieve_regret_rr"].to_numpy(
                        dtype=np.float64
                    ),
                ),
                "auroc_reset_oracle": safe_auroc(
                    frame["reset_oracle"].to_numpy(dtype=np.int8),
                    frame[rank_col].to_numpy(dtype=np.float64),
                ),
                "auprc_reset_oracle": safe_auprc(
                    frame["reset_oracle"].to_numpy(dtype=np.int8),
                    frame[rank_col].to_numpy(dtype=np.float64),
                ),
                "mean_signal_reset": float(
                    frame.loc[
                        frame["reset_oracle"] == 1,
                        rank_col,
                    ].mean()
                ),
                "mean_signal_retrieve": float(
                    frame.loc[
                        frame["reset_oracle"] == 0,
                        rank_col,
                    ].mean()
                ),
            }
        )

    # Patient-level and label-conditional analysis.
    for patient in PATIENTS:
        patient_frame = frame[frame["patient"] == patient]

        all_rows.extend(
            summarize_scope(
                patient_frame,
                f"patient_{patient}",
            )
        )

        for label_value, label_name in [
            (0, "negative"),
            (1, "positive"),
        ]:
            sub = patient_frame[
                patient_frame["label"] == label_value
            ]

            if len(sub) > 0:
                all_rows.extend(
                    summarize_scope(
                        sub,
                        f"patient_{patient}_{label_name}",
                    )
                )

    summary = pd.DataFrame(all_rows)

    summary.to_csv(
        OUT_DIR / "defect_alignment_summary.csv",
        index=False,
    )

    recording_rows = []

    for (patient, recording), sub in frame.groupby(
        ["patient", "recording"],
        sort=True,
    ):
        for signal in SIGNALS:
            recording_rows.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "signal": signal,
                    "n_valid_transitions": int(len(sub)),
                    "n_positive_windows": int(sub["label"].sum()),
                    "reset_oracle_fraction": float(
                        sub["reset_oracle"].mean()
                    ),
                    "spearman_with_retrieve_regret": safe_spearman(
                        sub[signal].to_numpy(dtype=np.float64),
                        sub["retrieve_regret_rr"].to_numpy(
                            dtype=np.float64
                        ),
                    ),
                    "auroc_reset_oracle": safe_auroc(
                        sub["reset_oracle"].to_numpy(dtype=np.int8),
                        sub[signal].to_numpy(dtype=np.float64),
                    ),
                    "mean_signal_reset": float(
                        sub.loc[
                            sub["reset_oracle"] == 1,
                            signal,
                        ].mean()
                    ),
                    "mean_signal_retrieve": float(
                        sub.loc[
                            sub["reset_oracle"] == 0,
                            signal,
                        ].mean()
                    ),
                }
            )

    recording_summary = pd.DataFrame(recording_rows)

    recording_summary.to_csv(
        OUT_DIR / "recording_defect_alignment_summary.csv",
        index=False,
    )

    print("\n===== TRANSPORT-DEFECT / RETRIEVE-REGRET ALIGNMENT =====")
    print(f"Valid consecutive test transitions: {len(frame)}")
    print(
        "Reset-favorable fraction over valid transitions: "
        f"{frame['reset_oracle'].mean():.6f}"
    )

    print("\n===== GLOBAL RAW SIGNAL COMPARISON =====")
    print(
        summary[
            summary["scope"] == "global_raw"
        ][
            [
                "signal",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_signal_reset",
                "mean_signal_retrieve",
            ]
        ].to_string(index=False)
    )

    print("\n===== WITHIN-SEQUENCE RANK COMPARISON =====")
    print(
        summary[
            summary["scope"] == "global_within_sequence_rank"
        ][
            [
                "signal",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_signal_reset",
                "mean_signal_retrieve",
            ]
        ].to_string(index=False)
    )

    print("\n===== PATIENT-LEVEL TASK-DEFECT RESULTS =====")
    print(
        summary[
            (summary["signal"] == "task_defect")
            & summary["scope"].str.startswith("patient_")
            & ~summary["scope"].str.endswith("_positive")
            & ~summary["scope"].str.endswith("_negative")
        ][
            [
                "scope",
                "n",
                "reset_rate",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_signal_reset",
                "mean_signal_retrieve",
            ]
        ].to_string(index=False)
    )

    print("\n===== TOP RECORDINGS BY TASK-DEFECT / RETRIEVE-REGRET CORRELATION =====")
    print(
        recording_summary[
            recording_summary["signal"] == "task_defect"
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
                "mean_signal_reset",
                "mean_signal_retrieve",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved alignment outputs under: {OUT_DIR}")


if __name__ == "__main__":
    main()
