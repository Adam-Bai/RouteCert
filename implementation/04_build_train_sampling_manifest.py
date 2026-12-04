from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

WINDOW_MANIFEST = ROOT / "metadata" / "chbmit_main_window_manifest.csv"
OUT_MANIFEST = ROOT / "metadata" / "chbmit_main_window_sampling_manifest.csv"
OUT_SUMMARY = ROOT / "metadata" / "chbmit_train_sampling_summary.csv"

MAIN_PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

NEGATIVE_TO_POSITIVE_RATIO = 12
SAFE_PREONSET_SECONDS = 300.0
SEED = 20260621


def future_lead_time(
    end_sec: float,
    onset_times: np.ndarray,
) -> float:
    """Return time until the nearest future onset, or infinity if none exists."""
    future = onset_times[onset_times > end_sec]

    if len(future) == 0:
        return float("inf")

    return float(future[0] - end_sec)


def sample_patient_negatives(
    candidates: pd.DataFrame,
    target_n: int,
    seed: int,
) -> pd.Index:
    """
    Select negatives with broad recording coverage first, then fill randomly.

    This avoids letting the longest EDF recordings dominate training negatives.
    """
    if target_n <= 0 or candidates.empty:
        return pd.Index([], dtype=int)

    if len(candidates) <= target_n:
        return candidates.index

    rng = np.random.default_rng(seed)
    chosen: list[int] = []

    groups = [
        group
        for _, group in candidates.groupby("recording", sort=True)
    ]

    # First pass: approximately equal quota from each training recording.
    per_recording = int(np.ceil(target_n / len(groups)))

    for group in groups:
        n_take = min(per_recording, len(group))

        selected = rng.choice(
            group.index.to_numpy(),
            size=n_take,
            replace=False,
        )

        chosen.extend(selected.tolist())

    chosen = list(dict.fromkeys(chosen))

    # If equal coverage overshoots target, downsample deterministically.
    if len(chosen) > target_n:
        chosen = rng.choice(
            np.asarray(chosen),
            size=target_n,
            replace=False,
        ).tolist()

    # If some short recordings prevented us from reaching target, fill globally.
    if len(chosen) < target_n:
        remaining = candidates.loc[
            ~candidates.index.isin(chosen)
        ].index.to_numpy()

        extra_n = min(target_n - len(chosen), len(remaining))

        if extra_n > 0:
            extra = rng.choice(
                remaining,
                size=extra_n,
                replace=False,
            )
            chosen.extend(extra.tolist())

    return pd.Index(chosen)


def main() -> None:
    if not WINDOW_MANIFEST.exists():
        raise FileNotFoundError(
            f"Missing window manifest: {WINDOW_MANIFEST}\n"
            "Run scripts/03_build_window_label_manifest.py first."
        )

    df = pd.read_csv(WINDOW_MANIFEST)

    df = df[
        df["patient"].isin(MAIN_PATIENTS)
    ].copy()

    df["label_binary"] = pd.to_numeric(
        df["label_binary"],
        errors="coerce",
    )

    df["lead_to_next_onset_sec"] = np.nan
    df["safe_train_negative"] = False
    df["selected_for_training"] = False
    df["selection_role"] = "not_selected"

    # Validation and test: retain every valid window for honest evaluation.
    valid_eval = (
        df["split"].isin(["val", "test"])
        & df["label_binary"].notna()
    )

    df.loc[valid_eval, "selection_role"] = "full_evaluation"

    summaries: list[dict] = []

    for patient in MAIN_PATIENTS:
        patient_mask = df["patient"] == patient
        train_mask = patient_mask & (df["split"] == "train")

        patient_train = df.loc[train_mask].copy()

        # Derive all known onset times from positive windows.
        onset_times = np.sort(
            patient_train.loc[
                patient_train["label_binary"] == 1,
                "next_onset_sec",
            ]
            .dropna()
            .unique()
        )

        # Calculate nearest future onset within each recording.
        for recording, idx in patient_train.groupby("recording").groups.items():
            rec_indices = list(idx)

            # Positive windows retain their associated onset;
            # all other valid windows are compared against positive-window onsets.
            rec_onsets = np.sort(
                df.loc[
                    (df["patient"] == patient)
                    & (df["recording"] == recording)
                    & (df["label_binary"] == 1),
                    "next_onset_sec",
                ]
                .dropna()
                .unique()
            )

            if len(rec_onsets) == 0:
                df.loc[rec_indices, "lead_to_next_onset_sec"] = float("inf")
                continue

            for row_idx in rec_indices:
                end_sec = float(df.at[row_idx, "window_end_sec"])
                df.at[row_idx, "lead_to_next_onset_sec"] = future_lead_time(
                    end_sec=end_sec,
                    onset_times=rec_onsets,
                )

        positives = df.loc[
            train_mask
            & (df["label_binary"] == 1)
        ].copy()

        df.loc[positives.index, "selected_for_training"] = True
        df.loc[positives.index, "selection_role"] = "train_positive"

        safe_negatives = df.loc[
            train_mask
            & (df["label_binary"] == 0)
            & (
                df["lead_to_next_onset_sec"].isna()
                | (
                    df["lead_to_next_onset_sec"]
                    > SAFE_PREONSET_SECONDS
                )
            )
        ].copy()

        df.loc[safe_negatives.index, "safe_train_negative"] = True

        target_negatives = int(
            NEGATIVE_TO_POSITIVE_RATIO * len(positives)
        )

        selected_negative_indices = sample_patient_negatives(
            candidates=safe_negatives,
            target_n=target_negatives,
            seed=SEED + int(patient[-2:]),
        )

        df.loc[selected_negative_indices, "selected_for_training"] = True
        df.loc[selected_negative_indices, "selection_role"] = "train_negative_sampled"

        summaries.append(
            {
                "patient": patient,
                "train_positives": len(positives),
                "safe_negative_pool": len(safe_negatives),
                "sampled_train_negatives": len(selected_negative_indices),
                "negative_to_positive_ratio": round(
                    len(selected_negative_indices) / max(1, len(positives)),
                    3,
                ),
                "sampled_train_windows": (
                    len(positives) + len(selected_negative_indices)
                ),
            }
        )

    df = df.sort_values(
        ["patient", "recording_index", "window_index"]
    ).reset_index(drop=True)

    df.to_csv(OUT_MANIFEST, index=False)

    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT_SUMMARY, index=False)

    print("\n===== TRAINING SAMPLING SUMMARY =====")
    print(summary.to_string(index=False))

    print("\n===== FINAL TRAINING CLASS COUNTS =====")
    train_selected = df[
        (df["split"] == "train")
        & (df["selected_for_training"])
    ].copy()

    class_counts = (
        train_selected.groupby(["patient", "label_binary"])
        .size()
        .reset_index(name="n_windows")
    )
    print(class_counts.to_string(index=False))

    print("\n===== EVALUATION PROTOCOL =====")
    print(
        "Validation/Test retain all valid windows. "
        "Only training negatives are downsampled."
    )

    print(f"\n[OK] Saved sampling manifest: {OUT_MANIFEST}")
    print(f"[OK] Saved sampling summary:  {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
