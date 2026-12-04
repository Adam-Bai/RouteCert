from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "metadata" / "chbmit_core_recording_audit.csv"
OUT_PATH = ROOT / "metadata" / "chbmit_event_aware_chronological_split.csv"

MAIN_PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]
EXTRA_PATIENTS = ["chb14"]


def recording_index(name: str) -> int:
    """Extract the numeric suffix from names such as chb10_89.edf."""
    match = re.search(r"_(\d+)\.edf$", str(name), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot parse recording index from: {name}")
    return int(match.group(1))


def assign_split(sub: pd.DataFrame) -> pd.DataFrame:
    """Assign chronological train/val/test based on later seizure recordings."""
    sub = sub.copy()
    sub["recording_index"] = sub["recording"].map(recording_index)
    sub = sub.sort_values("recording_index").reset_index(drop=True)

    seizure_records = sub.loc[sub["n_seizures"] > 0, "recording_index"].tolist()

    if len(seizure_records) < 3:
        raise RuntimeError(
            f"{sub['patient'].iloc[0]} has fewer than 3 seizure recordings."
        )

    # Reserve the final two seizure recordings for the test period.
    val_anchor = seizure_records[-3]
    test_anchor = seizure_records[-2]

    def get_split(idx: int) -> str:
        if idx < val_anchor:
            return "train"
        if idx < test_anchor:
            return "val"
        return "test"

    sub["split"] = sub["recording_index"].map(get_split)
    sub["val_anchor_recording_index"] = val_anchor
    sub["test_anchor_recording_index"] = test_anchor
    return sub


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["patient", "split"], dropna=False)
        .agg(
            n_recordings=("recording", "count"),
            total_hours=("duration_sec", lambda x: round(x.sum() / 3600, 2)),
            seizure_recordings=("n_seizures", lambda x: int((x > 0).sum())),
            seizures=("n_seizures", "sum"),
            first_recording=("recording_index", "min"),
            last_recording=("recording_index", "max"),
        )
        .reset_index()
    )


def main() -> None:
    if not AUDIT_PATH.exists():
        raise FileNotFoundError(
            f"Missing audit table: {AUDIT_PATH}. "
            "Run the audit script first."
        )

    df = pd.read_csv(AUDIT_PATH)
    df = df.loc[df["read_ok"]].copy()

    main_rows = []
    for patient in MAIN_PATIENTS:
        patient_df = df.loc[df["patient"] == patient].copy()
        main_rows.append(assign_split(patient_df))

    split_df = pd.concat(main_rows, ignore_index=True)

    # chb14 is preserved in the manifest but explicitly marked supplementary.
    extra_df = df.loc[df["patient"].isin(EXTRA_PATIENTS)].copy()
    if not extra_df.empty:
        extra_df["recording_index"] = extra_df["recording"].map(recording_index)
        extra_df["split"] = "supplementary_montage_robustness"
        extra_df["val_anchor_recording_index"] = pd.NA
        extra_df["test_anchor_recording_index"] = pd.NA
        split_df = pd.concat([split_df, extra_df], ignore_index=True)

    split_df = split_df.sort_values(
        ["patient", "recording_index"]
    ).reset_index(drop=True)

    split_df.to_csv(OUT_PATH, index=False)

    main_summary = summarize(
        split_df.loc[split_df["patient"].isin(MAIN_PATIENTS)]
    )

    print("\n===== EVENT-AWARE CHRONOLOGICAL SPLIT =====")
    print(main_summary.to_string(index=False))

    print("\n===== SEIZURE RECORDINGS BY SPLIT =====")
    cols = [
        "patient",
        "split",
        "recording",
        "recording_index",
        "n_seizures",
        "seizure_intervals_sec",
    ]
    seizure_rows = split_df.loc[
        (split_df["patient"].isin(MAIN_PATIENTS))
        & (split_df["n_seizures"] > 0),
        cols,
    ]
    print(seizure_rows.to_string(index=False))

    print(f"\n[OK] Saved split manifest: {OUT_PATH}")


if __name__ == "__main__":
    main()
