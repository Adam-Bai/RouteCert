from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "metadata" / "chbmit_event_aware_chronological_split.csv"
OUT_PATH = ROOT / "metadata" / "chbmit_main_window_manifest.csv"
SUMMARY_PATH = ROOT / "metadata" / "chbmit_main_window_label_summary.csv"

MAIN_PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

WINDOW_SEC = 10.0
STRIDE_SEC = 2.0
PREDICTION_HORIZON_SEC = 30.0
PREONSET_GUARD_SEC = 30.0
POSTICTAL_EXCLUSION_SEC = 300.0


def parse_intervals(value: object) -> list[tuple[float, float]]:
    """Safely parse seizure intervals stored as Python-like list strings."""
    if pd.isna(value):
        return []

    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return []

    intervals: list[tuple[float, float]] = []

    if not isinstance(parsed, (list, tuple)):
        return intervals

    for item in parsed:
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
        ):
            try:
                start = float(item[0])
                end = float(item[1])
            except (TypeError, ValueError):
                continue

            if end > start >= 0:
                intervals.append((start, end))

    return sorted(intervals, key=lambda x: x[0])


def overlaps(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    """Return whether half-open intervals [a_start,a_end) and [b_start,b_end) overlap."""
    return max(a_start, b_start) < min(a_end, b_end)


def classify_window(
    start_sec: float,
    end_sec: float,
    seizure_intervals: list[tuple[float, float]],
) -> tuple[int | None, str, float | None, int | None]:
    """
    Return:
        label_binary:
            1 for positive pre-onset window,
            0 for valid negative candidate,
            None for excluded window.
        label_type:
            detailed label / exclusion reason.
        next_onset_sec:
            nearest future onset associated with this window.
        seizure_index:
            index of associated seizure event when applicable.
    """

    # 1. Exclude windows containing any ictal signal.
    for idx, (onset, offset) in enumerate(seizure_intervals):
        if overlaps(start_sec, end_sec, onset, offset):
            return None, "excluded_ictal", onset, idx

    # 2. Exclude postictal windows for 5 minutes after each seizure.
    for idx, (_, offset) in enumerate(seizure_intervals):
        postictal_end = offset + POSTICTAL_EXCLUSION_SEC
        if overlaps(start_sec, end_sec, offset, postictal_end):
            return None, "excluded_postictal", None, idx

    # 3. Find nearest future seizure onset.
    future_events = [
        (idx, onset, offset)
        for idx, (onset, offset) in enumerate(seizure_intervals)
        if onset >= end_sec
    ]

    if future_events:
        idx, onset, _ = future_events[0]
        lead_time = onset - end_sec

        # Exact onset boundary is neither a clean future-prediction point
        # nor an ictal-overlap point under half-open interval semantics.
        if lead_time == 0:
            return None, "excluded_onset_boundary", onset, idx

        if 0 < lead_time <= PREDICTION_HORIZON_SEC:
            return 1, "positive_preonset", onset, idx

        if (
            PREDICTION_HORIZON_SEC
            < lead_time
            <= PREDICTION_HORIZON_SEC + PREONSET_GUARD_SEC
        ):
            return None, "excluded_preonset_guard", onset, idx

    # 4. Remaining windows are valid background candidates.
    return 0, "negative_candidate", None, None


def main() -> None:
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Missing split manifest: {SPLIT_PATH}\n"
            "Run scripts/02_build_event_aware_split.py first."
        )

    df = pd.read_csv(SPLIT_PATH)

    df = df[
        df["patient"].isin(MAIN_PATIENTS)
        & df["split"].isin(["train", "val", "test"])
    ].copy()

    required_cols = {
        "patient",
        "recording",
        "path",
        "duration_sec",
        "split",
        "seizure_intervals_sec",
    }

    missing = required_cols - set(df.columns)
    if missing:
        raise RuntimeError(
            f"Split manifest missing required columns: {sorted(missing)}"
        )

    rows: list[dict] = []

    for _, rec in df.sort_values(["patient", "recording_index"]).iterrows():
        duration_sec = float(rec["duration_sec"])
        intervals = parse_intervals(rec["seizure_intervals_sec"])

        start_sec = 0.0
        window_index = 0

        while start_sec + WINDOW_SEC <= duration_sec + 1e-9:
            end_sec = start_sec + WINDOW_SEC

            (
                label_binary,
                label_type,
                next_onset_sec,
                seizure_index,
            ) = classify_window(
                start_sec=start_sec,
                end_sec=end_sec,
                seizure_intervals=intervals,
            )

            rows.append(
                {
                    "patient": rec["patient"],
                    "recording": rec["recording"],
                    "recording_index": int(rec["recording_index"]),
                    "path": rec["path"],
                    "split": rec["split"],
                    "window_index": window_index,
                    "window_start_sec": round(start_sec, 3),
                    "window_end_sec": round(end_sec, 3),
                    "window_sec": WINDOW_SEC,
                    "stride_sec": STRIDE_SEC,
                    "prediction_horizon_sec": PREDICTION_HORIZON_SEC,
                    "label_binary": label_binary,
                    "label_type": label_type,
                    "next_onset_sec": next_onset_sec,
                    "associated_seizure_index": seizure_index,
                }
            )

            start_sec += STRIDE_SEC
            window_index += 1

    manifest = pd.DataFrame(rows)

    if manifest.empty:
        raise RuntimeError("No windows were created.")

    manifest = manifest.sort_values(
        ["patient", "recording_index", "window_index"]
    ).reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUT_PATH, index=False)

    summary = (
        manifest.groupby(
            ["patient", "split", "label_type"],
            dropna=False,
        )
        .size()
        .reset_index(name="n_windows")
    )

    summary["hours_equivalent"] = (
        summary["n_windows"] * STRIDE_SEC / 3600.0
    ).round(3)

    summary.to_csv(SUMMARY_PATH, index=False)

    valid = manifest[manifest["label_binary"].notna()].copy()
    valid["label_binary"] = valid["label_binary"].astype(int)

    class_summary = (
        valid.groupby(["patient", "split", "label_binary"])
        .size()
        .reset_index(name="n_windows")
    )

    print("\n===== WINDOW LABEL PROTOCOL =====")
    print(f"Window length:        {WINDOW_SEC:.1f} s")
    print(f"Stride:               {STRIDE_SEC:.1f} s")
    print(f"Prediction horizon:   {PREDICTION_HORIZON_SEC:.1f} s")
    print(f"Pre-onset guard:      {PREONSET_GUARD_SEC:.1f} s")
    print(f"Postictal exclusion:  {POSTICTAL_EXCLUSION_SEC:.1f} s")

    print("\n===== VALID CLASS COUNTS =====")
    print(class_summary.to_string(index=False))

    print("\n===== LABEL / EXCLUSION COUNTS =====")
    print(summary.to_string(index=False))

    print("\n===== GLOBAL TOTALS =====")
    global_counts = (
        manifest["label_type"]
        .value_counts()
        .rename_axis("label_type")
        .reset_index(name="n_windows")
    )
    print(global_counts.to_string(index=False))

    print(f"\n[OK] Saved window manifest: {OUT_PATH}")
    print(f"[OK] Saved label summary:   {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
