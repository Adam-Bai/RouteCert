from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    ROOT
    / "metadata"
    / "chbmit_v2_forward_bridge_manifest.csv"
)

OUT_PATH = (
    ROOT
    / "metadata"
    / "v4_event_matched_negative_feasibility_by_onset.csv"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

CONTEXT_WINDOWS = 150
TARGET_WINDOWS = 15
STRIDE_SEC = 2.0

# The 15-window target spans 28 seconds from first to last window end.
# A 30-second band is just wide enough for one complete target segment.
BANDS = {
    "near_90_120s": (90.0, 120.0),
    "mid_180_210s": (180.0, 210.0),
    "far_300_330s": (300.0, 330.0),
}

EPS = 1e-5


def infer_event_onset(event_positive: pd.DataFrame) -> float:
    """
    Recover the seizure onset from the frozen positive-window protocol.

    Positive windows obey:
        0 < onset_sec - window_end_sec <= prediction_horizon_sec.

    With a 2-second stride, the final positive window ends exactly one stride
    before onset. Therefore:

        onset_sec = max(positive_window_end_sec) + stride_sec.

    We intentionally do not use next_onset_sec here because its stored
    semantics are not a window-end-relative residual across all positive rows.
    """
    if len(event_positive) == 0:
        raise RuntimeError("Cannot infer onset from an empty positive event.")

    required = {"window_end_sec", "stride_sec", "label_type"}

    missing = required - set(event_positive.columns)

    if missing:
        raise RuntimeError(
            f"Positive event is missing required columns: {sorted(missing)}"
        )

    if not event_positive["label_type"].eq(
        "positive_preonset"
    ).all():
        raise RuntimeError(
            "Onset inference received non-positive windows."
        )

    stride_values = event_positive["stride_sec"].to_numpy(
        dtype=np.float64
    )

    if not np.all(np.isfinite(stride_values)):
        raise RuntimeError("Non-finite stride_sec in positive event.")

    stride_sec = float(np.median(stride_values))

    if np.max(np.abs(stride_values - stride_sec)) > EPS:
        raise RuntimeError(
            f"Inconsistent stride_sec values: {stride_values}"
        )

    positive_ends = event_positive["window_end_sec"].to_numpy(
        dtype=np.float64
    )

    if not np.all(np.isfinite(positive_ends)):
        raise RuntimeError(
            "Non-finite window_end_sec in positive event."
        )

    positive_ends = np.sort(positive_ends)

    if len(positive_ends) > 1:
        observed_steps = np.diff(positive_ends)

        if np.max(np.abs(observed_steps - stride_sec)) > EPS:
            raise RuntimeError(
                "Positive windows are not spaced by one stride: "
                f"{positive_ends}"
            )

    onset_sec = float(positive_ends[-1] + stride_sec)

    return onset_sec


def find_band_candidates(
    sequence: pd.DataFrame,
    onset_sec: float,
    low_sec: float,
    high_sec: float,
) -> list[dict]:
    """
    Find 15-window targets fully inside one temporal distance band.

    Distance is measured from each target window's END to the event onset:
        d_t = onset - window_end_t.

    Every target window must:
      - be a legal negative candidate;
      - remain in [low_sec, high_sec];
      - form a contiguous 15-window segment;
      - have a preceding contiguous 150-window warmup context.
    """
    sequence = sequence.sort_values("window_index").reset_index(drop=True)

    window_index = sequence["window_index"].to_numpy(dtype=np.int32)
    window_end = sequence["window_end_sec"].to_numpy(dtype=np.float64)

    label = sequence["forward_label"].to_numpy(dtype=np.int8)
    label_type = sequence["label_type"].to_numpy(dtype=str)

    distance_to_onset = onset_sec - window_end

    legal_negative = (
        (label == 0)
        & (label_type == "negative_candidate")
        & np.isfinite(distance_to_onset)
        & (distance_to_onset >= low_sec - EPS)
        & (distance_to_onset <= high_sec + EPS)
    )

    candidates: list[dict] = []

    for start_pos in range(
        CONTEXT_WINDOWS,
        len(sequence) - TARGET_WINDOWS + 1,
    ):
        end_pos = start_pos + TARGET_WINDOWS

        target_positions = np.arange(start_pos, end_pos)
        context_positions = np.arange(
            start_pos - CONTEXT_WINDOWS,
            start_pos,
        )

        if not np.all(legal_negative[target_positions]):
            continue

        target_indices = window_index[target_positions]
        context_indices = window_index[context_positions]

        if not np.array_equal(
            target_indices,
            np.arange(
                target_indices[0],
                target_indices[0] + TARGET_WINDOWS,
            ),
        ):
            continue

        if not np.array_equal(
            context_indices,
            np.arange(
                context_indices[0],
                context_indices[0] + CONTEXT_WINDOWS,
            ),
        ):
            continue

        # Context should remain forward-visible and should not cross a break.
        if np.any(label[context_positions] < 0):
            continue

        target_distances = distance_to_onset[target_positions]

        candidates.append(
            {
                "context_start_window_index": int(context_indices[0]),
                "context_end_window_index": int(context_indices[-1]),
                "target_start_window_index": int(target_indices[0]),
                "target_end_window_index": int(target_indices[-1]),
                "target_distance_min_sec": float(
                    target_distances.min()
                ),
                "target_distance_max_sec": float(
                    target_distances.max()
                ),
            }
        )

    return candidates


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")

    frame = pd.read_csv(MANIFEST_PATH)

    train = frame[
        frame["patient"].isin(PATIENTS)
        & frame["split"].eq("train")
        & frame["forward_include"].astype(bool)
    ].copy()

    positive_events = train[
        train["label_type"].eq("positive_preonset")
    ].groupby(
        [
            "patient",
            "recording",
            "associated_seizure_index",
        ],
        sort=True,
    )

    rows: list[dict] = []

    for (
        patient,
        recording,
        seizure_index,
    ), event_positive in positive_events:
        event_positive = event_positive.sort_values("window_index")

        onset_sec = infer_event_onset(event_positive)

        sequence_id_values = event_positive[
            "forward_sequence_id_local"
        ].unique()

        if len(sequence_id_values) != 1:
            raise RuntimeError(
                f"Positive event spans multiple forward sequences: "
                f"{patient}/{recording}/event={seizure_index}"
            )

        sequence_id = int(sequence_id_values[0])

        sequence = train[
            (train["patient"] == patient)
            & (train["recording"] == recording)
            & (
                train["forward_sequence_id_local"]
                == sequence_id
            )
        ].copy()

        for band_name, (low_sec, high_sec) in BANDS.items():
            candidates = find_band_candidates(
                sequence=sequence,
                onset_sec=onset_sec,
                low_sec=low_sec,
                high_sec=high_sec,
            )

            # Pick the temporal midpoint candidate, not the first one.
            chosen = (
                candidates[len(candidates) // 2]
                if candidates
                else {
                    "context_start_window_index": np.nan,
                    "context_end_window_index": np.nan,
                    "target_start_window_index": np.nan,
                    "target_end_window_index": np.nan,
                    "target_distance_min_sec": np.nan,
                    "target_distance_max_sec": np.nan,
                }
            )

            rows.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "associated_seizure_index": int(seizure_index),
                    "forward_sequence_id_local": sequence_id,
                    "onset_sec": onset_sec,
                    "band": band_name,
                    "band_low_sec": low_sec,
                    "band_high_sec": high_sec,
                    "n_valid_candidates": len(candidates),
                    "feasible": len(candidates) > 0,
                    **chosen,
                }
            )

    result = pd.DataFrame(rows)
    result.to_csv(OUT_PATH, index=False)

    print("\n===== V4 EVENT-MATCHED NEGATIVE FEASIBILITY: ONSET-BASED =====")
    print(
        result.groupby("band", as_index=False).agg(
            n_events=("feasible", "size"),
            n_feasible=("feasible", "sum"),
            mean_candidates=(
                "n_valid_candidates",
                "mean",
            ),
        ).to_string(index=False)
    )

    print("\n===== EVENT-BY-EVENT MATRIX =====")
    matrix = result.pivot_table(
        index=[
            "patient",
            "recording",
            "associated_seizure_index",
        ],
        columns="band",
        values="feasible",
        aggfunc="first",
    ).reset_index()

    print(matrix.to_string(index=False))

    print("\n===== SELECTED CANDIDATE EXAMPLES =====")
    print(
        result[
            [
                "patient",
                "recording",
                "associated_seizure_index",
                "band",
                "onset_sec",
                "n_valid_candidates",
                "target_start_window_index",
                "target_end_window_index",
                "target_distance_min_sec",
                "target_distance_max_sec",
            ]
        ]
        .sort_values(
            [
                "patient",
                "recording",
                "band",
            ]
        )
        .head(30)
        .to_string(index=False)
    )

    missing = result[~result["feasible"]]

    if len(missing) > 0:
        print("\n===== MISSING EVENT/BAND PAIRS =====")
        print(
            missing[
                [
                    "patient",
                    "recording",
                    "associated_seizure_index",
                    "band",
                    "onset_sec",
                ]
            ].to_string(index=False)
        )
    else:
        print(
            "\n[OK] Every training event has near, mid, and far "
            "onset-matched negative targets."
        )

    print(f"\n[OK] Saved audit: {OUT_PATH}")


if __name__ == "__main__":
    main()
