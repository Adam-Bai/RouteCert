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
    / "v4_event_matched_negative_feasibility.csv"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

TARGET_WINDOWS = 15
CONTEXT_WINDOWS = 150

# Each 15-window target spans 28 seconds because stride=2 seconds.
# Hence the band width is 30 seconds, leaving a small endpoint margin.
BANDS = {
    "near_90_120s": (90.0, 120.0),
    "mid_180_210s": (180.0, 210.0),
    "far_300_330s": (300.0, 330.0),
}


def find_contiguous_targets(
    sequence: pd.DataFrame,
    low_sec: float,
    high_sec: float,
) -> list[dict]:
    """
    Find all 15-window negative targets whose window-level next_onset_sec
    stays entirely inside [low_sec, high_sec].
    """
    sequence = sequence.sort_values("window_index").reset_index(drop=True)

    windows = sequence["window_index"].to_numpy(dtype=np.int32)
    label = sequence["forward_label"].to_numpy(dtype=np.int8)
    label_type = sequence["label_type"].to_numpy()
    next_onset = sequence["next_onset_sec"].to_numpy(dtype=np.float64)

    valid = (
        (label == 0)
        & (label_type == "negative_candidate")
        & np.isfinite(next_onset)
        & (next_onset >= low_sec)
        & (next_onset <= high_sec)
    )

    candidates = []

    for start_pos in range(
        CONTEXT_WINDOWS,
        len(sequence) - TARGET_WINDOWS + 1,
    ):
        end_pos = start_pos + TARGET_WINDOWS

        target_valid = valid[start_pos:end_pos]
        target_windows = windows[start_pos:end_pos]

        if not np.all(target_valid):
            continue

        if not np.array_equal(
            target_windows,
            np.arange(
                target_windows[0],
                target_windows[0] + TARGET_WINDOWS,
            ),
        ):
            continue

        context_windows = windows[
            start_pos - CONTEXT_WINDOWS:start_pos
        ]

        if len(context_windows) != CONTEXT_WINDOWS:
            continue

        if not np.array_equal(
            context_windows,
            np.arange(
                context_windows[0],
                context_windows[0] + CONTEXT_WINDOWS,
            ),
        ):
            continue

        candidates.append(
            {
                "context_start_window_index": int(
                    context_windows[0]
                ),
                "context_end_window_index": int(
                    context_windows[-1]
                ),
                "target_start_window_index": int(
                    target_windows[0]
                ),
                "target_end_window_index": int(
                    target_windows[-1]
                ),
                "target_next_onset_min": float(
                    next_onset[start_pos:end_pos].min()
                ),
                "target_next_onset_max": float(
                    next_onset[start_pos:end_pos].max()
                ),
            }
        )

    return candidates


def main() -> None:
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
        as_index=False,
    ).first()

    rows = []

    for _, event in positive_events.iterrows():
        patient = str(event["patient"])
        recording = str(event["recording"])
        event_id = int(event["associated_seizure_index"])
        sequence_id = int(event["forward_sequence_id_local"])

        sequence = train[
            (train["patient"] == patient)
            & (train["recording"] == recording)
            & (
                train["forward_sequence_id_local"]
                == sequence_id
            )
        ].copy()

        for band_name, (low, high) in BANDS.items():
            candidates = find_contiguous_targets(
                sequence=sequence,
                low_sec=low,
                high_sec=high,
            )

            if candidates:
                chosen = candidates[len(candidates) // 2]
            else:
                chosen = {
                    "context_start_window_index": np.nan,
                    "context_end_window_index": np.nan,
                    "target_start_window_index": np.nan,
                    "target_end_window_index": np.nan,
                    "target_next_onset_min": np.nan,
                    "target_next_onset_max": np.nan,
                }

            rows.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "associated_seizure_index": event_id,
                    "band": band_name,
                    "band_low_sec": low,
                    "band_high_sec": high,
                    "n_valid_candidates": len(candidates),
                    "feasible": len(candidates) > 0,
                    **chosen,
                }
            )

    result = pd.DataFrame(rows)
    result.to_csv(OUT_PATH, index=False)

    print("\n===== V4 EVENT-MATCHED NEGATIVE FEASIBILITY =====")
    print(
        result[
            [
                "band",
                "feasible",
            ]
        ]
        .groupby("band", as_index=False)
        .agg(
            n_events=("feasible", "size"),
            n_feasible=("feasible", "sum"),
        )
        .to_string(index=False)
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
                    "n_valid_candidates",
                ]
            ].to_string(index=False)
        )
    else:
        print(
            "\n[OK] Every training seizure has near, mid, and far "
            "event-matched negative targets."
        )

    print(f"\n[OK] Saved detailed audit: {OUT_PATH}")


if __name__ == "__main__":
    main()
