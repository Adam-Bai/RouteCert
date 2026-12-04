from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

V3_CHUNK_PATH = (
    ROOT
    / "metadata"
    / "chbmit_v3_event_centered_chunks.csv"
)

MATCHED_AUDIT_PATH = (
    ROOT
    / "metadata"
    / "v4_event_matched_negative_feasibility_by_onset.csv"
)

OUT_CHUNKS = (
    ROOT
    / "metadata"
    / "chbmit_v4_pooled_event_matched_chunks.csv"
)

OUT_SUMMARY = (
    ROOT
    / "metadata"
    / "chbmit_v4_pooled_event_matched_summary.csv"
)

OUT_CONFIG = (
    ROOT
    / "metadata"
    / "chbmit_v4_pooled_event_matched_config.json"
)

BANDS = [
    "near_90_120s",
    "mid_180_210s",
    "far_300_330s",
]

SELECTION_SEED = 20260630


def as_int(value: object) -> int:
    if pd.isna(value):
        raise RuntimeError(f"Expected integer but received NaN: {value}")
    return int(round(float(value)))


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    name: str,
) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(
            f"{name} missing columns: {sorted(missing)}"
        )


def main() -> None:
    if not V3_CHUNK_PATH.exists():
        raise FileNotFoundError(f"Missing v3 chunks: {V3_CHUNK_PATH}")

    if not MATCHED_AUDIT_PATH.exists():
        raise FileNotFoundError(
            f"Missing onset-based matched audit: {MATCHED_AUDIT_PATH}"
        )

    v3 = pd.read_csv(V3_CHUNK_PATH)
    audit = pd.read_csv(MATCHED_AUDIT_PATH)

    require_columns(
        v3,
        {
            "chunk_id",
            "patient",
            "recording",
            "recording_index",
            "split",
            "chunk_type",
            "associated_seizure_index",
            "forward_sequence_id_local",
            "context_start_window_index",
            "context_end_window_index",
            "target_start_window_index",
            "target_end_window_index",
            "n_context_windows",
            "n_guard_windows",
            "n_target_windows",
            "n_target_positive",
            "n_target_negative",
            "source_path",
        },
        "v3 chunk manifest",
    )

    require_columns(
        audit,
        {
            "patient",
            "recording",
            "associated_seizure_index",
            "forward_sequence_id_local",
            "onset_sec",
            "band",
            "feasible",
            "n_valid_candidates",
            "context_start_window_index",
            "context_end_window_index",
            "target_start_window_index",
            "target_end_window_index",
            "target_distance_min_sec",
            "target_distance_max_sec",
        },
        "v4 feasibility audit",
    )

    positives = v3[
        v3["chunk_type"].eq("positive_event")
    ].copy()

    stable_pool = v3[
        v3["chunk_type"].eq("stable_negative")
    ].copy()

    if len(positives) != 16:
        raise RuntimeError(
            f"Expected 16 positive training events, got {len(positives)}"
        )

    if len(stable_pool) < 8:
        raise RuntimeError(
            "Not enough v3 stable-negative chunks for fallback."
        )

    positives = positives.sort_values(
        [
            "patient",
            "recording_index",
            "recording",
            "associated_seizure_index",
        ]
    ).reset_index(drop=True)

    audit["feasible"] = audit["feasible"].astype(bool)

    rows: list[dict] = []

    # Every event contributes exactly one supervised positive target.
    for _, event in positives.iterrows():
        rows.append(
            {
                "chunk_id": (
                    f"{event['chunk_id']}__v4_positive"
                ),
                "patient": str(event["patient"]),
                "recording": str(event["recording"]),
                "recording_index": as_int(event["recording_index"]),
                "split": "train",
                "role": "positive",
                "negative_source": "none",
                "event_band": "positive_preonset",
                "origin_event_patient": str(event["patient"]),
                "origin_event_recording": str(event["recording"]),
                "origin_event_seizure_index": as_int(
                    event["associated_seizure_index"]
                ),
                "origin_event_onset_sec": np.nan,
                "forward_sequence_id_local": as_int(
                    event["forward_sequence_id_local"]
                ),
                "context_start_window_index": as_int(
                    event["context_start_window_index"]
                ),
                "context_end_window_index": as_int(
                    event["context_end_window_index"]
                ),
                "target_start_window_index": as_int(
                    event["target_start_window_index"]
                ),
                "target_end_window_index": as_int(
                    event["target_end_window_index"]
                ),
                "n_context_windows": as_int(
                    event["n_context_windows"]
                ),
                "n_guard_windows": as_int(
                    event["n_guard_windows"]
                ),
                "n_target_windows": as_int(
                    event["n_target_windows"]
                ),
                "n_target_positive": as_int(
                    event["n_target_positive"]
                ),
                "n_target_negative": as_int(
                    event["n_target_negative"]
                ),
                "target_distance_min_sec": np.nan,
                "target_distance_max_sec": np.nan,
                "source_path": str(event["source_path"]),
            }
        )

    rng = np.random.default_rng(SELECTION_SEED)
    used_fallback_chunk_ids: set[str] = set()

    fallback_rows: list[dict] = []

    # Each event gets near/mid/far negative slots.
    for _, event in positives.iterrows():
        patient = str(event["patient"])
        recording = str(event["recording"])
        seizure_index = as_int(event["associated_seizure_index"])

        event_audit = audit[
            (audit["patient"] == patient)
            & (audit["recording"] == recording)
            & (
                audit["associated_seizure_index"]
                == seizure_index
            )
        ].copy()

        if len(event_audit) != 3:
            raise RuntimeError(
                f"Expected exactly 3 audit rows for "
                f"{patient}/{recording}/event={seizure_index}; "
                f"got {len(event_audit)}."
            )

        for band in BANDS:
            match = event_audit[
                event_audit["band"].eq(band)
            ]

            if len(match) != 1:
                raise RuntimeError(
                    f"Missing audit row for {patient}/{recording}/"
                    f"event={seizure_index}/band={band}"
                )

            match = match.iloc[0]

            if bool(match["feasible"]):
                rows.append(
                    {
                        "chunk_id": (
                            f"{patient}__{Path(recording).stem}"
                            f"__event_{seizure_index}"
                            f"__matched_{band}"
                        ),
                        "patient": patient,
                        "recording": recording,
                        "recording_index": as_int(
                            event["recording_index"]
                        ),
                        "split": "train",
                        "role": "negative",
                        "negative_source": "event_matched",
                        "event_band": band,
                        "origin_event_patient": patient,
                        "origin_event_recording": recording,
                        "origin_event_seizure_index": seizure_index,
                        "origin_event_onset_sec": float(
                            match["onset_sec"]
                        ),
                        "forward_sequence_id_local": as_int(
                            match["forward_sequence_id_local"]
                        ),
                        "context_start_window_index": as_int(
                            match["context_start_window_index"]
                        ),
                        "context_end_window_index": as_int(
                            match["context_end_window_index"]
                        ),
                        "target_start_window_index": as_int(
                            match["target_start_window_index"]
                        ),
                        "target_end_window_index": as_int(
                            match["target_end_window_index"]
                        ),
                        "n_context_windows": 150,
                        "n_guard_windows": 0,
                        "n_target_windows": 15,
                        "n_target_positive": 0,
                        "n_target_negative": 15,
                        "target_distance_min_sec": float(
                            match["target_distance_min_sec"]
                        ),
                        "target_distance_max_sec": float(
                            match["target_distance_max_sec"]
                        ),
                        "source_path": str(event["source_path"]),
                    }
                )
                continue

            # Fallback: same patient's stable negative chunk.
            patient_pool = stable_pool[
                stable_pool["patient"].eq(patient)
            ].copy()

            preferred = patient_pool[
                ~patient_pool["recording"].eq(recording)
            ].copy()

            candidate_pool = (
                preferred
                if len(preferred) > 0
                else patient_pool
            )

            candidate_pool = candidate_pool[
                ~candidate_pool["chunk_id"].isin(
                    used_fallback_chunk_ids
                )
            ].copy()

            if len(candidate_pool) == 0:
                raise RuntimeError(
                    f"Exhausted stable-negative fallback pool for "
                    f"{patient}."
                )

            chosen_index = int(
                rng.integers(0, len(candidate_pool))
            )

            chosen = candidate_pool.iloc[chosen_index]
            used_fallback_chunk_ids.add(str(chosen["chunk_id"]))

            fallback_row = {
                "chunk_id": (
                    f"{patient}__{Path(recording).stem}"
                    f"__event_{seizure_index}"
                    f"__fallback_{band}"
                ),
                "patient": patient,
                "recording": str(chosen["recording"]),
                "recording_index": as_int(
                    chosen["recording_index"]
                ),
                "split": "train",
                "role": "negative",
                "negative_source": "stable_fallback",
                "event_band": band,
                "origin_event_patient": patient,
                "origin_event_recording": recording,
                "origin_event_seizure_index": seizure_index,
                "origin_event_onset_sec": float(
                    match["onset_sec"]
                ),
                "forward_sequence_id_local": as_int(
                    chosen["forward_sequence_id_local"]
                ),
                "context_start_window_index": as_int(
                    chosen["context_start_window_index"]
                ),
                "context_end_window_index": as_int(
                    chosen["context_end_window_index"]
                ),
                "target_start_window_index": as_int(
                    chosen["target_start_window_index"]
                ),
                "target_end_window_index": as_int(
                    chosen["target_end_window_index"]
                ),
                "n_context_windows": as_int(
                    chosen["n_context_windows"]
                ),
                "n_guard_windows": as_int(
                    chosen["n_guard_windows"]
                ),
                "n_target_windows": as_int(
                    chosen["n_target_windows"]
                ),
                "n_target_positive": 0,
                "n_target_negative": 15,
                "target_distance_min_sec": np.nan,
                "target_distance_max_sec": np.nan,
                "source_path": str(chosen["source_path"]),
            }

            rows.append(fallback_row)
            fallback_rows.append(fallback_row)

    chunks = pd.DataFrame(rows).sort_values(
        [
            "patient",
            "origin_event_recording",
            "origin_event_seizure_index",
            "role",
            "event_band",
        ]
    ).reset_index(drop=True)

    if chunks["chunk_id"].duplicated().any():
        raise RuntimeError("Duplicated v4 chunk IDs.")

    positives_out = chunks[chunks["role"].eq("positive")]
    negatives_out = chunks[chunks["role"].eq("negative")]

    hard_negatives = negatives_out[
        negatives_out["negative_source"].eq("event_matched")
    ]

    fallback_negatives = negatives_out[
        negatives_out["negative_source"].eq("stable_fallback")
    ]

    if len(positives_out) != 16:
        raise RuntimeError(
            f"Expected 16 positive chunks, got {len(positives_out)}"
        )

    if len(negatives_out) != 48:
        raise RuntimeError(
            f"Expected 48 negative chunks, got {len(negatives_out)}"
        )

    if len(hard_negatives) != 40:
        raise RuntimeError(
            f"Expected 40 event-matched negatives, got "
            f"{len(hard_negatives)}"
        )

    if len(fallback_negatives) != 8:
        raise RuntimeError(
            f"Expected 8 fallback negatives, got "
            f"{len(fallback_negatives)}"
        )

    per_event = chunks.groupby(
        [
            "origin_event_patient",
            "origin_event_recording",
            "origin_event_seizure_index",
        ],
        as_index=False,
    ).agg(
        n_chunks=("chunk_id", "size"),
        n_positive=("role", lambda x: int((x == "positive").sum())),
        n_negative=("role", lambda x: int((x == "negative").sum())),
        n_event_matched=(
            "negative_source",
            lambda x: int((x == "event_matched").sum()),
        ),
        n_fallback=(
            "negative_source",
            lambda x: int((x == "stable_fallback").sum()),
        ),
    )

    if not np.all(per_event["n_chunks"] == 4):
        raise RuntimeError(
            "Each event must produce exactly 4 chunks."
        )

    if not np.all(per_event["n_positive"] == 1):
        raise RuntimeError(
            "Each event must produce exactly one positive chunk."
        )

    if not np.all(per_event["n_negative"] == 3):
        raise RuntimeError(
            "Each event must produce exactly three negative chunks."
        )

    OUT_CHUNKS.parent.mkdir(parents=True, exist_ok=True)

    chunks.to_csv(OUT_CHUNKS, index=False)

    summary = (
        chunks.groupby(
            ["patient", "role", "negative_source"],
            dropna=False,
            as_index=False,
        )
        .agg(
            n_chunks=("chunk_id", "size"),
            n_target_positive=("n_target_positive", "sum"),
            n_target_negative=("n_target_negative", "sum"),
            n_guard_windows=("n_guard_windows", "sum"),
        )
    )

    summary.to_csv(OUT_SUMMARY, index=False)

    config = {
        "protocol_name": "v4_pooled_event_matched_training",
        "selection_seed": SELECTION_SEED,
        "n_positive_event_chunks": int(len(positives_out)),
        "n_negative_chunks": int(len(negatives_out)),
        "n_event_matched_hard_negatives": int(len(hard_negatives)),
        "n_stable_fallback_negatives": int(len(fallback_negatives)),
        "negative_slots_per_event": BANDS,
        "positive_to_negative_target_ratio": "1:3",
        "suggested_pos_weight": 3.0,
        "normalization": (
            "patient-specific training-only normalizer; "
            "shared pooled model"
        ),
    }

    OUT_CONFIG.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== V4 POOLED EVENT-MATCHED MANIFEST =====")
    print(f"Total chunks: {len(chunks)}")
    print(f"Positive chunks: {len(positives_out)}")
    print(f"Negative chunks: {len(negatives_out)}")
    print(f"Event-matched hard negatives: {len(hard_negatives)}")
    print(f"Stable fallback negatives: {len(fallback_negatives)}")

    print("\n===== PER-EVENT SLOT COMPLETENESS =====")
    print(per_event.to_string(index=False))

    print("\n===== CHUNK SUMMARY =====")
    print(summary.to_string(index=False))

    if fallback_rows:
        print("\n===== FALLBACK SLOTS =====")
        print(
            pd.DataFrame(fallback_rows)[
                [
                    "origin_event_patient",
                    "origin_event_recording",
                    "origin_event_seizure_index",
                    "event_band",
                    "recording",
                    "target_start_window_index",
                    "target_end_window_index",
                ]
            ].to_string(index=False)
        )

    print(f"\n[OK] Saved chunks: {OUT_CHUNKS}")
    print(f"[OK] Saved summary: {OUT_SUMMARY}")
    print(f"[OK] Saved config: {OUT_CONFIG}")


if __name__ == "__main__":
    main()
