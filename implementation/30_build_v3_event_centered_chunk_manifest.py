from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE_MANIFEST = (
    ROOT
    / "metadata"
    / "chbmit_v2_forward_bridge_manifest.csv"
)

OUT_CHUNKS = (
    ROOT
    / "metadata"
    / "chbmit_v3_event_centered_chunks.csv"
)

OUT_SUMMARY = (
    ROOT
    / "metadata"
    / "chbmit_v3_event_centered_chunk_summary.csv"
)

OUT_CONFIG = (
    ROOT
    / "metadata"
    / "chbmit_v3_event_centered_config.json"
)

MAIN_PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]


def contiguous_run_groups(values: np.ndarray) -> list[np.ndarray]:
    """Split sorted integer positions into contiguous runs."""
    if len(values) == 0:
        return []

    cuts = np.flatnonzero(np.diff(values) != 1) + 1
    return np.split(values, cuts)


def build_positive_chunks(
    train: pd.DataFrame,
    background_context_windows: int,
    min_background_context_windows: int,
    target_windows: int,
) -> list[dict]:
    rows: list[dict] = []

    positive = train[
        train["label_type"].eq("positive_preonset")
    ].copy()

    for (
        patient,
        recording,
        seizure_index,
    ), event in positive.groupby(
        [
            "patient",
            "recording",
            "associated_seizure_index",
        ],
        sort=True,
    ):
        event = event.sort_values("window_index").copy()

        sequence_id = int(
            event["forward_sequence_id_local"].iloc[0]
        )

        sequence = train[
            (train["patient"] == patient)
            & (train["recording"] == recording)
            & (
                train["forward_sequence_id_local"]
                == sequence_id
            )
        ].sort_values("window_index").reset_index(drop=True)

        positive_indices = np.flatnonzero(
            sequence["label_type"]
            .eq("positive_preonset")
            .to_numpy()
        )

        runs = contiguous_run_groups(positive_indices)

        if len(runs) != 1:
            raise RuntimeError(
                f"Expected exactly one positive run in "
                f"{patient}/{recording}/event={seizure_index}, "
                f"got {len(runs)}."
            )

        target_positions = runs[0]

        if len(target_positions) != target_windows:
            raise RuntimeError(
                f"Expected {target_windows} positive windows in "
                f"{patient}/{recording}/event={seizure_index}, "
                f"got {len(target_positions)}."
            )

        target_start_pos = int(target_positions[0])
        target_end_pos = int(target_positions[-1])

        # The segment immediately before the positive target contains
        # exactly 15 forward-only guard windows. We request 150 true
        # background windows *before* that guard bridge.
        guard_windows = 15
        requested_total_context = (
            background_context_windows + guard_windows
        )

        context_start_pos = max(
            0,
            target_start_pos - requested_total_context,
        )

        context = sequence.iloc[
            context_start_pos:target_start_pos
        ]

        target = sequence.iloc[
            target_start_pos : target_end_pos + 1
        ]

        n_guard = int(
            context["label_type"]
            .eq("excluded_preonset_guard")
            .sum()
        )

        if n_guard != guard_windows:
            raise RuntimeError(
                f"Positive chunk does not contain exactly "
                f"{guard_windows} guard windows in context: "
                f"{patient}/{recording}/event={seizure_index}, "
                f"found={n_guard}."
            )

        n_background_context = len(context) - n_guard

        if n_background_context < min_background_context_windows:
            raise RuntimeError(
                f"Insufficient true background context in "
                f"{patient}/{recording}/event={seizure_index}: "
                f"{n_background_context} < "
                f"{min_background_context_windows}."
            )

        if not target["label_type"].eq(
            "positive_preonset"
        ).all():
            raise RuntimeError(
                f"Positive target corrupted in "
                f"{patient}/{recording}/event={seizure_index}."
            )

        rows.append(
            {
                "chunk_id": (
                    f"{patient}__{Path(recording).stem}"
                    f"__event_{int(seizure_index)}__positive"
                ),
                "patient": patient,
                "recording": recording,
                "recording_index": int(
                    sequence["recording_index"].iloc[0]
                ),
                "split": "train",
                "chunk_type": "positive_event",
                "associated_seizure_index": int(seizure_index),
                "forward_sequence_id_local": sequence_id,
                "context_start_window_index": int(
                    context["window_index"].iloc[0]
                ),
                "context_end_window_index": int(
                    context["window_index"].iloc[-1]
                ),
                "target_start_window_index": int(
                    target["window_index"].iloc[0]
                ),
                "target_end_window_index": int(
                    target["window_index"].iloc[-1]
                ),
                "n_context_windows": int(len(context)),
                "n_background_context_windows": int(
                    n_background_context
                ),
                "n_guard_windows": n_guard,
                "n_target_windows": int(len(target)),
                "n_target_positive": int(
                    (target["forward_label"] == 1).sum()
                ),
                "n_target_negative": int(
                    (target["forward_label"] == 0).sum()
                ),
                "target_next_onset_sec_min": float(
                    target["next_onset_sec"].min()
                ),
                "source_path": sequence["path"].iloc[0],
            }
        )

    return rows


def build_negative_candidates(
    train: pd.DataFrame,
    background_context_windows: int,
    target_windows: int,
    safe_horizon_sec: float,
) -> list[dict]:
    candidates: list[dict] = []

    for (
        patient,
        recording,
        sequence_id,
    ), sequence in train.groupby(
        [
            "patient",
            "recording",
            "forward_sequence_id_local",
        ],
        sort=True,
    ):
        sequence = sequence.sort_values(
            "window_index"
        ).reset_index(drop=True)

        labels = sequence["forward_label"].to_numpy(
            dtype=np.int8
        )

        label_types = sequence["label_type"].to_numpy()
        next_onset = sequence["next_onset_sec"].to_numpy(
            dtype=np.float64
        )

        for target_start_pos in range(
            background_context_windows,
            len(sequence) - target_windows + 1,
        ):
            target_end_pos = (
                target_start_pos + target_windows
            )

            target_labels = labels[
                target_start_pos:target_end_pos
            ]

            target_types = label_types[
                target_start_pos:target_end_pos
            ]

            target_next_onset = next_onset[
                target_start_pos:target_end_pos
            ]

            # Strictly stable negative target:
            # all windows must be evaluable negative candidates and
            # at least safe_horizon_sec from the next onset if an onset exists.
            if not np.all(target_labels == 0):
                continue

            if not np.all(
                target_types == "negative_candidate"
            ):
                continue

            onset_safe = (
                np.isnan(target_next_onset)
                | (
                    target_next_onset
                    >= safe_horizon_sec
                )
            )

            if not np.all(onset_safe):
                continue

            context = sequence.iloc[
                target_start_pos - background_context_windows:
                target_start_pos
            ]

            # Context must not include ictal/postictal because those rows
            # should already terminate the forward sequence; this is a
            # defensive assertion.
            if context["forward_label"].lt(0).any():
                continue

            target = sequence.iloc[
                target_start_pos:target_end_pos
            ]

            candidates.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "recording_index": int(
                        sequence["recording_index"].iloc[0]
                    ),
                    "split": "train",
                    "forward_sequence_id_local": int(sequence_id),
                    "context_start_window_index": int(
                        context["window_index"].iloc[0]
                    ),
                    "context_end_window_index": int(
                        context["window_index"].iloc[-1]
                    ),
                    "target_start_window_index": int(
                        target["window_index"].iloc[0]
                    ),
                    "target_end_window_index": int(
                        target["window_index"].iloc[-1]
                    ),
                    "n_context_windows": int(len(context)),
                    "n_background_context_windows": int(
                        len(context)
                    ),
                    "n_guard_windows": int(
                        context["label_type"]
                        .eq("excluded_preonset_guard")
                        .sum()
                    ),
                    "n_target_windows": int(len(target)),
                    "n_target_positive": 0,
                    "n_target_negative": int(len(target)),
                    "target_next_onset_sec_min": float(
                        np.nanmin(target_next_onset)
                    )
                    if np.any(~np.isnan(target_next_onset))
                    else np.nan,
                    "source_path": sequence["path"].iloc[0],
                }
            )

    return candidates


def select_negative_chunks(
    positive_chunks: list[dict],
    negative_candidates: list[dict],
    negative_chunks_per_positive: int,
    seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed)

    candidates_by_patient: dict[str, list[dict]] = {}

    for candidate in negative_candidates:
        candidates_by_patient.setdefault(
            str(candidate["patient"]),
            [],
        ).append(candidate)

    selected: list[dict] = []

    positive_by_patient: dict[str, list[dict]] = {}

    for chunk in positive_chunks:
        positive_by_patient.setdefault(
            str(chunk["patient"]),
            [],
        ).append(chunk)

    for patient, events in positive_by_patient.items():
        candidates = candidates_by_patient.get(patient, [])

        required = len(events) * negative_chunks_per_positive

        if len(candidates) < required:
            raise RuntimeError(
                f"Not enough negative chunks for {patient}: "
                f"required={required}, available={len(candidates)}."
            )

        permutation = rng.permutation(len(candidates))

        chosen: list[dict] = []
        occupied_targets: dict[
            tuple[str, int],
            set[int],
        ] = {}

        for candidate_index in permutation:
            candidate = candidates[int(candidate_index)]

            key = (
                str(candidate["recording"]),
                int(candidate["forward_sequence_id_local"]),
            )

            occupied = occupied_targets.setdefault(key, set())

            target_range = set(
                range(
                    int(candidate["target_start_window_index"]),
                    int(candidate["target_end_window_index"]) + 1,
                )
            )

            # Avoid duplicated target windows across selected negative chunks.
            if occupied.intersection(target_range):
                continue

            occupied.update(target_range)
            chosen.append(candidate)

            if len(chosen) == required:
                break

        if len(chosen) < required:
            raise RuntimeError(
                f"Unable to select non-overlapping negative chunks for "
                f"{patient}: selected={len(chosen)}, required={required}."
            )

        for index, chunk in enumerate(chosen):
            chunk = dict(chunk)
            chunk["chunk_id"] = (
                f"{patient}__{Path(chunk['recording']).stem}"
                f"__negative_{index:04d}"
            )
            chunk["chunk_type"] = "stable_negative"
            chunk["associated_seizure_index"] = -1
            selected.append(chunk)

    return selected


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--background-context-windows",
        type=int,
        default=150,
        help=(
            "Requested true background context before the 15-window "
            "guard bridge; default 150 = 5 minutes."
        ),
    )

    parser.add_argument(
        "--min-background-context-windows",
        type=int,
        default=60,
        help=(
            "Minimum true background context for events near recording "
            "starts; default 60 = 2 minutes."
        ),
    )

    parser.add_argument(
        "--target-windows",
        type=int,
        default=15,
        help="Target length; default 15 = 30 seconds.",
    )

    parser.add_argument(
        "--negative-chunks-per-positive",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--safe-horizon-sec",
        type=float,
        default=300.0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260630,
    )

    args = parser.parse_args()

    if (
        args.background_context_windows
        < args.min_background_context_windows
    ):
        raise ValueError(
            "background-context-windows must be >= "
            "min-background-context-windows."
        )

    if not SOURCE_MANIFEST.exists():
        raise FileNotFoundError(
            f"Missing source manifest: {SOURCE_MANIFEST}"
        )

    frame = pd.read_csv(SOURCE_MANIFEST)

    required = {
        "patient",
        "recording",
        "recording_index",
        "path",
        "split",
        "window_index",
        "forward_sequence_id_local",
        "forward_include",
        "forward_label",
        "label_type",
        "next_onset_sec",
        "associated_seizure_index",
    }

    missing = required - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"Source manifest missing columns: {sorted(missing)}"
        )

    train = frame[
        frame["patient"].isin(MAIN_PATIENTS)
        & frame["split"].eq("train")
        & frame["forward_include"].astype(bool)
    ].copy()

    train = train.sort_values(
        [
            "patient",
            "recording_index",
            "recording",
            "window_index",
        ]
    ).reset_index(drop=True)

    positive_chunks = build_positive_chunks(
        train=train,
        background_context_windows=(
            args.background_context_windows
        ),
        min_background_context_windows=(
            args.min_background_context_windows
        ),
        target_windows=args.target_windows,
    )

    negative_candidates = build_negative_candidates(
        train=train,
        background_context_windows=(
            args.background_context_windows
        ),
        target_windows=args.target_windows,
        safe_horizon_sec=args.safe_horizon_sec,
    )

    negative_chunks = select_negative_chunks(
        positive_chunks=positive_chunks,
        negative_candidates=negative_candidates,
        negative_chunks_per_positive=(
            args.negative_chunks_per_positive
        ),
        seed=args.seed,
    )

    chunks = pd.DataFrame(
        positive_chunks + negative_chunks
    ).sort_values(
        [
            "patient",
            "chunk_type",
            "recording_index",
            "target_start_window_index",
        ]
    ).reset_index(drop=True)

    if chunks["chunk_id"].duplicated().any():
        raise RuntimeError("Duplicated chunk_id detected.")

    positive = chunks[
        chunks["chunk_type"].eq("positive_event")
    ]

    negative = chunks[
        chunks["chunk_type"].eq("stable_negative")
    ]

    if not np.all(positive["n_target_positive"] == args.target_windows):
        raise RuntimeError(
            "Positive target does not contain the requested number "
            "of positive windows."
        )

    if not np.all(negative["n_target_negative"] == args.target_windows):
        raise RuntimeError(
            "Negative target does not contain the requested number "
            "of negative windows."
        )

    if not np.all(positive["n_guard_windows"] == 15):
        raise RuntimeError(
            "At least one positive chunk lost its full guard bridge."
        )

    OUT_CHUNKS.parent.mkdir(parents=True, exist_ok=True)

    chunks.to_csv(OUT_CHUNKS, index=False)

    summary = (
        chunks.groupby(
            ["patient", "chunk_type"],
            as_index=False,
        )
        .agg(
            n_chunks=("chunk_id", "size"),
            n_context_windows=("n_context_windows", "sum"),
            n_guard_windows=("n_guard_windows", "sum"),
            n_target_windows=("n_target_windows", "sum"),
            n_target_positive=("n_target_positive", "sum"),
            n_target_negative=("n_target_negative", "sum"),
        )
    )

    summary.to_csv(OUT_SUMMARY, index=False)

    config = {
        "protocol_name": (
            "v3_event_centered_continuous_memory"
        ),
        "source_manifest": str(SOURCE_MANIFEST),
        "background_context_windows": int(
            args.background_context_windows
        ),
        "min_background_context_windows": int(
            args.min_background_context_windows
        ),
        "target_windows": int(args.target_windows),
        "negative_chunks_per_positive": int(
            args.negative_chunks_per_positive
        ),
        "safe_horizon_sec": float(args.safe_horizon_sec),
        "selection_seed": int(args.seed),
        "semantics": {
            "context": (
                "forward-only warmup; no target loss"
            ),
            "guard": (
                "forward-only bridge; no target loss"
            ),
            "positive_target": (
                "supervised pre-onset target windows"
            ),
            "negative_target": (
                "supervised stable negative target windows"
            ),
        },
    }

    OUT_CONFIG.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== V3 EVENT-CENTERED CHUNK MANIFEST =====")
    print(f"Train forward-visible windows: {len(train):,}")
    print(f"Positive event chunks: {len(positive):,}")
    print(f"Negative chunks: {len(negative):,}")
    print(
        "Negative/positive chunk ratio: "
        f"{len(negative) / max(len(positive), 1):.2f}"
    )

    print("\n===== CHUNK SUMMARY =====")
    print(summary.to_string(index=False))

    print("\n===== POSITIVE CHUNK QA =====")
    print(
        positive[
            [
                "patient",
                "recording",
                "associated_seizure_index",
                "n_context_windows",
                "n_background_context_windows",
                "n_guard_windows",
                "n_target_windows",
                "n_target_positive",
                "context_start_window_index",
                "target_start_window_index",
                "target_end_window_index",
            ]
        ].to_string(index=False)
    )

    print("\n===== NEGATIVE CHUNK QA SAMPLE =====")
    print(
        negative[
            [
                "patient",
                "recording",
                "n_context_windows",
                "n_target_windows",
                "target_start_window_index",
                "target_end_window_index",
                "target_next_onset_sec_min",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved chunks: {OUT_CHUNKS}")
    print(f"[OK] Saved summary: {OUT_SUMMARY}")
    print(f"[OK] Saved config: {OUT_CONFIG}")


if __name__ == "__main__":
    main()
