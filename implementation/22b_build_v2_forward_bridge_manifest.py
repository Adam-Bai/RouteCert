from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE_MANIFEST = (
    ROOT
    / "metadata"
    / "chbmit_main_window_manifest.csv"
)

SAMPLING_MANIFEST = (
    ROOT
    / "metadata"
    / "chbmit_main_window_sampling_manifest.csv"
)

OUT_FORWARD = (
    ROOT
    / "metadata"
    / "chbmit_v2_forward_bridge_manifest.csv"
)

OUT_SAMPLING = (
    ROOT
    / "metadata"
    / "chbmit_v2_loss_sampling_manifest.csv"
)

FORWARD_TYPES = {
    "negative_candidate",
    "excluded_preonset_guard",
    "positive_preonset",
}

EVAL_TYPES = {
    "negative_candidate",
    "positive_preonset",
}

HARD_BREAK_TYPES = {
    "excluded_onset_boundary",
    "excluded_ictal",
    "excluded_postictal",
}

EPS = 1e-6


def detect_training_selection_column(
    sampling: pd.DataFrame,
) -> str:
    candidates = [
        "selected_for_training",
        "selected_train",
        "train_selected",
        "is_selected_for_training",
    ]

    for column in candidates:
        if column in sampling.columns:
            return column

    raise RuntimeError(
        "Could not find a training-selection column in "
        f"{SAMPLING_MANIFEST}. Available columns: "
        f"{sampling.columns.tolist()}"
    )


def build_forward_sequence_ids(
    group: pd.DataFrame,
) -> pd.Series:
    """
    Build sequence IDs inside one recording.

    A sequence contains all forward-visible windows, including guard windows.
    Any hard-excluded interval interrupts continuity.

    Sequence IDs are local to one recording. The final manifest also includes
    a globally unique sequence key.
    """
    group = group.sort_values("window_index").copy()

    sequence = np.full(len(group), -1, dtype=np.int32)

    active_sequence = -1
    previous_forward_window_index: int | None = None

    for row_position, (_, row) in enumerate(group.iterrows()):
        forward_include = bool(row["forward_include"])
        window_index = int(row["window_index"])

        if not forward_include:
            previous_forward_window_index = None
            continue

        contiguous = (
            previous_forward_window_index is not None
            and window_index == previous_forward_window_index + 1
        )

        if not contiguous:
            active_sequence += 1

        sequence[row_position] = active_sequence
        previous_forward_window_index = window_index

    return pd.Series(sequence, index=group.index)


def main() -> None:
    if not SOURCE_MANIFEST.exists():
        raise FileNotFoundError(
            f"Missing source manifest: {SOURCE_MANIFEST}"
        )

    if not SAMPLING_MANIFEST.exists():
        raise FileNotFoundError(
            f"Missing sampling manifest: {SAMPLING_MANIFEST}"
        )

    base = pd.read_csv(SOURCE_MANIFEST)
    sampling = pd.read_csv(SAMPLING_MANIFEST)

    required_base = {
        "patient",
        "recording",
        "recording_index",
        "path",
        "split",
        "window_index",
        "window_start_sec",
        "window_end_sec",
        "label_binary",
        "label_type",
    }

    missing_base = required_base - set(base.columns)

    if missing_base:
        raise RuntimeError(
            f"Source manifest missing columns: {sorted(missing_base)}"
        )

    selected_column = detect_training_selection_column(sampling)

    merge_keys = [
        "patient",
        "recording",
        "window_index",
    ]

    missing_sampling = set(merge_keys + [selected_column]) - set(
        sampling.columns
    )

    if missing_sampling:
        raise RuntimeError(
            f"Sampling manifest missing columns: "
            f"{sorted(missing_sampling)}"
        )

    selection = sampling[
        merge_keys + [selected_column]
    ].copy()

    selection = selection.rename(
        columns={
            selected_column: "selected_for_training_v1",
        }
    )

    if selection.duplicated(merge_keys).any():
        duplicated = selection.loc[
            selection.duplicated(merge_keys, keep=False),
            merge_keys,
        ].head(10)

        raise RuntimeError(
            "Sampling manifest has duplicate join keys:\n"
            f"{duplicated.to_string(index=False)}"
        )

    frame = base.merge(
        selection,
        on=merge_keys,
        how="left",
        validate="one_to_one",
    )

    frame["forward_include"] = frame["label_type"].isin(
        FORWARD_TYPES
    )

    frame["eval_include"] = frame["label_type"].isin(EVAL_TYPES)

    frame["is_guard_bridge"] = (
        frame["label_type"] == "excluded_preonset_guard"
    )

    frame["is_hard_break"] = frame["label_type"].isin(
        HARD_BREAK_TYPES
    )

    frame["forward_label"] = np.select(
        [
            frame["label_type"].eq("negative_candidate"),
            frame["label_type"].eq("positive_preonset"),
        ],
        [
            0,
            1,
        ],
        default=-1,
    ).astype(np.int8)

    # Training loss is preserved exactly from v1 sampling.
    # Guard is explicitly excluded, even if any merge anomaly occurs.
    frame["selected_for_training"] = (
        frame["selected_for_training_v1"]
        .fillna(False)
        .astype(bool)
        & frame["label_type"].isin(EVAL_TYPES)
        & frame["split"].eq("train")
    )

    frame["loss_include"] = frame[
        "selected_for_training"
    ].astype(bool)

    # v2 sequence assignment:
    # background -> guard -> positive stays continuous.
    # onset boundary / ictal / postictal create a hard break.
    sequence_parts = []

    for _, recording_frame in frame.groupby(
        ["patient", "recording"],
        sort=False,
    ):
        sequence_parts.append(
            build_forward_sequence_ids(recording_frame)
        )

    frame["forward_sequence_id_local"] = (
        pd.concat(sequence_parts)
        .sort_index()
        .astype(np.int32)
    )

    frame["forward_sequence_key"] = np.where(
        frame["forward_sequence_id_local"] >= 0,
        (
            frame["patient"].astype(str)
            + "::"
            + frame["recording"].astype(str)
            + "::seq"
            + frame["forward_sequence_id_local"]
            .astype(str)
        ),
        "",
    )

    # Ensure all guard windows attach to a forward sequence.
    invalid_guard = frame[
        frame["is_guard_bridge"]
        & (
            ~frame["forward_include"]
            | frame["forward_sequence_id_local"].lt(0)
        )
    ]

    if len(invalid_guard) > 0:
        raise RuntimeError(
            "Some guard windows were not assigned to a forward sequence:\n"
            f"{invalid_guard.head(20).to_string(index=False)}"
        )

    # Ensure no guard is evaluated or optimized.
    illegal_guard_use = frame[
        frame["is_guard_bridge"]
        & (
            frame["eval_include"]
            | frame["loss_include"]
            | frame["selected_for_training"]
        )
    ]

    if len(illegal_guard_use) > 0:
        raise RuntimeError(
            "Guard windows leaked into eval/loss:\n"
            f"{illegal_guard_use.head(20).to_string(index=False)}"
        )

    # Positive and negative windows used for v1 evaluation must remain eval-visible.
    eval_label_mismatch = frame[
        frame["eval_include"]
        & frame["forward_label"].lt(0)
    ]

    if len(eval_label_mismatch) > 0:
        raise RuntimeError(
            "Eval-visible rows do not have valid binary labels:\n"
            f"{eval_label_mismatch.head(20).to_string(index=False)}"
        )

    # A positive segment must have immediately preceding forward-visible guard
    # windows unless it begins at a recording boundary.
    positive_rows = frame[
        frame["label_type"].eq("positive_preonset")
    ].copy()

    predecessor = frame[
        [
            "patient",
            "recording",
            "window_index",
            "label_type",
            "forward_sequence_id_local",
        ]
    ].copy()

    predecessor["window_index"] += 1
    predecessor = predecessor.rename(
        columns={
            "label_type": "previous_label_type",
            "forward_sequence_id_local": "previous_sequence_id",
        }
    )

    positive_check = positive_rows.merge(
        predecessor,
        on=["patient", "recording", "window_index"],
        how="left",
        validate="one_to_one",
    )

    first_positive = positive_check.sort_values(
        ["patient", "recording", "window_index"]
    ).groupby(
        ["patient", "recording", "associated_seizure_index"],
        as_index=False,
    ).first()

    missing_guard_before_positive = first_positive[
        ~first_positive["previous_label_type"].eq(
            "excluded_preonset_guard"
        )
    ]

    if len(missing_guard_before_positive) > 0:
        print(
            "\n[WARN] Some first positive windows are not immediately "
            "preceded by a guard window."
        )
        print(
            missing_guard_before_positive[
                [
                    "patient",
                    "recording",
                    "associated_seizure_index",
                    "window_index",
                    "previous_label_type",
                ]
            ].to_string(index=False)
        )

    forward = frame[
        frame["forward_include"]
    ].copy()

    forward = forward.sort_values(
        [
            "patient",
            "recording_index",
            "recording",
            "window_index",
        ]
    ).reset_index(drop=True)

    OUT_FORWARD.parent.mkdir(parents=True, exist_ok=True)

    forward.to_csv(
        OUT_FORWARD,
        index=False,
    )

    # Loss/evaluation manifest retains only rows that can have labels.
    loss_sampling = forward[
        forward["eval_include"]
    ].copy()

    loss_sampling.to_csv(
        OUT_SAMPLING,
        index=False,
    )

    print("\n===== V2 FORWARD-BRIDGE MANIFEST =====")
    print(f"Source rows: {len(frame):,}")
    print(f"Forward-visible rows: {len(forward):,}")
    print(f"Eval-visible rows: {len(loss_sampling):,}")
    print(
        "Training-selected rows: "
        f"{int(forward['selected_for_training'].sum()):,}"
    )

    print("\n===== WINDOW ROLE COUNTS =====")
    print(
        frame.groupby(
            ["label_type", "forward_include", "eval_include"],
            dropna=False,
        )
        .size()
        .reset_index(name="n")
        .to_string(index=False)
    )

    print("\n===== FORWARD SEQUENCE SUMMARY =====")
    sequence_summary = (
        forward.groupby(
            [
                "patient",
                "recording",
                "forward_sequence_id_local",
            ],
            as_index=False,
        )
        .agg(
            n_windows=("window_index", "size"),
            n_guard=("is_guard_bridge", "sum"),
            n_positive=(
                "forward_label",
                lambda x: int((x == 1).sum()),
            ),
            n_train_selected=("selected_for_training", "sum"),
            start_window=("window_index", "min"),
            end_window=("window_index", "max"),
        )
    )

    print(
        sequence_summary[
            [
                "n_windows",
                "n_guard",
                "n_positive",
                "n_train_selected",
            ]
        ]
        .describe()
        .to_string()
    )

    print("\n===== POSITIVE/GUARD CONTINUITY CHECK =====")
    print(
        first_positive[
            [
                "patient",
                "recording",
                "associated_seizure_index",
                "window_index",
                "previous_label_type",
                "forward_sequence_id_local",
                "previous_sequence_id",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved forward manifest: {OUT_FORWARD}")
    print(f"[OK] Saved loss/eval manifest: {OUT_SAMPLING}")


if __name__ == "__main__":
    main()
