from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT
    / "results"
    / "fresh_remember_counterfactual_v1"
    / "test_window_counterfactual_actions.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "fresh_remember_counterfactual_v1"
    / "temporal_action_landscapes_v2"
)

SUMMARY_PATH = (
    ROOT
    / "results"
    / "fresh_remember_counterfactual_v1"
    / "temporal_action_landscapes"
    / "recording_action_loss_summary.csv"
)

ROLLING_WINDOWS = 15

CASE_RECORDINGS = [
    ("chb03", "chb03_36.edf"),
    ("chb08", "chb08_13.edf"),
    ("chb10", "chb10_89.edf"),
    ("chb05", "chb05_17.edf"),
    ("chb10", "chb10_38.edf"),
]


def add_causal_smoothed_gap(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a trailing rolling loss gap within each valid sequence.

    This avoids both:
    1. crossing sequence boundaries;
    2. leaking future windows into the smoothing signal.
    """
    parts = []

    for _, seq in df.groupby(
        ["patient", "recording", "sequence_id"],
        sort=False,
    ):
        seq = seq.sort_values("window_index").copy()

        seq["causal_smoothed_gap"] = (
            seq["loss_gap_fresh_minus_remember"]
            .rolling(
                window=ROLLING_WINDOWS,
                min_periods=1,
            )
            .mean()
        )

        parts.append(seq)

    return pd.concat(parts, ignore_index=True)


def shade_positive_intervals(
    axis: plt.Axes,
    frame: pd.DataFrame,
    label_once: bool,
) -> bool:
    positive = frame[frame["label"] == 1].sort_values("window_start_sec")

    if positive.empty:
        return label_once

    starts = positive["window_start_sec"].to_numpy()
    ends = positive["window_end_sec"].to_numpy()

    current_start = starts[0]
    current_end = ends[0]

    for start, end in zip(starts[1:], ends[1:]):
        if start <= current_end + 2.01:
            current_end = max(current_end, end)
        else:
            axis.axvspan(
                current_start,
                current_end,
                alpha=0.18,
                label="pre-onset positive" if label_once else None,
            )
            label_once = False
            current_start = start
            current_end = end

    axis.axvspan(
        current_start,
        current_end,
        alpha=0.18,
        label="pre-onset positive" if label_once else None,
    )

    return False


def plot_sequence_lines(
    axis: plt.Axes,
    frame: pd.DataFrame,
    y_column: str,
    label: str,
    linewidth: float = 1.0,
) -> None:
    """Plot each valid sequence separately so no gap is interpolated."""
    first = True

    for _, seq in frame.groupby("sequence_id", sort=True):
        seq = seq.sort_values("window_index")

        axis.plot(
            seq["window_end_sec"],
            seq[y_column],
            linewidth=linewidth,
            label=label if first else None,
        )

        first = False


def plot_case(frame: pd.DataFrame, out_path: Path) -> None:
    frame = frame.sort_values(
        ["sequence_id", "window_index"]
    ).copy()

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(15, 11),
        sharex=True,
        constrained_layout=True,
    )

    positive_label_available = True

    # Panel 1: probabilities
    plot_sequence_lines(
        axes[0],
        frame,
        "p_fresh",
        "Fresh probability",
    )
    plot_sequence_lines(
        axes[0],
        frame,
        "p_remember",
        "Remember probability",
    )

    positive_label_available = shade_positive_intervals(
        axes[0],
        frame,
        positive_label_available,
    )

    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Risk probability")
    axes[0].legend(loc="upper right")

    # Panel 2: losses
    plot_sequence_lines(
        axes[1],
        frame,
        "loss_fresh",
        "Fresh loss",
        linewidth=0.85,
    )
    plot_sequence_lines(
        axes[1],
        frame,
        "loss_remember",
        "Remember loss",
        linewidth=0.85,
    )

    shade_positive_intervals(axes[1], frame, False)

    axes[1].set_ylabel("Binary log loss")
    axes[1].legend(loc="upper right")

    # Panel 3: causal smoothed gap
    plot_sequence_lines(
        axes[2],
        frame,
        "causal_smoothed_gap",
        "Fresh loss - Remember loss",
        linewidth=1.0,
    )

    axes[2].axhline(
        0.0,
        linewidth=0.8,
    )

    shade_positive_intervals(axes[2], frame, False)

    axes[2].set_ylabel("Causal smoothed loss gap")
    axes[2].legend(loc="upper right")

    # Panel 4: two-way instantaneous hindsight oracle
    first = True

    for _, seq in frame.groupby("sequence_id", sort=True):
        seq = seq.sort_values("window_index")

        fresh_action = np.where(
            seq["oracle_action_2way"].eq("fresh"),
            1.0,
            0.0,
        )

        axes[3].step(
            seq["window_end_sec"],
            fresh_action,
            where="mid",
            linewidth=0.9,
            label=(
                "2-way instantaneous oracle: "
                "Fresh=1, Remember=0"
                if first
                else None
            ),
        )

        first = False

    positive = frame[frame["label"] == 1]

    if not positive.empty:
        axes[3].scatter(
            positive["window_end_sec"],
            np.full(len(positive), 1.08),
            marker="|",
            s=80,
            label="pre-onset window",
        )

    # Visualize actual sequence breaks, not false continuous transitions.
    for _, seq in frame.groupby("sequence_id", sort=True):
        start_time = float(seq["window_end_sec"].min())

        if start_time > float(frame["window_end_sec"].min()):
            for axis in axes:
                axis.axvline(
                    start_time,
                    linestyle=":",
                    linewidth=0.7,
                    alpha=0.8,
                )

    axes[3].set_ylim(-0.10, 1.20)
    axes[3].set_yticks([0.0, 1.0])
    axes[3].set_yticklabels(["Remember", "Fresh"])
    axes[3].set_ylabel("Oracle action")
    axes[3].set_xlabel("Time within recording (seconds)")
    axes[3].legend(loc="upper right")

    patient = frame["patient"].iloc[0]
    recording = frame["recording"].iloc[0]

    fig.suptitle(
        f"{patient} / {recording}: "
        "Sequence-Aware Temporal Action-Loss Landscape",
        fontsize=13,
    )

    fig.savefig(
        out_path,
        dpi=240,
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing: {INPUT_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    df = add_causal_smoothed_gap(df)

    df.to_csv(
        OUT_DIR / "sequence_aware_counterfactual_table.csv",
        index=False,
    )

    generated = []

    for patient, recording in CASE_RECORDINGS:
        case = df[
            (df["patient"] == patient)
            & (df["recording"] == recording)
        ].copy()

        if case.empty:
            print(f"[WARN] Missing case: {patient}/{recording}")
            continue

        out_path = (
            OUT_DIR
            / f"{patient}_{Path(recording).stem}_sequence_aware.png"
        )

        plot_case(case, out_path)
        generated.append(out_path)

    print("\n===== SEQUENCE-AWARE LANDSCAPES =====")
    for path in generated:
        print(path)

    print(
        "\n[OK] No trajectory is interpolated across "
        "sequence boundaries or excluded intervals."
    )


if __name__ == "__main__":
    main()
