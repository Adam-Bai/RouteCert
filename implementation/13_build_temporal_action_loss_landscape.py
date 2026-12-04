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
    / "temporal_action_landscapes"
)

ROLLING_WINDOWS = 15
MIN_CASE_POSITIVES = 1
N_CASES = 6


def rolling_gap(frame: pd.DataFrame) -> pd.Series:
    """Smooth loss gap within one contiguous sequence only."""
    return (
        frame["loss_gap_fresh_minus_remember"]
        .rolling(
            window=ROLLING_WINDOWS,
            center=True,
            min_periods=1,
        )
        .mean()
    )


def add_smoothed_gap(df: pd.DataFrame) -> pd.DataFrame:
    parts = []

    for _, group in df.groupby(
        ["patient", "recording", "sequence_id"],
        sort=False,
    ):
        group = group.sort_values("window_index").copy()
        group["smoothed_loss_gap"] = rolling_gap(group)
        parts.append(group)

    return pd.concat(parts, ignore_index=True)


def build_recording_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (patient, recording), group in df.groupby(
        ["patient", "recording"],
        sort=True,
    ):
        fresh_oracle = group["oracle_action_2way"].eq("fresh")
        positive = group["label"].eq(1)

        rows.append(
            {
                "patient": patient,
                "recording": recording,
                "recording_index": int(group["recording_index"].iloc[0]),
                "n_windows": len(group),
                "n_positive_windows": int(positive.sum()),
                "fresh_oracle_fraction": float(fresh_oracle.mean()),
                "fresh_oracle_positive_fraction": float(
                    fresh_oracle[positive].mean()
                )
                if positive.any()
                else np.nan,
                "mean_loss_fresh": float(group["loss_fresh"].mean()),
                "mean_loss_remember": float(
                    group["loss_remember"].mean()
                ),
                "mean_fresh_advantage": float(
                    -group["loss_gap_fresh_minus_remember"].mean()
                ),
                "max_fresh_advantage": float(
                    -group["loss_gap_fresh_minus_remember"].min()
                ),
                "mean_remember_regret": float(
                    group["remember_regret_2way"].mean()
                ),
                "max_remember_regret": float(
                    group["remember_regret_2way"].max()
                ),
            }
        )

    result = pd.DataFrame(rows)

    return result.sort_values(
        [
            "mean_remember_regret",
            "fresh_oracle_positive_fraction",
            "max_fresh_advantage",
        ],
        ascending=False,
    ).reset_index(drop=True)


def shade_positive_intervals(ax: plt.Axes, group: pd.DataFrame) -> None:
    positive = group[group["label"] == 1].sort_values("window_start_sec")

    if positive.empty:
        return

    starts = positive["window_start_sec"].to_numpy()
    ends = positive["window_end_sec"].to_numpy()

    start_current = starts[0]
    end_current = ends[0]

    for start, end in zip(starts[1:], ends[1:]):
        if start <= end_current + 2.01:
            end_current = max(end_current, end)
        else:
            ax.axvspan(
                start_current,
                end_current,
                alpha=0.18,
            )
            start_current = start
            end_current = end

    ax.axvspan(
        start_current,
        end_current,
        alpha=0.18,
        label="pre-onset positive",
    )


def plot_case(group: pd.DataFrame, output_path: Path) -> None:
    group = group.sort_values(
        ["sequence_id", "window_index"]
    ).copy()

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(15, 11),
        sharex=True,
        constrained_layout=True,
    )

    x = group["window_end_sec"].to_numpy()

    axes[0].plot(
        x,
        group["p_fresh"],
        linewidth=1.0,
        label="Fresh probability",
    )
    axes[0].plot(
        x,
        group["p_remember"],
        linewidth=1.0,
        label="Remember probability",
    )
    shade_positive_intervals(axes[0], group)
    axes[0].set_ylabel("Risk probability")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="upper right")
    axes[0].set_title(
        f"{group['patient'].iloc[0]} / "
        f"{group['recording'].iloc[0]}: "
        "Temporal Action-Loss Landscape"
    )

    axes[1].plot(
        x,
        group["loss_fresh"],
        linewidth=0.8,
        label="Fresh loss",
    )
    axes[1].plot(
        x,
        group["loss_remember"],
        linewidth=0.8,
        label="Remember loss",
    )
    shade_positive_intervals(axes[1], group)
    axes[1].set_ylabel("Binary log loss")
    axes[1].legend(loc="upper right")

    axes[2].plot(
        x,
        group["smoothed_loss_gap"],
        linewidth=1.0,
        label="Fresh loss - Remember loss",
    )
    axes[2].axhline(0.0, linewidth=0.8)
    shade_positive_intervals(axes[2], group)
    axes[2].set_ylabel("Smoothed loss gap")
    axes[2].legend(loc="upper right")

    oracle = np.where(
        group["oracle_action_2way"].eq("fresh"),
        1.0,
        0.0,
    )

    axes[3].step(
        x,
        oracle,
        where="mid",
        linewidth=1.0,
        label="2-way oracle: Fresh=1, Remember=0",
    )
    axes[3].scatter(
        x[group["label"].to_numpy() == 1],
        np.full(int(group["label"].sum()), 1.08),
        marker="|",
        s=80,
        label="pre-onset window",
    )
    axes[3].set_ylim(-0.1, 1.2)
    axes[3].set_yticks([0.0, 1.0])
    axes[3].set_yticklabels(["Remember", "Fresh"])
    axes[3].set_ylabel("Oracle action")
    axes[3].set_xlabel("Time within recording (seconds)")
    axes[3].legend(loc="upper right")

    for axis in axes:
        for seq_id, seq in group.groupby("sequence_id"):
            seq_start = seq["window_end_sec"].min()
            if seq_start > group["window_end_sec"].min():
                axis.axvline(seq_start, linestyle=":", linewidth=0.6)

    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing counterfactual table: {INPUT_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    required = {
        "patient",
        "recording",
        "recording_index",
        "window_index",
        "window_start_sec",
        "window_end_sec",
        "sequence_id",
        "label",
        "p_fresh",
        "p_remember",
        "loss_fresh",
        "loss_remember",
        "loss_gap_fresh_minus_remember",
        "oracle_action_2way",
        "remember_regret_2way",
    }

    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing columns: {sorted(missing)}")

    df = add_smoothed_gap(df)

    summary = build_recording_summary(df)

    summary_path = OUT_DIR / "recording_action_loss_summary.csv"
    summary.to_csv(summary_path, index=False)

    candidate_summary = summary[
        summary["n_positive_windows"] >= MIN_CASE_POSITIVES
    ].copy()

    cases = candidate_summary.head(N_CASES)

    for _, row in cases.iterrows():
        case = df[
            (df["patient"] == row["patient"])
            & (df["recording"] == row["recording"])
        ].copy()

        filename = (
            f"{row['patient']}_{Path(row['recording']).stem}"
            "_action_loss_landscape.png"
        )

        plot_case(case, OUT_DIR / filename)

    print("\n===== TEMPORAL ACTION-LOSS LANDSCAPE =====")
    print("Top candidate recordings:")
    print(
        cases[
            [
                "patient",
                "recording",
                "n_positive_windows",
                "fresh_oracle_fraction",
                "fresh_oracle_positive_fraction",
                "mean_remember_regret",
                "max_remember_regret",
            ]
        ].to_string(index=False)
    )

    print(f"\n[OK] Recording summary: {summary_path}")
    print(f"[OK] Case-study plots:   {OUT_DIR}")


if __name__ == "__main__":
    main()
