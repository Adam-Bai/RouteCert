from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "paper_data" / "natural_boundary_eeg_evidence.json"
OUT_DIR = ROOT / "figures"

OUT_PDF = OUT_DIR / "fig_natural_boundary_eeg.pdf"
OUT_PNG = OUT_DIR / "fig_natural_boundary_eeg.png"

C_RETRIEVE = "#3B73AF"
C_REPAIR = "#3C8D5A"
C_RESET = "#C36A2D"
C_GRID = "#D9D9D9"
C_TEXT = "#202020"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.10,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="top",
    )


def draw_natural_traffic(ax, data: dict) -> None:
    panel_label(ax, "A")

    regions = [
        "Retrieve oracle",
        "Repair oracle",
        "Reset oracle",
    ]

    actions = [
        "Retrieve",
        "Repair",
        "Reset",
    ]

    colors = [
        C_RETRIEVE,
        C_REPAIR,
        C_RESET,
    ]

    x = np.arange(len(regions))
    width = 0.22

    for action_idx, (action, color) in enumerate(zip(actions, colors)):
        values = [
            data["natural_traffic_action_landscape"][region][action]
            for region in regions
        ]

        bars = ax.bar(
            x + (action_idx - 1) * width,
            values,
            width,
            color=color,
            edgecolor="white",
            linewidth=0.9,
            label=action,
            zorder=3,
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 3.0,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.7,
                color=C_TEXT,
            )

    fractions = data["natural_traffic_oracle_fraction"]
    labels = [
        f"Retrieve\n({fractions['Retrieve oracle'] * 100:.1f}%)",
        f"Repair\n({fractions['Repair oracle'] * 100:.1f}%)",
        f"Reset\n({fractions['Reset oracle'] * 100:.1f}%)",
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Conditional path loss")
    ax.set_title(
        "Natural traffic: action geometry exists",
        fontsize=12,
        fontweight="bold",
        pad=11,
    )

    ax.grid(
        axis="y",
        linestyle=":",
        color=C_GRID,
        linewidth=0.8,
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper left",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.0, 1.01),
        handlelength=1.8,
        columnspacing=1.2,
    )

    ax.text(
        0.5,
        -0.20,
        "Repair is lowest-loss within its conditional oracle region.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        color=C_REPAIR,
    )


def draw_eeg_alignment(ax, data: dict) -> None:
    panel_label(ax, "B")

    rows = [
        "Intended Retrieve",
        "Intended Repair",
        "Intended Reset",
    ]

    cols = [
        "Retrieve oracle",
        "Repair oracle",
        "Reset oracle",
    ]

    matrix = np.array(
        [
            [
                data["eeg_patient_disjoint_alignment"][row][col]
                for col in cols
            ]
            for row in rows
        ],
        dtype=float,
    )

    row_totals = matrix.sum(axis=1, keepdims=True)
    proportions = matrix / row_totals

    image = ax.imshow(
        proportions,
        cmap="Greens",
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
    )

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            count = int(matrix[i, j])
            prop = proportions[i, j]

            text_color = "white" if prop >= 0.55 else C_TEXT

            ax.text(
                j,
                i - 0.07,
                f"{count}/24",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color=text_color,
            )

            ax.text(
                j,
                i + 0.22,
                f"{prop * 100:.1f}%",
                ha="center",
                va="center",
                fontsize=8.2,
                color=text_color,
            )

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(
        [
            "Retrieve\noracle",
            "Repair\noracle",
            "Reset\noracle",
        ]
    )

    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(
        [
            "Intended\nRetrieve",
            "Intended\nRepair",
            "Intended\nReset",
        ]
    )

    ax.set_title(
        "EEG: patient-disjoint mechanism transfer",
        fontsize=12,
        fontweight="bold",
        pad=11,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(
        np.arange(-0.5, len(cols), 1),
        minor=True,
    )
    ax.set_yticks(
        np.arange(-0.5, len(rows), 1),
        minor=True,
    )

    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=2.2,
    )
    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing plotting data: {DATA_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with DATA_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    fig = plt.figure(figsize=(13.6, 4.8))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.22, 0.95],
        wspace=0.33,
    )

    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])

    draw_natural_traffic(ax_a, data)
    draw_eeg_alignment(ax_b, data)

    fig.text(
        0.50,
        0.055,
        "Conditional action geometry and cross-domain mechanism alignment.",
        ha="center",
        va="bottom",
        fontsize=9.0,
        color="#555555",
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.88,
        bottom=0.26,
    )

    fig.savefig(
        OUT_PDF,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_PNG,
        dpi=320,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("[OK] Saved:")
    print(OUT_PDF)
    print(OUT_PNG)


if __name__ == "__main__":
    main()
