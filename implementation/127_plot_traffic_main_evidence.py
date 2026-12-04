from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "paper_data" / "traffic_main_evidence.json"
OUT_DIR = ROOT / "figures"

OUT_PDF = OUT_DIR / "fig_traffic_main_evidence.pdf"
OUT_PNG = OUT_DIR / "fig_traffic_main_evidence.png"

C_MAIN = "#2F7D4A"
C_BASELINE = "#8A8A8A"
C_FLAT = "#4E79A7"
C_RESET = "#C76D2A"
C_GRID = "#DDDDDD"
C_TEXT = "#202020"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.20,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="top",
    )


def color_for(name: str) -> str:
    if name in {"TQ-R3-H", "Full certificate"}:
        return C_MAIN
    if name == "Flat value policy":
        return C_FLAT
    if name == "Always Reset":
        return C_RESET
    return C_BASELINE


def style_axis(ax) -> None:
    ax.axvline(
        0.0,
        color=C_TEXT,
        linewidth=1.05,
        zorder=2,
    )
    ax.grid(
        axis="x",
        color=C_GRID,
        linestyle=":",
        linewidth=0.8,
        zorder=0,
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_panel(
    ax,
    values: dict[str, float],
    title: str,
    xlim: tuple[float, float],
    sort: bool = True,
) -> None:
    names = list(values.keys())
    scores = np.array([values[name] for name in names], dtype=float)

    if sort:
        order = np.argsort(scores)
        names = [names[i] for i in order]
        scores = scores[order]

    y = np.arange(len(names))
    colors = [color_for(name) for name in names]

    bars = ax.barh(
        y,
        scores,
        color=colors,
        edgecolor="white",
        linewidth=1.0,
        height=0.58,
        zorder=3,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Loss relative to always Reset")
    ax.set_title(
        title,
        fontsize=12,
        fontweight="bold",
        pad=11,
    )

    style_axis(ax)

    for bar, value, name in zip(bars, scores, names):
        if abs(value) < 1e-10:
            ax.text(
                0.0007,
                bar.get_y() + bar.get_height() / 2,
                "0.000",
                ha="left",
                va="center",
                fontsize=8.7,
                color=C_TEXT,
                fontweight="bold",
            )
            continue

        inside = value < -0.008
        x_text = value + 0.0012 if inside else value - 0.0010
        ha = "left" if inside else "right"
        color = "white" if inside else C_TEXT

        ax.text(
            x_text,
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.3f}",
            ha=ha,
            va="center",
            fontsize=8.7,
            color=color,
            fontweight="bold" if name in {"TQ-R3-H", "Full certificate"} else "normal",
        )

    ax.invert_yaxis()


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing plotting data: {DATA_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with DATA_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    fig = plt.figure(figsize=(14.2, 4.45))
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.12, 0.93, 1.02],
        wspace=0.52,
    )

    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    panel_label(ax_a, "A")
    panel_label(ax_b, "B")
    panel_label(ax_c, "C")

    plot_panel(
        ax=ax_a,
        values=data["development_policy_minus_reset"],
        title="Semi-real traffic development",
        xlim=(-0.035, 0.008),
    )

    plot_panel(
        ax=ax_b,
        values=data["confirmation_policy_minus_reset"],
        title="Frozen post-design confirmation",
        xlim=(-0.020, 0.010),
    )

    plot_panel(
        ax=ax_c,
        values=data["certificate_ablation_policy_minus_reset"],
        title="Certificate ablation",
        xlim=(-0.035, 0.005),
        sort=False,
    )

    fig.text(
        0.50,
        0.145,
        "Negative values indicate lower prediction loss than always Reset.",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#555555",
    )

    legend_items = [
        Patch(facecolor=C_MAIN, label="TQ-R3-H / full certificate"),
        Patch(facecolor=C_FLAT, label="Flat action-value policy"),
        Patch(facecolor=C_BASELINE, label="Static or partial baseline"),
        Patch(facecolor=C_RESET, label="Always Reset"),
    ]

    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
        columnspacing=2.0,
        handlelength=1.8,
    )

    fig.subplots_adjust(
        left=0.145,
        right=0.985,
        top=0.87,
        bottom=0.27,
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
