from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_oracle_v1"
    / "repair_identifiability_phase_diagram"
    / "repair_phase_cell_summary.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_oracle_v1"
    / "repair_identifiability_phase_diagram"
    / "robust_anchor_selection"
)

GRID_COLUMNS = [
    "n_local",
    "noise_std",
    "delta_norm",
    "repair_rank",
]

REPAIR_FRACTION_THRESHOLD = 0.80
REPAIR_ADVANTAGE_THRESHOLD = 0.0


def axis_neighbors(
    frame: pd.DataFrame,
    row: pd.Series,
    grid_values: dict[str, list[float]],
) -> pd.DataFrame:
    """
    Return direct one-step neighbors in the four-dimensional grid.

    A direct neighbor differs in exactly one coordinate by one grid step.
    """
    masks = []

    for axis in GRID_COLUMNS:
        values = grid_values[axis]
        current = row[axis]

        index = values.index(current)

        for neighbor_index in [index - 1, index + 1]:
            if neighbor_index < 0 or neighbor_index >= len(values):
                continue

            neighbor_value = values[neighbor_index]

            mask = np.ones(len(frame), dtype=bool)

            for other_axis in GRID_COLUMNS:
                if other_axis == axis:
                    mask &= (
                        frame[other_axis].to_numpy()
                        == neighbor_value
                    )
                else:
                    mask &= (
                        frame[other_axis].to_numpy()
                        == row[other_axis]
                    )

            masks.append(mask)

    if not masks:
        return frame.iloc[0:0].copy()

    combined = np.logical_or.reduce(masks)

    return frame.loc[combined].copy()


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing: {INPUT_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(INPUT_PATH)

    required = set(
        GRID_COLUMNS
        + [
            "fraction_repair",
            "mean_repair_advantage",
            "mean_loss_retrieve",
            "mean_loss_repair",
            "mean_loss_reset",
        ]
    )

    missing = required.difference(frame.columns)

    if missing:
        raise RuntimeError(
            f"Missing required columns: {sorted(missing)}"
        )

    frame = frame.copy()

    frame["repair_strong"] = (
        (
            frame["fraction_repair"]
            >= REPAIR_FRACTION_THRESHOLD
        )
        & (
            frame["mean_repair_advantage"]
            > REPAIR_ADVANTAGE_THRESHOLD
        )
    )

    grid_values = {
        column: sorted(frame[column].unique().tolist())
        for column in GRID_COLUMNS
    }

    rows = []

    for _, row in frame.iterrows():
        neighbors = axis_neighbors(
            frame=frame,
            row=row,
            grid_values=grid_values,
        )

        n_neighbors = len(neighbors)

        if n_neighbors:
            neighbor_repair_fraction = float(
                neighbors["repair_strong"].mean()
            )

            neighbor_mean_oracle_fraction = float(
                neighbors["fraction_repair"].mean()
            )

            neighbor_mean_advantage = float(
                neighbors[
                    "mean_repair_advantage"
                ].mean()
            )
        else:
            neighbor_repair_fraction = float("nan")
            neighbor_mean_oracle_fraction = float("nan")
            neighbor_mean_advantage = float("nan")

        rows.append(
            {
                **{
                    key: row[key]
                    for key in frame.columns
                },
                "n_direct_neighbors": n_neighbors,
                "direct_neighbor_repair_strong_fraction": (
                    neighbor_repair_fraction
                ),
                "direct_neighbor_mean_repair_oracle_fraction": (
                    neighbor_mean_oracle_fraction
                ),
                "direct_neighbor_mean_repair_advantage": (
                    neighbor_mean_advantage
                ),
            }
        )

    audit = pd.DataFrame(rows)

    # A robust interior point must:
    # 1. itself be strongly Repair-optimal,
    # 2. be surrounded by Repair-strong neighbors,
    # 3. have a strictly positive repair margin.
    candidates = audit[
        audit["repair_strong"]
    ].copy()

    candidates["robustness_score"] = (
        0.50
        * candidates[
            "direct_neighbor_repair_strong_fraction"
        ].fillna(0.0)
        + 0.25
        * candidates["fraction_repair"]
        + 0.25
        * (
            candidates["mean_repair_advantage"]
            / candidates[
                "mean_repair_advantage"
            ].max()
        )
    )

    # Prefer an interior, non-extreme setting after robustness.
    # This does not alter the scientific criterion; it only avoids
    # selecting a grid boundary when several equally robust choices exist.
    n_local_mid = np.median(
        grid_values["n_local"]
    )
    noise_mid = np.median(
        grid_values["noise_std"]
    )
    delta_mid = np.median(
        grid_values["delta_norm"]
    )

    candidates["distance_from_grid_center"] = (
        np.abs(candidates["n_local"] - n_local_mid)
        / max(
            1.0,
            float(
                max(grid_values["n_local"])
                - min(grid_values["n_local"])
            ),
        )
        + np.abs(candidates["noise_std"] - noise_mid)
        / max(
            1e-12,
            float(
                max(grid_values["noise_std"])
                - min(grid_values["noise_std"])
            ),
        )
        + np.abs(candidates["delta_norm"] - delta_mid)
        / max(
            1e-12,
            float(
                max(grid_values["delta_norm"])
                - min(grid_values["delta_norm"])
            ),
        )
    )

    candidates = candidates.sort_values(
        [
            "robustness_score",
            "direct_neighbor_repair_strong_fraction",
            "fraction_repair",
            "mean_repair_advantage",
            "distance_from_grid_center",
        ],
        ascending=[
            False,
            False,
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)

    audit.to_csv(
        OUT_DIR / "repair_cell_neighbor_audit.csv",
        index=False,
    )

    candidates.to_csv(
        OUT_DIR / "repair_anchor_candidates_ranked.csv",
        index=False,
    )

    if len(candidates) == 0:
        raise RuntimeError(
            "No robust Repair anchor candidate exists."
        )

    chosen = candidates.head(1).copy()

    chosen.to_csv(
        OUT_DIR / "frozen_repair_anchor_candidate.csv",
        index=False,
    )

    print("\n===== REPAIR REGION ROBUSTNESS AUDIT =====")
    print(
        f"Total grid cells: {len(frame)}"
    )
    print(
        "Repair-strong cells: "
        f"{int(frame['repair_strong'].sum())}"
    )

    print("\n===== GRID VALUES =====")
    for key, values in grid_values.items():
        print(f"{key}: {values}")

    display_columns = [
        "n_local",
        "noise_std",
        "delta_norm",
        "repair_rank",
        "fraction_retrieve",
        "fraction_repair",
        "fraction_reset",
        "mean_loss_retrieve",
        "mean_loss_repair",
        "mean_loss_reset",
        "mean_repair_advantage",
        "n_direct_neighbors",
        "direct_neighbor_repair_strong_fraction",
        "direct_neighbor_mean_repair_oracle_fraction",
        "robustness_score",
        "distance_from_grid_center",
    ]

    print("\n===== TOP 20 ROBUST REPAIR ANCHORS =====")
    print(
        candidates[display_columns]
        .head(20)
        .to_string(index=False)
    )

    print("\n===== FROZEN REPAIR ANCHOR CANDIDATE =====")
    print(
        chosen[display_columns]
        .to_string(index=False)
    )

    # Aggregate views that reveal the phase structure rather than one cell.
    print("\n===== REPAIR-STRONG FRACTION BY TRUE RESIDUAL RANK =====")
    by_rank = (
        audit.groupby("repair_rank", as_index=False)
        .agg(
            n_cells=("repair_strong", "size"),
            repair_strong_fraction=(
                "repair_strong",
                "mean",
            ),
            mean_repair_oracle_fraction=(
                "fraction_repair",
                "mean",
            ),
            mean_repair_advantage=(
                "mean_repair_advantage",
                "mean",
            ),
        )
    )
    print(by_rank.to_string(index=False))

    print("\n===== REPAIR-STRONG FRACTION BY LOCAL EVIDENCE =====")
    by_local = (
        audit.groupby("n_local", as_index=False)
        .agg(
            n_cells=("repair_strong", "size"),
            repair_strong_fraction=(
                "repair_strong",
                "mean",
            ),
            mean_repair_oracle_fraction=(
                "fraction_repair",
                "mean",
            ),
            mean_repair_advantage=(
                "mean_repair_advantage",
                "mean",
            ),
        )
    )
    print(by_local.to_string(index=False))

    print(
        "\n[OK] Neighbor audit: "
        f"{OUT_DIR / 'repair_cell_neighbor_audit.csv'}"
    )
    print(
        "[OK] Ranked anchors: "
        f"{OUT_DIR / 'repair_anchor_candidates_ranked.csv'}"
    )
    print(
        "[OK] Frozen candidate: "
        f"{OUT_DIR / 'frozen_repair_anchor_candidate.csv'}"
    )


if __name__ == "__main__":
    main()
