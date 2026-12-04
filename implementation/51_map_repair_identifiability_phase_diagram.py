from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_oracle_v1"
    / "repair_identifiability_phase_diagram"
)

SEED = 20260712

N_NODES = 12
N_HISTORY = 220
N_EVAL = 240
RIDGE = 0.50

N_EPISODES_PER_CELL = 80

LOCAL_SAMPLES_GRID = [8, 12, 16, 24, 36, 60, 90]
NOISE_STD_GRID = [0.06, 0.10, 0.16, 0.24, 0.34]
DELTA_NORM_GRID = [0.18, 0.30, 0.42, 0.60]
REPAIR_RANK_GRID = [1, 2, 3]


@dataclass(frozen=True)
class CellConfig:
    n_local: int
    noise_std: float
    delta_norm: float
    repair_rank: int


def stable_symmetric_operator(
    rng: np.random.Generator,
    n_nodes: int,
    spectral_radius: float = 0.72,
) -> np.ndarray:
    raw = rng.normal(size=(n_nodes, n_nodes))
    operator = 0.5 * (raw + raw.T)

    np.fill_diagonal(operator, 0.0)

    eigvals = np.linalg.eigvalsh(operator)
    radius = float(np.max(np.abs(eigvals)))

    if radius < 1e-10:
        raise RuntimeError("Degenerate operator draw.")

    return operator * (spectral_radius / radius)


def stabilize_operator(
    operator: np.ndarray,
    target_radius: float = 0.76,
) -> np.ndarray:
    operator = 0.5 * (operator + operator.T)
    np.fill_diagonal(operator, 0.0)

    eigvals = np.linalg.eigvalsh(operator)
    radius = float(np.max(np.abs(eigvals)))

    if radius < 1e-10:
        raise RuntimeError("Degenerate stabilized operator.")

    if radius <= target_radius:
        return operator

    return operator * (target_radius / radius)


def make_permutation(
    rng: np.random.Generator,
    n_nodes: int,
) -> np.ndarray:
    permutation = rng.permutation(n_nodes)

    if np.array_equal(permutation, np.arange(n_nodes)):
        permutation = np.roll(permutation, 1)

    transport = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    transport[np.arange(n_nodes), permutation] = 1.0

    return transport


def make_low_rank_symmetric_delta(
    rng: np.random.Generator,
    n_nodes: int,
    rank: int,
    target_norm: float,
) -> np.ndarray:
    basis = rng.normal(size=(n_nodes, rank))
    weights = np.diag(
        rng.uniform(0.5, 1.5, size=rank)
    )

    delta = basis @ weights @ basis.T
    delta = 0.5 * (delta + delta.T)
    np.fill_diagonal(delta, 0.0)

    norm = float(np.linalg.norm(delta, ord="fro"))

    if norm < 1e-10:
        raise RuntimeError("Degenerate low-rank delta.")

    return delta * (target_norm / norm)


def simulate_pairs(
    rng: np.random.Generator,
    operator: np.ndarray,
    n_samples: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = rng.normal(size=(operator.shape[0], n_samples))

    y = operator @ x + rng.normal(
        scale=noise_std,
        size=(operator.shape[0], n_samples),
    )

    return x, y


def ridge_operator(
    x: np.ndarray,
    y: np.ndarray,
    ridge: float,
) -> np.ndarray:
    n_nodes = x.shape[0]

    return (
        y @ x.T
        @ np.linalg.inv(
            x @ x.T + ridge * np.eye(n_nodes)
        )
    )


def rank_truncate(
    matrix: np.ndarray,
    rank: int,
) -> np.ndarray:
    u, s, vt = np.linalg.svd(
        matrix,
        full_matrices=False,
    )

    return (
        u[:, :rank]
        @ np.diag(s[:rank])
        @ vt[:rank, :]
    )


def prediction_mse(
    operator: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    return float(np.mean(np.square(y - operator @ x)))


def evaluate_repairable_episode(
    rng: np.random.Generator,
    config: CellConfig,
) -> dict[str, float | str | int]:
    old_operator = stable_symmetric_operator(
        rng=rng,
        n_nodes=N_NODES,
    )

    transport = make_permutation(
        rng=rng,
        n_nodes=N_NODES,
    )

    transported_truth = (
        transport @ old_operator @ transport.T
    )

    delta = make_low_rank_symmetric_delta(
        rng=rng,
        n_nodes=N_NODES,
        rank=config.repair_rank,
        target_norm=config.delta_norm,
    )

    current_operator = stabilize_operator(
        transported_truth + delta
    )

    x_history, y_history = simulate_pairs(
        rng=rng,
        operator=old_operator,
        n_samples=N_HISTORY,
        noise_std=config.noise_std,
    )

    historical_estimate = ridge_operator(
        x=x_history,
        y=y_history,
        ridge=RIDGE,
    )

    retrieved = (
        transport
        @ historical_estimate
        @ transport.T
    )

    x_local, y_local = simulate_pairs(
        rng=rng,
        operator=current_operator,
        n_samples=config.n_local,
        noise_std=config.noise_std,
    )

    reset = ridge_operator(
        x=x_local,
        y=y_local,
        ridge=RIDGE,
    )

    repaired = retrieved + rank_truncate(
        reset - retrieved,
        rank=config.repair_rank,
    )

    x_eval, y_eval = simulate_pairs(
        rng=rng,
        operator=current_operator,
        n_samples=N_EVAL,
        noise_std=config.noise_std,
    )

    loss_retrieve = prediction_mse(
        retrieved,
        x_eval,
        y_eval,
    )

    loss_repair = prediction_mse(
        repaired,
        x_eval,
        y_eval,
    )

    loss_reset = prediction_mse(
        reset,
        x_eval,
        y_eval,
    )

    losses = {
        "retrieve": loss_retrieve,
        "repair": loss_repair,
        "reset": loss_reset,
    }

    oracle_action = min(losses, key=losses.get)
    best_other_loss = min(
        value
        for action, value in losses.items()
        if action != "repair"
    )

    return {
        "n_local": config.n_local,
        "noise_std": config.noise_std,
        "delta_norm": config.delta_norm,
        "repair_rank": config.repair_rank,
        "loss_retrieve": loss_retrieve,
        "loss_repair": loss_repair,
        "loss_reset": loss_reset,
        "oracle_action": oracle_action,
        "repair_advantage_vs_best_other": (
            best_other_loss - loss_repair
        ),
        "raw_drift_fro": float(
            np.linalg.norm(
                current_operator - old_operator,
                ord="fro",
            )
        ),
        "transported_mismatch_fro": float(
            np.linalg.norm(
                current_operator - retrieved,
                ord="fro",
            )
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    episode_rows = []

    for n_local in LOCAL_SAMPLES_GRID:
        for noise_std in NOISE_STD_GRID:
            for delta_norm in DELTA_NORM_GRID:
                for repair_rank in REPAIR_RANK_GRID:
                    config = CellConfig(
                        n_local=n_local,
                        noise_std=noise_std,
                        delta_norm=delta_norm,
                        repair_rank=repair_rank,
                    )

                    for _ in range(N_EPISODES_PER_CELL):
                        episode_rows.append(
                            evaluate_repairable_episode(
                                rng=rng,
                                config=config,
                            )
                        )

    episodes = pd.DataFrame(episode_rows)

    episodes.to_csv(
        OUT_DIR / "repair_phase_episode_level.csv",
        index=False,
    )

    action_counts = (
        episodes.groupby(
            [
                "n_local",
                "noise_std",
                "delta_norm",
                "repair_rank",
                "oracle_action",
            ],
            as_index=False,
        )
        .size()
        .pivot(
            index=[
                "n_local",
                "noise_std",
                "delta_norm",
                "repair_rank",
            ],
            columns="oracle_action",
            values="size",
        )
        .fillna(0.0)
    )

    for action in ["retrieve", "repair", "reset"]:
        if action not in action_counts.columns:
            action_counts[action] = 0.0

    action_counts = action_counts[
        ["retrieve", "repair", "reset"]
    ]

    action_counts["n_episodes"] = action_counts.sum(axis=1)

    for action in ["retrieve", "repair", "reset"]:
        action_counts[f"fraction_{action}"] = (
            action_counts[action]
            / action_counts["n_episodes"]
        )

    summary = (
        episodes.groupby(
            [
                "n_local",
                "noise_std",
                "delta_norm",
                "repair_rank",
            ],
            as_index=False,
        )
        .agg(
            mean_loss_retrieve=("loss_retrieve", "mean"),
            mean_loss_repair=("loss_repair", "mean"),
            mean_loss_reset=("loss_reset", "mean"),
            mean_repair_advantage=(
                "repair_advantage_vs_best_other",
                "mean",
            ),
            median_repair_advantage=(
                "repair_advantage_vs_best_other",
                "median",
            ),
            mean_raw_drift=("raw_drift_fro", "mean"),
            std_raw_drift=("raw_drift_fro", "std"),
            mean_transported_mismatch=(
                "transported_mismatch_fro",
                "mean",
            ),
        )
    )

    summary = summary.merge(
        action_counts.reset_index(),
        on=[
            "n_local",
            "noise_std",
            "delta_norm",
            "repair_rank",
        ],
        how="inner",
        validate="one_to_one",
    )

    summary["repair_oracle_cell"] = (
        summary["fraction_repair"] >= 0.70
    )

    summary["repair_strong_cell"] = (
        (summary["fraction_repair"] >= 0.80)
        & (summary["mean_repair_advantage"] > 0.0)
    )

    summary = summary.sort_values(
        [
            "repair_strong_cell",
            "fraction_repair",
            "mean_repair_advantage",
        ],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    summary.to_csv(
        OUT_DIR / "repair_phase_cell_summary.csv",
        index=False,
    )

    strong = summary[
        summary["repair_strong_cell"]
    ].copy()

    strong.to_csv(
        OUT_DIR / "repair_strong_cells.csv",
        index=False,
    )

    print("\n===== REPAIR IDENTIFIABILITY PHASE DIAGRAM =====")
    print(f"Seed: {SEED}")
    print(f"Nodes: {N_NODES}")
    print(
        "Grid cells: "
        f"{len(LOCAL_SAMPLES_GRID)} local windows x "
        f"{len(NOISE_STD_GRID)} noise levels x "
        f"{len(DELTA_NORM_GRID)} delta magnitudes x "
        f"{len(REPAIR_RANK_GRID)} ranks"
    )
    print(
        f"Episodes per cell: {N_EPISODES_PER_CELL}"
    )
    print(f"Total episodes: {len(episodes)}")

    print("\n===== TOP 30 CELLS BY REPAIR ORACLE FRACTION =====")

    display_cols = [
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
        "mean_raw_drift",
        "repair_oracle_cell",
        "repair_strong_cell",
    ]

    print(
        summary[display_cols]
        .head(30)
        .to_string(index=False)
    )

    print("\n===== REPAIR-STRONG CELL COUNT =====")
    print(len(strong))

    if len(strong):
        print("\n===== REPAIR-STRONG CELLS =====")
        print(
            strong[display_cols]
            .head(60)
            .to_string(index=False)
        )
    else:
        print(
            "No repair-strong cell found under this grid."
        )
        print(
            "That would mean this Repair definition is still "
            "not statistically distinct from Reset under finite "
            "local evidence, and the action construction must be "
            "revised rather than tuned."
        )

    print(
        "\n[OK] Episode data: "
        f"{OUT_DIR / 'repair_phase_episode_level.csv'}"
    )
    print(
        "[OK] Cell summary: "
        f"{OUT_DIR / 'repair_phase_cell_summary.csv'}"
    )
    print(
        "[OK] Strong cells: "
        f"{OUT_DIR / 'repair_strong_cells.csv'}"
    )


if __name__ == "__main__":
    main()
