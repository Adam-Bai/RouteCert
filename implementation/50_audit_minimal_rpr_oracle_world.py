from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = ROOT / "results" / "synthetic_rpr_oracle_v1"

SEED = 20260711

N_NODES = 12

N_HISTORY = 220
N_LOCAL = 90
N_EVAL = 240

NOISE_STD = 0.08
RIDGE = 0.50
REPAIR_RANK = 2

N_EPISODES_PER_REGIME = 160

REGIMES = [
    "recurrent",
    "repairable",
    "novel",
]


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


def make_permutation(
    rng: np.random.Generator,
    n_nodes: int,
) -> np.ndarray:
    perm = rng.permutation(n_nodes)

    if np.array_equal(perm, np.arange(n_nodes)):
        perm = np.roll(perm, 1)

    matrix = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    matrix[np.arange(n_nodes), perm] = 1.0

    return matrix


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

    gram = x @ x.T
    rhs = y @ x.T

    return rhs @ np.linalg.inv(
        gram + ridge * np.eye(n_nodes)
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


def graph_laplacian(
    operator: np.ndarray,
) -> np.ndarray:
    weights = np.abs(operator)
    np.fill_diagonal(weights, 0.0)

    degree = np.diag(weights.sum(axis=1))

    return degree - weights


def operator_mse(
    operator: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    residual = y - operator @ x

    return float(np.mean(np.square(residual)))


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


def stabilize_operator(
    operator: np.ndarray,
    target_radius: float = 0.76,
) -> np.ndarray:
    symmetric = 0.5 * (operator + operator.T)
    np.fill_diagonal(symmetric, 0.0)

    eigvals = np.linalg.eigvalsh(symmetric)
    radius = float(np.max(np.abs(eigvals)))

    if radius < 1e-10:
        raise RuntimeError("Degenerate stabilized operator.")

    if radius <= target_radius:
        return symmetric

    return symmetric * (target_radius / radius)


def build_current_operator(
    rng: np.random.Generator,
    regime: str,
    old_operator: np.ndarray,
    transport: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    transported = transport @ old_operator @ transport.T

    info: dict[str, float] = {
        "repair_delta_fro": 0.0,
        "novel_component_fro": 0.0,
    }

    if regime == "recurrent":
        return transported, info

    if regime == "repairable":
        delta = make_low_rank_symmetric_delta(
            rng=rng,
            n_nodes=old_operator.shape[0],
            rank=REPAIR_RANK,
            target_norm=0.42,
        )

        current = stabilize_operator(
            transported + delta
        )

        info["repair_delta_fro"] = float(
            np.linalg.norm(delta, ord="fro")
        )

        return current, info

    if regime == "novel":
        novel = stable_symmetric_operator(
            rng=rng,
            n_nodes=old_operator.shape[0],
            spectral_radius=0.72,
        )

        # This creates a genuinely new full-rank mechanism while preserving
        # a moderate relationship to the transported historical coordinate.
        current = stabilize_operator(
            0.20 * transported + 0.80 * novel
        )

        info["novel_component_fro"] = float(
            np.linalg.norm(
                current - transported,
                ord="fro",
            )
        )

        return current, info

    raise ValueError(f"Unknown regime: {regime}")


def evaluate_episode(
    rng: np.random.Generator,
    regime: str,
    episode_id: int,
) -> dict[str, float | str | int]:
    old_operator = stable_symmetric_operator(
        rng=rng,
        n_nodes=N_NODES,
    )

    transport = make_permutation(
        rng=rng,
        n_nodes=N_NODES,
    )

    current_operator, regime_info = build_current_operator(
        rng=rng,
        regime=regime,
        old_operator=old_operator,
        transport=transport,
    )

    x_history, y_history = simulate_pairs(
        rng=rng,
        operator=old_operator,
        n_samples=N_HISTORY,
        noise_std=NOISE_STD,
    )

    old_estimate = ridge_operator(
        x=x_history,
        y=y_history,
        ridge=RIDGE,
    )

    retrieved = transport @ old_estimate @ transport.T

    x_local, y_local = simulate_pairs(
        rng=rng,
        operator=current_operator,
        n_samples=N_LOCAL,
        noise_std=NOISE_STD,
    )

    reset = ridge_operator(
        x=x_local,
        y=y_local,
        ridge=RIDGE,
    )

    repair_delta = rank_truncate(
        reset - retrieved,
        rank=REPAIR_RANK,
    )

    repaired = retrieved + repair_delta

    x_eval, y_eval = simulate_pairs(
        rng=rng,
        operator=current_operator,
        n_samples=N_EVAL,
        noise_std=NOISE_STD,
    )

    loss_retrieve = operator_mse(
        retrieved,
        x_eval,
        y_eval,
    )

    loss_repair = operator_mse(
        repaired,
        x_eval,
        y_eval,
    )

    loss_reset = operator_mse(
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
    oracle_loss = losses[oracle_action]

    sorted_losses = sorted(losses.values())
    oracle_margin = float(sorted_losses[1] - sorted_losses[0])

    lap_old = graph_laplacian(old_operator)
    lap_current = graph_laplacian(current_operator)

    raw_drift = float(
        np.linalg.norm(
            current_operator - old_operator,
            ord="fro",
        )
    )

    transport_defect = float(
        np.linalg.norm(
            lap_current @ transport
            - transport @ lap_old,
            ord="fro",
        )
    )

    transport_identity_distance = float(
        np.linalg.norm(
            transport - np.eye(N_NODES),
            ord="fro",
        )
    )

    retrieved_operator_error = float(
        np.linalg.norm(
            current_operator - retrieved,
            ord="fro",
        )
    )

    repair_operator_error = float(
        np.linalg.norm(
            current_operator - repaired,
            ord="fro",
        )
    )

    reset_operator_error = float(
        np.linalg.norm(
            current_operator - reset,
            ord="fro",
        )
    )

    return {
        "episode_id": episode_id,
        "regime": regime,
        "oracle_action": oracle_action,
        "loss_retrieve": loss_retrieve,
        "loss_repair": loss_repair,
        "loss_reset": loss_reset,
        "oracle_loss": oracle_loss,
        "oracle_margin": oracle_margin,
        "raw_drift_fro": raw_drift,
        "transport_defect_fro": transport_defect,
        "transport_identity_distance_fro": (
            transport_identity_distance
        ),
        "retrieved_operator_error_fro": (
            retrieved_operator_error
        ),
        "repair_operator_error_fro": repair_operator_error,
        "reset_operator_error_fro": reset_operator_error,
        **regime_info,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    rows = []

    episode_id = 0

    for regime in REGIMES:
        for _ in range(N_EPISODES_PER_REGIME):
            rows.append(
                evaluate_episode(
                    rng=rng,
                    regime=regime,
                    episode_id=episode_id,
                )
            )
            episode_id += 1

    episodes = pd.DataFrame(rows)

    expected_action = {
        "recurrent": "retrieve",
        "repairable": "repair",
        "novel": "reset",
    }

    episodes["expected_action"] = episodes["regime"].map(
        expected_action
    )

    episodes["oracle_matches_expected"] = (
        episodes["oracle_action"]
        == episodes["expected_action"]
    )

    episodes.to_csv(
        OUT_DIR / "episode_level_oracle_audit.csv",
        index=False,
    )

    action_table = (
        episodes.groupby(
            ["regime", "oracle_action"],
            as_index=False,
        )
        .size()
        .pivot(
            index="regime",
            columns="oracle_action",
            values="size",
        )
        .fillna(0)
    )

    for action in ["retrieve", "repair", "reset"]:
        if action not in action_table.columns:
            action_table[action] = 0

    action_table = action_table[
        ["retrieve", "repair", "reset"]
    ]

    action_table["n_episodes"] = action_table.sum(axis=1)

    for action in ["retrieve", "repair", "reset"]:
        action_table[f"fraction_{action}"] = (
            action_table[action]
            / action_table["n_episodes"]
        )

    action_table = action_table.reset_index()

    action_table["expected_action"] = action_table[
        "regime"
    ].map(expected_action)

    action_table["expected_action_fraction"] = [
        row[f"fraction_{row['expected_action']}"]
        for _, row in action_table.iterrows()
    ]

    action_table.to_csv(
        OUT_DIR / "oracle_action_distribution.csv",
        index=False,
    )

    regime_summary = (
        episodes.groupby("regime", as_index=False)
        .agg(
            n_episodes=("episode_id", "size"),
            expected_action_fraction=(
                "oracle_matches_expected",
                "mean",
            ),
            mean_oracle_margin=("oracle_margin", "mean"),
            median_oracle_margin=("oracle_margin", "median"),
            mean_loss_retrieve=("loss_retrieve", "mean"),
            mean_loss_repair=("loss_repair", "mean"),
            mean_loss_reset=("loss_reset", "mean"),
            mean_raw_drift=("raw_drift_fro", "mean"),
            std_raw_drift=("raw_drift_fro", "std"),
            mean_transport_defect=(
                "transport_defect_fro",
                "mean",
            ),
            std_transport_defect=(
                "transport_defect_fro",
                "std",
            ),
            mean_transport_identity_distance=(
                "transport_identity_distance_fro",
                "mean",
            ),
        )
    )

    regime_summary.to_csv(
        OUT_DIR / "regime_summary.csv",
        index=False,
    )

    print("\n===== MINIMAL R/P/Z ORACLE WORLD =====")
    print(f"Seed: {SEED}")
    print(f"Episodes per regime: {N_EPISODES_PER_REGIME}")
    print(f"Nodes: {N_NODES}")
    print(
        "Actions are operator interventions with a shared "
        "one-step prediction form."
    )

    print("\n===== ORACLE ACTION DISTRIBUTION =====")
    print(action_table.to_string(index=False))

    print("\n===== REGIME SUMMARY =====")
    print(regime_summary.to_string(index=False))

    print("\n===== GO / NO-GO CHECK =====")

    checks = []

    for _, row in action_table.iterrows():
        passed = bool(
            row["expected_action_fraction"] >= 0.70
        )

        checks.append(
            {
                "regime": row["regime"],
                "expected_action": row["expected_action"],
                "oracle_fraction": float(
                    row["expected_action_fraction"]
                ),
                "pass_oracle_separability": passed,
            }
        )

    checks_df = pd.DataFrame(checks)

    transport_nontrivial = bool(
        regime_summary[
            "mean_transport_identity_distance"
        ].min()
        > 1.0
    )

    checks_df["transport_nontrivial"] = transport_nontrivial

    print(checks_df.to_string(index=False))

    checks_df.to_csv(
        OUT_DIR / "go_no_go_checks.csv",
        index=False,
    )

    print(
        "\nInterpretation:"
        "\n- Every regime should have its expected oracle action "
        "in at least 70% of episodes."
        "\n- Transport must be non-identity."
        "\n- Raw-drift matching is not yet claimed in v1; inspect "
        "regime_summary before Phase S1 calibration."
    )

    print(
        f"\n[OK] Episode audit: "
        f"{OUT_DIR / 'episode_level_oracle_audit.csv'}"
    )

    print(
        f"[OK] Action distribution: "
        f"{OUT_DIR / 'oracle_action_distribution.csv'}"
    )

    print(
        f"[OK] Regime summary: "
        f"{OUT_DIR / 'regime_summary.csv'}"
    )

    print(
        f"[OK] Go/no-go: "
        f"{OUT_DIR / 'go_no_go_checks.csv'}"
    )


if __name__ == "__main__":
    main()
