from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "phase_map"
)

# ------------------------------------------------------------
# Frozen v2 world definition for exploratory phase mapping.
# No v1 benchmark, test split, or previous gate is touched.
# ------------------------------------------------------------
SEED = 20260726

N_NODES = 18
N_HISTORY = 240
N_EVAL = 300
RIDGE = 0.60

N_EPISODES_PER_REGIME = 60

N_LOCAL_GRID = [18, 30, 48]
OBSERVATION_PROB_GRID = [0.25, 0.45]
NOISE_STD_GRID = [0.18, 0.28]
DELTA_NORM_GRID = [0.35, 0.55]
REPAIR_RANK_GRID = [1, 2]

EXPECTED_ACTION = {
    "recurrent": "retrieve",
    "repairable": "repair",
    "novel": "reset",
}


def stable_symmetric_operator(
    rng: np.random.Generator,
    n_nodes: int,
    spectral_radius: float = 0.72,
) -> np.ndarray:
    raw = rng.normal(size=(n_nodes, n_nodes))
    operator = 0.5 * (raw + raw.T)
    np.fill_diagonal(operator, 0.0)

    radius = float(
        np.max(np.abs(np.linalg.eigvalsh(operator)))
    )

    if radius < 1e-10:
        raise RuntimeError("Degenerate operator draw.")

    return operator * (spectral_radius / radius)


def stabilize_operator(
    operator: np.ndarray,
    target_radius: float = 0.76,
) -> np.ndarray:
    operator = 0.5 * (operator + operator.T)
    np.fill_diagonal(operator, 0.0)

    radius = float(
        np.max(np.abs(np.linalg.eigvalsh(operator)))
    )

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
        raise RuntimeError("Degenerate residual draw.")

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
        @ np.linalg.solve(
            x @ x.T + ridge * np.eye(n_nodes),
            np.eye(n_nodes),
        )
    )


def masked_rowwise_ridge_operator(
    x: np.ndarray,
    y: np.ndarray,
    observation_mask: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Current local data have complete inputs X but only partially observed
    outputs Y. Each operator row is estimated from only the observed local
    responses for that output node.

    This is the information constraint that makes Reset nontrivial:
    it must reconstruct all output rows from sparse local evidence.
    """
    n_nodes = x.shape[0]

    estimate = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    row_observation_counts = []

    for row_index in range(n_nodes):
        observed = observation_mask[row_index]

        x_row = x[:, observed]
        y_row = y[row_index, observed]

        count = int(observed.sum())
        row_observation_counts.append(count)

        if count == 0:
            continue

        gram = x_row @ x_row.T + ridge * np.eye(n_nodes)

        estimate[row_index] = (
            y_row
            @ x_row.T
            @ np.linalg.solve(gram, np.eye(n_nodes))
        )

    diagnostics = {
        "mean_row_observations": float(
            np.mean(row_observation_counts)
        ),
        "min_row_observations": float(
            np.min(row_observation_counts)
        ),
        "max_row_observations": float(
            np.max(row_observation_counts)
        ),
        "fraction_unobserved_rows": float(
            np.mean(np.array(row_observation_counts) == 0)
        ),
    }

    return estimate, diagnostics


def make_output_observation_mask(
    rng: np.random.Generator,
    n_nodes: int,
    n_samples: int,
    observation_probability: float,
) -> np.ndarray:
    """
    Missing-at-random output observations.

    Every row is guaranteed to have at least two observed local outputs,
    so Reset is weak due to limited evidence rather than undefined rows.
    """
    mask = rng.random(size=(n_nodes, n_samples)) < observation_probability

    min_required = min(2, n_samples)

    for row_index in range(n_nodes):
        if int(mask[row_index].sum()) < min_required:
            chosen = rng.choice(
                n_samples,
                size=min_required,
                replace=False,
            )
            mask[row_index, chosen] = True

    return mask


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


def laplacian(
    operator: np.ndarray,
) -> np.ndarray:
    weights = np.abs(operator).copy()
    np.fill_diagonal(weights, 0.0)

    return np.diag(weights.sum(axis=1)) - weights


def effective_rank(
    matrix: np.ndarray,
) -> float:
    singular_values = np.linalg.svd(
        matrix,
        compute_uv=False,
    )

    singular_values = singular_values[
        singular_values > 1e-12
    ]

    if len(singular_values) == 0:
        return 0.0

    probabilities = singular_values / singular_values.sum()

    entropy = -float(
        np.sum(
            probabilities
            * np.log(probabilities + 1e-12)
        )
    )

    return float(np.exp(entropy))


def rank_one_energy_ratio(
    matrix: np.ndarray,
) -> float:
    singular_values = np.linalg.svd(
        matrix,
        compute_uv=False,
    )

    energy = np.square(singular_values)

    if float(energy.sum()) < 1e-12:
        return 1.0

    return float(energy[0] / energy.sum())


def prediction_mse(
    operator: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    return float(
        np.mean(
            np.square(y - operator @ x)
        )
    )


def observed_local_fit_mse(
    operator: np.ndarray,
    x_local: np.ndarray,
    y_local: np.ndarray,
    observation_mask: np.ndarray,
) -> float:
    prediction = operator @ x_local
    squared_error = np.square(y_local - prediction)

    return float(squared_error[observation_mask].mean())


def current_operator(
    rng: np.random.Generator,
    regime: str,
    transported_truth: np.ndarray,
    delta_norm: float,
    repair_rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    if regime == "recurrent":
        return transported_truth, np.zeros_like(
            transported_truth
        )

    if regime == "repairable":
        delta = make_low_rank_symmetric_delta(
            rng=rng,
            n_nodes=N_NODES,
            rank=repair_rank,
            target_norm=delta_norm,
        )

        return (
            stabilize_operator(transported_truth + delta),
            delta,
        )

    if regime == "novel":
        novel = stable_symmetric_operator(
            rng=rng,
            n_nodes=N_NODES,
            spectral_radius=0.72,
        )

        return novel, novel - transported_truth

    raise ValueError(f"Unknown regime: {regime}")


def evaluate_episode(
    rng: np.random.Generator,
    regime: str,
    n_local: int,
    observation_probability: float,
    noise_std: float,
    delta_norm: float,
    repair_rank: int,
    episode_id: int,
) -> dict[str, float | int | str]:
    old_truth = stable_symmetric_operator(
        rng=rng,
        n_nodes=N_NODES,
    )

    transport = make_permutation(
        rng=rng,
        n_nodes=N_NODES,
    )

    transported_truth = (
        transport @ old_truth @ transport.T
    )

    new_truth, true_residual = current_operator(
        rng=rng,
        regime=regime,
        transported_truth=transported_truth,
        delta_norm=delta_norm,
        repair_rank=repair_rank,
    )

    x_history, y_history = simulate_pairs(
        rng=rng,
        operator=old_truth,
        n_samples=N_HISTORY,
        noise_std=noise_std,
    )

    old_estimate = ridge_operator(
        x=x_history,
        y=y_history,
        ridge=RIDGE,
    )

    retrieve = (
        transport @ old_estimate @ transport.T
    )

    x_local, y_local = simulate_pairs(
        rng=rng,
        operator=new_truth,
        n_samples=n_local,
        noise_std=noise_std,
    )

    output_mask = make_output_observation_mask(
        rng=rng,
        n_nodes=N_NODES,
        n_samples=n_local,
        observation_probability=observation_probability,
    )

    reset, reset_diagnostics = masked_rowwise_ridge_operator(
        x=x_local,
        y=y_local,
        observation_mask=output_mask,
        ridge=RIDGE,
    )

    residual_estimate = reset - retrieve

    repair = retrieve + rank_truncate(
        residual_estimate,
        rank=repair_rank,
    )

    x_eval, y_eval = simulate_pairs(
        rng=rng,
        operator=new_truth,
        n_samples=N_EVAL,
        noise_std=noise_std,
    )

    losses = {
        "retrieve": prediction_mse(retrieve, x_eval, y_eval),
        "repair": prediction_mse(repair, x_eval, y_eval),
        "reset": prediction_mse(reset, x_eval, y_eval),
    }

    oracle_action = min(losses, key=losses.get)

    ordered_losses = sorted(losses.values())

    observable_defect = float(
        np.linalg.norm(
            laplacian(reset) @ transport
            - transport @ laplacian(old_estimate),
            ord="fro",
        )
    )

    truth_defect = float(
        np.linalg.norm(
            laplacian(new_truth) @ transport
            - transport @ laplacian(old_truth),
            ord="fro",
        )
    )

    return {
        "episode_id": episode_id,
        "regime": regime,
        "n_local": n_local,
        "observation_probability": observation_probability,
        "noise_std": noise_std,
        "delta_norm": delta_norm,
        "repair_rank": repair_rank,

        "oracle_action": oracle_action,
        "expected_action": EXPECTED_ACTION[regime],
        "oracle_matches_expected": int(
            oracle_action == EXPECTED_ACTION[regime]
        ),
        "oracle_margin": float(
            ordered_losses[1] - ordered_losses[0]
        ),

        "loss_retrieve": losses["retrieve"],
        "loss_repair": losses["repair"],
        "loss_reset": losses["reset"],
        "oracle_loss": losses[oracle_action],

        # Observable diagnostics potentially available to a future gate.
        "obs_transport_defect": observable_defect,
        "obs_residual_norm": float(
            np.linalg.norm(residual_estimate, ord="fro")
        ),
        "obs_residual_effective_rank": effective_rank(
            residual_estimate
        ),
        "obs_residual_rank1_energy": rank_one_energy_ratio(
            residual_estimate
        ),
        "obs_local_fit_mse": observed_local_fit_mse(
            operator=reset,
            x_local=x_local,
            y_local=y_local,
            observation_mask=output_mask,
        ),
        "obs_mean_row_observations": reset_diagnostics[
            "mean_row_observations"
        ],
        "obs_min_row_observations": reset_diagnostics[
            "min_row_observations"
        ],
        "obs_fraction_unobserved_rows": reset_diagnostics[
            "fraction_unobserved_rows"
        ],

        # Truth-only diagnostics for analysis, never gate inputs.
        "truth_apparent_raw_drift": float(
            np.linalg.norm(
                new_truth - old_truth,
                ord="fro",
            )
        ),
        "truth_transport_defect": truth_defect,
        "truth_transport_residual_norm": float(
            np.linalg.norm(
                new_truth - transported_truth,
                ord="fro",
            )
        ),
        "truth_residual_effective_rank": effective_rank(
            true_residual
        ),
        "truth_residual_rank1_energy": rank_one_energy_ratio(
            true_residual
        ),
    }


def summarize_configuration(
    frame: pd.DataFrame,
) -> dict[str, float | int]:
    summary: dict[str, float | int] = {
        "n_episodes_total": int(len(frame)),
    }

    for regime in [
        "recurrent",
        "repairable",
        "novel",
    ]:
        subset = frame[frame["regime"].eq(regime)]

        summary[f"{regime}_expected_fraction"] = float(
            subset["oracle_matches_expected"].mean()
        )

        summary[f"{regime}_mean_oracle_margin"] = float(
            subset["oracle_margin"].mean()
        )

        summary[f"{regime}_mean_loss_retrieve"] = float(
            subset["loss_retrieve"].mean()
        )

        summary[f"{regime}_mean_loss_repair"] = float(
            subset["loss_repair"].mean()
        )

        summary[f"{regime}_mean_loss_reset"] = float(
            subset["loss_reset"].mean()
        )

    summary["minimum_expected_fraction"] = float(
        min(
            summary["recurrent_expected_fraction"],
            summary["repairable_expected_fraction"],
            summary["novel_expected_fraction"],
        )
    )

    for action in [
        "retrieve",
        "repair",
        "reset",
    ]:
        summary[f"always_{action}_regret"] = float(
            (
                frame[f"loss_{action}"]
                - frame["oracle_loss"]
            ).mean()
        )

    summary["mean_oracle_margin"] = float(
        frame["oracle_margin"].mean()
    )

    summary["mean_raw_drift_range"] = float(
        frame.groupby("regime")[
            "truth_apparent_raw_drift"
        ]
        .mean()
        .max()
        - frame.groupby("regime")[
            "truth_apparent_raw_drift"
        ]
        .mean()
        .min()
    )

    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    episode_rows = []
    configuration_rows = []

    episode_id = 0
    config_id = 0

    total_configs = (
        len(N_LOCAL_GRID)
        * len(OBSERVATION_PROB_GRID)
        * len(NOISE_STD_GRID)
        * len(DELTA_NORM_GRID)
        * len(REPAIR_RANK_GRID)
    )

    print("\n===== PARTIAL-OBSERVABILITY R/P/Z v2 PHASE MAP =====")
    print("Purpose: discover whether local information limits make")
    print("Always Reset genuinely nontrivial without adding any loss penalty.")
    print(f"Total configurations: {total_configs}")
    print(
        f"Episodes per configuration: "
        f"{3 * N_EPISODES_PER_REGIME}"
    )

    for n_local in N_LOCAL_GRID:
        for observation_probability in OBSERVATION_PROB_GRID:
            for noise_std in NOISE_STD_GRID:
                for delta_norm in DELTA_NORM_GRID:
                    for repair_rank in REPAIR_RANK_GRID:
                        config_rows = []

                        for regime in [
                            "recurrent",
                            "repairable",
                            "novel",
                        ]:
                            for _ in range(
                                N_EPISODES_PER_REGIME
                            ):
                                row = evaluate_episode(
                                    rng=rng,
                                    regime=regime,
                                    n_local=n_local,
                                    observation_probability=(
                                        observation_probability
                                    ),
                                    noise_std=noise_std,
                                    delta_norm=delta_norm,
                                    repair_rank=repair_rank,
                                    episode_id=episode_id,
                                )

                                row["config_id"] = config_id

                                config_rows.append(row)
                                episode_rows.append(row)

                                episode_id += 1

                        config_frame = pd.DataFrame(config_rows)

                        summary = summarize_configuration(
                            config_frame
                        )

                        summary.update(
                            {
                                "config_id": config_id,
                                "n_local": n_local,
                                "observation_probability": (
                                    observation_probability
                                ),
                                "noise_std": noise_std,
                                "delta_norm": delta_norm,
                                "repair_rank": repair_rank,
                            }
                        )

                        configuration_rows.append(summary)

                        config_id += 1

                        print(
                            f"[{config_id:02d}/{total_configs}] "
                            f"n_local={n_local}, "
                            f"obs={observation_probability:.2f}, "
                            f"noise={noise_std:.2f}, "
                            f"delta={delta_norm:.2f}, "
                            f"rank={repair_rank}, "
                            f"min_action="
                            f"{summary['minimum_expected_fraction']:.3f}, "
                            f"always_reset_regret="
                            f"{summary['always_reset_regret']:.4f}"
                        )

    episodes = pd.DataFrame(episode_rows)
    configurations = pd.DataFrame(configuration_rows)

    # We need all three actions to be genuinely meaningful.
    # This is not a final selection rule; it is only a discovery ranking.
    configurations["passes_action_stability"] = (
        configurations["minimum_expected_fraction"] >= 0.75
    )

    configurations["passes_reset_nontriviality"] = (
        configurations["always_reset_regret"] >= 0.015
    )

    configurations["candidate_score"] = (
        3.0 * configurations["minimum_expected_fraction"]
        + 2.0 * configurations["always_reset_regret"]
        + 1.0 * configurations["always_retrieve_regret"]
        + 1.0 * configurations["always_repair_regret"]
        + 0.5 * configurations["mean_oracle_margin"]
    )

    ranked = configurations.sort_values(
        [
            "passes_action_stability",
            "passes_reset_nontriviality",
            "candidate_score",
            "minimum_expected_fraction",
            "always_reset_regret",
        ],
        ascending=[
            False,
            False,
            False,
            False,
            False,
        ],
    ).reset_index(drop=True)

    episodes.to_csv(
        OUT_DIR / "episode_level_phase_map.csv",
        index=False,
    )

    configurations.to_csv(
        OUT_DIR / "configuration_level_phase_map.csv",
        index=False,
    )

    ranked.to_csv(
        OUT_DIR / "ranked_v2_candidates.csv",
        index=False,
    )

    print("\n===== TOP 20 v2 CANDIDATES =====")

    display_columns = [
        "config_id",
        "n_local",
        "observation_probability",
        "noise_std",
        "delta_norm",
        "repair_rank",
        "recurrent_expected_fraction",
        "repairable_expected_fraction",
        "novel_expected_fraction",
        "minimum_expected_fraction",
        "always_retrieve_regret",
        "always_repair_regret",
        "always_reset_regret",
        "mean_oracle_margin",
        "passes_action_stability",
        "passes_reset_nontriviality",
    ]

    print(
        ranked[display_columns]
        .head(20)
        .to_string(index=False)
    )

    print("\n===== V2 DECISION RULE =====")
    print(
        "We are looking for a region where all three expected "
        "actions are stable AND Always Reset has non-negligible "
        "regret. A high action-identification score alone is not "
        "enough."
    )
    print(
        "\n[OK] Episode map: "
        f"{OUT_DIR / 'episode_level_phase_map.csv'}"
    )
    print(
        "[OK] Config map: "
        f"{OUT_DIR / 'configuration_level_phase_map.csv'}"
    )
    print(
        "[OK] Ranked candidates: "
        f"{OUT_DIR / 'ranked_v2_candidates.csv'}"
    )


if __name__ == "__main__":
    main()
