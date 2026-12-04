from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_oracle_v1"
    / "matched_drift_calibration"
)

SEED = 20260713

N_NODES = 12
N_HISTORY = 220
N_LOCAL = 60
N_EVAL = 240
NOISE_STD = 0.24
RIDGE = 0.50

REPAIR_DELTA_NORM = 0.42
REPAIR_RANK = 1

N_EPISODES_PER_SETTING = 500

NOVEL_MIX_GRID = [
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
]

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


def laplacian(
    operator: np.ndarray,
) -> np.ndarray:
    weights = np.abs(operator).copy()
    np.fill_diagonal(weights, 0.0)

    return np.diag(weights.sum(axis=1)) - weights


def prediction_mse(
    operator: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    return float(np.mean(np.square(y - operator @ x)))


def build_current_operator(
    rng: np.random.Generator,
    regime: str,
    transported_truth: np.ndarray,
    novel_mix: float,
) -> np.ndarray:
    if regime == "recurrent":
        return transported_truth

    if regime == "repairable":
        delta = make_low_rank_symmetric_delta(
            rng=rng,
            n_nodes=N_NODES,
            rank=REPAIR_RANK,
            target_norm=REPAIR_DELTA_NORM,
        )

        return stabilize_operator(transported_truth + delta)

    if regime == "novel":
        novel_component = stable_symmetric_operator(
            rng=rng,
            n_nodes=N_NODES,
            spectral_radius=0.72,
        )

        return stabilize_operator(
            novel_mix * transported_truth
            + (1.0 - novel_mix) * novel_component
        )

    raise ValueError(f"Unknown regime: {regime}")


def evaluate_episode(
    rng: np.random.Generator,
    regime: str,
    novel_mix: float,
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

    transported_truth = transport @ old_truth @ transport.T

    current_truth = build_current_operator(
        rng=rng,
        regime=regime,
        transported_truth=transported_truth,
        novel_mix=novel_mix,
    )

    x_hist, y_hist = simulate_pairs(
        rng=rng,
        operator=old_truth,
        n_samples=N_HISTORY,
        noise_std=NOISE_STD,
    )

    old_estimate = ridge_operator(
        x=x_hist,
        y=y_hist,
        ridge=RIDGE,
    )

    retrieved = transport @ old_estimate @ transport.T

    x_local, y_local = simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=N_LOCAL,
        noise_std=NOISE_STD,
    )

    reset = ridge_operator(
        x=x_local,
        y=y_local,
        ridge=RIDGE,
    )

    repaired = retrieved + rank_truncate(
        reset - retrieved,
        rank=REPAIR_RANK,
    )

    x_eval, y_eval = simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=N_EVAL,
        noise_std=NOISE_STD,
    )

    losses = {
        "retrieve": prediction_mse(retrieved, x_eval, y_eval),
        "repair": prediction_mse(repaired, x_eval, y_eval),
        "reset": prediction_mse(reset, x_eval, y_eval),
    }

    oracle_action = min(losses, key=losses.get)

    raw_operator_drift = float(
        np.linalg.norm(
            current_truth - old_truth,
            ord="fro",
        )
    )

    raw_laplacian_drift = float(
        np.linalg.norm(
            laplacian(current_truth)
            - laplacian(old_truth),
            ord="fro",
        )
    )

    transport_defect_truth = float(
        np.linalg.norm(
            laplacian(current_truth) @ transport
            - transport @ laplacian(old_truth),
            ord="fro",
        )
    )

    transport_normalized_residual = float(
        np.linalg.norm(
            current_truth - transported_truth,
            ord="fro",
        )
    )

    return {
        "episode_id": episode_id,
        "regime": regime,
        "novel_mix": novel_mix,
        "oracle_action": oracle_action,
        "oracle_matches_expected": int(
            oracle_action == EXPECTED_ACTION[regime]
        ),
        "loss_retrieve": losses["retrieve"],
        "loss_repair": losses["repair"],
        "loss_reset": losses["reset"],
        "raw_operator_drift_fro": raw_operator_drift,
        "raw_laplacian_drift_fro": raw_laplacian_drift,
        "transport_defect_truth_fro": transport_defect_truth,
        "transport_normalized_residual_fro": (
            transport_normalized_residual
        ),
        "transport_identity_distance_fro": float(
            np.linalg.norm(
                transport - np.eye(N_NODES),
                ord="fro",
            )
        ),
    }


def summarize_distribution(
    frame: pd.DataFrame,
    regime: str,
) -> dict[str, float | str | int]:
    subset = frame[frame["regime"].eq(regime)].copy()

    drift = subset["raw_operator_drift_fro"]

    return {
        "regime": regime,
        "n_episodes": int(len(subset)),
        "expected_action": EXPECTED_ACTION[regime],
        "expected_action_fraction": float(
            subset["oracle_matches_expected"].mean()
        ),
        "raw_drift_mean": float(drift.mean()),
        "raw_drift_std": float(drift.std()),
        "raw_drift_q05": float(drift.quantile(0.05)),
        "raw_drift_q10": float(drift.quantile(0.10)),
        "raw_drift_q25": float(drift.quantile(0.25)),
        "raw_drift_q50": float(drift.quantile(0.50)),
        "raw_drift_q75": float(drift.quantile(0.75)),
        "raw_drift_q90": float(drift.quantile(0.90)),
        "raw_drift_q95": float(drift.quantile(0.95)),
        "raw_laplacian_drift_mean": float(
            subset["raw_laplacian_drift_fro"].mean()
        ),
        "transport_defect_mean": float(
            subset["transport_defect_truth_fro"].mean()
        ),
        "transport_residual_mean": float(
            subset[
                "transport_normalized_residual_fro"
            ].mean()
        ),
        "mean_loss_retrieve": float(
            subset["loss_retrieve"].mean()
        ),
        "mean_loss_repair": float(
            subset["loss_repair"].mean()
        ),
        "mean_loss_reset": float(
            subset["loss_reset"].mean()
        ),
    }


def overlap_width(
    summary: pd.DataFrame,
) -> float:
    lower = float(summary["raw_drift_q10"].max())
    upper = float(summary["raw_drift_q90"].min())

    return max(0.0, upper - lower)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    all_rows = []
    candidate_rows = []

    episode_id = 0

    for novel_mix in NOVEL_MIX_GRID:
        candidate_episode_rows = []

        for regime in [
            "recurrent",
            "repairable",
            "novel",
        ]:
            for _ in range(N_EPISODES_PER_SETTING):
                row = evaluate_episode(
                    rng=rng,
                    regime=regime,
                    novel_mix=novel_mix,
                    episode_id=episode_id,
                )

                candidate_episode_rows.append(row)
                all_rows.append(row)
                episode_id += 1

        candidate_frame = pd.DataFrame(candidate_episode_rows)

        summary_rows = [
            summarize_distribution(
                candidate_frame,
                regime=regime,
            )
            for regime in [
                "recurrent",
                "repairable",
                "novel",
            ]
        ]

        candidate_summary = pd.DataFrame(summary_rows)

        action_floor = float(
            candidate_summary[
                "expected_action_fraction"
            ].min()
        )

        q10_q90_overlap = overlap_width(candidate_summary)

        candidate_rows.append(
            {
                "novel_mix": novel_mix,
                "q10_q90_overlap_width": q10_q90_overlap,
                "minimum_expected_action_fraction": action_floor,
                "mean_expected_action_fraction": float(
                    candidate_summary[
                        "expected_action_fraction"
                    ].mean()
                ),
                "recurrent_expected_fraction": float(
                    candidate_summary.loc[
                        candidate_summary["regime"].eq(
                            "recurrent"
                        ),
                        "expected_action_fraction",
                    ].iloc[0]
                ),
                "repairable_expected_fraction": float(
                    candidate_summary.loc[
                        candidate_summary["regime"].eq(
                            "repairable"
                        ),
                        "expected_action_fraction",
                    ].iloc[0]
                ),
                "novel_expected_fraction": float(
                    candidate_summary.loc[
                        candidate_summary["regime"].eq(
                            "novel"
                        ),
                        "expected_action_fraction",
                    ].iloc[0]
                ),
                "raw_drift_mean_range": float(
                    candidate_summary["raw_drift_mean"].max()
                    - candidate_summary["raw_drift_mean"].min()
                ),
            }
        )

        candidate_summary.insert(0, "novel_mix", novel_mix)

        candidate_summary.to_csv(
            OUT_DIR
            / f"regime_summary_mix_{novel_mix:.2f}.csv",
            index=False,
        )

    all_episodes = pd.DataFrame(all_rows)

    all_episodes.to_csv(
        OUT_DIR / "all_calibration_episodes.csv",
        index=False,
    )

    candidates = pd.DataFrame(candidate_rows)

    candidates["passes_action_stability"] = (
        candidates["minimum_expected_action_fraction"]
        >= 0.80
    )

    candidates = candidates.sort_values(
        [
            "passes_action_stability",
            "q10_q90_overlap_width",
            "minimum_expected_action_fraction",
            "raw_drift_mean_range",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)

    candidates.to_csv(
        OUT_DIR / "novel_mix_candidate_ranking.csv",
        index=False,
    )

    selected = candidates.iloc[0].to_dict()

    with open(
        OUT_DIR / "recommended_calibration_candidate.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {
                "seed": SEED,
                "n_nodes": N_NODES,
                "n_history": N_HISTORY,
                "n_local": N_LOCAL,
                "n_eval": N_EVAL,
                "noise_std": NOISE_STD,
                "ridge": RIDGE,
                "repair_delta_norm": REPAIR_DELTA_NORM,
                "repair_rank": REPAIR_RANK,
                "n_episodes_per_setting": (
                    N_EPISODES_PER_SETTING
                ),
                "selection_rule": (
                    "maximize common q10-q90 raw-drift "
                    "overlap subject to all three expected "
                    "oracle-action fractions >= 0.80; then "
                    "maximize minimum action fraction and "
                    "minimize mean-drift range."
                ),
                "recommended_candidate": selected,
            },
            handle,
            indent=2,
        )

    print("\n===== MATCHED-DRIFT R/P/Z CALIBRATION =====")
    print(f"Seed: {SEED}")
    print(
        "Frozen repair anchor: "
        f"n_local={N_LOCAL}, "
        f"noise={NOISE_STD}, "
        f"delta_norm={REPAIR_DELTA_NORM}, "
        f"rank={REPAIR_RANK}"
    )

    print("\n===== NOVEL MIX CANDIDATE RANKING =====")
    print(candidates.to_string(index=False))

    best_mix = float(selected["novel_mix"])

    best_summary_path = (
        OUT_DIR
        / f"regime_summary_mix_{best_mix:.2f}.csv"
    )

    best_summary = pd.read_csv(best_summary_path)

    print("\n===== RECOMMENDED CANDIDATE: REGIME SUMMARY =====")
    print(best_summary.to_string(index=False))

    lower = float(best_summary["raw_drift_q10"].max())
    upper = float(best_summary["raw_drift_q90"].min())

    print("\n===== COMMON RAW-DRIFT BAND =====")
    print(
        f"q10-q90 overlap: [{lower:.6f}, {upper:.6f}]"
    )
    print(
        f"width: {max(0.0, upper - lower):.6f}"
    )

    print(
        "\nInterpretation:"
        "\n- A positive overlap width means all three regimes "
        "share a substantial apparent-drift interval."
        "\n- Action stability must remain high before this "
        "candidate can be frozen."
        "\n- The next script will draw an independent benchmark "
        "from this candidate and match episodes inside the common "
        "drift band."
    )

    print(
        "\n[OK] Candidate ranking: "
        f"{OUT_DIR / 'novel_mix_candidate_ranking.csv'}"
    )
    print(
        "[OK] Recommendation: "
        f"{OUT_DIR / 'recommended_calibration_candidate.json'}"
    )


if __name__ == "__main__":
    main()
