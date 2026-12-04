from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_oracle_v1"
    / "matched_drift_calibration"
)

RECOMMENDATION_PATH = (
    CALIBRATION_DIR
    / "recommended_calibration_candidate.json"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_benchmark_v1_frozen"
)

SEED = 20260721

N_NODES = 12
N_HISTORY = 220
N_LOCAL = 60
N_EVAL = 240
NOISE_STD = 0.24
RIDGE = 0.50

REPAIR_DELTA_NORM = 0.42
REPAIR_RANK = 1
NOVEL_MIX = 0.0

N_ACCEPTED_PER_REGIME = 1800
MAX_ATTEMPTS_PER_REGIME = 30000

SPLIT_FRACTIONS = {
    "train": 0.50,
    "val": 0.25,
    "test": 0.25,
}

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

    weights = singular_values / singular_values.sum()

    entropy = -float(
        np.sum(weights * np.log(weights + 1e-12))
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


def build_current_operator(
    rng: np.random.Generator,
    regime: str,
    transported_truth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if regime == "recurrent":
        return transported_truth, np.zeros_like(
            transported_truth
        )

    if regime == "repairable":
        delta = make_low_rank_symmetric_delta(
            rng=rng,
            n_nodes=N_NODES,
            rank=REPAIR_RANK,
            target_norm=REPAIR_DELTA_NORM,
        )

        return (
            stabilize_operator(transported_truth + delta),
            delta,
        )

    if regime == "novel":
        novel_component = stable_symmetric_operator(
            rng=rng,
            n_nodes=N_NODES,
            spectral_radius=0.72,
        )

        current = stabilize_operator(
            NOVEL_MIX * transported_truth
            + (1.0 - NOVEL_MIX) * novel_component
        )

        return current, current - transported_truth

    raise ValueError(f"Unknown regime: {regime}")


def evaluate_candidate(
    rng: np.random.Generator,
    regime: str,
    candidate_id: int,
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

    current_truth, true_residual = build_current_operator(
        rng=rng,
        regime=regime,
        transported_truth=transported_truth,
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

    residual_estimate = reset - retrieved

    repaired = retrieved + rank_truncate(
        residual_estimate,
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

    sorted_losses = sorted(losses.values())
    oracle_margin = float(sorted_losses[1] - sorted_losses[0])

    local_residual = y_local - reset @ x_local

    observable_transport_defect = float(
        np.linalg.norm(
            laplacian(reset) @ transport
            - transport @ laplacian(old_estimate),
            ord="fro",
        )
    )

    true_transport_defect = float(
        np.linalg.norm(
            laplacian(current_truth) @ transport
            - transport @ laplacian(old_truth),
            ord="fro",
        )
    )

    return {
        "candidate_id": candidate_id,
        "regime_hidden": regime,
        "oracle_action": oracle_action,
        "expected_action": EXPECTED_ACTION[regime],
        "oracle_matches_expected": int(
            oracle_action == EXPECTED_ACTION[regime]
        ),
        "loss_retrieve": losses["retrieve"],
        "loss_repair": losses["repair"],
        "loss_reset": losses["reset"],
        "oracle_loss": losses[oracle_action],
        "oracle_margin": oracle_margin,

        # Observable gate inputs.
        "obs_apparent_raw_drift": float(
            np.linalg.norm(
                reset - old_estimate,
                ord="fro",
            )
        ),
        "obs_transport_defect": observable_transport_defect,
        "obs_transport_residual_norm": float(
            np.linalg.norm(
                residual_estimate,
                ord="fro",
            )
        ),
        "obs_residual_effective_rank": effective_rank(
            residual_estimate
        ),
        "obs_residual_rank1_energy": rank_one_energy_ratio(
            residual_estimate
        ),
        "obs_local_fit_mse": float(
            np.mean(np.square(local_residual))
        ),
        "obs_local_gram_condition": float(
            np.linalg.cond(x_local @ x_local.T + RIDGE * np.eye(N_NODES))
        ),
        "obs_transport_identity_distance": float(
            np.linalg.norm(
                transport - np.eye(N_NODES),
                ord="fro",
            )
        ),

        # Hidden truth diagnostics. Never usable by a learned gate.
        "truth_apparent_raw_drift": float(
            np.linalg.norm(
                current_truth - old_truth,
                ord="fro",
            )
        ),
        "truth_transport_defect": true_transport_defect,
        "truth_transport_residual_norm": float(
            np.linalg.norm(
                current_truth - transported_truth,
                ord="fro",
            )
        ),
        "truth_residual_effective_rank": effective_rank(
            true_residual
        ),
        "truth_residual_rank1_energy": rank_one_energy_ratio(
            true_residual
        ),
        "truth_transport_identity_distance": float(
            np.linalg.norm(
                transport - np.eye(N_NODES),
                ord="fro",
            )
        ),
    }


def derive_common_band() -> tuple[float, float]:
    if not RECOMMENDATION_PATH.exists():
        raise FileNotFoundError(
            f"Missing frozen recommendation: {RECOMMENDATION_PATH}"
        )

    recommendation = json.loads(
        RECOMMENDATION_PATH.read_text(encoding="utf-8")
    )

    candidate = recommendation["recommended_candidate"]

    frozen_mix = float(candidate["novel_mix"])

    if abs(frozen_mix - NOVEL_MIX) > 1e-12:
        raise RuntimeError(
            "NOVEL_MIX does not match the frozen calibration "
            f"recommendation. expected={frozen_mix}, "
            f"configured={NOVEL_MIX}"
        )

    summary_path = (
        CALIBRATION_DIR
        / f"regime_summary_mix_{NOVEL_MIX:.2f}.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing frozen calibration summary: {summary_path}"
        )

    summary = pd.read_csv(summary_path)

    lower = float(summary["raw_drift_q10"].max())
    upper = float(summary["raw_drift_q90"].min())

    if lower >= upper:
        raise RuntimeError(
            f"Frozen common drift band is empty: [{lower}, {upper}]"
        )

    return lower, upper


def assign_splits(
    frame: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    output_frames = []

    for regime, group in frame.groupby(
        "regime_hidden",
        sort=True,
    ):
        shuffled = group.sample(
            frac=1.0,
            random_state=int(
                rng.integers(0, 2**31 - 1)
            ),
        ).reset_index(drop=True)

        n = len(shuffled)
        n_train = int(round(SPLIT_FRACTIONS["train"] * n))
        n_val = int(round(SPLIT_FRACTIONS["val"] * n))
        n_test = n - n_train - n_val

        if min(n_train, n_val, n_test) <= 0:
            raise RuntimeError(
                f"Invalid split counts for {regime}: "
                f"{n_train}, {n_val}, {n_test}"
            )

        shuffled["split"] = (
            ["train"] * n_train
            + ["val"] * n_val
            + ["test"] * n_test
        )

        output_frames.append(shuffled)

    return pd.concat(
        output_frames,
        ignore_index=True,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    drift_lower, drift_upper = derive_common_band()

    rng = np.random.default_rng(SEED)

    accepted_frames = []
    construction_rows = []

    global_candidate_id = 0

    for regime in [
        "recurrent",
        "repairable",
        "novel",
    ]:
        accepted = []
        attempts = 0

        while (
            len(accepted) < N_ACCEPTED_PER_REGIME
            and attempts < MAX_ATTEMPTS_PER_REGIME
        ):
            row = evaluate_candidate(
                rng=rng,
                regime=regime,
                candidate_id=global_candidate_id,
            )

            global_candidate_id += 1
            attempts += 1

            drift = float(row["truth_apparent_raw_drift"])

            if drift_lower <= drift <= drift_upper:
                accepted.append(row)

        if len(accepted) < N_ACCEPTED_PER_REGIME:
            raise RuntimeError(
                f"Could not collect enough accepted episodes for "
                f"{regime}. accepted={len(accepted)}, "
                f"attempts={attempts}, "
                f"required={N_ACCEPTED_PER_REGIME}"
            )

        accepted_frame = pd.DataFrame(accepted)

        construction_rows.append(
            {
                "regime": regime,
                "attempts": attempts,
                "accepted": len(accepted_frame),
                "acceptance_rate": float(
                    len(accepted_frame) / attempts
                ),
                "oracle_expected_action_fraction": float(
                    accepted_frame[
                        "oracle_matches_expected"
                    ].mean()
                ),
                "truth_drift_mean": float(
                    accepted_frame[
                        "truth_apparent_raw_drift"
                    ].mean()
                ),
                "truth_drift_std": float(
                    accepted_frame[
                        "truth_apparent_raw_drift"
                    ].std()
                ),
            }
        )

        accepted_frames.append(accepted_frame)

    benchmark = pd.concat(
        accepted_frames,
        ignore_index=True,
    )

    benchmark = assign_splits(
        frame=benchmark,
        rng=rng,
    )

    benchmark.to_csv(
        OUT_DIR / "frozen_matched_drift_benchmark.csv",
        index=False,
    )

    construction = pd.DataFrame(construction_rows)

    construction.to_csv(
        OUT_DIR / "benchmark_construction_audit.csv",
        index=False,
    )

    split_summary = (
        benchmark.groupby(
            ["split", "regime_hidden"],
            as_index=False,
        )
        .agg(
            n_episodes=("candidate_id", "size"),
            expected_action_fraction=(
                "oracle_matches_expected",
                "mean",
            ),
            mean_truth_drift=(
                "truth_apparent_raw_drift",
                "mean",
            ),
            std_truth_drift=(
                "truth_apparent_raw_drift",
                "std",
            ),
            q10_truth_drift=(
                "truth_apparent_raw_drift",
                lambda x: float(x.quantile(0.10)),
            ),
            q90_truth_drift=(
                "truth_apparent_raw_drift",
                lambda x: float(x.quantile(0.90)),
            ),
            mean_obs_transport_defect=(
                "obs_transport_defect",
                "mean",
            ),
            mean_truth_transport_defect=(
                "truth_transport_defect",
                "mean",
            ),
            mean_obs_residual_erank=(
                "obs_residual_effective_rank",
                "mean",
            ),
            mean_truth_residual_erank=(
                "truth_residual_effective_rank",
                "mean",
            ),
        )
    )

    split_summary.to_csv(
        OUT_DIR / "benchmark_split_audit.csv",
        index=False,
    )

    visible_columns = [
        "candidate_id",
        "split",
        "obs_apparent_raw_drift",
        "obs_transport_defect",
        "obs_transport_residual_norm",
        "obs_residual_effective_rank",
        "obs_residual_rank1_energy",
        "obs_local_fit_mse",
        "obs_local_gram_condition",
        "obs_transport_identity_distance",
    ]

    benchmark[visible_columns].to_csv(
        OUT_DIR / "gate_observable_features.csv",
        index=False,
    )

    hidden_columns = [
        "candidate_id",
        "split",
        "regime_hidden",
        "oracle_action",
        "expected_action",
        "oracle_matches_expected",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
        "oracle_loss",
        "oracle_margin",
        "truth_apparent_raw_drift",
        "truth_transport_defect",
        "truth_transport_residual_norm",
        "truth_residual_effective_rank",
        "truth_residual_rank1_energy",
    ]

    benchmark[hidden_columns].to_csv(
        OUT_DIR / "oracle_and_hidden_truth.csv",
        index=False,
    )

    print("\n===== FROZEN MATCHED-DRIFT R/P/Z BENCHMARK =====")
    print(f"Independent seed: {SEED}")
    print(
        "Frozen common truth raw-drift band: "
        f"[{drift_lower:.6f}, {drift_upper:.6f}]"
    )
    print(
        "Accepted episodes per regime: "
        f"{N_ACCEPTED_PER_REGIME}"
    )
    print(
        "Total benchmark episodes: "
        f"{len(benchmark)}"
    )

    print("\n===== CONSTRUCTION AUDIT =====")
    print(construction.to_string(index=False))

    print("\n===== SPLIT / REGIME AUDIT =====")
    print(split_summary.to_string(index=False))

    print(
        "\n===== OBSERVABLE FEATURES AVAILABLE TO FUTURE GATE ====="
    )
    print("\n".join(f"- {name}" for name in visible_columns[2:]))

    print(
        "\n===== HIDDEN COLUMNS FOR ORACLE EVALUATION ONLY ====="
    )
    print(
        "\n".join(
            f"- {name}"
            for name in [
                "regime_hidden",
                "oracle_action",
                "loss_retrieve",
                "loss_repair",
                "loss_reset",
                "truth_transport_defect",
                "truth_transport_residual_norm",
                "truth_residual_effective_rank",
            ]
        )
    )

    print(
        "\n[OK] Full benchmark: "
        f"{OUT_DIR / 'frozen_matched_drift_benchmark.csv'}"
    )
    print(
        "[OK] Observable gate inputs: "
        f"{OUT_DIR / 'gate_observable_features.csv'}"
    )
    print(
        "[OK] Oracle-only evaluation data: "
        f"{OUT_DIR / 'oracle_and_hidden_truth.csv'}"
    )


if __name__ == "__main__":
    main()
