from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DIAGNOSTIC_SCRIPT = (
    ROOT
    / "implementation"
    / "62_diagnose_masked_lowrank_repair_v2.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "matched_drift_calibration"
)

SEED = 20260729

# Frozen v2 development anchor.
N_LOCAL = 48
OBSERVATION_PROBABILITY = 0.45
NOISE_STD = 0.18
DELTA_NORM = 0.55
REPAIR_RANK = 1

N_EPISODES_PER_REGIME = 300

# novel_mix=0 means fully novel mechanism.
# Larger values preserve more transported historical structure.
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
    "repairable": "repair_masked",
    "novel": "reset",
}


def load_diagnostic_module():
    if not DIAGNOSTIC_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing masked-repair diagnostic: {DIAGNOSTIC_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "masked_repair_v2_diagnostic",
        DIAGNOSTIC_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load masked-repair diagnostic module."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def build_novel_truth(
    source_module,
    rng: np.random.Generator,
    transported_truth: np.ndarray,
    novel_mix: float,
) -> tuple[np.ndarray, np.ndarray]:
    novel_component = source_module.stable_symmetric_operator(
        rng=rng,
        n_nodes=source_module.N_NODES,
        spectral_radius=0.72,
    )

    current = source_module.stabilize_operator(
        novel_mix * transported_truth
        + (1.0 - novel_mix) * novel_component
    )

    return current, current - transported_truth


def evaluate_episode(
    diagnostic_module,
    source_module,
    rng: np.random.Generator,
    regime: str,
    novel_mix: float,
    episode_id: int,
) -> dict[str, float | int | str]:
    config = {
        "name": "frozen_v2_anchor",
        "n_local": N_LOCAL,
        "observation_probability": OBSERVATION_PROBABILITY,
        "noise_std": NOISE_STD,
        "delta_norm": DELTA_NORM,
        "repair_rank": REPAIR_RANK,
    }

    old_truth = source_module.stable_symmetric_operator(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transport = source_module.make_permutation(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transported_truth = transport @ old_truth @ transport.T

    if regime == "recurrent":
        current_truth = transported_truth
        true_residual = np.zeros_like(transported_truth)

    elif regime == "repairable":
        current_truth, true_residual = (
            source_module.current_operator(
                rng=rng,
                regime="repairable",
                transported_truth=transported_truth,
                delta_norm=DELTA_NORM,
                repair_rank=REPAIR_RANK,
            )
        )

    elif regime == "novel":
        current_truth, true_residual = build_novel_truth(
            source_module=source_module,
            rng=rng,
            transported_truth=transported_truth,
            novel_mix=novel_mix,
        )

    else:
        raise ValueError(f"Unknown regime: {regime}")

    x_history, y_history = source_module.simulate_pairs(
        rng=rng,
        operator=old_truth,
        n_samples=source_module.N_HISTORY,
        noise_std=NOISE_STD,
    )

    old_estimate = source_module.ridge_operator(
        x=x_history,
        y=y_history,
        ridge=source_module.RIDGE,
    )

    retrieve = transport @ old_estimate @ transport.T

    x_local, y_local = source_module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=N_LOCAL,
        noise_std=NOISE_STD,
    )

    observation_mask = source_module.make_output_observation_mask(
        rng=rng,
        n_nodes=source_module.N_NODES,
        n_samples=N_LOCAL,
        observation_probability=OBSERVATION_PROBABILITY,
    )

    reset, reset_diagnostics = (
        source_module.masked_rowwise_ridge_operator(
            x=x_local,
            y=y_local,
            observation_mask=observation_mask,
            ridge=source_module.RIDGE,
        )
    )

    repair_masked, masked_diagnostics = (
        diagnostic_module.masked_lowrank_residual_repair(
            retrieve=retrieve,
            x_local=x_local,
            y_local=y_local,
            observation_mask=observation_mask,
            rank=REPAIR_RANK,
            ridge_penalty=diagnostic_module.MASKED_REPAIR_LAMBDA,
            max_iter=diagnostic_module.MASKED_REPAIR_MAX_ITER,
            tolerance=diagnostic_module.MASKED_REPAIR_TOL,
            rank_truncate=source_module.rank_truncate,
        )
    )

    x_eval, y_eval = source_module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=source_module.N_EVAL,
        noise_std=NOISE_STD,
    )

    losses = {
        "retrieve": source_module.prediction_mse(
            retrieve,
            x_eval,
            y_eval,
        ),
        "repair_masked": source_module.prediction_mse(
            repair_masked,
            x_eval,
            y_eval,
        ),
        "reset": source_module.prediction_mse(
            reset,
            x_eval,
            y_eval,
        ),
    }

    oracle_action = min(losses, key=losses.get)

    sorted_losses = np.sort(
        np.array(list(losses.values()), dtype=np.float64)
    )

    residual_estimate = reset - retrieve

    return {
        "episode_id": episode_id,
        "regime": regime,
        "novel_mix": novel_mix,
        "oracle_action": oracle_action,
        "expected_action": EXPECTED_ACTION[regime],
        "oracle_matches_expected": int(
            oracle_action == EXPECTED_ACTION[regime]
        ),
        "loss_retrieve": losses["retrieve"],
        "loss_repair_masked": losses["repair_masked"],
        "loss_reset": losses["reset"],
        "oracle_loss": losses[oracle_action],
        "oracle_margin": float(
            sorted_losses[1] - sorted_losses[0]
        ),

        "truth_apparent_raw_drift": float(
            np.linalg.norm(
                current_truth - old_truth,
                ord="fro",
            )
        ),
        "truth_transport_residual_norm": float(
            np.linalg.norm(
                current_truth - transported_truth,
                ord="fro",
            )
        ),
        "truth_transport_defect": float(
            np.linalg.norm(
                source_module.laplacian(current_truth) @ transport
                - transport
                @ source_module.laplacian(old_truth),
                ord="fro",
            )
        ),

        "obs_transport_defect": float(
            np.linalg.norm(
                source_module.laplacian(reset) @ transport
                - transport
                @ source_module.laplacian(old_estimate),
                ord="fro",
            )
        ),
        "obs_naive_residual_norm": float(
            np.linalg.norm(
                residual_estimate,
                ord="fro",
            )
        ),
        "obs_mean_row_observations": reset_diagnostics[
            "mean_row_observations"
        ],
        "masked_repair_delta_norm": masked_diagnostics[
            "masked_repair_delta_norm"
        ],
    }


def summarize_regime(
    frame: pd.DataFrame,
    regime: str,
) -> dict[str, float | str | int]:
    subset = frame[frame["regime"].eq(regime)]

    drift = subset["truth_apparent_raw_drift"]

    return {
        "regime": regime,
        "n_episodes": int(len(subset)),
        "expected_action": EXPECTED_ACTION[regime],
        "expected_action_fraction": float(
            subset["oracle_matches_expected"].mean()
        ),
        "raw_drift_mean": float(drift.mean()),
        "raw_drift_std": float(drift.std()),
        "raw_drift_q10": float(drift.quantile(0.10)),
        "raw_drift_q90": float(drift.quantile(0.90)),
        "transport_defect_mean": float(
            subset["truth_transport_defect"].mean()
        ),
        "transport_residual_mean": float(
            subset["truth_transport_residual_norm"].mean()
        ),
        "mean_loss_retrieve": float(
            subset["loss_retrieve"].mean()
        ),
        "mean_loss_repair_masked": float(
            subset["loss_repair_masked"].mean()
        ),
        "mean_loss_reset": float(
            subset["loss_reset"].mean()
        ),
        "mean_oracle_margin": float(
            subset["oracle_margin"].mean()
        ),
    }


def q10_q90_overlap(
    summary: pd.DataFrame,
) -> float:
    lower = float(summary["raw_drift_q10"].max())
    upper = float(summary["raw_drift_q90"].min())

    return max(0.0, upper - lower)


def main() -> None:
    diagnostic_module = load_diagnostic_module()
    source_module = diagnostic_module.load_source_module()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    all_rows = []
    candidate_rows = []

    episode_id = 0

    print("\n===== MASKED-REPAIR v2 MATCHED-DRIFT CALIBRATION =====")
    print(
        "Frozen development anchor: "
        f"n_local={N_LOCAL}, "
        f"obs={OBSERVATION_PROBABILITY}, "
        f"noise={NOISE_STD}, "
        f"delta={DELTA_NORM}, "
        f"rank={REPAIR_RANK}"
    )

    for novel_mix in NOVEL_MIX_GRID:
        candidate_episode_rows = []

        for regime in [
            "recurrent",
            "repairable",
            "novel",
        ]:
            for _ in range(N_EPISODES_PER_REGIME):
                row = evaluate_episode(
                    diagnostic_module=diagnostic_module,
                    source_module=source_module,
                    rng=rng,
                    regime=regime,
                    novel_mix=novel_mix,
                    episode_id=episode_id,
                )

                candidate_episode_rows.append(row)
                all_rows.append(row)
                episode_id += 1

        candidate_frame = pd.DataFrame(candidate_episode_rows)

        summary = pd.DataFrame(
            [
                summarize_regime(candidate_frame, regime)
                for regime in [
                    "recurrent",
                    "repairable",
                    "novel",
                ]
            ]
        )

        summary.to_csv(
            OUT_DIR / f"regime_summary_mix_{novel_mix:.2f}.csv",
            index=False,
        )

        candidate_rows.append(
            {
                "novel_mix": novel_mix,
                "q10_q90_overlap_width": q10_q90_overlap(
                    summary
                ),
                "minimum_expected_action_fraction": float(
                    summary["expected_action_fraction"].min()
                ),
                "mean_expected_action_fraction": float(
                    summary["expected_action_fraction"].mean()
                ),
                "raw_drift_mean_range": float(
                    summary["raw_drift_mean"].max()
                    - summary["raw_drift_mean"].min()
                ),
                "recurrent_expected_fraction": float(
                    summary.loc[
                        summary["regime"].eq("recurrent"),
                        "expected_action_fraction",
                    ].iloc[0]
                ),
                "repairable_expected_fraction": float(
                    summary.loc[
                        summary["regime"].eq("repairable"),
                        "expected_action_fraction",
                    ].iloc[0]
                ),
                "novel_expected_fraction": float(
                    summary.loc[
                        summary["regime"].eq("novel"),
                        "expected_action_fraction",
                    ].iloc[0]
                ),
            }
        )

        print(
            f"[OK] novel_mix={novel_mix:.2f}"
        )

    all_episodes = pd.DataFrame(all_rows)
    candidates = pd.DataFrame(candidate_rows)

    candidates["passes_action_stability"] = (
        candidates["minimum_expected_action_fraction"] >= 0.85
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

    all_episodes.to_csv(
        OUT_DIR / "all_calibration_episodes.csv",
        index=False,
    )

    selected = candidates.iloc[0].to_dict()

    metadata = {
        "seed": SEED,
        "development_anchor": {
            "n_local": N_LOCAL,
            "observation_probability": OBSERVATION_PROBABILITY,
            "noise_std": NOISE_STD,
            "delta_norm": DELTA_NORM,
            "repair_rank": REPAIR_RANK,
        },
        "n_episodes_per_regime": N_EPISODES_PER_REGIME,
        "selection_rule": (
            "maximize common q10-q90 truth raw-drift overlap "
            "subject to minimum expected-action fraction >= 0.85; "
            "then maximize action stability and minimize mean-drift range."
        ),
        "recommended_candidate": selected,
    }

    (OUT_DIR / "recommended_candidate.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    best_mix = float(selected["novel_mix"])

    best_summary = pd.read_csv(
        OUT_DIR / f"regime_summary_mix_{best_mix:.2f}.csv"
    )

    lower = float(best_summary["raw_drift_q10"].max())
    upper = float(best_summary["raw_drift_q90"].min())

    print("\n===== CANDIDATE RANKING =====")
    print(candidates.to_string(index=False))

    print("\n===== RECOMMENDED REGIME SUMMARY =====")
    print(best_summary.to_string(index=False))

    print("\n===== COMMON RAW-DRIFT BAND =====")
    print(
        f"[{lower:.6f}, {upper:.6f}], "
        f"width={max(0.0, upper - lower):.6f}"
    )

    print(
        "\n===== DECISION RULE ====="
        "\n- A candidate is admissible only if all expected actions "
        "remain stable and the three regimes overlap in raw drift."
        "\n- This is still calibration; no benchmark test split "
        "exists yet."
        "\n- The next stage will independently generate a frozen "
        "matched-drift v2 benchmark from the selected candidate."
    )

    print(
        "\n[OK] Candidate ranking: "
        f"{OUT_DIR / 'novel_mix_candidate_ranking.csv'}"
    )
    print(
        "[OK] Recommendation: "
        f"{OUT_DIR / 'recommended_candidate.json'}"
    )


if __name__ == "__main__":
    main()
