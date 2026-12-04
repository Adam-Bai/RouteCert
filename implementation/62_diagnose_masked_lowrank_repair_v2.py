from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE_SCRIPT = (
    ROOT
    / "implementation"
    / "61_audit_partial_observability_rpr_v2_phase_map.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "masked_repair_diagnostic"
)

SEED = 20260727
N_EPISODES_PER_REGIME = 160

# Representative settings chosen from the failed v2 map:
# one with the highest repair fraction, plus nearby easier/harder variants.
CONFIGURATIONS = [
    {
        "name": "v2_top42",
        "n_local": 48,
        "observation_probability": 0.45,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "repair_rank": 1,
    },
    {
        "name": "v2_top34",
        "n_local": 48,
        "observation_probability": 0.25,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "repair_rank": 1,
    },
    {
        "name": "more_local_evidence",
        "n_local": 64,
        "observation_probability": 0.55,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "repair_rank": 1,
    },
    {
        "name": "harder_noise",
        "n_local": 48,
        "observation_probability": 0.45,
        "noise_std": 0.28,
        "delta_norm": 0.55,
        "repair_rank": 1,
    },
]

# Fixed projected-gradient solver settings.
# These are not tuned per configuration.
MASKED_REPAIR_LAMBDA = 0.10
MASKED_REPAIR_MAX_ITER = 350
MASKED_REPAIR_TOL = 1e-8


def load_source_module():
    if not SOURCE_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing v2 source script: {SOURCE_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "partial_obs_v2",
        SOURCE_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load v2 source module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def masked_lowrank_residual_repair(
    retrieve: np.ndarray,
    x_local: np.ndarray,
    y_local: np.ndarray,
    observation_mask: np.ndarray,
    rank: int,
    ridge_penalty: float,
    max_iter: int,
    tolerance: float,
    rank_truncate,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Estimate a low-rank correction Delta directly from observed residuals:

        min_{rank(Delta)<=r}
          || M ⊙ [Y - (Retrieve + Delta) X] ||_F^2
          + lambda ||Delta||_F^2.

    Crucially, missing local outputs do not become fake zero rows
    and are never converted into a reset-minus-retrieve artifact.
    """
    n_nodes = retrieve.shape[0]

    residual_target = y_local - retrieve @ x_local

    delta = np.zeros(
        (n_nodes, n_nodes),
        dtype=np.float64,
    )

    spectral_norm_sq = float(
        np.linalg.norm(x_local, ord=2) ** 2
    )

    step_size = 0.90 / (
        spectral_norm_sq + ridge_penalty + 1e-12
    )

    previous_objective = np.inf
    converged = False

    for iteration in range(max_iter):
        residual_error = (
            (delta @ x_local - residual_target)
            * observation_mask
        )

        gradient = (
            residual_error @ x_local.T
            + ridge_penalty * delta
        )

        updated = delta - step_size * gradient

        delta = rank_truncate(updated, rank=rank)

        objective = float(
            np.sum(
                np.square(
                    (
                        delta @ x_local - residual_target
                    )
                    * observation_mask
                )
            )
            + ridge_penalty * np.sum(np.square(delta))
        )

        relative_change = abs(
            previous_objective - objective
        ) / max(abs(previous_objective), 1.0)

        if (
            iteration > 5
            and relative_change < tolerance
        ):
            converged = True
            break

        previous_objective = objective

    return (
        retrieve + delta,
        {
            "masked_repair_objective": objective,
            "masked_repair_iterations": int(iteration + 1),
            "masked_repair_converged": int(converged),
            "masked_repair_delta_norm": float(
                np.linalg.norm(delta, ord="fro")
            ),
        },
    )


def evaluate_episode(
    module,
    rng: np.random.Generator,
    regime: str,
    config: dict,
    episode_id: int,
) -> dict[str, float | int | str]:
    old_truth = module.stable_symmetric_operator(
        rng=rng,
        n_nodes=module.N_NODES,
    )

    transport = module.make_permutation(
        rng=rng,
        n_nodes=module.N_NODES,
    )

    transported_truth = (
        transport @ old_truth @ transport.T
    )

    new_truth, true_residual = module.current_operator(
        rng=rng,
        regime=regime,
        transported_truth=transported_truth,
        delta_norm=config["delta_norm"],
        repair_rank=config["repair_rank"],
    )

    x_history, y_history = module.simulate_pairs(
        rng=rng,
        operator=old_truth,
        n_samples=module.N_HISTORY,
        noise_std=config["noise_std"],
    )

    old_estimate = module.ridge_operator(
        x=x_history,
        y=y_history,
        ridge=module.RIDGE,
    )

    retrieve = (
        transport @ old_estimate @ transport.T
    )

    x_local, y_local = module.simulate_pairs(
        rng=rng,
        operator=new_truth,
        n_samples=config["n_local"],
        noise_std=config["noise_std"],
    )

    observation_mask = module.make_output_observation_mask(
        rng=rng,
        n_nodes=module.N_NODES,
        n_samples=config["n_local"],
        observation_probability=(
            config["observation_probability"]
        ),
    )

    reset, reset_diagnostics = (
        module.masked_rowwise_ridge_operator(
            x=x_local,
            y=y_local,
            observation_mask=observation_mask,
            ridge=module.RIDGE,
        )
    )

    # Existing v2 definition: shown only to identify the failure mode.
    naive_residual = reset - retrieve

    repair_naive = retrieve + module.rank_truncate(
        naive_residual,
        rank=config["repair_rank"],
    )

    # Correct partial-observation repair:
    # infer a low-rank residual directly from observed residual outputs.
    repair_masked, masked_diagnostics = (
        masked_lowrank_residual_repair(
            retrieve=retrieve,
            x_local=x_local,
            y_local=y_local,
            observation_mask=observation_mask,
            rank=config["repair_rank"],
            ridge_penalty=MASKED_REPAIR_LAMBDA,
            max_iter=MASKED_REPAIR_MAX_ITER,
            tolerance=MASKED_REPAIR_TOL,
            rank_truncate=module.rank_truncate,
        )
    )

    # Diagnostic-only upper bound: full local Y is available.
    # It must never be presented as a deployable method.
    full_residual_target = y_local - retrieve @ x_local

    full_residual_estimate = module.ridge_operator(
        x=x_local,
        y=full_residual_target,
        ridge=module.RIDGE,
    )

    repair_full_local_upper = retrieve + module.rank_truncate(
        full_residual_estimate,
        rank=config["repair_rank"],
    )

    x_eval, y_eval = module.simulate_pairs(
        rng=rng,
        operator=new_truth,
        n_samples=module.N_EVAL,
        noise_std=config["noise_std"],
    )

    losses = {
        "retrieve": module.prediction_mse(
            retrieve,
            x_eval,
            y_eval,
        ),
        "reset": module.prediction_mse(
            reset,
            x_eval,
            y_eval,
        ),
        "repair_naive": module.prediction_mse(
            repair_naive,
            x_eval,
            y_eval,
        ),
        "repair_masked": module.prediction_mse(
            repair_masked,
            x_eval,
            y_eval,
        ),
        "repair_full_local_upper": module.prediction_mse(
            repair_full_local_upper,
            x_eval,
            y_eval,
        ),
    }

    deployment_losses = {
        "retrieve": losses["retrieve"],
        "repair_masked": losses["repair_masked"],
        "reset": losses["reset"],
    }

    deployment_oracle = min(
        deployment_losses,
        key=deployment_losses.get,
    )

    naive_oracle = min(
        {
            "retrieve": losses["retrieve"],
            "repair_naive": losses["repair_naive"],
            "reset": losses["reset"],
        },
        key=lambda action: {
            "retrieve": losses["retrieve"],
            "repair_naive": losses["repair_naive"],
            "reset": losses["reset"],
        }[action],
    )

    upper_oracle = min(
        {
            "retrieve": losses["retrieve"],
            "repair_full_local_upper": (
                losses["repair_full_local_upper"]
            ),
            "reset": losses["reset"],
        },
        key=lambda action: {
            "retrieve": losses["retrieve"],
            "repair_full_local_upper": (
                losses["repair_full_local_upper"]
            ),
            "reset": losses["reset"],
        }[action],
    )

    return {
        "episode_id": episode_id,
        "config_name": config["name"],
        "regime": regime,
        "n_local": config["n_local"],
        "observation_probability": (
            config["observation_probability"]
        ),
        "noise_std": config["noise_std"],
        "delta_norm": config["delta_norm"],
        "repair_rank": config["repair_rank"],

        "deployment_oracle_action": deployment_oracle,
        "deployment_expected_match": int(
            deployment_oracle
            == {
                "recurrent": "retrieve",
                "repairable": "repair_masked",
                "novel": "reset",
            }[regime]
        ),

        "naive_oracle_action": naive_oracle,
        "upper_oracle_action": upper_oracle,

        "loss_retrieve": losses["retrieve"],
        "loss_reset": losses["reset"],
        "loss_repair_naive": losses["repair_naive"],
        "loss_repair_masked": losses["repair_masked"],
        "loss_repair_full_local_upper": (
            losses["repair_full_local_upper"]
        ),

        "masked_vs_naive_gain": (
            losses["repair_naive"]
            - losses["repair_masked"]
        ),
        "masked_vs_reset_gain": (
            losses["reset"]
            - losses["repair_masked"]
        ),
        "masked_vs_retrieve_gain": (
            losses["retrieve"]
            - losses["repair_masked"]
        ),

        "truth_residual_norm": float(
            np.linalg.norm(true_residual, ord="fro")
        ),
        "truth_residual_effective_rank": (
            module.effective_rank(true_residual)
        ),

        "mean_row_observations": reset_diagnostics[
            "mean_row_observations"
        ],
        "min_row_observations": reset_diagnostics[
            "min_row_observations"
        ],
        **masked_diagnostics,
    }


def summarize(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for config_name, config_frame in frame.groupby(
        "config_name",
        sort=False,
    ):
        for regime, regime_frame in config_frame.groupby(
            "regime",
            sort=False,
        ):
            row = {
                "config_name": config_name,
                "regime": regime,
                "n_episodes": int(len(regime_frame)),
                "deployment_expected_fraction": float(
                    regime_frame[
                        "deployment_expected_match"
                    ].mean()
                ),
                "naive_repair_oracle_fraction": float(
                    regime_frame["naive_oracle_action"]
                    .eq("repair_naive")
                    .mean()
                ),
                "masked_repair_oracle_fraction": float(
                    regime_frame[
                        "deployment_oracle_action"
                    ]
                    .eq("repair_masked")
                    .mean()
                ),
                "full_local_upper_repair_oracle_fraction": float(
                    regime_frame["upper_oracle_action"]
                    .eq("repair_full_local_upper")
                    .mean()
                ),
            }

            for loss_name in [
                "loss_retrieve",
                "loss_reset",
                "loss_repair_naive",
                "loss_repair_masked",
                "loss_repair_full_local_upper",
                "masked_vs_naive_gain",
                "masked_vs_reset_gain",
                "masked_vs_retrieve_gain",
                "mean_row_observations",
                "masked_repair_delta_norm",
                "masked_repair_iterations",
            ]:
                row[f"mean_{loss_name}"] = float(
                    regime_frame[loss_name].mean()
                )

            rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    module = load_source_module()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    rows = []
    episode_id = 0

    print("\n===== MASKED LOW-RANK REPAIR DIAGNOSTIC =====")
    print(
        "This diagnoses whether v2 Repair fails because of "
        "the naive Reset-minus-Retrieve residual definition."
    )
    print(
        "No v1 benchmark, no frozen test split, and no "
        "final gate are used."
    )

    for config in CONFIGURATIONS:
        for regime in [
            "recurrent",
            "repairable",
            "novel",
        ]:
            for _ in range(N_EPISODES_PER_REGIME):
                row = evaluate_episode(
                    module=module,
                    rng=rng,
                    regime=regime,
                    config=config,
                    episode_id=episode_id,
                )

                rows.append(row)
                episode_id += 1

        print(
            "[OK] completed configuration: "
            f"{config['name']}"
        )

    frame = pd.DataFrame(rows)
    summary = summarize(frame)

    frame.to_csv(
        OUT_DIR / "episode_level_masked_repair_diagnostic.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "masked_repair_diagnostic_summary.csv",
        index=False,
    )

    repairable = summary[
        summary["regime"].eq("repairable")
    ].copy()

    print("\n===== REPAIRABLE-REGIME COMPARISON =====")
    print(
        repairable[
            [
                "config_name",
                "n_episodes",
                "naive_repair_oracle_fraction",
                "masked_repair_oracle_fraction",
                "full_local_upper_repair_oracle_fraction",
                "mean_loss_retrieve",
                "mean_loss_reset",
                "mean_loss_repair_naive",
                "mean_loss_repair_masked",
                "mean_loss_repair_full_local_upper",
                "mean_masked_vs_naive_gain",
                "mean_masked_vs_reset_gain",
                "mean_masked_vs_retrieve_gain",
                "mean_mean_row_observations",
            ]
        ].to_string(index=False)
    )

    print("\n===== ALL REGIMES: DEPLOYABLE ACTION FRACTIONS =====")
    print(
        summary[
            [
                "config_name",
                "regime",
                "deployment_expected_fraction",
                "masked_repair_oracle_fraction",
                "mean_loss_retrieve",
                "mean_loss_repair_masked",
                "mean_loss_reset",
            ]
        ].to_string(index=False)
    )

    print("\n===== DECISION RULE =====")
    print(
        "- If full-local upper-bound Repair wins but masked Repair "
        "does not, improve the residual inference algorithm."
    )
    print(
        "- If masked Repair beats naive Repair and wins in the "
        "repairable regime, replace v2's Repair definition before "
        "rerunning the phase map."
    )
    print(
        "- If even full-local upper-bound Repair does not win, "
        "the current v2 world does not support a genuine Repair "
        "region and its generative assumptions must change."
    )

    print(
        "\n[OK] Episode results: "
        f"{OUT_DIR / 'episode_level_masked_repair_diagnostic.csv'}"
    )
    print(
        "[OK] Summary: "
        f"{OUT_DIR / 'masked_repair_diagnostic_summary.csv'}"
    )


if __name__ == "__main__":
    main()
