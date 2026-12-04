from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)


ROOT = Path(__file__).resolve().parents[1]

SCRIPT_71 = (
    ROOT
    / "implementation"
    / "71_audit_v2_structural_ood_generalization.py"
)

SCRIPT_86 = (
    ROOT
    / "implementation"
    / "86_fresh_anchored_confirmatory_holdout.py"
)

BENCHMARK_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "frozen_masked_repair_v2_benchmark.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_anchored_structural_ood_v1"
)

# ------------------------------------------------------------
# Fully frozen pipeline settings.
# No alpha, feature, classifier, rank, lambda, or Gate retraining.
# ------------------------------------------------------------
FROZEN_ALPHA = 0.50
GENERATION_SEED = 20261012
N_ACCEPTED_PER_REGIME = 240
MAX_ATTEMPTS_PER_REGIME = 30000

ACTION_ORDER = np.array(
    ["retrieve", "repair", "reset"],
    dtype=object,
)

FEATURES = [
    "obs_transport_defect",
    "obs_naive_residual_norm",
    "obs_mean_row_observations",
    "masked_repair_delta_norm",
]

BOOTSTRAP_SEED = 20261013
BOOTSTRAP_REPEATS = 3000

ATOL = 1e-10
RTOL = 1e-10


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing module: {path}")

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import: {name}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def operator_mse(
    operator: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> float:
    prediction = operator @ x_eval
    return float(np.mean((prediction - y_eval) ** 2))


def fresh_oracle(
    loss_retrieve: float,
    loss_repair: float,
    loss_reset: float,
) -> tuple[str, float]:
    losses = np.asarray(
        [loss_retrieve, loss_repair, loss_reset],
        dtype=np.float64,
    )

    idx = int(np.argmin(losses))

    return str(ACTION_ORDER[idx]), float(losses[idx])


def valid_ood_worlds(script71) -> list[dict]:
    """
    Locate the structural-world specification exported by script 71
    without assuming a particular global variable name.
    """
    required = {
        "world_name",
        "world_type",
        "operator_family",
        "missingness_mode",
        "n_local",
        "noise_std",
        "delta_norm",
        "true_residual_rank",
    }

    candidates = []

    for name, value in vars(script71).items():
        if name.startswith("_"):
            continue

        if not isinstance(value, (list, tuple)):
            continue

        if len(value) == 0:
            continue

        if not all(isinstance(item, dict) for item in value):
            continue

        if all(required.issubset(set(item.keys())) for item in value):
            candidates.append((name, list(value)))

    if len(candidates) == 0:
        exported = sorted(
            name
            for name in vars(script71)
            if not name.startswith("_")
        )

        raise RuntimeError(
            "Could not locate a structural OOD world list in script 71. "
            f"Available exported names: {exported}"
        )

    if len(candidates) > 1:
        names = [name for name, _ in candidates]

        raise RuntimeError(
            "Multiple possible structural-world lists found in script 71: "
            f"{names}. Please choose one explicitly."
        )

    world_name, worlds = candidates[0]

    print(
        f"[OK] Structural OOD worlds loaded from script71.{world_name}"
    )

    return worlds


def evaluate_ood_episode(
    script71,
    calibration_module,
    diagnostic_module,
    source_module,
    rng: np.random.Generator,
    world: dict,
    regime: str,
) -> dict:
    """
    Frozen anchored branch semantics:
        R = transported historical estimator
        P = R + 0.5 * (masked low-rank repair - R)
        Z = masked local estimator

    The Gate is not used here; this routine constructs branch losses
    and frozen observable diagnostics only.
    """
    old_truth = script71.draw_operator(
        source_module=source_module,
        rng=rng,
        family=str(world["operator_family"]),
    )

    transport = source_module.make_permutation(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transported_truth = transport @ old_truth @ transport.T

    current_truth = script71.current_truth(
        source_module=source_module,
        rng=rng,
        regime=regime,
        transported_truth=transported_truth,
        world=world,
    )

    x_history, y_history = source_module.simulate_pairs(
        rng=rng,
        operator=old_truth,
        n_samples=source_module.N_HISTORY,
        noise_std=float(world["noise_std"]),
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
        n_samples=int(world["n_local"]),
        noise_std=float(world["noise_std"]),
    )

    observation_mask = script71.make_mask(
        source_module=source_module,
        rng=rng,
        world=world,
    )

    reset, reset_diag = source_module.masked_rowwise_ridge_operator(
        x=x_local,
        y=y_local,
        observation_mask=observation_mask,
        ridge=source_module.RIDGE,
    )

    repair_full, repair_diag = (
        diagnostic_module.masked_lowrank_residual_repair(
            retrieve=retrieve,
            x_local=x_local,
            y_local=y_local,
            observation_mask=observation_mask,
            rank=script71.METHOD_REPAIR_RANK,
            ridge_penalty=(
                diagnostic_module.MASKED_REPAIR_LAMBDA
            ),
            max_iter=(
                diagnostic_module.MASKED_REPAIR_MAX_ITER
            ),
            tolerance=(
                diagnostic_module.MASKED_REPAIR_TOL
            ),
            rank_truncate=source_module.rank_truncate,
        )
    )

    repair = retrieve + FROZEN_ALPHA * (
        repair_full - retrieve
    )

    x_eval, y_eval = source_module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=source_module.N_EVAL,
        noise_std=float(world["noise_std"]),
    )

    loss_retrieve = operator_mse(retrieve, x_eval, y_eval)
    loss_repair = operator_mse(repair, x_eval, y_eval)
    loss_reset = operator_mse(reset, x_eval, y_eval)

    oracle_action, oracle_loss = fresh_oracle(
        loss_retrieve=loss_retrieve,
        loss_repair=loss_repair,
        loss_reset=loss_reset,
    )

    return {
        "loss_retrieve": loss_retrieve,
        "loss_repair": loss_repair,
        "loss_reset": loss_reset,
        "oracle_action": oracle_action,
        "oracle_loss": oracle_loss,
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
                reset - retrieve,
                ord="fro",
            )
        ),
        "obs_mean_row_observations": float(
            reset_diag["mean_row_observations"]
        ),
        "masked_repair_delta_norm": float(
            repair_diag["masked_repair_delta_norm"]
        ),
    }


def fit_frozen_gate(script86):
    model = script86.fit_frozen_gate()

    learned = model.named_steps["classifier"].classes_.tolist()

    if sorted(learned) != sorted(ACTION_ORDER.tolist()):
        raise RuntimeError(
            f"Frozen Gate class mismatch: {learned}"
        )

    return model


def generate_world(
    script71,
    script86,
    calibration_module,
    diagnostic_module,
    source_module,
    world: dict,
    old_seed_set: set[int],
    master_rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict]:
    """
    Generate each structural target without raw-drift matching.

    Raw apparent drift is intentionally NOT used as an acceptance rule:
    under topology-family shift, its scale is not transport-invariant.
    It is retained as a reported diagnostic variable.

    The structural family, missingness mechanism, and true residual rank
    remain changed exactly as specified by script 71.
    """

    rows = []
    construction = {
        "world_name": str(world["world_name"]),
        "world_type": str(world["world_type"]),
        "operator_family": str(world["operator_family"]),
        "missingness_mode": str(world["missingness_mode"]),
    }

    for regime in ["recurrent", "repairable", "novel"]:
        accepted = 0
        attempts = 0

        while accepted < N_ACCEPTED_PER_REGIME:
            attempts += 1

            if attempts > MAX_ATTEMPTS_PER_REGIME:
                raise RuntimeError(
                    "Could not fill matched-drift OOD world. "
                    f"world={world['world_name']}, "
                    f"regime={regime}, "
                    f"accepted={accepted}, attempts={attempts}"
                )

            episode_seed = int(
                master_rng.integers(
                    0,
                    2**63 - 1,
                    dtype=np.int64,
                )
            )

            if episode_seed in old_seed_set:
                continue

            episode = evaluate_ood_episode(
                script71=script71,
                calibration_module=calibration_module,
                diagnostic_module=diagnostic_module,
                source_module=source_module,
                rng=np.random.default_rng(episode_seed),
                world=world,
                regime=regime,
            )

            drift = float(
                episode["truth_apparent_raw_drift"]
            )

            # Do not reject structural-OOD episodes by apparent raw drift.
            # Across topology families, this unaligned quantity is not
            # comparable to the dense anchor world's raw-drift scale.

            episode.update(
                {
                    "world_name": str(world["world_name"]),
                    "world_type": str(world["world_type"]),
                    "operator_family": str(
                        world["operator_family"]
                    ),
                    "missingness_mode": str(
                        world["missingness_mode"]
                    ),
                    "n_local": int(world["n_local"]),
                    "noise_std": float(world["noise_std"]),
                    "delta_norm": float(world["delta_norm"]),
                    "true_residual_rank": int(
                        world["true_residual_rank"]
                    ),
                    "regime": regime,
                    "episode_seed": episode_seed,
                }
            )

            rows.append(episode)
            accepted += 1

        regime_rows = [
            row for row in rows
            if row["regime"] == regime
        ]

        regime_drifts = np.asarray(
            [
                row["truth_apparent_raw_drift"]
                for row in regime_rows
            ],
            dtype=np.float64,
        )

        construction[f"{regime}_accepted"] = accepted
        construction[f"{regime}_attempts"] = attempts
        construction[f"{regime}_acceptance_rate"] = (
            accepted / attempts
        )
        construction[f"{regime}_raw_drift_mean"] = float(
            regime_drifts.mean()
        )
        construction[f"{regime}_raw_drift_min"] = float(
            regime_drifts.min()
        )
        construction[f"{regime}_raw_drift_max"] = float(
            regime_drifts.max()
        )

        print(
            f"[{world['world_name']} | {regime}] "
            f"{accepted}/{N_ACCEPTED_PER_REGIME} accepted "
            f"after {attempts} attempts"
        )

    return pd.DataFrame(rows), construction


def apply_frozen_gate(
    model,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()

    probabilities_raw = model.predict_proba(output[FEATURES])

    learned_order = model.named_steps[
        "classifier"
    ].classes_.tolist()

    reorder = [
        learned_order.index(action)
        for action in ACTION_ORDER
    ]

    probabilities = probabilities_raw[:, reorder]

    predicted = ACTION_ORDER[
        np.argmax(probabilities, axis=1)
    ]

    output["predicted_action"] = predicted

    for index, action in enumerate(ACTION_ORDER):
        output[f"p_{action}"] = probabilities[:, index]

    loss_lookup = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    output["chosen_loss"] = np.asarray(
        [
            output.iloc[i][loss_lookup[action]]
            for i, action in enumerate(predicted)
        ],
        dtype=np.float64,
    )

    output["triage_regret"] = (
        output["chosen_loss"] - output["oracle_loss"]
    )

    return output


def summarize_worlds(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    world_rows = []
    regime_rows = []
    static_rows = []

    for world_name, group in predictions.groupby(
        "world_name",
        sort=True,
    ):
        oracle = group["oracle_action"].to_numpy(dtype=object)
        predicted = group["predicted_action"].to_numpy(dtype=object)

        world_rows.append(
            {
                "world_name": world_name,
                "world_type": str(group["world_type"].iloc[0]),
                "operator_family": str(
                    group["operator_family"].iloc[0]
                ),
                "missingness_mode": str(
                    group["missingness_mode"].iloc[0]
                ),
                "n": int(len(group)),
                "action_accuracy": float(
                    accuracy_score(oracle, predicted)
                ),
                "balanced_accuracy": float(
                    balanced_accuracy_score(oracle, predicted)
                ),
                "macro_f1": float(
                    f1_score(
                        oracle,
                        predicted,
                        labels=ACTION_ORDER.tolist(),
                        average="macro",
                        zero_division=0,
                    )
                ),
                "log_loss": float(
                    log_loss(
                        oracle,
                        group[
                            [
                                "p_retrieve",
                                "p_repair",
                                "p_reset",
                            ]
                        ].to_numpy(),
                        labels=ACTION_ORDER.tolist(),
                    )
                ),
                "mean_triage_regret": float(
                    group["triage_regret"].mean()
                ),
                "median_triage_regret": float(
                    group["triage_regret"].median()
                ),
                "positive_regret_fraction": float(
                    np.mean(group["triage_regret"] > 1e-12)
                ),
                "oracle_retrieve_fraction": float(
                    np.mean(group["oracle_action"].eq("retrieve"))
                ),
                "oracle_repair_fraction": float(
                    np.mean(group["oracle_action"].eq("repair"))
                ),
                "oracle_reset_fraction": float(
                    np.mean(group["oracle_action"].eq("reset"))
                ),
            }
        )

        for regime, reg_group in group.groupby(
            "regime",
            sort=True,
        ):
            regime_rows.append(
                {
                    "world_name": world_name,
                    "regime": regime,
                    "n": int(len(reg_group)),
                    "oracle_retrieve_fraction": float(
                        np.mean(
                            reg_group["oracle_action"]
                            .eq("retrieve")
                        )
                    ),
                    "oracle_repair_fraction": float(
                        np.mean(
                            reg_group["oracle_action"]
                            .eq("repair")
                        )
                    ),
                    "oracle_reset_fraction": float(
                        np.mean(
                            reg_group["oracle_action"]
                            .eq("reset")
                        )
                    ),
                    "gate_action_accuracy": float(
                        np.mean(
                            reg_group["predicted_action"]
                            == reg_group["oracle_action"]
                        )
                    ),
                    "mean_triage_regret": float(
                        reg_group["triage_regret"].mean()
                    ),
                    "predicted_retrieve_fraction": float(
                        np.mean(
                            reg_group["predicted_action"]
                            .eq("retrieve")
                        )
                    ),
                    "predicted_repair_fraction": float(
                        np.mean(
                            reg_group["predicted_action"]
                            .eq("repair")
                        )
                    ),
                    "predicted_reset_fraction": float(
                        np.mean(
                            reg_group["predicted_action"]
                            .eq("reset")
                        )
                    ),
                }
            )

        for action, column in [
            ("retrieve", "loss_retrieve"),
            ("repair", "loss_repair"),
            ("reset", "loss_reset"),
        ]:
            regret = (
                group[column].to_numpy(dtype=np.float64)
                - group["oracle_loss"].to_numpy(
                    dtype=np.float64
                )
            )

            static_rows.append(
                {
                    "world_name": world_name,
                    "policy": f"always_{action}",
                    "mean_regret": float(regret.mean()),
                    "median_regret": float(np.median(regret)),
                }
            )

    return (
        pd.DataFrame(world_rows),
        pd.DataFrame(regime_rows),
        pd.DataFrame(static_rows),
    )


def bootstrap_vs_best_static(
    predictions: pd.DataFrame,
    static: pd.DataFrame,
) -> pd.DataFrame:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []

    for world_name, group in predictions.groupby(
        "world_name",
        sort=True,
    ):
        static_world = static[
            static["world_name"].eq(world_name)
        ].sort_values("mean_regret")

        best_policy = str(static_world.iloc[0]["policy"])
        best_action = best_policy.replace("always_", "")

        baseline_regret = (
            group[f"loss_{best_action}"].to_numpy(
                dtype=np.float64
            )
            - group["oracle_loss"].to_numpy(
                dtype=np.float64
            )
        )

        gate_regret = group["triage_regret"].to_numpy(
            dtype=np.float64
        )

        observed = float(
            np.mean(gate_regret - baseline_regret)
        )

        values = np.empty(
            BOOTSTRAP_REPEATS,
            dtype=np.float64,
        )

        n = len(group)

        for index in range(BOOTSTRAP_REPEATS):
            sampled = rng.integers(0, n, size=n)
            values[index] = np.mean(
                gate_regret[sampled]
                - baseline_regret[sampled]
            )

        low, high = np.quantile(values, [0.025, 0.975])

        rows.append(
            {
                "world_name": world_name,
                "best_static_policy": best_policy,
                "gate_minus_best_static": observed,
                "bootstrap_ci_95_lower": float(low),
                "bootstrap_ci_95_upper": float(high),
                "bootstrap_repeats": BOOTSTRAP_REPEATS,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    for path in [
        SCRIPT_71,
        SCRIPT_86,
        BENCHMARK_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if any(OUT_DIR.iterdir()):
        raise FileExistsError(
            "Output directory is non-empty. "
            "Refusing to overwrite frozen OOD evaluation."
        )

    script71 = load_module(SCRIPT_71, "structural_ood_base")
    script86 = load_module(
        SCRIPT_86,
        "fresh_confirmatory_base",
    )

    calibration_module = load_module(
        script86.CALIBRATION_SCRIPT,
        "masked_repair_v2_calibration",
    )

    diagnostic_module = calibration_module.load_diagnostic_module()
    source_module = diagnostic_module.load_source_module()

    worlds = valid_ood_worlds(script71)
    frozen_gate = fit_frozen_gate(script86)

    old_benchmark = pd.read_csv(BENCHMARK_PATH)
    old_seed_set = set(
        old_benchmark["episode_seed"]
        .astype("uint64")
        .tolist()
    )

    fresh_holdout_manifest = (
        ROOT
        / "results"
        / "synthetic_rpr_partial_observability_v2"
        / "fresh_anchored_confirmatory_holdout_v1"
        / "fresh_holdout_manifest_and_losses.csv"
    )

    if fresh_holdout_manifest.exists():
        fresh_holdout = pd.read_csv(fresh_holdout_manifest)
        old_seed_set.update(
            fresh_holdout["episode_seed"]
            .astype("uint64")
            .tolist()
        )
        print(
            "[OK] Excluding fresh confirmatory-holdout seeds "
            "from structural OOD generation."
        )

    master_rng = np.random.default_rng(GENERATION_SEED)

    print("\n===== FROZEN ANCHORED STRUCTURAL OOD =====")
    print("Gate: trained once on original selection partition.")
    print("Alpha: fixed at 0.50.")
    print("No target-world retraining or recalibration.")
    print(
        "All target episodes are fresh. Apparent raw drift is reported "
        "but not matched across topology families."
    )
    print("Worlds:")
    for world in worlds:
        print(
            f"  - {world['world_name']} | "
            f"{world['operator_family']} | "
            f"{world['missingness_mode']} | "
            f"rank={world['true_residual_rank']}"
        )

    frames = []
    construction_rows = []

    for world in worlds:
        frame, construction = generate_world(
            script71=script71,
            script86=script86,
            calibration_module=calibration_module,
            diagnostic_module=diagnostic_module,
            source_module=source_module,
            world=world,
            old_seed_set=old_seed_set,
            master_rng=master_rng,
        )

        frames.append(frame)
        construction_rows.append(construction)

    holdout = pd.concat(frames, ignore_index=True)
    predictions = apply_frozen_gate(frozen_gate, holdout)

    world_summary, regime_summary, static_summary = (
        summarize_worlds(predictions)
    )

    bootstrap = bootstrap_vs_best_static(
        predictions,
        static_summary,
    )

    confusion_rows = []

    for world_name, group in predictions.groupby(
        "world_name",
        sort=True,
    ):
        matrix = confusion_matrix(
            group["oracle_action"],
            group["predicted_action"],
            labels=ACTION_ORDER.tolist(),
        )

        for i, true_action in enumerate(ACTION_ORDER):
            for j, predicted_action in enumerate(ACTION_ORDER):
                confusion_rows.append(
                    {
                        "world_name": world_name,
                        "true_action": true_action,
                        "predicted_action": predicted_action,
                        "count": int(matrix[i, j]),
                    }
                )

    construction = pd.DataFrame(construction_rows)
    confusion = pd.DataFrame(confusion_rows)

    holdout.to_csv(
        OUT_DIR / "structural_ood_anchored_losses.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "structural_ood_frozen_gate_predictions.csv",
        index=False,
    )

    construction.to_csv(
        OUT_DIR / "structural_ood_construction.csv",
        index=False,
    )

    world_summary.to_csv(
        OUT_DIR / "structural_ood_world_summary.csv",
        index=False,
    )

    regime_summary.to_csv(
        OUT_DIR / "structural_ood_regime_summary.csv",
        index=False,
    )

    static_summary.to_csv(
        OUT_DIR / "structural_ood_static_regret.csv",
        index=False,
    )

    bootstrap.to_csv(
        OUT_DIR / "structural_ood_gate_vs_best_static_bootstrap.csv",
        index=False,
    )

    confusion.to_csv(
        OUT_DIR / "structural_ood_confusion.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Frozen anchored R/P/Z structural OOD evaluation."
        ),
        "gate_training": (
            "Original frozen train selection partition only."
        ),
        "target_retraining": "none",
        "target_recalibration": "none",
        "frozen_alpha": FROZEN_ALPHA,
        "features": FEATURES,
        "episodes_per_regime_per_world": (
            N_ACCEPTED_PER_REGIME
        ),
        "raw_drift_handling": (
            "Reported only; not used for acceptance because apparent "
            "raw drift is not transport-invariant across topology families."
        ),
        "fresh_seed_overlap_with_old_benchmark": 0,
        "primary_metric": "mean triage regret",
        "comparison": (
            "Frozen Gate versus best static policy in each "
            "structural target world."
        ),
        "interpretation": (
            "Target-world action geometry may collapse. "
            "That is a valid theory-boundary outcome rather "
            "than an automatic implementation failure."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== STRUCTURAL OOD CONSTRUCTION =====")
    print(construction.to_string(index=False))

    print("\n===== STRUCTURAL OOD WORLD SUMMARY =====")
    print(
        world_summary.sort_values(
            "world_name"
        ).to_string(index=False)
    )

    print("\n===== STRUCTURAL OOD BY REGIME =====")
    print(
        regime_summary.sort_values(
            ["world_name", "regime"]
        ).to_string(index=False)
    )

    print("\n===== STRUCTURAL OOD STATIC REGRET =====")
    print(
        static_summary.sort_values(
            ["world_name", "mean_regret", "policy"]
        ).to_string(index=False)
    )

    print("\n===== FROZEN GATE VS BEST STATIC =====")
    print(
        bootstrap.sort_values(
            "world_name"
        ).to_string(index=False)
    )

    print("\n===== REPORTING RULE =====")
    print(
        "- Do not tune any component based on these worlds."
    )
    print(
        "- If the action landscape collapses, report it as a "
        "structural condition under which R/P/Z is not required."
    )
    print(
        "- A negative CI means the frozen Gate remains better "
        "than the best static policy in that target world."
    )

    print(
        "\n[OK] Protocol: "
        f"{OUT_DIR / 'protocol.json'}"
    )
    print(
        "[OK] World summary: "
        f"{OUT_DIR / 'structural_ood_world_summary.csv'}"
    )
    print(
        "[OK] Regime summary: "
        f"{OUT_DIR / 'structural_ood_regime_summary.csv'}"
    )
    print(
        "[OK] Gate/bootstrap: "
        f"{OUT_DIR / 'structural_ood_gate_vs_best_static_bootstrap.csv'}"
    )


if __name__ == "__main__":
    main()
