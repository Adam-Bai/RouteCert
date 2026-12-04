from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SCRIPT_70 = (
    ROOT
    / "implementation"
    / "70_audit_v2_cross_world_generalization.py"
)

SCRIPT_66 = (
    ROOT
    / "implementation"
    / "66_audit_v2_diagnostic_gate_valonly.py"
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
    / "structural_ood_generalization"
)

TARGET_SEED = 20260824
N_EPISODES_PER_REGIME = 120

METHOD_REPAIR_RANK = 1

ACTION_ORDER = [
    "retrieve",
    "repair_masked",
    "reset",
]

EXPECTED_ACTION = {
    "recurrent": "retrieve",
    "repairable": "repair_masked",
    "novel": "reset",
}

RAW_FEATURES = [
    "obs_raw_operator_drift",
    "obs_raw_laplacian_drift",
]

MINIMAL_FEATURES = [
    "obs_transport_defect",
    "obs_transport_residual_norm",
    "masked_repair_delta_norm",
]

FULL_FEATURES = [
    "obs_transport_defect",
    "obs_transport_residual_norm",
    "obs_mean_row_observations",
    "masked_repair_delta_norm",
]

TARGET_WORLDS = [
    {
        "world_name": "dense_group_missingness",
        "world_type": "structural_ood",
        "operator_family": "dense",
        "missingness_mode": "group_dependent",
        "n_local": 48,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "community_mcar",
        "world_type": "structural_ood",
        "operator_family": "community",
        "missingness_mode": "mcar",
        "n_local": 48,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "community_group_missingness",
        "world_type": "structural_ood",
        "operator_family": "community",
        "missingness_mode": "group_dependent",
        "n_local": 48,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "community_rank2_group_missingness",
        "world_type": "structural_boundary",
        "operator_family": "community",
        "missingness_mode": "group_dependent",
        "n_local": 48,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 2,
    },
]


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing script: {path}")

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load: {name}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_community_operator(
    source_module,
    rng: np.random.Generator,
    n_communities: int = 3,
) -> np.ndarray:
    """
    Symmetric block/community relation operator.

    Unlike the anchor dense Gaussian world, this operator has
    strong within-community relations and weaker between-community
    relations, then is spectrally stabilized.
    """
    n_nodes = source_module.N_NODES

    if n_nodes % n_communities != 0:
        raise RuntimeError(
            "N_NODES must be divisible by n_communities."
        )

    group_size = n_nodes // n_communities
    groups = np.repeat(
        np.arange(n_communities),
        group_size,
    )

    operator = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            same_group = groups[i] == groups[j]

            mean = 0.62 if same_group else 0.10
            value = mean + rng.normal(scale=0.12)

            operator[i, j] = value
            operator[j, i] = value

    np.fill_diagonal(operator, 0.0)

    return source_module.stabilize_operator(
        operator,
        target_radius=0.72,
    )


def draw_operator(
    source_module,
    rng: np.random.Generator,
    family: str,
) -> np.ndarray:
    if family == "dense":
        return source_module.stable_symmetric_operator(
            rng=rng,
            n_nodes=source_module.N_NODES,
            spectral_radius=0.72,
        )

    if family == "community":
        return make_community_operator(
            source_module=source_module,
            rng=rng,
        )

    raise ValueError(f"Unknown operator family: {family}")


def group_dependent_mask(
    rng: np.random.Generator,
    n_nodes: int,
    n_samples: int,
) -> np.ndarray:
    """
    Mean observation probability remains about 0.45, but nodes
    belong to three observation groups:

        high visibility: 0.70
        medium visibility: 0.45
        low visibility: 0.20

    This creates persistent node-level observability asymmetry rather
    than independent MCAR missingness.
    """
    probabilities = np.tile(
        np.array([0.70, 0.45, 0.20], dtype=np.float64),
        n_nodes // 3,
    )

    mask = rng.random(size=(n_nodes, n_samples)) < (
        probabilities[:, None]
    )

    for row_index in range(n_nodes):
        if int(mask[row_index].sum()) < 2:
            chosen = rng.choice(
                n_samples,
                size=2,
                replace=False,
            )
            mask[row_index, chosen] = True

    return mask


def make_mask(
    source_module,
    rng: np.random.Generator,
    world: dict,
) -> np.ndarray:
    if world["missingness_mode"] == "mcar":
        return source_module.make_output_observation_mask(
            rng=rng,
            n_nodes=source_module.N_NODES,
            n_samples=int(world["n_local"]),
            observation_probability=0.45,
        )

    if world["missingness_mode"] == "group_dependent":
        return group_dependent_mask(
            rng=rng,
            n_nodes=source_module.N_NODES,
            n_samples=int(world["n_local"]),
        )

    raise ValueError(
        f"Unknown missingness mode: {world['missingness_mode']}"
    )


def current_truth(
    source_module,
    rng: np.random.Generator,
    regime: str,
    transported_truth: np.ndarray,
    world: dict,
) -> np.ndarray:
    if regime == "recurrent":
        return transported_truth

    if regime == "repairable":
        delta = source_module.make_low_rank_symmetric_delta(
            rng=rng,
            n_nodes=source_module.N_NODES,
            rank=int(world["true_residual_rank"]),
            target_norm=float(world["delta_norm"]),
        )

        return source_module.stabilize_operator(
            transported_truth + delta
        )

    if regime == "novel":
        return draw_operator(
            source_module=source_module,
            rng=rng,
            family=str(world["operator_family"]),
        )

    raise ValueError(f"Unknown regime: {regime}")


def evaluate_episode(
    source_module,
    diagnostic_module,
    rng: np.random.Generator,
    world: dict,
    regime: str,
    episode_id: int,
) -> dict:
    old_truth = draw_operator(
        source_module=source_module,
        rng=rng,
        family=str(world["operator_family"]),
    )

    transport = source_module.make_permutation(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transported_truth = transport @ old_truth @ transport.T

    new_truth = current_truth(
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
        operator=new_truth,
        n_samples=int(world["n_local"]),
        noise_std=float(world["noise_std"]),
    )

    observation_mask = make_mask(
        source_module=source_module,
        rng=rng,
        world=world,
    )

    reset, reset_diagnostics = (
        source_module.masked_rowwise_ridge_operator(
            x=x_local,
            y=y_local,
            observation_mask=observation_mask,
            ridge=source_module.RIDGE,
        )
    )

    repair, repair_diagnostics = (
        diagnostic_module.masked_lowrank_residual_repair(
            retrieve=retrieve,
            x_local=x_local,
            y_local=y_local,
            observation_mask=observation_mask,
            rank=METHOD_REPAIR_RANK,
            ridge_penalty=(
                diagnostic_module.MASKED_REPAIR_LAMBDA
            ),
            max_iter=(
                diagnostic_module.MASKED_REPAIR_MAX_ITER
            ),
            tolerance=diagnostic_module.MASKED_REPAIR_TOL,
            rank_truncate=source_module.rank_truncate,
        )
    )

    x_eval, y_eval = source_module.simulate_pairs(
        rng=rng,
        operator=new_truth,
        n_samples=source_module.N_EVAL,
        noise_std=float(world["noise_std"]),
    )

    losses = {
        "retrieve": source_module.prediction_mse(
            retrieve, x_eval, y_eval
        ),
        "repair_masked": source_module.prediction_mse(
            repair, x_eval, y_eval
        ),
        "reset": source_module.prediction_mse(
            reset, x_eval, y_eval
        ),
    }

    oracle_action = min(losses, key=losses.get)
    ordered_losses = np.sort(
        np.array(list(losses.values()), dtype=np.float64)
    )

    return {
        "episode_id": episode_id,
        "world_name": world["world_name"],
        "world_type": world["world_type"],
        "operator_family": world["operator_family"],
        "missingness_mode": world["missingness_mode"],
        "regime": regime,
        "expected_action": EXPECTED_ACTION[regime],
        "oracle_action": oracle_action,
        "oracle_matches_expected": int(
            oracle_action == EXPECTED_ACTION[regime]
        ),

        "loss_retrieve": losses["retrieve"],
        "loss_repair_masked": losses["repair_masked"],
        "loss_reset": losses["reset"],
        "oracle_loss": losses[oracle_action],
        "oracle_margin": float(
            ordered_losses[1] - ordered_losses[0]
        ),

        "obs_raw_operator_drift": float(
            np.linalg.norm(reset - old_estimate, ord="fro")
        ),
        "obs_raw_laplacian_drift": float(
            np.linalg.norm(
                source_module.laplacian(reset)
                - source_module.laplacian(old_estimate),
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
        "obs_transport_residual_norm": float(
            np.linalg.norm(reset - retrieve, ord="fro")
        ),
        "masked_repair_delta_norm": float(
            repair_diagnostics["masked_repair_delta_norm"]
        ),
        "obs_mean_row_observations": float(
            reset_diagnostics["mean_row_observations"]
        ),

        "truth_apparent_raw_drift": float(
            np.linalg.norm(new_truth - old_truth, ord="fro")
        ),
        "truth_transport_residual_norm": float(
            np.linalg.norm(
                new_truth - transported_truth,
                ord="fro",
            )
        ),
    }


def characterize(frame: pd.DataFrame) -> dict:
    result = {
        "world_name": str(frame["world_name"].iloc[0]),
        "world_type": str(frame["world_type"].iloc[0]),
        "operator_family": str(
            frame["operator_family"].iloc[0]
        ),
        "missingness_mode": str(
            frame["missingness_mode"].iloc[0]
        ),
        "n_episodes": int(len(frame)),
        "mean_oracle_margin": float(
            frame["oracle_margin"].mean()
        ),
    }

    for regime in [
        "recurrent",
        "repairable",
        "novel",
    ]:
        subset = frame[frame["regime"].eq(regime)]

        result[f"{regime}_expected_fraction"] = float(
            subset["oracle_matches_expected"].mean()
        )

    result["minimum_expected_fraction"] = min(
        result["recurrent_expected_fraction"],
        result["repairable_expected_fraction"],
        result["novel_expected_fraction"],
    )

    for action, column in [
        ("retrieve", "loss_retrieve"),
        ("repair_masked", "loss_repair_masked"),
        ("reset", "loss_reset"),
    ]:
        result[f"always_{action}_regret"] = float(
            (frame[column] - frame["oracle_loss"]).mean()
        )

    return result


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing benchmark: {BENCHMARK_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    script70 = load_module(
        SCRIPT_70,
        "cross_world_base",
    )

    module66 = load_module(
        SCRIPT_66,
        "diagnostic_gate_base",
    )

    calibration_module = script70.load_module(
        script70.CALIBRATION_SCRIPT,
        "calibration_base",
    )

    diagnostic_module = (
        calibration_module.load_diagnostic_module()
    )
    source_module = diagnostic_module.load_source_module()

    benchmark = pd.read_csv(BENCHMARK_PATH)

    # Existing frozen test rows are excluded before any gate fitting.
    anchor_train_val = benchmark[
        benchmark["split"].isin(["train", "val"])
    ].copy()

    anchor_train_val["obs_transport_residual_norm"] = (
        anchor_train_val["obs_naive_residual_norm"]
    )

    print("\n===== v2 STRUCTURAL-OOD AUDIT =====")
    print(
        "Gates are trained once on dense-MCAR anchor train+validation."
    )
    print(
        "Frozen benchmark test rows are excluded before fitting."
    )
    print(
        "Target worlds change topology family and/or missingness "
        "mechanism without gate recalibration."
    )

    minimal_gate = script70.fit_gate(
        train_frame=anchor_train_val,
        features=MINIMAL_FEATURES,
    )

    full_gate = script70.fit_gate(
        train_frame=anchor_train_val,
        features=FULL_FEATURES,
    )

    raw_training = script70.raw_gate_training_frame(
        benchmark_train_val=anchor_train_val,
        module_66=module66,
    )

    raw_gate = script70.fit_gate(
        train_frame=raw_training,
        features=RAW_FEATURES,
    )

    rng = np.random.default_rng(TARGET_SEED)

    episode_rows = []
    metric_rows = []
    prediction_frames = []
    characterization_rows = []

    episode_id = 0

    for world in TARGET_WORLDS:
        rows = []

        for regime in [
            "recurrent",
            "repairable",
            "novel",
        ]:
            for _ in range(N_EPISODES_PER_REGIME):
                row = evaluate_episode(
                    source_module=source_module,
                    diagnostic_module=diagnostic_module,
                    rng=rng,
                    world=world,
                    regime=regime,
                    episode_id=episode_id,
                )

                rows.append(row)
                episode_rows.append(row)
                episode_id += 1

        frame = pd.DataFrame(rows)

        characterization_rows.append(characterize(frame))

        for gate, features, gate_name in [
            (raw_gate, RAW_FEATURES, "raw_drift_only"),
            (
                minimal_gate,
                MINIMAL_FEATURES,
                "minimal_transport_residual_gate",
            ),
            (
                full_gate,
                FULL_FEATURES,
                "full_observability_augmented_gate",
            ),
        ]:
            metric, prediction = script70.evaluate_gate_on_world(
                gate=gate,
                frame=frame,
                features=features,
                gate_name=gate_name,
            )

            metric_rows.append(metric)
            prediction_frames.append(prediction)

        print(
            f"[OK] completed {world['world_name']} "
            f"({len(frame)} episodes)"
        )

    episodes = pd.DataFrame(episode_rows)
    metrics = pd.DataFrame(metric_rows)
    characterizations = pd.DataFrame(
        characterization_rows
    )
    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    pivot = metrics.pivot(
        index="world_name",
        columns="gate",
        values=[
            "balanced_accuracy",
            "mean_triage_regret",
        ],
    )

    pivot.columns = [
        f"{metric}__{gate}"
        for metric, gate in pivot.columns
    ]

    comparison = characterizations.merge(
        pivot.reset_index(),
        on="world_name",
        how="inner",
        validate="one_to_one",
    )

    comparison["minimal_minus_raw_balacc"] = (
        comparison[
            "balanced_accuracy__minimal_transport_residual_gate"
        ]
        - comparison[
            "balanced_accuracy__raw_drift_only"
        ]
    )

    comparison["minimal_minus_raw_regret"] = (
        comparison[
            "mean_triage_regret__minimal_transport_residual_gate"
        ]
        - comparison[
            "mean_triage_regret__raw_drift_only"
        ]
    )

    comparison["full_minus_minimal_balacc"] = (
        comparison[
            "balanced_accuracy__full_observability_augmented_gate"
        ]
        - comparison[
            "balanced_accuracy__minimal_transport_residual_gate"
        ]
    )

    comparison["full_minus_minimal_regret"] = (
        comparison[
            "mean_triage_regret__full_observability_augmented_gate"
        ]
        - comparison[
            "mean_triage_regret__minimal_transport_residual_gate"
        ]
    )

    episodes.to_csv(
        OUT_DIR / "structural_ood_episode_results.csv",
        index=False,
    )

    characterizations.to_csv(
        OUT_DIR / "structural_ood_world_characterization.csv",
        index=False,
    )

    metrics.to_csv(
        OUT_DIR / "structural_ood_gate_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "structural_ood_gate_predictions.csv",
        index=False,
    )

    comparison.to_csv(
        OUT_DIR / "structural_ood_comparison.csv",
        index=False,
    )

    print("\n===== STRUCTURAL-OOD WORLD CHARACTERIZATION =====")
    print(
        characterizations[
            [
                "world_name",
                "world_type",
                "operator_family",
                "missingness_mode",
                "recurrent_expected_fraction",
                "repairable_expected_fraction",
                "novel_expected_fraction",
                "minimum_expected_fraction",
                "always_retrieve_regret",
                "always_repair_masked_regret",
                "always_reset_regret",
            ]
        ].to_string(index=False)
    )

    print("\n===== STRUCTURAL-OOD GATE COMPARISON =====")
    print(
        comparison[
            [
                "world_name",
                "world_type",
                "operator_family",
                "missingness_mode",
                "minimum_expected_fraction",
                "balanced_accuracy__raw_drift_only",
                "balanced_accuracy__minimal_transport_residual_gate",
                "balanced_accuracy__full_observability_augmented_gate",
                "mean_triage_regret__raw_drift_only",
                "mean_triage_regret__minimal_transport_residual_gate",
                "mean_triage_regret__full_observability_augmented_gate",
                "minimal_minus_raw_balacc",
                "minimal_minus_raw_regret",
                "full_minus_minimal_balacc",
                "full_minus_minimal_regret",
            ]
        ].to_string(index=False)
    )

    print("\n===== REPORTING RULE =====")
    print(
        "- Good performance here supports transfer beyond the exact "
        "dense-MCAR generator, but it is still synthetic evidence."
    )
    print(
        "- Failure is informative: it identifies whether topology "
        "shift or nonuniform observability requires a more robust "
        "gate formulation."
    )
    print(
        "- No existing frozen test result is used to select any "
        "feature, world, or threshold."
    )

    print(
        "\n[OK] Episodes: "
        f"{OUT_DIR / 'structural_ood_episode_results.csv'}"
    )
    print(
        "[OK] Characterization: "
        f"{OUT_DIR / 'structural_ood_world_characterization.csv'}"
    )
    print(
        "[OK] Metrics: "
        f"{OUT_DIR / 'structural_ood_gate_metrics.csv'}"
    )
    print(
        "[OK] Comparison: "
        f"{OUT_DIR / 'structural_ood_comparison.csv'}"
    )


if __name__ == "__main__":
    main()
