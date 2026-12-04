from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "frozen_masked_repair_v2_benchmark.csv"
)

SCRIPT_66_PATH = (
    ROOT
    / "implementation"
    / "66_audit_v2_diagnostic_gate_valonly.py"
)

CALIBRATION_SCRIPT = (
    ROOT
    / "implementation"
    / "64_calibrate_masked_repair_v2_matched_drift.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "cross_world_generalization"
)

# ------------------------------------------------------------
# Fixed protocol.
# Existing frozen test rows are excluded before all fitting.
# Cross-world environments are generated independently.
# ------------------------------------------------------------
TRAINING_PROTOCOL_SEED = 20260820
TARGET_WORLD_SEED = 20260821

N_EPISODES_PER_REGIME = 160

METHOD_REPAIR_RANK = 1
NOVEL_MIX = 0.0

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

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "solver": "lbfgs",
    "random_state": 20260802,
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

# Worlds above the line passed the local robustness audit.
# Worlds below the line are deliberate theory-boundary stresses.
TARGET_WORLDS = [
    {
        "world_name": "anchor_reference",
        "world_type": "reference",
        "n_local": 48,
        "observation_probability": 0.45,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "more_local_evidence",
        "world_type": "stable_ood",
        "n_local": 60,
        "observation_probability": 0.45,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "higher_observability",
        "world_type": "stable_ood",
        "n_local": 48,
        "observation_probability": 0.55,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "lower_noise",
        "world_type": "stable_ood",
        "n_local": 48,
        "observation_probability": 0.45,
        "noise_std": 0.14,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "larger_structured_residual",
        "world_type": "stable_ood",
        "n_local": 48,
        "observation_probability": 0.45,
        "noise_std": 0.18,
        "delta_norm": 0.65,
        "true_residual_rank": 1,
    },
    {
        "world_name": "smaller_structured_residual",
        "world_type": "stable_ood",
        "n_local": 48,
        "observation_probability": 0.45,
        "noise_std": 0.18,
        "delta_norm": 0.45,
        "true_residual_rank": 1,
    },
    {
        "world_name": "fewer_local_samples_boundary",
        "world_type": "boundary",
        "n_local": 36,
        "observation_probability": 0.45,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "lower_observability_boundary",
        "world_type": "boundary",
        "n_local": 48,
        "observation_probability": 0.35,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "higher_noise_boundary",
        "world_type": "boundary",
        "n_local": 48,
        "observation_probability": 0.45,
        "noise_std": 0.22,
        "delta_norm": 0.55,
        "true_residual_rank": 1,
    },
    {
        "world_name": "rank2_residual_boundary",
        "world_type": "boundary",
        "n_local": 48,
        "observation_probability": 0.45,
        "noise_std": 0.18,
        "delta_norm": 0.55,
        "true_residual_rank": 2,
    },
]


def load_module(
    path: Path,
    module_name: str,
):
    if not path.exists():
        raise FileNotFoundError(f"Missing script: {path}")

    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not import module: {module_name}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def make_gate() -> Pipeline:
    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(**MODEL_CONFIG),
            ),
        ]
    )


def fit_gate(
    train_frame: pd.DataFrame,
    features: list[str],
) -> Pipeline:
    gate = make_gate()

    gate.fit(
        train_frame[features],
        train_frame["oracle_action"],
    )

    return gate


def raw_gate_training_frame(
    benchmark_train_val: pd.DataFrame,
    module_66,
) -> pd.DataFrame:
    """
    Replay train/validation anchor episodes once to construct
    true raw-drift inputs. Frozen test rows are never passed in.
    """
    calibration_module = module_66.load_calibration_module()
    diagnostic_module = (
        calibration_module.load_diagnostic_module()
    )
    source_module = diagnostic_module.load_source_module()

    anchor, novel_mix = module_66.load_frozen_parameters()

    rows = []

    print(
        "Replaying anchor train/validation episodes for "
        "raw-drift training features..."
    )

    for count, (_, row) in enumerate(
        benchmark_train_val.iterrows(),
        start=1,
    ):
        replay = module_66.replay_pre_repair_observables(
            calibration_module=calibration_module,
            diagnostic_module=diagnostic_module,
            source_module=source_module,
            row=row,
            anchor=anchor,
            novel_mix=novel_mix,
        )

        replay["candidate_id"] = int(row["candidate_id"])
        rows.append(replay)

        if count % 500 == 0:
            print(
                f"[OK] replayed anchor training row "
                f"{count}/{len(benchmark_train_val)}"
            )

    replay_frame = pd.DataFrame(rows)

    output = benchmark_train_val.merge(
        replay_frame[
            [
                "candidate_id",
                "obs_raw_operator_drift",
                "obs_raw_laplacian_drift",
            ]
        ],
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    )

    if len(output) != len(benchmark_train_val):
        raise RuntimeError(
            "Anchor raw-feature replay merge lost rows."
        )

    return output


def build_current_truth(
    source_module,
    rng: np.random.Generator,
    regime: str,
    transported_truth: np.ndarray,
    world: dict,
):
    if regime == "recurrent":
        return transported_truth

    if regime == "repairable":
        current_truth, _ = source_module.current_operator(
            rng=rng,
            regime="repairable",
            transported_truth=transported_truth,
            delta_norm=float(world["delta_norm"]),
            repair_rank=int(world["true_residual_rank"]),
        )

        return current_truth

    if regime == "novel":
        current_truth, _ = source_module.stable_symmetric_operator(
            rng=rng,
            n_nodes=source_module.N_NODES,
            spectral_radius=0.72,
        ), None

        return current_truth

    raise ValueError(f"Unknown regime: {regime}")


def evaluate_target_episode(
    source_module,
    diagnostic_module,
    rng: np.random.Generator,
    world: dict,
    regime: str,
    episode_id: int,
) -> dict:
    old_truth = source_module.stable_symmetric_operator(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transport = source_module.make_permutation(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transported_truth = transport @ old_truth @ transport.T

    current_truth = build_current_truth(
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

    observation_mask = source_module.make_output_observation_mask(
        rng=rng,
        n_nodes=source_module.N_NODES,
        n_samples=int(world["n_local"]),
        observation_probability=float(
            world["observation_probability"]
        ),
    )

    reset, reset_diagnostics = (
        source_module.masked_rowwise_ridge_operator(
            x=x_local,
            y=y_local,
            observation_mask=observation_mask,
            ridge=source_module.RIDGE,
        )
    )

    # Method capacity is frozen at rank 1.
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
        operator=current_truth,
        n_samples=source_module.N_EVAL,
        noise_std=float(world["noise_std"]),
    )

    loss_retrieve = source_module.prediction_mse(
        retrieve,
        x_eval,
        y_eval,
    )

    loss_repair = source_module.prediction_mse(
        repair,
        x_eval,
        y_eval,
    )

    loss_reset = source_module.prediction_mse(
        reset,
        x_eval,
        y_eval,
    )

    losses = {
        "retrieve": loss_retrieve,
        "repair_masked": loss_repair,
        "reset": loss_reset,
    }

    oracle_action = min(losses, key=losses.get)
    oracle_loss = losses[oracle_action]

    ordered = np.sort(
        np.array(list(losses.values()), dtype=np.float64)
    )

    return {
        "episode_id": episode_id,
        "world_name": world["world_name"],
        "world_type": world["world_type"],
        "regime": regime,
        "expected_action": EXPECTED_ACTION[regime],
        "oracle_action": oracle_action,
        "oracle_matches_expected": int(
            oracle_action == EXPECTED_ACTION[regime]
        ),

        "n_local": int(world["n_local"]),
        "observation_probability": float(
            world["observation_probability"]
        ),
        "noise_std": float(world["noise_std"]),
        "delta_norm": float(world["delta_norm"]),
        "true_residual_rank": int(
            world["true_residual_rank"]
        ),
        "method_repair_rank": METHOD_REPAIR_RANK,

        "loss_retrieve": loss_retrieve,
        "loss_repair_masked": loss_repair,
        "loss_reset": loss_reset,
        "oracle_loss": oracle_loss,
        "oracle_margin": float(ordered[1] - ordered[0]),

        # Raw unaligned surface-drift controls.
        "obs_raw_operator_drift": float(
            np.linalg.norm(
                reset - old_estimate,
                ord="fro",
            )
        ),
        "obs_raw_laplacian_drift": float(
            np.linalg.norm(
                source_module.laplacian(reset)
                - source_module.laplacian(old_estimate),
                ord="fro",
            )
        ),

        # Transport-quotiented state.
        "obs_transport_defect": float(
            np.linalg.norm(
                source_module.laplacian(reset) @ transport
                - transport
                @ source_module.laplacian(old_estimate),
                ord="fro",
            )
        ),
        "obs_transport_residual_norm": float(
            np.linalg.norm(
                reset - retrieve,
                ord="fro",
            )
        ),
        "masked_repair_delta_norm": float(
            repair_diagnostics[
                "masked_repair_delta_norm"
            ]
        ),
        "obs_mean_row_observations": float(
            reset_diagnostics["mean_row_observations"]
        ),

        # Truth diagnostics only for world characterization.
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
    }


def evaluate_gate_on_world(
    gate: Pipeline,
    frame: pd.DataFrame,
    features: list[str],
    gate_name: str,
) -> tuple[dict, pd.DataFrame]:
    probabilities = gate.predict_proba(frame[features])

    model_order = gate.named_steps[
        "classifier"
    ].classes_.tolist()

    reorder = [
        model_order.index(action)
        for action in ACTION_ORDER
    ]

    probabilities = probabilities[:, reorder]

    predicted = np.array(
        ACTION_ORDER,
        dtype=object,
    )[np.argmax(probabilities, axis=1)]

    action_to_loss = {
        "retrieve": "loss_retrieve",
        "repair_masked": "loss_repair_masked",
        "reset": "loss_reset",
    }

    chosen_loss = np.array(
        [
            frame.iloc[index][action_to_loss[action]]
            for index, action in enumerate(predicted)
        ],
        dtype=np.float64,
    )

    regret = chosen_loss - frame["oracle_loss"].to_numpy()

    summary = {
        "world_name": str(frame["world_name"].iloc[0]),
        "world_type": str(frame["world_type"].iloc[0]),
        "gate": gate_name,
        "n_episodes": int(len(frame)),
        "accuracy": float(
            accuracy_score(frame["oracle_action"], predicted)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                frame["oracle_action"],
                predicted,
            )
        ),
        "macro_f1": float(
            f1_score(
                frame["oracle_action"],
                predicted,
                labels=ACTION_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "mean_triage_regret": float(regret.mean()),
        "median_triage_regret": float(
            np.median(regret)
        ),
        "predicted_retrieve_fraction": float(
            np.mean(predicted == "retrieve")
        ),
        "predicted_repair_fraction": float(
            np.mean(predicted == "repair_masked")
        ),
        "predicted_reset_fraction": float(
            np.mean(predicted == "reset")
        ),
    }

    predictions = frame[
        [
            "episode_id",
            "world_name",
            "world_type",
            "regime",
            "oracle_action",
        ]
    ].copy()

    predictions["gate"] = gate_name
    predictions["predicted_action"] = predicted
    predictions["triage_regret"] = regret

    return summary, predictions


def world_characterization(
    frame: pd.DataFrame,
) -> dict:
    summary = {
        "world_name": str(frame["world_name"].iloc[0]),
        "world_type": str(frame["world_type"].iloc[0]),
        "n_episodes": int(len(frame)),
        "n_local": int(frame["n_local"].iloc[0]),
        "observation_probability": float(
            frame["observation_probability"].iloc[0]
        ),
        "noise_std": float(frame["noise_std"].iloc[0]),
        "delta_norm": float(frame["delta_norm"].iloc[0]),
        "true_residual_rank": int(
            frame["true_residual_rank"].iloc[0]
        ),
        "method_repair_rank": int(
            frame["method_repair_rank"].iloc[0]
        ),
        "mean_oracle_margin": float(
            frame["oracle_margin"].mean()
        ),
        "raw_drift_mean_range": float(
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
        ),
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

    summary["minimum_expected_fraction"] = float(
        min(
            summary["recurrent_expected_fraction"],
            summary["repairable_expected_fraction"],
            summary["novel_expected_fraction"],
        )
    )

    for action, column in [
        ("retrieve", "loss_retrieve"),
        ("repair_masked", "loss_repair_masked"),
        ("reset", "loss_reset"),
    ]:
        summary[f"always_{action}_regret"] = float(
            (frame[column] - frame["oracle_loss"]).mean()
        )

    return summary


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing frozen benchmark: {BENCHMARK_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(BENCHMARK_PATH)

    # Frozen test rows are removed before any replay, training,
    # metric, prediction, or output of this protocol.
    anchor_train_val = benchmark[
        benchmark["split"].isin(["train", "val"])
    ].copy()

    if len(anchor_train_val) != 4050:
        raise RuntimeError(
            "Expected 4050 anchor train/validation rows, got "
            f"{len(anchor_train_val)}"
        )

    # The frozen benchmark uses the historical name
    # obs_naive_residual_norm for ||A_reset - A_retrieve||_F.
    # Cross-world target episodes use the clearer unified name.
    anchor_train_val["obs_transport_residual_norm"] = (
        anchor_train_val["obs_naive_residual_norm"]
    )

    if sorted(
        anchor_train_val["oracle_action"].unique().tolist()
    ) != sorted(ACTION_ORDER):
        raise RuntimeError(
            "Anchor train/validation data do not contain all actions."
        )

    module_66 = load_module(
        SCRIPT_66_PATH,
        "v2_script_66",
    )

    calibration_module = load_module(
        CALIBRATION_SCRIPT,
        "v2_script_64",
    )

    diagnostic_module = (
        calibration_module.load_diagnostic_module()
    )
    source_module = diagnostic_module.load_source_module()

    print(
        "\n===== v2 CROSS-WORLD GENERALIZATION AUDIT ====="
    )
    print(
        "Anchor gates are fitted once on frozen train+validation "
        "data. Existing frozen test rows are excluded."
    )
    print(
        "Target worlds are independently generated and receive "
        "no recalibration."
    )
    print(
        f"Method repair rank is fixed at {METHOD_REPAIR_RANK}."
    )

    # Minimal/full gates use the frozen benchmark's exact anchor
    # transport-state features.
    minimal_gate = fit_gate(
        train_frame=anchor_train_val,
        features=MINIMAL_FEATURES,
    )

    full_gate = fit_gate(
        train_frame=anchor_train_val,
        features=FULL_FEATURES,
    )

    # Raw baseline requires replayed raw-drift features.
    raw_training = raw_gate_training_frame(
        benchmark_train_val=anchor_train_val,
        module_66=module_66,
    )

    raw_gate = fit_gate(
        train_frame=raw_training,
        features=RAW_FEATURES,
    )

    target_rng = np.random.default_rng(TARGET_WORLD_SEED)

    episode_rows = []
    metric_rows = []
    prediction_rows = []
    characterization_rows = []

    episode_id = 0

    for world in TARGET_WORLDS:
        world_rows = []

        for regime in [
            "recurrent",
            "repairable",
            "novel",
        ]:
            for _ in range(N_EPISODES_PER_REGIME):
                row = evaluate_target_episode(
                    source_module=source_module,
                    diagnostic_module=diagnostic_module,
                    rng=target_rng,
                    world=world,
                    regime=regime,
                    episode_id=episode_id,
                )

                world_rows.append(row)
                episode_rows.append(row)
                episode_id += 1

        world_frame = pd.DataFrame(world_rows)

        characterization_rows.append(
            world_characterization(world_frame)
        )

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
            metric, predictions = evaluate_gate_on_world(
                gate=gate,
                frame=world_frame,
                features=features,
                gate_name=gate_name,
            )

            metric_rows.append(metric)
            prediction_rows.append(predictions)

        print(
            f"[OK] world={world['world_name']}, "
            f"type={world['world_type']}, "
            f"episodes={len(world_frame)}"
        )

    episodes = pd.DataFrame(episode_rows)
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(
        prediction_rows,
        ignore_index=True,
    )
    characterization = pd.DataFrame(
        characterization_rows
    )

    # Difference table: minimal gate vs raw baseline,
    # and full augmentation vs minimal gate.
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

    pivot = pivot.reset_index()

    comparison = characterization.merge(
        pivot,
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
        OUT_DIR / "cross_world_episode_results.csv",
        index=False,
    )

    characterization.to_csv(
        OUT_DIR / "cross_world_world_characterization.csv",
        index=False,
    )

    metrics.to_csv(
        OUT_DIR / "cross_world_gate_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "cross_world_gate_predictions.csv",
        index=False,
    )

    comparison.to_csv(
        OUT_DIR / "cross_world_comparison_table.csv",
        index=False,
    )

    manifest = {
        "training_protocol": (
            "Raw, minimal, and full gates are each trained once "
            "on the frozen anchor train+validation split only."
        ),
        "existing_frozen_test_usage": (
            "Excluded before all computation."
        ),
        "target_world_seed": TARGET_WORLD_SEED,
        "n_episodes_per_regime": N_EPISODES_PER_REGIME,
        "method_repair_rank": METHOD_REPAIR_RANK,
        "novel_mix": NOVEL_MIX,
        "target_worlds": TARGET_WORLDS,
        "minimal_features": MINIMAL_FEATURES,
        "full_features": FULL_FEATURES,
        "raw_features": RAW_FEATURES,
        "interpretation": (
            "Stable OOD worlds test neighborhood generalization. "
            "Boundary worlds test conditions under which rank-1 "
            "repair should honestly lose validity."
        ),
    }

    (
        OUT_DIR / "cross_world_protocol_manifest.json"
    ).write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n===== WORLD CHARACTERIZATION =====")
    print(
        characterization[
            [
                "world_name",
                "world_type",
                "recurrent_expected_fraction",
                "repairable_expected_fraction",
                "novel_expected_fraction",
                "minimum_expected_fraction",
                "always_retrieve_regret",
                "always_repair_masked_regret",
                "always_reset_regret",
                "raw_drift_mean_range",
            ]
        ].to_string(index=False)
    )

    print("\n===== CROSS-WORLD GATE COMPARISON =====")
    print(
        comparison[
            [
                "world_name",
                "world_type",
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
        ]
        .sort_values(["world_type", "world_name"])
        .to_string(index=False)
    )

    stable = comparison[
        comparison["world_type"].eq("stable_ood")
    ]

    boundary = comparison[
        comparison["world_type"].eq("boundary")
    ]

    print("\n===== AGGREGATE INTERPRETATION =====")
    print(
        "Stable-OOD mean minimal-minus-raw balanced accuracy: "
        f"{stable['minimal_minus_raw_balacc'].mean():.4f}"
    )
    print(
        "Stable-OOD mean minimal-minus-raw regret difference: "
        f"{stable['minimal_minus_raw_regret'].mean():.6f}"
    )
    print(
        "Boundary-world mean minimal balanced accuracy: "
        f"{boundary[
            'balanced_accuracy__minimal_transport_residual_gate'
        ].mean():.4f}"
    )
    print(
        "Boundary worlds are not expected to preserve the full "
        "three-action regime. Their value is to expose where "
        "rank-1 masked repair loses validity."
    )

    print(
        "\n[OK] Episodes: "
        f"{OUT_DIR / 'cross_world_episode_results.csv'}"
    )
    print(
        "[OK] Characterization: "
        f"{OUT_DIR / 'cross_world_world_characterization.csv'}"
    )
    print(
        "[OK] Gate metrics: "
        f"{OUT_DIR / 'cross_world_gate_metrics.csv'}"
    )
    print(
        "[OK] Comparison table: "
        f"{OUT_DIR / 'cross_world_comparison_table.csv'}"
    )
    print(
        "[OK] Manifest: "
        f"{OUT_DIR / 'cross_world_protocol_manifest.json'}"
    )


if __name__ == "__main__":
    main()
