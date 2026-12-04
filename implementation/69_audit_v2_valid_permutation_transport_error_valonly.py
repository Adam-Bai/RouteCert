from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import joblib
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

CALIBRATION_SCRIPT = (
    ROOT
    / "implementation"
    / "64_calibrate_masked_repair_v2_matched_drift.py"
)

RECOMMENDATION_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "matched_drift_calibration"
    / "recommended_candidate.json"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "valid_permutation_transport_error_valonly"
)

# ------------------------------------------------------------
# This is a fixed robustness protocol, not a model-selection run.
# Test rows are never loaded into this script.
# ------------------------------------------------------------
SELECTION_SEED = 20260810
CORRUPTION_SEED = 20260811

N_TRAIN_PER_ACTION = 240
N_VAL_PER_ACTION = 120

N_REPEATS = 8
N_SWAPS_LEVELS = [0, 1, 2, 3, 5, 7, 9]

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "solver": "lbfgs",
    "random_state": 20260802,
}

ACTION_ORDER = [
    "retrieve",
    "repair_masked",
    "reset",
]

PRIMARY_FEATURES = [
    "transport_defect",
    "transport_residual_norm",
    "masked_repair_delta_norm",
]

ATOL = 1e-10
RTOL = 1e-10


def load_calibration_module():
    if not CALIBRATION_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing calibration script: {CALIBRATION_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "v2_calibration",
        CALIBRATION_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load calibration module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def load_frozen_world() -> tuple[dict, float]:
    if not RECOMMENDATION_PATH.exists():
        raise FileNotFoundError(
            f"Missing recommendation: {RECOMMENDATION_PATH}"
        )

    metadata = json.loads(
        RECOMMENDATION_PATH.read_text(
            encoding="utf-8"
        )
    )

    return (
        metadata["development_anchor"],
        float(
            metadata["recommended_candidate"]["novel_mix"]
        ),
    )


def select_stratified_subset(
    frame: pd.DataFrame,
    split: str,
    n_per_action: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    subset = frame[frame["split"].eq(split)].copy()

    pieces = []

    for action in ACTION_ORDER:
        candidates = subset[
            subset["oracle_action"].eq(action)
        ].copy()

        if len(candidates) < n_per_action:
            raise RuntimeError(
                f"Not enough {split} examples for {action}: "
                f"{len(candidates)} < {n_per_action}"
            )

        random_state = int(
            rng.integers(0, 2**31 - 1)
        )

        pieces.append(
            candidates.sample(
                n=n_per_action,
                replace=False,
                random_state=random_state,
            )
        )

    return (
        pd.concat(pieces, ignore_index=True)
        .sort_values("candidate_id")
        .reset_index(drop=True)
    )


def selection_digest(
    frame: pd.DataFrame,
) -> str:
    ids = ",".join(
        map(
            str,
            frame["candidate_id"]
            .sort_values()
            .tolist(),
        )
    )

    return hashlib.sha256(
        ids.encode("utf-8")
    ).hexdigest()


def build_or_load_subset(
    benchmark: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selection_path = OUT_DIR / "robustness_subset_selection.csv"

    if selection_path.exists():
        selection = pd.read_csv(selection_path)

        train_ids = selection[
            selection["split"].eq("train")
        ]["candidate_id"]

        val_ids = selection[
            selection["split"].eq("val")
        ]["candidate_id"]

        train = benchmark[
            benchmark["candidate_id"].isin(train_ids)
        ].copy()

        val = benchmark[
            benchmark["candidate_id"].isin(val_ids)
        ].copy()

        if len(train) != 3 * N_TRAIN_PER_ACTION:
            raise RuntimeError(
                "Stored train subset has wrong size."
            )

        if len(val) != 3 * N_VAL_PER_ACTION:
            raise RuntimeError(
                "Stored val subset has wrong size."
            )

        return (
            train.sort_values("candidate_id").reset_index(drop=True),
            val.sort_values("candidate_id").reset_index(drop=True),
        )

    rng = np.random.default_rng(SELECTION_SEED)

    train = select_stratified_subset(
        frame=benchmark,
        split="train",
        n_per_action=N_TRAIN_PER_ACTION,
        rng=rng,
    )

    val = select_stratified_subset(
        frame=benchmark,
        split="val",
        n_per_action=N_VAL_PER_ACTION,
        rng=rng,
    )

    selection = pd.concat(
        [
            train[
                [
                    "candidate_id",
                    "split",
                    "regime",
                    "oracle_action",
                ]
            ],
            val[
                [
                    "candidate_id",
                    "split",
                    "regime",
                    "oracle_action",
                ]
            ],
        ],
        ignore_index=True,
    )

    selection.to_csv(selection_path, index=False)

    return train, val


def replay_episode_artifact(
    row: pd.Series,
    calibration_module,
    diagnostic_module,
    source_module,
    anchor: dict,
    novel_mix: float,
) -> dict:
    """
    Exact replay through local evidence construction.

    The masked repair is intentionally not computed here. It depends
    on the supplied transport and will be recomputed for each valid
    permutation perturbation.
    """
    rng = np.random.default_rng(
        int(row["episode_seed"])
    )

    old_truth = source_module.stable_symmetric_operator(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transport = source_module.make_permutation(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transported_truth = (
        transport @ old_truth @ transport.T
    )

    regime = str(row["regime"])

    if regime == "recurrent":
        current_truth = transported_truth

    elif regime == "repairable":
        current_truth, _ = source_module.current_operator(
            rng=rng,
            regime="repairable",
            transported_truth=transported_truth,
            delta_norm=float(anchor["delta_norm"]),
            repair_rank=int(anchor["repair_rank"]),
        )

    elif regime == "novel":
        current_truth, _ = calibration_module.build_novel_truth(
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
        noise_std=float(anchor["noise_std"]),
    )

    old_estimate = source_module.ridge_operator(
        x=x_history,
        y=y_history,
        ridge=source_module.RIDGE,
    )

    x_local, y_local = source_module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=int(anchor["n_local"]),
        noise_std=float(anchor["noise_std"]),
    )

    observation_mask = source_module.make_output_observation_mask(
        rng=rng,
        n_nodes=source_module.N_NODES,
        n_samples=int(anchor["n_local"]),
        observation_probability=float(
            anchor["observation_probability"]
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

    x_eval, y_eval = source_module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=source_module.N_EVAL,
        noise_std=float(anchor["noise_std"]),
    )

    return {
        "candidate_id": int(row["candidate_id"]),
        "split": str(row["split"]),
        "regime": regime,
        "oracle_action": str(row["oracle_action"]),
        "oracle_loss": float(row["oracle_loss"]),
        "loss_retrieve_frozen": float(
            row["loss_retrieve"]
        ),
        "loss_repair_frozen": float(
            row["loss_repair_masked"]
        ),
        "loss_reset_frozen": float(
            row["loss_reset"]
        ),
        "transport": transport,
        "old_estimate": old_estimate,
        "x_local": x_local,
        "y_local": y_local,
        "observation_mask": observation_mask,
        "reset": reset,
        "x_eval": x_eval,
        "y_eval": y_eval,
        "mean_row_observations": float(
            reset_diagnostics["mean_row_observations"]
        ),
    }


def build_or_load_artifact_cache(
    selected: pd.DataFrame,
    calibration_module,
    diagnostic_module,
    source_module,
    anchor: dict,
    novel_mix: float,
) -> list[dict]:
    cache_path = OUT_DIR / "replayed_artifacts.joblib"
    manifest_path = OUT_DIR / "artifact_cache_manifest.json"

    digest = selection_digest(selected)

    if cache_path.exists() and manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if manifest.get("selection_digest") == digest:
            artifacts = joblib.load(cache_path)

            if len(artifacts) == len(selected):
                print(
                    "[OK] loaded existing replay artifact cache."
                )
                return artifacts

    artifacts = []

    print(
        "Replaying fixed train/validation robustness subset..."
    )

    for count, (_, row) in enumerate(
        selected.iterrows(),
        start=1,
    ):
        artifact = replay_episode_artifact(
            row=row,
            calibration_module=calibration_module,
            diagnostic_module=diagnostic_module,
            source_module=source_module,
            anchor=anchor,
            novel_mix=novel_mix,
        )

        artifacts.append(artifact)

        if count % 200 == 0:
            print(
                f"[OK] replayed {count}/{len(selected)}"
            )

    joblib.dump(
        artifacts,
        cache_path,
        compress=3,
    )

    manifest = {
        "selection_digest": digest,
        "n_artifacts": len(artifacts),
        "selection_seed": SELECTION_SEED,
        "novel_mix": novel_mix,
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("[OK] wrote replay artifact cache.")

    return artifacts


def make_swap_matrix(
    n_nodes: int,
    n_swaps: int,
    seed: int,
) -> np.ndarray:
    if n_swaps < 0 or 2 * n_swaps > n_nodes:
        raise ValueError(
            f"Invalid n_swaps={n_swaps} "
            f"for n_nodes={n_nodes}"
        )

    if n_swaps == 0:
        return np.eye(n_nodes, dtype=np.float64)

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        n_nodes,
        size=2 * n_swaps,
        replace=False,
    )

    rng.shuffle(selected)

    permutation = np.arange(n_nodes)

    for index in range(0, 2 * n_swaps, 2):
        left = int(selected[index])
        right = int(selected[index + 1])

        permutation[left] = right
        permutation[right] = left

    matrix = np.zeros(
        (n_nodes, n_nodes),
        dtype=np.float64,
    )

    matrix[np.arange(n_nodes), permutation] = 1.0

    return matrix


def corruption_transport(
    true_transport: np.ndarray,
    candidate_id: int,
    n_swaps: int,
    repeat_id: int,
) -> np.ndarray:
    n_nodes = true_transport.shape[0]

    seed = (
        CORRUPTION_SEED
        + 1000003 * int(candidate_id)
        + 10007 * int(repeat_id)
        + 101 * int(n_swaps)
    )

    swap = make_swap_matrix(
        n_nodes=n_nodes,
        n_swaps=n_swaps,
        seed=seed,
    )

    # Valid correspondence error in current-node coordinates.
    return swap @ true_transport


def evaluate_under_transport(
    artifact: dict,
    corrupted_transport: np.ndarray,
    diagnostic_module,
    source_module,
) -> dict:
    retrieve = (
        corrupted_transport
        @ artifact["old_estimate"]
        @ corrupted_transport.T
    )

    repair, repair_diagnostics = (
        diagnostic_module.masked_lowrank_residual_repair(
            retrieve=retrieve,
            x_local=artifact["x_local"],
            y_local=artifact["y_local"],
            observation_mask=artifact["observation_mask"],
            rank=1,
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

    loss_retrieve = source_module.prediction_mse(
        retrieve,
        artifact["x_eval"],
        artifact["y_eval"],
    )

    loss_repair = source_module.prediction_mse(
        repair,
        artifact["x_eval"],
        artifact["y_eval"],
    )

    loss_reset = source_module.prediction_mse(
        artifact["reset"],
        artifact["x_eval"],
        artifact["y_eval"],
    )

    losses = {
        "retrieve": loss_retrieve,
        "repair_masked": loss_repair,
        "reset": loss_reset,
    }

    available_oracle_action = min(
        losses,
        key=losses.get,
    )

    available_oracle_loss = losses[
        available_oracle_action
    ]

    transport_defect = float(
        np.linalg.norm(
            source_module.laplacian(artifact["reset"])
            @ corrupted_transport
            - corrupted_transport
            @ source_module.laplacian(
                artifact["old_estimate"]
            ),
            ord="fro",
        )
    )

    transport_residual_norm = float(
        np.linalg.norm(
            artifact["reset"] - retrieve,
            ord="fro",
        )
    )

    return {
        "candidate_id": artifact["candidate_id"],
        "split": artifact["split"],
        "regime": artifact["regime"],
        "oracle_action": artifact["oracle_action"],
        "oracle_loss_frozen": artifact["oracle_loss"],
        "loss_retrieve_corrupted": loss_retrieve,
        "loss_repair_corrupted": loss_repair,
        "loss_reset_corrupted": loss_reset,
        "available_oracle_action": available_oracle_action,
        "available_oracle_loss": available_oracle_loss,
        "transport_defect": transport_defect,
        "transport_residual_norm": (
            transport_residual_norm
        ),
        "masked_repair_delta_norm": float(
            repair_diagnostics[
                "masked_repair_delta_norm"
            ]
        ),
    }


def feature_frame_from_results(
    results: list[dict],
) -> pd.DataFrame:
    frame = pd.DataFrame(results)

    required = {
        "transport_defect",
        "transport_residual_norm",
        "masked_repair_delta_norm",
    }

    missing = required.difference(frame.columns)

    if missing:
        raise RuntimeError(
            f"Missing feature columns: {sorted(missing)}"
        )

    return frame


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


def evaluate_gate(
    model: Pipeline,
    frame: pd.DataFrame,
    mode: str,
    n_swaps: int,
    repeat_id: int,
) -> tuple[dict, pd.DataFrame]:
    probabilities = model.predict_proba(
        frame[PRIMARY_FEATURES]
    )

    learned_order = model.named_steps[
        "classifier"
    ].classes_.tolist()

    reorder = [
        learned_order.index(action)
        for action in ACTION_ORDER
    ]

    probabilities = probabilities[:, reorder]

    predicted = np.array(
        ACTION_ORDER,
        dtype=object,
    )[np.argmax(probabilities, axis=1)]

    action_to_loss = {
        "retrieve": "loss_retrieve_corrupted",
        "repair_masked": "loss_repair_corrupted",
        "reset": "loss_reset_corrupted",
    }

    chosen_loss = np.array(
        [
            frame.iloc[index][action_to_loss[action]]
            for index, action in enumerate(predicted)
        ],
        dtype=np.float64,
    )

    frozen_regret = (
        chosen_loss
        - frame["oracle_loss_frozen"].to_numpy()
    )

    available_regret = (
        chosen_loss
        - frame["available_oracle_loss"].to_numpy()
    )

    summary = {
        "gate_mode": mode,
        "n_swaps": n_swaps,
        "node_mismatch_fraction": (
            2.0 * n_swaps / 18.0
        ),
        "repeat_id": repeat_id,
        "n_val": int(len(frame)),
        "frozen_action_accuracy": float(
            accuracy_score(
                frame["oracle_action"],
                predicted,
            )
        ),
        "frozen_action_balanced_accuracy": float(
            balanced_accuracy_score(
                frame["oracle_action"],
                predicted,
            )
        ),
        "frozen_action_macro_f1": float(
            f1_score(
                frame["oracle_action"],
                predicted,
                labels=ACTION_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "frozen_world_regret": float(
            frozen_regret.mean()
        ),
        "available_regret": float(
            available_regret.mean()
        ),
        "available_oracle_repair_fraction": float(
            frame["available_oracle_action"]
            .eq("repair_masked")
            .mean()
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

    prediction_frame = frame[
        [
            "candidate_id",
            "split",
            "regime",
            "oracle_action",
            "available_oracle_action",
        ]
    ].copy()

    prediction_frame["gate_mode"] = mode
    prediction_frame["n_swaps"] = n_swaps
    prediction_frame["repeat_id"] = repeat_id
    prediction_frame["predicted_action"] = predicted
    prediction_frame["chosen_loss_corrupted"] = chosen_loss
    prediction_frame["frozen_world_regret"] = frozen_regret
    prediction_frame["available_regret"] = available_regret

    return summary, prediction_frame


def aggregate_repeat_metrics(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    group_columns = [
        "gate_mode",
        "n_swaps",
        "node_mismatch_fraction",
    ]

    metric_columns = [
        "frozen_action_accuracy",
        "frozen_action_balanced_accuracy",
        "frozen_action_macro_f1",
        "frozen_world_regret",
        "available_regret",
        "available_oracle_repair_fraction",
        "predicted_retrieve_fraction",
        "predicted_repair_fraction",
        "predicted_reset_fraction",
    ]

    aggregation = {
        column: ["mean", "std"]
        for column in metric_columns
    }

    output = (
        frame.groupby(group_columns, as_index=False)
        .agg(aggregation)
    )

    output.columns = [
        "_".join(
            [
                item
                for item in column
                if item
            ]
        )
        .rstrip("_")
        for column in output.columns
    ]

    return output


def validate_k0_replay(
    baseline: pd.DataFrame,
    reference: pd.DataFrame,
) -> None:
    merged = baseline.merge(
        reference[
            [
                "candidate_id",
                "loss_retrieve_frozen",
                "loss_repair_frozen",
                "loss_reset_frozen",
            ]
        ],
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    )

    checks = {
        "retrieve": np.allclose(
            merged["loss_retrieve_corrupted"],
            merged["loss_retrieve_frozen"],
            atol=ATOL,
            rtol=RTOL,
        ),
        "repair": np.allclose(
            merged["loss_repair_corrupted"],
            merged["loss_repair_frozen"],
            atol=ATOL,
            rtol=RTOL,
        ),
        "reset": np.allclose(
            merged["loss_reset_corrupted"],
            merged["loss_reset_frozen"],
            atol=ATOL,
            rtol=RTOL,
        ),
    }

    if not all(checks.values()):
        raise RuntimeError(
            "k=0 replay does not reproduce frozen losses: "
            f"{checks}"
        )


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing benchmark: {BENCHMARK_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(BENCHMARK_PATH)

    # Test is removed immediately and is never used below.
    benchmark = benchmark[
        benchmark["split"].isin(["train", "val"])
    ].copy()

    if len(benchmark) != 4050:
        raise RuntimeError(
            f"Expected 4050 train/val rows, got {len(benchmark)}"
        )

    calibration_module = load_calibration_module()
    diagnostic_module = (
        calibration_module.load_diagnostic_module()
    )
    source_module = diagnostic_module.load_source_module()

    anchor, novel_mix = load_frozen_world()

    train_rows, val_rows = build_or_load_subset(
        benchmark=benchmark
    )

    selected = pd.concat(
        [train_rows, val_rows],
        ignore_index=True,
    ).sort_values("candidate_id").reset_index(drop=True)

    print(
        "\n===== v2 VALID-PERMUTATION TRANSPORT ERROR AUDIT ====="
    )
    print(
        "Validation-only robustness protocol. "
        "Frozen test rows are excluded before subset selection, "
        "replay, fitting, corruption, and output."
    )
    print(
        f"Fixed train subset: {len(train_rows)} episodes"
    )
    print(
        f"Fixed validation subset: {len(val_rows)} episodes"
    )
    print(
        f"Swap levels: {N_SWAPS_LEVELS}"
    )
    print(
        f"Repeats per level: {N_REPEATS}"
    )

    artifacts = build_or_load_artifact_cache(
        selected=selected,
        calibration_module=calibration_module,
        diagnostic_module=diagnostic_module,
        source_module=source_module,
        anchor=anchor,
        novel_mix=novel_mix,
    )

    artifact_by_id = {
        artifact["candidate_id"]: artifact
        for artifact in artifacts
    }

    train_ids = set(train_rows["candidate_id"].tolist())
    val_ids = set(val_rows["candidate_id"].tolist())

    # --------------------------------------------------------
    # Correct-transport reference features and one fixed gate.
    # --------------------------------------------------------
    true_results = []

    for artifact in artifacts:
        result = evaluate_under_transport(
            artifact=artifact,
            corrupted_transport=artifact["transport"],
            diagnostic_module=diagnostic_module,
            source_module=source_module,
        )

        true_results.append(result)

    true_frame = feature_frame_from_results(true_results)

    validate_k0_replay(
        baseline=true_frame,
        reference=pd.DataFrame(artifacts),
    )

    true_train = true_frame[
        true_frame["candidate_id"].isin(train_ids)
    ].copy()

    fixed_gate = make_gate()
    fixed_gate.fit(
        true_train[PRIMARY_FEATURES],
        true_train["oracle_action"],
    )

    repeat_rows = []
    prediction_frames = []

    for n_swaps in N_SWAPS_LEVELS:
        for repeat_id in range(N_REPEATS):
            condition_results = []

            for artifact in artifacts:
                corrupted = corruption_transport(
                    true_transport=artifact["transport"],
                    candidate_id=artifact["candidate_id"],
                    n_swaps=n_swaps,
                    repeat_id=repeat_id,
                )

                condition_results.append(
                    evaluate_under_transport(
                        artifact=artifact,
                        corrupted_transport=corrupted,
                        diagnostic_module=diagnostic_module,
                        source_module=source_module,
                    )
                )

            condition = feature_frame_from_results(
                condition_results
            )

            if n_swaps == 0:
                validate_k0_replay(
                    baseline=condition,
                    reference=pd.DataFrame(artifacts),
                )

            condition_train = condition[
                condition["candidate_id"].isin(train_ids)
            ].copy()

            condition_val = condition[
                condition["candidate_id"].isin(val_ids)
            ].copy()

            # Mode 1: trained under correct correspondence,
            # deployed under corrupted correspondence.
            fixed_summary, fixed_predictions = evaluate_gate(
                model=fixed_gate,
                frame=condition_val,
                mode="fixed_true_transport_gate",
                n_swaps=n_swaps,
                repeat_id=repeat_id,
            )

            repeat_rows.append(fixed_summary)
            prediction_frames.append(fixed_predictions)

            # Mode 2: optimistic upper bound. The gate may refit
            # on corrupted transport, but must still recover the
            # frozen original oracle action.
            recalibrated_gate = make_gate()
            recalibrated_gate.fit(
                condition_train[PRIMARY_FEATURES],
                condition_train["oracle_action"],
            )

            recal_summary, recal_predictions = evaluate_gate(
                model=recalibrated_gate,
                frame=condition_val,
                mode="recalibrated_on_corrupted_transport",
                n_swaps=n_swaps,
                repeat_id=repeat_id,
            )

            repeat_rows.append(recal_summary)
            prediction_frames.append(recal_predictions)

            print(
                f"[OK] n_swaps={n_swaps}, "
                f"repeat={repeat_id + 1}/{N_REPEATS}"
            )

    repeat_metrics = pd.DataFrame(repeat_rows)
    aggregate_metrics = aggregate_repeat_metrics(
        repeat_metrics
    )

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    repeat_metrics.to_csv(
        OUT_DIR / "repeat_level_validation_metrics.csv",
        index=False,
    )

    aggregate_metrics.to_csv(
        OUT_DIR / "aggregate_validation_curve.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "repeat_level_validation_predictions.csv",
        index=False,
    )

    selection_manifest = {
        "selection_seed": SELECTION_SEED,
        "corruption_seed": CORRUPTION_SEED,
        "n_train_per_oracle_action": N_TRAIN_PER_ACTION,
        "n_val_per_oracle_action": N_VAL_PER_ACTION,
        "n_repeats": N_REPEATS,
        "n_swaps_levels": N_SWAPS_LEVELS,
        "train_selection_digest": selection_digest(
            train_rows
        ),
        "val_selection_digest": selection_digest(
            val_rows
        ),
        "feature_set": PRIMARY_FEATURES,
        "fixed_gate_training": (
            "Fit once on correctly transported fixed train subset."
        ),
        "recalibrated_gate_training": (
            "Refit on corrupted fixed train subset while targeting "
            "the original frozen oracle action."
        ),
        "transport_error": (
            "Each corrupted transport is S_k P, where S_k is a "
            "valid permutation formed from k disjoint swaps."
        ),
        "test_usage": (
            "No frozen test rows are loaded or used in this audit."
        ),
    }

    (
        OUT_DIR / "robustness_protocol_manifest.json"
    ).write_text(
        json.dumps(selection_manifest, indent=2),
        encoding="utf-8",
    )

    print(
        "\n===== AGGREGATE VALIDATION TRANSPORT-ERROR CURVE ====="
    )

    display_columns = [
        "gate_mode",
        "n_swaps",
        "node_mismatch_fraction",
        "frozen_action_balanced_accuracy_mean",
        "frozen_action_balanced_accuracy_std",
        "frozen_action_macro_f1_mean",
        "frozen_world_regret_mean",
        "frozen_world_regret_std",
        "available_regret_mean",
        "available_regret_std",
        "available_oracle_repair_fraction_mean",
        "predicted_repair_fraction_mean",
        "predicted_reset_fraction_mean",
    ]

    print(
        aggregate_metrics[
            display_columns
        ]
        .sort_values(["gate_mode", "n_swaps"])
        .to_string(index=False)
    )

    print(
        "\n===== INTERPRETATION ====="
        "\n- Fixed mode asks whether a gate trained with correct "
        "correspondence survives deployment correspondence error."
        "\n- Recalibrated mode is an optimistic recoverability "
        "upper bound: it may refit under corrupted transport but "
        "must still recover the original frozen action semantics."
        "\n- Frozen-world regret may become non-monotone if Reset "
        "acts as a conservative fallback. Available regret separates "
        "that fallback from true action-selection quality."
        "\n- All perturbations are valid hard permutations."
    )

    print(
        "\n[OK] Subset selection: "
        f"{OUT_DIR / 'robustness_subset_selection.csv'}"
    )
    print(
        "[OK] Repeat metrics: "
        f"{OUT_DIR / 'repeat_level_validation_metrics.csv'}"
    )
    print(
        "[OK] Aggregate curve: "
        f"{OUT_DIR / 'aggregate_validation_curve.csv'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'repeat_level_validation_predictions.csv'}"
    )
    print(
        "[OK] Manifest: "
        f"{OUT_DIR / 'robustness_protocol_manifest.json'}"
    )


if __name__ == "__main__":
    main()
