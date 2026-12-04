from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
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

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "diagnostic_gate_valonly"
)

ACTION_ORDER = [
    "retrieve",
    "repair_masked",
    "reset",
]

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "solver": "lbfgs",
    "random_state": 20260801,
}

REPLAY_ATOL = 1e-10
REPLAY_RTOL = 1e-10


FEATURE_SETS = {
    "raw_apparent_drift_only": [
        "obs_raw_operator_drift",
        "obs_raw_laplacian_drift",
    ],
    "transport_only": [
        "obs_transport_defect_replayed",
        "obs_transport_residual_replayed",
    ],
    "observability_only": [
        "obs_mean_row_observations",
    ],
    "transport_plus_observability": [
        "obs_transport_defect_replayed",
        "obs_transport_residual_replayed",
        "obs_mean_row_observations",
    ],
    "full_repair_aware_state": [
        "obs_transport_defect_replayed",
        "obs_transport_residual_replayed",
        "obs_mean_row_observations",
        "masked_repair_delta_norm",
    ],
}


def load_calibration_module():
    if not CALIBRATION_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing calibration script: {CALIBRATION_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "masked_repair_v2_calibration",
        CALIBRATION_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load calibration module."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def load_frozen_parameters() -> tuple[dict, float]:
    recommendation_path = (
        ROOT
        / "results"
        / "synthetic_rpr_partial_observability_v2"
        / "matched_drift_calibration"
        / "recommended_candidate.json"
    )

    if not recommendation_path.exists():
        raise FileNotFoundError(
            f"Missing recommendation: {recommendation_path}"
        )

    metadata = pd.read_json(
        recommendation_path,
        typ="series",
    )

    anchor = metadata["development_anchor"]
    candidate = metadata["recommended_candidate"]

    return anchor, float(candidate["novel_mix"])


def replay_pre_repair_observables(
    calibration_module,
    diagnostic_module,
    source_module,
    row: pd.Series,
    anchor: dict,
    novel_mix: float,
) -> dict[str, float]:
    """
    Replay only up to the local reset estimate.

    This is enough to recover raw unaligned drift and transport-aware
    observables. The costly masked repair optimization is not rerun;
    its valid gate-side scalar, masked_repair_delta_norm, comes from
    the frozen benchmark row and was already independently replay-audited.
    """
    rng = np.random.default_rng(int(row["episode_seed"]))

    old_truth = source_module.stable_symmetric_operator(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transport = source_module.make_permutation(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transported_truth = transport @ old_truth @ transport.T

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

    retrieved = transport @ old_estimate @ transport.T

    raw_operator_drift = float(
        np.linalg.norm(
            reset - old_estimate,
            ord="fro",
        )
    )

    raw_laplacian_drift = float(
        np.linalg.norm(
            source_module.laplacian(reset)
            - source_module.laplacian(old_estimate),
            ord="fro",
        )
    )

    transport_residual = float(
        np.linalg.norm(
            reset - retrieved,
            ord="fro",
        )
    )

    transport_defect = float(
        np.linalg.norm(
            source_module.laplacian(reset) @ transport
            - transport
            @ source_module.laplacian(old_estimate),
            ord="fro",
        )
    )

    return {
        "obs_raw_operator_drift": raw_operator_drift,
        "obs_raw_laplacian_drift": raw_laplacian_drift,
        "obs_transport_residual_replayed": transport_residual,
        "obs_transport_defect_replayed": transport_defect,
        "obs_mean_row_observations_replayed": float(
            reset_diagnostics["mean_row_observations"]
        ),
    }


def validate_replay(
    frame: pd.DataFrame,
) -> None:
    residual_error = np.abs(
        frame["obs_transport_residual_replayed"]
        - frame["obs_naive_residual_norm"]
    )

    defect_error = np.abs(
        frame["obs_transport_defect_replayed"]
        - frame["obs_transport_defect"]
    )

    observation_error = np.abs(
        frame["obs_mean_row_observations_replayed"]
        - frame["obs_mean_row_observations"]
    )

    checks = {
        "transport_residual": np.allclose(
            residual_error,
            0.0,
            atol=REPLAY_ATOL,
            rtol=REPLAY_RTOL,
        ),
        "transport_defect": np.allclose(
            defect_error,
            0.0,
            atol=REPLAY_ATOL,
            rtol=REPLAY_RTOL,
        ),
        "mean_row_observations": np.allclose(
            observation_error,
            0.0,
            atol=REPLAY_ATOL,
            rtol=REPLAY_RTOL,
        ),
    }

    if not all(checks.values()):
        raise RuntimeError(
            "Replay feature integrity failed: "
            f"{checks}; "
            f"max residual error={residual_error.max():.3e}, "
            f"max defect error={defect_error.max():.3e}, "
            f"max observation error={observation_error.max():.3e}"
        )


def fit_and_evaluate(
    train: pd.DataFrame,
    val: pd.DataFrame,
    model_name: str,
    features: list[str],
) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(**MODEL_CONFIG),
            ),
        ]
    )

    model.fit(train[features], train["oracle_action"])

    summaries = []
    prediction_frames = []

    for split_name, split_frame in [
        ("train", train),
        ("val", val),
    ]:
        probabilities = model.predict_proba(
            split_frame[features]
        )

        class_order = model.named_steps[
            "classifier"
        ].classes_.tolist()

        reorder = [
            class_order.index(action)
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
                split_frame.iloc[index][
                    action_to_loss[action]
                ]
                for index, action in enumerate(predicted)
            ],
            dtype=np.float64,
        )

        available_losses = split_frame[
            [
                "loss_retrieve",
                "loss_repair_masked",
                "loss_reset",
            ]
        ].to_numpy()

        available_oracle_loss = np.min(
            available_losses,
            axis=1,
        )

        summary = {
            "model": model_name,
            "split": split_name,
            "n_episodes": int(len(split_frame)),
            "accuracy": float(
                accuracy_score(
                    split_frame["oracle_action"],
                    predicted,
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    split_frame["oracle_action"],
                    predicted,
                )
            ),
            "macro_f1": float(
                f1_score(
                    split_frame["oracle_action"],
                    predicted,
                    labels=ACTION_ORDER,
                    average="macro",
                    zero_division=0,
                )
            ),
            "multiclass_log_loss": float(
                log_loss(
                    split_frame["oracle_action"],
                    probabilities,
                    labels=ACTION_ORDER,
                )
            ),
            "mean_triage_regret": float(
                np.mean(chosen_loss - available_oracle_loss)
            ),
        }

        summaries.append(summary)

        output = split_frame[
            [
                "candidate_id",
                "split",
                "regime",
                "oracle_action",
            ]
        ].copy()

        output["model"] = model_name
        output["predicted_action"] = predicted
        output["chosen_loss"] = chosen_loss
        output["triage_regret"] = (
            chosen_loss - available_oracle_loss
        )

        for action_index, action in enumerate(
            ACTION_ORDER
        ):
            output[f"p_{action}"] = probabilities[
                :,
                action_index,
            ]

        prediction_frames.append(output)

    classifier = model.named_steps["classifier"]

    coefficient_rows = []

    for class_index, action in enumerate(
        classifier.classes_
    ):
        for feature, coefficient in zip(
            features,
            classifier.coef_[class_index],
        ):
            coefficient_rows.append(
                {
                    "model": model_name,
                    "class_action": action,
                    "feature": feature,
                    "standardized_coefficient": float(
                        coefficient
                    ),
                    "intercept": float(
                        classifier.intercept_[class_index]
                    ),
                }
            )

    return (
        summaries[0],
        summaries[1],
        pd.concat(prediction_frames, ignore_index=True),
        pd.DataFrame(coefficient_rows),
    )


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing frozen benchmark: {BENCHMARK_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(BENCHMARK_PATH)

    # Test rows are deliberately removed before replay, feature construction,
    # model fitting, prediction, metrics, and file output.
    train_val = benchmark[
        benchmark["split"].isin(["train", "val"])
    ].copy()

    if len(train_val) != 4050:
        raise RuntimeError(
            f"Expected 4050 train/val rows, got {len(train_val)}"
        )

    train = train_val[train_val["split"].eq("train")].copy()
    val = train_val[train_val["split"].eq("val")].copy()

    for split_name, split_frame in [
        ("train", train),
        ("val", val),
    ]:
        observed = sorted(
            split_frame["oracle_action"].unique().tolist()
        )

        if observed != sorted(ACTION_ORDER):
            raise RuntimeError(
                f"{split_name} does not contain all actions: "
                f"{observed}"
            )

    calibration_module = load_calibration_module()
    diagnostic_module = (
        calibration_module.load_diagnostic_module()
    )
    source_module = diagnostic_module.load_source_module()

    anchor, novel_mix = load_frozen_parameters()

    replay_rows = []

    print("\n===== v2 DIAGNOSTIC GATE: TRAIN / VAL ONLY =====")
    print(
        "Test episodes are excluded before replay and never enter "
        "feature construction, training, metrics, or outputs."
    )
    print(
        "Replaying raw and transport-aware observables from "
        "independent per-episode seeds..."
    )

    for index, row in train_val.iterrows():
        replay = replay_pre_repair_observables(
            calibration_module=calibration_module,
            diagnostic_module=diagnostic_module,
            source_module=source_module,
            row=row,
            anchor=anchor,
            novel_mix=novel_mix,
        )

        replay["candidate_id"] = int(row["candidate_id"])
        replay_rows.append(replay)

        if (len(replay_rows) % 500) == 0:
            print(
                f"[OK] replayed {len(replay_rows)}/{len(train_val)}"
            )

    replay_frame = pd.DataFrame(replay_rows)

    frame = train_val.merge(
        replay_frame,
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    )

    if len(frame) != len(train_val):
        raise RuntimeError(
            "Replay merge lost rows: "
            f"{len(frame)} vs {len(train_val)}"
        )

    validate_replay(frame)

    # Use replayed value to avoid a duplicate feature source.
    frame["obs_mean_row_observations"] = (
        frame["obs_mean_row_observations_replayed"]
    )

    replay_columns = [
        "candidate_id",
        "split",
        "obs_raw_operator_drift",
        "obs_raw_laplacian_drift",
        "obs_transport_residual_replayed",
        "obs_transport_defect_replayed",
        "obs_mean_row_observations_replayed",
    ]

    frame[replay_columns].to_csv(
        OUT_DIR / "replayed_diagnostic_features_train_val.csv",
        index=False,
    )

    summary_rows = []
    predictions = []
    coefficients = []
    confusions = []

    train = frame[frame["split"].eq("train")].copy()
    val = frame[frame["split"].eq("val")].copy()

    for model_name, features in FEATURE_SETS.items():
        train_summary, val_summary, pred, coef = (
            fit_and_evaluate(
                train=train,
                val=val,
                model_name=model_name,
                features=features,
            )
        )

        summary_rows.extend([train_summary, val_summary])
        predictions.append(pred)
        coefficients.append(coef)

        val_pred = pred[pred["split"].eq("val")]

        matrix = confusion_matrix(
            val_pred["oracle_action"],
            val_pred["predicted_action"],
            labels=ACTION_ORDER,
        )

        for true_index, true_action in enumerate(
            ACTION_ORDER
        ):
            for pred_index, predicted_action in enumerate(
                ACTION_ORDER
            ):
                confusions.append(
                    {
                        "model": model_name,
                        "split": "val",
                        "true_action": true_action,
                        "predicted_action": predicted_action,
                        "count": int(
                            matrix[true_index, pred_index]
                        ),
                    }
                )

    summary = pd.DataFrame(summary_rows)
    predictions_frame = pd.concat(
        predictions,
        ignore_index=True,
    )
    coefficient_frame = pd.concat(
        coefficients,
        ignore_index=True,
    )
    confusion_frame = pd.DataFrame(confusions)

    summary.to_csv(
        OUT_DIR / "diagnostic_gate_summary_train_val.csv",
        index=False,
    )

    predictions_frame.to_csv(
        OUT_DIR / "diagnostic_gate_predictions_train_val.csv",
        index=False,
    )

    coefficient_frame.to_csv(
        OUT_DIR / "diagnostic_gate_coefficients_train_val.csv",
        index=False,
    )

    confusion_frame.to_csv(
        OUT_DIR / "diagnostic_gate_confusions_val.csv",
        index=False,
    )

    print("\n===== TRAIN / VALIDATION SUMMARY =====")
    print(
        summary[
            [
                "model",
                "split",
                "n_episodes",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "multiclass_log_loss",
                "mean_triage_regret",
            ]
        ].to_string(index=False)
    )

    val_summary = summary[
        summary["split"].eq("val")
    ].sort_values(
        [
            "balanced_accuracy",
            "macro_f1",
            "mean_triage_regret",
        ],
        ascending=[
            False,
            False,
            True,
        ],
    )

    print("\n===== VALIDATION RANKING =====")
    print(
        val_summary[
            [
                "model",
                "balanced_accuracy",
                "macro_f1",
                "multiclass_log_loss",
                "mean_triage_regret",
            ]
        ].to_string(index=False)
    )

    print("\n===== VALIDATION CONFUSION MATRICES =====")

    for model_name in FEATURE_SETS:
        subset = confusion_frame[
            confusion_frame["model"].eq(model_name)
        ]

        matrix = (
            subset.pivot(
                index="true_action",
                columns="predicted_action",
                values="count",
            )
            .reindex(
                index=ACTION_ORDER,
                columns=ACTION_ORDER,
                fill_value=0,
            )
        )

        print(f"\n--- {model_name} ---")
        print(matrix.to_string())

    print("\n===== PRE-COMMITTED INTERPRETATION =====")
    print(
        "- Raw apparent drift is the required negative control."
    )
    print(
        "- Transport-only must materially outperform raw drift "
        "for the quotient hypothesis to survive."
    )
    print(
        "- Full repair-aware state is only justified if it improves "
        "action recovery or triage regret beyond transport-only."
    )
    print(
        "- No test result has been calculated or displayed."
    )

    print(
        "\n[OK] Replay features: "
        f"{OUT_DIR / 'replayed_diagnostic_features_train_val.csv'}"
    )
    print(
        "[OK] Summary: "
        f"{OUT_DIR / 'diagnostic_gate_summary_train_val.csv'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'diagnostic_gate_predictions_train_val.csv'}"
    )
    print(
        "[OK] Coefficients: "
        f"{OUT_DIR / 'diagnostic_gate_coefficients_train_val.csv'}"
    )
    print(
        "[OK] Confusions: "
        f"{OUT_DIR / 'diagnostic_gate_confusions_val.csv'}"
    )


if __name__ == "__main__":
    main()
