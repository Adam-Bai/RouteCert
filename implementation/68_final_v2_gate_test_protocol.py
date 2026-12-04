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

SCRIPT_66_PATH = (
    ROOT
    / "implementation"
    / "66_audit_v2_diagnostic_gate_valonly.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "final_gate_test"
)

ACTION_ORDER = [
    "retrieve",
    "repair_masked",
    "reset",
]

# Pre-committed from scripts 66 and 67.
MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "solver": "lbfgs",
    "random_state": 20260802,
}

FEATURE_SETS = {
    "raw_drift_only": [
        "obs_raw_operator_drift",
        "obs_raw_laplacian_drift",
    ],
    "transport_only": [
        "obs_transport_defect_replayed",
        "obs_transport_residual_replayed",
    ],
    "transport_plus_masked_repair_strength": [
        "obs_transport_defect_replayed",
        "obs_transport_residual_replayed",
        "masked_repair_delta_norm",
    ],
    "transport_plus_observability": [
        "obs_transport_defect_replayed",
        "obs_transport_residual_replayed",
        "obs_mean_row_observations_replayed",
    ],
    "full_repair_aware_state": [
        "obs_transport_defect_replayed",
        "obs_transport_residual_replayed",
        "obs_mean_row_observations_replayed",
        "masked_repair_delta_norm",
    ],
}

PRIMARY_MODEL = "transport_plus_masked_repair_strength"

BOOTSTRAP_SEED = 20260803
N_BOOTSTRAP = 2000
REPLAY_ATOL = 1e-10
REPLAY_RTOL = 1e-10


def load_script_66():
    if not SCRIPT_66_PATH.exists():
        raise FileNotFoundError(
            f"Missing script 66: {SCRIPT_66_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "v2_diagnostic_gate",
        SCRIPT_66_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load script 66.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def correct_log_loss(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    action_to_index = {
        action: index
        for index, action in enumerate(ACTION_ORDER)
    }

    y_index = np.array(
        [action_to_index[action] for action in y_true],
        dtype=np.int64,
    )

    return float(
        log_loss(
            y_index,
            probabilities,
            labels=np.arange(len(ACTION_ORDER)),
        )
    )


def replay_all_features(
    benchmark: pd.DataFrame,
    module_66,
) -> pd.DataFrame:
    calibration_module = module_66.load_calibration_module()
    diagnostic_module = (
        calibration_module.load_diagnostic_module()
    )
    source_module = diagnostic_module.load_source_module()

    anchor, novel_mix = module_66.load_frozen_parameters()

    rows = []

    print(
        "Replaying all frozen episodes from independent "
        "episode seeds..."
    )

    for count, (_, row) in enumerate(
        benchmark.iterrows(),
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
            print(f"[OK] replayed {count}/{len(benchmark)}")

    replayed = pd.DataFrame(rows)

    frame = benchmark.merge(
        replayed,
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    )

    if len(frame) != len(benchmark):
        raise RuntimeError(
            "Replay merge lost rows: "
            f"{len(frame)} vs {len(benchmark)}"
        )

    for frozen_name, replay_name in [
        (
            "obs_naive_residual_norm",
            "obs_transport_residual_replayed",
        ),
        (
            "obs_transport_defect",
            "obs_transport_defect_replayed",
        ),
        (
            "obs_mean_row_observations",
            "obs_mean_row_observations_replayed",
        ),
    ]:
        error = np.abs(frame[frozen_name] - frame[replay_name])

        if not np.allclose(
            error,
            0.0,
            atol=REPLAY_ATOL,
            rtol=REPLAY_RTOL,
        ):
            raise RuntimeError(
                f"Replay mismatch for {frozen_name}; "
                f"max error={error.max():.3e}"
            )

    return frame


def fit_predict(
    train_val: pd.DataFrame,
    test: pd.DataFrame,
    model_name: str,
    features: list[str],
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(**MODEL_CONFIG),
            ),
        ]
    )

    model.fit(train_val[features], train_val["oracle_action"])

    raw_probabilities = model.predict_proba(test[features])

    learned_order = model.named_steps[
        "classifier"
    ].classes_.tolist()

    reorder = [
        learned_order.index(action)
        for action in ACTION_ORDER
    ]

    probabilities = raw_probabilities[:, reorder]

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
            test.iloc[index][action_to_loss[action]]
            for index, action in enumerate(predicted)
        ],
        dtype=np.float64,
    )

    oracle_loss = np.min(
        test[
            [
                "loss_retrieve",
                "loss_repair_masked",
                "loss_reset",
            ]
        ].to_numpy(),
        axis=1,
    )

    predictions = test[
        [
            "candidate_id",
            "split",
            "regime",
            "oracle_action",
        ]
    ].copy()

    predictions["model"] = model_name
    predictions["predicted_action"] = predicted
    predictions["chosen_loss"] = chosen_loss
    predictions["triage_regret"] = chosen_loss - oracle_loss

    for index, action in enumerate(ACTION_ORDER):
        predictions[f"p_{action}"] = probabilities[:, index]

    summary = {
        "model": model_name,
        "n_test": int(len(test)),
        "accuracy": float(
            accuracy_score(test["oracle_action"], predicted)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                test["oracle_action"],
                predicted,
            )
        ),
        "macro_f1": float(
            f1_score(
                test["oracle_action"],
                predicted,
                labels=ACTION_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "correct_multiclass_log_loss": correct_log_loss(
            test["oracle_action"].to_numpy(),
            probabilities,
        ),
        "mean_triage_regret": float(
            predictions["triage_regret"].mean()
        ),
        "median_triage_regret": float(
            predictions["triage_regret"].median()
        ),
    }

    matrix = confusion_matrix(
        test["oracle_action"],
        predicted,
        labels=ACTION_ORDER,
    )

    confusion_rows = []

    for true_index, true_action in enumerate(ACTION_ORDER):
        for pred_index, predicted_action in enumerate(
            ACTION_ORDER
        ):
            confusion_rows.append(
                {
                    "model": model_name,
                    "true_action": true_action,
                    "predicted_action": predicted_action,
                    "count": int(
                        matrix[true_index, pred_index]
                    ),
                }
            )

    return summary, predictions, pd.DataFrame(confusion_rows)


def stratified_bootstrap_indices(
    y: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    sampled = []

    for action in ACTION_ORDER:
        indices = np.flatnonzero(y == action)

        sampled.append(
            rng.choice(
                indices,
                size=len(indices),
                replace=True,
            )
        )

    return np.concatenate(sampled)


def bootstrap_paired_difference(
    y_true: np.ndarray,
    primary_prediction: pd.DataFrame,
    comparator_prediction: pd.DataFrame,
    comparison_name: str,
) -> pd.DataFrame:
    primary = primary_prediction.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    comparator = comparator_prediction.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    if not np.array_equal(
        primary["candidate_id"].to_numpy(),
        comparator["candidate_id"].to_numpy(),
    ):
        raise RuntimeError(
            f"Candidate alignment failed: {comparison_name}"
        )

    y = y_true.astype(object)

    primary_correct = (
        primary["predicted_action"].to_numpy() == y
    ).astype(np.float64)

    comparator_correct = (
        comparator["predicted_action"].to_numpy() == y
    ).astype(np.float64)

    primary_regret = primary["triage_regret"].to_numpy()
    comparator_regret = comparator["triage_regret"].to_numpy()

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    accuracy_differences = []
    regret_differences = []

    for _ in range(N_BOOTSTRAP):
        indices = stratified_bootstrap_indices(y, rng)

        accuracy_differences.append(
            float(
                primary_correct[indices].mean()
                - comparator_correct[indices].mean()
            )
        )

        regret_differences.append(
            float(
                primary_regret[indices].mean()
                - comparator_regret[indices].mean()
            )
        )

    def interval(values: list[float]) -> tuple[float, float, float]:
        array = np.asarray(values, dtype=np.float64)

        return (
            float(array.mean()),
            float(np.quantile(array, 0.025)),
            float(np.quantile(array, 0.975)),
        )

    accuracy_mean, accuracy_low, accuracy_high = interval(
        accuracy_differences
    )

    regret_mean, regret_low, regret_high = interval(
        regret_differences
    )

    return pd.DataFrame(
        [
            {
                "comparison": comparison_name,
                "metric": (
                    "primary_minus_comparator_accuracy"
                ),
                "mean_difference": accuracy_mean,
                "ci95_low": accuracy_low,
                "ci95_high": accuracy_high,
                "n_bootstrap": N_BOOTSTRAP,
            },
            {
                "comparison": comparison_name,
                "metric": (
                    "primary_minus_comparator_triage_regret"
                ),
                "mean_difference": regret_mean,
                "ci95_low": regret_low,
                "ci95_high": regret_high,
                "n_bootstrap": N_BOOTSTRAP,
            },
        ]
    )


def static_policy_summary(
    test: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for action, loss_column in [
        ("always_retrieve", "loss_retrieve"),
        ("always_repair_masked", "loss_repair_masked"),
        ("always_reset", "loss_reset"),
    ]:
        regret = test[loss_column] - test["oracle_loss"]

        rows.append(
            {
                "policy": action,
                "mean_triage_regret": float(regret.mean()),
                "median_triage_regret": float(regret.median()),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing benchmark: {BENCHMARK_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(BENCHMARK_PATH).sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    if len(benchmark) != 5400:
        raise RuntimeError(
            f"Expected 5400 benchmark rows, got {len(benchmark)}"
        )

    if (OUT_DIR / "final_test_summary.csv").exists():
        raise FileExistsError(
            "Final test output already exists. Refusing to overwrite "
            "a frozen test evaluation."
        )

    print("\n===== FINAL v2 GATE TEST PROTOCOL =====")
    print(
        "All feature sets, logistic configuration, and primary model "
        "were frozen from validation before this test evaluation."
    )
    print(
        f"Primary model: {PRIMARY_MODEL}"
    )

    module_66 = load_script_66()

    frame = replay_all_features(
        benchmark=benchmark,
        module_66=module_66,
    )

    frame["obs_mean_row_observations"] = (
        frame["obs_mean_row_observations_replayed"]
    )

    train_val = frame[
        frame["split"].isin(["train", "val"])
    ].copy()

    test = frame[frame["split"].eq("test")].copy()

    if len(train_val) != 4050 or len(test) != 1350:
        raise RuntimeError(
            f"Unexpected split counts: "
            f"train_val={len(train_val)}, test={len(test)}"
        )

    observed_test_actions = sorted(
        test["oracle_action"].unique().tolist()
    )

    if observed_test_actions != sorted(ACTION_ORDER):
        raise RuntimeError(
            f"Test action set mismatch: {observed_test_actions}"
        )

    summaries = []
    predictions = []
    confusions = []
    prediction_map = {}

    for model_name, features in FEATURE_SETS.items():
        summary, model_predictions, model_confusions = fit_predict(
            train_val=train_val,
            test=test,
            model_name=model_name,
            features=features,
        )

        summaries.append(summary)
        predictions.append(model_predictions)
        confusions.append(model_confusions)
        prediction_map[model_name] = model_predictions

    summary_frame = pd.DataFrame(summaries).sort_values(
        [
            "balanced_accuracy",
            "mean_triage_regret",
        ],
        ascending=[
            False,
            True,
        ],
    )

    prediction_frame = pd.concat(
        predictions,
        ignore_index=True,
    )

    confusion_frame = pd.concat(
        confusions,
        ignore_index=True,
    )

    static_frame = static_policy_summary(test)

    bootstrap_frames = [
        bootstrap_paired_difference(
            y_true=test["oracle_action"].to_numpy(),
            primary_prediction=prediction_map[PRIMARY_MODEL],
            comparator_prediction=prediction_map[
                "raw_drift_only"
            ],
            comparison_name=(
                "primary_vs_raw_drift_only"
            ),
        ),
        bootstrap_paired_difference(
            y_true=test["oracle_action"].to_numpy(),
            primary_prediction=prediction_map[
                "full_repair_aware_state"
            ],
            comparator_prediction=prediction_map[
                PRIMARY_MODEL
            ],
            comparison_name=(
                "full_state_vs_primary_minimal"
            ),
        ),
    ]

    bootstrap_frame = pd.concat(
        bootstrap_frames,
        ignore_index=True,
    )

    # Save only after all test calculations complete successfully.
    frame[
        [
            "candidate_id",
            "split",
            "obs_raw_operator_drift",
            "obs_raw_laplacian_drift",
            "obs_transport_residual_replayed",
            "obs_transport_defect_replayed",
            "obs_mean_row_observations_replayed",
            "masked_repair_delta_norm",
        ]
    ].to_csv(
        OUT_DIR / "replayed_all_split_features.csv",
        index=False,
    )

    summary_frame.to_csv(
        OUT_DIR / "final_test_summary.csv",
        index=False,
    )

    prediction_frame.to_csv(
        OUT_DIR / "final_test_predictions.csv",
        index=False,
    )

    confusion_frame.to_csv(
        OUT_DIR / "final_test_confusions.csv",
        index=False,
    )

    static_frame.to_csv(
        OUT_DIR / "final_test_static_policy_regret.csv",
        index=False,
    )

    bootstrap_frame.to_csv(
        OUT_DIR / "final_test_bootstrap_comparisons.csv",
        index=False,
    )

    print("\n===== FINAL HELD-OUT TEST SUMMARY =====")
    print(summary_frame.to_string(index=False))

    print("\n===== STATIC-POLICY TEST REGRET =====")
    print(static_frame.to_string(index=False))

    print("\n===== TEST BOOTSTRAP COMPARISONS =====")
    print(bootstrap_frame.to_string(index=False))

    print("\n===== TEST CONFUSION MATRICES =====")

    for model_name in FEATURE_SETS:
        matrix = (
            confusion_frame[
                confusion_frame["model"].eq(model_name)
            ]
            .pivot(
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

    print("\n===== REPORTING RULE =====")
    print(
        "- Primary reported gate: "
        f"{PRIMARY_MODEL}."
    )
    print(
        "- Full-state gate is reported as an observability "
        "augmentation ablation, not silently substituted as the "
        "primary method after seeing test."
    )
    print(
        "- Raw drift is the negative-control baseline."
    )
    print(
        "- Static policies establish that no single action is "
        "adequate in the matched-drift partial-observability world."
    )

    print(
        "\n[OK] Final test summary: "
        f"{OUT_DIR / 'final_test_summary.csv'}"
    )
    print(
        "[OK] Final predictions: "
        f"{OUT_DIR / 'final_test_predictions.csv'}"
    )
    print(
        "[OK] Final confusions: "
        f"{OUT_DIR / 'final_test_confusions.csv'}"
    )
    print(
        "[OK] Static regret: "
        f"{OUT_DIR / 'final_test_static_policy_regret.csv'}"
    )
    print(
        "[OK] Bootstrap comparisons: "
        f"{OUT_DIR / 'final_test_bootstrap_comparisons.csv'}"
    )


if __name__ == "__main__":
    main()
