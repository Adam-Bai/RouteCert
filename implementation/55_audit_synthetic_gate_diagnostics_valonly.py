from __future__ import annotations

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
    / "synthetic_rpr_benchmark_v1_frozen"
    / "frozen_matched_drift_benchmark.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_benchmark_v1_frozen"
    / "diagnostic_gate_valonly"
)

TARGET_COLUMN = "oracle_action"

ACTION_ORDER = [
    "retrieve",
    "repair",
    "reset",
]

FEATURE_SETS = {
    "drift_only": [
        "obs_apparent_raw_drift",
    ],
    "transport_only": [
        "obs_transport_defect",
        "obs_transport_residual_norm",
    ],
    "residual_shape_only": [
        "obs_transport_residual_norm",
        "obs_residual_effective_rank",
        "obs_residual_rank1_energy",
    ],
    "transport_plus_local_evidence": [
        "obs_transport_defect",
        "obs_transport_residual_norm",
        "obs_residual_effective_rank",
        "obs_residual_rank1_energy",
        "obs_local_fit_mse",
        "obs_local_gram_condition",
    ],
}

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "multi_class": "multinomial",
    "solver": "lbfgs",
    "random_state": 20260722,
}


def validate_benchmark(
    frame: pd.DataFrame,
) -> None:
    required = {
        "split",
        TARGET_COLUMN,
        "regime_hidden",
        *[
            feature
            for features in FEATURE_SETS.values()
            for feature in features
        ],
    }

    missing = required.difference(frame.columns)

    if missing:
        raise RuntimeError(
            f"Missing required benchmark columns: {sorted(missing)}"
        )

    if frame[TARGET_COLUMN].isna().any():
        raise RuntimeError(
            f"Target column {TARGET_COLUMN} contains missing values."
        )

    observed_actions = sorted(
        frame[TARGET_COLUMN].unique().tolist()
    )

    if observed_actions != sorted(ACTION_ORDER):
        raise RuntimeError(
            "Unexpected oracle actions. "
            f"expected={sorted(ACTION_ORDER)}, "
            f"observed={observed_actions}"
        )

    for split in ["train", "val", "test"]:
        subset = frame[frame["split"].eq(split)]

        if len(subset) == 0:
            raise RuntimeError(f"Missing split: {split}")

        actions = sorted(
            subset[TARGET_COLUMN].unique().tolist()
        )

        if actions != sorted(ACTION_ORDER):
            raise RuntimeError(
                f"Split {split} lacks one or more actions: "
                f"{actions}"
            )


def summarize_predictions(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    predictions: np.ndarray,
    model_name: str,
    split: str,
) -> tuple[dict, pd.DataFrame]:
    action_to_index = {
        action: index
        for index, action in enumerate(ACTION_ORDER)
    }

    y_true = frame[TARGET_COLUMN].to_numpy()
    y_index = np.array(
        [action_to_index[action] for action in y_true],
        dtype=np.int64,
    )

    summary = {
        "model": model_name,
        "split": split,
        "n_episodes": int(len(frame)),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=ACTION_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "multiclass_log_loss": float(
            log_loss(
                y_index,
                probabilities,
                labels=np.arange(len(ACTION_ORDER)),
            )
        ),
    }

    prediction_frame = frame[
        [
            "candidate_id",
            "split",
            "regime_hidden",
            TARGET_COLUMN,
        ]
    ].copy()

    prediction_frame["model"] = model_name
    prediction_frame["predicted_action"] = predictions

    for index, action in enumerate(ACTION_ORDER):
        prediction_frame[f"p_{action}"] = probabilities[:, index]

    return summary, prediction_frame


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing benchmark: {BENCHMARK_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(BENCHMARK_PATH)

    validate_benchmark(frame)

    train = frame[frame["split"].eq("train")].copy()
    val = frame[frame["split"].eq("val")].copy()

    summary_rows = []
    all_predictions = []
    confusion_rows = []
    coefficient_rows = []

    print("\n===== SYNTHETIC DIAGNOSTIC GATE: TRAIN / VAL ONLY =====")
    print(
        "Test split is intentionally not loaded into any model "
        "evaluation or model-selection output."
    )
    print(
        "All logistic-regression hyperparameters are fixed before "
        "evaluation."
    )

    for model_name, features in FEATURE_SETS.items():
        pipeline = Pipeline(
            steps=[
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(**MODEL_CONFIG),
                ),
            ]
        )

        pipeline.fit(
            train[features],
            train[TARGET_COLUMN],
        )

        for split_name, split_frame in [
            ("train", train),
            ("val", val),
        ]:
            probabilities = pipeline.predict_proba(
                split_frame[features]
            )

            class_order = pipeline.named_steps[
                "classifier"
            ].classes_.tolist()

            if class_order != ACTION_ORDER:
                reorder = [
                    class_order.index(action)
                    for action in ACTION_ORDER
                ]
                probabilities = probabilities[:, reorder]

            predictions = np.array(
                ACTION_ORDER,
                dtype=object,
            )[np.argmax(probabilities, axis=1)]

            summary, prediction_frame = summarize_predictions(
                frame=split_frame,
                probabilities=probabilities,
                predictions=predictions,
                model_name=model_name,
                split=split_name,
            )

            summary_rows.append(summary)
            all_predictions.append(prediction_frame)

            matrix = confusion_matrix(
                split_frame[TARGET_COLUMN],
                predictions,
                labels=ACTION_ORDER,
            )

            for true_index, true_action in enumerate(
                ACTION_ORDER
            ):
                for pred_index, predicted_action in enumerate(
                    ACTION_ORDER
                ):
                    confusion_rows.append(
                        {
                            "model": model_name,
                            "split": split_name,
                            "true_action": true_action,
                            "predicted_action": predicted_action,
                            "count": int(
                                matrix[
                                    true_index,
                                    pred_index
                                ]
                            ),
                        }
                    )

        classifier = pipeline.named_steps["classifier"]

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

    summary_frame = pd.DataFrame(summary_rows)

    prediction_frame = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    confusion_frame = pd.DataFrame(confusion_rows)

    coefficient_frame = pd.DataFrame(coefficient_rows)

    summary_frame.to_csv(
        OUT_DIR / "train_val_model_summary.csv",
        index=False,
    )

    prediction_frame.to_csv(
        OUT_DIR / "train_val_predictions.csv",
        index=False,
    )

    confusion_frame.to_csv(
        OUT_DIR / "train_val_confusion_matrices.csv",
        index=False,
    )

    coefficient_frame.to_csv(
        OUT_DIR / "train_val_standardized_coefficients.csv",
        index=False,
    )

    print("\n===== TRAIN / VALIDATION SUMMARY =====")
    print(
        summary_frame[
            [
                "model",
                "split",
                "n_episodes",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "multiclass_log_loss",
            ]
        ].to_string(index=False)
    )

    val_summary = summary_frame[
        summary_frame["split"].eq("val")
    ].sort_values(
        [
            "balanced_accuracy",
            "macro_f1",
            "multiclass_log_loss",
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
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "multiclass_log_loss",
            ]
        ].to_string(index=False)
    )

    print(
        "\n===== VALIDATION CONFUSION MATRICES ====="
    )

    for model_name in FEATURE_SETS:
        subset = confusion_frame[
            (confusion_frame["model"] == model_name)
            & (confusion_frame["split"] == "val")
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

    print(
        "\n===== RULE FOR NEXT STEP ====="
        "\n- Raw-drift-only is the necessary negative control."
        "\n- Full diagnostic state must improve validation balanced "
        "accuracy and macro-F1 over drift-only."
        "\n- If Repair is systematically confused with Reset, the "
        "observable residual-complexity design must be upgraded "
        "before fitting a nonlinear gate."
        "\n- No test results are shown or saved in this stage."
    )

    print(
        "\n[OK] Summary: "
        f"{OUT_DIR / 'train_val_model_summary.csv'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'train_val_predictions.csv'}"
    )
    print(
        "[OK] Confusions: "
        f"{OUT_DIR / 'train_val_confusion_matrices.csv'}"
    )
    print(
        "[OK] Coefficients: "
        f"{OUT_DIR / 'train_val_standardized_coefficients.csv'}"
    )


if __name__ == "__main__":
    main()
