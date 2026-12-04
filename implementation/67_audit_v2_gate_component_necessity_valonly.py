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
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "frozen_masked_repair_v2_benchmark.csv"
)

REPLAYED_FEATURES_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "diagnostic_gate_valonly"
    / "replayed_diagnostic_features_train_val.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "gate_component_necessity_valonly"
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


def validate_inputs(
    frame: pd.DataFrame,
) -> None:
    required = {
        "candidate_id",
        "split",
        "oracle_action",
        "loss_retrieve",
        "loss_repair_masked",
        "loss_reset",
        *[
            feature
            for features in FEATURE_SETS.values()
            for feature in features
        ],
    }

    missing = required.difference(frame.columns)

    if missing:
        raise RuntimeError(
            f"Missing required columns: {sorted(missing)}"
        )

    for split_name in ["train", "val"]:
        observed = sorted(
            frame.loc[
                frame["split"].eq(split_name),
                "oracle_action",
            ]
            .unique()
            .tolist()
        )

        if observed != sorted(ACTION_ORDER):
            raise RuntimeError(
                f"{split_name} action set mismatch: {observed}"
            )


def correct_log_loss(
    y_true: np.ndarray,
    probability_matrix: np.ndarray,
) -> float:
    """
    Compute log loss with labels aligned exactly to ACTION_ORDER.

    sklearn's default handling of string labels can sort labels
    independently from an externally reordered probability matrix.
    We therefore map actions to integer indices explicitly.
    """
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
            probability_matrix,
            labels=np.arange(len(ACTION_ORDER)),
        )
    )


def evaluate_model(
    model_name: str,
    features: list[str],
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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

    summary_rows = []
    prediction_frames = []
    confusion_rows = []

    loss_column_by_action = {
        "retrieve": "loss_retrieve",
        "repair_masked": "loss_repair_masked",
        "reset": "loss_reset",
    }

    for split_name, split_frame in [
        ("train", train),
        ("val", val),
    ]:
        raw_probabilities = model.predict_proba(
            split_frame[features]
        )

        model_order = model.named_steps[
            "classifier"
        ].classes_.tolist()

        order = [
            model_order.index(action)
            for action in ACTION_ORDER
        ]

        probabilities = raw_probabilities[:, order]

        predicted = np.array(
            ACTION_ORDER,
            dtype=object,
        )[np.argmax(probabilities, axis=1)]

        chosen_loss = np.array(
            [
                split_frame.iloc[row_index][
                    loss_column_by_action[action]
                ]
                for row_index, action in enumerate(predicted)
            ],
            dtype=np.float64,
        )

        oracle_loss = np.min(
            split_frame[
                [
                    "loss_retrieve",
                    "loss_repair_masked",
                    "loss_reset",
                ]
            ].to_numpy(),
            axis=1,
        )

        summary_rows.append(
            {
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
                "correct_multiclass_log_loss": correct_log_loss(
                    split_frame["oracle_action"].to_numpy(),
                    probabilities,
                ),
                "mean_triage_regret": float(
                    np.mean(chosen_loss - oracle_loss)
                ),
            }
        )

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
            chosen_loss - oracle_loss
        )

        for action_index, action in enumerate(
            ACTION_ORDER
        ):
            output[f"p_{action}"] = probabilities[
                :,
                action_index,
            ]

        prediction_frames.append(output)

        if split_name == "val":
            matrix = confusion_matrix(
                split_frame["oracle_action"],
                predicted,
                labels=ACTION_ORDER,
            )

            for row_index, true_action in enumerate(
                ACTION_ORDER
            ):
                for col_index, pred_action in enumerate(
                    ACTION_ORDER
                ):
                    confusion_rows.append(
                        {
                            "model": model_name,
                            "true_action": true_action,
                            "predicted_action": pred_action,
                            "count": int(
                                matrix[row_index, col_index]
                            ),
                        }
                    )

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
        summary_rows,
        pd.concat(prediction_frames, ignore_index=True),
        pd.DataFrame(confusion_rows),
        pd.DataFrame(coefficient_rows),
    )


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing frozen benchmark: {BENCHMARK_PATH}"
        )

    if not REPLAYED_FEATURES_PATH.exists():
        raise FileNotFoundError(
            "Missing replayed train/val features. Run script 66 "
            "before this audit."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(BENCHMARK_PATH)

    # Remove frozen test rows before merge. No test values enter
    # this audit, even as unused columns.
    benchmark = benchmark[
        benchmark["split"].isin(["train", "val"])
    ].copy()

    replayed = pd.read_csv(REPLAYED_FEATURES_PATH)

    replayed = replayed[
        replayed["split"].isin(["train", "val"])
    ].copy()

    frame = benchmark.merge(
        replayed.drop(columns=["split"]),
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    )

    if len(frame) != 4050:
        raise RuntimeError(
            f"Expected 4050 merged train/val rows, got {len(frame)}"
        )

    validate_inputs(frame)

    train = frame[frame["split"].eq("train")].copy()
    val = frame[frame["split"].eq("val")].copy()

    summary_rows = []
    prediction_frames = []
    confusion_frames = []
    coefficient_frames = []

    print("\n===== v2 GATE COMPONENT NECESSITY: TRAIN / VAL ONLY =====")
    print(
        "Test split is excluded before every merge, fit, metric, "
        "and output."
    )
    print(
        "All models are fixed multinomial logistic gates; "
        "only feature availability differs."
    )

    for model_name, features in FEATURE_SETS.items():
        (
            model_summary,
            predictions,
            confusions,
            coefficients,
        ) = evaluate_model(
            model_name=model_name,
            features=features,
            train=train,
            val=val,
        )

        summary_rows.extend(model_summary)
        prediction_frames.append(predictions)
        confusion_frames.append(confusions)
        coefficient_frames.append(coefficients)

    summary = pd.DataFrame(summary_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    confusions = pd.concat(confusion_frames, ignore_index=True)
    coefficients = pd.concat(coefficient_frames, ignore_index=True)

    summary.to_csv(
        OUT_DIR / "component_necessity_summary_train_val.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "component_necessity_predictions_train_val.csv",
        index=False,
    )

    confusions.to_csv(
        OUT_DIR / "component_necessity_confusions_val.csv",
        index=False,
    )

    coefficients.to_csv(
        OUT_DIR / "component_necessity_coefficients_train_val.csv",
        index=False,
    )

    print("\n===== VALIDATION COMPONENT COMPARISON =====")

    validation = summary[
        summary["split"].eq("val")
    ].sort_values(
        [
            "balanced_accuracy",
            "mean_triage_regret",
        ],
        ascending=[
            False,
            True,
        ],
    )

    print(
        validation[
            [
                "model",
                "balanced_accuracy",
                "macro_f1",
                "correct_multiclass_log_loss",
                "mean_triage_regret",
            ]
        ].to_string(index=False)
    )

    print("\n===== VALIDATION CONFUSION MATRICES =====")

    for model_name in FEATURE_SETS:
        matrix = (
            confusions[
                confusions["model"].eq(model_name)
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

    print("\n===== PRE-COMMITTED DECISION RULE =====")
    print(
        "- If transport + masked-repair strength matches full state, "
        "observability is not needed in the minimal gate."
    )
    print(
        "- If full state materially improves over that model, "
        "local observability remains a distinct causal ingredient."
    )
    print(
        "- Correct log-loss is reported only from this script; "
        "script-66 log-loss values must be discarded."
    )
    print(
        "- No test metric is calculated here."
    )

    print(
        "\n[OK] Summary: "
        f"{OUT_DIR / 'component_necessity_summary_train_val.csv'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'component_necessity_predictions_train_val.csv'}"
    )
    print(
        "[OK] Confusions: "
        f"{OUT_DIR / 'component_necessity_confusions_val.csv'}"
    )
    print(
        "[OK] Coefficients: "
        f"{OUT_DIR / 'component_necessity_coefficients_train_val.csv'}"
    )


if __name__ == "__main__":
    main()
