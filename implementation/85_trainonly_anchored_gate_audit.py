from __future__ import annotations

import json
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

ANCHOR_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_repair_path_audit_v2"
    / "anchored_alpha_episode_losses.csv"
)

PARTITION_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_alpha_trainonly_selection_v1"
    / "internal_train_episode_partition.csv"
)

ALPHA_PROTOCOL_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_alpha_trainonly_selection_v1"
    / "protocol.json"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_gate_trainonly_audit_v1"
)

FROZEN_ALPHA = 0.50

ACTION_ORDER = [
    "retrieve",
    "repair",
    "reset",
]

# No model selection is performed among these.
# The final entry is the predeclared primary Gate.
FEATURE_SETS = {
    "residual_only_baseline": [
        "obs_naive_residual_norm",
    ],
    "transport_observability": [
        "obs_transport_defect",
        "obs_naive_residual_norm",
        "obs_mean_row_observations",
    ],
    "repair_aware_observable_state": [
        "obs_transport_defect",
        "obs_naive_residual_norm",
        "obs_mean_row_observations",
        "masked_repair_delta_norm",
    ],
}

PRIMARY_MODEL = "repair_aware_observable_state"

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "solver": "lbfgs",
    "random_state": 20261009,
}


def fresh_oracle(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()

    matrix = output[
        [
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].to_numpy(dtype=np.float64)

    output["oracle_action_fresh"] = np.asarray(
        ACTION_ORDER,
        dtype=object,
    )[np.argmin(matrix, axis=1)]

    output["oracle_loss_fresh"] = np.min(matrix, axis=1)

    return output


def correct_log_loss(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    return float(
        log_loss(
            y_true,
            probabilities,
            labels=ACTION_ORDER,
        )
    )


def evaluate_gate(
    model: Pipeline,
    frame: pd.DataFrame,
    features: list[str],
    split_name: str,
    model_name: str,
) -> tuple[dict, pd.DataFrame]:
    probabilities_raw = model.predict_proba(frame[features])

    learned_order = model.named_steps[
        "classifier"
    ].classes_.tolist()

    reorder = [
        learned_order.index(action)
        for action in ACTION_ORDER
    ]

    probabilities = probabilities_raw[:, reorder]

    predicted = np.asarray(
        ACTION_ORDER,
        dtype=object,
    )[np.argmax(probabilities, axis=1)]

    loss_lookup = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    chosen_loss = np.asarray(
        [
            frame.iloc[index][loss_lookup[action]]
            for index, action in enumerate(predicted)
        ],
        dtype=np.float64,
    )

    regret = chosen_loss - frame[
        "oracle_loss_fresh"
    ].to_numpy(dtype=np.float64)

    prediction_frame = frame[
        [
            "candidate_id",
            "regime",
            "expected_action",
            "oracle_action_fresh",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
            "oracle_loss_fresh",
        ]
    ].copy()

    prediction_frame["partition"] = split_name
    prediction_frame["model"] = model_name
    prediction_frame["predicted_action"] = predicted
    prediction_frame["chosen_loss"] = chosen_loss
    prediction_frame["triage_regret"] = regret

    for index, action in enumerate(ACTION_ORDER):
        prediction_frame[f"p_{action}"] = probabilities[:, index]

    summary = {
        "model": model_name,
        "partition": split_name,
        "n": int(len(frame)),
        "action_accuracy": float(
            accuracy_score(
                frame["oracle_action_fresh"],
                predicted,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                frame["oracle_action_fresh"],
                predicted,
            )
        ),
        "macro_f1": float(
            f1_score(
                frame["oracle_action_fresh"],
                predicted,
                labels=ACTION_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": correct_log_loss(
            frame["oracle_action_fresh"].to_numpy(dtype=object),
            probabilities,
        ),
        "mean_triage_regret": float(regret.mean()),
        "median_triage_regret": float(np.median(regret)),
        "positive_regret_fraction": float(
            np.mean(regret > 1e-12)
        ),
    }

    cm = confusion_matrix(
        frame["oracle_action_fresh"],
        predicted,
        labels=ACTION_ORDER,
    )

    confusion_rows = []

    for true_index, true_action in enumerate(ACTION_ORDER):
        for pred_index, pred_action in enumerate(ACTION_ORDER):
            confusion_rows.append(
                {
                    "model": model_name,
                    "partition": split_name,
                    "true_action": true_action,
                    "predicted_action": pred_action,
                    "count": int(cm[true_index, pred_index]),
                }
            )

    return summary, prediction_frame, pd.DataFrame(confusion_rows)


def static_policy_summary(
    frame: pd.DataFrame,
    partition: str,
) -> pd.DataFrame:
    rows = []

    for action, column in [
        ("retrieve", "loss_retrieve"),
        ("repair", "loss_repair"),
        ("reset", "loss_reset"),
    ]:
        regret = (
            frame[column].to_numpy(dtype=np.float64)
            - frame["oracle_loss_fresh"].to_numpy(
                dtype=np.float64
            )
        )

        rows.append(
            {
                "partition": partition,
                "policy": f"always_{action}",
                "mean_regret": float(regret.mean()),
                "median_regret": float(np.median(regret)),
                "positive_regret_fraction": float(
                    np.mean(regret > 1e-12)
                ),
            }
        )

    return pd.DataFrame(rows)


def regime_breakdown(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (model, partition, regime), group in predictions.groupby(
        ["model", "partition", "regime"],
        sort=True,
    ):
        rows.append(
            {
                "model": model,
                "partition": partition,
                "regime": regime,
                "n": int(len(group)),
                "action_accuracy": float(
                    np.mean(
                        group["predicted_action"]
                        == group["oracle_action_fresh"]
                    )
                ),
                "mean_triage_regret": float(
                    group["triage_regret"].mean()
                ),
                "predicted_retrieve_fraction": float(
                    np.mean(
                        group["predicted_action"].eq("retrieve")
                    )
                ),
                "predicted_repair_fraction": float(
                    np.mean(
                        group["predicted_action"].eq("repair")
                    )
                ),
                "predicted_reset_fraction": float(
                    np.mean(
                        group["predicted_action"].eq("reset")
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    for path in [
        BENCHMARK_PATH,
        ANCHOR_PATH,
        PARTITION_PATH,
        ALPHA_PROTOCOL_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    alpha_protocol = json.loads(
        ALPHA_PROTOCOL_PATH.read_text(encoding="utf-8")
    )

    selected_alpha = float(alpha_protocol["selected_alpha"])

    if not np.isclose(selected_alpha, FROZEN_ALPHA):
        raise RuntimeError(
            "Frozen alpha protocol mismatch: "
            f"{selected_alpha} != {FROZEN_ALPHA}"
        )

    benchmark = pd.read_csv(BENCHMARK_PATH)
    anchored = pd.read_csv(ANCHOR_PATH)
    partition = pd.read_csv(PARTITION_PATH)

    # Hard exclusion: only old frozen train survives.
    benchmark = benchmark[
        benchmark["split"].eq("train")
    ].copy()

    anchored = anchored[
        anchored["split"].eq("train")
        & np.isclose(anchored["alpha"], FROZEN_ALPHA)
    ].copy()

    if benchmark["candidate_id"].duplicated().any():
        raise RuntimeError("Benchmark train candidate_id not unique.")

    if anchored["candidate_id"].duplicated().any():
        raise RuntimeError(
            "Anchored alpha rows are not unique per candidate."
        )

    required_features = sorted(
        {
            feature
            for features in FEATURE_SETS.values()
            for feature in features
        }
    )

    missing = [
        feature
        for feature in required_features
        if feature not in benchmark.columns
    ]

    if missing:
        raise RuntimeError(
            f"Benchmark missing required gate features: {missing}"
        )

    frame = anchored[
        [
            "candidate_id",
            "regime",
            "expected_action",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].merge(
        benchmark[
            ["candidate_id"] + required_features
        ],
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    ).merge(
        partition[
            [
                "candidate_id",
                "internal_partition",
            ]
        ],
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    )

    if len(frame) != 2700:
        raise RuntimeError(
            f"Expected 2700 train episodes, got {len(frame)}"
        )

    frame = fresh_oracle(frame)

    if frame["oracle_action_fresh"].isna().any():
        raise RuntimeError("Fresh oracle contains NaN.")

    selection = frame[
        frame["internal_partition"].eq("selection")
    ].copy()

    confirmation = frame[
        frame["internal_partition"].eq("confirmation")
    ].copy()

    if len(selection) != 1350 or len(confirmation) != 1350:
        raise RuntimeError(
            "Expected 1350 selection and 1350 confirmation rows."
        )

    print("\n===== TRAIN-ONLY ANCHORED GATE AUDIT =====")
    print("Alpha: frozen at 0.50")
    print("Feature-set selection: none")
    print("Validation usage: none")
    print("Frozen test usage: none")
    print(
        "Gate fit partition: selection; "
        "Gate evaluation partition: confirmation."
    )
    print(f"Primary model: {PRIMARY_MODEL}")

    summaries = []
    prediction_frames = []
    confusion_frames = []

    for model_name, features in FEATURE_SETS.items():
        model = Pipeline(
            steps=[
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(**MODEL_CONFIG),
                ),
            ]
        )

        model.fit(
            selection[features],
            selection["oracle_action_fresh"],
        )

        for partition_name, partition_frame in [
            ("selection", selection),
            ("confirmation", confirmation),
        ]:
            summary, predictions, confusion = evaluate_gate(
                model=model,
                frame=partition_frame,
                features=features,
                split_name=partition_name,
                model_name=model_name,
            )

            summaries.append(summary)
            prediction_frames.append(predictions)
            confusion_frames.append(confusion)

    summaries = pd.DataFrame(summaries)
    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )
    confusion = pd.concat(
        confusion_frames,
        ignore_index=True,
    )

    breakdown = regime_breakdown(predictions)

    confirmation_static = static_policy_summary(
        confirmation,
        partition="confirmation",
    )

    summaries.to_csv(
        OUT_DIR / "gate_summary.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "gate_predictions.csv",
        index=False,
    )

    confusion.to_csv(
        OUT_DIR / "gate_confusion.csv",
        index=False,
    )

    breakdown.to_csv(
        OUT_DIR / "gate_regime_breakdown.csv",
        index=False,
    )

    confirmation_static.to_csv(
        OUT_DIR / "confirmation_static_regret.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Train-only anchored-action Gate audit."
        ),
        "frozen_alpha": FROZEN_ALPHA,
        "training_partition": "selection",
        "evaluation_partition": "confirmation",
        "validation_usage": "none",
        "frozen_test_usage": "none",
        "feature_sets": FEATURE_SETS,
        "primary_model": PRIMARY_MODEL,
        "classifier": {
            "type": "StandardScaler + multinomial LogisticRegression",
            **MODEL_CONFIG,
        },
        "action_labels": (
            "Fresh argmin over anchored alpha=0.50 "
            "Retrieve/Repair/Reset losses."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== GATE CONFIRMATION SUMMARY =====")
    print(
        summaries[
            summaries["partition"].eq("confirmation")
        ]
        .sort_values(
            ["mean_triage_regret", "model"]
        )
        .to_string(index=False)
    )

    print("\n===== PRIMARY GATE: CONFIRMATION BY REGIME =====")
    print(
        breakdown[
            breakdown["partition"].eq("confirmation")
            & breakdown["model"].eq(PRIMARY_MODEL)
        ]
        .sort_values("regime")
        .to_string(index=False)
    )

    print("\n===== PRIMARY GATE: CONFIRMATION CONFUSION =====")
    print(
        confusion[
            confusion["partition"].eq("confirmation")
            & confusion["model"].eq(PRIMARY_MODEL)
        ]
        .sort_values(
            ["true_action", "predicted_action"]
        )
        .to_string(index=False)
    )

    print("\n===== CONFIRMATION STATIC REGRET =====")
    print(
        confirmation_static.sort_values(
            ["mean_regret", "policy"]
        ).to_string(index=False)
    )

    print("\n===== INTERPRETATION RULE =====")
    print(
        "- The primary repair-aware Gate must beat every static "
        "policy in confirmation mean triage regret."
    )
    print(
        "- It must produce nonzero Repair predictions and lower "
        "Repair-regime regret than static Reset."
    )
    print(
        "- This is still an internal train-only audit. "
        "No validation or frozen-test claim is allowed."
    )

    print(
        "\n[OK] Summary: "
        f"{OUT_DIR / 'gate_summary.csv'}"
    )
    print(
        "[OK] Regime breakdown: "
        f"{OUT_DIR / 'gate_regime_breakdown.csv'}"
    )
    print(
        "[OK] Confusion: "
        f"{OUT_DIR / 'gate_confusion.csv'}"
    )


if __name__ == "__main__":
    main()
