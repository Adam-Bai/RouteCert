from __future__ import annotations

import json
import random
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
from sklearn.preprocessing import RobustScaler, StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]

TRAIN_ACTION_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "triage_gate_trainval_v1"
    / "train_action_landscape.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "inner_advantage_gate_audit_v1"
)

# ------------------------------------------------------------
# Strict nested development protocol.
#
# Only original chronological TRAIN anchors are used here.
# Existing outer validation and frozen test are not loaded.
# ------------------------------------------------------------
ACTIONS = ["retrieve", "repair", "reset"]

INNER_TRAIN_FRACTION = 0.80

RAW_FEATURES = [
    "raw_signal_drift",
    "dynamic_graph_drift",
]

STRUCTURAL_FEATURES = [
    "identity_transport_defect",
    "local_history_disagreement",
    "repair_delta_norm",
    "local_speed_volatility",
]

FEATURE_SETS = {
    "raw_advantage_gate": RAW_FEATURES,
    "raw_plus_structural_advantage_gate": (
        RAW_FEATURES + STRUCTURAL_FEATURES
    ),
}

ENSEMBLE_SEEDS = [
    20260911,
    20260912,
    20260913,
    20260914,
    20260915,
]

KAPPA_GRID = [
    0.00,
    0.25,
    0.50,
    0.75,
    1.00,
    1.50,
    2.00,
]

HIDDEN_DIM = 32
DROPOUT = 0.05
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 500
RANKING_WEIGHT = 0.10
RANKING_MARGIN = 0.03
EPS = 1e-8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AdvantageNet(nn.Module):
    """
    Predict signed-log advantages over Reset:

        a_R = loss_reset - loss_retrieve
        a_P = loss_reset - loss_repair

    Positive value means the corresponding override beats Reset.
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.LayerNorm(HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def signed_exp(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.expm1(np.abs(x))


def make_gate() -> Pipeline:
    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    solver="lbfgs",
                    class_weight=None,
                    random_state=20260911,
                ),
            ),
        ]
    )


def action_metrics(
    frame: pd.DataFrame,
    predicted: np.ndarray,
    model_name: str,
) -> tuple[dict, pd.DataFrame]:
    loss_map = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    chosen_loss = np.asarray(
        [
            frame.iloc[i][loss_map[action]]
            for i, action in enumerate(predicted)
        ],
        dtype=np.float64,
    )

    regret = chosen_loss - frame["oracle_loss"].to_numpy()

    reset_oracle_mask = (
        frame["oracle_action"].to_numpy() == "reset"
    )

    repair_oracle_mask = (
        frame["oracle_action"].to_numpy() == "repair"
    )

    summary = {
        "model": model_name,
        "n_inner_dev": int(len(frame)),
        "action_accuracy": float(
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
                labels=ACTIONS,
                average="macro",
                zero_division=0,
            )
        ),
        "mean_triage_regret": float(regret.mean()),
        "median_triage_regret": float(np.median(regret)),
        "override_fraction": float(
            np.mean(predicted != "reset")
        ),
        "false_override_rate_given_reset": float(
            np.mean(predicted[reset_oracle_mask] != "reset")
        ),
        "repair_recall": float(
            np.mean(predicted[repair_oracle_mask] == "repair")
        ),
        "predicted_retrieve_fraction": float(
            np.mean(predicted == "retrieve")
        ),
        "predicted_repair_fraction": float(
            np.mean(predicted == "repair")
        ),
        "predicted_reset_fraction": float(
            np.mean(predicted == "reset")
        ),
    }

    prediction_frame = frame[
        [
            "anchor_index",
            "timestamp",
            "oracle_action",
            "oracle_loss",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].copy()

    prediction_frame["model"] = model_name
    prediction_frame["predicted_action"] = predicted
    prediction_frame["chosen_loss"] = chosen_loss
    prediction_frame["triage_regret"] = regret

    return summary, prediction_frame


def fit_advantage_ensemble(
    inner_train: pd.DataFrame,
    inner_dev: pd.DataFrame,
    features: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns mean and standard deviation of predicted advantages on
    inner-dev. Each model is trained only on inner-train.
    """
    feature_scaler = StandardScaler()

    train_x = feature_scaler.fit_transform(
        inner_train[features].to_numpy(dtype=np.float64)
    )

    dev_x = feature_scaler.transform(
        inner_dev[features].to_numpy(dtype=np.float64)
    )

    train_advantages = np.column_stack(
        [
            (
                inner_train["loss_reset"]
                - inner_train["loss_retrieve"]
            ).to_numpy(dtype=np.float64),
            (
                inner_train["loss_reset"]
                - inner_train["loss_repair"]
            ).to_numpy(dtype=np.float64),
        ]
    )

    target_scaler = RobustScaler(
        quantile_range=(10.0, 90.0)
    )

    train_target = target_scaler.fit_transform(
        signed_log(train_advantages)
    )

    train_x_tensor = torch.tensor(
        train_x,
        dtype=torch.float32,
        device=DEVICE,
    )

    target_tensor = torch.tensor(
        train_target,
        dtype=torch.float32,
        device=DEVICE,
    )

    predictions = []

    for seed in ENSEMBLE_SEEDS:
        set_seed(seed)

        model = AdvantageNet(
            input_dim=train_x.shape[1]
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        for _ in range(EPOCHS):
            model.train()
            optimizer.zero_grad()

            output = model(train_x_tensor)

            regression_loss = F.smooth_l1_loss(
                output,
                target_tensor,
                beta=0.25,
            )

            # Positive advantage means an override should win.
            # Preserve relative ranking between retrieve and repair.
            ranking_target = target_tensor
            target_best = torch.argmax(
                ranking_target,
                dim=1,
            )

            chosen_output = output.gather(
                1,
                target_best[:, None],
            )

            pair_margin = (
                RANKING_MARGIN
                + output
                - chosen_output
            )

            ranking_loss = F.relu(
                pair_margin.masked_fill(
                    F.one_hot(
                        target_best,
                        num_classes=2,
                    ).bool(),
                    0.0,
                )
            ).mean()

            loss = (
                regression_loss
                + RANKING_WEIGHT * ranking_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

        model.eval()

        with torch.no_grad():
            dev_tensor = torch.tensor(
                dev_x,
                dtype=torch.float32,
                device=DEVICE,
            )

            scaled_prediction = (
                model(dev_tensor)
                .detach()
                .cpu()
                .numpy()
            )

        log_prediction = target_scaler.inverse_transform(
            scaled_prediction
        )

        predictions.append(signed_exp(log_prediction))

    stacked = np.stack(predictions, axis=0)

    return (
        stacked.mean(axis=0),
        stacked.std(axis=0),
    )


def conservative_policy(
    advantage_mean: np.ndarray,
    advantage_std: np.ndarray,
    kappa: float,
) -> np.ndarray:
    """
    Reset is the default action.

    Retrieve or Repair can override only if its lower confidence
    bound is positive.
    """
    lower_bound = advantage_mean - kappa * advantage_std

    predicted = np.repeat(
        "reset",
        len(lower_bound),
    ).astype(object)

    retrieve_ok = lower_bound[:, 0] > 0.0
    repair_ok = lower_bound[:, 1] > 0.0

    retrieve_wins = (
        retrieve_ok
        & (
            ~repair_ok
            | (lower_bound[:, 0] > lower_bound[:, 1])
        )
    )

    repair_wins = (
        repair_ok
        & (
            ~retrieve_ok
            | (lower_bound[:, 1] > lower_bound[:, 0])
        )
    )

    predicted[retrieve_wins] = "retrieve"
    predicted[repair_wins] = "repair"

    return predicted


def static_policy(
    action: str,
    n_rows: int,
) -> np.ndarray:
    return np.repeat(action, n_rows).astype(object)


def main() -> None:
    if not TRAIN_ACTION_PATH.exists():
        raise FileNotFoundError(
            f"Missing train action landscape: {TRAIN_ACTION_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_train = pd.read_csv(TRAIN_ACTION_PATH)
    all_train = all_train.sort_values(
        "anchor_index"
    ).reset_index(drop=True)

    required = (
        RAW_FEATURES
        + STRUCTURAL_FEATURES
        + [
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
            "oracle_action",
            "oracle_loss",
        ]
    )

    missing = [
        column
        for column in required
        if column not in all_train.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing required columns: {missing}"
        )

    cut = int(
        np.floor(INNER_TRAIN_FRACTION * len(all_train))
    )

    inner_train = all_train.iloc[:cut].copy()
    inner_dev = all_train.iloc[cut:].copy()

    print(
        "\n===== INNER TRAIN -> INNER DEV ADVANTAGE GATE AUDIT ====="
    )
    print(
        "Only original chronological training anchors are used."
    )
    print(
        "Outer validation and frozen test are not loaded."
    )
    print(
        f"Device: {DEVICE}"
        f"\nInner-train anchors: {len(inner_train)}"
        f"\nInner-dev anchors: {len(inner_dev)}"
        f"\nInner split timestamp: "
        f"{inner_train['timestamp'].iloc[-1]} -> "
        f"{inner_dev['timestamp'].iloc[0]}"
    )

    metrics = []
    prediction_frames = []
    selection_rows = []
    advantage_frames = []

    # Static baselines.
    for action in ACTIONS:
        predicted = static_policy(action, len(inner_dev))

        summary, predictions = action_metrics(
            frame=inner_dev,
            predicted=predicted,
            model_name=f"always_{action}",
        )

        metrics.append(summary)
        prediction_frames.append(predictions)

    # Strong observed baseline: raw unweighted classifier.
    raw_classifier = make_gate()
    raw_classifier.fit(
        inner_train[RAW_FEATURES],
        inner_train["oracle_action"],
    )

    raw_prediction = raw_classifier.predict(
        inner_dev[RAW_FEATURES]
    )

    summary, predictions = action_metrics(
        frame=inner_dev,
        predicted=raw_prediction,
        model_name="raw_unweighted_classifier",
    )

    metrics.append(summary)
    prediction_frames.append(predictions)

    # Conservative advantage policies.
    for gate_name, features in FEATURE_SETS.items():
        advantage_mean, advantage_std = (
            fit_advantage_ensemble(
                inner_train=inner_train,
                inner_dev=inner_dev,
                features=features,
            )
        )

        true_advantages = np.column_stack(
            [
                (
                    inner_dev["loss_reset"]
                    - inner_dev["loss_retrieve"]
                ).to_numpy(dtype=np.float64),
                (
                    inner_dev["loss_reset"]
                    - inner_dev["loss_repair"]
                ).to_numpy(dtype=np.float64),
            ]
        )

        advantage_frame = inner_dev[
            [
                "anchor_index",
                "timestamp",
                "oracle_action",
            ]
        ].copy()

        advantage_frame["gate"] = gate_name
        advantage_frame["true_advantage_retrieve"] = (
            true_advantages[:, 0]
        )
        advantage_frame["true_advantage_repair"] = (
            true_advantages[:, 1]
        )
        advantage_frame["mean_advantage_retrieve"] = (
            advantage_mean[:, 0]
        )
        advantage_frame["mean_advantage_repair"] = (
            advantage_mean[:, 1]
        )
        advantage_frame["std_advantage_retrieve"] = (
            advantage_std[:, 0]
        )
        advantage_frame["std_advantage_repair"] = (
            advantage_std[:, 1]
        )

        advantage_frames.append(advantage_frame)

        for kappa in KAPPA_GRID:
            predicted = conservative_policy(
                advantage_mean=advantage_mean,
                advantage_std=advantage_std,
                kappa=kappa,
            )

            model_name = (
                f"{gate_name}__kappa_{kappa:.2f}"
            )

            summary, predictions = action_metrics(
                frame=inner_dev,
                predicted=predicted,
                model_name=model_name,
            )

            summary["gate_family"] = gate_name
            summary["kappa"] = kappa

            metrics.append(summary)
            prediction_frames.append(predictions)

            selection_rows.append(summary.copy())

    metrics_frame = pd.DataFrame(metrics)
    selection_frame = pd.DataFrame(selection_rows)

    # Selection is restricted to advantage-gate variants only.
    # Tie-break:
    # 1) lower regret,
    # 2) lower override fraction,
    # 3) larger kappa (more conservative).
    best = (
        selection_frame.sort_values(
            [
                "mean_triage_regret",
                "override_fraction",
                "kappa",
            ],
            ascending=[True, True, False],
        )
        .iloc[0]
        .to_dict()
    )

    static_and_raw = metrics_frame[
        metrics_frame["model"].isin(
            [
                "always_retrieve",
                "always_repair",
                "always_reset",
                "raw_unweighted_classifier",
            ]
        )
    ].copy()

    best_advantage_regret = float(
        best["mean_triage_regret"]
    )

    best_static_or_raw_regret = float(
        static_and_raw["mean_triage_regret"].min()
    )

    decision = pd.DataFrame(
        [
            {
                "criterion": (
                    "Selected conservative advantage gate beats "
                    "inner-dev strongest static/raw baseline"
                ),
                "passed": bool(
                    best_advantage_regret
                    < best_static_or_raw_regret
                ),
                "selected_advantage_regret": (
                    best_advantage_regret
                ),
                "best_static_or_raw_regret": (
                    best_static_or_raw_regret
                ),
                "difference": (
                    best_advantage_regret
                    - best_static_or_raw_regret
                ),
            }
        ]
    )

    predictions_frame = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    advantages_frame = pd.concat(
        advantage_frames,
        ignore_index=True,
    )

    inner_train.to_csv(
        OUT_DIR / "inner_train_anchors.csv",
        index=False,
    )

    inner_dev.to_csv(
        OUT_DIR / "inner_dev_anchors.csv",
        index=False,
    )

    metrics_frame.to_csv(
        OUT_DIR / "inner_dev_policy_metrics.csv",
        index=False,
    )

    predictions_frame.to_csv(
        OUT_DIR / "inner_dev_policy_predictions.csv",
        index=False,
    )

    advantages_frame.to_csv(
        OUT_DIR / "inner_dev_advantage_predictions.csv",
        index=False,
    )

    decision.to_csv(
        OUT_DIR / "inner_dev_selection_decision.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Nested inner-train / inner-dev experiment using only "
            "original chronological training anchors."
        ),
        "outer_validation_usage": "None",
        "frozen_test_usage": "None",
        "decision_object": (
            "Relative advantage over safe Reset: "
            "loss_reset-loss_retrieve and loss_reset-loss_repair."
        ),
        "feature_sets": FEATURE_SETS,
        "ensemble_seeds": ENSEMBLE_SEEDS,
        "kappa_grid": KAPPA_GRID,
        "selection_rule": (
            "Minimum inner-dev triage regret; ties favor fewer "
            "overrides and then a more conservative kappa."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== INNER-DEV ORACLE DISTRIBUTION =====")
    print(
        inner_dev["oracle_action"]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
        .rename_axis("oracle_action")
        .reset_index(name="n_anchors")
        .assign(
            fraction=lambda table: (
                table["n_anchors"] / len(inner_dev)
            )
        )
        .to_string(index=False)
    )

    print("\n===== INNER-DEV POLICY METRICS =====")
    print(
        metrics_frame[
            [
                "model",
                "action_accuracy",
                "balanced_accuracy",
                "macro_f1",
                "mean_triage_regret",
                "median_triage_regret",
                "override_fraction",
                "false_override_rate_given_reset",
                "repair_recall",
                "predicted_retrieve_fraction",
                "predicted_repair_fraction",
                "predicted_reset_fraction",
            ]
        ]
        .sort_values("mean_triage_regret")
        .to_string(index=False)
    )

    print("\n===== SELECTED ADVANTAGE POLICY =====")
    print(
        pd.DataFrame([best])[
            [
                "model",
                "gate_family",
                "kappa",
                "mean_triage_regret",
                "override_fraction",
                "false_override_rate_given_reset",
                "repair_recall",
            ]
        ].to_string(index=False)
    )

    print("\n===== INNER-DEV DECISION =====")
    print(decision.to_string(index=False))

    print("\n===== REPORTING RULE =====")
    print(
        "- Only if the selected conservative advantage gate beats "
        "the strongest static/raw baseline here do we carry that "
        "fixed design forward."
    )
    print(
        "- If it loses, we do not add layers. We conclude that the "
        "current diagnostics cannot yet identify safe overrides."
    )
    print(
        "- Outer validation remains untouched by this selection run."
    )

    print(
        "\n[OK] Metrics: "
        f"{OUT_DIR / 'inner_dev_policy_metrics.csv'}"
    )
    print(
        "[OK] Advantage predictions: "
        f"{OUT_DIR / 'inner_dev_advantage_predictions.csv'}"
    )
    print(
        "[OK] Decision: "
        f"{OUT_DIR / 'inner_dev_selection_decision.csv'}"
    )


if __name__ == "__main__":
    main()
