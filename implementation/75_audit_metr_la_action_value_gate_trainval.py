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
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise RuntimeError(
        "PyTorch is required for the learnable action-value gate. "
        "Check whether it is installed in the active conda environment."
    ) from exc


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "triage_gate_trainval_v1"
    / "train_action_landscape.csv"
)

VAL_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "triage_gate_trainval_v1"
    / "val_action_landscape.csv"
)

CONTRACT_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_raw_contract.npz"
)

METADATA_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_data_contract_metadata.json"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "action_value_gate_trainval_v1"
)

# ------------------------------------------------------------
# Fixed development protocol.
#
# Existing METR-LA test rows are never loaded as anchor rows,
# never used for fitting, and never evaluated.
# ------------------------------------------------------------
ACTIONS = ["retrieve", "repair", "reset"]

RAW_FEATURES = [
    "raw_signal_drift",
    "dynamic_graph_drift",
]

STRUCTURAL_FEATURES = [
    "identity_transport_defect",
    "local_history_disagreement",
    "repair_delta_norm",
    "local_speed_volatility",
    "dynamic_graph_drift",
]

CONTEXT_FEATURES = [
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
    "network_speed_level",
    "network_speed_dispersion",
    "recent_network_volatility",
    "congestion_fraction",
]

LOSS_COLUMNS = [
    "loss_retrieve",
    "loss_repair",
    "loss_reset",
]

CONTEXT_WINDOW = 48
CONGESTION_THRESHOLD = -0.50
EPS = 1e-8

N_ENSEMBLE_SEEDS = 5
ENSEMBLE_SEEDS = [
    20260901,
    20260902,
    20260903,
    20260904,
    20260905,
]

HIDDEN_DIM = 48
DROPOUT = 0.10
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 2e-4
EPOCHS = 700
RANKING_WEIGHT = 0.15
RANKING_MARGIN = 0.04

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ActionValueNet(nn.Module):
    """
    Learn three log-risk values jointly:

        [log(1 + r_R), log(1 + r_P), log(1 + r_Z)].

    The network is intentionally small. This is a decision-layer
    prototype, not a replacement for the final graph-temporal encoder.
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.LayerNorm(HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.GELU(),
        )

        self.value_head = nn.Linear(HIDDEN_DIM, len(ACTIONS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.backbone(x))


def build_context_features(
    frame: pd.DataFrame,
    normalized_values: np.ndarray,
    timestamps: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    All context is observable at anchor t or before t.
    """
    output = frame.copy()

    context_rows = []

    for anchor in output["anchor_index"].astype(int):
        timestamp = timestamps[anchor]

        hour_fraction = (
            timestamp.hour
            + timestamp.minute / 60.0
        ) / 24.0

        day_fraction = timestamp.dayofweek / 7.0

        recent_start = max(0, anchor - CONTEXT_WINDOW)
        recent = normalized_values[recent_start:anchor]

        current = normalized_values[anchor]

        context_rows.append(
            {
                "tod_sin": float(
                    np.sin(2.0 * np.pi * hour_fraction)
                ),
                "tod_cos": float(
                    np.cos(2.0 * np.pi * hour_fraction)
                ),
                "dow_sin": float(
                    np.sin(2.0 * np.pi * day_fraction)
                ),
                "dow_cos": float(
                    np.cos(2.0 * np.pi * day_fraction)
                ),
                "network_speed_level": float(current.mean()),
                "network_speed_dispersion": float(current.std()),
                "recent_network_volatility": float(
                    np.mean(np.std(recent, axis=0))
                ),
                "congestion_fraction": float(
                    np.mean(current < CONGESTION_THRESHOLD)
                ),
            }
        )

    context = pd.DataFrame(context_rows)

    return pd.concat(
        [output.reset_index(drop=True), context],
        axis=1,
    )


def make_classifier(
    class_weight: str | None,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    solver="lbfgs",
                    class_weight=class_weight,
                    random_state=20260901,
                ),
            ),
        ]
    )


def evaluate_actions(
    frame: pd.DataFrame,
    predicted_actions: np.ndarray,
    model_name: str,
) -> tuple[dict, pd.DataFrame]:
    action_to_loss = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    chosen_loss = np.asarray(
        [
            frame.iloc[index][action_to_loss[action]]
            for index, action in enumerate(predicted_actions)
        ],
        dtype=np.float64,
    )

    regret = chosen_loss - frame["oracle_loss"].to_numpy()

    summary = {
        "model": model_name,
        "n_validation_anchors": int(len(frame)),
        "action_accuracy": float(
            accuracy_score(
                frame["oracle_action"],
                predicted_actions,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                frame["oracle_action"],
                predicted_actions,
            )
        ),
        "macro_f1": float(
            f1_score(
                frame["oracle_action"],
                predicted_actions,
                labels=ACTIONS,
                average="macro",
                zero_division=0,
            )
        ),
        "mean_triage_regret": float(regret.mean()),
        "median_triage_regret": float(
            np.median(regret)
        ),
        "false_repair_rate_given_reset": float(
            np.mean(
                predicted_actions[
                    frame["oracle_action"].to_numpy() == "reset"
                ]
                == "repair"
            )
        ),
        "missed_repair_rate_given_repair": float(
            np.mean(
                predicted_actions[
                    frame["oracle_action"].to_numpy() == "repair"
                ]
                != "repair"
            )
        ),
        "predicted_retrieve_fraction": float(
            np.mean(predicted_actions == "retrieve")
        ),
        "predicted_repair_fraction": float(
            np.mean(predicted_actions == "repair")
        ),
        "predicted_reset_fraction": float(
            np.mean(predicted_actions == "reset")
        ),
    }

    predictions = frame[
        [
            "split",
            "anchor_index",
            "timestamp",
            "oracle_action",
            "oracle_loss",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].copy()

    predictions["model"] = model_name
    predictions["predicted_action"] = predicted_actions
    predictions["chosen_loss"] = chosen_loss
    predictions["triage_regret"] = regret

    return summary, predictions


def train_value_net(
    train_x: np.ndarray,
    train_log_losses: np.ndarray,
    train_oracle_index: np.ndarray,
    seed: int,
) -> ActionValueNet:
    set_seed(seed)

    model = ActionValueNet(
        input_dim=train_x.shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    x_tensor = torch.tensor(
        train_x,
        dtype=torch.float32,
        device=DEVICE,
    )

    target_tensor = torch.tensor(
        train_log_losses,
        dtype=torch.float32,
        device=DEVICE,
    )

    oracle_tensor = torch.tensor(
        train_oracle_index,
        dtype=torch.long,
        device=DEVICE,
    )

    for _epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()

        predicted_log_risks = model(x_tensor)

        regression_loss = F.smooth_l1_loss(
            predicted_log_risks,
            target_tensor,
            beta=0.20,
        )

        oracle_prediction = predicted_log_risks.gather(
            1,
            oracle_tensor[:, None],
        )

        non_oracle_margin = (
            RANKING_MARGIN
            + oracle_prediction
            - predicted_log_risks
        )

        action_mask = F.one_hot(
            oracle_tensor,
            num_classes=len(ACTIONS),
        ).bool()

        ranking_loss = F.relu(
            non_oracle_margin.masked_fill(
                action_mask,
                0.0,
            )
        ).sum() / max(
            len(ACTIONS) - 1,
            1,
        ) / len(train_x)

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

    return model.eval()


def action_value_predictions(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    features: list[str],
    model_name: str,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    Train a fixed five-seed ensemble entirely on chronological train
    anchors. Validation is only used after all models are fitted.
    """
    scaler = StandardScaler()

    train_x = scaler.fit_transform(
        train_frame[features].to_numpy(dtype=np.float64)
    )

    val_x = scaler.transform(
        val_frame[features].to_numpy(dtype=np.float64)
    )

    train_losses = train_frame[
        LOSS_COLUMNS
    ].to_numpy(dtype=np.float64)

    # Robust log-risk target. Selection is invariant under log1p.
    train_log_losses = np.log1p(
        np.maximum(train_losses, 0.0)
    )

    action_to_index = {
        action: index
        for index, action in enumerate(ACTIONS)
    }

    train_oracle_index = train_frame[
        "oracle_action"
    ].map(action_to_index).to_numpy(dtype=np.int64)

    all_val_log_predictions = []

    for seed in ENSEMBLE_SEEDS:
        model = train_value_net(
            train_x=train_x,
            train_log_losses=train_log_losses,
            train_oracle_index=train_oracle_index,
            seed=seed,
        )

        with torch.no_grad():
            tensor = torch.tensor(
                val_x,
                dtype=torch.float32,
                device=DEVICE,
            )

            prediction = (
                model(tensor)
                .detach()
                .cpu()
                .numpy()
            )

        all_val_log_predictions.append(prediction)

    mean_log_risks = np.mean(
        np.stack(all_val_log_predictions, axis=0),
        axis=0,
    )

    predicted_actions = np.asarray(
        ACTIONS,
        dtype=object,
    )[np.argmin(mean_log_risks, axis=1)]

    summary, predictions = evaluate_actions(
        frame=val_frame,
        predicted_actions=predicted_actions,
        model_name=model_name,
    )

    # Add action-value diagnostics.
    predicted_risks = np.expm1(mean_log_risks)
    predicted_risks = np.maximum(predicted_risks, 0.0)

    for index, action in enumerate(ACTIONS):
        predictions[f"predicted_value_{action}"] = (
            predicted_risks[:, index]
        )

    diagnostics = pd.DataFrame(
        {
            "model": model_name,
            "action": ACTIONS,
            "mean_predicted_value": predicted_risks.mean(axis=0),
            "mean_true_loss": val_frame[
                LOSS_COLUMNS
            ].to_numpy(dtype=np.float64).mean(axis=0),
            "value_mae": np.mean(
                np.abs(
                    predicted_risks
                    - val_frame[
                        LOSS_COLUMNS
                    ].to_numpy(dtype=np.float64)
                ),
                axis=0,
            ),
        }
    )

    return summary, predictions, diagnostics


def classifier_predictions(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    features: list[str],
    class_weight: str | None,
    model_name: str,
) -> tuple[dict, pd.DataFrame]:
    classifier = make_classifier(class_weight)

    classifier.fit(
        train_frame[features],
        train_frame["oracle_action"],
    )

    predicted_actions = classifier.predict(
        val_frame[features]
    )

    return evaluate_actions(
        frame=val_frame,
        predicted_actions=predicted_actions,
        model_name=model_name,
    )


def static_policy_metrics(
    val_frame: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for action in ACTIONS:
        predicted = np.repeat(action, len(val_frame))

        summary, _ = evaluate_actions(
            frame=val_frame,
            predicted_actions=predicted,
            model_name=f"always_{action}",
        )

        rows.append(summary)

    return pd.DataFrame(rows)


def main() -> None:
    for path in [
        TRAIN_PATH,
        VAL_PATH,
        CONTRACT_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required input: {path}"
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_frame = pd.read_csv(TRAIN_PATH)
    val_frame = pd.read_csv(VAL_PATH)

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    split = metadata["split_boundaries"]
    val_end = int(split["val_end"])

    # The array ends at validation plus the fixed forecast horizon.
    # No test anchor can be constructed from this working array.
    values = contract["values"][:val_end + 3].astype(
        np.float64
    )

    timestamps = pd.to_datetime(
        contract["timestamps"][:val_end + 3].astype(np.int64)
    )

    train_values = values[
        int(split["train_start"]):int(split["train_end"])
    ]

    train_mean = train_values.mean(axis=0)
    train_std = np.maximum(
        train_values.std(axis=0),
        EPS,
    )

    normalized = (values - train_mean) / train_std

    train_frame = build_context_features(
        frame=train_frame,
        normalized_values=normalized,
        timestamps=timestamps,
    )

    val_frame = build_context_features(
        frame=val_frame,
        normalized_values=normalized,
        timestamps=timestamps,
    )

    full_features = STRUCTURAL_FEATURES + CONTEXT_FEATURES

    all_features = (
        RAW_FEATURES
        + STRUCTURAL_FEATURES
        + CONTEXT_FEATURES
    )

    for feature in all_features:
        if (
            feature not in train_frame.columns
            or feature not in val_frame.columns
        ):
            raise RuntimeError(
                f"Missing required feature: {feature}"
            )

    print(
        "\n===== METR-LA LEARNABLE ACTION-VALUE GATE AUDIT ====="
    )
    print(
        "Train anchors only fit all models. "
        "Validation anchors are evaluated once. "
        "No test anchor is loaded or evaluated."
    )
    print(
        f"Device: {DEVICE}"
        f"\nTrain anchors: {len(train_frame)}"
        f"\nValidation anchors: {len(val_frame)}"
        f"\nStructural features: {STRUCTURAL_FEATURES}"
        f"\nContext features: {CONTEXT_FEATURES}"
        f"\nAction-value ensemble seeds: {ENSEMBLE_SEEDS}"
    )

    results = []
    prediction_frames = []
    diagnostic_frames = []

    # Existing-style classification baselines.
    for features, class_weight, model_name in [
        (
            RAW_FEATURES,
            "balanced",
            "raw_balanced_classifier",
        ),
        (
            RAW_FEATURES,
            None,
            "raw_unweighted_classifier",
        ),
        (
            STRUCTURAL_FEATURES,
            None,
            "structural_unweighted_classifier",
        ),
        (
            full_features,
            None,
            "contextual_unweighted_classifier",
        ),
    ]:
        summary, prediction = classifier_predictions(
            train_frame=train_frame,
            val_frame=val_frame,
            features=features,
            class_weight=class_weight,
            model_name=model_name,
        )

        results.append(summary)
        prediction_frames.append(prediction)

    # Primary learnable action-value modules.
    for features, model_name in [
        (
            STRUCTURAL_FEATURES,
            "structural_action_value_gate",
        ),
        (
            full_features,
            "contextual_action_value_gate",
        ),
    ]:
        summary, prediction, diagnostics = (
            action_value_predictions(
                train_frame=train_frame,
                val_frame=val_frame,
                features=features,
                model_name=model_name,
            )
        )

        results.append(summary)
        prediction_frames.append(prediction)
        diagnostic_frames.append(diagnostics)

    static_metrics = static_policy_metrics(val_frame)

    metrics = pd.concat(
        [
            pd.DataFrame(results),
            static_metrics,
        ],
        ignore_index=True,
    )

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    diagnostics = pd.concat(
        diagnostic_frames,
        ignore_index=True,
    )

    # Pre-registered decision comparisons.
    reference = metrics.set_index("model")

    contextual_regret = float(
        reference.loc[
            "contextual_action_value_gate",
            "mean_triage_regret",
        ]
    )

    raw_regret = float(
        reference.loc[
            "raw_balanced_classifier",
            "mean_triage_regret",
        ]
    )

    reset_regret = float(
        reference.loc[
            "always_reset",
            "mean_triage_regret",
        ]
    )

    decision = pd.DataFrame(
        [
            {
                "criterion": (
                    "contextual AV regret < raw balanced "
                    "classifier regret"
                ),
                "passed": bool(contextual_regret < raw_regret),
                "difference": contextual_regret - raw_regret,
            },
            {
                "criterion": (
                    "contextual AV regret < always-reset regret"
                ),
                "passed": bool(contextual_regret < reset_regret),
                "difference": contextual_regret - reset_regret,
            },
        ]
    )

    train_frame.to_csv(
        OUT_DIR / "train_action_value_features.csv",
        index=False,
    )

    val_frame.to_csv(
        OUT_DIR / "val_action_value_features.csv",
        index=False,
    )

    metrics.to_csv(
        OUT_DIR / "val_action_value_gate_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "val_action_value_gate_predictions.csv",
        index=False,
    )

    diagnostics.to_csv(
        OUT_DIR / "val_action_value_diagnostics.csv",
        index=False,
    )

    decision.to_csv(
        OUT_DIR / "pre_registered_decision.csv",
        index=False,
    )

    config = {
        "test_usage": (
            "None. Test anchors are neither loaded as evaluation "
            "anchors nor used for model fitting."
        ),
        "objective": (
            "Predict action-specific log(1 + counterfactual loss) "
            "and select the action with minimum predicted risk."
        ),
        "ranking_loss": {
            "weight": RANKING_WEIGHT,
            "margin": RANKING_MARGIN,
        },
        "ensemble_seeds": ENSEMBLE_SEEDS,
        "context_features": CONTEXT_FEATURES,
        "structural_features": STRUCTURAL_FEATURES,
        "device": DEVICE,
        "interpretation": (
            "This is a learnable decision-layer audit on fixed ridge "
            "branches. It does not replace the eventual shared "
            "graph-temporal TQ-R3 backbone."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\n===== VALIDATION TRIAGE METRICS =====")
    print(
        metrics[
            [
                "model",
                "action_accuracy",
                "balanced_accuracy",
                "macro_f1",
                "mean_triage_regret",
                "median_triage_regret",
                "false_repair_rate_given_reset",
                "missed_repair_rate_given_repair",
                "predicted_retrieve_fraction",
                "predicted_repair_fraction",
                "predicted_reset_fraction",
            ]
        ]
        .sort_values("mean_triage_regret")
        .to_string(index=False)
    )

    print("\n===== CONTEXTUAL ACTION-VALUE CONFUSION =====")
    contextual_predictions = predictions[
        predictions["model"].eq(
            "contextual_action_value_gate"
        )
    ]

    print(
        pd.crosstab(
            contextual_predictions["oracle_action"],
            contextual_predictions["predicted_action"],
            dropna=False,
        )
        .reindex(index=ACTIONS, columns=ACTIONS, fill_value=0)
        .to_string()
    )

    print("\n===== ACTION-VALUE CALIBRATION DIAGNOSTICS =====")
    print(diagnostics.to_string(index=False))

    print("\n===== PRE-REGISTERED DECISION =====")
    print(decision.to_string(index=False))

    print("\n===== REPORTING RULE =====")
    print(
        "- Do not run the frozen traffic test after this script unless "
        "the contextual action-value gate beats both the raw balanced "
        "classifier and Always Reset in validation triage regret."
    )
    print(
        "- A failure means the current branch diagnostics and context "
        "are insufficient for reliable action-value estimation; it "
        "does not invalidate the observed real-world R/P/Z landscape."
    )

    print(
        "\n[OK] Metrics: "
        f"{OUT_DIR / 'val_action_value_gate_metrics.csv'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'val_action_value_gate_predictions.csv'}"
    )
    print(
        "[OK] Decision: "
        f"{OUT_DIR / 'pre_registered_decision.csv'}"
    )


if __name__ == "__main__":
    main()
