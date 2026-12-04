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

ACTION_SCRIPT = (
    ROOT
    / "implementation"
    / "73_audit_metr_la_rpr_action_landscape_valonly.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "triage_gate_trainval_v1"
)

# ------------------------------------------------------------
# Fixed development protocol.
#
# - Train anchors generate detached oracle labels.
# - Gate is fit only on train anchors.
# - Validation anchors are evaluated once here.
# - Test anchors are never constructed or evaluated.
# ------------------------------------------------------------
HORIZON = 3
OLDER_HISTORY_STEPS = 576
LOCAL_STEPS = 48
ANCHOR_STRIDE = 24
CORRELATION_WINDOW = 288
GRAPH_COMPARE_LAG = 12
EPS = 1e-8

ACTIONS = ["retrieve", "repair", "reset"]

RAW_FEATURES = [
    "raw_signal_drift",
    "dynamic_graph_drift",
]

PRIMARY_FEATURES = [
    "identity_transport_defect",
    "local_history_disagreement",
    "repair_delta_norm",
    "local_speed_volatility",
    "dynamic_graph_drift",
]

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "solver": "lbfgs",
    "class_weight": "balanced",
    "random_state": 20260830,
}


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing action-audit script: {path}")

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import: {name}")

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


def build_pair_block(
    action_module,
    normalized: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray]:
    return action_module.make_pair_block(
        normalized,
        start,
        end,
    )


def anchor_features_and_losses(
    action_module,
    normalized: np.ndarray,
    timestamps: pd.DatetimeIndex,
    anchor: int,
) -> dict:
    """
    Strictly causal branch construction.

    Every branch-training pair X_s -> X_{s+HORIZON}
    obeys s+HORIZON < anchor.
    """
    local_end = anchor - HORIZON
    local_start = local_end - LOCAL_STEPS

    older_end = local_start
    older_start = older_end - OLDER_HISTORY_STEPS

    if local_end + HORIZON > anchor:
        raise RuntimeError("Causal pair rule violated.")

    old_x, old_y = build_pair_block(
        action_module,
        normalized,
        older_start,
        older_end,
    )

    local_x, local_y = build_pair_block(
        action_module,
        normalized,
        local_start,
        local_end,
    )

    retrieve = action_module.ridge_operator(
        old_x,
        old_y,
        action_module.RIDGE,
    )

    reset = action_module.ridge_operator(
        local_x,
        local_y,
        action_module.RIDGE,
    )

    repair, repair_info = action_module.low_rank_repair(
        retrieve=retrieve,
        x_local=local_x,
        y_local=local_y,
    )

    x_current = normalized[anchor]
    y_future = normalized[anchor + HORIZON]

    loss_retrieve = action_module.action_loss(
        retrieve,
        x_current,
        y_future,
    )

    loss_repair = action_module.action_loss(
        repair,
        x_current,
        y_future,
    )

    loss_reset = action_module.action_loss(
        reset,
        x_current,
        y_future,
    )

    losses = {
        "retrieve": loss_retrieve,
        "repair": loss_repair,
        "reset": loss_reset,
    }

    oracle_action = min(losses, key=losses.get)
    ordered_losses = np.sort(
        np.asarray(list(losses.values()), dtype=np.float64)
    )

    graph_now = action_module.topk_correlation_graph(
        normalized[
            anchor - CORRELATION_WINDOW:anchor
        ]
    )

    graph_prev = action_module.topk_correlation_graph(
        normalized[
            anchor
            - GRAPH_COMPARE_LAG
            - CORRELATION_WINDOW:
            anchor - GRAPH_COMPARE_LAG
        ]
    )

    lap_now = action_module.normalized_laplacian(graph_now)
    lap_prev = action_module.normalized_laplacian(graph_prev)

    raw_signal_drift = float(
        np.mean(
            np.abs(
                normalized[anchor]
                - normalized[anchor - GRAPH_COMPARE_LAG]
            )
        )
    )

    dynamic_graph_drift = float(
        np.linalg.norm(
            graph_now - graph_prev,
            ord="fro",
        )
    )

    identity_transport_defect = float(
        np.linalg.norm(
            lap_now - lap_prev,
            ord="fro",
        )
    )

    local_history_disagreement = float(
        np.linalg.norm(
            reset - retrieve,
            ord="fro",
        )
    )

    local_speed_volatility = float(
        np.mean(
            np.std(
                normalized[local_start:local_end],
                axis=0,
            )
        )
    )

    return {
        "anchor_index": int(anchor),
        "timestamp": str(timestamps[anchor]),
        "loss_retrieve": float(loss_retrieve),
        "loss_repair": float(loss_repair),
        "loss_reset": float(loss_reset),
        "oracle_action": oracle_action,
        "oracle_loss": float(losses[oracle_action]),
        "oracle_margin": float(
            ordered_losses[1] - ordered_losses[0]
        ),
        "raw_signal_drift": raw_signal_drift,
        "dynamic_graph_drift": dynamic_graph_drift,
        "identity_transport_defect": identity_transport_defect,
        "local_history_disagreement": (
            local_history_disagreement
        ),
        "repair_delta_norm": float(
            repair_info["repair_delta_norm"]
        ),
        "repair_objective": float(
            repair_info["repair_objective"]
        ),
        "local_speed_volatility": local_speed_volatility,
    }


def build_split_audit(
    action_module,
    normalized: np.ndarray,
    timestamps: pd.DatetimeIndex,
    split_name: str,
    split_start: int,
    split_end: int,
) -> pd.DataFrame:
    first_anchor = (
        split_start
        + OLDER_HISTORY_STEPS
        + LOCAL_STEPS
        + HORIZON
    )

    last_anchor = split_end - HORIZON - 1

    anchors = np.arange(
        first_anchor,
        last_anchor + 1,
        ANCHOR_STRIDE,
        dtype=int,
    )

    if len(anchors) < 20:
        raise RuntimeError(
            f"Too few {split_name} anchors: {len(anchors)}"
        )

    rows = []

    print(
        f"\nBuilding {split_name} action landscape: "
        f"{len(anchors)} causal anchors"
    )

    for count, anchor in enumerate(anchors, start=1):
        row = anchor_features_and_losses(
            action_module=action_module,
            normalized=normalized,
            timestamps=timestamps,
            anchor=anchor,
        )

        row["split"] = split_name
        rows.append(row)

        if count % 50 == 0 or count == len(anchors):
            print(
                f"[OK] {split_name}: {count}/{len(anchors)}"
            )

    return pd.DataFrame(rows)


def action_summary(frame: pd.DataFrame) -> pd.DataFrame:
    counts = (
        frame["oracle_action"]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    return (
        counts.rename_axis("oracle_action")
        .reset_index(name="n_anchors")
        .assign(
            fraction=lambda table: (
                table["n_anchors"] / len(frame)
            )
        )
    )


def static_regret(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for action in ACTIONS:
        loss_column = f"loss_{action}"

        regret = (
            frame[loss_column] - frame["oracle_loss"]
        )

        rows.append(
            {
                "policy": f"always_{action}",
                "mean_triage_regret": float(regret.mean()),
                "median_triage_regret": float(
                    regret.median()
                ),
            }
        )

    return pd.DataFrame(rows)


def evaluate_gate(
    gate: Pipeline,
    frame: pd.DataFrame,
    features: list[str],
    gate_name: str,
) -> tuple[dict, pd.DataFrame]:
    probabilities = gate.predict_proba(frame[features])

    learned_order = (
        gate.named_steps["classifier"].classes_.tolist()
    )

    reorder = [
        learned_order.index(action)
        for action in ACTIONS
    ]

    probabilities = probabilities[:, reorder]

    predicted = np.asarray(
        ACTIONS,
        dtype=object,
    )[np.argmax(probabilities, axis=1)]

    loss_columns = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    chosen_loss = np.asarray(
        [
            frame.iloc[index][loss_columns[action]]
            for index, action in enumerate(predicted)
        ],
        dtype=np.float64,
    )

    regret = chosen_loss - frame["oracle_loss"].to_numpy()

    summary = {
        "gate": gate_name,
        "n_validation_anchors": int(len(frame)),
        "action_accuracy": float(
            accuracy_score(
                frame["oracle_action"],
                predicted,
            )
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
        "median_triage_regret": float(
            np.median(regret)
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

    predictions["gate"] = gate_name
    predictions["predicted_action"] = predicted
    predictions["chosen_loss"] = chosen_loss
    predictions["triage_regret"] = regret

    return summary, predictions


def main() -> None:
    if not CONTRACT_PATH.exists():
        raise FileNotFoundError(
            f"Missing contract: {CONTRACT_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing metadata: {METADATA_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    action_module = load_module(
        ACTION_SCRIPT,
        "traffic_action_audit",
    )

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    split = metadata["split_boundaries"]

    train_start = int(split["train_start"])
    train_end = int(split["train_end"])
    val_start = int(split["val_start"])
    val_end = int(split["val_end"])

    # Keep only train + validation range in working memory.
    # Test rows are not constructed as anchors or evaluated.
    max_index = val_end + HORIZON

    values = contract["values"][:max_index].astype(
        np.float64
    )

    timestamps = pd.to_datetime(
        contract["timestamps"][:max_index].astype(np.int64)
    )

    train_values = values[train_start:train_end]

    train_mean = train_values.mean(axis=0)
    train_std = np.maximum(
        train_values.std(axis=0),
        EPS,
    )

    normalized = (values - train_mean) / train_std

    print(
        "\n===== METR-LA TRAIN -> VALIDATION TRIAGE GATE ====="
    )
    print(
        "Strictly causal branch construction; "
        "test split is never evaluated."
    )
    print(
        f"Anchor stride: {ANCHOR_STRIDE} steps"
        f"\nFeatures, raw baseline: {RAW_FEATURES}"
        f"\nFeatures, primary gate: {PRIMARY_FEATURES}"
    )

    train_audit = build_split_audit(
        action_module=action_module,
        normalized=normalized,
        timestamps=timestamps,
        split_name="train",
        split_start=train_start,
        split_end=train_end,
    )

    val_audit = build_split_audit(
        action_module=action_module,
        normalized=normalized,
        timestamps=timestamps,
        split_name="val",
        split_start=val_start,
        split_end=val_end,
    )

    train_summary = action_summary(train_audit)
    val_summary = action_summary(val_audit)
    train_summary["split"] = "train"
    val_summary["split"] = "val"

    oracle_distributions = pd.concat(
        [train_summary, val_summary],
        ignore_index=True,
    )

    if (train_summary["n_anchors"] == 0).any():
        missing = train_summary.loc[
            train_summary["n_anchors"].eq(0),
            "oracle_action",
        ].tolist()

        raise RuntimeError(
            "Training oracle has no support for actions: "
            f"{missing}. Do not train a multiclass gate."
        )

    raw_gate = make_gate()
    raw_gate.fit(
        train_audit[RAW_FEATURES],
        train_audit["oracle_action"],
    )

    primary_gate = make_gate()
    primary_gate.fit(
        train_audit[PRIMARY_FEATURES],
        train_audit["oracle_action"],
    )

    raw_metrics, raw_predictions = evaluate_gate(
        gate=raw_gate,
        frame=val_audit,
        features=RAW_FEATURES,
        gate_name="raw_drift_gate",
    )

    primary_metrics, primary_predictions = evaluate_gate(
        gate=primary_gate,
        frame=val_audit,
        features=PRIMARY_FEATURES,
        gate_name="transport_residual_triage_gate",
    )

    validation_metrics = pd.DataFrame(
        [raw_metrics, primary_metrics]
    )

    validation_static = static_regret(val_audit)

    predictions = pd.concat(
        [raw_predictions, primary_predictions],
        ignore_index=True,
    )

    # Gate coefficients in original standardized feature space.
    coefficient_rows = []

    for gate_name, gate, features in [
        ("raw_drift_gate", raw_gate, RAW_FEATURES),
        (
            "transport_residual_triage_gate",
            primary_gate,
            PRIMARY_FEATURES,
        ),
    ]:
        classifier = gate.named_steps["classifier"]

        for action_index, action in enumerate(
            classifier.classes_
        ):
            for feature_index, feature in enumerate(features):
                coefficient_rows.append(
                    {
                        "gate": gate_name,
                        "class_action": action,
                        "feature": feature,
                        "standardized_coefficient": float(
                            classifier.coef_[
                                action_index,
                                feature_index,
                            ]
                        ),
                    }
                )

    coefficients = pd.DataFrame(coefficient_rows)

    train_audit.to_csv(
        OUT_DIR / "train_action_landscape.csv",
        index=False,
    )

    val_audit.to_csv(
        OUT_DIR / "val_action_landscape.csv",
        index=False,
    )

    oracle_distributions.to_csv(
        OUT_DIR / "train_val_oracle_distribution.csv",
        index=False,
    )

    validation_static.to_csv(
        OUT_DIR / "val_static_policy_regret.csv",
        index=False,
    )

    validation_metrics.to_csv(
        OUT_DIR / "val_gate_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "val_gate_predictions.csv",
        index=False,
    )

    coefficients.to_csv(
        OUT_DIR / "gate_coefficients.csv",
        index=False,
    )

    protocol = {
        "train_split": "chronological train only",
        "validation_split": "chronological validation only",
        "test_usage": (
            "None. Test rows are not constructed as anchors, "
            "not used for fitting, and not evaluated."
        ),
        "causal_pair_rule": (
            "Every branch-fitting pair X_s -> X_{s+HORIZON} "
            "satisfies s+HORIZON < anchor."
        ),
        "horizon_steps": HORIZON,
        "older_history_steps": OLDER_HISTORY_STEPS,
        "local_steps": LOCAL_STEPS,
        "anchor_stride": ANCHOR_STRIDE,
        "raw_features": RAW_FEATURES,
        "primary_features": PRIMARY_FEATURES,
        "gate_model": (
            "StandardScaler + class-balanced multinomial "
            "logistic regression."
        ),
        "scope": (
            "This is a domain-calibrated traffic triage audit. "
            "METR-LA has stable sensor identity, hence transport "
            "is identity anchored and this does not prove "
            "non-identity transport."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== TRAIN ORACLE DISTRIBUTION =====")
    print(
        oracle_distributions[
            oracle_distributions["split"].eq("train")
        ]
        .drop(columns="split")
        .to_string(index=False)
    )

    print("\n===== VALIDATION ORACLE DISTRIBUTION =====")
    print(
        oracle_distributions[
            oracle_distributions["split"].eq("val")
        ]
        .drop(columns="split")
        .to_string(index=False)
    )

    print("\n===== VALIDATION STATIC POLICY REGRET =====")
    print(validation_static.to_string(index=False))

    print("\n===== VALIDATION GATE METRICS =====")
    print(validation_metrics.to_string(index=False))

    print("\n===== PRIMARY GATE ACTION CONFUSION =====")
    primary_prediction_view = predictions[
        predictions["gate"].eq(
            "transport_residual_triage_gate"
        )
    ]

    print(
        pd.crosstab(
            primary_prediction_view["oracle_action"],
            primary_prediction_view["predicted_action"],
            dropna=False,
        )
        .reindex(index=ACTIONS, columns=ACTIONS, fill_value=0)
        .to_string()
    )

    print("\n===== REPORTING RULE =====")
    print(
        "- This is validation-only model development, not a final "
        "traffic result."
    )
    print(
        "- Continue to one frozen test evaluation only if the "
        "primary gate improves mean triage regret over Always Reset "
        "and raw-drift gating on validation."
    )
    print(
        "- Do not interpret gate coefficients causally; they only "
        "audit feature usage in this fixed development protocol."
    )

    print(
        "\n[OK] Train landscape: "
        f"{OUT_DIR / 'train_action_landscape.csv'}"
    )
    print(
        "[OK] Validation landscape: "
        f"{OUT_DIR / 'val_action_landscape.csv'}"
    )
    print(
        "[OK] Validation metrics: "
        f"{OUT_DIR / 'val_gate_metrics.csv'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'val_gate_predictions.csv'}"
    )


if __name__ == "__main__":
    main()
