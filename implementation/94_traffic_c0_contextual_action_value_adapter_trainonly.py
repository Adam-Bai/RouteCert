from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor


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

SOURCE_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b_operator_rpr_innertrain_v1"
)

FIT_PATH = SOURCE_DIR / "inner_fit_operator_landscape.csv"
DEV_PATH = SOURCE_DIR / "inner_dev_operator_landscape.csv"

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c0_contextual_action_value_trainonly_v1"
)

# ------------------------------------------------------------
# Train-only exploratory protocol.
# No outer val. No test.
# ------------------------------------------------------------
SEED = 20261019

INPUT_STEPS = 12
DYNAMIC_GRAPH_WINDOW = 288
DYNAMIC_GRAPH_LAG = 12
TOP_K = 8

LOW_SPEED_THRESHOLD = 30.0
MODERATE_SPEED_THRESHOLD = 45.0

BLOCK_BOOTSTRAP_REPEATS = 5000
EPS = 1e-8

# All folds remain inside original train.
# (train_end_fraction, evaluation_end_fraction)
ROLLING_FOLDS = [
    ("fold_1", 0.50, 0.65),
    ("fold_2", 0.65, 0.80),
    ("fold_3", 0.80, 1.00),
]

# Frozen baseline adapter; no hyperparameter search.
MODEL_CONFIG = {
    "learning_rate": 0.05,
    "max_iter": 200,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 0.10,
    "random_state": SEED,
}


def topk_correlation_graph(
    values: np.ndarray,
) -> np.ndarray:
    correlation = np.corrcoef(values.T)

    correlation = np.nan_to_num(
        correlation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    adjacency = np.abs(correlation).astype(np.float64)
    np.fill_diagonal(adjacency, 0.0)

    n_nodes = adjacency.shape[0]

    indices = np.argpartition(
        adjacency,
        kth=n_nodes - TOP_K,
        axis=1,
    )[:, -TOP_K:]

    sparse = np.zeros_like(adjacency)

    rows = np.arange(n_nodes)[:, None]
    sparse[rows, indices] = adjacency[rows, indices]

    sparse = np.maximum(sparse, sparse.T)
    np.fill_diagonal(sparse, 1.0)

    return sparse


def row_normalize(
    adjacency: np.ndarray,
) -> np.ndarray:
    return adjacency / np.maximum(
        adjacency.sum(axis=1, keepdims=True),
        EPS,
    )


def validate_landscape(
    frame: pd.DataFrame,
    label: str,
) -> None:
    required = {
        "anchor_index",
        "timestamp",
        "calendar_date",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
        "oracle_action",
        "operator_disagreement_rz",
        "repair_delta_norm",
        "repair_objective",
        "repair_accepted_steps",
    }

    missing = required - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"{label} missing columns: {sorted(missing)}"
        )

    if not frame["anchor_index"].is_monotonic_increasing:
        raise RuntimeError(
            f"{label} is not chronologically sorted."
        )

    if not np.isfinite(
        frame[
            [
                "loss_retrieve",
                "loss_repair",
                "loss_reset",
            ]
        ].to_numpy(dtype=np.float64)
    ).all():
        raise RuntimeError(
            f"{label} contains non-finite losses."
        )


def build_context_features(
    landscape: pd.DataFrame,
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
    static_adjacency: np.ndarray,
) -> pd.DataFrame:
    """
    Build strictly causal context c_t.

    Every traffic / spatial feature uses data strictly before anchor t.
    No future target value and no action loss enters the feature vector.
    """
    static_row = row_normalize(
        np.maximum(
            static_adjacency.astype(np.float64),
            0.0,
        )
    )

    rows: list[dict] = []

    for count, item in landscape.iterrows():
        anchor = int(item["anchor_index"])

        history = values[
            anchor - INPUT_STEPS:anchor
        ]

        current = history[-1]
        initial = history[0]

        global_mean_history = history.mean(axis=1)
        global_std_history = history.std(axis=1)

        neighbor_prediction = static_row @ current
        neighbor_residual = current - neighbor_prediction

        current_graph = topk_correlation_graph(
            values[
                anchor - DYNAMIC_GRAPH_WINDOW:anchor
            ]
        )

        previous_graph = topk_correlation_graph(
            values[
                anchor
                - DYNAMIC_GRAPH_LAG
                - DYNAMIC_GRAPH_WINDOW:
                anchor - DYNAMIC_GRAPH_LAG
            ]
        )

        timestamp = timestamps[anchor]

        hour_fraction = (
            timestamp.hour
            + timestamp.minute / 60.0
        ) / 24.0

        weekday_fraction = (
            timestamp.dayofweek
        ) / 7.0

        row = {
            "anchor_index": anchor,
            "timestamp": str(timestamp),
            "calendar_date": str(timestamp.date()),

            # Traffic state.
            "traffic_mean_now": float(current.mean()),
            "traffic_std_now": float(current.std()),
            "traffic_mean_history": float(
                global_mean_history.mean()
            ),
            "traffic_std_history": float(
                global_mean_history.std()
            ),
            "traffic_trend_mean": float(
                (current - initial).mean()
            ),
            "traffic_trend_abs_mean": float(
                np.abs(current - initial).mean()
            ),
            "traffic_recent_volatility": float(
                np.mean(history.std(axis=0))
            ),
            "traffic_low_speed_fraction": float(
                np.mean(current < LOW_SPEED_THRESHOLD)
            ),
            "traffic_moderate_speed_fraction": float(
                np.mean(current < MODERATE_SPEED_THRESHOLD)
            ),
            "traffic_cross_sensor_iqr": float(
                np.quantile(current, 0.75)
                - np.quantile(current, 0.25)
            ),

            # Static-road spatial mismatch.
            "road_neighbor_residual_abs_mean": float(
                np.abs(neighbor_residual).mean()
            ),
            "road_neighbor_residual_std": float(
                neighbor_residual.std()
            ),
            "road_neighbor_residual_low_speed": float(
                np.mean(
                    np.abs(neighbor_residual)[
                        current < MODERATE_SPEED_THRESHOLD
                    ]
                )
            ) if np.any(
                current < MODERATE_SPEED_THRESHOLD
            ) else 0.0,

            # Dynamic relation movement.
            "dynamic_graph_shift_fro": float(
                np.linalg.norm(
                    current_graph - previous_graph,
                    ord="fro",
                )
            ),
            "dynamic_graph_density": float(
                np.mean(current_graph > 1e-12)
            ),

            # Calendar context.
            "hour_sin": float(
                np.sin(2.0 * np.pi * hour_fraction)
            ),
            "hour_cos": float(
                np.cos(2.0 * np.pi * hour_fraction)
            ),
            "weekday_sin": float(
                np.sin(2.0 * np.pi * weekday_fraction)
            ),
            "weekday_cos": float(
                np.cos(2.0 * np.pi * weekday_fraction)
            ),
            "is_weekend": float(timestamp.dayofweek >= 5),

            # Existing causal operator diagnostics.
            "operator_disagreement_rz": float(
                item["operator_disagreement_rz"]
            ),
            "repair_delta_norm": float(
                item["repair_delta_norm"]
            ),
            "repair_objective": float(
                item["repair_objective"]
            ),
            "repair_accepted_steps": float(
                item["repair_accepted_steps"]
            ),

            # Targets are attached below only after c_t is complete.
            "loss_retrieve": float(item["loss_retrieve"]),
            "loss_repair": float(item["loss_repair"]),
            "loss_reset": float(item["loss_reset"]),
            "oracle_action": str(item["oracle_action"]),
        }

        rows.append(row)

        if (count + 1) % 100 == 0 or (
            count + 1 == len(landscape)
        ):
            print(
                f"[OK] context features: "
                f"{count + 1}/{len(landscape)}"
            )

    output = pd.DataFrame(rows)

    if not np.isfinite(
        output.select_dtypes(include=[np.number]).to_numpy()
    ).all():
        raise RuntimeError(
            "Non-finite contextual feature generated."
        )

    output["target_relative_retrieve"] = (
        output["loss_retrieve"]
        - output["loss_reset"]
    )

    output["target_relative_repair"] = (
        output["loss_repair"]
        - output["loss_reset"]
    )

    return output


def make_regressor(
    random_state: int,
) -> HistGradientBoostingRegressor:
    config = dict(MODEL_CONFIG)
    config["random_state"] = random_state

    return HistGradientBoostingRegressor(**config)


def predict_action_values(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    features: list[str],
    fold_index: int,
) -> pd.DataFrame:
    """
    Directly regress relative action values:

      Q_R(c) ~= E[loss_R - loss_Z | c]
      Q_P(c) ~= E[loss_P - loss_Z | c]

    Reset has fixed reference value Q_Z(c)=0.
    """
    model_retrieve = make_regressor(
        SEED + 10 * fold_index + 1
    )

    model_repair = make_regressor(
        SEED + 10 * fold_index + 2
    )

    model_retrieve.fit(
        train[features],
        train["target_relative_retrieve"],
    )

    model_repair.fit(
        train[features],
        train["target_relative_repair"],
    )

    pred_retrieve = model_retrieve.predict(
        evaluation[features]
    )

    pred_repair = model_repair.predict(
        evaluation[features]
    )

    predicted_values = np.column_stack(
        [
            pred_retrieve,
            pred_repair,
            np.zeros(len(evaluation), dtype=np.float64),
        ]
    )

    action_names = np.asarray(
        ["retrieve", "repair", "reset"],
        dtype=object,
    )

    predicted_action = action_names[
        np.argmin(predicted_values, axis=1)
    ]

    chosen_loss = np.select(
        [
            predicted_action == "retrieve",
            predicted_action == "repair",
            predicted_action == "reset",
        ],
        [
            evaluation["loss_retrieve"].to_numpy(),
            evaluation["loss_repair"].to_numpy(),
            evaluation["loss_reset"].to_numpy(),
        ],
    ).astype(np.float64)

    oracle_loss = np.minimum.reduce(
        [
            evaluation["loss_retrieve"].to_numpy(),
            evaluation["loss_repair"].to_numpy(),
            evaluation["loss_reset"].to_numpy(),
        ]
    )

    output = evaluation[
        [
            "anchor_index",
            "timestamp",
            "calendar_date",
            "oracle_action",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
            "target_relative_retrieve",
            "target_relative_repair",
        ]
    ].copy()

    output["predicted_relative_retrieve"] = pred_retrieve
    output["predicted_relative_repair"] = pred_repair
    output["predicted_action"] = predicted_action
    output["chosen_loss"] = chosen_loss
    output["oracle_loss"] = oracle_loss
    output["adapter_regret"] = chosen_loss - oracle_loss
    output["adapter_minus_reset_loss"] = (
        chosen_loss
        - evaluation["loss_reset"].to_numpy()
    )

    output["retrieve_value_mae"] = np.abs(
        output["predicted_relative_retrieve"]
        - output["target_relative_retrieve"]
    )

    output["repair_value_mae"] = np.abs(
        output["predicted_relative_repair"]
        - output["target_relative_repair"]
    )

    return output


def day_block_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    seed: int,
) -> dict:
    daily = (
        frame.groupby("calendar_date", sort=True)[metric]
        .mean()
        .to_numpy(dtype=np.float64)
    )

    if len(daily) < 5:
        raise RuntimeError(
            "Too few day blocks for bootstrap."
        )

    rng = np.random.default_rng(seed)

    samples = np.empty(
        BLOCK_BOOTSTRAP_REPEATS,
        dtype=np.float64,
    )

    n_days = len(daily)

    for repeat in range(BLOCK_BOOTSTRAP_REPEATS):
        index = rng.integers(
            0,
            n_days,
            size=n_days,
        )

        samples[repeat] = daily[index].mean()

    lower, upper = np.quantile(
        samples,
        [0.025, 0.975],
    )

    return {
        "metric": metric,
        "mean_anchor_level": float(frame[metric].mean()),
        "median_anchor_level": float(frame[metric].median()),
        "mean_day_level": float(daily.mean()),
        "bootstrap_ci_95_lower": float(lower),
        "bootstrap_ci_95_upper": float(upper),
        "n_anchors": int(len(frame)),
        "n_day_blocks": int(n_days),
        "bootstrap_repeats": BLOCK_BOOTSTRAP_REPEATS,
    }


def summarize_fold(
    prediction: pd.DataFrame,
    fold_name: str,
) -> dict:
    counts = (
        prediction["predicted_action"]
        .value_counts()
        .reindex(
            ["retrieve", "repair", "reset"],
            fill_value=0,
        )
    )

    return {
        "fold": fold_name,
        "n_anchors": int(len(prediction)),
        "n_day_blocks": int(
            prediction["calendar_date"].nunique()
        ),
        "mean_adapter_regret": float(
            prediction["adapter_regret"].mean()
        ),
        "mean_adapter_minus_reset_loss": float(
            prediction["adapter_minus_reset_loss"].mean()
        ),
        "retrieve_fraction": float(
            counts["retrieve"] / len(prediction)
        ),
        "repair_fraction": float(
            counts["repair"] / len(prediction)
        ),
        "reset_fraction": float(
            counts["reset"] / len(prediction)
        ),
        "retrieve_value_mae": float(
            prediction["retrieve_value_mae"].mean()
        ),
        "repair_value_mae": float(
            prediction["repair_value_mae"].mean()
        ),
    }


def main() -> None:
    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
        FIT_PATH,
        DEV_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is non-empty: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    fit = pd.read_csv(FIT_PATH).sort_values(
        "anchor_index"
    ).reset_index(drop=True)

    dev = pd.read_csv(DEV_PATH).sort_values(
        "anchor_index"
    ).reset_index(drop=True)

    validate_landscape(fit, "inner_fit")
    validate_landscape(dev, "inner_dev")

    landscape = pd.concat(
        [fit, dev],
        ignore_index=True,
    ).sort_values("anchor_index").reset_index(drop=True)

    if landscape["anchor_index"].duplicated().any():
        raise RuntimeError(
            "Duplicate traffic anchors after merging fit/dev."
        )

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    values = contract["values"].astype(np.float64)
    timestamps = pd.to_datetime(
        contract["timestamps"].astype(np.int64)
    )

    static_adjacency = contract[
        "static_adjacency"
    ].astype(np.float64)

    split = metadata["split_boundaries"]
    train_end = int(split["train_end"])

    if int(landscape["anchor_index"].max()) >= train_end:
        raise RuntimeError(
            "Landscape contains outer val/test anchors."
        )

    print(
        "\n===== TRAFFIC-C0 CONTEXTUAL ACTION-VALUE ADAPTER ====="
    )
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print("Source: Traffic-B operator action landscape")
    print(
        "Target: relative future loss against Reset, "
        "not oracle-action classification."
    )
    print(
        f"Total original-train anchors: {len(landscape)}"
    )

    context = build_context_features(
        landscape=landscape,
        values=values,
        timestamps=timestamps,
        static_adjacency=static_adjacency,
    )

    feature_exclude = {
        "anchor_index",
        "timestamp",
        "calendar_date",
        "oracle_action",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
        "target_relative_retrieve",
        "target_relative_repair",
    }

    features = [
        column
        for column in context.columns
        if column not in feature_exclude
    ]

    context.to_csv(
        OUT_DIR / "contextual_action_value_table.csv",
        index=False,
    )

    print(f"Context features ({len(features)}):")
    print(features)

    all_predictions: list[pd.DataFrame] = []
    fold_summaries: list[dict] = []
    bootstrap_rows: list[dict] = []

    n_total = len(context)

    for fold_index, (
        fold_name,
        train_fraction,
        evaluation_fraction,
    ) in enumerate(ROLLING_FOLDS, start=1):
        train_end_index = int(
            np.floor(n_total * train_fraction)
        )

        evaluation_end_index = int(
            np.floor(n_total * evaluation_fraction)
        )

        train_frame = context.iloc[
            :train_end_index
        ].copy()

        evaluation_frame = context.iloc[
            train_end_index:evaluation_end_index
        ].copy()

        if len(train_frame) < 200:
            raise RuntimeError(
                f"{fold_name}: insufficient training anchors."
            )

        if len(evaluation_frame) < 80:
            raise RuntimeError(
                f"{fold_name}: insufficient evaluation anchors."
            )

        print(
            f"\n[{fold_name}] "
            f"train={len(train_frame)}, "
            f"evaluation={len(evaluation_frame)}"
        )

        prediction = predict_action_values(
            train=train_frame,
            evaluation=evaluation_frame,
            features=features,
            fold_index=fold_index,
        )

        prediction["fold"] = fold_name

        all_predictions.append(prediction)

        fold_summaries.append(
            summarize_fold(
                prediction=prediction,
                fold_name=fold_name,
            )
        )

        for metric, seed_offset in [
            ("adapter_minus_reset_loss", 1),
            ("adapter_regret", 2),
            ("retrieve_value_mae", 3),
            ("repair_value_mae", 4),
        ]:
            result = day_block_bootstrap(
                frame=prediction,
                metric=metric,
                seed=SEED
                + 100 * fold_index
                + seed_offset,
            )

            result["fold"] = fold_name
            bootstrap_rows.append(result)

    prediction_table = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    fold_summary = pd.DataFrame(fold_summaries)
    bootstrap_summary = pd.DataFrame(bootstrap_rows)

    aggregate = {
        "n_oof_anchors": int(len(prediction_table)),
        "n_oof_days": int(
            prediction_table["calendar_date"].nunique()
        ),
        "mean_adapter_minus_reset_loss": float(
            prediction_table[
                "adapter_minus_reset_loss"
            ].mean()
        ),
        "mean_adapter_regret": float(
            prediction_table["adapter_regret"].mean()
        ),
        "retrieve_fraction": float(
            np.mean(
                prediction_table["predicted_action"]
                == "retrieve"
            )
        ),
        "repair_fraction": float(
            np.mean(
                prediction_table["predicted_action"]
                == "repair"
            )
        ),
        "reset_fraction": float(
            np.mean(
                prediction_table["predicted_action"]
                == "reset"
            )
        ),
    }

    aggregate_bootstrap = pd.DataFrame(
        [
            day_block_bootstrap(
                frame=prediction_table,
                metric="adapter_minus_reset_loss",
                seed=SEED + 999,
            ),
            day_block_bootstrap(
                frame=prediction_table,
                metric="adapter_regret",
                seed=SEED + 1000,
            ),
        ]
    )

    prediction_table.to_csv(
        OUT_DIR / "rolling_oof_action_value_predictions.csv",
        index=False,
    )

    fold_summary.to_csv(
        OUT_DIR / "rolling_fold_summary.csv",
        index=False,
    )

    bootstrap_summary.to_csv(
        OUT_DIR / "rolling_fold_day_block_bootstrap.csv",
        index=False,
    )

    pd.DataFrame([aggregate]).to_csv(
        OUT_DIR / "rolling_oof_aggregate.csv",
        index=False,
    )

    aggregate_bootstrap.to_csv(
        OUT_DIR / "rolling_oof_day_block_bootstrap.csv",
        index=False,
    )

    confusion = pd.crosstab(
        prediction_table["oracle_action"],
        prediction_table["predicted_action"],
        dropna=False,
    ).reindex(
        index=["retrieve", "repair", "reset"],
        columns=["retrieve", "repair", "reset"],
        fill_value=0,
    )

    confusion.to_csv(
        OUT_DIR / "rolling_oof_action_confusion.csv"
    )

    protocol = {
        "scope": (
            "Traffic-C0 contextual action-value adapter "
            "exploratory audit using original train only."
        ),
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "action_space": [
            "retrieve",
            "repair",
            "reset",
        ],
        "target_definition": {
            "retrieve": "loss_retrieve - loss_reset",
            "repair": "loss_repair - loss_reset",
            "reset": 0.0,
        },
        "decision_rule": (
            "Choose action with minimum predicted relative loss."
        ),
        "context_components": [
            "recent traffic state",
            "road-topology residual",
            "dynamic-correlation shift",
            "calendar state",
            "causal operator diagnostics",
        ],
        "base_model": (
            "Two separately trained HistGradientBoostingRegressor "
            "models for Retrieve-vs-Reset and Repair-vs-Reset."
        ),
        "rolling_folds": ROLLING_FOLDS,
        "uncertainty": (
            "Calendar-day block bootstrap."
        ),
        "confirmatory_claim_allowed": False,
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== TRAFFIC-C0 ROLLING FOLD SUMMARY =====")
    print(fold_summary.round(6).to_string(index=False))

    print("\n===== TRAFFIC-C0 FOLD DAY-BLOCK BOOTSTRAP =====")
    print(
        bootstrap_summary[
            bootstrap_summary["metric"].eq(
                "adapter_minus_reset_loss"
            )
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC-C0 OOF AGGREGATE =====")
    print(
        pd.DataFrame([aggregate])
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC-C0 OOF DAY-BLOCK BOOTSTRAP =====")
    print(aggregate_bootstrap.round(6).to_string(index=False))

    print("\n===== TRAFFIC-C0 ACTION CONFUSION =====")
    print(confusion.to_string())

    print("\n===== DECISION RULE =====")
    print(
        "- Positive result: at least two rolling folds and the "
        "aggregate day-block CI show adapter-minus-reset < 0."
    )
    print(
        "- Failure means the current operator-memory object and "
        "current context are insufficient; then rebuild the "
        "relation object before adding more Gate complexity."
    )
    print(
        "- No outer validation or test result may be inspected "
        "for model selection."
    )

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
