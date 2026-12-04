from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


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

PREDICTION_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "rolling_origin_advantage_robustness_v1"
    / "fold_policy_predictions.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "predictive_innovation_alignment_audit_v1"
)

# Diagnostic only:
# - no learned residual model
# - no threshold selection
# - no outer validation
# - no frozen test
HORIZON = 3
OLDER_HISTORY_STEPS = 576
LOCAL_STEPS = 48
EPS = 1e-8

LAGS = [16, 32, 48, 64]

FOLDS = {
    "fold_1": 0.50,
    "fold_2": 0.60,
    "fold_3": 0.70,
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import action module: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))

    if denom <= EPS:
        return 0.0

    return float(np.dot(a, b) / denom)


def branch_state(
    action_module,
    normalized: np.ndarray,
    anchor: int,
) -> dict:
    """
    Strictly causal branch construction at decision time t=anchor.

    Every operator-fitting pair X_s -> X_{s+H}
    satisfies s+H < anchor.
    """
    local_end = anchor - HORIZON
    local_start = local_end - LOCAL_STEPS

    older_end = local_start
    older_start = older_end - OLDER_HISTORY_STEPS

    if older_start < 0:
        raise RuntimeError("Insufficient causal history.")

    if local_end + HORIZON > anchor:
        raise RuntimeError("Causal branch construction violated.")

    old_x, old_y = action_module.make_pair_block(
        normalized,
        older_start,
        older_end,
    )

    local_x, local_y = action_module.make_pair_block(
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

    prediction_retrieve = retrieve @ x_current
    prediction_repair = repair @ x_current
    prediction_reset = reset @ x_current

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

    repair_correction = prediction_repair - prediction_retrieve
    required_residual = y_future - prediction_retrieve

    if not (
        np.isfinite(repair_correction).all()
        and np.isfinite(required_residual).all()
    ):
        raise RuntimeError("Non-finite innovation vector.")

    return {
        "repair_correction": repair_correction,
        "required_residual": required_residual,
        "loss_retrieve": float(loss_retrieve),
        "loss_repair": float(loss_repair),
        "loss_reset": float(loss_reset),
        "repair_gain_vs_reset": float(
            loss_reset - loss_repair
        ),
        "retrieve_gain_vs_reset": float(
            loss_reset - loss_retrieve
        ),
        "repair_delta_norm": float(
            repair_info["repair_delta_norm"]
        ),
    }


def main() -> None:
    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
        ACTION_SCRIPT,
        PREDICTION_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(PREDICTION_PATH)

    required_columns = [
        "fold",
        "anchor_index",
        "timestamp",
        "model",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
        "oracle_action",
        "oracle_loss",
    ]

    missing = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing:
        raise RuntimeError(
            f"Prediction file missing columns: {missing}"
        )

    # Each rolling-origin dev anchor occurs once under this baseline.
    anchors = (
        predictions[
            predictions["model"].eq("always_reset")
        ]
        .copy()
        .sort_values(["fold", "anchor_index"])
        .reset_index(drop=True)
    )

    if len(anchors) == 0:
        raise RuntimeError("No rolling-origin dev anchors found.")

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

    # Only original chronological train segment is loaded.
    values = contract["values"][
        train_start:train_end
    ].astype(np.float64)

    action_module = load_module(
        ACTION_SCRIPT,
        "causal_action_module",
    )

    total_steps = len(values)
    normalized_by_fold = {}

    for fold, fit_fraction in FOLDS.items():
        fit_end = int(np.floor(total_steps * fit_fraction))

        fit_values = values[:fit_end]

        mean = fit_values.mean(axis=0)
        std = np.maximum(fit_values.std(axis=0), EPS)

        normalized_by_fold[fold] = (values - mean) / std

    print("\n===== PREDICTIVE INNOVATION ALIGNMENT AUDIT =====")
    print(
        "Only original train data and rolling-origin dev anchors are used."
    )
    print(
        "No learned residual model, no outer validation, no frozen test."
    )
    print(f"Historical lags: {LAGS}")

    rows = []

    for count, (_, row) in enumerate(
        anchors.iterrows(),
        start=1,
    ):
        fold = row["fold"]
        anchor = int(row["anchor_index"])

        if fold not in normalized_by_fold:
            raise RuntimeError(f"Unknown fold: {fold}")

        normalized = normalized_by_fold[fold]

        current = branch_state(
            action_module=action_module,
            normalized=normalized,
            anchor=anchor,
        )

        history_corrections = []
        history_required = []
        history_alignment = []
        history_gain = []

        for lag in LAGS:
            pseudo_anchor = anchor - lag

            historical = branch_state(
                action_module=action_module,
                normalized=normalized,
                anchor=pseudo_anchor,
            )

            correction = historical["repair_correction"]
            required = historical["required_residual"]

            history_corrections.append(correction)
            history_required.append(required)
            history_alignment.append(
                cosine(correction, required)
            )
            history_gain.append(
                historical["repair_gain_vs_reset"]
            )

        correction_stack = np.stack(history_corrections, axis=0)
        required_stack = np.stack(history_required, axis=0)

        mean_correction = correction_stack.mean(axis=0)

        correction_coherence = float(
            np.mean(
                [
                    cosine(vector, mean_correction)
                    for vector in correction_stack
                ]
            )
        )

        historical_fit_alignment = float(
            np.mean(history_alignment)
        )

        historical_required_coherence = float(
            np.mean(
                [
                    cosine(vector, required_stack.mean(axis=0))
                    for vector in required_stack
                ]
            )
        )

        output = row.to_dict()

        output.update(
            {
                "current_repair_gain_vs_reset": (
                    current["repair_gain_vs_reset"]
                ),
                "current_retrieve_gain_vs_reset": (
                    current["retrieve_gain_vs_reset"]
                ),
                "current_repair_delta_norm": (
                    current["repair_delta_norm"]
                ),
                "current_repair_direction_to_required": cosine(
                    current["repair_correction"],
                    current["required_residual"],
                ),
                "history_correction_coherence": (
                    correction_coherence
                ),
                "history_required_residual_coherence": (
                    historical_required_coherence
                ),
                "history_repair_fit_alignment_mean": (
                    historical_fit_alignment
                ),
                "history_repair_gain_mean": float(
                    np.mean(history_gain)
                ),
                "history_repair_gain_std": float(
                    np.std(history_gain, ddof=0)
                ),
                "history_correction_norm_mean": float(
                    np.mean(
                        np.linalg.norm(
                            correction_stack,
                            axis=1,
                        )
                    )
                ),
                "current_to_history_correction_cosine": cosine(
                    current["repair_correction"],
                    mean_correction,
                ),
                # Diagnostic-only quantity: this uses the current
                # future target and must never be used as a Gate input.
                "history_mean_correction_to_current_required_cosine": (
                    cosine(
                        mean_correction,
                        current["required_residual"],
                    )
                ),
            }
        )

        for lag, correction, required, alignment, gain in zip(
            LAGS,
            history_corrections,
            history_required,
            history_alignment,
            history_gain,
        ):
            output[f"history_alignment_lag_{lag}"] = alignment
            output[f"history_repair_gain_lag_{lag}"] = gain
            output[f"history_correction_norm_lag_{lag}"] = float(
                np.linalg.norm(correction)
            )
            output[f"history_required_norm_lag_{lag}"] = float(
                np.linalg.norm(required)
            )

        rows.append(output)

        if count % 50 == 0 or count == len(anchors):
            print(f"[OK] Processed {count}/{len(anchors)} anchors")

    result = pd.DataFrame(rows)

    candidate_features = [
        "current_to_history_correction_cosine",
        "history_correction_coherence",
        "history_required_residual_coherence",
        "history_repair_fit_alignment_mean",
        "history_repair_gain_mean",
        "history_repair_gain_std",
        "history_correction_norm_mean",
        # Diagnostic-only oracle alignment:
        "history_mean_correction_to_current_required_cosine",
    ]

    fold_rows = []

    for fold, group in result.groupby("fold"):
        target = group["current_repair_gain_vs_reset"]

        for feature in candidate_features:
            rho = group[feature].corr(target, method="spearman")

            fold_rows.append(
                {
                    "fold": fold,
                    "feature": feature,
                    "spearman_with_future_repair_gain": (
                        float(rho)
                        if pd.notna(rho)
                        else np.nan
                    ),
                }
            )

    fold_metrics = pd.DataFrame(fold_rows)

    aggregate_metrics = (
        fold_metrics.groupby("feature", as_index=False)
        .agg(
            mean_spearman=(
                "spearman_with_future_repair_gain",
                "mean",
            ),
            median_spearman=(
                "spearman_with_future_repair_gain",
                "median",
            ),
            min_fold_spearman=(
                "spearman_with_future_repair_gain",
                "min",
            ),
            max_fold_spearman=(
                "spearman_with_future_repair_gain",
                "max",
            ),
        )
        .sort_values("mean_spearman", ascending=False)
    )

    group_rows = []

    for fold, group in result.groupby("fold"):
        for label, mask in {
            "high_directional_persistence": (
                group["current_to_history_correction_cosine"] > 0.50
            ),
            "low_directional_persistence": (
                group["current_to_history_correction_cosine"] <= 0.50
            ),
            "positive_historical_fit_alignment": (
                group["history_repair_fit_alignment_mean"] > 0.0
            ),
            "nonpositive_historical_fit_alignment": (
                group["history_repair_fit_alignment_mean"] <= 0.0
            ),
        }.items():
            subset = group.loc[mask]

            group_rows.append(
                {
                    "fold": fold,
                    "group": label,
                    "n": int(len(subset)),
                    "future_repair_positive_rate": float(
                        np.mean(
                            subset[
                                "current_repair_gain_vs_reset"
                            ] > 0.0
                        )
                    )
                    if len(subset)
                    else np.nan,
                    "mean_future_repair_gain": float(
                        subset[
                            "current_repair_gain_vs_reset"
                        ].mean()
                    )
                    if len(subset)
                    else np.nan,
                    "median_future_repair_gain": float(
                        subset[
                            "current_repair_gain_vs_reset"
                        ].median()
                    )
                    if len(subset)
                    else np.nan,
                }
            )

    groups = pd.DataFrame(group_rows)

    result.to_csv(
        OUT_DIR / "predictive_innovation_anchor_table.csv",
        index=False,
    )

    fold_metrics.to_csv(
        OUT_DIR / "predictive_innovation_fold_metrics.csv",
        index=False,
    )

    aggregate_metrics.to_csv(
        OUT_DIR / "predictive_innovation_aggregate_metrics.csv",
        index=False,
    )

    groups.to_csv(
        OUT_DIR / "predictive_innovation_groups.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Diagnostic only. Original chronological train segment "
            "and rolling-origin dev anchors only."
        ),
        "outer_validation_usage": "None",
        "frozen_test_usage": "None",
        "historical_lags": LAGS,
        "core_question": (
            "Do past repair corrections contain stable directional "
            "information about future required innovation?"
        ),
        "causal_rule": (
            "At every current or pseudo anchor t, all operator-fitting "
            "pairs X_s -> X_{s+HORIZON} satisfy s+HORIZON < t."
        ),
        "diagnostic_only_feature": (
            "history_mean_correction_to_current_required_cosine uses "
            "future target information and is never a deployable input."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== INNOVATION-FUTURE ASSOCIATION =====")
    print(
        fold_metrics.sort_values(
            [
                "feature",
                "fold",
                "spearman_with_future_repair_gain",
            ],
            ascending=[True, True, False],
        ).to_string(index=False)
    )

    print("\n===== AGGREGATE INNOVATION METRICS =====")
    print(aggregate_metrics.to_string(index=False))

    print("\n===== DIRECTIONAL GROUP ANALYSIS =====")
    print(
        groups.sort_values(["fold", "group"])
        .to_string(index=False)
    )

    print("\n===== INTERPRETATION RULE =====")
    print(
        "- Predictive Innovation Modeling is justified only if a "
        "deployable directional quantity has consistent positive "
        "association with future Repair gain across folds."
    )
    print(
        "- The diagnostic oracle alignment is allowed only to reveal "
        "the upper bound: whether historical correction direction "
        "could in principle match future required innovation."
    )
    print(
        "- If deployable persistence features fail, do not add a "
        "residual forecaster; current traffic branches lack predictive "
        "innovation information."
    )

    print(
        "\n[OK] Anchor table: "
        f"{OUT_DIR / 'predictive_innovation_anchor_table.csv'}"
    )
    print(
        "[OK] Fold metrics: "
        f"{OUT_DIR / 'predictive_innovation_fold_metrics.csv'}"
    )
    print(
        "[OK] Aggregate metrics: "
        f"{OUT_DIR / 'predictive_innovation_aggregate_metrics.csv'}"
    )
    print(
        "[OK] Group analysis: "
        f"{OUT_DIR / 'predictive_innovation_groups.csv'}"
    )


if __name__ == "__main__":
    main()
