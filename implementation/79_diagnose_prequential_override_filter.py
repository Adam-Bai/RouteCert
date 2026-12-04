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
    / "prequential_override_filter_diagnosis_v1"
)

# Must match script 77 exactly.
HORIZON = 3
OLDER_HISTORY_STEPS = 576
LOCAL_STEPS = 48
LOCAL_ADAPT_STEPS = 32
LOCAL_CHECK_STEPS = 16
EPS = 1e-8

FOLDS = {
    "fold_1": 0.50,
    "fold_2": 0.60,
    "fold_3": 0.70,
}

ACTIONS = ["retrieve", "repair", "reset"]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import action module: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def mean_branch_loss(
    action_module,
    operator: np.ndarray,
    x_block: np.ndarray,
    y_block: np.ndarray,
) -> float:
    losses = [
        action_module.action_loss(operator, x, y)
        for x, y in zip(x_block, y_block)
    ]

    return float(np.mean(losses))


def prequential_gains(
    action_module,
    normalized: np.ndarray,
    anchor: int,
) -> dict:
    """
    Strictly causal local validation.

    For prediction time t=anchor:
      - all adapt outcomes end before t-16;
      - all check outcomes end at t-1;
      - no value at time >= t is used.
    """
    local_end = anchor - HORIZON
    local_start = local_end - LOCAL_STEPS

    adapt_end = local_end - LOCAL_CHECK_STEPS
    adapt_start = local_start

    check_start = adapt_end
    check_end = local_end

    if adapt_end - adapt_start != LOCAL_ADAPT_STEPS:
        raise RuntimeError("Unexpected local adaptation length.")

    if check_end - check_start != LOCAL_CHECK_STEPS:
        raise RuntimeError("Unexpected local check length.")

    older_end = local_start
    older_start = older_end - OLDER_HISTORY_STEPS

    if older_start < 0:
        raise RuntimeError("Insufficient older history.")

    old_x, old_y = action_module.make_pair_block(
        normalized,
        older_start,
        older_end,
    )

    adapt_x, adapt_y = action_module.make_pair_block(
        normalized,
        adapt_start,
        adapt_end,
    )

    check_x, check_y = action_module.make_pair_block(
        normalized,
        check_start,
        check_end,
    )

    # Every check outcome must be strictly pre-anchor.
    if check_end + HORIZON > anchor:
        raise RuntimeError("Prequential check leaks future data.")

    retrieve = action_module.ridge_operator(
        old_x,
        old_y,
        action_module.RIDGE,
    )

    reset = action_module.ridge_operator(
        adapt_x,
        adapt_y,
        action_module.RIDGE,
    )

    repair, repair_info = action_module.low_rank_repair(
        retrieve=retrieve,
        x_local=adapt_x,
        y_local=adapt_y,
    )

    loss_retrieve = mean_branch_loss(
        action_module,
        retrieve,
        check_x,
        check_y,
    )

    loss_repair = mean_branch_loss(
        action_module,
        repair,
        check_x,
        check_y,
    )

    loss_reset = mean_branch_loss(
        action_module,
        reset,
        check_x,
        check_y,
    )

    return {
        "preq_loss_retrieve": loss_retrieve,
        "preq_loss_repair": loss_repair,
        "preq_loss_reset": loss_reset,
        "preq_gain_retrieve_vs_reset": (
            loss_reset - loss_retrieve
        ),
        "preq_gain_repair_vs_reset": (
            loss_reset - loss_repair
        ),
        "preq_repair_delta_norm": float(
            repair_info["repair_delta_norm"]
        ),
    }


def selected_loss(row: pd.Series, action: str) -> float:
    column = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }[action]

    return float(row[column])


def summarize(
    frame: pd.DataFrame,
    action_column: str,
    model_name: str,
) -> list[dict]:
    rows = []

    for fold, group in frame.groupby("fold"):
        chosen_loss = np.asarray(
            [
                selected_loss(row, action)
                for _, row in group.iterrows()
                for action in [row[action_column]]
            ],
            dtype=np.float64,
        )

        regret = chosen_loss - group["oracle_loss"].to_numpy()

        override = group[action_column].to_numpy() != "reset"

        rows.append(
            {
                "fold": fold,
                "model": model_name,
                "n_anchors": int(len(group)),
                "mean_triage_regret": float(regret.mean()),
                "override_fraction": float(override.mean()),
                "override_win_rate": float(
                    np.mean(
                        group.loc[
                            override,
                            "loss_reset",
                        ].to_numpy()
                        > chosen_loss[override]
                    )
                )
                if override.any()
                else np.nan,
                "false_override_fraction": float(
                    np.mean(
                        override
                        & (
                            chosen_loss
                            > group["loss_reset"].to_numpy()
                        )
                    )
                ),
                "retrieve_fraction": float(
                    np.mean(
                        group[action_column].to_numpy()
                        == "retrieve"
                    )
                ),
                "repair_fraction": float(
                    np.mean(
                        group[action_column].to_numpy()
                        == "repair"
                    )
                ),
                "reset_fraction": float(
                    np.mean(
                        group[action_column].to_numpy()
                        == "reset"
                    )
                ),
            }
        )

    return rows


def main() -> None:
    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
        ACTION_SCRIPT,
        PREDICTION_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(PREDICTION_PATH)

    required_columns = [
        "fold",
        "anchor_index",
        "timestamp",
        "model",
        "predicted_action",
        "oracle_action",
        "oracle_loss",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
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

    base = predictions[
        predictions["model"].eq(
            "conservative_advantage_gate"
        )
    ].copy()

    if len(base) == 0:
        raise RuntimeError(
            "No conservative_advantage_gate rows found."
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

    values = contract["values"][
        train_start:train_end
    ].astype(np.float64)

    action_module = load_module(
        ACTION_SCRIPT,
        "causal_action_module",
    )

    total_steps = len(values)
    fold_normalized = {}

    for fold, fit_fraction in FOLDS.items():
        fit_end = int(np.floor(total_steps * fit_fraction))

        fit_values = values[:fit_end]

        mean = fit_values.mean(axis=0)
        std = np.maximum(
            fit_values.std(axis=0),
            EPS,
        )

        fold_normalized[fold] = (values - mean) / std

    rows = []

    print(
        "\n===== PREQUENTIAL OVERRIDE FILTER DIAGNOSIS ====="
    )
    print(
        "Only original train data and prior rolling-origin "
        "predictions are used."
    )
    print(
        "No outer validation or frozen test data are loaded."
    )

    for count, (_, row) in enumerate(
        base.sort_values(["fold", "anchor_index"]).iterrows(),
        start=1,
    ):
        fold = row["fold"]

        if fold not in fold_normalized:
            raise RuntimeError(f"Unknown fold: {fold}")

        evidence = prequential_gains(
            action_module=action_module,
            normalized=fold_normalized[fold],
            anchor=int(row["anchor_index"]),
        )

        predicted = row["predicted_action"]
        filtered = predicted

        # Fixed zero threshold: prequential evidence must show
        # positive gain over Reset before an override is allowed.
        if (
            predicted == "retrieve"
            and evidence["preq_gain_retrieve_vs_reset"] <= 0.0
        ):
            filtered = "reset"

        if (
            predicted == "repair"
            and evidence["preq_gain_repair_vs_reset"] <= 0.0
        ):
            filtered = "reset"

        output = row.to_dict()
        output.update(evidence)
        output["original_action"] = predicted
        output["filtered_action"] = filtered
        output["override_retained"] = bool(
            predicted != "reset"
            and filtered == predicted
        )
        output["override_rejected"] = bool(
            predicted != "reset"
            and filtered == "reset"
        )

        rows.append(output)

        if count % 75 == 0 or count == len(base):
            print(f"[OK] Processed {count}/{len(base)} anchors")

    result = pd.DataFrame(rows)

    summaries = []

    summaries.extend(
        summarize(
            result,
            action_column="original_action",
            model_name="advantage_gate_original",
        )
    )

    summaries.extend(
        summarize(
            result,
            action_column="filtered_action",
            model_name="advantage_gate_plus_prequential_filter",
        )
    )

    summary = pd.DataFrame(summaries).sort_values(
        ["fold", "model"]
    )

    override_cases = result[
        result["original_action"].ne("reset")
    ].copy()

    override_cases["original_gain_vs_reset"] = (
        override_cases["loss_reset"]
        - override_cases.apply(
            lambda row: selected_loss(
                row,
                row["original_action"],
            ),
            axis=1,
        )
    )

    override_cases["filtered_gain_vs_reset"] = (
        override_cases["loss_reset"]
        - override_cases.apply(
            lambda row: selected_loss(
                row,
                row["filtered_action"],
            ),
            axis=1,
        )
    )

    retain_summary = (
        override_cases.groupby(
            ["fold", "original_action", "filtered_action"],
            as_index=False,
        )
        .agg(
            n=("anchor_index", "size"),
            mean_preq_gain_retrieve=(
                "preq_gain_retrieve_vs_reset",
                "mean",
            ),
            mean_preq_gain_repair=(
                "preq_gain_repair_vs_reset",
                "mean",
            ),
            mean_original_gain_vs_reset=(
                "original_gain_vs_reset",
                "mean",
            ),
        )
        .sort_values(
            ["fold", "original_action", "filtered_action"]
        )
    )

    result.to_csv(
        OUT_DIR / "prequential_filter_all_anchors.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "prequential_filter_summary.csv",
        index=False,
    )

    override_cases.to_csv(
        OUT_DIR / "prequential_override_cases.csv",
        index=False,
    )

    retain_summary.to_csv(
        OUT_DIR / "prequential_override_retention.csv",
        index=False,
    )

    print("\n===== PREQUENTIAL FILTER POLICY SUMMARY =====")
    print(summary.to_string(index=False))

    print("\n===== PREQUENTIAL OVERRIDE RETENTION =====")
    print(retain_summary.to_string(index=False))

    print("\n===== OVERRIDE CASES =====")
    print(
        override_cases[
            [
                "fold",
                "anchor_index",
                "timestamp",
                "original_action",
                "filtered_action",
                "oracle_action",
                "preq_gain_retrieve_vs_reset",
                "preq_gain_repair_vs_reset",
                "original_gain_vs_reset",
                "loss_retrieve",
                "loss_repair",
                "loss_reset",
            ]
        ]
        .sort_values(["fold", "anchor_index"])
        .to_string(index=False, max_rows=80)
    )

    print("\n===== INTERPRETATION RULE =====")
    print(
        "- If the prequential filter removes wrong overrides in "
        "folds 1/3 while retaining profitable fold-2 overrides, "
        "repairability must be treated as a causal evidence test."
    )
    print(
        "- This is a diagnostic check, not final model selection. "
        "A positive result must be revalidated in a fresh nested "
        "rolling-origin protocol before any outer evaluation."
    )

    print(
        f"\n[OK] Summary: "
        f"{OUT_DIR / 'prequential_filter_summary.csv'}"
    )
    print(
        f"[OK] Retention: "
        f"{OUT_DIR / 'prequential_override_retention.csv'}"
    )
    print(
        f"[OK] Cases: "
        f"{OUT_DIR / 'prequential_override_cases.csv'}"
    )


if __name__ == "__main__":
    main()
