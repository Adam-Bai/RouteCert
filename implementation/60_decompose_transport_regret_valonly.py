from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PREDICTION_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_benchmark_v1_frozen"
    / "repeated_permutation_error_valonly"
    / "repeat_level_validation_predictions.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_benchmark_v1_frozen"
    / "transport_regret_decomposition_valonly"
)

ACTION_TO_LOSS = {
    "retrieve": "loss_retrieve",
    "repair": "loss_repair",
    "reset": "loss_reset",
}

STATIC_POLICIES = [
    "retrieve",
    "repair",
    "reset",
]


def check_required_columns(
    frame: pd.DataFrame,
) -> None:
    required = {
        "candidate_id",
        "gate_mode",
        "n_swaps",
        "repeat_id",
        "node_mismatch_fraction",
        "frozen_oracle_action",
        "frozen_oracle_loss",
        "available_oracle_action",
        "available_oracle_loss",
        "predicted_action",
        "chosen_loss",
        "available_action_regret",
        "frozen_world_regret",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
    }

    missing = required.difference(frame.columns)

    if missing:
        raise RuntimeError(
            f"Missing required columns: {sorted(missing)}"
        )


def add_regret_decomposition(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()

    output["representation_regret"] = (
        output["available_oracle_loss"]
        - output["frozen_oracle_loss"]
    )

    output["selection_regret"] = (
        output["chosen_loss"]
        - output["available_oracle_loss"]
    )

    output["total_regret_recomputed"] = (
        output["representation_regret"]
        + output["selection_regret"]
    )

    output["total_regret_consistency_error"] = np.abs(
        output["total_regret_recomputed"]
        - output["frozen_world_regret"]
    )

    for action, loss_column in ACTION_TO_LOSS.items():
        output[f"always_{action}_regret"] = (
            output[loss_column]
            - output["frozen_oracle_loss"]
        )

        output[f"always_{action}_available_regret"] = (
            output[loss_column]
            - output["available_oracle_loss"]
        )

    return output


def aggregate(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    group_columns = [
        "gate_mode",
        "n_swaps",
        "node_mismatch_fraction",
    ]

    return (
        frame.groupby(group_columns, as_index=False)
        .agg(
            n_repeat_rows=("repeat_id", "size"),
            n_episode_rows=("candidate_id", "size"),
            representation_regret_mean=(
                "representation_regret",
                "mean",
            ),
            representation_regret_std=(
                "representation_regret",
                "std",
            ),
            selection_regret_mean=(
                "selection_regret",
                "mean",
            ),
            selection_regret_std=(
                "selection_regret",
                "std",
            ),
            total_regret_mean=(
                "frozen_world_regret",
                "mean",
            ),
            total_regret_std=(
                "frozen_world_regret",
                "std",
            ),
            always_retrieve_regret_mean=(
                "always_retrieve_regret",
                "mean",
            ),
            always_repair_regret_mean=(
                "always_repair_regret",
                "mean",
            ),
            always_reset_regret_mean=(
                "always_reset_regret",
                "mean",
            ),
            repair_choice_fraction=(
                "predicted_action",
                lambda x: float((x == "repair").mean()),
            ),
            reset_choice_fraction=(
                "predicted_action",
                lambda x: float((x == "reset").mean()),
            ),
            retrieve_choice_fraction=(
                "predicted_action",
                lambda x: float((x == "retrieve").mean()),
            ),
            consistency_error_max=(
                "total_regret_consistency_error",
                "max",
            ),
        )
    )


def aggregate_by_regime(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    if "regime_hidden" not in frame.columns:
        return pd.DataFrame()

    return (
        frame.groupby(
            [
                "gate_mode",
                "n_swaps",
                "node_mismatch_fraction",
                "regime_hidden",
            ],
            as_index=False,
        )
        .agg(
            n_rows=("candidate_id", "size"),
            representation_regret_mean=(
                "representation_regret",
                "mean",
            ),
            selection_regret_mean=(
                "selection_regret",
                "mean",
            ),
            total_regret_mean=(
                "frozen_world_regret",
                "mean",
            ),
            always_retrieve_regret_mean=(
                "always_retrieve_regret",
                "mean",
            ),
            always_repair_regret_mean=(
                "always_repair_regret",
                "mean",
            ),
            always_reset_regret_mean=(
                "always_reset_regret",
                "mean",
            ),
            retrieve_choice_fraction=(
                "predicted_action",
                lambda x: float((x == "retrieve").mean()),
            ),
            repair_choice_fraction=(
                "predicted_action",
                lambda x: float((x == "repair").mean()),
            ),
            reset_choice_fraction=(
                "predicted_action",
                lambda x: float((x == "reset").mean()),
            ),
        )
    )


def main() -> None:
    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {PREDICTION_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(PREDICTION_PATH)

    check_required_columns(frame)

    frame = add_regret_decomposition(frame)

    max_error = float(
        frame["total_regret_consistency_error"].max()
    )

    if max_error > 1e-10:
        raise RuntimeError(
            "Regret decomposition is inconsistent. "
            f"max error = {max_error:.12e}"
        )

    aggregate_frame = aggregate(frame)

    regime_frame = aggregate_by_regime(frame)

    frame.to_csv(
        OUT_DIR / "episode_level_regret_decomposition.csv",
        index=False,
    )

    aggregate_frame.to_csv(
        OUT_DIR / "aggregate_regret_decomposition.csv",
        index=False,
    )

    if len(regime_frame):
        regime_frame.to_csv(
            OUT_DIR / "regime_level_regret_decomposition.csv",
            index=False,
        )

    print("\n===== TRANSPORT REGRET DECOMPOSITION: VALIDATION ONLY =====")
    print(
        "This audit uses already-produced validation predictions. "
        "No model is fitted and no test data is read."
    )

    print(
        "\n===== AGGREGATE DECOMPOSITION ====="
    )

    display_columns = [
        "gate_mode",
        "n_swaps",
        "node_mismatch_fraction",
        "representation_regret_mean",
        "selection_regret_mean",
        "total_regret_mean",
        "always_retrieve_regret_mean",
        "always_repair_regret_mean",
        "always_reset_regret_mean",
        "retrieve_choice_fraction",
        "repair_choice_fraction",
        "reset_choice_fraction",
        "consistency_error_max",
    ]

    print(
        aggregate_frame[display_columns]
        .sort_values(["gate_mode", "n_swaps"])
        .to_string(index=False)
    )

    if len(regime_frame):
        print(
            "\n===== PER-REGIME DECOMPOSITION "
            "(selected mismatch levels) ====="
        )

        selected = regime_frame[
            regime_frame["n_swaps"].isin([0, 1, 3, 6])
        ]

        print(
            selected.sort_values(
                ["gate_mode", "n_swaps", "regime_hidden"]
            ).to_string(index=False)
        )

    print(
        "\n===== INTERPRETATION ====="
        "\n- Representation regret: damage caused by transport "
        "quality even under the best currently available action."
        "\n- Selection regret: extra damage caused by the gate "
        "choosing a suboptimal action under that transport."
        "\n- Compare the learned gate to Always Reset. If high "
        "mismatch causes the gate to approach Always Reset, a "
        "fall in total regret can coexist with collapse of frozen "
        "action-label accuracy."
        "\n- This separates an action-identifiability horizon from "
        "an end-to-end risk horizon."
    )

    print(
        "\n[OK] Episode decomposition: "
        f"{OUT_DIR / 'episode_level_regret_decomposition.csv'}"
    )

    print(
        "[OK] Aggregate decomposition: "
        f"{OUT_DIR / 'aggregate_regret_decomposition.csv'}"
    )

    if len(regime_frame):
        print(
            "[OK] Regime decomposition: "
            f"{OUT_DIR / 'regime_level_regret_decomposition.csv'}"
        )


if __name__ == "__main__":
    main()
