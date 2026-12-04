from __future__ import annotations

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

BENCHMARK_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_benchmark_v1_frozen"
    / "frozen_matched_drift_benchmark.csv"
)

CACHE_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_benchmark_v1_frozen"
    / "replay_cache_v1"
    / "exact_replay_cache.npz"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_benchmark_v1_frozen"
    / "transport_necessity_valonly"
)

ACTION_ORDER = ["retrieve", "repair", "reset"]

REPAIR_RANK = 1

# Corruption does not redraw the benchmark world. It only replaces
# the transport used by the method with a deterministic incorrect
# doubly-stochastic correspondence.
CORRUPTION_LEVELS = [
    ("true_transport", 0.00),
    ("corrupt_025", 0.25),
    ("corrupt_050", 0.50),
    ("corrupt_075", 0.75),
    ("corrupt_100", 1.00),
    ("identity_transport", None),
]

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "solver": "lbfgs",
    "random_state": 20260723,
}


def laplacian(operator: np.ndarray) -> np.ndarray:
    weights = np.abs(operator).copy()
    np.fill_diagonal(weights, 0.0)

    return np.diag(weights.sum(axis=1)) - weights


def rank_truncate(
    matrix: np.ndarray,
    rank: int,
) -> np.ndarray:
    u, s, vt = np.linalg.svd(
        matrix,
        full_matrices=False,
    )

    return (
        u[:, :rank]
        @ np.diag(s[:rank])
        @ vt[:rank, :]
    )


def effective_rank(matrix: np.ndarray) -> float:
    singular_values = np.linalg.svd(
        matrix,
        compute_uv=False,
    )

    singular_values = singular_values[
        singular_values > 1e-12
    ]

    if len(singular_values) == 0:
        return 0.0

    weights = singular_values / singular_values.sum()

    entropy = -float(
        np.sum(weights * np.log(weights + 1e-12))
    )

    return float(np.exp(entropy))


def rank_one_energy_ratio(
    matrix: np.ndarray,
) -> float:
    singular_values = np.linalg.svd(
        matrix,
        compute_uv=False,
    )

    energy = singular_values**2

    if float(energy.sum()) < 1e-12:
        return 1.0

    return float(energy[0] / energy.sum())


def mse_loss(
    operator: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> float:
    return float(
        np.mean(
            np.square(y_eval - operator @ x_eval)
        )
    )


def deterministic_wrong_permutation(
    candidate_id: int,
    n_nodes: int,
) -> np.ndarray:
    """
    Deterministic wrong transport Q_t for each frozen episode.

    It uses only candidate_id, never the hidden regime label or oracle.
    """
    rng = np.random.default_rng(
        7300003 + int(candidate_id)
    )

    perm = rng.permutation(n_nodes)

    if np.array_equal(perm, np.arange(n_nodes)):
        perm = np.roll(perm, 1)

    q = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    q[np.arange(n_nodes), perm] = 1.0

    return q


def build_transport_condition(
    condition_name: str,
    corruption: float | None,
    true_transport: np.ndarray,
    candidate_id: int,
) -> np.ndarray:
    n_nodes = true_transport.shape[0]

    if condition_name == "identity_transport":
        return np.eye(n_nodes, dtype=np.float64)

    if corruption is None:
        raise RuntimeError(
            f"Missing corruption for {condition_name}"
        )

    if corruption == 0.0:
        return true_transport.astype(np.float64)

    wrong_transport = deterministic_wrong_permutation(
        candidate_id=candidate_id,
        n_nodes=n_nodes,
    )

    return (
        (1.0 - corruption) * true_transport
        + corruption * wrong_transport
    )


def action_losses_and_features(
    old_estimate: np.ndarray,
    reset_estimate: np.ndarray,
    transport_used: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict[str, float]:
    retrieved = (
        transport_used
        @ old_estimate
        @ transport_used.T
    )

    residual_estimate = reset_estimate - retrieved

    repaired = retrieved + rank_truncate(
        residual_estimate,
        rank=REPAIR_RANK,
    )

    loss_retrieve = mse_loss(
        retrieved,
        x_eval,
        y_eval,
    )

    loss_repair = mse_loss(
        repaired,
        x_eval,
        y_eval,
    )

    loss_reset = mse_loss(
        reset_estimate,
        x_eval,
        y_eval,
    )

    return {
        "obs_transport_defect": float(
            np.linalg.norm(
                laplacian(reset_estimate)
                @ transport_used
                - transport_used
                @ laplacian(old_estimate),
                ord="fro",
            )
        ),
        "obs_transport_residual_norm": float(
            np.linalg.norm(
                residual_estimate,
                ord="fro",
            )
        ),
        "obs_residual_effective_rank": effective_rank(
            residual_estimate
        ),
        "obs_residual_rank1_energy": rank_one_energy_ratio(
            residual_estimate
        ),
        "transport_identity_distance": float(
            np.linalg.norm(
                transport_used
                - np.eye(transport_used.shape[0]),
                ord="fro",
            )
        ),
        "loss_retrieve_condition": loss_retrieve,
        "loss_repair_condition": loss_repair,
        "loss_reset_condition": loss_reset,
    }


def validate_alignment(
    benchmark: pd.DataFrame,
    cache_ids: np.ndarray,
) -> pd.DataFrame:
    benchmark_sorted = benchmark.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    cache_ids = np.asarray(cache_ids, dtype=np.int64)

    if not np.array_equal(
        benchmark_sorted["candidate_id"].to_numpy(
            dtype=np.int64
        ),
        cache_ids,
    ):
        raise RuntimeError(
            "Replay cache candidate IDs do not align with "
            "frozen benchmark."
        )

    return benchmark_sorted


def build_condition_frame(
    benchmark: pd.DataFrame,
    cache: np.lib.npyio.NpzFile,
    condition_name: str,
    corruption: float | None,
) -> pd.DataFrame:
    rows = []

    ids = cache["candidate_id"]
    old_estimates = cache["old_estimate"]
    reset_estimates = cache["reset_estimate"]
    transports = cache["transport"]
    x_evals = cache["x_eval"]
    y_evals = cache["y_eval"]

    for index, candidate_id in enumerate(ids):
        # The frozen test split is never included in this analysis.
        split = benchmark.iloc[index]["split"]

        if split not in {"train", "val"}:
            continue

        transport_used = build_transport_condition(
            condition_name=condition_name,
            corruption=corruption,
            true_transport=transports[index],
            candidate_id=int(candidate_id),
        )

        row = action_losses_and_features(
            old_estimate=old_estimates[index],
            reset_estimate=reset_estimates[index],
            transport_used=transport_used,
            x_eval=x_evals[index],
            y_eval=y_evals[index],
        )

        row.update(
            {
                "candidate_id": int(candidate_id),
                "split": split,
                "regime_hidden": benchmark.iloc[index][
                    "regime_hidden"
                ],
                "frozen_oracle_action": benchmark.iloc[
                    index
                ]["oracle_action"],
                "frozen_oracle_loss": float(
                    benchmark.iloc[index]["oracle_loss"]
                ),
                "condition": condition_name,
                "corruption_level": (
                    np.nan
                    if corruption is None
                    else float(corruption)
                ),
            }
        )

        rows.append(row)

    frame = pd.DataFrame(rows)

    losses = frame[
        [
            "loss_retrieve_condition",
            "loss_repair_condition",
            "loss_reset_condition",
        ]
    ].to_numpy()

    action_indices = np.argmin(losses, axis=1)

    frame["available_oracle_action"] = np.array(
        ACTION_ORDER,
        dtype=object,
    )[action_indices]

    frame["available_oracle_loss"] = np.min(
        losses,
        axis=1,
    )

    return frame


def train_and_evaluate_gate(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_columns = [
        "obs_transport_defect",
        "obs_transport_residual_norm",
    ]

    train = frame[frame["split"].eq("train")].copy()
    val = frame[frame["split"].eq("val")].copy()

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
        train[feature_columns],
        train["frozen_oracle_action"],
    )

    output_frames = []
    summary_rows = []

    for split_name, split_frame in [
        ("train", train),
        ("val", val),
    ]:
        probabilities = pipeline.predict_proba(
            split_frame[feature_columns]
        )

        class_order = pipeline.named_steps[
            "classifier"
        ].classes_.tolist()

        reorder = [
            class_order.index(action)
            for action in ACTION_ORDER
        ]

        probabilities = probabilities[:, reorder]

        predicted_actions = np.array(
            ACTION_ORDER,
            dtype=object,
        )[np.argmax(probabilities, axis=1)]

        prediction = split_frame.copy()

        prediction["predicted_action"] = predicted_actions

        for action_index, action in enumerate(
            ACTION_ORDER
        ):
            prediction[f"p_{action}"] = probabilities[
                :,
                action_index,
            ]

        action_to_loss_column = {
            "retrieve": "loss_retrieve_condition",
            "repair": "loss_repair_condition",
            "reset": "loss_reset_condition",
        }

        chosen_loss = np.array(
            [
                prediction.iloc[row_index][
                    action_to_loss_column[action]
                ]
                for row_index, action in enumerate(
                    prediction["predicted_action"]
                )
            ],
            dtype=np.float64,
        )

        prediction["chosen_action_loss"] = chosen_loss

        prediction["available_action_regret"] = (
            prediction["chosen_action_loss"]
            - prediction["available_oracle_loss"]
        )

        prediction["frozen_world_regret"] = (
            prediction["chosen_action_loss"]
            - prediction["frozen_oracle_loss"]
        )

        summary_rows.append(
            {
                "condition": str(
                    split_frame["condition"].iloc[0]
                ),
                "corruption_level": float(
                    split_frame["corruption_level"]
                    .dropna()
                    .iloc[0]
                )
                if split_frame["corruption_level"]
                .notna()
                .any()
                else np.nan,
                "split": split_name,
                "n_episodes": int(len(prediction)),
                "frozen_oracle_action_accuracy": float(
                    accuracy_score(
                        prediction["frozen_oracle_action"],
                        prediction["predicted_action"],
                    )
                ),
                "frozen_oracle_balanced_accuracy": float(
                    balanced_accuracy_score(
                        prediction["frozen_oracle_action"],
                        prediction["predicted_action"],
                    )
                ),
                "frozen_oracle_macro_f1": float(
                    f1_score(
                        prediction["frozen_oracle_action"],
                        prediction["predicted_action"],
                        labels=ACTION_ORDER,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "available_action_accuracy": float(
                    accuracy_score(
                        prediction["available_oracle_action"],
                        prediction["predicted_action"],
                    )
                ),
                "mean_available_action_regret": float(
                    prediction["available_action_regret"].mean()
                ),
                "median_available_action_regret": float(
                    prediction[
                        "available_action_regret"
                    ].median()
                ),
                "mean_frozen_world_regret": float(
                    prediction["frozen_world_regret"].mean()
                ),
                "median_frozen_world_regret": float(
                    prediction[
                        "frozen_world_regret"
                    ].median()
                ),
                "retrieve_fraction": float(
                    prediction["predicted_action"]
                    .eq("retrieve")
                    .mean()
                ),
                "repair_fraction": float(
                    prediction["predicted_action"]
                    .eq("repair")
                    .mean()
                ),
                "reset_fraction": float(
                    prediction["predicted_action"]
                    .eq("reset")
                    .mean()
                ),
            }
        )

        output_frames.append(prediction)

    return (
        pd.DataFrame(summary_rows),
        pd.concat(output_frames, ignore_index=True),
    )


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing benchmark: {BENCHMARK_PATH}"
        )

    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Missing exact replay cache: {CACHE_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(BENCHMARK_PATH)

    cache = np.load(CACHE_PATH)

    benchmark = validate_alignment(
        benchmark=benchmark,
        cache_ids=cache["candidate_id"],
    )

    # The test split remains untouched: no model fitting, no predictions,
    # no metrics, and no output rows are produced for test.
    train_val_count = int(
        benchmark["split"].isin(["train", "val"]).sum()
    )

    print("\n===== TRANSPORT NECESSITY AUDIT: TRAIN / VAL ONLY =====")
    print(
        "Frozen test episodes are excluded from every condition."
    )
    print(
        f"Train + validation episodes analyzed: {train_val_count}"
    )

    summaries = []
    prediction_frames = []
    diagnostic_frames = []

    for condition_name, corruption in CORRUPTION_LEVELS:
        condition_frame = build_condition_frame(
            benchmark=benchmark,
            cache=cache,
            condition_name=condition_name,
            corruption=corruption,
        )

        summary, predictions = train_and_evaluate_gate(
            condition_frame
        )

        summaries.append(summary)
        prediction_frames.append(predictions)
        diagnostic_frames.append(condition_frame)

        print(
            f"[OK] completed condition: {condition_name}"
        )

    summary_frame = pd.concat(
        summaries,
        ignore_index=True,
    )

    predictions_frame = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    diagnostics_frame = pd.concat(
        diagnostic_frames,
        ignore_index=True,
    )

    summary_frame.to_csv(
        OUT_DIR / "transport_necessity_summary_train_val.csv",
        index=False,
    )

    predictions_frame.to_csv(
        OUT_DIR / "transport_necessity_predictions_train_val.csv",
        index=False,
    )

    diagnostics_frame.to_csv(
        OUT_DIR / "transport_necessity_diagnostics_train_val.csv",
        index=False,
    )

    print("\n===== VALIDATION SUMMARY =====")

    val_summary = summary_frame[
        summary_frame["split"].eq("val")
    ].copy()

    val_summary = val_summary.sort_values(
        "corruption_level",
        na_position="last",
    )

    display_columns = [
        "condition",
        "corruption_level",
        "n_episodes",
        "frozen_oracle_balanced_accuracy",
        "frozen_oracle_macro_f1",
        "available_action_accuracy",
        "mean_available_action_regret",
        "mean_frozen_world_regret",
        "retrieve_fraction",
        "repair_fraction",
        "reset_fraction",
    ]

    print(
        val_summary[display_columns]
        .to_string(index=False)
    )

    true_row = val_summary[
        val_summary["condition"].eq("true_transport")
    ]

    identity_row = val_summary[
        val_summary["condition"].eq(
            "identity_transport"
        )
    ]

    if len(true_row) != 1 or len(identity_row) != 1:
        raise RuntimeError(
            "Could not locate true/identity validation rows."
        )

    true_balanced = float(
        true_row[
            "frozen_oracle_balanced_accuracy"
        ].iloc[0]
    )

    identity_balanced = float(
        identity_row[
            "frozen_oracle_balanced_accuracy"
        ].iloc[0]
    )

    delta_balanced = true_balanced - identity_balanced

    true_regret = float(
        true_row["mean_frozen_world_regret"].iloc[0]
    )

    identity_regret = float(
        identity_row[
            "mean_frozen_world_regret"
        ].iloc[0]
    )

    print("\n===== TRUE-TRANSPORT VS IDENTITY CONTRAST =====")
    print(
        "Validation balanced-accuracy gain from true transport: "
        f"{delta_balanced:.6f}"
    )
    print(
        "Validation frozen-world-regret increase under identity: "
        f"{identity_regret - true_regret:.6f}"
    )

    print(
        "\n===== INTERPRETATION RULE ====="
        "\n- A large true-vs-identity action-recovery gap means "
        "transport quotient is diagnostically necessary."
        "\n- A monotonic corruption curve supports sensitivity to "
        "transport estimation error."
        "\n- Available regret separates gate error from the loss "
        "caused by using an incorrect transport itself."
        "\n- Frozen-world regret measures the total end-to-end "
        "cost relative to the original true-transport oracle."
    )

    print(
        "\n[OK] Summary: "
        f"{OUT_DIR / 'transport_necessity_summary_train_val.csv'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'transport_necessity_predictions_train_val.csv'}"
    )
    print(
        "[OK] Diagnostics: "
        f"{OUT_DIR / 'transport_necessity_diagnostics_train_val.csv'}"
    )


if __name__ == "__main__":
    main()
