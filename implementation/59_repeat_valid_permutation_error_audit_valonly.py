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
    / "repeated_permutation_error_valonly"
)

ACTION_ORDER = ["retrieve", "repair", "reset"]
FEATURES = [
    "obs_transport_defect",
    "obs_transport_residual_norm",
]

REPAIR_RANK = 1

SWAP_COUNTS = [0, 1, 2, 3, 4, 5, 6]
N_CORRUPTION_REPEATS = 20
BASE_SEED = 20260725

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "solver": "lbfgs",
    "random_state": BASE_SEED,
}


def laplacian(operator: np.ndarray) -> np.ndarray:
    weights = np.abs(operator).copy()
    np.fill_diagonal(weights, 0.0)
    return np.diag(weights.sum(axis=1)) - weights


def rank_truncate(
    matrix: np.ndarray,
    rank: int,
) -> np.ndarray:
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    return u[:, :rank] @ np.diag(s[:rank]) @ vt[:rank, :]


def mse_loss(
    operator: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> float:
    return float(np.mean(np.square(y_eval - operator @ x_eval)))


def make_swap_permutation(
    candidate_id: int,
    n_nodes: int,
    n_swaps: int,
    repeat_id: int,
) -> np.ndarray:
    if n_swaps < 0 or n_swaps > n_nodes // 2:
        raise ValueError(
            f"Invalid n_swaps={n_swaps} for n_nodes={n_nodes}"
        )

    if n_swaps == 0:
        return np.eye(n_nodes, dtype=np.float64)

    rng = np.random.default_rng(
        BASE_SEED
        + 1000003 * int(repeat_id)
        + 10007 * int(candidate_id)
        + 97 * int(n_swaps)
    )

    indices = rng.permutation(n_nodes)
    permutation = np.arange(n_nodes)

    for swap_index in range(n_swaps):
        left = int(indices[2 * swap_index])
        right = int(indices[2 * swap_index + 1])
        permutation[left], permutation[right] = (
            permutation[right],
            permutation[left],
        )

    matrix = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    matrix[np.arange(n_nodes), permutation] = 1.0

    if not np.allclose(
        matrix.T @ matrix,
        np.eye(n_nodes),
        atol=1e-12,
    ):
        raise RuntimeError("Generated transport is not orthogonal.")

    return matrix


def build_features_and_losses(
    old_estimate: np.ndarray,
    reset_estimate: np.ndarray,
    transport_used: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict[str, float]:
    retrieved = transport_used @ old_estimate @ transport_used.T

    residual = reset_estimate - retrieved

    repaired = retrieved + rank_truncate(
        residual,
        rank=REPAIR_RANK,
    )

    return {
        "obs_transport_defect": float(
            np.linalg.norm(
                laplacian(reset_estimate) @ transport_used
                - transport_used @ laplacian(old_estimate),
                ord="fro",
            )
        ),
        "obs_transport_residual_norm": float(
            np.linalg.norm(residual, ord="fro")
        ),
        "loss_retrieve": mse_loss(retrieved, x_eval, y_eval),
        "loss_repair": mse_loss(repaired, x_eval, y_eval),
        "loss_reset": mse_loss(reset_estimate, x_eval, y_eval),
    }


def build_frame(
    benchmark: pd.DataFrame,
    cache: np.lib.npyio.NpzFile,
    n_swaps: int,
    repeat_id: int,
) -> pd.DataFrame:
    rows = []

    candidate_ids = cache["candidate_id"]
    old_estimates = cache["old_estimate"]
    reset_estimates = cache["reset_estimate"]
    true_transports = cache["transport"]
    x_evals = cache["x_eval"]
    y_evals = cache["y_eval"]

    for index, candidate_id in enumerate(candidate_ids):
        meta = benchmark.iloc[index]

        # Frozen test remains completely unused.
        if meta["split"] not in {"train", "val"}:
            continue

        swap_matrix = make_swap_permutation(
            candidate_id=int(candidate_id),
            n_nodes=true_transports[index].shape[0],
            n_swaps=n_swaps,
            repeat_id=repeat_id,
        )

        transport_used = swap_matrix @ true_transports[index]

        values = build_features_and_losses(
            old_estimate=old_estimates[index],
            reset_estimate=reset_estimates[index],
            transport_used=transport_used,
            x_eval=x_evals[index],
            y_eval=y_evals[index],
        )

        values.update(
            {
                "candidate_id": int(candidate_id),
                "split": meta["split"],
                "frozen_oracle_action": meta["oracle_action"],
                "frozen_oracle_loss": float(meta["oracle_loss"]),
                "n_swaps": n_swaps,
                "repeat_id": repeat_id,
                "node_mismatch_fraction": float(
                    2 * n_swaps / true_transports[index].shape[0]
                ),
            }
        )

        rows.append(values)

    frame = pd.DataFrame(rows)

    loss_matrix = frame[
        ["loss_retrieve", "loss_repair", "loss_reset"]
    ].to_numpy()

    frame["available_oracle_action"] = np.array(
        ACTION_ORDER,
        dtype=object,
    )[np.argmin(loss_matrix, axis=1)]

    frame["available_oracle_loss"] = np.min(
        loss_matrix,
        axis=1,
    )

    return frame


def fit_gate(
    train: pd.DataFrame,
) -> Pipeline:
    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(**MODEL_CONFIG),
            ),
        ]
    )

    model.fit(train[FEATURES], train["frozen_oracle_action"])

    return model


def predict_actions(
    model: Pipeline,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    probabilities = model.predict_proba(frame[FEATURES])

    classes = model.named_steps["classifier"].classes_.tolist()
    order = [classes.index(action) for action in ACTION_ORDER]

    probabilities = probabilities[:, order]

    output = frame.copy()

    output["predicted_action"] = np.array(
        ACTION_ORDER,
        dtype=object,
    )[np.argmax(probabilities, axis=1)]

    for index, action in enumerate(ACTION_ORDER):
        output[f"p_{action}"] = probabilities[:, index]

    loss_column = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    output["chosen_loss"] = np.array(
        [
            output.iloc[row_index][loss_column[action]]
            for row_index, action in enumerate(
                output["predicted_action"]
            )
        ],
        dtype=np.float64,
    )

    output["available_action_regret"] = (
        output["chosen_loss"]
        - output["available_oracle_loss"]
    )

    output["frozen_world_regret"] = (
        output["chosen_loss"]
        - output["frozen_oracle_loss"]
    )

    return output


def summarize(
    prediction: pd.DataFrame,
    gate_mode: str,
) -> dict[str, float | int | str]:
    return {
        "gate_mode": gate_mode,
        "n_swaps": int(prediction["n_swaps"].iloc[0]),
        "repeat_id": int(prediction["repeat_id"].iloc[0]),
        "node_mismatch_fraction": float(
            prediction["node_mismatch_fraction"].iloc[0]
        ),
        "n_val": int(len(prediction)),
        "frozen_oracle_accuracy": float(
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
        "available_oracle_accuracy": float(
            accuracy_score(
                prediction["available_oracle_action"],
                prediction["predicted_action"],
            )
        ),
        "mean_available_action_regret": float(
            prediction["available_action_regret"].mean()
        ),
        "mean_frozen_world_regret": float(
            prediction["frozen_world_regret"].mean()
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


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(f"Missing {BENCHMARK_PATH}")

    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"Missing {CACHE_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(BENCHMARK_PATH).sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    cache = np.load(CACHE_PATH)

    if not np.array_equal(
        benchmark["candidate_id"].to_numpy(dtype=np.int64),
        cache["candidate_id"].astype(np.int64),
    ):
        raise RuntimeError("Benchmark/cache IDs are misaligned.")

    print("\n===== REPEATED VALID-PERMUTATION ERROR AUDIT =====")
    print("Train/validation only. Test is not loaded into the analysis.")
    print(
        f"Repeats per mismatch level: {N_CORRUPTION_REPEATS}"
    )

    rows = []
    prediction_rows = []

    # This gate is trained once on the correct transport representation.
    # It represents a fixed deployment gate facing transport mismatch.
    true_frame_for_fixed_gate = build_frame(
        benchmark=benchmark,
        cache=cache,
        n_swaps=0,
        repeat_id=0,
    )

    fixed_true_gate = fit_gate(
        true_frame_for_fixed_gate[
            true_frame_for_fixed_gate["split"].eq("train")
        ]
    )

    for n_swaps in SWAP_COUNTS:
        for repeat_id in range(N_CORRUPTION_REPEATS):
            frame = build_frame(
                benchmark=benchmark,
                cache=cache,
                n_swaps=n_swaps,
                repeat_id=repeat_id,
            )

            train = frame[frame["split"].eq("train")]
            val = frame[frame["split"].eq("val")]

            # Mode 1: recalibrated upper bound.
            recalibrated_gate = fit_gate(train)
            recalibrated_prediction = predict_actions(
                recalibrated_gate,
                val,
            )

            rows.append(
                summarize(
                    recalibrated_prediction,
                    gate_mode="recalibrated_on_corrupted_transport",
                )
            )

            # Mode 2: fixed true-transport gate.
            fixed_prediction = predict_actions(
                fixed_true_gate,
                val,
            )

            rows.append(
                summarize(
                    fixed_prediction,
                    gate_mode="fixed_true_transport_gate",
                )
            )

            prediction_rows.append(
                recalibrated_prediction.assign(
                    gate_mode="recalibrated_on_corrupted_transport"
                )
            )

            prediction_rows.append(
                fixed_prediction.assign(
                    gate_mode="fixed_true_transport_gate"
                )
            )

        print(f"[OK] completed n_swaps={n_swaps}")

    repeat_summary = pd.DataFrame(rows)

    prediction_frame = pd.concat(
        prediction_rows,
        ignore_index=True,
    )

    aggregate = (
        repeat_summary.groupby(
            [
                "gate_mode",
                "n_swaps",
                "node_mismatch_fraction",
            ],
            as_index=False,
        )
        .agg(
            n_repeats=("repeat_id", "size"),
            balanced_accuracy_mean=(
                "frozen_oracle_balanced_accuracy",
                "mean",
            ),
            balanced_accuracy_std=(
                "frozen_oracle_balanced_accuracy",
                "std",
            ),
            macro_f1_mean=(
                "frozen_oracle_macro_f1",
                "mean",
            ),
            macro_f1_std=(
                "frozen_oracle_macro_f1",
                "std",
            ),
            frozen_world_regret_mean=(
                "mean_frozen_world_regret",
                "mean",
            ),
            frozen_world_regret_std=(
                "mean_frozen_world_regret",
                "std",
            ),
            available_regret_mean=(
                "mean_available_action_regret",
                "mean",
            ),
            available_regret_std=(
                "mean_available_action_regret",
                "std",
            ),
            repair_fraction_mean=(
                "repair_fraction",
                "mean",
            ),
            repair_fraction_std=(
                "repair_fraction",
                "std",
            ),
            retrieve_fraction_mean=(
                "retrieve_fraction",
                "mean",
            ),
            reset_fraction_mean=(
                "reset_fraction",
                "mean",
            ),
        )
    )

    repeat_summary.to_csv(
        OUT_DIR / "repeat_level_validation_metrics.csv",
        index=False,
    )

    aggregate.to_csv(
        OUT_DIR / "aggregate_validation_curve.csv",
        index=False,
    )

    prediction_frame.to_csv(
        OUT_DIR / "repeat_level_validation_predictions.csv",
        index=False,
    )

    print("\n===== AGGREGATE VALIDATION CURVE =====")

    display_columns = [
        "gate_mode",
        "n_swaps",
        "node_mismatch_fraction",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "macro_f1_mean",
        "frozen_world_regret_mean",
        "frozen_world_regret_std",
        "available_regret_mean",
        "repair_fraction_mean",
    ]

    print(
        aggregate[display_columns]
        .sort_values(["gate_mode", "n_swaps"])
        .to_string(index=False)
    )

    print(
        "\n===== INTERPRETATION ====="
        "\n- Recalibrated mode is an optimistic upper bound: "
        "the gate is allowed to refit under each transport quality."
        "\n- Fixed mode measures the degradation of a gate trained "
        "under correct correspondence when correspondence later fails."
        "\n- Mean ± standard deviation across valid permutations "
        "prevents one accidental swap pattern from defining the claim."
        "\n- Do not inspect the frozen test split until the final "
        "gate protocol and reporting table are fixed."
    )

    print(
        "\n[OK] Repeat metrics: "
        f"{OUT_DIR / 'repeat_level_validation_metrics.csv'}"
    )
    print(
        "[OK] Aggregate curve: "
        f"{OUT_DIR / 'aggregate_validation_curve.csv'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'repeat_level_validation_predictions.csv'}"
    )


if __name__ == "__main__":
    main()
