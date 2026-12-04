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
    / "valid_permutation_transport_error_valonly"
)

ACTION_ORDER = ["retrieve", "repair", "reset"]
REPAIR_RANK = 1
SEED = 20260724

# For N=12, k disjoint swaps correspond to a node mismatch rate 2k / 12.
SWAP_COUNTS = [0, 1, 2, 3, 4, 5, 6]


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


def deterministic_swap_permutation(
    candidate_id: int,
    n_nodes: int,
    n_swaps: int,
) -> np.ndarray:
    """
    Create a valid permutation matrix formed by n_swaps disjoint transpositions.

    It depends only on candidate_id and n_swaps, never on hidden regime,
    oracle action, loss, or any future information.
    """
    if n_swaps < 0 or n_swaps > n_nodes // 2:
        raise ValueError(
            f"n_swaps={n_swaps} invalid for n_nodes={n_nodes}"
        )

    rng = np.random.default_rng(
        SEED + 100003 * int(candidate_id) + 97 * int(n_swaps)
    )

    indices = rng.permutation(n_nodes)
    perm = np.arange(n_nodes)

    for swap_index in range(n_swaps):
        i = int(indices[2 * swap_index])
        j = int(indices[2 * swap_index + 1])
        perm[i], perm[j] = perm[j], perm[i]

    swap_matrix = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    swap_matrix[np.arange(n_nodes), perm] = 1.0

    if not np.allclose(
        swap_matrix.T @ swap_matrix,
        np.eye(n_nodes),
        atol=1e-12,
    ):
        raise RuntimeError("Constructed swap matrix is not orthogonal.")

    return swap_matrix


def action_losses_and_features(
    old_estimate: np.ndarray,
    reset_estimate: np.ndarray,
    transport_used: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict[str, float]:
    retrieved = transport_used @ old_estimate @ transport_used.T

    residual_estimate = reset_estimate - retrieved

    repaired = retrieved + rank_truncate(
        residual_estimate,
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
            np.linalg.norm(residual_estimate, ord="fro")
        ),
        "loss_retrieve": mse_loss(retrieved, x_eval, y_eval),
        "loss_repair": mse_loss(repaired, x_eval, y_eval),
        "loss_reset": mse_loss(reset_estimate, x_eval, y_eval),
    }


def build_condition_frame(
    benchmark: pd.DataFrame,
    cache: np.lib.npyio.NpzFile,
    n_swaps: int,
) -> pd.DataFrame:
    rows = []

    ids = cache["candidate_id"]
    old_estimates = cache["old_estimate"]
    reset_estimates = cache["reset_estimate"]
    true_transports = cache["transport"]
    x_evals = cache["x_eval"]
    y_evals = cache["y_eval"]

    for index, candidate_id in enumerate(ids):
        row_meta = benchmark.iloc[index]

        # Test split is intentionally excluded.
        if row_meta["split"] not in {"train", "val"}:
            continue

        swap_matrix = deterministic_swap_permutation(
            candidate_id=int(candidate_id),
            n_nodes=true_transports[index].shape[0],
            n_swaps=n_swaps,
        )

        # Still an exact orthogonal permutation transport.
        transport_used = swap_matrix @ true_transports[index]

        values = action_losses_and_features(
            old_estimate=old_estimates[index],
            reset_estimate=reset_estimates[index],
            transport_used=transport_used,
            x_eval=x_evals[index],
            y_eval=y_evals[index],
        )

        values.update(
            {
                "candidate_id": int(candidate_id),
                "split": row_meta["split"],
                "regime_hidden": row_meta["regime_hidden"],
                "frozen_oracle_action": row_meta["oracle_action"],
                "frozen_oracle_loss": float(row_meta["oracle_loss"]),
                "n_swaps": int(n_swaps),
                "node_mismatch_fraction": float(
                    2 * n_swaps / true_transports[index].shape[0]
                ),
            }
        )

        rows.append(values)

    frame = pd.DataFrame(rows)

    loss_columns = ["loss_retrieve", "loss_repair", "loss_reset"]
    loss_matrix = frame[loss_columns].to_numpy()

    frame["available_oracle_action"] = np.array(
        ACTION_ORDER,
        dtype=object,
    )[np.argmin(loss_matrix, axis=1)]

    frame["available_oracle_loss"] = np.min(loss_matrix, axis=1)

    return frame


def fit_gate_and_evaluate(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [
        "obs_transport_defect",
        "obs_transport_residual_norm",
    ]

    train = frame[frame["split"].eq("train")].copy()
    val = frame[frame["split"].eq("val")].copy()

    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    solver="lbfgs",
                    random_state=SEED,
                ),
            ),
        ]
    )

    model.fit(train[features], train["frozen_oracle_action"])

    summaries = []
    prediction_frames = []

    loss_column_for_action = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    for split_name, split_frame in [("train", train), ("val", val)]:
        probabilities = model.predict_proba(split_frame[features])

        classes = model.named_steps["classifier"].classes_.tolist()
        order = [classes.index(action) for action in ACTION_ORDER]
        probabilities = probabilities[:, order]

        predicted = np.array(ACTION_ORDER, dtype=object)[
            np.argmax(probabilities, axis=1)
        ]

        pred = split_frame.copy()
        pred["predicted_action"] = predicted

        for j, action in enumerate(ACTION_ORDER):
            pred[f"p_{action}"] = probabilities[:, j]

        pred["chosen_loss"] = np.array(
            [
                pred.iloc[i][loss_column_for_action[action]]
                for i, action in enumerate(pred["predicted_action"])
            ],
            dtype=np.float64,
        )

        pred["available_action_regret"] = (
            pred["chosen_loss"] - pred["available_oracle_loss"]
        )

        pred["frozen_world_regret"] = (
            pred["chosen_loss"] - pred["frozen_oracle_loss"]
        )

        summaries.append(
            {
                "n_swaps": int(pred["n_swaps"].iloc[0]),
                "node_mismatch_fraction": float(
                    pred["node_mismatch_fraction"].iloc[0]
                ),
                "split": split_name,
                "n_episodes": int(len(pred)),
                "frozen_oracle_accuracy": float(
                    accuracy_score(
                        pred["frozen_oracle_action"],
                        pred["predicted_action"],
                    )
                ),
                "frozen_oracle_balanced_accuracy": float(
                    balanced_accuracy_score(
                        pred["frozen_oracle_action"],
                        pred["predicted_action"],
                    )
                ),
                "frozen_oracle_macro_f1": float(
                    f1_score(
                        pred["frozen_oracle_action"],
                        pred["predicted_action"],
                        labels=ACTION_ORDER,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "available_oracle_accuracy": float(
                    accuracy_score(
                        pred["available_oracle_action"],
                        pred["predicted_action"],
                    )
                ),
                "mean_available_action_regret": float(
                    pred["available_action_regret"].mean()
                ),
                "mean_frozen_world_regret": float(
                    pred["frozen_world_regret"].mean()
                ),
                "retrieve_fraction": float(
                    pred["predicted_action"].eq("retrieve").mean()
                ),
                "repair_fraction": float(
                    pred["predicted_action"].eq("repair").mean()
                ),
                "reset_fraction": float(
                    pred["predicted_action"].eq("reset").mean()
                ),
            }
        )

        prediction_frames.append(pred)

    return (
        pd.DataFrame(summaries),
        pd.concat(prediction_frames, ignore_index=True),
    )


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(f"Missing: {BENCHMARK_PATH}")

    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"Missing: {CACHE_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(BENCHMARK_PATH).sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    cache = np.load(CACHE_PATH)

    if not np.array_equal(
        benchmark["candidate_id"].to_numpy(dtype=np.int64),
        cache["candidate_id"].astype(np.int64),
    ):
        raise RuntimeError("Benchmark/cache candidate IDs misaligned.")

    print("\n===== VALID PERMUTATION TRANSPORT ERROR AUDIT =====")
    print("Train and validation only. Frozen test is untouched.")
    print("Every corrupted transport remains an orthogonal permutation.")

    summaries = []
    predictions = []
    diagnostics = []

    for n_swaps in SWAP_COUNTS:
        frame = build_condition_frame(
            benchmark=benchmark,
            cache=cache,
            n_swaps=n_swaps,
        )

        summary, pred = fit_gate_and_evaluate(frame)

        summaries.append(summary)
        predictions.append(pred)
        diagnostics.append(frame)

        print(
            f"[OK] n_swaps={n_swaps}, "
            f"mismatch_fraction={2 * n_swaps / 12:.3f}"
        )

    summary_frame = pd.concat(summaries, ignore_index=True)
    prediction_frame = pd.concat(predictions, ignore_index=True)
    diagnostic_frame = pd.concat(diagnostics, ignore_index=True)

    summary_frame.to_csv(
        OUT_DIR / "permutation_error_summary_train_val.csv",
        index=False,
    )

    prediction_frame.to_csv(
        OUT_DIR / "permutation_error_predictions_train_val.csv",
        index=False,
    )

    diagnostic_frame.to_csv(
        OUT_DIR / "permutation_error_diagnostics_train_val.csv",
        index=False,
    )

    val = summary_frame[summary_frame["split"].eq("val")].copy()
    val = val.sort_values("n_swaps")

    print("\n===== VALIDATION CURVE =====")
    print(
        val[
            [
                "n_swaps",
                "node_mismatch_fraction",
                "frozen_oracle_balanced_accuracy",
                "frozen_oracle_macro_f1",
                "available_oracle_accuracy",
                "mean_available_action_regret",
                "mean_frozen_world_regret",
                "retrieve_fraction",
                "repair_fraction",
                "reset_fraction",
            ]
        ].to_string(index=False)
    )

    print(
        "\n===== INTERPRETATION ====="
        "\n- This is a valid hard-correspondence error curve: each "
        "transport remains a permutation matrix."
        "\n- Compare n_swaps=0 against larger swap counts."
        "\n- Repair collapse under increasing swap count would show "
        "that partial reuse requires correspondence fidelity."
        "\n- A large regret increase confirms that the effect is not "
        "only a classifier-feature artifact."
    )

    print(
        "\n[OK] Summary: "
        f"{OUT_DIR / 'permutation_error_summary_train_val.csv'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'permutation_error_predictions_train_val.csv'}"
    )
    print(
        "[OK] Diagnostics: "
        f"{OUT_DIR / 'permutation_error_diagnostics_train_val.csv'}"
    )


if __name__ == "__main__":
    main()
