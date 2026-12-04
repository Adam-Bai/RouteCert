from __future__ import annotations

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

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "rpr_action_landscape_valonly_v2_causal"
)

# ------------------------------------------------------------
# Frozen exploratory audit protocol.
# The test split is not used, loaded as an evaluation target,
# or written to any output.
# ------------------------------------------------------------
HORIZON = 3                  # 15 minutes
OLDER_HISTORY_STEPS = 576    # 48 hours of older relational history
LOCAL_STEPS = 48             # 4 hours of fresh local evidence
ANCHOR_STRIDE = 12           # one audit every hour
RIDGE = 10.0
REPAIR_RANK = 1
REPAIR_LAMBDA = 0.25
REPAIR_STEP = 0.03
REPAIR_ITERS = 60
CORRELATION_WINDOW = 288     # 24 hours
GRAPH_COMPARE_LAG = 12       # compare current graph to one hour ago
TOP_K = 8
EPS = 1e-8

ACTIONS = ["retrieve", "repair", "reset"]


def ridge_operator(
    x: np.ndarray,
    y: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """
    Fit Y ~= A X, where x and y have shape [n_samples, n_sensors].
    """
    x_t = x.T
    y_t = y.T
    dimension = x_t.shape[0]

    gram = x_t @ x_t.T
    rhs = y_t @ x_t.T

    return np.linalg.solve(
        gram + ridge * np.eye(dimension),
        rhs.T,
    ).T


def rank_truncate(
    matrix: np.ndarray,
    rank: int,
) -> np.ndarray:
    left, singular, right_t = np.linalg.svd(
        matrix,
        full_matrices=False,
    )

    rank = min(rank, len(singular))

    return (
        left[:, :rank]
        * singular[:rank]
    ) @ right_t[:rank, :]


def low_rank_repair(
    retrieve: np.ndarray,
    x_local: np.ndarray,
    y_local: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Stable projected-gradient rank-1 repair:

      min_{rank(Delta)<=r}
      ||Y - (A_R + Delta)X||_F^2 / n
      + lambda ||Delta||_F^2.

    The step size is derived from the local design matrix and
    backtracking enforces monotone objective decrease.
    """
    x_t = x_local.T
    y_t = y_local.T
    n_local = x_t.shape[1]

    residual_target = y_t - retrieve @ x_t
    delta = np.zeros_like(retrieve)

    gram = x_t @ x_t.T / max(n_local, 1)

    spectral_norm = float(
        np.linalg.norm(gram, ord=2)
    )

    lipschitz = 2.0 * (
        spectral_norm + REPAIR_LAMBDA
    )

    step = 0.90 / max(lipschitz, EPS)

    def objective(candidate: np.ndarray) -> float:
        reconstruction = residual_target - candidate @ x_t

        return float(
            np.linalg.norm(
                reconstruction,
                ord="fro",
            ) ** 2
            / max(n_local, 1)
            + REPAIR_LAMBDA
            * np.linalg.norm(candidate, ord="fro") ** 2
        )

    current_objective = objective(delta)
    converged = False
    accepted_steps = 0

    for _ in range(REPAIR_ITERS):
        prediction_residual = delta @ x_t - residual_target

        gradient = (
            2.0
            * (prediction_residual @ x_t.T)
            / max(n_local, 1)
            + 2.0 * REPAIR_LAMBDA * delta
        )

        candidate_step = step
        accepted = False

        for _backtrack in range(20):
            candidate = delta - candidate_step * gradient
            candidate = rank_truncate(
                candidate,
                REPAIR_RANK,
            )

            candidate_objective = objective(candidate)

            if (
                np.isfinite(candidate_objective)
                and candidate_objective
                <= current_objective + 1e-12
            ):
                accepted = True
                break

            candidate_step *= 0.5

        if not accepted:
            converged = True
            break

        relative_change = (
            np.linalg.norm(
                candidate - delta,
                ord="fro",
            )
            / (
                np.linalg.norm(delta, ord="fro")
                + EPS
            )
        )

        delta = candidate
        current_objective = candidate_objective
        step = min(
            candidate_step * 1.05,
            0.90 / max(lipschitz, EPS),
        )
        accepted_steps += 1

        if relative_change < 1e-6:
            converged = True
            break

    if not np.all(np.isfinite(delta)):
        raise RuntimeError(
            "Repair produced non-finite residual values."
        )

    repair = retrieve + delta

    if not np.all(np.isfinite(repair)):
        raise RuntimeError(
            "Repair operator contains non-finite values."
        )

    return repair, {
        "repair_delta_norm": float(
            np.linalg.norm(delta, ord="fro")
        ),
        "repair_objective": float(current_objective),
        "repair_step_final": float(step),
        "repair_lipschitz": float(lipschitz),
        "repair_accepted_steps": float(accepted_steps),
        "repair_converged": float(converged),
    }


def topk_correlation_graph(
    values: np.ndarray,
) -> np.ndarray:
    """
    values: [time, sensors], already standardized using train-only
    statistics. Uses only its supplied past window.
    """
    correlation = np.corrcoef(values.T)
    correlation = np.nan_to_num(
        correlation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    adjacency = np.abs(correlation)
    np.fill_diagonal(adjacency, 0.0)

    n_sensors = adjacency.shape[0]
    output = np.zeros_like(adjacency)

    indices = np.argpartition(
        adjacency,
        kth=n_sensors - TOP_K,
        axis=1,
    )[:, -TOP_K:]

    rows = np.arange(n_sensors)[:, None]
    output[rows, indices] = adjacency[rows, indices]

    output = np.maximum(output, output.T)
    np.fill_diagonal(output, 0.0)

    return output


def normalized_laplacian(
    adjacency: np.ndarray,
) -> np.ndarray:
    degree = adjacency.sum(axis=1)
    inverse_sqrt = 1.0 / np.sqrt(degree + EPS)

    return (
        np.eye(adjacency.shape[0])
        - inverse_sqrt[:, None]
        * adjacency
        * inverse_sqrt[None, :]
    )


def action_loss(
    operator: np.ndarray,
    x_current: np.ndarray,
    y_future: np.ndarray,
) -> float:
    prediction = operator @ x_current
    return float(np.mean((prediction - y_future) ** 2))


def make_pair_block(
    values: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For pair index s:
      X_s = speed[s]
      Y_s = speed[s + HORIZON].
    """
    x = values[start:end]
    y = values[start + HORIZON:end + HORIZON]

    if len(x) != len(y):
        raise RuntimeError("Pair block alignment failed.")

    return x, y


def summarize_oracle_frame(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for action in ACTIONS:
        subset = frame[frame["oracle_action"].eq(action)]

        rows.append(
            {
                "oracle_action": action,
                "n_anchors": int(len(subset)),
                "fraction": float(len(subset) / len(frame)),
                "mean_loss_retrieve": float(
                    subset["loss_retrieve"].mean()
                ) if len(subset) else np.nan,
                "mean_loss_repair": float(
                    subset["loss_repair"].mean()
                ) if len(subset) else np.nan,
                "mean_loss_reset": float(
                    subset["loss_reset"].mean()
                ) if len(subset) else np.nan,
                "mean_raw_signal_drift": float(
                    subset["raw_signal_drift"].mean()
                ) if len(subset) else np.nan,
                "mean_dynamic_graph_drift": float(
                    subset["dynamic_graph_drift"].mean()
                ) if len(subset) else np.nan,
                "mean_repair_delta_norm": float(
                    subset["repair_delta_norm"].mean()
                ) if len(subset) else np.nan,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    if not CONTRACT_PATH.exists():
        raise FileNotFoundError(
            f"Missing raw contract: {CONTRACT_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing metadata: {METADATA_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    split = metadata["split_boundaries"]
    val_start = int(split["val_start"])
    val_end = int(split["val_end"])

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    values = contract["values"].astype(np.float64)
    timestamps = pd.to_datetime(
        contract["timestamps"].astype(np.int64)
    )
    sensor_ids = contract["sensor_ids"].astype(str)

    n_steps, n_sensors = values.shape

    # Train-only normalization. No val/test information is used.
    train_values = values[
        int(split["train_start"]):int(split["train_end"])
    ]

    train_mean = train_values.mean(axis=0)
    train_std = train_values.std(axis=0)
    train_std = np.maximum(train_std, EPS)

    normalized = (values - train_mean) / train_std

    first_anchor = (
        val_start
        + OLDER_HISTORY_STEPS
        + LOCAL_STEPS
    )
    last_anchor = val_end - HORIZON - 1

    anchors = np.arange(
        first_anchor,
        last_anchor + 1,
        ANCHOR_STRIDE,
        dtype=int,
    )

    if len(anchors) < 30:
        raise RuntimeError(
            "Too few validation anchors for the fixed protocol."
        )

    rows = []

    print("\n===== METR-LA R/P/Z ACTION-LANDSCAPE AUDIT =====")
    print(
        "Validation-only exploratory audit. "
        "No test anchors are evaluated."
    )
    print(
        f"Sensors: {n_sensors}"
        f"\nValidation anchors: {len(anchors)}"
        f"\nHorizon: {HORIZON} steps"
        f"\nOlder history: {OLDER_HISTORY_STEPS} steps"
        f"\nLocal reconstruction: {LOCAL_STEPS} steps"
        f"\nRepair rank: {REPAIR_RANK}"
    )

    for count, anchor in enumerate(anchors, start=1):
        # Causal pairing rule:
        # every local training target must be strictly before anchor.
        # For Y_s = X_{s + HORIZON}, require s + HORIZON < anchor.
        local_end = anchor - HORIZON
        local_start = local_end - LOCAL_STEPS

        older_end = local_start
        older_start = older_end - OLDER_HISTORY_STEPS

        if local_end + HORIZON > anchor:
            raise RuntimeError(
                "Causal local-pair constraint violated."
            )

        old_x, old_y = make_pair_block(
            normalized,
            older_start,
            older_end,
        )

        local_x, local_y = make_pair_block(
            normalized,
            local_start,
            local_end,
        )

        retrieve = ridge_operator(
            old_x,
            old_y,
            RIDGE,
        )

        reset = ridge_operator(
            local_x,
            local_y,
            RIDGE,
        )

        repair, repair_info = low_rank_repair(
            retrieve=retrieve,
            x_local=local_x,
            y_local=local_y,
        )

        x_current = normalized[anchor]
        y_future = normalized[anchor + HORIZON]

        loss_retrieve = action_loss(
            retrieve,
            x_current,
            y_future,
        )
        loss_repair = action_loss(
            repair,
            x_current,
            y_future,
        )
        loss_reset = action_loss(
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
            np.array(list(losses.values()))
        )

        graph_now = topk_correlation_graph(
            normalized[
                anchor - CORRELATION_WINDOW:anchor
            ]
        )

        graph_prev = topk_correlation_graph(
            normalized[
                anchor
                - GRAPH_COMPARE_LAG
                - CORRELATION_WINDOW:
                anchor - GRAPH_COMPARE_LAG
            ]
        )

        lap_now = normalized_laplacian(graph_now)
        lap_prev = normalized_laplacian(graph_prev)

        raw_signal_drift = float(
            np.mean(
                np.abs(
                    normalized[anchor]
                    - normalized[
                        anchor - GRAPH_COMPARE_LAG
                    ]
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

        rows.append(
            {
                "anchor_index": int(anchor),
                "timestamp": str(timestamps[anchor]),
                "loss_retrieve": loss_retrieve,
                "loss_repair": loss_repair,
                "loss_reset": loss_reset,
                "oracle_action": oracle_action,
                "oracle_loss": float(losses[oracle_action]),
                "oracle_margin": float(
                    ordered_losses[1] - ordered_losses[0]
                ),
                "raw_signal_drift": raw_signal_drift,
                "dynamic_graph_drift": dynamic_graph_drift,
                "identity_transport_defect": (
                    identity_transport_defect
                ),
                "repair_delta_norm": (
                    repair_info["repair_delta_norm"]
                ),
                "repair_objective": (
                    repair_info["repair_objective"]
                ),
            }
        )

        if count % 25 == 0 or count == len(anchors):
            print(
                f"[OK] processed {count}/{len(anchors)} anchors"
            )

    audit = pd.DataFrame(rows)

    static_regret = pd.DataFrame(
        {
            "policy": [
                "always_retrieve",
                "always_repair",
                "always_reset",
            ],
            "mean_oracle_regret": [
                float(
                    (
                        audit["loss_retrieve"]
                        - audit["oracle_loss"]
                    ).mean()
                ),
                float(
                    (
                        audit["loss_repair"]
                        - audit["oracle_loss"]
                    ).mean()
                ),
                float(
                    (
                        audit["loss_reset"]
                        - audit["oracle_loss"]
                    ).mean()
                ),
            ],
            "median_oracle_regret": [
                float(
                    np.median(
                        audit["loss_retrieve"]
                        - audit["oracle_loss"]
                    )
                ),
                float(
                    np.median(
                        audit["loss_repair"]
                        - audit["oracle_loss"]
                    )
                ),
                float(
                    np.median(
                        audit["loss_reset"]
                        - audit["oracle_loss"]
                    )
                ),
            ],
        }
    )

    oracle_summary = summarize_oracle_frame(audit)

    raw_overlap = (
        audit.groupby("oracle_action")[
            "raw_signal_drift"
        ]
        .agg(
            [
                "mean",
                "std",
                lambda x: x.quantile(0.10),
                lambda x: x.quantile(0.50),
                lambda x: x.quantile(0.90),
            ]
        )
        .reset_index()
    )

    raw_overlap.columns = [
        "oracle_action",
        "raw_drift_mean",
        "raw_drift_std",
        "raw_drift_q10",
        "raw_drift_q50",
        "raw_drift_q90",
    ]

    graph_overlap = (
        audit.groupby("oracle_action")[
            "dynamic_graph_drift"
        ]
        .agg(
            [
                "mean",
                "std",
                lambda x: x.quantile(0.10),
                lambda x: x.quantile(0.50),
                lambda x: x.quantile(0.90),
            ]
        )
        .reset_index()
    )

    graph_overlap.columns = [
        "oracle_action",
        "graph_drift_mean",
        "graph_drift_std",
        "graph_drift_q10",
        "graph_drift_q50",
        "graph_drift_q90",
    ]

    correlations = pd.DataFrame(
        {
            "quantity": [
                "raw_signal_drift_vs_oracle_loss",
                "dynamic_graph_drift_vs_oracle_loss",
                "repair_delta_norm_vs_oracle_margin",
            ],
            "spearman_correlation": [
                float(
                    audit["raw_signal_drift"].corr(
                        audit["oracle_loss"],
                        method="spearman",
                    )
                ),
                float(
                    audit["dynamic_graph_drift"].corr(
                        audit["oracle_loss"],
                        method="spearman",
                    )
                ),
                float(
                    audit["repair_delta_norm"].corr(
                        audit["oracle_margin"],
                        method="spearman",
                    )
                ),
            ],
        }
    )

    audit.to_csv(
        OUT_DIR / "val_action_landscape_anchors.csv",
        index=False,
    )

    static_regret.to_csv(
        OUT_DIR / "val_static_policy_regret.csv",
        index=False,
    )

    oracle_summary.to_csv(
        OUT_DIR / "val_oracle_action_summary.csv",
        index=False,
    )

    raw_overlap.to_csv(
        OUT_DIR / "val_raw_drift_overlap.csv",
        index=False,
    )

    graph_overlap.to_csv(
        OUT_DIR / "val_dynamic_graph_drift_overlap.csv",
        index=False,
    )

    correlations.to_csv(
        OUT_DIR / "val_diagnostic_correlations.csv",
        index=False,
    )

    protocol = {
        "split_used": "validation_only",
        "test_usage": "None",
        "horizon_steps": HORIZON,
        "older_history_steps": OLDER_HISTORY_STEPS,
        "local_steps": LOCAL_STEPS,
        "anchor_stride": ANCHOR_STRIDE,
        "ridge": RIDGE,
        "repair_rank": REPAIR_RANK,
        "repair_lambda": REPAIR_LAMBDA,
        "repair_step": REPAIR_STEP,
        "repair_iterations": REPAIR_ITERS,
        "graph_window": CORRELATION_WINDOW,
        "graph_compare_lag": GRAPH_COMPARE_LAG,
        "transport": (
            "Identity-anchored transport because METR-LA "
            "sensor identities are fixed."
        ),
        "causal_pairing_rule": (
            "For every training pair X_s -> Y_s = X_{s+HORIZON}, "
            "the target index s+HORIZON is strictly before anchor."
        ),
        "interpretation_limit": (
            "This is an action-landscape audit, not final "
            "traffic forecasting performance and not evidence "
            "for non-identity transport."
        ),
    }

    (
        OUT_DIR / "val_action_landscape_protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== ORACLE ACTION DISTRIBUTION =====")
    print(
        audit["oracle_action"]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
        .rename_axis("action")
        .reset_index(name="n_anchors")
        .assign(
            fraction=lambda df: (
                df["n_anchors"] / len(audit)
            )
        )
        .to_string(index=False)
    )

    print("\n===== STATIC POLICY REGRET =====")
    print(static_regret.to_string(index=False))

    print("\n===== ACTION-LOSS MATRIX BY ORACLE =====")
    print(oracle_summary.to_string(index=False))

    print("\n===== RAW SIGNAL-DRIFT OVERLAP =====")
    print(raw_overlap.to_string(index=False))

    print("\n===== DYNAMIC-GRAPH-DRIFT OVERLAP =====")
    print(graph_overlap.to_string(index=False))

    print("\n===== DIAGNOSTIC CORRELATIONS =====")
    print(correlations.to_string(index=False))

    print("\n===== REAL-WORLD REPORTING RULE =====")
    print(
        "- Proceed to a learned traffic gate only if at least two "
        "actions have nontrivial oracle support and no fixed policy "
        "dominates the validation action landscape."
    )
    print(
        "- If Repair is rare or absent, do not force a three-action "
        "claim in traffic; report traffic as a Retrieve-vs-Reset "
        "external validation and retain Repair for domains where "
        "it is empirically active."
    )
    print(
        "- The frozen test split remains untouched."
    )

    print(
        "\n[OK] Anchor audit: "
        f"{OUT_DIR / 'val_action_landscape_anchors.csv'}"
    )
    print(
        "[OK] Static regret: "
        f"{OUT_DIR / 'val_static_policy_regret.csv'}"
    )
    print(
        "[OK] Oracle summary: "
        f"{OUT_DIR / 'val_oracle_action_summary.csv'}"
    )


if __name__ == "__main__":
    main()
