from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_semireal_tqr3_belief_benchmark_v3_trajectoryclean"
)

ARRAY_PATH = BENCHMARK_DIR / "traffic_semireal_tqr3_episodes.npz"
METADATA_PATH = BENCHMARK_DIR / "episode_metadata.csv"

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b21_unrepairability_certificate_v1"
)

SEED = 20261128
TOPK_EDGE_FRACTION = 0.08
LOWRANK_RANK = 8
EPS = 1e-8


def build_dense_graph(
    diagonal: np.ndarray,
    edges: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
) -> np.ndarray:
    """
    Build row-normalized candidate graph matrices.

    graph[target, source] means source contributes to target.
    """
    n_samples, n_nodes = diagonal.shape

    graph = np.zeros(
        (n_samples, n_nodes, n_nodes),
        dtype=np.float32,
    )

    sample_index = np.arange(n_samples)[:, None]

    graph[
        sample_index,
        edge_target[None, :],
        edge_source[None, :],
    ] = edges

    diagonal_index = np.arange(n_nodes)

    graph[
        :,
        diagonal_index,
        diagonal_index,
    ] = diagonal

    graph = np.maximum(graph, 0.0)

    denominator = np.maximum(
        graph.sum(axis=2, keepdims=True),
        EPS,
    )

    return graph / denominator


def candidate_dynamics_error(
    sequence: np.ndarray,
    graph: np.ndarray,
) -> np.ndarray:
    """
    sequence: [B, T, N]
    graph:    [B, N, N]

    Computes one-step local dynamics residual:
      x_{t+1} - G x_t.
    """
    previous = sequence[:, :-1, :]
    next_value = sequence[:, 1:, :]

    prediction = np.einsum(
        "bij,btj->bti",
        graph,
        previous,
        optimize=True,
    )

    return np.mean(
        np.square(next_value - prediction),
        axis=(1, 2),
    )


def graph_delta_features(
    old_edges: np.ndarray,
    repair_edges: np.ndarray,
    local_edges: np.ndarray,
) -> pd.DataFrame:
    """
    Repairability certificate from candidate graph differences.

    D_RP: explainable constrained repair displacement
    D_RZ: apparent full local displacement
    D_PZ: residual not captured by repair route

    The key quantity is:
      ||G_Z - G_P|| / ||G_Z - G_R||,

    but we also quantify sparse concentration and low-rank residual.
    """
    delta_rp = repair_edges - old_edges
    delta_rz = local_edges - old_edges
    delta_pz = local_edges - repair_edges

    def norm(x: np.ndarray) -> np.ndarray:
        return np.sqrt(
            np.sum(np.square(x), axis=1)
        )

    norm_rp = norm(delta_rp)
    norm_rz = norm(delta_rz)
    norm_pz = norm(delta_pz)

    n_edges = delta_rz.shape[1]
    topk = max(4, int(TOPK_EDGE_FRACTION * n_edges))

    abs_rz = np.abs(delta_rz)
    abs_pz = np.abs(delta_pz)

    sorted_rz = np.sort(abs_rz, axis=1)
    sorted_pz = np.sort(abs_pz, axis=1)

    top_rz_energy = np.sum(
        np.square(sorted_rz[:, -topk:]),
        axis=1,
    ) / np.maximum(
        np.sum(np.square(delta_rz), axis=1),
        EPS,
    )

    top_pz_energy = np.sum(
        np.square(sorted_pz[:, -topk:]),
        axis=1,
    ) / np.maximum(
        np.sum(np.square(delta_pz), axis=1),
        EPS,
    )

    return pd.DataFrame(
        {
            "delta_rp_norm": norm_rp,
            "delta_rz_norm": norm_rz,
            "delta_pz_norm": norm_pz,
            "repair_explanation_ratio": norm_rp
            / np.maximum(norm_rz, EPS),
            "unexplained_ratio": norm_pz
            / np.maximum(norm_rz, EPS),
            "rz_topk_energy": top_rz_energy,
            "pz_topk_energy": top_pz_energy,
            "rz_edge_abs_mean": abs_rz.mean(axis=1),
            "rz_edge_abs_std": abs_rz.std(axis=1),
            "pz_edge_abs_mean": abs_pz.mean(axis=1),
            "pz_edge_abs_std": abs_pz.std(axis=1),
        }
    )


def lowrank_residual_features(
    old_graph: np.ndarray,
    repair_graph: np.ndarray,
    local_graph: np.ndarray,
) -> pd.DataFrame:
    """
    Quantifies how much full local change remains after a low-rank
    approximation. This is not an oracle true-graph feature.

    A Reset-type broad reconfiguration should retain more
    non-low-rank residual structure than a repairable local update.
    """
    delta_rz = local_graph - old_graph
    delta_pz = local_graph - repair_graph

    rows = []

    for index in range(len(delta_rz)):
        features = {}

        for prefix, matrix in [
            ("rz", delta_rz[index]),
            ("pz", delta_pz[index]),
        ]:
            singular = np.linalg.svd(
                matrix,
                compute_uv=False,
            )

            energy = np.square(singular)
            total = max(float(energy.sum()), EPS)

            rank_energy = float(
                energy[:LOWRANK_RANK].sum() / total
            )

            residual_energy = float(
                energy[LOWRANK_RANK:].sum() / total
            )

            effective_rank = float(
                np.exp(
                    -np.sum(
                        (energy / total)
                        * np.log(
                            np.maximum(
                                energy / total,
                                EPS,
                            )
                        )
                    )
                )
            )

            features[f"{prefix}_rank{LOWRANK_RANK}_energy"] = (
                rank_energy
            )
            features[f"{prefix}_lowrank_residual"] = (
                residual_energy
            )
            features[f"{prefix}_effective_rank"] = effective_rank

        rows.append(features)

    return pd.DataFrame(rows)


def main() -> None:
    for path in [
        ARRAY_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    archive = np.load(
        ARRAY_PATH,
        allow_pickle=False,
    )

    arrays = {
        name: archive[name]
        for name in archive.files
    }

    metadata = pd.read_csv(METADATA_PATH)
    metadata = metadata.sort_values(
        "episode_id"
    ).reset_index(drop=True)

    n = len(metadata)

    if n != arrays["history_context"].shape[0]:
        raise RuntimeError(
            "Metadata and archive arrays are misaligned."
        )

    edge_target = arrays["edge_target"].astype(np.int64)
    edge_source = arrays["edge_source"].astype(np.int64)

    old_graph = build_dense_graph(
        arrays["old_diag"],
        arrays["old_edges"],
        edge_target,
        edge_source,
    )

    repair_graph = build_dense_graph(
        arrays["repair_diag"],
        arrays["repair_edges"],
        edge_target,
        edge_source,
    )

    local_graph = build_dense_graph(
        arrays["local_diag"],
        arrays["local_edges"],
        edge_target,
        edge_source,
    )

    # Only observed local context is used here.
    local_sequence = arrays["local_context"].astype(np.float32)
    innovation_sequence = arrays["innovation_context"].astype(np.float32)

    dyn_old = candidate_dynamics_error(
        local_sequence,
        old_graph,
    )

    dyn_repair = candidate_dynamics_error(
        local_sequence,
        repair_graph,
    )

    dyn_local = candidate_dynamics_error(
        local_sequence,
        local_graph,
    )

    innov_old = candidate_dynamics_error(
        innovation_sequence,
        old_graph,
    )

    innov_repair = candidate_dynamics_error(
        innovation_sequence,
        repair_graph,
    )

    innov_local = candidate_dynamics_error(
        innovation_sequence,
        local_graph,
    )

    feature = graph_delta_features(
        arrays["old_edges"],
        arrays["repair_edges"],
        arrays["local_edges"],
    )

    lowrank = lowrank_residual_features(
        old_graph,
        repair_graph,
        local_graph,
    )

    local_statistics = pd.DataFrame(
        {
            "local_std_mean": local_sequence.std(
                axis=1
            ).mean(axis=1),
            "local_abs_mean": np.abs(
                local_sequence
            ).mean(axis=(1, 2)),
            "innovation_std_mean": innovation_sequence.std(
                axis=1
            ).mean(axis=1),
            "innovation_abs_mean": np.abs(
                innovation_sequence
            ).mean(axis=(1, 2)),
            "dyn_old": dyn_old,
            "dyn_repair": dyn_repair,
            "dyn_local": dyn_local,
            "dyn_repair_minus_local": dyn_repair - dyn_local,
            "dyn_old_minus_local": dyn_old - dyn_local,
            "dyn_old_minus_repair": dyn_old - dyn_repair,
            "innovation_dyn_old": innov_old,
            "innovation_dyn_repair": innov_repair,
            "innovation_dyn_local": innov_local,
            "innovation_repair_minus_local": (
                innov_repair - innov_local
            ),
            "innovation_old_minus_local": (
                innov_old - innov_local
            ),
        }
    )

    feature = pd.concat(
        [
            metadata[
                [
                    "episode_id",
                    "split",
                    "timestamp",
                    "intended_regime",
                    "oracle_action",
                    "loss_retrieve",
                    "loss_repair",
                    "loss_reset",
                    "oracle_margin",
                ]
            ].reset_index(drop=True),
            feature,
            lowrank,
            local_statistics,
        ],
        axis=1,
    )

    feature["calendar_date"] = pd.to_datetime(
        feature["timestamp"]
    ).dt.date.astype(str)

    feature["is_reset"] = (
        feature["oracle_action"] == "reset"
    ).astype(int)

    feature_columns = [
        column
        for column in feature.columns
        if column
        not in {
            "episode_id",
            "split",
            "timestamp",
            "calendar_date",
            "intended_regime",
            "oracle_action",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
            "oracle_margin",
            "is_reset",
        }
    ]

    train = feature[
        feature["split"].eq("train")
    ].copy()

    calibration = feature[
        feature["split"].eq("calibration")
    ].copy()

    evaluation = feature[
        feature["split"].eq("evaluation")
    ].copy()

    model = Pipeline(
        [
            (
                "scale",
                StandardScaler(),
            ),
            (
                "certificate",
                HistGradientBoostingClassifier(
                    learning_rate=0.06,
                    max_iter=260,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=SEED,
                ),
            ),
        ]
    )

    model.fit(
        train[feature_columns],
        train["is_reset"],
    )

    for table in [
        train,
        calibration,
        evaluation,
    ]:
        table["reset_probability"] = model.predict_proba(
            table[feature_columns]
        )[:, 1]

    # Threshold selection is calibration-only.
    threshold_rows = []

    for threshold in np.linspace(0.05, 0.95, 19):
        prediction = (
            calibration["reset_probability"] >= threshold
        ).astype(int)

        reset_recall = float(
            np.mean(
                prediction[
                    calibration["is_reset"].eq(1)
                ] == 1
            )
        )

        nonreset_false_reset = float(
            np.mean(
                prediction[
                    calibration["is_reset"].eq(0)
                ] == 1
            )
        )

        balanced = balanced_accuracy_score(
            calibration["is_reset"],
            prediction,
        )

        threshold_rows.append(
            {
                "threshold": float(threshold),
                "balanced_accuracy": float(balanced),
                "reset_recall": reset_recall,
                "false_reset_rate": nonreset_false_reset,
                "reset_fraction": float(prediction.mean()),
            }
        )

    threshold_table = pd.DataFrame(threshold_rows)

    feasible = threshold_table[
        (threshold_table["reset_recall"] >= 0.75)
        & (threshold_table["false_reset_rate"] <= 0.20)
    ].copy()

    if len(feasible) == 0:
        selected = threshold_table.sort_values(
            [
                "balanced_accuracy",
                "reset_recall",
            ],
            ascending=[False, False],
        ).iloc[0]
    else:
        selected = feasible.sort_values(
            [
                "balanced_accuracy",
                "false_reset_rate",
            ],
            ascending=[False, True],
        ).iloc[0]

    threshold = float(selected["threshold"])

    threshold_table["selected"] = np.isclose(
        threshold_table["threshold"],
        threshold,
    )

    for table in [
        train,
        calibration,
        evaluation,
    ]:
        table["predicted_reset"] = (
            table["reset_probability"] >= threshold
        ).astype(int)

    def metric_table(
        table: pd.DataFrame,
        split_name: str,
    ) -> dict:
        y_true = table["is_reset"].to_numpy()
        y_pred = table["predicted_reset"].to_numpy()
        probability = table["reset_probability"].to_numpy()

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                average="binary",
                zero_division=0,
            )
        )

        return {
            "split": split_name,
            "n": int(len(table)),
            "reset_auc": float(
                roc_auc_score(y_true, probability)
            ),
            "reset_average_precision": float(
                average_precision_score(y_true, probability)
            ),
            "reset_accuracy": float(
                accuracy_score(y_true, y_pred)
            ),
            "reset_balanced_accuracy": float(
                balanced_accuracy_score(y_true, y_pred)
            ),
            "reset_precision": float(precision),
            "reset_recall": float(recall),
            "reset_f1": float(f1),
            "predicted_reset_fraction": float(
                y_pred.mean()
            ),
        }

    summary = pd.DataFrame(
        [
            metric_table(train, "train"),
            metric_table(calibration, "calibration"),
            metric_table(evaluation, "evaluation"),
        ]
    )

    evaluation_confusion = confusion_matrix(
        evaluation["is_reset"],
        evaluation["predicted_reset"],
        labels=[0, 1],
    )

    evaluation_confusion = pd.DataFrame(
        evaluation_confusion,
        index=["nonreset_true", "reset_true"],
        columns=["nonreset_pred", "reset_pred"],
    )

    profile = (
        evaluation.groupby(
            "intended_regime",
            dropna=False,
        )
        .agg(
            n=("episode_id", "size"),
            mean_reset_probability=(
                "reset_probability",
                "mean",
            ),
            median_reset_probability=(
                "reset_probability",
                "median",
            ),
            predicted_reset_fraction=(
                "predicted_reset",
                "mean",
            ),
            mean_unexplained_ratio=(
                "unexplained_ratio",
                "mean",
            ),
            mean_dyn_repair_minus_local=(
                "dyn_repair_minus_local",
                "mean",
            ),
            mean_lowrank_residual=(
                "rz_lowrank_residual",
                "mean",
            ),
        )
        .reset_index()
    )

    # Persist frozen split-level certificate predictions so that
    # B2.2 can compose the calibration-fixed Reset gate with the
    # separately frozen B2 non-Reset action-value policy.
    train.to_csv(
        OUT_DIR / "train_certificate_predictions.csv",
        index=False,
    )

    calibration.to_csv(
        OUT_DIR / "calibration_certificate_predictions.csv",
        index=False,
    )

    evaluation.to_csv(
        OUT_DIR / "evaluation_certificate_predictions.csv",
        index=False,
    )

    feature.to_csv(
        OUT_DIR / "certificate_features_all.csv",
        index=False,
    )

    threshold_table.to_csv(
        OUT_DIR / "calibration_threshold_table.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "certificate_summary.csv",
        index=False,
    )

    evaluation_confusion.to_csv(
        OUT_DIR / "evaluation_reset_confusion.csv"
    )

    profile.to_csv(
        OUT_DIR / "evaluation_regime_profile.csv",
        index=False,
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "threshold": float(threshold),
            "seed": int(SEED),
            "source": "fixed B2.1 train/calibration protocol",
        },
        OUT_DIR / "frozen_b21_certificate.joblib",
    )

    protocol = {
        "method": (
            "B2.1 unrepairability certificate audit"
        ),
        "model_input": (
            "Observed history/local/innovation windows and "
            "anchored candidate relation memories only."
        ),
        "true_graph_input": False,
        "certificate_target": (
            "Reset / non-Reset regime from benchmark oracle."
        ),
        "core_features": [
            "Candidate graph local-dynamics residuals",
            "Innovation-dynamics residuals",
            "Sparse concentration of local-vs-old graph change",
            "Low-rank residual of local-vs-old graph change",
            "Unexplained change after constrained repair route",
        ],
        "threshold_selection": (
            "Calibration split only; require Reset recall >= 0.75 "
            "and false Reset rate <= 0.20 when feasible."
        ),
        "evaluation": (
            "Held-out semi-real evaluation split."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== B2.1 RESET CERTIFICATE THRESHOLD TABLE =====")
    print(
        threshold_table
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2.1 RESET CERTIFICATE SUMMARY =====")
    print(
        summary
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2.1 EVALUATION RESET CONFUSION =====")
    print(evaluation_confusion.to_string())

    print("\n===== B2.1 EVALUATION REGIME PROFILE =====")
    print(
        profile
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n[OK] Results written to: "
        f"{OUT_DIR}"
    )


if __name__ == "__main__":
    main()
