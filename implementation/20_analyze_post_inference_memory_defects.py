from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

LATENT_ROOT = (
    ROOT
    / "processed"
    / "core18_shared_rr_latents_v1"
    / "seed_20260622"
)

GRAPH_ROOT = ROOT / "processed" / "core18_graph_v1"

SCHEMA_PATH = (
    ROOT
    / "config"
    / "core18_identity_anchored_transport.json"
)

COUNTERFACTUAL_PATH = (
    ROOT
    / "results"
    / "shared_rr_counterfactual_v1"
    / "test_window_shared_rr_counterfactual.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "post_inference_memory_defects_v1"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

TAU = 0.5
LAMBDA_COST = 1.0
KAPPA_IDENTITY = 3.0
EPS = 1e-8


def normalized_laplacian(a: np.ndarray) -> np.ndarray:
    """
    Symmetric normalized Laplacian with cached self-loops removed.
    """
    a = 0.5 * (a + np.swapaxes(a, -1, -2))

    n_nodes = a.shape[-1]
    eye = np.eye(n_nodes, dtype=np.float32)

    a = a * (1.0 - eye[None, :, :])

    degree = np.clip(a.sum(axis=-1), EPS, None)
    inv_sqrt = 1.0 / np.sqrt(degree)

    a_norm = (
        inv_sqrt[:, :, None]
        * a
        * inv_sqrt[:, None, :]
    )

    return eye[None, :, :] - a_norm


def safe_norm(x: np.ndarray) -> np.ndarray:
    return np.clip(
        np.sqrt(np.sum(np.square(x), axis=(1, 2))),
        EPS,
        None,
    )


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)

    if mask.sum() < 5:
        return float("nan")

    if np.std(x[mask]) < EPS or np.std(y[mask]) < EPS:
        return float("nan")

    return float(spearmanr(x[mask], y[mask]).statistic)


def safe_auroc(y: np.ndarray, score: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(score)
    y = y[mask]
    score = score[mask]

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(roc_auc_score(y, score))


def safe_auprc(y: np.ndarray, score: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(score)
    y = y[mask]
    score = score[mask]

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(average_precision_score(y, score))


def build_transport(
    z_prev: np.ndarray,
    z_curr: np.ndarray,
    support: np.ndarray,
    cost: np.ndarray,
    identity: np.ndarray,
) -> np.ndarray:
    """
    Same frozen identity-anchored transport as script 18.
    """
    z_prev = z_prev / np.clip(
        np.linalg.norm(z_prev, axis=-1, keepdims=True),
        EPS,
        None,
    )

    z_curr = z_curr / np.clip(
        np.linalg.norm(z_curr, axis=-1, keepdims=True),
        EPS,
        None,
    )

    similarity = np.matmul(
        z_curr,
        np.swapaxes(z_prev, -1, -2),
    )

    score = similarity / TAU
    score = score - LAMBDA_COST * cost[None, :, :]
    score = score + KAPPA_IDENTITY * identity[None, :, :]

    score = np.where(
        support[None, :, :],
        score,
        -1e9,
    )

    score = score - score.max(axis=-1, keepdims=True)

    exp_score = np.exp(score) * support[None, :, :]

    return exp_score / np.clip(
        exp_score.sum(axis=-1, keepdims=True),
        EPS,
        None,
    )


def compute_recording(
    patient: str,
    recording: str,
    support: np.ndarray,
    cost: np.ndarray,
    identity: np.ndarray,
) -> pd.DataFrame:
    stem = Path(recording).stem

    latent_path = LATENT_ROOT / patient / f"{stem}.npz"
    graph_path = GRAPH_ROOT / patient / f"{stem}.npz"

    if not latent_path.exists():
        raise FileNotFoundError(f"Missing latent: {latent_path}")

    if not graph_path.exists():
        raise FileNotFoundError(f"Missing graph cache: {graph_path}")

    with np.load(latent_path, allow_pickle=False) as z:
        z_task = z["Z_task"].astype(np.float32)
        h_retrieve = z["H_retrieve_task"].astype(np.float32)
        window_index = z["window_index"].astype(np.int32)
        sequence_id = z["sequence_id"].astype(np.int32)

    with np.load(graph_path, allow_pickle=False) as z:
        adjacency = z["A"].astype(np.float32)

    n_windows = len(window_index)

    if len(adjacency) != n_windows:
        raise RuntimeError(
            f"Window mismatch in {patient}/{recording}"
        )

    result = pd.DataFrame(
        {
            "window_index": window_index,
            "sequence_id": sequence_id,
            "post_memory_commutator": np.nan,
            "memory_transport_mismatch": np.nan,
            "post_inference_innovation": np.nan,
            "retrieve_state_velocity": np.nan,
            "transport_self_mass": np.nan,
            "valid_transition": False,
        }
    )

    valid_pair = (
        (sequence_id[1:] == sequence_id[:-1])
        & (window_index[1:] == window_index[:-1] + 1)
    )

    target = np.flatnonzero(valid_pair) + 1

    if len(target) == 0:
        return result

    z_prev = z_task[target - 1]
    z_curr = z_task[target]

    h_prev = h_retrieve[target - 1]
    h_curr = h_retrieve[target]

    l_prev = normalized_laplacian(adjacency[target - 1])
    l_curr = normalized_laplacian(adjacency[target])

    transport = build_transport(
        z_prev=z_prev,
        z_curr=z_curr,
        support=support,
        cost=cost,
        identity=identity,
    )

    operator = (
        np.matmul(l_curr, transport)
        - np.matmul(transport, l_prev)
    )

    transported_h_prev = np.matmul(transport, h_prev)

    post_memory_commutator = (
        np.sqrt(
            np.sum(
                np.square(
                    np.matmul(operator, h_prev)
                ),
                axis=(1, 2),
            )
        )
        / safe_norm(h_prev)
    )

    memory_transport_mismatch = (
        np.sqrt(
            np.sum(
                np.square(
                    h_curr - transported_h_prev
                ),
                axis=(1, 2),
            )
        )
        / safe_norm(h_prev)
    )

    post_inference_innovation = (
        np.sqrt(
            np.sum(
                np.square(
                    np.matmul(l_curr, h_curr)
                    - np.matmul(
                        transport,
                        np.matmul(l_prev, h_prev),
                    )
                ),
                axis=(1, 2),
            )
        )
        / safe_norm(h_prev)
    )

    retrieve_state_velocity = (
        np.sqrt(
            np.sum(
                np.square(h_curr - h_prev),
                axis=(1, 2),
            )
        )
        / safe_norm(h_prev)
    )

    self_mass = np.mean(
        np.diagonal(
            transport,
            axis1=1,
            axis2=2,
        ),
        axis=1,
    )

    result.loc[target, "valid_transition"] = True
    result.loc[target, "post_memory_commutator"] = (
        post_memory_commutator
    )
    result.loc[target, "memory_transport_mismatch"] = (
        memory_transport_mismatch
    )
    result.loc[target, "post_inference_innovation"] = (
        post_inference_innovation
    )
    result.loc[target, "retrieve_state_velocity"] = (
        retrieve_state_velocity
    )
    result.loc[target, "transport_self_mass"] = self_mass

    return result


def within_sequence_rank(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    return frame.groupby(
        ["patient", "recording", "sequence_id"],
        group_keys=False,
    )[column].rank(
        method="average",
        pct=True,
    )


def summarize(
    frame: pd.DataFrame,
    signal: str,
    scope: str,
) -> dict[str, object]:
    score = frame[signal].to_numpy(dtype=np.float64)
    target = frame["reset_oracle"].to_numpy(dtype=np.int8)
    regret = frame["retrieve_regret_rr"].to_numpy(dtype=np.float64)

    return {
        "scope": scope,
        "signal": signal,
        "n": int(len(frame)),
        "reset_rate": float(target.mean()),
        "spearman_with_retrieve_regret": safe_spearman(
            score,
            regret,
        ),
        "auroc_reset_oracle": safe_auroc(
            target,
            score,
        ),
        "auprc_reset_oracle": safe_auprc(
            target,
            score,
        ),
        "mean_signal_reset": float(
            frame.loc[
                frame["reset_oracle"] == 1,
                signal,
            ].mean()
        ),
        "mean_signal_retrieve": float(
            frame.loc[
                frame["reset_oracle"] == 0,
                signal,
            ].mean()
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    schema = json.loads(
        SCHEMA_PATH.read_text(encoding="utf-8")
    )

    support = np.asarray(
        schema["local_support_matrix"],
        dtype=bool,
    )

    cost = np.asarray(
        schema["local_transport_cost"],
        dtype=np.float32,
    )

    cost[~support] = 0.0

    n_nodes = support.shape[0]
    identity = np.eye(n_nodes, dtype=np.float32)

    counter = pd.read_csv(COUNTERFACTUAL_PATH).copy()

    keep_cols = [
        "patient",
        "recording",
        "window_index",
        "sequence_id",
        "label",
        "oracle_action_rr",
        "retrieve_regret_rr",
        "loss_reset",
        "loss_retrieve",
    ]

    counter = counter[keep_cols]

    merged_parts = []

    for (patient, recording), group in counter.groupby(
        ["patient", "recording"],
        sort=True,
    ):
        diagnostic = compute_recording(
            patient=str(patient),
            recording=str(recording),
            support=support,
            cost=cost,
            identity=identity,
        )

        merged = group.merge(
            diagnostic,
            on=["window_index", "sequence_id"],
            how="inner",
            validate="one_to_one",
        )

        if len(merged) != len(group):
            raise RuntimeError(
                f"Alignment mismatch: {patient}/{recording}"
            )

        merged_parts.append(merged)

    frame = pd.concat(merged_parts, ignore_index=True)
    frame = frame[frame["valid_transition"]].copy()

    frame["reset_oracle"] = (
        frame["oracle_action_rr"] == "reset"
    ).astype(np.int8)

    signals = [
        "post_memory_commutator",
        "memory_transport_mismatch",
        "post_inference_innovation",
        "retrieve_state_velocity",
    ]

    for signal in signals:
        frame[f"{signal}_within_sequence_rank"] = (
            within_sequence_rank(frame, signal)
        )

    frame.to_csv(
        OUT_DIR / "window_level_post_inference_diagnostics.csv",
        index=False,
    )

    rows = []

    for signal in signals:
        rows.append(
            summarize(
                frame,
                signal,
                "global_raw",
            )
        )

        rows.append(
            summarize(
                frame,
                f"{signal}_within_sequence_rank",
                "global_within_sequence_rank",
            )
        )

    for patient in PATIENTS:
        patient_frame = frame[frame["patient"] == patient]

        for signal in signals:
            rows.append(
                summarize(
                    patient_frame,
                    signal,
                    f"patient_{patient}",
                )
            )

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUT_DIR / "post_inference_alignment_summary.csv",
        index=False,
    )

    recording_rows = []

    for (patient, recording), group in frame.groupby(
        ["patient", "recording"],
        sort=True,
    ):
        for signal in signals:
            recording_rows.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "signal": signal,
                    "n": int(len(group)),
                    "n_positive_windows": int(group["label"].sum()),
                    "reset_oracle_fraction": float(
                        group["reset_oracle"].mean()
                    ),
                    "spearman_with_retrieve_regret": safe_spearman(
                        group[signal].to_numpy(dtype=np.float64),
                        group[
                            "retrieve_regret_rr"
                        ].to_numpy(dtype=np.float64),
                    ),
                    "auroc_reset_oracle": safe_auroc(
                        group["reset_oracle"].to_numpy(dtype=np.int8),
                        group[signal].to_numpy(dtype=np.float64),
                    ),
                    "mean_signal_reset": float(
                        group.loc[
                            group["reset_oracle"] == 1,
                            signal,
                        ].mean()
                    ),
                    "mean_signal_retrieve": float(
                        group.loc[
                            group["reset_oracle"] == 0,
                            signal,
                        ].mean()
                    ),
                }
            )

    recording_summary = pd.DataFrame(recording_rows)

    recording_summary.to_csv(
        OUT_DIR / "recording_post_inference_alignment_summary.csv",
        index=False,
    )

    print("\n===== POST-INFERENCE MEMORY DIAGNOSTIC ALIGNMENT =====")
    print(f"Valid test transitions: {len(frame)}")
    print(
        "Reset-favorable fraction: "
        f"{frame['reset_oracle'].mean():.6f}"
    )

    print("\n===== GLOBAL RAW COMPARISON =====")
    print(
        summary[
            summary["scope"] == "global_raw"
        ][
            [
                "signal",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_signal_reset",
                "mean_signal_retrieve",
            ]
        ].to_string(index=False)
    )

    print("\n===== WITHIN-SEQUENCE RANK COMPARISON =====")
    print(
        summary[
            summary["scope"] == "global_within_sequence_rank"
        ][
            [
                "signal",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_signal_reset",
                "mean_signal_retrieve",
            ]
        ].to_string(index=False)
    )

    print("\n===== PATIENT-LEVEL POST-INFERENCE INNOVATION =====")
    print(
        summary[
            (summary["signal"] == "post_inference_innovation")
            & summary["scope"].str.startswith("patient_")
        ][
            [
                "scope",
                "n",
                "reset_rate",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "auprc_reset_oracle",
                "mean_signal_reset",
                "mean_signal_retrieve",
            ]
        ].to_string(index=False)
    )

    print(
        "\n===== TOP RECORDINGS: POST-INFERENCE INNOVATION "
        "/ RETRIEVE REGRET ====="
    )

    print(
        recording_summary[
            recording_summary["signal"]
            == "post_inference_innovation"
        ]
        .sort_values(
            "spearman_with_retrieve_regret",
            ascending=False,
        )[
            [
                "patient",
                "recording",
                "n_positive_windows",
                "reset_oracle_fraction",
                "spearman_with_retrieve_regret",
                "auroc_reset_oracle",
                "mean_signal_reset",
                "mean_signal_retrieve",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved outputs under: {OUT_DIR}")


if __name__ == "__main__":
    main()
