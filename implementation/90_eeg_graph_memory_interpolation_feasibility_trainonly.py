from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "implementation"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib.shared_rr_model import SharedRetrieveResetModel


CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"

CANDIDATE_PATH = (
    ROOT
    / "results"
    / "eeg_a_trainonly_memory_candidates_v1"
    / "eeg_a_trainonly_candidates.csv"
)

CHECKPOINT_ROOT = (
    ROOT
    / "checkpoints"
    / "shared_rr_v4_2_origin_event_batch"
)

OUT_DIR = (
    ROOT
    / "results"
    / "eeg_a_graph_memory_interpolation_trainonly_v1"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

ALPHAS = [0.0, 0.25, 0.50, 0.75, 1.0]
INTERIOR_ALPHAS = [0.25, 0.50, 0.75]

ACTIVITY_INDEX = 6
EPS = 1e-8

DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("cpu")
)


def cache_path(patient: str, recording: str) -> Path:
    return CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def transform_features(x: np.ndarray) -> np.ndarray:
    output = x.astype(np.float32, copy=True)
    output[..., ACTIVITY_INDEX] = np.log1p(
        np.clip(output[..., ACTIVITY_INDEX], 0.0, None)
    )
    return output


def locate_checkpoint() -> Path:
    preferred = (
        CHECKPOINT_ROOT
        / "seed_20260701"
        / "best_global_val.pt"
    )

    if preferred.exists():
        return preferred

    candidates = sorted(
        CHECKPOINT_ROOT.glob("seed_*/best_global_val.pt")
    )

    if len(candidates) == 0:
        raise FileNotFoundError(
            "No V4.2 checkpoint found under "
            f"{CHECKPOINT_ROOT}"
        )

    if len(candidates) > 1:
        raise RuntimeError(
            "Multiple V4.2 checkpoints found. Refusing to choose "
            f"implicitly: {[str(p) for p in candidates]}"
        )

    return candidates[0]


def load_model_and_normalizers(
    checkpoint_path: Path,
) -> tuple[
    SharedRetrieveResetModel,
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict,
]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    hidden_dim = int(checkpoint["hidden_dim"])
    dropout = float(checkpoint["dropout"])

    model = SharedRetrieveResetModel(
        hidden_dim=hidden_dim,
        dropout=dropout,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    raw_normalizers = checkpoint["patient_normalizers"]
    normalizers: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for patient, values in raw_normalizers.items():
        mean = np.asarray(
            values["mean"],
            dtype=np.float32,
        )
        std = np.asarray(
            values["std"],
            dtype=np.float32,
        )

        normalizers[str(patient)] = (
            mean,
            np.clip(std, 1e-6, None),
        )

    return model, normalizers, checkpoint


def normalize_x(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (
        (x - mean[None, None, :])
        / std[None, None, :]
    ).astype(np.float32)


def bce_loss_from_logits(
    logits: torch.Tensor,
    labels: np.ndarray,
) -> float:
    y = torch.from_numpy(
        labels.astype(np.float32)
    ).to(DEVICE)

    return float(
        F.binary_cross_entropy_with_logits(
            logits,
            y,
            reduction="mean",
        )
        .detach()
        .cpu()
    )


def evaluate_chunk(
    model: SharedRetrieveResetModel,
    candidate: pd.Series,
    normalizer: tuple[np.ndarray, np.ndarray],
) -> list[dict]:
    """
    Shared temporal backbone:
        same X history/context/target sequence,
        same GRU state dynamics,
        same readout.

    The only intervention is the graph-memory adjacency:
        A_alpha = (1-alpha) A_R + alpha A_Z.

    The retrieve-state path is used solely as the shared temporal
    state backbone. It must not be interpreted as the legacy V4.2
    Retrieve action.
    """
    patient = str(candidate["patient"])
    recording = str(candidate["recording"])
    path = cache_path(patient, recording)

    with np.load(path, allow_pickle=False) as z:
        x_raw = transform_features(z["X"])
        adjacency = z["A"].astype(np.float32)
        labels = z["label"].astype(np.int8)
        windows = z["window_index"].astype(np.int32)
        sequence = z["sequence_id"].astype(np.int32)
        eval_include = z["eval_include"].astype(bool)
        guard = z["is_guard_bridge"].astype(bool)

    lookup = {
        int(window): idx
        for idx, window in enumerate(windows)
    }

    context_start = int(
        candidate["context_start_window_index"]
    )
    target_start = int(
        candidate["target_start_window_index"]
    )
    target_end = int(
        candidate["target_end_window_index"]
    )

    old_start = int(candidate["old_start_window_index"])
    old_end = int(candidate["old_end_window_index"])

    local_start = int(
        candidate["local_start_window_index"]
    )
    local_end = int(
        candidate["local_end_window_index"]
    )

    context_windows = np.arange(
        context_start,
        target_end + 1,
        dtype=np.int32,
    )

    old_windows = np.arange(
        old_start,
        old_end + 1,
        dtype=np.int32,
    )

    local_windows = np.arange(
        local_start,
        local_end + 1,
        dtype=np.int32,
    )

    target_windows = np.arange(
        target_start,
        target_end + 1,
        dtype=np.int32,
    )

    positions = np.asarray(
        [lookup[int(w)] for w in context_windows],
        dtype=np.int32,
    )

    old_positions = np.asarray(
        [lookup[int(w)] for w in old_windows],
        dtype=np.int32,
    )

    local_positions = np.asarray(
        [lookup[int(w)] for w in local_windows],
        dtype=np.int32,
    )

    target_positions = np.asarray(
        [lookup[int(w)] for w in target_windows],
        dtype=np.int32,
    )

    sequence_values = sequence[positions]

    if not np.all(
        sequence_values == int(candidate["sequence_id"])
    ):
        raise RuntimeError(
            f"Cross-sequence context in {candidate['chunk_id']}"
        )

    if not np.all(eval_include[target_positions]):
        raise RuntimeError(
            f"Non-evaluable target in {candidate['chunk_id']}"
        )

    if np.any(guard[target_positions]):
        raise RuntimeError(
            f"Guard target in {candidate['chunk_id']}"
        )

    y_target = labels[target_positions]

    if np.any(y_target < 0):
        raise RuntimeError(
            f"Invalid target label in {candidate['chunk_id']}"
        )

    mean, std = normalizer

    x_context = normalize_x(
        x_raw[positions],
        mean,
        std,
    )

    a_retrieve = adjacency[old_positions].mean(axis=0)
    a_reset = adjacency[local_positions].mean(axis=0)

    # Convex interpolation preserves symmetry and unit diagonal because
    # both cache adjacencies are symmetric with unit diagonal.
    target_mask_np = (
        context_windows >= target_start
    )

    if int(target_mask_np.sum()) != len(target_windows):
        raise RuntimeError(
            f"Target mask mismatch in {candidate['chunk_id']}"
        )

    x_t = torch.from_numpy(x_context).to(
        DEVICE,
        non_blocking=True,
    )

    rows: list[dict] = []

    with torch.no_grad():
        for alpha in ALPHAS:
            a_branch = (
                (1.0 - alpha) * a_retrieve
                + alpha * a_reset
            ).astype(np.float32)

            a_sequence = np.repeat(
                a_branch[None, :, :],
                repeats=len(context_windows),
                axis=0,
            )

            a_t = torch.from_numpy(a_sequence).to(
                DEVICE,
                non_blocking=True,
            )

            (
                _evidence,
                _reset_states,
                _retrieve_states,
                _reset_logits,
                temporal_logits,
            ) = model.forward_sequence_with_states(
                x_t,
                a_t,
            )

            target_logits = temporal_logits[
                torch.from_numpy(target_mask_np).to(DEVICE)
            ]

            loss = bce_loss_from_logits(
                target_logits,
                y_target,
            )

            probability = torch.sigmoid(target_logits).mean()

            rows.append(
                {
                    "chunk_id": str(candidate["chunk_id"]),
                    "patient": patient,
                    "recording": recording,
                    "recording_index": int(
                        candidate["recording_index"]
                    ),
                    "role": str(candidate["role"]),
                    "event_band": str(candidate["event_band"]),
                    "origin_event_key": (
                        f"{candidate['origin_event_patient']}|"
                        f"{candidate['origin_event_recording']}|"
                        f"{int(candidate['origin_event_seizure_index'])}"
                    ),
                    "alpha": float(alpha),
                    "target_label_mean": float(y_target.mean()),
                    "target_n_windows": int(len(y_target)),
                    "target_prediction_mean": float(
                        probability.detach().cpu()
                    ),
                    "target_binary_nll": loss,
                    "retrieve_graph_fro": float(
                        np.linalg.norm(a_retrieve, ord="fro")
                    ),
                    "reset_graph_fro": float(
                        np.linalg.norm(a_reset, ord="fro")
                    ),
                    "memory_graph_residual_fro": float(
                        np.linalg.norm(
                            a_reset - a_retrieve,
                            ord="fro",
                        )
                    ),
                }
            )

    return rows


def summarize_chunk_actions(
    losses: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for chunk_id, group in losses.groupby(
        "chunk_id",
        sort=True,
    ):
        group = group.sort_values("alpha").reset_index(drop=True)

        retrieve_loss = float(
            group.loc[
                np.isclose(group["alpha"], 0.0),
                "target_binary_nll",
            ].iloc[0]
        )

        reset_loss = float(
            group.loc[
                np.isclose(group["alpha"], 1.0),
                "target_binary_nll",
            ].iloc[0]
        )

        interior = group[
            group["alpha"].isin(INTERIOR_ALPHAS)
        ].copy()

        best_interior_row = interior.loc[
            interior["target_binary_nll"].idxmin()
        ]

        repair_loss = float(
            best_interior_row["target_binary_nll"]
        )

        endpoint_loss = min(retrieve_loss, reset_loss)
        best_loss = min(
            retrieve_loss,
            repair_loss,
            reset_loss,
        )

        if np.isclose(best_loss, retrieve_loss):
            oracle = "retrieve"
        elif np.isclose(best_loss, repair_loss):
            oracle = "intermediate"
        else:
            oracle = "reset"

        representative = group.iloc[0]

        rows.append(
            {
                "chunk_id": chunk_id,
                "patient": representative["patient"],
                "recording": representative["recording"],
                "recording_index": int(
                    representative["recording_index"]
                ),
                "role": representative["role"],
                "event_band": representative["event_band"],
                "origin_event_key": representative[
                    "origin_event_key"
                ],
                "target_label_mean": float(
                    representative["target_label_mean"]
                ),
                "loss_retrieve_alpha0": retrieve_loss,
                "loss_best_interior": repair_loss,
                "best_interior_alpha": float(
                    best_interior_row["alpha"]
                ),
                "loss_reset_alpha1": reset_loss,
                "best_endpoint_loss": endpoint_loss,
                "best_all_loss": best_loss,
                "interior_advantage_vs_endpoints": float(
                    endpoint_loss - repair_loss
                ),
                "oracle_action": oracle,
                "memory_graph_residual_fro": float(
                    representative[
                        "memory_graph_residual_fro"
                    ]
                ),
            }
        )

    output = pd.DataFrame(rows)

    if len(output) != 64:
        raise RuntimeError(
            f"Expected 64 chunk actions, got {len(output)}"
        )

    return output


def paired_event_summary(
    actions: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for event_key, group in actions.groupby(
        "origin_event_key",
        sort=True,
    ):
        positive = group[group["role"].eq("positive")]
        negative = group[group["role"].eq("negative")]

        if len(positive) != 1 or len(negative) != 3:
            raise RuntimeError(
                f"Malformed event group {event_key}: "
                f"positive={len(positive)}, negative={len(negative)}"
            )

        pos = positive.iloc[0]
        neg = negative["interior_advantage_vs_endpoints"].mean()

        rows.append(
            {
                "origin_event_key": event_key,
                "patient": str(pos["patient"]),
                "positive_interior_advantage": float(
                    pos["interior_advantage_vs_endpoints"]
                ),
                "negative_mean_interior_advantage": float(
                    neg
                ),
                "positive_minus_negative_interior_advantage": (
                    float(pos["interior_advantage_vs_endpoints"])
                    - float(neg)
                ),
                "positive_best_interior_alpha": float(
                    pos["best_interior_alpha"]
                ),
            }
        )

    output = pd.DataFrame(rows)

    if len(output) != 16:
        raise RuntimeError(
            f"Expected 16 paired events, got {len(output)}"
        )

    return output


def bootstrap_mean(
    values: np.ndarray,
    seed: int = 20261015,
    repeats: int = 5000,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(values)

    samples = np.empty(repeats, dtype=np.float64)

    for i in range(repeats):
        idx = rng.integers(0, n, size=n)
        samples[i] = values[idx].mean()

    lower, upper = np.quantile(samples, [0.025, 0.975])

    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "n": int(n),
        "bootstrap_repeats": int(repeats),
    }


def main() -> None:
    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(CANDIDATE_PATH)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            "Output directory is non-empty: "
            f"{OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    candidates = pd.read_csv(CANDIDATE_PATH)

    if len(candidates) != 64:
        raise RuntimeError(
            f"Expected 64 candidate chunks, got {len(candidates)}"
        )

    if not candidates["status"].eq("ok").all():
        raise RuntimeError(
            "All candidate chunks must be valid."
        )

    if not candidates["patient"].isin(PATIENTS).all():
        raise RuntimeError("Unexpected patient in candidates.")

    checkpoint_path = locate_checkpoint()
    model, normalizers, checkpoint = load_model_and_normalizers(
        checkpoint_path
    )

    print("\n===== EEG GRAPH-MEMORY INTERPOLATION FEASIBILITY =====")
    print("Split usage: train only")
    print("Validation usage: none in this audit")
    print("Test usage: none")
    print(
        "Status: exploratory only; the backbone was trained under "
        "the earlier V4.2 protocol."
    )
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {DEVICE}")
    print(f"Alpha grid: {ALPHAS}")
    print(
        "Branch semantics: fixed causal graph-memory interpolation; "
        "shared temporal encoder/GRU/readout."
    )

    rows: list[dict] = []

    for _, candidate in candidates.sort_values(
        ["patient", "recording_index", "chunk_id"]
    ).iterrows():
        patient = str(candidate["patient"])

        if patient not in normalizers:
            raise RuntimeError(
                f"Missing normalizer for {patient}"
            )

        rows.extend(
            evaluate_chunk(
                model=model,
                candidate=candidate,
                normalizer=normalizers[patient],
            )
        )

    losses = pd.DataFrame(rows)

    expected_rows = len(candidates) * len(ALPHAS)

    if len(losses) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} loss rows, got {len(losses)}"
        )

    actions = summarize_chunk_actions(losses)
    paired = paired_event_summary(actions)

    alpha_summary = (
        losses.groupby(
            ["role", "event_band", "alpha"],
            dropna=False,
        )
        .agg(
            n=("chunk_id", "size"),
            mean_nll=("target_binary_nll", "mean"),
            median_nll=("target_binary_nll", "median"),
            mean_prediction=(
                "target_prediction_mean",
                "mean",
            ),
        )
        .reset_index()
    )

    action_summary = (
        actions.groupby(
            ["role", "event_band", "oracle_action"],
            dropna=False,
        )
        .size()
        .rename("n_chunks")
        .reset_index()
    )

    interior_by_role = (
        actions.groupby(
            ["role", "event_band"],
            dropna=False,
        )
        .agg(
            n=("chunk_id", "size"),
            mean_interior_advantage=(
                "interior_advantage_vs_endpoints",
                "mean",
            ),
            median_interior_advantage=(
                "interior_advantage_vs_endpoints",
                "median",
            ),
            interior_win_fraction=(
                "interior_advantage_vs_endpoints",
                lambda x: float(np.mean(x > 1e-10)),
            ),
        )
        .reset_index()
    )

    paired_bootstrap = bootstrap_mean(
        paired[
            "positive_minus_negative_interior_advantage"
        ].to_numpy(dtype=np.float64)
    )

    paired_summary = pd.DataFrame(
        [
            {
                "metric": (
                    "positive_minus_matched_negative_"
                    "interior_advantage"
                ),
                **paired_bootstrap,
            }
        ]
    )

    losses.to_csv(
        OUT_DIR / "chunk_alpha_losses.csv",
        index=False,
    )

    actions.to_csv(
        OUT_DIR / "chunk_action_landscape.csv",
        index=False,
    )

    paired.to_csv(
        OUT_DIR / "paired_event_interior_advantage.csv",
        index=False,
    )

    alpha_summary.to_csv(
        OUT_DIR / "alpha_loss_summary.csv",
        index=False,
    )

    action_summary.to_csv(
        OUT_DIR / "action_landscape_summary.csv",
        index=False,
    )

    interior_by_role.to_csv(
        OUT_DIR / "interior_advantage_by_role.csv",
        index=False,
    )

    paired_summary.to_csv(
        OUT_DIR / "paired_interior_advantage_bootstrap.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "EEG train-only exploratory graph-memory interpolation "
            "feasibility audit."
        ),
        "candidate_source": str(CANDIDATE_PATH),
        "checkpoint": str(checkpoint_path),
        "split_usage": "train only",
        "validation_usage": (
            "none in this audit; backbone checkpoint was previously "
            "selected under its earlier V4.2 protocol"
        ),
        "test_usage": "none",
        "alpha_grid": ALPHAS,
        "interior_alphas": INTERIOR_ALPHAS,
        "graph_semantics": {
            "retrieve_alpha0": (
                "Mean old causal adjacency."
            ),
            "reset_alpha1": (
                "Mean recent local causal adjacency."
            ),
            "intermediate": (
                "Convex interpolation between old and local "
                "adjacency; not yet a final Repair operator."
            ),
        },
        "shared_backbone": (
            "Shared graph encoder, temporal GRU state path, and readout; "
            "only adjacency differs across branches."
        ),
        "future_label": (
            "Binary seizure-onset-within-30s target block label."
        ),
        "confirmatory_claim_allowed": False,
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-A ALPHA LOSS SUMMARY =====")
    print(
        alpha_summary.round(6).to_string(index=False)
    )

    print("\n===== EEG-A ACTION LANDSCAPE =====")
    print(
        action_summary.to_string(index=False)
    )

    print("\n===== EEG-A INTERIOR ADVANTAGE BY ROLE =====")
    print(
        interior_by_role.round(6).to_string(index=False)
    )

    print("\n===== EEG-A EVENT-PAIRED INTERIOR ADVANTAGE =====")
    print(
        paired_summary.round(6).to_string(index=False)
    )

    print("\n===== INTERPRETATION RULE =====")
    print(
        "- Positive interior advantage means some intermediate graph "
        "intervention beats both historical and local endpoints."
    )
    print(
        "- This is feasibility evidence only; it cannot select alpha "
        "or establish a real-world final method."
    )
    print(
        "- If interior advantage is absent, do not force a Repair "
        "action into this EEG formulation."
    )

    print(
        "\n[OK] Alpha losses: "
        f"{OUT_DIR / 'chunk_alpha_losses.csv'}"
    )
    print(
        "[OK] Action landscape: "
        f"{OUT_DIR / 'chunk_action_landscape.csv'}"
    )
    print(
        "[OK] Protocol: "
        f"{OUT_DIR / 'protocol.json'}"
    )


if __name__ == "__main__":
    main()
