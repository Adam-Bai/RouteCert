from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.shared_rr_model import SharedRetrieveResetModel


MANIFEST_PATH = (
    ROOT / "metadata" / "chbmit_v2_forward_bridge_manifest.csv"
)

CACHE_ROOT = (
    ROOT / "processed" / "core18_graph_v2_bridge"
)

CHECKPOINT_PATH = (
    ROOT
    / "checkpoints"
    / "shared_rr_v4_pooled_event_matched"
    / "seed_20260701"
    / "best_global_val.pt"
)

OUT_DIR = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "event_phase_risk_curves"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

ACTIVITY_INDEX = 6
EPS = 1e-8

# Distances are measured from a window END to the seizure onset.
# The first two bands reproduce the frozen target and guard protocol.
PHASE_BANDS = [
    ("positive_0_30s", 0.0, 30.0),
    ("guard_30_60s", 30.0, 60.0),
    ("pre_60_90s", 60.0, 90.0),
    ("pre_90_120s", 90.0, 120.0),
    ("pre_120_180s", 120.0, 180.0),
    ("pre_180_300s", 180.0, 300.0),
    ("pre_300_600s", 300.0, 600.0),
]

LOCAL_EVAL_LOW_SEC = 0.0
LOCAL_EVAL_HIGH_SEC = 600.0


def cache_path(patient: str, recording: str) -> Path:
    return CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def transform_features(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=True)
    x[..., ACTIVITY_INDEX] = np.log1p(
        np.clip(x[..., ACTIVITY_INDEX], 0.0, None)
    )
    return x


def infer_onset_from_positive_rows(
    positive_rows: pd.DataFrame,
) -> float:
    positive_rows = positive_rows.sort_values("window_index")

    ends = positive_rows["window_end_sec"].to_numpy(
        dtype=np.float64
    )

    strides = positive_rows["stride_sec"].to_numpy(
        dtype=np.float64
    )

    if len(ends) == 0:
        raise RuntimeError("Empty positive event.")

    stride = float(np.median(strides))

    if np.max(np.abs(strides - stride)) > 1e-6:
        raise RuntimeError(
            f"Inconsistent stride values: {strides}"
        )

    if len(ends) > 1:
        observed_steps = np.diff(ends)

        if np.max(np.abs(observed_steps - stride)) > 1e-6:
            raise RuntimeError(
                f"Positive run is not contiguous: {ends}"
            )

    return float(ends[-1] + stride)


def split_indices_by_sequence(
    sequence_id: np.ndarray,
) -> list[np.ndarray]:
    return [
        np.flatnonzero(sequence_id == sid)
        for sid in np.unique(sequence_id)
    ]


@torch.no_grad()
def predict_full_recording(
    model: SharedRetrieveResetModel,
    patient: str,
    recording: str,
    normalizer: dict,
) -> pd.DataFrame:
    path = cache_path(patient, recording)

    if not path.exists():
        raise FileNotFoundError(f"Missing cache: {path}")

    with np.load(path, allow_pickle=False) as z:
        x = transform_features(z["X"])
        a = z["A"].astype(np.float32)
        window_index = z["window_index"].astype(np.int32)
        window_end_sec = z["window_end_sec"].astype(np.float64)
        sequence_id = z["sequence_id"].astype(np.int32)
        label = z["label"].astype(np.int8)
        eval_include = z["eval_include"].astype(bool)
        is_guard_bridge = z["is_guard_bridge"].astype(bool)

    mean = np.asarray(normalizer["mean"], dtype=np.float32)
    std = np.asarray(normalizer["std"], dtype=np.float32)

    x = (
        (x - mean[None, None, :])
        / std[None, None, :]
    ).astype(np.float32)

    p_reset = np.zeros(len(x), dtype=np.float64)
    p_retrieve = np.zeros(len(x), dtype=np.float64)

    for indices in split_indices_by_sequence(sequence_id):
        x_t = torch.from_numpy(x[indices])
        a_t = torch.from_numpy(a[indices])

        (
            _evidence,
            _reset_states,
            _retrieve_states,
            reset_logits,
            retrieve_logits,
        ) = model.forward_sequence_with_states(x_t, a_t)

        p_reset[indices] = torch.sigmoid(
            reset_logits
        ).cpu().numpy()

        p_retrieve[indices] = torch.sigmoid(
            retrieve_logits
        ).cpu().numpy()

    return pd.DataFrame(
        {
            "patient": patient,
            "recording": recording,
            "window_index": window_index,
            "window_end_sec": window_end_sec,
            "sequence_id": sequence_id,
            "label": label,
            "eval_include": eval_include,
            "is_guard_bridge": is_guard_bridge,
            "p_reset": p_reset,
            "p_retrieve": p_retrieve,
        }
    )


def assign_phase(distance_sec: float) -> str | None:
    for name, low, high in PHASE_BANDS:
        # Positive ends at 2..30; guard at 32..60.
        # Closed high bound gives exact protocol consistency.
        if distance_sec > low and distance_sec <= high:
            return name

    return None


def safe_auprc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")

    return float(average_precision_score(y, p))


def safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")

    return float(roc_auc_score(y, p))


def main() -> None:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {CHECKPOINT_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    model = SharedRetrieveResetModel(
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    normalizers = checkpoint["patient_normalizers"]

    event_groups = manifest[
        manifest["patient"].isin(PATIENTS)
        & manifest["label_type"].eq("positive_preonset")
    ].groupby(
        [
            "patient",
            "recording",
            "split",
            "associated_seizure_index",
        ],
        sort=True,
    )

    prediction_cache: dict[tuple[str, str], pd.DataFrame] = {}

    phase_rows: list[dict] = []
    local_metric_rows: list[dict] = []

    for (
        patient,
        recording,
        split,
        seizure_index,
    ), positive_rows in event_groups:
        patient = str(patient)
        recording = str(recording)
        split = str(split)
        seizure_index = int(seizure_index)

        onset_sec = infer_onset_from_positive_rows(
            positive_rows
        )

        key = (patient, recording)

        if key not in prediction_cache:
            prediction_cache[key] = predict_full_recording(
                model=model,
                patient=patient,
                recording=recording,
                normalizer=normalizers[patient],
            )

        pred = prediction_cache[key].copy()

        pred["distance_to_onset_sec"] = (
            onset_sec - pred["window_end_sec"]
        )

        # Only windows before this event onset.
        pre_event = pred[
            pred["distance_to_onset_sec"] > 0.0
        ].copy()

        pre_event["phase"] = pre_event[
            "distance_to_onset_sec"
        ].map(assign_phase)

        for phase_name, low, high in PHASE_BANDS:
            part = pre_event[
                pre_event["phase"].eq(phase_name)
            ].copy()

            if len(part) == 0:
                continue

            phase_rows.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "split": split,
                    "associated_seizure_index": seizure_index,
                    "onset_sec": onset_sec,
                    "phase": phase_name,
                    "phase_low_sec": low,
                    "phase_high_sec": high,
                    "n_windows": int(len(part)),
                    "n_eval_windows": int(
                        part["eval_include"].sum()
                    ),
                    "n_guard_windows": int(
                        part["is_guard_bridge"].sum()
                    ),
                    "p_reset_mean": float(
                        part["p_reset"].mean()
                    ),
                    "p_reset_median": float(
                        part["p_reset"].median()
                    ),
                    "p_reset_max": float(
                        part["p_reset"].max()
                    ),
                    "p_retrieve_mean": float(
                        part["p_retrieve"].mean()
                    ),
                    "p_retrieve_median": float(
                        part["p_retrieve"].median()
                    ),
                    "p_retrieve_max": float(
                        part["p_retrieve"].max()
                    ),
                }
            )

        # Local ranking task:
        # positive = frozen 0--30 s target;
        # negatives = 60--600 s pre-event region.
        # Guard 30--60 sec remains excluded.
        local = pre_event[
            (
                (
                    pre_event["distance_to_onset_sec"]
                    > LOCAL_EVAL_LOW_SEC
                )
                & (
                    pre_event["distance_to_onset_sec"]
                    <= 30.0
                )
            )
            |
            (
                (
                    pre_event["distance_to_onset_sec"]
                    > 60.0
                )
                & (
                    pre_event["distance_to_onset_sec"]
                    <= LOCAL_EVAL_HIGH_SEC
                )
            )
        ].copy()

        local_y = (
            local["distance_to_onset_sec"].to_numpy()
            <= 30.0
        ).astype(np.int8)

        for branch in ["reset", "retrieve"]:
            p = local[f"p_{branch}"].to_numpy(
                dtype=np.float64
            )

            local_metric_rows.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "split": split,
                    "associated_seizure_index": seizure_index,
                    "onset_sec": onset_sec,
                    "branch": branch,
                    "n_local_windows": int(len(local)),
                    "n_positive": int(local_y.sum()),
                    "n_negative": int(
                        len(local_y) - local_y.sum()
                    ),
                    "local_0_30_vs_60_600_auroc": safe_auroc(
                        local_y,
                        p,
                    ),
                    "local_0_30_vs_60_600_auprc": safe_auprc(
                        local_y,
                        p,
                    ),
                    "positive_mean_probability": float(
                        p[local_y == 1].mean()
                    ),
                    "negative_mean_probability": float(
                        p[local_y == 0].mean()
                    ),
                    "positive_minus_negative": float(
                        p[local_y == 1].mean()
                        - p[local_y == 0].mean()
                    ),
                }
            )

    phase = pd.DataFrame(phase_rows)
    local_metrics = pd.DataFrame(local_metric_rows)

    phase.to_csv(
        OUT_DIR / "event_phase_scores.csv",
        index=False,
    )

    local_metrics.to_csv(
        OUT_DIR / "event_local_ranking_metrics.csv",
        index=False,
    )

    print("\n===== EVENT-PHASE RISK SUMMARY =====")

    for split in ["train", "val", "test"]:
        subset = phase[phase["split"].eq(split)].copy()

        if len(subset) == 0:
            continue

        summary = (
            subset.groupby("phase", as_index=False)
            .agg(
                n_events=("recording", "size"),
                p_reset_mean=("p_reset_mean", "mean"),
                p_retrieve_mean=("p_retrieve_mean", "mean"),
                p_reset_max_mean=("p_reset_max", "mean"),
                p_retrieve_max_mean=("p_retrieve_max", "mean"),
            )
        )

        order = {name: i for i, (name, _, _) in enumerate(PHASE_BANDS)}
        summary["phase_order"] = summary["phase"].map(order)
        summary = summary.sort_values("phase_order")

        print(f"\n--- {split.upper()} ---")
        print(
            summary.drop(columns="phase_order").to_string(
                index=False
            )
        )

    print("\n===== EVENT-LOCAL RANKING SUMMARY =====")

    for split in ["train", "val", "test"]:
        subset = local_metrics[
            local_metrics["split"].eq(split)
        ].copy()

        if len(subset) == 0:
            continue

        summary = (
            subset.groupby("branch", as_index=False)
            .agg(
                n_events=("recording", "size"),
                mean_local_auroc=(
                    "local_0_30_vs_60_600_auroc",
                    "mean",
                ),
                median_local_auroc=(
                    "local_0_30_vs_60_600_auroc",
                    "median",
                ),
                mean_local_auprc=(
                    "local_0_30_vs_60_600_auprc",
                    "mean",
                ),
                mean_positive_minus_negative=(
                    "positive_minus_negative",
                    "mean",
                ),
                n_events_positive_direction=(
                    "positive_minus_negative",
                    lambda x: int((x > 0.0).sum()),
                ),
            )
        )

        print(f"\n--- {split.upper()} ---")
        print(summary.to_string(index=False))

    print("\n===== TEST EVENT-LOCAL DETAIL =====")
    print(
        local_metrics[
            local_metrics["split"].eq("test")
        ].sort_values(
            ["patient", "recording", "branch"]
        ).to_string(index=False)
    )

    print(f"\n[OK] Saved: {OUT_DIR / 'event_phase_scores.csv'}")
    print(
        f"[OK] Saved: "
        f"{OUT_DIR / 'event_local_ranking_metrics.csv'}"
    )


if __name__ == "__main__":
    main()
