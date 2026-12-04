from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    ROOT / "metadata" / "chbmit_v2_forward_bridge_manifest.csv"
)

CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"

OUT_DIR = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "loo_direction_magnitude_compatibility"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

ACTIVITY_INDEX = 6
EPS = 1e-8

# 15 windows x 2 s = current 30 s local transition.
RECENT_WINDOWS = 15

# 120 windows x 2 s = 240 s historical baseline.
BASELINE_WINDOWS = 120

MIN_HISTORY_WINDOWS = RECENT_WINDOWS + BASELINE_WINDOWS

# Event-local diagnostic range.
LOCAL_POS_LOW_SEC = 0.0
LOCAL_POS_HIGH_SEC = 30.0
LOCAL_NEG_LOW_SEC = 60.0
LOCAL_NEG_HIGH_SEC = 600.0

MAGNITUDE_RATIO_CAP = 3.0


def cache_path(patient: str, recording: str) -> Path:
    return CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def transform_features(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=True)
    x[..., ACTIVITY_INDEX] = np.log1p(
        np.clip(x[..., ACTIVITY_INDEX], 0.0, None)
    )
    return x


def upper_triangle(a: np.ndarray) -> np.ndarray:
    n_nodes = a.shape[-1]
    i, j = np.triu_indices(n_nodes, k=1)
    return a[:, i, j]


def descriptor_per_window(
    x: np.ndarray,
    a: np.ndarray,
) -> np.ndarray:
    """
    Stable low-dimensional graph-state descriptor.

    It deliberately avoids edge-wise normalization, because sparse top-K
    adjacency matrices create near-zero edge variances.
    """
    x_mean = x.mean(axis=1)
    x_std = x.std(axis=1)

    edges = upper_triangle(a)

    edge_mean = edges.mean(axis=1, keepdims=True)
    edge_std = edges.std(axis=1, keepdims=True)
    edge_q90 = np.quantile(edges, 0.90, axis=1)[:, None]

    degree = a.sum(axis=2)

    degree_mean = degree.mean(axis=1, keepdims=True)
    degree_std = degree.std(axis=1, keepdims=True)

    fro_norm = np.sqrt(
        np.square(a).sum(axis=(1, 2))
    )[:, None] / np.sqrt(float(a.shape[1] * a.shape[2]))

    return np.concatenate(
        [
            x_mean,
            x_std,
            edge_mean,
            edge_std,
            edge_q90,
            degree_mean,
            degree_std,
            fro_norm,
        ],
        axis=1,
    ).astype(np.float64)


def robust_patient_scale(
    descriptors: list[np.ndarray],
) -> np.ndarray:
    values = np.concatenate(descriptors, axis=0)

    median = np.median(values, axis=0)

    mad = np.median(
        np.abs(values - median[None, :]),
        axis=0,
    )

    scale = 1.4826 * mad

    floor = 0.05 * np.maximum(
        np.abs(median),
        1e-3,
    )

    return np.maximum(scale, floor)


def split_by_sequence(
    sequence_id: np.ndarray,
) -> list[np.ndarray]:
    return [
        np.flatnonzero(sequence_id == sid)
        for sid in np.unique(sequence_id)
    ]


def rolling_causal_innovation(
    descriptor: np.ndarray,
    patient_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    At window t:

        recent_t   = mean(desc[t-14 : t])
        baseline_t = mean(desc[t-134 : t-15])

    Thus every innovation score uses only information at or before t.

    Returns:
        direction[t] : unit innovation vector u_t
        magnitude[t] : || standardized innovation ||
    """
    n_windows, n_dims = descriptor.shape

    directions = np.full(
        (n_windows, n_dims),
        np.nan,
        dtype=np.float64,
    )

    magnitudes = np.full(
        n_windows,
        np.nan,
        dtype=np.float64,
    )

    cumulative = np.vstack(
        [
            np.zeros((1, n_dims), dtype=np.float64),
            np.cumsum(descriptor, axis=0),
        ]
    )

    for end in range(MIN_HISTORY_WINDOWS - 1, n_windows):
        recent_start = end - RECENT_WINDOWS + 1
        baseline_start = recent_start - BASELINE_WINDOWS
        baseline_end = recent_start

        recent_mean = (
            cumulative[end + 1] - cumulative[recent_start]
        ) / RECENT_WINDOWS

        baseline_mean = (
            cumulative[baseline_end] - cumulative[baseline_start]
        ) / BASELINE_WINDOWS

        raw_delta = (
            recent_mean - baseline_mean
        ) / patient_scale

        raw_delta = np.clip(raw_delta, -8.0, 8.0)

        magnitude = float(np.linalg.norm(raw_delta))

        if magnitude > EPS:
            directions[end] = raw_delta / magnitude
            magnitudes[end] = magnitude

    return directions, magnitudes


def infer_onset_from_positive_rows(
    positive_rows: pd.DataFrame,
) -> float:
    rows = positive_rows.sort_values("window_index")

    ends = rows["window_end_sec"].to_numpy(
        dtype=np.float64
    )

    strides = rows["stride_sec"].to_numpy(
        dtype=np.float64
    )

    if len(ends) != 15:
        raise RuntimeError(
            f"Expected 15 positive windows, got {len(ends)}"
        )

    stride = float(np.median(strides))

    if np.max(np.abs(strides - stride)) > 1e-6:
        raise RuntimeError(
            f"Inconsistent stride: {strides}"
        )

    if np.max(np.abs(np.diff(ends) - stride)) > 1e-6:
        raise RuntimeError(
            f"Non-contiguous positive run: {ends}"
        )

    return float(ends[-1] + stride)


def load_recording(
    patient: str,
    recording: str,
) -> dict[str, np.ndarray]:
    path = cache_path(patient, recording)

    if not path.exists():
        raise FileNotFoundError(f"Missing cache: {path}")

    with np.load(path, allow_pickle=False) as z:
        return {
            "x": transform_features(z["X"]),
            "a": z["A"].astype(np.float32),
            "label": z["label"].astype(np.int8),
            "eval_include": z["eval_include"].astype(bool),
            "window_index": z["window_index"].astype(np.int32),
            "window_end_sec": z["window_end_sec"].astype(
                np.float64
            ),
            "sequence_id": z["sequence_id"].astype(np.int32),
        }


def build_innovations(
    record: dict[str, np.ndarray],
    patient_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    descriptor = descriptor_per_window(
        record["x"],
        record["a"],
    )

    all_direction = np.full_like(
        descriptor,
        np.nan,
        dtype=np.float64,
    )

    all_magnitude = np.full(
        len(descriptor),
        np.nan,
        dtype=np.float64,
    )

    for indices in split_by_sequence(record["sequence_id"]):
        direction, magnitude = rolling_causal_innovation(
            descriptor[indices],
            patient_scale,
        )

        all_direction[indices] = direction
        all_magnitude[indices] = magnitude

    return all_direction, all_magnitude


def safe_auroc(
    y: np.ndarray,
    score: np.ndarray,
) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")

    return float(roc_auc_score(y, score))


def safe_auprc(
    y: np.ndarray,
    score: np.ndarray,
) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")

    return float(average_precision_score(y, score))


def event_key(
    patient: str,
    recording: str,
    seizure_index: int,
) -> tuple[str, str, int]:
    return (
        str(patient),
        str(recording),
        int(seizure_index),
    )


def make_scores(
    directions: np.ndarray,
    magnitudes: np.ndarray,
    prototypes: np.ndarray,
    magnitude_reference: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      compatibility: raw maximum cosine in [-1, 1]
      magnitude_ratio: clipped m_t / m_ref
      compat_x_magnitude: max(0, compatibility) * magnitude_ratio
    """
    n = len(directions)

    compatibility = np.full(n, np.nan, dtype=np.float64)
    magnitude_ratio = np.full(n, np.nan, dtype=np.float64)
    compat_x_magnitude = np.full(n, np.nan, dtype=np.float64)

    valid = (
        np.isfinite(directions).all(axis=1)
        & np.isfinite(magnitudes)
    )

    if not valid.any():
        return compatibility, magnitude_ratio, compat_x_magnitude

    compatibility[valid] = np.max(
        directions[valid] @ prototypes.T,
        axis=1,
    )

    magnitude_ratio[valid] = np.minimum(
        magnitudes[valid] / max(magnitude_reference, EPS),
        MAGNITUDE_RATIO_CAP,
    )

    compat_x_magnitude[valid] = (
        np.maximum(compatibility[valid], 0.0)
        * magnitude_ratio[valid]
    )

    return compatibility, magnitude_ratio, compat_x_magnitude


def summarize_scope(
    frame: pd.DataFrame,
    split: str,
    patient: str,
    scope: str,
    score_column: str,
    recording: str | None = None,
    seizure_index: int | None = None,
) -> dict:
    valid = frame[
        np.isfinite(frame[score_column])
    ].copy()

    y = valid["label_for_metric"].to_numpy(dtype=np.int8)
    score = valid[score_column].to_numpy(dtype=np.float64)

    positive = score[y == 1]
    negative = score[y == 0]

    return {
        "split": split,
        "patient": patient,
        "recording": recording,
        "associated_seizure_index": seizure_index,
        "scope": scope,
        "score_name": score_column,
        "n_windows": int(len(valid)),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
        "positive_prevalence": (
            float(y.mean()) if len(y) else float("nan")
        ),
        "auroc": safe_auroc(y, score),
        "auprc": safe_auprc(y, score),
        "positive_mean_score": (
            float(positive.mean())
            if len(positive)
            else float("nan")
        ),
        "negative_mean_score": (
            float(negative.mean())
            if len(negative)
            else float("nan")
        ),
        "positive_minus_negative": (
            float(positive.mean() - negative.mean())
            if len(positive) and len(negative)
            else float("nan")
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_PATH)

    records_meta = (
        manifest[
            manifest["patient"].isin(PATIENTS)
            & manifest["forward_include"].astype(bool)
        ][
            ["patient", "recording", "split"]
        ]
        .drop_duplicates()
        .sort_values(["patient", "recording"])
        .reset_index(drop=True)
    )

    record_cache: dict[
        tuple[str, str],
        dict[str, np.ndarray],
    ] = {}

    for _, row in records_meta.iterrows():
        patient = str(row["patient"])
        recording = str(row["recording"])

        record_cache[(patient, recording)] = load_recording(
            patient,
            recording,
        )

    # ------------------------------------------------------------
    # Patient-only scaling, fitted on training recordings.
    # ------------------------------------------------------------
    patient_scales: dict[str, np.ndarray] = {}

    for patient in PATIENTS:
        descriptors = []

        patient_train = records_meta[
            (records_meta["patient"] == patient)
            & records_meta["split"].eq("train")
        ]

        for _, row in patient_train.iterrows():
            record = record_cache[
                (patient, str(row["recording"]))
            ]

            descriptors.append(
                descriptor_per_window(
                    record["x"],
                    record["a"],
                )
            )

        patient_scales[patient] = robust_patient_scale(
            descriptors
        )

    # ------------------------------------------------------------
    # Causal innovations for every recording.
    # ------------------------------------------------------------
    direction_cache: dict[
        tuple[str, str],
        np.ndarray,
    ] = {}

    magnitude_cache: dict[
        tuple[str, str],
        np.ndarray,
    ] = {}

    for key, record in record_cache.items():
        patient, _ = key

        direction, magnitude = build_innovations(
            record,
            patient_scales[patient],
        )

        direction_cache[key] = direction
        magnitude_cache[key] = magnitude

    # ------------------------------------------------------------
    # Build one causal prototype for each training seizure event.
    # ------------------------------------------------------------
    train_event_groups = manifest[
        manifest["patient"].isin(PATIENTS)
        & manifest["split"].eq("train")
        & manifest["label_type"].eq("positive_preonset")
    ].groupby(
        [
            "patient",
            "recording",
            "associated_seizure_index",
        ],
        sort=True,
    )

    prototype_vectors: dict[
        tuple[str, str, int],
        np.ndarray,
    ] = {}

    prototype_magnitudes: dict[
        tuple[str, str, int],
        float,
    ] = {}

    prototype_rows = []

    for (
        patient,
        recording,
        seizure_index,
    ), positive_rows in train_event_groups:
        patient = str(patient)
        recording = str(recording)
        seizure_index = int(seizure_index)

        key = (patient, recording)
        record = record_cache[key]

        lookup = {
            int(window): pos
            for pos, window in enumerate(record["window_index"])
        }

        positive_windows = positive_rows[
            "window_index"
        ].to_numpy(dtype=np.int32)

        positions = np.asarray(
            [lookup[int(window)] for window in positive_windows],
            dtype=np.int32,
        )

        event_direction = direction_cache[key][positions]
        event_magnitude = magnitude_cache[key][positions]

        valid = (
            np.isfinite(event_direction).all(axis=1)
            & np.isfinite(event_magnitude)
        )

        if int(valid.sum()) < 5:
            raise RuntimeError(
                f"Too few causal vectors for {patient}/{recording}/"
                f"event={seizure_index}: {int(valid.sum())}"
            )

        prototype = event_direction[valid].mean(axis=0)
        prototype_norm = float(np.linalg.norm(prototype))

        if prototype_norm <= EPS:
            raise RuntimeError(
                f"Degenerate prototype: {patient}/{recording}/"
                f"event={seizure_index}"
            )

        prototype = prototype / prototype_norm

        key_event = event_key(
            patient,
            recording,
            seizure_index,
        )

        prototype_vectors[key_event] = prototype
        prototype_magnitudes[key_event] = float(
            np.median(event_magnitude[valid])
        )

        prototype_rows.append(
            {
                "patient": patient,
                "recording": recording,
                "associated_seizure_index": seizure_index,
                "n_positive_windows": int(len(positions)),
                "n_valid_causal_vectors": int(valid.sum()),
                "prototype_positive_magnitude_median": float(
                    np.median(event_magnitude[valid])
                ),
            }
        )

    prototypes_df = pd.DataFrame(prototype_rows)

    # ------------------------------------------------------------
    # Build strict prototype banks.
    #
    # For val/test: all train events of that patient.
    # For a train event: exclude its own event prototype.
    # ------------------------------------------------------------
    patient_event_keys: dict[
        str,
        list[tuple[str, str, int]],
    ] = {
        patient: [] for patient in PATIENTS
    }

    for key_event in prototype_vectors:
        patient_event_keys[key_event[0]].append(key_event)

    for patient in PATIENTS:
        patient_event_keys[patient] = sorted(
            patient_event_keys[patient]
        )

    # ------------------------------------------------------------
    # Score all val/test trajectories.
    # ------------------------------------------------------------
    prediction_frames = []
    metrics_rows = []

    for _, meta in records_meta.iterrows():
        patient = str(meta["patient"])
        recording = str(meta["recording"])
        split = str(meta["split"])

        # Train trajectories are intentionally not used in full-trajectory
        # metrics because they would require recording-specific LOO banks.
        if split == "train":
            continue

        candidate_keys = patient_event_keys[patient]

        prototype_bank = np.stack(
            [prototype_vectors[k] for k in candidate_keys],
            axis=0,
        )

        magnitude_reference = float(
            np.median(
                [prototype_magnitudes[k] for k in candidate_keys]
            )
        )

        key = (patient, recording)

        compatibility, magnitude_ratio, compat_x_magnitude = (
            make_scores(
                directions=direction_cache[key],
                magnitudes=magnitude_cache[key],
                prototypes=prototype_bank,
                magnitude_reference=magnitude_reference,
            )
        )

        record = record_cache[key]

        pred = pd.DataFrame(
            {
                "patient": patient,
                "recording": recording,
                "split": split,
                "window_index": record["window_index"],
                "window_end_sec": record["window_end_sec"],
                "sequence_id": record["sequence_id"],
                "label": record["label"],
                "eval_include": record["eval_include"],
                "causal_compatibility": compatibility,
                "causal_innovation_magnitude": magnitude_cache[key],
                "causal_magnitude_ratio": magnitude_ratio,
                "causal_compat_x_magnitude": compat_x_magnitude,
                "prototype_bank_size": len(candidate_keys),
                "magnitude_reference": magnitude_reference,
            }
        )

        prediction_frames.append(pred)

        eval_frame = pred[
            pred["eval_include"]
        ].copy()

        eval_frame["label_for_metric"] = eval_frame["label"]

        for score_name in [
            "causal_compatibility",
            "causal_compat_x_magnitude",
        ]:
            metrics_rows.append(
                summarize_scope(
                    frame=eval_frame,
                    split=split,
                    patient=patient,
                    scope="full_trajectory",
                    score_column=score_name,
                )
            )

    # ------------------------------------------------------------
    # Train/val/test event-local metrics.
    #
    # Train events use leave-one-event-out prototype banks.
    # Val/test use all train prototypes.
    # ------------------------------------------------------------
    all_event_groups = manifest[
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

    local_prediction_frames = []

    for (
        patient,
        recording,
        split,
        seizure_index,
    ), positive_rows in all_event_groups:
        patient = str(patient)
        recording = str(recording)
        split = str(split)
        seizure_index = int(seizure_index)

        own_event_key = event_key(
            patient,
            recording,
            seizure_index,
        )

        if split == "train":
            candidate_keys = [
                k
                for k in patient_event_keys[patient]
                if k != own_event_key
            ]
        else:
            candidate_keys = patient_event_keys[patient]

        if len(candidate_keys) == 0:
            raise RuntimeError(
                f"No strict prototype bank for "
                f"{patient}/{recording}/event={seizure_index}"
            )

        prototype_bank = np.stack(
            [prototype_vectors[k] for k in candidate_keys],
            axis=0,
        )

        magnitude_reference = float(
            np.median(
                [prototype_magnitudes[k] for k in candidate_keys]
            )
        )

        key = (patient, recording)

        compatibility, magnitude_ratio, compat_x_magnitude = (
            make_scores(
                directions=direction_cache[key],
                magnitudes=magnitude_cache[key],
                prototypes=prototype_bank,
                magnitude_reference=magnitude_reference,
            )
        )

        onset_sec = infer_onset_from_positive_rows(
            positive_rows
        )

        record = record_cache[key]

        local = pd.DataFrame(
            {
                "patient": patient,
                "recording": recording,
                "split": split,
                "associated_seizure_index": seizure_index,
                "window_index": record["window_index"],
                "window_end_sec": record["window_end_sec"],
                "causal_compatibility": compatibility,
                "causal_innovation_magnitude": magnitude_cache[key],
                "causal_magnitude_ratio": magnitude_ratio,
                "causal_compat_x_magnitude": compat_x_magnitude,
            }
        )

        distance = onset_sec - local["window_end_sec"]

        local_mask = (
            (
                (distance > LOCAL_POS_LOW_SEC)
                & (distance <= LOCAL_POS_HIGH_SEC)
            )
            |
            (
                (distance > LOCAL_NEG_LOW_SEC)
                & (distance <= LOCAL_NEG_HIGH_SEC)
            )
        )

        local = local[local_mask].copy()

        local["distance_to_onset_sec"] = (
            onset_sec - local["window_end_sec"]
        )

        local["label_for_metric"] = (
            local["distance_to_onset_sec"]
            <= LOCAL_POS_HIGH_SEC
        ).astype(np.int8)

        local["prototype_bank_size"] = len(candidate_keys)
        local["magnitude_reference"] = magnitude_reference

        local_prediction_frames.append(local)

        for score_name in [
            "causal_compatibility",
            "causal_compat_x_magnitude",
        ]:
            metrics_rows.append(
                summarize_scope(
                    frame=local,
                    split=split,
                    patient=patient,
                    recording=recording,
                    seizure_index=seizure_index,
                    scope="event_local_0_30_vs_60_600",
                    score_column=score_name,
                )
            )

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    local_predictions = pd.concat(
        local_prediction_frames,
        ignore_index=True,
    )

    metrics = pd.DataFrame(metrics_rows)

    prototypes_df.to_csv(
        OUT_DIR / "training_event_prototypes.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "val_test_full_trajectory_predictions.csv",
        index=False,
    )

    local_predictions.to_csv(
        OUT_DIR / "event_local_predictions.csv",
        index=False,
    )

    metrics.to_csv(
        OUT_DIR / "loo_direction_magnitude_metrics.csv",
        index=False,
    )

    print("\n===== STRICT TRAINING PROTOTYPE BANK =====")
    print(
        prototypes_df.groupby(
            "patient",
            as_index=False,
        ).agg(
            n_train_event_prototypes=(
                "recording",
                "size",
            ),
            median_positive_magnitude=(
                "prototype_positive_magnitude_median",
                "median",
            ),
        ).to_string(index=False)
    )

    print("\n===== VAL/TEST FULL-TRAJECTORY METRICS =====")
    full = metrics[
        metrics["scope"].eq("full_trajectory")
    ].copy()

    print(
        full.sort_values(
            ["split", "patient", "score_name"]
        ).to_string(index=False)
    )

    print("\n===== TEST EVENT-LOCAL METRICS =====")
    test_local = metrics[
        metrics["split"].eq("test")
        & metrics["scope"].eq(
            "event_local_0_30_vs_60_600"
        )
    ].copy()

    print(
        test_local.sort_values(
            [
                "patient",
                "recording",
                "score_name",
            ]
        ).to_string(index=False)
    )

    print("\n===== EVENT-LOCAL SUMMARY BY SPLIT / SCORE =====")
    local_summary = (
        metrics[
            metrics["scope"].eq(
                "event_local_0_30_vs_60_600"
            )
        ]
        .groupby(
            ["split", "score_name"],
            as_index=False,
        )
        .agg(
            n_events=("recording", "size"),
            n_scored_events=(
                "auroc",
                lambda x: int(np.isfinite(x).sum()),
            ),
            mean_auroc=("auroc", "mean"),
            median_auroc=("auroc", "median"),
            mean_auprc=("auprc", "mean"),
            mean_margin=("positive_minus_negative", "mean"),
            n_positive_margin=(
                "positive_minus_negative",
                lambda x: int((x > 0.0).sum()),
            ),
        )
    )

    print(local_summary.to_string(index=False))

    print(f"\n[OK] Saved: {OUT_DIR / 'training_event_prototypes.csv'}")
    print(
        f"[OK] Saved: "
        f"{OUT_DIR / 'val_test_full_trajectory_predictions.csv'}"
    )
    print(
        f"[OK] Saved: "
        f"{OUT_DIR / 'event_local_predictions.csv'}"
    )
    print(
        f"[OK] Saved: "
        f"{OUT_DIR / 'loo_direction_magnitude_metrics.csv'}"
    )


if __name__ == "__main__":
    main()
