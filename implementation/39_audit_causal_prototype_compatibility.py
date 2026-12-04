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
    / "causal_prototype_compatibility"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

ACTIVITY_INDEX = 6
EPS = 1e-8

# Current 30-second transition summary: 15 windows x 2-second stride.
RECENT_WINDOWS = 15

# Baseline starts 30 seconds before the current short window and extends
# 240 seconds further back. Total history needed: 270 seconds.
BASELINE_WINDOWS = 120

# Full causal context needed before a score is available.
MIN_HISTORY_WINDOWS = RECENT_WINDOWS + BASELINE_WINDOWS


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
    Stable low-dimensional descriptor. No edge-wise variance division.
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

    floor = 0.05 * np.maximum(np.abs(median), 1e-3)

    return np.maximum(scale, floor)


def rolling_causal_innovation(
    descriptor: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """
    At time t:

      recent  = mean(desc[t-14:t])
      baseline = mean(desc[t-134:t-15])

    Thus every score depends only on windows ending at or before t.
    """
    n, d = descriptor.shape
    output = np.full((n, d), np.nan, dtype=np.float64)

    csum = np.vstack(
        [
            np.zeros((1, d), dtype=np.float64),
            np.cumsum(descriptor, axis=0),
        ]
    )

    for end in range(MIN_HISTORY_WINDOWS - 1, n):
        recent_start = end - RECENT_WINDOWS + 1
        baseline_start = recent_start - BASELINE_WINDOWS
        baseline_end = recent_start

        recent_mean = (
            csum[end + 1] - csum[recent_start]
        ) / RECENT_WINDOWS

        baseline_mean = (
            csum[baseline_end] - csum[baseline_start]
        ) / BASELINE_WINDOWS

        delta = (recent_mean - baseline_mean) / scale
        delta = np.clip(delta, -8.0, 8.0)

        norm = np.linalg.norm(delta)

        if norm > EPS:
            output[end] = delta / norm

    return output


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

    stride = float(np.median(strides))

    if len(ends) != 15:
        raise RuntimeError(
            f"Expected 15 positive windows, got {len(ends)}"
        )

    if np.max(np.abs(np.diff(ends) - stride)) > 1e-6:
        raise RuntimeError(
            f"Non-contiguous positive event: {ends}"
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


def split_by_sequence(
    sequence_id: np.ndarray,
) -> list[np.ndarray]:
    return [
        np.flatnonzero(sequence_id == sid)
        for sid in np.unique(sequence_id)
    ]


def build_recording_innovations(
    record: dict[str, np.ndarray],
    scale: np.ndarray,
) -> np.ndarray:
    descriptor = descriptor_per_window(
        record["x"],
        record["a"],
    )

    output = np.full_like(
        descriptor,
        np.nan,
        dtype=np.float64,
    )

    for idx in split_by_sequence(record["sequence_id"]):
        output[idx] = rolling_causal_innovation(
            descriptor[idx],
            scale,
        )

    return output


def cosine_scores(
    innovations: np.ndarray,
    prototypes: np.ndarray,
) -> np.ndarray:
    scores = np.full(
        len(innovations),
        np.nan,
        dtype=np.float64,
    )

    valid = np.isfinite(innovations).all(axis=1)

    if valid.any():
        scores[valid] = np.max(
            innovations[valid] @ prototypes.T,
            axis=1,
        )

    return scores


def safe_auroc(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")

    return float(roc_auc_score(y, score))


def safe_auprc(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")

    return float(average_precision_score(y, score))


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
    )

    record_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for _, row in records_meta.iterrows():
        patient = str(row["patient"])
        recording = str(row["recording"])

        record_cache[(patient, recording)] = load_recording(
            patient,
            recording,
        )

    patient_scales: dict[str, np.ndarray] = {}

    for patient in PATIENTS:
        train_descriptors = []

        patient_train = records_meta[
            (records_meta["patient"] == patient)
            & records_meta["split"].eq("train")
        ]

        for _, row in patient_train.iterrows():
            record = record_cache[
                (patient, str(row["recording"]))
            ]

            train_descriptors.append(
                descriptor_per_window(
                    record["x"],
                    record["a"],
                )
            )

        patient_scales[patient] = robust_patient_scale(
            train_descriptors
        )

    innovations: dict[tuple[str, str], np.ndarray] = {}

    for key, record in record_cache.items():
        patient, _ = key
        innovations[key] = build_recording_innovations(
            record,
            patient_scales[patient],
        )

    train_events = manifest[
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

    patient_prototypes: dict[str, list[np.ndarray]] = {
        patient: [] for patient in PATIENTS
    }

    prototype_rows = []

    for (
        patient,
        recording,
        seizure_index,
    ), positive_rows in train_events:
        patient = str(patient)
        recording = str(recording)
        seizure_index = int(seizure_index)

        record = record_cache[(patient, recording)]

        positive_index = positive_rows[
            "window_index"
        ].to_numpy(dtype=np.int32)

        lookup = {
            int(w): i
            for i, w in enumerate(record["window_index"])
        }

        positions = np.asarray(
            [lookup[int(w)] for w in positive_index],
            dtype=np.int32,
        )

        event_vectors = innovations[(patient, recording)][
            positions
        ]

        valid = np.isfinite(event_vectors).all(axis=1)

        if valid.sum() < 5:
            raise RuntimeError(
                f"Too few causal innovation vectors in "
                f"{patient}/{recording}/event={seizure_index}: "
                f"{valid.sum()}"
            )

        prototype = event_vectors[valid].mean(axis=0)
        prototype /= max(np.linalg.norm(prototype), EPS)

        patient_prototypes[patient].append(prototype)

        prototype_rows.append(
            {
                "patient": patient,
                "recording": recording,
                "associated_seizure_index": seizure_index,
                "n_positive_windows": len(positions),
                "n_valid_causal_vectors": int(valid.sum()),
            }
        )

    prototype_arrays = {
        patient: np.stack(vectors, axis=0)
        for patient, vectors in patient_prototypes.items()
    }

    prediction_rows = []

    for _, meta in records_meta.iterrows():
        patient = str(meta["patient"])
        recording = str(meta["recording"])
        split = str(meta["split"])

        record = record_cache[(patient, recording)]

        score = cosine_scores(
            innovations[(patient, recording)],
            prototype_arrays[patient],
        )

        prediction_rows.append(
            pd.DataFrame(
                {
                    "patient": patient,
                    "recording": recording,
                    "split": split,
                    "window_index": record["window_index"],
                    "window_end_sec": record["window_end_sec"],
                    "sequence_id": record["sequence_id"],
                    "label": record["label"],
                    "eval_include": record["eval_include"],
                    "causal_prototype_compatibility": score,
                }
            )
        )

    predictions = pd.concat(
        prediction_rows,
        ignore_index=True,
    )

    predictions.to_csv(
        OUT_DIR / "causal_prototype_predictions.csv",
        index=False,
    )

    metric_rows = []

    for split in ["train", "val", "test"]:
        subset = predictions[
            predictions["split"].eq(split)
            & predictions["eval_include"]
            & np.isfinite(
                predictions["causal_prototype_compatibility"]
            )
        ].copy()

        for patient in PATIENTS:
            p = subset[subset["patient"].eq(patient)]

            if len(p) == 0:
                continue

            y = p["label"].to_numpy(dtype=np.int8)
            s = p[
                "causal_prototype_compatibility"
            ].to_numpy(dtype=np.float64)

            metric_rows.append(
                {
                    "split": split,
                    "patient": patient,
                    "scope": "full_trajectory",
                    "n_windows": len(p),
                    "n_positive": int(y.sum()),
                    "auroc": safe_auroc(y, s),
                    "auprc": safe_auprc(y, s),
                    "positive_mean_score": float(s[y == 1].mean()),
                    "negative_mean_score": float(s[y == 0].mean()),
                    "positive_minus_negative": float(
                        s[y == 1].mean() - s[y == 0].mean()
                    ),
                }
            )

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

        onset = infer_onset_from_positive_rows(positive_rows)

        event_pred = predictions[
            (predictions["patient"] == patient)
            & (predictions["recording"] == recording)
        ].copy()

        dist = onset - event_pred["window_end_sec"]

        local_mask = (
            ((dist > 0.0) & (dist <= 30.0))
            | ((dist > 60.0) & (dist <= 600.0))
        )

        local = event_pred[
            local_mask
            & np.isfinite(
                event_pred["causal_prototype_compatibility"]
            )
        ].copy()

        y = (onset - local["window_end_sec"] <= 30.0).to_numpy(
            dtype=np.int8
        )

        s = local[
            "causal_prototype_compatibility"
        ].to_numpy(dtype=np.float64)

        metric_rows.append(
            {
                "split": split,
                "patient": patient,
                "recording": recording,
                "associated_seizure_index": seizure_index,
                "scope": "event_local_0_30_vs_60_600",
                "n_windows": len(local),
                "n_positive": int(y.sum()),
                "auroc": safe_auroc(y, s),
                "auprc": safe_auprc(y, s),
                "positive_mean_score": float(s[y == 1].mean()),
                "negative_mean_score": float(s[y == 0].mean()),
                "positive_minus_negative": float(
                    s[y == 1].mean() - s[y == 0].mean()
                ),
            }
        )

    metrics = pd.DataFrame(metric_rows)

    metrics.to_csv(
        OUT_DIR / "causal_prototype_metrics.csv",
        index=False,
    )

    print("\n===== CAUSAL PROTOTYPE LIBRARY =====")
    print(
        pd.DataFrame(prototype_rows)
        .groupby("patient", as_index=False)
        .agg(
            n_training_event_prototypes=(
                "recording",
                "size",
            ),
            mean_valid_vectors=(
                "n_valid_causal_vectors",
                "mean",
            ),
        )
        .to_string(index=False)
    )

    print("\n===== FULL-TRAJECTORY METRICS =====")
    print(
        metrics[
            metrics["scope"].eq("full_trajectory")
        ]
        .sort_values(["split", "patient"])
        .to_string(index=False)
    )

    print("\n===== TEST EVENT-LOCAL METRICS =====")
    print(
        metrics[
            (metrics["split"] == "test")
            & metrics["scope"].eq(
                "event_local_0_30_vs_60_600"
            )
        ]
        .sort_values(["patient", "recording"])
        .to_string(index=False)
    )

    test_local = metrics[
        (metrics["split"] == "test")
        & metrics["scope"].eq(
            "event_local_0_30_vs_60_600"
        )
    ]

    if len(test_local) > 0:
        print("\n===== TEST EVENT-LOCAL SUMMARY =====")
        print(
            test_local.agg(
                n_events=("recording", "size"),
                mean_auroc=("auroc", "mean"),
                median_auroc=("auroc", "median"),
                mean_auprc=("auprc", "mean"),
                mean_positive_minus_negative=(
                    "positive_minus_negative",
                    "mean",
                ),
                n_positive_direction=(
                    "positive_minus_negative",
                    lambda x: int((x > 0.0).sum()),
                ),
            ).to_string()
        )

    print(f"\n[OK] Saved predictions: {OUT_DIR / 'causal_prototype_predictions.csv'}")
    print(f"[OK] Saved metrics: {OUT_DIR / 'causal_prototype_metrics.csv'}")


if __name__ == "__main__":
    main()
