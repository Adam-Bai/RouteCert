from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    ROOT / "metadata" / "chbmit_v2_forward_bridge_manifest.csv"
)

CACHE_ROOT = (
    ROOT / "processed" / "core18_graph_v2_bridge"
)

LOCAL_METRIC_PATH = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "event_phase_risk_curves"
    / "event_local_ranking_metrics.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "event_signature_alignment_robust"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

ACTIVITY_INDEX = 6
EPS = 1e-8

POS_LOW_SEC = 0.0
POS_HIGH_SEC = 30.0

BASELINE_CANDIDATES = [
    ("baseline_300_600s", 300.0, 600.0),
    ("baseline_180_300s", 180.0, 300.0),
    ("baseline_120_180s", 120.0, 180.0),
]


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
        steps = np.diff(ends)

        if np.max(np.abs(steps - stride)) > 1e-6:
            raise RuntimeError(
                f"Positive run is not contiguous: {ends}"
            )

    return float(ends[-1] + stride)


def upper_triangle_values(a: np.ndarray) -> np.ndarray:
    n_nodes = a.shape[-1]
    i, j = np.triu_indices(n_nodes, k=1)
    return a[:, i, j]


def top_edge_overlap(
    a: np.ndarray,
    top_k: int = 20,
) -> np.ndarray:
    """
    Per-window Jaccard overlap between the current top-K undirected edges
    and the first window's top-K edges.
    """
    edges = upper_triangle_values(a)
    n_windows, n_edges = edges.shape
    k = min(top_k, n_edges)

    reference_idx = np.argpartition(
        edges[0],
        -k,
    )[-k:]

    reference = np.zeros(n_edges, dtype=bool)
    reference[reference_idx] = True

    values = np.empty(n_windows, dtype=np.float64)

    for t in range(n_windows):
        current_idx = np.argpartition(
            edges[t],
            -k,
        )[-k:]

        current = np.zeros(n_edges, dtype=bool)
        current[current_idx] = True

        union = np.logical_or(reference, current).sum()
        inter = np.logical_and(reference, current).sum()

        values[t] = inter / max(union, 1)

    return values


def graph_descriptor_per_window(
    x: np.ndarray,
    a: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """
    Stable low-dimensional structure descriptors.

    No edgewise division by a near-zero variance is used.
    """
    n_windows, n_nodes, n_features = x.shape

    x_mean = x.mean(axis=1)
    x_std = x.std(axis=1)

    upper = upper_triangle_values(a)

    edge_mean = upper.mean(axis=1, keepdims=True)
    edge_std = upper.std(axis=1, keepdims=True)
    edge_q90 = np.quantile(
        upper,
        0.90,
        axis=1,
    )[:, None]

    edge_nonzero = (
        upper > 1e-8
    ).mean(axis=1, keepdims=True)

    degree = a.sum(axis=2)

    degree_mean = degree.mean(axis=1, keepdims=True)
    degree_std = degree.std(axis=1, keepdims=True)

    fro_norm = np.sqrt(
        np.square(a).sum(axis=(1, 2))
    )[:, None] / np.sqrt(float(n_nodes * n_nodes))

    eig_top = np.empty((n_windows, 3), dtype=np.float64)
    eig_spread = np.empty((n_windows, 1), dtype=np.float64)

    for t in range(n_windows):
        sym = 0.5 * (a[t] + a[t].T)
        eig = np.linalg.eigvalsh(sym)

        eig_top[t] = eig[-3:]
        eig_spread[t, 0] = eig.std()

    edge_overlap = top_edge_overlap(
        a,
        top_k=20,
    )[:, None]

    descriptor = np.concatenate(
        [
            x_mean,
            x_std,
            edge_mean,
            edge_std,
            edge_q90,
            edge_nonzero,
            degree_mean,
            degree_std,
            fro_norm,
            eig_top,
            eig_spread,
            edge_overlap,
        ],
        axis=1,
    ).astype(np.float64)

    names = (
        [f"x_mean_f{i}" for i in range(n_features)]
        + [f"x_std_f{i}" for i in range(n_features)]
        + [
            "edge_mean",
            "edge_std",
            "edge_q90",
            "edge_nonzero_fraction",
            "degree_mean",
            "degree_std",
            "adjacency_fro_norm",
            "eig_top_1",
            "eig_top_2",
            "eig_top_3",
            "eig_std",
            "top20_edge_overlap_to_first",
        ]
    )

    return descriptor, names


def choose_baseline(
    distance: np.ndarray,
) -> tuple[np.ndarray, str, float, float]:
    for name, low, high in BASELINE_CANDIDATES:
        mask = (
            (distance > low)
            & (distance <= high)
        )

        if int(mask.sum()) >= 30:
            return mask, name, low, high

    counts = {
        name: int(
            (
                (distance > low)
                & (distance <= high)
            ).sum()
        )
        for name, low, high in BASELINE_CANDIDATES
    }

    raise RuntimeError(
        "Insufficient baseline windows in all allowed bands: "
        f"{counts}"
    )


def robust_scale(
    baseline_descriptor: np.ndarray,
) -> np.ndarray:
    """
    Median absolute deviation with a meaningful lower floor.

    The floor is descriptor-level, not edge-level, so sparse zero edges
    cannot generate artificial million-scale z-scores.
    """
    median = np.median(
        baseline_descriptor,
        axis=0,
    )

    mad = np.median(
        np.abs(baseline_descriptor - median[None, :]),
        axis=0,
    )

    scale = 1.4826 * mad

    floor = 0.05 * np.maximum(
        np.abs(median),
        1e-3,
    )

    return np.maximum(scale, floor)


def cosine_similarity(
    a: np.ndarray,
    b: np.ndarray,
) -> float:
    denom = float(
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denom <= EPS:
        return float("nan")

    return float(np.dot(a, b) / denom)


def event_signature(
    x: np.ndarray,
    a: np.ndarray,
    window_end_sec: np.ndarray,
    onset_sec: float,
) -> tuple[np.ndarray, dict, dict]:
    distance = onset_sec - window_end_sec

    positive_mask = (
        (distance > POS_LOW_SEC)
        & (distance <= POS_HIGH_SEC)
    )

    if int(positive_mask.sum()) != 15:
        raise RuntimeError(
            f"Expected 15 positive windows, got "
            f"{int(positive_mask.sum())}"
        )

    baseline_mask, baseline_name, low, high = choose_baseline(
        distance
    )

    descriptor, names = graph_descriptor_per_window(
        x=x,
        a=a,
    )

    positive_descriptor = descriptor[positive_mask]
    baseline_descriptor = descriptor[baseline_mask]

    baseline_mean = baseline_descriptor.mean(axis=0)
    positive_mean = positive_descriptor.mean(axis=0)

    scale = robust_scale(baseline_descriptor)

    z_delta = (
        positive_mean - baseline_mean
    ) / scale

    # Robust clip: retained direction, no single descriptor can dominate.
    z_delta = np.clip(z_delta, -8.0, 8.0)

    norm = float(np.linalg.norm(z_delta))

    if norm <= EPS:
        raise RuntimeError("Degenerate robust event signature.")

    signature = z_delta / norm

    detail = {
        "n_positive_windows": int(positive_mask.sum()),
        "n_baseline_windows": int(baseline_mask.sum()),
        "baseline_name": baseline_name,
        "baseline_low_sec": low,
        "baseline_high_sec": high,
        "robust_signature_norm_before_unit": norm,
        "max_abs_standardized_change": float(
            np.abs(z_delta).max()
        ),
        "n_clipped_descriptor_components": int(
            np.sum(np.abs(z_delta) >= 8.0)
        ),
    }

    component_delta = {
        name: float(value)
        for name, value in zip(names, z_delta)
    }

    return signature, detail, component_delta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_PATH)
    local_metrics = pd.read_csv(LOCAL_METRIC_PATH)

    events = manifest[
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

    signature_map: dict[tuple[str, str, int], np.ndarray] = {}
    event_rows = []
    component_rows = []

    for (
        patient,
        recording,
        split,
        seizure_index,
    ), positive_rows in events:
        patient = str(patient)
        recording = str(recording)
        split = str(split)
        seizure_index = int(seizure_index)

        onset_sec = infer_onset_from_positive_rows(
            positive_rows
        )

        path = cache_path(patient, recording)

        if not path.exists():
            raise FileNotFoundError(f"Missing cache: {path}")

        with np.load(path, allow_pickle=False) as z:
            x = transform_features(z["X"])
            a = z["A"].astype(np.float32)
            window_end_sec = z["window_end_sec"].astype(
                np.float64
            )

        signature, detail, components = event_signature(
            x=x,
            a=a,
            window_end_sec=window_end_sec,
            onset_sec=onset_sec,
        )

        key = (patient, recording, seizure_index)
        signature_map[key] = signature

        event_rows.append(
            {
                "patient": patient,
                "recording": recording,
                "split": split,
                "associated_seizure_index": seizure_index,
                "onset_sec": onset_sec,
                **detail,
            }
        )

        component_rows.append(
            {
                "patient": patient,
                "recording": recording,
                "split": split,
                "associated_seizure_index": seizure_index,
                **components,
            }
        )

    event_table = pd.DataFrame(event_rows)

    alignment_rows = []

    for _, event in event_table.iterrows():
        patient = str(event["patient"])
        recording = str(event["recording"])
        split = str(event["split"])
        seizure_index = int(event["associated_seizure_index"])

        key = (patient, recording, seizure_index)
        signature = signature_map[key]

        train_events = event_table[
            (event_table["patient"] == patient)
            & event_table["split"].eq("train")
        ].copy()

        if split == "train":
            prototype_events = train_events[
                ~(
                    train_events["recording"].eq(recording)
                    & train_events[
                        "associated_seizure_index"
                    ].eq(seizure_index)
                )
            ]
        else:
            prototype_events = train_events

        prototype_vectors = [
            signature_map[
                (
                    str(r["patient"]),
                    str(r["recording"]),
                    int(r["associated_seizure_index"]),
                )
            ]
            for _, r in prototype_events.iterrows()
        ]

        prototype = np.mean(
            np.stack(prototype_vectors, axis=0),
            axis=0,
        )

        cosine = cosine_similarity(signature, prototype)

        alignment_rows.append(
            {
                "patient_train_event_count": int(
                    len(train_events)
                ),
                "prototype_event_count": int(
                    len(prototype_vectors)
                ),
                "patient_train_signature_cosine": cosine,
            }
        )

    alignment = pd.concat(
        [
            event_table.reset_index(drop=True),
            pd.DataFrame(alignment_rows),
        ],
        axis=1,
    )

    local_wide = local_metrics.pivot_table(
        index=[
            "patient",
            "recording",
            "split",
            "associated_seizure_index",
        ],
        columns="branch",
        values=[
            "local_0_30_vs_60_600_auroc",
            "local_0_30_vs_60_600_auprc",
            "positive_minus_negative",
        ],
        aggfunc="first",
    )

    local_wide.columns = [
        f"{metric}_{branch}"
        for metric, branch in local_wide.columns
    ]

    alignment = alignment.merge(
        local_wide.reset_index(),
        on=[
            "patient",
            "recording",
            "split",
            "associated_seizure_index",
        ],
        how="left",
        validate="one_to_one",
    )

    alignment["signature_direction"] = np.select(
        [
            alignment["patient_train_signature_cosine"] >= 0.25,
            alignment["patient_train_signature_cosine"] <= -0.25,
        ],
        [
            "aligned",
            "anti_aligned",
        ],
        default="weak_or_mixed",
    )

    alignment["retrieve_local_direction"] = np.where(
        alignment["positive_minus_negative_retrieve"] > 0.0,
        "positive_higher",
        "positive_lower",
    )

    alignment.to_csv(
        OUT_DIR / "event_signature_alignment_robust.csv",
        index=False,
    )

    pd.DataFrame(component_rows).to_csv(
        OUT_DIR / "event_signature_components_robust.csv",
        index=False,
    )

    print("\n===== ROBUST EVENT SIGNATURE ALIGNMENT =====")
    print(
        alignment[
            [
                "patient",
                "recording",
                "split",
                "baseline_name",
                "n_baseline_windows",
                "robust_signature_norm_before_unit",
                "max_abs_standardized_change",
                "n_clipped_descriptor_components",
                "patient_train_signature_cosine",
                "signature_direction",
                "local_0_30_vs_60_600_auroc_retrieve",
                "positive_minus_negative_retrieve",
                "retrieve_local_direction",
            ]
        ]
        .sort_values(["patient", "split", "recording"])
        .to_string(index=False)
    )

    print("\n===== SPLIT-WISE ROBUST SIGNATURE SUMMARY =====")
    summary = (
        alignment.groupby(
            ["split", "signature_direction"],
            as_index=False,
        )
        .agg(
            n_events=("recording", "size"),
            mean_signature_cosine=(
                "patient_train_signature_cosine",
                "mean",
            ),
            mean_retrieve_local_auroc=(
                "local_0_30_vs_60_600_auroc_retrieve",
                "mean",
            ),
            mean_retrieve_margin=(
                "positive_minus_negative_retrieve",
                "mean",
            ),
        )
    )

    print(summary.to_string(index=False))

    test = alignment[
        alignment["split"].eq("test")
    ].dropna(
        subset=[
            "patient_train_signature_cosine",
            "local_0_30_vs_60_600_auroc_retrieve",
        ]
    )

    if len(test) >= 3:
        pearson = np.corrcoef(
            test["patient_train_signature_cosine"].to_numpy(
                dtype=np.float64
            ),
            test[
                "local_0_30_vs_60_600_auroc_retrieve"
            ].to_numpy(dtype=np.float64),
        )[0, 1]

        spearman = test[
            [
                "patient_train_signature_cosine",
                "local_0_30_vs_60_600_auroc_retrieve",
            ]
        ].corr(method="spearman").iloc[0, 1]

        print(
            "\nTEST Pearson(signature cosine, Retrieve local AUROC): "
            f"{pearson:.6f}"
        )

        print(
            "TEST Spearman(signature cosine, Retrieve local AUROC): "
            f"{spearman:.6f}"
        )

    print(
        "\n===== TOP ROBUST SIGNATURE COMPONENTS: TEST EVENTS ====="
    )

    component_frame = pd.DataFrame(component_rows)

    test_keys = alignment[
        alignment["split"].eq("test")
    ][
        [
            "patient",
            "recording",
            "associated_seizure_index",
        ]
    ]

    component_test = component_frame.merge(
        test_keys,
        on=[
            "patient",
            "recording",
            "associated_seizure_index",
        ],
        how="inner",
    )

    component_columns = [
        c
        for c in component_test.columns
        if c.startswith("x_")
        or c.startswith("edge_")
        or c.startswith("degree_")
        or c.startswith("adjacency_")
        or c.startswith("eig_")
        or c.startswith("top20_")
    ]

    component_magnitude = (
        component_test[component_columns]
        .abs()
        .mean(axis=0)
        .sort_values(ascending=False)
        .head(12)
    )

    print(component_magnitude.to_string())

    print(
        f"\n[OK] Saved: "
        f"{OUT_DIR / 'event_signature_alignment_robust.csv'}"
    )

    print(
        f"[OK] Saved: "
        f"{OUT_DIR / 'event_signature_components_robust.csv'}"
    )


if __name__ == "__main__":
    main()
