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
    / "event_signature_alignment"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

ACTIVITY_INDEX = 6
EPS = 1e-8

POS_LOW = 0.0
POS_HIGH = 30.0

BASE_LOW = 300.0
BASE_HIGH = 600.0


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
        observed = np.diff(ends)

        if np.max(np.abs(observed - stride)) > 1e-6:
            raise RuntimeError(
                f"Positive run is not contiguous: {ends}"
            )

    return float(ends[-1] + stride)


def cosine_similarity(
    a: np.ndarray,
    b: np.ndarray,
) -> float:
    denominator = float(
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator <= EPS:
        return float("nan")

    return float(np.dot(a, b) / denominator)


def standardized_event_signature(
    x: np.ndarray,
    a: np.ndarray,
    window_end_sec: np.ndarray,
    onset_sec: float,
) -> tuple[np.ndarray, dict]:
    """
    Construct an event signature from positive 0--30 s windows relative to
    an event-local pre-onset baseline.

    Preferred baseline is 300--600 s before onset. For early-onset recordings
    where that interval is truncated by recording start, use the farthest
    available clean interval in this order:

        300--600 s -> 180--300 s -> 120--180 s

    This keeps positive, guard, and very-near pre-onset windows out of the
    baseline while retaining early-onset seizure recordings.
    """
    distance = onset_sec - window_end_sec

    positive_mask = (
        (distance > POS_LOW)
        & (distance <= POS_HIGH)
    )

    n_positive = int(positive_mask.sum())

    if n_positive != 15:
        raise RuntimeError(
            f"Expected 15 positive windows, got {n_positive}"
        )

    baseline_candidates = [
        ("baseline_300_600s", 300.0, 600.0),
        ("baseline_180_300s", 180.0, 300.0),
        ("baseline_120_180s", 120.0, 180.0),
    ]

    baseline_mask = None
    baseline_name = None
    baseline_low = None
    baseline_high = None

    for name, low, high in baseline_candidates:
        candidate_mask = (
            (distance > low)
            & (distance <= high)
        )

        if int(candidate_mask.sum()) >= 30:
            baseline_mask = candidate_mask
            baseline_name = name
            baseline_low = low
            baseline_high = high
            break

    if baseline_mask is None:
        available = {
            name: int(
                (
                    (distance > low)
                    & (distance <= high)
                ).sum()
            )
            for name, low, high in baseline_candidates
        }

        raise RuntimeError(
            "Insufficient clean baseline windows across all fallback "
            f"intervals: {available}"
        )

    x_pos = x[positive_mask]
    x_base = x[baseline_mask]

    a_pos = a[positive_mask]
    a_base = a[baseline_mask]

    # Standardize by event-local baseline variability so that the signature
    # captures direction of change rather than raw recording scale.
    x_scale = x_base.std(axis=0) + EPS
    a_scale = a_base.std(axis=0) + EPS

    delta_x = (
        (x_pos.mean(axis=0) - x_base.mean(axis=0))
        / x_scale
    )

    delta_a = (
        (a_pos.mean(axis=0) - a_base.mean(axis=0))
        / a_scale
    )

    vec_x = delta_x.reshape(-1).astype(np.float64)
    vec_a = delta_a.reshape(-1).astype(np.float64)

    norm_x = np.linalg.norm(vec_x)
    norm_a = np.linalg.norm(vec_a)

    if norm_x <= EPS or norm_a <= EPS:
        raise RuntimeError(
            "Degenerate event signature block."
        )

    # Give node-feature and graph-change blocks equal total weight.
    vec_x = vec_x / norm_x
    vec_a = vec_a / norm_a

    signature = np.concatenate(
        [
            vec_x / np.sqrt(2.0),
            vec_a / np.sqrt(2.0),
        ]
    )

    detail = {
        "n_positive_windows": n_positive,
        "n_baseline_windows": int(baseline_mask.sum()),
        "baseline_name": baseline_name,
        "baseline_low_sec": baseline_low,
        "baseline_high_sec": baseline_high,
        "raw_feature_delta_norm": float(norm_x),
        "raw_graph_delta_norm": float(norm_a),
    }

    return signature, detail


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")

    if not LOCAL_METRIC_PATH.exists():
        raise FileNotFoundError(
            f"Missing event-local metrics: {LOCAL_METRIC_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)
    local_metrics = pd.read_csv(LOCAL_METRIC_PATH)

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

    signatures: dict[
        tuple[str, str, int],
        np.ndarray,
    ] = {}

    rows: list[dict] = []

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

        path = cache_path(patient, recording)

        if not path.exists():
            raise FileNotFoundError(f"Missing cache: {path}")

        with np.load(path, allow_pickle=False) as z:
            x = transform_features(z["X"])
            a = z["A"].astype(np.float32)
            window_end_sec = z["window_end_sec"].astype(
                np.float64
            )

        signature, detail = standardized_event_signature(
            x=x,
            a=a,
            window_end_sec=window_end_sec,
            onset_sec=onset_sec,
        )

        key = (patient, recording, seizure_index)
        signatures[key] = signature

        rows.append(
            {
                "patient": patient,
                "recording": recording,
                "split": split,
                "associated_seizure_index": seizure_index,
                "onset_sec": onset_sec,
                **detail,
            }
        )

    event_table = pd.DataFrame(rows)

    # Build patient-specific train prototypes.
    # For a train event, use leave-one-event-out prototype to avoid trivial
    # self-alignment. For val/test, use all training events for that patient.
    alignment_rows: list[dict] = []

    for _, event in event_table.iterrows():
        patient = str(event["patient"])
        recording = str(event["recording"])
        split = str(event["split"])
        seizure_index = int(event["associated_seizure_index"])

        key = (patient, recording, seizure_index)
        signature = signatures[key]

        train_events = event_table[
            (event_table["patient"] == patient)
            & event_table["split"].eq("train")
        ].copy()

        if split == "train":
            prototype_events = train_events[
                ~(
                    train_events["recording"].eq(recording)
                    & (
                        train_events[
                            "associated_seizure_index"
                        ].eq(seizure_index)
                    )
                )
            ].copy()
        else:
            prototype_events = train_events.copy()

        prototype_vectors = [
            signatures[
                (
                    str(r["patient"]),
                    str(r["recording"]),
                    int(r["associated_seizure_index"]),
                )
            ]
            for _, r in prototype_events.iterrows()
        ]

        if len(prototype_vectors) == 0:
            patient_cosine = float("nan")
        else:
            prototype = np.mean(
                np.stack(prototype_vectors, axis=0),
                axis=0,
            )

            patient_cosine = cosine_similarity(
                signature,
                prototype,
            )

        alignment_rows.append(
            {
                "patient_train_event_count": int(
                    len(train_events)
                ),
                "prototype_event_count": int(
                    len(prototype_vectors)
                ),
                "patient_train_signature_cosine": patient_cosine,
            }
        )

    alignment = pd.concat(
        [
            event_table.reset_index(drop=True),
            pd.DataFrame(alignment_rows),
        ],
        axis=1,
    )

    # Add local prediction behavior for each branch.
    local_metrics = local_metrics[
        [
            "patient",
            "recording",
            "split",
            "associated_seizure_index",
            "branch",
            "local_0_30_vs_60_600_auroc",
            "local_0_30_vs_60_600_auprc",
            "positive_minus_negative",
        ]
    ].copy()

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

    local_wide = local_wide.reset_index()

    alignment = alignment.merge(
        local_wide,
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
        alignment[
            "positive_minus_negative_retrieve"
        ] > 0.0,
        "positive_higher",
        "positive_lower",
    )

    alignment["reset_local_direction"] = np.where(
        alignment[
            "positive_minus_negative_reset"
        ] > 0.0,
        "positive_higher",
        "positive_lower",
    )

    alignment.to_csv(
        OUT_DIR / "event_signature_alignment.csv",
        index=False,
    )

    print("\n===== EVENT SIGNATURE ALIGNMENT =====")
    print(
        alignment[
            [
                "patient",
                "recording",
                "split",
                "patient_train_event_count",
                "patient_train_signature_cosine",
                "signature_direction",
                "raw_feature_delta_norm",
                "raw_graph_delta_norm",
                "local_0_30_vs_60_600_auroc_retrieve",
                "positive_minus_negative_retrieve",
                "retrieve_local_direction",
            ]
        ]
        .sort_values(
            ["patient", "split", "recording"]
        )
        .to_string(index=False)
    )

    print("\n===== SPLIT-WISE SIGNATURE SUMMARY =====")
    summary = (
        alignment.groupby(
            ["split", "signature_direction"],
            as_index=False,
        )
        .agg(
            n_events=("recording", "size"),
            mean_patient_cosine=(
                "patient_train_signature_cosine",
                "mean",
            ),
            mean_retrieve_local_auroc=(
                "local_0_30_vs_60_600_auroc_retrieve",
                "mean",
            ),
            mean_retrieve_positive_minus_negative=(
                "positive_minus_negative_retrieve",
                "mean",
            ),
        )
    )

    print(summary.to_string(index=False))

    test = alignment[
        alignment["split"].eq("test")
    ].copy()

    test_valid = test.dropna(
        subset=[
            "patient_train_signature_cosine",
            "local_0_30_vs_60_600_auroc_retrieve",
        ]
    )

    if len(test_valid) >= 3:
        correlation = np.corrcoef(
            test_valid[
                "patient_train_signature_cosine"
            ].to_numpy(dtype=np.float64),
            test_valid[
                "local_0_30_vs_60_600_auroc_retrieve"
            ].to_numpy(dtype=np.float64),
        )[0, 1]

        print(
            "\nTEST correlation between patient-train signature cosine "
            "and Retrieve local AUROC: "
            f"{correlation:.6f}"
        )

    print(
        "\n[Interpretation]\n"
        "  cosine > 0.25  : event pre-onset signature aligns with "
        "that patient's training seizure prototype\n"
        "  cosine < -0.25 : event signature is directionally opposite\n"
        "  otherwise      : mixed or weak alignment\n"
    )

    print(
        f"[OK] Saved: "
        f"{OUT_DIR / 'event_signature_alignment.csv'}"
    )


if __name__ == "__main__":
    main()
