from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from lib.shared_rr_model import SharedRetrieveResetModel


PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

MANIFEST_PATH = (
    ROOT / "metadata" / "chbmit_v2_forward_bridge_manifest.csv"
)

V4_CHUNK_PATH = (
    ROOT / "metadata" / "chbmit_v4_pooled_event_matched_chunks.csv"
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

OUT_DIR = ROOT / "results" / "forensic_audit_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EPS = 1e-6
ACTIVITY_INDEX = 6


def transform_features(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=True)
    x[..., ACTIVITY_INDEX] = np.log1p(
        np.clip(x[..., ACTIVITY_INDEX], 0.0, None)
    )
    return x


def cache_path(patient: str, recording: str) -> Path:
    return CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def infer_onset_from_positive_run(
    positive_rows: pd.DataFrame,
) -> float:
    """
    Under the frozen protocol, the last positive window ends one stride
    before onset. Therefore onset = final_positive_end + stride.
    """
    positive_rows = positive_rows.sort_values("window_index")

    ends = positive_rows["window_end_sec"].to_numpy(
        dtype=np.float64
    )

    if len(ends) == 0:
        raise RuntimeError("Empty positive run.")

    if "stride_sec" not in positive_rows.columns:
        raise RuntimeError("Manifest has no stride_sec column.")

    stride_values = positive_rows["stride_sec"].to_numpy(
        dtype=np.float64
    )

    stride = float(np.median(stride_values))

    if np.max(np.abs(stride_values - stride)) > EPS:
        raise RuntimeError(
            f"Inconsistent stride inside event: {stride_values}"
        )

    if len(ends) > 1:
        observed = np.diff(ends)

        if np.max(np.abs(observed - stride)) > EPS:
            raise RuntimeError(
                f"Positive run not stride-contiguous: {ends}"
            )

    return float(ends[-1] + stride)


def audit_manifest_cache_alignment(
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    records = (
        manifest[
            manifest["patient"].isin(PATIENTS)
            & manifest["forward_include"].astype(bool)
        ][
            ["patient", "recording", "split"]
        ]
        .drop_duplicates()
        .sort_values(["patient", "recording"])
    )

    for _, item in records.iterrows():
        patient = str(item["patient"])
        recording = str(item["recording"])
        split = str(item["split"])

        m = manifest[
            (manifest["patient"] == patient)
            & (manifest["recording"] == recording)
            & manifest["forward_include"].astype(bool)
        ].copy()

        path = cache_path(patient, recording)

        if not path.exists():
            raise FileNotFoundError(f"Missing cache: {path}")

        with np.load(path, allow_pickle=False) as z:
            cache_window_index = z["window_index"].astype(np.int32)
            cache_label = z["label"].astype(np.int8)
            cache_eval = z["eval_include"].astype(bool)
            cache_guard = z["is_guard_bridge"].astype(bool)
            cache_end = z["window_end_sec"].astype(np.float64)
            cache_sequence = z["sequence_id"].astype(np.int32)

        m = m.sort_values("window_index").reset_index(drop=True)

        if len(m) != len(cache_window_index):
            raise RuntimeError(
                f"Length mismatch {patient}/{recording}: "
                f"manifest={len(m)}, cache={len(cache_window_index)}"
            )

        manifest_window_index = m["window_index"].to_numpy(
            dtype=np.int32
        )

        if not np.array_equal(
            manifest_window_index,
            cache_window_index,
        ):
            raise RuntimeError(
                f"window_index mismatch: {patient}/{recording}"
            )

        manifest_label = m["forward_label"].to_numpy(dtype=np.int8)
        manifest_eval = m["eval_include"].astype(bool).to_numpy()
        manifest_guard = m["is_guard_bridge"].astype(bool).to_numpy()
        manifest_end = m["window_end_sec"].to_numpy(
            dtype=np.float64
        )

        label_mismatch = int(
            np.sum(manifest_label != cache_label)
        )

        eval_mismatch = int(
            np.sum(manifest_eval != cache_eval)
        )

        guard_mismatch = int(
            np.sum(manifest_guard != cache_guard)
        )

        end_mismatch = int(
            np.sum(np.abs(manifest_end - cache_end) > EPS)
        )

        invalid_guard = int(
            np.sum(cache_guard & cache_eval)
        )

        invalid_eval_label = int(
            np.sum(cache_eval & (cache_label < 0))
        )

        rows.append(
            {
                "patient": patient,
                "recording": recording,
                "split": split,
                "n_forward_windows": len(m),
                "n_cache_sequences": int(
                    len(np.unique(cache_sequence))
                ),
                "n_positive": int(np.sum(cache_label == 1)),
                "n_guard": int(np.sum(cache_guard)),
                "n_eval": int(np.sum(cache_eval)),
                "label_mismatch": label_mismatch,
                "eval_mismatch": eval_mismatch,
                "guard_mismatch": guard_mismatch,
                "window_end_mismatch": end_mismatch,
                "guard_in_eval": invalid_guard,
                "negative_label_in_eval": invalid_eval_label,
            }
        )

    result = pd.DataFrame(rows)

    bad = result[
        (result["label_mismatch"] > 0)
        | (result["eval_mismatch"] > 0)
        | (result["guard_mismatch"] > 0)
        | (result["window_end_mismatch"] > 0)
        | (result["guard_in_eval"] > 0)
        | (result["negative_label_in_eval"] > 0)
    ]

    if len(bad) > 0:
        raise RuntimeError(
            "Manifest/cache alignment failure:\n"
            + bad.to_string(index=False)
        )

    return result


def audit_event_time_protocol(
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    relevant = manifest[
        manifest["patient"].isin(PATIENTS)
        & manifest["forward_include"].astype(bool)
    ].copy()

    events = relevant[
        relevant["label_type"].eq("positive_preonset")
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
    ), positive_rows in events:
        onset_sec = infer_onset_from_positive_run(positive_rows)

        same_record = relevant[
            (relevant["patient"] == patient)
            & (relevant["recording"] == recording)
        ].copy()

        distance = (
            onset_sec
            - same_record["window_end_sec"].to_numpy(
                dtype=np.float64
            )
        )

        positive_mask = same_record["label_type"].eq(
            "positive_preonset"
        ).to_numpy()

        guard_mask = same_record["label_type"].eq(
            "excluded_preonset_guard"
        ).to_numpy()

        this_event_positive = (
            positive_mask
            & (
                same_record["associated_seizure_index"]
                .fillna(-999)
                .to_numpy()
                == seizure_index
            )
        )

        this_event_guard = (
            guard_mask
            & (
                same_record["associated_seizure_index"]
                .fillna(-999)
                .to_numpy()
                == seizure_index
            )
        )

        positive_distance = distance[this_event_positive]
        guard_distance = distance[this_event_guard]

        rows.append(
            {
                "patient": patient,
                "recording": recording,
                "split": split,
                "associated_seizure_index": int(seizure_index),
                "inferred_onset_sec": onset_sec,
                "n_positive": int(len(positive_distance)),
                "positive_distance_min": float(
                    positive_distance.min()
                ),
                "positive_distance_max": float(
                    positive_distance.max()
                ),
                "n_guard": int(len(guard_distance)),
                "guard_distance_min": (
                    float(guard_distance.min())
                    if len(guard_distance)
                    else np.nan
                ),
                "guard_distance_max": (
                    float(guard_distance.max())
                    if len(guard_distance)
                    else np.nan
                ),
                "positive_protocol_ok": bool(
                    np.all(positive_distance > 0.0)
                    and np.all(positive_distance <= 30.0 + EPS)
                ),
                "guard_protocol_ok": bool(
                    len(guard_distance) == 0
                    or (
                        np.all(guard_distance > 30.0)
                        and np.all(
                            guard_distance <= 60.0 + EPS
                        )
                    )
                ),
            }
        )

    result = pd.DataFrame(rows)

    bad = result[
        ~result["positive_protocol_ok"]
        | ~result["guard_protocol_ok"]
    ]

    if len(bad) > 0:
        raise RuntimeError(
            "Positive/guard timing protocol violation:\n"
            + bad.to_string(index=False)
        )

    return result


def audit_v4_training_chunks(
    manifest: pd.DataFrame,
    chunks: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for _, row in chunks.iterrows():
        patient = str(row["patient"])
        recording = str(row["recording"])
        role = str(row["role"])

        source = manifest[
            (manifest["patient"] == patient)
            & (manifest["recording"] == recording)
            & manifest["forward_include"].astype(bool)
        ].copy()

        source = source.sort_values("window_index")

        start = int(row["context_start_window_index"])
        target_start = int(row["target_start_window_index"])
        target_end = int(row["target_end_window_index"])

        expected = np.arange(start, target_end + 1)

        selected = source[
            source["window_index"].between(start, target_end)
        ].copy()

        actual = selected["window_index"].to_numpy(
            dtype=np.int32
        )

        continuous = bool(np.array_equal(actual, expected))

        target = selected[
            selected["window_index"].between(
                target_start,
                target_end,
            )
        ].copy()

        target_label = target["forward_label"].to_numpy(
            dtype=np.int8
        )

        if role == "positive":
            target_ok = bool(np.all(target_label == 1))
        elif role == "negative":
            target_ok = bool(np.all(target_label == 0))
        else:
            raise RuntimeError(f"Unknown role: {role}")

        context = selected[
            selected["window_index"] < target_start
        ]

        rows.append(
            {
                "chunk_id": str(row["chunk_id"]),
                "patient": patient,
                "recording": recording,
                "role": role,
                "negative_source": str(row["negative_source"]),
                "event_band": str(row["event_band"]),
                "n_windows_actual": int(len(selected)),
                "n_target_actual": int(len(target)),
                "n_context_actual": int(len(context)),
                "window_continuity_ok": continuous,
                "target_labels_ok": target_ok,
                "n_guard_in_context": int(
                    context["is_guard_bridge"]
                    .astype(bool)
                    .sum()
                ),
                "n_guard_in_target": int(
                    target["is_guard_bridge"]
                    .astype(bool)
                    .sum()
                ),
                "n_eval_in_target": int(
                    target["eval_include"]
                    .astype(bool)
                    .sum()
                ),
            }
        )

    result = pd.DataFrame(rows)

    bad = result[
        ~result["window_continuity_ok"]
        | ~result["target_labels_ok"]
        | (result["n_guard_in_target"] > 0)
        | (result["n_target_actual"] != 15)
        | (result["n_eval_in_target"] != 15)
    ]

    if len(bad) > 0:
        raise RuntimeError(
            "V4 chunk integrity failure:\n"
            + bad.to_string(index=False)
        )

    return result


@torch.no_grad()
def audit_action_semantics(
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    """
    Theory test:

    Reset must be prefix-invariant. For the same suffix S_t:T:

        Reset(full-prefix + suffix) == Reset(suffix)

    because Reset is supposed to discard history.

    Retrieve should generally be prefix-sensitive:

        Retrieve(full-prefix + suffix) != Retrieve(suffix)

    otherwise the model is not actually using memory.
    """
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {CHECKPOINT_PATH}"
        )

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

    target_records = (
        manifest[
            manifest["patient"].isin(PATIENTS)
            & manifest["split"].eq("test")
            & manifest["forward_include"].astype(bool)
        ][
            ["patient", "recording"]
        ]
        .drop_duplicates()
        .sort_values(["patient", "recording"])
    )

    rows = []

    for _, item in target_records.iterrows():
        patient = str(item["patient"])
        recording = str(item["recording"])

        path = cache_path(patient, recording)

        with np.load(path, allow_pickle=False) as z:
            x = transform_features(z["X"])
            a = z["A"].astype(np.float32)
            sequence_id = z["sequence_id"].astype(np.int32)

        mean = np.asarray(
            normalizers[patient]["mean"],
            dtype=np.float32,
        )

        std = np.asarray(
            normalizers[patient]["std"],
            dtype=np.float32,
        )

        x = (
            (x - mean[None, None, :])
            / std[None, None, :]
        ).astype(np.float32)

        for sid in np.unique(sequence_id):
            indices = np.flatnonzero(sequence_id == sid)

            if len(indices) < 300:
                continue

            full_x = torch.from_numpy(x[indices])
            full_a = torch.from_numpy(a[indices])

            (
                _e_full,
                _rstate_full,
                _qstate_full,
                reset_full,
                retrieve_full,
            ) = model.forward_sequence_with_states(
                full_x,
                full_a,
            )

            for cut in [100, len(indices) // 2]:
                if len(indices) - cut < 80:
                    continue

                suffix_x = full_x[cut:]
                suffix_a = full_a[cut:]

                (
                    _e_suffix,
                    _rstate_suffix,
                    _qstate_suffix,
                    reset_suffix,
                    retrieve_suffix,
                ) = model.forward_sequence_with_states(
                    suffix_x,
                    suffix_a,
                )

                reset_delta = torch.max(
                    torch.abs(reset_full[cut:] - reset_suffix)
                ).item()

                retrieve_delta = torch.max(
                    torch.abs(
                        retrieve_full[cut:] - retrieve_suffix
                    )
                ).item()

                rows.append(
                    {
                        "patient": patient,
                        "recording": recording,
                        "sequence_id": int(sid),
                        "sequence_length": int(len(indices)),
                        "cut_position": int(cut),
                        "suffix_length": int(len(indices) - cut),
                        "reset_max_abs_delta": float(reset_delta),
                        "retrieve_max_abs_delta": float(
                            retrieve_delta
                        ),
                        "reset_prefix_invariant": bool(
                            reset_delta <= 1e-6
                        ),
                        "retrieve_prefix_sensitive": bool(
                            retrieve_delta > 1e-6
                        ),
                    }
                )

    result = pd.DataFrame(rows)

    if len(result) == 0:
        raise RuntimeError(
            "No sufficiently long test sequences for action audit."
        )

    return result


def main() -> None:
    manifest = pd.read_csv(MANIFEST_PATH)
    chunks = pd.read_csv(V4_CHUNK_PATH)

    print("\n===== 1. MANIFEST <-> CACHE ALIGNMENT =====")
    cache_audit = audit_manifest_cache_alignment(manifest)
    print(cache_audit.to_string(index=False))

    print("\n===== 2. EVENT-TIME LABEL PROTOCOL =====")
    event_audit = audit_event_time_protocol(manifest)
    print(event_audit.to_string(index=False))

    print("\n===== 3. V4 TRAINING-CHUNK INTEGRITY =====")
    chunk_audit = audit_v4_training_chunks(manifest, chunks)
    print(
        chunk_audit.groupby(
            ["role", "negative_source"],
            dropna=False,
            as_index=False,
        ).agg(
            n_chunks=("chunk_id", "size"),
            all_continuous=(
                "window_continuity_ok",
                "all",
            ),
            all_target_correct=(
                "target_labels_ok",
                "all",
            ),
            target_guard_total=(
                "n_guard_in_target",
                "sum",
            ),
            target_eval_total=(
                "n_eval_in_target",
                "sum",
            ),
        ).to_string(index=False)
    )

    print("\n===== 4. RESET / RETRIEVE ACTION SEMANTICS =====")
    action_audit = audit_action_semantics(manifest)

    print(
        action_audit[
            [
                "patient",
                "recording",
                "sequence_id",
                "cut_position",
                "reset_max_abs_delta",
                "retrieve_max_abs_delta",
                "reset_prefix_invariant",
                "retrieve_prefix_sensitive",
            ]
        ].to_string(index=False)
    )

    print("\n===== ACTION SEMANTICS SUMMARY =====")
    print(
        action_audit.agg(
            n_tests=("patient", "size"),
            reset_prefix_invariant_rate=(
                "reset_prefix_invariant",
                "mean",
            ),
            retrieve_prefix_sensitive_rate=(
                "retrieve_prefix_sensitive",
                "mean",
            ),
            reset_delta_max=(
                "reset_max_abs_delta",
                "max",
            ),
            retrieve_delta_max=(
                "retrieve_max_abs_delta",
                "max",
            ),
        ).to_string()
    )

    cache_audit.to_csv(
        OUT_DIR / "manifest_cache_alignment.csv",
        index=False,
    )

    event_audit.to_csv(
        OUT_DIR / "event_time_protocol.csv",
        index=False,
    )

    chunk_audit.to_csv(
        OUT_DIR / "v4_chunk_integrity.csv",
        index=False,
    )

    action_audit.to_csv(
        OUT_DIR / "action_semantics.csv",
        index=False,
    )

    summary = {
        "manifest_cache_alignment": "passed",
        "event_time_protocol": "passed",
        "v4_chunk_integrity": "passed",
        "reset_prefix_invariant_rate": float(
            action_audit[
                "reset_prefix_invariant"
            ].mean()
        ),
        "retrieve_prefix_sensitive_rate": float(
            action_audit[
                "retrieve_prefix_sensitive"
            ].mean()
        ),
        "reset_max_abs_delta": float(
            action_audit[
                "reset_max_abs_delta"
            ].max()
        ),
        "retrieve_max_abs_delta": float(
            action_audit[
                "retrieve_max_abs_delta"
            ].max()
        ),
    }

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n[OK] Forensic outputs: {OUT_DIR}")


if __name__ == "__main__":
    main()
