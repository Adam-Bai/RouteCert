from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"

FORWARD_MANIFEST_PATH = (
    ROOT / "metadata" / "chbmit_v2_forward_bridge_manifest.csv"
)

V4_CHUNK_PATH = (
    ROOT / "metadata" / "chbmit_v4_pooled_event_matched_chunks.csv"
)

OUT_DIR = (
    ROOT / "results" / "eeg_a_trainonly_memory_candidates_v1"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

# Candidate protocol only. These are not selected by validation.
WINDOW_SEC = 10.0
STRIDE_SEC = 2.0

OLD_STEPS = 48       # 96 seconds
GAP_STEPS = 12       # 24 seconds
LOCAL_STEPS = 24     # 48 seconds
TARGET_STEPS = 15    # 30 seconds

REQUIRED_CONTEXT_STEPS = (
    OLD_STEPS + GAP_STEPS + LOCAL_STEPS
)


def cache_path(patient: str, recording: str) -> Path:
    return CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def contiguous_range(
    left: int,
    right: int,
) -> np.ndarray:
    if right < left:
        return np.empty(0, dtype=np.int32)

    return np.arange(left, right + 1, dtype=np.int32)


def main() -> None:
    for path in [
        FORWARD_MANIFEST_PATH,
        V4_CHUNK_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            "Output directory is non-empty. Refusing to overwrite: "
            f"{OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    chunks = pd.read_csv(V4_CHUNK_PATH)
    forward_manifest = pd.read_csv(FORWARD_MANIFEST_PATH)

    chunks = chunks[
        chunks["patient"].isin(PATIENTS)
    ].copy()

    if not chunks["split"].eq("train").all():
        bad = chunks.loc[
            ~chunks["split"].eq("train"),
            ["chunk_id", "patient", "recording", "split"],
        ]
        raise RuntimeError(
            "EEG-A candidate construction is train-only, but found "
            f"non-train chunks:\n{bad.to_string(index=False)}"
        )

    if len(chunks) != 64:
        raise RuntimeError(
            f"Expected 64 frozen V4 train chunks, got {len(chunks)}"
        )

    required_chunk_columns = {
        "chunk_id",
        "patient",
        "recording",
        "recording_index",
        "role",
        "event_band",
        "origin_event_patient",
        "origin_event_recording",
        "origin_event_seizure_index",
        "forward_sequence_id_local",
        "context_start_window_index",
        "context_end_window_index",
        "target_start_window_index",
        "target_end_window_index",
        "n_context_windows",
        "n_target_windows",
    }

    missing_chunk = required_chunk_columns - set(chunks.columns)

    if missing_chunk:
        raise RuntimeError(
            f"Missing chunk columns: {sorted(missing_chunk)}"
        )

    forward_required = {
        "patient",
        "recording",
        "window_index",
        "forward_include",
        "eval_include",
        "is_guard_bridge",
        "is_hard_break",
        "forward_label",
        "forward_sequence_id_local",
    }

    missing_forward = forward_required - set(forward_manifest.columns)

    if missing_forward:
        raise RuntimeError(
            f"Missing forward-manifest columns: "
            f"{sorted(missing_forward)}"
        )

    rows: list[dict] = []
    segment_rows: list[dict] = []

    grouped_chunks = chunks.groupby(
        ["patient", "recording"],
        sort=True,
    )

    print("\n===== EEG-A TRAIN-ONLY MEMORY CANDIDATES =====")
    print("No validation use.")
    print("No test use.")
    print(
        "Candidate memory protocol: "
        f"old={OLD_STEPS * STRIDE_SEC:.0f}s, "
        f"gap={GAP_STEPS * STRIDE_SEC:.0f}s, "
        f"local={LOCAL_STEPS * STRIDE_SEC:.0f}s, "
        f"target={TARGET_STEPS * STRIDE_SEC:.0f}s."
    )

    for (patient, recording), recording_chunks in grouped_chunks:
        path = cache_path(str(patient), str(recording))

        if not path.exists():
            raise FileNotFoundError(path)

        manifest_record = forward_manifest[
            (forward_manifest["patient"] == patient)
            & (forward_manifest["recording"] == recording)
        ].copy()

        if manifest_record.empty:
            raise RuntimeError(
                f"No forward manifest rows for {patient}/{recording}"
            )

        manifest_record = manifest_record.sort_values(
            "window_index"
        ).reset_index(drop=True)

        manifest_lookup = manifest_record.set_index(
            "window_index",
            drop=False,
        )

        with np.load(path, allow_pickle=False) as z:
            cache_window = z["window_index"].astype(np.int32)
            cache_sequence = z["sequence_id"].astype(np.int32)
            cache_label = z["label"].astype(np.int8)
            cache_eval = z["eval_include"].astype(bool)
            cache_guard = z["is_guard_bridge"].astype(bool)
            cache_a = z["A"].astype(np.float32)

        cache_lookup = {
            int(window_index): index
            for index, window_index in enumerate(cache_window)
        }

        if len(cache_lookup) != len(cache_window):
            raise RuntimeError(
                f"Duplicate cache windows in {patient}/{recording}"
            )

        for _, chunk in recording_chunks.iterrows():
            chunk_id = str(chunk["chunk_id"])

            target_start = int(chunk["target_start_window_index"])
            target_end = int(chunk["target_end_window_index"])
            context_start = int(chunk["context_start_window_index"])
            context_end = int(chunk["context_end_window_index"])
            expected_sequence = int(
                chunk["forward_sequence_id_local"]
            )

            local_end = target_start - 1
            local_start = local_end - LOCAL_STEPS + 1

            older_end = local_start - GAP_STEPS - 1
            older_start = older_end - OLD_STEPS + 1

            old_windows = contiguous_range(
                older_start,
                older_end,
            )
            gap_windows = contiguous_range(
                older_end + 1,
                local_start - 1,
            )
            local_windows = contiguous_range(
                local_start,
                local_end,
            )
            target_windows = contiguous_range(
                target_start,
                target_end,
            )

            all_memory_windows = np.concatenate(
                [old_windows, gap_windows, local_windows]
            )

            status = "ok"
            reasons: list[str] = []

            if len(target_windows) != TARGET_STEPS:
                status = "invalid"
                reasons.append(
                    f"target_steps={len(target_windows)}"
                )

            if older_start < context_start:
                status = "invalid"
                reasons.append(
                    "insufficient_context_for_old_memory"
                )

            if target_end > context_end + TARGET_STEPS:
                status = "invalid"
                reasons.append(
                    "unexpected_target_extent"
                )

            all_required = np.concatenate(
                [all_memory_windows, target_windows]
            )

            missing_cache = [
                int(win)
                for win in all_required
                if int(win) not in cache_lookup
            ]

            missing_manifest = [
                int(win)
                for win in all_required
                if int(win) not in manifest_lookup.index
            ]

            if missing_cache:
                status = "invalid"
                reasons.append(
                    f"missing_cache_windows={missing_cache[:5]}"
                )

            if missing_manifest:
                status = "invalid"
                reasons.append(
                    f"missing_manifest_windows={missing_manifest[:5]}"
                )

            if status == "ok":
                positions = np.asarray(
                    [
                        cache_lookup[int(win)]
                        for win in all_required
                    ],
                    dtype=np.int32,
                )

                sequences = cache_sequence[positions]

                if not np.all(sequences == expected_sequence):
                    status = "invalid"
                    reasons.append(
                        "cross_sequence_memory_or_target"
                    )

                memory_positions = np.asarray(
                    [
                        cache_lookup[int(win)]
                        for win in all_memory_windows
                    ],
                    dtype=np.int32,
                )

                target_positions = np.asarray(
                    [
                        cache_lookup[int(win)]
                        for win in target_windows
                    ],
                    dtype=np.int32,
                )

                if not np.all(
                    cache_eval[target_positions]
                ):
                    status = "invalid"
                    reasons.append(
                        "non_evaluable_target_window"
                    )

                if np.any(
                    cache_guard[target_positions]
                ):
                    status = "invalid"
                    reasons.append(
                        "guard_window_in_target"
                    )

                if np.any(
                    cache_label[target_positions] < 0
                ):
                    status = "invalid"
                    reasons.append(
                        "negative_or_missing_target_label"
                    )

                # Memory can contain bridge guards because these are
                # observed before target time, but must remain causal.
                if not np.all(
                    manifest_record.loc[
                        manifest_record["window_index"].isin(
                            all_memory_windows
                        ),
                        "forward_include",
                    ].astype(bool)
                ):
                    status = "invalid"
                    reasons.append(
                        "non_forward_memory_window"
                    )

                old_positions = np.asarray(
                    [
                        cache_lookup[int(win)]
                        for win in old_windows
                    ],
                    dtype=np.int32,
                )

                local_positions = np.asarray(
                    [
                        cache_lookup[int(win)]
                        for win in local_windows
                    ],
                    dtype=np.int32,
                )

                a_old = cache_a[old_positions].mean(axis=0)
                a_local = cache_a[local_positions].mean(axis=0)

                residual = a_local - a_old

                singular_values = np.linalg.svd(
                    residual,
                    compute_uv=False,
                )

                residual_fro = float(
                    np.linalg.norm(residual, ord="fro")
                )

                rank1_fraction = float(
                    singular_values[0] ** 2
                    / max(
                        float(np.square(singular_values).sum()),
                        1e-12,
                    )
                )

                top2_fraction = float(
                    np.square(singular_values[:2]).sum()
                    / max(
                        float(np.square(singular_values).sum()),
                        1e-12,
                    )
                )
            else:
                a_old = None
                a_local = None
                residual_fro = np.nan
                rank1_fraction = np.nan
                top2_fraction = np.nan

            rows.append(
                {
                    "chunk_id": chunk_id,
                    "patient": patient,
                    "recording": recording,
                    "recording_index": int(
                        chunk["recording_index"]
                    ),
                    "role": str(chunk["role"]),
                    "event_band": str(chunk["event_band"]),
                    "origin_event_patient": str(
                        chunk["origin_event_patient"]
                    ),
                    "origin_event_recording": str(
                        chunk["origin_event_recording"]
                    ),
                    "origin_event_seizure_index": int(
                        chunk["origin_event_seizure_index"]
                    ),
                    "sequence_id": expected_sequence,
                    "status": status,
                    "reasons": ";".join(reasons),
                    "context_start_window_index": context_start,
                    "context_end_window_index": context_end,
                    "old_start_window_index": older_start,
                    "old_end_window_index": older_end,
                    "gap_start_window_index": int(
                        older_end + 1
                    ),
                    "gap_end_window_index": int(
                        local_start - 1
                    ),
                    "local_start_window_index": local_start,
                    "local_end_window_index": local_end,
                    "target_start_window_index": target_start,
                    "target_end_window_index": target_end,
                    "n_old_windows": int(len(old_windows)),
                    "n_gap_windows": int(len(gap_windows)),
                    "n_local_windows": int(len(local_windows)),
                    "n_target_windows": int(len(target_windows)),
                    "memory_has_guard_windows": (
                        bool(cache_guard[memory_positions].any())
                        if status == "ok"
                        else np.nan
                    ),
                    "target_positive_fraction": (
                        float(cache_label[target_positions].mean())
                        if status == "ok"
                        else np.nan
                    ),
                    "graph_residual_fro": residual_fro,
                    "graph_residual_rank1_energy_fraction": (
                        rank1_fraction
                    ),
                    "graph_residual_top2_energy_fraction": (
                        top2_fraction
                    ),
                }
            )

            if status == "ok":
                for segment_name, windows in [
                    ("old", old_windows),
                    ("gap", gap_windows),
                    ("local", local_windows),
                    ("target", target_windows),
                ]:
                    positions = np.asarray(
                        [
                            cache_lookup[int(win)]
                            for win in windows
                        ],
                        dtype=np.int32,
                    )

                    segment_rows.append(
                        {
                            "chunk_id": chunk_id,
                            "patient": patient,
                            "recording": recording,
                            "segment": segment_name,
                            "window_start_index": int(windows.min()),
                            "window_end_index": int(windows.max()),
                            "n_windows": int(len(windows)),
                            "n_guard_windows": int(
                                cache_guard[positions].sum()
                            ),
                            "n_eval_windows": int(
                                cache_eval[positions].sum()
                            ),
                            "mean_label": float(
                                np.where(
                                    cache_label[positions] >= 0,
                                    cache_label[positions],
                                    np.nan,
                                ).mean()
                            ),
                        }
                    )

    candidates = pd.DataFrame(rows)
    segments = pd.DataFrame(segment_rows)

    candidates.to_csv(
        OUT_DIR / "eeg_a_trainonly_candidates.csv",
        index=False,
    )

    segments.to_csv(
        OUT_DIR / "eeg_a_trainonly_candidate_segments.csv",
        index=False,
    )

    summary = (
        candidates.groupby(
            ["patient", "role", "event_band", "status"],
            dropna=False,
        )
        .size()
        .reset_index(name="n_chunks")
    )

    summary.to_csv(
        OUT_DIR / "candidate_status_summary.csv",
        index=False,
    )

    valid = candidates[
        candidates["status"].eq("ok")
    ].copy()

    if valid.empty:
        raise RuntimeError(
            "No valid train-only EEG-A candidates were constructed."
        )

    protocol = {
        "scope": (
            "EEG-A train-only anchored graph-memory candidate "
            "construction. No model fitting or action selection."
        ),
        "patients": PATIENTS,
        "split_usage": "train only",
        "validation_usage": "none",
        "test_usage": "none",
        "window_sec": WINDOW_SEC,
        "stride_sec": STRIDE_SEC,
        "prediction_horizon_sec": 30.0,
        "old_steps": OLD_STEPS,
        "gap_steps": GAP_STEPS,
        "local_steps": LOCAL_STEPS,
        "target_steps": TARGET_STEPS,
        "semantics": {
            "retrieve_memory": (
                "Mean adjacency over old causal windows."
            ),
            "local_memory": (
                "Mean adjacency over recent causal windows."
            ),
            "guard_handling": (
                "Guard windows may enter causal memory but never "
                "supervised target loss."
            ),
            "hard_break_handling": (
                "All old/local/target windows must remain within "
                "one forward sequence."
            ),
        },
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-A CANDIDATE STATUS =====")
    print(summary.to_string(index=False))

    print("\n===== EEG-A VALID CANDIDATES BY ROLE =====")
    print(
        valid.groupby(
            ["role", "event_band"],
            dropna=False,
        )
        .agg(
            n=("chunk_id", "size"),
            residual_fro_mean=("graph_residual_fro", "mean"),
            rank1_energy_mean=(
                "graph_residual_rank1_energy_fraction",
                "mean",
            ),
            top2_energy_mean=(
                "graph_residual_top2_energy_fraction",
                "mean",
            ),
            memory_guard_fraction=(
                "memory_has_guard_windows",
                "mean",
            ),
        )
        .reset_index()
        .to_string(index=False)
    )

    print("\n===== EEG-A VALID CANDIDATES BY PATIENT =====")
    print(
        valid.groupby("patient")
        .agg(
            n=("chunk_id", "size"),
            n_positive=("role", lambda x: int((x == "positive").sum())),
            n_negative=("role", lambda x: int((x == "negative").sum())),
            residual_fro_mean=("graph_residual_fro", "mean"),
            rank1_energy_mean=(
                "graph_residual_rank1_energy_fraction",
                "mean",
            ),
        )
        .reset_index()
        .to_string(index=False)
    )

    print("\n===== EEG-A PROTOCOL CHECK =====")
    print(
        f"total chunks={len(candidates)}, "
        f"valid={len(valid)}, "
        f"invalid={int((candidates['status'] != 'ok').sum())}"
    )
    print(
        "No alpha selected. No predictor trained. "
        "No validation/test episode used."
    )

    print(
        "\n[OK] Candidates: "
        f"{OUT_DIR / 'eeg_a_trainonly_candidates.csv'}"
    )
    print(
        "[OK] Segments: "
        f"{OUT_DIR / 'eeg_a_trainonly_candidate_segments.csv'}"
    )
    print(
        "[OK] Protocol: "
        f"{OUT_DIR / 'protocol.json'}"
    )


if __name__ == "__main__":
    main()
