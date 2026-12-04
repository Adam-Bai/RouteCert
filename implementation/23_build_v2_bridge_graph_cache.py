from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from lib.edf_core18 import read_edf_segment
from lib.eeg_graph_features import build_dynamic_adjacency, node_features


ROOT = Path(__file__).resolve().parents[1]

SCHEMA_PATH = ROOT / "config" / "chbmit_core18_schema.json"

V1_CACHE_ROOT = ROOT / "processed" / "core18_graph_v1"
V2_CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"

V2_MANIFEST_PATH = (
    ROOT / "metadata" / "chbmit_v2_forward_bridge_manifest.csv"
)

INDEX_PATH = V2_CACHE_ROOT / "cache_index.csv"
LOG_DIR = ROOT / "logs"

MAIN_PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

WINDOW_SEC = 10.0
TOPK = 5
COHERENCE_WEIGHT = 0.5
PLV_WEIGHT = 0.5


def v1_cache_path(patient: str, recording: str) -> Path:
    return V1_CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def v2_cache_path(patient: str, recording: str) -> Path:
    return V2_CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def check_disk_space() -> None:
    """
    v2 stores a near-complete copy of v1 plus 465 guard windows.

    Require enough free space for 1.25 × the total existing v1 cache size.
    This is conservative because compressed output size can vary slightly.
    """
    v1_files = list(V1_CACHE_ROOT.rglob("*.npz"))

    if not v1_files:
        raise FileNotFoundError(
            f"No v1 cache files found under: {V1_CACHE_ROOT}"
        )

    v1_bytes = sum(path.stat().st_size for path in v1_files)
    required_bytes = int(v1_bytes * 1.25)

    usage = shutil.disk_usage(ROOT)
    free_bytes = usage.free

    print("\n===== DISK SPACE PRECHECK =====")
    print(f"Existing v1 cache size: {v1_bytes / 1024**3:.2f} GB")
    print(f"Required free space:    {required_bytes / 1024**3:.2f} GB")
    print(f"Available free space:   {free_bytes / 1024**3:.2f} GB")

    if free_bytes < required_bytes:
        raise RuntimeError(
            "Insufficient free disk space for a full v2 bridge cache. "
            "Free space must be at least 1.25× the current v1 cache size."
        )


def extract_guard_graph(
    source_path: Path,
    channels: list[str],
    start_sec: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    list[str],
]:
    signal, sfreq_hz = read_edf_segment(
        path=source_path,
        channels=channels,
        start_sec=float(start_sec),
        duration_sec=WINDOW_SEC,
    )

    features, feature_names = node_features(signal, sfreq_hz)

    adjacency, parts = build_dynamic_adjacency(
        signal=signal,
        sfreq_hz=sfreq_hz,
        coherence_weight=COHERENCE_WEIGHT,
        plv_weight=PLV_WEIGHT,
        topk=TOPK,
    )

    if not np.isfinite(features).all():
        raise RuntimeError(
            f"Non-finite guard node features at start={start_sec}"
        )

    if not np.isfinite(adjacency).all():
        raise RuntimeError(
            f"Non-finite guard adjacency at start={start_sec}"
        )

    if not np.allclose(
        adjacency,
        adjacency.T,
        atol=1e-6,
    ):
        raise RuntimeError(
            f"Non-symmetric guard adjacency at start={start_sec}"
        )

    if not np.allclose(np.diag(adjacency), 1.0, atol=1e-6):
        raise RuntimeError(
            f"Guard adjacency diagonal is not one at start={start_sec}"
        )

    return (
        features.astype(np.float32),
        adjacency.astype(np.float32),
        parts["coherence"].astype(np.float32),
        parts["plv"].astype(np.float32),
        float(sfreq_hz),
        feature_names,
    )


def process_one_recording(task: dict) -> dict:
    """
    Merge v1 eval-visible windows with newly extracted forward-only guards.

    No v1 feature, graph, label, or sampling value is changed.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    patient = task["patient"]
    recording = task["recording"]
    source_path = Path(task["path"])
    rows = task["rows"]
    channels = task["channels"]
    overwrite = task["overwrite"]

    out_path = v2_cache_path(patient, recording)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not overwrite:
        return {
            "patient": patient,
            "recording": recording,
            "status": "skipped_existing",
            "cache_path": str(out_path),
            "n_windows": len(rows),
            "n_guard": int(
                sum(bool(row["is_guard_bridge"]) for row in rows)
            ),
            "n_sequences": np.nan,
            "elapsed_sec": 0.0,
            "error": "",
        }

    base_path = v1_cache_path(patient, recording)

    if not base_path.exists():
        raise FileNotFoundError(f"Missing v1 cache: {base_path}")

    rows = sorted(rows, key=lambda row: int(row["window_index"]))

    base = load_npz(base_path)

    n_nodes = len(channels)
    n_windows = len(rows)

    base_index = {
        int(window_index): idx
        for idx, window_index in enumerate(base["window_index"])
    }

    x_all = np.empty((n_windows, n_nodes, 9), dtype=np.float32)
    a_all = np.empty((n_windows, n_nodes, n_nodes), dtype=np.float32)
    coh_all = np.empty((n_windows, n_nodes, n_nodes), dtype=np.float32)
    plv_all = np.empty((n_windows, n_nodes, n_nodes), dtype=np.float32)

    labels = np.empty(n_windows, dtype=np.int8)
    eval_include = np.empty(n_windows, dtype=np.bool_)
    guard_bridge = np.empty(n_windows, dtype=np.bool_)
    selected_for_training = np.empty(n_windows, dtype=np.bool_)

    window_indices = np.empty(n_windows, dtype=np.int32)
    starts = np.empty(n_windows, dtype=np.float32)
    ends = np.empty(n_windows, dtype=np.float32)
    sequence_ids = np.empty(n_windows, dtype=np.int32)

    feature_names: list[str] | None = None
    sfreq_hz: float | None = None

    t0 = time.perf_counter()

    n_guard = 0
    n_reused = 0

    for target_idx, row in enumerate(rows):
        window_index = int(row["window_index"])
        is_guard = bool(row["is_guard_bridge"])
        is_eval = bool(row["eval_include"])
        expected_label = int(row["forward_label"])

        window_indices[target_idx] = window_index
        starts[target_idx] = float(row["window_start_sec"])
        ends[target_idx] = float(row["window_end_sec"])
        sequence_ids[target_idx] = int(
            row["forward_sequence_id_local"]
        )

        labels[target_idx] = expected_label
        eval_include[target_idx] = is_eval
        guard_bridge[target_idx] = is_guard
        selected_for_training[target_idx] = bool(
            row["selected_for_training"]
        )

        if is_guard:
            if expected_label != -1:
                raise RuntimeError(
                    f"Guard row does not have forward_label=-1: "
                    f"{patient}/{recording}/window={window_index}"
                )

            if is_eval or selected_for_training[target_idx]:
                raise RuntimeError(
                    f"Guard leaked to eval/loss: "
                    f"{patient}/{recording}/window={window_index}"
                )

            (
                features,
                adjacency,
                coherence,
                plv,
                current_sfreq,
                current_feature_names,
            ) = extract_guard_graph(
                source_path=source_path,
                channels=channels,
                start_sec=float(row["window_start_sec"]),
            )

            x_all[target_idx] = features
            a_all[target_idx] = adjacency
            coh_all[target_idx] = coherence
            plv_all[target_idx] = plv

            if sfreq_hz is None:
                sfreq_hz = current_sfreq
            elif not np.isclose(sfreq_hz, current_sfreq):
                raise RuntimeError(
                    f"Sampling-rate mismatch in guard extraction: "
                    f"{patient}/{recording}"
                )

            if feature_names is None:
                feature_names = current_feature_names

            n_guard += 1

        else:
            if window_index not in base_index:
                raise RuntimeError(
                    f"v2 eval-visible window missing from v1 cache: "
                    f"{patient}/{recording}/window={window_index}"
                )

            source_idx = base_index[window_index]

            source_label = int(base["label"][source_idx])

            if source_label != expected_label:
                raise RuntimeError(
                    f"Label mismatch against v1 cache: "
                    f"{patient}/{recording}/window={window_index}; "
                    f"v1={source_label}, v2={expected_label}"
                )

            x_all[target_idx] = base["X"][source_idx]
            a_all[target_idx] = base["A"][source_idx]
            coh_all[target_idx] = base["A_coh"][source_idx]
            plv_all[target_idx] = base["A_plv"][source_idx]

            source_selected = bool(
                base["selected_for_training"][source_idx]
            )

            if source_selected != selected_for_training[target_idx]:
                raise RuntimeError(
                    f"Training-selection mismatch against v1 cache: "
                    f"{patient}/{recording}/window={window_index}; "
                    f"v1={source_selected}, "
                    f"v2={selected_for_training[target_idx]}"
                )

            n_reused += 1

    # Every v1 window must remain in v2 exactly once.
    expected_v1_indices = set(base_index.keys())
    actual_v2_eval_indices = set(
        window_indices[eval_include].astype(int).tolist()
    )

    if expected_v1_indices != actual_v2_eval_indices:
        missing = sorted(expected_v1_indices - actual_v2_eval_indices)[:10]
        extra = sorted(actual_v2_eval_indices - expected_v1_indices)[:10]

        raise RuntimeError(
            f"v1/v2 eval index mismatch in {patient}/{recording}; "
            f"missing={missing}, extra={extra}"
        )

    if not np.isfinite(x_all).all():
        raise RuntimeError(
            f"Non-finite v2 node features: {patient}/{recording}"
        )

    if not np.isfinite(a_all).all():
        raise RuntimeError(
            f"Non-finite v2 adjacency: {patient}/{recording}"
        )

    if not np.allclose(
        a_all,
        np.swapaxes(a_all, -1, -2),
        atol=1e-6,
    ):
        raise RuntimeError(
            f"Non-symmetric v2 adjacency: {patient}/{recording}"
        )

    if not np.allclose(
        np.diagonal(a_all, axis1=-2, axis2=-1),
        1.0,
        atol=1e-6,
    ):
        raise RuntimeError(
            f"v2 adjacency diagonal is not one: {patient}/{recording}"
        )

    if np.any(labels[guard_bridge] != -1):
        raise RuntimeError(
            f"Invalid guard labels in {patient}/{recording}"
        )

    if np.any(eval_include[guard_bridge]):
        raise RuntimeError(
            f"Guard entered evaluation in {patient}/{recording}"
        )

    if np.any(selected_for_training[guard_bridge]):
        raise RuntimeError(
            f"Guard entered training loss in {patient}/{recording}"
        )

    if np.any(labels[eval_include] < 0):
        raise RuntimeError(
            f"Invalid eval label in {patient}/{recording}"
        )

    metadata = {
        "cache_version": "core18_graph_v2_bridge",
        "patient": patient,
        "recording": recording,
        "source_path": str(source_path),
        "sampling_rate_hz": sfreq_hz,
        "window_sec": WINDOW_SEC,
        "stride_sec": 2.0,
        "topk": TOPK,
        "coherence_weight": COHERENCE_WEIGHT,
        "plv_weight": PLV_WEIGHT,
        "n_windows_forward": int(n_windows),
        "n_windows_eval": int(eval_include.sum()),
        "n_guard_bridge": int(n_guard),
        "n_sequences_forward": int(sequence_ids.max() + 1),
        "n_reused_from_v1": int(n_reused),
        "feature_names": feature_names,
        "channels": channels,
        "forward_semantics": (
            "negative_candidate and positive_preonset are evaluated; "
            "excluded_preonset_guard is forward-only with label=-1; "
            "onset boundary, ictal, and postictal windows are omitted "
            "and terminate memory continuity."
        ),
    }

    temporary_path = out_path.with_suffix(".tmp.npz")

    np.savez_compressed(
        temporary_path,
        X=x_all,
        A=a_all,
        A_coh=coh_all,
        A_plv=plv_all,
        label=labels,
        eval_include=eval_include,
        is_guard_bridge=guard_bridge,
        selected_for_training=selected_for_training,
        window_index=window_indices,
        window_start_sec=starts,
        window_end_sec=ends,
        sequence_id=sequence_ids,
        metadata_json=np.asarray(json.dumps(metadata), dtype="U"),
    )

    temporary_path.replace(out_path)

    elapsed_sec = time.perf_counter() - t0

    return {
        "patient": patient,
        "recording": recording,
        "status": "completed",
        "cache_path": str(out_path),
        "n_windows": int(n_windows),
        "n_guard": int(n_guard),
        "n_sequences": int(sequence_ids.max() + 1),
        "n_reused_from_v1": int(n_reused),
        "elapsed_sec": round(elapsed_sec, 3),
        "error": "",
    }


def build_tasks(
    manifest: pd.DataFrame,
    channels: list[str],
    overwrite: bool,
    requested_recordings: set[str] | None,
    patients: list[str],
) -> list[dict]:
    required = {
        "patient",
        "recording",
        "path",
        "split",
        "window_index",
        "window_start_sec",
        "window_end_sec",
        "forward_label",
        "forward_include",
        "eval_include",
        "is_guard_bridge",
        "selected_for_training",
        "forward_sequence_id_local",
    }

    missing = required - set(manifest.columns)

    if missing:
        raise RuntimeError(
            f"V2 manifest missing columns: {sorted(missing)}"
        )

    forward = manifest[
        manifest["patient"].isin(patients)
        & manifest["forward_include"].astype(bool)
    ].copy()

    if requested_recordings is not None:
        forward = forward[
            forward["recording"].isin(requested_recordings)
        ].copy()

    tasks = []

    for (patient, recording), group in forward.groupby(
        ["patient", "recording"],
        sort=True,
    ):
        group = group.sort_values("window_index").copy()

        if group["path"].nunique() != 1:
            raise RuntimeError(
                f"Multiple source paths in {patient}/{recording}"
            )

        tasks.append(
            {
                "patient": patient,
                "recording": recording,
                "path": group["path"].iloc[0],
                "rows": group[
                    [
                        "window_index",
                        "window_start_sec",
                        "window_end_sec",
                        "forward_label",
                        "eval_include",
                        "is_guard_bridge",
                        "selected_for_training",
                        "forward_sequence_id_local",
                    ]
                ].to_dict("records"),
                "channels": channels,
                "overwrite": overwrite,
            }
        )

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of recording-level worker processes.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild v2 caches even if they already exist.",
    )

    parser.add_argument(
        "--patients",
        nargs="+",
        default=MAIN_PATIENTS,
    )

    parser.add_argument(
        "--recordings",
        nargs="+",
        default=None,
        help="Optional exact EDF recording names, e.g. chb08_13.edf",
    )

    parser.add_argument(
        "--limit-recordings",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--skip-disk-check",
        action="store_true",
        help="Only for smoke tests; do not use for the full build.",
    )

    args = parser.parse_args()

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Missing schema: {SCHEMA_PATH}")

    if not V2_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing v2 manifest: {V2_MANIFEST_PATH}"
        )

    if not args.skip_disk_check:
        check_disk_space()

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    channels = schema["channels"]

    manifest = pd.read_csv(V2_MANIFEST_PATH)

    recordings = (
        set(args.recordings)
        if args.recordings is not None
        else None
    )

    tasks = build_tasks(
        manifest=manifest,
        channels=channels,
        overwrite=args.overwrite,
        requested_recordings=recordings,
        patients=list(args.patients),
    )

    if args.limit_recordings is not None:
        tasks = tasks[:args.limit_recordings]

    if not tasks:
        raise RuntimeError("No v2 bridge cache tasks were built.")

    V2_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    print("\n===== BUILD CORE18 GRAPH V2 BRIDGE CACHE =====")
    print(f"Tasks: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Output root: {V2_CACHE_ROOT}")

    index_rows = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_one_recording, task): task
            for task in tasks
        }

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Building v2 bridge caches",
        ):
            task = futures[future]

            try:
                row = future.result()
            except Exception as error:
                row = {
                    "patient": task["patient"],
                    "recording": task["recording"],
                    "status": "failed",
                    "cache_path": "",
                    "n_windows": np.nan,
                    "n_guard": np.nan,
                    "n_sequences": np.nan,
                    "n_reused_from_v1": np.nan,
                    "elapsed_sec": np.nan,
                    "error": repr(error),
                }

            index_rows.append(row)

            if row["status"] == "failed":
                print(
                    f"\n[FAILED] "
                    f"{task['patient']}/{task['recording']}: "
                    f"{row['error']}"
                )

    index = pd.DataFrame(index_rows).sort_values(
        ["patient", "recording"]
    )

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(INDEX_PATH, index=False)

    completed = int((index["status"] == "completed").sum())
    skipped = int((index["status"] == "skipped_existing").sum())
    failed = int((index["status"] == "failed").sum())

    print("\n===== V2 BRIDGE CACHE SUMMARY =====")
    print(f"Completed: {completed}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")
    print(
        "Total guard windows: "
        f"{int(index['n_guard'].fillna(0).sum())}"
    )
    print(
        "Total reused v1 windows: "
        f"{int(index['n_reused_from_v1'].fillna(0).sum())}"
    )
    print(f"Index: {INDEX_PATH}")

    if failed:
        raise SystemExit(1)

    print("\n[OK] v2 bridge cache build completed.")


if __name__ == "__main__":
    main()
