from __future__ import annotations

import argparse
import json
import os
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
MANIFEST_PATH = ROOT / "metadata" / "chbmit_main_window_sampling_manifest.csv"

OUT_ROOT = ROOT / "processed" / "core18_graph_v1"
INDEX_PATH = OUT_ROOT / "cache_index.csv"
LOG_DIR = ROOT / "logs"

MAIN_PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

WINDOW_SEC = 10.0
STRIDE_SEC = 2.0
TOPK = 5
COHERENCE_WEIGHT = 0.5
PLV_WEIGHT = 0.5

# A gap larger than one stride means excluded windows or a discontinuity.
SEQUENCE_GAP_TOLERANCE_SEC = 1e-6


def build_sequence_ids(starts: np.ndarray) -> np.ndarray:
    """Assign a new sequence id whenever valid windows are no longer contiguous."""
    if len(starts) == 0:
        return np.empty(0, dtype=np.int32)

    sequence_ids = np.zeros(len(starts), dtype=np.int32)
    current_id = 0

    for i in range(1, len(starts)):
        expected = starts[i - 1] + STRIDE_SEC
        if abs(starts[i] - expected) > SEQUENCE_GAP_TOLERANCE_SEC:
            current_id += 1
        sequence_ids[i] = current_id

    return sequence_ids


def cache_path_for(patient: str, recording: str) -> Path:
    return OUT_ROOT / patient / f"{Path(recording).stem}.npz"


def process_one_recording(task: dict) -> dict:
    """
    Extract all valid windows from one EDF recording and save one compressed cache.

    This function is process-safe and returns only lightweight extraction metadata.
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

    out_path = cache_path_for(patient, recording)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not overwrite:
        return {
            "patient": patient,
            "recording": recording,
            "status": "skipped_existing",
            "cache_path": str(out_path),
            "n_windows": len(rows),
            "elapsed_sec": 0.0,
            "error": "",
        }

    rows = sorted(rows, key=lambda r: int(r["window_index"]))

    starts = np.asarray(
        [float(row["window_start_sec"]) for row in rows],
        dtype=np.float32,
    )
    ends = np.asarray(
        [float(row["window_end_sec"]) for row in rows],
        dtype=np.float32,
    )
    labels = np.asarray(
        [int(row["label_binary"]) for row in rows],
        dtype=np.int8,
    )
    selected_for_training = np.asarray(
        [bool(row["selected_for_training"]) for row in rows],
        dtype=np.bool_,
    )
    window_indices = np.asarray(
        [int(row["window_index"]) for row in rows],
        dtype=np.int32,
    )
    sequence_ids = build_sequence_ids(starts)

    n_windows = len(rows)
    n_nodes = len(channels)

    x_all = np.empty((n_windows, n_nodes, 9), dtype=np.float32)
    a_all = np.empty((n_windows, n_nodes, n_nodes), dtype=np.float32)
    coh_all = np.empty((n_windows, n_nodes, n_nodes), dtype=np.float32)
    plv_all = np.empty((n_windows, n_nodes, n_nodes), dtype=np.float32)

    sfreq_hz: float | None = None
    feature_names: list[str] | None = None

    t0 = time.perf_counter()

    for idx, row in enumerate(rows):
        signal, current_sfreq = read_edf_segment(
            path=source_path,
            channels=channels,
            start_sec=float(row["window_start_sec"]),
            duration_sec=WINDOW_SEC,
        )

        if sfreq_hz is None:
            sfreq_hz = float(current_sfreq)
        elif not np.isclose(sfreq_hz, current_sfreq):
            raise RuntimeError(
                f"Inconsistent sampling rate in {recording}: "
                f"{sfreq_hz} versus {current_sfreq}"
            )

        features, names = node_features(signal, current_sfreq)
        adjacency, parts = build_dynamic_adjacency(
            signal=signal,
            sfreq_hz=current_sfreq,
            coherence_weight=COHERENCE_WEIGHT,
            plv_weight=PLV_WEIGHT,
            topk=TOPK,
        )

        if feature_names is None:
            feature_names = names

        x_all[idx] = features
        a_all[idx] = adjacency
        coh_all[idx] = parts["coherence"]
        plv_all[idx] = parts["plv"]

    if not np.isfinite(x_all).all():
        raise RuntimeError(f"Non-finite node feature found in {recording}")

    if not np.isfinite(a_all).all():
        raise RuntimeError(f"Non-finite adjacency found in {recording}")

    if not np.allclose(a_all, np.swapaxes(a_all, -1, -2), atol=1e-6):
        raise RuntimeError(f"Non-symmetric fused adjacency found in {recording}")

    if not np.allclose(
        np.diagonal(a_all, axis1=-2, axis2=-1),
        1.0,
        atol=1e-6,
    ):
        raise RuntimeError(f"Adjacency diagonal is not one in {recording}")

    metadata = {
        "patient": patient,
        "recording": recording,
        "source_path": str(source_path),
        "sampling_rate_hz": sfreq_hz,
        "window_sec": WINDOW_SEC,
        "stride_sec": STRIDE_SEC,
        "topk": TOPK,
        "coherence_weight": COHERENCE_WEIGHT,
        "plv_weight": PLV_WEIGHT,
        "n_windows": n_windows,
        "n_sequences": int(sequence_ids.max() + 1) if n_windows else 0,
        "feature_names": feature_names,
        "channels": channels,
    }

    # Atomic write: incomplete files are never mistaken for finished caches.
    tmp_path = out_path.with_suffix(".tmp.npz")

    np.savez_compressed(
        tmp_path,
        X=x_all,
        A=a_all,
        A_coh=coh_all,
        A_plv=plv_all,
        label=labels,
        selected_for_training=selected_for_training,
        window_index=window_indices,
        window_start_sec=starts,
        window_end_sec=ends,
        sequence_id=sequence_ids,
        metadata_json=np.asarray(json.dumps(metadata), dtype="U"),
    )

    tmp_path.replace(out_path)

    elapsed = time.perf_counter() - t0

    return {
        "patient": patient,
        "recording": recording,
        "status": "completed",
        "cache_path": str(out_path),
        "n_windows": n_windows,
        "n_sequences": int(sequence_ids.max() + 1) if n_windows else 0,
        "n_positive": int(labels.sum()),
        "n_selected_train": int(selected_for_training.sum()),
        "elapsed_sec": round(elapsed, 3),
        "error": "",
    }


def build_tasks(
    manifest: pd.DataFrame,
    channels: list[str],
    overwrite: bool,
) -> list[dict]:
    valid = manifest[
        manifest["patient"].isin(MAIN_PATIENTS)
        & manifest["label_binary"].notna()
    ].copy()

    valid["label_binary"] = valid["label_binary"].astype(int)
    valid["selected_for_training"] = (
        valid["selected_for_training"]
        .fillna(False)
        .astype(bool)
    )

    tasks = []

    for (patient, recording), group in valid.groupby(
        ["patient", "recording"],
        sort=True,
    ):
        group = group.sort_values("window_index")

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
                        "label_binary",
                        "selected_for_training",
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
        default=4,
        help="Number of recording-level worker processes.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract caches even when the .npz file already exists.",
    )
    parser.add_argument(
        "--limit-recordings",
        type=int,
        default=None,
        help="Optional debug limit on number of recordings.",
    )
    args = parser.parse_args()

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Missing schema: {SCHEMA_PATH}")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    channels = schema["channels"]

    manifest = pd.read_csv(MANIFEST_PATH)
    tasks = build_tasks(
        manifest=manifest,
        channels=channels,
        overwrite=args.overwrite,
    )

    if args.limit_recordings is not None:
        tasks = tasks[: args.limit_recordings]

    if not tasks:
        raise RuntimeError("No valid recording tasks were built.")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    total_windows = sum(len(task["rows"]) for task in tasks)

    print("\n===== CORE18 RECORDING-WISE GRAPH EXTRACTION =====")
    print(f"Patients:          {MAIN_PATIENTS}")
    print(f"Recordings:        {len(tasks)}")
    print(f"Valid windows:     {total_windows}")
    print(f"Workers:           {args.workers}")
    print(f"Output root:       {OUT_ROOT}")
    print("Graph:             0.5 coherence + 0.5 PLV, top-k=5")
    print("Resume policy:     skip existing cache unless --overwrite is used")

    results: list[dict] = []
    start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_one_recording, task): (
                task["patient"],
                task["recording"],
            )
            for task in tasks
        }

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Extracting recordings",
        ):
            patient, recording = futures[future]

            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "patient": patient,
                    "recording": recording,
                    "status": "failed",
                    "cache_path": "",
                    "n_windows": 0,
                    "elapsed_sec": 0.0,
                    "error": repr(exc),
                }

            results.append(result)

            status = result["status"]
            if status == "failed":
                print(
                    f"\n[FAILED] {patient}/{recording}: "
                    f"{result['error']}"
                )

    elapsed = time.perf_counter() - start

    index = pd.DataFrame(results).sort_values(
        ["patient", "recording"]
    ).reset_index(drop=True)

    index.to_csv(INDEX_PATH, index=False)

    completed = int((index["status"] == "completed").sum())
    skipped = int((index["status"] == "skipped_existing").sum())
    failed = int((index["status"] == "failed").sum())

    print("\n===== EXTRACTION SUMMARY =====")
    print(f"Completed: {completed}")
    print(f"Skipped:   {skipped}")
    print(f"Failed:    {failed}")
    print(f"Elapsed:   {elapsed / 3600.0:.2f} h")
    print(f"Index:     {INDEX_PATH}")

    if failed > 0:
        print("\n[WARN] Some recordings failed. Re-run after fixing errors; "
              "completed caches will be skipped automatically.")
        raise SystemExit(1)

    print("\n[OK] All requested recording caches are available.")


if __name__ == "__main__":
    main()
