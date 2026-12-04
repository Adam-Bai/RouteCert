from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from lib.edf_core18 import read_edf_segment
from lib.eeg_graph_features import build_dynamic_adjacency, node_features


ROOT = Path(__file__).resolve().parents[1]

SCHEMA_PATH = ROOT / "config" / "chbmit_core18_schema.json"
MANIFEST_PATH = ROOT / "metadata" / "chbmit_main_window_sampling_manifest.csv"

N_WINDOWS = 50
SEED = 20260621


def main() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    channels = schema["channels"]

    df = pd.read_csv(MANIFEST_PATH)

    candidates = df[
        (
            (df["split"] == "train")
            & (df["selected_for_training"])
        )
        | (
            df["split"].isin(["val", "test"])
            & df["label_binary"].notna()
        )
    ].copy()

    sample = candidates.sample(
        n=min(N_WINDOWS, len(candidates)),
        random_state=SEED,
    ).sort_values(["patient", "recording_index", "window_index"])

    print("\n===== GRAPH EXTRACTION BENCHMARK =====")
    print(f"Windows benchmarked: {len(sample)}")
    print("Graph: 0.5 coherence + 0.5 PLV, top-k=5")

    read_times = []
    feature_times = []
    graph_times = []
    total_start = time.perf_counter()

    for _, row in tqdm(
        sample.iterrows(),
        total=len(sample),
        desc="Benchmarking",
    ):
        t0 = time.perf_counter()

        signal, sfreq_hz = read_edf_segment(
            path=row["path"],
            channels=channels,
            start_sec=float(row["window_start_sec"]),
            duration_sec=float(row["window_sec"]),
        )

        t1 = time.perf_counter()

        _features, _ = node_features(signal, sfreq_hz)

        t2 = time.perf_counter()

        _adjacency, _parts = build_dynamic_adjacency(
            signal=signal,
            sfreq_hz=sfreq_hz,
            coherence_weight=0.5,
            plv_weight=0.5,
            topk=5,
        )

        t3 = time.perf_counter()

        read_times.append(t1 - t0)
        feature_times.append(t2 - t1)
        graph_times.append(t3 - t2)

    elapsed = time.perf_counter() - total_start

    mean_read = sum(read_times) / len(read_times)
    mean_feat = sum(feature_times) / len(feature_times)
    mean_graph = sum(graph_times) / len(graph_times)
    mean_total = mean_read + mean_feat + mean_graph

    print("\n===== TIMING =====")
    print(f"Mean EDF read time/window:  {mean_read:.4f} s")
    print(f"Mean node feature time:     {mean_feat:.4f} s")
    print(f"Mean graph build time:      {mean_graph:.4f} s")
    print(f"Mean total time/window:     {mean_total:.4f} s")
    print(f"Observed total time:        {elapsed:.2f} s")

    for n_windows in [3120, 10000, 50000, 150000]:
        hours = n_windows * mean_total / 3600.0
        print(
            f"Estimated serial time for {n_windows:>6} windows: "
            f"{hours:.2f} h"
        )

    print(
        "\nInterpretation: "
        "if full extraction is too slow, we will switch to recording-wise "
        "sequential extraction with cache reuse rather than changing the "
        "scientific graph definition."
    )


if __name__ == "__main__":
    main()
