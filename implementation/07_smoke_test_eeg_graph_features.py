from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lib.edf_core18 import read_edf_segment
from lib.eeg_graph_features import (
    build_dynamic_adjacency,
    node_features,
)


ROOT = Path(__file__).resolve().parents[1]

SCHEMA_PATH = ROOT / "config" / "chbmit_core18_schema.json"
MANIFEST_PATH = ROOT / "metadata" / "chbmit_main_window_sampling_manifest.csv"

TEST_WINDOWS = [
    ("chb01", "chb01_03.edf", 2980.0),
    ("chb05", "chb05_06.edf", 400.0),
    ("chb10", "chb10_12.edf", 6300.0),
]


def graph_stats(adjacency: np.ndarray) -> dict[str, float]:
    off_diag = adjacency[~np.eye(adjacency.shape[0], dtype=bool)]

    return {
        "min_offdiag": float(off_diag.min()),
        "mean_offdiag": float(off_diag.mean()),
        "max_offdiag": float(off_diag.max()),
        "density_nonzero": float(np.mean(off_diag > 0)),
        "symmetry_error": float(np.abs(adjacency - adjacency.T).max()),
    }


def main() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    channels = schema["channels"]

    manifest = pd.read_csv(MANIFEST_PATH)

    print("\n===== EEG GRAPH FEATURE SMOKE TEST =====")

    for patient, recording, start_sec in TEST_WINDOWS:
        row = manifest[
            (manifest["patient"] == patient)
            & (manifest["recording"] == recording)
        ].iloc[0]

        signal, sfreq_hz = read_edf_segment(
            path=row["path"],
            channels=channels,
            start_sec=start_sec,
            duration_sec=10.0,
        )

        features, feature_names = node_features(signal, sfreq_hz)

        adjacency, parts = build_dynamic_adjacency(
            signal=signal,
            sfreq_hz=sfreq_hz,
            coherence_weight=0.5,
            plv_weight=0.5,
            topk=5,
        )

        print("\n" + "=" * 78)
        print(f"Patient:   {patient}")
        print(f"Recording: {recording}")
        print(f"Window:    [{start_sec:.1f}, {start_sec + 10.0:.1f}) sec")
        print(f"Signal:    {signal.shape}")
        print(f"Features:  {features.shape}")
        print("Feature names:", feature_names)
        print(
            "Feature finite:",
            bool(np.isfinite(features).all()),
        )
        print(
            "Feature range:",
            f"[{features.min():.6f}, {features.max():.6f}]",
        )
        print(
            "Adjacency:",
            adjacency.shape,
        )
        print("Graph stats:", graph_stats(adjacency))
        print(
            "Coherence range:",
            f"[{parts['coherence'].min():.6f}, "
            f"{parts['coherence'].max():.6f}]",
        )
        print(
            "PLV range:",
            f"[{parts['plv'].min():.6f}, "
            f"{parts['plv'].max():.6f}]",
        )

        assert features.shape == (18, 9)
        assert adjacency.shape == (18, 18)
        assert np.isfinite(features).all()
        assert np.isfinite(adjacency).all()
        assert np.allclose(adjacency, adjacency.T, atol=1e-6)
        assert np.allclose(np.diag(adjacency), 1.0, atol=1e-6)

    print("\n[OK] Node features and dynamic graph construction passed smoke tests.")


if __name__ == "__main__":
    main()
