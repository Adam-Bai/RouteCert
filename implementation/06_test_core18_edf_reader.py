from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lib.edf_core18 import read_edf_header, read_edf_segment


ROOT = Path(__file__).resolve().parents[1]

SCHEMA_PATH = ROOT / "config" / "chbmit_core18_schema.json"
WINDOW_MANIFEST = ROOT / "metadata" / "chbmit_main_window_sampling_manifest.csv"

TEST_CASES = [
    ("chb01", "chb01_03.edf", 2980.0),
    ("chb05", "chb05_06.edf", 400.0),
    ("chb10", "chb10_12.edf", 6300.0),
]


def main() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    channels = schema["channels"]

    manifest = pd.read_csv(WINDOW_MANIFEST)

    print("\n===== CORE18 EDF READER TEST =====")
    print(f"Expected channels: {len(channels)}")
    print(f"Expected sampling rate: {schema['sampling_rate_hz']} Hz")

    for patient, recording, start_sec in TEST_CASES:
        row = manifest[
            (manifest["patient"] == patient)
            & (manifest["recording"] == recording)
        ].iloc[0]

        path = Path(row["path"])

        header = read_edf_header(path)

        signal, sfreq_hz = read_edf_segment(
            path=path,
            channels=channels,
            start_sec=start_sec,
            duration_sec=10.0,
        )

        print("\n" + "=" * 78)
        print(f"Patient:   {patient}")
        print(f"Recording: {recording}")
        print(f"Path:      {path}")
        print(f"EDF signals: {header.n_signals}")
        print(f"EDF record duration: {header.record_duration_sec} s")
        print(f"Segment: [{start_sec:.1f}, {start_sec + 10.0:.1f}) s")
        print(f"Signal shape: {signal.shape}")
        print(f"Sampling rate: {sfreq_hz:.1f} Hz")
        print(
            "Amplitude range: "
            f"[{signal.min():.3f}, {signal.max():.3f}]"
        )
        print(
            "Finite values: "
            f"{np.isfinite(signal).all()}"
        )

        assert signal.shape == (18, 2560), (
            f"Unexpected shape: {signal.shape}"
        )
        assert np.isclose(sfreq_hz, 256.0), (
            f"Unexpected sampling rate: {sfreq_hz}"
        )
        assert np.isfinite(signal).all(), "Signal contains NaN or Inf."

    print("\n[OK] Core18 EDF reader passed all test windows.")


if __name__ == "__main__":
    main()
