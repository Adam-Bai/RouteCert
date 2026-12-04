from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "metadata" / "chbmit_core_recording_audit.csv"

OUT_SCHEMA = ROOT / "config" / "chbmit_core18_schema.json"
OUT_MANIFEST = ROOT / "metadata" / "chbmit_core18_recording_validation.csv"

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10", "chb14"]

CORE18 = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]


def norm(name: str) -> str:
    return str(name).strip().upper().replace(" ", "")


def main() -> None:
    if not AUDIT_PATH.exists():
        raise FileNotFoundError(f"Missing audit table: {AUDIT_PATH}")

    df = pd.read_csv(AUDIT_PATH)
    df = df[
        df["patient"].isin(PATIENTS)
        & df["read_ok"]
    ].copy()

    target = [norm(ch) for ch in CORE18]
    rows = []

    for _, row in df.iterrows():
        available = [
            norm(ch)
            for ch in str(row["channel_names"]).split(" | ")
            if norm(ch) not in {"", "-"}
        ]

        available_set = set(available)
        missing = [ch for ch in target if ch not in available_set]

        rows.append(
            {
                "patient": row["patient"],
                "recording": row["recording"],
                "recording_index": row["recording_index"]
                if "recording_index" in row else None,
                "n_original_channels": row["n_channels"],
                "core18_complete": len(missing) == 0,
                "missing_core18": " | ".join(missing),
                "n_seizures": row["n_seizures"],
            }
        )

    result = pd.DataFrame(rows).sort_values(
        ["patient", "recording"]
    ).reset_index(drop=True)

    result.to_csv(OUT_MANIFEST, index=False)

    summary = (
        result.groupby("patient")
        .agg(
            n_recordings=("recording", "count"),
            core18_complete=("core18_complete", "sum"),
            incomplete=("core18_complete", lambda x: int((~x).sum())),
            seizures=("n_seizures", "sum"),
        )
        .reset_index()
    )

    schema = {
        "schema_name": "CHB-MIT canonical Core18 bipolar montage",
        "sampling_rate_hz": 256,
        "n_nodes": 18,
        "channels": CORE18,
        "primary_patients": [
            "chb01",
            "chb03",
            "chb05",
            "chb08",
            "chb10",
        ],
        "additional_montage_patient": "chb14",
        "excluded_channels_reason": [
            "reverse-polarity duplicate P7-T7",
            "duplicate T8-P8",
            "auxiliary FT9/FT10 temporal chain",
            "placeholder '-' entries",
        ],
    }

    OUT_SCHEMA.write_text(
        json.dumps(schema, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== CORE18 SCHEMA =====")
    print(f"Nodes: {len(CORE18)}")
    print("Channels:")
    for i, channel in enumerate(CORE18, 1):
        print(f"{i:02d}. {channel}")

    print("\n===== CORE18 RECORDING VALIDATION =====")
    print(summary.to_string(index=False))

    bad = result.loc[
        ~result["core18_complete"],
        ["patient", "recording", "missing_core18"],
    ]

    if bad.empty:
        print("\n[OK] All audited recordings contain the complete Core18 montage.")
    else:
        print("\n[WARN] Incomplete recordings:")
        print(bad.to_string(index=False))

    print(f"\n[OK] Saved schema: {OUT_SCHEMA}")
    print(f"[OK] Saved validation manifest: {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
