from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from tqdm import tqdm


RAW_ROOT = Path.home() / "routecert_data" / "chbmit_eeg_raw"
OUT_DIR = Path(__file__).resolve().parents[1] / "metadata"

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10", "chb14"]


def read_text_field(data: bytes) -> str:
    return data.decode("latin-1", errors="ignore").strip()


def parse_int_field(data: bytes, default: int = 0) -> int:
    text = read_text_field(data)
    try:
        return int(text)
    except ValueError:
        return default


def parse_float_field(data: bytes, default: float | None = None) -> float | None:
    text = read_text_field(data)
    try:
        return float(text)
    except ValueError:
        return default


def parse_edf_header(edf_path: Path) -> dict:
    """Read only standard EDF header fields; no third-party EDF reader required."""
    with edf_path.open("rb") as f:
        fixed = f.read(256)

        if len(fixed) < 256:
            raise ValueError("File is shorter than the EDF fixed header.")

        header_bytes = parse_int_field(fixed[184:192], default=256)
        n_records = parse_int_field(fixed[236:244], default=-1)
        record_duration = parse_float_field(fixed[244:252], default=None)
        n_signals = parse_int_field(fixed[252:256], default=0)

        if n_signals <= 0:
            raise ValueError(f"Invalid EDF signal count: {n_signals}")

        remaining = f.read(max(0, header_bytes - 256))

    needed = n_signals * 16
    if len(remaining) < needed:
        raise ValueError("Incomplete EDF signal-label section.")

    labels_raw = remaining[:needed]
    labels = [
        read_text_field(labels_raw[i * 16 : (i + 1) * 16])
        for i in range(n_signals)
    ]

    samples_offset = n_signals * (
        16 + 80 + 8 + 8 + 8 + 8 + 8 + 80
    )
    samples_block = remaining[samples_offset : samples_offset + n_signals * 8]

    samples_per_record = [
        parse_int_field(samples_block[i * 8 : (i + 1) * 8], default=0)
        for i in range(n_signals)
    ]

    valid_samples = [x for x in samples_per_record if x > 0]
    median_samples = sorted(valid_samples)[len(valid_samples) // 2] if valid_samples else 0

    sfreq_hz = (
        median_samples / record_duration
        if record_duration and record_duration > 0 and median_samples > 0
        else None
    )

    duration_sec = (
        n_records * record_duration
        if n_records >= 0 and record_duration is not None
        else None
    )

    return {
        "n_channels": n_signals,
        "sfreq_hz": sfreq_hz,
        "duration_sec": duration_sec,
        "channel_names": " | ".join(labels),
    }


def parse_seconds(text: str) -> float | None:
    match = re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*seconds",
        text,
        flags=re.IGNORECASE,
    )
    return float(match.group(1)) if match else None


def parse_summary(summary_path: Path) -> dict[str, list[tuple[float, float]]]:
    if not summary_path.exists():
        return {}

    text = summary_path.read_text(errors="ignore")
    blocks = re.split(r"\n(?=\s*File Name:)", text, flags=re.IGNORECASE)
    seizure_map: dict[str, list[tuple[float, float]]] = {}

    for block in blocks:
        file_match = re.search(
            r"File Name:\s*(chb\d+_\d+\.edf)",
            block,
            flags=re.IGNORECASE,
        )
        if not file_match:
            continue

        recording = file_match.group(1).lower()

        starts = re.findall(
            r"Seizure(?:\s+\d+)?\s+Start\s+Time:\s*([^\n\r]+)",
            block,
            flags=re.IGNORECASE,
        )
        ends = re.findall(
            r"Seizure(?:\s+\d+)?\s+End\s+Time:\s*([^\n\r]+)",
            block,
            flags=re.IGNORECASE,
        )

        intervals = []
        for start_text, end_text in zip(starts, ends):
            start = parse_seconds(start_text)
            end = parse_seconds(end_text)
            if start is not None and end is not None:
                intervals.append((start, end))

        seizure_map[recording] = intervals

    return seizure_map


def audit_one_edf(edf_path: Path, intervals: list[tuple[float, float]]) -> dict:
    row = {
        "patient": edf_path.parent.name,
        "recording": edf_path.name,
        "path": str(edf_path.resolve()),
        "file_size_mb": round(edf_path.stat().st_size / 1024**2, 2),
        "read_ok": False,
        "n_channels": None,
        "sfreq_hz": None,
        "duration_sec": None,
        "channel_names": None,
        "n_seizures": len(intervals),
        "seizure_intervals_sec": str(intervals),
        "error": None,
    }

    try:
        info = parse_edf_header(edf_path)
        row.update(info)
        row["read_ok"] = True
    except Exception as exc:
        row["error"] = repr(exc)

    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for patient in PATIENTS:
        patient_dir = RAW_ROOT / patient
        if not patient_dir.exists():
            print(f"[WARN] Missing directory: {patient_dir}")
            continue

        seizure_map = parse_summary(patient_dir / f"{patient}-summary.txt")
        edf_files = sorted(patient_dir.glob("*.edf"))

        print(
            f"[INFO] {patient}: {len(edf_files)} EDF files; "
            f"{sum(len(v) for v in seizure_map.values())} parsed seizures."
        )

        for edf_path in tqdm(edf_files, desc=f"Auditing {patient}", leave=False):
            rows.append(
                audit_one_edf(
                    edf_path,
                    seizure_map.get(edf_path.name.lower(), []),
                )
            )

    if not rows:
        raise RuntimeError(f"No EDF files found under {RAW_ROOT}")

    df = pd.DataFrame(rows).sort_values(
        ["patient", "recording"]
    ).reset_index(drop=True)

    audit_path = OUT_DIR / "chbmit_core_recording_audit.csv"
    df.to_csv(audit_path, index=False)

    summary = (
        df.groupby("patient", dropna=False)
        .agg(
            n_recordings=("recording", "count"),
            n_readable=("read_ok", "sum"),
            total_hours=("duration_sec", lambda x: round(x.sum() / 3600, 2)),
            seizure_recordings=("n_seizures", lambda x: int((x > 0).sum())),
            total_seizures=("n_seizures", "sum"),
            median_channels=("n_channels", "median"),
            median_sfreq_hz=("sfreq_hz", "median"),
        )
        .reset_index()
    )

    summary_path = OUT_DIR / "chbmit_core_patient_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n===== CORE PATIENT SUMMARY =====")
    print(summary.to_string(index=False))
    print(f"\n[OK] Saved: {audit_path}")
    print(f"[OK] Saved: {summary_path}")


if __name__ == "__main__":
    main()
