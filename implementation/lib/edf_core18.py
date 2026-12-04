from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class EDFHeader:
    path: Path
    header_bytes: int
    n_records: int
    record_duration_sec: float
    n_signals: int
    labels: list[str]
    physical_mins: np.ndarray
    physical_maxs: np.ndarray
    digital_mins: np.ndarray
    digital_maxs: np.ndarray
    samples_per_record: np.ndarray
    bytes_per_record: int


def _text(data: bytes | str) -> str:
    """Convert EDF header fields to stripped text."""
    if isinstance(data, bytes):
        return data.decode("latin-1", errors="ignore").strip()
    return str(data).strip()


def _int(data: bytes, default: int = 0) -> int:
    try:
        return int(_text(data))
    except ValueError:
        return default


def _float(data: bytes, default: float = 0.0) -> float:
    try:
        return float(_text(data))
    except ValueError:
        return default


def _read_field_block(
    raw: bytes,
    offset: int,
    width: int,
    n: int,
) -> tuple[list[str], int]:
    values = [
        _text(raw[offset + i * width : offset + (i + 1) * width])
        for i in range(n)
    ]
    return values, offset + width * n


def read_edf_header(path: str | Path) -> EDFHeader:
    """
    Read the EDF header without loading waveform samples.

    CHB-MIT EDF recordings use 16-bit little-endian signed integer samples.
    """
    path = Path(path)

    with path.open("rb") as f:
        fixed = f.read(256)

        if len(fixed) != 256:
            raise ValueError(f"Invalid EDF fixed header: {path}")

        header_bytes = _int(fixed[184:192], default=256)
        n_records = _int(fixed[236:244], default=-1)
        record_duration_sec = _float(fixed[244:252], default=1.0)
        n_signals = _int(fixed[252:256], default=0)

        if n_signals <= 0:
            raise ValueError(f"Invalid EDF signal count: {n_signals}")

        remaining = f.read(header_bytes - 256)

    expected = n_signals * 256
    if len(remaining) < expected:
        raise ValueError(
            f"Incomplete EDF signal header in {path}. "
            f"Expected at least {expected} bytes, got {len(remaining)}."
        )

    offset = 0

    labels, offset = _read_field_block(remaining, offset, 16, n_signals)
    _, offset = _read_field_block(remaining, offset, 80, n_signals)  # transducer
    _, offset = _read_field_block(remaining, offset, 8, n_signals)   # physical dimension

    physical_min_text, offset = _read_field_block(
        remaining, offset, 8, n_signals
    )
    physical_max_text, offset = _read_field_block(
        remaining, offset, 8, n_signals
    )
    digital_min_text, offset = _read_field_block(
        remaining, offset, 8, n_signals
    )
    digital_max_text, offset = _read_field_block(
        remaining, offset, 8, n_signals
    )

    _, offset = _read_field_block(remaining, offset, 80, n_signals)  # prefilter
    samples_text, offset = _read_field_block(remaining, offset, 8, n_signals)
    _, offset = _read_field_block(remaining, offset, 32, n_signals)  # reserved

    physical_mins = np.asarray(
        [_float(x, default=0.0) for x in physical_min_text],
        dtype=np.float64,
    )
    physical_maxs = np.asarray(
        [_float(x, default=1.0) for x in physical_max_text],
        dtype=np.float64,
    )
    digital_mins = np.asarray(
        [_float(x, default=-32768.0) for x in digital_min_text],
        dtype=np.float64,
    )
    digital_maxs = np.asarray(
        [_float(x, default=32767.0) for x in digital_max_text],
        dtype=np.float64,
    )
    samples_per_record = np.asarray(
        [_int(x, default=0) for x in samples_text],
        dtype=np.int64,
    )

    if np.any(samples_per_record <= 0):
        raise ValueError(f"Invalid samples-per-record values in {path}")

    bytes_per_record = int(np.sum(samples_per_record) * 2)

    return EDFHeader(
        path=path,
        header_bytes=header_bytes,
        n_records=n_records,
        record_duration_sec=record_duration_sec,
        n_signals=n_signals,
        labels=labels,
        physical_mins=physical_mins,
        physical_maxs=physical_maxs,
        digital_mins=digital_mins,
        digital_maxs=digital_maxs,
        samples_per_record=samples_per_record,
        bytes_per_record=bytes_per_record,
    )


def _normalize_channel(name: str) -> str:
    return str(name).strip().upper().replace(" ", "")


def _resolve_channel_indices(
    labels: list[str],
    target_channels: list[str],
) -> list[int]:
    lookup: dict[str, int] = {}

    for idx, label in enumerate(labels):
        normalized = _normalize_channel(label)

        if normalized and normalized not in lookup:
            lookup[normalized] = idx

    indices: list[int] = []
    missing: list[str] = []

    for channel in target_channels:
        normalized = _normalize_channel(channel)

        if normalized not in lookup:
            missing.append(channel)
        else:
            indices.append(lookup[normalized])

    if missing:
        raise ValueError(
            "EDF recording is missing requested Core18 channels: "
            + ", ".join(missing)
        )

    return indices


def read_edf_segment(
    path: str | Path,
    channels: list[str],
    start_sec: float,
    duration_sec: float,
) -> tuple[np.ndarray, float]:
    """
    Read a segment from an EDF file.

    Returns:
        signal:
            Float32 array with shape [n_channels, n_samples].
        sfreq_hz:
            Sampling frequency.

    Restriction:
        The requested segment must start and end on EDF record boundaries.
        This is satisfied by our current 10-second windows with 2-second stride,
        because CHB-MIT records use 1-second EDF data records.
    """
    header = read_edf_header(path)

    if header.record_duration_sec <= 0:
        raise ValueError("EDF record duration must be positive.")

    selected_indices = _resolve_channel_indices(header.labels, channels)

    selected_samples = header.samples_per_record[selected_indices]

    if len(set(selected_samples.tolist())) != 1:
        raise ValueError(
            "Selected channels have inconsistent samples-per-record values."
        )

    samples_per_record = int(selected_samples[0])
    sfreq_hz = samples_per_record / header.record_duration_sec

    start_record_float = start_sec / header.record_duration_sec
    n_records_float = duration_sec / header.record_duration_sec

    start_record = int(round(start_record_float))
    n_records_to_read = int(round(n_records_float))

    if not np.isclose(start_record_float, start_record, atol=1e-8):
        raise ValueError(
            f"start_sec={start_sec} is not aligned to EDF record duration "
            f"{header.record_duration_sec}."
        )

    if not np.isclose(n_records_float, n_records_to_read, atol=1e-8):
        raise ValueError(
            f"duration_sec={duration_sec} is not aligned to EDF record duration "
            f"{header.record_duration_sec}."
        )

    if start_record < 0 or n_records_to_read <= 0:
        raise ValueError("Invalid EDF segment request.")

    if header.n_records >= 0 and start_record + n_records_to_read > header.n_records:
        raise ValueError(
            f"Requested segment exceeds EDF duration: {path.name}, "
            f"start_record={start_record}, n_records={n_records_to_read}, "
            f"available={header.n_records}."
        )

    samples_per_signal = header.samples_per_record.tolist()
    sample_offsets = np.cumsum([0] + samples_per_signal[:-1]).astype(int)

    total_samples = n_records_to_read * samples_per_record
    output = np.empty(
        (len(channels), total_samples),
        dtype=np.float32,
    )

    with Path(path).open("rb") as f:
        data_offset = (
            header.header_bytes
            + start_record * header.bytes_per_record
        )
        f.seek(data_offset)

        for record_idx in range(n_records_to_read):
            raw_record = f.read(header.bytes_per_record)

            if len(raw_record) != header.bytes_per_record:
                raise IOError(
                    f"Unexpected EOF while reading {Path(path).name} "
                    f"at EDF record {start_record + record_idx}."
                )

            record_samples = np.frombuffer(
                raw_record,
                dtype="<i2",
            )

            for output_idx, signal_idx in enumerate(selected_indices):
                offset = int(sample_offsets[signal_idx])
                n_samples = int(header.samples_per_record[signal_idx])

                digital = record_samples[offset : offset + n_samples].astype(
                    np.float32
                )

                dmin = float(header.digital_mins[signal_idx])
                dmax = float(header.digital_maxs[signal_idx])
                pmin = float(header.physical_mins[signal_idx])
                pmax = float(header.physical_maxs[signal_idx])

                if dmax == dmin:
                    raise ValueError(
                        f"Invalid digital range in channel "
                        f"{header.labels[signal_idx]}"
                    )

                physical = (
                    pmin
                    + (digital - dmin) * (pmax - pmin) / (dmax - dmin)
                )

                left = record_idx * samples_per_record
                right = left + samples_per_record
                output[output_idx, left:right] = physical

    return output, float(sfreq_hz)
