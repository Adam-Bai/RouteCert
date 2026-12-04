#!/usr/bin/env python3
"""Build the frozen PEMS-BAY data, graph, and chronological split contract.

This stage performs inventory only.  It verifies and extracts the pinned
archive, reads HDF5 axis metadata (sensor IDs and timestamps), constructs the
static sensor propagation operator from the distance file, and freezes the
55/15/10/10/10 chronological partition with boundary embargoes.

The HDF5 signal dataset is never materialized.  In particular, no speed value
from model-train, validation, calibration, or lockbox is read by this stage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = (
    ROOT
    / "data"
    / "traffic_real"
    / "pems_bay_tsl_mirror_v1"
    / "pems_bay_tsl.zip"
)
DEFAULT_RAW = ROOT / "data" / "traffic_real" / "pems_bay_routecert_v1" / "raw"
DEFAULT_OUT = ROOT / "results" / "pems_bay_frozen_data_contract_v1"
EXPECTED_ARCHIVE_SHA256 = (
    "f59f810b3ed12e40514dbe30aeb916996415c442818992e0071baf7b51f84845"
)
EXPECTED_MEMBERS = {
    "distances_bay.csv",
    "sensor_locations_bay.csv",
    "pems_bay.h5",
}
SPLIT_FRACTIONS = (
    ("model_train", 0.00, 0.55),
    ("adapter_fit", 0.55, 0.70),
    ("adapter_validation", 0.70, 0.80),
    ("adapter_calibration", 0.80, 0.90),
    ("lockbox", 0.90, 1.00),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify PEMS-BAY and freeze its graph/time contract without reading "
            "the HDF5 speed-value dataset."
        )
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--expected-archive-sha256", default=EXPECTED_ARCHIVE_SHA256)
    parser.add_argument("--history-steps", type=int, default=12)
    parser.add_argument("--prediction-horizon-steps", type=int, default=12)
    parser.add_argument("--adjacency-threshold", type=float, default=0.10)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected_output(path: Path) -> None:
    lowered = [part.lower() for part in path.parts]
    if any(part in {"test", "testing", "lockbox", "protected"} for part in lowered):
        raise RuntimeError(f"Refusing protected output path: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def safe_member_name(name: str) -> bool:
    path = Path(name)
    return not path.is_absolute() and ".." not in path.parts and len(path.parts) == 1


def extract_verified_archive(
    archive: Path,
    raw_dir: Path,
    expected_sha256: str,
) -> dict[str, Any]:
    if not archive.is_file():
        raise FileNotFoundError(archive)
    observed_sha256 = sha256_file(archive)
    if observed_sha256 != expected_sha256:
        raise RuntimeError(
            f"Archive SHA256 mismatch: expected={expected_sha256}, observed={observed_sha256}"
        )
    with zipfile.ZipFile(archive, "r") as handle:
        members = handle.infolist()
        names = {member.filename for member in members if not member.is_dir()}
        if names != EXPECTED_MEMBERS:
            raise RuntimeError(f"Unexpected archive members: {sorted(names)}")
        if not all(safe_member_name(name) for name in names):
            raise RuntimeError("Unsafe archive member path")
        bad_member = handle.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Corrupt archive member: {bad_member}")
        raw_dir.mkdir(parents=True, exist_ok=True)
        for member in members:
            if member.is_dir():
                continue
            target = raw_dir / member.filename
            if target.exists():
                with handle.open(member, "r") as source:
                    member_hash = hashlib.sha256()
                    while True:
                        block = source.read(1024 * 1024)
                        if not block:
                            break
                        member_hash.update(block)
                if member_hash.hexdigest() != sha256_file(target):
                    raise RuntimeError(f"Existing extracted file differs: {target}")
                continue
            temporary = target.with_suffix(target.suffix + ".tmp")
            if temporary.exists():
                raise FileExistsError(temporary)
            with handle.open(member, "r") as source, temporary.open("wb") as sink:
                shutil.copyfileobj(source, sink, length=1024 * 1024)
            os.replace(temporary, target)
    return {
        "archive": str(archive),
        "archive_sha256": observed_sha256,
        "members": {
            name: {
                "bytes": int((raw_dir / name).stat().st_size),
                "sha256": sha256_file(raw_dir / name),
            }
            for name in sorted(EXPECTED_MEMBERS)
        },
    }


def decode_axis(values: np.ndarray) -> list[str]:
    result: list[str] = []
    for value in np.asarray(values).reshape(-1):
        if isinstance(value, (bytes, np.bytes_)):
            result.append(value.decode("utf-8"))
        else:
            result.append(str(value))
    return result


def canonical_sensor_id(value: Any) -> str:
    """Normalize integer-like IDs without changing genuinely textual IDs."""
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8")
    text = str(value).strip()
    try:
        numeric = float(text)
    except ValueError:
        return text
    if np.isfinite(numeric) and numeric.is_integer():
        return str(int(numeric))
    return text


def inspect_hdf_axes(path: Path) -> dict[str, Any]:
    """Read pandas fixed-format axes but never the block value dataset."""
    try:
        import h5py
    except ModuleNotFoundError:
        h5py = None

    candidates: list[str] = []
    if h5py is not None:
        with h5py.File(path, "r") as handle:
            def visitor(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Group):
                    keys = set(obj.keys())
                    if {"axis0", "axis1", "block0_values"}.issubset(keys):
                        candidates.append(name)

            handle.visititems(visitor)
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Expected one pandas DataFrame group, found {candidates}"
                )
            group_name = candidates[0]
            group = handle[group_name]
            sensor_ids = decode_axis(group["axis0"][...])
            raw_time = group["axis1"][...]
            value_shape = tuple(int(value) for value in group["block0_values"].shape)
            value_dtype = str(group["block0_values"].dtype)
        metadata_backend = "h5py"
    else:
        try:
            import tables
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "h5py or PyTables is required for metadata-only HDF5 inspection"
            ) from exc
        with tables.open_file(path, mode="r") as handle:
            groups = []
            for group in handle.walk_groups("/"):
                keys = set(group._v_children)
                if {"axis0", "axis1", "block0_values"}.issubset(keys):
                    groups.append(group)
            if len(groups) != 1:
                raise RuntimeError(
                    "Expected one pandas DataFrame group, found "
                    f"{[group._v_pathname for group in groups]}"
                )
            group = groups[0]
            group_name = group._v_pathname
            sensor_ids = decode_axis(group.axis0.read())
            raw_time = group.axis1.read()
            value_shape = tuple(int(value) for value in group.block0_values.shape)
            value_dtype = str(group.block0_values.dtype)
        metadata_backend = "pytables"

    # pandas stores DatetimeIndex values as int64 nanoseconds in fixed format.
    if np.issubdtype(raw_time.dtype, np.integer):
        timestamps = pd.to_datetime(np.asarray(raw_time, dtype=np.int64), unit="ns")
    else:
        timestamps = pd.to_datetime(decode_axis(raw_time))
    if timestamps.isna().any():
        raise RuntimeError("Unparseable PEMS-BAY timestamps")
    n_time = len(timestamps)
    n_sensor = len(sensor_ids)
    if value_shape not in {(n_time, n_sensor), (n_sensor, n_time)}:
        raise RuntimeError(
            f"HDF value shape {value_shape} incompatible with axes {(n_time, n_sensor)}"
        )
    deltas = np.diff(timestamps.asi8) / 1.0e9
    return {
        "hdf_group": group_name,
        "metadata_backend": metadata_backend,
        "sensor_ids": sensor_ids,
        "timestamps": timestamps,
        "value_shape": value_shape,
        "value_dtype": value_dtype,
        "time_steps": n_time,
        "sensors": n_sensor,
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "median_interval_seconds": float(np.median(deltas)),
        "five_minute_interval_fraction": float(np.mean(np.isclose(deltas, 300.0))),
        "timestamps_strictly_increasing": bool(np.all(deltas > 0.0)),
        "signal_values_materialized": False,
    }


def find_column(columns: list[str], candidates: tuple[str, ...], label: str) -> str:
    normalized = {column.strip().lower(): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    raise RuntimeError(f"Cannot resolve {label} from columns {columns}")


def read_distance_table(path: Path) -> tuple[pd.DataFrame, str, str, str, str]:
    """Read either the named TSL distance CSV or its headerless equivalent."""
    table = pd.read_csv(path)
    try:
        source = find_column(
            list(table.columns),
            ("from", "source", "from_sensor_id", "sensor_id_from"),
            "distance source",
        )
        target = find_column(
            list(table.columns),
            ("to", "target", "to_sensor_id", "sensor_id_to"),
            "distance target",
        )
        distance = find_column(
            list(table.columns), ("distance", "cost", "dist"), "distance value"
        )
        return table, source, target, distance, "named_header"
    except RuntimeError:
        raw = pd.read_csv(path, header=None)
        if raw.shape[1] != 3:
            raise RuntimeError(
                f"Headerless distance file must have three columns, got {raw.shape}"
            )
        raw.columns = ["from", "to", "distance"]
        return raw, "from", "to", "distance", "headerless_three_column"


def read_location_table(path: Path) -> tuple[pd.DataFrame, str, str, str, str]:
    """Read PEMS-BAY locations without discarding its headerless first row."""
    table = pd.read_csv(path)
    try:
        sensor = find_column(
            list(table.columns), ("sensor_id", "sensor", "id"), "location sensor"
        )
        latitude = find_column(
            list(table.columns), ("latitude", "lat"), "latitude"
        )
        longitude = find_column(
            list(table.columns), ("longitude", "lon", "lng"), "longitude"
        )
        return table, sensor, latitude, longitude, "named_header"
    except RuntimeError:
        raw = pd.read_csv(path, header=None)
        if raw.shape[1] != 3:
            raise RuntimeError(
                f"Headerless location file must have three columns, got {raw.shape}"
            )
        raw.columns = ["sensor_id", "latitude", "longitude"]
        return (
            raw,
            "sensor_id",
            "latitude",
            "longitude",
            "headerless_three_column",
        )


def build_graph_contract(
    distance_path: Path,
    location_path: Path,
    sensor_ids: list[str],
    threshold: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not 0.0 <= threshold < 1.0:
        raise ValueError("adjacency-threshold must lie in [0, 1)")
    (
        distances,
        source_column,
        target_column,
        distance_column,
        distance_format,
    ) = read_distance_table(distance_path)
    (
        locations,
        location_id_column,
        latitude_column,
        longitude_column,
        location_format,
    ) = read_location_table(location_path)

    sensor_ids = [canonical_sensor_id(value) for value in sensor_ids]
    if len(set(sensor_ids)) != len(sensor_ids):
        raise RuntimeError("PEMS-BAY sensor IDs are not unique after normalization")
    lookup = {value: index for index, value in enumerate(sensor_ids)}
    n = len(sensor_ids)
    distance_matrix = np.full((n, n), np.inf, dtype=np.float64)
    np.fill_diagonal(distance_matrix, 0.0)
    accepted_edges = 0
    for source_raw, target_raw, distance_raw in zip(
        distances[source_column],
        distances[target_column],
        distances[distance_column],
    ):
        source = canonical_sensor_id(source_raw)
        target = canonical_sensor_id(target_raw)
        if source not in lookup or target not in lookup:
            continue
        value = float(distance_raw)
        if not np.isfinite(value) or value < 0.0:
            continue
        i, j = lookup[source], lookup[target]
        distance_matrix[i, j] = min(distance_matrix[i, j], value)
        accepted_edges += 1
    finite_positive = distance_matrix[np.isfinite(distance_matrix) & (distance_matrix > 0)]
    if finite_positive.size == 0:
        raise RuntimeError("No usable PEMS-BAY distances")
    distance_scale = float(np.std(finite_positive))
    if not np.isfinite(distance_scale) or distance_scale <= 0.0:
        raise RuntimeError("Degenerate PEMS-BAY distance scale")
    adjacency = np.zeros((n, n), dtype=np.float64)
    finite = np.isfinite(distance_matrix)
    adjacency[finite] = np.exp(-np.square(distance_matrix[finite] / distance_scale))
    adjacency[adjacency < threshold] = 0.0
    adjacency = np.maximum(adjacency, adjacency.T)
    np.fill_diagonal(adjacency, 1.0)
    degree = adjacency.sum(axis=1)
    if np.any(degree <= 0.0):
        raise RuntimeError("PEMS-BAY graph contains an isolated sensor")
    propagation = adjacency / np.sqrt(degree[:, None] * degree[None, :])
    laplacian = np.eye(n, dtype=np.float64) - propagation

    location_ids = locations[location_id_column].map(canonical_sensor_id)
    location_lookup = {
        sensor: (float(lat), float(lon))
        for sensor, lat, lon in zip(
            location_ids,
            locations[latitude_column],
            locations[longitude_column],
        )
    }
    latitude = np.asarray(
        [location_lookup.get(sensor, (np.nan, np.nan))[0] for sensor in sensor_ids],
        dtype=np.float64,
    )
    longitude = np.asarray(
        [location_lookup.get(sensor, (np.nan, np.nan))[1] for sensor in sensor_ids],
        dtype=np.float64,
    )
    arrays = {
        "sensor_ids": np.asarray(sensor_ids, dtype="U32"),
        "latitude": latitude,
        "longitude": longitude,
        "distance_matrix": distance_matrix.astype(np.float32),
        "adjacency": adjacency.astype(np.float32),
        "propagation_operator": propagation.astype(np.float32),
        "normalized_laplacian": laplacian.astype(np.float32),
    }
    audit = {
        "distance_rows": int(len(distances)),
        "distance_csv_format": distance_format,
        "accepted_distance_rows": int(accepted_edges),
        "location_rows": int(len(locations)),
        "location_csv_format": location_format,
        "sensors_with_locations": int(np.isfinite(latitude).sum()),
        "distance_scale_fit_without_task_performance": distance_scale,
        "adjacency_threshold_frozen_without_task_performance": threshold,
        "undirected_edges_excluding_self": int(np.count_nonzero(np.triu(adjacency, 1))),
        "operator_symmetric_max_error": float(np.max(np.abs(propagation - propagation.T))),
        "operator_spectral_radius": float(
            np.max(np.abs(np.linalg.eigvalsh(propagation)))
        ),
        "offdiagonal_isolated_sensors": int(
            np.sum(np.count_nonzero(adjacency, axis=1) <= 1)
        ),
        "zero_degree_sensors_after_self_loop": int(np.sum(degree <= 0.0)),
    }
    return arrays, audit


def freeze_splits(
    timestamps: pd.DatetimeIndex,
    history_steps: int,
    prediction_steps: int,
) -> list[dict[str, Any]]:
    if history_steps <= 0 or prediction_steps <= 0:
        raise ValueError("history and prediction horizons must be positive")
    n = len(timestamps)
    embargo = max(history_steps, prediction_steps)
    rows: list[dict[str, Any]] = []
    for index, (role, lower, upper) in enumerate(SPLIT_FRACTIONS):
        nominal_start = int(math.floor(lower * n)) if lower > 0 else 0
        nominal_end = int(math.floor(upper * n)) if upper < 1 else n
        usable_start = nominal_start + (embargo if index > 0 else history_steps)
        usable_end = nominal_end - (embargo if index < len(SPLIT_FRACTIONS) - 1 else prediction_steps)
        if usable_end <= usable_start:
            raise RuntimeError(f"Empty split after embargo: {role}")
        rows.append(
            {
                "role": role,
                "nominal_fraction_start": lower,
                "nominal_fraction_end": upper,
                "nominal_index_start_inclusive": nominal_start,
                "nominal_index_end_exclusive": nominal_end,
                "usable_source_index_start_inclusive": usable_start,
                "usable_source_index_end_exclusive": usable_end,
                "usable_source_rows": usable_end - usable_start,
                "first_usable_timestamp": timestamps[usable_start].isoformat(),
                "last_usable_timestamp": timestamps[usable_end - 1].isoformat(),
                "signal_access_by_this_stage": False,
                "future_authorization": (
                    "sealed_no_signal_access"
                    if role == "lockbox"
                    else "role_specific_later_stage_only"
                ),
            }
        )
    return rows


def output_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def main() -> None:
    args = parse_args()
    archive = resolve(args.archive)
    raw_dir = resolve(args.raw_dir)
    output = resolve(args.out_dir)
    refuse_protected_output(output)
    temporary = output.with_name(output.name + ".tmp")
    if output.exists() or temporary.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {output}, {temporary}")
        if output.exists():
            shutil.rmtree(output)
        if temporary.exists():
            shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)

    archive_audit = extract_verified_archive(
        archive, raw_dir, args.expected_archive_sha256
    )
    hdf = inspect_hdf_axes(raw_dir / "pems_bay.h5")
    graph_arrays, graph_audit = build_graph_contract(
        raw_dir / "distances_bay.csv",
        raw_dir / "sensor_locations_bay.csv",
        hdf["sensor_ids"],
        args.adjacency_threshold,
    )
    split_rows = freeze_splits(
        hdf["timestamps"], args.history_steps, args.prediction_horizon_steps
    )
    np.savez_compressed(temporary / "graph_contract.npz", **graph_arrays)
    with (temporary / "chronological_split_contract.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(split_rows[0]))
        writer.writeheader()
        writer.writerows(split_rows)

    hard_checks = {
        "archive_sha256_matches_frozen_value": bool(
            archive_audit["archive_sha256"] == args.expected_archive_sha256
        ),
        "archive_members_exact": bool(
            set(archive_audit["members"]) == EXPECTED_MEMBERS
        ),
        "hdf_has_325_sensors": bool(hdf["sensors"] == 325),
        "timestamps_strictly_increasing": bool(hdf["timestamps_strictly_increasing"]),
        "median_interval_is_five_minutes": bool(
            np.isclose(hdf["median_interval_seconds"], 300.0)
        ),
        "signal_values_not_materialized": bool(not hdf["signal_values_materialized"]),
        "lockbox_signal_not_read": True,
        "graph_operator_symmetric": bool(
            graph_audit["operator_symmetric_max_error"] <= 1.0e-6
        ),
        "graph_has_no_zero_degree_sensor": bool(
            graph_audit["zero_degree_sensors_after_self_loop"] == 0
        ),
        "all_five_roles_nonempty": bool(
            len(split_rows) == 5 and all(row["usable_source_rows"] > 0 for row in split_rows)
        ),
    }
    passed = all(hard_checks.values())
    decision = (
        "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT"
        if passed
        else "BLOCKED_PEMS_BAY_DATA_CONTRACT_AUDIT"
    )
    summary = {
        "created_utc": utc_now(),
        "decision": decision,
        "scope": (
            "Archive/hash, HDF5 axes, static graph, and chronological split only; "
            "the HDF5 signal value dataset and all performance endpoints were not read"
        ),
        "archive": archive_audit,
        "hdf_inventory": {
            key: value
            for key, value in hdf.items()
            if key not in {"sensor_ids", "timestamps"}
        },
        "graph_audit": graph_audit,
        "split_contract": split_rows,
        "history_steps": args.history_steps,
        "prediction_horizon_steps": args.prediction_horizon_steps,
        "embargo_steps": max(args.history_steps, args.prediction_horizon_steps),
        "hard_checks": hard_checks,
        "next_authorized_stage": (
            "model_train_only mechanism model fitting; adapter and lockbox signal "
            "remain closed until their protocol stages"
        ),
        "passed": passed,
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {**vars(args), "archive": str(archive), "raw_dir": str(raw_dir), "out_dir": str(output)},
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = f"""# PEMS-BAY frozen data contract v1

Created at: {summary['created_utc']}

Decision: **{decision}**

- Archive SHA256: `{archive_audit['archive_sha256']}`
- Time steps: {hdf['time_steps']}
- Sensors: {hdf['sensors']}
- First timestamp: {hdf['first_timestamp']}
- Last timestamp: {hdf['last_timestamp']}
- Median interval: {hdf['median_interval_seconds']} seconds
- Undirected graph edges: {graph_audit['undirected_edges_excluding_self']}
- History/horizon: {args.history_steps}/{args.prediction_horizon_steps}

This stage did not materialize the HDF5 speed-value dataset.  The final ten
percent remains a sealed lockbox.  Only model-train signal access is authorized
for the next stage.
"""
    (temporary / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    write_json(temporary / "output_sha256_manifest.json", output_manifest(temporary))
    os.replace(temporary, output)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    print("Output:", output)


if __name__ == "__main__":
    main()
