from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "traffic_real" / "metr-la.h5"

ADJ_PATH = (
    ROOT
    / "external"
    / "DCRNN_official"
    / "data"
    / "sensor_graph"
    / "adj_mx.pkl"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
)

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.10
TEST_FRACTION = 0.20

INPUT_STEPS = 12
FORECAST_HORIZON = 3
CORRELATION_WINDOW = 288
TOP_K_DYNAMIC = 8


def load_hdf(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_hdf(path)
    except (ValueError, KeyError):
        with pd.HDFStore(path, mode="r") as store:
            keys = store.keys()

        if len(keys) != 1:
            raise RuntimeError(
                f"Could not infer unique HDF key. Found: {keys}"
            )

        frame = pd.read_hdf(path, key=keys[0])

    if not isinstance(frame, pd.DataFrame):
        raise RuntimeError("METR-LA HDF content is not a DataFrame.")

    return frame


def load_adjacency(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("rb") as handle:
        loaded = pickle.load(handle, encoding="latin1")

    if not isinstance(loaded, (tuple, list)) or len(loaded) != 3:
        raise RuntimeError(
            "Unexpected adj_mx.pkl format. "
            f"Type={type(loaded).__name__}, "
            f"length={len(loaded) if hasattr(loaded, '__len__') else 'unknown'}"
        )

    sensor_ids, _, adjacency = loaded
    sensor_ids = [str(item) for item in sensor_ids]
    adjacency = np.asarray(adjacency, dtype=np.float64)

    if adjacency.shape != (len(sensor_ids), len(sensor_ids)):
        raise RuntimeError(
            "Adjacency shape and sensor-id count do not match: "
            f"adjacency={adjacency.shape}, sensors={len(sensor_ids)}"
        )

    return sensor_ids, adjacency


def split_boundaries(n_steps: int) -> dict[str, int]:
    train_end = int(np.floor(TRAIN_FRACTION * n_steps))
    val_end = int(
        np.floor((TRAIN_FRACTION + VAL_FRACTION) * n_steps)
    )

    if not (0 < train_end < val_end < n_steps):
        raise RuntimeError("Invalid chronological split.")

    return {
        "train_start": 0,
        "train_end": train_end,
        "val_start": train_end,
        "val_end": val_end,
        "test_start": val_end,
        "test_end": n_steps,
    }


def summarize_split(
    values: np.ndarray,
    observed: np.ndarray,
    timestamps: pd.DatetimeIndex,
    start: int,
    end: int,
) -> dict[str, object]:
    split_values = values[start:end]
    split_observed = observed[start:end]

    sensor_missing = 1.0 - split_observed.mean(axis=0)

    return {
        "n_steps": int(end - start),
        "start_timestamp": str(timestamps[start]),
        "end_timestamp": str(timestamps[end - 1]),
        "overall_missing_fraction": float(
            1.0 - split_observed.mean()
        ),
        "median_sensor_missing_fraction": float(
            np.median(sensor_missing)
        ),
        "max_sensor_missing_fraction": float(
            np.max(sensor_missing)
        ),
        "speed_mean_observed_only": float(
            np.nanmean(split_values)
        ),
        "speed_std_observed_only": float(
            np.nanstd(split_values)
        ),
    }


def past_only_dynamic_graph_audit(
    values: np.ndarray,
    observed: np.ndarray,
    index: int,
) -> dict[str, float]:
    start = max(0, index - CORRELATION_WINDOW)

    window = values[start:index].copy()
    window_observed = observed[start:index]

    if len(window) < INPUT_STEPS:
        raise RuntimeError("Insufficient past history.")

    for sensor_index in range(window.shape[1]):
        valid = window_observed[:, sensor_index]

        if valid.any():
            fill_value = float(
                np.nanmean(window[valid, sensor_index])
            )
        else:
            fill_value = 0.0

        window[~valid, sensor_index] = fill_value

    correlation = np.corrcoef(window.T)
    correlation = np.nan_to_num(
        correlation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    np.fill_diagonal(correlation, 0.0)

    absolute = np.abs(correlation)

    topk = np.partition(
        absolute,
        kth=absolute.shape[1] - TOP_K_DYNAMIC,
        axis=1,
    )[:, -TOP_K_DYNAMIC:]

    return {
        "past_steps_used": int(len(window)),
        "mean_abs_dynamic_correlation": float(
            absolute.mean()
        ),
        "median_abs_dynamic_correlation": float(
            np.median(absolute)
        ),
        "mean_topk_abs_dynamic_correlation": float(
            topk.mean()
        ),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing data file: {DATA_PATH}"
        )

    if not ADJ_PATH.exists():
        raise FileNotFoundError(
            f"Missing graph file: {ADJ_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = load_hdf(DATA_PATH)
    frame.index = pd.to_datetime(frame.index)

    if not frame.index.is_monotonic_increasing:
        raise RuntimeError("Timestamps are not chronological.")

    if frame.index.has_duplicates:
        raise RuntimeError("Timestamps contain duplicates.")

    sensor_ids, adjacency = load_adjacency(ADJ_PATH)

    frame.columns = [str(column) for column in frame.columns]

    missing_in_h5 = [
        sensor_id
        for sensor_id in sensor_ids
        if sensor_id not in frame.columns
    ]

    if missing_in_h5:
        raise RuntimeError(
            "Adjacency sensors missing from HDF5: "
            f"{missing_in_h5[:10]}"
        )

    frame = frame[sensor_ids]

    values = frame.to_numpy(dtype=np.float64)
    observed = np.isfinite(values)

    n_steps, n_sensors = values.shape

    if n_steps <= (
        CORRELATION_WINDOW
        + INPUT_STEPS
        + FORECAST_HORIZON
    ):
        raise RuntimeError("Dataset too short for protocol.")

    boundaries = split_boundaries(n_steps)

    split_specs = [
        ("train", "train_start", "train_end"),
        ("val", "val_start", "val_end"),
        ("test", "test_start", "test_end"),
    ]

    split_rows = []

    for split_name, start_key, end_key in split_specs:
        row = summarize_split(
            values=values,
            observed=observed,
            timestamps=frame.index,
            start=boundaries[start_key],
            end=boundaries[end_key],
        )
        row["split"] = split_name
        split_rows.append(row)

    split_summary = pd.DataFrame(split_rows)

    audit_indices = {
        "train_mid": (
            boundaries["train_start"] + boundaries["train_end"]
        ) // 2,
        "val_mid": (
            boundaries["val_start"] + boundaries["val_end"]
        ) // 2,
        "test_mid": (
            boundaries["test_start"] + boundaries["test_end"]
        ) // 2,
    }

    audit_rows = []

    for audit_name, index in audit_indices.items():
        row = past_only_dynamic_graph_audit(
            values=values,
            observed=observed,
            index=index,
        )
        row["audit_point"] = audit_name
        row["timestamp"] = str(frame.index[index])
        audit_rows.append(row)

    graph_audit = pd.DataFrame(audit_rows)

    sensor_missingness = pd.DataFrame(
        {
            "sensor_id": sensor_ids,
            "overall_missing_fraction": (
                1.0 - observed.mean(axis=0)
            ),
            "mean_speed_observed_only": np.nanmean(
                values,
                axis=0,
            ),
            "std_speed_observed_only": np.nanstd(
                values,
                axis=0,
            ),
            "static_degree": adjacency.sum(axis=1),
        }
    ).sort_values(
        "overall_missing_fraction",
        ascending=False,
    )

    np.savez_compressed(
        OUT_DIR / "metr_la_raw_contract.npz",
        values=values.astype(np.float32),
        observed=observed.astype(np.uint8),
        timestamps=frame.index.astype("int64").to_numpy(),
        sensor_ids=np.asarray(sensor_ids, dtype=object),
        static_adjacency=adjacency.astype(np.float32),
    )

    split_summary.to_csv(
        OUT_DIR / "chronological_split_audit.csv",
        index=False,
    )

    graph_audit.to_csv(
        OUT_DIR / "past_only_dynamic_graph_audit.csv",
        index=False,
    )

    sensor_missingness.to_csv(
        OUT_DIR / "sensor_missingness_audit.csv",
        index=False,
    )

    metadata = {
        "dataset_path": str(DATA_PATH),
        "adjacency_path": str(ADJ_PATH),
        "n_time_steps": int(n_steps),
        "n_sensors": int(n_sensors),
        "input_steps": INPUT_STEPS,
        "forecast_horizon_steps": FORECAST_HORIZON,
        "correlation_window_steps": CORRELATION_WINDOW,
        "top_k_dynamic_neighbors": TOP_K_DYNAMIC,
        "split_fractions": {
            "train": TRAIN_FRACTION,
            "val": VAL_FRACTION,
            "test": TEST_FRACTION,
        },
        "split_boundaries": boundaries,
        "leakage_rule": (
            "Dynamic correlation graphs are estimated only from "
            "traffic observations strictly before prediction time."
        ),
        "scope_note": (
            "METR-LA has stable sensor identity. This phase tests "
            "real-world memory triage under temporal structural shift, "
            "not unrestricted node-correspondence transport."
        ),
    }

    (
        OUT_DIR / "metr_la_data_contract_metadata.json"
    ).write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n===== METR-LA REAL-WORLD DATA CONTRACT =====")
    print(
        f"Time steps: {n_steps}"
        f"\nSensors aligned to road graph: {n_sensors}"
        f"\nTime range: {frame.index[0]} -> {frame.index[-1]}"
        f"\nOverall missing fraction: {1.0 - observed.mean():.6f}"
    )

    print("\n===== CHRONOLOGICAL SPLIT AUDIT =====")
    print(split_summary.to_string(index=False))

    print("\n===== PAST-ONLY DYNAMIC GRAPH AUDIT =====")
    print(graph_audit.to_string(index=False))

    print("\n===== MOST MISSING SENSORS =====")
    print(
        sensor_missingness[
            [
                "sensor_id",
                "overall_missing_fraction",
                "static_degree",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    print("\n===== REAL-WORLD DECISION RULE =====")
    print(
        "- Continue only if chronological splits are valid and "
        "past-only correlation graphs are numerically constructible."
    )
    print(
        "- This is only the data contract. No predictive model and "
        "no action gate are trained here."
    )

    print(
        "\n[OK] Raw contract: "
        f"{OUT_DIR / 'metr_la_raw_contract.npz'}"
    )
    print(
        "[OK] Split audit: "
        f"{OUT_DIR / 'chronological_split_audit.csv'}"
    )
    print(
        "[OK] Dynamic graph audit: "
        f"{OUT_DIR / 'past_only_dynamic_graph_audit.csv'}"
    )
    print(
        "[OK] Metadata: "
        f"{OUT_DIR / 'metr_la_data_contract_metadata.json'}"
    )


if __name__ == "__main__":
    main()
