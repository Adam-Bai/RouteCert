from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CONTRACT_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_raw_contract.npz"
)

METADATA_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_data_contract_metadata.json"
)

DEFAULT_OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2"
)

EPS = 1e-10

REGIMES = (
    "retrieve",
    "repair",
    "reset",
)

SPLITS = (
    "inner_train",
    "validation",
    "calibration",
    "lockbox",
)


@dataclass(frozen=True)
class Config:
    seed: int = 20260717

    steps_per_hour: int = 12
    history_steps: int = 24
    local_steps: int = 24
    horizon_steps: int = 12
    anchor_stride: int = 12

    episodes_per_split_per_regime: int = 160

    latent_scale: float = 0.65
    process_noise_scale: float = 0.035

    historical_state_noise: float = 0.05
    local_state_noise: float = 0.19
    repair_state_noise: float = 0.08

    novel_historical_bias: float = 0.75
    novel_repair_bias: float = 0.42

    repair_edge_fraction: float = 0.08
    repair_region_fraction: float = 0.18
    repair_strength: float = 0.45

    reset_edge_fraction: float = 0.45
    reset_strength: float = 0.85

    dynamic_graph_static_weight: float = 0.65
    graph_self_loop: float = 0.05

    curvature_min: float = 0.75
    curvature_max: float = 2.50
    structural_gradient_scale: float = 0.50

    full_matrix_audit_episodes: int = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a theorem-aligned METR-LA semi-real benchmark "
            "with exact intertwining quantities."
        )
    )

    parser.add_argument(
        "--contract",
        type=Path,
        default=CONTRACT_PATH,
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=METADATA_PATH,
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=Config.seed,
    )

    parser.add_argument(
        "--episodes-per-split-per-regime",
        type=int,
        default=Config.episodes_per_split_per_regime,
    )

    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
    )

    parser.add_argument(
        "--max-total-episodes",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def require_finite(
    name: str,
    array: np.ndarray,
) -> None:
    finite = np.isfinite(array)

    if not np.all(finite):
        bad = int(array.size - finite.sum())

        raise ValueError(
            f"{name} contains {bad} non-finite values."
        )


def row_normalize(
    matrix: np.ndarray,
) -> np.ndarray:
    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    row_sum = matrix.sum(
        axis=1,
        keepdims=True,
    )

    return matrix / np.maximum(
        row_sum,
        EPS,
    )


def symmetrize_nonnegative(
    matrix: np.ndarray,
) -> np.ndarray:
    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    matrix = np.maximum(
        matrix,
        0.0,
    )

    return 0.5 * (
        matrix + matrix.T
    )


def sanitize_static_graph(
    adjacency: np.ndarray,
    self_loop: float,
) -> np.ndarray:
    adjacency = np.asarray(
        adjacency,
        dtype=np.float64,
    )

    if adjacency.ndim == 3:
        adjacency = adjacency[0]

    if (
        adjacency.ndim != 2
        or adjacency.shape[0] != adjacency.shape[1]
    ):
        raise ValueError(
            "Static adjacency must be square, "
            f"got {adjacency.shape}."
        )

    adjacency = np.nan_to_num(
        adjacency,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    adjacency = np.maximum(
        adjacency,
        0.0,
    )

    np.fill_diagonal(
        adjacency,
        0.0,
    )

    n_nodes = adjacency.shape[0]

    undirected = np.maximum(
        adjacency,
        adjacency.T,
    )

    isolated = np.flatnonzero(
        undirected.sum(axis=1) <= EPS
    )

    for node in isolated:
        neighbor = (
            node - 1
            if node > 0
            else min(1, n_nodes - 1)
        )

        adjacency[node, neighbor] = 1.0

        adjacency[neighbor, node] = max(
            adjacency[neighbor, node],
            1.0,
        )

    np.fill_diagonal(
        adjacency,
        self_loop,
    )

    return row_normalize(adjacency)


def normalized_laplacian(
    graph: np.ndarray,
) -> np.ndarray:
    """
    Forecast propagation uses a directed row-stochastic graph.

    The theorem layer uses the symmetric normalized Laplacian
    of the symmetrized nonnegative relation matrix, ensuring a
    self-adjoint positive-semidefinite structural operator.
    """
    adjacency = symmetrize_nonnegative(
        graph
    )

    np.fill_diagonal(
        adjacency,
        0.0,
    )

    degree = adjacency.sum(axis=1)

    inv_sqrt = np.zeros_like(degree)

    positive = degree > EPS

    inv_sqrt[positive] = (
        1.0
        / np.sqrt(degree[positive])
    )

    normalized = (
        inv_sqrt[:, None]
        * adjacency
        * inv_sqrt[None, :]
    )

    laplacian = (
        np.eye(
            graph.shape[0],
            dtype=np.float64,
        )
        - normalized
    )

    return 0.5 * (
        laplacian + laplacian.T
    )


def fill_missing_values(
    values: np.ndarray,
) -> np.ndarray:
    frame = pd.DataFrame(values)

    frame = frame.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    frame = frame.interpolate(
        axis=0,
        limit_direction="both",
    )

    medians = frame.median(
        axis=0
    )

    frame = (
        frame
        .fillna(medians)
        .fillna(0.0)
    )

    return frame.to_numpy(
        dtype=np.float64
    )


def causal_rolling_residual(
    values: np.ndarray,
    window: int,
) -> np.ndarray:
    frame = pd.DataFrame(values)

    baseline = (
        frame
        .rolling(
            window=window,
            min_periods=1,
        )
        .mean()
        .shift(1)
    )

    baseline.iloc[0] = frame.iloc[0]

    baseline = (
        baseline
        .ffill()
        .bfill()
    )

    residual = (
        frame.to_numpy(dtype=np.float64)
        - baseline.to_numpy(dtype=np.float64)
    )

    return residual


def array_alias(
    arrays: dict[str, np.ndarray],
    aliases: Iterable[str],
    *,
    required: bool,
) -> tuple[str | None, np.ndarray | None]:
    lower_map = {
        key.lower(): key
        for key in arrays
    }

    for alias in aliases:
        if alias in arrays:
            return alias, arrays[alias]

        if alias.lower() in lower_map:
            key = lower_map[alias.lower()]

            return key, arrays[key]

    if required:
        raise KeyError(
            "None of the required aliases were found: "
            f"{list(aliases)}.\n"
            f"Available keys: {sorted(arrays)}"
        )

    return None, None


def load_json(
    path: Path,
) -> dict[str, Any]:
    if not path.exists():
        return {}

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        data = json.load(handle)

    if isinstance(data, dict):
        return data

    return {"value": data}


def recursively_find_int(
    obj: Any,
    candidate_keys: set[str],
) -> int | None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.lower() in candidate_keys:
                try:
                    return int(value)

                except (
                    TypeError,
                    ValueError,
                ):
                    pass

        for value in obj.values():
            found = recursively_find_int(
                value,
                candidate_keys,
            )

            if found is not None:
                return found

    elif isinstance(obj, list):
        for value in obj:
            found = recursively_find_int(
                value,
                candidate_keys,
            )

            if found is not None:
                return found

    return None


def load_contract(
    contract_path: Path,
    metadata_path: Path,
    config: Config,
) -> dict[str, Any]:
    if not contract_path.exists():
        raise FileNotFoundError(
            contract_path
        )

    # The frozen METR-LA contract contains several object/string
    # metadata arrays. This is a trusted local project artifact, so
    # pickle loading is permitted here. Object arrays are retained for
    # contract auditing but are never used as numerical model inputs.
    with np.load(
        contract_path,
        allow_pickle=True,
    ) as archive:
        arrays = {
            key: archive[key]
            for key in archive.files
        }

    metadata = load_json(
        metadata_path
    )

    values_key, values_raw = array_alias(
        arrays,
        (
            "values",
            "data",
            "x",
            "traffic_values",
            "metr_la_values",
            "speed",
        ),
        required=True,
    )

    assert values_raw is not None

    values = np.asarray(
        values_raw
    )

    if values.ndim == 3:
        values = values[..., 0]

    if values.ndim != 2:
        raise ValueError(
            "Traffic values must have shape "
            f"[time, nodes], got {values.shape}."
        )

    values = fill_missing_values(
        values
    )

    adjacency_key, adjacency_raw = array_alias(
        arrays,
        (
            "static_adjacency",
            "adjacency",
            "adj",
            "A",
            "graph",
            "road_adjacency",
        ),
        required=True,
    )

    assert adjacency_raw is not None

    static_graph = sanitize_static_graph(
        adjacency_raw,
        self_loop=config.graph_self_loop,
    )

    if static_graph.shape[0] != values.shape[1]:
        raise ValueError(
            "Node mismatch: values have "
            f"{values.shape[1]} nodes but adjacency has "
            f"{static_graph.shape[0]} nodes."
        )

    residual_key, residual_raw = array_alias(
        arrays,
        (
            "residual",
            "residuals",
            "traffic_residual",
            "background_residual",
        ),
        required=False,
    )

    if residual_raw is None:
        residual = causal_rolling_residual(
            values,
            window=config.steps_per_hour,
        )

        residual_source = (
            "computed_causal_rolling_mean"
        )

    else:
        residual = np.asarray(
            residual_raw,
            dtype=np.float64,
        )

        if residual.ndim == 3:
            residual = residual[..., 0]

        if residual.shape != values.shape:
            raise ValueError(
                f"Residual shape {residual.shape} "
                f"does not match values {values.shape}."
            )

        residual = fill_missing_values(
            residual
        )

        residual_source = residual_key

    innovation_key, innovation_raw = array_alias(
        arrays,
        (
            "innovation",
            "innovations",
            "traffic_innovation",
            "residual_innovation",
        ),
        required=False,
    )

    if innovation_raw is None:
        innovation = np.zeros_like(
            residual
        )

        innovation[1:] = (
            residual[1:]
            - residual[:-1]
        )

        innovation_source = (
            "computed_first_difference_of_residual"
        )

    else:
        innovation = np.asarray(
            innovation_raw,
            dtype=np.float64,
        )

        if innovation.ndim == 3:
            innovation = innovation[..., 0]

        if innovation.shape != values.shape:
            raise ValueError(
                f"Innovation shape {innovation.shape} "
                f"does not match values {values.shape}."
            )

        innovation = fill_missing_values(
            innovation
        )

        innovation_source = innovation_key

    timestamps_key, timestamps_raw = array_alias(
        arrays,
        (
            "timestamps_ns",
            "timestamp_ns",
            "timestamps",
            "time",
            "datetime",
        ),
        required=False,
    )

    if timestamps_raw is None:
        timestamps_ns = np.arange(
            values.shape[0],
            dtype=np.int64,
        )

        timestamps_source = (
            "synthetic_integer_index"
        )

    else:
        raw = np.asarray(
            timestamps_raw
        ).reshape(-1)

        if len(raw) != values.shape[0]:
            raise ValueError(
                f"Timestamp length {len(raw)} "
                f"does not match time dimension "
                f"{values.shape[0]}."
            )

        if np.issubdtype(
            raw.dtype,
            np.datetime64,
        ):
            timestamps_ns = (
                raw
                .astype("datetime64[ns]")
                .astype(np.int64)
            )

        elif np.issubdtype(
            raw.dtype,
            np.number,
        ):
            timestamps_ns = raw.astype(
                np.int64
            )

        else:
            timestamps_ns = (
                pd.to_datetime(raw)
                .view("int64")
            )

        timestamps_source = timestamps_key

    train_end = recursively_find_int(
        metadata,
        {
            "train_end_index",
            "train_stop",
            "train_end",
            "n_train",
            "train_size",
        },
    )

    minimum_train_end = (
        config.history_steps
        + 2 * config.local_steps
    )

    if (
        train_end is None
        or train_end <= minimum_train_end
        or train_end > values.shape[0]
    ):
        train_end = int(
            math.floor(
                0.70 * values.shape[0]
            )
        )

        train_end_source = (
            "fallback_first_70_percent"
        )

    else:
        train_end_source = "metadata"

    require_finite(
        "values",
        values,
    )

    require_finite(
        "residual",
        residual,
    )

    require_finite(
        "innovation",
        innovation,
    )

    require_finite(
        "static_graph",
        static_graph,
    )

    return {
        "values": values,
        "residual": residual,
        "innovation": innovation,
        "timestamps_ns": timestamps_ns,
        "static_graph": static_graph,
        "train_end": train_end,
        "metadata": metadata,
        "contract_keys": sorted(arrays),
        "sources": {
            "values": values_key,
            "adjacency": adjacency_key,
            "residual": residual_source,
            "innovation": innovation_source,
            "timestamps": timestamps_source,
            "train_end": train_end_source,
        },
    }


def edge_support(
    graph: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    support = (
        np.maximum(
            graph,
            graph.T,
        )
        > EPS
    )

    np.fill_diagonal(
        support,
        False,
    )

    target, source = np.nonzero(
        support
    )

    order = np.lexsort(
        (
            source,
            target,
        )
    )

    return (
        target[order].astype(np.int64),
        source[order].astype(np.int64),
    )


def offdiag_edge_representation(
    graph: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    diagonal = np.diag(
        graph
    ).astype(np.float32)

    edges = graph[
        edge_target,
        edge_source,
    ].astype(np.float32)

    return diagonal, edges


def restore_graph(
    diagonal: np.ndarray,
    edge_values: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    graph = np.zeros(
        (n_nodes, n_nodes),
        dtype=np.float64,
    )

    graph[
        edge_target,
        edge_source,
    ] = edge_values

    np.fill_diagonal(
        graph,
        diagonal,
    )

    graph = np.maximum(
        graph,
        0.0,
    )

    return row_normalize(graph)


def dynamic_relation_graph(
    window: np.ndarray,
    static_graph: np.ndarray,
    static_weight: float,
    self_loop: float,
) -> np.ndarray:
    if window.ndim != 2:
        raise ValueError(
            f"Window must be two-dimensional, "
            f"got {window.shape}."
        )

    centered = (
        window
        - np.mean(
            window,
            axis=0,
            keepdims=True,
        )
    )

    scale = np.std(
        centered,
        axis=0,
        keepdims=True,
    )

    standardized = (
        centered
        / np.maximum(scale, EPS)
    )

    correlation = (
        standardized.T
        @ standardized
    )

    correlation /= max(
        window.shape[0] - 1,
        1,
    )

    correlation = np.abs(
        np.clip(
            correlation,
            -1.0,
            1.0,
        )
    )

    correlation = np.nan_to_num(
        correlation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    np.fill_diagonal(
        correlation,
        0.0,
    )

    support = (
        np.maximum(
            static_graph,
            static_graph.T,
        )
        > EPS
    )

    np.fill_diagonal(
        support,
        False,
    )

    static_no_diag = (
        static_graph.copy()
    )

    np.fill_diagonal(
        static_no_diag,
        0.0,
    )

    dynamic = (
        correlation
        * support
    )

    graph = (
        static_weight * static_no_diag
        + (1.0 - static_weight) * dynamic
    )

    graph = np.maximum(
        graph,
        0.0,
    )

    np.fill_diagonal(
        graph,
        self_loop,
    )

    return row_normalize(graph)


def select_connected_region(
    graph: np.ndarray,
    region_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_nodes = graph.shape[0]

    adjacency = (
        np.maximum(
            graph,
            graph.T,
        )
        > EPS
    )

    np.fill_diagonal(
        adjacency,
        False,
    )

    current = int(
        rng.integers(n_nodes)
    )

    selected = {current}

    for _ in range(10000):
        if len(selected) >= region_size:
            break

        neighbors = np.flatnonzero(
            adjacency[current]
        )

        if len(neighbors) == 0:
            current = int(
                rng.integers(n_nodes)
            )

            continue

        current = int(
            rng.choice(neighbors)
        )

        selected.add(current)

    if len(selected) < region_size:
        remaining = np.setdiff1d(
            np.arange(n_nodes),
            np.asarray(
                sorted(selected)
            ),
        )

        fill = rng.choice(
            remaining,
            size=(
                region_size
                - len(selected)
            ),
            replace=False,
        )

        selected.update(
            fill.tolist()
        )

    return np.asarray(
        sorted(selected),
        dtype=np.int64,
    )


def sparse_lowrank_repair(
    graph_old: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    rng: np.random.Generator,
    config: Config,
) -> tuple[np.ndarray, np.ndarray]:
    n_nodes = graph_old.shape[0]

    region_size = max(
        8,
        int(
            config.repair_region_fraction
            * n_nodes
        ),
    )

    region = select_connected_region(
        graph_old,
        region_size,
        rng,
    )

    graph = graph_old.copy()

    in_region = (
        np.isin(
            edge_target,
            region,
        )
        & np.isin(
            edge_source,
            region,
        )
    )

    candidate_edges = np.flatnonzero(
        in_region
    )

    if len(candidate_edges) == 0:
        candidate_edges = np.arange(
            len(edge_target)
        )

    n_selected = max(
        4,
        int(
            config.repair_edge_fraction
            * len(candidate_edges)
        ),
    )

    selected_edges = rng.choice(
        candidate_edges,
        size=min(
            n_selected,
            len(candidate_edges),
        ),
        replace=False,
    )

    signed_change = rng.choice(
        [-1.0, 1.0],
        size=len(selected_edges),
    )

    for edge_index, direction in zip(
        selected_edges,
        signed_change,
    ):
        target = edge_target[
            edge_index
        ]

        source = edge_source[
            edge_index
        ]

        graph[target, source] *= (
            1.0
            + direction
            * config.repair_strength
        )

    u = np.zeros(
        n_nodes,
        dtype=np.float64,
    )

    v = np.zeros(
        n_nodes,
        dtype=np.float64,
    )

    u[region] = rng.normal(
        size=len(region)
    )

    v[region] = rng.normal(
        size=len(region)
    )

    lowrank = np.outer(
        u,
        v,
    )

    support = graph_old > EPS

    np.fill_diagonal(
        support,
        False,
    )

    lowrank *= (
        support
        * config.repair_strength
        / max(len(region), 1)
    )

    graph = np.maximum(
        graph + lowrank,
        0.0,
    )

    np.fill_diagonal(
        graph,
        np.maximum(
            np.diag(graph),
            config.graph_self_loop,
        ),
    )

    return (
        row_normalize(graph),
        region,
    )


def broad_reset_reconfiguration(
    graph_old: np.ndarray,
    graph_local: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    rng: np.random.Generator,
    config: Config,
) -> np.ndarray:
    graph = graph_old.copy()

    selected_count = max(
        10,
        int(
            config.reset_edge_fraction
            * len(edge_target)
        ),
    )

    selected = rng.choice(
        np.arange(
            len(edge_target)
        ),
        size=min(
            selected_count,
            len(edge_target),
        ),
        replace=False,
    )

    multipliers = rng.lognormal(
        mean=0.0,
        sigma=0.9,
        size=len(selected),
    )

    for edge_index, multiplier in zip(
        selected,
        multipliers,
    ):
        target = edge_target[
            edge_index
        ]

        source = edge_source[
            edge_index
        ]

        graph[target, source] *= (
            multiplier
        )

    graph = row_normalize(
        np.maximum(
            graph,
            0.0,
        )
    )

    output = (
        (1.0 - config.reset_strength)
        * graph
        + config.reset_strength
        * graph_local
    )

    output = np.maximum(
        output,
        0.0,
    )

    np.fill_diagonal(
        output,
        np.maximum(
            np.diag(output),
            config.graph_self_loop,
        ),
    )

    return row_normalize(output)


def candidate_repair_graph(
    graph_old: np.ndarray,
    graph_local: np.ndarray,
    rng: np.random.Generator,
    config: Config,
) -> np.ndarray:
    n_nodes = graph_old.shape[0]

    region_size = max(
        8,
        int(
            config.repair_region_fraction
            * n_nodes
        ),
    )

    region = select_connected_region(
        graph_old,
        region_size,
        rng,
    )

    support = np.zeros_like(
        graph_old,
        dtype=bool,
    )

    support[
        np.ix_(region, region)
    ] = True

    support &= graph_old > EPS

    repaired = graph_old.copy()

    repaired[support] = (
        graph_local[support]
    )

    repaired = np.maximum(
        repaired,
        0.0,
    )

    np.fill_diagonal(
        repaired,
        np.maximum(
            np.diag(repaired),
            config.graph_self_loop,
        ),
    )

    return row_normalize(repaired)


def make_localized_state(
    graph: np.ndarray,
    rng: np.random.Generator,
    amplitude: float,
) -> np.ndarray:
    n_nodes = graph.shape[0]

    region_size = max(
        6,
        int(0.12 * n_nodes),
    )

    region = select_connected_region(
        graph,
        region_size,
        rng,
    )

    state = np.zeros(
        n_nodes,
        dtype=np.float64,
    )

    sign = float(
        rng.choice(
            [-1.0, 1.0]
        )
    )

    state[region] = (
        sign
        * amplitude
        * (
            0.6
            + 0.4
            * rng.random(len(region))
        )
    )

    return state


def rollout(
    state0: np.ndarray,
    graph: np.ndarray,
    steps: int,
    rng: np.random.Generator,
    process_noise: float,
) -> np.ndarray:
    output = np.empty(
        (
            steps,
            len(state0),
        ),
        dtype=np.float64,
    )

    state = state0.copy()

    for step in range(steps):
        state = graph @ state

        if process_noise > 0:
            state = (
                state
                + rng.normal(
                    loc=0.0,
                    scale=process_noise,
                    size=len(state0),
                )
            )

        output[step] = state

    return output


def permutation_matrix(
    permutation: np.ndarray,
) -> np.ndarray:
    n_nodes = len(permutation)

    matrix = np.zeros(
        (
            n_nodes,
            n_nodes,
        ),
        dtype=np.float64,
    )

    matrix[
        np.arange(n_nodes),
        permutation,
    ] = 1.0

    return matrix


def stable_spectral_norm_symmetric(
    matrix: np.ndarray,
) -> float:
    matrix = 0.5 * (
        matrix + matrix.T
    )

    eigenvalues = np.linalg.eigvalsh(
        matrix
    )

    return float(
        np.max(
            np.abs(eigenvalues)
        )
    )


def one_step_current_error(
    observed_local: np.ndarray,
    graph: np.ndarray,
) -> float:
    if len(observed_local) < 2:
        return float("nan")

    prediction = (
        graph
        @ observed_local[-2]
    )

    return float(
        np.mean(
            np.square(
                prediction
                - observed_local[-1]
            )
        )
    )


def make_episode(
    *,
    episode_id: int,
    split: str,
    regime: str,
    anchor: int,
    residual: np.ndarray,
    innovation: np.ndarray,
    timestamps_ns: np.ndarray,
    static_graph: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    rng: np.random.Generator,
    config: Config,
    save_full_matrices: bool,
) -> tuple[
    dict[str, Any],
    dict[str, np.ndarray],
]:
    """
    Generate one theorem-aligned semi-real traffic episode.

    V2 differs from V1 in four essential ways:

    1. The posterior mode is generated exactly from

           H_t(mu_transport - mu_star) = b_t + z_t.

    2. Retrieve episodes satisfy the exact implication

           D_t = 0
           => z_t = 0
           => mu_star = mu_transport.

    3. Future failure is the excess loss of a fixed Retrieve
       inference operator relative to the true conditional mean.

    4. Confidence uses only historical self-consistency and does
       not directly observe the current structural defect.
    """
    n_nodes = residual.shape[1]

    old_window = residual[
        anchor - 2 * config.local_steps:
        anchor - config.local_steps
    ]

    local_window = residual[
        anchor - config.local_steps:
        anchor
    ]

    graph_old = dynamic_relation_graph(
        old_window,
        static_graph,
        config.dynamic_graph_static_weight,
        config.graph_self_loop,
    )

    graph_local_observed = dynamic_relation_graph(
        local_window,
        static_graph,
        config.dynamic_graph_static_weight,
        config.graph_self_loop,
    )

    if regime == "retrieve":
        graph_true = graph_old.copy()

        graph_local = (
            graph_local_observed.copy()
        )

        graph_repair = candidate_repair_graph(
            graph_old,
            graph_local,
            rng,
            config,
        )

    elif regime == "repair":
        graph_true, _ = sparse_lowrank_repair(
            graph_old,
            edge_target,
            edge_source,
            rng,
            config,
        )

        graph_local = graph_true.copy()
        graph_repair = graph_true.copy()

    elif regime == "reset":
        graph_true = broad_reset_reconfiguration(
            graph_old,
            graph_local_observed,
            edge_target,
            edge_source,
            rng,
            config,
        )

        graph_local = graph_true.copy()

        graph_repair = candidate_repair_graph(
            graph_old,
            graph_local,
            rng,
            config,
        )

    else:
        raise ValueError(
            f"Unknown regime: {regime}"
        )

    lookback_start = max(
        0,
        anchor - 7 * 288,
    )

    recent_residual = residual[
        lookback_start:anchor
    ]

    residual_scale = float(
        np.median(
            np.std(
                recent_residual,
                axis=0,
            )
        )
    )

    amplitude = max(
        config.latent_scale
        * residual_scale,
        0.5,
    )

    state_initial = make_localized_state(
        graph_old,
        rng,
        amplitude,
    )

    latent_history = rollout(
        state_initial,
        graph_old,
        config.history_steps,
        rng,
        config.process_noise_scale,
    )

    mu_prev = (
        latent_history[-1]
        .copy()
    )

    # ====================================================
    # Exact theorem layer
    #
    # METR-LA sensor identities are stable:
    #
    # P_t = I
    #
    # Therefore:
    #
    # D_t = L_t - L_{t-1}
    # omega_t^- = D_t mu_{t-1}
    # z_t = nu L_t^T omega_t^-
    # ====================================================

    l_prev = normalized_laplacian(
        graph_old
    )

    l_curr = normalized_laplacian(
        graph_true
    )

    defect = (
        l_curr
        - l_prev
    )

    mu_transport = (
        mu_prev.copy()
    )

    omega_prior = (
        defect
        @ mu_prev
    )

    z_true = (
        config.structural_gradient_scale
        * l_curr.T
        @ omega_prior
    )

    h_diag = rng.uniform(
        config.curvature_min,
        config.curvature_max,
        size=n_nodes,
    )

    z_norm_value = float(
        np.linalg.norm(
            z_true
        )
    )

    # The main benchmark avoids deliberate cancellation.
    # Cancellation remains a separate E4 stress experiment.
    nuisance_direction = rng.normal(
        size=n_nodes
    )

    if z_norm_value > EPS:
        denominator = max(
            float(
                z_true @ z_true
            ),
            EPS,
        )

        projection = (
            float(
                nuisance_direction
                @ z_true
            )
            / denominator
        )

        nuisance_direction = (
            nuisance_direction
            - projection
            * z_true
        )

    nuisance_direction_norm = float(
        np.linalg.norm(
            nuisance_direction
        )
    )

    if nuisance_direction_norm <= EPS:
        nuisance_direction = np.ones(
            n_nodes,
            dtype=np.float64,
        )

        nuisance_direction_norm = float(
            np.linalg.norm(
                nuisance_direction
            )
        )

    nuisance_direction /= (
        nuisance_direction_norm
    )

    if regime == "retrieve":
        nuisance_ratio = 0.0

    elif regime == "repair":
        nuisance_ratio = float(
            rng.uniform(
                0.20,
                0.55,
            )
        )

    else:
        nuisance_ratio = float(
            rng.uniform(
                0.10,
                0.35,
            )
        )

    nuisance_norm_target = (
        nuisance_ratio
        * z_norm_value
    )

    b_true = (
        nuisance_norm_target
        * nuisance_direction
    )

    gradient_at_transport = (
        b_true
        + z_true
    )

    # Exact mode of the diagonal quadratic posterior.
    mu_star = (
        mu_transport
        - gradient_at_transport
        / h_diag
    )

    # ====================================================
    # Local evidence bridge
    #
    # The bridge provides a causal local trajectory while
    # ending exactly at the theorem-generated posterior mode.
    # ====================================================

    latent_local = np.empty(
        (
            config.local_steps,
            n_nodes,
        ),
        dtype=np.float64,
    )

    for step in range(
        config.local_steps
    ):
        alpha = float(
            step + 1
        ) / float(
            config.local_steps
        )

        bridge_mean = (
            (1.0 - alpha)
            * mu_prev
            + alpha
            * mu_star
        )

        bridge_noise_scale = (
            math.sin(
                math.pi * alpha
            )
            * config.process_noise_scale
        )

        bridge_noise = rng.normal(
            loc=0.0,
            scale=bridge_noise_scale,
            size=n_nodes,
        )

        latent_local[step] = (
            bridge_mean
            + bridge_noise
        )

    latent_local[-1] = (
        mu_star
    )

    latent_future = rollout(
        state0=mu_star,
        graph=graph_true,
        steps=config.horizon_steps,
        rng=rng,
        process_noise=(
            config.process_noise_scale
        ),
    )

    # Conditional future mean under the true current operator.
    oracle_future_mean = rollout(
        state0=mu_star,
        graph=graph_true,
        steps=config.horizon_steps,
        rng=rng,
        process_noise=0.0,
    )

    # ====================================================
    # Fixed inference candidates
    # ====================================================

    # Retrieve retains transported historical evidence.
    #
    # No additional state noise is added here. Therefore,
    # a retrieve episode with D = 0 has exactly zero
    # structural excess loss relative to the true mean.
    state_r = (
        mu_transport.copy()
    )

    if regime == "repair":
        state_p = (
            mu_star
            + rng.normal(
                loc=0.0,
                scale=config.repair_state_noise,
                size=n_nodes,
            )
        )

    elif regime == "reset":
        state_p = (
            mu_star
            + 0.35
            * (
                mu_transport
                - mu_star
            )
            + rng.normal(
                loc=0.0,
                scale=config.repair_state_noise,
                size=n_nodes,
            )
        )

    else:
        state_p = (
            mu_transport
            + rng.normal(
                loc=0.0,
                scale=config.repair_state_noise,
                size=n_nodes,
            )
        )

    reset_noise = (
        config.historical_state_noise
        if regime == "reset"
        else config.local_state_noise
    )

    state_z = (
        mu_star
        + rng.normal(
            loc=0.0,
            scale=reset_noise,
            size=n_nodes,
        )
    )

    forecast_r = rollout(
        state0=state_r,
        graph=graph_old,
        steps=config.horizon_steps,
        rng=rng,
        process_noise=0.0,
    )

    forecast_p = rollout(
        state0=state_p,
        graph=graph_repair,
        steps=config.horizon_steps,
        rng=rng,
        process_noise=0.0,
    )

    forecast_z = rollout(
        state0=state_z,
        graph=graph_local,
        steps=config.horizon_steps,
        rng=rng,
        process_noise=0.0,
    )

    background_history = residual[
        anchor - config.history_steps:
        anchor
    ]

    background_local = residual[
        anchor - config.local_steps:
        anchor
    ]

    background_future = residual[
        anchor:
        anchor + config.horizon_steps
    ]

    observed_history = (
        background_history
        + latent_history
    )

    observed_local = (
        background_local
        + latent_local
    )

    target_future = (
        background_future
        + latent_future
    )

    candidate_r = (
        background_future
        + forecast_r
    )

    candidate_p = (
        background_future
        + forecast_p
    )

    candidate_z = (
        background_future
        + forecast_z
    )

    oracle_candidate = (
        background_future
        + oracle_future_mean
    )

    loss_r = float(
        np.mean(
            np.square(
                candidate_r
                - target_future
            )
        )
    )

    loss_p = float(
        np.mean(
            np.square(
                candidate_p
                - target_future
            )
        )
    )

    loss_z = float(
        np.mean(
            np.square(
                candidate_z
                - target_future
            )
        )
    )

    loss_oracle_mean = float(
        np.mean(
            np.square(
                oracle_candidate
                - target_future
            )
        )
    )

    losses = np.asarray(
        [
            loss_r,
            loss_p,
            loss_z,
        ],
        dtype=np.float64,
    )

    oracle_index = int(
        np.argmin(
            losses
        )
    )

    oracle_action = REGIMES[
        oracle_index
    ]

    sorted_losses = np.sort(
        losses
    )

    oracle_margin = float(
        sorted_losses[1]
        - sorted_losses[0]
    )

    # ====================================================
    # Fixed-operator future failure
    #
    # This is no longer action-relative utility.
    # It measures degradation of the fixed Retrieve operator
    # beyond the irreducible conditional-mean noise floor.
    # ====================================================

    future_failure_excess = float(
        max(
            loss_r
            - loss_oracle_mean,
            0.0,
        )
    )

    future_failure_ratio = float(
        (
            loss_r
            + EPS
        )
        / (
            loss_oracle_mean
            + EPS
        )
    )

    # Provisional diagnostic only.
    # The paper-facing threshold must be frozen using the
    # calibration split.
    future_failure_binary = int(
        future_failure_ratio
        > 1.50
    )

    future_failure_magnitude = (
        future_failure_excess
    )

    # ====================================================
    # Posterior displacement and theorem bounds
    # ====================================================

    posterior_displacement = float(
        np.linalg.norm(
            mu_star
            - mu_transport
        )
    )

    gradient_norm = float(
        np.linalg.norm(
            gradient_at_transport
        )
    )

    posterior_lower = (
        gradient_norm
        / config.curvature_max
    )

    posterior_upper = (
        gradient_norm
        / config.curvature_min
    )

    dominance_lower = (
        max(
            0.0,
            float(
                np.linalg.norm(
                    z_true
                )
                - np.linalg.norm(
                    b_true
                )
            ),
        )
        / config.curvature_max
    )

    prediction_head = rng.normal(
        size=n_nodes
    )

    prediction_head /= max(
        float(
            np.linalg.norm(
                prediction_head
            )
        ),
        EPS,
    )

    reference_prediction = float(
        prediction_head
        @ mu_transport
    )

    optimal_prediction = float(
        prediction_head
        @ mu_star
    )

    scalar_risk_displacement = abs(
        optimal_prediction
        - reference_prediction
    )

    certificate_gradient_exact = (
        gradient_norm
        / config.curvature_min
    )

    certificate_structural_only = (
        float(
            np.linalg.norm(
                z_true
            )
        )
        / config.curvature_min
    )

    certificate_oracle_decomposed = (
        float(
            np.linalg.norm(
                b_true
            )
            + np.linalg.norm(
                z_true
            )
        )
        / config.curvature_min
    )

    raw_graph_drift = float(
        np.linalg.norm(
            graph_true
            - graph_old,
            ord="fro",
        )
        / max(
            np.linalg.norm(
                graph_old,
                ord="fro",
            ),
            EPS,
        )
    )

    operator_defect_fro = float(
        np.linalg.norm(
            defect,
            ord="fro",
        )
    )

    operator_defect_spectral = (
        stable_spectral_norm_symmetric(
            defect
        )
    )

    evidence_defect_norm = float(
        np.linalg.norm(
            omega_prior
        )
    )

    forecasts = np.stack(
        [
            forecast_r,
            forecast_p,
            forecast_z,
        ],
        axis=0,
    )

    disagreement = float(
        np.mean(
            np.std(
                forecasts,
                axis=0,
            )
        )
    )

    # ====================================================
    # Model-native historical confidence
    #
    # This confidence only observes the pre-transition
    # trajectory. It does not use graph_true, mu_star,
    # future labels, losses, or the certificate.
    # ====================================================

    history_prediction = (
        graph_old
        @ observed_history[:-1].T
    ).T

    history_fit_error = float(
        np.mean(
            np.square(
                history_prediction
                - observed_history[1:]
            )
        )
    )

    history_variation = float(
        np.mean(
            np.square(
                observed_history[1:]
                - observed_history[:-1]
            )
        )
    )

    history_fit_normalized = float(
        math.sqrt(
            history_fit_error
            / max(
                history_variation,
                EPS,
            )
        )
    )

    confidence_ensemble = float(
        math.exp(
            -history_fit_normalized
        )
    )

    current_error = one_step_current_error(
        observed_local,
        graph_old,
    )

    # ====================================================
    # Stable versus anonymous representation
    # ====================================================

    permutation = rng.permutation(
        n_nodes
    ).astype(
        np.int64
    )

    q = permutation_matrix(
        permutation
    )

    l_curr_permuted = (
        q
        @ l_curr
        @ q.T
    )

    defect_permuted_correct = (
        l_curr_permuted
        @ q
        - q
        @ l_prev
    )

    defect_permuted_identity = (
        l_curr_permuted
        - l_prev
    )

    omega_permuted_correct = (
        defect_permuted_correct
        @ mu_prev
    )

    coordinate_covariance_error = float(
        np.max(
            np.abs(
                defect_permuted_correct
                - q @ defect
            )
        )
    )

    coordinate_omega_error = float(
        np.max(
            np.abs(
                omega_permuted_correct
                - q @ omega_prior
            )
        )
    )

    omega_identity_error = float(
        np.max(
            np.abs(
                omega_prior
                - defect @ mu_prev
            )
        )
    )

    posterior_gradient_error = float(
        np.max(
            np.abs(
                gradient_at_transport
                - (
                    b_true
                    + z_true
                )
            )
        )
    )

    posterior_bound_pass = int(
        posterior_lower
        <= posterior_displacement
        + 1e-10
        and posterior_displacement
        <= posterior_upper
        + 1e-10
    )

    dominance_bound_pass = int(
        dominance_lower
        <= posterior_displacement
        + 1e-10
    )

    risk_bound_pass = int(
        scalar_risk_displacement
        <= certificate_gradient_exact
        + 1e-10
    )

    diag_old, edges_old = (
        offdiag_edge_representation(
            graph_old,
            edge_target,
            edge_source,
        )
    )

    diag_true, edges_true = (
        offdiag_edge_representation(
            graph_true,
            edge_target,
            edge_source,
        )
    )

    diag_repair, edges_repair = (
        offdiag_edge_representation(
            graph_repair,
            edge_target,
            edge_source,
        )
    )

    diag_local, edges_local = (
        offdiag_edge_representation(
            graph_local,
            edge_target,
            edge_source,
        )
    )

    b_norm_value = float(
        np.linalg.norm(
            b_true
        )
    )

    z_to_b_ratio = float(
        z_norm_value
        / max(
            b_norm_value,
            EPS,
        )
    )

    scalar = {
        "episode_id": episode_id,
        "split": split,
        "seed": config.seed,
        "anchor_index": anchor,
        "timestamp_ns": int(
            timestamps_ns[anchor]
        ),
        "intended_regime": regime,
        "oracle_action": oracle_action,
        "oracle_matches_intended": int(
            oracle_action
            == regime
        ),
        "loss_retrieve": loss_r,
        "loss_repair": loss_p,
        "loss_reset": loss_z,
        "loss_oracle_mean": (
            loss_oracle_mean
        ),
        "oracle_margin": (
            oracle_margin
        ),
        "future_failure_magnitude": (
            future_failure_magnitude
        ),
        "future_failure_excess": (
            future_failure_excess
        ),
        "future_failure_ratio": (
            future_failure_ratio
        ),
        "future_failure_binary": (
            future_failure_binary
        ),
        "raw_graph_drift": (
            raw_graph_drift
        ),
        "operator_defect_fro": (
            operator_defect_fro
        ),
        "operator_defect_spectral": (
            operator_defect_spectral
        ),
        "evidence_defect_norm": (
            evidence_defect_norm
        ),
        "z_norm": (
            z_norm_value
        ),
        "b_norm": (
            b_norm_value
        ),
        "z_to_b_ratio": (
            z_to_b_ratio
        ),
        "nuisance_ratio": (
            nuisance_ratio
        ),
        "gradient_norm": (
            gradient_norm
        ),
        "curvature_min": float(
            np.min(
                h_diag
            )
        ),
        "curvature_max": float(
            np.max(
                h_diag
            )
        ),
        "posterior_displacement": (
            posterior_displacement
        ),
        "posterior_lower_bound": (
            posterior_lower
        ),
        "posterior_upper_bound": (
            posterior_upper
        ),
        "dominance_lower_bound": (
            dominance_lower
        ),
        "scalar_risk_displacement": (
            scalar_risk_displacement
        ),
        "certificate_gradient_exact": (
            certificate_gradient_exact
        ),
        "certificate_structural_only": (
            certificate_structural_only
        ),
        "certificate_oracle_decomposed": (
            certificate_oracle_decomposed
        ),
        "confidence_ensemble": (
            confidence_ensemble
        ),
        "history_fit_error": (
            history_fit_error
        ),
        "history_fit_normalized": (
            history_fit_normalized
        ),
        "forecast_disagreement": (
            disagreement
        ),
        "current_error": (
            current_error
        ),
        "anonymous_identity_defect_fro": float(
            np.linalg.norm(
                defect_permuted_identity,
                ord="fro",
            )
        ),
        "permuted_correct_defect_fro": float(
            np.linalg.norm(
                defect_permuted_correct,
                ord="fro",
            )
        ),
        "coordinate_covariance_error": (
            coordinate_covariance_error
        ),
        "coordinate_omega_error": (
            coordinate_omega_error
        ),
        "omega_identity_error": (
            omega_identity_error
        ),
        "posterior_gradient_error": (
            posterior_gradient_error
        ),
        "posterior_bound_pass": (
            posterior_bound_pass
        ),
        "dominance_bound_pass": (
            dominance_bound_pass
        ),
        "risk_bound_pass": (
            risk_bound_pass
        ),
    }

    arrays: dict[
        str,
        np.ndarray,
    ] = {
        "history_context": (
            observed_history.astype(
                np.float32
            )
        ),
        "local_context": (
            observed_local.astype(
                np.float32
            )
        ),
        "innovation_context": (
            innovation[
                anchor
                - config.local_steps:
                anchor
            ].astype(
                np.float32
            )
        ),
        "future_target_residual": (
            target_future.astype(
                np.float32
            )
        ),
        "old_diag": diag_old,
        "old_edges": edges_old,
        "true_diag": diag_true,
        "true_edges": edges_true,
        "repair_diag": diag_repair,
        "repair_edges": edges_repair,
        "local_diag": diag_local,
        "local_edges": edges_local,
        "mu_prev": (
            mu_prev.astype(
                np.float32
            )
        ),
        "mu_transport": (
            mu_transport.astype(
                np.float32
            )
        ),
        "mu_star": (
            mu_star.astype(
                np.float32
            )
        ),
        "omega_prior": (
            omega_prior.astype(
                np.float32
            )
        ),
        "z_true": (
            z_true.astype(
                np.float32
            )
        ),
        "b_true": (
            b_true.astype(
                np.float32
            )
        ),
        "h_diag": (
            h_diag.astype(
                np.float32
            )
        ),
        "prediction_head": (
            prediction_head.astype(
                np.float32
            )
        ),
        "anonymous_permutation": (
            permutation.astype(
                np.int32
            )
        ),
    }

    if save_full_matrices:
        identity = np.eye(
            n_nodes,
            dtype=np.float32,
        )

        arrays.update(
            {
                "L_prev_full": (
                    l_prev.astype(
                        np.float32
                    )
                ),
                "L_curr_full": (
                    l_curr.astype(
                        np.float32
                    )
                ),
                "D_full": (
                    defect.astype(
                        np.float32
                    )
                ),
                "P_true_full": identity,
                "Pi_full": identity,
                "Q_full": (
                    q.astype(
                        np.float32
                    )
                ),
                "L_curr_permuted_full": (
                    l_curr_permuted.astype(
                        np.float32
                    )
                ),
            }
        )

    for name, array in arrays.items():
        require_finite(
            name,
            array,
        )

    return scalar, arrays



def make_split_ranges(
    train_end: int,
    config: Config,
) -> dict[str, tuple[int, int]]:
    left_margin = max(
        2 * config.local_steps,
        config.history_steps,
    )

    right_margin = (
        config.horizon_steps
    )

    usable_start = left_margin

    usable_end = (
        train_end
        - right_margin
    )

    if (
        usable_end
        - usable_start
        < 400
    ):
        raise ValueError(
            "Not enough training observations "
            "for four chronological splits."
        )

    boundaries = np.linspace(
        usable_start,
        usable_end,
        num=5,
        dtype=np.int64,
    )

    ranges: dict[
        str,
        tuple[int, int],
    ] = {}

    separation = max(
        config.history_steps,
        2 * config.local_steps,
        config.horizon_steps,
    )

    for index, split in enumerate(
        SPLITS
    ):
        start = int(
            boundaries[index]
        )

        end = int(
            boundaries[index + 1]
        )

        if index > 0:
            start += separation

        if index < len(SPLITS) - 1:
            end -= separation

        if end <= start:
            raise ValueError(
                "Empty split after temporal "
                f"separation: {split}, "
                f"[{start}, {end})."
            )

        ranges[split] = (
            start,
            end,
        )

    return ranges


def build_job_list(
    split_ranges: dict[
        str,
        tuple[int, int],
    ],
    config: Config,
    max_total_episodes: int | None,
) -> list[
    tuple[str, str, int]
]:
    jobs: list[
        tuple[str, str, int]
    ] = []

    for split_index, split in enumerate(
        SPLITS
    ):
        start, end = split_ranges[
            split
        ]

        anchors = np.arange(
            start,
            end,
            config.anchor_stride,
            dtype=np.int64,
        )

        rng = np.random.default_rng(
            config.seed
            + 100_000
            * (split_index + 1)
        )

        anchors = rng.permutation(
            anchors
        )

        needed = (
            config.episodes_per_split_per_regime
            * len(REGIMES)
        )

        if len(anchors) < needed:
            raise ValueError(
                f"Split {split} has "
                f"{len(anchors)} eligible anchors, "
                f"but {needed} unique anchors are required. "
                "Reduce --episodes-per-split-per-regime."
            )

        cursor = 0

        for regime in REGIMES:
            selected = anchors[
                cursor:
                cursor
                + config.episodes_per_split_per_regime
            ]

            cursor += (
                config.episodes_per_split_per_regime
            )

            jobs.extend(
                (
                    split,
                    regime,
                    int(anchor),
                )
                for anchor in np.sort(selected)
            )

    jobs.sort(
        key=lambda item: (
            SPLITS.index(item[0]),
            item[2],
            REGIMES.index(item[1]),
        )
    )

    if max_total_episodes is not None:
        jobs = jobs[
            :max_total_episodes
        ]

    return jobs


def stack_arrays(
    episodes: list[
        dict[str, np.ndarray]
    ],
) -> dict[str, np.ndarray]:
    if not episodes:
        raise ValueError(
            "Cannot stack an empty episode list."
        )

    keys = set(
        episodes[0]
    )

    for episode in episodes[1:]:
        if set(episode) != keys:
            raise ValueError(
                "Episode array keys are inconsistent."
            )

    output: dict[
        str,
        np.ndarray,
    ] = {}

    for key in sorted(keys):
        output[key] = np.stack(
            [
                episode[key]
                for episode in episodes
            ],
            axis=0,
        )

    return output


def write_json(
    path: Path,
    payload: Any,
) -> None:
    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )


def summarize_results(
    frame: pd.DataFrame,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n_episodes": int(
            len(frame)
        ),
        "split_counts": (
            frame["split"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "intended_regime_counts": (
            frame["intended_regime"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "oracle_action_counts": (
            frame["oracle_action"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "oracle_match_rate": float(
            frame[
                "oracle_matches_intended"
            ].mean()
        ),
        "max_omega_identity_error": float(
            frame[
                "omega_identity_error"
            ].max()
        ),
        "max_posterior_gradient_error": float(
            frame[
                "posterior_gradient_error"
            ].max()
        ),
        "max_coordinate_covariance_error": float(
            frame[
                "coordinate_covariance_error"
            ].max()
        ),
        "max_coordinate_omega_error": float(
            frame[
                "coordinate_omega_error"
            ].max()
        ),
        "posterior_bound_coverage": float(
            frame[
                "posterior_bound_pass"
            ].mean()
        ),
        "dominance_bound_coverage": float(
            frame[
                "dominance_bound_pass"
            ].mean()
        ),
        "risk_bound_coverage": float(
            frame[
                "risk_bound_pass"
            ].mean()
        ),
    }

    metric_columns = [
        "raw_graph_drift",
        "operator_defect_fro",
        "operator_defect_spectral",
        "evidence_defect_norm",
        "posterior_displacement",
        "certificate_gradient_exact",
        "certificate_structural_only",
        "certificate_oracle_decomposed",
        "confidence_ensemble",
        "current_error",
        "future_failure_magnitude",
        "anonymous_identity_defect_fro",
    ]

    summary[
        "metric_by_regime"
    ] = {}

    for regime, subset in frame.groupby(
        "intended_regime",
        sort=True,
    ):
        summary[
            "metric_by_regime"
        ][regime] = {
            column: {
                "mean": float(
                    subset[column].mean()
                ),
                "std": (
                    float(
                        subset[column].std(
                            ddof=1
                        )
                    )
                    if len(subset) > 1
                    else 0.0
                ),
                "min": float(
                    subset[column].min()
                ),
                "max": float(
                    subset[column].max()
                ),
            }
            for column in metric_columns
        }

    return summary


def validate_hard_contract(
    frame: pd.DataFrame,
    tolerance: float = 5e-6,
) -> None:
    checks = {
        "omega identity": (
            frame[
                "omega_identity_error"
            ].max()
            <= tolerance
        ),
        "posterior gradient decomposition": (
            frame[
                "posterior_gradient_error"
            ].max()
            <= tolerance
        ),
        "coordinate covariance": (
            frame[
                "coordinate_covariance_error"
            ].max()
            <= tolerance
        ),
        "coordinate omega covariance": (
            frame[
                "coordinate_omega_error"
            ].max()
            <= tolerance
        ),
        "posterior bound coverage": bool(
            frame[
                "posterior_bound_pass"
            ].eq(1).all()
        ),
        "dominance bound coverage": bool(
            frame[
                "dominance_bound_pass"
            ].eq(1).all()
        ),
        "risk bound coverage": bool(
            frame[
                "risk_bound_pass"
            ].eq(1).all()
        ),
    }

    failed = [
        name
        for name, passed
        in checks.items()
        if not passed
    ]

    if failed:
        raise RuntimeError(
            "Hard theorem contract failed: "
            + ", ".join(failed)
        )


def main() -> None:
    args = parse_args()

    episodes_per = (
        args.episodes_per_split_per_regime
    )

    max_total = (
        args.max_total_episodes
    )

    if args.mode == "smoke":
        episodes_per = min(
            episodes_per,
            2,
        )

        if max_total is None:
            max_total = 5

    config = Config(
        seed=args.seed,
        episodes_per_split_per_regime=(
            episodes_per
        ),
    )

    out_dir = args.out_dir

    if (
        out_dir.exists()
        and any(out_dir.iterdir())
        and not args.overwrite
    ):
        raise FileExistsError(
            f"{out_dir} is non-empty. "
            "Use --overwrite or a new output path."
        )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    contract = load_contract(
        args.contract,
        args.metadata,
        config,
    )

    residual = contract[
        "residual"
    ]

    innovation = contract[
        "innovation"
    ]

    timestamps_ns = contract[
        "timestamps_ns"
    ]

    static_graph = contract[
        "static_graph"
    ]

    edge_target, edge_source = (
        edge_support(
            static_graph
        )
    )

    split_ranges = make_split_ranges(
        contract["train_end"],
        config,
    )

    jobs = build_job_list(
        split_ranges,
        config,
        max_total,
    )

    print("=" * 80)
    print(
        "Traffic intertwining exact benchmark"
    )
    print(f"Mode: {args.mode}")
    print(f"Contract: {args.contract}")
    print(f"Output: {out_dir}")
    print(
        "Values shape: "
        f"{contract['values'].shape}"
    )
    print(
        "Train end: "
        f"{contract['train_end']}"
    )
    print(
        "Road-support edges: "
        f"{len(edge_target)}"
    )
    print(f"Jobs: {len(jobs)}")
    print(
        "Contract sources:\n"
        + json.dumps(
            contract["sources"],
            indent=2,
        )
    )
    print("=" * 80)

    scalar_rows: list[
        dict[str, Any]
    ] = []

    arrays_by_split: dict[
        str,
        list[
            dict[str, np.ndarray]
        ],
    ] = {
        split: []
        for split in SPLITS
    }

    for episode_id, (
        split,
        regime,
        anchor,
    ) in enumerate(jobs):
        episode_seed = (
            config.seed
            + 1_000_003
            * (episode_id + 1)
            + 10_007
            * (
                SPLITS.index(split)
                + 1
            )
            + 101
            * (
                REGIMES.index(regime)
                + 1
            )
        )

        rng = np.random.default_rng(
            episode_seed
        )

        save_full = (
            episode_id
            < config.full_matrix_audit_episodes
        )

        scalar, arrays = make_episode(
            episode_id=episode_id,
            split=split,
            regime=regime,
            anchor=anchor,
            residual=residual,
            innovation=innovation,
            timestamps_ns=timestamps_ns,
            static_graph=static_graph,
            edge_target=edge_target,
            edge_source=edge_source,
            rng=rng,
            config=config,
            save_full_matrices=save_full,
        )

        scalar[
            "episode_seed"
        ] = episode_seed

        scalar[
            "full_matrix_audit_saved"
        ] = int(save_full)

        scalar_rows.append(
            scalar
        )

        arrays_by_split[
            split
        ].append(arrays)

        print(
            f"[{episode_id + 1:4d}/"
            f"{len(jobs):4d}] "
            f"{split:12s} "
            f"{regime:8s} "
            f"anchor={anchor:6d} "
            f"defect="
            f"{scalar['evidence_defect_norm']:.6f} "
            f"future_fail="
            f"{scalar['future_failure_magnitude']:.6f}"
        )

    frame = pd.DataFrame(
        scalar_rows
    )

    validate_hard_contract(
        frame
    )

    frame.to_csv(
        out_dir
        / "episode_certificate_table.csv",
        index=False,
    )

    for split, episode_arrays in (
        arrays_by_split.items()
    ):
        if not episode_arrays:
            continue

        split_scalars = [
            row
            for row in scalar_rows
            if row["split"] == split
        ]

        compact = []

        full_audit = []

        for scalar, arrays in zip(
            split_scalars,
            episode_arrays,
        ):
            compact.append(
                {
                    key: value
                    for key, value
                    in arrays.items()
                    if not key.endswith(
                        "_full"
                    )
                }
            )

            if scalar[
                "full_matrix_audit_saved"
            ]:
                audit_entry = {
                    key: value
                    for key, value
                    in arrays.items()
                    if key.endswith(
                        "_full"
                    )
                }

                audit_entry[
                    "episode_id"
                ] = np.asarray(
                    scalar["episode_id"],
                    dtype=np.int64,
                )

                full_audit.append(
                    audit_entry
                )

        stacked = stack_arrays(
            compact
        )

        np.savez_compressed(
            out_dir
            / f"{split}_episodes_compact.npz",
            **stacked,
        )

        if full_audit:
            full_stacked = stack_arrays(
                full_audit
            )

            np.savez_compressed(
                out_dir
                / f"{split}_full_matrix_audit.npz",
                **full_stacked,
            )

    np.savez_compressed(
        out_dir
        / "graph_contract.npz",
        static_graph=(
            static_graph.astype(
                np.float32
            )
        ),
        edge_target=edge_target,
        edge_source=edge_source,
    )

    summary = summarize_results(
        frame
    )

    write_json(
        out_dir
        / "summary.json",
        summary,
    )

    manifest = {
        "created_utc": utc_now(),
        "script": str(
            Path(__file__).resolve()
        ),
        "script_sha256": sha256_file(
            Path(__file__).resolve()
        ),
        "contract": str(
            args.contract.resolve()
        ),
        "contract_sha256": sha256_file(
            args.contract
        ),
        "metadata": str(
            args.metadata.resolve()
        ),
        "metadata_sha256": (
            sha256_file(
                args.metadata
            )
            if args.metadata.exists()
            else None
        ),
        "output": str(
            out_dir.resolve()
        ),
        "mode": args.mode,
        "config": asdict(
            config
        ),
        "splits": {
            split: {
                "start": int(
                    bounds[0]
                ),
                "end": int(
                    bounds[1]
                ),
            }
            for split, bounds
            in split_ranges.items()
        },
        "contract_keys": (
            contract[
                "contract_keys"
            ]
        ),
        "contract_sources": (
            contract[
                "sources"
            ]
        ),
        "train_end": int(
            contract[
                "train_end"
            ]
        ),
        "n_nodes": int(
            static_graph.shape[0]
        ),
        "n_road_edges": int(
            len(edge_target)
        ),
        "n_jobs": int(
            len(jobs)
        ),
        "selection_policy": (
            "No filtering by oracle action, future loss, "
            "action margin, confidence, certificate, or "
            "intended-regime agreement. Only numerical "
            "validity and frozen chronological eligibility "
            "are used."
        ),
        "transport_contract": {
            "stable": (
                "P = identity because METR-LA "
                "sensor identity is fixed."
            ),
            "anonymous_stress": (
                "Current coordinates are independently "
                "permuted; the correct P is the permutation "
                "matrix and the anonymous baseline "
                "incorrectly uses identity."
            ),
        },
        "structural_operator": (
            "Symmetric normalized Laplacian of the "
            "symmetrized nonnegative relation graph."
        ),
        "posterior_contract": (
            "Diagonal quadratic objective with a frozen "
            "curvature range. The posterior mode is "
            "generated exactly by "
            "H(mu_transport-mu_star)=b+z."
        ),
        "summary": summary,
    }

    write_json(
        out_dir
        / "manifest.json",
        manifest,
    )

    audit_lines = [
        "# Traffic Intertwining Exact Benchmark Audit",
        "",
        f"- Created: {manifest['created_utc']}",
        f"- Mode: {args.mode}",
        f"- Episodes: {len(frame)}",
        f"- Nodes: {static_graph.shape[0]}",
        f"- Road-support edges: {len(edge_target)}",
        "",
        "## Hard identities",
        "",
        (
            "- max omega identity error: "
            f"{summary['max_omega_identity_error']:.12e}"
        ),
        (
            "- max posterior gradient error: "
            f"{summary['max_posterior_gradient_error']:.12e}"
        ),
        (
            "- max coordinate covariance error: "
            f"{summary['max_coordinate_covariance_error']:.12e}"
        ),
        (
            "- max coordinate omega error: "
            f"{summary['max_coordinate_omega_error']:.12e}"
        ),
        (
            "- posterior bound coverage: "
            f"{summary['posterior_bound_coverage']:.6f}"
        ),
        (
            "- dominance bound coverage: "
            f"{summary['dominance_bound_coverage']:.6f}"
        ),
        (
            "- risk bound coverage: "
            f"{summary['risk_bound_coverage']:.6f}"
        ),
        "",
        "## Selection audit",
        "",
        (
            "- Episodes were not filtered by intended-regime/"
            "oracle agreement, action margin, future loss, "
            "confidence, or certificate value."
        ),
        (
            "- Oracle-match rate is reported as a benchmark "
            "property and is not used as an inclusion criterion."
        ),
        (
            "- Lockbox anchors are chronologically separated "
            "and are not used for threshold fitting by this "
            "builder."
        ),
        "",
        "## Certificate labels",
        "",
        (
            "- certificate_gradient_exact is a theorem-truth "
            "quantity using ||b+z||."
        ),
        (
            "- certificate_structural_only uses only ||z|| and "
            "is not a complete deployment certificate."
        ),
        (
            "- certificate_oracle_decomposed uses true ||b|| "
            "and is not deployable."
        ),
        (
            "- The operational error-corrected certificate must "
            "be calibrated later without using b_true from "
            "evaluation or lockbox samples."
        ),
    ]

    (
        out_dir
        / "audit.md"
    ).write_text(
        "\n".join(audit_lines)
        + "\n",
        encoding="utf-8",
    )

    print("\nBUILD COMPLETE")
    print(
        json.dumps(
            summary,
            indent=2,
        )
    )
    print(
        "\nOutputs written to: "
        f"{out_dir}"
    )


if __name__ == "__main__":
    main()
