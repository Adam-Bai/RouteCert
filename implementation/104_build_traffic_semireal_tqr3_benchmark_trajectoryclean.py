from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE_SCRIPT = (
    ROOT
    / "implementation"
    / "97_traffic_c3_structured_relation_memory_tq_r3.py"
)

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

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_semireal_tqr3_belief_benchmark_v3_trajectoryclean"
)

# ============================================================
# Frozen semi-real benchmark protocol.
#
# Uses original METR-LA train interval only.
# No outer validation. No outer test.
#
# The real traffic residual process is retained as background.
# Controlled latent propagation is added using real road-supported
# relation graphs, making R/P/Z mechanisms known and testable.
# ============================================================

SEED = 20261110

STEPS_PER_HOUR = 12
HISTORY_STEPS = 24
LOCAL_STEPS = 24
HORIZON_STEPS = 12                # 60 minutes

ANCHOR_STRIDE = 12                # one hour
EPISODES_PER_SPLIT_PER_REGIME = 160

LATENT_SCALE = 3.50
PROCESS_NOISE_SCALE = 0.025

HISTORICAL_STATE_NOISE = 0.05
LOCAL_STATE_NOISE = 0.19
REPAIR_STATE_NOISE = 0.08
NOVEL_HISTORICAL_BIAS = 0.75
NOVEL_REPAIR_BIAS = 0.42

REPAIR_EDGE_FRACTION = 0.08
REPAIR_REGION_FRACTION = 0.18
REPAIR_STRENGTH = 0.45

RESET_EDGE_FRACTION = 0.45
RESET_STRENGTH = 0.85

MIN_RELATIVE_MARGIN = 0.01
MAX_ATTEMPTS_PER_EPISODE = 100

EPS = 1e-8

# Semi-real construction:
# preserve real traffic residual backgrounds, but ensure that the
# controlled relation process is large enough to be identifiable.
#
# Crucially, candidate forecasts never access future background values.
BACKGROUND_RESIDUAL_WEIGHT = 0.20

REGIMES = [
    "retrieve",
    "repair",
    "reset",
]

SPLITS = [
    "train",
    "calibration",
    "evaluation",
]


def load_base_module():
    if not BASE_SCRIPT.exists():
        raise FileNotFoundError(BASE_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "traffic_c3_base",
        BASE_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import Traffic-C3 base module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def row_normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.maximum(
        matrix.sum(axis=1, keepdims=True),
        EPS,
    )


def offdiag_edge_representation(
    graph: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    diagonal = np.diag(graph).astype(np.float32)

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

    np.fill_diagonal(graph, diagonal)

    return row_normalize(
        np.maximum(graph, 0.0)
    )


def propagate_one_step(
    state: np.ndarray,
    graph: np.ndarray,
) -> np.ndarray:
    return graph @ state


def rollout(
    state0: np.ndarray,
    graph: np.ndarray,
    steps: int,
    rng: np.random.Generator,
    process_noise: float,
) -> np.ndarray:
    n_nodes = len(state0)

    output = np.empty(
        (steps, n_nodes),
        dtype=np.float64,
    )

    state = state0.copy()

    for step in range(steps):
        state = propagate_one_step(
            state,
            graph,
        )

        state += rng.normal(
            loc=0.0,
            scale=process_noise,
            size=n_nodes,
        )

        output[step] = state

    return output


def select_connected_region(
    graph: np.ndarray,
    region_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Random walk over road-supported edges, producing a localized
    connected-ish region rather than arbitrary scattered nodes.
    """
    n_nodes = graph.shape[0]

    adjacency = graph > EPS
    np.fill_diagonal(adjacency, False)

    current = int(rng.integers(n_nodes))

    selected = {current}

    attempts = 0

    while len(selected) < region_size and attempts < 10000:
        neighbors = np.flatnonzero(
            adjacency[current]
            | adjacency[:, current]
        )

        if len(neighbors) == 0:
            current = int(rng.integers(n_nodes))
            attempts += 1
            continue

        current = int(rng.choice(neighbors))
        selected.add(current)
        attempts += 1

    if len(selected) < region_size:
        remaining = np.setdiff1d(
            np.arange(n_nodes),
            np.asarray(sorted(selected)),
        )

        fill = rng.choice(
            remaining,
            size=region_size - len(selected),
            replace=False,
        )

        selected.update(fill.tolist())

    return np.asarray(
        sorted(selected),
        dtype=np.int64,
    )


def sparse_lowrank_repair(
    graph_old: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Repairable change:
      sparse edge correction on a local road region
      + low-rank regional correction

    All changes remain on the road-supported graph family.
    """
    n_nodes = graph_old.shape[0]

    region_size = max(
        8,
        int(REPAIR_REGION_FRACTION * n_nodes),
    )

    region = select_connected_region(
        graph_old,
        region_size=region_size,
        rng=rng,
    )

    graph = graph_old.copy()

    in_region = np.isin(edge_target, region) & np.isin(
        edge_source,
        region,
    )

    candidate_edges = np.flatnonzero(in_region)

    if len(candidate_edges) == 0:
        candidate_edges = np.arange(len(edge_target))

    n_selected = max(
        4,
        int(REPAIR_EDGE_FRACTION * len(candidate_edges)),
    )

    selected_edges = rng.choice(
        candidate_edges,
        size=min(n_selected, len(candidate_edges)),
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
        target = edge_target[edge_index]
        source = edge_source[edge_index]

        graph[target, source] *= (
            1.0
            + direction
            * REPAIR_STRENGTH
        )

    # Region-level low-rank correction constrained by road support.
    u = np.zeros(n_nodes, dtype=np.float64)
    v = np.zeros(n_nodes, dtype=np.float64)

    u[region] = rng.normal(
        loc=0.0,
        scale=1.0,
        size=len(region),
    )

    v[region] = rng.normal(
        loc=0.0,
        scale=1.0,
        size=len(region),
    )

    lowrank = np.outer(u, v)

    support = graph_old > EPS
    np.fill_diagonal(support, False)

    lowrank = (
        lowrank
        * support
        * (REPAIR_STRENGTH / max(len(region), 1))
    )

    graph += lowrank
    graph = np.maximum(graph, 0.0)

    np.fill_diagonal(graph, np.maximum(
        np.diag(graph),
        0.05,
    ))

    return row_normalize(graph), region


def broad_reset_reconfiguration(
    graph_old: np.ndarray,
    graph_local: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Non-repairable structural change.

    A broad proportion of road-supported relations are reweighted,
    then blended with a real local graph snapshot. This is deliberately
    outside the sparse-local repair family.
    """
    graph = graph_old.copy()

    edge_count = len(edge_target)

    selected_count = max(
        10,
        int(RESET_EDGE_FRACTION * edge_count),
    )

    selected = rng.choice(
        np.arange(edge_count),
        size=selected_count,
        replace=False,
    )

    multipliers = rng.lognormal(
        mean=0.0,
        sigma=0.9,
        size=selected_count,
    )

    for edge_index, multiplier in zip(
        selected,
        multipliers,
    ):
        target = edge_target[edge_index]
        source = edge_source[edge_index]

        graph[target, source] *= multiplier

    graph = row_normalize(
        np.maximum(graph, 0.0)
    )

    output = (
        (1.0 - RESET_STRENGTH) * graph
        + RESET_STRENGTH * graph_local
    )

    output = np.maximum(output, 0.0)

    np.fill_diagonal(output, np.maximum(
        np.diag(output),
        0.05,
    ))

    return row_normalize(output)


def candidate_repair_graph(
    graph_old: np.ndarray,
    graph_local: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Candidate repair can only update a local sparse region.
    It succeeds for repairable transitions but is insufficient
    under broad Reset-type reconfiguration.
    """
    n_nodes = graph_old.shape[0]

    region_size = max(
        8,
        int(REPAIR_REGION_FRACTION * n_nodes),
    )

    region = select_connected_region(
        graph_old,
        region_size=region_size,
        rng=rng,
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

    repaired[support] = graph_local[support]

    repaired = np.maximum(repaired, 0.0)

    np.fill_diagonal(repaired, np.maximum(
        np.diag(repaired),
        0.05,
    ))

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
        region_size=region_size,
        rng=rng,
    )

    state = np.zeros(n_nodes, dtype=np.float64)

    sign = float(rng.choice([-1.0, 1.0]))

    state[region] = sign * amplitude * (
        0.6
        + 0.4 * rng.random(len(region))
    )

    return state


def make_episode(
    regime: str,
    anchor: int,
    residual: np.ndarray,
    innovation: np.ndarray,
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
    graph_old: np.ndarray,
    graph_local: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    rng: np.random.Generator,
    enforce_oracle_acceptance: bool = True,
) -> dict | None:
    """
    Semi-real episode:

    - Real residual traffic is used as background.
    - A controlled latent relation process is added.
    - R/P/Z candidates differ only in relation memory and
      history/local state quality.
    """
    n_nodes = residual.shape[1]

    if regime == "retrieve":
        graph_true = graph_old.copy()
        graph_repair = candidate_repair_graph(
            graph_old=graph_old,
            graph_local=graph_local,
            edge_target=edge_target,
            edge_source=edge_source,
            rng=rng,
        )

    elif regime == "repair":
        graph_true, _ = sparse_lowrank_repair(
            graph_old=graph_old,
            edge_target=edge_target,
            edge_source=edge_source,
            rng=rng,
        )

        # Repair has access to evidence-consistent local relation.
        graph_local = graph_true.copy()
        graph_repair = graph_true.copy()

    elif regime == "reset":
        graph_true = broad_reset_reconfiguration(
            graph_old=graph_old,
            graph_local=graph_local,
            edge_target=edge_target,
            edge_source=edge_source,
            rng=rng,
        )

        graph_local = graph_true.copy()

        graph_repair = candidate_repair_graph(
            graph_old=graph_old,
            graph_local=graph_local,
            edge_target=edge_target,
            edge_source=edge_source,
            rng=rng,
        )

    else:
        raise ValueError(regime)

    residual_scale = np.median(
        np.std(
            residual[
                max(0, anchor - 7 * 288):anchor
            ],
            axis=0,
        )
    )

    amplitude = max(
        LATENT_SCALE * residual_scale,
        0.5,
    )

    state_initial = make_localized_state(
        graph=graph_old,
        rng=rng,
        amplitude=amplitude,
    )

    # Historical evidence follows old memory.
    latent_history = rollout(
        state0=state_initial,
        graph=graph_old,
        steps=HISTORY_STEPS,
        rng=rng,
        process_noise=PROCESS_NOISE_SCALE,
    )

    state_local_start = latent_history[-1]

    # Local evidence reflects true current relation.
    latent_local = rollout(
        state0=state_local_start,
        graph=graph_true,
        steps=LOCAL_STEPS,
        rng=rng,
        process_noise=PROCESS_NOISE_SCALE,
    )

    state_now = latent_local[-1]

    latent_future = rollout(
        state0=state_now,
        graph=graph_true,
        steps=HORIZON_STEPS,
        rng=rng,
        process_noise=PROCESS_NOISE_SCALE,
    )

    # Candidate state estimates encode memory availability:
    # R has the richest historical estimate, Z has only a local
    # estimate, and P inherits history but has repair uncertainty.
    if regime == "retrieve":
        state_r = state_now + rng.normal(
            0.0,
            HISTORICAL_STATE_NOISE,
            n_nodes,
        )

        state_p = state_now + rng.normal(
            0.0,
            REPAIR_STATE_NOISE,
            n_nodes,
        )

        state_z = state_now + rng.normal(
            0.0,
            LOCAL_STATE_NOISE,
            n_nodes,
        )

    elif regime == "repair":
        state_r = state_now + rng.normal(
            0.0,
            HISTORICAL_STATE_NOISE,
            n_nodes,
        )

        state_p = state_now + rng.normal(
            0.0,
            REPAIR_STATE_NOISE,
            n_nodes,
        )

        state_z = state_now + rng.normal(
            0.0,
            LOCAL_STATE_NOISE,
            n_nodes,
        )

    else:
        structural_bias = (
            graph_old - graph_true
        ) @ state_now

        state_r = (
            state_now
            + NOVEL_HISTORICAL_BIAS * structural_bias
            + rng.normal(
                0.0,
                HISTORICAL_STATE_NOISE,
                n_nodes,
            )
        )

        state_p = (
            state_now
            + NOVEL_REPAIR_BIAS * structural_bias
            + rng.normal(
                0.0,
                REPAIR_STATE_NOISE,
                n_nodes,
            )
        )

        state_z = state_now + rng.normal(
            0.0,
            HISTORICAL_STATE_NOISE,
            n_nodes,
        )

    forecast_r = rollout(
        state0=state_r,
        graph=graph_old,
        steps=HORIZON_STEPS,
        rng=rng,
        process_noise=0.0,
    )

    forecast_p = rollout(
        state0=state_p,
        graph=graph_repair,
        steps=HORIZON_STEPS,
        rng=rng,
        process_noise=0.0,
    )

    forecast_z = rollout(
        state0=state_z,
        graph=graph_local,
        steps=HORIZON_STEPS,
        rng=rng,
        process_noise=0.0,
    )

    # Real residual traffic remains a nuisance/background component.
    # Future background is used only to construct the observed target,
    # never to construct candidate forecasts.
    background_history = residual[
        anchor - HISTORY_STEPS:anchor
    ]

    background_local = residual[
        anchor - LOCAL_STEPS:anchor
    ]

    background_future = residual[
        anchor:anchor + HORIZON_STEPS
    ]

    # Strictly causal persistence forecast for the background term.
    causal_background_forecast = np.repeat(
        background_local[-1][None, :],
        HORIZON_STEPS,
        axis=0,
    )

    observed_history = (
        BACKGROUND_RESIDUAL_WEIGHT * background_history
        + latent_history
    )

    observed_local = (
        BACKGROUND_RESIDUAL_WEIGHT * background_local
        + latent_local
    )

    target_future = (
        BACKGROUND_RESIDUAL_WEIGHT * background_future
        + latent_future
    )

    candidate_r = (
        BACKGROUND_RESIDUAL_WEIGHT * causal_background_forecast
        + forecast_r
    )

    candidate_p = (
        BACKGROUND_RESIDUAL_WEIGHT * causal_background_forecast
        + forecast_p
    )

    candidate_z = (
        BACKGROUND_RESIDUAL_WEIGHT * causal_background_forecast
        + forecast_z
    )

    loss_r = float(
        np.mean(
            np.square(candidate_r - target_future)
        )
    )

    loss_p = float(
        np.mean(
            np.square(candidate_p - target_future)
        )
    )

    loss_z = float(
        np.mean(
            np.square(candidate_z - target_future)
        )
    )

    losses = np.asarray(
        [loss_r, loss_p, loss_z],
        dtype=np.float64,
    )

    actions = np.asarray(
        ["retrieve", "repair", "reset"],
        dtype=object,
    )

    order = np.argsort(losses)

    oracle_action = str(actions[order[0]])

    margin = float(
        losses[order[1]]
        - losses[order[0]]
    )

    # Benchmark construction requires clean intended-regime/oracle
    # agreement and a non-negligible oracle margin. Paired mechanism
    # stress tests explicitly disable this filter so oracle transitions
    # can emerge naturally as a function of intervention strength.
    if enforce_oracle_acceptance:
        if oracle_action != regime:
            return None

        if margin < MIN_RELATIVE_MARGIN:
            return None

    diag_old, edge_old = offdiag_edge_representation(
        graph_old,
        edge_target,
        edge_source,
    )

    diag_local, edge_local = offdiag_edge_representation(
        graph_local,
        edge_target,
        edge_source,
    )

    diag_repair, edge_repair = offdiag_edge_representation(
        graph_repair,
        edge_target,
        edge_source,
    )

    diag_true, edge_true = offdiag_edge_representation(
        graph_true,
        edge_target,
        edge_source,
    )

    return {
        "anchor_index": anchor,
        "timestamp_ns": int(
            timestamps[anchor].value
        ),
        "intended_regime": regime,
        "oracle_action": oracle_action,
        "loss_retrieve": loss_r,
        "loss_repair": loss_p,
        "loss_reset": loss_z,
        "oracle_margin": margin,
        "history_context": observed_history.astype(
            np.float32
        ),
        "local_context": observed_local.astype(
            np.float32
        ),
        "innovation_context": innovation[
            anchor - LOCAL_STEPS:anchor
        ].astype(np.float32),
        "future_target_residual": target_future.astype(
            np.float32
        ),
        "old_diag": diag_old,
        "old_edges": edge_old,
        "repair_diag": diag_repair,
        "repair_edges": edge_repair,
        "local_diag": diag_local,
        "local_edges": edge_local,
        "true_diag": diag_true,
        "true_edges": edge_true,
    }


def build_partition(
    split_name: str,
    anchors: np.ndarray,
    residual: np.ndarray,
    innovation: np.ndarray,
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
    snapshots: dict[int, np.ndarray],
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    rng: np.random.Generator,
) -> list[dict]:
    required = (
        EPISODES_PER_SPLIT_PER_REGIME
        * len(REGIMES)
    )

    output: list[dict] = []

    attempts = 0
    max_attempts = required * MAX_ATTEMPTS_PER_EPISODE

    pointer = 0

    while len(output) < required and attempts < max_attempts:
        regime = REGIMES[
            len(output) % len(REGIMES)
        ]

        anchor = int(
            anchors[pointer % len(anchors)]
        )

        pointer += 1
        attempts += 1

        old_time = anchor - LOCAL_STEPS - 1
        local_time = anchor - 1

        episode = make_episode(
            regime=regime,
            anchor=anchor,
            residual=residual,
            innovation=innovation,
            values=values,
            timestamps=timestamps,
            graph_old=snapshots[old_time].astype(
                np.float64
            ),
            graph_local=snapshots[local_time].astype(
                np.float64
            ),
            edge_target=edge_target,
            edge_source=edge_source,
            rng=rng,
        )

        if episode is None:
            continue

        episode["split"] = split_name
        output.append(episode)

    if len(output) < required:
        raise RuntimeError(
            f"{split_name}: generated {len(output)} / "
            f"{required} valid episodes after {attempts} attempts."
        )

    return output


def stack_field(
    episodes: list[dict],
    field: str,
) -> np.ndarray:
    return np.stack(
        [episode[field] for episode in episodes],
        axis=0,
    )


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    for path in [
        BASE_SCRIPT,
        CONTRACT_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    base = load_base_module()

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    values = contract["values"].astype(
        np.float64
    )

    timestamps = pd.to_datetime(
        contract["timestamps"].astype(np.int64)
    )

    static_adjacency = contract[
        "static_adjacency"
    ].astype(np.float64)

    train_end = int(
        metadata["split_boundaries"]["train_end"]
    )

    print(
        "\n===== TRAFFIC SEMI-REAL TQ-R3 BELIEF BENCHMARK ====="
    )
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print("Source: METR-LA train interval only")
    print(
        "Mechanisms: recurrent Retrieve / "
        "structured Repair / broad Reset."
    )

    baseline, prior_weekly_count = (
        base.causal_weekly_baseline(
            values=values,
            timestamps=timestamps,
        )
    )

    residual = values - baseline

    fast = base.causal_ema(
        values=residual,
        span=6,
    )

    slow = base.causal_ema(
        values=residual,
        span=48,
    )

    innovation = fast - slow

    (
        static_relation,
        road_support,
        edge_target,
        edge_source,
    ) = base.build_static_relation(
        static_adjacency=static_adjacency
    )

    first_anchor = max(
        HISTORY_STEPS + LOCAL_STEPS + 1,
        base.OLDER_HISTORY_STEPS
        + LOCAL_STEPS
        + base.INPUT_STEPS
        + max(base.LAG_STEPS),
    )

    last_anchor = (
        train_end
        - HORIZON_STEPS
        - 1
    )

    candidate_anchors = np.arange(
        first_anchor,
        last_anchor + 1,
        ANCHOR_STRIDE,
        dtype=np.int64,
    )

    valid_anchors = candidate_anchors[
        (
            prior_weekly_count[candidate_anchors]
            >= base.MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
        & (
            prior_weekly_count[
                candidate_anchors
                + HORIZON_STEPS
            ]
            >= base.MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
    ]

    total_required = (
        EPISODES_PER_SPLIT_PER_REGIME
        * len(REGIMES)
        * len(SPLITS)
    )

    if len(valid_anchors) < total_required:
        raise RuntimeError(
            "Not enough valid chronological anchors for "
            f"disjoint episode construction: "
            f"{len(valid_anchors)} < {total_required}."
        )

    split_anchor_blocks = np.array_split(
        valid_anchors[:total_required],
        len(SPLITS),
    )

    required_snapshot_times = sorted(
        set(
            np.concatenate(
                [
                    valid_anchors - 1,
                    valid_anchors - LOCAL_STEPS - 1,
                ]
            ).tolist()
        )
    )

    print(
        f"Valid chronological anchors: {len(valid_anchors)}"
    )

    print(
        f"Off-diagonal road-supported edges: "
        f"{len(edge_target)}"
    )

    print(
        f"Building {len(required_snapshot_times)} "
        "causal relation snapshots..."
    )

    snapshots = base.build_dynamic_relation_snapshots(
        innovation=innovation,
        static_relation=static_relation,
        edge_target=edge_target,
        edge_source=edge_source,
        snapshot_times=required_snapshot_times,
    )

    all_episodes: list[dict] = []

    for split_index, (
        split_name,
        split_anchors,
    ) in enumerate(
        zip(SPLITS, split_anchor_blocks),
        start=1,
    ):
        rng = np.random.default_rng(
            SEED + 1000 * split_index
        )

        print(
            f"\n[{split_name}] candidate anchors="
            f"{len(split_anchors)}"
        )

        episodes = build_partition(
            split_name=split_name,
            anchors=split_anchors,
            residual=residual,
            innovation=innovation,
            values=values,
            timestamps=timestamps,
            snapshots=snapshots,
            edge_target=edge_target,
            edge_source=edge_source,
            rng=rng,
        )

        all_episodes.extend(episodes)

        summary = (
            pd.DataFrame(
                {
                    "regime": [
                        item["intended_regime"]
                        for item in episodes
                    ],
                    "oracle": [
                        item["oracle_action"]
                        for item in episodes
                    ],
                    "margin": [
                        item["oracle_margin"]
                        for item in episodes
                    ],
                }
            )
            .groupby(["regime", "oracle"])
            .agg(
                n=("margin", "size"),
                mean_margin=("margin", "mean"),
                median_margin=("margin", "median"),
            )
            .reset_index()
        )

        print(summary.round(6).to_string(
            index=False
        ))

    metadata_rows = []

    for index, episode in enumerate(all_episodes):
        metadata_rows.append(
            {
                "episode_id": index,
                "split": episode["split"],
                "anchor_index": episode["anchor_index"],
                "timestamp": pd.to_datetime(
                    episode["timestamp_ns"]
                ),
                "intended_regime": episode[
                    "intended_regime"
                ],
                "oracle_action": episode[
                    "oracle_action"
                ],
                "loss_retrieve": episode[
                    "loss_retrieve"
                ],
                "loss_repair": episode[
                    "loss_repair"
                ],
                "loss_reset": episode[
                    "loss_reset"
                ],
                "oracle_margin": episode[
                    "oracle_margin"
                ],
            }
        )

    episode_table = pd.DataFrame(metadata_rows)

    arrays = {
        "history_context": stack_field(
            all_episodes,
            "history_context",
        ),
        "local_context": stack_field(
            all_episodes,
            "local_context",
        ),
        "innovation_context": stack_field(
            all_episodes,
            "innovation_context",
        ),
        "future_target_residual": stack_field(
            all_episodes,
            "future_target_residual",
        ),
        "old_diag": stack_field(
            all_episodes,
            "old_diag",
        ),
        "old_edges": stack_field(
            all_episodes,
            "old_edges",
        ),
        "repair_diag": stack_field(
            all_episodes,
            "repair_diag",
        ),
        "repair_edges": stack_field(
            all_episodes,
            "repair_edges",
        ),
        "local_diag": stack_field(
            all_episodes,
            "local_diag",
        ),
        "local_edges": stack_field(
            all_episodes,
            "local_edges",
        ),
        "true_diag": stack_field(
            all_episodes,
            "true_diag",
        ),
        "true_edges": stack_field(
            all_episodes,
            "true_edges",
        ),
        "edge_target": edge_target.astype(np.int64),
        "edge_source": edge_source.astype(np.int64),
    }

    np.savez_compressed(
        OUT_DIR / "traffic_semireal_tqr3_episodes.npz",
        **arrays,
    )

    episode_table.to_csv(
        OUT_DIR / "episode_metadata.csv",
        index=False,
    )

    split_summary = (
        episode_table.groupby(
            [
                "split",
                "intended_regime",
                "oracle_action",
            ]
        )
        .agg(
            n=("episode_id", "size"),
            mean_margin=("oracle_margin", "mean"),
            median_margin=("oracle_margin", "median"),
            mean_loss_retrieve=(
                "loss_retrieve",
                "mean",
            ),
            mean_loss_repair=(
                "loss_repair",
                "mean",
            ),
            mean_loss_reset=(
                "loss_reset",
                "mean",
            ),
        )
        .reset_index()
    )

    split_summary.to_csv(
        OUT_DIR / "episode_summary.csv",
        index=False,
    )

    confusion = pd.crosstab(
        episode_table["intended_regime"],
        episode_table["oracle_action"],
    ).reindex(
        index=REGIMES,
        columns=REGIMES,
        fill_value=0,
    )

    confusion.to_csv(
        OUT_DIR / "intended_vs_oracle_confusion.csv"
    )

    protocol = {
        "benchmark": (
            "METR-LA semi-real TQ-R3 belief-state benchmark"
        ),
        "source_data": (
            "Original METR-LA train interval only"
        ),
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "background": (
            "Causal weekly seasonal residual traffic process"
        ),
        "relation_memory": (
            "Road-supported causal lagged innovation relation graph"
        ),
        "retrieve": (
            "Historical relation remains valid; historical state "
            "estimate is most precise."
        ),
        "repair": (
            "Sparse road-supported plus regional low-rank relation "
            "change; historical state retained with correction."
        ),
        "reset": (
            "Broad non-repairable relation reconfiguration; "
            "local relation and local state become necessary."
        ),
        "reward": (
            "Multi-horizon 60-minute trajectory MSE with a strictly "
        "causal persistence forecast for real residual background"
        ),
        "acceptance": {
            "intended_action_must_equal_oracle": True,
            "minimum_oracle_margin": MIN_RELATIVE_MARGIN,
        },
        "episode_counts": {
            split: {
                regime: EPISODES_PER_SPLIT_PER_REGIME
                for regime in REGIMES
            }
            for split in SPLITS
        },
        "claim": (
            "Semi-real controlled benchmark; not a fully natural "
            "traffic deployment result."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== TRAFFIC SEMI-REAL BENCHMARK SUMMARY =====")
    print(
        split_summary
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n===== INTENDED vs MULTI-HORIZON ORACLE ====="
    )
    print(confusion.to_string())

    print("\n===== DATASET SHAPES =====")
    for name, value in arrays.items():
        print(
            f"{name:30s} {tuple(value.shape)} "
            f"{value.dtype}"
        )

    print(
        "\n[OK] Benchmark written to: "
        f"{OUT_DIR}"
    )


if __name__ == "__main__":
    main()
