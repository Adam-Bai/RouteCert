from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

CHANNEL_SCHEMA_PATH = ROOT / "config" / "chbmit_core18_schema.json"
OUT_PATH = ROOT / "config" / "core18_identity_anchored_transport.json"


def parse_endpoints(channel: str) -> tuple[str, str]:
    parts = channel.strip().upper().split("-")

    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid bipolar channel: {channel}")

    return parts[0], parts[1]


def shortest_path_distances(adjacency: np.ndarray) -> np.ndarray:
    n_nodes = adjacency.shape[0]

    distances = np.full((n_nodes, n_nodes), np.inf, dtype=np.float32)

    for source in range(n_nodes):
        distances[source, source] = 0.0

        queue: deque[int] = deque([source])

        while queue:
            current = queue.popleft()

            neighbors = np.flatnonzero(adjacency[current])

            for neighbor in neighbors:
                if np.isinf(distances[source, neighbor]):
                    distances[source, neighbor] = (
                        distances[source, current] + 1.0
                    )
                    queue.append(int(neighbor))

    return distances


def main() -> None:
    if not CHANNEL_SCHEMA_PATH.exists():
        raise FileNotFoundError(
            f"Missing Core18 schema: {CHANNEL_SCHEMA_PATH}"
        )

    channel_schema = json.loads(
        CHANNEL_SCHEMA_PATH.read_text(encoding="utf-8")
    )

    channels = channel_schema["channels"]
    n_nodes = len(channels)

    endpoints = [parse_endpoints(channel) for channel in channels]

    # Bipolar line graph:
    # Two channels are local candidates if they share one physical electrode.
    local_adjacency = np.zeros((n_nodes, n_nodes), dtype=np.int8)

    for i in range(n_nodes):
        local_adjacency[i, i] = 1

        endpoint_set_i = set(endpoints[i])

        for j in range(i + 1, n_nodes):
            endpoint_set_j = set(endpoints[j])

            if endpoint_set_i.intersection(endpoint_set_j):
                local_adjacency[i, j] = 1
                local_adjacency[j, i] = 1

    graph_distance = shortest_path_distances(
        local_adjacency - np.eye(n_nodes, dtype=np.int8)
    )

    candidate_indices: dict[str, list[int]] = {}
    candidate_channels: dict[str, list[str]] = {}
    row_support_sizes: dict[str, int] = {}

    for i, channel in enumerate(channels):
        candidates = np.flatnonzero(local_adjacency[i]).astype(int).tolist()

        candidate_indices[str(i)] = candidates
        candidate_channels[channel] = [channels[j] for j in candidates]
        row_support_sizes[channel] = len(candidates)

    # Spatial transport cost:
    # self = 0, direct local neighbor = 1, all unsupported nodes = +inf.
    support_cost = np.full(
        (n_nodes, n_nodes),
        np.inf,
        dtype=np.float32,
    )

    for i in range(n_nodes):
        for j in np.flatnonzero(local_adjacency[i]):
            support_cost[i, j] = graph_distance[i, j]

    transport_schema = {
        "schema_name": (
            "Core18 identity-anchored local transport support"
        ),
        "description": (
            "Transport maps current bipolar-channel evidence only to "
            "itself or channels sharing a physical electrode endpoint. "
            "This prevents arbitrary EEG-channel permutation while "
            "allowing limited local redistribution of relational evidence."
        ),
        "n_nodes": n_nodes,
        "channels": channels,
        "channel_endpoints": {
            channel: list(endpoint)
            for channel, endpoint in zip(channels, endpoints)
        },
        "candidate_rule": (
            "self plus direct bipolar channels sharing at least one "
            "physical electrode endpoint"
        ),
        "candidate_indices": candidate_indices,
        "candidate_channels": candidate_channels,
        "row_support_sizes": row_support_sizes,
        "local_support_matrix": local_adjacency.tolist(),
        "local_transport_cost": support_cost.tolist(),
        "initial_hyperparameters": {
            "identity_bias_kappa": 3.0,
            "local_cost_weight_lambda": 1.0,
            "attention_temperature_tau": 0.5,
            "row_stochastic": True,
            "max_candidate_hops": 1,
        },
        "future_transport_form": (
            "P_t[i,j] proportional to exp("
            "score_t[i,j]/tau "
            "- lambda*cost[i,j] "
            "+ kappa*1[i=j]) "
            "on admissible candidates only"
        ),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUT_PATH.write_text(
        json.dumps(
            transport_schema,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n===== CORE18 IDENTITY-ANCHORED TRANSPORT =====")
    print(f"Nodes: {n_nodes}")
    print(
        "Candidate support rule: self + channels sharing "
        "one bipolar endpoint."
    )

    print("\n===== LOCAL CANDIDATES =====")

    for index, channel in enumerate(channels):
        candidates = candidate_channels[channel]

        print(
            f"{index:02d}. {channel:<8s} "
            f"({len(candidates)} candidates): "
            + ", ".join(candidates)
        )

    support_sizes = np.asarray(
        list(row_support_sizes.values()),
        dtype=np.float32,
    )

    print("\n===== SUPPORT SIZE SUMMARY =====")
    print(f"min candidates/row:  {int(support_sizes.min())}")
    print(f"mean candidates/row: {support_sizes.mean():.2f}")
    print(f"max candidates/row:  {int(support_sizes.max())}")

    print(f"\n[OK] Saved transport schema: {OUT_PATH}")


if __name__ == "__main__":
    main()
