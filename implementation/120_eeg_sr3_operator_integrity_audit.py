from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_PATH = (
    ROOT
    / "results"
    / "eeg_a_trainonly_memory_candidates_v1"
    / "eeg_a_trainonly_candidates.csv"
)

CACHE_ROOT = (
    ROOT
    / "processed"
    / "core18_graph_v2_bridge"
)

OUT_DIR = (
    ROOT
    / "results"
    / "eeg_sr3_operator_integrity_audit_v1"
)

SEED = 20270128

RHO = 0.55
OPERATOR_RADIUS = 0.96

REPAIR_STRENGTH = 0.36
RESET_STRENGTH = 0.52
OBSERVATION_NOISE = 0.015

DERIVATION_CHAINS = {
    "left_anterior_chain": [
        "FP1-F7",
        "FP1-F3",
        "F3-C3",
        "F7-T7",
    ],
    "left_posterior_chain": [
        "T7-P7",
        "P7-O1",
        "C3-P3",
        "P3-O1",
    ],
    "right_anterior_chain": [
        "FP2-F8",
        "FP2-F4",
        "F4-C4",
        "F8-T8",
    ],
    "right_posterior_chain": [
        "T8-P8",
        "P8-O2",
        "C4-P4",
        "P4-O2",
    ],
    "midline_chain": [
        "FZ-CZ",
        "CZ-PZ",
    ],
}


def cache_path(patient: str, recording: str) -> Path:
    return (
        CACHE_ROOT
        / patient
        / f"{Path(recording).stem}.npz"
    )


def normalize_name(value: str) -> str:
    value = str(value).upper().strip()
    value = value.replace("EEG ", "")
    value = value.replace("EEG-", "")
    value = value.replace("EEG_", "")
    value = value.replace("-REF", "")
    value = value.replace("-LE", "")
    value = value.replace(" ", "")
    return value


def find_channels(metadata: dict) -> list[str]:
    for key in [
        "channels",
        "channel_names",
        "selected_channels",
        "core_channels",
        "electrodes",
    ]:
        value = metadata.get(key)

        if isinstance(value, list) and len(value) > 0:
            return [normalize_name(item) for item in value]

    raise RuntimeError("No bipolar channel list in metadata.")


def stable_operator(adjacency: np.ndarray) -> np.ndarray:
    adjacency = np.asarray(adjacency, dtype=np.float64)
    adjacency = 0.5 * (adjacency + adjacency.T)
    adjacency = np.clip(adjacency, 0.0, None)

    np.fill_diagonal(adjacency, 0.0)

    degree = adjacency.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-8))

    normalized = (
        inv_sqrt[:, None]
        * adjacency
        * inv_sqrt[None, :]
    )

    n_nodes = adjacency.shape[0]

    operator = (
        RHO * np.eye(n_nodes)
        + (1.0 - RHO) * normalized
    )

    return enforce_radius(operator)


def enforce_radius(matrix: np.ndarray) -> np.ndarray:
    matrix = 0.5 * (matrix + matrix.T)

    radius = float(
        np.max(
            np.abs(
                np.linalg.eigvalsh(matrix)
            )
        )
    )

    if radius <= OPERATOR_RADIUS:
        return matrix

    return matrix * (OPERATOR_RADIUS / radius)


def average_graph(
    adjacency: np.ndarray,
    window_index: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    mask = (
        (window_index >= int(start))
        & (window_index <= int(end))
    )

    selected = adjacency[mask]

    expected = int(end) - int(start) + 1

    if len(selected) != expected:
        raise RuntimeError(
            f"Expected {expected} windows; got {len(selected)}."
        )

    return selected.mean(axis=0)


def chain_indices(channels: list[str]) -> dict[str, np.ndarray]:
    output = {}

    for chain, names in DERIVATION_CHAINS.items():
        indices = [
            index
            for index, channel in enumerate(channels)
            if channel in names
        ]

        if len(indices) != len(names):
            raise RuntimeError(
                f"Channel mismatch in {chain}: {indices}"
            )

        output[chain] = np.asarray(
            indices,
            dtype=np.int64,
        )

    return output


def localized_rank1_delta(
    n_nodes: int,
    indices: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    vector = np.zeros(n_nodes, dtype=np.float64)

    vector[indices] = rng.normal(
        1.0,
        0.12,
        size=len(indices),
    )

    vector /= max(
        np.linalg.norm(vector),
        1e-12,
    )

    delta = REPAIR_STRENGTH * np.outer(
        vector,
        vector,
    )

    return 0.5 * (delta + delta.T)


def broad_cross_chain_delta(
    n_nodes: int,
    chains: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    names = list(chains.keys())
    n_chains = len(names)

    membership = np.zeros(
        (n_nodes, n_chains),
        dtype=np.float64,
    )

    for column, chain in enumerate(names):
        membership[chains[chain], column] = 1.0

    coupling = rng.normal(
        0.0,
        1.0,
        size=(n_chains, n_chains),
    )

    coupling = 0.5 * (coupling + coupling.T)
    np.fill_diagonal(coupling, 0.0)

    delta = membership @ coupling @ membership.T
    delta = 0.5 * (delta + delta.T)

    delta /= max(
        np.linalg.norm(delta, ord="fro"),
        1e-12,
    )

    return RESET_STRENGTH * delta


def symmetric_noise(
    n_nodes: int,
    rng: np.random.Generator,
) -> np.ndarray:
    noise = rng.normal(
        0.0,
        OBSERVATION_NOISE,
        size=(n_nodes, n_nodes),
    )

    return 0.5 * (noise + noise.T)


def recover_best_chain_rank1(
    operator_old: np.ndarray,
    operator_obs: np.ndarray,
    chains: dict[str, np.ndarray],
) -> tuple[str, np.ndarray, dict]:
    delta = operator_obs - operator_old

    total_energy = float(
        np.square(delta).sum()
    )

    best = None

    for chain, indices in chains.items():
        local = np.zeros_like(delta)
        local[np.ix_(indices, indices)] = delta[
            np.ix_(indices, indices)
        ]

        u, singular, vt = np.linalg.svd(
            local,
            full_matrices=False,
        )

        rank1 = singular[0] * np.outer(
            u[:, 0],
            vt[0],
        )

        local_energy = float(np.square(local).sum())
        rank1_energy = float(np.square(rank1).sum())

        record = {
            "chain": chain,
            "rank1": rank1,
            "local_energy_fraction": (
                local_energy / max(total_energy, 1e-12)
            ),
            "rank1_energy_fraction": (
                rank1_energy / max(total_energy, 1e-12)
            ),
            "rank1_energy": rank1_energy,
        }

        if best is None or (
            record["rank1_energy"] > best["rank1_energy"]
        ):
            best = record

    if best is None:
        raise RuntimeError("No chain recovered.")

    return (
        str(best["chain"]),
        best["rank1"],
        {
            "recovered_chain_local_energy_fraction": (
                best["local_energy_fraction"]
            ),
            "recovered_chain_rank1_energy_fraction": (
                best["rank1_energy_fraction"]
            ),
        },
    )


def rank1_explainability(
    target_delta: np.ndarray,
    chains: dict[str, np.ndarray],
) -> float:
    total = float(np.square(target_delta).sum())
    best = 0.0

    for indices in chains.values():
        local = np.zeros_like(target_delta)
        local[np.ix_(indices, indices)] = target_delta[
            np.ix_(indices, indices)
        ]

        singular = np.linalg.svd(
            local,
            compute_uv=False,
        )

        value = float(
            singular[0] ** 2 / max(total, 1e-12)
        )

        best = max(best, value)

    return best


def load_recording(patient: str, recording: str) -> dict:
    path = cache_path(patient, recording)

    archive = np.load(path, allow_pickle=False)

    metadata = json.loads(
        str(archive["metadata_json"].item())
    )

    return {
        "A": archive["A"].astype(np.float64),
        "window_index": archive["window_index"].astype(
            np.int64
        ),
        "channels": find_channels(metadata),
    }


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(OUT_DIR)

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    candidates = pd.read_csv(CANDIDATE_PATH)

    cache = {}
    rows = []

    for row_index, (_, row) in enumerate(
        candidates.iterrows()
    ):
        key = (
            str(row["patient"]),
            str(row["recording"]),
        )

        if key not in cache:
            cache[key] = load_recording(*key)

        record = cache[key]

        raw_old = average_graph(
            record["A"],
            record["window_index"],
            row["old_start_window_index"],
            row["old_end_window_index"],
        )

        operator_old = stable_operator(raw_old)

        chains = chain_indices(record["channels"])
        chain_names = list(chains.keys())

        rng = np.random.default_rng(
            SEED + 1009 * row_index
        )

        true_chain = chain_names[
            int(rng.integers(0, len(chain_names)))
        ]

        repair_delta = localized_rank1_delta(
            n_nodes=operator_old.shape[0],
            indices=chains[true_chain],
            rng=rng,
        )

        reset_delta = broad_cross_chain_delta(
            n_nodes=operator_old.shape[0],
            chains=chains,
            rng=rng,
        )

        operator_repair_true = enforce_radius(
            operator_old + repair_delta
        )

        operator_reset_true = enforce_radius(
            operator_old + reset_delta
        )

        operator_repair_obs = enforce_radius(
            operator_repair_true
            + symmetric_noise(
                operator_old.shape[0],
                rng,
            )
        )

        recovered_chain, recovered_rank1, recovery = (
            recover_best_chain_rank1(
                operator_old,
                operator_repair_obs,
                chains,
            )
        )

        repair_true_delta = (
            operator_repair_true - operator_old
        )

        reset_true_delta = (
            operator_reset_true - operator_old
        )

        repair_total_energy = float(
            np.square(repair_true_delta).sum()
        )

        repair_local = np.zeros_like(repair_true_delta)
        repair_local[
            np.ix_(
                chains[true_chain],
                chains[true_chain],
            )
        ] = repair_true_delta[
            np.ix_(
                chains[true_chain],
                chains[true_chain],
            )
        ]

        repair_local_energy_fraction = float(
            np.square(repair_local).sum()
            / max(repair_total_energy, 1e-12)
        )

        repair_rank1 = np.linalg.svd(
            repair_local,
            compute_uv=False,
        )[0] ** 2

        repair_rank1_energy_fraction = float(
            repair_rank1
            / max(repair_total_energy, 1e-12)
        )

        rows.append(
            {
                "chunk_id": row["chunk_id"],
                "patient": row["patient"],
                "recording": row["recording"],
                "role": row["role"],
                "true_repair_chain": true_chain,
                "recovered_repair_chain": recovered_chain,
                "chain_recovered": (
                    recovered_chain == true_chain
                ),
                "repair_local_energy_fraction": (
                    repair_local_energy_fraction
                ),
                "repair_rank1_energy_fraction": (
                    repair_rank1_energy_fraction
                ),
                "recovered_local_energy_fraction": (
                    recovery[
                        "recovered_chain_local_energy_fraction"
                    ]
                ),
                "recovered_rank1_energy_fraction": (
                    recovery[
                        "recovered_chain_rank1_energy_fraction"
                    ]
                ),
                "repair_observation_error_fro": float(
                    np.linalg.norm(
                        operator_repair_obs
                        - operator_repair_true,
                        ord="fro",
                    )
                ),
                "repair_true_delta_fro": float(
                    np.linalg.norm(
                        repair_true_delta,
                        ord="fro",
                    )
                ),
                "reset_true_delta_fro": float(
                    np.linalg.norm(
                        reset_true_delta,
                        ord="fro",
                    )
                ),
                "reset_best_single_chain_rank1_explainability": (
                    rank1_explainability(
                        reset_true_delta,
                        chains,
                    )
                ),
                "repair_operator_radius": float(
                    np.max(
                        np.abs(
                            np.linalg.eigvalsh(
                                operator_repair_true
                            )
                        )
                    )
                ),
                "reset_operator_radius": float(
                    np.max(
                        np.abs(
                            np.linalg.eigvalsh(
                                operator_reset_true
                            )
                        )
                    )
                ),
            }
        )

    table = pd.DataFrame(rows)

    summary = pd.DataFrame(
        [
            {
                "n_chunks": int(len(table)),
                "chain_recovery_rate": float(
                    table["chain_recovered"].mean()
                ),
                "mean_repair_local_energy_fraction": float(
                    table[
                        "repair_local_energy_fraction"
                    ].mean()
                ),
                "mean_repair_rank1_energy_fraction": float(
                    table[
                        "repair_rank1_energy_fraction"
                    ].mean()
                ),
                "mean_recovered_local_energy_fraction": float(
                    table[
                        "recovered_local_energy_fraction"
                    ].mean()
                ),
                "mean_recovered_rank1_energy_fraction": float(
                    table[
                        "recovered_rank1_energy_fraction"
                    ].mean()
                ),
                "mean_reset_single_chain_rank1_explainability": (
                    float(
                        table[
                            "reset_best_single_chain_rank1_explainability"
                        ].mean()
                    )
                ),
                "mean_repair_observation_to_signal_ratio": float(
                    (
                        table[
                            "repair_observation_error_fro"
                        ]
                        / np.maximum(
                            table[
                                "repair_true_delta_fro"
                            ],
                            1e-12,
                        )
                    ).mean()
                ),
            }
        ]
    )

    checks = {
        "chain_recovery_rate_ge_0_80": bool(
            summary["chain_recovery_rate"].iloc[0] >= 0.80
        ),
        "repair_local_energy_ge_0_80": bool(
            summary[
                "mean_repair_local_energy_fraction"
            ].iloc[0]
            >= 0.80
        ),
        "repair_rank1_energy_ge_0_80": bool(
            summary[
                "mean_repair_rank1_energy_fraction"
            ].iloc[0]
            >= 0.80
        ),
        "reset_not_single_chain_explainable": bool(
            summary[
                "mean_reset_single_chain_rank1_explainability"
            ].iloc[0]
            <= 0.35
        ),
        "observation_error_lower_than_signal": bool(
            summary[
                "mean_repair_observation_to_signal_ratio"
            ].iloc[0]
            < 1.0
        ),
    }

    checks["sr3_operator_mechanism_admissible"] = bool(
        all(checks.values())
    )

    table.to_csv(
        OUT_DIR / "sr3_operator_integrity_per_chunk.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "sr3_operator_integrity_summary.csv",
        index=False,
    )

    (
        OUT_DIR / "sr3_operator_integrity_decision.json"
    ).write_text(
        json.dumps(checks, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-SR3 OPERATOR INTEGRITY SUMMARY =====")
    print(summary.round(6).to_string(index=False))

    print("\n===== EEG-SR3 OPERATOR INTEGRITY DECISION =====")
    print(json.dumps(checks, indent=2))

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
