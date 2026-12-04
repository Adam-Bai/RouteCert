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
    / "eeg_sr31_locality_preserving_operator_audit_v1"
)

SEED = 20270202

RHO = 0.55

# Historical memory must leave spectral room for an intervention.
# OPERATOR_RADIUS is the final admissible bound after Repair/Reset.
BACKGROUND_RADIUS = 0.70
OPERATOR_RADIUS = 0.96

REQUESTED_REPAIR_STRENGTH = 0.36
REQUESTED_RESET_STRENGTH = 0.52

OBSERVATION_NOISE = 0.015
BISECTION_STEPS = 50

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

    raise RuntimeError("Could not find bipolar channels.")


def spectral_radius(matrix: np.ndarray) -> float:
    matrix = 0.5 * (matrix + matrix.T)
    return float(np.max(np.abs(np.linalg.eigvalsh(matrix))))


def stable_background_operator(adjacency: np.ndarray) -> np.ndarray:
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

    operator = (
        RHO * np.eye(adjacency.shape[0])
        + (1.0 - RHO) * normalized
    )

    radius = spectral_radius(operator)

    # Preserve a deliberate intervention margin:
    # rho(M_R) <= BACKGROUND_RADIUS < OPERATOR_RADIUS.
    if radius > BACKGROUND_RADIUS:
        operator *= BACKGROUND_RADIUS / radius

    return 0.5 * (operator + operator.T)


def largest_stable_step(
    operator_old: np.ndarray,
    direction: np.ndarray,
    requested_strength: float,
) -> tuple[float, np.ndarray]:
    """
    Preserve intervention direction exactly. Only reduce its scalar
    amplitude until the final symmetric operator stays stable.
    """
    direction = 0.5 * (direction + direction.T)

    candidate = operator_old + requested_strength * direction

    if spectral_radius(candidate) <= OPERATOR_RADIUS:
        return requested_strength, candidate

    lower = 0.0
    upper = requested_strength

    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (lower + upper)

        trial = operator_old + middle * direction

        if spectral_radius(trial) <= OPERATOR_RADIUS:
            lower = middle
        else:
            upper = middle

    result = operator_old + lower * direction

    return lower, result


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
            f"Expected {expected} windows, found {len(selected)}."
        )

    return selected.mean(axis=0)


def chain_index_map(channels: list[str]) -> dict[str, np.ndarray]:
    output = {}

    for chain, names in DERIVATION_CHAINS.items():
        positions = [
            index
            for index, channel in enumerate(channels)
            if channel in names
        ]

        if len(positions) != len(names):
            raise RuntimeError(
                f"Missing channels in {chain}: {positions}"
            )

        output[chain] = np.asarray(
            positions,
            dtype=np.int64,
        )

    return output


def repair_direction(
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

    vector /= max(np.linalg.norm(vector), 1e-12)

    direction = np.outer(vector, vector)

    return 0.5 * (direction + direction.T)


def broad_reset_direction(
    n_nodes: int,
    chains: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    names = list(chains.keys())
    membership = np.zeros(
        (n_nodes, len(names)),
        dtype=np.float64,
    )

    for column, chain in enumerate(names):
        membership[chains[chain], column] = 1.0

    coupling = rng.normal(
        0.0,
        1.0,
        size=(len(names), len(names)),
    )

    coupling = 0.5 * (coupling + coupling.T)
    np.fill_diagonal(coupling, 0.0)

    direction = membership @ coupling @ membership.T
    direction = 0.5 * (direction + direction.T)

    direction /= max(
        np.linalg.norm(direction, ord="fro"),
        1e-12,
    )

    return direction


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


def best_chain_recovery(
    operator_old: np.ndarray,
    operator_observed: np.ndarray,
    chains: dict[str, np.ndarray],
) -> tuple[str, float, float]:
    delta = operator_observed - operator_old
    total_energy = float(np.square(delta).sum())

    best_chain = None
    best_rank1_energy = -np.inf
    best_local_fraction = 0.0
    best_rank1_fraction = 0.0

    for chain, indices in chains.items():
        local = np.zeros_like(delta)
        local[np.ix_(indices, indices)] = delta[
            np.ix_(indices, indices)
        ]

        singular = np.linalg.svd(
            local,
            compute_uv=False,
        )

        rank1_energy = float(singular[0] ** 2)
        local_energy = float(np.square(local).sum())

        if rank1_energy > best_rank1_energy:
            best_chain = chain
            best_rank1_energy = rank1_energy
            best_local_fraction = (
                local_energy / max(total_energy, 1e-12)
            )
            best_rank1_fraction = (
                rank1_energy / max(total_energy, 1e-12)
            )

    if best_chain is None:
        raise RuntimeError("No recovery chain.")

    return (
        str(best_chain),
        float(best_local_fraction),
        float(best_rank1_fraction),
    )


def best_single_chain_rank1_fraction(
    delta: np.ndarray,
    chains: dict[str, np.ndarray],
) -> float:
    total_energy = float(np.square(delta).sum())
    best = 0.0

    for indices in chains.values():
        local = np.zeros_like(delta)
        local[np.ix_(indices, indices)] = delta[
            np.ix_(indices, indices)
        ]

        singular = np.linalg.svd(
            local,
            compute_uv=False,
        )

        best = max(
            best,
            float(
                singular[0] ** 2
                / max(total_energy, 1e-12)
            ),
        )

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

    for row_index, (_, row) in enumerate(candidates.iterrows()):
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

        operator_old = stable_background_operator(raw_old)

        chains = chain_index_map(record["channels"])
        names = list(chains.keys())

        rng = np.random.default_rng(SEED + 1009 * row_index)

        true_chain = names[
            int(rng.integers(0, len(names)))
        ]

        direction_repair = repair_direction(
            operator_old.shape[0],
            chains[true_chain],
            rng,
        )

        direction_reset = broad_reset_direction(
            operator_old.shape[0],
            chains,
            rng,
        )

        repair_alpha, operator_repair = largest_stable_step(
            operator_old,
            direction_repair,
            REQUESTED_REPAIR_STRENGTH,
        )

        reset_alpha, operator_reset = largest_stable_step(
            operator_old,
            direction_reset,
            REQUESTED_RESET_STRENGTH,
        )

        repair_delta = operator_repair - operator_old
        reset_delta = operator_reset - operator_old

        repair_observed = operator_repair + symmetric_noise(
            operator_old.shape[0],
            rng,
        )

        recovered_chain, recovered_local, recovered_rank1 = (
            best_chain_recovery(
                operator_old,
                repair_observed,
                chains,
            )
        )

        repair_total = float(np.square(repair_delta).sum())

        local_repair = np.zeros_like(repair_delta)
        indices = chains[true_chain]

        local_repair[np.ix_(indices, indices)] = repair_delta[
            np.ix_(indices, indices)
        ]

        local_fraction = float(
            np.square(local_repair).sum()
            / max(repair_total, 1e-12)
        )

        singular = np.linalg.svd(
            local_repair,
            compute_uv=False,
        )

        rank1_fraction = float(
            singular[0] ** 2
            / max(repair_total, 1e-12)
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
                "repair_alpha": repair_alpha,
                "reset_alpha": reset_alpha,
                "repair_alpha_fraction": (
                    repair_alpha
                    / REQUESTED_REPAIR_STRENGTH
                ),
                "reset_alpha_fraction": (
                    reset_alpha
                    / REQUESTED_RESET_STRENGTH
                ),
                "repair_local_energy_fraction": local_fraction,
                "repair_rank1_energy_fraction": rank1_fraction,
                "recovered_local_energy_fraction": recovered_local,
                "recovered_rank1_energy_fraction": recovered_rank1,
                "repair_observation_error_fro": float(
                    np.linalg.norm(
                        repair_observed - operator_repair,
                        ord="fro",
                    )
                ),
                "repair_signal_fro": float(
                    np.linalg.norm(
                        repair_delta,
                        ord="fro",
                    )
                ),
                "repair_radius": spectral_radius(
                    operator_repair
                ),
                "reset_radius": spectral_radius(
                    operator_reset
                ),
                "reset_best_single_chain_rank1_explainability": (
                    best_single_chain_rank1_fraction(
                        reset_delta,
                        chains,
                    )
                ),
            }
        )

    table = pd.DataFrame(rows)

    summary = pd.DataFrame(
        [
            {
                "n_chunks": int(len(table)),
                "background_radius_target": BACKGROUND_RADIUS,
                "final_operator_radius_limit": OPERATOR_RADIUS,
                "chain_recovery_rate": float(
                    table["chain_recovered"].mean()
                ),
                "mean_repair_alpha_fraction": float(
                    table["repair_alpha_fraction"].mean()
                ),
                "min_repair_alpha_fraction": float(
                    table["repair_alpha_fraction"].min()
                ),
                "mean_reset_alpha_fraction": float(
                    table["reset_alpha_fraction"].mean()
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
                "mean_observation_signal_ratio": float(
                    (
                        table["repair_observation_error_fro"]
                        / np.maximum(
                            table["repair_signal_fro"],
                            1e-12,
                        )
                    ).mean()
                ),
                "max_repair_radius": float(
                    table["repair_radius"].max()
                ),
                "max_reset_radius": float(
                    table["reset_radius"].max()
                ),
            }
        ]
    )

    checks = {
        "chain_recovery_rate_ge_0_80": bool(
            summary["chain_recovery_rate"].iloc[0] >= 0.80
        ),
        "repair_local_energy_ge_0_95": bool(
            summary[
                "mean_repair_local_energy_fraction"
            ].iloc[0]
            >= 0.95
        ),
        "repair_rank1_energy_ge_0_95": bool(
            summary[
                "mean_repair_rank1_energy_fraction"
            ].iloc[0]
            >= 0.95
        ),
        "reset_not_single_chain_explainable": bool(
            summary[
                "mean_reset_single_chain_rank1_explainability"
            ].iloc[0]
            <= 0.35
        ),
        "observation_error_lower_than_signal": bool(
            summary[
                "mean_observation_signal_ratio"
            ].iloc[0]
            < 1.0
        ),
        "stable_operator_bounds": bool(
            summary["max_repair_radius"].iloc[0]
            <= OPERATOR_RADIUS + 1e-8
            and summary["max_reset_radius"].iloc[0]
            <= OPERATOR_RADIUS + 1e-8
        ),
        "repair_strength_not_collapsed": bool(
            summary[
                "min_repair_alpha_fraction"
            ].iloc[0]
            >= 0.20
        ),
        "background_has_intervention_slack": bool(
            BACKGROUND_RADIUS < OPERATOR_RADIUS
        ),
    }

    checks["sr31_operator_mechanism_admissible"] = bool(
        all(checks.values())
    )

    table.to_csv(
        OUT_DIR / "sr31_operator_integrity_per_chunk.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "sr31_operator_integrity_summary.csv",
        index=False,
    )

    (
        OUT_DIR / "sr31_operator_integrity_decision.json"
    ).write_text(
        json.dumps(checks, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-SR3.1 OPERATOR INTEGRITY SUMMARY =====")
    print(summary.round(6).to_string(index=False))

    print("\n===== EEG-SR3.1 OPERATOR INTEGRITY DECISION =====")
    print(json.dumps(checks, indent=2))

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
