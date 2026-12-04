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
    / "eeg_sr2_chain_rpz_feasibility_v1"
)

SEED = 20270120

# Real EEG feature background remains visible in every episode.
BACKGROUND_WEIGHT = 0.20
LATENT_SCALE = 0.65

# Candidate state quality: historical memory is best when valid,
# repair has some correction uncertainty, reset relies on local evidence.
HISTORICAL_STATE_NOISE = 0.025
REPAIR_STATE_NOISE = 0.040
LOCAL_STATE_NOISE = 0.055

# Controlled relation-mechanism magnitudes.
REPAIR_CHAIN_STRENGTH = 1.00
RESET_CROSS_CHAIN_STRENGTH = 1.15
LOCAL_GRAPH_OBSERVATION_NOISE = 0.015

MIN_ORACLE_MARGIN = 0.004
MAX_ATTEMPTS_PER_CHUNK = 80

ACTIONS = ["retrieve", "repair", "reset"]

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


def normalize_name(name: str) -> str:
    value = str(name).upper().strip()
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

    raise RuntimeError(
        "Could not recover bipolar channel list from metadata_json."
    )


def graph_normalize(graph: np.ndarray) -> np.ndarray:
    graph = np.asarray(graph, dtype=np.float64).copy()
    graph = 0.5 * (graph + graph.T)
    graph = np.clip(graph, 0.0, None)
    np.fill_diagonal(graph, 1.0)

    row_sum = graph.sum(axis=1, keepdims=True)
    return graph / np.maximum(row_sum, 1e-8)


def average_window(
    array: np.ndarray,
    window_index: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    mask = (
        (window_index >= int(start))
        & (window_index <= int(end))
    )

    selected = array[mask]
    expected = int(end) - int(start) + 1

    if len(selected) != expected:
        raise RuntimeError(
            f"Expected {expected} windows in [{start}, {end}], "
            f"found {len(selected)}."
        )

    return selected.astype(np.float64)


def symmetric_noise(
    n_nodes: int,
    scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    noise = rng.normal(
        0.0,
        scale,
        size=(n_nodes, n_nodes),
    )
    noise = 0.5 * (noise + noise.T)
    np.fill_diagonal(noise, 0.0)
    return noise


def chain_index_map(channels: list[str]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}

    for chain, names in DERIVATION_CHAINS.items():
        positions = [
            index
            for index, channel in enumerate(channels)
            if channel in names
        ]

        if len(positions) != len(names):
            missing = sorted(set(names) - {
                channels[index] for index in positions
            })
            raise RuntimeError(
                f"Missing channels for {chain}: {missing}"
            )

        result[chain] = np.asarray(
            positions,
            dtype=np.int64,
        )

    return result


def chain_local_rank1_projection(
    graph_old: np.ndarray,
    graph_observed: np.ndarray,
    chain_indices: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict]:
    delta = graph_observed - graph_old

    best_chain = None
    best_energy = -np.inf
    best_low_rank = None
    best_local_delta = None

    for chain, indices in chain_indices.items():
        local_delta = np.zeros_like(delta)
        local_delta[np.ix_(indices, indices)] = delta[
            np.ix_(indices, indices)
        ]

        u, singular, vt = np.linalg.svd(
            local_delta,
            full_matrices=False,
        )

        rank1 = singular[0] * np.outer(
            u[:, 0],
            vt[0],
        )

        energy = float(
            np.square(local_delta).sum()
        )

        if energy > best_energy:
            best_chain = chain
            best_energy = energy
            best_low_rank = rank1
            best_local_delta = local_delta

    if best_chain is None:
        raise RuntimeError("No chain selected for repair.")

    graph_repair = graph_normalize(
        graph_old + best_low_rank
    )

    total_energy = float(np.square(delta).sum())

    local_energy = float(
        np.square(best_local_delta).sum()
    )

    rank1_energy = float(
        np.square(best_low_rank).sum()
    )

    return graph_repair, {
        "selected_repair_chain": best_chain,
        "repair_chain_energy_fraction": (
            local_energy / max(total_energy, 1e-12)
        ),
        "repair_rank1_energy_fraction": (
            rank1_energy / max(total_energy, 1e-12)
        ),
        "repair_delta_fro": float(
            np.linalg.norm(best_low_rank, ord="fro")
        ),
    }


def construct_repair_delta(
    n_nodes: int,
    indices: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    vector = np.zeros(n_nodes, dtype=np.float64)
    vector[indices] = rng.normal(
        0.7,
        0.15,
        size=len(indices),
    )

    vector /= max(
        np.linalg.norm(vector),
        1e-12,
    )

    delta = REPAIR_CHAIN_STRENGTH * np.outer(
        vector,
        vector,
    )

    np.fill_diagonal(delta, 0.0)
    return 0.5 * (delta + delta.T)


def construct_broad_reset_delta(
    n_nodes: int,
    chain_indices: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    chain_names = list(chain_indices.keys())
    n_chains = len(chain_names)

    membership = np.zeros(
        (n_nodes, n_chains),
        dtype=np.float64,
    )

    for chain_index, chain in enumerate(chain_names):
        membership[
            chain_indices[chain],
            chain_index,
        ] = 1.0

    # Symmetric broad cross-chain reconfiguration.
    matrix = rng.normal(
        0.0,
        1.0,
        size=(n_chains, n_chains),
    )
    matrix = 0.5 * (matrix + matrix.T)
    np.fill_diagonal(matrix, 0.0)

    delta = membership @ matrix @ membership.T
    delta = 0.5 * (delta + delta.T)

    # Preserve nonnegative graph weights after graph normalization.
    delta /= max(
        np.linalg.norm(delta, ord="fro"),
        1e-12,
    )

    return RESET_CROSS_CHAIN_STRENGTH * delta


def diffuse(
    state: np.ndarray,
    graph: np.ndarray,
    steps: int,
) -> np.ndarray:
    current = state.copy()
    outputs = []

    for _ in range(steps):
        propagated = graph @ current
        current = np.tanh(
            0.58 * current
            + 0.42 * propagated
        )
        outputs.append(current.copy())

    return np.stack(outputs, axis=0)


def oracle_action(
    loss_r: float,
    loss_p: float,
    loss_z: float,
) -> tuple[str, float]:
    losses = np.asarray(
        [loss_r, loss_p, loss_z],
        dtype=np.float64,
    )
    ordering = np.argsort(losses)

    return (
        ACTIONS[int(ordering[0])],
        float(losses[ordering[1]] - losses[ordering[0]]),
    )


def load_recording(
    patient: str,
    recording: str,
) -> dict:
    path = cache_path(patient, recording)

    if not path.exists():
        raise FileNotFoundError(path)

    archive = np.load(path, allow_pickle=False)

    for key in ["X", "A", "window_index", "metadata_json"]:
        if key not in archive.files:
            raise RuntimeError(
                f"{path} lacks required key {key}."
            )

    metadata = json.loads(
        str(archive["metadata_json"].item())
    )

    return {
        "X": archive["X"].astype(np.float64),
        "A": archive["A"].astype(np.float64),
        "window_index": archive["window_index"].astype(np.int64),
        "channels": find_channels(metadata),
    }


def build_episode(
    intended_regime: str,
    row: pd.Series,
    record: dict,
    rng: np.random.Generator,
) -> dict:
    old_features = average_window(
        record["X"],
        record["window_index"],
        row["old_start_window_index"],
        row["old_end_window_index"],
    )

    local_features = average_window(
        record["X"],
        record["window_index"],
        row["local_start_window_index"],
        row["local_end_window_index"],
    )

    target_features = average_window(
        record["X"],
        record["window_index"],
        row["target_start_window_index"],
        row["target_end_window_index"],
    )

    graph_old = graph_normalize(
        average_window(
            record["A"],
            record["window_index"],
            row["old_start_window_index"],
            row["old_end_window_index"],
        ).mean(axis=0)
    )

    n_nodes = graph_old.shape[0]
    chain_indices = chain_index_map(record["channels"])

    # Background normalizes only with historical evidence.
    old_mean = old_features.mean(
        axis=(0, 1),
        keepdims=True,
    )

    old_std = np.maximum(
        old_features.std(
            axis=(0, 1),
            keepdims=True,
        ),
        1e-5,
    )

    old_bg = (old_features - old_mean) / old_std
    local_bg = (local_features - old_mean) / old_std
    target_bg = (target_features - old_mean) / old_std

    selected_chain = list(chain_indices.keys())[
        int(rng.integers(0, len(chain_indices)))
    ]

    repair_delta = construct_repair_delta(
        n_nodes=n_nodes,
        indices=chain_indices[selected_chain],
        rng=rng,
    )

    broad_delta = construct_broad_reset_delta(
        n_nodes=n_nodes,
        chain_indices=chain_indices,
        rng=rng,
    )

    graph_repair_true = graph_normalize(
        graph_old + repair_delta
    )

    graph_reset_true = graph_normalize(
        graph_old + broad_delta
    )

    if intended_regime == "retrieve":
        graph_true = graph_old
    elif intended_regime == "repair":
        graph_true = graph_repair_true
    elif intended_regime == "reset":
        graph_true = graph_reset_true
    else:
        raise ValueError(intended_regime)

    # Local relation evidence is noisy but causally available.
    graph_observed = graph_normalize(
        graph_true
        + symmetric_noise(
            n_nodes=n_nodes,
            scale=LOCAL_GRAPH_OBSERVATION_NOISE,
            rng=rng,
        )
    )

    graph_repair, repair_info = (
        chain_local_rank1_projection(
            graph_old=graph_old,
            graph_observed=graph_observed,
            chain_indices=chain_indices,
        )
    )

    graph_reset = graph_observed

    local_state = local_bg[-1]
    state_scale = np.median(
        np.std(local_bg, axis=(0, 1))
    )

    state0 = (
        LATENT_SCALE
        * local_state
        / max(state_scale, 1e-6)
    )

    latent_target = diffuse(
        state0,
        graph_true,
        steps=len(target_bg),
    )

    mismatch_r = (graph_old - graph_true) @ state0
    mismatch_p = (graph_repair - graph_true) @ state0

    if intended_regime == "retrieve":
        state_r = state0 + rng.normal(
            0.0,
            HISTORICAL_STATE_NOISE,
            size=state0.shape,
        )
        state_p = state0 + rng.normal(
            0.0,
            REPAIR_STATE_NOISE,
            size=state0.shape,
        )
        state_z = state0 + rng.normal(
            0.0,
            LOCAL_STATE_NOISE,
            size=state0.shape,
        )

    elif intended_regime == "repair":
        state_r = (
            state0
            + 0.60 * mismatch_r
            + rng.normal(
                0.0,
                HISTORICAL_STATE_NOISE,
                size=state0.shape,
            )
        )
        state_p = (
            state0
            + 0.15 * mismatch_p
            + rng.normal(
                0.0,
                REPAIR_STATE_NOISE,
                size=state0.shape,
            )
        )
        state_z = state0 + rng.normal(
            0.0,
            LOCAL_STATE_NOISE,
            size=state0.shape,
        )

    else:
        state_r = (
            state0
            + 0.80 * mismatch_r
            + rng.normal(
                0.0,
                HISTORICAL_STATE_NOISE,
                size=state0.shape,
            )
        )
        state_p = (
            state0
            + 0.55 * mismatch_p
            + rng.normal(
                0.0,
                REPAIR_STATE_NOISE,
                size=state0.shape,
            )
        )
        state_z = state0 + rng.normal(
            0.0,
            HISTORICAL_STATE_NOISE,
            size=state0.shape,
        )

    latent_r = diffuse(
        state_r,
        graph_old,
        steps=len(target_bg),
    )

    latent_p = diffuse(
        state_p,
        graph_repair,
        steps=len(target_bg),
    )

    latent_z = diffuse(
        state_z,
        graph_reset,
        steps=len(target_bg),
    )

    causal_background = np.repeat(
        local_bg[-1][None, :, :],
        repeats=len(target_bg),
        axis=0,
    )

    target = (
        BACKGROUND_WEIGHT * target_bg
        + latent_target
    )

    pred_r = (
        BACKGROUND_WEIGHT * causal_background
        + latent_r
    )

    pred_p = (
        BACKGROUND_WEIGHT * causal_background
        + latent_p
    )

    pred_z = (
        BACKGROUND_WEIGHT * causal_background
        + latent_z
    )

    loss_r = float(np.mean(np.square(pred_r - target)))
    loss_p = float(np.mean(np.square(pred_p - target)))
    loss_z = float(np.mean(np.square(pred_z - target)))

    action, margin = oracle_action(
        loss_r,
        loss_p,
        loss_z,
    )

    old_to_true = graph_true - graph_old
    old_to_repair = graph_repair - graph_old

    broad_rank = np.linalg.svd(
        old_to_true,
        compute_uv=False,
    )

    return {
        "chunk_id": row["chunk_id"],
        "patient": row["patient"],
        "recording": row["recording"],
        "role": row["role"],
        "event_band": row["event_band"],
        "intended_regime": intended_regime,
        "selected_true_repair_chain": selected_chain,
        "estimated_repair_chain": repair_info[
            "selected_repair_chain"
        ],
        "oracle_action": action,
        "oracle_margin": margin,
        "loss_retrieve": loss_r,
        "loss_repair": loss_p,
        "loss_reset": loss_z,
        "repair_chain_energy_fraction": repair_info[
            "repair_chain_energy_fraction"
        ],
        "repair_rank1_energy_fraction": repair_info[
            "repair_rank1_energy_fraction"
        ],
        "repair_delta_fro": repair_info[
            "repair_delta_fro"
        ],
        "true_old_delta_fro": float(
            np.linalg.norm(old_to_true, ord="fro")
        ),
        "true_old_rank1_energy_fraction": float(
            broad_rank[0] ** 2
            / max(np.square(broad_rank).sum(), 1e-12)
        ),
        "mechanism_graph_observation_error": float(
            np.linalg.norm(
                graph_observed - graph_true,
                ord="fro",
            )
        ),
    }


def main() -> None:
    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(CANDIDATE_PATH)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    candidates = pd.read_csv(CANDIDATE_PATH)

    required = {
        "chunk_id",
        "patient",
        "recording",
        "role",
        "event_band",
        "old_start_window_index",
        "old_end_window_index",
        "local_start_window_index",
        "local_end_window_index",
        "target_start_window_index",
        "target_end_window_index",
    }

    missing = required - set(candidates.columns)
    if missing:
        raise RuntimeError(
            f"Missing candidate columns: {sorted(missing)}"
        )

    cache: dict[tuple[str, str], dict] = {}
    rows = []
    acceptance_rows = []

    for regime_index, regime in enumerate(ACTIONS):
        accepted = 0
        attempted = 0

        print(
            f"\n===== EEG-SR2 BUILDING {regime.upper()} ====="
        )

        for candidate_index, (_, row) in enumerate(
            candidates.iterrows()
        ):
            key = (
                str(row["patient"]),
                str(row["recording"]),
            )

            if key not in cache:
                cache[key] = load_recording(*key)

            selected = None

            for attempt in range(MAX_ATTEMPTS_PER_CHUNK):
                attempted += 1

                rng = np.random.default_rng(
                    SEED
                    + 1000003 * regime_index
                    + 1009 * candidate_index
                    + attempt
                )

                item = build_episode(
                    intended_regime=regime,
                    row=row,
                    record=cache[key],
                    rng=rng,
                )

                if (
                    item["oracle_action"] == regime
                    and item["oracle_margin"]
                    >= MIN_ORACLE_MARGIN
                ):
                    selected = item
                    selected["mechanism_attempt"] = attempt
                    break

            if selected is not None:
                rows.append(selected)
                accepted += 1

        acceptance_rows.append(
            {
                "intended_regime": regime,
                "accepted_chunks": accepted,
                "candidate_chunks": len(candidates),
                "acceptance_fraction": (
                    accepted / len(candidates)
                ),
                "attempted_draws": attempted,
            }
        )

        print(
            f"accepted={accepted}/{len(candidates)}; "
            f"attempted_draws={attempted}"
        )

    episodes = pd.DataFrame(rows)
    acceptance = pd.DataFrame(acceptance_rows)

    if len(episodes) == 0:
        raise RuntimeError(
            "No SR2 episodes passed strict oracle acceptance."
        )

    intended_vs_oracle = pd.crosstab(
        episodes["intended_regime"],
        episodes["oracle_action"],
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    summary = (
        episodes.groupby(
            ["intended_regime", "oracle_action"],
            dropna=False,
        )
        .agg(
            n=("chunk_id", "size"),
            mean_margin=("oracle_margin", "mean"),
            median_margin=("oracle_margin", "median"),
            mean_loss_retrieve=("loss_retrieve", "mean"),
            mean_loss_repair=("loss_repair", "mean"),
            mean_loss_reset=("loss_reset", "mean"),
            chain_recovery_rate=(
                "estimated_repair_chain",
                lambda x: float(
                    np.mean(
                        x.to_numpy()
                        == episodes.loc[
                            x.index,
                            "selected_true_repair_chain",
                        ].to_numpy()
                    )
                ),
            ),
            mean_repair_chain_energy=(
                "repair_chain_energy_fraction",
                "mean",
            ),
            mean_repair_rank1_energy=(
                "repair_rank1_energy_fraction",
                "mean",
            ),
            mean_true_old_delta_fro=(
                "true_old_delta_fro",
                "mean",
            ),
            mean_true_rank1_energy=(
                "true_old_rank1_energy_fraction",
                "mean",
            ),
            mean_graph_observation_error=(
                "mechanism_graph_observation_error",
                "mean",
            ),
        )
        .reset_index()
    )

    role_summary = (
        episodes.groupby(
            ["intended_regime", "role"],
            dropna=False,
        )
        .agg(
            n=("chunk_id", "size"),
            mean_margin=("oracle_margin", "mean"),
            mean_loss_retrieve=("loss_retrieve", "mean"),
            mean_loss_repair=("loss_repair", "mean"),
            mean_loss_reset=("loss_reset", "mean"),
        )
        .reset_index()
    )

    protocol = {
        "purpose": (
            "EEG semi-real chain-supported R/P/Z feasibility only; "
            "no model training and no validation/test access."
        ),
        "data_scope": (
            "CHB-MIT train-only event-centered candidate chunks."
        ),
        "background": (
            "Real normalized bipolar-derivation EEG feature "
            "trajectories."
        ),
        "retrieve": (
            "Reuses old functional-coupling memory graph."
        ),
        "repair": (
            "Estimates a single-chain rank-1 correction from noisy "
            "current local relation evidence."
        ),
        "reset": (
            "Uses the full noisy current relation graph after a "
            "broad cross-chain reconfiguration."
        ),
        "strict_acceptance": {
            "oracle_equals_intended": True,
            "minimum_margin": MIN_ORACLE_MARGIN,
            "max_attempts_per_chunk": MAX_ATTEMPTS_PER_CHUNK,
        },
        "constants": {
            "background_weight": BACKGROUND_WEIGHT,
            "latent_scale": LATENT_SCALE,
            "repair_chain_strength": REPAIR_CHAIN_STRENGTH,
            "reset_cross_chain_strength": (
                RESET_CROSS_CHAIN_STRENGTH
            ),
            "local_graph_observation_noise": (
                LOCAL_GRAPH_OBSERVATION_NOISE
            ),
        },
    }

    episodes.to_csv(
        OUT_DIR / "eeg_sr2_feasibility_episodes.csv",
        index=False,
    )

    acceptance.to_csv(
        OUT_DIR / "eeg_sr2_acceptance.csv",
        index=False,
    )

    intended_vs_oracle.to_csv(
        OUT_DIR / "eeg_sr2_intended_vs_oracle.csv"
    )

    summary.to_csv(
        OUT_DIR / "eeg_sr2_mechanism_summary.csv",
        index=False,
    )

    role_summary.to_csv(
        OUT_DIR / "eeg_sr2_role_summary.csv",
        index=False,
    )

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-SR2 ACCEPTANCE =====")
    print(acceptance.round(6).to_string(index=False))

    print("\n===== EEG-SR2 INTENDED vs ORACLE =====")
    print(intended_vs_oracle.to_string())

    print("\n===== EEG-SR2 MECHANISM SUMMARY =====")
    print(summary.round(6).to_string(index=False))

    print("\n===== EEG-SR2 ROLE STRATIFICATION =====")
    print(role_summary.round(6).to_string(index=False))

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
