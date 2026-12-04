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
    / "eeg_sr4_operator_rpz_feasibility_v1"
)

SEED = 20270210

# -------- operator geometry --------
RHO = 0.55
BACKGROUND_RADIUS = 0.70
FINAL_OPERATOR_RADIUS = 0.96

REQUESTED_REPAIR_STRENGTH = 0.36
REQUESTED_RESET_STRENGTH = 0.52
OBSERVATION_NOISE = 0.015
BISECTION_STEPS = 50

# -------- real EEG background + latent relation process --------
BACKGROUND_WEIGHT = 0.20
LATENT_SCALE = 0.70

HORIZON_STATE_NOISE_R = 0.018
HORIZON_STATE_NOISE_P = 0.030
HORIZON_STATE_NOISE_Z = 0.040

# Mismatch amplitudes create the intended action geometry.
RETRIEVE_MISMATCH_ON_REPAIR = 0.70
RETRIEVE_MISMATCH_ON_RESET = 0.95
REPAIR_MISMATCH_ON_RESET = 0.60

MIN_ORACLE_MARGIN = 0.004
MAX_ATTEMPTS_PER_CHUNK = 60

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


def normalize_name(value: str) -> str:
    value = str(value).upper().strip()

    for prefix in ["EEG ", "EEG-", "EEG_"]:
        value = value.replace(prefix, "")

    value = value.replace("-REF", "")
    value = value.replace("-LE", "")
    value = value.replace(" ", "")

    return value


def recover_channels(metadata: dict) -> list[str]:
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

    raise RuntimeError("Unable to recover bipolar channel list.")


def spectral_radius(matrix: np.ndarray) -> float:
    matrix = 0.5 * (matrix + matrix.T)

    return float(
        np.max(
            np.abs(
                np.linalg.eigvalsh(matrix)
            )
        )
    )


def stable_background_operator(
    adjacency: np.ndarray,
) -> np.ndarray:
    adjacency = np.asarray(adjacency, dtype=np.float64)
    adjacency = 0.5 * (adjacency + adjacency.T)
    adjacency = np.clip(adjacency, 0.0, None)

    np.fill_diagonal(adjacency, 0.0)

    degree = adjacency.sum(axis=1)
    inverse_degree = 1.0 / np.sqrt(
        np.maximum(degree, 1e-8)
    )

    normalized = (
        inverse_degree[:, None]
        * adjacency
        * inverse_degree[None, :]
    )

    operator = (
        RHO * np.eye(adjacency.shape[0])
        + (1.0 - RHO) * normalized
    )

    radius = spectral_radius(operator)

    if radius > BACKGROUND_RADIUS:
        operator *= BACKGROUND_RADIUS / radius

    return 0.5 * (operator + operator.T)


def largest_stable_step(
    operator_old: np.ndarray,
    direction: np.ndarray,
    requested_strength: float,
) -> tuple[float, np.ndarray]:
    direction = 0.5 * (direction + direction.T)

    candidate = operator_old + requested_strength * direction

    if spectral_radius(candidate) <= FINAL_OPERATOR_RADIUS:
        return requested_strength, candidate

    lower = 0.0
    upper = requested_strength

    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (lower + upper)

        candidate = operator_old + middle * direction

        if spectral_radius(candidate) <= FINAL_OPERATOR_RADIUS:
            lower = middle
        else:
            upper = middle

    return lower, operator_old + lower * direction


def average_window(
    values: np.ndarray,
    window_index: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    mask = (
        (window_index >= int(start))
        & (window_index <= int(end))
    )

    selected = values[mask]

    expected = int(end) - int(start) + 1

    if len(selected) != expected:
        raise RuntimeError(
            f"Expected {expected} windows in [{start}, {end}], "
            f"found {len(selected)}."
        )

    return selected.astype(np.float64)


def chain_index_map(
    channels: list[str],
) -> dict[str, np.ndarray]:
    result = {}

    for chain, names in DERIVATION_CHAINS.items():
        indices = [
            index
            for index, channel in enumerate(channels)
            if channel in names
        ]

        if len(indices) != len(names):
            raise RuntimeError(
                f"Missing derivations in {chain}: {indices}"
            )

        result[chain] = np.asarray(
            indices,
            dtype=np.int64,
        )

    return result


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


def reset_direction(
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


def best_chain_rank1_repair(
    operator_old: np.ndarray,
    operator_observed: np.ndarray,
    chains: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict]:
    delta = operator_observed - operator_old
    total_energy = float(np.square(delta).sum())

    best = None

    for chain, indices in chains.items():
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

        rank1_energy = float(np.square(rank1).sum())
        local_energy = float(np.square(local_delta).sum())

        candidate = {
            "chain": chain,
            "rank1": rank1,
            "rank1_energy": rank1_energy,
            "local_energy_fraction": (
                local_energy / max(total_energy, 1e-12)
            ),
            "rank1_energy_fraction": (
                rank1_energy / max(total_energy, 1e-12)
            ),
        }

        if (
            best is None
            or candidate["rank1_energy"] > best["rank1_energy"]
        ):
            best = candidate

    if best is None:
        raise RuntimeError("Repair chain selection failed.")

    alpha, repaired = largest_stable_step(
        operator_old,
        best["rank1"],
        requested_strength=1.0,
    )

    return repaired, {
        "estimated_repair_chain": best["chain"],
        "estimated_repair_alpha": alpha,
        "estimated_repair_local_energy_fraction": (
            best["local_energy_fraction"]
        ),
        "estimated_repair_rank1_energy_fraction": (
            best["rank1_energy_fraction"]
        ),
    }


def diffuse(
    state: np.ndarray,
    operator: np.ndarray,
    steps: int,
) -> np.ndarray:
    current = state.copy()
    sequence = []

    for _ in range(steps):
        propagated = operator @ current

        current = np.tanh(
            0.60 * current
            + 0.40 * propagated
        )

        sequence.append(current.copy())

    return np.stack(sequence, axis=0)


def determine_oracle(
    loss_r: float,
    loss_p: float,
    loss_z: float,
) -> tuple[str, float]:
    losses = np.asarray(
        [loss_r, loss_p, loss_z],
        dtype=np.float64,
    )

    order = np.argsort(losses)

    return (
        ACTIONS[int(order[0])],
        float(losses[order[1]] - losses[order[0]]),
    )


def load_recording(
    patient: str,
    recording: str,
) -> dict:
    path = cache_path(patient, recording)

    if not path.exists():
        raise FileNotFoundError(path)

    archive = np.load(path, allow_pickle=False)

    metadata = json.loads(
        str(archive["metadata_json"].item())
    )

    required = {"X", "A", "window_index"}

    missing = required - set(archive.files)

    if missing:
        raise RuntimeError(
            f"{path} missing: {sorted(missing)}"
        )

    return {
        "X": archive["X"].astype(np.float64),
        "A": archive["A"].astype(np.float64),
        "window_index": archive["window_index"].astype(
            np.int64
        ),
        "channels": recover_channels(metadata),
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

    old_adjacency = average_window(
        record["A"],
        record["window_index"],
        row["old_start_window_index"],
        row["old_end_window_index"],
    ).mean(axis=0)

    operator_old = stable_background_operator(old_adjacency)

    chains = chain_index_map(record["channels"])
    chain_names = list(chains.keys())

    true_repair_chain = chain_names[
        int(rng.integers(0, len(chain_names)))
    ]

    repair_delta = repair_direction(
        operator_old.shape[0],
        chains[true_repair_chain],
        rng,
    )

    broad_delta = reset_direction(
        operator_old.shape[0],
        chains,
        rng,
    )

    repair_strength, operator_repair_true = (
        largest_stable_step(
            operator_old,
            repair_delta,
            REQUESTED_REPAIR_STRENGTH,
        )
    )

    reset_strength, operator_reset_true = (
        largest_stable_step(
            operator_old,
            broad_delta,
            REQUESTED_RESET_STRENGTH,
        )
    )

    if intended_regime == "retrieve":
        operator_true = operator_old

    elif intended_regime == "repair":
        operator_true = operator_repair_true

    elif intended_regime == "reset":
        operator_true = operator_reset_true

    else:
        raise ValueError(intended_regime)

    operator_observed = operator_true + symmetric_noise(
        operator_old.shape[0],
        rng,
    )

    # Local current relation estimate must itself remain stable.
    observed_radius = spectral_radius(operator_observed)

    if observed_radius > FINAL_OPERATOR_RADIUS:
        operator_observed *= (
            FINAL_OPERATOR_RADIUS / observed_radius
        )

    operator_observed = 0.5 * (
        operator_observed + operator_observed.T
    )

    operator_repair, repair_info = best_chain_rank1_repair(
        operator_old,
        operator_observed,
        chains,
    )

    operator_reset = operator_observed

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

    old_background = (
        old_features - old_mean
    ) / old_std

    local_background = (
        local_features - old_mean
    ) / old_std

    target_background = (
        target_features - old_mean
    ) / old_std

    state_scale = np.median(
        np.std(local_background, axis=(0, 1))
    )

    state0 = (
        LATENT_SCALE
        * local_background[-1]
        / max(state_scale, 1e-6)
    )

    latent_target = diffuse(
        state0,
        operator_true,
        steps=len(target_background),
    )

    mismatch_r = (
        operator_old - operator_true
    ) @ state0

    mismatch_p = (
        operator_repair - operator_true
    ) @ state0

    if intended_regime == "retrieve":
        state_r = state0 + rng.normal(
            0.0,
            HORIZON_STATE_NOISE_R,
            size=state0.shape,
        )

        state_p = state0 + rng.normal(
            0.0,
            HORIZON_STATE_NOISE_P,
            size=state0.shape,
        )

        state_z = state0 + rng.normal(
            0.0,
            HORIZON_STATE_NOISE_Z,
            size=state0.shape,
        )

    elif intended_regime == "repair":
        state_r = (
            state0
            + RETRIEVE_MISMATCH_ON_REPAIR * mismatch_r
            + rng.normal(
                0.0,
                HORIZON_STATE_NOISE_R,
                size=state0.shape,
            )
        )

        state_p = (
            state0
            + 0.15 * mismatch_p
            + rng.normal(
                0.0,
                HORIZON_STATE_NOISE_P,
                size=state0.shape,
            )
        )

        state_z = state0 + rng.normal(
            0.0,
            HORIZON_STATE_NOISE_Z,
            size=state0.shape,
        )

    else:
        state_r = (
            state0
            + RETRIEVE_MISMATCH_ON_RESET * mismatch_r
            + rng.normal(
                0.0,
                HORIZON_STATE_NOISE_R,
                size=state0.shape,
            )
        )

        state_p = (
            state0
            + REPAIR_MISMATCH_ON_RESET * mismatch_p
            + rng.normal(
                0.0,
                HORIZON_STATE_NOISE_P,
                size=state0.shape,
            )
        )

        state_z = state0 + rng.normal(
            0.0,
            HORIZON_STATE_NOISE_R,
            size=state0.shape,
        )

    latent_r = diffuse(
        state_r,
        operator_old,
        steps=len(target_background),
    )

    latent_p = diffuse(
        state_p,
        operator_repair,
        steps=len(target_background),
    )

    latent_z = diffuse(
        state_z,
        operator_reset,
        steps=len(target_background),
    )

    causal_background = np.repeat(
        local_background[-1][None, :, :],
        repeats=len(target_background),
        axis=0,
    )

    target = (
        BACKGROUND_WEIGHT * target_background
        + latent_target
    )

    prediction_r = (
        BACKGROUND_WEIGHT * causal_background
        + latent_r
    )

    prediction_p = (
        BACKGROUND_WEIGHT * causal_background
        + latent_p
    )

    prediction_z = (
        BACKGROUND_WEIGHT * causal_background
        + latent_z
    )

    loss_r = float(
        np.mean(
            np.square(prediction_r - target)
        )
    )

    loss_p = float(
        np.mean(
            np.square(prediction_p - target)
        )
    )

    loss_z = float(
        np.mean(
            np.square(prediction_z - target)
        )
    )

    oracle, margin = determine_oracle(
        loss_r,
        loss_p,
        loss_z,
    )

    return {
        "chunk_id": row["chunk_id"],
        "patient": row["patient"],
        "recording": row["recording"],
        "role": row["role"],
        "event_band": row["event_band"],
        "intended_regime": intended_regime,
        "true_repair_chain": true_repair_chain,
        "oracle_action": oracle,
        "oracle_margin": margin,
        "loss_retrieve": loss_r,
        "loss_repair": loss_p,
        "loss_reset": loss_z,
        "repair_strength": repair_strength,
        "reset_strength": reset_strength,
        "true_operator_radius": spectral_radius(operator_true),
        "observed_operator_radius": spectral_radius(
            operator_observed
        ),
        "repair_operator_radius": spectral_radius(
            operator_repair
        ),
        "reset_operator_radius": spectral_radius(
            operator_reset
        ),
        "operator_error_retrieve_fro": float(
            np.linalg.norm(
                operator_old - operator_true,
                ord="fro",
            )
        ),
        "operator_error_repair_fro": float(
            np.linalg.norm(
                operator_repair - operator_true,
                ord="fro",
            )
        ),
        "operator_error_reset_fro": float(
            np.linalg.norm(
                operator_reset - operator_true,
                ord="fro",
            )
        ),
        "state_offset_retrieve_fro": float(
            np.linalg.norm(state_r - state0)
        ),
        "state_offset_repair_fro": float(
            np.linalg.norm(state_p - state0)
        ),
        "state_offset_reset_fro": float(
            np.linalg.norm(state_z - state0)
        ),
        **repair_info,
    }


def main() -> None:
    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(CANDIDATE_PATH)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    candidates = pd.read_csv(CANDIDATE_PATH)

    required_columns = {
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

    missing = required_columns - set(candidates.columns)

    if missing:
        raise RuntimeError(
            f"Missing candidate fields: {sorted(missing)}"
        )

    cache: dict[tuple[str, str], dict] = {}
    episodes = []
    acceptance_rows = []

    for regime_index, regime in enumerate(ACTIONS):
        accepted = 0
        attempted = 0

        print(
            f"\n===== EEG-SR4 BUILDING {regime.upper()} ====="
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

            accepted_episode = None

            for attempt in range(MAX_ATTEMPTS_PER_CHUNK):
                attempted += 1

                rng = np.random.default_rng(
                    SEED
                    + 1000003 * regime_index
                    + 1009 * candidate_index
                    + attempt
                )

                episode = build_episode(
                    intended_regime=regime,
                    row=row,
                    record=cache[key],
                    rng=rng,
                )

                if (
                    episode["oracle_action"] == regime
                    and episode["oracle_margin"]
                    >= MIN_ORACLE_MARGIN
                ):
                    episode["mechanism_attempt"] = attempt
                    accepted_episode = episode
                    break

            if accepted_episode is not None:
                episodes.append(accepted_episode)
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

    episode_frame = pd.DataFrame(episodes)
    acceptance = pd.DataFrame(acceptance_rows)

    if len(episode_frame) == 0:
        raise RuntimeError(
            "No EEG-SR4 episodes passed strict acceptance."
        )

    intended_vs_oracle = pd.crosstab(
        episode_frame["intended_regime"],
        episode_frame["oracle_action"],
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    mechanism_summary = (
        episode_frame.groupby(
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
                lambda value: float(
                    np.mean(
                        value.to_numpy()
                        == episode_frame.loc[
                            value.index,
                            "true_repair_chain",
                        ].to_numpy()
                    )
                ),
            ),
            mean_repair_strength=("repair_strength", "mean"),
            mean_reset_strength=("reset_strength", "mean"),
            mean_true_radius=("true_operator_radius", "mean"),
            mean_repair_radius=("repair_operator_radius", "mean"),
            mean_reset_radius=("reset_operator_radius", "mean"),
        )
        .reset_index()
    )

    role_summary = (
        episode_frame.groupby(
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

    repair_rows = episode_frame[
        episode_frame["intended_regime"].eq("repair")
    ].copy()

    if len(repair_rows) > 0:
        repair_rows["repair_advantage_vs_endpoints"] = (
            np.minimum(
                repair_rows["loss_retrieve"],
                repair_rows["loss_reset"],
            )
            - repair_rows["loss_repair"]
        )

    repair_summary = pd.DataFrame(
        [
            {
                "n_repair_episodes": int(len(repair_rows)),
                "mean_repair_advantage_vs_endpoints": (
                    float(
                        repair_rows[
                            "repair_advantage_vs_endpoints"
                        ].mean()
                    )
                    if len(repair_rows) > 0
                    else np.nan
                ),
                "positive_repair_advantage_fraction": (
                    float(
                        np.mean(
                            repair_rows[
                                "repair_advantage_vs_endpoints"
                            ] > 0.0
                        )
                    )
                    if len(repair_rows) > 0
                    else np.nan
                ),
            }
        ]
    )

    protocol = {
        "purpose": (
            "EEG semi-real R/P/Z feasibility only. "
            "No gate training; no validation/test access."
        ),
        "scope": "Train-only CHB-MIT event-centered chunks.",
        "background": (
            "Real normalized bipolar EEG feature trajectories."
        ),
        "relation_memory": (
            "Stable old operator with explicit intervention slack."
        ),
        "retrieve": (
            "Old relational operator remains valid."
        ),
        "repair": (
            "One chain-supported rank-1 operator correction "
            "is inferred from noisy local relation evidence."
        ),
        "reset": (
            "Broad cross-chain current relation operator is used."
        ),
        "strict_acceptance": {
            "oracle_equals_intended": True,
            "minimum_oracle_margin": MIN_ORACLE_MARGIN,
            "max_attempts_per_chunk": MAX_ATTEMPTS_PER_CHUNK,
        },
        "constants": {
            "background_radius": BACKGROUND_RADIUS,
            "final_operator_radius": FINAL_OPERATOR_RADIUS,
            "background_weight": BACKGROUND_WEIGHT,
            "latent_scale": LATENT_SCALE,
            "requested_repair_strength": (
                REQUESTED_REPAIR_STRENGTH
            ),
            "requested_reset_strength": (
                REQUESTED_RESET_STRENGTH
            ),
        },
    }

    episode_frame.to_csv(
        OUT_DIR / "eeg_sr4_feasibility_episodes.csv",
        index=False,
    )

    acceptance.to_csv(
        OUT_DIR / "eeg_sr4_acceptance.csv",
        index=False,
    )

    intended_vs_oracle.to_csv(
        OUT_DIR / "eeg_sr4_intended_vs_oracle.csv"
    )

    mechanism_summary.to_csv(
        OUT_DIR / "eeg_sr4_mechanism_summary.csv",
        index=False,
    )

    role_summary.to_csv(
        OUT_DIR / "eeg_sr4_role_summary.csv",
        index=False,
    )

    repair_summary.to_csv(
        OUT_DIR / "eeg_sr4_repair_summary.csv",
        index=False,
    )

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-SR4 ACCEPTANCE =====")
    print(acceptance.round(6).to_string(index=False))

    print("\n===== EEG-SR4 INTENDED vs ORACLE =====")
    print(intended_vs_oracle.to_string())

    print("\n===== EEG-SR4 MECHANISM SUMMARY =====")
    print(mechanism_summary.round(6).to_string(index=False))

    print("\n===== EEG-SR4 REPAIR ADVANTAGE =====")
    print(repair_summary.round(6).to_string(index=False))

    print("\n===== EEG-SR4 ROLE STRATIFICATION =====")
    print(role_summary.round(6).to_string(index=False))

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
