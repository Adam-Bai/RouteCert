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
    / "eeg_semireal_rpz_feasibility_v1"
)

SEED = 20270103

# Controlled latent evidence should be material but not overwhelm
# the real EEG feature background.
BACKGROUND_WEIGHT = 0.20
LATENT_SCALE = 0.75

HISTORICAL_STATE_NOISE = 0.035
REPAIR_STATE_NOISE = 0.055
LOCAL_STATE_NOISE = 0.075

REPAIR_REGION_NODES = 5
REPAIR_RANK = 1
REPAIR_BLEND = 0.80

RESET_LOCAL_BLEND = 0.85

MIN_ORACLE_MARGIN = 0.003
MAX_ATTEMPTS_PER_CHUNK = 80

ACTIONS = ["retrieve", "repair", "reset"]


def cache_path(patient: str, recording: str) -> Path:
    return (
        CACHE_ROOT
        / patient
        / f"{Path(recording).stem}.npz"
    )


def normalize_graph(graph: np.ndarray) -> np.ndarray:
    graph = np.asarray(graph, dtype=np.float64).copy()
    graph = 0.5 * (graph + graph.T)

    np.fill_diagonal(graph, 1.0)
    graph = np.clip(graph, 0.0, None)

    row_sum = graph.sum(axis=1, keepdims=True)
    graph = graph / np.maximum(row_sum, 1e-8)

    return graph


def average_graph(
    adjacency: np.ndarray,
    window_index: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    # Candidate table endpoints are inclusive:
    # n_old = old_end - old_start + 1.
    mask = (
        (window_index >= int(start))
        & (window_index <= int(end))
    )

    selected = adjacency[mask]

    expected = int(end) - int(start) + 1

    if len(selected) != expected:
        raise RuntimeError(
            "Window alignment failure: "
            f"requested [{start}, {end}]={expected}, "
            f"found={len(selected)}."
        )

    return normalize_graph(selected.mean(axis=0))


def collect_feature_windows(
    features: np.ndarray,
    window_index: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    mask = (
        (window_index >= int(start))
        & (window_index <= int(end))
    )

    selected = features[mask]

    expected = int(end) - int(start) + 1

    if len(selected) != expected:
        raise RuntimeError(
            "Feature window alignment failure: "
            f"requested [{start}, {end}]={expected}, "
            f"found={len(selected)}."
        )

    return selected.astype(np.float64)


def low_rank_local_repair(
    graph_old: np.ndarray,
    graph_local: np.ndarray,
) -> tuple[np.ndarray, dict]:
    delta = graph_local - graph_old

    node_score = np.linalg.norm(delta, axis=1)

    active_nodes = np.argsort(node_score)[
        -REPAIR_REGION_NODES:
    ]

    mask = np.zeros_like(delta)

    mask[np.ix_(active_nodes, active_nodes)] = 1.0

    localized_delta = delta * mask

    u, singular, vt = np.linalg.svd(
        localized_delta,
        full_matrices=False,
    )

    rank = min(REPAIR_RANK, len(singular))

    low_rank = (
        u[:, :rank]
        @ np.diag(singular[:rank])
        @ vt[:rank]
    )

    graph_repair = normalize_graph(
        graph_old
        + REPAIR_BLEND * low_rank
    )

    total_energy = float(
        np.square(delta).sum()
    )

    local_energy = float(
        np.square(localized_delta).sum()
    )

    rank_energy = float(
        np.square(singular[:rank]).sum()
    )

    return graph_repair, {
        "repair_active_nodes": ",".join(
            str(int(node))
            for node in sorted(active_nodes.tolist())
        ),
        "repair_local_energy_fraction": (
            local_energy / max(total_energy, 1e-12)
        ),
        "repair_rank_energy_fraction": (
            rank_energy / max(total_energy, 1e-12)
        ),
        "repair_delta_fro": float(
            np.linalg.norm(low_rank, ord="fro")
        ),
    }


def broad_current_reconfiguration(
    graph_old: np.ndarray,
    graph_local: np.ndarray,
) -> np.ndarray:
    # A broad coupling reorganization guided by the observed current
    # functional network, not a random matrix perturbation.
    graph_reset = (
        (1.0 - RESET_LOCAL_BLEND) * graph_old
        + RESET_LOCAL_BLEND * graph_local
    )

    return normalize_graph(graph_reset)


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
            0.55 * current
            + 0.45 * propagated
        )
        outputs.append(current.copy())

    return np.stack(outputs, axis=0)


def make_initial_state(
    local_features: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    # Uses the real local EEG feature state as the evidence background.
    state = local_features[-1]

    state = state + rng.normal(
        0.0,
        0.05,
        size=state.shape,
    )

    scale = np.median(
        np.std(local_features, axis=(0, 1))
    )

    return LATENT_SCALE * state / max(scale, 1e-6)


def oracle_from_losses(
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


def make_episode(
    intended_regime: str,
    row: pd.Series,
    arrays: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> dict:
    old_graph = average_graph(
        arrays["A"],
        arrays["window_index"],
        row["old_start_window_index"],
        row["old_end_window_index"],
    )

    local_graph = average_graph(
        arrays["A"],
        arrays["window_index"],
        row["local_start_window_index"],
        row["local_end_window_index"],
    )

    old_features = collect_feature_windows(
        arrays["X"],
        arrays["window_index"],
        row["old_start_window_index"],
        row["old_end_window_index"],
    )

    local_features = collect_feature_windows(
        arrays["X"],
        arrays["window_index"],
        row["local_start_window_index"],
        row["local_end_window_index"],
    )

    target_features = collect_feature_windows(
        arrays["X"],
        arrays["window_index"],
        row["target_start_window_index"],
        row["target_end_window_index"],
    )

    # Normalize real feature background with old-memory statistics only.
    old_mean = old_features.mean(axis=(0, 1), keepdims=True)
    old_std = np.maximum(
        old_features.std(axis=(0, 1), keepdims=True),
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

    repair_graph, repair_info = low_rank_local_repair(
        old_graph,
        local_graph,
    )

    reset_graph = broad_current_reconfiguration(
        old_graph,
        local_graph,
    )

    if intended_regime == "retrieve":
        graph_true = old_graph

    elif intended_regime == "repair":
        graph_true = repair_graph

    elif intended_regime == "reset":
        graph_true = reset_graph

    else:
        raise ValueError(intended_regime)

    state0 = make_initial_state(
        local_background,
        rng,
    )

    latent_true = diffuse(
        state0,
        graph_true,
        steps=len(target_background),
    )

    graph_mismatch_r = (
        old_graph - graph_true
    ) @ state0

    graph_mismatch_p = (
        repair_graph - graph_true
    ) @ state0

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
        state_r = state0 + rng.normal(
            0.0,
            HISTORICAL_STATE_NOISE,
            size=state0.shape,
        )

        state_p = state0 + rng.normal(
            0.0,
            HISTORICAL_STATE_NOISE,
            size=state0.shape,
        )

        state_z = state0 + rng.normal(
            0.0,
            LOCAL_STATE_NOISE,
            size=state0.shape,
        )

    else:
        state_r = (
            state0
            + 0.75 * graph_mismatch_r
            + rng.normal(
                0.0,
                HISTORICAL_STATE_NOISE,
                size=state0.shape,
            )
        )

        state_p = (
            state0
            + 0.42 * graph_mismatch_p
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
        old_graph,
        steps=len(target_background),
    )

    latent_p = diffuse(
        state_p,
        repair_graph,
        steps=len(target_background),
    )

    latent_z = diffuse(
        state_z,
        reset_graph,
        steps=len(target_background),
    )

    causal_background = np.repeat(
        local_background[-1][None, :, :],
        repeats=len(target_background),
        axis=0,
    )

    observed_target = (
        BACKGROUND_WEIGHT * target_background
        + latent_true
    )

    candidate_r = (
        BACKGROUND_WEIGHT * causal_background
        + latent_r
    )

    candidate_p = (
        BACKGROUND_WEIGHT * causal_background
        + latent_p
    )

    candidate_z = (
        BACKGROUND_WEIGHT * causal_background
        + latent_z
    )

    loss_r = float(
        np.mean(
            np.square(candidate_r - observed_target)
        )
    )

    loss_p = float(
        np.mean(
            np.square(candidate_p - observed_target)
        )
    )

    loss_z = float(
        np.mean(
            np.square(candidate_z - observed_target)
        )
    )

    oracle_action, oracle_margin = oracle_from_losses(
        loss_r,
        loss_p,
        loss_z,
    )

    delta_old_local = local_graph - old_graph

    return {
        "chunk_id": row["chunk_id"],
        "patient": row["patient"],
        "recording": row["recording"],
        "role": row["role"],
        "event_band": row["event_band"],
        "intended_regime": intended_regime,
        "oracle_action": oracle_action,
        "oracle_margin": oracle_margin,
        "loss_retrieve": loss_r,
        "loss_repair": loss_p,
        "loss_reset": loss_z,
        "old_local_graph_fro": float(
            np.linalg.norm(
                delta_old_local,
                ord="fro",
            )
        ),
        "old_local_graph_top2_energy": float(
            np.square(
                np.linalg.svd(
                    delta_old_local,
                    compute_uv=False,
                )[:2]
            ).sum()
            / max(
                np.square(delta_old_local).sum(),
                1e-12,
            )
        ),
        "reset_graph_delta_fro": float(
            np.linalg.norm(
                reset_graph - old_graph,
                ord="fro",
            )
        ),
        **repair_info,
    }


def load_cache(
    patient: str,
    recording: str,
) -> dict[str, np.ndarray]:
    path = cache_path(patient, recording)

    if not path.exists():
        raise FileNotFoundError(path)

    archive = np.load(path, allow_pickle=False)

    needed = {
        "X",
        "A",
        "window_index",
    }

    missing = needed - set(archive.files)

    if missing:
        raise RuntimeError(
            f"{path} missing required arrays: {missing}"
        )

    return {
        "X": archive["X"].astype(np.float64),
        "A": archive["A"].astype(np.float64),
        "window_index": archive["window_index"].astype(
            np.int64
        ),
    }


def main() -> None:
    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(CANDIDATE_PATH)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists: {OUT_DIR}"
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
            f"Candidate table missing: {sorted(missing)}"
        )

    rows = []

    cache_map: dict[tuple[str, str], dict] = {}

    for regime_index, regime in enumerate(ACTIONS):
        print(
            f"\n===== EEG-SR1 BUILDING {regime.upper()} MECHANISM ====="
        )

        accepted = 0
        attempted = 0

        for candidate_index, (_, row) in enumerate(
            candidates.iterrows()
        ):
            key = (
                str(row["patient"]),
                str(row["recording"]),
            )

            if key not in cache_map:
                cache_map[key] = load_cache(*key)

            arrays = cache_map[key]

            accepted_item = None

            for attempt in range(MAX_ATTEMPTS_PER_CHUNK):
                attempted += 1

                rng = np.random.default_rng(
                    SEED
                    + 1000003 * regime_index
                    + 1009 * candidate_index
                    + attempt
                )

                item = make_episode(
                    intended_regime=regime,
                    row=row,
                    arrays=arrays,
                    rng=rng,
                )

                if (
                    item["oracle_action"] == regime
                    and item["oracle_margin"]
                    >= MIN_ORACLE_MARGIN
                ):
                    item["mechanism_attempt"] = attempt
                    accepted_item = item
                    break

            if accepted_item is not None:
                rows.append(accepted_item)
                accepted += 1

        print(
            f"accepted={accepted}/{len(candidates)}; "
            f"attempted_draws={attempted}"
        )

    episodes = pd.DataFrame(rows)

    if len(episodes) == 0:
        raise RuntimeError(
            "No EEG semi-real episodes passed strict oracle acceptance."
        )

    intended_oracle = pd.crosstab(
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
            mean_old_local_graph_fro=(
                "old_local_graph_fro",
                "mean",
            ),
            mean_repair_local_energy=(
                "repair_local_energy_fraction",
                "mean",
            ),
            mean_repair_rank_energy=(
                "repair_rank_energy_fraction",
                "mean",
            ),
            mean_reset_graph_delta_fro=(
                "reset_graph_delta_fro",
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

    acceptance = (
        episodes.groupby("intended_regime")
        .agg(
            accepted_chunks=("chunk_id", "size"),
            unique_patients=("patient", "nunique"),
            unique_recordings=("recording", "nunique"),
            positive_chunks=(
                "role",
                lambda x: int(np.sum(x == "positive")),
            ),
            negative_chunks=(
                "role",
                lambda x: int(np.sum(x == "negative")),
            ),
        )
        .reset_index()
    )

    protocol = {
        "purpose": (
            "EEG semi-real R/P/Z feasibility only; "
            "no model training, no validation/test access."
        ),
        "source": str(CANDIDATE_PATH),
        "cache_root": str(CACHE_ROOT),
        "background": (
            "Real CHB-MIT train-only node-feature trajectories."
        ),
        "relation_memory": (
            "Average cached functional-connectivity graph A over "
            "old and local windows."
        ),
        "retrieve": (
            "Historical old coupling graph."
        ),
        "repair": (
            "Top residual-node subnetwork, rank-1 constrained "
            "correction of old coupling toward local coupling."
        ),
        "reset": (
            "Broad current-coupling reconfiguration toward local graph."
        ),
        "strict_acceptance": {
            "oracle_equals_intended": True,
            "minimum_oracle_margin": MIN_ORACLE_MARGIN,
        },
        "constants": {
            "background_weight": BACKGROUND_WEIGHT,
            "latent_scale": LATENT_SCALE,
            "repair_region_nodes": REPAIR_REGION_NODES,
            "repair_rank": REPAIR_RANK,
            "repair_blend": REPAIR_BLEND,
            "reset_local_blend": RESET_LOCAL_BLEND,
        },
    }

    episodes.to_csv(
        OUT_DIR / "eeg_semireal_feasibility_episodes.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "eeg_semireal_mechanism_summary.csv",
        index=False,
    )

    intended_oracle.to_csv(
        OUT_DIR / "eeg_semireal_intended_vs_oracle.csv"
    )

    role_summary.to_csv(
        OUT_DIR / "eeg_semireal_role_summary.csv",
        index=False,
    )

    acceptance.to_csv(
        OUT_DIR / "eeg_semireal_acceptance.csv",
        index=False,
    )

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-SR1 ACCEPTANCE =====")
    print(acceptance.to_string(index=False))

    print("\n===== EEG-SR1 INTENDED vs ORACLE =====")
    print(intended_oracle.to_string())

    print("\n===== EEG-SR1 MECHANISM SUMMARY =====")
    print(summary.round(6).to_string(index=False))

    print("\n===== EEG-SR1 ROLE STRATIFICATION =====")
    print(role_summary.round(6).to_string(index=False))

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
