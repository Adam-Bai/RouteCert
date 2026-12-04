from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

GENERATOR_SCRIPT = (
    ROOT
    / "implementation"
    / "104_build_traffic_semireal_tqr3_benchmark_trajectoryclean.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_semireal_tqr3_confirmatory_v1"
)

CONFIRMATORY_SEED = 20261201
EPISODES_PER_REGIME = 60

# A fresh temporal anchor may not satisfy the strict mechanism-oracle
# acceptance criterion on its first stochastic mechanism draw.
# We therefore allow repeated deterministic mechanism draws per anchor,
# but each accepted episode still consumes a unique temporal anchor.
MAX_MECHANISM_ATTEMPTS_PER_ANCHOR = 80

REGIMES = [
    "retrieve",
    "repair",
    "reset",
]


def load_generator_module():
    if not GENERATOR_SCRIPT.exists():
        raise FileNotFoundError(GENERATOR_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "traffic_semireal_generator_v3",
        GENERATOR_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import semi-real generator.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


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
            f"Output directory already exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    generator = load_generator_module()
    base = generator.load_base_module()

    contract = np.load(
        generator.CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        generator.METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    values = contract["values"].astype(np.float64)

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
        "\n===== TQ-R3 SEMI-REAL POST-DESIGN CONFIRMATORY SPLIT ====="
    )
    print("Source data: METR-LA original train interval only")
    print("Training usage: none")
    print("Calibration usage: none")
    print("Policy tuning: none")
    print("All B2/B2.1/B2.2 parameters are already frozen.")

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
        generator.HISTORY_STEPS
        + generator.LOCAL_STEPS
        + 1,
        base.OLDER_HISTORY_STEPS
        + generator.LOCAL_STEPS
        + base.INPUT_STEPS
        + max(base.LAG_STEPS),
    )

    last_anchor = (
        train_end
        - generator.HORIZON_STEPS
        - 1
    )

    candidate_anchors = np.arange(
        first_anchor,
        last_anchor + 1,
        generator.ANCHOR_STRIDE,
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
                + generator.HORIZON_STEPS
            ]
            >= base.MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
    ]

    development_episode_count = (
        generator.EPISODES_PER_SPLIT_PER_REGIME
        * len(generator.REGIMES)
        * len(generator.SPLITS)
    )

    development_anchors = valid_anchors[
        :development_episode_count
    ]

    fresh_anchors = valid_anchors[
        development_episode_count:
    ]

    required_episodes = (
        EPISODES_PER_REGIME
        * len(REGIMES)
    )

    if len(fresh_anchors) < required_episodes:
        raise RuntimeError(
            "Not enough untouched anchors: "
            f"{len(fresh_anchors)} available, "
            f"{required_episodes} required."
        )

    print(
        f"Valid anchors total={len(valid_anchors)}"
    )
    print(
        f"Development anchors reserved={len(development_anchors)}"
    )
    print(
        f"Fresh untouched anchors={len(fresh_anchors)}"
    )
    print(
        f"Confirmatory episodes required={required_episodes}"
    )

    snapshot_times = sorted(
        set(
            np.concatenate(
                [
                    fresh_anchors - 1,
                    fresh_anchors
                    - generator.LOCAL_STEPS
                    - 1,
                ]
            ).tolist()
        )
    )

    print(
        f"Building {len(snapshot_times)} "
        "causal relation snapshots for untouched anchors..."
    )

    snapshots = base.build_dynamic_relation_snapshots(
        innovation=innovation,
        static_relation=static_relation,
        edge_target=edge_target,
        edge_source=edge_source,
        snapshot_times=snapshot_times,
    )

    # --------------------------------------------------------
    # Deterministic unique-anchor allocation.
    #
    # Each accepted episode consumes one fresh temporal anchor.
    # For each anchor we may redraw only the latent mechanism
    # realization, never the observed traffic context.
    # --------------------------------------------------------
    anchor_rng = np.random.default_rng(CONFIRMATORY_SEED)

    shuffled_anchors = anchor_rng.permutation(
        fresh_anchors
    ).astype(np.int64)

    available_anchors = list(
        shuffled_anchors.tolist()
    )

    episodes: list[dict] = []
    counts = {regime: 0 for regime in REGIMES}

    attempted_anchor_counts = {
        regime: 0 for regime in REGIMES
    }

    accepted_anchor_ids = set()

    for regime_index, regime in enumerate(REGIMES):
        if counts[regime] >= EPISODES_PER_REGIME:
            continue

        next_available = []

        for anchor in available_anchors:
            if counts[regime] >= EPISODES_PER_REGIME:
                next_available.append(anchor)
                continue

            attempted_anchor_counts[regime] += 1

            old_time = int(
                anchor
                - generator.LOCAL_STEPS
                - 1
            )

            local_time = int(anchor - 1)

            accepted_episode = None

            for mechanism_attempt in range(
                MAX_MECHANISM_ATTEMPTS_PER_ANCHOR
            ):
                episode_seed = (
                    CONFIRMATORY_SEED
                    + 1_000_003 * regime_index
                    + 10_007 * int(anchor)
                    + mechanism_attempt
                )

                episode_rng = np.random.default_rng(
                    episode_seed
                )

                candidate = generator.make_episode(
                    regime=regime,
                    anchor=int(anchor),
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
                    rng=episode_rng,
                )

                if candidate is not None:
                    accepted_episode = candidate
                    accepted_episode[
                        "mechanism_seed"
                    ] = episode_seed
                    accepted_episode[
                        "mechanism_attempt"
                    ] = mechanism_attempt
                    break

            if accepted_episode is None:
                next_available.append(anchor)
                continue

            if int(anchor) in accepted_anchor_ids:
                raise RuntimeError(
                    "Anchor reuse detected in confirmatory split."
                )

            accepted_anchor_ids.add(int(anchor))

            accepted_episode["split"] = "confirmatory"
            accepted_episode[
                "confirmatory_seed"
            ] = CONFIRMATORY_SEED

            episodes.append(accepted_episode)
            counts[regime] += 1

        available_anchors = next_available

    if not all(
        counts[name] == EPISODES_PER_REGIME
        for name in REGIMES
    ):
        raise RuntimeError(
            "Could not fill confirmatory quotas after deterministic "
            f"per-anchor mechanism attempts. counts={counts}, "
            f"remaining_anchors={len(available_anchors)}"
        )

    print(
        "Accepted unique anchors by regime: "
        f"{counts}"
    )

    print(
        "Anchors examined by regime: "
        f"{attempted_anchor_counts}"
    )

    print(
        "Unique anchors consumed="
        f"{len(accepted_anchor_ids)}; "
        f"remaining untouched={len(available_anchors)}"
    )

    rows = []

    for episode_id, episode in enumerate(episodes):
        rows.append(
            {
                "episode_id": episode_id,
                "split": "confirmatory",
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
                "confirmatory_seed": CONFIRMATORY_SEED,
                "mechanism_seed": episode.get(
                    "mechanism_seed"
                ),
                "mechanism_attempt": episode.get(
                    "mechanism_attempt"
                ),
            }
        )

    episode_table = pd.DataFrame(rows)

    arrays = {
        "history_context": stack_field(
            episodes,
            "history_context",
        ),
        "local_context": stack_field(
            episodes,
            "local_context",
        ),
        "innovation_context": stack_field(
            episodes,
            "innovation_context",
        ),
        "future_target_residual": stack_field(
            episodes,
            "future_target_residual",
        ),
        "old_diag": stack_field(
            episodes,
            "old_diag",
        ),
        "old_edges": stack_field(
            episodes,
            "old_edges",
        ),
        "repair_diag": stack_field(
            episodes,
            "repair_diag",
        ),
        "repair_edges": stack_field(
            episodes,
            "repair_edges",
        ),
        "local_diag": stack_field(
            episodes,
            "local_diag",
        ),
        "local_edges": stack_field(
            episodes,
            "local_edges",
        ),
        "true_diag": stack_field(
            episodes,
            "true_diag",
        ),
        "true_edges": stack_field(
            episodes,
            "true_edges",
        ),
        "edge_target": edge_target.astype(np.int64),
        "edge_source": edge_source.astype(np.int64),
    }

    np.savez_compressed(
        OUT_DIR / "confirmatory_episodes.npz",
        **arrays,
    )

    episode_table.to_csv(
        OUT_DIR / "confirmatory_metadata.csv",
        index=False,
    )

    summary = (
        episode_table.groupby(
            [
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
            first_anchor=("anchor_index", "min"),
            last_anchor=("anchor_index", "max"),
        )
        .reset_index()
    )

    summary.to_csv(
        OUT_DIR / "confirmatory_summary.csv",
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
        "dataset": (
            "Post-design semi-real confirmatory split"
        ),
        "generator": (
            "Frozen trajectory-clean semi-real generator "
            "from script 104"
        ),
        "generator_seed": CONFIRMATORY_SEED,
        "mechanism_parameters_changed": False,
        "development_anchor_count": int(
            len(development_anchors)
        ),
        "fresh_anchor_count": int(len(fresh_anchors)),
        "used_confirmatory_episodes": int(len(episodes)),
        "episodes_per_regime": EPISODES_PER_REGIME,
        "training_usage": "none",
        "calibration_usage": "none",
        "policy_tuning": "none",
        "purpose": (
            "One-shot post-design confirmation of frozen B2.2."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== CONFIRMATORY MECHANISM SUMMARY =====")
    print(summary.round(6).to_string(index=False))

    print("\n===== CONFIRMATORY INTENDED vs ORACLE =====")
    print(confusion.to_string())

    print("\n===== CONFIRMATORY DATASET SHAPES =====")
    for name, array in arrays.items():
        print(
            f"{name:30s} {tuple(array.shape)} "
            f"{array.dtype}"
        )

    print(f"\n[OK] Written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
