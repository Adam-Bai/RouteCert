from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]

GENERATOR_SCRIPT = (
    ROOT
    / "implementation"
    / "104_build_traffic_semireal_tqr3_benchmark_trajectoryclean.py"
)

STRESS_HELPER_SCRIPT = (
    ROOT
    / "implementation"
    / "113_traffic_b22_mechanism_stress.py"
)

B2_SCRIPT = (
    ROOT
    / "implementation"
    / "106_train_traffic_tqr3_b2_belief_value.py"
)

CERT_SCRIPT = (
    ROOT
    / "implementation"
    / "107_traffic_b21_unrepairability_certificate.py"
)

B2_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_tqr3_b2_belief_value_v1"
)

CERT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b21_unrepairability_certificate_v1"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b22_paired_mechanism_stress_v1"
)

B2_ARTIFACT = B2_DIR / "frozen_b2_artifact.pt"
B2_CALIBRATION = B2_DIR / "calibration_policy.csv"

CERT_ARTIFACT = (
    CERT_DIR / "frozen_b21_certificate.joblib"
)

PAIRED_SEED = 20261222
N_PAIRED_ANCHORS = 60

DEFAULT_REPAIR_STRENGTH = 0.45
DEFAULT_RESET_STRENGTH = 0.85
DEFAULT_BACKGROUND_WEIGHT = 0.20

REPAIR_STRENGTH_GRID = [
    0.10,
    0.25,
    0.45,
    0.70,
    0.95,
]

RESET_STRENGTH_GRID = [
    0.40,
    0.60,
    0.85,
    0.95,
]

BACKGROUND_WEIGHT_GRID = [
    0.10,
    0.20,
    0.35,
]

ACTIONS = [
    "retrieve",
    "repair",
    "reset",
]


def load_module(
    name: str,
    path: Path,
):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not import {path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def build_paired_episodes(
    generator,
    regime: str,
    condition: str,
    axis: str,
    parameter: float,
    anchor_bank: np.ndarray,
    seed_bank: np.ndarray,
    snapshots: dict[int, np.ndarray],
    residual: np.ndarray,
    innovation: np.ndarray,
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
) -> list[dict]:
    episodes: list[dict] = []

    for paired_id, (
        anchor,
        mechanism_seed,
    ) in enumerate(
        zip(anchor_bank, seed_bank, strict=True)
    ):
        old_time = int(
            anchor
            - generator.LOCAL_STEPS
            - 1
        )

        local_time = int(anchor - 1)

        episode_rng = np.random.default_rng(
            int(mechanism_seed)
        )

        episode = generator.make_episode(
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
            enforce_oracle_acceptance=False,
        )

        if episode is None:
            raise RuntimeError(
                "Paired stress episode unexpectedly returned None."
            )

        episode["paired_id"] = int(paired_id)
        episode["mechanism_seed"] = int(mechanism_seed)
        episode["stress_condition"] = condition
        episode["stress_axis"] = axis
        episode["stress_parameter"] = float(parameter)
        episode["intended_regime"] = regime

        episodes.append(episode)

    return episodes


def attach_action_fractions(
    row: dict,
    frame: pd.DataFrame,
) -> dict:
    output = dict(row)

    oracle_counts = (
        frame["oracle_action"]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    predicted_counts = (
        frame["b22_action"]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    for action in ACTIONS:
        output[f"oracle_{action}_fraction"] = float(
            oracle_counts[action] / len(frame)
        )

        output[f"predicted_{action}_fraction"] = float(
            predicted_counts[action] / len(frame)
        )

    output["mean_certificate_reset_probability"] = float(
        frame[
            "certificate_reset_probability"
        ].mean()
    )

    output["action_oracle_agreement"] = float(
        np.mean(
            frame["b22_action"]
            == frame["oracle_action"]
        )
    )

    return output


def main() -> None:
    required = [
        GENERATOR_SCRIPT,
        STRESS_HELPER_SCRIPT,
        B2_SCRIPT,
        CERT_SCRIPT,
        B2_ARTIFACT,
        B2_CALIBRATION,
        CERT_ARTIFACT,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    generator = load_module(
        "paired_stress_generator",
        GENERATOR_SCRIPT,
    )

    helper = load_module(
        "paired_stress_helper",
        STRESS_HELPER_SCRIPT,
    )

    b2 = load_module(
        "paired_stress_b2",
        B2_SCRIPT,
    )

    cert = load_module(
        "paired_stress_certificate",
        CERT_SCRIPT,
    )

    # --------------------------------------------------------
    # Load frozen B2.
    # --------------------------------------------------------
    b2_artifact = torch.load(
        B2_ARTIFACT,
        map_location=b2.DEVICE,
        weights_only=False,
    )

    model = b2.TQR3B2().to(b2.DEVICE)
    model.load_state_dict(
        b2_artifact["model_state_dict"]
    )
    model.eval()

    context_mean = b2_artifact["context_mean"]
    context_scale = b2_artifact["context_scale"]

    kappa = float(
        b2_artifact["selected_kappa"]
    )

    tau = float(
        b2_artifact["selected_tau"]
    )

    frozen_calibration = pd.read_csv(
        B2_CALIBRATION
    )

    calibration_parameters = b2.fit_affine_calibration(
        frozen_calibration
    )

    # --------------------------------------------------------
    # Load frozen B2.1.
    # --------------------------------------------------------
    certificate_artifact = joblib.load(
        CERT_ARTIFACT
    )

    certificate_model = certificate_artifact[
        "model"
    ]

    certificate_feature_columns = certificate_artifact[
        "feature_columns"
    ]

    certificate_threshold = float(
        certificate_artifact["threshold"]
    )

    # --------------------------------------------------------
    # Build causal traffic context using only development anchors.
    # --------------------------------------------------------
    base = generator.load_base_module()

    contract = np.load(
        generator.CONTRACT_PATH,
        allow_pickle=True,
    )

    split_metadata = json.loads(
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
        split_metadata["split_boundaries"]["train_end"]
    )

    baseline, prior_weekly_count = (
        base.causal_weekly_baseline(
            values=values,
            timestamps=timestamps,
        )
    )

    residual = values - baseline

    innovation = (
        base.causal_ema(
            values=residual,
            span=6,
        )
        - base.causal_ema(
            values=residual,
            span=48,
        )
    )

    (
        static_relation,
        _road_support,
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

    if len(development_anchors) < N_PAIRED_ANCHORS:
        raise RuntimeError(
            "Insufficient development anchors."
        )

    bank_rng = np.random.default_rng(PAIRED_SEED)

    anchor_bank = bank_rng.choice(
        development_anchors,
        size=N_PAIRED_ANCHORS,
        replace=False,
    ).astype(np.int64)

    anchor_bank.sort()

    seed_bank = np.asarray(
        [
            PAIRED_SEED + 100_003 * index
            for index in range(N_PAIRED_ANCHORS)
        ],
        dtype=np.int64,
    )

    snapshot_times = sorted(
        set(
            np.concatenate(
                [
                    anchor_bank - 1,
                    anchor_bank
                    - generator.LOCAL_STEPS
                    - 1,
                ]
            ).tolist()
        )
    )

    snapshots = base.build_dynamic_relation_snapshots(
        innovation=innovation,
        static_relation=static_relation,
        edge_target=edge_target,
        edge_source=edge_source,
        snapshot_times=snapshot_times,
    )

    paired_bank = pd.DataFrame(
        {
            "paired_id": np.arange(
                N_PAIRED_ANCHORS,
                dtype=np.int64,
            ),
            "anchor_index": anchor_bank,
            "timestamp": timestamps[
                anchor_bank
            ].astype(str),
            "mechanism_seed": seed_bank,
        }
    )

    paired_bank.to_csv(
        OUT_DIR / "paired_anchor_seed_bank.csv",
        index=False,
    )

    print(
        "\n===== PAIRED B2.2 MECHANISM STRESS ====="
    )
    print(
        "Scope: development-only, fixed anchor/seed bank."
    )
    print(
        "Confirmatory data accessed: no."
    )
    print(
        "Oracle acceptance filter: disabled."
    )
    print(
        f"paired anchors={N_PAIRED_ANCHORS}; "
        f"anchor range=[{anchor_bank.min()}, "
        f"{anchor_bank.max()}]"
    )
    print(
        f"Frozen B2: kappa={kappa}, tau={tau}; "
        f"certificate threshold={certificate_threshold}"
    )

    conditions = []

    for value in REPAIR_STRENGTH_GRID:
        conditions.append(
            {
                "condition": (
                    f"repair_strength_{value:.2f}"
                ),
                "axis": "repair_strength",
                "parameter": value,
                "regime": "repair",
                "repair_strength": value,
                "reset_strength": DEFAULT_RESET_STRENGTH,
                "background_weight": DEFAULT_BACKGROUND_WEIGHT,
            }
        )

    for value in RESET_STRENGTH_GRID:
        conditions.append(
            {
                "condition": (
                    f"reset_strength_{value:.2f}"
                ),
                "axis": "reset_strength",
                "parameter": value,
                "regime": "reset",
                "repair_strength": DEFAULT_REPAIR_STRENGTH,
                "reset_strength": value,
                "background_weight": DEFAULT_BACKGROUND_WEIGHT,
            }
        )

    for value in BACKGROUND_WEIGHT_GRID:
        for regime in ACTIONS:
            conditions.append(
                {
                    "condition": (
                        f"background_weight_"
                        f"{value:.2f}_{regime}"
                    ),
                    "axis": "background_weight",
                    "parameter": value,
                    "regime": regime,
                    "repair_strength": DEFAULT_REPAIR_STRENGTH,
                    "reset_strength": DEFAULT_RESET_STRENGTH,
                    "background_weight": value,
                }
            )

    original_repair_strength = (
        generator.REPAIR_STRENGTH
    )

    original_reset_strength = (
        generator.RESET_STRENGTH
    )

    original_background_weight = (
        generator.BACKGROUND_RESIDUAL_WEIGHT
    )

    summary_rows = []
    episode_frames = []

    try:
        for condition_index, condition in enumerate(
            conditions
        ):
            helper.set_generator_strengths(
                generator,
                repair_strength=condition[
                    "repair_strength"
                ],
                reset_strength=condition[
                    "reset_strength"
                ],
                background_weight=condition[
                    "background_weight"
                ],
            )

            print(
                f"\n[{condition_index + 1}/"
                f"{len(conditions)}] "
                f"{condition['condition']}"
            )

            episodes = build_paired_episodes(
                generator=generator,
                regime=condition["regime"],
                condition=condition["condition"],
                axis=condition["axis"],
                parameter=condition["parameter"],
                anchor_bank=anchor_bank,
                seed_bank=seed_bank,
                snapshots=snapshots,
                residual=residual,
                innovation=innovation,
                values=values,
                timestamps=timestamps,
                edge_target=edge_target,
                edge_source=edge_source,
            )

            arrays = helper.build_arrays(
                episodes,
                edge_target=edge_target,
                edge_source=edge_source,
            )

            metadata = helper.build_metadata(episodes)

            result = helper.evaluate_frozen_b22(
                b2=b2,
                cert=cert,
                helper=helper,
                arrays=arrays,
                metadata=metadata,
                model=model,
                context_mean=context_mean,
                context_scale=context_scale,
                calibration_parameters=(
                    calibration_parameters
                ),
                kappa=kappa,
                tau=tau,
                certificate_model=certificate_model,
                certificate_feature_columns=(
                    certificate_feature_columns
                ),
                certificate_threshold=(
                    certificate_threshold
                ),
            )

            result["condition"] = condition[
                "condition"
            ]
            result["axis"] = condition["axis"]
            result["parameter"] = condition[
                "parameter"
            ]
            result["intended_regime"] = condition[
                "regime"
            ]
            result["paired_id"] = np.arange(
                N_PAIRED_ANCHORS,
                dtype=np.int64,
            )

            base_summary = helper.summarize_condition(
                result,
                condition=condition["condition"],
                axis=condition["axis"],
                parameter=condition["parameter"],
                regime=condition["regime"],
                bootstrap_seed=(
                    PAIRED_SEED + condition_index
                ),
            )

            summary_rows.append(
                attach_action_fractions(
                    base_summary,
                    result,
                )
            )

            episode_frames.append(result)

            oracle_counts = (
                result["oracle_action"]
                .value_counts()
                .reindex(ACTIONS, fill_value=0)
                .to_dict()
            )

            predicted_counts = (
                result["b22_action"]
                .value_counts()
                .reindex(ACTIONS, fill_value=0)
                .to_dict()
            )

            print(
                "  oracle="
                f"{oracle_counts}; predicted={predicted_counts}; "
                "mean_certificate_reset_probability="
                f"{result[
                    'certificate_reset_probability'
                ].mean():.4f}"
            )

    finally:
        helper.set_generator_strengths(
            generator,
            repair_strength=original_repair_strength,
            reset_strength=original_reset_strength,
            background_weight=original_background_weight,
        )

    summary = pd.DataFrame(summary_rows)

    episode_table = pd.concat(
        episode_frames,
        ignore_index=True,
    )

    summary.to_csv(
        OUT_DIR / "paired_stress_summary.csv",
        index=False,
    )

    episode_table.to_csv(
        OUT_DIR / "paired_stress_episode_predictions.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Development-only paired mechanism stress."
        ),
        "confirmatory_data_accessed": False,
        "algorithm_parameters_changed": False,
        "frozen_models": {
            "b2_artifact": str(B2_ARTIFACT),
            "certificate_artifact": str(
                CERT_ARTIFACT
            ),
            "kappa": kappa,
            "tau": tau,
            "certificate_threshold": (
                certificate_threshold
            ),
        },
        "paired_design": {
            "n_anchor_seed_pairs": N_PAIRED_ANCHORS,
            "same_anchor_bank_across_all_conditions": True,
            "same_seed_bank_across_all_conditions": True,
            "oracle_acceptance_filter": False,
            "oracle_action_allowed_to_change": True,
        },
        "true_generator_defaults": {
            "repair_strength": (
                DEFAULT_REPAIR_STRENGTH
            ),
            "reset_strength": (
                DEFAULT_RESET_STRENGTH
            ),
            "background_weight": (
                DEFAULT_BACKGROUND_WEIGHT
            ),
        },
        "axes": {
            "repair_strength": (
                REPAIR_STRENGTH_GRID
            ),
            "reset_strength": (
                RESET_STRENGTH_GRID
            ),
            "background_weight": (
                BACKGROUND_WEIGHT_GRID
            ),
        },
        "interpretation": (
            "Exploratory paired response analysis, not a "
            "second confirmatory evaluation."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== PAIRED STRESS DESIGN AUDIT =====")
    print(
        paired_bank.head(10).to_string(index=False)
    )

    print("\n===== PAIRED STRESS SUMMARY =====")
    print(
        summary
        .sort_values(["axis", "parameter"])
        .round(6)
        .to_string(index=False)
    )

    phase_columns = [
        "axis",
        "parameter",
        "intended_regime",
        "n",
        "oracle_retrieve_fraction",
        "oracle_repair_fraction",
        "oracle_reset_fraction",
        "predicted_retrieve_fraction",
        "predicted_repair_fraction",
        "predicted_reset_fraction",
        "mean_certificate_reset_probability",
        "action_oracle_agreement",
        "mean_policy_minus_reset",
        "bootstrap_ci_95_lower",
        "bootstrap_ci_95_upper",
    ]

    print("\n===== PAIRED STRESS ACTION PHASE VIEW =====")
    print(
        summary[
            phase_columns
        ]
        .sort_values(["axis", "parameter"])
        .round(6)
        .to_string(index=False)
    )

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
