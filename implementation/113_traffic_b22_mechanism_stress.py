from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]

GENERATOR_SCRIPT = (
    ROOT
    / "implementation"
    / "104_build_traffic_semireal_tqr3_benchmark_trajectoryclean.py"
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

EVAL_HELPER_SCRIPT = (
    ROOT
    / "implementation"
    / "110_evaluate_frozen_b22_confirmatory.py"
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
    / "traffic_b22_mechanism_stress_v1"
)

B2_ARTIFACT = B2_DIR / "frozen_b2_artifact.pt"
B2_CALIBRATION = B2_DIR / "calibration_policy.csv"

CERT_ARTIFACT = (
    CERT_DIR / "frozen_b21_certificate.joblib"
)

SEED = 20261215

EPISODES_PER_CONDITION = 30
MAX_MECHANISM_ATTEMPTS_PER_ANCHOR = 60

BOOTSTRAP_REPEATS = 2500
EPS = 1e-8

# ------------------------------------------------------------
# Frozen generator defaults from v3 trajectory-clean benchmark.
# ------------------------------------------------------------
DEFAULT_REPAIR_STRENGTH = 0.70
DEFAULT_RESET_STRENGTH = 0.95
DEFAULT_BACKGROUND_WEIGHT = 0.20

REPAIR_STRENGTH_GRID = [0.25, 0.45, 0.70, 0.95]
RESET_STRENGTH_GRID = [0.40, 0.60, 0.80, 0.95]
BACKGROUND_WEIGHT_GRID = [0.10, 0.20, 0.35]

ACTIONS = ["retrieve", "repair", "reset"]


def load_module(name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import: {path}")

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


def day_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    seed: int,
) -> dict:
    daily = (
        frame.groupby("calendar_date", sort=True)[metric]
        .mean()
        .to_numpy(dtype=np.float64)
    )

    if len(daily) < 5:
        return {
            "metric": metric,
            "mean_day_level": float(daily.mean()),
            "bootstrap_ci_95_lower": np.nan,
            "bootstrap_ci_95_upper": np.nan,
            "n_day_blocks": int(len(daily)),
        }

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    values = np.empty(BOOTSTRAP_REPEATS)

    for index in range(BOOTSTRAP_REPEATS):
        sampled = rng.integers(
            0,
            n_days,
            size=n_days,
        )

        values[index] = daily[sampled].mean()

    lower, upper = np.quantile(
        values,
        [0.025, 0.975],
    )

    return {
        "metric": metric,
        "mean_day_level": float(daily.mean()),
        "bootstrap_ci_95_lower": float(lower),
        "bootstrap_ci_95_upper": float(upper),
        "n_day_blocks": int(len(daily)),
    }


def set_generator_strengths(
    generator,
    repair_strength: float,
    reset_strength: float,
    background_weight: float,
) -> None:
    generator.REPAIR_STRENGTH = float(repair_strength)
    generator.RESET_STRENGTH = float(reset_strength)
    generator.BACKGROUND_RESIDUAL_WEIGHT = float(
        background_weight
    )


def generate_condition(
    generator,
    regime: str,
    condition_name: str,
    axis: str,
    parameter_value: float,
    valid_anchors: np.ndarray,
    snapshots: dict[int, np.ndarray],
    residual: np.ndarray,
    innovation: np.ndarray,
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    seed: int,
) -> tuple[list[dict], dict]:
    """
    Generate fresh stochastic mechanism realizations on development
    anchors. Each condition uses a deterministic unique-anchor sample.

    This is robustness analysis only, not a new confirmation split.
    """
    rng = np.random.default_rng(seed)

    anchors = rng.permutation(
        valid_anchors
    ).astype(np.int64)

    episodes: list[dict] = []
    used_anchors: set[int] = set()

    anchors_examined = 0
    mechanism_draws = 0

    for anchor in anchors:
        if len(episodes) >= EPISODES_PER_CONDITION:
            break

        anchors_examined += 1

        old_time = int(
            anchor
            - generator.LOCAL_STEPS
            - 1
        )

        local_time = int(anchor - 1)

        accepted = None

        for attempt in range(
            MAX_MECHANISM_ATTEMPTS_PER_ANCHOR
        ):
            mechanism_draws += 1

            episode_seed = (
                seed
                + int(anchor) * 1009
                + attempt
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
                accepted = candidate
                accepted["mechanism_seed"] = episode_seed
                accepted["mechanism_attempt"] = attempt
                break

        if accepted is None:
            continue

        if int(anchor) in used_anchors:
            raise RuntimeError(
                "Unexpected anchor reuse within condition."
            )

        used_anchors.add(int(anchor))

        accepted["stress_condition"] = condition_name
        accepted["stress_axis"] = axis
        accepted["stress_parameter"] = parameter_value
        accepted["intended_regime"] = regime

        episodes.append(accepted)

    diagnostics = {
        "condition": condition_name,
        "axis": axis,
        "parameter": parameter_value,
        "regime": regime,
        "accepted_episodes": len(episodes),
        "required_episodes": EPISODES_PER_CONDITION,
        "anchors_examined": anchors_examined,
        "mechanism_draws": mechanism_draws,
        "acceptance_complete": (
            len(episodes) == EPISODES_PER_CONDITION
        ),
    }

    return episodes, diagnostics


def build_arrays(
    episodes: list[dict],
    edge_target: np.ndarray,
    edge_source: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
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


def build_metadata(
    episodes: list[dict],
) -> pd.DataFrame:
    rows = []

    for episode_id, episode in enumerate(episodes):
        rows.append(
            {
                "episode_id": episode_id,
                "split": "stress",
                "timestamp": pd.to_datetime(
                    episode["timestamp_ns"]
                ),
                "calendar_date": pd.to_datetime(
                    episode["timestamp_ns"]
                ).normalize(),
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
                "stress_condition": episode[
                    "stress_condition"
                ],
                "stress_axis": episode[
                    "stress_axis"
                ],
                "stress_parameter": episode[
                    "stress_parameter"
                ],
            }
        )

    return pd.DataFrame(rows)


def build_certificate_feature_table(
    cert,
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    edge_target = arrays["edge_target"].astype(np.int64)
    edge_source = arrays["edge_source"].astype(np.int64)

    old_graph = cert.build_dense_graph(
        arrays["old_diag"],
        arrays["old_edges"],
        edge_target,
        edge_source,
    )

    repair_graph = cert.build_dense_graph(
        arrays["repair_diag"],
        arrays["repair_edges"],
        edge_target,
        edge_source,
    )

    local_graph = cert.build_dense_graph(
        arrays["local_diag"],
        arrays["local_edges"],
        edge_target,
        edge_source,
    )

    local_sequence = arrays["local_context"].astype(
        np.float32
    )

    innovation_sequence = arrays[
        "innovation_context"
    ].astype(np.float32)

    dyn_old = cert.candidate_dynamics_error(
        local_sequence,
        old_graph,
    )

    dyn_repair = cert.candidate_dynamics_error(
        local_sequence,
        repair_graph,
    )

    dyn_local = cert.candidate_dynamics_error(
        local_sequence,
        local_graph,
    )

    innov_old = cert.candidate_dynamics_error(
        innovation_sequence,
        old_graph,
    )

    innov_repair = cert.candidate_dynamics_error(
        innovation_sequence,
        repair_graph,
    )

    innov_local = cert.candidate_dynamics_error(
        innovation_sequence,
        local_graph,
    )

    graph_feature = cert.graph_delta_features(
        arrays["old_edges"],
        arrays["repair_edges"],
        arrays["local_edges"],
    )

    lowrank_feature = cert.lowrank_residual_features(
        old_graph,
        repair_graph,
        local_graph,
    )

    local_statistics = pd.DataFrame(
        {
            "local_std_mean": local_sequence.std(
                axis=1
            ).mean(axis=1),
            "local_abs_mean": np.abs(
                local_sequence
            ).mean(axis=(1, 2)),
            "innovation_std_mean": innovation_sequence.std(
                axis=1
            ).mean(axis=1),
            "innovation_abs_mean": np.abs(
                innovation_sequence
            ).mean(axis=(1, 2)),
            "dyn_old": dyn_old,
            "dyn_repair": dyn_repair,
            "dyn_local": dyn_local,
            "dyn_repair_minus_local": (
                dyn_repair - dyn_local
            ),
            "dyn_old_minus_local": (
                dyn_old - dyn_local
            ),
            "dyn_old_minus_repair": (
                dyn_old - dyn_repair
            ),
            "innovation_dyn_old": innov_old,
            "innovation_dyn_repair": innov_repair,
            "innovation_dyn_local": innov_local,
            "innovation_repair_minus_local": (
                innov_repair - innov_local
            ),
            "innovation_old_minus_local": (
                innov_old - innov_local
            ),
        }
    )

    return pd.concat(
        [
            metadata[
                [
                    "episode_id",
                    "split",
                    "timestamp",
                    "intended_regime",
                    "oracle_action",
                    "loss_retrieve",
                    "loss_repair",
                    "loss_reset",
                    "oracle_margin",
                ]
            ].reset_index(drop=True),
            graph_feature,
            lowrank_feature,
            local_statistics,
        ],
        axis=1,
    )

def add_policy_losses(
    frame: pd.DataFrame,
    action_column: str,
    prefix: str,
) -> pd.DataFrame:
    output = frame.copy()

    output[f"{prefix}_chosen_loss"] = np.select(
        [
            output[action_column].eq("retrieve"),
            output[action_column].eq("repair"),
        ],
        [
            output["loss_retrieve"],
            output["loss_repair"],
        ],
        default=output["loss_reset"],
    )

    output[f"{prefix}_oracle_loss"] = np.minimum.reduce(
        [
            output["loss_retrieve"],
            output["loss_repair"],
            output["loss_reset"],
        ]
    )

    output[f"{prefix}_policy_minus_reset"] = (
        output[f"{prefix}_chosen_loss"]
        - output["loss_reset"]
    )

    output[f"{prefix}_policy_regret"] = (
        output[f"{prefix}_chosen_loss"]
        - output[f"{prefix}_oracle_loss"]
    )

    return output

def evaluate_frozen_b22(
    b2,
    cert,
    helper,
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    model,
    context_mean: np.ndarray,
    context_scale: np.ndarray,
    calibration_parameters: dict,
    kappa: float,
    tau: float,
    certificate_model,
    certificate_feature_columns: list[str],
    certificate_threshold: float,
) -> pd.DataFrame:
    belief_targets = b2.candidate_action_from_graph_mse(
        arrays["old_edges"],
        arrays["repair_edges"],
        arrays["local_edges"],
        arrays["true_edges"],
    )

    indices = np.arange(
        len(metadata),
        dtype=np.int64,
    )

    dataset = b2.SemiRealDataset(
        arrays=arrays,
        metadata=metadata,
        indices=indices,
        context_mean=context_mean,
        context_scale=context_scale,
        belief_targets=belief_targets,
    )

    loader = DataLoader(
        dataset,
        batch_size=b2.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(b2.DEVICE.type == "cuda"),
    )

    b2_raw = b2.collect_predictions(
        model=model,
        loader=loader,
        metadata=metadata,
    )

    b2_calibrated = b2.apply_calibration(
        b2_raw,
        calibration_parameters,
    )

    b2_policy = b2.choose_policy(
        b2_calibrated,
        kappa=kappa,
        tau=tau,
    )

    b2_policy["b2_action"] = b2_policy[
        "predicted_action"
    ]

    certificate_feature = build_certificate_feature_table(
        cert=cert,
        arrays=arrays,
        metadata=metadata,
    )

    missing = [
        name
        for name in certificate_feature_columns
        if name not in certificate_feature.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing certificate features: {missing}"
        )

    certificate_feature[
        "certificate_reset_probability"
    ] = certificate_model.predict_proba(
        certificate_feature[
            certificate_feature_columns
        ]
    )[:, 1]

    certificate_feature["predicted_reset"] = (
        certificate_feature[
            "certificate_reset_probability"
        ]
        >= certificate_threshold
    ).astype(int)

    frame = b2_policy.merge(
        certificate_feature[
            [
                "episode_id",
                "certificate_reset_probability",
                "predicted_reset",
            ]
        ],
        on="episode_id",
        how="inner",
        validate="one_to_one",
    )

    frame["b22_action"] = np.where(
        frame["predicted_reset"].eq(1),
        "reset",
        frame["b2_action"],
    )

    frame = add_policy_losses(
        frame,
        action_column="b22_action",
        prefix="b22",
    )

    return frame


def summarize_condition(
    frame: pd.DataFrame,
    condition: str,
    axis: str,
    parameter: float,
    regime: str,
    bootstrap_seed: int,
) -> dict:
    action_counts = (
        frame["b22_action"]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    bootstrap = day_bootstrap(
        frame,
        metric="b22_policy_minus_reset",
        seed=bootstrap_seed,
    )

    return {
        "condition": condition,
        "axis": axis,
        "parameter": parameter,
        "intended_regime": regime,
        "n": int(len(frame)),
        "oracle_alignment": float(
            np.mean(
                frame["oracle_action"]
                == frame["intended_regime"]
            )
        ),
        "mean_oracle_margin": float(
            np.mean(
                np.sort(
                    frame[
                        [
                            "loss_retrieve",
                            "loss_repair",
                            "loss_reset",
                        ]
                    ].to_numpy(dtype=np.float64),
                    axis=1,
                )[:, 1]
                - np.sort(
                    frame[
                        [
                            "loss_retrieve",
                            "loss_repair",
                            "loss_reset",
                        ]
                    ].to_numpy(dtype=np.float64),
                    axis=1,
                )[:, 0]
            )
        ),
        "mean_policy_minus_reset": float(
            frame["b22_policy_minus_reset"].mean()
        ),
        "mean_policy_regret": float(
            frame["b22_policy_regret"].mean()
        ),
        "action_accuracy": float(
            np.mean(
                frame["b22_action"]
                == frame["oracle_action"]
            )
        ),
        "retrieve_fraction": float(
            action_counts["retrieve"] / len(frame)
        ),
        "repair_fraction": float(
            action_counts["repair"] / len(frame)
        ),
        "reset_fraction": float(
            action_counts["reset"] / len(frame)
        ),
        "mean_reset_probability": float(
            frame["certificate_reset_probability"].mean()
        ),
        **bootstrap,
    }


def main() -> None:
    required = [
        GENERATOR_SCRIPT,
        B2_SCRIPT,
        CERT_SCRIPT,
        EVAL_HELPER_SCRIPT,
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
        "traffic_stress_generator",
        GENERATOR_SCRIPT,
    )

    b2 = load_module(
        "traffic_stress_b2",
        B2_SCRIPT,
    )

    cert = load_module(
        "traffic_stress_cert",
        CERT_SCRIPT,
    )

    helper = load_module(
        "traffic_stress_helper",
        EVAL_HELPER_SCRIPT,
    )

    # --------------------------------------------------------
    # Load frozen B2 / B2.1.
    # --------------------------------------------------------
    artifact = torch.load(
        B2_ARTIFACT,
        map_location=b2.DEVICE,
        weights_only=False,
    )

    model = b2.TQR3B2().to(b2.DEVICE)
    model.load_state_dict(
        artifact["model_state_dict"]
    )
    model.eval()

    context_mean = artifact["context_mean"]
    context_scale = artifact["context_scale"]

    kappa = float(artifact["selected_kappa"])
    tau = float(artifact["selected_tau"])

    frozen_calibration = pd.read_csv(
        B2_CALIBRATION
    )

    calibration_parameters = b2.fit_affine_calibration(
        frozen_calibration
    )

    certificate_artifact = joblib.load(
        CERT_ARTIFACT
    )

    certificate_model = certificate_artifact["model"]
    certificate_feature_columns = certificate_artifact[
        "feature_columns"
    ]
    certificate_threshold = float(
        certificate_artifact["threshold"]
    )

    # --------------------------------------------------------
    # Build causal real-traffic context from development interval.
    # --------------------------------------------------------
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

    print(
        "\n===== FROZEN B2.2 MECHANISM STRESS ====="
    )
    print("Scope: development-only fresh mechanism realizations")
    print("Confirmatory split accessed: no")
    print(f"valid anchors={len(valid_anchors)}")
    print(
        f"frozen B2 kappa={kappa}, tau={tau}; "
        f"frozen certificate threshold={certificate_threshold}"
    )

    snapshot_times = sorted(
        set(
            np.concatenate(
                [
                    valid_anchors - 1,
                    valid_anchors
                    - generator.LOCAL_STEPS
                    - 1,
                ]
            ).tolist()
        )
    )

    print(
        f"building {len(snapshot_times)} causal relation snapshots..."
    )

    snapshots = base.build_dynamic_relation_snapshots(
        innovation=innovation,
        static_relation=static_relation,
        edge_target=edge_target,
        edge_source=edge_source,
        snapshot_times=snapshot_times,
    )

    conditions = []

    # Repair-strength sweep: only repairable mechanism changes.
    for value in REPAIR_STRENGTH_GRID:
        conditions.append(
            {
                "condition": f"repair_strength_{value:.2f}",
                "axis": "repair_strength",
                "parameter": value,
                "regime": "repair",
                "repair_strength": value,
                "reset_strength": DEFAULT_RESET_STRENGTH,
                "background_weight": DEFAULT_BACKGROUND_WEIGHT,
            }
        )

    # Reset-strength sweep: only broad non-repairable changes.
    for value in RESET_STRENGTH_GRID:
        conditions.append(
            {
                "condition": f"reset_strength_{value:.2f}",
                "axis": "reset_strength",
                "parameter": value,
                "regime": "reset",
                "repair_strength": DEFAULT_REPAIR_STRENGTH,
                "reset_strength": value,
                "background_weight": DEFAULT_BACKGROUND_WEIGHT,
            }
        )

    # Observation/background stress: all three mechanism states.
    for value in BACKGROUND_WEIGHT_GRID:
        for regime in ACTIONS:
            conditions.append(
                {
                    "condition": (
                        f"background_weight_{value:.2f}_{regime}"
                    ),
                    "axis": "background_weight",
                    "parameter": value,
                    "regime": regime,
                    "repair_strength": DEFAULT_REPAIR_STRENGTH,
                    "reset_strength": DEFAULT_RESET_STRENGTH,
                    "background_weight": value,
                }
            )

    summary_rows = []
    acceptance_rows = []
    episode_frames = []

    original_repair_strength = generator.REPAIR_STRENGTH
    original_reset_strength = generator.RESET_STRENGTH
    original_background_weight = (
        generator.BACKGROUND_RESIDUAL_WEIGHT
    )

    try:
        for condition_index, condition in enumerate(
            conditions
        ):
            set_generator_strengths(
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
                f"\n[{condition_index + 1}/{len(conditions)}] "
                f"{condition['condition']}"
            )

            episodes, acceptance = generate_condition(
                generator=generator,
                regime=condition["regime"],
                condition_name=condition["condition"],
                axis=condition["axis"],
                parameter_value=condition["parameter"],
                valid_anchors=valid_anchors,
                snapshots=snapshots,
                residual=residual,
                innovation=innovation,
                values=values,
                timestamps=timestamps,
                edge_target=edge_target,
                edge_source=edge_source,
                seed=SEED + 10000 * condition_index,
            )

            acceptance_rows.append(acceptance)

            if len(episodes) < EPISODES_PER_CONDITION:
                print(
                    "  [SKIP] insufficient accepted episodes: "
                    f"{len(episodes)}/{EPISODES_PER_CONDITION}"
                )
                continue

            arrays = build_arrays(
                episodes,
                edge_target=edge_target,
                edge_source=edge_source,
            )

            local_metadata = build_metadata(episodes)

            result = evaluate_frozen_b22(
                b2=b2,
                cert=cert,
                helper=helper,
                arrays=arrays,
                metadata=local_metadata,
                model=model,
                context_mean=context_mean,
                context_scale=context_scale,
                calibration_parameters=calibration_parameters,
                kappa=kappa,
                tau=tau,
                certificate_model=certificate_model,
                certificate_feature_columns=(
                    certificate_feature_columns
                ),
                certificate_threshold=certificate_threshold,
            )

            result["condition"] = condition["condition"]
            result["axis"] = condition["axis"]
            result["parameter"] = condition["parameter"]
            result["intended_regime"] = condition["regime"]

            episode_frames.append(result)

            summary_rows.append(
                summarize_condition(
                    result,
                    condition=condition["condition"],
                    axis=condition["axis"],
                    parameter=condition["parameter"],
                    regime=condition["regime"],
                    bootstrap_seed=SEED + condition_index,
                )
            )

            print(
                f"  policy-minus-reset="
                f"{result['b22_policy_minus_reset'].mean():.6f}; "
                f"action-accuracy="
                f"{np.mean(result['b22_action'] == result['oracle_action']):.4f}; "
                f"mean-reset-prob="
                f"{result['reset_probability'].mean():.4f}"
            )

    finally:
        set_generator_strengths(
            generator,
            repair_strength=original_repair_strength,
            reset_strength=original_reset_strength,
            background_weight=original_background_weight,
        )

    summary = pd.DataFrame(summary_rows)
    acceptance = pd.DataFrame(acceptance_rows)

    if len(episode_frames) == 0:
        raise RuntimeError(
            "No stress condition produced enough episodes."
        )

    episodes = pd.concat(
        episode_frames,
        ignore_index=True,
    )

    summary.to_csv(
        OUT_DIR / "stress_summary.csv",
        index=False,
    )

    acceptance.to_csv(
        OUT_DIR / "stress_acceptance.csv",
        index=False,
    )

    episodes.to_csv(
        OUT_DIR / "stress_episode_predictions.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Development-only robustness stress. "
            "No confirmatory split accessed."
        ),
        "frozen_models": {
            "b2_artifact": str(B2_ARTIFACT),
            "certificate_artifact": str(CERT_ARTIFACT),
            "b2_kappa": kappa,
            "b2_tau": tau,
            "certificate_threshold": certificate_threshold,
        },
        "mechanism_axes": {
            "repair_strength": REPAIR_STRENGTH_GRID,
            "reset_strength": RESET_STRENGTH_GRID,
            "background_weight": BACKGROUND_WEIGHT_GRID,
        },
        "episodes_per_condition": EPISODES_PER_CONDITION,
        "acceptance_rule": (
            "Same strict intended-regime equals oracle action and "
            "minimum-margin generator rule as the frozen benchmark."
        ),
        "interpretation": (
            "Conditional robustness among accepted mechanism "
            "realizations; not an additional confirmation test."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== B2.2 STRESS ACCEPTANCE =====")
    print(
        acceptance
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2.2 STRESS SUMMARY =====")
    print(
        summary
        .sort_values(["axis", "parameter"])
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2.2 STRESS PHASE VIEW =====")
    phase_columns = [
        "axis",
        "parameter",
        "intended_regime",
        "n",
        "mean_oracle_margin",
        "retrieve_fraction",
        "repair_fraction",
        "reset_fraction",
        "mean_reset_probability",
        "mean_policy_minus_reset",
        "bootstrap_ci_95_lower",
        "bootstrap_ci_95_upper",
    ]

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
