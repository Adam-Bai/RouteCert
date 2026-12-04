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

CONFIRM_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_semireal_tqr3_confirmatory_v1"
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
    / "traffic_b22_confirmatory_evaluation_v1"
)

ARRAY_PATH = CONFIRM_DIR / "confirmatory_episodes.npz"
META_PATH = CONFIRM_DIR / "confirmatory_metadata.csv"

B2_ARTIFACT = B2_DIR / "frozen_b2_artifact.pt"
B2_CALIBRATION = B2_DIR / "calibration_policy.csv"

CERT_ARTIFACT = (
    CERT_DIR / "frozen_b21_certificate.joblib"
)

BOOTSTRAP_REPEATS = 5000
SEED = 20261203
EPS = 1e-8

ACTIONS = ["retrieve", "repair", "reset"]


def load_module(name: str, path: Path):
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


def day_block_bootstrap(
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
        raise RuntimeError(
            "Need at least five day blocks."
        )

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    boot = np.empty(
        BOOTSTRAP_REPEATS,
        dtype=np.float64,
    )

    for i in range(BOOTSTRAP_REPEATS):
        sampled = rng.integers(
            0,
            n_days,
            size=n_days,
        )

        boot[i] = daily[sampled].mean()

    lower, upper = np.quantile(
        boot,
        [0.025, 0.975],
    )

    return {
        "metric": metric,
        "mean_anchor_level": float(frame[metric].mean()),
        "median_anchor_level": float(frame[metric].median()),
        "mean_day_level": float(daily.mean()),
        "bootstrap_ci_95_lower": float(lower),
        "bootstrap_ci_95_upper": float(upper),
        "n_anchors": int(len(frame)),
        "n_day_blocks": int(len(daily)),
        "bootstrap_repeats": int(BOOTSTRAP_REPEATS),
    }


def action_summary(
    frame: pd.DataFrame,
    action_column: str,
    prefix: str,
) -> dict:
    counts = (
        frame[action_column]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    return {
        "policy": prefix,
        "n_episodes": int(len(frame)),
        "mean_policy_minus_reset": float(
            frame[f"{prefix}_policy_minus_reset"].mean()
        ),
        "mean_policy_regret": float(
            frame[f"{prefix}_policy_regret"].mean()
        ),
        "action_accuracy": float(
            np.mean(
                frame[action_column]
                == frame["oracle_action"]
            )
        ),
        "retrieve_fraction": float(
            counts["retrieve"] / len(frame)
        ),
        "repair_fraction": float(
            counts["repair"] / len(frame)
        ),
        "reset_fraction": float(
            counts["reset"] / len(frame)
        ),
        "reset_recall": float(
            np.mean(
                frame.loc[
                    frame["oracle_action"].eq("reset"),
                    action_column,
                ].eq("reset")
            )
        ),
        "false_reset_rate": float(
            np.mean(
                frame.loc[
                    ~frame["oracle_action"].eq("reset"),
                    action_column,
                ].eq("reset")
            )
        ),
    }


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


def main() -> None:
    required_paths = [
        B2_SCRIPT,
        CERT_SCRIPT,
        ARRAY_PATH,
        META_PATH,
        B2_ARTIFACT,
        B2_CALIBRATION,
        CERT_ARTIFACT,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    b2 = load_module(
        "frozen_b2_module",
        B2_SCRIPT,
    )

    cert = load_module(
        "frozen_certificate_module",
        CERT_SCRIPT,
    )

    archive = np.load(
        ARRAY_PATH,
        allow_pickle=False,
    )

    arrays = {
        key: archive[key]
        for key in archive.files
    }

    metadata = pd.read_csv(META_PATH)
    metadata = metadata.sort_values(
        "episode_id"
    ).reset_index(drop=True)

    if not np.array_equal(
        metadata["episode_id"].to_numpy(),
        np.arange(len(metadata)),
    ):
        raise RuntimeError(
            "Confirmatory metadata is not aligned "
            "with archive row order."
        )

    # --------------------------------------------------------
    # Load frozen B2.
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

    # The affine risk calibration was fit only on the frozen
    # B2 calibration split. Reconstruct it exactly from that
    # frozen calibration artifact, not from confirmation data.
    frozen_calibration = pd.read_csv(
        B2_CALIBRATION
    )

    calibration_parameters = b2.fit_affine_calibration(
        frozen_calibration
    )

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

    b2_policy["b2_action"] = (
        b2_policy["predicted_action"]
    )

    # --------------------------------------------------------
    # Load frozen B2.1 certificate.
    # --------------------------------------------------------
    certificate_artifact = joblib.load(
        CERT_ARTIFACT
    )

    certificate_model = certificate_artifact["model"]
    feature_columns = certificate_artifact[
        "feature_columns"
    ]
    certificate_threshold = float(
        certificate_artifact["threshold"]
    )

    certificate_feature = build_certificate_feature_table(
        cert=cert,
        arrays=arrays,
        metadata=metadata,
    )

    missing_features = [
        name
        for name in feature_columns
        if name not in certificate_feature.columns
    ]

    if missing_features:
        raise RuntimeError(
            "Confirmatory certificate features missing: "
            f"{missing_features}"
        )

    certificate_feature["reset_probability"] = (
        certificate_model.predict_proba(
            certificate_feature[feature_columns]
        )[:, 1]
    )

    certificate_feature["predicted_reset"] = (
        certificate_feature["reset_probability"]
        >= certificate_threshold
    ).astype(int)

    # --------------------------------------------------------
    # Frozen B2.2 composition.
    # --------------------------------------------------------
    frame = b2_policy.merge(
        certificate_feature[
            [
                "episode_id",
                "reset_probability",
                "predicted_reset",
            ]
        ],
        on="episode_id",
        how="inner",
        validate="one_to_one",
    )

    if len(frame) != len(metadata):
        raise RuntimeError(
            "Incomplete B2/certificate merge."
        )

    frame["b22_action"] = np.where(
        frame["predicted_reset"].eq(1),
        "reset",
        frame["b2_action"],
    )

    frame = add_policy_losses(
        frame,
        action_column="b2_action",
        prefix="b2",
    )

    frame = add_policy_losses(
        frame,
        action_column="b22_action",
        prefix="b22",
    )

    # --------------------------------------------------------
    # Results.
    # --------------------------------------------------------
    summary = pd.DataFrame(
        [
            action_summary(
                frame,
                action_column="b2_action",
                prefix="b2",
            ),
            action_summary(
                frame,
                action_column="b22_action",
                prefix="b22",
            ),
        ]
    )

    bootstrap = pd.DataFrame(
        [
            {
                "policy": "b2",
                **day_block_bootstrap(
                    frame,
                    metric="b2_policy_minus_reset",
                    seed=SEED + 1,
                ),
            },
            {
                "policy": "b22",
                **day_block_bootstrap(
                    frame,
                    metric="b22_policy_minus_reset",
                    seed=SEED + 2,
                ),
            },
            {
                "policy": "b2",
                **day_block_bootstrap(
                    frame,
                    metric="b2_policy_regret",
                    seed=SEED + 3,
                ),
            },
            {
                "policy": "b22",
                **day_block_bootstrap(
                    frame,
                    metric="b22_policy_regret",
                    seed=SEED + 4,
                ),
            },
        ]
    )

    confusion_b2 = pd.crosstab(
        frame["oracle_action"],
        frame["b2_action"],
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    confusion_b22 = pd.crosstab(
        frame["oracle_action"],
        frame["b22_action"],
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    profile_rows = []

    for regime, subset in frame.groupby(
        "intended_regime",
        sort=True,
    ):
        for action_column, prefix in [
            ("b2_action", "b2"),
            ("b22_action", "b22"),
        ]:
            profile_rows.append(
                {
                    "regime": regime,
                    "policy": prefix,
                    "n": int(len(subset)),
                    "action_accuracy": float(
                        np.mean(
                            subset[action_column]
                            == subset["oracle_action"]
                        )
                    ),
                    "mean_policy_minus_reset": float(
                        subset[
                            f"{prefix}_policy_minus_reset"
                        ].mean()
                    ),
                    "mean_policy_regret": float(
                        subset[
                            f"{prefix}_policy_regret"
                        ].mean()
                    ),
                    "predicted_reset_fraction": float(
                        np.mean(
                            subset[action_column].eq("reset")
                        )
                    ),
                    "mean_reset_probability": float(
                        subset["reset_probability"].mean()
                    ),
                }
            )

    regime_profile = pd.DataFrame(profile_rows)

    changed = frame[
        frame["b2_action"] != frame["b22_action"]
    ].copy()

    changed_summary = (
        changed.groupby(
            ["oracle_action", "b2_action", "b22_action"],
            dropna=False,
        )
        .agg(
            n=("episode_id", "size"),
            mean_b2_minus_reset=(
                "b2_policy_minus_reset",
                "mean",
            ),
            mean_b22_minus_reset=(
                "b22_policy_minus_reset",
                "mean",
            ),
            mean_delta=(
                "b22_policy_minus_reset",
                lambda x: float(
                    np.mean(
                        x.to_numpy()
                        - changed.loc[
                            x.index,
                            "b2_policy_minus_reset",
                        ].to_numpy()
                    )
                ),
            ),
            mean_reset_probability=(
                "reset_probability",
                "mean",
            ),
        )
        .reset_index()
    )

    frame.to_csv(
        OUT_DIR / "confirmatory_frozen_policy.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "confirmatory_policy_summary.csv",
        index=False,
    )

    bootstrap.to_csv(
        OUT_DIR / "confirmatory_day_block_bootstrap.csv",
        index=False,
    )

    confusion_b2.to_csv(
        OUT_DIR / "confirmatory_b2_confusion.csv"
    )

    confusion_b22.to_csv(
        OUT_DIR / "confirmatory_b22_confusion.csv"
    )

    regime_profile.to_csv(
        OUT_DIR / "confirmatory_regime_profile.csv",
        index=False,
    )

    changed_summary.to_csv(
        OUT_DIR / "confirmatory_gate_changes.csv",
        index=False,
    )

    protocol = {
        "evaluation": (
            "One-shot post-design confirmatory evaluation"
        ),
        "b2_model": str(B2_ARTIFACT),
        "certificate_model": str(CERT_ARTIFACT),
        "b2_policy_kappa": kappa,
        "b2_policy_tau": tau,
        "certificate_threshold": certificate_threshold,
        "training_on_confirmatory": False,
        "calibration_on_confirmatory": False,
        "parameter_selection_on_confirmatory": False,
        "true_graph_as_model_input": False,
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print(
        "\n===== FROZEN B2.2 CONFIRMATORY POLICY SUMMARY ====="
    )
    print(summary.round(6).to_string(index=False))

    print(
        "\n===== FROZEN B2.2 CONFIRMATORY DAY-BLOCK BOOTSTRAP ====="
    )
    print(bootstrap.round(6).to_string(index=False))

    print("\n===== CONFIRMATORY B2 ACTION CONFUSION =====")
    print(confusion_b2.to_string())

    print("\n===== CONFIRMATORY B2.2 ACTION CONFUSION =====")
    print(confusion_b22.to_string())

    print("\n===== CONFIRMATORY REGIME PROFILE =====")
    print(regime_profile.round(6).to_string(index=False))

    print("\n===== CONFIRMATORY GATE CHANGES =====")
    print(changed_summary.round(6).to_string(index=False))

    print(
        "\n[OK] Confirmatory results written to: "
        f"{OUT_DIR}"
    )


if __name__ == "__main__":
    main()
