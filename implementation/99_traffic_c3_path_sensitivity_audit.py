from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]

C3_SCRIPT = (
    ROOT
    / "implementation"
    / "97_traffic_c3_structured_relation_memory_tq_r3.py"
)

CONTRACT_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_raw_contract.npz"
)

METADATA_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_data_contract_metadata.json"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c3_path_sensitivity_audit_v1"
)

EPS = 1e-8


def load_c3_module():
    if not C3_SCRIPT.exists():
        raise FileNotFoundError(C3_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "traffic_c3_module",
        C3_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import C3 script.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def masked_edge_mean(
    matrix: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    matrix: [B, N, N]
    mask:   [N, N]
    output: [B]
    """
    support = mask.unsqueeze(0)
    denominator = support.sum().clamp_min(EPS)

    return (matrix * support).sum(dim=(1, 2)) / denominator


def masked_edge_std(
    matrix: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    support = mask.unsqueeze(0)
    denominator = support.sum().clamp_min(EPS)

    mean = (
        (matrix * support).sum(dim=(1, 2), keepdim=True)
        / denominator
    )

    variance = (
        torch.square(matrix - mean)
        * support
    ).sum(dim=(1, 2)) / denominator

    return torch.sqrt(variance.clamp_min(0.0))


@torch.no_grad()
def diagnostic_collect_branch_outputs(
    module,
    model,
    dataset,
    residual_mean: np.ndarray,
    residual_scale: np.ndarray,
) -> dict[str, np.ndarray]:
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=module.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(module.DEVICE.type == "cuda"),
    )

    model.eval()

    contexts = []

    losses_r = []
    losses_p = []
    losses_z = []

    gamma_mean_full = []
    gamma_mean_road = []
    gamma_std_road = []

    graph_zr_road = []
    graph_pr_road = []
    graph_zp_road = []

    prediction_rp = []
    prediction_zr = []
    prediction_zp = []

    anchors = []
    timestamps = []

    mean_t = torch.from_numpy(
        residual_mean.astype(np.float32)
    ).to(module.DEVICE)

    scale_t = torch.from_numpy(
        residual_scale.astype(np.float32)
    ).to(module.DEVICE)

    support = model.road_support.clone().float()

    diagonal = torch.eye(
        support.shape[0],
        device=support.device,
        dtype=torch.float32,
    )

    support = support * (1.0 - diagonal)

    if float(support.sum()) <= 0:
        raise RuntimeError(
            "No off-diagonal road-supported edges."
        )

    for batch in loader:
        x_residual = batch["x_residual"].to(
            module.DEVICE,
            non_blocking=True,
        )

        x_innovation = batch["x_innovation"].to(
            module.DEVICE,
            non_blocking=True,
        )

        graph_old = batch["graph_old"].to(
            module.DEVICE,
            non_blocking=True,
        )

        graph_local = batch["graph_local"].to(
            module.DEVICE,
            non_blocking=True,
        )

        future_baseline = batch["future_baseline"].to(
            module.DEVICE,
            non_blocking=True,
        )

        y_speed = batch["y_speed"].to(
            module.DEVICE,
            non_blocking=True,
        )

        output = model(
            x_residual=x_residual,
            x_innovation=x_innovation,
            graph_old=graph_old,
            graph_local=graph_local,
        )

        pred_r_norm = output["pred_retrieve"]
        pred_p_norm = output["pred_repair"]
        pred_z_norm = output["pred_reset"]

        graph_repair = output["graph_repair"]
        gamma = output["gamma"]

        def to_speed(
            normalized_residual: torch.Tensor,
        ) -> torch.Tensor:
            return (
                normalized_residual * scale_t
                + mean_t
                + future_baseline
            )

        pred_r = to_speed(pred_r_norm)
        pred_p = to_speed(pred_p_norm)
        pred_z = to_speed(pred_z_norm)

        loss_r = torch.mean(
            torch.square(pred_r - y_speed),
            dim=1,
        )

        loss_p = torch.mean(
            torch.square(pred_p - y_speed),
            dim=1,
        )

        loss_z = torch.mean(
            torch.square(pred_z - y_speed),
            dim=1,
        )

        delta_zr = torch.abs(graph_local - graph_old)
        delta_pr = torch.abs(graph_repair - graph_old)
        delta_zp = torch.abs(graph_local - graph_repair)

        contexts.append(
            output["context"].cpu().numpy()
        )

        losses_r.append(loss_r.cpu().numpy())
        losses_p.append(loss_p.cpu().numpy())
        losses_z.append(loss_z.cpu().numpy())

        gamma_mean_full.append(
            gamma.mean(dim=(1, 2)).cpu().numpy()
        )

        gamma_mean_road.append(
            masked_edge_mean(gamma, support)
            .cpu()
            .numpy()
        )

        gamma_std_road.append(
            masked_edge_std(gamma, support)
            .cpu()
            .numpy()
        )

        graph_zr_road.append(
            masked_edge_mean(delta_zr, support)
            .cpu()
            .numpy()
        )

        graph_pr_road.append(
            masked_edge_mean(delta_pr, support)
            .cpu()
            .numpy()
        )

        graph_zp_road.append(
            masked_edge_mean(delta_zp, support)
            .cpu()
            .numpy()
        )

        prediction_rp.append(
            torch.mean(
                torch.abs(pred_r - pred_p),
                dim=1,
            ).cpu().numpy()
        )

        prediction_zr.append(
            torch.mean(
                torch.abs(pred_z - pred_r),
                dim=1,
            ).cpu().numpy()
        )

        prediction_zp.append(
            torch.mean(
                torch.abs(pred_z - pred_p),
                dim=1,
            ).cpu().numpy()
        )

        anchors.append(
            batch["anchor"].cpu().numpy()
        )

        timestamps.append(
            batch["timestamp_ns"].cpu().numpy()
        )

    return {
        "context": np.concatenate(contexts),

        "loss_retrieve": np.concatenate(losses_r),
        "loss_repair": np.concatenate(losses_p),
        "loss_reset": np.concatenate(losses_z),

        # Compatibility alias required by the original C3 evaluator.
        "gamma_mean": np.concatenate(gamma_mean_full),

        # Full-matrix average is retained only for diagnosis.
        "gamma_mean_full": np.concatenate(gamma_mean_full),

        # Road-supported-edge statistics are the scientifically relevant
        # repair-gate quantities.
        "gamma_mean_road": np.concatenate(gamma_mean_road),
        "gamma_std_road": np.concatenate(gamma_std_road),

        "graph_local_minus_old_road": np.concatenate(
            graph_zr_road
        ),

        "graph_repair_minus_old_road": np.concatenate(
            graph_pr_road
        ),

        "graph_local_minus_repair_road": np.concatenate(
            graph_zp_road
        ),

        "prediction_repair_minus_retrieve": np.concatenate(
            prediction_rp
        ),

        "prediction_reset_minus_retrieve": np.concatenate(
            prediction_zr
        ),

        "prediction_reset_minus_repair": np.concatenate(
            prediction_zp
        ),

        "anchor": np.concatenate(anchors),
        "timestamp_ns": np.concatenate(timestamps),
    }


def diagnostic_evaluate_policy(
    module,
    original_evaluate,
    action_value_head,
    evaluation: dict[str, np.ndarray],
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    target_scale: float,
    fold_name: str,
) -> pd.DataFrame:
    output = original_evaluate(
        action_value_head=action_value_head,
        evaluation=evaluation,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        target_scale=target_scale,
        fold_name=fold_name,
    )

    diagnostic_keys = [
        "gamma_mean_full",
        "gamma_mean_road",
        "gamma_std_road",
        "graph_local_minus_old_road",
        "graph_repair_minus_old_road",
        "graph_local_minus_repair_road",
        "prediction_repair_minus_retrieve",
        "prediction_reset_minus_retrieve",
        "prediction_reset_minus_repair",
    ]

    for key in diagnostic_keys:
        output[key] = evaluation[key]

    return output


def cohen_d(
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    if len(first) < 2 or len(second) < 2:
        return np.nan

    pooled = np.sqrt(
        0.5
        * (
            np.var(first, ddof=1)
            + np.var(second, ddof=1)
        )
    )

    return float(
        (np.mean(first) - np.mean(second))
        / max(pooled, EPS)
    )


def main() -> None:
    for path in [
        C3_SCRIPT,
        CONTRACT_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    module = load_c3_module()

    original_collect = module.collect_branch_outputs
    original_evaluate = module.evaluate_policy

    def patched_collect(
        model,
        dataset,
        residual_mean,
        residual_scale,
    ):
        return diagnostic_collect_branch_outputs(
            module=module,
            model=model,
            dataset=dataset,
            residual_mean=residual_mean,
            residual_scale=residual_scale,
        )

    def patched_evaluate(
        action_value_head,
        evaluation,
        feature_mean,
        feature_scale,
        target_scale,
        fold_name,
    ):
        return diagnostic_evaluate_policy(
            module=module,
            original_evaluate=original_evaluate,
            action_value_head=action_value_head,
            evaluation=evaluation,
            feature_mean=feature_mean,
            feature_scale=feature_scale,
            target_scale=target_scale,
            fold_name=fold_name,
        )

    module.collect_branch_outputs = patched_collect
    module.evaluate_policy = patched_evaluate

    module.set_seed(module.SEED)

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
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
        "\n===== TRAFFIC-C3 PATH SENSITIVITY AUDIT ====="
    )
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print(
        "This reruns C3 only to expose graph-path and "
        "branch-output sensitivity diagnostics."
    )
    print(f"Device: {module.DEVICE}")

    baseline, prior_weekly_count = (
        module.causal_weekly_baseline(
            values=values,
            timestamps=timestamps,
        )
    )

    residual = values - baseline

    fast = module.causal_ema(
        values=residual,
        span=6,
    )

    slow = module.causal_ema(
        values=residual,
        span=48,
    )

    innovation = fast - slow

    (
        static_relation,
        road_support,
        edge_target,
        edge_source,
    ) = module.build_static_relation(
        static_adjacency=static_adjacency
    )

    first_anchor = (
        module.OLDER_HISTORY_STEPS
        + module.LOCAL_STEPS
        + module.INPUT_STEPS
        + max(module.LAG_STEPS)
    )

    candidates = np.arange(
        first_anchor,
        train_end - module.HORIZON,
        module.ANCHOR_STRIDE,
        dtype=np.int64,
    )

    valid = candidates[
        (
            prior_weekly_count[candidates]
            >= module.MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
        & (
            prior_weekly_count[
                candidates + module.HORIZON
            ]
            >= module.MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
    ]

    snapshot_times = sorted(
        set(
            np.concatenate(
                [
                    valid - 1,
                    valid - module.LOCAL_STEPS - 1,
                ]
            ).tolist()
        )
    )

    snapshots = module.build_dynamic_relation_snapshots(
        innovation=innovation,
        static_relation=static_relation,
        edge_target=edge_target,
        edge_source=edge_source,
        snapshot_times=snapshot_times,
    )

    store = module.build_sample_store(
        values=values,
        baseline=baseline,
        residual=residual,
        innovation=innovation,
        prior_weekly_count=prior_weekly_count,
        timestamps=timestamps,
        train_end=train_end,
        snapshots=snapshots,
    )

    all_predictions = []

    n_samples = len(store.anchors)

    for (
        fold_name,
        train_fraction,
        calibration_fraction,
        evaluation_fraction,
    ) in module.ROLLING_FOLDS:
        train_stop = int(
            np.floor(n_samples * train_fraction)
        )

        calibration_stop = int(
            np.floor(
                n_samples * calibration_fraction
            )
        )

        evaluation_stop = int(
            np.floor(
                n_samples * evaluation_fraction
            )
        )

        prediction = module.run_fold(
            fold_name=fold_name,
            train_indices=np.arange(
                0,
                train_stop,
                dtype=np.int64,
            ),
            calibration_indices=np.arange(
                train_stop,
                calibration_stop,
                dtype=np.int64,
            ),
            evaluation_indices=np.arange(
                calibration_stop,
                evaluation_stop,
                dtype=np.int64,
            ),
            store=store,
            static_relation=static_relation,
            road_support=road_support,
        )

        all_predictions.append(prediction)

    oof = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    sensitivity_columns = [
        "gamma_mean_full",
        "gamma_mean_road",
        "gamma_std_road",
        "graph_local_minus_old_road",
        "graph_repair_minus_old_road",
        "graph_local_minus_repair_road",
        "prediction_repair_minus_retrieve",
        "prediction_reset_minus_retrieve",
        "prediction_reset_minus_repair",
    ]

    oracle_profile = (
        oof.groupby(
            ["fold", "oracle_action"],
            dropna=False,
        )[sensitivity_columns]
        .mean()
        .reset_index()
    )

    predicted_profile = (
        oof.groupby(
            ["fold", "predicted_action"],
            dropna=False,
        )[sensitivity_columns]
        .mean()
        .reset_index()
    )

    contrast_rows = []

    for fold_name, subset in oof.groupby(
        "fold",
        sort=True,
    ):
        repair = subset[
            subset["oracle_action"].eq("repair")
        ]

        nonrepair = subset[
            ~subset["oracle_action"].eq("repair")
        ]

        for metric in sensitivity_columns:
            contrast_rows.append(
                {
                    "fold": fold_name,
                    "metric": metric,
                    "repair_mean": float(repair[metric].mean()),
                    "nonrepair_mean": float(
                        nonrepair[metric].mean()
                    ),
                    "repair_minus_nonrepair": float(
                        repair[metric].mean()
                        - nonrepair[metric].mean()
                    ),
                    "cohen_d_repair_vs_nonrepair": cohen_d(
                        repair[metric].to_numpy(),
                        nonrepair[metric].to_numpy(),
                    ),
                    "n_repair": int(len(repair)),
                    "n_nonrepair": int(len(nonrepair)),
                }
            )

    contrast = pd.DataFrame(contrast_rows)

    action_sensitivity = (
        oof.groupby(
            ["fold", "oracle_action"],
            dropna=False,
        )
        .agg(
            n=("oracle_action", "size"),
            mean_loss_retrieve=("loss_retrieve", "mean"),
            mean_loss_repair=("loss_repair", "mean"),
            mean_loss_reset=("loss_reset", "mean"),
            mean_policy_minus_reset=(
                "policy_minus_reset_loss",
                "mean",
            ),
            mean_gamma_road=("gamma_mean_road", "mean"),
            mean_graph_rp=(
                "graph_repair_minus_old_road",
                "mean",
            ),
            mean_pred_rp=(
                "prediction_repair_minus_retrieve",
                "mean",
            ),
            mean_pred_zr=(
                "prediction_reset_minus_retrieve",
                "mean",
            ),
        )
        .reset_index()
    )

    oof.to_csv(
        OUT_DIR / "rolling_oof_path_sensitivity.csv",
        index=False,
    )

    oracle_profile.to_csv(
        OUT_DIR / "path_sensitivity_by_oracle.csv",
        index=False,
    )

    predicted_profile.to_csv(
        OUT_DIR / "path_sensitivity_by_predicted_action.csv",
        index=False,
    )

    contrast.to_csv(
        OUT_DIR / "repair_vs_nonrepair_path_contrasts.csv",
        index=False,
    )

    action_sensitivity.to_csv(
        OUT_DIR / "action_path_summary.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Train-only forensic rerun of Traffic-C3 "
            "with relation-path sensitivity outputs."
        ),
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "purpose": [
            "Measure active-road-edge repair gate magnitude.",
            "Measure old/local/repair relation separation.",
            "Measure branch output separation.",
            "Determine whether C3.1 should modify repair geometry "
            "or focus on joint action-aware value learning.",
        ],
        "note": (
            "No model selection or policy selection is performed."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== C3 PATH SENSITIVITY BY ORACLE =====")
    print(
        oracle_profile
        .round(6)
        .to_string(index=False)
    )

    print("\n===== C3 PATH SENSITIVITY BY PREDICTED ACTION =====")
    print(
        predicted_profile
        .round(6)
        .to_string(index=False)
    )

    print("\n===== C3 REPAIR VS NON-REPAIR CONTRASTS =====")
    ranked = contrast.reindex(
        contrast[
            "cohen_d_repair_vs_nonrepair"
        ]
        .abs()
        .sort_values(ascending=False)
        .index
    )

    print(
        ranked.head(20)
        .round(6)
        .to_string(index=False)
    )

    print("\n===== C3 ACTION-PATH SUMMARY =====")
    print(
        action_sensitivity
        .round(6)
        .to_string(index=False)
    )

    print("\n===== C3 PATH SANITY =====")
    print(
        f"OOF anchors={len(oof)}, "
        f"active road support edges="
        f"{int(np.sum(road_support) - len(road_support))}"
    )
    print(
        "Interpretation: "
        "road-edge gamma must be read from gamma_mean_road, "
        "not gamma_mean_full."
    )

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
