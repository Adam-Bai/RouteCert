from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]

BASE_SCRIPT = (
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
    / "traffic_c3_1_joint_action_aware_tq_r3_v1"
)

# ============================================================
# C3.1 fixed train-only exploratory protocol.
# No outer validation. No outer test.
# ============================================================

SEED = 20261103

PREDICTOR_EPOCHS = 45
BATCH_SIZE = 16
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 1e-4

LAMBDA_VALUE = 0.60
LAMBDA_SIGN = 0.25
LAMBDA_SAFE = 0.20

# Normalized loss-difference thresholds.
# These define a practical rather than infinitesimal gain.
GAIN_MARGIN = 0.08
SAFE_MARGIN = 0.05

# Selection threshold is selected only on each fold calibration interval.
THRESHOLD_GRID = [
    0.00,
    0.02,
    0.04,
    0.06,
    0.08,
    0.10,
    0.15,
    0.20,
    0.30,
    0.40,
]

EPS = 1e-8
DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("cpu")
)


def load_base_module():
    if not BASE_SCRIPT.exists():
        raise FileNotFoundError(BASE_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "traffic_c3_base",
        BASE_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import C3 base module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class JointActionAwareModel(nn.Module):
    """
    Shared structured-relation predictor plus jointly trained heads:

      d_R ≈ loss_R - loss_Z
      d_P ≈ loss_P - loss_Z

    and two safety heads:

      s_R ≈ I(loss_R < loss_Z - gain_margin)
      s_P ≈ I(loss_P < loss_Z - gain_margin)

    The predictor and value pathway are optimized together.
    """

    def __init__(self, base_predictor: nn.Module) -> None:
        super().__init__()

        self.predictor = base_predictor

        context_dim = (
            4 * base_predictor.node_gru.hidden_size
            + 4
        )

        hidden = base_predictor.node_gru.hidden_size

        self.value_head = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 2),
        )

        self.safety_head = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 2),
        )

    def forward(self, **kwargs):
        output = self.predictor(**kwargs)

        context = output["context"]

        output["relative_value"] = self.value_head(context)
        output["safe_gain_logit"] = self.safety_head(context)

        return output


def inverse_to_speed(
    normalized_residual: torch.Tensor,
    residual_mean: torch.Tensor,
    residual_scale: torch.Tensor,
    future_baseline: torch.Tensor,
) -> torch.Tensor:
    return (
        normalized_residual * residual_scale
        + residual_mean
        + future_baseline
    )


def normalized_relative_targets(
    branch_loss_r: torch.Tensor,
    branch_loss_p: torch.Tensor,
    branch_loss_z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Uses per-batch robust scale to stabilize joint relative-value
    training while retaining branch-loss sign.

    Targets are detached so branch forecast losses cannot be
    manipulated merely to satisfy the value head.
    """
    raw = torch.stack(
        [
            branch_loss_r - branch_loss_z,
            branch_loss_p - branch_loss_z,
        ],
        dim=1,
    )

    scale = raw.detach().std().clamp_min(1.0)

    target = (raw / scale).detach()

    return target, raw.detach(), scale.detach()


def train_joint_model(
    model: JointActionAwareModel,
    dataset,
    residual_mean: np.ndarray,
    residual_scale: np.ndarray,
    fold_name: str,
) -> None:
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    mean_t = torch.from_numpy(
        residual_mean.astype(np.float32)
    ).to(DEVICE)

    scale_t = torch.from_numpy(
        residual_scale.astype(np.float32)
    ).to(DEVICE)

    for epoch in range(1, PREDICTOR_EPOCHS + 1):
        model.train()

        history = {
            "total": [],
            "forecast": [],
            "value": [],
            "sign": [],
            "safe": [],
        }

        for batch in loader:
            x_residual = batch["x_residual"].to(
                DEVICE,
                non_blocking=True,
            )

            x_innovation = batch["x_innovation"].to(
                DEVICE,
                non_blocking=True,
            )

            target_residual_norm = batch[
                "y_residual_norm"
            ].to(
                DEVICE,
                non_blocking=True,
            )

            y_speed = batch["y_speed"].to(
                DEVICE,
                non_blocking=True,
            )

            future_baseline = batch[
                "future_baseline"
            ].to(
                DEVICE,
                non_blocking=True,
            )

            graph_old = batch["graph_old"].to(
                DEVICE,
                non_blocking=True,
            )

            graph_local = batch["graph_local"].to(
                DEVICE,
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

            forecast_r = F.mse_loss(
                pred_r_norm,
                target_residual_norm,
            )

            forecast_p = F.mse_loss(
                pred_p_norm,
                target_residual_norm,
            )

            forecast_z = F.mse_loss(
                pred_z_norm,
                target_residual_norm,
            )

            forecast_loss = (
                forecast_r + forecast_p + forecast_z
            ) / 3.0

            pred_r_speed = inverse_to_speed(
                pred_r_norm,
                mean_t,
                scale_t,
                future_baseline,
            )

            pred_p_speed = inverse_to_speed(
                pred_p_norm,
                mean_t,
                scale_t,
                future_baseline,
            )

            pred_z_speed = inverse_to_speed(
                pred_z_norm,
                mean_t,
                scale_t,
                future_baseline,
            )

            loss_r = torch.mean(
                torch.square(pred_r_speed - y_speed),
                dim=1,
            )

            loss_p = torch.mean(
                torch.square(pred_p_speed - y_speed),
                dim=1,
            )

            loss_z = torch.mean(
                torch.square(pred_z_speed - y_speed),
                dim=1,
            )

            relative_target, raw_relative, _ = (
                normalized_relative_targets(
                    loss_r,
                    loss_p,
                    loss_z,
                )
            )

            predicted_relative = output["relative_value"]

            value_loss = F.smooth_l1_loss(
                predicted_relative,
                relative_target,
            )

            # Sign ranking only for cases whose realized relative
            # branch loss is materially away from zero.
            sign_mask = (
                torch.abs(relative_target)
                > GAIN_MARGIN
            ).float()

            sign_target = (
                relative_target < 0.0
            ).float()

            sign_raw = F.binary_cross_entropy_with_logits(
                -predicted_relative,
                sign_target,
                reduction="none",
            )

            sign_loss = (
                sign_raw * sign_mask
            ).sum() / sign_mask.sum().clamp_min(1.0)

            # Explicitly supervise whether each non-reset action
            # yields a meaningful realized gain over Reset.
            safe_target = (
                relative_target < -SAFE_MARGIN
            ).float()

            safety_loss = F.binary_cross_entropy_with_logits(
                output["safe_gain_logit"],
                safe_target,
            )

            total_loss = (
                forecast_loss
                + LAMBDA_VALUE * value_loss
                + LAMBDA_SIGN * sign_loss
                + LAMBDA_SAFE * safety_loss
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            history["total"].append(
                float(total_loss.detach().cpu())
            )

            history["forecast"].append(
                float(forecast_loss.detach().cpu())
            )

            history["value"].append(
                float(value_loss.detach().cpu())
            )

            history["sign"].append(
                float(sign_loss.detach().cpu())
            )

            history["safe"].append(
                float(safety_loss.detach().cpu())
            )

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"[{fold_name}] joint epoch "
                f"{epoch:03d}/{PREDICTOR_EPOCHS} "
                f"total={np.mean(history['total']):.5f} "
                f"forecast={np.mean(history['forecast']):.5f} "
                f"value={np.mean(history['value']):.5f} "
                f"sign={np.mean(history['sign']):.5f} "
                f"safe={np.mean(history['safe']):.5f}"
            )


@torch.no_grad()
def collect_joint_outputs(
    model: JointActionAwareModel,
    dataset,
    residual_mean: np.ndarray,
    residual_scale: np.ndarray,
) -> pd.DataFrame:
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    mean_t = torch.from_numpy(
        residual_mean.astype(np.float32)
    ).to(DEVICE)

    scale_t = torch.from_numpy(
        residual_scale.astype(np.float32)
    ).to(DEVICE)

    rows = []

    model.eval()

    for batch in loader:
        x_residual = batch["x_residual"].to(DEVICE)
        x_innovation = batch["x_innovation"].to(DEVICE)
        graph_old = batch["graph_old"].to(DEVICE)
        graph_local = batch["graph_local"].to(DEVICE)

        y_speed = batch["y_speed"].to(DEVICE)
        future_baseline = batch["future_baseline"].to(DEVICE)

        output = model(
            x_residual=x_residual,
            x_innovation=x_innovation,
            graph_old=graph_old,
            graph_local=graph_local,
        )

        pred_r = inverse_to_speed(
            output["pred_retrieve"],
            mean_t,
            scale_t,
            future_baseline,
        )

        pred_p = inverse_to_speed(
            output["pred_repair"],
            mean_t,
            scale_t,
            future_baseline,
        )

        pred_z = inverse_to_speed(
            output["pred_reset"],
            mean_t,
            scale_t,
            future_baseline,
        )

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

        predicted_relative = output[
            "relative_value"
        ]

        safety_probability = torch.sigmoid(
            output["safe_gain_logit"]
        )

        gamma = output["gamma"]

        timestamp = pd.to_datetime(
            batch["timestamp_ns"].cpu().numpy()
        )

        local = pd.DataFrame(
            {
                "anchor_index": batch["anchor"]
                .cpu()
                .numpy(),

                "timestamp": timestamp.astype(str),
                "calendar_date": timestamp.date.astype(str),

                "loss_retrieve": loss_r.cpu().numpy(),
                "loss_repair": loss_p.cpu().numpy(),
                "loss_reset": loss_z.cpu().numpy(),

                # Relative values are rescaled later per fold by
                # calibration affine mapping.
                "value_r_raw": predicted_relative[:, 0]
                .cpu()
                .numpy(),

                "value_p_raw": predicted_relative[:, 1]
                .cpu()
                .numpy(),

                "safe_r": safety_probability[:, 0]
                .cpu()
                .numpy(),

                "safe_p": safety_probability[:, 1]
                .cpu()
                .numpy(),

                "gamma_mean_full": gamma
                .mean(dim=(1, 2))
                .cpu()
                .numpy(),
            }
        )

        rows.append(local)

    return pd.concat(rows, ignore_index=True)


def fit_affine_value_calibration(
    calibration: pd.DataFrame,
    raw_column: str,
    actual_column: str,
) -> tuple[float, float]:
    """
    Calibration maps raw relative-value output to empirical
    relative loss with a single affine map.

    It is fit strictly on the fold calibration segment.
    """
    x = calibration[raw_column].to_numpy(
        dtype=np.float64
    )

    y = calibration[actual_column].to_numpy(
        dtype=np.float64
    )

    if np.std(x) < EPS:
        return float(np.mean(y)), 0.0

    slope, intercept = np.polyfit(x, y, deg=1)

    return float(intercept), float(slope)


def apply_fold_calibration(
    frame: pd.DataFrame,
    calibration_parameters: dict,
) -> pd.DataFrame:
    output = frame.copy()

    output["q_retrieve_minus_reset"] = (
        calibration_parameters["r_intercept"]
        + calibration_parameters["r_slope"]
        * output["value_r_raw"]
    )

    output["q_repair_minus_reset"] = (
        calibration_parameters["p_intercept"]
        + calibration_parameters["p_slope"]
        * output["value_p_raw"]
    )

    return output


def apply_safe_policy(
    frame: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    output = frame.copy()

    q_r = output["q_retrieve_minus_reset"].to_numpy()
    q_p = output["q_repair_minus_reset"].to_numpy()

    safe_r = output["safe_r"].to_numpy()
    safe_p = output["safe_p"].to_numpy()

    allowed_r = (
        (q_r < -threshold)
        & (safe_r >= 0.5)
    )

    allowed_p = (
        (q_p < -threshold)
        & (safe_p >= 0.5)
    )

    predicted = np.full(
        len(output),
        "reset",
        dtype=object,
    )

    choose_r = allowed_r & (
        (~allowed_p) | (q_r <= q_p)
    )

    choose_p = allowed_p & (
        (~allowed_r) | (q_p < q_r)
    )

    predicted[choose_r] = "retrieve"
    predicted[choose_p] = "repair"

    output["predicted_action"] = predicted

    output["chosen_loss"] = np.select(
        [
            output["predicted_action"].eq("retrieve"),
            output["predicted_action"].eq("repair"),
        ],
        [
            output["loss_retrieve"],
            output["loss_repair"],
        ],
        default=output["loss_reset"],
    )

    output["oracle_loss"] = np.minimum.reduce(
        [
            output["loss_retrieve"],
            output["loss_repair"],
            output["loss_reset"],
        ]
    )

    output["oracle_action"] = np.select(
        [
            (
                output["loss_retrieve"]
                <= output["loss_repair"]
            )
            & (
                output["loss_retrieve"]
                <= output["loss_reset"]
            ),
            (
                output["loss_repair"]
                < output["loss_retrieve"]
            )
            & (
                output["loss_repair"]
                <= output["loss_reset"]
            ),
        ],
        ["retrieve", "repair"],
        default="reset",
    )

    output["policy_regret"] = (
        output["chosen_loss"]
        - output["oracle_loss"]
    )

    output["policy_minus_reset_loss"] = (
        output["chosen_loss"]
        - output["loss_reset"]
    )

    output["threshold"] = threshold

    return output


def choose_threshold(
    calibration: pd.DataFrame,
) -> tuple[float, pd.DataFrame]:
    candidates = []

    for threshold in THRESHOLD_GRID:
        candidate = apply_safe_policy(
            calibration,
            threshold=threshold,
        )

        candidates.append(
            {
                "threshold": threshold,
                "mean_policy_minus_reset": float(
                    candidate[
                        "policy_minus_reset_loss"
                    ].mean()
                ),
                "mean_policy_regret": float(
                    candidate["policy_regret"].mean()
                ),
                "nonreset_fraction": float(
                    np.mean(
                        candidate["predicted_action"]
                        != "reset"
                    )
                ),
            }
        )

    table = pd.DataFrame(candidates)

    # Safety-first selection:
    # choose minimum calibration loss relative to Reset;
    # ties favor the more conservative threshold.
    table = table.sort_values(
        [
            "mean_policy_minus_reset",
            "threshold",
        ],
        ascending=[True, False],
    ).reset_index(drop=True)

    selected = float(table.iloc[0]["threshold"])

    return selected, table


def bootstrap_day_blocks(
    frame: pd.DataFrame,
    metric: str,
    seed: int,
    repeats: int = 5000,
) -> dict:
    daily = (
        frame.groupby("calendar_date", sort=True)[metric]
        .mean()
        .to_numpy(dtype=np.float64)
    )

    rng = np.random.default_rng(seed)

    boot = np.empty(repeats, dtype=np.float64)

    for i in range(repeats):
        index = rng.integers(0, len(daily), size=len(daily))
        boot[i] = daily[index].mean()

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
        "bootstrap_repeats": int(repeats),
    }


def summarize_fold(
    frame: pd.DataFrame,
    fold_name: str,
    threshold: float,
) -> dict:
    predicted = frame["predicted_action"]
    oracle = frame["oracle_action"]

    return {
        "fold": fold_name,
        "n_anchors": int(len(frame)),
        "n_days": int(frame["calendar_date"].nunique()),
        "selected_threshold": threshold,
        "mean_policy_minus_reset": float(
            frame["policy_minus_reset_loss"].mean()
        ),
        "mean_policy_regret": float(
            frame["policy_regret"].mean()
        ),
        "pred_retrieve_fraction": float(
            np.mean(predicted.eq("retrieve"))
        ),
        "pred_repair_fraction": float(
            np.mean(predicted.eq("repair"))
        ),
        "pred_reset_fraction": float(
            np.mean(predicted.eq("reset"))
        ),
        "oracle_retrieve_fraction": float(
            np.mean(oracle.eq("retrieve"))
        ),
        "oracle_repair_fraction": float(
            np.mean(oracle.eq("repair"))
        ),
        "oracle_reset_fraction": float(
            np.mean(oracle.eq("reset"))
        ),
    }


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUT_DIR}"
        )

    for path in [
        BASE_SCRIPT,
        CONTRACT_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    set_seed(SEED)

    base = load_base_module()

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
        "\n===== TQ-R3-SRM C3.1: JOINT ACTION-AWARE TRAINING ====="
    )
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print("Scope: original train interval only")
    print(f"Device: {DEVICE}")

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

    first_anchor = (
        base.OLDER_HISTORY_STEPS
        + base.LOCAL_STEPS
        + base.INPUT_STEPS
        + max(base.LAG_STEPS)
    )

    candidates = np.arange(
        first_anchor,
        train_end - base.HORIZON,
        base.ANCHOR_STRIDE,
        dtype=np.int64,
    )

    valid = candidates[
        (
            prior_weekly_count[candidates]
            >= base.MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
        & (
            prior_weekly_count[
                candidates + base.HORIZON
            ]
            >= base.MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
    ]

    snapshot_times = sorted(
        set(
            np.concatenate(
                [
                    valid - 1,
                    valid - base.LOCAL_STEPS - 1,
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

    store = base.build_sample_store(
        values=values,
        baseline=baseline,
        residual=residual,
        innovation=innovation,
        prior_weekly_count=prior_weekly_count,
        timestamps=timestamps,
        train_end=train_end,
        snapshots=snapshots,
    )

    print(
        f"Train-only valid anchors: {len(store.anchors)}"
    )

    all_oof = []
    fold_summaries = []
    threshold_tables = []
    bootstrap_rows = []

    n_samples = len(store.anchors)

    for fold_number, (
        fold_name,
        train_fraction,
        calibration_fraction,
        evaluation_fraction,
    ) in enumerate(base.ROLLING_FOLDS, start=1):
        train_stop = int(
            np.floor(n_samples * train_fraction)
        )

        calibration_stop = int(
            np.floor(n_samples * calibration_fraction)
        )

        evaluation_stop = int(
            np.floor(n_samples * evaluation_fraction)
        )

        train_indices = np.arange(
            0,
            train_stop,
            dtype=np.int64,
        )

        calibration_indices = np.arange(
            train_stop,
            calibration_stop,
            dtype=np.int64,
        )

        evaluation_indices = np.arange(
            calibration_stop,
            evaluation_stop,
            dtype=np.int64,
        )

        fit_residual = store.x_residual[
            train_indices
        ].reshape(
            -1,
            store.x_residual.shape[-1],
        )

        residual_mean = fit_residual.mean(axis=0)

        residual_scale = np.maximum(
            fit_residual.std(axis=0),
            EPS,
        )

        train_dataset = base.TrafficDataset(
            store=store,
            indices=train_indices,
            residual_mean=residual_mean,
            residual_scale=residual_scale,
        )

        calibration_dataset = base.TrafficDataset(
            store=store,
            indices=calibration_indices,
            residual_mean=residual_mean,
            residual_scale=residual_scale,
        )

        evaluation_dataset = base.TrafficDataset(
            store=store,
            indices=evaluation_indices,
            residual_mean=residual_mean,
            residual_scale=residual_scale,
        )

        print(f"\n===== {fold_name.upper()} =====")
        print(
            f"train={len(train_dataset)}, "
            f"calibration={len(calibration_dataset)}, "
            f"evaluation={len(evaluation_dataset)}"
        )

        base_predictor = (
            base.SharedRelationMemoryPredictor(
                static_relation=static_relation,
                road_support=road_support,
            )
            .to(DEVICE)
        )

        model = JointActionAwareModel(
            base_predictor
        ).to(DEVICE)

        train_joint_model(
            model=model,
            dataset=train_dataset,
            residual_mean=residual_mean,
            residual_scale=residual_scale,
            fold_name=fold_name,
        )

        calibration_raw = collect_joint_outputs(
            model=model,
            dataset=calibration_dataset,
            residual_mean=residual_mean,
            residual_scale=residual_scale,
        )

        calibration_raw[
            "actual_retrieve_minus_reset"
        ] = (
            calibration_raw["loss_retrieve"]
            - calibration_raw["loss_reset"]
        )

        calibration_raw[
            "actual_repair_minus_reset"
        ] = (
            calibration_raw["loss_repair"]
            - calibration_raw["loss_reset"]
        )

        r_intercept, r_slope = (
            fit_affine_value_calibration(
                calibration_raw,
                raw_column="value_r_raw",
                actual_column=(
                    "actual_retrieve_minus_reset"
                ),
            )
        )

        p_intercept, p_slope = (
            fit_affine_value_calibration(
                calibration_raw,
                raw_column="value_p_raw",
                actual_column=(
                    "actual_repair_minus_reset"
                ),
            )
        )

        calibration_parameters = {
            "r_intercept": r_intercept,
            "r_slope": r_slope,
            "p_intercept": p_intercept,
            "p_slope": p_slope,
        }

        calibration = apply_fold_calibration(
            calibration_raw,
            calibration_parameters,
        )

        selected_threshold, threshold_table = (
            choose_threshold(calibration)
        )

        threshold_table["fold"] = fold_name
        threshold_tables.append(threshold_table)

        evaluation_raw = collect_joint_outputs(
            model=model,
            dataset=evaluation_dataset,
            residual_mean=residual_mean,
            residual_scale=residual_scale,
        )

        evaluation = apply_fold_calibration(
            evaluation_raw,
            calibration_parameters,
        )

        evaluation = apply_safe_policy(
            evaluation,
            threshold=selected_threshold,
        )

        evaluation["fold"] = fold_name

        all_oof.append(evaluation)

        fold_summaries.append(
            summarize_fold(
                evaluation,
                fold_name,
                selected_threshold,
            )
        )

        for metric_index, metric in enumerate(
            [
                "policy_minus_reset_loss",
                "policy_regret",
            ],
            start=1,
        ):
            row = bootstrap_day_blocks(
                evaluation,
                metric=metric,
                seed=SEED
                + 1000 * fold_number
                + metric_index,
            )

            row["fold"] = fold_name
            bootstrap_rows.append(row)

    oof = pd.concat(
        all_oof,
        ignore_index=True,
    )

    summary = pd.DataFrame(fold_summaries)
    thresholds = pd.concat(
        threshold_tables,
        ignore_index=True,
    )

    fold_bootstrap = pd.DataFrame(bootstrap_rows)

    oof_bootstrap = pd.DataFrame(
        [
            bootstrap_day_blocks(
                oof,
                "policy_minus_reset_loss",
                seed=SEED + 9001,
            ),
            bootstrap_day_blocks(
                oof,
                "policy_regret",
                seed=SEED + 9002,
            ),
        ]
    )

    confusion = pd.crosstab(
        oof["oracle_action"],
        oof["predicted_action"],
    ).reindex(
        index=["retrieve", "repair", "reset"],
        columns=["retrieve", "repair", "reset"],
        fill_value=0,
    )

    action_profile = (
        oof.groupby(
            ["fold", "predicted_action"],
            dropna=False,
        )
        .agg(
            n=("predicted_action", "size"),
            mean_policy_minus_reset=(
                "policy_minus_reset_loss",
                "mean",
            ),
            mean_q_retrieve=(
                "q_retrieve_minus_reset",
                "mean",
            ),
            mean_q_repair=(
                "q_repair_minus_reset",
                "mean",
            ),
            mean_safe_retrieve=("safe_r", "mean"),
            mean_safe_repair=("safe_p", "mean"),
        )
        .reset_index()
    )

    oof.to_csv(
        OUT_DIR / "rolling_oof_policy.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "rolling_fold_summary.csv",
        index=False,
    )

    thresholds.to_csv(
        OUT_DIR / "calibration_threshold_sweep.csv",
        index=False,
    )

    fold_bootstrap.to_csv(
        OUT_DIR / "rolling_fold_day_block_bootstrap.csv",
        index=False,
    )

    oof_bootstrap.to_csv(
        OUT_DIR / "rolling_oof_day_block_bootstrap.csv",
        index=False,
    )

    confusion.to_csv(
        OUT_DIR / "rolling_oof_action_confusion.csv"
    )

    action_profile.to_csv(
        OUT_DIR / "rolling_oof_predicted_action_profile.csv",
        index=False,
    )

    protocol = {
        "method": "TQ-R3-SRM-C3.1",
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "scope": "train-only rolling-origin exploratory study",
        "core_change": (
            "Jointly train the shared relation-memory predictor, "
            "relative branch-risk head, and meaningful-gain "
            "safety heads."
        ),
        "action_semantics": {
            "retrieve": "historical relation memory",
            "repair": (
                "road-constrained learned partial update "
                "between historical and local memory"
            ),
            "reset": "local relation memory",
        },
        "decision": (
            "Reset by default; leave Reset only when a calibrated "
            "relative-risk estimate is below the selected gain "
            "threshold and its safety head exceeds 0.5."
        ),
        "threshold_selection": (
            "Calibration interval only, separately within each "
            "chronological rolling fold."
        ),
        "claim_allowed": (
            "Exploratory train-only evidence only."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== C3.1 ROLLING FOLD SUMMARY =====")
    print(summary.round(6).to_string(index=False))

    print("\n===== C3.1 CALIBRATION THRESHOLD SWEEP =====")
    print(
        thresholds
        .round(6)
        .to_string(index=False)
    )

    print("\n===== C3.1 FOLD DAY-BLOCK BOOTSTRAP =====")
    print(
        fold_bootstrap[
            fold_bootstrap["metric"]
            .eq("policy_minus_reset_loss")
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== C3.1 OOF DAY-BLOCK BOOTSTRAP =====")
    print(oof_bootstrap.round(6).to_string(index=False))

    print("\n===== C3.1 ACTION CONFUSION =====")
    print(confusion.to_string())

    print("\n===== C3.1 PREDICTED-ACTION PROFILE =====")
    print(action_profile.round(6).to_string(index=False))

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
