from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import RobustScaler, StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]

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

ACTION_SCRIPT = (
    ROOT
    / "implementation"
    / "73_audit_metr_la_rpr_action_landscape_valonly.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "rolling_origin_advantage_robustness_v1"
)

# ------------------------------------------------------------
# Fixed after prior inner-dev selection.
# No hyperparameter or feature-family search is done here.
# ------------------------------------------------------------
HORIZON = 3
OLDER_HISTORY_STEPS = 576
LOCAL_STEPS = 48
ANCHOR_STRIDE = 24
CORRELATION_WINDOW = 288
GRAPH_COMPARE_LAG = 12
EPS = 1e-8

RAW_FEATURES = [
    "raw_signal_drift",
    "dynamic_graph_drift",
]

STRUCTURAL_FEATURES = [
    "identity_transport_defect",
    "local_history_disagreement",
    "repair_delta_norm",
    "local_speed_volatility",
]

ADVANTAGE_FEATURES = RAW_FEATURES + STRUCTURAL_FEATURES

KAPPA = 1.0
ENSEMBLE_SEEDS = [
    20260911,
    20260912,
    20260913,
    20260914,
    20260915,
]

HIDDEN_DIM = 32
DROPOUT = 0.05
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 500
RANKING_WEIGHT = 0.10
RANKING_MARGIN = 0.03

N_BOOTSTRAP = 2000
BLOCK_SIZE_ANCHORS = 12
BOOTSTRAP_SEED = 20260921

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ACTIONS = ["retrieve", "repair", "reset"]

# All dev intervals end before 80% of original train.
# The 80%-100% train tail was used in the earlier kappa-selection audit.
FOLDS = [
    {
        "name": "fold_1",
        "fit_end_fraction": 0.50,
        "dev_end_fraction": 0.60,
    },
    {
        "name": "fold_2",
        "fit_end_fraction": 0.60,
        "dev_end_fraction": 0.70,
    },
    {
        "name": "fold_3",
        "fit_end_fraction": 0.70,
        "dev_end_fraction": 0.80,
    },
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import action module: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


class AdvantageNet(nn.Module):
    """
    Predict signed-log advantages over Reset:

        g_R = loss_reset - loss_retrieve
        g_P = loss_reset - loss_repair
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.LayerNorm(HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def signed_exp(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.expm1(np.abs(x))


def make_pair_block(
    action_module,
    normalized: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray]:
    return action_module.make_pair_block(
        normalized,
        start,
        end,
    )


def anchor_row(
    action_module,
    normalized: np.ndarray,
    timestamps: pd.DatetimeIndex,
    anchor: int,
) -> dict:
    """
    At prediction time t=anchor, every fitting pair X_s -> X_{s+H}
    satisfies s+H < t.
    """
    local_end = anchor - HORIZON
    local_start = local_end - LOCAL_STEPS

    older_end = local_start
    older_start = older_end - OLDER_HISTORY_STEPS

    if older_start < 0:
        raise RuntimeError("Insufficient history for causal anchor.")

    if local_end + HORIZON > anchor:
        raise RuntimeError("Causal local-pair rule violated.")

    old_x, old_y = make_pair_block(
        action_module,
        normalized,
        older_start,
        older_end,
    )

    local_x, local_y = make_pair_block(
        action_module,
        normalized,
        local_start,
        local_end,
    )

    retrieve = action_module.ridge_operator(
        old_x,
        old_y,
        action_module.RIDGE,
    )

    reset = action_module.ridge_operator(
        local_x,
        local_y,
        action_module.RIDGE,
    )

    repair, repair_info = action_module.low_rank_repair(
        retrieve=retrieve,
        x_local=local_x,
        y_local=local_y,
    )

    x_current = normalized[anchor]
    y_future = normalized[anchor + HORIZON]

    loss_retrieve = action_module.action_loss(
        retrieve,
        x_current,
        y_future,
    )

    loss_repair = action_module.action_loss(
        repair,
        x_current,
        y_future,
    )

    loss_reset = action_module.action_loss(
        reset,
        x_current,
        y_future,
    )

    losses = {
        "retrieve": float(loss_retrieve),
        "repair": float(loss_repair),
        "reset": float(loss_reset),
    }

    oracle_action = min(losses, key=losses.get)
    ordered_losses = np.sort(
        np.asarray(list(losses.values()), dtype=np.float64)
    )

    graph_now = action_module.topk_correlation_graph(
        normalized[
            anchor - CORRELATION_WINDOW:anchor
        ]
    )

    graph_previous = action_module.topk_correlation_graph(
        normalized[
            anchor - GRAPH_COMPARE_LAG - CORRELATION_WINDOW:
            anchor - GRAPH_COMPARE_LAG
        ]
    )

    lap_now = action_module.normalized_laplacian(graph_now)
    lap_previous = action_module.normalized_laplacian(
        graph_previous
    )

    return {
        "anchor_index": int(anchor),
        "timestamp": str(timestamps[anchor]),
        "loss_retrieve": losses["retrieve"],
        "loss_repair": losses["repair"],
        "loss_reset": losses["reset"],
        "oracle_action": oracle_action,
        "oracle_loss": float(losses[oracle_action]),
        "oracle_margin": float(
            ordered_losses[1] - ordered_losses[0]
        ),
        "raw_signal_drift": float(
            np.mean(
                np.abs(
                    normalized[anchor]
                    - normalized[anchor - GRAPH_COMPARE_LAG]
                )
            )
        ),
        "dynamic_graph_drift": float(
            np.linalg.norm(
                graph_now - graph_previous,
                ord="fro",
            )
        ),
        "identity_transport_defect": float(
            np.linalg.norm(
                lap_now - lap_previous,
                ord="fro",
            )
        ),
        "local_history_disagreement": float(
            np.linalg.norm(
                reset - retrieve,
                ord="fro",
            )
        ),
        "repair_delta_norm": float(
            repair_info["repair_delta_norm"]
        ),
        "local_speed_volatility": float(
            np.mean(
                np.std(
                    normalized[local_start:local_end],
                    axis=0,
                )
            )
        ),
    }


def build_audit(
    action_module,
    normalized: np.ndarray,
    timestamps: pd.DatetimeIndex,
    start_anchor: int,
    end_anchor_exclusive: int,
    split_name: str,
    fold_name: str,
) -> pd.DataFrame:
    first_legal = (
        OLDER_HISTORY_STEPS
        + LOCAL_STEPS
        + HORIZON
    )

    first_anchor = max(start_anchor, first_legal)
    anchors = np.arange(
        first_anchor,
        end_anchor_exclusive - HORIZON,
        ANCHOR_STRIDE,
        dtype=int,
    )

    if len(anchors) < 30:
        raise RuntimeError(
            f"{fold_name}/{split_name}: too few anchors ({len(anchors)})."
        )

    rows = []

    print(
        f"  {fold_name} | {split_name}: "
        f"{len(anchors)} causal anchors"
    )

    for count, anchor in enumerate(anchors, start=1):
        row = anchor_row(
            action_module=action_module,
            normalized=normalized,
            timestamps=timestamps,
            anchor=anchor,
        )

        row["fold"] = fold_name
        row["split"] = split_name
        rows.append(row)

        if count % 75 == 0 or count == len(anchors):
            print(
                f"    [OK] {fold_name}/{split_name}: "
                f"{count}/{len(anchors)}"
            )

    return pd.DataFrame(rows)


def fit_raw_classifier(
    fit_frame: pd.DataFrame,
    dev_frame: pd.DataFrame,
) -> np.ndarray:
    model = LogisticRegression(
        C=1.0,
        max_iter=5000,
        solver="lbfgs",
        class_weight=None,
        random_state=20260911,
    )

    scaler = StandardScaler()

    fit_x = scaler.fit_transform(
        fit_frame[RAW_FEATURES].to_numpy(dtype=np.float64)
    )

    dev_x = scaler.transform(
        dev_frame[RAW_FEATURES].to_numpy(dtype=np.float64)
    )

    model.fit(fit_x, fit_frame["oracle_action"])

    return model.predict(dev_x)


def fit_advantage_ensemble(
    fit_frame: pd.DataFrame,
    dev_frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    feature_scaler = StandardScaler()

    fit_x = feature_scaler.fit_transform(
        fit_frame[ADVANTAGE_FEATURES].to_numpy(
            dtype=np.float64
        )
    )

    dev_x = feature_scaler.transform(
        dev_frame[ADVANTAGE_FEATURES].to_numpy(
            dtype=np.float64
        )
    )

    fit_advantages = np.column_stack(
        [
            (
                fit_frame["loss_reset"]
                - fit_frame["loss_retrieve"]
            ).to_numpy(dtype=np.float64),
            (
                fit_frame["loss_reset"]
                - fit_frame["loss_repair"]
            ).to_numpy(dtype=np.float64),
        ]
    )

    target_scaler = RobustScaler(
        quantile_range=(10.0, 90.0)
    )

    target = target_scaler.fit_transform(
        signed_log(fit_advantages)
    )

    fit_x_tensor = torch.tensor(
        fit_x,
        dtype=torch.float32,
        device=DEVICE,
    )

    target_tensor = torch.tensor(
        target,
        dtype=torch.float32,
        device=DEVICE,
    )

    all_predictions = []

    for seed in ENSEMBLE_SEEDS:
        set_seed(seed)

        model = AdvantageNet(
            input_dim=fit_x.shape[1]
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        for _ in range(EPOCHS):
            model.train()
            optimizer.zero_grad()

            output = model(fit_x_tensor)

            regression_loss = F.smooth_l1_loss(
                output,
                target_tensor,
                beta=0.25,
            )

            best_override = torch.argmax(
                target_tensor,
                dim=1,
            )

            best_prediction = output.gather(
                1,
                best_override[:, None],
            )

            pair_margin = (
                RANKING_MARGIN
                + output
                - best_prediction
            )

            ranking_loss = F.relu(
                pair_margin.masked_fill(
                    F.one_hot(
                        best_override,
                        num_classes=2,
                    ).bool(),
                    0.0,
                )
            ).mean()

            loss = (
                regression_loss
                + RANKING_WEIGHT * ranking_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

        model.eval()

        with torch.no_grad():
            dev_tensor = torch.tensor(
                dev_x,
                dtype=torch.float32,
                device=DEVICE,
            )

            scaled_prediction = (
                model(dev_tensor)
                .detach()
                .cpu()
                .numpy()
            )

        log_prediction = target_scaler.inverse_transform(
            scaled_prediction
        )

        all_predictions.append(
            signed_exp(log_prediction)
        )

    stack = np.stack(all_predictions, axis=0)

    return (
        stack.mean(axis=0),
        stack.std(axis=0),
    )


def conservative_policy(
    advantage_mean: np.ndarray,
    advantage_std: np.ndarray,
) -> np.ndarray:
    lower_bound = advantage_mean - KAPPA * advantage_std

    prediction = np.repeat(
        "reset",
        len(lower_bound),
    ).astype(object)

    retrieve_ok = lower_bound[:, 0] > 0.0
    repair_ok = lower_bound[:, 1] > 0.0

    retrieve_wins = retrieve_ok & (
        ~repair_ok
        | (lower_bound[:, 0] > lower_bound[:, 1])
    )

    repair_wins = repair_ok & (
        ~retrieve_ok
        | (lower_bound[:, 1] > lower_bound[:, 0])
    )

    prediction[retrieve_wins] = "retrieve"
    prediction[repair_wins] = "repair"

    return prediction


def compute_regret(
    frame: pd.DataFrame,
    predicted_actions: np.ndarray,
) -> np.ndarray:
    columns = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    chosen = np.asarray(
        [
            frame.iloc[i][columns[action]]
            for i, action in enumerate(predicted_actions)
        ],
        dtype=np.float64,
    )

    return chosen - frame["oracle_loss"].to_numpy()


def metric_row(
    fold: str,
    model: str,
    frame: pd.DataFrame,
    predicted_actions: np.ndarray,
) -> tuple[dict, pd.DataFrame]:
    regret = compute_regret(frame, predicted_actions)

    reset_mask = (
        frame["oracle_action"].to_numpy() == "reset"
    )

    repair_mask = (
        frame["oracle_action"].to_numpy() == "repair"
    )

    row = {
        "fold": fold,
        "model": model,
        "n_dev": int(len(frame)),
        "action_accuracy": float(
            accuracy_score(
                frame["oracle_action"],
                predicted_actions,
            )
        ),
        "mean_triage_regret": float(regret.mean()),
        "median_triage_regret": float(
            np.median(regret)
        ),
        "override_fraction": float(
            np.mean(predicted_actions != "reset")
        ),
        "false_override_rate_given_reset": float(
            np.mean(predicted_actions[reset_mask] != "reset")
        ),
        "repair_recall": float(
            np.mean(predicted_actions[repair_mask] == "repair")
        ),
        "predicted_retrieve_fraction": float(
            np.mean(predicted_actions == "retrieve")
        ),
        "predicted_repair_fraction": float(
            np.mean(predicted_actions == "repair")
        ),
        "predicted_reset_fraction": float(
            np.mean(predicted_actions == "reset")
        ),
    }

    per_anchor = frame[
        [
            "fold",
            "split",
            "anchor_index",
            "timestamp",
            "oracle_action",
            "oracle_loss",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].copy()

    per_anchor["model"] = model
    per_anchor["predicted_action"] = predicted_actions
    per_anchor["triage_regret"] = regret

    return row, per_anchor


def block_bootstrap_difference(
    delta: np.ndarray,
    seed: int,
) -> tuple[float, float, float]:
    """
    Bootstrap mean regret difference with contiguous blocks.
    Negative means advantage gate is better.
    """
    rng = np.random.default_rng(seed)

    n = len(delta)
    blocks = [
        np.arange(start, min(start + BLOCK_SIZE_ANCHORS, n))
        for start in range(0, n, BLOCK_SIZE_ANCHORS)
    ]

    means = []

    for _ in range(N_BOOTSTRAP):
        picked = []

        while len(picked) < n:
            block = blocks[rng.integers(0, len(blocks))]
            picked.extend(block.tolist())

        sample = delta[np.asarray(picked[:n], dtype=int)]
        means.append(float(sample.mean()))

    means = np.asarray(means, dtype=np.float64)

    return (
        float(delta.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def main() -> None:
    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
        ACTION_SCRIPT,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    split = metadata["split_boundaries"]

    train_start = int(split["train_start"])
    train_end = int(split["train_end"])

    # No validation or test rows enter this script.
    values = contract["values"][
        train_start:train_end
    ].astype(np.float64)

    timestamps = pd.to_datetime(
        contract["timestamps"][
            train_start:train_end
        ].astype(np.int64)
    )

    action_module = load_module(
        ACTION_SCRIPT,
        "causal_traffic_action_module",
    )

    print(
        "\n===== ROLLING-ORIGIN CONSERVATIVE ADVANTAGE AUDIT ====="
    )
    print(
        "Only the original chronological TRAIN segment is loaded."
    )
    print(
        "Outer validation and frozen test are not loaded."
    )
    print(
        f"Device: {DEVICE}"
        f"\nFixed advantage features: {ADVANTAGE_FEATURES}"
        f"\nFixed KAPPA: {KAPPA}"
        f"\nAnchor stride: {ANCHOR_STRIDE}"
    )

    all_metrics = []
    all_predictions = []
    all_fit_audits = []
    all_dev_audits = []
    all_bootstrap_rows = []

    total_steps = len(values)

    for fold_index, fold in enumerate(FOLDS, start=1):
        fold_name = fold["name"]

        fit_end = int(
            np.floor(
                total_steps * fold["fit_end_fraction"]
            )
        )

        dev_end = int(
            np.floor(
                total_steps * fold["dev_end_fraction"]
            )
        )

        if dev_end >= int(0.80 * total_steps) + 1:
            raise RuntimeError(
                "A dev window reached the prior model-selection tail."
            )

        # Each fold normalizes with historical fit data only.
        fold_mean = values[:fit_end].mean(axis=0)
        fold_std = np.maximum(
            values[:fit_end].std(axis=0),
            EPS,
        )

        normalized = (values - fold_mean) / fold_std

        print(
            f"\n===== {fold_name} ====="
            f"\nfit: [0, {fit_end}) "
            f"({timestamps[0]} -> {timestamps[fit_end - 1]})"
            f"\ndev: [{fit_end}, {dev_end}) "
            f"({timestamps[fit_end]} -> {timestamps[dev_end - 1]})"
        )

        fit_audit = build_audit(
            action_module=action_module,
            normalized=normalized,
            timestamps=timestamps,
            start_anchor=0,
            end_anchor_exclusive=fit_end,
            split_name="fit",
            fold_name=fold_name,
        )

        dev_audit = build_audit(
            action_module=action_module,
            normalized=normalized,
            timestamps=timestamps,
            start_anchor=fit_end,
            end_anchor_exclusive=dev_end,
            split_name="dev",
            fold_name=fold_name,
        )

        all_fit_audits.append(fit_audit)
        all_dev_audits.append(dev_audit)

        predictions = {
            "always_reset": np.repeat(
                "reset",
                len(dev_audit),
            ).astype(object),
            "raw_unweighted_classifier": fit_raw_classifier(
                fit_audit,
                dev_audit,
            ),
        }

        advantage_mean, advantage_std = fit_advantage_ensemble(
            fit_audit,
            dev_audit,
        )

        predictions[
            "conservative_advantage_gate"
        ] = conservative_policy(
            advantage_mean,
            advantage_std,
        )

        for model_name, predicted_actions in predictions.items():
            row, per_anchor = metric_row(
                fold=fold_name,
                model=model_name,
                frame=dev_audit,
                predicted_actions=predicted_actions,
            )

            all_metrics.append(row)
            all_predictions.append(per_anchor)

        regret_lookup = {}

        for model_name, predicted_actions in predictions.items():
            regret_lookup[model_name] = compute_regret(
                dev_audit,
                predicted_actions,
            )

        for baseline in [
            "always_reset",
            "raw_unweighted_classifier",
        ]:
            delta = (
                regret_lookup["conservative_advantage_gate"]
                - regret_lookup[baseline]
            )

            mean_delta, ci_low, ci_high = (
                block_bootstrap_difference(
                    delta,
                    seed=BOOTSTRAP_SEED
                    + fold_index
                    * 100
                    + len(baseline),
                )
            )

            all_bootstrap_rows.append(
                {
                    "fold": fold_name,
                    "comparison": (
                        "advantage_minus_" + baseline
                    ),
                    "mean_regret_difference": mean_delta,
                    "bootstrap_ci_2p5": ci_low,
                    "bootstrap_ci_97p5": ci_high,
                    "advantage_better": bool(ci_high < 0.0),
                }
            )

    metrics = pd.DataFrame(all_metrics)
    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    fit_audits = pd.concat(
        all_fit_audits,
        ignore_index=True,
    )

    dev_audits = pd.concat(
        all_dev_audits,
        ignore_index=True,
    )

    bootstrap = pd.DataFrame(all_bootstrap_rows)

    aggregate = (
        metrics.groupby("model", as_index=False)
        .agg(
            folds=("fold", "nunique"),
            total_dev_anchors=("n_dev", "sum"),
            mean_fold_regret=(
                "mean_triage_regret",
                "mean",
            ),
            median_fold_regret=(
                "mean_triage_regret",
                "median",
            ),
            mean_action_accuracy=(
                "action_accuracy",
                "mean",
            ),
            mean_override_fraction=(
                "override_fraction",
                "mean",
            ),
            mean_false_override_rate=(
                "false_override_rate_given_reset",
                "mean",
            ),
            mean_repair_recall=(
                "repair_recall",
                "mean",
            ),
        )
        .sort_values("mean_fold_regret")
    )

    fold_wide = metrics.pivot(
        index="fold",
        columns="model",
        values="mean_triage_regret",
    ).reset_index()

    required_models = {
        "always_reset",
        "raw_unweighted_classifier",
        "conservative_advantage_gate",
    }

    if not required_models.issubset(fold_wide.columns):
        raise RuntimeError(
            "Missing one or more required model results."
        )

    fold_wide["adv_minus_reset"] = (
        fold_wide["conservative_advantage_gate"]
        - fold_wide["always_reset"]
    )

    fold_wide["adv_minus_raw"] = (
        fold_wide["conservative_advantage_gate"]
        - fold_wide["raw_unweighted_classifier"]
    )

    robustness_decision = pd.DataFrame(
        [
            {
                "criterion": (
                    "Advantage gate lower regret than Always Reset "
                    "in all rolling-origin folds"
                ),
                "passed": bool(
                    np.all(
                        fold_wide["adv_minus_reset"] < 0.0
                    )
                ),
                "n_passed_folds": int(
                    np.sum(
                        fold_wide["adv_minus_reset"] < 0.0
                    )
                ),
                "n_folds": int(len(fold_wide)),
            },
            {
                "criterion": (
                    "Advantage gate lower regret than raw unweighted "
                    "classifier in all rolling-origin folds"
                ),
                "passed": bool(
                    np.all(
                        fold_wide["adv_minus_raw"] < 0.0
                    )
                ),
                "n_passed_folds": int(
                    np.sum(
                        fold_wide["adv_minus_raw"] < 0.0
                    )
                ),
                "n_folds": int(len(fold_wide)),
            },
        ]
    )

    fit_audits.to_csv(
        OUT_DIR / "fold_fit_action_landscapes.csv",
        index=False,
    )

    dev_audits.to_csv(
        OUT_DIR / "fold_dev_action_landscapes.csv",
        index=False,
    )

    metrics.to_csv(
        OUT_DIR / "fold_policy_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        OUT_DIR / "fold_policy_predictions.csv",
        index=False,
    )

    bootstrap.to_csv(
        OUT_DIR / "fold_block_bootstrap.csv",
        index=False,
    )

    aggregate.to_csv(
        OUT_DIR / "aggregate_policy_metrics.csv",
        index=False,
    )

    fold_wide.to_csv(
        OUT_DIR / "fold_regret_comparison.csv",
        index=False,
    )

    robustness_decision.to_csv(
        OUT_DIR / "robustness_decision.csv",
        index=False,
    )

    protocol = {
        "data_scope": (
            "Original chronological train segment only. "
            "Outer validation and frozen test were not loaded."
        ),
        "folds": FOLDS,
        "normalization": (
            "Each fold estimates mean and standard deviation from "
            "its fit prefix only."
        ),
        "branch_pair_rule": (
            "Each fitting pair X_s -> X_{s+HORIZON} satisfies "
            "s+HORIZON < anchor."
        ),
        "fixed_model": {
            "features": ADVANTAGE_FEATURES,
            "kappa": KAPPA,
            "ensemble_seeds": ENSEMBLE_SEEDS,
        },
        "baselines": [
            "always_reset",
            "raw_unweighted_classifier",
        ],
        "bootstrap": {
            "n_resamples": N_BOOTSTRAP,
            "block_size_anchors": BLOCK_SIZE_ANCHORS,
        },
        "interpretation": (
            "This is a robustness audit of a fixed principle, not "
            "another model-selection sweep."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== FOLD POLICY METRICS =====")
    print(
        metrics[
            [
                "fold",
                "model",
                "n_dev",
                "action_accuracy",
                "mean_triage_regret",
                "override_fraction",
                "false_override_rate_given_reset",
                "repair_recall",
            ]
        ]
        .sort_values(["fold", "mean_triage_regret"])
        .to_string(index=False)
    )

    print("\n===== AGGREGATE ROLLING-ORIGIN METRICS =====")
    print(aggregate.to_string(index=False))

    print("\n===== BLOCK-BOOTSTRAP REGRET DIFFERENCES =====")
    print(bootstrap.to_string(index=False))

    print("\n===== ROBUSTNESS DECISION =====")
    print(robustness_decision.to_string(index=False))

    print("\n===== REPORTING RULE =====")
    print(
        "- This audit does not tune any architecture or threshold."
    )
    print(
        "- If the fixed advantage gate is not consistently better "
        "than the raw classifier, structural increment is not yet "
        "robust enough to claim."
    )
    print(
        "- Frozen test remains unaccessed. Do not evaluate it "
        "before design freeze."
    )

    print(
        "\n[OK] Fold metrics: "
        f"{OUT_DIR / 'fold_policy_metrics.csv'}"
    )
    print(
        "[OK] Bootstrap: "
        f"{OUT_DIR / 'fold_block_bootstrap.csv'}"
    )
    print(
        "[OK] Decision: "
        f"{OUT_DIR / 'robustness_decision.csv'}"
    )


if __name__ == "__main__":
    main()
