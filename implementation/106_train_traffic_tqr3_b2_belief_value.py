from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_semireal_tqr3_belief_benchmark_v3_trajectoryclean"
)

ARRAY_PATH = BENCHMARK_DIR / "traffic_semireal_tqr3_episodes.npz"
METADATA_PATH = BENCHMARK_DIR / "episode_metadata.csv"

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_tqr3_b2_belief_value_v1"
)

SEED = 20261122

BATCH_SIZE = 24

BELIEF_EPOCHS = 90
VALUE_EPOCHS = 100

BELIEF_LR = 1.0e-3
VALUE_LR = 1.5e-3
WEIGHT_DECAY = 1.0e-4

NODE_HIDDEN = 48
GLOBAL_HIDDEN = 96
N_VALUE_HEADS = 5

BELIEF_GRAPH_WEIGHT = 1.0
BELIEF_CLASS_WEIGHT = 0.60
BELIEF_ENTROPY_WEIGHT = 0.005

VALUE_RELATIVE_WEIGHT = 0.70
VALUE_ABSOLUTE_WEIGHT = 1.00
VALUE_SIGN_WEIGHT = 0.25

RANK_DEADZONE = 0.010
RANK_MARGIN = 0.05

KAPPA_GRID = [0.0, 0.25, 0.50, 0.75, 1.00, 1.50]
TAU_GRID = [0.0, 0.005, 0.010, 0.020, 0.040, 0.060]

CALIBRATION_BOOTSTRAP_REPEATS = 2500
EVALUATION_BOOTSTRAP_REPEATS = 5000

EPS = 1e-8

ACTION_NAMES = np.asarray(
    ["retrieve", "repair", "reset"],
    dtype=object,
)

ACTION_TO_INDEX = {
    "retrieve": 0,
    "repair": 1,
    "reset": 2,
}

DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("cpu")
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def bootstrap_day_blocks(
    frame: pd.DataFrame,
    metric: str,
    repeats: int,
    seed: int,
) -> dict[str, float | int | str]:
    daily = (
        frame.groupby("calendar_date", sort=True)[metric]
        .mean()
        .to_numpy(dtype=np.float64)
    )

    if len(daily) < 5:
        raise RuntimeError(
            "Need at least five calendar-day blocks."
        )

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    values = np.empty(repeats, dtype=np.float64)

    for index in range(repeats):
        sample = rng.integers(
            0,
            n_days,
            size=n_days,
        )

        values[index] = daily[sample].mean()

    lower, upper = np.quantile(
        values,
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
        "n_day_blocks": int(n_days),
        "bootstrap_repeats": int(repeats),
    }


def candidate_action_from_graph_mse(
    old_edges: np.ndarray,
    repair_edges: np.ndarray,
    local_edges: np.ndarray,
    true_edges: np.ndarray,
) -> np.ndarray:
    error_retrieve = np.mean(
        np.square(old_edges - true_edges),
        axis=1,
    )

    error_repair = np.mean(
        np.square(repair_edges - true_edges),
        axis=1,
    )

    error_reset = np.mean(
        np.square(local_edges - true_edges),
        axis=1,
    )

    stacked = np.column_stack(
        [
            error_retrieve,
            error_repair,
            error_reset,
        ]
    )

    return np.argmin(stacked, axis=1).astype(np.int64)


class SemiRealDataset(Dataset):
    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        metadata: pd.DataFrame,
        indices: np.ndarray,
        context_mean: np.ndarray,
        context_scale: np.ndarray,
        belief_targets: np.ndarray,
    ) -> None:
        self.arrays = arrays
        self.metadata = metadata.reset_index(drop=True)
        self.indices = np.asarray(indices, dtype=np.int64)

        self.context_mean = context_mean.astype(np.float32)
        self.context_scale = context_scale.astype(np.float32)

        self.belief_targets = belief_targets.astype(np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def normalize(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        return (
            x - self.context_mean
        ) / self.context_scale

    def __getitem__(
        self,
        position: int,
    ) -> dict[str, torch.Tensor]:
        index = int(self.indices[position])

        return {
            "history": torch.from_numpy(
                self.normalize(
                    self.arrays["history_context"][index]
                )
            ),
            "local": torch.from_numpy(
                self.normalize(
                    self.arrays["local_context"][index]
                )
            ),
            "innovation": torch.from_numpy(
                self.normalize(
                    self.arrays["innovation_context"][index]
                )
            ),
            "old_diag": torch.from_numpy(
                self.arrays["old_diag"][index]
            ),
            "old_edges": torch.from_numpy(
                self.arrays["old_edges"][index]
            ),
            "repair_diag": torch.from_numpy(
                self.arrays["repair_diag"][index]
            ),
            "repair_edges": torch.from_numpy(
                self.arrays["repair_edges"][index]
            ),
            "local_diag": torch.from_numpy(
                self.arrays["local_diag"][index]
            ),
            "local_edges": torch.from_numpy(
                self.arrays["local_edges"][index]
            ),
            "true_diag": torch.from_numpy(
                self.arrays["true_diag"][index]
            ),
            "true_edges": torch.from_numpy(
                self.arrays["true_edges"][index]
            ),
            "belief_target": torch.tensor(
                int(self.belief_targets[index]),
                dtype=torch.long,
            ),
            "episode_index": torch.tensor(
                index,
                dtype=torch.long,
            ),
        }


class TemporalEvidenceEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
    ) -> None:
        super().__init__()

        self.node_gru = nn.GRU(
            input_size=3,
            hidden_size=hidden_dim,
            batch_first=True,
        )

    def forward(
        self,
        history: torch.Tensor,
        local: torch.Tensor,
        innovation: torch.Tensor,
    ) -> torch.Tensor:
        """
        Inputs:
            [B, T, N]

        Output:
            [B, N, H]
        """
        x = torch.stack(
            [history, local, innovation],
            dim=-1,
        )

        batch_size, steps, n_nodes, channels = x.shape

        x = (
            x
            .permute(0, 2, 1, 3)
            .reshape(
                batch_size * n_nodes,
                steps,
                channels,
            )
        )

        _, hidden = self.node_gru(x)

        return hidden[-1].reshape(
            batch_size,
            n_nodes,
            NODE_HIDDEN,
        )


class BeliefSelector(nn.Module):
    """
    Outputs a posterior over the anchored candidate memories:

        p(R), p(P), p(Z).

    The belief graph is strictly a convex combination of
    G_R, G_P, G_Z. It cannot invent an unconstrained graph.
    """

    def __init__(
        self,
    ) -> None:
        super().__init__()

        candidate_summary_dim = 12

        self.network = nn.Sequential(
            nn.Linear(
                2 * NODE_HIDDEN + candidate_summary_dim,
                GLOBAL_HIDDEN,
            ),
            nn.GELU(),
            nn.LayerNorm(GLOBAL_HIDDEN),
            nn.Linear(
                GLOBAL_HIDDEN,
                GLOBAL_HIDDEN // 2,
            ),
            nn.GELU(),
            nn.Linear(
                GLOBAL_HIDDEN // 2,
                3,
            ),
        )

    def candidate_summary(
        self,
        old_diag: torch.Tensor,
        old_edges: torch.Tensor,
        repair_diag: torch.Tensor,
        repair_edges: torch.Tensor,
        local_diag: torch.Tensor,
        local_edges: torch.Tensor,
    ) -> torch.Tensor:
        def moments(
            x: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                x.mean(dim=1, keepdim=True),
                x.std(
                    dim=1,
                    keepdim=True,
                    unbiased=False,
                ),
            )

        old_mean, old_std = moments(old_edges)
        repair_mean, repair_std = moments(repair_edges)
        local_mean, local_std = moments(local_edges)

        repair_old = torch.abs(
            repair_edges - old_edges
        ).mean(dim=1, keepdim=True)

        local_old = torch.abs(
            local_edges - old_edges
        ).mean(dim=1, keepdim=True)

        local_repair = torch.abs(
            local_edges - repair_edges
        ).mean(dim=1, keepdim=True)

        diag_repair_old = torch.abs(
            repair_diag - old_diag
        ).mean(dim=1, keepdim=True)

        diag_local_old = torch.abs(
            local_diag - old_diag
        ).mean(dim=1, keepdim=True)

        diag_local_repair = torch.abs(
            local_diag - repair_diag
        ).mean(dim=1, keepdim=True)

        return torch.cat(
            [
                old_mean,
                old_std,
                repair_mean,
                repair_std,
                local_mean,
                local_std,
                repair_old,
                local_old,
                local_repair,
                diag_repair_old,
                diag_local_old,
                diag_local_repair,
            ],
            dim=1,
        )

    def forward(
        self,
        node_state: torch.Tensor,
        old_diag: torch.Tensor,
        old_edges: torch.Tensor,
        repair_diag: torch.Tensor,
        repair_edges: torch.Tensor,
        local_diag: torch.Tensor,
        local_edges: torch.Tensor,
    ) -> torch.Tensor:
        global_mean = node_state.mean(dim=1)
        global_std = node_state.std(
            dim=1,
            unbiased=False,
        )

        summary = self.candidate_summary(
            old_diag,
            old_edges,
            repair_diag,
            repair_edges,
            local_diag,
            local_edges,
        )

        feature = torch.cat(
            [
                global_mean,
                global_std,
                summary,
            ],
            dim=1,
        )

        return self.network(feature)


class ValueEnsemble(nn.Module):
    def __init__(
        self,
        feature_dim: int,
    ) -> None:
        super().__init__()

        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        feature_dim,
                        GLOBAL_HIDDEN,
                    ),
                    nn.GELU(),
                    nn.LayerNorm(GLOBAL_HIDDEN),
                    nn.Linear(
                        GLOBAL_HIDDEN,
                        GLOBAL_HIDDEN // 2,
                    ),
                    nn.GELU(),
                    nn.Linear(
                        GLOBAL_HIDDEN // 2,
                        3,
                    ),
                )
                for _ in range(N_VALUE_HEADS)
            ]
        )

    def forward(
        self,
        feature: torch.Tensor,
    ) -> torch.Tensor:
        return torch.stack(
            [head(feature) for head in self.heads],
            dim=1,
        )


class TQR3B2(nn.Module):
    def __init__(
        self,
    ) -> None:
        super().__init__()

        self.encoder = TemporalEvidenceEncoder(
            hidden_dim=NODE_HIDDEN,
        )

        self.selector = BeliefSelector()

        value_feature_dim = (
            2 * NODE_HIDDEN
            + 3
            + 6
        )

        self.value_heads = ValueEnsemble(
            feature_dim=value_feature_dim,
        )

    def posterior_graph(
        self,
        posterior: torch.Tensor,
        old_diag: torch.Tensor,
        old_edges: torch.Tensor,
        repair_diag: torch.Tensor,
        repair_edges: torch.Tensor,
        local_diag: torch.Tensor,
        local_edges: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = posterior.unsqueeze(-1)

        candidate_diag = torch.stack(
            [
                old_diag,
                repair_diag,
                local_diag,
            ],
            dim=1,
        )

        candidate_edges = torch.stack(
            [
                old_edges,
                repair_edges,
                local_edges,
            ],
            dim=1,
        )

        belief_diag = torch.sum(
            posterior.unsqueeze(-1) * candidate_diag,
            dim=1,
        )

        belief_edges = torch.sum(
            weights * candidate_edges,
            dim=1,
        )

        return belief_diag, belief_edges

    def value_feature(
        self,
        node_state: torch.Tensor,
        posterior: torch.Tensor,
        old_edges: torch.Tensor,
        repair_edges: torch.Tensor,
        local_edges: torch.Tensor,
        belief_edges: torch.Tensor,
    ) -> torch.Tensor:
        global_mean = node_state.mean(dim=1)
        global_std = node_state.std(
            dim=1,
            unbiased=False,
        )

        distance_old = torch.mean(
            torch.square(old_edges - belief_edges),
            dim=1,
            keepdim=True,
        )

        distance_repair = torch.mean(
            torch.square(repair_edges - belief_edges),
            dim=1,
            keepdim=True,
        )

        distance_local = torch.mean(
            torch.square(local_edges - belief_edges),
            dim=1,
            keepdim=True,
        )

        entropy = -torch.sum(
            posterior * torch.log(
                posterior.clamp_min(EPS)
            ),
            dim=1,
            keepdim=True,
        )

        candidate_gap_rp = torch.mean(
            torch.abs(old_edges - repair_edges),
            dim=1,
            keepdim=True,
        )

        candidate_gap_rz = torch.mean(
            torch.abs(old_edges - local_edges),
            dim=1,
            keepdim=True,
        )

        return torch.cat(
            [
                global_mean,
                global_std,
                posterior,
                distance_old,
                distance_repair,
                distance_local,
                entropy,
                candidate_gap_rp,
                candidate_gap_rz,
            ],
            dim=1,
        )

    def forward(
        self,
        history: torch.Tensor,
        local: torch.Tensor,
        innovation: torch.Tensor,
        old_diag: torch.Tensor,
        old_edges: torch.Tensor,
        repair_diag: torch.Tensor,
        repair_edges: torch.Tensor,
        local_diag: torch.Tensor,
        local_edges: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        node_state = self.encoder(
            history,
            local,
            innovation,
        )

        belief_logits = self.selector(
            node_state,
            old_diag,
            old_edges,
            repair_diag,
            repair_edges,
            local_diag,
            local_edges,
        )

        posterior = F.softmax(
            belief_logits,
            dim=1,
        )

        belief_diag, belief_edges = self.posterior_graph(
            posterior,
            old_diag,
            old_edges,
            repair_diag,
            repair_edges,
            local_diag,
            local_edges,
        )

        feature = self.value_feature(
            node_state,
            posterior,
            old_edges,
            repair_edges,
            local_edges,
            belief_edges,
        )

        value_ensemble = self.value_heads(feature)

        return {
            "belief_logits": belief_logits,
            "posterior": posterior,
            "belief_diag": belief_diag,
            "belief_edges": belief_edges,
            "value_ensemble": value_ensemble,
        }


def move_batch(
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        key: value.to(
            DEVICE,
            non_blocking=True,
        )
        for key, value in batch.items()
    }


def graph_belief_loss(
    belief_diag: torch.Tensor,
    belief_edges: torch.Tensor,
    true_diag: torch.Tensor,
    true_edges: torch.Tensor,
) -> torch.Tensor:
    diag_loss = torch.mean(
        torch.square(belief_diag - true_diag),
        dim=1,
    )

    edge_loss = torch.mean(
        torch.square(belief_edges - true_edges),
        dim=1,
    )

    return diag_loss + edge_loss


def train_belief_stage(
    model: TQR3B2,
    loader: DataLoader,
) -> None:
    optimizer = torch.optim.AdamW(
        list(model.encoder.parameters())
        + list(model.selector.parameters()),
        lr=BELIEF_LR,
        weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(1, BELIEF_EPOCHS + 1):
        model.train()

        losses = []

        for raw_batch in loader:
            batch = move_batch(raw_batch)

            output = model(
                history=batch["history"],
                local=batch["local"],
                innovation=batch["innovation"],
                old_diag=batch["old_diag"],
                old_edges=batch["old_edges"],
                repair_diag=batch["repair_diag"],
                repair_edges=batch["repair_edges"],
                local_diag=batch["local_diag"],
                local_edges=batch["local_edges"],
            )

            graph_loss = graph_belief_loss(
                output["belief_diag"],
                output["belief_edges"],
                batch["true_diag"],
                batch["true_edges"],
            ).mean()

            class_loss = F.cross_entropy(
                output["belief_logits"],
                batch["belief_target"],
            )

            entropy = -torch.sum(
                output["posterior"]
                * torch.log(
                    output["posterior"].clamp_min(EPS)
                ),
                dim=1,
            ).mean()

            total = (
                BELIEF_GRAPH_WEIGHT * graph_loss
                + BELIEF_CLASS_WEIGHT * class_loss
                + BELIEF_ENTROPY_WEIGHT * entropy
            )

            optimizer.zero_grad(set_to_none=True)
            total.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            losses.append(
                [
                    float(total.detach().cpu()),
                    float(graph_loss.detach().cpu()),
                    float(class_loss.detach().cpu()),
                    float(entropy.detach().cpu()),
                ]
            )

        if epoch == 1 or epoch % 10 == 0:
            values = np.asarray(losses)

            print(
                f"[belief] epoch {epoch:03d}/{BELIEF_EPOCHS} "
                f"total={values[:, 0].mean():.6f} "
                f"graph={values[:, 1].mean():.6f} "
                f"class={values[:, 2].mean():.6f} "
                f"entropy={values[:, 3].mean():.6f}"
            )


def train_value_stage(
    model: TQR3B2,
    loader: DataLoader,
    metadata: pd.DataFrame,
) -> None:
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)

    for parameter in model.selector.parameters():
        parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.value_heads.parameters(),
        lr=VALUE_LR,
        weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(1, VALUE_EPOCHS + 1):
        model.train()

        losses = []

        for raw_batch in loader:
            batch = move_batch(raw_batch)

            with torch.no_grad():
                output = model(
                    history=batch["history"],
                    local=batch["local"],
                    innovation=batch["innovation"],
                    old_diag=batch["old_diag"],
                    old_edges=batch["old_edges"],
                    repair_diag=batch["repair_diag"],
                    repair_edges=batch["repair_edges"],
                    local_diag=batch["local_diag"],
                    local_edges=batch["local_edges"],
                )

            episode_index = (
                batch["episode_index"]
                .cpu()
                .numpy()
            )

            local_metadata = metadata.iloc[
                episode_index
            ]

            target_losses = np.column_stack(
                [
                    local_metadata["loss_retrieve"].to_numpy(),
                    local_metadata["loss_repair"].to_numpy(),
                    local_metadata["loss_reset"].to_numpy(),
                ]
            ).astype(np.float32)

            target_log = torch.from_numpy(
                np.log1p(target_losses)
            ).to(DEVICE)

            feature_output = model(
                history=batch["history"],
                local=batch["local"],
                innovation=batch["innovation"],
                old_diag=batch["old_diag"],
                old_edges=batch["old_edges"],
                repair_diag=batch["repair_diag"],
                repair_edges=batch["repair_edges"],
                local_diag=batch["local_diag"],
                local_edges=batch["local_edges"],
            )

            predicted = feature_output["value_ensemble"]

            target_expand = target_log.unsqueeze(1).expand_as(
                predicted
            )

            absolute_loss = F.smooth_l1_loss(
                predicted,
                target_expand,
            )

            predicted_mean = predicted.mean(dim=1)

            target_relative = torch.stack(
                [
                    target_log[:, 0] - target_log[:, 2],
                    target_log[:, 1] - target_log[:, 2],
                ],
                dim=1,
            )

            predicted_relative = torch.stack(
                [
                    predicted_mean[:, 0]
                    - predicted_mean[:, 2],
                    predicted_mean[:, 1]
                    - predicted_mean[:, 2],
                ],
                dim=1,
            )

            relative_loss = F.smooth_l1_loss(
                predicted_relative,
                target_relative,
            )

            mask = (
                torch.abs(target_relative)
                >= RANK_DEADZONE
            ).float()

            sign = torch.sign(target_relative)

            ranking_loss = (
                F.relu(
                    RANK_MARGIN
                    - sign * predicted_relative
                )
                * mask
            ).sum() / mask.sum().clamp_min(1.0)

            total = (
                VALUE_ABSOLUTE_WEIGHT * absolute_loss
                + VALUE_RELATIVE_WEIGHT * relative_loss
                + VALUE_SIGN_WEIGHT * ranking_loss
            )

            optimizer.zero_grad(set_to_none=True)
            total.backward()

            torch.nn.utils.clip_grad_norm_(
                model.value_heads.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            losses.append(
                [
                    float(total.detach().cpu()),
                    float(absolute_loss.detach().cpu()),
                    float(relative_loss.detach().cpu()),
                    float(ranking_loss.detach().cpu()),
                ]
            )

        if epoch == 1 or epoch % 10 == 0:
            values = np.asarray(losses)

            print(
                f"[value] epoch {epoch:03d}/{VALUE_EPOCHS} "
                f"total={values[:, 0].mean():.6f} "
                f"absolute={values[:, 1].mean():.6f} "
                f"relative={values[:, 2].mean():.6f} "
                f"rank={values[:, 3].mean():.6f}"
            )


@torch.no_grad()
def collect_predictions(
    model: TQR3B2,
    loader: DataLoader,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    model.eval()

    rows = []

    for raw_batch in loader:
        batch = move_batch(raw_batch)

        output = model(
            history=batch["history"],
            local=batch["local"],
            innovation=batch["innovation"],
            old_diag=batch["old_diag"],
            old_edges=batch["old_edges"],
            repair_diag=batch["repair_diag"],
            repair_edges=batch["repair_edges"],
            local_diag=batch["local_diag"],
            local_edges=batch["local_edges"],
        )

        value_ensemble = output["value_ensemble"]

        value_mean = value_ensemble.mean(dim=1)
        value_std = value_ensemble.std(
            dim=1,
            unbiased=False,
        )

        belief_graph_error = graph_belief_loss(
            output["belief_diag"],
            output["belief_edges"],
            batch["true_diag"],
            batch["true_edges"],
        )

        posterior = output["posterior"]
        posterior_entropy = -torch.sum(
            posterior * torch.log(
                posterior.clamp_min(EPS)
            ),
            dim=1,
        )

        episode_index = batch["episode_index"].cpu().numpy()

        local_metadata = metadata.iloc[
            episode_index
        ].reset_index(drop=True)

        table = pd.DataFrame(
            {
                "episode_id": local_metadata["episode_id"].to_numpy(),
                "split": local_metadata["split"].to_numpy(),
                "calendar_date": pd.to_datetime(
                    local_metadata["timestamp"]
                ).dt.date.astype(str).to_numpy(),
                "intended_regime": local_metadata[
                    "intended_regime"
                ].to_numpy(),
                "oracle_action": local_metadata[
                    "oracle_action"
                ].to_numpy(),
                "belief_target": batch["belief_target"]
                .cpu()
                .numpy(),
                "posterior_retrieve": posterior[:, 0]
                .cpu()
                .numpy(),
                "posterior_repair": posterior[:, 1]
                .cpu()
                .numpy(),
                "posterior_reset": posterior[:, 2]
                .cpu()
                .numpy(),
                "belief_graph_error": belief_graph_error
                .cpu()
                .numpy(),
                "belief_entropy": posterior_entropy.cpu().numpy(),
                "value_retrieve_raw": value_mean[:, 0]
                .cpu()
                .numpy(),
                "value_repair_raw": value_mean[:, 1]
                .cpu()
                .numpy(),
                "value_reset_raw": value_mean[:, 2]
                .cpu()
                .numpy(),
                "value_retrieve_std": value_std[:, 0]
                .cpu()
                .numpy(),
                "value_repair_std": value_std[:, 1]
                .cpu()
                .numpy(),
                "value_reset_std": value_std[:, 2]
                .cpu()
                .numpy(),
                "loss_retrieve": local_metadata[
                    "loss_retrieve"
                ].to_numpy(),
                "loss_repair": local_metadata[
                    "loss_repair"
                ].to_numpy(),
                "loss_reset": local_metadata[
                    "loss_reset"
                ].to_numpy(),
            }
        )

        rows.append(table)

    return pd.concat(rows, ignore_index=True)


def fit_affine_calibration(
    calibration: pd.DataFrame,
) -> dict[str, tuple[float, float]]:
    parameters = {}

    for action in [
        "retrieve",
        "repair",
        "reset",
    ]:
        x = calibration[
            f"value_{action}_raw"
        ].to_numpy(dtype=np.float64)

        y = np.log1p(
            calibration[
                f"loss_{action}"
            ].to_numpy(dtype=np.float64)
        )

        if np.std(x) < EPS:
            slope = 0.0
            intercept = float(np.mean(y))
        else:
            slope, intercept = np.polyfit(
                x,
                y,
                deg=1,
            )

        parameters[action] = (
            float(intercept),
            float(slope),
        )

    return parameters


def apply_calibration(
    frame: pd.DataFrame,
    parameters: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    output = frame.copy()

    for action in [
        "retrieve",
        "repair",
        "reset",
    ]:
        intercept, slope = parameters[action]

        calibrated_log = (
            intercept
            + slope * output[f"value_{action}_raw"]
        )

        output[f"risk_{action}"] = np.expm1(
            calibrated_log
        )

        output[f"risk_std_{action}"] = (
            abs(slope)
            * output[f"value_{action}_std"]
        )

    return output


def choose_policy(
    frame: pd.DataFrame,
    kappa: float,
    tau: float,
) -> pd.DataFrame:
    output = frame.copy()

    upper_r = (
        output["risk_retrieve"]
        + kappa * output["risk_std_retrieve"]
    )

    upper_p = (
        output["risk_repair"]
        + kappa * output["risk_std_repair"]
    )

    upper_z = (
        output["risk_reset"]
        + kappa * output["risk_std_reset"]
    )

    predicted = np.full(
        len(output),
        "reset",
        dtype=object,
    )

    nonreset_upper = np.minimum(
        upper_r,
        upper_p,
    )

    allow_nonreset = (
        nonreset_upper
        < upper_z - tau
    )

    retrieve_mask = (
        allow_nonreset
        & (upper_r <= upper_p)
    )

    repair_mask = (
        allow_nonreset
        & (upper_p < upper_r)
    )

    predicted[retrieve_mask] = "retrieve"
    predicted[repair_mask] = "repair"

    output["predicted_action"] = predicted
    output["selected_kappa"] = float(kappa)
    output["selected_tau"] = float(tau)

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

    output["policy_minus_reset"] = (
        output["chosen_loss"]
        - output["loss_reset"]
    )

    output["policy_regret"] = (
        output["chosen_loss"]
        - output["oracle_loss"]
    )

    return output


def select_policy(
    calibration: pd.DataFrame,
) -> tuple[float, float, pd.DataFrame]:
    rows = []
    counter = 0

    for kappa in KAPPA_GRID:
        for tau in TAU_GRID:
            candidate = choose_policy(
                calibration,
                kappa=kappa,
                tau=tau,
            )

            bootstrap = bootstrap_day_blocks(
                candidate,
                metric="policy_minus_reset",
                repeats=CALIBRATION_BOOTSTRAP_REPEATS,
                seed=SEED + 500 + counter,
            )

            counter += 1

            rows.append(
                {
                    "kappa": float(kappa),
                    "tau": float(tau),
                    "mean_policy_minus_reset": float(
                        candidate["policy_minus_reset"].mean()
                    ),
                    "upper_ci_95": float(
                        bootstrap[
                            "bootstrap_ci_95_upper"
                        ]
                    ),
                    "nonreset_fraction": float(
                        np.mean(
                            candidate["predicted_action"]
                            != "reset"
                        )
                    ),
                    "retrieve_fraction": float(
                        np.mean(
                            candidate["predicted_action"]
                            == "retrieve"
                        )
                    ),
                    "repair_fraction": float(
                        np.mean(
                            candidate["predicted_action"]
                            == "repair"
                        )
                    ),
                }
            )

    table = pd.DataFrame(rows)

    safe = table[
        table["upper_ci_95"] <= 0.0
    ].copy()

    if len(safe) == 0:
        fallback_kappa = float(max(KAPPA_GRID))
        fallback_tau = float(max(TAU_GRID))
        table["selected"] = False
        return fallback_kappa, fallback_tau, table

    safe = safe.sort_values(
        [
            "mean_policy_minus_reset",
            "nonreset_fraction",
            "kappa",
            "tau",
        ],
        ascending=[
            True,
            True,
            False,
            False,
        ],
    )

    selected = safe.iloc[0]

    kappa = float(selected["kappa"])
    tau = float(selected["tau"])

    table["selected"] = (
        np.isclose(table["kappa"], kappa)
        & np.isclose(table["tau"], tau)
    )

    return kappa, tau, table


def summary(
    frame: pd.DataFrame,
) -> dict[str, float | int]:
    predicted = (
        frame["predicted_action"]
        .value_counts()
        .reindex(
            ["retrieve", "repair", "reset"],
            fill_value=0,
        )
    )

    oracle = (
        frame["oracle_action"]
        .value_counts()
        .reindex(
            ["retrieve", "repair", "reset"],
            fill_value=0,
        )
    )

    belief_prediction = np.argmax(
        frame[
            [
                "posterior_retrieve",
                "posterior_repair",
                "posterior_reset",
            ]
        ].to_numpy(),
        axis=1,
    )

    belief_accuracy = float(
        np.mean(
            belief_prediction
            == frame["belief_target"].to_numpy()
        )
    )

    return {
        "n_episodes": int(len(frame)),
        "belief_accuracy": belief_accuracy,
        "mean_belief_graph_error": float(
            frame["belief_graph_error"].mean()
        ),
        "mean_belief_entropy": float(
            frame["belief_entropy"].mean()
        ),
        "mean_policy_minus_reset": float(
            frame["policy_minus_reset"].mean()
        ),
        "mean_policy_regret": float(
            frame["policy_regret"].mean()
        ),
        "action_accuracy": float(
            np.mean(
                frame["predicted_action"]
                == frame["oracle_action"]
            )
        ),
        "pred_retrieve_fraction": float(
            predicted["retrieve"] / len(frame)
        ),
        "pred_repair_fraction": float(
            predicted["repair"] / len(frame)
        ),
        "pred_reset_fraction": float(
            predicted["reset"] / len(frame)
        ),
        "oracle_retrieve_fraction": float(
            oracle["retrieve"] / len(frame)
        ),
        "oracle_repair_fraction": float(
            oracle["repair"] / len(frame)
        ),
        "oracle_reset_fraction": float(
            oracle["reset"] / len(frame)
        ),
    }


def value_profile(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for action in [
        "retrieve",
        "repair",
        "reset",
    ]:
        predicted = frame[
            f"risk_{action}"
        ].to_numpy(dtype=np.float64)

        actual = frame[
            f"loss_{action}"
        ].to_numpy(dtype=np.float64)

        correlation = np.nan

        if (
            np.std(predicted) > EPS
            and np.std(actual) > EPS
        ):
            correlation = float(
                np.corrcoef(
                    predicted,
                    actual,
                )[0, 1]
            )

        rows.append(
            {
                "action": action,
                "risk_actual_correlation": correlation,
                "risk_mae": float(
                    np.mean(
                        np.abs(predicted - actual)
                    )
                ),
                "estimated_risk_mean": float(
                    predicted.mean()
                ),
                "actual_loss_mean": float(
                    actual.mean()
                ),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUT_DIR}"
        )

    for path in [
        ARRAY_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    set_seed(SEED)

    archive = np.load(
        ARRAY_PATH,
        allow_pickle=False,
    )

    arrays = {
        key: archive[key]
        for key in archive.files
    }

    metadata = pd.read_csv(METADATA_PATH)
    metadata = metadata.sort_values(
        "episode_id"
    ).reset_index(drop=True)

    n_episodes = len(metadata)

    if not np.array_equal(
        metadata["episode_id"].to_numpy(),
        np.arange(n_episodes),
    ):
        raise RuntimeError(
            "episode_id does not align with archive rows."
        )

    belief_targets = candidate_action_from_graph_mse(
        arrays["old_edges"],
        arrays["repair_edges"],
        arrays["local_edges"],
        arrays["true_edges"],
    )

    oracle_index = metadata[
        "oracle_action"
    ].map(ACTION_TO_INDEX).to_numpy()

    if not np.array_equal(
        belief_targets,
        oracle_index,
    ):
        mismatch = int(
            np.sum(
                belief_targets != oracle_index
            )
        )

        raise RuntimeError(
            "Belief graph target and benchmark oracle disagree "
            f"on {mismatch} episodes."
        )

    train_indices = metadata.index[
        metadata["split"].eq("train")
    ].to_numpy()

    calibration_indices = metadata.index[
        metadata["split"].eq("calibration")
    ].to_numpy()

    evaluation_indices = metadata.index[
        metadata["split"].eq("evaluation")
    ].to_numpy()

    context_train = np.concatenate(
        [
            arrays["history_context"][train_indices],
            arrays["local_context"][train_indices],
            arrays["innovation_context"][train_indices],
        ],
        axis=0,
    )

    context_mean = context_train.mean(axis=(0, 1))
    context_scale = np.maximum(
        context_train.std(axis=(0, 1)),
        EPS,
    )

    train_dataset = SemiRealDataset(
        arrays=arrays,
        metadata=metadata,
        indices=train_indices,
        context_mean=context_mean,
        context_scale=context_scale,
        belief_targets=belief_targets,
    )

    calibration_dataset = SemiRealDataset(
        arrays=arrays,
        metadata=metadata,
        indices=calibration_indices,
        context_mean=context_mean,
        context_scale=context_scale,
        belief_targets=belief_targets,
    )

    evaluation_dataset = SemiRealDataset(
        arrays=arrays,
        metadata=metadata,
        indices=evaluation_indices,
        context_mean=context_mean,
        context_scale=context_scale,
        belief_targets=belief_targets,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    print(
        "\n===== TQ-R3-B2 / BELIEF-VALUE TRIAGE ====="
    )
    print(f"device={DEVICE}")
    print(
        f"train={len(train_dataset)}, "
        f"calibration={len(calibration_dataset)}, "
        f"evaluation={len(evaluation_dataset)}"
    )
    print(
        "True graph is used only as Stage-A semi-real "
        "supervision and held-out diagnostic; it is never model input."
    )
    print(
        "Action losses are benchmark-defined multi-horizon "
        "mechanism losses; they are not free neural rollout losses."
    )

    model = TQR3B2().to(DEVICE)

    print("\n===== STAGE A: BELIEF IDENTIFICATION =====")
    train_belief_stage(
        model,
        train_loader,
    )

    print("\n===== STAGE B: ACTION-VALUE IDENTIFICATION =====")
    train_value_stage(
        model,
        train_loader,
        metadata,
    )

    calibration_raw = collect_predictions(
        model,
        calibration_loader,
        metadata,
    )

    calibration_parameters = fit_affine_calibration(
        calibration_raw
    )

    calibration = apply_calibration(
        calibration_raw,
        calibration_parameters,
    )

    (
        selected_kappa,
        selected_tau,
        policy_grid,
    ) = select_policy(calibration)

    calibration_policy = choose_policy(
        calibration,
        selected_kappa,
        selected_tau,
    )

    evaluation_raw = collect_predictions(
        model,
        evaluation_loader,
        metadata,
    )

    evaluation = apply_calibration(
        evaluation_raw,
        calibration_parameters,
    )

    evaluation_policy = choose_policy(
        evaluation,
        selected_kappa,
        selected_tau,
    )

    calibration_summary = summary(
        calibration_policy
    )

    evaluation_summary = summary(
        evaluation_policy
    )

    evaluation_bootstrap = pd.DataFrame(
        [
            bootstrap_day_blocks(
                evaluation_policy,
                metric="policy_minus_reset",
                repeats=EVALUATION_BOOTSTRAP_REPEATS,
                seed=SEED + 10001,
            ),
            bootstrap_day_blocks(
                evaluation_policy,
                metric="policy_regret",
                repeats=EVALUATION_BOOTSTRAP_REPEATS,
                seed=SEED + 10002,
            ),
        ]
    )

    action_confusion = pd.crosstab(
        evaluation_policy["oracle_action"],
        evaluation_policy["predicted_action"],
    ).reindex(
        index=["retrieve", "repair", "reset"],
        columns=["retrieve", "repair", "reset"],
        fill_value=0,
    )

    belief_confusion = pd.crosstab(
        evaluation_policy["belief_target"],
        np.argmax(
            evaluation_policy[
                [
                    "posterior_retrieve",
                    "posterior_repair",
                    "posterior_reset",
                ]
            ].to_numpy(),
            axis=1,
        ),
    ).reindex(
        index=[0, 1, 2],
        columns=[0, 1, 2],
        fill_value=0,
    )

    belief_confusion.index = [
        "retrieve",
        "repair",
        "reset",
    ]

    belief_confusion.columns = [
        "retrieve",
        "repair",
        "reset",
    ]

    regime_profile = (
        evaluation_policy.groupby(
            "intended_regime",
            dropna=False,
        )
        .agg(
            n=("episode_id", "size"),
            belief_accuracy=(
                "belief_target",
                lambda x: float(
                    np.mean(
                        np.argmax(
                            evaluation_policy.loc[
                                x.index,
                                [
                                    "posterior_retrieve",
                                    "posterior_repair",
                                    "posterior_reset",
                                ],
                            ].to_numpy(),
                            axis=1,
                        )
                        == x.to_numpy()
                    )
                ),
            ),
            action_accuracy=(
                "predicted_action",
                lambda x: float(
                    np.mean(
                        x.to_numpy()
                        == evaluation_policy.loc[
                            x.index,
                            "oracle_action",
                        ].to_numpy()
                    )
                ),
            ),
            mean_policy_minus_reset=(
                "policy_minus_reset",
                "mean",
            ),
            mean_policy_regret=(
                "policy_regret",
                "mean",
            ),
            mean_belief_graph_error=(
                "belief_graph_error",
                "mean",
            ),
            mean_belief_entropy=(
                "belief_entropy",
                "mean",
            ),
        )
        .reset_index()
    )

    profile = value_profile(
        evaluation_policy
    )

    policy_grid["selected_kappa"] = selected_kappa
    policy_grid["selected_tau"] = selected_tau

    calibration_policy.to_csv(
        OUT_DIR / "calibration_policy.csv",
        index=False,
    )

    evaluation_policy.to_csv(
        OUT_DIR / "evaluation_policy.csv",
        index=False,
    )

    policy_grid.to_csv(
        OUT_DIR / "calibration_policy_grid.csv",
        index=False,
    )

    pd.DataFrame(
        [
            {
                "split": "calibration",
                **calibration_summary,
                "selected_kappa": selected_kappa,
                "selected_tau": selected_tau,
            },
            {
                "split": "evaluation",
                **evaluation_summary,
                "selected_kappa": selected_kappa,
                "selected_tau": selected_tau,
            },
        ]
    ).to_csv(
        OUT_DIR / "summary.csv",
        index=False,
    )

    evaluation_bootstrap.to_csv(
        OUT_DIR / "evaluation_day_block_bootstrap.csv",
        index=False,
    )

    action_confusion.to_csv(
        OUT_DIR / "evaluation_action_confusion.csv"
    )

    belief_confusion.to_csv(
        OUT_DIR / "evaluation_belief_confusion.csv"
    )

    regime_profile.to_csv(
        OUT_DIR / "evaluation_regime_profile.csv",
        index=False,
    )

    profile.to_csv(
        OUT_DIR / "evaluation_value_profile.csv",
        index=False,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "context_mean": context_mean.astype(np.float32),
            "context_scale": context_scale.astype(np.float32),
            "selected_kappa": float(selected_kappa),
            "selected_tau": float(selected_tau),
            "seed": int(SEED),
            "source": "fixed B2 train/calibration protocol",
        },
        OUT_DIR / "frozen_b2_artifact.pt",
    )

    protocol = {
        "method": "TQ-R3-B2 belief-value triage",
        "stage_A": (
            "Belief posterior over anchored historical, repaired, "
            "and local relation memories."
        ),
        "stage_A_supervision": (
            "Semi-real hidden true graph, train split only."
        ),
        "stage_B": (
            "Action-value ensemble supervised by benchmark-defined "
            "multi-horizon branch losses."
        ),
        "true_graph_as_input": False,
        "value_target_source": (
            "Benchmark mechanism losses, not free neural rollout losses."
        ),
        "policy": (
            "Calibration-selected conservative upper-risk rule."
        ),
        "selection_scope": "calibration split only",
        "evaluation_scope": "held-out semi-real evaluation split",
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== B2 POLICY GRID =====")
    print(policy_grid.round(6).to_string(index=False))

    print("\n===== B2 SUMMARY =====")
    print(
        pd.DataFrame(
            [
                {
                    "split": "calibration",
                    **calibration_summary,
                    "selected_kappa": selected_kappa,
                    "selected_tau": selected_tau,
                },
                {
                    "split": "evaluation",
                    **evaluation_summary,
                    "selected_kappa": selected_kappa,
                    "selected_tau": selected_tau,
                },
            ]
        )
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2 EVALUATION BOOTSTRAP =====")
    print(
        evaluation_bootstrap
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2 BELIEF CONFUSION =====")
    print(belief_confusion.to_string())

    print("\n===== B2 ACTION CONFUSION =====")
    print(action_confusion.to_string())

    print("\n===== B2 REGIME PROFILE =====")
    print(
        regime_profile
        .round(6)
        .to_string(index=False)
    )

    print("\n===== B2 VALUE PROFILE =====")
    print(
        profile
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n[OK] Results written to: "
        f"{OUT_DIR}"
    )


if __name__ == "__main__":
    main()
