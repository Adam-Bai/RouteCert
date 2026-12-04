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
    / "traffic_semireal_tqr3_belief_triage_v1"
)

SEED = 20261116

BATCH_SIZE = 16
EPOCHS = 70
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 1e-4

NODE_HIDDEN = 40
VALUE_HIDDEN = 80
N_VALUE_HEADS = 4

LAMBDA_BRANCH_FORECAST = 1.0
LAMBDA_BELIEF_FORECAST = 0.65
LAMBDA_VALUE = 0.75
LAMBDA_RANK = 0.30

RANK_DEADZONE = 0.010
RANK_MARGIN = 0.06

KAPPA_GRID = [0.0, 0.25, 0.50, 0.75, 1.00, 1.50]
TAU_GRID = [0.00, 0.005, 0.010, 0.020, 0.040, 0.060]

CALIBRATION_BOOTSTRAP_REPEATS = 2500
EVALUATION_BOOTSTRAP_REPEATS = 5000

EPS = 1e-8

DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("cpu")
)

ACTION_NAMES = np.asarray(
    ["retrieve", "repair", "reset"],
    dtype=object,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def row_normalize_torch(
    graph: torch.Tensor,
) -> torch.Tensor:
    return graph / graph.sum(
        dim=-1,
        keepdim=True,
    ).clamp_min(EPS)


def build_graph(
    diagonal: torch.Tensor,
    edges: torch.Tensor,
    edge_target: torch.Tensor,
    edge_source: torch.Tensor,
) -> torch.Tensor:
    batch_size, n_nodes = diagonal.shape

    graph = torch.zeros(
        batch_size,
        n_nodes,
        n_nodes,
        device=diagonal.device,
        dtype=diagonal.dtype,
    )

    graph[:, edge_target, edge_source] = edges

    diagonal_index = torch.arange(
        n_nodes,
        device=diagonal.device,
    )

    graph[:, diagonal_index, diagonal_index] = diagonal

    graph = torch.clamp(graph, min=0.0)

    return row_normalize_torch(graph)


def graph_edge_distance(
    candidate_edges: torch.Tensor,
    posterior_edges: torch.Tensor,
) -> torch.Tensor:
    return torch.mean(
        torch.square(candidate_edges - posterior_edges),
        dim=1,
        keepdim=True,
    )


def action_from_losses(
    loss_retrieve: np.ndarray,
    loss_repair: np.ndarray,
    loss_reset: np.ndarray,
) -> np.ndarray:
    losses = np.column_stack(
        [
            loss_retrieve,
            loss_repair,
            loss_reset,
        ]
    )

    return ACTION_NAMES[np.argmin(losses, axis=1)]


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
            "Need at least five date blocks for bootstrap."
        )

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    boot = np.empty(repeats, dtype=np.float64)

    for iteration in range(repeats):
        sampled = rng.integers(
            0,
            n_days,
            size=n_days,
        )

        boot[iteration] = daily[sampled].mean()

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
        "n_day_blocks": int(n_days),
        "bootstrap_repeats": int(repeats),
    }


class SemiRealTrafficDataset(Dataset):
    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        metadata: pd.DataFrame,
        indices: np.ndarray,
        context_mean: np.ndarray,
        context_scale: np.ndarray,
    ) -> None:
        self.arrays = arrays
        self.metadata = metadata.reset_index(drop=True)
        self.indices = np.asarray(indices, dtype=np.int64)

        self.context_mean = context_mean.astype(np.float32)
        self.context_scale = context_scale.astype(np.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def _normalize(
        self,
        value: np.ndarray,
    ) -> np.ndarray:
        return (
            value - self.context_mean
        ) / self.context_scale

    def __getitem__(
        self,
        position: int,
    ) -> dict[str, torch.Tensor]:
        index = int(self.indices[position])

        history = self.arrays["history_context"][index]
        local = self.arrays["local_context"][index]
        innovation = self.arrays["innovation_context"][index]

        return {
            "history": torch.from_numpy(
                self._normalize(history)
            ),
            "local": torch.from_numpy(
                self._normalize(local)
            ),
            "innovation": torch.from_numpy(
                self._normalize(innovation)
            ),
            "target": torch.from_numpy(
                self.arrays["future_target_residual"][index]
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
            "episode_index": torch.tensor(
                index,
                dtype=torch.long,
            ),
        }


class NodeTemporalEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
    ) -> None:
        super().__init__()

        self.gru = nn.GRU(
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
        feature = torch.stack(
            [history, local, innovation],
            dim=-1,
        )

        batch_size, steps, n_nodes, channels = feature.shape

        feature = (
            feature
            .permute(0, 2, 1, 3)
            .reshape(
                batch_size * n_nodes,
                steps,
                channels,
            )
        )

        _, hidden = self.gru(feature)

        return hidden[-1].reshape(
            batch_size,
            n_nodes,
            NODE_HIDDEN,
        )


class RelationPosterior(nn.Module):
    """
    Produces a belief graph from observed history, local evidence,
    innovation, and candidate old/local relation memories.

    True relation graph is never an input.
    """

    def __init__(
        self,
        hidden_dim: int,
    ) -> None:
        super().__init__()

        self.edge_mlp = nn.Sequential(
            nn.Linear(
                2 * hidden_dim + 5,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )

        self.diag_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_state: torch.Tensor,
        old_diag: torch.Tensor,
        old_edges: torch.Tensor,
        local_diag: torch.Tensor,
        local_edges: torch.Tensor,
        edge_target: torch.Tensor,
        edge_source: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_state = node_state[:, edge_target, :]
        source_state = node_state[:, edge_source, :]

        edge_feature = torch.cat(
            [
                target_state,
                source_state,
                old_edges.unsqueeze(-1),
                local_edges.unsqueeze(-1),
                (local_edges - old_edges).unsqueeze(-1),
                torch.abs(
                    local_edges - old_edges
                ).unsqueeze(-1),
                torch.square(
                    local_edges - old_edges
                ).unsqueeze(-1),
            ],
            dim=-1,
        )

        edge_output = self.edge_mlp(edge_feature)

        edge_mean = F.softplus(
            edge_output[..., 0]
        )

        edge_logvar = torch.clamp(
            edge_output[..., 1],
            min=-5.0,
            max=3.0,
        )

        diagonal_feature = torch.cat(
            [
                node_state,
                old_diag.unsqueeze(-1),
                local_diag.unsqueeze(-1),
            ],
            dim=-1,
        )

        diagonal = F.softplus(
            self.diag_mlp(diagonal_feature).squeeze(-1)
        )

        return diagonal, edge_mean, edge_logvar


class SharedGraphRollout(nn.Module):
    """
    All R/P/Z belief paths share state dynamics and output head.
    Only relation memory graph differs.
    """

    def __init__(
        self,
        hidden_dim: int,
        horizon: int,
    ) -> None:
        super().__init__()

        self.horizon = horizon

        self.update = nn.GRUCell(
            hidden_dim,
            hidden_dim,
        )

        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_state: torch.Tensor,
        graph: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, n_nodes, hidden_dim = node_state.shape

        hidden = node_state

        trajectory = []

        for _ in range(self.horizon):
            message = torch.einsum(
                "bij,bjh->bih",
                graph,
                hidden,
            )

            hidden = self.update(
                message.reshape(
                    batch_size * n_nodes,
                    hidden_dim,
                ),
                hidden.reshape(
                    batch_size * n_nodes,
                    hidden_dim,
                ),
            ).reshape(
                batch_size,
                n_nodes,
                hidden_dim,
            )

            trajectory.append(
                self.output(hidden).squeeze(-1)
            )

        return torch.stack(
            trajectory,
            dim=1,
        )


class ValueEnsemble(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        n_heads: int,
    ) -> None:
        super().__init__()

        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        feature_dim,
                        VALUE_HIDDEN,
                    ),
                    nn.GELU(),
                    nn.LayerNorm(VALUE_HIDDEN),
                    nn.Linear(
                        VALUE_HIDDEN,
                        VALUE_HIDDEN // 2,
                    ),
                    nn.GELU(),
                    nn.Linear(
                        VALUE_HIDDEN // 2,
                        1,
                    ),
                )
                for _ in range(n_heads)
            ]
        )

    def forward(
        self,
        feature: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat(
            [
                head(feature)
                for head in self.heads
            ],
            dim=1,
        )


class TQR3BeliefTriage(nn.Module):
    def __init__(
        self,
        n_nodes: int,
        horizon: int,
    ) -> None:
        super().__init__()

        self.n_nodes = n_nodes

        self.encoder = NodeTemporalEncoder(
            hidden_dim=NODE_HIDDEN,
        )

        self.posterior = RelationPosterior(
            hidden_dim=NODE_HIDDEN,
        )

        self.rollout = SharedGraphRollout(
            hidden_dim=NODE_HIDDEN,
            horizon=horizon,
        )

        global_feature_dim = 2 * NODE_HIDDEN + 5

        self.value_ensemble = ValueEnsemble(
            feature_dim=global_feature_dim,
            n_heads=N_VALUE_HEADS,
        )

    def value_feature(
        self,
        node_state: torch.Tensor,
        trajectory: torch.Tensor,
        candidate_edges: torch.Tensor,
        posterior_edges: torch.Tensor,
        posterior_logvar: torch.Tensor,
    ) -> torch.Tensor:
        graph_energy = torch.mean(
            torch.square(
                candidate_edges - posterior_edges
            )
            * torch.exp(-posterior_logvar)
            + posterior_logvar,
            dim=1,
            keepdim=True,
        )

        trajectory_mean = trajectory.mean(
            dim=(1, 2),
            keepdim=True,
        ).squeeze(-1)

        trajectory_std = trajectory.std(
            dim=(1, 2),
            keepdim=True,
        ).squeeze(-1)

        trajectory_abs = torch.abs(trajectory).mean(
            dim=(1, 2),
            keepdim=True,
        ).squeeze(-1)

        graph_delta = torch.mean(
            torch.abs(candidate_edges - posterior_edges),
            dim=1,
            keepdim=True,
        )

        global_state_mean = node_state.mean(
            dim=1,
        )

        global_state_std = node_state.std(
            dim=1,
        )

        return torch.cat(
            [
                global_state_mean,
                global_state_std,
                graph_energy,
                graph_delta,
                trajectory_mean,
                trajectory_std,
                trajectory_abs,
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
        edge_target: torch.Tensor,
        edge_source: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        node_state = self.encoder(
            history=history,
            local=local,
            innovation=innovation,
        )

        posterior_diag, posterior_edges, posterior_logvar = (
            self.posterior(
                node_state=node_state,
                old_diag=old_diag,
                old_edges=old_edges,
                local_diag=local_diag,
                local_edges=local_edges,
                edge_target=edge_target,
                edge_source=edge_source,
            )
        )

        graph_old = build_graph(
            old_diag,
            old_edges,
            edge_target,
            edge_source,
        )

        graph_repair = build_graph(
            repair_diag,
            repair_edges,
            edge_target,
            edge_source,
        )

        graph_local = build_graph(
            local_diag,
            local_edges,
            edge_target,
            edge_source,
        )

        graph_belief = build_graph(
            posterior_diag,
            posterior_edges,
            edge_target,
            edge_source,
        )

        pred_retrieve = self.rollout(
            node_state,
            graph_old,
        )

        pred_repair = self.rollout(
            node_state,
            graph_repair,
        )

        pred_reset = self.rollout(
            node_state,
            graph_local,
        )

        pred_belief = self.rollout(
            node_state,
            graph_belief,
        )

        value_retrieve = self.value_ensemble(
            self.value_feature(
                node_state,
                pred_retrieve,
                old_edges,
                posterior_edges,
                posterior_logvar,
            )
        )

        value_repair = self.value_ensemble(
            self.value_feature(
                node_state,
                pred_repair,
                repair_edges,
                posterior_edges,
                posterior_logvar,
            )
        )

        value_reset = self.value_ensemble(
            self.value_feature(
                node_state,
                pred_reset,
                local_edges,
                posterior_edges,
                posterior_logvar,
            )
        )

        return {
            "pred_retrieve": pred_retrieve,
            "pred_repair": pred_repair,
            "pred_reset": pred_reset,
            "pred_belief": pred_belief,
            "value_retrieve": value_retrieve,
            "value_repair": value_repair,
            "value_reset": value_reset,
            "posterior_diag": posterior_diag,
            "posterior_edges": posterior_edges,
            "posterior_logvar": posterior_logvar,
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


def branch_losses(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    loss_retrieve = torch.mean(
        torch.square(
            output["pred_retrieve"] - target
        ),
        dim=(1, 2),
    )

    loss_repair = torch.mean(
        torch.square(
            output["pred_repair"] - target
        ),
        dim=(1, 2),
    )

    loss_reset = torch.mean(
        torch.square(
            output["pred_reset"] - target
        ),
        dim=(1, 2),
    )

    loss_belief = torch.mean(
        torch.square(
            output["pred_belief"] - target
        ),
        dim=(1, 2),
    )

    return (
        loss_retrieve,
        loss_repair,
        loss_reset,
        loss_belief,
    )


def train_model(
    model: TQR3BeliefTriage,
    train_loader: DataLoader,
    edge_target: torch.Tensor,
    edge_source: torch.Tensor,
) -> None:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()

        history = {
            "total": [],
            "branch": [],
            "belief": [],
            "value": [],
            "rank": [],
        }

        for raw_batch in train_loader:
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
                edge_target=edge_target,
                edge_source=edge_source,
            )

            (
                loss_retrieve,
                loss_repair,
                loss_reset,
                loss_belief,
            ) = branch_losses(
                output,
                batch["target"],
            )

            branch_loss = (
                loss_retrieve.mean()
                + loss_repair.mean()
                + loss_reset.mean()
            ) / 3.0

            belief_loss = loss_belief.mean()

            target_log_loss = torch.stack(
                [
                    torch.log1p(loss_retrieve),
                    torch.log1p(loss_repair),
                    torch.log1p(loss_reset),
                ],
                dim=1,
            ).detach()

            predicted_values = torch.stack(
                [
                    output["value_retrieve"],
                    output["value_repair"],
                    output["value_reset"],
                ],
                dim=1,
            ).squeeze(-1)

            repeated_target = target_log_loss.unsqueeze(-1).expand(
                -1,
                -1,
                N_VALUE_HEADS,
            )

            value_loss = F.smooth_l1_loss(
                predicted_values,
                repeated_target,
            )

            relative_target = torch.stack(
                [
                    target_log_loss[:, 0]
                    - target_log_loss[:, 2],
                    target_log_loss[:, 1]
                    - target_log_loss[:, 2],
                ],
                dim=1,
            )

            relative_prediction = torch.stack(
                [
                    predicted_values[:, 0].mean(dim=1)
                    - predicted_values[:, 2].mean(dim=1),
                    predicted_values[:, 1].mean(dim=1)
                    - predicted_values[:, 2].mean(dim=1),
                ],
                dim=1,
            )

            rank_mask = (
                torch.abs(relative_target)
                >= RANK_DEADZONE
            ).float()

            sign_target = torch.sign(relative_target)

            rank_loss = (
                F.relu(
                    RANK_MARGIN
                    - sign_target * relative_prediction
                )
                * rank_mask
            ).sum() / rank_mask.sum().clamp_min(1.0)

            total = (
                LAMBDA_BRANCH_FORECAST * branch_loss
                + LAMBDA_BELIEF_FORECAST * belief_loss
                + LAMBDA_VALUE * value_loss
                + LAMBDA_RANK * rank_loss
            )

            optimizer.zero_grad(set_to_none=True)
            total.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            history["total"].append(
                float(total.detach().cpu())
            )

            history["branch"].append(
                float(branch_loss.detach().cpu())
            )

            history["belief"].append(
                float(belief_loss.detach().cpu())
            )

            history["value"].append(
                float(value_loss.detach().cpu())
            )

            history["rank"].append(
                float(rank_loss.detach().cpu())
            )

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"epoch {epoch:03d}/{EPOCHS} "
                f"total={np.mean(history['total']):.5f} "
                f"branch={np.mean(history['branch']):.5f} "
                f"belief={np.mean(history['belief']):.5f} "
                f"value={np.mean(history['value']):.5f} "
                f"rank={np.mean(history['rank']):.5f}"
            )


@torch.no_grad()
def collect_outputs(
    model: TQR3BeliefTriage,
    loader: DataLoader,
    edge_target: torch.Tensor,
    edge_source: torch.Tensor,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    model.eval()

    output_rows = []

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
            edge_target=edge_target,
            edge_source=edge_source,
        )

        (
            loss_retrieve,
            loss_repair,
            loss_reset,
            loss_belief,
        ) = branch_losses(
            output,
            batch["target"],
        )

        predicted_log_loss = torch.stack(
            [
                output["value_retrieve"],
                output["value_repair"],
                output["value_reset"],
            ],
            dim=1,
        ).squeeze(-1)

        value_mean = predicted_log_loss.mean(
            dim=2,
        )

        value_std = predicted_log_loss.std(
            dim=2,
            unbiased=False,
        )

        posterior_error = torch.mean(
            torch.square(
                output["posterior_edges"]
                - batch["true_edges"]
            ),
            dim=1,
        )

        posterior_uncertainty = torch.mean(
            torch.exp(
                output["posterior_logvar"]
            ),
            dim=1,
        )

        batch_index = batch["episode_index"].cpu().numpy()

        local_metadata = metadata.iloc[
            batch_index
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
                "loss_retrieve": loss_retrieve.cpu().numpy(),
                "loss_repair": loss_repair.cpu().numpy(),
                "loss_reset": loss_reset.cpu().numpy(),
                "loss_belief": loss_belief.cpu().numpy(),
                "value_retrieve_mean": value_mean[:, 0]
                .cpu()
                .numpy(),
                "value_repair_mean": value_mean[:, 1]
                .cpu()
                .numpy(),
                "value_reset_mean": value_mean[:, 2]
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
                "belief_edge_mse": posterior_error.cpu().numpy(),
                "belief_uncertainty": posterior_uncertainty
                .cpu()
                .numpy(),
            }
        )

        output_rows.append(table)

    result = pd.concat(
        output_rows,
        ignore_index=True,
    )

    return result


def fit_action_calibration(
    calibration: pd.DataFrame,
) -> dict[str, tuple[float, float]]:
    parameters = {}

    for action in [
        "retrieve",
        "repair",
        "reset",
    ]:
        x = calibration[
            f"value_{action}_mean"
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


def apply_action_calibration(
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
            + slope
            * output[f"value_{action}_mean"]
        )

        output[f"risk_{action}"] = np.expm1(
            calibrated_log
        )

        output[f"risk_std_{action}"] = (
            output[f"value_{action}_std"]
            * abs(slope)
        )

    return output


def choose_policy(
    frame: pd.DataFrame,
    kappa: float,
    tau: float,
) -> pd.DataFrame:
    output = frame.copy()

    upper_retrieve = (
        output["risk_retrieve"]
        + kappa
        * output["risk_std_retrieve"]
    )

    upper_repair = (
        output["risk_repair"]
        + kappa
        * output["risk_std_repair"]
    )

    upper_reset = (
        output["risk_reset"]
        + kappa
        * output["risk_std_reset"]
    )

    upper = np.column_stack(
        [
            upper_retrieve,
            upper_repair,
            upper_reset,
        ]
    )

    best = np.argmin(upper, axis=1)

    predicted = ACTION_NAMES[best].copy()

    nonreset_better = (
        np.minimum(
            upper_retrieve,
            upper_repair,
        )
        < upper_reset - tau
    )

    predicted[~nonreset_better] = "reset"

    output["predicted_action"] = predicted
    output["selected_kappa"] = kappa
    output["selected_tau"] = tau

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

    output["policy_regret"] = (
        output["chosen_loss"]
        - output["oracle_loss"]
    )

    output["policy_minus_reset"] = (
        output["chosen_loss"]
        - output["loss_reset"]
    )

    return output


def select_policy_on_calibration(
    calibration: pd.DataFrame,
) -> tuple[float, float, pd.DataFrame]:
    rows = []
    seed_offset = 0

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
                seed=SEED + 100 + seed_offset,
            )

            seed_offset += 1

            rows.append(
                {
                    "kappa": kappa,
                    "tau": tau,
                    "mean_policy_minus_reset": float(
                        candidate[
                            "policy_minus_reset"
                        ].mean()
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
        chosen_kappa = max(KAPPA_GRID)
        chosen_tau = max(TAU_GRID)
        table["selected"] = False
        return chosen_kappa, chosen_tau, table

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

    chosen_kappa = float(selected["kappa"])
    chosen_tau = float(selected["tau"])

    table["selected"] = (
        np.isclose(table["kappa"], chosen_kappa)
        & np.isclose(table["tau"], chosen_tau)
    )

    return chosen_kappa, chosen_tau, table


def summarize(
    frame: pd.DataFrame,
) -> dict[str, float | int]:
    action_counts = (
        frame["predicted_action"]
        .value_counts()
        .reindex(
            ["retrieve", "repair", "reset"],
            fill_value=0,
        )
    )

    oracle_counts = (
        frame["oracle_action"]
        .value_counts()
        .reindex(
            ["retrieve", "repair", "reset"],
            fill_value=0,
        )
    )

    return {
        "n_episodes": int(len(frame)),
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
            action_counts["retrieve"] / len(frame)
        ),
        "pred_repair_fraction": float(
            action_counts["repair"] / len(frame)
        ),
        "pred_reset_fraction": float(
            action_counts["reset"] / len(frame)
        ),
        "oracle_retrieve_fraction": float(
            oracle_counts["retrieve"] / len(frame)
        ),
        "oracle_repair_fraction": float(
            oracle_counts["repair"] / len(frame)
        ),
        "oracle_reset_fraction": float(
            oracle_counts["reset"] / len(frame)
        ),
        "mean_belief_edge_mse": float(
            frame["belief_edge_mse"].mean()
        ),
        "mean_belief_uncertainty": float(
            frame["belief_uncertainty"].mean()
        ),
    }


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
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

    if n_episodes != arrays[
        "history_context"
    ].shape[0]:
        raise RuntimeError(
            "Metadata and episode arrays are misaligned."
        )

    if not np.array_equal(
        metadata["episode_id"].to_numpy(),
        np.arange(n_episodes),
    ):
        raise RuntimeError(
            "episode_id must align with array row order."
        )

    edge_target = torch.from_numpy(
        arrays["edge_target"].astype(np.int64)
    ).to(DEVICE)

    edge_source = torch.from_numpy(
        arrays["edge_source"].astype(np.int64)
    ).to(DEVICE)

    n_nodes = arrays["history_context"].shape[-1]
    horizon = arrays["future_target_residual"].shape[1]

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

    context_mean = context_train.mean(
        axis=(0, 1),
    )

    context_scale = np.maximum(
        context_train.std(axis=(0, 1)),
        EPS,
    )

    train_dataset = SemiRealTrafficDataset(
        arrays=arrays,
        metadata=metadata,
        indices=train_indices,
        context_mean=context_mean,
        context_scale=context_scale,
    )

    calibration_dataset = SemiRealTrafficDataset(
        arrays=arrays,
        metadata=metadata,
        indices=calibration_indices,
        context_mean=context_mean,
        context_scale=context_scale,
    )

    evaluation_dataset = SemiRealTrafficDataset(
        arrays=arrays,
        metadata=metadata,
        indices=evaluation_indices,
        context_mean=context_mean,
        context_scale=context_scale,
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
        "\n===== TQ-R3 BELIEF TRIAGE / SEMI-REAL TRAFFIC ====="
    )
    print(f"device={DEVICE}")
    print(
        f"train={len(train_dataset)}, "
        f"calibration={len(calibration_dataset)}, "
        f"evaluation={len(evaluation_dataset)}"
    )
    print(
        f"nodes={n_nodes}, horizon={horizon}, "
        f"road_edges={len(edge_target)}"
    )
    print(
        "True relation graph is evaluation-only diagnostic; "
        "it is never passed into the model."
    )

    model = TQR3BeliefTriage(
        n_nodes=n_nodes,
        horizon=horizon,
    ).to(DEVICE)

    train_model(
        model=model,
        train_loader=train_loader,
        edge_target=edge_target,
        edge_source=edge_source,
    )

    calibration_raw = collect_outputs(
        model=model,
        loader=calibration_loader,
        edge_target=edge_target,
        edge_source=edge_source,
        metadata=metadata,
    )

    calibration_parameters = fit_action_calibration(
        calibration_raw
    )

    calibration = apply_action_calibration(
        calibration_raw,
        calibration_parameters,
    )

    (
        selected_kappa,
        selected_tau,
        selection_table,
    ) = select_policy_on_calibration(
        calibration
    )

    evaluation_raw = collect_outputs(
        model=model,
        loader=evaluation_loader,
        edge_target=edge_target,
        edge_source=edge_source,
        metadata=metadata,
    )

    evaluation = apply_action_calibration(
        evaluation_raw,
        calibration_parameters,
    )

    evaluation = choose_policy(
        evaluation,
        kappa=selected_kappa,
        tau=selected_tau,
    )

    calibration_policy = choose_policy(
        calibration,
        kappa=selected_kappa,
        tau=selected_tau,
    )

    selection_table["selected_kappa"] = (
        selected_kappa
    )
    selection_table["selected_tau"] = selected_tau

    evaluation_summary = summarize(evaluation)
    calibration_summary = summarize(calibration_policy)

    evaluation_bootstrap = pd.DataFrame(
        [
            bootstrap_day_blocks(
                evaluation,
                metric="policy_minus_reset",
                repeats=EVALUATION_BOOTSTRAP_REPEATS,
                seed=SEED + 10001,
            ),
            bootstrap_day_blocks(
                evaluation,
                metric="policy_regret",
                repeats=EVALUATION_BOOTSTRAP_REPEATS,
                seed=SEED + 10002,
            ),
        ]
    )

    confusion = pd.crosstab(
        evaluation["oracle_action"],
        evaluation["predicted_action"],
    ).reindex(
        index=["retrieve", "repair", "reset"],
        columns=["retrieve", "repair", "reset"],
        fill_value=0,
    )

    regime_profile = (
        evaluation.groupby(
            "intended_regime",
            dropna=False,
        )
        .agg(
            n=("episode_id", "size"),
            action_accuracy=(
                "predicted_action",
                lambda x: float(
                    np.mean(
                        x.to_numpy()
                        == evaluation.loc[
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
            mean_belief_edge_mse=(
                "belief_edge_mse",
                "mean",
            ),
            mean_belief_uncertainty=(
                "belief_uncertainty",
                "mean",
            ),
        )
        .reset_index()
    )

    value_profile_rows = []

    for action in [
        "retrieve",
        "repair",
        "reset",
    ]:
        estimated = evaluation[
            f"risk_{action}"
        ].to_numpy(dtype=np.float64)

        actual = evaluation[
            f"loss_{action}"
        ].to_numpy(dtype=np.float64)

        correlation = np.nan

        if (
            np.std(estimated) > EPS
            and np.std(actual) > EPS
        ):
            correlation = float(
                np.corrcoef(
                    estimated,
                    actual,
                )[0, 1]
            )

        value_profile_rows.append(
            {
                "action": action,
                "risk_actual_correlation": correlation,
                "estimated_risk_mean": float(
                    estimated.mean()
                ),
                "actual_loss_mean": float(
                    actual.mean()
                ),
                "mae": float(
                    np.mean(
                        np.abs(estimated - actual)
                    )
                ),
            }
        )

    value_profile = pd.DataFrame(
        value_profile_rows
    )

    evaluation.to_csv(
        OUT_DIR / "evaluation_policy.csv",
        index=False,
    )

    calibration_policy.to_csv(
        OUT_DIR / "calibration_policy.csv",
        index=False,
    )

    selection_table.to_csv(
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

    confusion.to_csv(
        OUT_DIR / "evaluation_action_confusion.csv"
    )

    regime_profile.to_csv(
        OUT_DIR / "evaluation_regime_profile.csv",
        index=False,
    )

    value_profile.to_csv(
        OUT_DIR / "evaluation_value_profile.csv",
        index=False,
    )

    protocol = {
        "method": (
            "TQ-R3 belief-state triage with anchored "
            "Retrieve/Repair/Reset relation memories"
        ),
        "input": {
            "history_context": "Observed semi-real history",
            "local_context": "Observed semi-real local window",
            "innovation_context": (
                "Causal innovation extracted from real traffic"
            ),
            "candidate_memories": (
                "Old, sparse-low-rank repair, and local relation paths"
            ),
        },
        "belief_posterior": (
            "Amortized relation posterior inferred from history, "
            "local evidence, innovation, and candidate memories"
        ),
        "action_values": (
            "Shared multi-horizon rollouts plus ensemble risk heads"
        ),
        "decision": (
            "Calibration-selected upper-risk rule; Reset remains "
            "default unless non-Reset has a confident estimated gain"
        ),
        "true_graph_usage": (
            "Evaluation diagnostic only; never model input or "
            "training target"
        ),
        "selection_scope": "Calibration split only",
        "evaluation_scope": "Held-out semi-real evaluation split",
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== TQ-R3 BELIEF TRIAGE POLICY SELECTION =====")
    print(
        selection_table
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TQ-R3 BELIEF TRIAGE SUMMARY =====")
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

    print("\n===== TQ-R3 BELIEF TRIAGE EVALUATION BOOTSTRAP =====")
    print(
        evaluation_bootstrap
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TQ-R3 BELIEF TRIAGE ACTION CONFUSION =====")
    print(confusion.to_string())

    print("\n===== TQ-R3 BELIEF TRIAGE REGIME PROFILE =====")
    print(
        regime_profile
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TQ-R3 BELIEF TRIAGE VALUE PROFILE =====")
    print(
        value_profile
        .round(6)
        .to_string(index=False)
    )

    print(
        "\n[OK] Results written to: "
        f"{OUT_DIR}"
    )


if __name__ == "__main__":
    main()
