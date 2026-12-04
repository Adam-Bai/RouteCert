from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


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

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c3_structured_relation_memory_tq_r3_v1"
)

# ============================================================
# Frozen experimental protocol.
#
# - Original train split only.
# - No outer validation access.
# - No test access.
# - Two strictly chronological rolling-origin folds.
# ============================================================

SEED = 20261025

INPUT_STEPS = 12                  # 1 hour
HORIZON = 3                       # 15 minutes
OLDER_HISTORY_STEPS = 576         # 48 hours
LOCAL_STEPS = 48                  # 4 hours
ANCHOR_STRIDE = 12                # one sample per hour

STEPS_PER_DAY = 288
SLOTS_PER_WEEK = 7 * STEPS_PER_DAY
MIN_WEEKLY_BASELINE_OBSERVATIONS = 2

ROAD_TOPK_PER_TARGET = 8
RELATION_EMA_SPAN = 48            # 4h causal edge-memory
LAG_STEPS = [1, 2, 3]             # 5, 10, 15 min propagation

STATIC_RELATION_WEIGHT = 0.50
DYNAMIC_RELATION_WEIGHT = 0.50

HIDDEN_DIM = 48
BATCH_SIZE = 16
PREDICTOR_EPOCHS = 35
Q_EPOCHS = 140
LEARNING_RATE = 1e-3
Q_LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4

GAMMA_FLOOR = 0.05
GAMMA_RANGE = 0.90
GAMMA_INTERIOR_WEIGHT = 0.002

BLOCK_BOOTSTRAP_REPEATS = 5000
EPS = 1e-8

# train_end, calibration_end, evaluation_end
ROLLING_FOLDS = [
    ("fold_1", 0.50, 0.65, 0.80),
    ("fold_2", 0.65, 0.80, 1.00),
]

DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("cpu")
)


# ============================================================
# Utilities
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def row_normalize(matrix: np.ndarray) -> np.ndarray:
    denominator = np.maximum(
        matrix.sum(axis=1, keepdims=True),
        EPS,
    )
    return matrix / denominator


def row_normalize_torch(matrix: torch.Tensor) -> torch.Tensor:
    denominator = matrix.sum(dim=-1, keepdim=True).clamp_min(EPS)
    return matrix / denominator


def action_name_from_losses(
    loss_retrieve: np.ndarray,
    loss_repair: np.ndarray,
    loss_reset: np.ndarray,
) -> np.ndarray:
    stacked = np.column_stack(
        [loss_retrieve, loss_repair, loss_reset]
    )

    names = np.asarray(
        ["retrieve", "repair", "reset"],
        dtype=object,
    )

    return names[np.argmin(stacked, axis=1)]


def day_block_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    seed: int,
) -> dict[str, float]:
    daily = (
        frame.groupby("calendar_date", sort=True)[metric]
        .mean()
        .to_numpy(dtype=np.float64)
    )

    if len(daily) < 5:
        raise RuntimeError(
            "Too few calendar-day blocks for bootstrap."
        )

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    boot = np.empty(
        BLOCK_BOOTSTRAP_REPEATS,
        dtype=np.float64,
    )

    for repeat in range(BLOCK_BOOTSTRAP_REPEATS):
        index = rng.integers(0, n_days, size=n_days)
        boot[repeat] = daily[index].mean()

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
        "bootstrap_repeats": BLOCK_BOOTSTRAP_REPEATS,
    }


# ============================================================
# Causal signal transformation
# ============================================================

def causal_weekly_baseline(
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each t, baseline[t] is constructed before values[t]
    is incorporated.

    Primary baseline:
      historical mean at same weekday x five-minute slot.

    Fallback:
      historical global mean.

    Anchors are later restricted to locations with at least two
    prior same-week-slot observations, so the fallback is not used
    on evaluated targets.
    """
    n_steps, n_nodes = values.shape

    slot_sum = np.zeros(
        (SLOTS_PER_WEEK, n_nodes),
        dtype=np.float64,
    )

    slot_count = np.zeros(
        SLOTS_PER_WEEK,
        dtype=np.int32,
    )

    global_sum = np.zeros(
        n_nodes,
        dtype=np.float64,
    )

    global_count = 0

    baseline = np.empty_like(values, dtype=np.float64)
    prior_count = np.zeros(n_steps, dtype=np.int32)

    for t, timestamp in enumerate(timestamps):
        slot = (
            timestamp.dayofweek * STEPS_PER_DAY
            + timestamp.hour * 12
            + timestamp.minute // 5
        )

        prior_count[t] = slot_count[slot]

        if slot_count[slot] > 0:
            baseline[t] = (
                slot_sum[slot] / slot_count[slot]
            )
        elif global_count > 0:
            baseline[t] = global_sum / global_count
        else:
            baseline[t] = values[t]

        slot_sum[slot] += values[t]
        slot_count[slot] += 1

        global_sum += values[t]
        global_count += 1

    return baseline, prior_count


def causal_ema(
    values: np.ndarray,
    span: int,
) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)

    output = np.empty_like(values, dtype=np.float64)
    state = np.zeros(values.shape[1], dtype=np.float64)

    for t in range(len(values)):
        state = (
            (1.0 - alpha) * state
            + alpha * values[t]
        )
        output[t] = state

    return output


# ============================================================
# Road-constrained dynamic relation memory
# ============================================================

def build_static_relation(
    static_adjacency: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct directed message matrix:

      graph[target, source]

    For each target node, retain top road-supported source nodes.
    """
    static = np.maximum(
        static_adjacency.astype(np.float64),
        0.0,
    )

    n_nodes = static.shape[0]

    support = np.zeros(
        (n_nodes, n_nodes),
        dtype=bool,
    )

    for target in range(n_nodes):
        row = static[target].copy()
        row[target] = 0.0

        candidate = np.flatnonzero(row > EPS)

        if len(candidate) == 0:
            candidate = np.flatnonzero(
                static[:, target] > EPS
            )

        if len(candidate) == 0:
            continue

        weights = np.maximum(
            static[target, candidate],
            static[candidate, target],
        )

        keep = candidate[
            np.argsort(weights)[
                -min(ROAD_TOPK_PER_TARGET, len(candidate)):
            ]
        ]

        support[target, keep] = True

    np.fill_diagonal(support, True)

    relation = np.zeros_like(static)

    target_index, source_index = np.where(support)

    relation[target_index, source_index] = np.maximum(
        static[target_index, source_index],
        static[source_index, target_index],
    )

    np.fill_diagonal(relation, 1.0)

    relation = row_normalize(relation)

    edge_mask = support.copy()
    np.fill_diagonal(edge_mask, False)

    edge_target, edge_source = np.where(edge_mask)

    if len(edge_target) < 100:
        raise RuntimeError(
            "Road support has too few directed edges."
        )

    return (
        relation.astype(np.float32),
        support,
        edge_target.astype(np.int64),
        edge_source.astype(np.int64),
    )


def build_dynamic_relation_snapshots(
    innovation: np.ndarray,
    static_relation: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    snapshot_times: list[int],
) -> dict[int, np.ndarray]:
    """
    Causal dynamic relation graph using exponentially weighted
    lagged innovation correlations on road-supported edges.

    For each directed edge source -> target and lag l:

      corr_l(t)
      ≈ E[i_source(t-l)i_target(t)] /
        sqrt(E[i_source^2]E[i_target^2])

    Graph snapshots only use data available at snapshot time.
    """
    needed = set(snapshot_times)

    if not needed:
        raise RuntimeError("No requested graph snapshots.")

    max_time = max(needed)
    n_nodes = innovation.shape[1]
    n_edges = len(edge_target)

    alpha = 2.0 / (RELATION_EMA_SPAN + 1.0)

    cross = np.zeros(
        (len(LAG_STEPS), n_edges),
        dtype=np.float64,
    )

    source_sq = np.zeros_like(cross)
    target_sq = np.zeros_like(cross)

    snapshots: dict[int, np.ndarray] = {}

    for t in range(max_time + 1):
        for lag_index, lag in enumerate(LAG_STEPS):
            if t < lag:
                continue

            x = innovation[t - lag, edge_source]
            y = innovation[t, edge_target]

            cross[lag_index] = (
                (1.0 - alpha) * cross[lag_index]
                + alpha * x * y
            )

            source_sq[lag_index] = (
                (1.0 - alpha) * source_sq[lag_index]
                + alpha * np.square(x)
            )

            target_sq[lag_index] = (
                (1.0 - alpha) * target_sq[lag_index]
                + alpha * np.square(y)
            )

        if t not in needed:
            continue

        denominator = np.sqrt(
            source_sq * target_sq
        )

        correlation = cross / np.maximum(
            denominator,
            EPS,
        )

        # Preserve positively aligned propagation only.
        edge_weight = np.maximum(
            correlation.max(axis=0),
            0.0,
        )

        dynamic = np.zeros(
            (n_nodes, n_nodes),
            dtype=np.float64,
        )

        dynamic[edge_target, edge_source] = edge_weight
        np.fill_diagonal(dynamic, 1.0)

        dynamic = row_normalize(dynamic)

        graph = (
            STATIC_RELATION_WEIGHT
            * static_relation
            + DYNAMIC_RELATION_WEIGHT
            * dynamic
        )

        graph = row_normalize(graph)

        snapshots[t] = graph.astype(np.float16)

    missing = needed - set(snapshots)

    if missing:
        raise RuntimeError(
            f"Missing graph snapshots: {len(missing)}"
        )

    return snapshots


# ============================================================
# Sample construction
# ============================================================

@dataclass
class SampleStore:
    anchors: np.ndarray
    timestamps_ns: np.ndarray
    x_residual: np.ndarray
    x_innovation: np.ndarray
    y_residual: np.ndarray
    y_speed: np.ndarray
    future_baseline: np.ndarray
    graph_old: np.ndarray
    graph_local: np.ndarray


def build_sample_store(
    values: np.ndarray,
    baseline: np.ndarray,
    residual: np.ndarray,
    innovation: np.ndarray,
    prior_weekly_count: np.ndarray,
    timestamps: pd.DatetimeIndex,
    train_end: int,
    snapshots: dict[int, np.ndarray],
) -> SampleStore:
    first_anchor = (
        OLDER_HISTORY_STEPS
        + LOCAL_STEPS
        + INPUT_STEPS
        + max(LAG_STEPS)
    )

    last_anchor = train_end - HORIZON - 1

    candidates = np.arange(
        first_anchor,
        last_anchor + 1,
        ANCHOR_STRIDE,
        dtype=np.int64,
    )

    valid = candidates[
        (
            prior_weekly_count[candidates]
            >= MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
        & (
            prior_weekly_count[candidates + HORIZON]
            >= MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
    ]

    if len(valid) < 500:
        raise RuntimeError(
            f"Too few valid C3 anchors: {len(valid)}"
        )

    n_samples = len(valid)
    n_nodes = values.shape[1]

    x_residual = np.empty(
        (n_samples, INPUT_STEPS, n_nodes),
        dtype=np.float32,
    )

    x_innovation = np.empty_like(x_residual)

    y_residual = np.empty(
        (n_samples, n_nodes),
        dtype=np.float32,
    )

    y_speed = np.empty_like(y_residual)
    future_baseline = np.empty_like(y_residual)

    graph_old = np.empty(
        (n_samples, n_nodes, n_nodes),
        dtype=np.float16,
    )

    graph_local = np.empty_like(graph_old)

    for index, anchor in enumerate(valid):
        old_snapshot_time = (
            anchor - LOCAL_STEPS - 1
        )

        local_snapshot_time = anchor - 1

        if (
            old_snapshot_time not in snapshots
            or local_snapshot_time not in snapshots
        ):
            raise RuntimeError(
                "Graph snapshot unavailable for anchor."
            )

        x_residual[index] = residual[
            anchor - INPUT_STEPS:anchor
        ]

        x_innovation[index] = innovation[
            anchor - INPUT_STEPS:anchor
        ]

        y_residual[index] = residual[
            anchor + HORIZON
        ]

        y_speed[index] = values[
            anchor + HORIZON
        ]

        future_baseline[index] = baseline[
            anchor + HORIZON
        ]

        graph_old[index] = snapshots[
            old_snapshot_time
        ]

        graph_local[index] = snapshots[
            local_snapshot_time
        ]

    return SampleStore(
        anchors=valid,
        timestamps_ns=timestamps[valid].view("int64"),
        x_residual=x_residual,
        x_innovation=x_innovation,
        y_residual=y_residual,
        y_speed=y_speed,
        future_baseline=future_baseline,
        graph_old=graph_old,
        graph_local=graph_local,
    )


class TrafficDataset(Dataset):
    def __init__(
        self,
        store: SampleStore,
        indices: np.ndarray,
        residual_mean: np.ndarray,
        residual_scale: np.ndarray,
    ) -> None:
        self.store = store
        self.indices = np.asarray(indices, dtype=np.int64)

        self.mean = residual_mean.astype(np.float32)
        self.scale = residual_scale.astype(np.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict[str, torch.Tensor]:
        index = self.indices[position]

        x_res = (
            self.store.x_residual[index] - self.mean
        ) / self.scale

        x_innov = (
            self.store.x_innovation[index]
        ) / self.scale

        y_res = (
            self.store.y_residual[index] - self.mean
        ) / self.scale

        return {
            "x_residual": torch.from_numpy(x_res),
            "x_innovation": torch.from_numpy(x_innov),
            "y_residual_norm": torch.from_numpy(y_res),
            "y_speed": torch.from_numpy(
                self.store.y_speed[index]
            ),
            "future_baseline": torch.from_numpy(
                self.store.future_baseline[index]
            ),
            "graph_old": torch.from_numpy(
                self.store.graph_old[index].astype(np.float32)
            ),
            "graph_local": torch.from_numpy(
                self.store.graph_local[index].astype(np.float32)
            ),
            "anchor": torch.tensor(
                int(self.store.anchors[index]),
                dtype=torch.long,
            ),
            "timestamp_ns": torch.tensor(
                int(self.store.timestamps_ns[index]),
                dtype=torch.long,
            ),
        }


# ============================================================
# Shared structured relation-memory predictor
# ============================================================

class SharedRelationMemoryPredictor(nn.Module):
    """
    All action paths share:
      - temporal node encoder,
      - static-road aggregation,
      - graph aggregation weights,
      - output head.

    Actions differ only in relation-memory graph:
      G_R, G_P, G_Z.
    """
    def __init__(
        self,
        static_relation: np.ndarray,
        road_support: np.ndarray,
    ) -> None:
        super().__init__()

        n_nodes = static_relation.shape[0]

        self.n_nodes = n_nodes

        self.node_gru = nn.GRU(
            input_size=2,
            hidden_size=HIDDEN_DIM,
            batch_first=True,
        )

        self.self_linear = nn.Linear(
            HIDDEN_DIM,
            HIDDEN_DIM,
            bias=False,
        )

        self.road_linear = nn.Linear(
            HIDDEN_DIM,
            HIDDEN_DIM,
            bias=False,
        )

        self.memory_linear = nn.Linear(
            HIDDEN_DIM,
            HIDDEN_DIM,
            bias=False,
        )

        self.norm = nn.LayerNorm(HIDDEN_DIM)

        self.repair_node_gate = nn.Sequential(
            nn.Linear(HIDDEN_DIM + 2, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, 1),
        )

        self.output_head = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, 1),
        )

        self.register_buffer(
            "static_relation",
            torch.from_numpy(
                static_relation.astype(np.float32)
            ),
        )

        self.register_buffer(
            "road_support",
            torch.from_numpy(
                road_support.astype(np.float32)
            ),
        )

    def temporal_encode(
        self,
        x_residual: torch.Tensor,
        x_innovation: torch.Tensor,
    ) -> torch.Tensor:
        """
        Inputs:
          [B, L, N]

        Output:
          H [B, N, hidden]
        """
        features = torch.stack(
            [x_residual, x_innovation],
            dim=-1,
        )

        batch, steps, nodes, channels = features.shape

        sequence = (
            features
            .permute(0, 2, 1, 3)
            .reshape(batch * nodes, steps, channels)
        )

        _, hidden = self.node_gru(sequence)

        return hidden[-1].reshape(
            batch,
            nodes,
            HIDDEN_DIM,
        )

    def repair_graph(
        self,
        hidden: torch.Tensor,
        graph_old: torch.Tensor,
        graph_local: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Structured constrained repair:

          G_P = RowNorm[G_R + Gamma ⊙ (G_Z - G_R)]

        Gamma comes from node-level causal context and is restricted
        to road-supported relation paths.
        """
        delta = graph_local - graph_old

        delta_out = torch.abs(delta).sum(
            dim=-1,
            keepdim=True,
        )

        delta_in = torch.abs(delta).sum(
            dim=-2,
        ).unsqueeze(-1)

        gate_input = torch.cat(
            [hidden, delta_out, delta_in],
            dim=-1,
        )

        node_gate = torch.sigmoid(
            self.repair_node_gate(gate_input)
        ).squeeze(-1)

        edge_gate = (
            node_gate.unsqueeze(-1)
            * node_gate.unsqueeze(-2)
        )

        gamma = (
            GAMMA_FLOOR
            + GAMMA_RANGE * edge_gate
        )

        support = self.road_support.unsqueeze(0)

        gamma = gamma * support

        graph_repair = (
            graph_old
            + gamma * delta
        )

        graph_repair = torch.clamp(
            graph_repair,
            min=0.0,
        )

        graph_repair = row_normalize_torch(graph_repair)

        return graph_repair, gamma

    def graph_decode(
        self,
        hidden: torch.Tensor,
        relation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        road_message = torch.einsum(
            "ij,bjh->bih",
            self.static_relation,
            hidden,
        )

        memory_message = torch.einsum(
            "bij,bjh->bih",
            relation,
            hidden,
        )

        representation = self.norm(
            hidden
            + self.self_linear(hidden)
            + self.road_linear(road_message)
            + self.memory_linear(memory_message)
        )

        representation = F.gelu(representation)

        prediction = self.output_head(
            representation
        ).squeeze(-1)

        return prediction, representation

    def forward(
        self,
        x_residual: torch.Tensor,
        x_innovation: torch.Tensor,
        graph_old: torch.Tensor,
        graph_local: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hidden = self.temporal_encode(
            x_residual=x_residual,
            x_innovation=x_innovation,
        )

        graph_repair, gamma = self.repair_graph(
            hidden=hidden,
            graph_old=graph_old,
            graph_local=graph_local,
        )

        pred_r, z_r = self.graph_decode(
            hidden,
            graph_old,
        )

        pred_p, z_p = self.graph_decode(
            hidden,
            graph_repair,
        )

        pred_z, z_z = self.graph_decode(
            hidden,
            graph_local,
        )

        # Fully causal action-value representation.
        prediction_gap_rp = torch.mean(
            torch.abs(pred_r - pred_p),
            dim=1,
            keepdim=True,
        )

        prediction_gap_pz = torch.mean(
            torch.abs(pred_p - pred_z),
            dim=1,
            keepdim=True,
        )

        gamma_mean = gamma.mean(
            dim=(1, 2),
            keepdim=False,
        ).unsqueeze(-1)

        gamma_std = gamma.std(
            dim=(1, 2),
            keepdim=False,
        ).unsqueeze(-1)

        context = torch.cat(
            [
                hidden.mean(dim=1),
                z_r.mean(dim=1),
                z_p.mean(dim=1),
                z_z.mean(dim=1),
                prediction_gap_rp,
                prediction_gap_pz,
                gamma_mean,
                gamma_std,
            ],
            dim=1,
        )

        return {
            "pred_retrieve": pred_r,
            "pred_repair": pred_p,
            "pred_reset": pred_z,
            "graph_repair": graph_repair,
            "gamma": gamma,
            "context": context,
        }


class ActionValueHead(nn.Module):
    """
    Predicts relative branch risks:

      Q_R ~= E[loss_R - loss_Z | causal context]
      Q_P ~= E[loss_P - loss_Z | causal context]

    Reset is reference action with Q_Z = 0.
    """
    def __init__(
        self,
        feature_dim: int,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(feature_dim, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM // 2, 2),
        )

    def forward(
        self,
        context: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(context)


# ============================================================
# Training and action-value calibration
# ============================================================

def train_predictor(
    model: SharedRelationMemoryPredictor,
    dataset: TrafficDataset,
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

    for epoch in range(1, PREDICTOR_EPOCHS + 1):
        model.train()

        running = []

        for batch in loader:
            x_residual = batch["x_residual"].to(
                DEVICE,
                non_blocking=True,
            )

            x_innovation = batch["x_innovation"].to(
                DEVICE,
                non_blocking=True,
            )

            target = batch["y_residual_norm"].to(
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

            loss_r = F.mse_loss(
                output["pred_retrieve"],
                target,
            )

            loss_p = F.mse_loss(
                output["pred_repair"],
                target,
            )

            loss_z = F.mse_loss(
                output["pred_reset"],
                target,
            )

            # Weakly prevents the repair controller from collapsing
            # to a purely endpoint-like graph on every sample.
            gamma = output["gamma"]

            interior = torch.mean(
                gamma * (1.0 - gamma)
            )

            loss = (
                (loss_r + loss_p + loss_z) / 3.0
                - GAMMA_INTERIOR_WEIGHT * interior
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            running.append(float(loss.detach().cpu()))

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"[{fold_name}] predictor epoch "
                f"{epoch:03d}/{PREDICTOR_EPOCHS} "
                f"loss={np.mean(running):.6f}"
            )


@torch.no_grad()
def collect_branch_outputs(
    model: SharedRelationMemoryPredictor,
    dataset: TrafficDataset,
    residual_mean: np.ndarray,
    residual_scale: np.ndarray,
) -> dict[str, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    model.eval()

    contexts = []
    losses_r = []
    losses_p = []
    losses_z = []
    gamma_mean = []
    anchors = []
    timestamps = []

    mean_t = torch.from_numpy(
        residual_mean.astype(np.float32)
    ).to(DEVICE)

    scale_t = torch.from_numpy(
        residual_scale.astype(np.float32)
    ).to(DEVICE)

    for batch in loader:
        x_residual = batch["x_residual"].to(
            DEVICE,
            non_blocking=True,
        )

        x_innovation = batch["x_innovation"].to(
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

        future_baseline = batch["future_baseline"].to(
            DEVICE,
            non_blocking=True,
        )

        y_speed = batch["y_speed"].to(
            DEVICE,
            non_blocking=True,
        )

        output = model(
            x_residual=x_residual,
            x_innovation=x_innovation,
            graph_old=graph_old,
            graph_local=graph_local,
        )

        def raw_speed(
            normalized_residual: torch.Tensor,
        ) -> torch.Tensor:
            return (
                normalized_residual * scale_t
                + mean_t
                + future_baseline
            )

        pred_r = raw_speed(output["pred_retrieve"])
        pred_p = raw_speed(output["pred_repair"])
        pred_z = raw_speed(output["pred_reset"])

        per_sample_r = torch.mean(
            torch.square(pred_r - y_speed),
            dim=1,
        )

        per_sample_p = torch.mean(
            torch.square(pred_p - y_speed),
            dim=1,
        )

        per_sample_z = torch.mean(
            torch.square(pred_z - y_speed),
            dim=1,
        )

        contexts.append(
            output["context"].cpu().numpy()
        )

        losses_r.append(per_sample_r.cpu().numpy())
        losses_p.append(per_sample_p.cpu().numpy())
        losses_z.append(per_sample_z.cpu().numpy())

        gamma_mean.append(
            output["gamma"]
            .mean(dim=(1, 2))
            .cpu()
            .numpy()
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
        "gamma_mean": np.concatenate(gamma_mean),
        "anchor": np.concatenate(anchors),
        "timestamp_ns": np.concatenate(timestamps),
    }


def train_action_value_head(
    calibration: dict[str, np.ndarray],
    fold_name: str,
) -> tuple[
    ActionValueHead,
    np.ndarray,
    np.ndarray,
    float,
]:
    context = calibration["context"].astype(np.float32)

    target = np.column_stack(
        [
            calibration["loss_retrieve"]
            - calibration["loss_reset"],
            calibration["loss_repair"]
            - calibration["loss_reset"],
        ]
    ).astype(np.float32)

    feature_mean = context.mean(axis=0)
    feature_scale = np.maximum(
        context.std(axis=0),
        EPS,
    )

    normalized_context = (
        (context - feature_mean)
        / feature_scale
    )

    target_scale = max(
        float(np.std(target)),
        1.0,
    )

    normalized_target = target / target_scale

    model = ActionValueHead(
        feature_dim=context.shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Q_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    tensor_x = torch.from_numpy(
        normalized_context
    )

    tensor_y = torch.from_numpy(
        normalized_target
    )

    dataset = torch.utils.data.TensorDataset(
        tensor_x,
        tensor_y,
    )

    loader = DataLoader(
        dataset,
        batch_size=min(BATCH_SIZE * 2, len(dataset)),
        shuffle=True,
    )

    for epoch in range(1, Q_EPOCHS + 1):
        model.train()
        history = []

        for x_batch, y_batch in loader:
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            prediction = model(x_batch)

            loss = F.smooth_l1_loss(
                prediction,
                y_batch,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            history.append(float(loss.detach().cpu()))

        if epoch % 40 == 0 or epoch == 1:
            print(
                f"[{fold_name}] action-value epoch "
                f"{epoch:03d}/{Q_EPOCHS} "
                f"loss={np.mean(history):.6f}"
            )

    return (
        model,
        feature_mean,
        feature_scale,
        target_scale,
    )


@torch.no_grad()
def evaluate_policy(
    action_value_head: ActionValueHead,
    evaluation: dict[str, np.ndarray],
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    target_scale: float,
    fold_name: str,
) -> pd.DataFrame:
    context = evaluation["context"].astype(np.float32)

    normalized_context = (
        (context - feature_mean)
        / feature_scale
    ).astype(np.float32)

    action_value_head.eval()

    q_relative = (
        action_value_head(
            torch.from_numpy(normalized_context).to(DEVICE)
        )
        .cpu()
        .numpy()
        * target_scale
    )

    q_retrieve = q_relative[:, 0]
    q_repair = q_relative[:, 1]
    q_reset = np.zeros(len(q_relative), dtype=np.float64)

    predicted_values = np.column_stack(
        [q_retrieve, q_repair, q_reset]
    )

    actions = np.asarray(
        ["retrieve", "repair", "reset"],
        dtype=object,
    )

    predicted_action = actions[
        np.argmin(predicted_values, axis=1)
    ]

    loss_r = evaluation["loss_retrieve"]
    loss_p = evaluation["loss_repair"]
    loss_z = evaluation["loss_reset"]

    chosen_loss = np.select(
        [
            predicted_action == "retrieve",
            predicted_action == "repair",
            predicted_action == "reset",
        ],
        [
            loss_r,
            loss_p,
            loss_z,
        ],
    ).astype(np.float64)

    oracle_loss = np.minimum.reduce(
        [loss_r, loss_p, loss_z]
    )

    oracle_action = action_name_from_losses(
        loss_r,
        loss_p,
        loss_z,
    )

    timestamp = pd.to_datetime(
        evaluation["timestamp_ns"].astype(np.int64)
    )

    output = pd.DataFrame(
        {
            "fold": fold_name,
            "anchor_index": evaluation["anchor"],
            "timestamp": timestamp.astype(str),
            "calendar_date": timestamp.date.astype(str),
            "loss_retrieve": loss_r,
            "loss_repair": loss_p,
            "loss_reset": loss_z,
            "oracle_action": oracle_action,
            "predicted_action": predicted_action,
            "oracle_loss": oracle_loss,
            "chosen_loss": chosen_loss,
            "policy_regret": chosen_loss - oracle_loss,
            "policy_minus_reset_loss": chosen_loss - loss_z,
            "q_retrieve_minus_reset": q_retrieve,
            "q_repair_minus_reset": q_repair,
            "gamma_mean": evaluation["gamma_mean"],
        }
    )

    return output


# ============================================================
# Fold execution
# ============================================================

def run_fold(
    fold_name: str,
    train_indices: np.ndarray,
    calibration_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    store: SampleStore,
    static_relation: np.ndarray,
    road_support: np.ndarray,
) -> pd.DataFrame:
    # Strictly fit residual normalization on predictor-training period.
    fit_residual = store.x_residual[
        train_indices
    ].reshape(-1, store.x_residual.shape[-1])

    residual_mean = fit_residual.mean(axis=0)
    residual_scale = np.maximum(
        fit_residual.std(axis=0),
        EPS,
    )

    train_dataset = TrafficDataset(
        store=store,
        indices=train_indices,
        residual_mean=residual_mean,
        residual_scale=residual_scale,
    )

    calibration_dataset = TrafficDataset(
        store=store,
        indices=calibration_indices,
        residual_mean=residual_mean,
        residual_scale=residual_scale,
    )

    evaluation_dataset = TrafficDataset(
        store=store,
        indices=evaluation_indices,
        residual_mean=residual_mean,
        residual_scale=residual_scale,
    )

    model = SharedRelationMemoryPredictor(
        static_relation=static_relation,
        road_support=road_support,
    ).to(DEVICE)

    print(
        f"\n===== {fold_name.upper()} ====="
    )
    print(
        f"predictor train={len(train_dataset)}, "
        f"Q calibration={len(calibration_dataset)}, "
        f"evaluation={len(evaluation_dataset)}"
    )

    train_predictor(
        model=model,
        dataset=train_dataset,
        fold_name=fold_name,
    )

    calibration = collect_branch_outputs(
        model=model,
        dataset=calibration_dataset,
        residual_mean=residual_mean,
        residual_scale=residual_scale,
    )

    (
        q_head,
        feature_mean,
        feature_scale,
        target_scale,
    ) = train_action_value_head(
        calibration=calibration,
        fold_name=fold_name,
    )

    evaluation = collect_branch_outputs(
        model=model,
        dataset=evaluation_dataset,
        residual_mean=residual_mean,
        residual_scale=residual_scale,
    )

    return evaluate_policy(
        action_value_head=q_head,
        evaluation=evaluation,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        target_scale=target_scale,
        fold_name=fold_name,
    )


def summarize_fold(
    frame: pd.DataFrame,
) -> dict[str, float | str]:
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
        "fold": str(frame["fold"].iloc[0]),
        "n_anchors": int(len(frame)),
        "n_days": int(frame["calendar_date"].nunique()),
        "mean_policy_regret": float(
            frame["policy_regret"].mean()
        ),
        "mean_policy_minus_reset": float(
            frame["policy_minus_reset_loss"].mean()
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
        "mean_gamma": float(
            frame["gamma_mean"].mean()
        ),
    }


# ============================================================
# Main
# ============================================================

def main() -> None:
    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    set_seed(SEED)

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
        "\n===== TQ-R3-SRM: STRUCTURED RELATION-MEMORY TRAFFIC ====="
    )
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print("Scope: original METR-LA train interval only")
    print(f"Device: {DEVICE}")
    print(
        "Architecture: causal seasonal residuals + "
        "road-constrained dynamic relation memory + "
        "shared predictor + direct action-value head."
    )

    baseline, prior_weekly_count = causal_weekly_baseline(
        values=values,
        timestamps=timestamps,
    )

    residual = values - baseline

    fast = causal_ema(
        values=residual,
        span=6,
    )

    slow = causal_ema(
        values=residual,
        span=48,
    )

    innovation = fast - slow

    (
        static_relation,
        road_support,
        edge_target,
        edge_source,
    ) = build_static_relation(
        static_adjacency=static_adjacency
    )

    print(
        f"Road-supported directed edges: "
        f"{len(edge_target)}"
    )

    first_anchor = (
        OLDER_HISTORY_STEPS
        + LOCAL_STEPS
        + INPUT_STEPS
        + max(LAG_STEPS)
    )

    candidate_anchors = np.arange(
        first_anchor,
        train_end - HORIZON,
        ANCHOR_STRIDE,
        dtype=np.int64,
    )

    valid_anchors = candidate_anchors[
        (
            prior_weekly_count[candidate_anchors]
            >= MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
        & (
            prior_weekly_count[
                candidate_anchors + HORIZON
            ]
            >= MIN_WEEKLY_BASELINE_OBSERVATIONS
        )
    ]

    snapshot_times = sorted(
        set(
            np.concatenate(
                [
                    valid_anchors - 1,
                    valid_anchors - LOCAL_STEPS - 1,
                ]
            ).tolist()
        )
    )

    print(
        f"Candidate anchors: {len(valid_anchors)}"
    )
    print(
        f"Required relation snapshots: {len(snapshot_times)}"
    )

    snapshots = build_dynamic_relation_snapshots(
        innovation=innovation,
        static_relation=static_relation,
        edge_target=edge_target,
        edge_source=edge_source,
        snapshot_times=snapshot_times,
    )

    print("[OK] causal dynamic relation snapshots built.")

    store = build_sample_store(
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
        f"[OK] sample store built: {len(store.anchors)} anchors"
    )

    all_predictions: list[pd.DataFrame] = []
    fold_summary_rows: list[dict] = []
    bootstrap_rows: list[dict] = []

    n_samples = len(store.anchors)

    for fold_index, (
        fold_name,
        train_fraction,
        calibration_fraction,
        evaluation_fraction,
    ) in enumerate(ROLLING_FOLDS, start=1):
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

        if len(evaluation_indices) < 100:
            raise RuntimeError(
                f"{fold_name}: too few evaluation samples."
            )

        prediction = run_fold(
            fold_name=fold_name,
            train_indices=train_indices,
            calibration_indices=calibration_indices,
            evaluation_indices=evaluation_indices,
            store=store,
            static_relation=static_relation,
            road_support=road_support,
        )

        all_predictions.append(prediction)

        fold_summary_rows.append(
            summarize_fold(prediction)
        )

        for metric, offset in [
            ("policy_minus_reset_loss", 1),
            ("policy_regret", 2),
        ]:
            row = day_block_bootstrap(
                prediction,
                metric=metric,
                seed=SEED + 100 * fold_index + offset,
            )

            row["fold"] = fold_name
            bootstrap_rows.append(row)

    oof = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    fold_summary = pd.DataFrame(
        fold_summary_rows
    )

    fold_bootstrap = pd.DataFrame(
        bootstrap_rows
    )

    aggregate_bootstrap = pd.DataFrame(
        [
            day_block_bootstrap(
                oof,
                metric="policy_minus_reset_loss",
                seed=SEED + 1000,
            ),
            day_block_bootstrap(
                oof,
                metric="policy_regret",
                seed=SEED + 1001,
            ),
        ]
    )

    aggregate = {
        "n_oof_anchors": int(len(oof)),
        "n_oof_days": int(
            oof["calendar_date"].nunique()
        ),
        "mean_policy_minus_reset": float(
            oof["policy_minus_reset_loss"].mean()
        ),
        "mean_policy_regret": float(
            oof["policy_regret"].mean()
        ),
        "pred_retrieve_fraction": float(
            np.mean(
                oof["predicted_action"] == "retrieve"
            )
        ),
        "pred_repair_fraction": float(
            np.mean(
                oof["predicted_action"] == "repair"
            )
        ),
        "pred_reset_fraction": float(
            np.mean(
                oof["predicted_action"] == "reset"
            )
        ),
        "oracle_retrieve_fraction": float(
            np.mean(
                oof["oracle_action"] == "retrieve"
            )
        ),
        "oracle_repair_fraction": float(
            np.mean(
                oof["oracle_action"] == "repair"
            )
        ),
        "oracle_reset_fraction": float(
            np.mean(
                oof["oracle_action"] == "reset"
            )
        ),
    }

    confusion = pd.crosstab(
        oof["oracle_action"],
        oof["predicted_action"],
        dropna=False,
    ).reindex(
        index=["retrieve", "repair", "reset"],
        columns=["retrieve", "repair", "reset"],
        fill_value=0,
    )

    oof.to_csv(
        OUT_DIR / "rolling_oof_policy.csv",
        index=False,
    )

    fold_summary.to_csv(
        OUT_DIR / "rolling_fold_summary.csv",
        index=False,
    )

    fold_bootstrap.to_csv(
        OUT_DIR / "rolling_fold_day_block_bootstrap.csv",
        index=False,
    )

    pd.DataFrame([aggregate]).to_csv(
        OUT_DIR / "rolling_oof_aggregate.csv",
        index=False,
    )

    aggregate_bootstrap.to_csv(
        OUT_DIR / "rolling_oof_day_block_bootstrap.csv",
        index=False,
    )

    confusion.to_csv(
        OUT_DIR / "rolling_oof_action_confusion.csv"
    )

    protocol = {
        "method": "TQ-R3-SRM",
        "scope": (
            "Train-only exploratory rolling-origin evaluation."
        ),
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "signal_transform": {
            "seasonal_baseline": (
                "Causal prior same weekday x five-minute-slot mean."
            ),
            "residual": "speed - causal seasonal baseline",
            "innovation": (
                "fast EMA residual minus slow EMA residual"
            ),
        },
        "relation_memory": {
            "static_component": (
                "Road-supported directed top-k relation."
            ),
            "dynamic_component": (
                "Causal exponentially weighted lagged innovation "
                "correlation on road-supported edges."
            ),
            "old_memory": "Snapshot at t - local_window",
            "local_memory": "Snapshot at t",
        },
        "actions": {
            "retrieve": "G_old",
            "repair": (
                "RowNorm[G_old + Gamma(c_t)⊙(G_local-G_old)]"
            ),
            "reset": "G_local",
        },
        "shared_predictor": (
            "Node-GRU residual encoder + shared road and "
            "relation graph aggregation + shared forecast head."
        ),
        "action_value_learning": (
            "Direct regression of Retrieve-vs-Reset and "
            "Repair-vs-Reset future loss."
        ),
        "decision_rule": (
            "Choose min(Q_retrieve, Q_repair, 0)."
        ),
        "rolling_folds": ROLLING_FOLDS,
        "uncertainty": (
            "Calendar-day block bootstrap."
        ),
        "confirmatory_claim_allowed": False,
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== TRAFFIC-C3 ROLLING FOLD SUMMARY =====")
    print(fold_summary.round(6).to_string(index=False))

    print("\n===== TRAFFIC-C3 FOLD DAY-BLOCK BOOTSTRAP =====")
    print(
        fold_bootstrap[
            fold_bootstrap["metric"].eq(
                "policy_minus_reset_loss"
            )
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC-C3 OOF AGGREGATE =====")
    print(
        pd.DataFrame([aggregate])
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC-C3 OOF DAY-BLOCK BOOTSTRAP =====")
    print(
        aggregate_bootstrap
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC-C3 ACTION CONFUSION =====")
    print(confusion.to_string())

    print("\n===== DECISION RULE =====")
    print(
        "- Primary criterion: policy-minus-reset must be negative "
        "in both rolling folds and its aggregate day-block "
        "confidence interval must lie below zero."
    )
    print(
        "- Action accuracy is secondary. The method is evaluated "
        "by forward policy loss and triage regret."
    )
    print(
        "- This remains train-only exploratory evidence. "
        "Outer validation and test remain frozen."
    )

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
