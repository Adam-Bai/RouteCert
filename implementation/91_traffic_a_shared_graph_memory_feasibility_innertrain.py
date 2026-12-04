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
    / "traffic_a_shared_graph_memory_innertrain_v1"
)

# ------------------------------------------------------------
# Frozen feasibility protocol.
# No outer validation or test access is allowed.
# ------------------------------------------------------------
SEED = 20261016

INPUT_STEPS = 12              # 60 minutes
HORIZON = 3                   # 15 minutes

OLDER_HISTORY_STEPS = 576     # 48 hours
LOCAL_STEPS = 48              # 4 hours

ANCHOR_STRIDE = 24            # 2 hours; reduces graph-cache footprint
TOP_K = 8

INNER_TRAIN_FRACTION = 0.80

ALPHAS = np.asarray(
    [0.0, 0.25, 0.50, 0.75, 1.0],
    dtype=np.float32,
)

INTERIOR_ALPHAS = np.asarray(
    [0.25, 0.50, 0.75],
    dtype=np.float32,
)

HIDDEN_DIM = 32
DROPOUT = 0.10
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

EPS = 1e-8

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

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def topk_correlation_graph(
    values: np.ndarray,
) -> np.ndarray:
    """
    Causal dynamic graph from a supplied historical window only.

    Output:
        symmetric weighted adjacency with self-loops.
    """
    correlation = np.corrcoef(values.T)

    correlation = np.nan_to_num(
        correlation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    adjacency = np.abs(correlation).astype(np.float32)
    np.fill_diagonal(adjacency, 0.0)

    n_nodes = adjacency.shape[0]

    indices = np.argpartition(
        adjacency,
        kth=n_nodes - TOP_K,
        axis=1,
    )[:, -TOP_K:]

    sparse = np.zeros_like(adjacency)

    rows = np.arange(n_nodes)[:, None]
    sparse[rows, indices] = adjacency[rows, indices]

    sparse = np.maximum(sparse, sparse.T)
    np.fill_diagonal(sparse, 1.0)

    return sparse.astype(np.float32)


def row_normalize_torch(
    adjacency: torch.Tensor,
) -> torch.Tensor:
    degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(EPS)
    return adjacency / degree


class TrafficMemoryDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        old_graph: np.ndarray,
        local_graph: np.ndarray,
        anchor_index: np.ndarray,
        timestamp_ns: np.ndarray,
    ) -> None:
        self.x = x
        self.y = y
        self.old_graph = old_graph
        self.local_graph = local_graph
        self.anchor_index = anchor_index
        self.timestamp_ns = timestamp_ns

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "x": torch.from_numpy(self.x[index]),
            "y": torch.from_numpy(self.y[index]),
            "old_graph": torch.from_numpy(
                self.old_graph[index]
            ),
            "local_graph": torch.from_numpy(
                self.local_graph[index]
            ),
            "anchor_index": torch.tensor(
                int(self.anchor_index[index]),
                dtype=torch.long,
            ),
            "timestamp_ns": torch.tensor(
                int(self.timestamp_ns[index]),
                dtype=torch.long,
            ),
        }


class SharedGraphMemoryPredictor(nn.Module):
    """
    Shared graph-conditioned temporal predictor.

    The branch intervention enters only through adjacency A:
        graph_signal_t = RowNorm(A) X_t.

    For every alpha, all weights, input windows, targets, and
    optimization steps are shared.
    """
    def __init__(
        self,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.node_gru = nn.GRU(
            input_size=2,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x:         [B, L, N]
            adjacency: [B, N, N]

        Returns:
            forecast:  [B, N]
        """
        a_norm = row_normalize_torch(adjacency)

        graph_signal = torch.einsum(
            "bij,btj->bti",
            a_norm,
            x,
        )

        features = torch.stack(
            [x, graph_signal],
            dim=-1,
        )

        batch, steps, nodes, channels = features.shape

        node_sequences = (
            features
            .permute(0, 2, 1, 3)
            .reshape(batch * nodes, steps, channels)
        )

        _, hidden = self.node_gru(node_sequences)

        node_state = hidden[-1]

        forecast = self.head(node_state).squeeze(-1)

        return forecast.reshape(batch, nodes)


def build_anchors(
    normalized: np.ndarray,
    timestamps_ns: np.ndarray,
    split_start: int,
    split_end: int,
    label: str,
) -> TrafficMemoryDataset:
    """
    Build causal anchor samples.

    For anchor t:
      X_t uses [t-INPUT_STEPS, t).
      A_old uses [t-LOCAL_STEPS-OLDER_HISTORY_STEPS, t-LOCAL_STEPS).
      A_local uses [t-LOCAL_STEPS, t).
      y_t is value at t+HORIZON.

    No graph uses t or any future observation.
    """
    first_anchor = max(
        split_start,
        OLDER_HISTORY_STEPS + LOCAL_STEPS + INPUT_STEPS,
    )

    last_anchor = split_end - HORIZON - 1

    anchors = np.arange(
        first_anchor,
        last_anchor + 1,
        ANCHOR_STRIDE,
        dtype=np.int32,
    )

    if len(anchors) < 20:
        raise RuntimeError(
            f"Too few anchors for {label}: {len(anchors)}"
        )

    n_nodes = normalized.shape[1]

    x_all = np.empty(
        (len(anchors), INPUT_STEPS, n_nodes),
        dtype=np.float32,
    )

    y_all = np.empty(
        (len(anchors), n_nodes),
        dtype=np.float32,
    )

    old_all = np.empty(
        (len(anchors), n_nodes, n_nodes),
        dtype=np.float32,
    )

    local_all = np.empty(
        (len(anchors), n_nodes, n_nodes),
        dtype=np.float32,
    )

    print(
        f"\nBuilding {label} causal samples: "
        f"{len(anchors)} anchors"
    )

    for count, anchor in enumerate(anchors, start=1):
        old_end = anchor - LOCAL_STEPS
        old_start = old_end - OLDER_HISTORY_STEPS

        local_start = anchor - LOCAL_STEPS
        local_end = anchor

        if old_start < 0:
            raise RuntimeError("Negative old-history start.")

        x_all[count - 1] = normalized[
            anchor - INPUT_STEPS:anchor
        ]

        y_all[count - 1] = normalized[
            anchor + HORIZON
        ]

        old_all[count - 1] = topk_correlation_graph(
            normalized[old_start:old_end]
        )

        local_all[count - 1] = topk_correlation_graph(
            normalized[local_start:local_end]
        )

        if count % 100 == 0 or count == len(anchors):
            print(f"[OK] {label}: {count}/{len(anchors)}")

    return TrafficMemoryDataset(
        x=x_all,
        y=y_all,
        old_graph=old_all,
        local_graph=local_all,
        anchor_index=anchors,
        timestamp_ns=timestamps_ns[anchors],
    )


def blend_graph(
    old_graph: torch.Tensor,
    local_graph: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """
    alpha: [B, 1, 1]
    """
    return (
        (1.0 - alpha) * old_graph
        + alpha * local_graph
    )


def train_epoch(
    model: SharedGraphMemoryPredictor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    alpha_rng: np.random.Generator,
) -> float:
    model.train()

    losses: list[float] = []

    for batch in loader:
        x = batch["x"].to(DEVICE, non_blocking=True)
        y = batch["y"].to(DEVICE, non_blocking=True)

        old_graph = batch["old_graph"].to(
            DEVICE,
            non_blocking=True,
        )

        local_graph = batch["local_graph"].to(
            DEVICE,
            non_blocking=True,
        )

        sampled = alpha_rng.choice(
            ALPHAS,
            size=len(x),
            replace=True,
        ).astype(np.float32)

        alpha = torch.from_numpy(sampled).to(DEVICE)
        alpha = alpha[:, None, None]

        adjacency = blend_graph(
            old_graph,
            local_graph,
            alpha,
        )

        prediction = model(x, adjacency)

        loss = F.mse_loss(prediction, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        losses.append(float(loss.detach().cpu()))

    return float(np.mean(losses))


@torch.no_grad()
def evaluate_alpha_grid(
    model: SharedGraphMemoryPredictor,
    dataset: TrafficMemoryDataset,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate every frozen alpha on identical anchors.

    Action losses are per-anchor sensor-mean squared errors.
    """
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    alpha_losses: dict[float, list[np.ndarray]] = {
        float(alpha): []
        for alpha in ALPHAS
    }

    anchor_indices: list[np.ndarray] = []
    timestamps: list[np.ndarray] = []

    for batch in loader:
        x = batch["x"].to(DEVICE, non_blocking=True)
        y = batch["y"].to(DEVICE, non_blocking=True)

        old_graph = batch["old_graph"].to(
            DEVICE,
            non_blocking=True,
        )

        local_graph = batch["local_graph"].to(
            DEVICE,
            non_blocking=True,
        )

        anchor_indices.append(
            batch["anchor_index"].cpu().numpy()
        )

        timestamps.append(
            batch["timestamp_ns"].cpu().numpy()
        )

        for alpha_value in ALPHAS:
            alpha = torch.full(
                (len(x), 1, 1),
                float(alpha_value),
                dtype=torch.float32,
                device=DEVICE,
            )

            adjacency = blend_graph(
                old_graph,
                local_graph,
                alpha,
            )

            prediction = model(x, adjacency)

            per_anchor = torch.mean(
                torch.square(prediction - y),
                dim=1,
            )

            alpha_losses[float(alpha_value)].append(
                per_anchor.cpu().numpy()
            )

    anchors = np.concatenate(anchor_indices)
    timestamp_ns = np.concatenate(timestamps)

    loss_table = pd.DataFrame(
        {
            "anchor_index": anchors.astype(np.int64),
            "timestamp": pd.to_datetime(
                timestamp_ns.astype(np.int64)
            ).astype(str),
        }
    )

    for alpha_value in ALPHAS:
        loss_table[
            f"loss_alpha_{float(alpha_value):.2f}"
        ] = np.concatenate(
            alpha_losses[float(alpha_value)]
        ).astype(np.float64)

    retrieve = loss_table["loss_alpha_0.00"].to_numpy()
    reset = loss_table["loss_alpha_1.00"].to_numpy()

    interior_columns = [
        f"loss_alpha_{float(alpha):.2f}"
        for alpha in INTERIOR_ALPHAS
    ]

    interior_matrix = loss_table[
        interior_columns
    ].to_numpy(dtype=np.float64)

    best_interior_index = np.argmin(
        interior_matrix,
        axis=1,
    )

    best_interior_loss = interior_matrix[
        np.arange(len(loss_table)),
        best_interior_index,
    ]

    best_interior_alpha = INTERIOR_ALPHAS[
        best_interior_index
    ]

    all_columns = [
        "loss_alpha_0.00",
        *interior_columns,
        "loss_alpha_1.00",
    ]

    all_matrix = loss_table[
        all_columns
    ].to_numpy(dtype=np.float64)

    best_action_index = np.argmin(
        all_matrix,
        axis=1,
    )

    action_names = np.asarray(
        [
            "retrieve",
            "repair_025",
            "repair_050",
            "repair_075",
            "reset",
        ],
        dtype=object,
    )

    loss_table["loss_retrieve"] = retrieve
    loss_table["loss_reset"] = reset
    loss_table["loss_best_interior"] = best_interior_loss
    loss_table["best_interior_alpha"] = best_interior_alpha
    loss_table["best_endpoint_loss"] = np.minimum(
        retrieve,
        reset,
    )

    loss_table["interior_advantage_vs_endpoints"] = (
        loss_table["best_endpoint_loss"]
        - loss_table["loss_best_interior"]
    )

    loss_table["oracle_action"] = action_names[
        best_action_index
    ]

    loss_table["oracle_loss"] = np.min(
        all_matrix,
        axis=1,
    )

    loss_table["retrieve_regret"] = (
        retrieve - loss_table["oracle_loss"]
    )

    loss_table["reset_regret"] = (
        reset - loss_table["oracle_loss"]
    )

    loss_table["best_interior_regret"] = (
        best_interior_loss - loss_table["oracle_loss"]
    )

    summary_rows: list[dict] = []

    for alpha_value in ALPHAS:
        column = f"loss_alpha_{float(alpha_value):.2f}"

        summary_rows.append(
            {
                "alpha": float(alpha_value),
                "mean_mse": float(loss_table[column].mean()),
                "median_mse": float(loss_table[column].median()),
            }
        )

    summary = pd.DataFrame(summary_rows)

    return loss_table, summary


def bootstrap_mean(
    values: np.ndarray,
    seed: int,
    repeats: int = 5000,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)

    n = len(values)

    boot = np.empty(repeats, dtype=np.float64)

    for repeat in range(repeats):
        index = rng.integers(0, n, size=n)
        boot[repeat] = values[index].mean()

    lower, upper = np.quantile(boot, [0.025, 0.975])

    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "bootstrap_ci_95_lower": float(lower),
        "bootstrap_ci_95_upper": float(upper),
        "n_inner_dev_anchors": int(n),
        "bootstrap_repeats": int(repeats),
    }


def main() -> None:
    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            "Output directory is non-empty: "
            f"{OUT_DIR}"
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

    values = contract["values"].astype(np.float32)
    timestamps_ns = contract["timestamps"].astype(np.int64)

    split = metadata["split_boundaries"]

    train_start = int(split["train_start"])
    train_end = int(split["train_end"])

    inner_cut = train_start + int(
        (train_end - train_start)
        * INNER_TRAIN_FRACTION
    )

    # Train-only normalization:
    # no outer val or test value contributes.
    normalizer_values = values[train_start:inner_cut]

    mean = normalizer_values.mean(
        axis=0,
        keepdims=True,
    )

    std = normalizer_values.std(
        axis=0,
        keepdims=True,
    )

    std = np.maximum(std, EPS)

    normalized = (
        (values - mean) / std
    ).astype(np.float32)

    print("\n===== TRAFFIC-A SHARED GRAPH-MEMORY FEASIBILITY =====")
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print("Training domain: original train only")
    print(
        f"Inner fit: [{train_start}, {inner_cut})"
    )
    print(
        f"Inner dev: [{inner_cut}, {train_end})"
    )
    print(f"Device: {DEVICE}")
    print(
        "Graph semantics: old 48h, local 4h, "
        "causal dynamic correlation graph."
    )
    print(
        "Branch semantics: "
        "A_alpha=(1-alpha)A_old+alpha A_local."
    )
    print(
        "Alpha grid: "
        f"{ALPHAS.tolist()}"
    )

    fit_dataset = build_anchors(
        normalized=normalized,
        timestamps_ns=timestamps_ns,
        split_start=train_start,
        split_end=inner_cut,
        label="inner_fit",
    )

    dev_dataset = build_anchors(
        normalized=normalized,
        timestamps_ns=timestamps_ns,
        split_start=inner_cut,
        split_end=train_end,
        label="inner_dev",
    )

    fit_loader = DataLoader(
        fit_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False,
    )

    model = SharedGraphMemoryPredictor(
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    alpha_rng = np.random.default_rng(SEED + 1)

    history_rows: list[dict] = []

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(
            model=model,
            loader=fit_loader,
            optimizer=optimizer,
            alpha_rng=alpha_rng,
        )

        row = {
            "epoch": epoch,
            "train_mse_random_alpha": train_loss,
        }

        history_rows.append(row)

        print(
            f"[Traffic-A] epoch={epoch:03d} "
            f"train_mse_random_alpha={train_loss:.6f}"
        )

    losses, alpha_summary = evaluate_alpha_grid(
        model=model,
        dataset=dev_dataset,
    )

    action_counts = (
        losses["oracle_action"]
        .value_counts()
        .reindex(
            [
                "retrieve",
                "repair_025",
                "repair_050",
                "repair_075",
                "reset",
            ],
            fill_value=0,
        )
        .rename_axis("oracle_action")
        .reset_index(name="n_anchors")
    )

    action_counts["fraction"] = (
        action_counts["n_anchors"] / len(losses)
    )

    interior_advantage = losses[
        "interior_advantage_vs_endpoints"
    ].to_numpy(dtype=np.float64)

    endpoint_gap = (
        losses["loss_reset"].to_numpy(dtype=np.float64)
        - losses["loss_retrieve"].to_numpy(dtype=np.float64)
    )

    paired_summary = pd.DataFrame(
        [
            {
                "metric": "interior_advantage_vs_endpoints",
                **bootstrap_mean(
                    interior_advantage,
                    seed=SEED + 2,
                ),
            },
            {
                "metric": "reset_minus_retrieve_loss",
                **bootstrap_mean(
                    endpoint_gap,
                    seed=SEED + 3,
                ),
            },
        ]
    )

    regime_summary = pd.DataFrame(
        [
            {
                "n_inner_fit_anchors": int(len(fit_dataset)),
                "n_inner_dev_anchors": int(len(dev_dataset)),
                "interior_win_fraction": float(
                    np.mean(interior_advantage > 1e-10)
                ),
                "mean_best_interior_loss": float(
                    losses["loss_best_interior"].mean()
                ),
                "mean_best_endpoint_loss": float(
                    losses["best_endpoint_loss"].mean()
                ),
                "mean_retrieve_loss": float(
                    losses["loss_retrieve"].mean()
                ),
                "mean_reset_loss": float(
                    losses["loss_reset"].mean()
                ),
                "mean_graph_interpolation_sensitivity": float(
                    np.mean(
                        np.max(
                            losses[
                                [
                                    "loss_alpha_0.00",
                                    "loss_alpha_0.25",
                                    "loss_alpha_0.50",
                                    "loss_alpha_0.75",
                                    "loss_alpha_1.00",
                                ]
                            ].to_numpy(),
                            axis=1,
                        )
                        - np.min(
                            losses[
                                [
                                    "loss_alpha_0.00",
                                    "loss_alpha_0.25",
                                    "loss_alpha_0.50",
                                    "loss_alpha_0.75",
                                    "loss_alpha_1.00",
                                ]
                            ].to_numpy(),
                            axis=1,
                        )
                    )
                ),
            }
        ]
    )

    pd.DataFrame(history_rows).to_csv(
        OUT_DIR / "training_history.csv",
        index=False,
    )

    losses.to_csv(
        OUT_DIR / "inner_dev_alpha_action_losses.csv",
        index=False,
    )

    alpha_summary.to_csv(
        OUT_DIR / "inner_dev_alpha_summary.csv",
        index=False,
    )

    action_counts.to_csv(
        OUT_DIR / "inner_dev_action_landscape.csv",
        index=False,
    )

    paired_summary.to_csv(
        OUT_DIR / "inner_dev_bootstrap_summary.csv",
        index=False,
    )

    regime_summary.to_csv(
        OUT_DIR / "inner_dev_feasibility_summary.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Traffic-A shared graph-memory interpolation feasibility "
            "audit using original train only."
        ),
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "seed": SEED,
        "inner_train_fraction": INNER_TRAIN_FRACTION,
        "input_steps": INPUT_STEPS,
        "horizon_steps": HORIZON,
        "older_history_steps": OLDER_HISTORY_STEPS,
        "local_steps": LOCAL_STEPS,
        "anchor_stride_steps": ANCHOR_STRIDE,
        "top_k_dynamic_neighbors": TOP_K,
        "alpha_grid": ALPHAS.tolist(),
        "interior_alphas": INTERIOR_ALPHAS.tolist(),
        "backbone": {
            "type": (
                "Shared graph-smoothed node-GRU regression predictor"
            ),
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT,
            "epochs": EPOCHS,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        "training_graph_intervention": (
            "Per-sample alpha randomly drawn from frozen grid "
            "during inner-fit training."
        ),
        "branch_difference": (
            "Only causal memory adjacency differs across alpha."
        ),
        "confirmatory_claim_allowed": False,
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== TRAFFIC-A INNER-DEV ALPHA SUMMARY =====")
    print(alpha_summary.round(6).to_string(index=False))

    print("\n===== TRAFFIC-A INNER-DEV ACTION LANDSCAPE =====")
    print(action_counts.to_string(index=False))

    print("\n===== TRAFFIC-A INNER-DEV FEASIBILITY =====")
    print(regime_summary.round(6).to_string(index=False))

    print("\n===== TRAFFIC-A INNER-DEV BOOTSTRAP =====")
    print(paired_summary.round(6).to_string(index=False))

    print("\n===== INTERPRETATION RULE =====")
    print(
        "- Repair feasibility requires positive mean interior advantage "
        "with a bootstrap CI entirely above zero."
    )
    print(
        "- The graph intervention must show non-negligible loss "
        "sensitivity across alpha; otherwise the backbone ignores graph memory."
    )
    print(
        "- This is train-only exploratory feasibility. "
        "Do not select alpha or construct a Gate from this result."
    )

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
