#!/usr/bin/env python3
"""Train and freeze a PEMS-BAY dynamic graph-memory forecaster.

This stage is deliberately narrower than a forecasting benchmark.  It reads
only the signal interval authorized as ``model_train`` by stage 190, fits a
task model without any ROUTECERT loss, and exports the *actual* state-dependent
propagation operator and node memory used by that model.  The adapter-fit,
adapter-validation, calibration, and lockbox signal intervals are never read.

The model is a compact permutation-equivariant dynamic diffusion memory:

1. a shared temporal encoder maps each sensor history to a node embedding;
2. a learned symmetric edge gate modulates the frozen physical road graph;
3. the resulting normalized operator performs two graph-memory updates; and
4. a shared residual head predicts all frozen horizons.

The next stage may use the frozen model on ``adapter_fit`` solely to test the
mechanism gate and fit a compatibility posterior.  No later partition is
authorized by this program.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "results" / "pems_bay_frozen_data_contract_v1"
DEFAULT_RAW = ROOT / "data" / "traffic_real" / "pems_bay_routecert_v1" / "raw"
DEFAULT_OUT = ROOT / "results" / "pems_bay_dynamic_graph_memory_v1"
SOURCE_DECISION = "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT"
OUTPUT_DECISION = "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit a task-only dynamic graph-memory model using exclusively the "
            "frozen PEMS-BAY model_train interval."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--attention-dim", type=int, default=8)
    parser.add_argument("--edge-floor", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--internal-audit-fraction", type=float, default=0.10)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--probe-anchors", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def output_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def validate_manifest(root: Path) -> tuple[bool, list[str]]:
    path = root / "output_sha256_manifest.json"
    if not path.is_file():
        return False, ["missing:output_sha256_manifest.json"]
    expected = read_json(path)
    errors: list[str] = []
    for relative, digest in expected.items():
        target = root / relative
        if not target.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(target) != digest:
            errors.append(f"sha256:{relative}")
    return not errors, errors


def refuse_protected_output(path: Path) -> None:
    forbidden = {"test", "testing", "lockbox", "protected"}
    if any(part.lower() in forbidden for part in path.parts):
        raise RuntimeError(f"Refusing protected output path: {path}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def select_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def role_row(summary: dict[str, Any], role: str) -> dict[str, Any]:
    rows = [row for row in summary["split_contract"] if row["role"] == role]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one {role} row, found {len(rows)}")
    return rows[0]


def load_authorized_signal(
    hdf_path: Path,
    hdf_group: str,
    nominal_end: int,
    expected_shape: tuple[int, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read exactly [0, nominal_end) and no later HDF5 value."""
    if nominal_end <= 0 or nominal_end > expected_shape[0]:
        raise RuntimeError("Invalid authorized model_train end")
    with h5py.File(hdf_path, "r") as handle:
        group = handle[hdf_group.strip("/")]
        dataset = group["block0_values"]
        if tuple(int(value) for value in dataset.shape) != expected_shape:
            raise RuntimeError(
                f"HDF shape changed: {dataset.shape} versus {expected_shape}"
            )
        values = np.asarray(dataset[0:nominal_end, :], dtype=np.float32)
    return values, {
        "dataset": f"/{hdf_group.strip('/')}/block0_values",
        "slice_start_inclusive": 0,
        "slice_end_exclusive": nominal_end,
        "maximum_signal_index_read": nominal_end - 1,
        "rows_read": nominal_end,
        "columns_read": expected_shape[1],
        "adapter_fit_signal_read": False,
        "adapter_validation_signal_read": False,
        "adapter_calibration_signal_read": False,
        "lockbox_signal_read": False,
    }


def source_anchor_split(
    usable_start: int,
    usable_end: int,
    horizon: int,
    audit_fraction: float,
    stride: int,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    if not 0.05 <= audit_fraction <= 0.30:
        raise ValueError("internal-audit-fraction must lie in [0.05, 0.30]")
    if stride <= 0:
        raise ValueError("train-stride must be positive")
    span = usable_end - usable_start
    audit_start = usable_start + int(math.floor((1.0 - audit_fraction) * span))
    fit_end = audit_start - horizon
    fit = np.arange(usable_start, fit_end, stride, dtype=np.int64)
    audit = np.arange(audit_start, usable_end, stride, dtype=np.int64)
    if mode == "smoke":
        fit = fit[-min(len(fit), 2048) :]
        audit = audit[: min(len(audit), 512)]
    if len(fit) == 0 or len(audit) == 0:
        raise RuntimeError("Empty internal fit/audit partition")
    return fit, audit, {
        "internal_audit_start": int(audit_start),
        "internal_fit_source_end_exclusive": int(fit_end),
        "internal_embargo_steps": int(horizon),
    }


def fit_scaler(
    raw: np.ndarray,
    maximum_fit_target_index_exclusive: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    fit = raw[:maximum_fit_target_index_exclusive]
    valid = np.isfinite(fit) & (fit > 0.0)
    count = valid.sum(axis=0)
    if np.any(count == 0):
        raise RuntimeError("A sensor has no positive model-fit observation")
    safe = np.where(valid, fit, 0.0).astype(np.float64)
    mean = safe.sum(axis=0) / count
    centered = np.where(valid, fit - mean[None, :], 0.0).astype(np.float64)
    variance = np.square(centered).sum(axis=0) / count
    scale = np.sqrt(np.maximum(variance, 1.0e-8))
    return mean.astype(np.float32), scale.astype(np.float32), {
        "fit_rows": int(maximum_fit_target_index_exclusive),
        "minimum_valid_observations_per_sensor": int(count.min()),
        "maximum_valid_observations_per_sensor": int(count.max()),
        "nonpositive_or_nonfinite_fraction": float(1.0 - valid.mean()),
        "mean_min": float(mean.min()),
        "mean_max": float(mean.max()),
        "scale_min": float(scale.min()),
        "scale_max": float(scale.max()),
        "rule": "per-sensor mean/std from internal fit only; nonfinite or nonpositive values are masked and mean-imputed",
    }


class TrafficWindowDataset(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(
        self,
        raw: np.ndarray,
        anchors: np.ndarray,
        history: int,
        horizon: int,
        mean: np.ndarray,
        scale: np.ndarray,
    ) -> None:
        self.raw = raw
        self.anchors = anchors
        self.history = history
        self.horizon = horizon
        self.mean = mean
        self.scale = scale

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        anchor = int(self.anchors[index])
        history_raw = self.raw[anchor - self.history : anchor]
        target_raw = self.raw[anchor : anchor + self.horizon]
        history_valid = np.isfinite(history_raw) & (history_raw > 0.0)
        target_valid = np.isfinite(target_raw) & (target_raw > 0.0)
        history_filled = np.where(history_valid, history_raw, self.mean[None, :])
        target_filled = np.where(target_valid, target_raw, self.mean[None, :])
        history_normalized = (
            (history_filled - self.mean[None, :]) / self.scale[None, :]
        ).T
        target_normalized = (
            (target_filled - self.mean[None, :]) / self.scale[None, :]
        ).T
        return (
            torch.from_numpy(history_normalized.astype(np.float32)),
            torch.from_numpy(target_normalized.astype(np.float32)),
            torch.from_numpy(target_valid.T.astype(np.bool_)),
            torch.tensor(anchor, dtype=torch.int64),
        )


class DynamicGraphMemory(nn.Module):
    """Shared temporal encoder plus state-dependent symmetric diffusion."""

    def __init__(
        self,
        static_adjacency: np.ndarray,
        history: int,
        horizon: int,
        hidden_dim: int,
        attention_dim: int,
        edge_floor: float,
    ) -> None:
        super().__init__()
        if static_adjacency.ndim != 2 or static_adjacency.shape[0] != static_adjacency.shape[1]:
            raise ValueError("static adjacency must be square")
        if not 0.0 < edge_floor <= 1.0:
            raise ValueError("edge_floor must lie in (0,1]")
        adjacency = np.asarray(static_adjacency, dtype=np.float32)
        row, column = np.nonzero(adjacency > 0.0)
        self.nodes = int(adjacency.shape[0])
        self.history = int(history)
        self.horizon = int(horizon)
        self.hidden_dim = int(hidden_dim)
        self.attention_dim = int(attention_dim)
        self.edge_floor = float(edge_floor)
        self.register_buffer("edge_row", torch.from_numpy(row.astype(np.int64)), persistent=False)
        self.register_buffer("edge_column", torch.from_numpy(column.astype(np.int64)), persistent=False)
        self.register_buffer(
            "edge_base",
            torch.from_numpy(adjacency[row, column].astype(np.float32)),
            persistent=False,
        )
        self.temporal = nn.Sequential(
            nn.Linear(history, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.attention_projection = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.log_beta = nn.Parameter(torch.tensor(0.0))
        self.first_self = nn.Linear(hidden_dim, hidden_dim)
        self.first_graph = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.first_norm = nn.LayerNorm(hidden_dim)
        self.second_self = nn.Linear(hidden_dim, hidden_dim)
        self.second_graph = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.second_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, horizon)

    def operator_weights(self, embedding: torch.Tensor) -> torch.Tensor:
        projected = self.attention_projection(embedding)
        difference = (
            projected.index_select(1, self.edge_row)
            - projected.index_select(1, self.edge_column)
        )
        squared_distance = difference.square().mean(dim=-1)
        beta = F.softplus(self.log_beta) + 1.0e-6
        gate = self.edge_floor + (1.0 - self.edge_floor) * torch.exp(
            -beta * squared_distance
        )
        raw = gate * self.edge_base.unsqueeze(0)
        degree = raw.new_zeros((raw.shape[0], self.nodes))
        degree.index_add_(1, self.edge_row, raw)
        denominator = torch.sqrt(
            degree.index_select(1, self.edge_row)
            * degree.index_select(1, self.edge_column)
        ).clamp_min(1.0e-12)
        return raw / denominator

    def propagate(self, state: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        message = state.index_select(1, self.edge_column) * weight.unsqueeze(-1)
        output = state.new_zeros(state.shape)
        output.index_add_(1, self.edge_row, message)
        return output

    def dense_operator(self, weight: torch.Tensor) -> torch.Tensor:
        dense = weight.new_zeros((weight.shape[0], self.nodes, self.nodes))
        dense[:, self.edge_row, self.edge_column] = weight
        return dense

    def forward(
        self,
        history: torch.Tensor,
        graph_scale: float = 1.0,
        return_mechanism: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        embedding = self.temporal(history)
        weight = self.operator_weights(embedding)
        propagated_embedding = self.propagate(embedding, weight)
        hidden = self.first_norm(
            F.gelu(
                self.first_self(embedding)
                + graph_scale * self.first_graph(propagated_embedding)
            )
        )
        propagated_hidden = self.propagate(hidden, weight)
        state = self.second_norm(
            hidden
            + F.gelu(
                self.second_self(hidden)
                + graph_scale * self.second_graph(propagated_hidden)
            )
        )
        prediction = history[:, :, -1:].contiguous() + self.head(state)
        if return_mechanism:
            return prediction, state, embedding, self.dense_operator(weight)
        return (prediction,)


def masked_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if not torch.any(mask):
        raise RuntimeError("Batch has no valid target")
    return F.smooth_l1_loss(prediction[mask], target[mask], beta=0.5)


@dataclass
class Metrics:
    normalized_loss: float
    raw_mae: float
    raw_rmse: float
    valid_targets: int


def evaluate(
    model: DynamicGraphMemory,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    device: torch.device,
    scale: torch.Tensor,
) -> Metrics:
    model.eval()
    loss_sum = 0.0
    absolute_sum = 0.0
    squared_sum = 0.0
    count = 0
    with torch.no_grad():
        for history, target, mask, _ in loader:
            history = history.to(device)
            target = target.to(device)
            mask = mask.to(device)
            prediction = model(history)[0]
            valid_count = int(mask.sum().item())
            loss_sum += float(masked_loss(prediction, target, mask).item()) * valid_count
            raw_error = (prediction - target) * scale[None, :, None]
            absolute_sum += float(raw_error[mask].abs().sum().item())
            squared_sum += float(raw_error[mask].square().sum().item())
            count += valid_count
    if count == 0:
        raise RuntimeError("Evaluation contains no valid targets")
    return Metrics(
        normalized_loss=loss_sum / count,
        raw_mae=absolute_sum / count,
        raw_rmse=math.sqrt(squared_sum / count),
        valid_targets=count,
    )


def train_model(
    model: DynamicGraphMemory,
    train_loader: DataLoader[tuple[torch.Tensor, ...]],
    audit_loader: DataLoader[tuple[torch.Tensor, ...]],
    device: torch.device,
    scale: torch.Tensor,
    epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip: float,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]], int, Metrics]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_metric = float("inf")
    best_audit: Metrics | None = None
    epochs_without_improvement = 0
    history_rows: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for history, target, mask, _ in train_loader:
            history = history.to(device)
            target = target.to(device)
            mask = mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(history)[0]
            loss = masked_loss(prediction, target, mask)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), gradient_clip
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("Nonfinite training gradient")
            optimizer.step()
            valid_count = int(mask.sum().item())
            train_loss_sum += float(loss.item()) * valid_count
            train_count += valid_count
        audit = evaluate(model, audit_loader, device, scale)
        row = {
            "epoch": epoch,
            "train_normalized_loss": train_loss_sum / train_count,
            **{f"internal_audit_{key}": value for key, value in asdict(audit).items()},
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "beta": float((F.softplus(model.log_beta) + 1.0e-6).detach().cpu()),
        }
        history_rows.append(row)
        print(
            f"epoch={epoch:03d} train={row['train_normalized_loss']:.6f} "
            f"audit_mae={audit.raw_mae:.6f} audit_rmse={audit.raw_rmse:.6f}",
            flush=True,
        )
        if audit.raw_mae < best_metric - 1.0e-8:
            best_metric = audit.raw_mae
            best_epoch = epoch
            best_audit = audit
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break
    if best_state is None or best_audit is None:
        raise RuntimeError("Training did not produce a finite checkpoint")
    return best_state, history_rows, best_epoch, best_audit


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty CSV")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_kwargs(
    adjacency: np.ndarray,
    args: argparse.Namespace,
    history: int,
    horizon: int,
) -> dict[str, Any]:
    return {
        "static_adjacency": adjacency,
        "history": history,
        "horizon": horizon,
        "hidden_dim": args.hidden_dim,
        "attention_dim": args.attention_dim,
        "edge_floor": args.edge_floor,
    }


def select_probe_anchors(anchors: np.ndarray, count: int) -> np.ndarray:
    count = min(max(2, count), len(anchors))
    positions = np.linspace(0, len(anchors) - 1, count, dtype=np.int64)
    return anchors[positions]


def mechanism_audit(
    model: DynamicGraphMemory,
    raw: np.ndarray,
    anchors: np.ndarray,
    history_steps: int,
    horizon: int,
    mean: np.ndarray,
    scale: np.ndarray,
    adjacency: np.ndarray,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    dataset = TrafficWindowDataset(
        raw, anchors, history_steps, horizon, mean, scale
    )
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    history, target, mask, source_index = next(iter(loader))
    history = history.to(device)
    model.eval()
    with torch.no_grad():
        prediction, state, embedding, operator = model(
            history, return_mechanism=True
        )
        prediction_without_graph = model(history, graph_scale=0.0)[0]
    prediction_reference = prediction.detach().cpu()
    state_reference = state.detach().cpu()
    operator_reference = operator.detach().cpu()

    rng = np.random.default_rng(seed + 991)
    permutation = rng.permutation(model.nodes)
    inverse = np.argsort(permutation)
    permuted_adjacency = adjacency[np.ix_(permutation, permutation)]
    clone = DynamicGraphMemory(
        permuted_adjacency,
        history_steps,
        horizon,
        model.hidden_dim,
        model.attention_dim,
        model.edge_floor,
    ).to(device)
    clone.load_state_dict(model.state_dict(), strict=True)
    clone.eval()
    with torch.no_grad():
        permuted_prediction, permuted_state, _, permuted_operator = clone(
            history[:, permutation, :], return_mechanism=True
        )
    restored_prediction = permuted_prediction[:, inverse, :].detach().cpu()
    restored_state = permuted_state[:, inverse, :].detach().cpu()
    restored_operator = (
        permuted_operator[:, inverse, :][:, :, inverse].detach().cpu()
    )

    consecutive = operator_reference[1:] - operator_reference[:-1]
    operator_change = torch.linalg.vector_norm(consecutive, dim=(1, 2))
    state_norm = torch.linalg.vector_norm(state_reference, dim=(1, 2)).clamp_min(1.0e-12)
    arrays = {
        "source_index": source_index.numpy().astype(np.int64),
        "history_normalized": history.detach().cpu().numpy().astype(np.float32),
        "target_normalized": target.numpy().astype(np.float32),
        "target_valid": mask.numpy().astype(np.bool_),
        "dynamic_propagation_operator": operator_reference.numpy().astype(np.float32),
        "dynamic_laplacian": (
            torch.eye(model.nodes)[None, :, :] - operator_reference
        ).numpy().astype(np.float32),
        "node_embedding": embedding.detach().cpu().numpy().astype(np.float32),
        "node_state": state_reference.numpy().astype(np.float32),
        "forecast_normalized": prediction_reference.numpy().astype(np.float32),
        "sensor_mean": mean.astype(np.float32),
        "sensor_scale": scale.astype(np.float32),
    }
    audit = {
        "probe_rows": int(len(anchors)),
        "probe_source_min": int(anchors.min()),
        "probe_source_max": int(anchors.max()),
        "operator_symmetry_max_error": float(
            torch.max(torch.abs(operator_reference - operator_reference.transpose(1, 2)))
        ),
        "operator_row_finite": bool(torch.isfinite(operator_reference).all()),
        "operator_change_median_fro": float(torch.median(operator_change)),
        "operator_change_min_fro": float(torch.min(operator_change)),
        "graph_prediction_median_abs_effect": float(
            torch.median(
                torch.mean(
                    torch.abs(prediction - prediction_without_graph), dim=(1, 2)
                )
            ).detach().cpu()
        ),
        "permutation_prediction_max_abs_error": float(
            torch.max(torch.abs(restored_prediction - prediction_reference))
        ),
        "permutation_state_median_relative_error": float(
            torch.median(
                torch.linalg.vector_norm(restored_state - state_reference, dim=(1, 2))
                / state_norm
            )
        ),
        "permutation_operator_max_abs_error": float(
            torch.max(torch.abs(restored_operator - operator_reference))
        ),
    }
    return arrays, audit


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, args.cpu_threads))
    seed_everything(args.seed)
    contract_root = resolve(args.contract_root)
    raw_dir = resolve(args.raw_dir)
    output = resolve(args.out_dir)
    refuse_protected_output(output)
    temporary = output.with_name(output.name + ".tmp")
    if output.exists() or temporary.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {output}, {temporary}")
        if output.exists():
            shutil.rmtree(output)
        if temporary.exists():
            shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)

    source_summary = read_json(contract_root / "summary.json")
    manifest_valid, manifest_errors = validate_manifest(contract_root)
    if source_summary.get("decision") != SOURCE_DECISION or not source_summary.get("passed"):
        raise RuntimeError(f"Source contract did not pass: {source_summary.get('decision')}")
    if not manifest_valid:
        raise RuntimeError(f"Source manifest failed: {manifest_errors}")
    if not all(bool(value) for value in source_summary["hard_checks"].values()):
        raise RuntimeError("Source contract contains a failed hard check")

    model_train = role_row(source_summary, "model_train")
    history_steps = int(source_summary["history_steps"])
    horizon = int(source_summary["prediction_horizon_steps"])
    nominal_end = int(model_train["nominal_index_end_exclusive"])
    usable_start = int(model_train["usable_source_index_start_inclusive"])
    usable_end = int(model_train["usable_source_index_end_exclusive"])
    hdf_path = raw_dir / "pems_bay.h5"
    expected_hdf_hash = source_summary["archive"]["members"]["pems_bay.h5"]["sha256"]
    if sha256_file(hdf_path) != expected_hdf_hash:
        raise RuntimeError("PEMS-BAY HDF file no longer matches the frozen contract")
    hdf_shape = tuple(int(value) for value in source_summary["hdf_inventory"]["value_shape"])
    raw, access_audit = load_authorized_signal(
        hdf_path,
        str(source_summary["hdf_inventory"]["hdf_group"]),
        nominal_end,
        hdf_shape,
    )
    fit_anchors, audit_anchors, split_audit = source_anchor_split(
        usable_start,
        usable_end,
        horizon,
        args.internal_audit_fraction,
        args.train_stride,
        args.mode,
    )
    scaler_end = int(fit_anchors[-1] + horizon)
    mean, scale, scaler_audit = fit_scaler(raw, scaler_end)

    graph = np.load(contract_root / "graph_contract.npz", allow_pickle=False)
    adjacency = np.asarray(graph["adjacency"], dtype=np.float32)
    if adjacency.shape != (hdf_shape[1], hdf_shape[1]):
        raise RuntimeError("Frozen graph and signal sensor dimensions disagree")
    device = select_device(args.device)
    effective_epochs = min(args.epochs, 2) if args.mode == "smoke" else args.epochs
    effective_patience = min(args.patience, 2) if args.mode == "smoke" else args.patience

    fit_dataset = TrafficWindowDataset(
        raw, fit_anchors, history_steps, horizon, mean, scale
    )
    audit_dataset = TrafficWindowDataset(
        raw, audit_anchors, history_steps, horizon, mean, scale
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    fit_loader = DataLoader(
        fit_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    audit_loader = DataLoader(
        audit_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    kwargs = model_kwargs(adjacency, args, history_steps, horizon)
    model = DynamicGraphMemory(**kwargs).to(device)
    scale_tensor = torch.from_numpy(scale).to(device)
    best_state, training_rows, best_epoch, best_audit = train_model(
        model,
        fit_loader,
        audit_loader,
        device,
        scale_tensor,
        effective_epochs,
        effective_patience,
        args.learning_rate,
        args.weight_decay,
        args.gradient_clip,
    )
    model.load_state_dict(best_state, strict=True)
    model.eval()

    checkpoint_path = temporary / "frozen_dynamic_graph_memory_model_train_only.pt"
    checkpoint = {
        "state_dict": best_state,
        "architecture": {
            "name": "DynamicGraphMemory",
            "history_steps": history_steps,
            "prediction_horizon_steps": horizon,
            "nodes": int(adjacency.shape[0]),
            "hidden_dim": args.hidden_dim,
            "attention_dim": args.attention_dim,
            "edge_floor": args.edge_floor,
        },
        "seed": args.seed,
        "best_epoch": best_epoch,
        "sensor_mean": torch.from_numpy(mean),
        "sensor_scale": torch.from_numpy(scale),
        "source_contract_sha256": sha256_file(contract_root / "summary.json"),
        "graph_contract_sha256": sha256_file(contract_root / "graph_contract.npz"),
        "evidence_boundary": "model_train signal only",
    }
    torch.save(checkpoint, checkpoint_path)

    reloaded = DynamicGraphMemory(**kwargs).to(device)
    try:
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions predating the weights_only argument.
        saved = torch.load(checkpoint_path, map_location=device)
    reloaded.load_state_dict(saved["state_dict"], strict=True)
    reloaded.eval()
    probe_anchors = select_probe_anchors(audit_anchors, args.probe_anchors)
    probe_dataset = TrafficWindowDataset(
        raw, probe_anchors[:1], history_steps, horizon, mean, scale
    )
    probe_history = probe_dataset[0][0].unsqueeze(0).to(device)
    with torch.no_grad():
        before = model(probe_history)[0]
        after = reloaded(probe_history)[0]
    checkpoint_reproduction_error = float(torch.max(torch.abs(before - after)).cpu())

    probe_arrays, mechanism = mechanism_audit(
        reloaded,
        raw,
        probe_anchors,
        history_steps,
        horizon,
        mean,
        scale,
        adjacency,
        device,
        args.seed,
    )
    np.savez_compressed(temporary / "model_train_mechanism_probe.npz", **probe_arrays)
    write_csv(temporary / "training_history.csv", training_rows)
    write_json(temporary / "signal_access_audit.json", access_audit)

    hard_checks = {
        "source_contract_passed": True,
        "source_manifest_valid": manifest_valid,
        "hdf_hash_matches_frozen_contract": True,
        "only_model_train_signal_read": bool(
            access_audit["slice_end_exclusive"] == nominal_end
            and not any(
                access_audit[key]
                for key in (
                    "adapter_fit_signal_read",
                    "adapter_validation_signal_read",
                    "adapter_calibration_signal_read",
                    "lockbox_signal_read",
                )
            )
        ),
        "internal_fit_audit_separated_by_horizon": bool(
            int(fit_anchors[-1]) + horizon < int(audit_anchors[0])
        ),
        "checkpoint_reproduction_within_tolerance": bool(
            checkpoint_reproduction_error <= 1.0e-6
        ),
        "actual_dynamic_operator_exported": bool(
            probe_arrays["dynamic_propagation_operator"].shape
            == (len(probe_anchors), adjacency.shape[0], adjacency.shape[1])
        ),
        "node_state_exported": bool(
            probe_arrays["node_state"].shape
            == (len(probe_anchors), adjacency.shape[0], args.hidden_dim)
        ),
        "dynamic_operator_symmetric": bool(
            mechanism["operator_symmetry_max_error"] <= 1.0e-6
        ),
        "dynamic_operator_changes_over_time": bool(
            mechanism["operator_change_median_fro"] > 1.0e-6
        ),
        "graph_path_changes_prediction": bool(
            mechanism["graph_prediction_median_abs_effect"] > 1.0e-6
        ),
        "permutation_prediction_invariant": bool(
            mechanism["permutation_prediction_max_abs_error"] <= 1.0e-5
        ),
        "permutation_state_equivariant": bool(
            mechanism["permutation_state_median_relative_error"] <= 1.0e-4
        ),
        "permutation_operator_equivariant": bool(
            mechanism["permutation_operator_max_abs_error"] <= 1.0e-5
        ),
        "internal_audit_metrics_finite": bool(
            all(np.isfinite(value) for value in asdict(best_audit).values())
        ),
    }
    passed = all(hard_checks.values())
    decision = OUTPUT_DECISION if passed else "BLOCKED_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_AUDIT"
    summary = {
        "created_utc": utc_now(),
        "scope": (
            "PEMS-BAY model_train-only task model; adapter-fit, adapter-validation, "
            "calibration, and lockbox signal/performance were not read"
        ),
        "decision": decision,
        "passed": passed,
        "mode": args.mode,
        "device": str(device),
        "seed": args.seed,
        "model": checkpoint["architecture"],
        "fit_windows": int(len(fit_anchors)),
        "internal_audit_windows": int(len(audit_anchors)),
        "best_epoch": best_epoch,
        "best_internal_audit": asdict(best_audit),
        "learned_beta": float((F.softplus(model.log_beta) + 1.0e-6).detach().cpu()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_reproduction_max_abs_error": checkpoint_reproduction_error,
        "source_contract_sha256": sha256_file(contract_root / "summary.json"),
        "graph_contract_sha256": sha256_file(contract_root / "graph_contract.npz"),
        "signal_access": access_audit,
        "split_audit": split_audit,
        "scaler_audit": scaler_audit,
        "mechanism_audit": mechanism,
        "hard_checks": hard_checks,
        "next_authorized_stage": (
            "adapter_fit-only mechanism export and native-posterior alignment audit; "
            "adapter_validation, calibration, and lockbox remain closed"
        ),
        "claim_boundary": (
            "This freezes a task-trained, graph-sensitive, permutation-equivariant "
            "backend and its actual dynamic operator/state. It is not a ROUTECERT "
            "risk result or a forecasting benchmark claim."
        ),
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            **vars(args),
            "contract_root": str(contract_root),
            "raw_dir": str(raw_dir),
            "out_dir": str(output),
        },
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "h5py": h5py.__version__,
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = f"""# PEMS-BAY dynamic graph-memory model v1

Created at: {summary['created_utc']}

Decision: **{decision}**

- Signal boundary: model_train only (indices 0--{nominal_end - 1})
- Fit windows: {len(fit_anchors)}
- Internal audit windows: {len(audit_anchors)}
- Best epoch: {best_epoch}
- Internal audit MAE: {best_audit.raw_mae:.12g}
- Internal audit RMSE: {best_audit.raw_rmse:.12g}
- Median dynamic-operator change: {mechanism['operator_change_median_fro']:.12g}
- Median graph counterfactual prediction effect: {mechanism['graph_prediction_median_abs_effect']:.12g}
- Permutation prediction max error: {mechanism['permutation_prediction_max_abs_error']:.12g}

The model was trained without a ROUTECERT objective.  It exposes the actual
state-dependent propagation operator and node state used for prediction.
Adapter-validation, calibration, and the final lockbox remain unopened.
"""
    (temporary / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    audit_lines = [
        f"created_utc={summary['created_utc']}",
        f"decision={decision}",
        f"source_contract_sha256={summary['source_contract_sha256']}",
        f"hdf_signal_slice=[0,{nominal_end})",
        f"fit_windows={len(fit_anchors)}",
        f"internal_audit_windows={len(audit_anchors)}",
        f"best_epoch={best_epoch}",
        f"checkpoint_sha256={summary['checkpoint_sha256']}",
        f"checkpoint_reproduction_max_abs_error={checkpoint_reproduction_error:.17g}",
    ]
    audit_lines.extend(
        f"hard_check.{key}={str(value).lower()}"
        for key, value in hard_checks.items()
    )
    (temporary / "audit.log").write_text(
        "\n".join(audit_lines) + "\n", encoding="utf-8"
    )
    write_json(temporary / "output_sha256_manifest.json", output_manifest(temporary))
    os.replace(temporary, output)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    print("Output:", output)


if __name__ == "__main__":
    main()
