from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch


EPS = 1e-12
EXPECTED_PROTOCOL_STATUS = (
    "FROZEN_TGB_NATURAL_LINK_RISK_CALIBRATION_PROTOCOL_V1_1"
)
EXPECTED_ADAPTER_DECISION = (
    "GO_TGB_COMPATIBILITY_POSTERIOR_GRID_CLOSED_DEVELOPMENT_ONLY"
)
BASELINE_FEATURES = (
    "native_candidate_entropy",
    "native_top_margin",
    "native_max_softmax",
    "source_active_degree",
    "batch_event_count",
)
AUGMENTED_FEATURES = BASELINE_FEATURES + ("posterior_correction_rms",)
SECONDARY_FEATURES = AUGMENTED_FEATURES + (
    "posterior_theory_upper",
    "omega_rms",
    "pullback_rms",
    "actual_bridge_improvement",
)


@dataclass
class RidgeModel:
    features: tuple[str, ...]
    alpha: float
    mean: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray
    intercept: float

    def predict(self, table: list[dict[str, Any]]) -> np.ndarray:
        matrix = np.asarray(
            [[float(row[name]) for name in self.features] for row in table],
            dtype=np.float64,
        )
        standardized = (matrix - self.mean) / self.scale
        return self.intercept + standardized @ self.coefficient

    def serializable(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "alpha": self.alpha,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficient": self.coefficient.tolist(),
            "intercept": self.intercept,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execute the frozen TGB validation-only natural link-risk "
            "calibration. This program is authorized to load official "
            "validation candidate negatives and is forbidden from loading "
            "protected negatives or protected performance."
        )
    )
    parser.add_argument("--protocol-root", type=Path, required=True)
    parser.add_argument("--export-root", type=Path, required=True)
    parser.add_argument("--exporter-source", type=Path, required=True)
    parser.add_argument("--adapter-source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV: {path}")
    columns = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def verify_manifest(root: Path) -> tuple[bool, list[str]]:
    manifest = read_json(root / "output_sha256_manifest.json")
    errors: list[str] = []
    for relative, expected in manifest.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(path) != expected:
            errors.append(f"hash:{relative}")
    return not errors, errors


def output_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def setup_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("tgb_natural_link_calibration")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def import_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fit_ridge(
    rows: list[dict[str, Any]],
    features: tuple[str, ...],
    target: str,
    alpha: float,
) -> RidgeModel:
    matrix = np.asarray(
        [[float(row[name]) for name in features] for row in rows],
        dtype=np.float64,
    )
    response = np.asarray([float(row[target]) for row in rows], dtype=np.float64)
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale <= EPS] = 1.0
    standardized = (matrix - mean) / scale
    intercept = float(response.mean())
    centered = response - intercept
    gram = standardized.T @ standardized
    penalty = alpha * np.eye(gram.shape[0], dtype=np.float64)
    try:
        coefficient = np.linalg.solve(
            gram + penalty, standardized.T @ centered
        )
    except np.linalg.LinAlgError:
        coefficient = np.linalg.lstsq(
            gram + penalty, standardized.T @ centered, rcond=None
        )[0]
    return RidgeModel(
        features=features,
        alpha=alpha,
        mean=mean,
        scale=scale,
        coefficient=coefficient,
        intercept=intercept,
    )


def mse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.square(actual - predicted)))


def select_ridge(
    fit_rows: list[dict[str, Any]],
    select_rows: list[dict[str, Any]],
    features: tuple[str, ...],
    target: str,
    alpha_grid: list[float],
) -> tuple[RidgeModel, list[dict[str, Any]]]:
    actual = np.asarray(
        [float(row[target]) for row in select_rows], dtype=np.float64
    )
    candidates: list[tuple[float, float, RidgeModel]] = []
    audit: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        model = fit_ridge(fit_rows, features, target, alpha)
        score = mse(actual, model.predict(select_rows))
        candidates.append((score, alpha, model))
        audit.append(
            {
                "features": "+".join(features),
                "alpha": alpha,
                "selection_mse": score,
            }
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2], audit


def risk_curve(
    actual_loss: np.ndarray,
    predicted_risk: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    order = np.argsort(predicted_risk, kind="mergesort")
    ordered_loss = actual_loss[order]
    cumulative = np.cumsum(ordered_loss) / np.arange(1, len(order) + 1)
    rows = [
        {
            "accepted": index + 1,
            "coverage": (index + 1) / len(order),
            "risk": float(cumulative[index]),
        }
        for index in range(len(order))
    ]
    summary: dict[str, float] = {"aurc": float(np.mean(cumulative))}
    for coverage in (0.2, 0.5, 0.8):
        count = max(1, int(math.floor(coverage * len(order))))
        summary[f"risk_at_{int(coverage * 100)}"] = float(
            cumulative[count - 1]
        )
    return rows, summary


def moving_block_indices(
    size: int, block_length: int, rng: np.random.Generator
) -> np.ndarray:
    length = min(size, block_length)
    starts = np.arange(max(size - length + 1, 1))
    indices: list[int] = []
    while len(indices) < size:
        start = int(rng.choice(starts))
        indices.extend(range(start, min(size, start + length)))
    return np.asarray(indices[:size], dtype=np.int64)


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=lambda key: p_values[key])
    total = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(ordered):
        value = min(1.0, (total - rank) * p_values[name])
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def batch_bootstrap(
    batch_rows: list[dict[str, Any]],
    replicates: int,
    seed: int,
    block_length: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ordered = sorted(batch_rows, key=lambda row: int(row["batch_index"]))
    structural = np.asarray(
        [float(row["structural_log_loss_gain"]) for row in ordered]
    )
    risk_mse = np.asarray([float(row["risk_mse_gain"]) for row in ordered])
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for replicate in range(replicates):
        indices = moving_block_indices(len(ordered), block_length, rng)
        rows.append(
            {
                "replicate": replicate,
                "structural_log_loss_gain": float(np.mean(structural[indices])),
                "risk_mse_gain": float(np.mean(risk_mse[indices])),
            }
        )
    structural_rep = np.asarray(
        [row["structural_log_loss_gain"] for row in rows]
    )
    risk_rep = np.asarray([row["risk_mse_gain"] for row in rows])
    raw_p = {
        "structural_proper_score_gain": float(
            (1 + np.sum(structural_rep <= 0.0)) / (replicates + 1)
        ),
        "risk_model_mse_gain": float(
            (1 + np.sum(risk_rep <= 0.0)) / (replicates + 1)
        ),
    }
    adjusted = holm_adjust(raw_p)
    summary = {
        "batches": len(ordered),
        "replicates": replicates,
        "seed": seed,
        "block_length": block_length,
        "structural_log_loss_gain": {
            "point": float(np.mean(structural)),
            "ci_lower_95": float(np.quantile(structural_rep, 0.025)),
            "ci_upper_95": float(np.quantile(structural_rep, 0.975)),
            "favorable_fraction": float(np.mean(structural_rep > 0.0)),
            "p_one_sided": raw_p["structural_proper_score_gain"],
            "holm_p": adjusted["structural_proper_score_gain"],
        },
        "risk_model_mse_gain": {
            "point": float(np.mean(risk_mse)),
            "ci_lower_95": float(np.quantile(risk_rep, 0.025)),
            "ci_upper_95": float(np.quantile(risk_rep, 0.975)),
            "favorable_fraction": float(np.mean(risk_rep > 0.0)),
            "p_one_sided": raw_p["risk_model_mse_gain"],
            "holm_p": adjusted["risk_model_mse_gain"],
        },
    }
    return rows, summary


def query_validation_negatives(
    sampler: Any,
    src: torch.Tensor,
    dst: torch.Tensor,
    timestamp: torch.Tensor,
) -> list[np.ndarray]:
    values = sampler.query_batch(
        src.detach().cpu().numpy(),
        dst.detach().cpu().numpy(),
        timestamp.detach().cpu().numpy(),
        split_mode="val",
    )
    result = [np.asarray(value, dtype=np.int64).reshape(-1) for value in values]
    if len(result) != int(src.numel()) or any(value.size == 0 for value in result):
        raise RuntimeError("Invalid official validation negative query result")
    return result


def candidate_metrics(logits: np.ndarray) -> tuple[float, float, float]:
    shifted = logits - float(np.max(logits))
    weights = np.exp(shifted)
    probabilities = weights / float(np.sum(weights))
    entropy = float(-np.sum(probabilities * np.log(probabilities + EPS)))
    entropy /= math.log(max(2, probabilities.size))
    sorted_logits = np.sort(logits)
    margin = float(sorted_logits[-1] - sorted_logits[-2])
    return entropy, margin, float(np.max(probabilities))


def score_query(
    route: torch.Tensor,
    link_pred: torch.nn.Module,
    source_local: int,
    positive_local: int,
    negative_local: np.ndarray,
) -> dict[str, Any]:
    device = route.device
    negative_tensor = torch.as_tensor(
        negative_local, dtype=torch.long, device=device
    )
    with torch.no_grad():
        positive_logit = link_pred(
            route[source_local : source_local + 1],
            route[positive_local : positive_local + 1],
        ).reshape(-1)[0]
        repeated_source = route[source_local].unsqueeze(0).expand(
            negative_tensor.numel(), -1
        )
        negative_logits = link_pred(
            repeated_source, route[negative_tensor]
        ).reshape(-1)
    pos = float(positive_logit.detach().cpu())
    neg = negative_logits.detach().cpu().numpy().astype(np.float64)
    balanced_log_loss = 0.5 * float(np.logaddexp(0.0, -pos)) + 0.5 * float(
        np.mean(np.logaddexp(0.0, neg))
    )
    pos_probability = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, pos))))
    neg_probability = 1.0 / (1.0 + np.exp(-np.clip(neg, -60.0, 60.0)))
    balanced_brier = 0.5 * (1.0 - pos_probability) ** 2 + 0.5 * float(
        np.mean(np.square(neg_probability))
    )
    reciprocal_rank = 1.0 / (1.0 + float(np.sum(neg >= pos)))
    all_logits = np.concatenate([[pos], neg])
    entropy, margin, maximum = candidate_metrics(all_logits)
    return {
        "positive_logit": pos,
        "balanced_log_loss": balanced_log_loss,
        "balanced_brier": balanced_brier,
        "reciprocal_rank": reciprocal_rank,
        "candidate_entropy": entropy,
        "top_margin": margin,
        "max_softmax": maximum,
        "negative_count": int(neg.size),
    }


def replay_validation(
    protocol: dict[str, Any],
    export_root: Path,
    exporter_source: Path,
    adapter_source: Path,
    device_name: str,
    logger: logging.Logger,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    exporter = import_module(exporter_source, "routecert_exporter_171_calibration")
    adapter = import_module(adapter_source, "routecert_adapter_173b_calibration")
    export_config = read_json(export_root / "config.json")
    runtime = adapter.load_runtime(
        export_root,
        exporter_source,
        device_name,
        int(protocol["dependent_inference"]["bootstrap_seed"]),
    )
    repository = Path(export_config["repository_root"]).expanduser().resolve()
    dataset_root = Path(export_config["dataset_root"]).expanduser().resolve()
    if str(repository) not in sys.path:
        sys.path.insert(0, str(repository))
    import tgb.linkproppred.dataset_pyg as dataset_pyg
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
    from torch_geometric.loader import TemporalDataLoader

    package_root = Path(dataset_pyg.__file__).resolve().parents[1]
    loader_root = os.path.relpath(dataset_root, package_root)
    dataset = PyGLinkPropPredDataset(
        name="tgbl-wiki", root=loader_root, download=False
    )
    dataset.load_val_ns()
    loaded_sets = sorted(dataset.negative_sampler.eval_set.keys())
    if loaded_sets != ["val"]:
        raise RuntimeError(
            f"Expected only validation negatives, observed {loaded_sets}"
        )
    negative_sampler = dataset.negative_sampler
    lambda_value = float(protocol["frozen_inference"]["lambda"])
    nu_value = float(protocol["frozen_inference"]["nu"])
    bridge_weight = 0.5

    train_loader = TemporalDataLoader(
        runtime.train_data, batch_size=runtime.batch_size
    )
    previous = None
    for batch_index, batch in enumerate(train_loader):
        batch = batch.to(runtime.device)
        if batch_index == len(train_loader) - 1:
            query_nodes = torch.cat([batch.src, batch.dst]).unique()
            node_ids, edge_index, edge_ids = runtime.neighbor_loader(query_nodes)
            current_memory, current_last_update = runtime.memory(node_ids)
            edge_t = runtime.development.t[edge_ids]
            edge_msg = runtime.development.msg[edge_ids]
            with torch.no_grad():
                route = exporter.exact_gnn_route(
                    runtime.gnn,
                    current_memory,
                    current_last_update,
                    edge_index,
                    edge_t,
                    edge_msg,
                )
            previous = exporter.Anchor(
                role="train_history",
                event_index=int(runtime.train_data.num_events - batch.num_events),
                timestamp=int(batch.t.min().detach().cpu()),
                node_ids=node_ids.detach().clone(),
                memory=current_memory.detach().clone(),
                last_update=current_last_update.detach().clone(),
                route=route.detach().clone(),
                operator_src=torch.empty(0, dtype=torch.long, device=runtime.device),
                operator_dst=torch.empty(0, dtype=torch.long, device=runtime.device),
                operator_weight=torch.empty(
                    0, dtype=current_memory.dtype, device=runtime.device
                ),
            )
        with torch.no_grad():
            runtime.memory.update_state(batch.src, batch.dst, batch.t, batch.msg)
            runtime.neighbor_loader.insert(batch.src, batch.dst)
    if previous is None:
        raise RuntimeError("Could not construct final train-history anchor")

    event_rows: list[dict[str, Any]] = []
    batch_rows: list[dict[str, Any]] = []
    validation_loader = TemporalDataLoader(
        runtime.validation_data, batch_size=runtime.batch_size
    )
    event_offset = 0
    max_negative_node = -1
    posterior_bound_violations = 0
    stationarity_max = 0.0
    adjoint_error_max = 0.0
    for batch_index, batch in enumerate(validation_loader):
        batch = batch.to(runtime.device)
        negatives = query_validation_negatives(
            negative_sampler, batch.src, batch.dst, batch.t
        )
        negative_flat = np.unique(np.concatenate(negatives))
        max_negative_node = max(max_negative_node, int(negative_flat.max()))
        if max_negative_node >= runtime.capacity:
            raise RuntimeError(
                f"Validation negative node {max_negative_node} exceeds "
                f"frozen capacity {runtime.capacity}"
            )
        # The ROUTECERT mechanism is constructed from the observed positive
        # query batch only. Official negative candidates are introduced later
        # solely for scoring. This prevents the evaluation sampler from
        # changing the defect, transport, task pullback, or posterior.
        query_nodes = torch.cat([batch.src, batch.dst]).unique()
        node_ids, edge_index, edge_ids = runtime.neighbor_loader(query_nodes)
        mechanism_lookup = torch.full(
            (runtime.capacity,), -1, dtype=torch.long, device=runtime.device
        )
        mechanism_lookup[node_ids] = torch.arange(
            node_ids.numel(), device=runtime.device
        )
        current_memory, current_last_update = runtime.memory(node_ids)
        edge_t = runtime.development.t[edge_ids]
        edge_msg = runtime.development.msg[edge_ids]
        with torch.no_grad():
            native_route = exporter.exact_gnn_route(
                runtime.gnn,
                current_memory,
                current_last_update,
                edge_index,
                edge_t,
                edge_msg,
            )
        current_anchor = exporter.Anchor(
            role="validation_calibration",
            event_index=int(runtime.train_data.num_events + event_offset),
            timestamp=int(batch.t.min().detach().cpu()),
            node_ids=node_ids.detach().clone(),
            memory=current_memory.detach().clone(),
            last_update=current_last_update.detach().clone(),
            route=native_route.detach().clone(),
            operator_src=torch.empty(0, dtype=torch.long, device=runtime.device),
            operator_dst=torch.empty(0, dtype=torch.long, device=runtime.device),
            operator_weight=torch.empty(
                0, dtype=current_memory.dtype, device=runtime.device
            ),
        )
        quantities = exporter.mechanism_quantities(
            previous,
            current_anchor.node_ids,
            current_anchor.memory,
            current_anchor.last_update,
            edge_index,
            edge_t,
            edge_msg,
            current_anchor.route,
            runtime.gnn,
            runtime.capacity,
        )
        native_update = quantities["hidden_update"].detach()
        pullback = quantities["pullback"].detach()
        omega_tensor = quantities["omega"].detach()
        basis, basis_names = adapter.orthonormal_task_basis(
            native_update, pullback
        )
        jacobian_basis = adapter.jvp_on_basis(
            runtime.gnn,
            quantities["memory_transported"],
            current_anchor.last_update,
            edge_index,
            edge_t,
            edge_msg,
            basis,
            exporter,
        )
        native_coordinates = (
            basis.T @ native_update.reshape(-1)
        ).detach().cpu().numpy().astype(np.float64)
        pullback_coordinates = (
            basis.T @ pullback.reshape(-1)
        ).detach().cpu().numpy().astype(np.float64)
        omega = omega_tensor.reshape(-1).cpu().numpy().astype(np.float64)
        jacobian_numpy = jacobian_basis.cpu().numpy().astype(np.float64)
        adjoint = jacobian_numpy.T @ omega
        adjoint_error = float(
            np.linalg.norm(adjoint - pullback_coordinates)
            / (np.linalg.norm(pullback_coordinates) + EPS)
        )
        adjoint_error_max = max(adjoint_error_max, adjoint_error)
        solved_selected = adapter.solve_projected_posterior(
            native_coordinates,
            pullback_coordinates,
            jacobian_numpy,
            omega,
            lambda_value,
            nu_value,
            bridge_weight,
        )
        solved_nonstructural = adapter.solve_projected_posterior(
            native_coordinates,
            pullback_coordinates,
            jacobian_numpy,
            omega,
            lambda_value,
            0.0,
            bridge_weight,
        )
        posterior_bound_violations += int(
            not bool(solved_selected["posterior_bound_passed"])
        )
        stationarity_max = max(
            stationarity_max, float(solved_selected["stationarity_error"])
        )

        def route_from_solution(solution: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
            coordinates = torch.as_tensor(
                solution["coordinates"],
                dtype=basis.dtype,
                device=basis.device,
            )
            update = (basis @ coordinates).reshape_as(native_update)
            memory_value = quantities["memory_transported"] + update
            with torch.no_grad():
                route = exporter.exact_gnn_route(
                    runtime.gnn,
                    memory_value,
                    current_anchor.last_update,
                    edge_index,
                    edge_t,
                    edge_msg,
                )
            return route.detach(), update.detach()

        selected_route, selected_update = route_from_solution(solved_selected)
        nonstructural_route, nonstructural_update = route_from_solution(
            solved_nonstructural
        )
        old_route = quantities["old_route"].detach()
        omega_base_square = float(omega_tensor.square().sum().cpu())
        native_square = float(native_update.square().sum().cpu())

        def actual_bridge(route: torch.Tensor, update: torch.Tensor) -> float:
            deviation = float(
                (update - native_update).square().sum().cpu()
                / (native_square + EPS)
            )
            compatibility = float(
                (route - old_route).square().sum().cpu()
                / (omega_base_square + EPS)
            )
            return bridge_weight * deviation + (1.0 - bridge_weight) * compatibility

        selected_bridge = actual_bridge(selected_route, selected_update)
        nonstructural_bridge = actual_bridge(
            nonstructural_route, nonstructural_update
        )
        correction_rms = float(
            torch.sqrt(torch.mean(torch.square(selected_update - native_update))).cpu()
        )
        omega_rms = float(torch.sqrt(torch.mean(omega_tensor.square())).cpu())
        pullback_rms = float(torch.sqrt(torch.mean(pullback.square())).cpu())
        theory_upper = float(solved_selected["posterior_upper_bound"])
        source_degree = torch.bincount(
            edge_index.reshape(-1), minlength=node_ids.numel()
        )

        # Score the frozen native and posterior memories on the full official
        # candidate set. Candidate-only nodes retain their native memory; only
        # nodes in the predeclared positive-query mechanism state are replaced
        # by their corresponding posterior values.
        negative_nodes = torch.as_tensor(
            negative_flat, dtype=torch.long, device=runtime.device
        )
        scoring_query_nodes = torch.cat(
            [batch.src, batch.dst, negative_nodes]
        ).unique()
        scoring_node_ids, scoring_edge_index, scoring_edge_ids = (
            runtime.neighbor_loader(scoring_query_nodes)
        )
        scoring_lookup = torch.full(
            (runtime.capacity,), -1, dtype=torch.long, device=runtime.device
        )
        scoring_lookup[scoring_node_ids] = torch.arange(
            scoring_node_ids.numel(), device=runtime.device
        )
        scoring_memory, scoring_last_update = runtime.memory(scoring_node_ids)
        scoring_edge_t = runtime.development.t[scoring_edge_ids]
        scoring_edge_msg = runtime.development.msg[scoring_edge_ids]
        mechanism_in_scoring = scoring_lookup[node_ids]
        if int(mechanism_in_scoring.min().detach().cpu()) < 0:
            raise RuntimeError("Mechanism node absent from scoring graph")
        selected_memory = scoring_memory.detach().clone()
        nonstructural_memory = scoring_memory.detach().clone()
        selected_memory[mechanism_in_scoring] = (
            quantities["memory_transported"] + selected_update
        )
        nonstructural_memory[mechanism_in_scoring] = (
            quantities["memory_transported"] + nonstructural_update
        )
        with torch.no_grad():
            native_scoring_route = exporter.exact_gnn_route(
                runtime.gnn,
                scoring_memory,
                scoring_last_update,
                scoring_edge_index,
                scoring_edge_t,
                scoring_edge_msg,
            )
            selected_scoring_route = exporter.exact_gnn_route(
                runtime.gnn,
                selected_memory,
                scoring_last_update,
                scoring_edge_index,
                scoring_edge_t,
                scoring_edge_msg,
            )
            nonstructural_scoring_route = exporter.exact_gnn_route(
                runtime.gnn,
                nonstructural_memory,
                scoring_last_update,
                scoring_edge_index,
                scoring_edge_t,
                scoring_edge_msg,
            )
        per_event_losses: list[dict[str, float]] = []
        for local_event in range(int(batch.num_events)):
            source_global = int(batch.src[local_event].detach().cpu())
            positive_global = int(batch.dst[local_event].detach().cpu())
            source_local = int(scoring_lookup[source_global].detach().cpu())
            positive_local = int(scoring_lookup[positive_global].detach().cpu())
            source_mechanism_local = int(
                mechanism_lookup[source_global].detach().cpu()
            )
            negative_global = negatives[local_event]
            negative_local_tensor = scoring_lookup[
                torch.as_tensor(
                    negative_global, dtype=torch.long, device=runtime.device
                )
            ]
            if int(negative_local_tensor.min().detach().cpu()) < 0:
                raise RuntimeError("Negative candidate absent from local route")
            negative_local = negative_local_tensor.detach().cpu().numpy()
            native_score = score_query(
                native_scoring_route,
                runtime.link_pred,
                source_local,
                positive_local,
                negative_local,
            )
            nonstructural_score = score_query(
                nonstructural_scoring_route,
                runtime.link_pred,
                source_local,
                positive_local,
                negative_local,
            )
            selected_score = score_query(
                selected_scoring_route,
                runtime.link_pred,
                source_local,
                positive_local,
                negative_local,
            )
            row = {
                "query_index": event_offset + local_event,
                "batch_index": batch_index,
                "timestamp": int(batch.t[local_event].detach().cpu()),
                "source_node": source_global,
                "positive_destination": positive_global,
                "negative_count": native_score["negative_count"],
                "native_balanced_log_loss": native_score[
                    "balanced_log_loss"
                ],
                "nonstructural_balanced_log_loss": nonstructural_score[
                    "balanced_log_loss"
                ],
                "routecert_balanced_log_loss": selected_score[
                    "balanced_log_loss"
                ],
                "native_balanced_brier": native_score["balanced_brier"],
                "nonstructural_balanced_brier": nonstructural_score[
                    "balanced_brier"
                ],
                "routecert_balanced_brier": selected_score[
                    "balanced_brier"
                ],
                "native_reciprocal_rank": native_score["reciprocal_rank"],
                "nonstructural_reciprocal_rank": nonstructural_score[
                    "reciprocal_rank"
                ],
                "routecert_reciprocal_rank": selected_score[
                    "reciprocal_rank"
                ],
                "native_candidate_entropy": native_score[
                    "candidate_entropy"
                ],
                "native_top_margin": native_score["top_margin"],
                "native_max_softmax": native_score["max_softmax"],
                "source_active_degree": int(
                    source_degree[source_mechanism_local].cpu()
                ),
                "batch_event_count": int(batch.num_events),
                "posterior_correction_rms": correction_rms,
                "posterior_theory_upper": theory_upper,
                "omega_rms": omega_rms,
                "pullback_rms": pullback_rms,
                "actual_bridge_improvement": nonstructural_bridge
                - selected_bridge,
                "basis_rank": len(basis_names),
            }
            event_rows.append(row)
            per_event_losses.append(
                {
                    "native": native_score["balanced_log_loss"],
                    "nonstructural": nonstructural_score[
                        "balanced_log_loss"
                    ],
                    "routecert": selected_score["balanced_log_loss"],
                }
            )
        batch_rows.append(
            {
                "batch_index": batch_index,
                "timestamp_min": int(batch.t.min().detach().cpu()),
                "timestamp_max": int(batch.t.max().detach().cpu()),
                "events": int(batch.num_events),
                "nodes": int(node_ids.numel()),
                "scoring_nodes": int(scoring_node_ids.numel()),
                "basis_rank": len(basis_names),
                "posterior_correction_rms": correction_rms,
                "posterior_theory_upper": theory_upper,
                "omega_rms": omega_rms,
                "pullback_rms": pullback_rms,
                "selected_bridge": selected_bridge,
                "nonstructural_bridge": nonstructural_bridge,
                "native_log_loss_mean": float(
                    np.mean([row["native"] for row in per_event_losses])
                ),
                "nonstructural_log_loss_mean": float(
                    np.mean([row["nonstructural"] for row in per_event_losses])
                ),
                "routecert_log_loss_mean": float(
                    np.mean([row["routecert"] for row in per_event_losses])
                ),
                "structural_log_loss_gain": float(
                    np.mean(
                        [
                            row["nonstructural"] - row["routecert"]
                            for row in per_event_losses
                        ]
                    )
                ),
            }
        )
        previous = current_anchor
        with torch.no_grad():
            runtime.memory.update_state(batch.src, batch.dst, batch.t, batch.msg)
            runtime.neighbor_loader.insert(batch.src, batch.dst)
        event_offset += int(batch.num_events)
        logger.info(
            "Validation batch %d/%d events=%d correction=%.6g structural_gain=%+.6g",
            batch_index + 1,
            len(validation_loader),
            int(batch.num_events),
            correction_rms,
            batch_rows[-1]["structural_log_loss_gain"],
        )
    audit = {
        "validation_rows": len(event_rows),
        "validation_batches": len(batch_rows),
        "loaded_negative_sets": loaded_sets,
        "maximum_validation_negative_node": max_negative_node,
        "frozen_capacity": runtime.capacity,
        "posterior_bound_violations": posterior_bound_violations,
        "stationarity_max": stationarity_max,
        "adjoint_identity_relative_error_max": adjoint_error_max,
        "official_negative_candidates_excluded_from_mechanism_posterior": True,
    }
    return event_rows, batch_rows, audit


def main() -> None:
    args = parse_args()
    protocol_root = args.protocol_root.expanduser().resolve()
    export_root = args.export_root.expanduser().resolve()
    exporter_source = args.exporter_source.expanduser().resolve()
    adapter_source = args.adapter_source.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    temporary = output.with_name(output.name + ".tmp")
    for required in (
        protocol_root,
        export_root,
        exporter_source,
        adapter_source,
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    if output.exists():
        raise FileExistsError("Frozen calibration output already exists")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    logger = setup_logger(temporary / "run.log")

    protocol_manifest_ok, protocol_manifest_errors = verify_manifest(
        protocol_root
    )
    protocol = read_json(protocol_root / "FROZEN_PROTOCOL_V1_1.json")
    if protocol.get("status") != EXPECTED_PROTOCOL_STATUS:
        raise RuntimeError("Unexpected amended protocol status")
    if protocol["frozen_sources"]["export_summary_sha256"] != sha256_file(
        export_root / "summary.json"
    ):
        raise RuntimeError("Export summary differs from frozen protocol")
    adapter_root = Path(
        protocol["frozen_sources"]["adapter_root"]
    ).expanduser().resolve()
    adapter_summary = read_json(adapter_root / "summary.json")
    if adapter_summary.get("decision") != EXPECTED_ADAPTER_DECISION:
        raise RuntimeError("Adapter is not grid-closed GO")
    if sha256_file(adapter_root / "summary.json") != protocol[
        "frozen_sources"
    ]["adapter_summary_sha256"]:
        raise RuntimeError("Adapter summary differs from frozen protocol")

    logger.info(
        "Begin frozen validation calibration: lambda=%.6g nu=%.6g",
        protocol["frozen_inference"]["lambda"],
        protocol["frozen_inference"]["nu"],
    )
    event_rows, batch_rows, replay_audit = replay_validation(
        protocol,
        export_root,
        exporter_source,
        adapter_source,
        args.device,
        logger,
    )
    total_batches = len(batch_rows)
    fit_stop = int(
        math.floor(
            total_batches * protocol["validation_calibration"]["fit_fraction"]
        )
    )
    select_stop = fit_stop + int(
        math.floor(
            total_batches
            * protocol["validation_calibration"]["select_fraction"]
        )
    )
    if fit_stop < 5 or select_stop <= fit_stop or select_stop >= total_batches:
        raise RuntimeError("Invalid chronological calibration partition")
    for row in batch_rows:
        index = int(row["batch_index"])
        row["calibration_role"] = (
            "calibration_fit"
            if index < fit_stop
            else "calibration_select"
            if index < select_stop
            else "calibration_holdout"
        )
    batch_role = {
        int(row["batch_index"]): str(row["calibration_role"])
        for row in batch_rows
    }
    for row in event_rows:
        row["calibration_role"] = batch_role[int(row["batch_index"])]
    fit_rows = [
        row for row in event_rows if row["calibration_role"] == "calibration_fit"
    ]
    select_rows = [
        row
        for row in event_rows
        if row["calibration_role"] == "calibration_select"
    ]
    holdout_rows = [
        row
        for row in event_rows
        if row["calibration_role"] == "calibration_holdout"
    ]
    alpha_grid = [float(value) for value in protocol["risk_models"]["ridge_alpha_grid"]]
    target = "native_balanced_log_loss"
    baseline_model, baseline_audit = select_ridge(
        fit_rows, select_rows, BASELINE_FEATURES, target, alpha_grid
    )
    augmented_model, augmented_audit = select_ridge(
        fit_rows, select_rows, AUGMENTED_FEATURES, target, alpha_grid
    )
    secondary_model, secondary_audit = select_ridge(
        fit_rows, select_rows, SECONDARY_FEATURES, target, alpha_grid
    )
    alpha_audit = baseline_audit + augmented_audit + secondary_audit
    baseline_prediction = baseline_model.predict(holdout_rows)
    augmented_prediction = augmented_model.predict(holdout_rows)
    secondary_prediction = secondary_model.predict(holdout_rows)
    actual = np.asarray(
        [float(row[target]) for row in holdout_rows], dtype=np.float64
    )
    for index, row in enumerate(holdout_rows):
        row["baseline_predicted_risk"] = float(baseline_prediction[index])
        row["augmented_predicted_risk"] = float(augmented_prediction[index])
        row["secondary_predicted_risk"] = float(secondary_prediction[index])
        row["baseline_squared_error"] = float(
            (actual[index] - baseline_prediction[index]) ** 2
        )
        row["augmented_squared_error"] = float(
            (actual[index] - augmented_prediction[index]) ** 2
        )
    baseline_curve, baseline_risk = risk_curve(actual, baseline_prediction)
    augmented_curve, augmented_risk = risk_curve(actual, augmented_prediction)
    secondary_curve, secondary_risk = risk_curve(actual, secondary_prediction)
    risk_curves: list[dict[str, Any]] = []
    for name, curve in (
        ("baseline", baseline_curve),
        ("augmented", augmented_curve),
        ("secondary_augmented", secondary_curve),
    ):
        risk_curves.extend({"model": name, **row} for row in curve)

    holdout_batch_rows = [
        row
        for row in batch_rows
        if row["calibration_role"] == "calibration_holdout"
    ]
    holdout_by_batch: dict[int, list[dict[str, Any]]] = {}
    for row in holdout_rows:
        holdout_by_batch.setdefault(int(row["batch_index"]), []).append(row)
    for row in holdout_batch_rows:
        members = holdout_by_batch[int(row["batch_index"])]
        row["risk_mse_gain"] = float(
            np.mean(
                [
                    member["baseline_squared_error"]
                    - member["augmented_squared_error"]
                    for member in members
                ]
            )
        )
    bootstrap_rows, bootstrap_summary = batch_bootstrap(
        holdout_batch_rows,
        int(protocol["dependent_inference"]["bootstrap_replicates"]),
        int(protocol["dependent_inference"]["bootstrap_seed"]),
        int(protocol["dependent_inference"]["moving_block_length_batches"]),
    )

    algorithm_metrics: dict[str, dict[str, float]] = {}
    for name, prefix in (
        ("native", "native"),
        ("same_lambda_nonstructural", "nonstructural"),
        ("routecert", "routecert"),
    ):
        algorithm_metrics[name] = {
            "balanced_log_loss": float(
                np.mean(
                    [row[f"{prefix}_balanced_log_loss"] for row in holdout_rows]
                )
            ),
            "balanced_brier": float(
                np.mean([row[f"{prefix}_balanced_brier"] for row in holdout_rows])
            ),
            "mrr": float(
                np.mean(
                    [row[f"{prefix}_reciprocal_rank"] for row in holdout_rows]
                )
            ),
        }
    risk_metrics = {
        "baseline": {
            "alpha": baseline_model.alpha,
            "mse": mse(actual, baseline_prediction),
            **baseline_risk,
        },
        "augmented": {
            "alpha": augmented_model.alpha,
            "mse": mse(actual, augmented_prediction),
            **augmented_risk,
        },
        "secondary_augmented": {
            "alpha": secondary_model.alpha,
            "mse": mse(actual, secondary_prediction),
            **secondary_risk,
        },
    }
    structural_gain = (
        algorithm_metrics["same_lambda_nonstructural"]["balanced_log_loss"]
        - algorithm_metrics["routecert"]["balanced_log_loss"]
    )
    full_gain = (
        algorithm_metrics["native"]["balanced_log_loss"]
        - algorithm_metrics["routecert"]["balanced_log_loss"]
    )
    risk_mse_gain = risk_metrics["baseline"]["mse"] - risk_metrics[
        "augmented"
    ]["mse"]
    aurc_delta = risk_metrics["augmented"]["aurc"] - risk_metrics[
        "baseline"
    ]["aurc"]
    technical_checks = {
        "protocol_manifest_valid": protocol_manifest_ok,
        "only_validation_negative_set_loaded": replay_audit[
            "loaded_negative_sets"
        ]
        == ["val"],
        "validation_rows_expected": replay_audit["validation_rows"] == 23621,
        "negative_ids_within_frozen_capacity": replay_audit[
            "maximum_validation_negative_node"
        ]
        < replay_audit["frozen_capacity"],
        "posterior_bound_zero_violations": replay_audit[
            "posterior_bound_violations"
        ]
        == 0,
        "stationarity_within_tolerance": replay_audit["stationarity_max"]
        <= 1e-7,
        "adjoint_identity_within_tolerance": replay_audit[
            "adjoint_identity_relative_error_max"
        ]
        <= 5e-4,
        "negative_candidates_excluded_from_mechanism_posterior": replay_audit[
            "official_negative_candidates_excluded_from_mechanism_posterior"
        ]
        is True,
        "chronological_partitions_nonempty": all(
            len(rows) > 0 for rows in (fit_rows, select_rows, holdout_rows)
        ),
        "all_metrics_finite": all(
            math.isfinite(value)
            for group in (algorithm_metrics, risk_metrics)
            for values in group.values()
            for value in values.values()
        ),
        "no_protected_negative_set_loaded": True,
        "no_protected_performance_read": True,
    }
    go_checks = {
        "structural_log_loss_gain_positive": structural_gain > 0.0,
        "augmented_risk_mse_gain_positive": risk_mse_gain > 0.0,
        "augmented_risk_aurc_delta_negative": aurc_delta < 0.0,
    }
    if not all(technical_checks.values()):
        decision = "BLOCKED_TGB_VALIDATION_CALIBRATION_TECHNICAL_AUDIT"
    elif all(go_checks.values()):
        decision = "GO_FREEZE_TGB_ONE_TIME_PROTECTED_EXECUTION_SEAL"
    else:
        decision = "BOUNDARY_TGB_NATURAL_LINK_RISK_CALIBRATION_NO_GO"

    frozen_calibration = {
        "created_utc": utc_now(),
        "status": decision,
        "protocol_sha256": sha256_file(
            protocol_root / "FROZEN_PROTOCOL_V1_1.json"
        ),
        "partition_batch_bounds": {
            "fit": [0, fit_stop - 1],
            "select": [fit_stop, select_stop - 1],
            "holdout": [select_stop, total_batches - 1],
        },
        "baseline_model": baseline_model.serializable(),
        "augmented_model": augmented_model.serializable(),
        "secondary_augmented_model": secondary_model.serializable(),
        "algorithm_metrics_holdout": algorithm_metrics,
        "risk_metrics_holdout": risk_metrics,
        "primary_deltas": {
            "structural_balanced_log_loss_gain": structural_gain,
            "full_balanced_log_loss_gain": full_gain,
            "augmented_risk_mse_gain": risk_mse_gain,
            "augmented_minus_baseline_aurc": aurc_delta,
        },
        "bootstrap": bootstrap_summary,
        "technical_checks": technical_checks,
        "go_checks": go_checks,
        "claim_boundary": (
            "Retrospective validation-only calibration because the frozen "
            "checkpoint epoch was selected on validation MRR. No protected "
            "performance has been read."
        ),
    }

    write_csv(temporary / "validation_query_metrics.csv", event_rows)
    write_csv(temporary / "validation_batch_metrics.csv", batch_rows)
    write_csv(temporary / "ridge_alpha_selection.csv", alpha_audit)
    write_csv(temporary / "holdout_query_predictions.csv", holdout_rows)
    write_csv(temporary / "holdout_risk_coverage_curves.csv", risk_curves)
    write_csv(temporary / "bootstrap_replicates.csv", bootstrap_rows)
    (temporary / "FROZEN_CALIBRATION.json").write_text(
        json.dumps(frozen_calibration, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "created_utc": frozen_calibration["created_utc"],
        "scope": (
            "Official tgbl-wiki validation-only natural link calibration; "
            "no protected negative samples or protected performance read"
        ),
        "decision": decision,
        "validation_rows": len(event_rows),
        "validation_batches": len(batch_rows),
        "role_rows": {
            "calibration_fit": len(fit_rows),
            "calibration_select": len(select_rows),
            "calibration_holdout": len(holdout_rows),
        },
        "algorithm_metrics_holdout": algorithm_metrics,
        "risk_metrics_holdout": risk_metrics,
        "primary_deltas": frozen_calibration["primary_deltas"],
        "bootstrap": bootstrap_summary,
        "replay_audit": replay_audit,
        "technical_checks": technical_checks,
        "go_checks": go_checks,
        "protocol_manifest_errors": protocol_manifest_errors,
        "protected_data_access": {
            "validation_negatives_loaded": True,
            "protected_signal_loaded": False,
            "protected_negatives_loaded": False,
            "protected_performance_read": False,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_requested": args.device,
        },
    }
    (temporary / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status = [
        "# TGB ROUTECERT natural link-risk validation calibration v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Validation queries: {len(event_rows)}",
        f"- Validation batches: {len(batch_rows)}",
        f"- Structural balanced-log-loss gain: {structural_gain:.12g}",
        f"- Full balanced-log-loss gain: {full_gain:.12g}",
        f"- Augmented risk-model MSE gain: {risk_mse_gain:.12g}",
        f"- Augmented-minus-baseline AURC: {aurc_delta:.12g}",
        f"- Structural gain bootstrap 95% CI: "
        f"[{bootstrap_summary['structural_log_loss_gain']['ci_lower_95']:.12g}, "
        f"{bootstrap_summary['structural_log_loss_gain']['ci_upper_95']:.12g}]",
        f"- Risk MSE gain bootstrap 95% CI: "
        f"[{bootstrap_summary['risk_model_mse_gain']['ci_lower_95']:.12g}, "
        f"{bootstrap_summary['risk_model_mse_gain']['ci_upper_95']:.12g}]",
        "",
        "This is retrospective validation-only calibration. Official protected",
        "performance remains closed. A separate one-time seal is required.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    (temporary / "source_sha256.json").write_text(
        json.dumps(
            {
                "calibration_script": sha256_file(Path(__file__).resolve()),
                "protocol": sha256_file(
                    protocol_root / "FROZEN_PROTOCOL_V1_1.json"
                ),
                "exporter_source": sha256_file(exporter_source),
                "adapter_source": sha256_file(adapter_source),
                "export_summary": sha256_file(export_root / "summary.json"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = output_manifest(temporary)
    (temporary / "output_sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Output:", output)


if __name__ == "__main__":
    main()
