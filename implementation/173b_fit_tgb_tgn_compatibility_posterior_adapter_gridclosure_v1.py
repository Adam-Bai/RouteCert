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
import random
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator

import numpy as np
import torch


EPS = 1e-12


@dataclass
class Runtime:
    exporter: ModuleType
    device: torch.device
    development: Any
    train_data: Any
    validation_data: Any
    memory: torch.nn.Module
    gnn: torch.nn.Module
    link_pred: torch.nn.Module
    neighbor_loader: Any
    capacity: int
    message_dimension: int
    batch_size: int
    stride: int
    maximum_anchors: int


@dataclass
class ReplayRow:
    row_id: int
    role: str
    event_index: int
    current_anchor: Any
    quantities: dict[str, Any]
    edge_index: torch.Tensor
    edge_t: torch.Tensor
    edge_msg: torch.Tensor
    src_local: torch.Tensor
    dst_local: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Close the fit-only hyperparameter boundary for a development-"
            "only local Gauss-Newton compatibility "
            "posterior on a frozen TGB TGN mechanism export. Hyperparameters "
            "are selected on adapter_fit only; adapter_validation is used "
            "once for a frozen mechanism check. No future-loss, protected "
            "negative-sample, or protected-performance asset is queried."
        )
    )
    parser.add_argument("--export-root", type=Path, required=True)
    parser.add_argument("--gate-root", type=Path, required=True)
    parser.add_argument("--exporter-source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--lambda-grid",
        default="0,0.01,0.1,1,10",
        help="Transport-prior weights, selected on adapter_fit only.",
    )
    parser.add_argument(
        "--nu-grid",
        default="0,0.001,0.003,0.01,0.03,0.1,0.3,1,3,10,30,100",
        help="Compatibility weights; zero must be included.",
    )
    parser.add_argument("--bridge-weight", type=float, default=0.5)
    parser.add_argument("--block-length", type=int, default=5)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260720)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def setup_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("tgb_compatibility_posterior")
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


def parse_grid(text: str, name: str) -> list[float]:
    values = sorted({float(piece.strip()) for piece in text.split(",")})
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError(f"{name} must contain finite nonnegative values")
    return values


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV: {path}")
    columns = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def output_manifest(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            result[str(path.relative_to(root))] = sha256_file(path)
    return result


def verify_manifest(root: Path) -> tuple[bool, list[str]]:
    path = root / "output_sha256_manifest.json"
    if not path.is_file():
        return False, ["missing output_sha256_manifest.json"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for relative, expected in manifest.items():
        target = root / relative
        if not target.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(target) != expected:
            errors.append(f"hash:{relative}")
    return not errors, errors


def import_exporter(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("routecert_exporter_171", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import exporter: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def orthonormal_task_basis(
    native_update: torch.Tensor,
    pullback: torch.Tensor,
) -> tuple[torch.Tensor, list[str]]:
    vectors: list[torch.Tensor] = []
    names: list[str] = []
    for name, source in (
        ("native_update", native_update),
        ("compatibility_pullback", pullback),
    ):
        vector = source.reshape(-1).detach().clone()
        for existing in vectors:
            vector = vector - torch.dot(existing, vector) * existing
        norm = vector.norm()
        source_norm = source.norm()
        threshold = 1e-8 * max(float(source_norm.detach().cpu()), 1.0)
        if float(norm.detach().cpu()) > threshold:
            vectors.append(vector / norm)
            names.append(name)
    if not vectors:
        raise RuntimeError("Neither native update nor pullback identifies a direction")
    matrix = torch.stack(vectors, dim=1)
    return matrix, names


def jvp_on_basis(
    gnn: torch.nn.Module,
    memory_transported: torch.Tensor,
    last_update: torch.Tensor,
    edge_index: torch.Tensor,
    edge_t: torch.Tensor,
    edge_msg: torch.Tensor,
    basis: torch.Tensor,
    exporter: ModuleType,
) -> torch.Tensor:
    shape = memory_transported.shape

    def closure(value: torch.Tensor) -> torch.Tensor:
        return exporter.exact_gnn_route(
            gnn, value, last_update, edge_index, edge_t, edge_msg
        )

    columns: list[torch.Tensor] = []
    for index in range(basis.size(1)):
        direction = basis[:, index].reshape(shape)
        with torch.enable_grad():
            _, jvp = torch.autograd.functional.jvp(
                closure,
                (memory_transported.detach(),),
                (direction,),
                create_graph=False,
                strict=False,
            )
        columns.append(jvp.detach().reshape(-1))
    return torch.stack(columns, dim=1)


def solve_projected_posterior(
    native_coordinates: np.ndarray,
    pullback_coordinates: np.ndarray,
    jacobian_basis: np.ndarray,
    omega: np.ndarray,
    lambda_value: float,
    nu_value: float,
    bridge_weight: float,
) -> dict[str, Any]:
    dimension = native_coordinates.size
    identity = np.eye(dimension, dtype=np.float64)
    gram = jacobian_basis.T @ jacobian_basis
    hessian = (1.0 + lambda_value) * identity + nu_value * gram
    rhs = native_coordinates - nu_value * pullback_coordinates
    coordinates = np.linalg.solve(hessian, rhs)
    stationarity = hessian @ coordinates - rhs
    linear_omega = omega + jacobian_basis @ coordinates
    omega_square = float(np.dot(omega, omega))
    native_square = float(np.dot(native_coordinates, native_coordinates))
    native_deviation = float(
        np.dot(coordinates - native_coordinates, coordinates - native_coordinates)
        / (native_square + EPS)
    )
    compatibility_ratio = float(
        np.dot(linear_omega, linear_omega) / (omega_square + EPS)
    )
    bridge_score = (
        bridge_weight * native_deviation
        + (1.0 - bridge_weight) * compatibility_ratio
    )
    gradient = -rhs
    gradient_norm = float(np.linalg.norm(gradient))
    displacement_norm = float(np.linalg.norm(coordinates))
    eigenvalues = np.linalg.eigvalsh(hessian)
    lower = gradient_norm / float(eigenvalues[-1])
    upper = gradient_norm / float(eigenvalues[0])
    tolerance = 1e-8 * max(1.0, displacement_norm, upper)
    return {
        "coordinates": coordinates,
        "linear_omega": linear_omega,
        "linear_compatibility_ratio": compatibility_ratio,
        "native_deviation_ratio": native_deviation,
        "linear_bridge_score": float(bridge_score),
        "stationarity_error": float(np.linalg.norm(stationarity)),
        "curvature_min": float(eigenvalues[0]),
        "curvature_max": float(eigenvalues[-1]),
        "gradient_norm": gradient_norm,
        "posterior_displacement": displacement_norm,
        "posterior_lower_bound": lower,
        "posterior_upper_bound": upper,
        "posterior_bound_passed": bool(
            lower - tolerance <= displacement_norm <= upper + tolerance
        ),
    }


def load_runtime(
    export_root: Path,
    exporter_source: Path,
    requested_device: str,
    seed: int,
) -> Runtime:
    exporter = import_exporter(exporter_source)
    config = json.loads((export_root / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((export_root / "summary.json").read_text(encoding="utf-8"))
    source_hashes = json.loads(
        (export_root / "source_sha256.json").read_text(encoding="utf-8")
    )
    if source_hashes.get("exporter") != sha256_file(exporter_source):
        raise RuntimeError("Exporter source differs from the frozen 171 export")

    repository = Path(config["repository_root"]).expanduser().resolve()
    dataset_root = Path(config["dataset_root"]).expanduser().resolve()
    checkpoint_path = Path(config["checkpoint"]).expanduser().resolve()
    metadata_path = Path(config["checkpoint_metadata"]).expanduser().resolve()
    for required in (repository, dataset_root, checkpoint_path, metadata_path):
        if not required.exists():
            raise FileNotFoundError(required)
    if sha256_file(checkpoint_path) != summary["checkpoint_sha256"]:
        raise RuntimeError("Frozen checkpoint hash changed after export")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = exporter.choose_device(requested_device)
    if str(repository) not in sys.path:
        sys.path.insert(0, str(repository))
    import tgb.linkproppred.dataset_pyg as dataset_pyg
    from modules.decoder import LinkPredictor
    from modules.emb_module import GraphAttentionEmbedding
    from modules.memory_module import TGNMemory
    from modules.msg_func import IdentityMessage
    from modules.neighbor_loader import LastNeighborLoader
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset

    tgb_package_root = Path(dataset_pyg.__file__).resolve().parents[1]
    loader_root = os.path.relpath(dataset_root, tgb_package_root)
    dataset = PyGLinkPropPredDataset(
        name="tgbl-wiki", root=loader_root, download=False
    )
    train_mask = dataset.train_mask
    validation_mask = dataset.val_mask
    full_data = dataset.get_TemporalData()
    development = full_data[train_mask | validation_mask].to(device)
    del full_data
    train_rows = int(train_mask.sum())
    validation_rows = int(validation_mask.sum())
    if train_rows != 110232 or validation_rows != 23621:
        raise RuntimeError(
            f"Unexpected development rows: {train_rows}, {validation_rows}"
        )
    train_data = development[:train_rows]
    validation_data = development[train_rows : train_rows + validation_rows]

    checkpoint_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    frozen_config = checkpoint_metadata["configuration"]
    capacity = int(checkpoint_metadata["development_node_capacity"])
    memory_dimension = int(frozen_config["memory_dimension"])
    time_dimension = int(frozen_config["time_dimension"])
    embedding_dimension = int(frozen_config["embedding_dimension"])
    neighbors = int(frozen_config["neighbors"])
    message_dimension = int(development.msg.size(-1))
    batch_size = int(
        config["batch_size"]
        if config.get("batch_size") is not None
        else frozen_config["batch_size"]
    )

    memory = TGNMemory(
        capacity,
        message_dimension,
        memory_dimension,
        time_dimension,
        message_module=IdentityMessage(
            message_dimension, memory_dimension, time_dimension
        ),
        aggregator_module=exporter.LastAggregator(),
    ).to(device)
    gnn = GraphAttentionEmbedding(
        in_channels=memory_dimension,
        out_channels=embedding_dimension,
        msg_dim=message_dimension,
        time_enc=memory.time_enc,
    ).to(device)
    link_pred = LinkPredictor(in_channels=embedding_dimension).to(device)
    components = {"memory": memory, "gnn": gnn, "link_pred": link_pred}
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    if set(checkpoint) != set(components):
        raise RuntimeError("Frozen checkpoint component mismatch")
    for name, component in components.items():
        component.load_state_dict(checkpoint[name], strict=True)
        component.eval()
        for parameter in component.parameters():
            parameter.requires_grad_(False)
    memory.reset_state()
    neighbor_loader = LastNeighborLoader(
        capacity, size=neighbors, device=device
    )
    if not exporter.native_aggregator_self_test():
        raise RuntimeError("Frozen LastAggregator self-test failed")

    stride = 2 if config["mode"] == "smoke" else int(
        config["anchor_stride_batches"]
    )
    maximum_anchors = 4 if config["mode"] == "smoke" else int(
        config["maximum_anchors"]
    )
    return Runtime(
        exporter=exporter,
        device=device,
        development=development,
        train_data=train_data,
        validation_data=validation_data,
        memory=memory,
        gnn=gnn,
        link_pred=link_pred,
        neighbor_loader=neighbor_loader,
        capacity=capacity,
        message_dimension=message_dimension,
        batch_size=batch_size,
        stride=stride,
        maximum_anchors=maximum_anchors,
    )


def replay_rows(runtime: Runtime) -> Iterator[ReplayRow]:
    from torch_geometric.loader import TemporalDataLoader

    previous = None
    anchor_count = 0
    event_offset = 0
    row_id = 0
    loaders = (
        (
            "adapter_fit",
            TemporalDataLoader(
                runtime.train_data, batch_size=runtime.batch_size
            ),
        ),
        (
            "adapter_validation",
            TemporalDataLoader(
                runtime.validation_data, batch_size=runtime.batch_size
            ),
        ),
    )
    stop = False
    for role, loader in loaders:
        for batch_index, batch in enumerate(loader):
            batch = batch.to(runtime.device)
            if batch_index % runtime.stride == 0:
                query_nodes = torch.cat([batch.src, batch.dst]).unique()
                node_ids, edge_index, edge_ids = runtime.neighbor_loader(
                    query_nodes
                )
                local_lookup = torch.full(
                    (runtime.capacity,),
                    -1,
                    dtype=torch.long,
                    device=runtime.device,
                )
                local_lookup[node_ids] = torch.arange(
                    node_ids.numel(), device=runtime.device
                )
                src_local = local_lookup[batch.src]
                dst_local = local_lookup[batch.dst]
                current_memory, current_last_update = runtime.memory(node_ids)
                edge_t = runtime.development.t[edge_ids]
                edge_msg = runtime.development.msg[edge_ids]
                with torch.no_grad():
                    current_route = runtime.exporter.exact_gnn_route(
                        runtime.gnn,
                        current_memory,
                        current_last_update,
                        edge_index,
                        edge_t,
                        edge_msg,
                    )
                current_anchor = runtime.exporter.Anchor(
                    role=role,
                    event_index=event_offset,
                    timestamp=int(batch.t.min().detach().cpu()),
                    node_ids=node_ids.detach().clone(),
                    memory=current_memory.detach().clone(),
                    last_update=current_last_update.detach().clone(),
                    route=current_route.detach().clone(),
                    operator_src=torch.empty(
                        0, dtype=torch.long, device=runtime.device
                    ),
                    operator_dst=torch.empty(
                        0, dtype=torch.long, device=runtime.device
                    ),
                    operator_weight=torch.empty(
                        0, dtype=current_memory.dtype, device=runtime.device
                    ),
                )
                if previous is not None:
                    quantities = runtime.exporter.mechanism_quantities(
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
                    yield ReplayRow(
                        row_id=row_id,
                        role=role,
                        event_index=event_offset,
                        current_anchor=current_anchor,
                        quantities=quantities,
                        edge_index=edge_index.detach().clone(),
                        edge_t=edge_t.detach().clone(),
                        edge_msg=edge_msg.detach().clone(),
                        src_local=src_local.detach().clone(),
                        dst_local=dst_local.detach().clone(),
                    )
                    row_id += 1
                previous = current_anchor
                anchor_count += 1
                if anchor_count >= runtime.maximum_anchors:
                    stop = True

            with torch.no_grad():
                runtime.memory.update_state(
                    batch.src, batch.dst, batch.t, batch.msg
                )
                runtime.neighbor_loader.insert(batch.src, batch.dst)
            event_offset += int(batch.num_events)
            if stop:
                break
        if stop:
            break


def aggregate_grid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, float], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["role"]),
            float(row["lambda"]),
            float(row["nu"]),
        )
        grouped.setdefault(key, []).append(row)
    result: list[dict[str, Any]] = []
    for (role, lambda_value, nu_value), members in sorted(grouped.items()):
        bridge = np.asarray(
            [float(member["linear_bridge_score"]) for member in members]
        )
        compatibility = np.asarray(
            [
                float(member["linear_compatibility_ratio"])
                for member in members
            ]
        )
        deviation = np.asarray(
            [float(member["native_deviation_ratio"]) for member in members]
        )
        result.append(
            {
                "role": role,
                "lambda": lambda_value,
                "nu": nu_value,
                "rows": len(members),
                "mean_linear_bridge_score": float(np.mean(bridge)),
                "median_linear_bridge_score": float(np.median(bridge)),
                "q90_linear_bridge_score": float(np.quantile(bridge, 0.90)),
                "mean_linear_compatibility_ratio": float(
                    np.mean(compatibility)
                ),
                "median_linear_compatibility_ratio": float(
                    np.median(compatibility)
                ),
                "mean_native_deviation_ratio": float(np.mean(deviation)),
                "posterior_bound_violations": int(
                    sum(not bool(member["posterior_bound_passed"]) for member in members)
                ),
                "stationarity_error_max": max(
                    float(member["stationarity_error"]) for member in members
                ),
            }
        )
    return result


def select_fit_only(grid_summary: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [row for row in grid_summary if row["role"] == "adapter_fit"]
    if not candidates:
        raise RuntimeError("No adapter_fit grid rows")
    return min(
        candidates,
        key=lambda row: (
            float(row["mean_linear_bridge_score"]),
            float(row["q90_linear_bridge_score"]),
            float(row["nu"]),
            float(row["lambda"]),
        ),
    )


def moving_block_sample_indices(
    size: int,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if size <= 0:
        raise ValueError("size must be positive")
    length = min(block_length, size)
    starts = np.arange(max(size - length + 1, 1))
    indices: list[int] = []
    while len(indices) < size:
        start = int(rng.choice(starts))
        indices.extend(range(start, min(start + length, size)))
    return np.asarray(indices[:size], dtype=np.int64)


def bootstrap_validation_deltas(
    rows: list[dict[str, Any]],
    replicates: int,
    seed: int,
    block_length: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    validation = [row for row in rows if row["role"] == "adapter_validation"]
    validation.sort(key=lambda row: int(row["event_index"]))
    if not validation:
        raise RuntimeError("No adapter_validation rows")
    bridge = np.asarray(
        [float(row["selected_minus_same_lambda_bridge"]) for row in validation]
    )
    compatibility = np.asarray(
        [
            float(row["selected_minus_same_lambda_compatibility"])
            for row in validation
        ]
    )
    rng = np.random.default_rng(seed)
    replicate_rows: list[dict[str, Any]] = []
    for replicate in range(replicates):
        indices = moving_block_sample_indices(
            len(validation), block_length, rng
        )
        replicate_rows.append(
            {
                "replicate": replicate,
                "mean_bridge_delta": float(np.mean(bridge[indices])),
                "mean_compatibility_delta": float(
                    np.mean(compatibility[indices])
                ),
            }
        )
    bridge_rep = np.asarray(
        [row["mean_bridge_delta"] for row in replicate_rows]
    )
    compatibility_rep = np.asarray(
        [row["mean_compatibility_delta"] for row in replicate_rows]
    )
    summary = {
        "rows": len(validation),
        "block_length": block_length,
        "replicates": replicates,
        "seed": seed,
        "bridge_delta_point": float(np.mean(bridge)),
        "bridge_delta_ci_lower_95": float(np.quantile(bridge_rep, 0.025)),
        "bridge_delta_ci_upper_95": float(np.quantile(bridge_rep, 0.975)),
        "bridge_favorable_fraction": float(np.mean(bridge_rep < 0.0)),
        "compatibility_delta_point": float(np.mean(compatibility)),
        "compatibility_delta_ci_lower_95": float(
            np.quantile(compatibility_rep, 0.025)
        ),
        "compatibility_delta_ci_upper_95": float(
            np.quantile(compatibility_rep, 0.975)
        ),
        "compatibility_favorable_fraction": float(
            np.mean(compatibility_rep < 0.0)
        ),
    }
    return replicate_rows, summary


def main() -> None:
    args = parse_args()
    export_root = args.export_root.expanduser().resolve()
    gate_root = args.gate_root.expanduser().resolve()
    exporter_source = args.exporter_source.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    temporary = output.with_name(output.name + ".tmp")
    for required in (export_root, gate_root, exporter_source):
        if not required.exists():
            raise FileNotFoundError(required)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    tensor_root = temporary / "adapter_tensors"
    tensor_root.mkdir()
    logger = setup_logger(temporary / "run.log")

    if not 0.0 < args.bridge_weight < 1.0:
        raise ValueError("bridge-weight must be strictly between zero and one")
    lambdas = parse_grid(args.lambda_grid, "lambda-grid")
    nus = parse_grid(args.nu_grid, "nu-grid")
    if 0.0 not in nus:
        raise ValueError("nu-grid must include zero for the structural ablation")
    if args.block_length < 1 or args.bootstrap_replicates < 100:
        raise ValueError("Invalid bootstrap settings")

    export_manifest_ok, export_manifest_errors = verify_manifest(export_root)
    gate_manifest_ok, gate_manifest_errors = verify_manifest(gate_root)
    export_summary = json.loads(
        (export_root / "summary.json").read_text(encoding="utf-8")
    )
    gate_summary = json.loads(
        (gate_root / "summary.json").read_text(encoding="utf-8")
    )
    if gate_summary.get("decision") != (
        "GO_BUILD_TGB_COMPATIBILITY_POSTERIOR_ADAPTER"
    ):
        raise RuntimeError("Frozen 172 gate does not authorize adapter fitting")
    if gate_summary.get("source_export_decision_preserved") != export_summary.get(
        "decision"
    ):
        raise RuntimeError("172 gate does not preserve the supplied export")
    mechanism_rows = read_csv(export_root / "mechanism_rows.csv")
    if len(mechanism_rows) != int(export_summary["rows"]):
        raise RuntimeError("Mechanism row count mismatch")

    logger.info(
        "TGB compatibility posterior start: rows=%d grid=%dx%d",
        len(mechanism_rows),
        len(lambdas),
        len(nus),
    )

    runtime = load_runtime(
        export_root,
        exporter_source,
        args.device,
        args.bootstrap_seed,
    )
    grid_rows: list[dict[str, Any]] = []
    row_cache: dict[int, dict[str, Any]] = {}
    pullback_identity_errors: list[float] = []
    replay_rows_count = 0
    for replay in replay_rows(runtime):
        if replay.row_id >= len(mechanism_rows):
            raise RuntimeError("Replay produced more rows than frozen export")
        frozen = mechanism_rows[replay.row_id]
        if (
            replay.role != frozen["role"]
            or replay.event_index != int(frozen["event_index"])
        ):
            raise RuntimeError(
                f"Replay alignment mismatch at row {replay.row_id}"
            )
        quantities = replay.quantities
        native_update = quantities["hidden_update"].detach()
        pullback = quantities["pullback"].detach()
        omega_tensor = quantities["omega"].detach()
        basis, basis_names = orthonormal_task_basis(native_update, pullback)
        jacobian_basis = jvp_on_basis(
            runtime.gnn,
            quantities["memory_transported"],
            replay.current_anchor.last_update,
            replay.edge_index,
            replay.edge_t,
            replay.edge_msg,
            basis,
            runtime.exporter,
        )
        native_coordinates = (
            basis.T @ native_update.reshape(-1)
        ).detach().cpu().numpy().astype(np.float64)
        pullback_coordinates = (
            basis.T @ pullback.reshape(-1)
        ).detach().cpu().numpy().astype(np.float64)
        omega = omega_tensor.reshape(-1).cpu().numpy().astype(np.float64)
        jacobian_numpy = jacobian_basis.cpu().numpy().astype(np.float64)
        adjoint_coordinates = jacobian_numpy.T @ omega
        pullback_error = float(
            np.linalg.norm(adjoint_coordinates - pullback_coordinates)
            / (np.linalg.norm(pullback_coordinates) + EPS)
        )
        pullback_identity_errors.append(pullback_error)
        row_cache[replay.row_id] = {
            "role": replay.role,
            "event_index": replay.event_index,
            "basis_rank": basis.size(1),
            "basis_names": "+".join(basis_names),
            "native_coordinates": native_coordinates,
            "pullback_coordinates": pullback_coordinates,
            "jacobian_basis": jacobian_numpy,
            "omega": omega,
            "pullback_identity_error": pullback_error,
        }
        for lambda_value in lambdas:
            for nu_value in nus:
                solved = solve_projected_posterior(
                    native_coordinates,
                    pullback_coordinates,
                    jacobian_numpy,
                    omega,
                    lambda_value,
                    nu_value,
                    args.bridge_weight,
                )
                grid_rows.append(
                    {
                        "row_id": replay.row_id,
                        "role": replay.role,
                        "event_index": replay.event_index,
                        "basis_rank": basis.size(1),
                        "basis_names": "+".join(basis_names),
                        "lambda": lambda_value,
                        "nu": nu_value,
                        "pullback_identity_error": pullback_error,
                        **{
                            key: value
                            for key, value in solved.items()
                            if key not in {"coordinates", "linear_omega"}
                        },
                    }
                )
        replay_rows_count += 1
        logger.info(
            "Linearized row %d/%d role=%s rank=%d adjoint_error=%.3e",
            replay_rows_count,
            len(mechanism_rows),
            replay.role,
            basis.size(1),
            pullback_error,
        )
    if replay_rows_count != len(mechanism_rows):
        raise RuntimeError(
            f"Replay rows {replay_rows_count} != frozen rows {len(mechanism_rows)}"
        )
    write_csv(temporary / "candidate_row_metrics.csv", grid_rows)
    grid_summary = aggregate_grid(grid_rows)
    write_csv(temporary / "candidate_grid_summary.csv", grid_summary)
    selected_fit = select_fit_only(grid_summary)
    selected_lambda = float(selected_fit["lambda"])
    selected_nu = float(selected_fit["nu"])
    lambda_at_upper_boundary = selected_lambda == max(lambdas)
    nu_at_upper_boundary = selected_nu == max(nus)
    frozen_selection = {
        "created_utc": utc_now(),
        "selection_role": "adapter_fit only",
        "selection_metric": "mean linearized bridge score",
        "bridge_weight_native_deviation": args.bridge_weight,
        "bridge_weight_compatibility": 1.0 - args.bridge_weight,
        "lambda": selected_lambda,
        "nu": selected_nu,
        "lambda_grid": lambdas,
        "nu_grid": nus,
        "lambda_at_upper_grid_boundary": lambda_at_upper_boundary,
        "nu_at_upper_grid_boundary": nu_at_upper_boundary,
        "fit_metrics": selected_fit,
        "same_lambda_nonstructural": {
            "lambda": selected_lambda,
            "nu": 0.0,
        },
        "native_update_baseline": {"lambda": 0.0, "nu": 0.0},
    }
    (temporary / "FROZEN_ADAPTER_SELECTION.json").write_text(
        json.dumps(frozen_selection, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Fit-only selection frozen: lambda=%.12g nu=%.12g score=%.12g",
        selected_lambda,
        selected_nu,
        float(selected_fit["mean_linear_bridge_score"]),
    )

    del runtime
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    runtime = load_runtime(
        export_root,
        exporter_source,
        args.device,
        args.bootstrap_seed,
    )
    evaluation_rows: list[dict[str, Any]] = []
    replay_rows_count = 0
    for replay in replay_rows(runtime):
        cache = row_cache[replay.row_id]
        quantities = replay.quantities
        native_update = quantities["hidden_update"].detach()
        pullback = quantities["pullback"].detach()
        basis, basis_names = orthonormal_task_basis(native_update, pullback)
        if "+".join(basis_names) != cache["basis_names"]:
            raise RuntimeError("Task basis changed across deterministic replay")
        memory_shape = quantities["memory_transported"].shape
        old_route = quantities["old_route"].detach()
        omega_base = quantities["omega"].detach()
        omega_base_square = float(omega_base.square().sum().cpu())
        native_square = float(native_update.square().sum().cpu())

        variants = (
            ("selected", selected_lambda, selected_nu),
            ("same_lambda_nonstructural", selected_lambda, 0.0),
            ("native_update", 0.0, 0.0),
        )
        variant_results: dict[str, dict[str, Any]] = {}
        for variant, lambda_value, nu_value in variants:
            solved = solve_projected_posterior(
                cache["native_coordinates"],
                cache["pullback_coordinates"],
                cache["jacobian_basis"],
                cache["omega"],
                lambda_value,
                nu_value,
                args.bridge_weight,
            )
            coordinates_tensor = torch.as_tensor(
                solved["coordinates"],
                dtype=basis.dtype,
                device=basis.device,
            )
            update = (basis @ coordinates_tensor).reshape(memory_shape)
            adapted_memory = quantities["memory_transported"] + update
            with torch.no_grad():
                adapted_route = runtime.exporter.exact_gnn_route(
                    runtime.gnn,
                    adapted_memory,
                    replay.current_anchor.last_update,
                    replay.edge_index,
                    replay.edge_t,
                    replay.edge_msg,
                )
                adapted_logits = runtime.link_pred(
                    adapted_route[replay.src_local],
                    adapted_route[replay.dst_local],
                )
                adapted_probability = torch.sigmoid(adapted_logits).reshape(-1)
            omega_actual = adapted_route - old_route
            native_deviation = float(
                (update - native_update).square().sum().cpu()
                / (native_square + EPS)
            )
            compatibility_ratio = float(
                omega_actual.square().sum().cpu() / (omega_base_square + EPS)
            )
            bridge_score = (
                args.bridge_weight * native_deviation
                + (1.0 - args.bridge_weight) * compatibility_ratio
            )
            linear_omega_tensor = torch.as_tensor(
                solved["linear_omega"],
                dtype=omega_actual.dtype,
                device=omega_actual.device,
            ).reshape_as(omega_actual)
            nonlinearity_error = float(
                (omega_actual - linear_omega_tensor).norm().cpu()
                / (omega_actual.norm().cpu().item() + EPS)
            )
            variant_results[variant] = {
                "lambda": lambda_value,
                "nu": nu_value,
                "update": update.detach(),
                "adapted_route": adapted_route.detach(),
                "adapted_probability": adapted_probability.detach(),
                "omega_actual": omega_actual.detach(),
                "actual_native_deviation_ratio": native_deviation,
                "actual_compatibility_ratio": compatibility_ratio,
                "actual_bridge_score": float(bridge_score),
                "linear_compatibility_ratio": solved[
                    "linear_compatibility_ratio"
                ],
                "linear_bridge_score": solved["linear_bridge_score"],
                "nonlinearity_relative_error": nonlinearity_error,
                "stationarity_error": solved["stationarity_error"],
                "posterior_bound_passed": solved[
                    "posterior_bound_passed"
                ],
            }

        selected = variant_results["selected"]
        same_lambda = variant_results["same_lambda_nonstructural"]
        native = variant_results["native_update"]
        tensor_relative = Path("adapter_tensors") / f"row_{replay.row_id:05d}.npz"
        np.savez_compressed(
            temporary / tensor_relative,
            selected_update=selected["update"].cpu().numpy().astype(np.float32),
            selected_route=selected["adapted_route"].cpu().numpy().astype(np.float32),
            selected_probability=selected[
                "adapted_probability"
            ].cpu().numpy().astype(np.float32),
            selected_omega=selected["omega_actual"].cpu().numpy().astype(np.float32),
            same_lambda_nonstructural_update=same_lambda[
                "update"
            ].cpu().numpy().astype(np.float32),
            native_update=native["update"].cpu().numpy().astype(np.float32),
        )
        evaluation_rows.append(
            {
                "row_id": replay.row_id,
                "role": replay.role,
                "event_index": replay.event_index,
                "tensor_file": str(tensor_relative),
                "basis_rank": len(basis_names),
                "basis_names": "+".join(basis_names),
                "selected_lambda": selected_lambda,
                "selected_nu": selected_nu,
                "selected_actual_bridge": selected["actual_bridge_score"],
                "selected_actual_compatibility": selected[
                    "actual_compatibility_ratio"
                ],
                "selected_actual_native_deviation": selected[
                    "actual_native_deviation_ratio"
                ],
                "selected_linear_bridge": selected["linear_bridge_score"],
                "selected_nonlinearity_relative_error": selected[
                    "nonlinearity_relative_error"
                ],
                "same_lambda_actual_bridge": same_lambda[
                    "actual_bridge_score"
                ],
                "same_lambda_actual_compatibility": same_lambda[
                    "actual_compatibility_ratio"
                ],
                "native_actual_bridge": native["actual_bridge_score"],
                "native_actual_compatibility": native[
                    "actual_compatibility_ratio"
                ],
                "selected_minus_same_lambda_bridge": (
                    selected["actual_bridge_score"]
                    - same_lambda["actual_bridge_score"]
                ),
                "selected_minus_same_lambda_compatibility": (
                    selected["actual_compatibility_ratio"]
                    - same_lambda["actual_compatibility_ratio"]
                ),
                "selected_minus_native_bridge": (
                    selected["actual_bridge_score"]
                    - native["actual_bridge_score"]
                ),
                "selected_prediction_mean": float(
                    selected["adapted_probability"].mean().cpu()
                ),
                "native_prediction_mean": float(
                    native["adapted_probability"].mean().cpu()
                ),
                "prediction_mean_abs_change": float(
                    (
                        selected["adapted_probability"]
                        - native["adapted_probability"]
                    ).abs().mean().cpu()
                ),
                "stationarity_error": selected["stationarity_error"],
                "posterior_bound_passed": selected[
                    "posterior_bound_passed"
                ],
            }
        )
        replay_rows_count += 1
        logger.info(
            "Nonlinear row %d/%d role=%s bridge_delta=%+.6g compat_delta=%+.6g",
            replay_rows_count,
            len(mechanism_rows),
            replay.role,
            evaluation_rows[-1]["selected_minus_same_lambda_bridge"],
            evaluation_rows[-1][
                "selected_minus_same_lambda_compatibility"
            ],
        )
    if replay_rows_count != len(mechanism_rows):
        raise RuntimeError("Nonlinear replay row count mismatch")
    write_csv(temporary / "selected_adapter_rows.csv", evaluation_rows)

    bootstrap_rows, bootstrap_summary = bootstrap_validation_deltas(
        evaluation_rows,
        args.bootstrap_replicates,
        args.bootstrap_seed,
        args.block_length,
    )
    write_csv(temporary / "validation_bootstrap_replicates.csv", bootstrap_rows)
    (temporary / "validation_bootstrap_summary.json").write_text(
        json.dumps(bootstrap_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    fit_rows = [row for row in evaluation_rows if row["role"] == "adapter_fit"]
    validation_rows = [
        row for row in evaluation_rows if row["role"] == "adapter_validation"
    ]

    def role_summary(members: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "rows": len(members),
            "selected_actual_bridge_mean": float(
                np.mean([row["selected_actual_bridge"] for row in members])
            ),
            "same_lambda_actual_bridge_mean": float(
                np.mean([row["same_lambda_actual_bridge"] for row in members])
            ),
            "native_actual_bridge_mean": float(
                np.mean([row["native_actual_bridge"] for row in members])
            ),
            "selected_minus_same_lambda_bridge_mean": float(
                np.mean(
                    [
                        row["selected_minus_same_lambda_bridge"]
                        for row in members
                    ]
                )
            ),
            "selected_minus_same_lambda_compatibility_mean": float(
                np.mean(
                    [
                        row[
                            "selected_minus_same_lambda_compatibility"
                        ]
                        for row in members
                    ]
                )
            ),
            "selected_minus_native_bridge_mean": float(
                np.mean(
                    [row["selected_minus_native_bridge"] for row in members]
                )
            ),
            "selected_nonlinearity_relative_median": float(
                np.median(
                    [
                        row["selected_nonlinearity_relative_error"]
                        for row in members
                    ]
                )
            ),
            "prediction_mean_abs_change_median": float(
                np.median(
                    [row["prediction_mean_abs_change"] for row in members]
                )
            ),
        }

    fit_summary = role_summary(fit_rows)
    validation_summary = role_summary(validation_rows)
    hard_checks = {
        "source_export_manifest_valid": export_manifest_ok,
        "source_gate_manifest_valid": gate_manifest_ok,
        "source_backend_gate_passed": bool(gate_summary["backend_passed"]),
        "source_native_posterior_failed": not bool(
            gate_summary["native_posterior_passed"]
        ),
        "source_decision_authorizes_adapter": gate_summary["decision"]
        == "GO_BUILD_TGB_COMPATIBILITY_POSTERIOR_ADAPTER",
        "deterministic_replay_matches_export": replay_rows_count
        == len(mechanism_rows),
        "autograd_adjoint_identity": max(pullback_identity_errors) <= 5e-4,
        "posterior_bounds_zero_violations": all(
            bool(row["posterior_bound_passed"]) for row in evaluation_rows
        ),
        "stationarity_within_tolerance": max(
            float(row["stationarity_error"]) for row in evaluation_rows
        )
        <= 1e-7,
        "fit_only_selection_used": True,
        "validation_rows_available": len(validation_rows) >= 10,
        "no_future_risk_or_protected_performance_read": True,
    }
    empirical_checks = {
        "fit_only_hyperparameter_grid_closed": not (
            lambda_at_upper_boundary or nu_at_upper_boundary
        ),
        "structural_weight_selected": selected_nu > 0.0,
        "validation_bridge_improves_same_lambda_nonstructural": (
            validation_summary[
                "selected_minus_same_lambda_bridge_mean"
            ]
            < 0.0
        ),
        "validation_compatibility_improves_same_lambda_nonstructural": (
            validation_summary[
                "selected_minus_same_lambda_compatibility_mean"
            ]
            < 0.0
        ),
        "validation_bridge_improves_native_update": (
            validation_summary["selected_minus_native_bridge_mean"] < 0.0
        ),
    }
    technical_passed = all(hard_checks.values())
    empirical_passed = all(empirical_checks.values())
    if not technical_passed:
        decision = "BLOCKED_TGB_COMPATIBILITY_POSTERIOR_TECHNICAL_AUDIT"
    elif lambda_at_upper_boundary or nu_at_upper_boundary:
        decision = "BOUNDARY_TGB_POSTERIOR_HYPERPARAMETER_GRID_OPEN"
    elif empirical_passed:
        decision = "GO_TGB_COMPATIBILITY_POSTERIOR_GRID_CLOSED_DEVELOPMENT_ONLY"
    else:
        decision = "BOUNDARY_TGB_COMPATIBILITY_POSTERIOR_NO_VALIDATION_GAIN"

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "TGB tgbl-wiki development-only local Gauss-Newton "
            "compatibility-posterior adapter; adapter_fit selects parameters "
            "and adapter_validation is evaluated once. No future-risk or "
            "protected performance is read."
        ),
        "decision": decision,
        "source_171_decision_preserved": export_summary["decision"],
        "source_172_decision": gate_summary["decision"],
        "algorithm": {
            "name": "two-direction local Gauss-Newton ROUTECERT adapter",
            "subspace": "span(native TGN update, exact compatibility pullback)",
            "objective": (
                "0.5||Delta-Delta_native||^2 + lambda/2||Delta||^2 "
                "+ nu/2||Omega + J Delta||^2"
            ),
            "actual_nonlinear_route_used_for_final_audit": True,
            "Pi": "identity route-embedding geometry",
        },
        "rows": len(evaluation_rows),
        "role_counts": {
            "adapter_fit": len(fit_rows),
            "adapter_validation": len(validation_rows),
        },
        "selected_lambda": selected_lambda,
        "selected_nu": selected_nu,
        "lambda_grid": lambdas,
        "nu_grid": nus,
        "lambda_at_upper_grid_boundary": lambda_at_upper_boundary,
        "nu_at_upper_grid_boundary": nu_at_upper_boundary,
        "fit_summary": fit_summary,
        "validation_summary": validation_summary,
        "validation_bootstrap": bootstrap_summary,
        "pullback_identity_relative_error_max": max(
            pullback_identity_errors
        ),
        "hard_checks": hard_checks,
        "empirical_go_checks": empirical_checks,
        "technical_passed": technical_passed,
        "empirical_passed": empirical_passed,
        "limitations": [
            "This is a mechanism-posterior audit, not a future link-risk result.",
            "The posterior is a local Gauss-Newton approximation restricted to a two-direction task subspace.",
            "The validation sample contains only the frozen mechanism anchors and is not a fresh lockbox.",
            "A later risk protocol must be frozen before any protected negatives or protected performance are opened.",
        ],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": str(runtime.device),
        },
    }
    (temporary / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status = [
        "# TGB TGN compatibility posterior adapter grid closure v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Rows: {len(evaluation_rows)}",
        f"- Selected lambda: {selected_lambda:.12g}",
        f"- Selected nu: {selected_nu:.12g}",
        f"- Lambda at upper grid boundary: {lambda_at_upper_boundary}",
        f"- Nu at upper grid boundary: {nu_at_upper_boundary}",
        "- Selection role: adapter_fit only",
        f"- Validation bridge delta vs same-lambda nonstructural: "
        f"{validation_summary['selected_minus_same_lambda_bridge_mean']:.12g}",
        f"- Validation compatibility delta vs same-lambda nonstructural: "
        f"{validation_summary['selected_minus_same_lambda_compatibility_mean']:.12g}",
        f"- Validation bridge bootstrap 95% CI: "
        f"[{bootstrap_summary['bridge_delta_ci_lower_95']:.12g}, "
        f"{bootstrap_summary['bridge_delta_ci_upper_95']:.12g}]",
        f"- Maximum autograd adjoint identity error: "
        f"{max(pullback_identity_errors):.12g}",
        "",
        "The original 171 boundary result remains unchanged. This stage asks",
        "whether an explicit compatibility posterior repairs the missing native",
        "posterior mechanism; it does not evaluate future link risk.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    (temporary / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (temporary / "source_sha256.json").write_text(
        json.dumps(
            {
                "script_173b": sha256_file(Path(__file__).resolve()),
                "exporter_171": sha256_file(exporter_source),
                "export_summary": sha256_file(export_root / "summary.json"),
                "gate_summary": sha256_file(gate_root / "summary.json"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (temporary / "output_sha256_manifest.json").write_text(
        json.dumps(output_manifest(temporary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Output:", output)


if __name__ == "__main__":
    main()
