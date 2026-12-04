from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import random
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


EXPECTED_TGN_SHA256 = (
    "23e2af35b76ae4cdd3b23bff1c932649"
    "58e0f8a1de8a64e1e0f900d33bed9c39"
)
EXPECTED_MODULE_SHA256 = {
    "decoder.py": (
        "efbf21afa5125303101a0ca03aa0df51d70fbae30e7c7c574b04e57614e56eb5"
    ),
    "emb_module.py": (
        "c06c570816d7792d4b9027912fe64aa75139610b9f1c2048f6024eb953f3ff86"
    ),
    "memory_module.py": (
        "e84773828444474def7ea369268b2fcd4880674210dc048164f34534ef9ae04e"
    ),
    "msg_func.py": (
        "12ea4a8359153447a2d930e39d4c640c165032fb68501f94ccffcf3ca6b42eea"
    ),
    "neighbor_loader.py": (
        "54e2ababefd7e7789a31db7aeba588f7980cbcdd55366cca533aad798885fce7"
    ),
    "time_enc.py": (
        "335e49608b251ee64a3fbcaf41f76add072234bbbfd4f4382d38df0cb1affdad"
    ),
}
EPS = 1e-12
TENSOR_NAMES = (
    "global_node_ids_prev",
    "global_node_ids_current",
    "memory_prev",
    "memory_current",
    "memory_transported",
    "transport_src",
    "transport_dst",
    "transport_weight",
    "operator_prev_src",
    "operator_prev_dst",
    "operator_prev_weight",
    "operator_current_src",
    "operator_current_dst",
    "operator_current_weight",
    "old_route",
    "new_route",
    "omega_prior",
    "task_pullback",
    "defect_hidden_alignment_target",
    "nonlinearity_jvp",
    "nonlinearity_residual",
    "native_prediction",
    "native_confidence",
)


@dataclass
class Anchor:
    role: str
    event_index: int
    timestamp: int
    node_ids: torch.Tensor
    memory: torch.Tensor
    last_update: torch.Tensor
    route: torch.Tensor
    operator_src: torch.Tensor
    operator_dst: torch.Tensor
    operator_weight: torch.Tensor


class LastAggregator(torch.nn.Module):
    """torch-scatter-free last-message aggregation used by frozen trainer."""

    def forward(
        self,
        msg: torch.Tensor,
        index: torch.Tensor,
        t: torch.Tensor,
        dim_size: int,
    ) -> torch.Tensor:
        if msg.size(0) != index.numel() or t.numel() != index.numel():
            raise ValueError("msg, index, and t must have equal row counts")
        out = msg.new_zeros((dim_size, msg.size(-1)))
        if t.numel() == 0:
            return out
        if t.dtype.is_floating_point:
            minimum = torch.finfo(t.dtype).min
        else:
            minimum = torch.iinfo(t.dtype).min
        max_t = torch.full(
            (dim_size,), minimum, dtype=t.dtype, device=t.device
        )
        max_t.scatter_reduce_(
            0, index, t, reduce="amax", include_self=True
        )
        positions = torch.arange(t.numel(), device=index.device)
        winners = t == max_t[index]
        argmax = torch.full(
            (dim_size,), t.numel(), dtype=torch.long, device=index.device
        )
        argmax.scatter_reduce_(
            0,
            index[winners],
            positions[winners],
            reduce="amin",
            include_self=True,
        )
        mask = argmax < msg.size(0)
        out[mask] = msg[argmax[mask]]
        return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a development-only, mechanism-aligned ROUTECERT contract "
            "from a frozen official TGB TGN checkpoint. The exporter replays "
            "train/validation positive events only and never queries protected "
            "negative samples or protected performance."
        )
    )
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-metadata", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--anchor-stride-batches", type=int, default=10)
    parser.add_argument("--maximum-anchors", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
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
    logger = logging.getLogger("tgb_routecert_export")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)sZ %(levelname)s %(message)s"
    )
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def choose_device(value: str) -> torch.device:
    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def native_aggregator_self_test() -> bool:
    messages = torch.tensor(
        [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]
    )
    groups = torch.tensor([0, 0, 2, 2], dtype=torch.long)
    timestamps = torch.tensor([5, 7, 9, 9], dtype=torch.long)
    expected = torch.tensor(
        [[2.0, 20.0], [0.0, 0.0], [3.0, 30.0], [0.0, 0.0]]
    )
    observed = LastAggregator()(messages, groups, timestamps, 4)
    return bool(torch.equal(observed, expected))


def tensor_numpy(value: torch.Tensor, dtype: np.dtype | None = None) -> np.ndarray:
    array = value.detach().cpu().numpy()
    return array.astype(dtype, copy=False) if dtype is not None else array


def relative_norm(numerator: torch.Tensor, denominator: torch.Tensor) -> float:
    return float(
        numerator.norm().detach().cpu()
        / (denominator.norm().detach().cpu() + EPS)
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty table: {path}")
    columns = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return float("nan")
    x_rank = rankdata(np.asarray(x, dtype=np.float64))
    y_rank = rankdata(np.asarray(y, dtype=np.float64))
    if np.std(x_rank) <= EPS or np.std(y_rank) <= EPS:
        return float("nan")
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def edge_attention_route(
    gnn: torch.nn.Module,
    x: torch.Tensor,
    last_update: torch.Tensor,
    edge_index: torch.Tensor,
    edge_t: torch.Tensor,
    edge_msg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not hasattr(gnn, "conv") or not hasattr(gnn, "time_enc"):
        raise RuntimeError(
            "Frozen GraphAttentionEmbedding does not expose conv/time_enc"
        )
    rel_t = last_update[edge_index[0]] - edge_t
    rel_t_enc = gnn.time_enc(rel_t.to(x.dtype))
    edge_attr = torch.cat([rel_t_enc, edge_msg], dim=-1)
    result = gnn.conv(
        x,
        edge_index,
        edge_attr,
        return_attention_weights=True,
    )
    if not isinstance(result, tuple) or len(result) != 2:
        raise RuntimeError("TransformerConv did not return attention weights")
    route, attention = result
    returned_edge_index, alpha = attention
    if alpha.ndim == 1:
        alpha = alpha[:, None]
    mean_alpha = alpha.mean(dim=-1)
    return route, returned_edge_index, mean_alpha, alpha


def exact_gnn_route(
    gnn: torch.nn.Module,
    x: torch.Tensor,
    last_update: torch.Tensor,
    edge_index: torch.Tensor,
    edge_t: torch.Tensor,
    edge_msg: torch.Tensor,
) -> torch.Tensor:
    return gnn(x, last_update, edge_index, edge_t, edge_msg)


def partial_identity_transport(
    previous_ids: torch.Tensor,
    current_ids: torch.Tensor,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    previous_lookup = torch.full(
        (capacity,), -1, dtype=torch.long, device=previous_ids.device
    )
    previous_lookup[previous_ids] = torch.arange(
        previous_ids.numel(), device=previous_ids.device
    )
    previous_index = previous_lookup[current_ids]
    surviving = previous_index >= 0
    current_index = torch.arange(
        current_ids.numel(), device=current_ids.device
    )[surviving]
    return previous_index[surviving], current_index


def permutation_audit(
    gnn: torch.nn.Module,
    link_pred: torch.nn.Module,
    x: torch.Tensor,
    last_update: torch.Tensor,
    edge_index: torch.Tensor,
    edge_t: torch.Tensor,
    edge_msg: torch.Tensor,
    reference_route: torch.Tensor,
    src_local: torch.Tensor,
    dst_local: torch.Tensor,
    reference_logits: torch.Tensor,
    seed: int,
) -> tuple[float, float]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    permutation_cpu = torch.randperm(x.size(0), generator=generator)
    permutation = permutation_cpu.to(x.device)
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(x.size(0), device=x.device)
    permuted_x = x[permutation]
    permuted_last = last_update[permutation]
    permuted_edges = inverse[edge_index]
    permuted_route = exact_gnn_route(
        gnn,
        permuted_x,
        permuted_last,
        permuted_edges,
        edge_t,
        edge_msg,
    )
    state_error = relative_norm(
        permuted_route - reference_route[permutation],
        reference_route,
    )
    permuted_logits = link_pred(
        permuted_route[inverse[src_local]],
        permuted_route[inverse[dst_local]],
    )
    prediction_error = float(
        (permuted_logits - reference_logits).abs().max().detach().cpu()
    )
    return state_error, prediction_error


def identity_graph_counterfactual(
    gnn: torch.nn.Module,
    x: torch.Tensor,
    last_update: torch.Tensor,
    reference_route: torch.Tensor,
    message_dimension: int,
) -> float:
    nodes = torch.arange(x.size(0), device=x.device)
    identity_edges = torch.stack([nodes, nodes], dim=0)
    identity_time = last_update.clone()
    identity_message = torch.zeros(
        (x.size(0), message_dimension),
        dtype=x.dtype,
        device=x.device,
    )
    counterfactual = exact_gnn_route(
        gnn,
        x,
        last_update,
        identity_edges,
        identity_time,
        identity_message,
    )
    return relative_norm(counterfactual - reference_route, reference_route)


def mechanism_quantities(
    previous: Anchor,
    current_ids: torch.Tensor,
    current_memory: torch.Tensor,
    current_last_update: torch.Tensor,
    current_edge_index: torch.Tensor,
    current_edge_t: torch.Tensor,
    current_edge_msg: torch.Tensor,
    current_actual_route: torch.Tensor,
    gnn: torch.nn.Module,
    capacity: int,
) -> dict[str, torch.Tensor | float]:
    transport_src, transport_dst = partial_identity_transport(
        previous.node_ids, current_ids, capacity
    )
    memory_transported = torch.zeros_like(current_memory)
    memory_transported[transport_dst] = previous.memory[transport_src]
    old_route = current_actual_route.new_zeros(
        (current_ids.numel(), previous.route.size(-1))
    )
    old_route[transport_dst] = previous.route[transport_src]

    transported_leaf = memory_transported.detach().clone().requires_grad_(True)
    new_route, attention_edges, mean_alpha, _ = edge_attention_route(
        gnn,
        transported_leaf,
        current_last_update,
        current_edge_index,
        current_edge_t,
        current_edge_msg,
    )
    omega = new_route - old_route.detach()
    energy = 0.5 * omega.square().sum()
    pullback = torch.autograd.grad(
        energy, transported_leaf, create_graph=False, retain_graph=False
    )[0]

    displacement = current_memory.detach() - memory_transported.detach()
    closure: Callable[[torch.Tensor], torch.Tensor] = lambda value: exact_gnn_route(
        gnn,
        value,
        current_last_update,
        current_edge_index,
        current_edge_t,
        current_edge_msg,
    )
    with torch.enable_grad():
        _, jvp = torch.autograd.functional.jvp(
            closure,
            (memory_transported.detach(),),
            (displacement.detach(),),
            create_graph=False,
            strict=False,
        )
    nonlinear_residual = (
        current_actual_route.detach() - new_route.detach() - jvp.detach()
    )
    return {
        "transport_src": transport_src.detach(),
        "transport_dst": transport_dst.detach(),
        "memory_transported": memory_transported.detach(),
        "old_route": old_route.detach(),
        "new_route": new_route.detach(),
        "omega": omega.detach(),
        "pullback": pullback.detach(),
        "hidden_update": displacement.detach(),
        "jvp": jvp.detach(),
        "nonlinear_residual": nonlinear_residual.detach(),
        "operator_src": attention_edges[0].detach(),
        "operator_dst": attention_edges[1].detach(),
        "operator_weight": mean_alpha.detach(),
        "surviving_nodes": int(transport_src.numel()),
        "born_nodes": int(current_ids.numel() - transport_dst.numel()),
        "dead_nodes": int(previous.node_ids.numel() - transport_src.numel()),
    }


def output_manifest(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            result[str(path.relative_to(root))] = sha256_file(path)
    return result


def main() -> None:
    args = parse_args()
    repository = args.repository_root.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    metadata_path = args.checkpoint_metadata.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    temporary = output.with_name(output.name + ".tmp")

    for required in (repository, dataset_root, checkpoint_path, metadata_path):
        if not required.exists():
            raise FileNotFoundError(required)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    tensors_root = temporary / "tensors"
    tensors_root.mkdir()
    logger = setup_logger(temporary / "run.log")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    logger.info(
        "TGB TGN mechanism export start: mode=%s device=%s",
        args.mode,
        device,
    )

    official_source = (
        repository / "examples" / "linkproppred" / "tgbl-wiki" / "tgn.py"
    )
    if sha256_file(official_source) != EXPECTED_TGN_SHA256:
        raise RuntimeError("Official TGN source hash mismatch")
    module_hashes: dict[str, str] = {}
    for name, expected in EXPECTED_MODULE_SHA256.items():
        path = repository / "modules" / name
        observed = sha256_file(path)
        module_hashes[name] = observed
        if observed != expected:
            raise RuntimeError(f"Official module hash mismatch: {name}")

    checkpoint_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if checkpoint_metadata.get("status") != (
        "FROZEN_TGB_TGN_DEVELOPMENT_ONLY_NO_TEST_READ"
    ):
        raise RuntimeError("Checkpoint metadata is not development-only frozen")
    if checkpoint_metadata.get("checkpoint_sha256") != sha256_file(checkpoint_path):
        raise RuntimeError("Checkpoint SHA256 does not match frozen metadata")
    if checkpoint_metadata.get("official_source_sha256") != EXPECTED_TGN_SHA256:
        raise RuntimeError("Checkpoint was not trained from the frozen source")

    sys.path.insert(0, str(repository))
    import tgb.linkproppred.dataset_pyg as dataset_pyg
    from modules.decoder import LinkPredictor
    from modules.emb_module import GraphAttentionEmbedding
    from modules.memory_module import TGNMemory
    from modules.msg_func import IdentityMessage
    from modules.neighbor_loader import LastNeighborLoader
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
    from torch_geometric.loader import TemporalDataLoader

    tgb_package_root = Path(dataset_pyg.__file__).resolve().parents[1]
    loader_root = os.path.relpath(dataset_root, tgb_package_root)
    dataset = PyGLinkPropPredDataset(
        name="tgbl-wiki", root=loader_root, download=False
    )
    train_mask = dataset.train_mask
    validation_mask = dataset.val_mask
    full_data = dataset.get_TemporalData()
    development_mask = train_mask | validation_mask
    development = full_data[development_mask].to(device)
    del full_data
    train_rows = int(train_mask.sum())
    validation_rows = int(validation_mask.sum())
    if train_rows != 110232 or validation_rows != 23621:
        raise RuntimeError(
            f"Unexpected split rows: train={train_rows}, val={validation_rows}"
        )
    train_data = development[:train_rows]
    validation_data = development[train_rows:train_rows + validation_rows]

    config = checkpoint_metadata["configuration"]
    capacity = int(checkpoint_metadata["development_node_capacity"])
    if capacity != 9227:
        raise RuntimeError(f"Unexpected frozen node capacity: {capacity}")
    batch_size = int(
        args.batch_size
        if args.batch_size is not None
        else config["batch_size"]
    )
    memory_dimension = int(config["memory_dimension"])
    time_dimension = int(config["time_dimension"])
    embedding_dimension = int(config["embedding_dimension"])
    neighbors = int(config["neighbors"])
    message_dimension = int(development.msg.size(-1))

    memory = TGNMemory(
        capacity,
        message_dimension,
        memory_dimension,
        time_dimension,
        message_module=IdentityMessage(
            message_dimension, memory_dimension, time_dimension
        ),
        aggregator_module=LastAggregator(),
    ).to(device)
    gnn = GraphAttentionEmbedding(
        in_channels=memory_dimension,
        out_channels=embedding_dimension,
        msg_dim=message_dimension,
        time_enc=memory.time_enc,
    ).to(device)
    link_pred = LinkPredictor(in_channels=embedding_dimension).to(device)
    model = {"memory": memory, "gnn": gnn, "link_pred": link_pred}
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    if set(checkpoint) != set(model):
        raise RuntimeError(
            f"Checkpoint components {sorted(checkpoint)} != {sorted(model)}"
        )
    for name, component in model.items():
        component.load_state_dict(checkpoint[name], strict=True)
        component.eval()
        for parameter in component.parameters():
            parameter.requires_grad_(False)
    memory.reset_state()
    neighbor_loader = LastNeighborLoader(
        capacity, size=neighbors, device=device
    )

    if not native_aggregator_self_test():
        raise RuntimeError("Native LastAggregator self-test failed")
    logger.info(
        "Frozen runtime loaded: capacity=%d mem=%d emb=%d msg=%d batch=%d",
        capacity,
        memory_dimension,
        embedding_dimension,
        message_dimension,
        batch_size,
    )

    stride = 2 if args.mode == "smoke" else args.anchor_stride_batches
    maximum_anchors = 4 if args.mode == "smoke" else args.maximum_anchors
    rows: list[dict[str, Any]] = []
    previous: Anchor | None = None
    anchor_count = 0
    event_offset = 0
    attention_reconstruction_errors: list[float] = []

    loaders = (
        (
            "adapter_fit",
            TemporalDataLoader(train_data, batch_size=batch_size),
        ),
        (
            "adapter_validation",
            TemporalDataLoader(validation_data, batch_size=batch_size),
        ),
    )
    stop = False
    for role, loader in loaders:
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            should_anchor = batch_index % stride == 0
            if should_anchor:
                query_nodes = torch.cat([batch.src, batch.dst]).unique()
                node_ids, edge_index, edge_ids = neighbor_loader(query_nodes)
                local_lookup = torch.full(
                    (capacity,), -1, dtype=torch.long, device=device
                )
                local_lookup[node_ids] = torch.arange(
                    node_ids.numel(), device=device
                )
                src_local = local_lookup[batch.src]
                dst_local = local_lookup[batch.dst]
                if int(src_local.min()) < 0 or int(dst_local.min()) < 0:
                    raise RuntimeError("Query node absent from local neighborhood")

                current_memory, current_last_update = memory(node_ids)
                edge_t = development.t[edge_ids]
                edge_msg = development.msg[edge_ids]
                with torch.no_grad():
                    current_route = exact_gnn_route(
                        gnn,
                        current_memory,
                        current_last_update,
                        edge_index,
                        edge_t,
                        edge_msg,
                    )
                    attention_route, attention_edges, mean_alpha, _ = (
                        edge_attention_route(
                            gnn,
                            current_memory,
                            current_last_update,
                            edge_index,
                            edge_t,
                            edge_msg,
                        )
                    )
                    attention_error = float(
                        (attention_route - current_route)
                        .abs()
                        .max()
                        .detach()
                        .cpu()
                    )
                    attention_reconstruction_errors.append(attention_error)
                    logits = link_pred(
                        current_route[src_local], current_route[dst_local]
                    )
                    probability = torch.sigmoid(logits).reshape(-1)
                    confidence = (2.0 * probability - 1.0).abs()
                    graph_effect = identity_graph_counterfactual(
                        gnn,
                        current_memory,
                        current_last_update,
                        current_route,
                        message_dimension,
                    )
                    permutation_state_error, permutation_prediction_error = (
                        permutation_audit(
                            gnn,
                            link_pred,
                            current_memory,
                            current_last_update,
                            edge_index,
                            edge_t,
                            edge_msg,
                            current_route,
                            src_local,
                            dst_local,
                            logits,
                            args.seed + anchor_count,
                        )
                    )

                current_anchor = Anchor(
                    role=role,
                    event_index=event_offset,
                    timestamp=int(batch.t.min().detach().cpu()),
                    node_ids=node_ids.detach().clone(),
                    memory=current_memory.detach().clone(),
                    last_update=current_last_update.detach().clone(),
                    route=current_route.detach().clone(),
                    operator_src=attention_edges[0].detach().clone(),
                    operator_dst=attention_edges[1].detach().clone(),
                    operator_weight=mean_alpha.detach().clone(),
                )
                if previous is not None:
                    quantities = mechanism_quantities(
                        previous,
                        current_anchor.node_ids,
                        current_anchor.memory,
                        current_anchor.last_update,
                        edge_index,
                        edge_t,
                        edge_msg,
                        current_anchor.route,
                        gnn,
                        capacity,
                    )
                    row_id = len(rows)
                    tensor_relative = Path("tensors") / f"row_{row_id:05d}.npz"
                    tensor_path = temporary / tensor_relative
                    np.savez_compressed(
                        tensor_path,
                        global_node_ids_prev=tensor_numpy(
                            previous.node_ids, np.int64
                        ),
                        global_node_ids_current=tensor_numpy(
                            current_anchor.node_ids, np.int64
                        ),
                        memory_prev=tensor_numpy(previous.memory, np.float32),
                        memory_current=tensor_numpy(
                            current_anchor.memory, np.float32
                        ),
                        memory_transported=tensor_numpy(
                            quantities["memory_transported"], np.float32
                        ),
                        transport_src=tensor_numpy(
                            quantities["transport_src"], np.int64
                        ),
                        transport_dst=tensor_numpy(
                            quantities["transport_dst"], np.int64
                        ),
                        transport_weight=np.ones(
                            int(quantities["surviving_nodes"]),
                            dtype=np.float32,
                        ),
                        operator_prev_src=tensor_numpy(
                            previous.operator_src, np.int64
                        ),
                        operator_prev_dst=tensor_numpy(
                            previous.operator_dst, np.int64
                        ),
                        operator_prev_weight=tensor_numpy(
                            previous.operator_weight, np.float32
                        ),
                        operator_current_src=tensor_numpy(
                            quantities["operator_src"], np.int64
                        ),
                        operator_current_dst=tensor_numpy(
                            quantities["operator_dst"], np.int64
                        ),
                        operator_current_weight=tensor_numpy(
                            quantities["operator_weight"], np.float32
                        ),
                        old_route=tensor_numpy(
                            quantities["old_route"], np.float32
                        ),
                        new_route=tensor_numpy(
                            quantities["new_route"], np.float32
                        ),
                        omega_prior=tensor_numpy(
                            quantities["omega"], np.float32
                        ),
                        task_pullback=tensor_numpy(
                            quantities["pullback"], np.float32
                        ),
                        defect_hidden_alignment_target=tensor_numpy(
                            quantities["hidden_update"], np.float32
                        ),
                        nonlinearity_jvp=tensor_numpy(
                            quantities["jvp"], np.float32
                        ),
                        nonlinearity_residual=tensor_numpy(
                            quantities["nonlinear_residual"], np.float32
                        ),
                        native_prediction=tensor_numpy(
                            probability, np.float32
                        ),
                        native_confidence=tensor_numpy(
                            confidence, np.float32
                        ),
                    )
                    omega_norm = float(quantities["omega"].norm().cpu())
                    pullback_norm = float(
                        quantities["pullback"].norm().cpu()
                    )
                    hidden_update_norm = float(
                        quantities["hidden_update"].norm().cpu()
                    )
                    nonlinear_residual_norm = float(
                        quantities["nonlinear_residual"].norm().cpu()
                    )
                    row = {
                        "row_id": row_id,
                        "role": role,
                        "dataset_name": "tgbl-wiki",
                        "event_index": event_offset,
                        "timestamp": current_anchor.timestamp,
                        "src_node_id": int(batch.src[0].detach().cpu()),
                        "dst_node_id": int(batch.dst[0].detach().cpu()),
                        "model_name": "frozen_official_TGN",
                        "operator_type": (
                            "state_conditioned_TransformerConv_attention_map"
                        ),
                        "state_type": "pre_event_TGN_node_memory",
                        "transport_type": (
                            "rectangular_partial_identity_active_node_birth_death"
                        ),
                        "tensor_file": str(tensor_relative),
                        "previous_nodes": int(previous.node_ids.numel()),
                        "current_nodes": int(current_anchor.node_ids.numel()),
                        "surviving_nodes": int(quantities["surviving_nodes"]),
                        "born_nodes": int(quantities["born_nodes"]),
                        "dead_nodes": int(quantities["dead_nodes"]),
                        "operator_prev_nnz": int(
                            previous.operator_weight.numel()
                        ),
                        "operator_current_nnz": int(
                            quantities["operator_weight"].numel()
                        ),
                        "omega_fro": omega_norm,
                        "task_pullback_fro": pullback_norm,
                        "hidden_update_fro": hidden_update_norm,
                        "nonlinearity_residual_fro": nonlinear_residual_norm,
                        "nonlinearity_residual_relative": (
                            nonlinear_residual_norm
                            / (float(current_anchor.route.norm().cpu()) + EPS)
                        ),
                        "graph_cf_hidden_effect": graph_effect,
                        "permutation_state_error": permutation_state_error,
                        "permutation_prediction_error": (
                            permutation_prediction_error
                        ),
                        "attention_reconstruction_error": attention_error,
                        "native_prediction_mean": float(
                            probability.mean().cpu()
                        ),
                        "native_confidence_mean": float(
                            confidence.mean().cpu()
                        ),
                        "future_fixed_inference_loss": "",
                    }
                    rows.append(row)
                    logger.info(
                        "Export row=%d role=%s nodes=%d survive=%d "
                        "omega=%.6g z=%.6g graph_cf=%.6g",
                        row_id,
                        role,
                        current_anchor.node_ids.numel(),
                        quantities["surviving_nodes"],
                        omega_norm,
                        pullback_norm,
                        graph_effect,
                    )
                previous = current_anchor
                anchor_count += 1
                if anchor_count >= maximum_anchors:
                    stop = True

            with torch.no_grad():
                memory.update_state(
                    batch.src, batch.dst, batch.t, batch.msg
                )
                neighbor_loader.insert(batch.src, batch.dst)
            event_offset += int(batch.num_events)
            if stop:
                break
        if stop:
            break

    if not rows:
        raise RuntimeError("No mechanism rows were exported")
    write_csv(temporary / "mechanism_rows.csv", rows)

    omega_values = [float(row["omega_fro"]) for row in rows]
    pullback_values = [float(row["task_pullback_fro"]) for row in rows]
    hidden_values = [float(row["hidden_update_fro"]) for row in rows]
    graph_values = [float(row["graph_cf_hidden_effect"]) for row in rows]
    permutation_state_values = [
        float(row["permutation_state_error"]) for row in rows
    ]
    permutation_prediction_values = [
        float(row["permutation_prediction_error"]) for row in rows
    ]
    role_counts: dict[str, int] = {}
    for row in rows:
        role_counts[row["role"]] = role_counts.get(row["role"], 0) + 1
    technical_checks = {
        "official_source_hashes_match": True,
        "checkpoint_hash_matches_frozen_metadata": True,
        "native_aggregator_self_test": True,
        "train_rows_expected": train_rows == 110232,
        "validation_rows_expected": validation_rows == 23621,
        "attention_route_reproduces_frozen_gnn": (
            max(attention_reconstruction_errors) <= 1e-6
        ),
        "permutation_state_equivariance": (
            max(permutation_state_values) <= 1e-5
        ),
        "permutation_prediction_invariance": (
            max(permutation_prediction_values) <= 1e-5
        ),
        "rectangular_transport_present": any(
            int(row["born_nodes"]) > 0 or int(row["dead_nodes"]) > 0
            for row in rows
        ),
        "nonzero_route_defect_present": (
            float(np.mean(np.asarray(omega_values) > 1e-10)) >= 0.5
        ),
        "material_graph_counterfactual_effect": (
            float(np.median(graph_values)) >= 1e-4
        ),
        "no_future_failure_endpoint_exported": all(
            row["future_fixed_inference_loss"] == "" for row in rows
        ),
    }
    alignment = {
        "omega_to_task_pullback_spearman": spearman(
            omega_values, pullback_values
        ),
        "omega_to_hidden_update_spearman": spearman(
            omega_values, hidden_values
        ),
        "task_pullback_to_hidden_update_spearman": spearman(
            pullback_values, hidden_values
        ),
    }
    if args.mode == "smoke":
        passed = all(technical_checks.values())
        decision = (
            "SMOKE_EXPORT_PASS_RUN_FULL"
            if passed
            else "SMOKE_EXPORT_BLOCKED"
        )
    else:
        alignment_gate = (
            np.isfinite(alignment["omega_to_hidden_update_spearman"])
            and alignment["omega_to_hidden_update_spearman"] >= 0.05
            and np.isfinite(
                alignment["task_pullback_to_hidden_update_spearman"]
            )
            and alignment[
                "task_pullback_to_hidden_update_spearman"
            ] >= 0.05
        )
        validation_rows_exported = role_counts.get("adapter_validation", 0)
        technical_checks["validation_mechanism_rows_available"] = (
            validation_rows_exported >= 5
        )
        technical_checks["defect_hidden_alignment_gate"] = bool(
            alignment_gate
        )
        passed = all(technical_checks.values())
        decision = (
            "GO_TGB_DEVELOPMENT_RISK_EVALUATION"
            if passed
            else "BOUNDARY_TGB_MECHANISM_GATE_NOT_PASSED"
        )

    tensor_manifest = {
        "created_utc": utc_now(),
        "tensor_names": list(TENSOR_NAMES),
        "storage": "one compressed NPZ per mechanism row",
        "row_file_column": "tensor_file",
        "rows": len(rows),
        "operator_semantics": (
            "TransformerConv-returned state-conditioned mean-head attention "
            "is exported sparsely for audit. Exact old/new route tensors are "
            "the authoritative nonlinear mechanism objects."
        ),
        "task_pullback_semantics": (
            "Autograd VJP of one-half squared exact nonlinear route defect "
            "with respect to transported pre-event TGN memory; Pi is the "
            "identity embedding geometry and nu equals one."
        ),
    }
    (temporary / "tensor_manifest.json").write_text(
        json.dumps(tensor_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "created_utc": utc_now(),
        "scope": (
            "Frozen TGB TGN development-only mechanism export; train and "
            "validation positive events only; no protected negative samples "
            "or protected performance queried."
        ),
        "decision": decision,
        "mode": args.mode,
        "dataset": "tgbl-wiki",
        "rows": len(rows),
        "anchors": anchor_count,
        "role_counts": role_counts,
        "device": str(device),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "official_tgn_sha256": sha256_file(official_source),
        "official_module_sha256": module_hashes,
        "model_contract": {
            "node_capacity": capacity,
            "memory_dimension": memory_dimension,
            "embedding_dimension": embedding_dimension,
            "time_dimension": time_dimension,
            "message_dimension": message_dimension,
            "neighbors": neighbors,
            "operator": (
                "exact frozen TransformerConv nonlinear route plus returned "
                "state-conditioned attention weights"
            ),
            "state": "pre-event TGN node memory",
            "transport": (
                "rectangular partial identity between consecutive active "
                "global-node sets"
            ),
            "task_geometry": "identity on route-embedding space",
            "compatibility_weight_nu": 1.0,
        },
        "alignment": alignment,
        "statistics": {
            "omega_median": float(np.median(omega_values)),
            "task_pullback_median": float(np.median(pullback_values)),
            "hidden_update_median": float(np.median(hidden_values)),
            "graph_counterfactual_effect_median": float(
                np.median(graph_values)
            ),
            "permutation_state_error_max": max(permutation_state_values),
            "permutation_prediction_error_max": max(
                permutation_prediction_values
            ),
            "attention_reconstruction_error_max": max(
                attention_reconstruction_errors
            ),
            "nonlinearity_residual_relative_median": float(
                np.median(
                    [
                        float(row["nonlinearity_residual_relative"])
                        for row in rows
                    ]
                )
            ),
        },
        "hard_checks": technical_checks,
        "claim_boundary": (
            "This establishes or rejects mechanism alignment only. It is not "
            "a test result, a natural-risk improvement claim, or a deployment "
            "certificate. Attention weights alone are not labeled as the "
            "complete nonlinear TGN operator."
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "passed": passed,
    }
    (temporary / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status = [
        "# TGB TGN ROUTECERT mechanism export v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Mode: {args.mode}",
        f"- Exported rows: {len(rows)}",
        f"- Role counts: {role_counts}",
        f"- Median graph counterfactual effect: "
        f"{summary['statistics']['graph_counterfactual_effect_median']:.12g}",
        f"- Omega-to-hidden Spearman: "
        f"{alignment['omega_to_hidden_update_spearman']:.12g}",
        f"- Pullback-to-hidden Spearman: "
        f"{alignment['task_pullback_to_hidden_update_spearman']:.12g}",
        f"- Maximum permutation state error: "
        f"{summary['statistics']['permutation_state_error_max']:.12g}",
        f"- Maximum permutation prediction error: "
        f"{summary['statistics']['permutation_prediction_error_max']:.12g}",
        "",
        "No protected negative samples or protected performance were queried.",
        "This is a mechanism gate, not a final empirical claim.",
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
                "exporter": sha256_file(Path(__file__).resolve()),
                "checkpoint": sha256_file(checkpoint_path),
                "checkpoint_metadata": sha256_file(metadata_path),
                "official_tgn": sha256_file(official_source),
                **{f"module/{key}": value for key, value in module_hashes.items()},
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
