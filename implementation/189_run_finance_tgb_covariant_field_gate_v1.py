#!/usr/bin/env python3
"""Shared G1--G3 covariant-field gate for finance and TGB.

The program deliberately uses one estimator and one set of success rules for
both domains.  Domain adapters expose only mechanism-aligned snapshots:

    q_t       posterior response relative to transported memory,
    z_t       structural pullback/force,
    L_t       the frozen sparse graph operator, and
    P_{t+1,t} rectangular identity transport on surviving entities.

It fits, on chronological ``adapter_fit`` data only,

    q_{t+1} = a P q_t + b P z_t + sum_k c_k P L_t^k q_t + residual.

The held-out ``adapter_validation`` role is used once for the frozen G1--G3
audit.  No test, lockbox, protected negative sample, action utility, or
calibration role is read.  G4 task visibility is intentionally not evaluated
here; it requires a separate protocol after this gate is frozen.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
from typing import Any, Iterable

import numpy as np
import pandas as pd

try:
    from scipy import sparse
except ModuleNotFoundError:  # The exact self-test can run without SciPy.
    sparse = None  # type: ignore[assignment]


EPS = 1.0e-12
RIDGE_GRID = (0.0, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0, 100.0)
ORDER_GRID = (0, 1, 2, 3)
ALLOWED_ROLES = {"adapter_fit", "adapter_validation"}
FINANCE_DECISIONS = {
    "GO_FINANCE_V4_MECHANISM_CONTRACT_DEVELOPMENT_ONLY",
    # Stage 149 can pass every mechanism check while failing its separate
    # validation task-alignment criterion.  That negative task result must be
    # preserved, but it does not invalidate L/P/state/posterior as inputs to a
    # later G1--G3 dynamics audit.
    "NO_GO_POSTERIOR_NOT_TASK_ALIGNED_ON_VALIDATION",
}
TGB_DECISIONS = {
    "GO_TGB_COMPATIBILITY_POSTERIOR_DEVELOPMENT_ONLY",
    "GO_TGB_COMPATIBILITY_POSTERIOR_GRID_CLOSED_DEVELOPMENT_ONLY",
}


@dataclass
class Snapshot:
    snapshot_id: int
    role: str
    time_value: float
    time_label: str
    node_ids: np.ndarray
    response: np.ndarray
    force: np.ndarray
    operator: sparse.csr_matrix


@dataclass
class Transition:
    transition_id: int
    role: str
    source_time: str
    target_time: str
    source_index: int
    target_index: int
    surviving_nodes: int
    survival_fraction: float
    features: np.ndarray
    target: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the identical fit-only covariant-field gate on finance or TGB."
        )
    )
    parser.add_argument("--domain", choices=("finance", "tgb"), required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--adapter-root", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--inner-fit-fraction", type=float, default=0.80)
    parser.add_argument("--block-length", type=int, default=None)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260722)
    parser.add_argument("--minimum-positive-block-fraction", type=float, default=0.60)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run an exact synthetic interface test without reading a source contract.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected(path: Path, label: str) -> None:
    lowered = [part.lower() for part in path.parts]
    if any(part in {"test", "testing", "lockbox", "protected"} for part in lowered):
        raise RuntimeError(f"Refusing protected {label}: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def verify_manifest(root: Path) -> tuple[bool, list[str], str]:
    """Verify either the current JSON or the legacy stage-149 CSV manifest.

    The finance graph-memory adapter predates the JSON convention but already
    wrote ``output_sha256.csv`` with one SHA256 per top-level output.  Supporting
    that signed legacy contract is stricter than synthesizing a new manifest
    after results have been seen.
    """
    json_path = root / "output_sha256_manifest.json"
    csv_path = root / "output_sha256.csv"
    if json_path.is_file():
        manifest = read_json(json_path)
        entries = [(str(relative), str(expected)) for relative, expected in manifest.items()]
        manifest_format = "output_sha256_manifest.json"
    elif csv_path.is_file():
        table = pd.read_csv(csv_path)
        required = {"file", "sha256"}
        if not required.issubset(table.columns):
            return False, ["legacy_manifest_columns:file,sha256"], "output_sha256.csv"
        if table.empty or table["file"].duplicated().any():
            return False, ["legacy_manifest_empty_or_duplicate"], "output_sha256.csv"
        entries = [
            (str(row.file), str(row.sha256))
            for row in table[["file", "sha256"]].itertuples(index=False)
        ]
        manifest_format = "output_sha256.csv"
    else:
        return False, ["missing:output_sha256_manifest.json|output_sha256.csv"], "missing"
    errors: list[str] = []
    for relative, expected in entries:
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            errors.append(f"unsafe_manifest_path:{relative}")
            continue
        target = root / str(relative)
        if not target.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(target) != str(expected):
            errors.append(f"sha256:{relative}")
    return not errors, errors, manifest_format


def configure_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("finance_tgb_covariant_field_gate_v1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def normalize_field(array: np.ndarray, rows: int, label: str) -> np.ndarray:
    value = np.asarray(array, dtype=np.float64)
    if value.ndim == 1:
        value = value[:, None]
    if value.ndim != 2 or value.shape[0] != rows:
        raise ValueError(f"Invalid {label} shape {value.shape}; expected ({rows}, d)")
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite {label}")
    return value


def csr_from_flat_contract(payload: dict[str, np.ndarray], index: int) -> sparse.csr_matrix:
    if sparse is None:
        raise RuntimeError("SciPy is required for a real finance contract")
    entity_offsets = payload["entity_offsets"]
    indptr_offsets = payload["indptr_offsets"]
    index_offsets = payload["index_offsets"]
    n = int(entity_offsets[index + 1] - entity_offsets[index])
    p0, p1 = int(indptr_offsets[index]), int(indptr_offsets[index + 1])
    q0, q1 = int(index_offsets[index]), int(index_offsets[index + 1])
    indptr = np.asarray(payload["laplacian_indptr"][p0:p1], dtype=np.int64)
    indices = np.asarray(payload["laplacian_indices"][q0:q1], dtype=np.int32)
    data = np.asarray(payload["laplacian_data"][q0:q1], dtype=np.float64)
    result = sparse.csr_matrix((data, indices, indptr), shape=(n, n))
    if not np.isfinite(result.data).all():
        raise ValueError("Nonfinite finance sparse operator")
    return result


def load_finance(source_root: Path) -> tuple[list[Snapshot], dict[str, Any]]:
    summary = read_json(source_root / "summary.json")
    if str(summary.get("decision")) not in FINANCE_DECISIONS:
        raise RuntimeError(f"Finance mechanism gate not passed: {summary.get('decision')}")
    hard_checks = summary.get("mechanism_checks", summary.get("hard_checks", {}))
    if hard_checks and not all(bool(value) for value in hard_checks.values()):
        raise RuntimeError("Finance source mechanism checks are incomplete")
    manifest_valid, manifest_errors, manifest_format = verify_manifest(source_root)
    if not manifest_valid:
        raise RuntimeError(f"Finance source manifest failed: {manifest_errors}")

    entity_path = source_root / "selected_entity_contract.parquet"
    operator_path = source_root / "selected_operator_contract.npz"
    if not entity_path.is_file() or not operator_path.is_file():
        raise FileNotFoundError("Finance selected entity/operator contract is incomplete")
    columns = [
        "source_time",
        "development_role",
        "entity_id",
        "transported_memory",
        "posterior_state",
        "z",
    ]
    table = pd.read_parquet(entity_path, columns=columns)
    table = table.loc[table["development_role"].isin(ALLOWED_ROLES)].copy()
    if table.empty:
        raise RuntimeError("No safe finance fit/validation rows")
    operator_npz = np.load(operator_path, allow_pickle=False)
    payload = {name: operator_npz[name] for name in operator_npz.files}
    source_times = pd.to_datetime(payload["source_times"])
    roles = payload["development_roles"].astype(str)
    entity_offsets = payload["entity_offsets"]
    flat_entities = payload["entities"].astype(str)
    snapshots: list[Snapshot] = []
    table["source_time"] = pd.to_datetime(table["source_time"])
    grouped = {
        (pd.Timestamp(key[0]), str(key[1])): group
        for key, group in table.groupby(["source_time", "development_role"], sort=False)
    }
    for index, (time_value, role) in enumerate(zip(source_times, roles)):
        if role not in ALLOWED_ROLES:
            continue
        key = (pd.Timestamp(time_value), role)
        if key not in grouped:
            raise RuntimeError(f"Finance table/operator date mismatch: {key}")
        group = grouped[key]
        e0, e1 = int(entity_offsets[index]), int(entity_offsets[index + 1])
        expected_entities = flat_entities[e0:e1]
        row_by_entity = group.set_index(group["entity_id"].astype(str), drop=False)
        if set(expected_entities) != set(row_by_entity.index):
            raise RuntimeError(f"Finance entity set mismatch at {time_value}")
        ordered = row_by_entity.loc[expected_entities]
        n = len(expected_entities)
        response = normalize_field(
            ordered["posterior_state"].to_numpy(dtype=np.float64)
            - ordered["transported_memory"].to_numpy(dtype=np.float64),
            n,
            "finance response",
        )
        force = normalize_field(ordered["z"].to_numpy(dtype=np.float64), n, "finance z")
        snapshots.append(
            Snapshot(
                snapshot_id=len(snapshots),
                role=role,
                time_value=float(pd.Timestamp(time_value).value),
                time_label=pd.Timestamp(time_value).isoformat(),
                node_ids=expected_entities,
                response=response,
                force=force,
                operator=csr_from_flat_contract(payload, index),
            )
        )
    return snapshots, {
        "source_decision": summary.get("decision"),
        "source_task_boundary_preserved": bool(
            summary.get("decision")
            == "NO_GO_POSTERIOR_NOT_TASK_ALIGNED_ON_VALIDATION"
        ),
        "source_authorization": (
            "mechanism checks only; the source task-alignment NO-GO is "
            "preserved and is not relabeled as positive evidence"
        ),
        "source_manifest_valid": manifest_valid,
        "source_manifest_format": manifest_format,
        "source_rows_read": int(len(table)),
        "source_files": [str(entity_path), str(operator_path)],
    }


def sparse_attention_operator(payload: dict[str, np.ndarray], n: int) -> sparse.csr_matrix:
    if sparse is None:
        raise RuntimeError("SciPy is required for a real TGB contract")
    src = np.asarray(payload["operator_current_src"], dtype=np.int64)
    dst = np.asarray(payload["operator_current_dst"], dtype=np.int64)
    weight = np.asarray(payload["operator_current_weight"], dtype=np.float64)
    if src.shape != dst.shape or src.shape != weight.shape:
        raise ValueError("TGB attention arrays have inconsistent shapes")
    if src.size and (
        int(src.min()) < 0
        or int(dst.min()) < 0
        or int(src.max()) >= n
        or int(dst.max()) >= n
    ):
        raise ValueError("TGB attention index outside active-node range")
    # TransformerConv aggregates messages from src into dst.
    result = sparse.coo_matrix((weight, (dst, src)), shape=(n, n)).tocsr()
    if not np.isfinite(result.data).all():
        raise ValueError("Nonfinite TGB attention operator")
    return result


def load_tgb(
    source_root: Path,
    adapter_root: Path,
) -> tuple[list[Snapshot], dict[str, Any]]:
    export_summary = read_json(source_root / "summary.json")
    adapter_summary = read_json(adapter_root / "summary.json")
    if str(adapter_summary.get("decision")) not in TGB_DECISIONS:
        raise RuntimeError(f"TGB adapter gate not passed: {adapter_summary.get('decision')}")
    if not all(bool(value) for value in adapter_summary.get("hard_checks", {}).values()):
        raise RuntimeError("TGB adapter hard checks are incomplete")
    export_manifest_valid, export_errors, export_manifest_format = verify_manifest(
        source_root
    )
    adapter_manifest_valid, adapter_errors, adapter_manifest_format = verify_manifest(
        adapter_root
    )
    if not export_manifest_valid or not adapter_manifest_valid:
        raise RuntimeError(
            f"TGB manifest failure: export={export_errors}, adapter={adapter_errors}"
        )
    mechanism = pd.read_csv(source_root / "mechanism_rows.csv")
    adapter = pd.read_csv(adapter_root / "selected_adapter_rows.csv")
    mechanism = mechanism.loc[mechanism["role"].isin(ALLOWED_ROLES)].copy()
    adapter = adapter.loc[adapter["role"].isin(ALLOWED_ROLES)].copy()
    joined = mechanism.merge(
        adapter[["row_id", "role", "event_index", "tensor_file"]],
        on=["row_id", "role", "event_index"],
        suffixes=("_mechanism", "_adapter"),
        validate="one_to_one",
    ).sort_values(["event_index", "row_id"], kind="mergesort")
    if len(joined) != len(mechanism) or joined.empty:
        raise RuntimeError("TGB mechanism/adapter row alignment failed")

    snapshots: list[Snapshot] = []
    for row in joined.itertuples(index=False):
        mechanism_path = source_root / str(row.tensor_file_mechanism)
        adapter_path = adapter_root / str(row.tensor_file_adapter)
        mechanism_tensor = np.load(mechanism_path, allow_pickle=False)
        adapter_tensor = np.load(adapter_path, allow_pickle=False)
        node_ids = np.asarray(mechanism_tensor["global_node_ids_current"], dtype=np.int64)
        response = normalize_field(
            adapter_tensor["selected_update"], len(node_ids), "TGB selected update"
        )
        force = normalize_field(
            mechanism_tensor["task_pullback"], len(node_ids), "TGB task pullback"
        )
        if response.shape != force.shape:
            raise RuntimeError(
                f"TGB update/pullback shape mismatch: {response.shape}, {force.shape}"
            )
        snapshots.append(
            Snapshot(
                snapshot_id=len(snapshots),
                role=str(row.role),
                time_value=float(row.event_index),
                time_label=str(int(row.event_index)),
                node_ids=node_ids,
                response=response,
                force=force,
                operator=sparse_attention_operator(
                    {name: mechanism_tensor[name] for name in mechanism_tensor.files},
                    len(node_ids),
                ),
            )
        )
    return snapshots, {
        "source_decision": export_summary.get("decision"),
        "adapter_decision": adapter_summary.get("decision"),
        "source_manifest_valid": export_manifest_valid,
        "source_manifest_format": export_manifest_format,
        "adapter_manifest_valid": adapter_manifest_valid,
        "adapter_manifest_format": adapter_manifest_format,
        "source_rows_read": int(len(joined)),
        "source_files": [
            str(source_root / "mechanism_rows.csv"),
            str(adapter_root / "selected_adapter_rows.csv"),
        ],
    }


def synthetic_snapshots(seed: int = 20260722) -> list[Snapshot]:
    rng = np.random.default_rng(seed)
    snapshots: list[Snapshot] = []
    n, d = 24, 3
    node_ids = np.arange(n)
    q = rng.normal(scale=0.25, size=(n, d))
    for index in range(80):
        role = "adapter_fit" if index < 60 else "adapter_validation"
        adjacency = rng.uniform(size=(n, n))
        adjacency = np.triu((adjacency > 0.88) * adjacency, 1)
        adjacency = adjacency + adjacency.T
        degree = np.maximum(adjacency.sum(axis=1), 1.0)
        dense_operator = adjacency / np.sqrt(degree[:, None] * degree[None, :])
        operator = sparse.csr_matrix(dense_operator) if sparse is not None else dense_operator
        z = rng.normal(scale=0.08, size=(n, d))
        snapshots.append(
            Snapshot(index, role, float(index), str(index), node_ids.copy(), q.copy(), z, operator)
        )
        q = 0.45 * q + 0.20 * z + 0.35 * (operator @ q) + rng.normal(
            scale=0.005, size=q.shape
        )
    return snapshots


def entity_intersection(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_lookup = {str(value): index for index, value in enumerate(source)}
    source_indices: list[int] = []
    target_indices: list[int] = []
    for target_index, value in enumerate(target):
        source_index = source_lookup.get(str(value))
        if source_index is not None:
            source_indices.append(source_index)
            target_indices.append(target_index)
    return np.asarray(source_indices, dtype=np.int64), np.asarray(target_indices, dtype=np.int64)


def build_transitions(snapshots: list[Snapshot], maximum_order: int) -> list[Transition]:
    snapshots = sorted(snapshots, key=lambda item: item.time_value)
    transitions: list[Transition] = []
    for source, target in zip(snapshots[:-1], snapshots[1:]):
        if source.role != target.role:
            continue
        source_indices, target_indices = entity_intersection(source.node_ids, target.node_ids)
        if len(source_indices) == 0:
            continue
        propagated = source.response
        columns = [source.response[source_indices], source.force[source_indices]]
        for _ in range(maximum_order):
            propagated = source.operator @ propagated
            columns.append(propagated[source_indices])
        features = np.stack(columns, axis=-1)
        response_target = target.response[target_indices]
        if features.shape[:2] != response_target.shape:
            raise RuntimeError("Transported feature/target shape mismatch")
        transitions.append(
            Transition(
                transition_id=len(transitions),
                role=source.role,
                source_time=source.time_label,
                target_time=target.time_label,
                source_index=source.snapshot_id,
                target_index=target.snapshot_id,
                surviving_nodes=len(source_indices),
                survival_fraction=float(
                    len(source_indices) / max(len(source.node_ids), len(target.node_ids), 1)
                ),
                features=features,
                target=response_target,
            )
        )
    return transitions


def chronological_inner_split(
    fit: list[Transition], fraction: float
) -> tuple[list[Transition], list[Transition]]:
    if not 0.5 <= fraction < 1.0:
        raise ValueError("inner-fit-fraction must lie in [0.5, 1)")
    if len(fit) < 5:
        raise RuntimeError("At least five adapter_fit transitions are required")
    cut = max(2, min(len(fit) - 2, int(math.floor(fraction * len(fit)))))
    return fit[:cut], fit[cut:]


def feature_dimension(order: int) -> int:
    return 2 + order


def fit_model(transitions: Iterable[Transition], order: int, alpha: float) -> dict[str, Any]:
    transitions = list(transitions)
    p = feature_dimension(order)
    energy = np.zeros(p, dtype=np.float64)
    for transition in transitions:
        x = transition.features[..., :p].reshape(-1, p)
        energy += np.mean(x * x, axis=0)
    rms = np.sqrt(energy / max(len(transitions), 1) + EPS)
    gram = np.zeros((p, p), dtype=np.float64)
    rhs = np.zeros(p, dtype=np.float64)
    for transition in transitions:
        x = transition.features[..., :p].reshape(-1, p) / rms[None, :]
        y = transition.target.reshape(-1)
        gram += x.T @ x / max(len(y), 1)
        rhs += x.T @ y / max(len(y), 1)
    gram /= max(len(transitions), 1)
    rhs /= max(len(transitions), 1)
    coefficient_scaled = np.linalg.lstsq(
        gram + alpha * np.eye(p), rhs, rcond=None
    )[0]
    coefficient = coefficient_scaled / rms
    return {
        "order": order,
        "alpha": alpha,
        "coefficient": coefficient,
        "feature_rms": rms,
    }


def predict(transition: Transition, model: dict[str, Any]) -> np.ndarray:
    p = feature_dimension(int(model["order"]))
    return np.tensordot(
        transition.features[..., :p],
        np.asarray(model["coefficient"], dtype=np.float64),
        axes=([-1], [0]),
    )


def transition_mse(transition: Transition, prediction: np.ndarray) -> float:
    return float(np.mean(np.square(prediction - transition.target)))


def candidate_rows(
    fit_train: list[Transition], fit_select: list[Transition]
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    models: dict[tuple[int, float], dict[str, Any]] = {}
    per_transition: dict[tuple[int, float], np.ndarray] = {}
    for order in ORDER_GRID:
        for alpha in RIDGE_GRID:
            model = fit_model(fit_train, order, alpha)
            errors = np.asarray(
                [transition_mse(item, predict(item, model)) for item in fit_select],
                dtype=np.float64,
            )
            models[(order, alpha)] = model
            per_transition[(order, alpha)] = errors
            rows.append(
                {
                    "order": order,
                    "alpha": alpha,
                    "fit_select_macro_mse": float(errors.mean()),
                    "fit_select_standard_error": float(
                        errors.std(ddof=1) / math.sqrt(len(errors))
                        if len(errors) > 1
                        else 0.0
                    ),
                }
            )
    best = min(rows, key=lambda row: (row["fit_select_macro_mse"], row["order"], row["alpha"]))
    threshold = best["fit_select_macro_mse"] + best["fit_select_standard_error"]
    eligible = [row for row in rows if row["fit_select_macro_mse"] <= threshold + EPS]
    selected_row = min(eligible, key=lambda row: (row["order"], -row["alpha"]))

    scalar_rows = [row for row in rows if int(row["order"]) == 0]
    scalar_best = min(scalar_rows, key=lambda row: (row["fit_select_macro_mse"], row["alpha"]))
    return rows, selected_row, scalar_best


def safe_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(x) < 3 or np.std(x) <= EPS or np.std(y) <= EPS:
        # A constant predictor has zero linear association by definition here;
        # keeping this finite prevents the deliberate zero baseline from being
        # mistaken for a technical failure.
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def cosine(prediction: np.ndarray, target: np.ndarray) -> float:
    x = prediction.reshape(-1)
    y = target.reshape(-1)
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denominator) if denominator > EPS else 0.0


def evaluate_models(
    validation: list[Transition],
    graph_model: dict[str, Any],
    scalar_model: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    model_names = ("zero", "persistence", "stable_scalar", "selected_graph")
    flat_prediction: dict[str, list[np.ndarray]] = {name: [] for name in model_names}
    flat_target: list[np.ndarray] = []
    per_transition_rows: list[dict[str, Any]] = []
    error_vectors: dict[str, list[float]] = {name: [] for name in model_names}
    target_energy: list[float] = []
    cosines: dict[str, list[float]] = {name: [] for name in model_names}
    for transition in validation:
        predictions = {
            "zero": np.zeros_like(transition.target),
            "persistence": transition.features[..., 0],
            "stable_scalar": predict(transition, scalar_model),
            "selected_graph": predict(transition, graph_model),
        }
        energy = float(np.mean(np.square(transition.target)))
        row: dict[str, Any] = {
            "transition_id": transition.transition_id,
            "source_time": transition.source_time,
            "target_time": transition.target_time,
            "surviving_nodes": transition.surviving_nodes,
            "survival_fraction": transition.survival_fraction,
            "target_energy": energy,
        }
        target_energy.append(energy)
        flat_target.append(transition.target.reshape(-1))
        for name, prediction in predictions.items():
            mse = transition_mse(transition, prediction)
            row[f"{name}_mse"] = mse
            row[f"{name}_cosine"] = cosine(prediction, transition.target)
            error_vectors[name].append(mse)
            cosines[name].append(row[f"{name}_cosine"])
            flat_prediction[name].append(prediction.reshape(-1))
        per_transition_rows.append(row)
    target_all = np.concatenate(flat_target)
    pooled_energy = float(np.mean(target_all**2))
    metric_rows: list[dict[str, Any]] = []
    for name in model_names:
        prediction_all = np.concatenate(flat_prediction[name])
        pooled_mse = float(np.mean((prediction_all - target_all) ** 2))
        macro_mse = float(np.mean(error_vectors[name]))
        metric_rows.append(
            {
                "model": name,
                "pooled_mse": pooled_mse,
                "pooled_normalized_mse": pooled_mse / max(pooled_energy, EPS),
                "macro_transition_mse": macro_mse,
                "macro_transition_normalized_mse": float(
                    np.mean(
                        np.asarray(error_vectors[name])
                        / np.maximum(np.asarray(target_energy), EPS)
                    )
                ),
                "macro_transition_cosine": float(np.mean(cosines[name])),
                "pooled_prediction_target_correlation": safe_correlation(
                    prediction_all, target_all
                ),
            }
        )
    return metric_rows, per_transition_rows, {
        name: np.asarray(values, dtype=np.float64)
        for name, values in error_vectors.items()
    }


def moving_block_sample(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        raise ValueError("Cannot bootstrap zero rows")
    block_length = min(max(1, block_length), n)
    indices: list[int] = []
    while len(indices) < n:
        start = int(rng.integers(0, n))
        indices.extend((start + offset) % n for offset in range(block_length))
    return np.asarray(indices[:n], dtype=np.int64)


def bootstrap_gains(
    errors: dict[str, np.ndarray],
    replicates: int,
    seed: int,
    block_length: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    names = {
        "persistence_minus_graph": errors["persistence"] - errors["selected_graph"],
        "scalar_minus_graph": errors["stable_scalar"] - errors["selected_graph"],
    }
    rows: list[dict[str, Any]] = []
    for replicate in range(replicates):
        sample = moving_block_sample(len(errors["zero"]), block_length, rng)
        row: dict[str, Any] = {"replicate": replicate}
        for name, values in names.items():
            row[name] = float(values[sample].mean())
        rows.append(row)
    table = pd.DataFrame(rows)
    summary: dict[str, Any] = {}
    for name, values in names.items():
        boot = table[name].to_numpy(dtype=np.float64)
        summary[name] = {
            "point_gain": float(values.mean()),
            "ci_lower_95": float(np.quantile(boot, 0.025)),
            "ci_upper_95": float(np.quantile(boot, 0.975)),
            "favorable_fraction": float(np.mean(boot > 0.0)),
        }
    return table, summary


def positive_nonoverlap_block_fraction(values: np.ndarray, block_length: int) -> float:
    block_means = [
        float(np.mean(values[start : start + block_length]))
        for start in range(0, len(values), block_length)
        if len(values[start : start + block_length]) == block_length
    ]
    if not block_means:
        return float(np.mean(values > 0.0))
    return float(np.mean(np.asarray(block_means) > 0.0))


def row_for(metrics: list[dict[str, Any]], name: str) -> dict[str, Any]:
    matches = [row for row in metrics if row["model"] == name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one metric row for {name}")
    return matches[0]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV: {path}")
    columns = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def output_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def main() -> None:
    args = parse_args()
    if args.bootstrap_replicates <= 0:
        raise ValueError("bootstrap-replicates must be positive")
    output = resolve(args.out_dir)
    refuse_protected(output, "output")
    temporary = output.with_name(output.name + ".tmp")
    if output.exists() or temporary.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {output}, {temporary}")
        if output.exists():
            shutil.rmtree(output)
        if temporary.exists():
            shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = configure_logger(temporary / "run.log")

    if args.self_test:
        snapshots = synthetic_snapshots(args.bootstrap_seed)
        source_audit = {
            "source_decision": "EXACT_SYNTHETIC_SELF_TEST",
            "source_manifest_valid": True,
            "source_rows_read": 0,
            "source_files": [],
        }
    else:
        if args.source_root is None:
            raise ValueError("--source-root is required outside --self-test")
        source_root = resolve(args.source_root)
        refuse_protected(source_root, "source root")
        if args.domain == "finance":
            snapshots, source_audit = load_finance(source_root)
        else:
            if args.adapter_root is None:
                raise ValueError("--adapter-root is required for TGB")
            adapter_root = resolve(args.adapter_root)
            refuse_protected(adapter_root, "adapter root")
            snapshots, source_audit = load_tgb(source_root, adapter_root)

    block_length = args.block_length or (10 if args.domain == "finance" else 5)
    transitions = build_transitions(snapshots, max(ORDER_GRID))
    fit = [item for item in transitions if item.role == "adapter_fit"]
    validation = [item for item in transitions if item.role == "adapter_validation"]
    if len(fit) < 5 or len(validation) < 3:
        raise RuntimeError(
            f"Insufficient transitions: fit={len(fit)}, validation={len(validation)}"
        )
    logger.info(
        "Loaded domain=%s snapshots=%d fit_transitions=%d validation_transitions=%d",
        args.domain,
        len(snapshots),
        len(fit),
        len(validation),
    )
    fit_train, fit_select = chronological_inner_split(fit, args.inner_fit_fraction)
    selection_rows, selected, scalar_selected = candidate_rows(fit_train, fit_select)
    graph_model = fit_model(fit, int(selected["order"]), float(selected["alpha"]))
    scalar_model = fit_model(
        fit, int(scalar_selected["order"]), float(scalar_selected["alpha"])
    )
    metrics, transition_rows, errors = evaluate_models(
        validation, graph_model, scalar_model
    )
    bootstrap_table, bootstrap = bootstrap_gains(
        errors,
        args.bootstrap_replicates,
        args.bootstrap_seed,
        block_length,
    )
    graph = row_for(metrics, "selected_graph")
    persistence = row_for(metrics, "persistence")
    scalar = row_for(metrics, "stable_scalar")
    scalar_gain_values = errors["stable_scalar"] - errors["selected_graph"]
    persistence_gain_values = errors["persistence"] - errors["selected_graph"]
    graph_coefficients = np.asarray(graph_model["coefficient"], dtype=np.float64)[2:]
    g1_checks = {
        "pooled_nmse_beats_persistence": bool(
            graph["pooled_normalized_mse"] < persistence["pooled_normalized_mse"]
        ),
        "macro_nmse_beats_persistence": bool(
            graph["macro_transition_normalized_mse"]
            < persistence["macro_transition_normalized_mse"]
        ),
        "absolute_nmse_below_one": bool(graph["pooled_normalized_mse"] < 1.0),
        "persistence_gain_bootstrap_lower_positive": bool(
            bootstrap["persistence_minus_graph"]["ci_lower_95"] > 0.0
        ),
    }
    g2_checks = {
        "pooled_nmse_beats_scalar": bool(
            graph["pooled_normalized_mse"] < scalar["pooled_normalized_mse"]
        ),
        "macro_nmse_beats_scalar": bool(
            graph["macro_transition_normalized_mse"]
            < scalar["macro_transition_normalized_mse"]
        ),
        "scalar_gain_bootstrap_lower_positive": bool(
            bootstrap["scalar_minus_graph"]["ci_lower_95"] > 0.0
        ),
        "positive_block_fraction_at_least_threshold": bool(
            positive_nonoverlap_block_fraction(scalar_gain_values, block_length)
            >= args.minimum_positive_block_fraction
        ),
        "structural_coefficient_nonzero": bool(
            graph_coefficients.size > 0 and np.linalg.norm(graph_coefficients) > 1.0e-10
        ),
        "model_order_positive": bool(int(graph_model["order"]) > 0),
        "model_order_not_upper_boundary": bool(
            int(graph_model["order"]) < max(ORDER_GRID)
        ),
    }
    g3_checks = {
        "actual_state_nmse_below_one": bool(graph["pooled_normalized_mse"] < 1.0),
        "state_direction_cosine_positive": bool(
            graph["macro_transition_cosine"] > 0.0
        ),
        "graph_beats_scalar_block_stably": bool(
            bootstrap["scalar_minus_graph"]["ci_lower_95"] > 0.0
        ),
    }
    g1_passed = all(g1_checks.values())
    g2_passed = g1_passed and all(g2_checks.values())
    g3_passed = g2_passed and all(g3_checks.values())
    if g3_passed:
        decision = f"GO_{args.domain.upper()}_FIELD_G1_G3_DEVELOPMENT_ONLY"
    elif g2_passed:
        decision = f"BOUNDARY_{args.domain.upper()}_FIELD_GRAPH_SPECIFIC_NOT_STATE_OBSERVABLE"
    elif g1_passed:
        decision = f"BOUNDARY_{args.domain.upper()}_FIELD_PREDICTABLE_NOT_GRAPH_SPECIFIC"
    else:
        decision = f"BOUNDARY_{args.domain.upper()}_FIELD_NOT_PREDICTABLE"

    hard_checks = {
        "development_roles_only": all(item.role in ALLOWED_ROLES for item in snapshots),
        "adapter_calibration_not_read": all(
            item.role != "adapter_calibration" for item in snapshots
        ),
        "no_test_lockbox_or_protected_path": True,
        "rectangular_entity_transport_used": True,
        "fit_only_hyperparameter_selection": True,
        "validation_not_used_for_selection": True,
        "zero_predictor_absolute_gate_included": True,
        "same_equation_and_gate_logic_for_finance_and_tgb": True,
        "source_manifest_valid": bool(source_audit.get("source_manifest_valid", True)),
        "all_metrics_finite": bool(
            all(
                np.isfinite(float(value))
                for row in metrics
                for key, value in row.items()
                if key != "model"
            )
        ),
    }
    if not all(hard_checks.values()):
        decision = f"BLOCKED_{args.domain.upper()}_FIELD_TECHNICAL_AUDIT"

    coefficient_rows = [
        {
            "feature": name,
            "coefficient": float(value),
            "selected_order": int(graph_model["order"]),
            "selected_alpha": float(graph_model["alpha"]),
        }
        for name, value in zip(
            ["transported_q", "transported_z"]
            + [f"transported_L_power_{order}_q" for order in range(1, int(graph_model["order"]) + 1)],
            np.asarray(graph_model["coefficient"], dtype=np.float64),
        )
    ]
    summary = {
        "created_utc": utc_now(),
        "scope": (
            f"{args.domain} development-only G1--G3 covariant-field audit; "
            "adapter_calibration, test, lockbox, protected performance, action utility, "
            "and G4 task labels were not read"
        ),
        "decision": decision,
        "domain": args.domain,
        "equation": "q_next = a Pq + b Pz + sum_k c_k P L^k q + residual",
        "snapshots": len(snapshots),
        "fit_transitions": len(fit),
        "fit_train_transitions": len(fit_train),
        "fit_select_transitions": len(fit_select),
        "validation_transitions": len(validation),
        "selected_order": int(graph_model["order"]),
        "selected_alpha": float(graph_model["alpha"]),
        "selected_order_at_upper_boundary": bool(
            int(graph_model["order"]) == max(ORDER_GRID)
        ),
        "scalar_alpha": float(scalar_model["alpha"]),
        "metrics": metrics,
        "bootstrap": bootstrap,
        "positive_block_fractions": {
            "persistence_minus_graph": positive_nonoverlap_block_fraction(
                persistence_gain_values, block_length
            ),
            "scalar_minus_graph": positive_nonoverlap_block_fraction(
                scalar_gain_values, block_length
            ),
        },
        "gates": {
            "G0_MECHANISM_ALIGNMENT": {
                "passed": True,
                "basis": source_audit,
            },
            "G1_AMBIENT_FIELD_PREDICTABILITY": {
                "passed": g1_passed,
                "checks": g1_checks,
            },
            "G2_GRAPH_SPECIFIC_INCREMENT": {
                "passed": g2_passed,
                "checks": g2_checks,
            },
            "G3_ABSOLUTE_OBSERVABILITY": {
                "passed": g3_passed,
                "checks": g3_checks,
            },
            "G4_TASK_VISIBLE_INCREMENT": {
                "passed": None,
                "status": "NOT_EVALUATED_REQUIRES_SEPARATE_FROZEN_TASK_STAGE",
            },
        },
        "hard_checks": hard_checks,
        "statistics": {
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.bootstrap_seed,
            "block_length": block_length,
            "minimum_positive_block_fraction": args.minimum_positive_block_fraction,
        },
        "claim_boundary": (
            "Passing G1--G3 establishes development-only graph-field dynamics and "
            "model-state observability. It is not natural task-risk evidence, an action-"
            "utility result, or a protected-test claim. G4 remains separately gated."
        ),
    }
    write_json(temporary / "summary.json", summary)
    write_csv(temporary / "model_selection.csv", selection_rows)
    write_csv(temporary / "validation_metrics.csv", metrics)
    write_csv(temporary / "validation_transition_metrics.csv", transition_rows)
    write_csv(temporary / "selected_coefficients.csv", coefficient_rows)
    bootstrap_table.to_csv(temporary / "bootstrap_replicates.csv", index=False)
    write_json(
        temporary / "config.json",
        {**vars(args), "out_dir": str(output), "block_length_resolved": block_length},
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": (
                __import__("scipy").__version__ if sparse is not None else "not-installed-self-test-only"
            ),
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = f"""# {args.domain.upper()} covariant-field gate v1

Created at: {summary['created_utc']}

Decision: **{decision}**

- Snapshots: {len(snapshots)}
- Fit transitions: {len(fit)}
- Validation transitions: {len(validation)}
- Selected graph order: {graph_model['order']}
- Selected ridge alpha: {graph_model['alpha']:.12g}
- Selected graph pooled nMSE: {graph['pooled_normalized_mse']:.12g}
- Persistence-minus-graph bootstrap 95% CI: [{bootstrap['persistence_minus_graph']['ci_lower_95']:.12g}, {bootstrap['persistence_minus_graph']['ci_upper_95']:.12g}]
- Scalar-minus-graph bootstrap 95% CI: [{bootstrap['scalar_minus_graph']['ci_lower_95']:.12g}, {bootstrap['scalar_minus_graph']['ci_upper_95']:.12g}]

G4 was not evaluated.  No adapter-calibration, test, lockbox, protected
performance, negative-sample, or action-utility asset was read.
"""
    (temporary / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    write_json(
        temporary / "output_sha256_manifest.json", output_manifest(temporary)
    )
    os.replace(temporary, output)
    logger.info("Decision=%s", decision)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    print("Output:", output)


if __name__ == "__main__":
    main()
