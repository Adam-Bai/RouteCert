from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "synthetic" / "routecert_standard_gnn_backends_v1"
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    seed: int = 20260720
    smoke_replicates: int = 8
    full_replicates: int = 160
    nodes: int = 14
    channels: int = 6
    added_nodes: int = 2
    graph_density: float = 0.28
    severities: tuple[float, ...] = (0.05, 0.10, 0.20)
    candidate_directions: int = 12
    appnp_steps: int = 5
    appnp_alpha: float = 0.15
    derivative_step: float = 1e-4
    severe_quantile: float = 0.80
    ridge_alphas: tuple[float, ...] = (0.0, 1e-6, 1e-4, 1e-2, 1.0, 100.0)
    numeric_tolerance: float = 2e-8
    relative_tolerance: float = 2e-7


BACKENDS = ("SGC", "GCN", "APPNP")
RISK_SCORES = (
    "confidence_risk",
    "energy_risk",
    "raw_coordinate_drift",
    "spectral_drift",
    "operator_defect_fro",
    "omega_score",
    "task_pullback_score",
    "structural_routecert",
    "full_transport_certificate",
    "oracle_hidden_transport_error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate ROUTECERT's transported-message-passing layer on frozen "
            "SGC, GCN, and APPNP backends. The suite separates structural OOD "
            "detection from task-visible transport failure."
        )
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--replicates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def configure_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("routecert_standard_gnn_backends_v1")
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


def op_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord=2))


def fro_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord="fro"))


def sigmoid(value: float) -> float:
    clipped = float(np.clip(value, -40.0, 40.0))
    return float(1.0 / (1.0 + math.exp(-clipped)))


def normalized_entropy(probability: float) -> float:
    p = float(np.clip(probability, 1e-12, 1.0 - 1e-12))
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / math.log(2.0))


def random_graph_operator(rng: np.random.Generator, n: int, density: float) -> np.ndarray:
    mask = rng.uniform(size=(n, n)) < density
    weights = rng.uniform(0.10, 1.00, size=(n, n)) * mask
    adjacency = np.triu(weights, k=1)
    adjacency = adjacency + adjacency.T
    adjacency += np.eye(n)
    degree = adjacency.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, EPS))
    operator = inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    return 0.5 * (operator + operator.T)


def random_permutation(rng: np.random.Generator, n: int) -> np.ndarray:
    order = rng.permutation(n)
    return np.eye(n, dtype=np.float64)[order]


def random_direction(rng: np.random.Generator, n: int) -> np.ndarray:
    matrix = rng.normal(size=(n, n))
    matrix = 0.5 * (matrix + matrix.T)
    matrix -= np.eye(n) * np.trace(matrix) / n
    return matrix / max(fro_norm(matrix), EPS)


def bounded_operator(base: np.ndarray, delta: np.ndarray) -> np.ndarray:
    candidate = 0.5 * (base + delta + (base + delta).T)
    norm = op_norm(candidate)
    if norm > 1.0:
        candidate = candidate / norm
    return candidate


def spectral_drift(source: np.ndarray, target: np.ndarray) -> float:
    source_values = np.linalg.eigvalsh(0.5 * (source + source.T))
    target_values = np.linalg.eigvalsh(0.5 * (target + target.T))
    length = max(source_values.size, target_values.size)
    source_padded = np.pad(source_values, (length - source_values.size, 0))
    target_padded = np.pad(target_values, (length - target_values.size, 0))
    return float(np.linalg.norm(source_padded - target_padded) / math.sqrt(length))


def orthogonal_weight(rng: np.random.Generator, channels: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(channels, channels)))
    singular = rng.uniform(0.55, 0.95, size=channels)
    return q @ np.diag(singular) @ q.T


def frozen_backend_parameters(config: Config) -> dict[str, dict[str, Any]]:
    parameters: dict[str, dict[str, Any]] = {}
    for index, backend in enumerate(BACKENDS):
        rng = np.random.default_rng(config.seed + 100_003 * (index + 1))
        head = rng.normal(size=config.channels)
        head /= max(float(np.linalg.norm(head)), EPS)
        if backend == "SGC":
            parameters[backend] = {
                "W1": orthogonal_weight(rng, config.channels),
                "W2": orthogonal_weight(rng, config.channels),
                "head": head,
            }
        elif backend == "GCN":
            parameters[backend] = {
                "W1": orthogonal_weight(rng, config.channels),
                "W2": orthogonal_weight(rng, config.channels),
                "head": head,
            }
        else:
            parameters[backend] = {
                "W0": orthogonal_weight(rng, config.channels),
                "head": head,
                "steps": config.appnp_steps,
                "alpha": config.appnp_alpha,
            }
    return parameters


def backend_contract(config: Config) -> dict[str, Any]:
    parameters = frozen_backend_parameters(config)
    formulas = {
        "SGC": "H1=S X W1; H2=S H1 W2; invariant persistent-node mean readout",
        "GCN": "H1=ReLU(S X W1); H2=S H1 W2; invariant persistent-node mean readout",
        "APPNP": (
            "H0=ReLU(X W0); H[k+1]=(1-alpha) S H[k]+alpha H0; "
            "invariant persistent-node mean readout"
        ),
    }
    payload: dict[str, Any] = {
        "status": "frozen exact NumPy reference implementations",
        "claim_boundary": (
            "These implement the mathematical SGC/GCN/APPNP propagation rules; "
            "they are not framework-throughput or public-dataset benchmark runs."
        ),
        "permutation_invariant_readout": True,
        "rectangular_transport_readout": "mean over persistent nodes identified by P",
        "backends": {},
    }
    for backend in BACKENDS:
        arrays = {
            key: value
            for key, value in parameters[backend].items()
            if isinstance(value, np.ndarray)
        }
        payload["backends"][backend] = {
            "formula": formulas[backend],
            "array_shapes": {key: list(value.shape) for key, value in arrays.items()},
            "array_sha256": {
                key: hashlib.sha256(value.tobytes(order="C")).hexdigest()
                for key, value in arrays.items()
            },
            "operator_norms": {
                key: op_norm(value) if value.ndim == 2 else float(np.linalg.norm(value))
                for key, value in arrays.items()
            },
            "appnp_steps": (
                int(parameters[backend]["steps"]) if backend == "APPNP" else None
            ),
            "appnp_alpha": (
                float(parameters[backend]["alpha"]) if backend == "APPNP" else None
            ),
        }
    return payload


def forward_backend(
    backend: str,
    operator: np.ndarray,
    features: np.ndarray,
    parameters: dict[str, Any],
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    if backend == "SGC":
        h0 = features
        h1 = operator @ h0 @ parameters["W1"]
        h2 = operator @ h1 @ parameters["W2"]
        return h2, [h0, h1], h0
    if backend == "GCN":
        h0 = features
        h1 = np.maximum(operator @ h0 @ parameters["W1"], 0.0)
        h2 = operator @ h1 @ parameters["W2"]
        return h2, [h0, h1], h0
    h0 = np.maximum(features @ parameters["W0"], 0.0)
    history = [h0]
    hidden = h0.copy()
    alpha = float(parameters["alpha"])
    for _ in range(int(parameters["steps"])):
        hidden = (1.0 - alpha) * operator @ hidden + alpha * h0
        history.append(hidden)
    return hidden, history[:-1], h0


def persistent_mask(transport: np.ndarray) -> np.ndarray:
    return np.sum(np.abs(transport), axis=1) > 0.5


def readout(embedding: np.ndarray, head: np.ndarray, mask: np.ndarray) -> float:
    selected = embedding[mask]
    if selected.size == 0:
        raise ValueError("No persistent nodes available for readout")
    return float(np.mean(selected @ head))


def readout_lipschitz(head: np.ndarray, persistent_nodes: int) -> float:
    return float(np.linalg.norm(head) / math.sqrt(max(persistent_nodes, 1)))


def transport_bound(
    backend: str,
    source_operator: np.ndarray,
    target_operator: np.ndarray,
    transport: np.ndarray,
    source_features: np.ndarray,
    target_features: np.ndarray,
    source_history: list[np.ndarray],
    parameters: dict[str, Any],
) -> tuple[float, float, float, list[float]]:
    defect = target_operator @ transport - transport @ source_operator
    forcing_norms: list[float] = []
    target_norm = op_norm(target_operator)
    if backend in ("SGC", "GCN"):
        full_error = fro_norm(target_features - transport @ source_features)
        structural_error = 0.0
        for history, key in zip(source_history, ("W1", "W2")):
            weight = parameters[key]
            forcing = fro_norm(defect @ history @ weight)
            forcing_norms.append(forcing)
            factor = target_norm * op_norm(weight)
            full_error = factor * full_error + forcing
            structural_error = factor * structural_error + forcing
        return structural_error, full_error, float(sum(forcing_norms)), forcing_norms
    source_h0 = source_history[0]
    target_h0 = np.maximum(target_features @ parameters["W0"], 0.0)
    full_error = fro_norm(target_h0 - transport @ source_h0)
    structural_error = 0.0
    initial_error = full_error
    alpha = float(parameters["alpha"])
    for history in source_history:
        forcing = fro_norm(defect @ history)
        forcing_norms.append(forcing)
        full_error = (
            (1.0 - alpha) * (target_norm * full_error + forcing)
            + alpha * initial_error
        )
        structural_error = (1.0 - alpha) * (
            target_norm * structural_error + forcing
        )
    return structural_error, full_error, float(sum(forcing_norms)), forcing_norms


def task_pullback(
    backend: str,
    source_operator: np.ndarray,
    source_features: np.ndarray,
    target_operator: np.ndarray,
    transport: np.ndarray,
    parameters: dict[str, Any],
    derivative_step: float,
) -> float:
    base_operator = transport @ source_operator @ transport.T
    base_features = transport @ source_features
    delta = target_operator - base_operator
    mask = persistent_mask(transport)
    plus, _, _ = forward_backend(
        backend,
        base_operator + derivative_step * delta,
        base_features,
        parameters,
    )
    minus, _, _ = forward_backend(
        backend,
        base_operator - derivative_step * delta,
        base_features,
        parameters,
    )
    plus_value = readout(plus, parameters["head"], mask)
    minus_value = readout(minus, parameters["head"], mask)
    return float(abs(plus_value - minus_value) / (2.0 * derivative_step))


def choose_controlled_directions(
    backend: str,
    source_operator: np.ndarray,
    source_features: np.ndarray,
    parameters: dict[str, Any],
    rng: np.random.Generator,
    config: Config,
) -> tuple[np.ndarray, np.ndarray]:
    candidates: list[tuple[float, np.ndarray]] = []
    identity = np.eye(source_operator.shape[0])
    for _ in range(config.candidate_directions):
        direction = random_direction(rng, source_operator.shape[0])
        target = bounded_operator(source_operator, 0.10 * direction)
        score = task_pullback(
            backend,
            source_operator,
            source_features,
            target,
            identity,
            parameters,
            config.derivative_step,
        )
        actual_direction = target - source_operator
        actual_direction /= max(fro_norm(actual_direction), EPS)
        candidates.append((score, actual_direction))
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], candidates[-1][1]


def node_birth_system(
    source_operator: np.ndarray,
    source_features: np.ndarray,
    severity: float,
    rng: np.random.Generator,
    added_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, channels = source_features.shape
    target_n = n + added_nodes
    transport = np.zeros((target_n, n), dtype=np.float64)
    transport[:n, :] = np.eye(n)
    base = np.zeros((target_n, target_n), dtype=np.float64)
    base[:n, :n] = source_operator
    base[n:, n:] = np.eye(added_nodes) * 0.65
    cross = np.zeros_like(base)
    for new_node in range(n, target_n):
        neighbors = rng.choice(n, size=min(4, n), replace=False)
        weights = rng.uniform(0.25, 1.0, size=neighbors.size)
        cross[new_node, neighbors] = weights
        cross[neighbors, new_node] = weights
    cross /= max(fro_norm(cross), EPS)
    target_operator = bounded_operator(base, severity * cross)
    new_features = rng.normal(size=(added_nodes, channels))
    target_features = np.vstack([source_features, new_features])
    return target_operator, target_features, transport


def episode_role(replicate: int, total_replicates: int) -> str:
    fit_end = max(1, int(math.floor(0.60 * total_replicates)))
    calibration_end = max(
        fit_end + 1,
        int(math.floor(0.80 * total_replicates)),
    )
    calibration_end = min(calibration_end, total_replicates - 1)
    if replicate < fit_end:
        return "fit"
    if replicate < calibration_end:
        return "calibration"
    return "validation"


def build_episode_row(
    *,
    backend: str,
    replicate: int,
    family: str,
    severity: float,
    source_operator: np.ndarray,
    source_features: np.ndarray,
    target_operator: np.ndarray,
    target_features: np.ndarray,
    true_transport: np.ndarray,
    certificate_transport: np.ndarray,
    parameters: dict[str, Any],
    config: Config,
    total_replicates: int,
) -> dict[str, Any]:
    source_embedding, source_history, _ = forward_backend(
        backend, source_operator, source_features, parameters
    )
    target_embedding, _, _ = forward_backend(
        backend, target_operator, target_features, parameters
    )
    true_mask = persistent_mask(true_transport)
    source_mask = np.ones(source_operator.shape[0], dtype=bool)
    source_output = readout(source_embedding, parameters["head"], source_mask)
    target_output = readout(target_embedding, parameters["head"], true_mask)
    output_failure = float(abs(target_output - source_output))
    hidden_transport_error = fro_norm(target_embedding - true_transport @ source_embedding)
    certificate_hidden_error = fro_norm(
        target_embedding - certificate_transport @ source_embedding
    )
    structural_hidden_bound, full_hidden_bound, omega_score, layer_forcings = (
        transport_bound(
            backend,
            source_operator,
            target_operator,
            certificate_transport,
            source_features,
            target_features,
            source_history,
            parameters,
        )
    )
    persistent_nodes = int(persistent_mask(certificate_transport).sum())
    head_factor = readout_lipschitz(parameters["head"], persistent_nodes)
    structural_certificate = head_factor * structural_hidden_bound
    full_certificate = head_factor * full_hidden_bound
    probability = sigmoid(source_output)
    coordinate_drift = (
        fro_norm(target_operator - source_operator)
        if target_operator.shape == source_operator.shape
        else fro_norm(target_operator - true_transport @ source_operator @ true_transport.T)
    )
    aligned_graph_delta = (
        target_operator
        - certificate_transport @ source_operator @ certificate_transport.T
    )
    defect = (
        target_operator @ certificate_transport
        - certificate_transport @ source_operator
    )
    feature_shift = fro_norm(target_features - true_transport @ source_features)
    structural_ood = family in {
        "random_structure",
        "task_null_structure",
        "task_visible_structure",
        "joint_shift",
        "node_birth",
    }
    correspondence_ood = family == "wrong_transport"
    numeric_slack = config.numeric_tolerance + config.relative_tolerance * max(
        full_certificate, output_failure, 1.0
    )
    return {
        "episode_id": (
            f"{backend.lower()}_{replicate:05d}_{family}_{severity:.3f}"
        ),
        "backend": backend,
        "replicate": replicate,
        "role": episode_role(replicate, total_replicates),
        "family": family,
        "severity": severity,
        "source_nodes": source_operator.shape[0],
        "target_nodes": target_operator.shape[0],
        "rectangular_transport": bool(target_operator.shape[0] != source_operator.shape[0]),
        "structural_ood": int(structural_ood),
        "correspondence_ood": int(correspondence_ood),
        "source_output": source_output,
        "target_output": target_output,
        "output_failure": output_failure,
        "confidence_risk": normalized_entropy(probability),
        "energy_risk": float(1.0 / (1.0 + abs(source_output))),
        "raw_coordinate_drift": coordinate_drift,
        "aligned_graph_drift": fro_norm(aligned_graph_delta),
        "spectral_drift": spectral_drift(source_operator, target_operator),
        "operator_defect_fro": fro_norm(defect),
        "feature_shift_fro": feature_shift,
        "omega_score": omega_score,
        "layer_forcing_max": float(max(layer_forcings, default=0.0)),
        "task_pullback_score": task_pullback(
            backend,
            source_operator,
            source_features,
            target_operator,
            certificate_transport,
            parameters,
            config.derivative_step,
        ),
        "structural_routecert": structural_certificate,
        "full_transport_certificate": full_certificate,
        "oracle_hidden_transport_error": hidden_transport_error,
        "certificate_hidden_transport_error": certificate_hidden_error,
        "hidden_bound": full_hidden_bound,
        "output_bound_violation": int(output_failure > full_certificate + numeric_slack),
        "hidden_bound_violation": int(
            certificate_hidden_error > full_hidden_bound + numeric_slack
        ),
    }


def generate_rows(
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> pd.DataFrame:
    parameters = frozen_backend_parameters(config)
    rows: list[dict[str, Any]] = []
    for backend_index, backend in enumerate(BACKENDS):
        for replicate in range(replicates):
            seed = config.seed + 1_000_003 * backend_index + 7_919 * replicate
            rng = np.random.default_rng(seed)
            source_operator = random_graph_operator(
                rng, config.nodes, config.graph_density
            )
            source_features = rng.normal(size=(config.nodes, config.channels))
            source_features += 0.30 * rng.normal(size=(1, config.channels))
            identity = np.eye(config.nodes)
            null_direction, visible_direction = choose_controlled_directions(
                backend,
                source_operator,
                source_features,
                parameters[backend],
                rng,
                config,
            )
            random_shift_direction = random_direction(rng, config.nodes)

            rows.append(
                build_episode_row(
                    backend=backend,
                    replicate=replicate,
                    family="no_shift",
                    severity=0.0,
                    source_operator=source_operator,
                    source_features=source_features,
                    target_operator=source_operator.copy(),
                    target_features=source_features.copy(),
                    true_transport=identity,
                    certificate_transport=identity,
                    parameters=parameters[backend],
                    config=config,
                    total_replicates=replicates,
                )
            )

            permutation = random_permutation(rng, config.nodes)
            legal_operator = permutation @ source_operator @ permutation.T
            legal_features = permutation @ source_features
            rows.append(
                build_episode_row(
                    backend=backend,
                    replicate=replicate,
                    family="legal_permutation",
                    severity=1.0,
                    source_operator=source_operator,
                    source_features=source_features,
                    target_operator=legal_operator,
                    target_features=legal_features,
                    true_transport=permutation,
                    certificate_transport=permutation,
                    parameters=parameters[backend],
                    config=config,
                    total_replicates=replicates,
                )
            )
            rows.append(
                build_episode_row(
                    backend=backend,
                    replicate=replicate,
                    family="wrong_transport",
                    severity=1.0,
                    source_operator=source_operator,
                    source_features=source_features,
                    target_operator=legal_operator,
                    target_features=legal_features,
                    true_transport=permutation,
                    certificate_transport=identity,
                    parameters=parameters[backend],
                    config=config,
                    total_replicates=replicates,
                )
            )

            for severity in config.severities:
                systems: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
                random_target = bounded_operator(
                    source_operator, severity * random_shift_direction
                )
                systems.append(
                    (
                        "random_structure",
                        random_target,
                        source_features.copy(),
                        identity,
                        identity,
                    )
                )
                null_target = bounded_operator(
                    source_operator, severity * null_direction
                )
                systems.append(
                    (
                        "task_null_structure",
                        null_target,
                        source_features.copy(),
                        identity,
                        identity,
                    )
                )
                visible_target = bounded_operator(
                    source_operator, severity * visible_direction
                )
                systems.append(
                    (
                        "task_visible_structure",
                        visible_target,
                        source_features.copy(),
                        identity,
                        identity,
                    )
                )
                feature_noise = rng.normal(size=source_features.shape)
                feature_noise /= max(fro_norm(feature_noise), EPS)
                shifted_features = source_features + severity * math.sqrt(config.nodes) * feature_noise
                systems.append(
                    (
                        "feature_only",
                        source_operator.copy(),
                        shifted_features,
                        identity,
                        identity,
                    )
                )
                joint_features = source_features + severity * math.sqrt(config.nodes) * feature_noise
                systems.append(
                    (
                        "joint_shift",
                        visible_target,
                        joint_features,
                        identity,
                        identity,
                    )
                )
                birth_operator, birth_features, birth_transport = node_birth_system(
                    source_operator,
                    source_features,
                    severity,
                    rng,
                    config.added_nodes,
                )
                systems.append(
                    (
                        "node_birth",
                        birth_operator,
                        birth_features,
                        birth_transport,
                        birth_transport,
                    )
                )
                for family, target_operator, target_features, true_p, cert_p in systems:
                    rows.append(
                        build_episode_row(
                            backend=backend,
                            replicate=replicate,
                            family=family,
                            severity=severity,
                            source_operator=source_operator,
                            source_features=source_features,
                            target_operator=target_operator,
                            target_features=target_features,
                            true_transport=true_p,
                            certificate_transport=cert_p,
                            parameters=parameters[backend],
                            config=config,
                            total_replicates=replicates,
                        )
                    )
            if (replicate + 1) % max(1, replicates // 4) == 0:
                logger.info(
                    "Backend %s: completed %d/%d replicates",
                    backend,
                    replicate + 1,
                    replicates,
                )
    return pd.DataFrame(rows)


def stable_rank(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average").to_numpy(dtype=np.float64)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return float(np.corrcoef(stable_rank(x), stable_rank(y))[0, 1])


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(int)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = stable_rank(scores)
    rank_sum = float(ranks[labels == 1].sum())
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def selective_metrics(target: np.ndarray, score: np.ndarray) -> dict[str, float]:
    order = np.argsort(score, kind="mergesort")
    ordered = target[order]
    cumulative = np.cumsum(ordered) / np.arange(1, ordered.size + 1)
    result = {
        "spearman": spearman(score, target),
        "aurc": float(np.mean(cumulative)),
    }
    for coverage in (0.20, 0.50, 0.80):
        accepted = max(1, int(math.ceil(coverage * ordered.size)))
        result[f"risk_at_{int(coverage * 100)}"] = float(np.mean(ordered[:accepted]))
    return result


def standardize_fit(
    fit: np.ndarray, other: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = fit.mean(axis=0)
    scale = fit.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    return (fit - mean) / scale, (other - mean) / scale, mean, scale


def ridge_fit(features: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    design = np.column_stack([np.ones(features.shape[0]), features])
    gram = design.T @ design
    penalty = np.eye(gram.shape[0]) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.pinv(gram + penalty, rcond=1e-12) @ design.T @ target


def ridge_predict(features: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(features.shape[0]), features])
    return design @ coefficients


def select_ridge_alpha(
    table: pd.DataFrame,
    features: list[str],
    target: str,
    alphas: tuple[float, ...],
) -> float:
    fit = table.sort_values(["replicate", "episode_id"]).reset_index(drop=True)
    split = max(1, int(math.floor(0.80 * len(fit))))
    train = fit.iloc[:split]
    inner_validation = fit.iloc[split:]
    x_train = train[features].to_numpy(dtype=np.float64)
    x_validation = inner_validation[features].to_numpy(dtype=np.float64)
    x_train_std, x_validation_std, _, _ = standardize_fit(x_train, x_validation)
    y_train = train[target].to_numpy(dtype=np.float64)
    y_validation = inner_validation[target].to_numpy(dtype=np.float64)
    candidates = []
    for alpha in alphas:
        coefficients = ridge_fit(x_train_std, y_train, alpha)
        prediction = ridge_predict(x_validation_std, coefficients)
        mse = float(np.mean((prediction - y_validation) ** 2))
        candidates.append((mse, alpha))
    return float(min(candidates, key=lambda item: (item[0], item[1]))[1])


def fit_and_evaluate_models(
    rows: pd.DataFrame, config: Config
) -> pd.DataFrame:
    specifications = {
        "confidence_current": ["confidence_risk", "feature_shift_fro"],
        "confidence_current_routecert": [
            "confidence_risk",
            "feature_shift_fro",
            "task_pullback_score",
            "structural_routecert",
            "full_transport_certificate",
        ],
        "confidence_current_raw_drift": [
            "confidence_risk",
            "feature_shift_fro",
            "raw_coordinate_drift",
        ],
        "confidence_current_raw_drift_routecert": [
            "confidence_risk",
            "feature_shift_fro",
            "raw_coordinate_drift",
            "task_pullback_score",
            "structural_routecert",
            "full_transport_certificate",
        ],
    }
    output: list[dict[str, Any]] = []
    for backend in BACKENDS:
        subset = rows[rows["backend"] == backend].copy()
        fit = subset[subset["role"] == "fit"]
        validation = subset[subset["role"] == "validation"]
        for model_name, features in specifications.items():
            alpha = select_ridge_alpha(
                fit, features, "output_failure", config.ridge_alphas
            )
            x_fit = fit[features].to_numpy(dtype=np.float64)
            x_validation = validation[features].to_numpy(dtype=np.float64)
            x_fit_std, x_validation_std, _, _ = standardize_fit(x_fit, x_validation)
            coefficients = ridge_fit(
                x_fit_std,
                fit["output_failure"].to_numpy(dtype=np.float64),
                alpha,
            )
            prediction = ridge_predict(x_validation_std, coefficients)
            target = validation["output_failure"].to_numpy(dtype=np.float64)
            metrics = selective_metrics(target, prediction)
            output.append(
                {
                    "backend": backend,
                    "model": model_name,
                    "features": ";".join(features),
                    "selected_alpha": alpha,
                    "validation_rows": len(validation),
                    "mse": float(np.mean((prediction - target) ** 2)),
                    **metrics,
                }
            )
    return pd.DataFrame(output)


def score_metrics(rows: pd.DataFrame, config: Config) -> pd.DataFrame:
    output: list[dict[str, Any]] = []
    for backend in BACKENDS:
        subset = rows[rows["backend"] == backend]
        calibration = subset[subset["role"] == "calibration"]
        validation = subset[subset["role"] == "validation"]
        severe_threshold = float(
            calibration["output_failure"].quantile(config.severe_quantile)
        )
        severe = (
            validation["output_failure"].to_numpy(dtype=np.float64)
            > severe_threshold
        ).astype(int)
        structural_labels = validation["structural_ood"].to_numpy(dtype=int)
        target = validation["output_failure"].to_numpy(dtype=np.float64)
        no_shift_calibration = calibration[calibration["family"] == "no_shift"]
        legal_validation = validation[validation["family"] == "legal_permutation"]
        for score in RISK_SCORES:
            values = validation[score].to_numpy(dtype=np.float64)
            metrics = selective_metrics(target, values)
            threshold = float(no_shift_calibration[score].quantile(0.95))
            legal_false_alarm = float(
                np.mean(
                    legal_validation[score].to_numpy(dtype=np.float64)
                    > threshold + config.numeric_tolerance
                )
            )
            output.append(
                {
                    "backend": backend,
                    "score": score,
                    "validation_rows": len(validation),
                    "severe_threshold": severe_threshold,
                    "failure_auc": roc_auc(severe, values),
                    "structural_ood_auc": roc_auc(structural_labels, values),
                    "legal_false_alarm_at_no_shift_q95": legal_false_alarm,
                    **metrics,
                }
            )
    return pd.DataFrame(output)


def paired_model_ladder(model_metrics: pd.DataFrame) -> pd.DataFrame:
    output: list[dict[str, Any]] = []
    pairs = (
        ("confidence_current", "confidence_current_routecert"),
        (
            "confidence_current_raw_drift",
            "confidence_current_raw_drift_routecert",
        ),
    )
    for backend in BACKENDS:
        subset = model_metrics[model_metrics["backend"] == backend].set_index("model")
        for baseline, augmented in pairs:
            output.append(
                {
                    "backend": backend,
                    "baseline": baseline,
                    "augmented": augmented,
                    "mse_gain": float(subset.loc[baseline, "mse"] - subset.loc[augmented, "mse"]),
                    "aurc_gain": float(subset.loc[baseline, "aurc"] - subset.loc[augmented, "aurc"]),
                    "risk50_gain": float(
                        subset.loc[baseline, "risk_at_50"]
                        - subset.loc[augmented, "risk_at_50"]
                    ),
                    "spearman_gain": float(
                        subset.loc[augmented, "spearman"]
                        - subset.loc[baseline, "spearman"]
                    ),
                }
            )
    return pd.DataFrame(output)


def summarize(
    rows: pd.DataFrame,
    metrics: pd.DataFrame,
    model_metrics: pd.DataFrame,
    ladder: pd.DataFrame,
    config: Config,
    mode: str,
    replicates: int,
) -> dict[str, Any]:
    legal = rows[rows["family"] == "legal_permutation"]
    wrong = rows[rows["family"] == "wrong_transport"]
    rectangular = rows[rows["rectangular_transport"]]
    backend_summaries: dict[str, Any] = {}
    for backend in BACKENDS:
        backend_rows = rows[rows["backend"] == backend]
        backend_metrics = metrics[metrics["backend"] == backend].set_index("score")
        backend_ladder = ladder[
            (ladder["backend"] == backend)
            & (ladder["baseline"] == "confidence_current")
        ].iloc[0]
        visible = backend_rows[backend_rows["family"] == "task_visible_structure"]
        null = backend_rows[backend_rows["family"] == "task_null_structure"]
        backend_summaries[backend] = {
            "rows": int(len(backend_rows)),
            "bound_violations": int(
                backend_rows["output_bound_violation"].sum()
                + backend_rows["hidden_bound_violation"].sum()
            ),
            "raw_drift_structural_ood_auc": float(
                backend_metrics.loc["raw_coordinate_drift", "structural_ood_auc"]
            ),
            "routecert_structural_ood_auc": float(
                backend_metrics.loc["structural_routecert", "structural_ood_auc"]
            ),
            "raw_drift_failure_aurc": float(
                backend_metrics.loc["raw_coordinate_drift", "aurc"]
            ),
            "task_pullback_failure_aurc": float(
                backend_metrics.loc["task_pullback_score", "aurc"]
            ),
            "full_certificate_failure_aurc": float(
                backend_metrics.loc["full_transport_certificate", "aurc"]
            ),
            "routecert_mse_gain_over_confidence_current": float(
                backend_ladder["mse_gain"]
            ),
            "routecert_aurc_gain_over_confidence_current": float(
                backend_ladder["aurc_gain"]
            ),
            "task_visible_to_null_failure_ratio": float(
                visible["output_failure"].median()
                / max(null["output_failure"].median(), EPS)
            ),
            "task_visible_to_null_pullback_ratio": float(
                visible["task_pullback_score"].median()
                / max(null["task_pullback_score"].median(), EPS)
            ),
        }
    hard_checks = {
        "zero_output_bound_violations": bool(rows["output_bound_violation"].sum() == 0),
        "zero_hidden_bound_violations": bool(rows["hidden_bound_violation"].sum() == 0),
        "legal_transport_prediction_invariant": bool(
            legal["output_failure"].max() <= config.numeric_tolerance
        ),
        "legal_transport_certificate_zero": bool(
            legal["full_transport_certificate"].max() <= config.numeric_tolerance
        ),
        "rectangular_transport_exercised": bool(len(rectangular) > 0),
        "wrong_correspondence_detectably_nonzero": bool(
            wrong["full_transport_certificate"].median() > 1e-4
        ),
        "all_backends_exercised": bool(set(rows["backend"].unique()) == set(BACKENDS)),
    }
    empirical_checks = {
        "routecert_improves_confidence_current_mse_on_at_least_two_backends": bool(
            (ladder[ladder["baseline"] == "confidence_current"]["mse_gain"] > 0).sum()
            >= 2
        ),
        "routecert_legal_false_alarm_below_raw_for_all_backends": bool(
            all(
                metrics[
                    (metrics["backend"] == backend)
                    & (metrics["score"] == "structural_routecert")
                ]["legal_false_alarm_at_no_shift_q95"].iloc[0]
                <= metrics[
                    (metrics["backend"] == backend)
                    & (metrics["score"] == "raw_coordinate_drift")
                ]["legal_false_alarm_at_no_shift_q95"].iloc[0]
                for backend in BACKENDS
            )
        ),
    }
    return {
        "created_utc": utc_now(),
        "scope": (
            "Exact synthetic multi-backend mechanism validation. This is not a "
            "real-world predictive benchmark and not a fresh lockbox."
        ),
        "mode": mode,
        "replicates": replicates,
        "rows": int(len(rows)),
        "role_rows": {
            str(key): int(value)
            for key, value in rows["role"].value_counts().sort_index().items()
        },
        "backends": list(BACKENDS),
        "families": sorted(rows["family"].unique().tolist()),
        "hard_checks": hard_checks,
        "empirical_checks": empirical_checks,
        "backend_summaries": backend_summaries,
        "legal_transport_max_output_failure": float(legal["output_failure"].max()),
        "legal_transport_max_full_certificate": float(
            legal["full_transport_certificate"].max()
        ),
        "wrong_transport_median_false_certificate": float(
            wrong["full_transport_certificate"].median()
        ),
        "interpretation": {
            "structural_ood": (
                "Raw/spectral graph shifts may be strong structural OOD detectors. "
                "This target does not establish task-visible failure."
            ),
            "task_failure": (
                "The task pullback and transported hidden-state bound are evaluated "
                "against actual frozen-backend output displacement."
            ),
            "correspondence": (
                "The wrong-transport placebo intentionally produces a false certificate "
                "despite invariant predictions, demonstrating why correspondence must be "
                "independently identified or gated."
            ),
        },
        "passed": bool(all(hard_checks.values())),
    }


def frozen_status(summary: dict[str, Any]) -> str:
    lines = [
        "# ROUTECERT standard GNN backend validation v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "Backends: SGC, GCN, APPNP.",
        "",
        "This suite separates two questions:",
        "",
        "1. Is the graph structurally out of distribution?",
        "2. Does transported evidence become task-visible to the frozen backend?",
        "",
        "## Hard checks",
        "",
    ]
    for name, value in summary["hard_checks"].items():
        lines.append(f"- {name}: {value}")
    lines.extend(["", "## Empirical diagnostics", ""])
    for name, value in summary["empirical_checks"].items():
        lines.append(f"- {name}: {value}")
    lines.extend(
        [
            "",
            "Claim boundary: exact synthetic multi-backend mechanism validation only; ",
            "not a natural-data superiority claim and not a fresh lockbox.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    config = Config(seed=args.seed)
    replicates = (
        args.replicates
        if args.replicates is not None
        else (config.full_replicates if args.mode == "full" else config.smoke_replicates)
    )
    out_dir = args.out_dir.expanduser().resolve()
    temporary = Path(str(out_dir) + ".tmp")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {out_dir}")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(temporary / "audit.log")
    logger.info(
        "Standard GNN backend suite start: mode=%s replicates=%d seed=%d",
        args.mode,
        replicates,
        config.seed,
    )
    rows = generate_rows(config, replicates, logger)
    metrics = score_metrics(rows, config)
    model_metrics = fit_and_evaluate_models(rows, config)
    ladder = paired_model_ladder(model_metrics)
    summary = summarize(
        rows, metrics, model_metrics, ladder, config, args.mode, replicates
    )
    rows.to_csv(temporary / "episode_level_results.csv", index=False)
    metrics.to_csv(temporary / "score_metrics.csv", index=False)
    model_metrics.to_csv(temporary / "risk_model_metrics.csv", index=False)
    ladder.to_csv(temporary / "risk_model_ladder.csv", index=False)
    figure_columns = [
        "episode_id",
        "backend",
        "role",
        "family",
        "severity",
        "structural_ood",
        "output_failure",
        "confidence_risk",
        "raw_coordinate_drift",
        "operator_defect_fro",
        "omega_score",
        "task_pullback_score",
        "structural_routecert",
        "full_transport_certificate",
    ]
    rows[figure_columns].to_csv(temporary / "figure_source.csv", index=False)
    pd.DataFrame(
        [
            {
                "replicate": replicate,
                "role": episode_role(replicate, replicates),
                "base_seed": config.seed,
            }
            for replicate in range(replicates)
        ]
    ).to_csv(temporary / "seed_manifest.csv", index=False)
    write_json(temporary / "config.json", asdict(config))
    write_json(temporary / "backend_contract.json", backend_contract(config))
    write_json(temporary / "summary.json", summary)
    (temporary / "FROZEN_STATUS.md").write_text(
        frozen_status(summary), encoding="utf-8"
    )
    write_json(
        temporary / "environment.json",
        {
            "created_utc": utc_now(),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "command": " ".join(sys.argv),
        },
    )
    manifest = {
        path.name: sha256_file(path)
        for path in sorted(temporary.iterdir())
        if path.is_file()
    }
    write_json(temporary / "output_sha256_manifest.json", manifest)
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
