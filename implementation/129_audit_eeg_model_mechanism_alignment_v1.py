from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import hashlib
import importlib.util
import inspect
import io
import json
import logging
import math
import os
import random
import re
import shutil
import sys
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCE = ROOT / "implementation" / "lib" / "shared_rr_model.py"
TRAINING_SOURCE = ROOT / "implementation" / "34_train_shared_rr_v4_pooled_event_matched.py"
CHECKPOINT = (
    ROOT
    / "checkpoints"
    / "shared_rr_v4_pooled_event_matched"
    / "seed_20260701"
    / "best_global_val.pt"
)
VALIDATION_PREDICTIONS = (
    ROOT
    / "results"
    / "shared_rr_v4_pooled_event_matched"
    / "seed_20260701"
    / "val_predictions.csv"
)
GRAPH_CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"
TRAIN_STATE = (
    ROOT
    / "results"
    / "eeg_intertwining_contract_v1"
    / "train_only_state_definition.npz"
)
DEFAULT_OUT = ROOT / "results" / "eeg_model_mechanism_alignment_audit_v1"

EPS = 1e-12


@dataclass(frozen=True)
class GateConfig:
    seed: int = 20260718
    nodes: int = 18
    features: int = 9
    context_steps: int = 64
    anchors_per_recording: int = 8
    max_recordings: int = 8
    reproduction_max_abs_error: float = 5e-5
    permutation_probability_max_abs_error: float = 1e-5
    permutation_state_median_relative_error: float = 1e-4
    graph_hidden_median_relative_effect: float = 1e-3
    graph_probability_median_abs_effect: float = 1e-4
    alignment_pooled_spearman: float = 0.10
    alignment_positive_recording_fraction: float = 0.60
    feature_noise_relative_scale: float = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Development/validation-only mechanism audit for "
            "SharedRetrieveResetModel. The script refuses test paths."
        )
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model-source", type=Path, default=MODEL_SOURCE)
    parser.add_argument("--training-source", type=Path, default=TRAINING_SOURCE)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument(
        "--validation-predictions", type=Path, default=VALIDATION_PREDICTIONS
    )
    parser.add_argument("--graph-cache-root", type=Path, default=GRAPH_CACHE_ROOT)
    parser.add_argument("--train-state", type=Path, default=TRAIN_STATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--context-steps", type=int, default=GateConfig.context_steps)
    parser.add_argument(
        "--anchors-per-recording", type=int, default=GateConfig.anchors_per_recording
    )
    parser.add_argument("--max-recordings", type=int, default=GateConfig.max_recordings)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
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


def configure_logging(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("eeg_mechanism_audit")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(out_dir / "audit.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def refuse_test_path(path: Path, label: str) -> None:
    """Reject explicit test assets without blocking ordinary words such as 'latest'."""
    parts = [part.lower() for part in path.expanduser().parts]
    name = path.name.lower()
    forbidden = (
        any(part in {"test", "testing", "lockbox"} for part in parts)
        or name.startswith("test_")
        or "test_predictions" in name
        or "lockbox" in name
    )
    if forbidden:
        raise RuntimeError(f"Refusing {label} because it is a test/lockbox path: {path}")


def ensure_inputs(args: argparse.Namespace) -> None:
    for label, path in [
        ("model source", args.model_source),
        ("training source", args.training_source),
        ("checkpoint", args.checkpoint),
        ("validation predictions", args.validation_predictions),
        ("train-only state", args.train_state),
    ]:
        refuse_test_path(path, label)
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
    if not args.graph_cache_root.is_dir():
        raise FileNotFoundError(args.graph_cache_root)


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def torch_load(path: Path, device: torch.device) -> Any:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def tensor_shape(value: Any) -> Any:
    if torch.is_tensor(value) or isinstance(value, np.ndarray):
        return list(value.shape)
    if isinstance(value, Mapping):
        return {str(key): tensor_shape(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [tensor_shape(item) for item in value]
    return type(value).__name__


def extract_state_dict(checkpoint: Any) -> tuple[dict[str, torch.Tensor], str]:
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.state_dict(), "checkpoint_module"
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")
    for key in (
        "model_state_dict",
        "state_dict",
        "model_state",
        "model",
        "network_state_dict",
    ):
        value = checkpoint.get(key)
        if isinstance(value, torch.nn.Module):
            return value.state_dict(), f"{key}_module"
        if isinstance(value, Mapping) and value and all(
            torch.is_tensor(item) for item in value.values()
        ):
            return dict(value), key
    if checkpoint and all(torch.is_tensor(item) for item in checkpoint.values()):
        return dict(checkpoint), "checkpoint_root"
    raise KeyError("No model state dictionary found in checkpoint")


def clean_state_dict(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        cleaned = str(key)
        for prefix in ("module.", "model."):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
        output[cleaned] = value
    return output


def checkpoint_metadata(checkpoint: Any) -> dict[str, Any]:
    if not isinstance(checkpoint, Mapping):
        return {"checkpoint_type": type(checkpoint).__name__}
    meta: dict[str, Any] = {"keys": sorted(map(str, checkpoint.keys()))}
    for key in ("config", "args", "hparams", "hyper_parameters", "model_config"):
        value = checkpoint.get(key)
        if value is not None:
            if hasattr(value, "__dict__"):
                value = vars(value)
            if isinstance(value, Mapping):
                meta[key] = {
                    str(k): v
                    for k, v in value.items()
                    if isinstance(v, (str, int, float, bool, type(None)))
                }
            else:
                meta[key] = str(value)
    return meta


def scalar_config(checkpoint: Any) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if isinstance(checkpoint, Mapping):
        for key in ("config", "args", "hparams", "hyper_parameters", "model_config"):
            value = checkpoint.get(key)
            if hasattr(value, "__dict__"):
                value = vars(value)
            if isinstance(value, Mapping):
                for subkey, item in value.items():
                    if isinstance(item, (str, int, float, bool, type(None))):
                        merged[str(subkey)] = item
        for key, value in checkpoint.items():
            if isinstance(value, (str, int, float, bool, type(None))):
                merged[str(key)] = value
    return merged


def find_model_class(model_module: Any) -> type[torch.nn.Module]:
    direct = getattr(model_module, "SharedRetrieveResetModel", None)
    if inspect.isclass(direct) and issubclass(direct, torch.nn.Module):
        return direct
    candidates = [
        obj
        for _, obj in inspect.getmembers(model_module, inspect.isclass)
        if issubclass(obj, torch.nn.Module) and obj.__module__ == model_module.__name__
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            "Could not uniquely locate SharedRetrieveResetModel; candidates="
            + ",".join(obj.__name__ for obj in candidates)
        )
    return candidates[0]


def infer_constructor_kwargs(
    cls: type[torch.nn.Module],
    checkpoint: Any,
    state: Mapping[str, torch.Tensor],
    gate: GateConfig,
) -> tuple[dict[str, Any], list[str]]:
    config = scalar_config(checkpoint)
    signature = inspect.signature(cls.__init__)
    kwargs: dict[str, Any] = {}
    unresolved: list[str] = []
    alias_values: dict[str, Any] = {
        "input_dim": gate.features,
        "in_dim": gate.features,
        "feature_dim": gate.features,
        "n_features": gate.features,
        "num_features": gate.features,
        "node_dim": gate.features,
        "n_nodes": gate.nodes,
        "num_nodes": gate.nodes,
        "n_channels": gate.nodes,
        "num_channels": gate.nodes,
        "num_patients": 5,
        "n_patients": 5,
        "output_dim": 1,
        "out_dim": 1,
        "num_classes": 1,
    }
    lower_config = {str(key).lower(): value for key, value in config.items()}
    for name, parameter in signature.parameters.items():
        if name == "self" or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name in config:
            kwargs[name] = config[name]
        elif name.lower() in lower_config:
            kwargs[name] = lower_config[name.lower()]
        elif name.lower() in alias_values:
            kwargs[name] = alias_values[name.lower()]
        elif parameter.default is not inspect.Parameter.empty:
            continue
        else:
            unresolved.append(name)
    return kwargs, unresolved


def call_builder(
    training_module: Any,
    checkpoint: Any,
    state: Mapping[str, torch.Tensor],
    gate: GateConfig,
) -> tuple[torch.nn.Module | None, list[str]]:
    attempts: list[str] = []
    for name in (
        "build_model",
        "make_model",
        "create_model",
        "load_model",
        "build_shared_rr_model",
    ):
        builder = getattr(training_module, name, None)
        if not callable(builder):
            continue
        signature = inspect.signature(builder)
        kwargs: dict[str, Any] = {}
        supported = True
        for param_name, parameter in signature.parameters.items():
            if parameter.default is not inspect.Parameter.empty:
                continue
            if param_name in {"checkpoint", "ckpt", "payload"}:
                kwargs[param_name] = checkpoint
            elif param_name in {"state_dict", "model_state_dict"}:
                kwargs[param_name] = state
            elif param_name in {"input_dim", "in_dim", "n_features"}:
                kwargs[param_name] = gate.features
            elif param_name in {"n_nodes", "num_nodes", "n_channels"}:
                kwargs[param_name] = gate.nodes
            elif param_name in {"device"}:
                kwargs[param_name] = "cpu"
            else:
                supported = False
                break
        if not supported:
            attempts.append(f"{name}: unresolved required builder parameters")
            continue
        try:
            candidate = builder(**kwargs)
            if isinstance(candidate, tuple):
                candidate = next(
                    (item for item in candidate if isinstance(item, torch.nn.Module)), None
                )
            if isinstance(candidate, torch.nn.Module):
                return candidate, attempts + [f"{name}: success"]
            attempts.append(f"{name}: returned {type(candidate).__name__}")
        except Exception as exc:  # diagnostic fallback
            attempts.append(f"{name}: {type(exc).__name__}: {exc}")
    return None, attempts


def build_model(
    model_module: Any,
    training_module: Any,
    checkpoint: Any,
    state: Mapping[str, torch.Tensor],
    gate: GateConfig,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    if isinstance(checkpoint, torch.nn.Module):
        model = checkpoint
        strategy = {"strategy": "checkpoint_module"}
    else:
        model, attempts = call_builder(training_module, checkpoint, state, gate)
        if model is not None:
            strategy = {"strategy": "training_builder", "attempts": attempts}
        else:
            cls = find_model_class(model_module)
            kwargs, unresolved = infer_constructor_kwargs(cls, checkpoint, state, gate)
            if unresolved:
                raise RuntimeError(
                    "Model constructor unresolved. Required parameters: "
                    + ", ".join(unresolved)
                    + ". Constructor="
                    + str(inspect.signature(cls.__init__))
                    + "; checkpoint scalar config="
                    + json.dumps(scalar_config(checkpoint), default=str)
                )
            model = cls(**kwargs)
            strategy = {
                "strategy": "direct_constructor",
                "class": cls.__name__,
                "kwargs": kwargs,
                "builder_attempts": attempts,
            }
    cleaned = clean_state_dict(state)
    try:
        incompatible = model.load_state_dict(cleaned, strict=True)
        strategy["load_strict"] = True
        strategy["incompatible"] = str(incompatible)
    except RuntimeError as strict_error:
        incompatible = model.load_state_dict(cleaned, strict=False)
        strategy["load_strict"] = False
        strategy["strict_error"] = str(strict_error)
        strategy["missing_keys"] = list(incompatible.missing_keys)
        strategy["unexpected_keys"] = list(incompatible.unexpected_keys)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "Checkpoint could not be loaded exactly. "
                f"Missing={incompatible.missing_keys}; unexpected={incompatible.unexpected_keys}"
            )
    model.to(device)
    model.eval()
    return model, strategy


def source_operator_audit(path: Path) -> dict[str, Any]:
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    patterns = re.compile(
        r"adj|graph|laplac|degree|normalize|einsum|bmm|matmul|message|propagat|@"
    )
    evidence = [
        {"line": index, "text": line.rstrip()}
        for index, line in enumerate(lines, start=1)
        if patterns.search(line.lower())
    ]
    lower = source.lower()
    has_laplacian = "laplac" in lower
    has_degree_normalization = (
        ("degree" in lower or "deg" in lower)
        and ("sqrt" in lower or "normalize" in lower or "norm" in lower)
    )
    has_adjacency_multiply = bool(
        re.search(r"(?:bmm|matmul|einsum)\s*\(", lower)
        or re.search(r"\b(?:a|adj|adjacency|graph)\b[^\n]{0,80}@", lower)
        or re.search(r"@[^\n]{0,80}\b(?:a|adj|adjacency|graph)\b", lower)
    )
    if has_laplacian:
        operator = "laplacian_constructed_inside_model"
    elif has_degree_normalization:
        operator = "internally_normalized_adjacency"
    elif has_adjacency_multiply:
        operator = "input_adjacency_direct"
    else:
        operator = "unresolved"
    return {
        "source": str(path),
        "source_sha256": sha256_file(path),
        "operator_classification": operator,
        "has_laplacian": has_laplacian,
        "has_degree_normalization": has_degree_normalization,
        "has_adjacency_multiply": has_adjacency_multiply,
        "evidence_lines": evidence,
        "note": (
            "Static source classification must be confirmed by validation reproduction "
            "and graph intervention; it is not treated as sufficient alone."
        ),
    }


def first_existing_column(frame: pd.DataFrame, names: Sequence[str]) -> str:
    lower = {column.lower(): column for column in frame.columns}
    for name in names:
        if name in frame.columns:
            return name
        if name.lower() in lower:
            return lower[name.lower()]
    raise KeyError(f"Missing columns {names}; available={list(frame.columns)}")


def cache_path_for_recording(
    cache_root: Path, patient: str, recording: str
) -> Path:
    patient_dir = cache_root / patient
    candidates = [
        patient_dir / f"{recording}.npz",
        patient_dir / f"{Path(recording).stem}.npz",
        cache_root / f"{recording}.npz",
        cache_root / f"{Path(recording).stem}.npz",
    ]
    for path in candidates:
        refuse_test_path(path, "graph cache")
        if path.exists():
            return path
    matches = sorted(patient_dir.glob(f"{Path(recording).stem}*.npz"))
    if len(matches) == 1:
        refuse_test_path(matches[0], "graph cache")
        return matches[0]
    raise FileNotFoundError(
        f"Cannot resolve cache for patient={patient}, recording={recording}; "
        f"candidates={candidates}; matches={matches}"
    )


def npz_alias(archive: Any, names: Sequence[str], required: bool = True) -> Any:
    lower = {key.lower(): key for key in archive.files}
    for name in names:
        if name in archive.files:
            return archive[name]
        if name.lower() in lower:
            return archive[lower[name.lower()]]
    if required:
        raise KeyError(f"Missing NPZ aliases {names}; keys={archive.files}")
    return None


def load_train_state(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def normalize_features(
    x: np.ndarray, patient: str, state: Mapping[str, np.ndarray]
) -> np.ndarray:
    output = np.asarray(x, dtype=np.float32).copy()
    if output.ndim != 3:
        raise ValueError(f"X must be [time,node,feature], got {output.shape}")
    if output.shape[-1] > 6:
        output[..., 6] = np.log1p(np.maximum(output[..., 6], 0.0))
    mean = None
    std = None
    for key in (f"{patient}_mean", f"mean_{patient}", "feature_mean", "mean"):
        if key in state:
            mean = np.asarray(state[key], dtype=np.float32)
            break
    for key in (f"{patient}_std", f"std_{patient}", "feature_std", "std"):
        if key in state:
            std = np.asarray(state[key], dtype=np.float32)
            break
    if mean is None or std is None:
        raise KeyError(
            f"Train-only normalizer missing for {patient}; keys={sorted(state)}"
        )
    while mean.ndim < output.ndim:
        mean = mean[None, ...]
        std = std[None, ...]
    return (output - mean) / np.maximum(std, 1e-6)


def load_recording(
    cache_root: Path,
    patient: str,
    recording: str,
    train_state: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    path = cache_path_for_recording(cache_root, patient, recording)
    with np.load(path, allow_pickle=False) as archive:
        x = np.asarray(npz_alias(archive, ("X", "x", "features")), dtype=np.float32)
        a = np.asarray(npz_alias(archive, ("A", "a", "adjacency")), dtype=np.float32)
        window_index = npz_alias(
            archive, ("window_index", "window_indices", "index"), required=False
        )
        sequence_id = npz_alias(
            archive, ("sequence_id", "sequence_ids", "sequence"), required=False
        )
        eval_mask = npz_alias(
            archive, ("eval_mask", "is_eval", "eligible"), required=False
        )
    if x.shape[:2] != a.shape[:2] or a.shape[1] != a.shape[2]:
        raise ValueError(f"Cache shape mismatch X={x.shape}, A={a.shape} at {path}")
    n_steps = x.shape[0]
    return {
        "path": np.asarray(str(path)),
        "X": normalize_features(x, patient, train_state),
        "A": a,
        "window_index": (
            np.arange(n_steps, dtype=np.int64)
            if window_index is None
            else np.asarray(window_index).reshape(-1).astype(np.int64)
        ),
        "sequence_id": (
            np.zeros(n_steps, dtype=np.int64)
            if sequence_id is None
            else np.asarray(sequence_id).reshape(-1)
        ),
        "eval_mask": (
            np.ones(n_steps, dtype=bool)
            if eval_mask is None
            else np.asarray(eval_mask).reshape(-1).astype(bool)
        ),
    }


def as_numpy(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, Mapping):
        return {key: as_numpy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_numpy(item) for item in value]
    return value


def forward_sequence(
    model: torch.nn.Module,
    x: np.ndarray,
    a: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    x_tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
    a_tensor = torch.as_tensor(a, dtype=torch.float32, device=device)
    method = getattr(model, "forward_sequence_with_states", None)
    if not callable(method):
        raise AttributeError("Model has no forward_sequence_with_states method")
    errors: list[str] = []
    with torch.no_grad():
        for batched in (False, True):
            try:
                xt = x_tensor.unsqueeze(0) if batched else x_tensor
                at = a_tensor.unsqueeze(0) if batched else a_tensor
                outputs = method(xt, at)
                if not isinstance(outputs, (tuple, list)) or len(outputs) != 5:
                    raise RuntimeError(
                        "Expected five outputs: evidence, reset states, retrieve states, "
                        "reset logits, retrieve logits; got " + str(tensor_shape(outputs))
                    )
                evidence, reset_states, retrieve_states, reset_logits, retrieve_logits = outputs
                result = {
                    "evidence": as_numpy(evidence),
                    "reset_states": as_numpy(reset_states),
                    "retrieve_states": as_numpy(retrieve_states),
                    "reset_logits": as_numpy(reset_logits),
                    "retrieve_logits": as_numpy(retrieve_logits),
                    "batched_input": batched,
                    "raw_shapes": tensor_shape(outputs),
                }
                return result
            except Exception as exc:
                errors.append(f"batched={batched}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Forward failed: " + " | ".join(errors))


def contiguous_sequence_runs(
    sequence_id: np.ndarray,
) -> list[tuple[int, int]]:
    """Return half-open contiguous runs.

    Repeated IDs after a temporal gap remain separate runs.
    """
    sequence = np.asarray(
        sequence_id
    ).reshape(-1)

    if len(sequence) == 0:
        return []

    boundaries = (
        np.flatnonzero(
            sequence[1:]
            != sequence[:-1]
        )
        + 1
    )

    starts = np.concatenate(
        ([0], boundaries)
    )

    stops = np.concatenate(
        (boundaries, [len(sequence)])
    )

    return [
        (
            int(start),
            int(stop),
        )
        for start, stop in zip(
            starts,
            stops,
        )
    ]


def concatenate_forward_values(
    values: list[Any],
) -> Any:
    first = values[0]

    if isinstance(
        first,
        np.ndarray,
    ):
        return np.concatenate(
            [
                np.asarray(value)
                for value in values
            ],
            axis=0,
        )

    if isinstance(
        first,
        Mapping,
    ):
        return {
            key:
                concatenate_forward_values(
                    [
                        value[key]
                        for value in values
                    ]
                )
            for key in first
        }

    if isinstance(
        first,
        list,
    ):
        output: list[Any] = []

        for value in values:
            output.extend(value)

        return output

    raise TypeError(
        "Cannot concatenate forward value "
        f"of type {type(first)!r}"
    )


def forward_by_contiguous_sequence(
    model: torch.nn.Module,
    x: np.ndarray,
    a: np.ndarray,
    sequence_id: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Reset model state at each validation sequence boundary."""
    runs = contiguous_sequence_runs(
        sequence_id
    )

    if not runs:
        raise RuntimeError(
            "Recording contains no sequence runs"
        )

    pieces = [
        forward_sequence(
            model,
            x[start:stop],
            a[start:stop],
            device,
        )
        for start, stop in runs
    ]

    keys = (
        "evidence",
        "reset_states",
        "retrieve_states",
        "reset_logits",
        "retrieve_logits",
    )

    combined = {
        key:
            concatenate_forward_values(
                [
                    piece[key]
                    for piece in pieces
                ]
            )
        for key in keys
    }

    combined["batched_input"] = any(
        bool(piece["batched_input"])
        for piece in pieces
    )

    combined["sequence_runs"] = runs

    combined["raw_shapes"] = tensor_shape(
        [
            combined[key]
            for key in keys
        ]
    )

    return combined


def sequence_run_start(
    sequence_id: np.ndarray,
    anchor: int,
) -> int:
    sequence = np.asarray(
        sequence_id
    ).reshape(-1)

    start = int(anchor)

    while (
        start > 0
        and sequence[start - 1]
        == sequence[anchor]
    ):
        start -= 1

    return start


def squeeze_batch(array: np.ndarray, n_steps: int) -> np.ndarray:
    output = np.asarray(array)
    if output.ndim >= 1 and output.shape[0] == 1 and output.ndim >= 2:
        output = output[0]
    if output.ndim >= 2 and output.shape[1] == 1 and output.shape[0] == n_steps:
        output = output[:, 0]
    return output


def logits_vector(value: Any, n_steps: int) -> np.ndarray:
    array = squeeze_batch(np.asarray(value), n_steps)
    if array.shape[0] != n_steps:
        axes = [axis for axis, size in enumerate(array.shape) if size == n_steps]
        if len(axes) == 1:
            array = np.moveaxis(array, axes[0], 0)
        else:
            raise ValueError(f"Cannot locate time axis in logits shape {array.shape}")
    return array.reshape(n_steps, -1)[:, -1]


def node_state_sequence(value: Any, n_steps: int, n_nodes: int) -> np.ndarray | None:
    candidates: list[np.ndarray] = []

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            if len(item) == n_steps:
                try:
                    stacked = np.stack([np.asarray(child) for child in item], axis=0)
                    visit(stacked)
                except (TypeError, ValueError):
                    pass
            for child in item:
                visit(child)
        else:
            try:
                array = np.asarray(item)
            except Exception:
                return
            if array.dtype == object or array.ndim < 2:
                return
            array = squeeze_batch(array, n_steps)
            time_axes = [axis for axis, size in enumerate(array.shape) if size == n_steps]
            node_axes = [axis for axis, size in enumerate(array.shape) if size == n_nodes]
            for time_axis in time_axes:
                for node_axis in node_axes:
                    if time_axis == node_axis:
                        continue
                    moved = np.moveaxis(array, (time_axis, node_axis), (0, 1))
                    candidates.append(moved.reshape(n_steps, n_nodes, -1))

    visit(value)
    if not candidates:
        return None
    candidates.sort(key=lambda arr: arr.shape[-1], reverse=True)
    return np.asarray(candidates[0], dtype=np.float64)


def choose_node_state(result: Mapping[str, Any], n_steps: int, n_nodes: int):
    for name in ("retrieve_states", "evidence", "reset_states"):
        state = node_state_sequence(result[name], n_steps, n_nodes)
        if state is not None:
            return name, state
    return None, None


def register_leaf_hooks(model: torch.nn.Module):
    records: list[dict[str, Any]] = []
    handles = []
    for name, module in model.named_modules():
        if name and not any(True for _ in module.children()):
            def hook(_module, _inputs, output, module_name=name):
                records.append({"module": module_name, "shape": tensor_shape(output)})

            handles.append(module.register_forward_hook(hook))
    return records, handles


def remove_hooks(handles: Iterable[Any]) -> None:
    for handle in handles:
        handle.remove()


def sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40.0, 40.0)))


def rankdata(values: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(values)).rank(method="average").to_numpy(dtype=float)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or np.std(x[valid]) <= EPS or np.std(y[valid]) <= EPS:
        return float("nan")
    return float(np.corrcoef(rankdata(x[valid]), rankdata(y[valid]))[0, 1])


def model_operator(graph: np.ndarray, classification: str) -> np.ndarray:
    graph = np.asarray(graph, dtype=np.float64)
    if classification == "input_adjacency_direct":
        return graph
    if classification == "internally_normalized_adjacency":
        degree = np.maximum(graph.sum(axis=-1), EPS)
        inv = 1.0 / np.sqrt(degree)
        return inv[:, None] * graph * inv[None, :]
    if classification == "laplacian_constructed_inside_model":
        sym = 0.5 * (graph + graph.T)
        np.fill_diagonal(sym, 0.0)
        degree = np.maximum(sym.sum(axis=1), EPS)
        inv = 1.0 / np.sqrt(degree)
        return np.eye(graph.shape[0]) - inv[:, None] * sym * inv[None, :]
    raise RuntimeError("Actual graph operator unresolved; defect alignment cannot be claimed")


def validation_rows_for_recording(
    frame: pd.DataFrame,
    patient_col: str,
    recording_col: str,
    patient: str,
    recording: str,
) -> pd.DataFrame:
    return frame.loc[
        frame[patient_col].astype(str).eq(patient)
        & frame[recording_col].astype(str).eq(recording)
    ].copy()


def match_prediction_rows(
    prediction_rows: pd.DataFrame,
    cache: Mapping[str, np.ndarray],
    window_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    cache_windows = np.asarray(cache["window_index"], dtype=np.int64)
    lookup = {int(value): index for index, value in enumerate(cache_windows)}
    selected_rows: list[int] = []
    selected_cache: list[int] = []
    for row_index, value in zip(prediction_rows.index, prediction_rows[window_col]):
        cache_index = lookup.get(int(value))
        if cache_index is not None:
            selected_rows.append(int(row_index))
            selected_cache.append(cache_index)
    return np.asarray(selected_rows, dtype=np.int64), np.asarray(selected_cache, dtype=np.int64)


def contiguous_context_start(sequence: np.ndarray, anchor: int, context: int) -> int | None:
    start = anchor - context + 1
    if start < 0:
        return None
    if np.all(sequence[start : anchor + 1] == sequence[anchor]):
        return start
    return None


def select_anchors(
    cache: Mapping[str, np.ndarray], eligible_indices: np.ndarray, context: int, count: int
) -> np.ndarray:
    sequence = np.asarray(cache["sequence_id"])
    valid = [
        int(index)
        for index in eligible_indices
        if contiguous_context_start(sequence, int(index), context) is not None
        and int(index) >= 1
    ]
    if not valid:
        return np.empty(0, dtype=np.int64)
    positions = np.linspace(0, len(valid) - 1, min(count, len(valid)), dtype=int)
    return np.asarray([valid[position] for position in positions], dtype=np.int64)


def relative_norm(delta: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(delta) / max(np.linalg.norm(reference), EPS))


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom <= EPS:
        return float("nan")
    return float(np.dot(x, y) / denom)


def run_counterfactual(
    model: torch.nn.Module,
    x: np.ndarray,
    a: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
    gate: GateConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    original = forward_sequence(model, x, a, device)
    state_name, original_state = choose_node_state(original, len(x), gate.nodes)
    original_prob = float(sigmoid(logits_vector(original["retrieve_logits"], len(x)))[-1])

    variants: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    stale_a = a.copy()
    stale_a[-1] = a[-2]
    variants["stale"] = (x, stale_a)
    identity_a = a.copy()
    identity_a[-1] = np.eye(gate.nodes, dtype=np.float32)
    variants["identity"] = (x, identity_a)
    permutation = rng.permutation(gate.nodes)
    mismatch_a = a.copy()
    mismatch_a[-1] = a[-1][permutation][:, permutation]
    variants["mismatch"] = (x, mismatch_a)
    covariant_x = x[:, permutation, :]
    covariant_a = a[:, permutation][:, :, permutation]
    variants["covariant"] = (covariant_x, covariant_a)
    feature_noise_x = x.copy()
    scale = gate.feature_noise_relative_scale * max(float(np.std(x[-1])), 1e-3)
    feature_noise_x[-1] += rng.normal(0.0, scale, size=x[-1].shape).astype(np.float32)
    variants["feature_noise"] = (feature_noise_x, a)

    metrics: dict[str, Any] = {
        "state_name": state_name,
        "original_probability": original_prob,
        "permutation": permutation,
    }
    results: dict[str, Any] = {"original": original}
    for name, (variant_x, variant_a) in variants.items():
        result = forward_sequence(model, variant_x, variant_a, device)
        results[name] = result
        probability = float(sigmoid(logits_vector(result["retrieve_logits"], len(x)))[-1])
        metrics[f"{name}_probability_abs_change"] = abs(probability - original_prob)
        _, state = choose_node_state(result, len(x), gate.nodes)
        if original_state is not None and state is not None:
            expected = original_state[-1]
            observed = state[-1]
            if name == "covariant":
                expected = expected[permutation]
            metrics[f"{name}_state_relative_change"] = relative_norm(
                observed - expected, expected
            )
        else:
            metrics[f"{name}_state_relative_change"] = float("nan")
    return metrics, results


def summarize_gate(
    reproduction: pd.DataFrame,
    counterfactual: pd.DataFrame,
    alignment: pd.DataFrame,
    shape_audit: Mapping[str, Any],
    operator_audit: Mapping[str, Any],
    gate: GateConfig,
) -> dict[str, Any]:
    probability_columns = [
        column
        for column in reproduction.columns
        if column.endswith("_abs_error")
    ]
    reproduction_max = float(reproduction[probability_columns].max().max())
    resolved_operator = operator_audit["operator_classification"] != "unresolved"
    node_state = bool(shape_audit.get("selected_node_state"))

    graph_hidden_columns = [
        f"{name}_state_relative_change" for name in ("stale", "identity", "mismatch")
    ]
    graph_prob_columns = [
        f"{name}_probability_abs_change" for name in ("stale", "identity", "mismatch")
    ]
    graph_hidden_effect = float(
        np.nanmedian(counterfactual[graph_hidden_columns].to_numpy(dtype=float))
    )
    graph_probability_effect = float(
        np.nanmedian(counterfactual[graph_prob_columns].to_numpy(dtype=float))
    )
    permutation_probability_error = float(
        np.nanmax(counterfactual["covariant_probability_abs_change"].to_numpy(dtype=float))
    )
    permutation_state_error = float(
        np.nanmedian(counterfactual["covariant_state_relative_change"].to_numpy(dtype=float))
    )

    pooled_alignment = spearman(
        alignment["omega_norm"].to_numpy(), alignment["hidden_update_norm"].to_numpy()
    )
    recording_correlation_values: dict[tuple[str, str], float] = {}
    for key, group in alignment.groupby(["patient", "recording"], sort=True):
        value = spearman(
            group["omega_norm"].to_numpy(), group["hidden_update_norm"].to_numpy()
        )
        if np.isfinite(value):
            recording_correlation_values[(str(key[0]), str(key[1]))] = value
    recording_correlations = pd.Series(recording_correlation_values, dtype=float)
    positive_fraction = (
        float((recording_correlations > 0.0).mean())
        if len(recording_correlations)
        else float("nan")
    )
    checks = {
        "validation_reproduction": reproduction_max <= gate.reproduction_max_abs_error,
        "operator_resolved": resolved_operator,
        "node_level_state_available": node_state,
        "permutation_prediction_invariance": (
            permutation_probability_error <= gate.permutation_probability_max_abs_error
        ),
        "permutation_state_equivariance": (
            node_state
            and permutation_state_error <= gate.permutation_state_median_relative_error
        ),
        "material_graph_sensitivity": (
            graph_hidden_effect >= gate.graph_hidden_median_relative_effect
            or graph_probability_effect >= gate.graph_probability_median_abs_effect
        ),
        "defect_hidden_alignment": (
            np.isfinite(pooled_alignment)
            and pooled_alignment >= gate.alignment_pooled_spearman
            and np.isfinite(positive_fraction)
            and positive_fraction >= gate.alignment_positive_recording_fraction
        ),
    }
    if not checks["validation_reproduction"]:
        decision = "AUDIT_BLOCKED_REPRODUCTION_MISMATCH"
    elif not checks["operator_resolved"]:
        decision = "AUDIT_BLOCKED_OPERATOR_UNRESOLVED"
    elif all(checks.values()):
        decision = "GO_REUSE_OLD_MODEL"
    else:
        decision = "NO_GO_BUILD_CONVEX_GRAPH_MEMORY_ADAPTER"
    return {
        "decision": decision,
        "checks": checks,
        "statistics": {
            "validation_reproduction_max_abs_error": reproduction_max,
            "graph_hidden_median_relative_effect": graph_hidden_effect,
            "graph_probability_median_abs_effect": graph_probability_effect,
            "permutation_probability_max_abs_error": permutation_probability_error,
            "permutation_state_median_relative_error": permutation_state_error,
            "defect_hidden_pooled_spearman": pooled_alignment,
            "defect_hidden_positive_recording_fraction": positive_fraction,
            "recording_correlations": {
                "|".join(map(str, index)): float(value)
                for index, value in recording_correlations.items()
            },
        },
        "thresholds": asdict(gate),
        "interpretation": {
            "GO_REUSE_OLD_MODEL": (
                "The frozen model exposes a node state, responds materially to its actual "
                "graph operator, is permutation-compatible, and its defect aligns with the "
                "observed hidden update on validation assets."
            ),
            "NO_GO_BUILD_CONVEX_GRAPH_MEMORY_ADAPTER": (
                "At least one mechanism gate failed. Do not tune another proxy on the opened "
                "EEG test replay; build the predeclared convex graph-memory posterior adapter."
            ),
            "AUDIT_BLOCKED_REPRODUCTION_MISMATCH": (
                "The checkpoint/input contract was not reproduced, so downstream sensitivity "
                "numbers are not admissible."
            ),
            "AUDIT_BLOCKED_OPERATOR_UNRESOLVED": (
                "Static inspection could not establish the operator. Add an explicit operator "
                "export to the frozen model before computing a theorem-level defect."
            ),
        }[decision],
    }


def main() -> None:
    args = parse_args()
    args.root = args.root.expanduser().resolve()
    for attribute in (
        "model_source",
        "training_source",
        "checkpoint",
        "validation_predictions",
        "graph_cache_root",
        "train_state",
        "out_dir",
    ):
        value = getattr(args, attribute).expanduser()
        if not value.is_absolute():
            value = (Path.cwd() / value).resolve()
        else:
            value = value.resolve()
        setattr(args, attribute, value)
    ensure_inputs(args)
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {args.out_dir}; use --overwrite")
    temporary = args.out_dir.with_name(args.out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(temporary)
    gate = GateConfig(
        context_steps=args.context_steps,
        anchors_per_recording=args.anchors_per_recording,
        max_recordings=args.max_recordings,
    )
    random.seed(gate.seed)
    np.random.seed(gate.seed)
    torch.manual_seed(gate.seed)
    device = torch.device(args.device)
    logger.info("Starting validation-only audit; no test/lockbox asset is read")
    logger.info("Output temporary directory: %s", temporary)

    source_manifest = []
    for label, path in [
        ("model_source", args.model_source),
        ("training_source", args.training_source),
        ("checkpoint", args.checkpoint),
        ("validation_predictions", args.validation_predictions),
        ("train_state", args.train_state),
    ]:
        source_manifest.append(
            {"label": label, "path": str(path), "sha256": sha256_file(path)}
        )
    pd.DataFrame(source_manifest).to_csv(temporary / "source_sha256.csv", index=False)
    write_json(temporary / "config.json", {**asdict(gate), "args": vars(args)})

    try:
        operator_audit = source_operator_audit(args.model_source)
        write_json(temporary / "model_source_operator_audit.json", operator_audit)
        model_module = import_module(args.model_source, "shared_rr_model_mechanism_audit")
        training_module = import_module(
            args.training_source, "shared_rr_training_mechanism_audit"
        )
        checkpoint = torch_load(args.checkpoint, device)
        state_dict, state_source = extract_state_dict(checkpoint)
        checkpoint_report = checkpoint_metadata(checkpoint)
        checkpoint_report["state_source"] = state_source
        checkpoint_report["state_shapes"] = {
            key: list(value.shape) for key, value in state_dict.items()
        }
        write_json(temporary / "checkpoint_schema.json", checkpoint_report)
        model, construction = build_model(
            model_module, training_module, checkpoint, state_dict, gate, device
        )
        write_json(temporary / "model_construction.json", construction)
        train_state = load_train_state(args.train_state)
        predictions = pd.read_csv(args.validation_predictions)
        split_columns = [column for column in predictions.columns if "split" in column.lower()]
        for column in split_columns:
            observed = set(predictions[column].dropna().astype(str).str.lower().unique())
            if observed and not observed.issubset({"val", "valid", "validation", "development", "dev"}):
                raise RuntimeError(
                    f"Validation file contains non-development split values in {column}: {observed}"
                )
        patient_col = first_existing_column(predictions, ("patient", "patient_id", "subject"))
        recording_col = first_existing_column(
            predictions, ("recording", "recording_stem", "file", "edf")
        )
        window_col = first_existing_column(
            predictions, ("window_index", "window_idx", "index")
        )
        retrieve_prob_col = first_existing_column(
            predictions,
            ("retrieve_probability", "retrieve_prob", "p_retrieve", "retrieve_prediction"),
        )
        reset_prob_col = first_existing_column(
            predictions, ("reset_probability", "reset_prob", "p_reset", "reset_prediction")
        )
        recording_keys = (
            predictions[[patient_col, recording_col]]
            .drop_duplicates()
            .sort_values([patient_col, recording_col])
            .head(gate.max_recordings)
        )
        reproduction_rows: list[dict[str, Any]] = []
        counterfactual_rows: list[dict[str, Any]] = []
        alignment_rows: list[dict[str, Any]] = []
        shape_audit: dict[str, Any] = {"recordings": []}
        rng = np.random.default_rng(gate.seed)
        hook_records: list[dict[str, Any]] = []

        for recording_number, row in enumerate(recording_keys.itertuples(index=False), start=1):
            patient = str(row[0])
            recording = str(row[1])
            logger.info("Recording %d/%d: %s %s", recording_number, len(recording_keys), patient, recording)
            pred_rows = validation_rows_for_recording(
                predictions, patient_col, recording_col, patient, recording
            )
            cache = load_recording(args.graph_cache_root, patient, recording, train_state)
            x = cache["X"]
            a = cache["A"]
            records, handles = register_leaf_hooks(model) if recording_number == 1 else ([], [])
            result = forward_by_contiguous_sequence(
                model,
                x,
                a,
                cache["sequence_id"],
                device,
            )
            remove_hooks(handles)
            hook_records.extend(records)
            state_name, node_states = choose_node_state(result, len(x), gate.nodes)
            shape_audit["recordings"].append(
                {
                    "patient": patient,
                    "recording": recording,
                    "X_shape": list(x.shape),
                    "A_shape": list(a.shape),
                    "output_shapes": result["raw_shapes"],
                    "input_was_batched": result["batched_input"],
                    "selected_node_state": state_name,
                    "selected_node_state_shape": (
                        None if node_states is None else list(node_states.shape)
                    ),
                }
            )
            row_indices, cache_indices = match_prediction_rows(pred_rows, cache, window_col)
            retrieve_model = sigmoid(logits_vector(result["retrieve_logits"], len(x)))
            reset_model = sigmoid(logits_vector(result["reset_logits"], len(x)))
            for original_index, cache_index in zip(row_indices, cache_indices):
                original = predictions.loc[original_index]
                reproduction_rows.append(
                    {
                        "patient": patient,
                        "recording": recording,
                        "window_index": int(cache["window_index"][cache_index]),
                        "retrieve_probability_frozen": float(original[retrieve_prob_col]),
                        "retrieve_probability_replayed": float(retrieve_model[cache_index]),
                        "retrieve_abs_error": abs(
                            float(original[retrieve_prob_col]) - float(retrieve_model[cache_index])
                        ),
                        "reset_probability_frozen": float(original[reset_prob_col]),
                        "reset_probability_replayed": float(reset_model[cache_index]),
                        "reset_abs_error": abs(
                            float(original[reset_prob_col]) - float(reset_model[cache_index])
                        ),
                    }
                )
            anchors = select_anchors(cache, cache_indices, gate.context_steps, gate.anchors_per_recording)
            for anchor_number, anchor in enumerate(anchors):
                # Replay from the true sequence start. A fixed
                # context truncation changes recurrent Retrieve state.
                start = sequence_run_start(
                    cache["sequence_id"],
                    int(anchor),
                )

                context_x = x[start : int(anchor) + 1]
                context_a = a[start : int(anchor) + 1]
                metrics, variants = run_counterfactual(
                    model, context_x, context_a, device, rng, gate
                )
                counterfactual_rows.append(
                    {
                        "patient": patient,
                        "recording": recording,
                        "anchor_number": anchor_number,
                        "anchor_cache_index": int(anchor),
                        "window_index": int(cache["window_index"][anchor]),
                        **{key: value for key, value in metrics.items() if key != "permutation"},
                    }
                )
                state_name_cf, state_sequence = choose_node_state(
                    variants["original"],
                    len(context_x),
                    gate.nodes,
                )
                if (
                    state_sequence is not None
                    and operator_audit["operator_classification"] != "unresolved"
                ):
                    l_prev = model_operator(
                        context_a[-2], operator_audit["operator_classification"]
                    )
                    l_curr = model_operator(
                        context_a[-1], operator_audit["operator_classification"]
                    )
                    m_prev = state_sequence[-2]
                    m_curr = state_sequence[-1]
                    omega = (l_curr - l_prev) @ m_prev
                    hidden_update = m_curr - m_prev
                    alignment_rows.append(
                        {
                            "patient": patient,
                            "recording": recording,
                            "anchor_number": anchor_number,
                            "window_index": int(cache["window_index"][anchor]),
                            "state_name": state_name_cf,
                            "omega_norm": float(np.linalg.norm(omega)),
                            "hidden_update_norm": float(np.linalg.norm(hidden_update)),
                            "omega_hidden_cosine": cosine(omega, hidden_update),
                            "operator_prev_norm": float(np.linalg.norm(l_prev, ord=2)),
                            "operator_curr_norm": float(np.linalg.norm(l_curr, ord=2)),
                        }
                    )

        reproduction = pd.DataFrame(reproduction_rows)
        counterfactual = pd.DataFrame(counterfactual_rows)
        alignment = pd.DataFrame(alignment_rows)
        if reproduction.empty:
            raise RuntimeError("No validation rows were reproduced")
        if counterfactual.empty:
            raise RuntimeError("No counterfactual anchors were generated")
        if alignment.empty:
            alignment = pd.DataFrame(
                columns=[
                    "patient",
                    "recording",
                    "anchor_number",
                    "window_index",
                    "state_name",
                    "omega_norm",
                    "hidden_update_norm",
                    "omega_hidden_cosine",
                ]
            )
        shape_audit["hook_output_shapes_first_recording"] = hook_records
        selected_names = [
            item["selected_node_state"]
            for item in shape_audit["recordings"]
            if item["selected_node_state"] is not None
        ]
        shape_audit["selected_node_state"] = (
            max(set(selected_names), key=selected_names.count) if selected_names else None
        )
        reproduction.to_csv(temporary / "validation_reproduction.csv", index=False)
        counterfactual.to_csv(temporary / "counterfactual_episode_results.csv", index=False)
        alignment.to_csv(temporary / "defect_hidden_alignment.csv", index=False)
        write_json(temporary / "state_shape_audit.json", shape_audit)
        decision = summarize_gate(
            reproduction, counterfactual, alignment, shape_audit, operator_audit, gate
        )
        write_json(temporary / "mechanism_gate_decision.json", decision)
        summary = {
            "created_utc": utc_now(),
            "scope": "development/validation only; no test or lockbox performance read",
            "recordings": int(len(recording_keys)),
            "validation_reproduction_rows": int(len(reproduction)),
            "counterfactual_anchors": int(len(counterfactual)),
            "alignment_anchors": int(len(alignment)),
            "actual_operator": operator_audit["operator_classification"],
            "selected_node_state": shape_audit["selected_node_state"],
            **decision,
        }
        write_json(temporary / "summary.json", summary)
        frozen_lines = [
            "# EEG model mechanism-alignment audit v1",
            "",
            f"Frozen at: {summary['created_utc']}",
            "",
            "Data boundary: development/validation assets only. No test or lockbox performance was read.",
            "",
            f"Decision: **{decision['decision']}**",
            "",
            f"Actual operator classification: `{summary['actual_operator']}`",
            f"Selected node state: `{summary['selected_node_state']}`",
            "",
            "## Gate checks",
            "",
        ]
        frozen_lines.extend(
            f"- {name}: {value}" for name, value in decision["checks"].items()
        )
        frozen_lines.extend(
            [
                "",
                "## Interpretation",
                "",
                decision["interpretation"],
                "",
                "No threshold, operator, state choice, or endpoint may be retuned using the opened EEG test replay.",
            ]
        )
        (temporary / "FROZEN_STATUS.md").write_text(
            "\n".join(frozen_lines) + "\n", encoding="utf-8"
        )
        logger.info("Decision: %s", decision["decision"])
    except Exception as exc:
        logger.exception("Audit failed")
        failure = {
            "created_utc": utc_now(),
            "decision": "AUDIT_BLOCKED_IMPLEMENTATION_OR_CONTRACT_ERROR",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "scope": "No test or lockbox performance read",
        }
        write_json(temporary / "failure.json", failure)
        (temporary / "FROZEN_STATUS.md").write_text(
            "# EEG mechanism audit blocked\n\n"
            f"Error: `{type(exc).__name__}: {exc}`\n\n"
            "No test or lockbox performance was read. Fix only the input/model contract; "
            "do not change the scientific gate thresholds.\n",
            encoding="utf-8",
        )
        raise
    finally:
        manifest = []
        for path in sorted(temporary.iterdir()):
            if path.is_file() and path.name != "output_sha256.csv":
                manifest.append(
                    {
                        "file": path.name,
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
        pd.DataFrame(manifest).to_csv(temporary / "output_sha256.csv", index=False)
        if args.out_dir.exists():
            shutil.rmtree(args.out_dir)
        os.replace(temporary, args.out_dir)
        print(f"Output: {args.out_dir}")


if __name__ == "__main__":
    main()
