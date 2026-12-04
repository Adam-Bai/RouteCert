from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "implementation" / "129_audit_eeg_model_mechanism_alignment_v1.py"
AUDIT_ROOT = ROOT / "results" / "eeg_model_mechanism_alignment_audit_v1"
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
DEFAULT_OUT = ROOT / "results" / "eeg_mechanism_aligned_contract_v1"
HORIZONS = (15, 30, 60)
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a development/validation-only EEG mechanism contract from the "
            "frozen SharedRetrieveResetModel. No test or lockbox asset is read."
        )
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--audit-script", type=Path, default=AUDIT_SCRIPT)
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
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
    parser.add_argument("--warmup-steps", type=int, default=64)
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


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def configure_logging(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("eeg_mechanism_contract")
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


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_test_path(path: Path, label: str) -> None:
    parts = [part.lower() for part in path.parts]
    name = path.name.lower()
    if (
        any(part in {"test", "testing", "lockbox"} for part in parts)
        or name.startswith("test_")
        or "test_predictions" in name
        or "lockbox" in name
    ):
        raise RuntimeError(f"Refusing {label} test/lockbox path: {path}")


def first_column(frame: pd.DataFrame, aliases: tuple[str, ...]) -> str:
    lower = {column.lower(): column for column in frame.columns}
    for alias in aliases:
        if alias in frame.columns:
            return alias
        if alias.lower() in lower:
            return lower[alias.lower()]
    raise KeyError(f"Missing aliases {aliases}; columns={list(frame.columns)}")


def safe_norm(array: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(array, dtype=np.float64)))


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if denominator <= EPS:
        return float("nan")
    return float(np.dot(x, y) / denominator)


def development_role(relative_position: float) -> str:
    if relative_position < 0.50:
        return "adapter_fit"
    if relative_position < 0.75:
        return "adapter_validation"
    return "adapter_calibration"


def main() -> None:
    args = parse_args()
    for attribute in (
        "root",
        "audit_script",
        "audit_root",
        "model_source",
        "training_source",
        "checkpoint",
        "validation_predictions",
        "graph_cache_root",
        "train_state",
        "out_dir",
    ):
        setattr(args, attribute, resolve(getattr(args, attribute)))

    for label, path in (
        ("audit script", args.audit_script),
        ("audit root", args.audit_root),
        ("model source", args.model_source),
        ("training source", args.training_source),
        ("checkpoint", args.checkpoint),
        ("validation predictions", args.validation_predictions),
        ("graph cache", args.graph_cache_root),
        ("train state", args.train_state),
    ):
        refuse_test_path(path, label)
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")

    gate_path = args.audit_root / "mechanism_gate_decision.json"
    summary_path = args.audit_root / "summary.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    audit_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if gate.get("decision") != "GO_REUSE_OLD_MODEL" or not all(
        gate.get("checks", {}).values()
    ):
        raise RuntimeError(f"Frozen mechanism gate is not reusable: {gate}")

    temporary = args.out_dir.with_name(args.out_dir.name + ".tmp")
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {args.out_dir}; use --overwrite")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(temporary)
    logger.info("Starting validation-only mechanism contract export")
    logger.info("Frozen mechanism gate: GO_REUSE_OLD_MODEL")

    audit = import_module(args.audit_script, "eeg_audit_v11_for_contract")
    model_module = audit.import_module(args.model_source, "shared_rr_model_contract")
    training_module = audit.import_module(args.training_source, "shared_rr_training_contract")
    device = torch.device(args.device)
    checkpoint = audit.torch_load(args.checkpoint, device)
    state_dict, _ = audit.extract_state_dict(checkpoint)
    gate_config = audit.GateConfig()
    model, model_construction = audit.build_model(
        model_module,
        training_module,
        checkpoint,
        state_dict,
        gate_config,
        device,
    )
    train_state = audit.load_train_state(args.train_state)
    predictions = pd.read_csv(args.validation_predictions)
    patient_col = first_column(predictions, ("patient", "patient_id", "subject"))
    recording_col = first_column(
        predictions, ("recording", "recording_stem", "file", "edf")
    )
    window_col = first_column(predictions, ("window_index", "window_idx", "index"))
    label_col = first_column(predictions, ("label", "target", "y_true", "seizure_label"))
    retrieve_col = first_column(
        predictions,
        ("retrieve_probability", "retrieve_prob", "p_retrieve", "retrieve_prediction"),
    )
    reset_col = first_column(
        predictions, ("reset_probability", "reset_prob", "p_reset", "reset_prediction")
    )
    operator_classification = str(audit_summary["actual_operator"])
    if operator_classification != "internally_normalized_adjacency":
        raise RuntimeError(
            "This frozen v1 contract expects internally_normalized_adjacency; got "
            + operator_classification
        )

    source_rows = []
    for label, path in (
        ("audit_script", args.audit_script),
        ("gate_decision", gate_path),
        ("audit_summary", summary_path),
        ("model_source", args.model_source),
        ("training_source", args.training_source),
        ("checkpoint", args.checkpoint),
        ("validation_predictions", args.validation_predictions),
        ("train_state", args.train_state),
    ):
        source_rows.append({"label": label, "path": str(path), "sha256": sha256_file(path)})
    pd.DataFrame(source_rows).to_csv(temporary / "source_sha256.csv", index=False)

    contract_rows: list[dict[str, Any]] = []
    tensor_rows: list[dict[str, Any]] = []
    tensor_store: dict[str, list[np.ndarray]] = {
        "M_prev": [],
        "U_current_reset": [],
        "evidence_current": [],
        "M_retrieve_current": [],
        "L_prev": [],
        "L_current": [],
        "omega_prior": [],
        "unit_projection": [],
    }
    reproduction_errors: list[float] = []
    recording_keys = (
        predictions[[patient_col, recording_col]]
        .drop_duplicates()
        .sort_values([patient_col, recording_col])
    )

    for number, pair in enumerate(recording_keys.itertuples(index=False), start=1):
        patient, recording = str(pair[0]), str(pair[1])
        logger.info("Recording %d/%d: %s %s", number, len(recording_keys), patient, recording)
        selected = predictions.loc[
            predictions[patient_col].astype(str).eq(patient)
            & predictions[recording_col].astype(str).eq(recording)
        ].copy()
        cache = audit.load_recording(
            args.graph_cache_root, patient, recording, train_state
        )
        x, adjacency = cache["X"], cache["A"]
        result = audit.forward_by_contiguous_sequence(
            model, x, adjacency, cache["sequence_id"], device
        )
        evidence = audit.node_state_sequence(result["evidence"], len(x), gate_config.nodes)
        reset_states = audit.node_state_sequence(
            result["reset_states"], len(x), gate_config.nodes
        )
        retrieve_states = audit.node_state_sequence(
            result["retrieve_states"], len(x), gate_config.nodes
        )
        if evidence is None or reset_states is None or retrieve_states is None:
            raise RuntimeError(
                f"Node-state contract missing at {patient}/{recording}: "
                f"evidence={None if evidence is None else evidence.shape}, "
                f"reset={None if reset_states is None else reset_states.shape}, "
                f"retrieve={None if retrieve_states is None else retrieve_states.shape}"
            )
        retrieve_probability = audit.sigmoid(
            audit.logits_vector(result["retrieve_logits"], len(x))
        )
        reset_probability = audit.sigmoid(
            audit.logits_vector(result["reset_logits"], len(x))
        )
        label = np.full(len(x), np.nan, dtype=np.float64)
        frozen_retrieve = np.full(len(x), np.nan, dtype=np.float64)
        frozen_reset = np.full(len(x), np.nan, dtype=np.float64)
        row_indices, cache_indices = audit.match_prediction_rows(selected, cache, window_col)
        for original_index, cache_index in zip(row_indices, cache_indices):
            original = predictions.loc[original_index]
            label[cache_index] = float(original[label_col])
            frozen_retrieve[cache_index] = float(original[retrieve_col])
            frozen_reset[cache_index] = float(original[reset_col])
            reproduction_errors.extend(
                [
                    abs(retrieve_probability[cache_index] - frozen_retrieve[cache_index]),
                    abs(reset_probability[cache_index] - frozen_reset[cache_index]),
                ]
            )

        for run_number, (run_start, run_stop) in enumerate(
            audit.contiguous_sequence_runs(cache["sequence_id"])
        ):
            first_anchor = run_start + max(args.warmup_steps, 1)
            usable_length = max(run_stop - run_start - 1, 1)
            for horizon in HORIZONS:
                for anchor in range(first_anchor, run_stop - horizon, horizon):
                    future_slice = slice(anchor + 1, anchor + horizon + 1)
                    if not (
                        np.isfinite(label[future_slice]).all()
                        and np.isfinite(retrieve_probability[future_slice]).all()
                        and np.isfinite(reset_probability[future_slice]).all()
                    ):
                        continue
                    l_prev = audit.model_operator(
                        adjacency[anchor - 1], operator_classification
                    )
                    l_current = audit.model_operator(
                        adjacency[anchor], operator_classification
                    )
                    m_prev = retrieve_states[anchor - 1]
                    m_current = retrieve_states[anchor]
                    u_current = reset_states[anchor]
                    evidence_current = evidence[anchor]
                    defect = l_current - l_prev
                    omega = defect @ m_prev
                    unit_projection = l_current.T @ omega
                    hidden_update = m_current - m_prev
                    retrieve_future_loss = float(
                        np.mean(
                            np.square(retrieve_probability[future_slice] - label[future_slice])
                        )
                    )
                    reset_future_loss = float(
                        np.mean(
                            np.square(reset_probability[future_slice] - label[future_slice])
                        )
                    )
                    relative_position = float((anchor - run_start) / usable_length)
                    tensor_index = len(tensor_rows)
                    tensor_rows.append(
                        {
                            "tensor_index": tensor_index,
                            "patient": patient,
                            "recording": recording,
                            "run_number": run_number,
                            "anchor_cache_index": anchor,
                            "window_index": int(cache["window_index"][anchor]),
                            "horizon": horizon,
                        }
                    )
                    for name, value in (
                        ("M_prev", m_prev),
                        ("U_current_reset", u_current),
                        ("evidence_current", evidence_current),
                        ("M_retrieve_current", m_current),
                        ("L_prev", l_prev),
                        ("L_current", l_current),
                        ("omega_prior", omega),
                        ("unit_projection", unit_projection),
                    ):
                        tensor_store[name].append(np.asarray(value, dtype=np.float32))
                    contract_rows.append(
                        {
                            "tensor_index": tensor_index,
                            "domain": "eeg_chbmit",
                            "analysis_scope": "development_validation_only",
                            "patient": patient,
                            "recording": recording,
                            "run_number": run_number,
                            "sequence_id": str(cache["sequence_id"][anchor]),
                            "anchor_cache_index": anchor,
                            "window_index": int(cache["window_index"][anchor]),
                            "horizon_windows": horizon,
                            "relative_recording_position": relative_position,
                            "development_role": development_role(relative_position),
                            "transport_type": "stable_core18_identity",
                            "operator_type": operator_classification,
                            "state_type": "retrieve_states_18x64",
                            "current_observation_state": "reset_states_18x64",
                            "operator_defect_fro": safe_norm(defect),
                            "omega_prior_fro": safe_norm(omega),
                            "omega_prior_relative": safe_norm(omega) / max(safe_norm(m_prev), EPS),
                            "unit_projection_fro": safe_norm(unit_projection),
                            "unit_projection_relative": safe_norm(unit_projection)
                            / max(safe_norm(m_prev), EPS),
                            "hidden_update_fro": safe_norm(hidden_update),
                            "omega_hidden_cosine": cosine(omega, hidden_update),
                            "reset_reference_displacement_fro": safe_norm(u_current - m_prev),
                            "retrieve_reset_state_disagreement_fro": safe_norm(
                                m_current - u_current
                            ),
                            "historical_retrieve_probability": float(
                                retrieve_probability[anchor - 1]
                            ),
                            "historical_confidence": float(
                                abs(2.0 * retrieve_probability[anchor - 1] - 1.0)
                            ),
                            "current_retrieve_probability": float(
                                retrieve_probability[anchor]
                            ),
                            "current_confidence": float(
                                abs(2.0 * retrieve_probability[anchor] - 1.0)
                            ),
                            "current_branch_probability_disagreement": float(
                                abs(retrieve_probability[anchor] - reset_probability[anchor])
                            ),
                            "future_retrieve_brier_absolute": retrieve_future_loss,
                            "future_reset_brier_absolute": reset_future_loss,
                            "future_reset_minus_retrieve_brier": reset_future_loss
                            - retrieve_future_loss,
                        }
                    )

    contract = pd.DataFrame(contract_rows)
    tensor_manifest = pd.DataFrame(tensor_rows)
    if contract.empty:
        raise RuntimeError("No eligible non-overlapping mechanism episodes were exported")
    reproduction_max = float(np.max(reproduction_errors))
    if reproduction_max > 5e-5:
        raise RuntimeError(
            f"Frozen validation predictions were not reproduced: max={reproduction_max}"
        )
    contract.to_csv(temporary / "validation_mechanism_contract.csv", index=False)
    tensor_manifest.to_csv(temporary / "tensor_manifest.csv", index=False)
    np.savez_compressed(
        temporary / "mechanism_anchor_tensors.npz",
        **{
            name: np.stack(values, axis=0)
            for name, values in tensor_store.items()
        },
    )
    recording_summary = (
        contract.groupby(["patient", "recording", "horizon_windows"], sort=True)
        .agg(
            episodes=("tensor_index", "size"),
            median_omega=("omega_prior_fro", "median"),
            median_projection=("unit_projection_fro", "median"),
            median_future_retrieve_brier=("future_retrieve_brier_absolute", "median"),
        )
        .reset_index()
    )
    recording_summary.to_csv(temporary / "recording_summary.csv", index=False)
    field_dictionary = {
        "primary_reliability_endpoint": (
            "future_retrieve_brier_absolute: strictly future absolute loss of the frozen "
            "Retrieve inference path; it is not a Retrieve-vs-Reset utility label"
        ),
        "secondary_utility_endpoint": (
            "future_reset_minus_retrieve_brier: reported separately and never used as the "
            "primary reliability target"
        ),
        "M_prev": "retrieve_states[t-1], shape 18x64",
        "U_current_reset": "reset_states[t], current-only frozen-model reference, shape 18x64",
        "L_prev_L_current": "frozen internally normalized adjacency operators, shape 18x18",
        "omega_prior": "(L_current-L_prev) M_prev under Core18 identity transport",
        "unit_projection": (
            "L_current^T omega with Pi=I and nu=1; diagnostic only. It is not named an "
            "exact posterior gradient until the convex adapter freezes Pi and nu"
        ),
        "anchor_rule": (
            "within every contiguous sequence, skip 64 steps and use horizon-spaced anchors; "
            "future intervals do not overlap within a horizon"
        ),
        "development_roles": (
            "chronological within-sequence positions: first 50% fit, next 25% validation, "
            "final 25% calibration"
        ),
    }
    write_json(temporary / "field_dictionary.json", field_dictionary)
    summary = {
        "created_utc": utc_now(),
        "scope": "development/validation only; no test or lockbox performance read",
        "mechanism_gate": gate["decision"],
        "operator": operator_classification,
        "historical_state": "retrieve_states[t-1], 18x64",
        "current_reference_state": "reset_states[t], 18x64",
        "transport": "Core18 identity",
        "horizons": list(HORIZONS),
        "rows": int(len(contract)),
        "recordings": int(contract[["patient", "recording"]].drop_duplicates().shape[0]),
        "rows_by_horizon": {
            str(int(key)): int(value)
            for key, value in contract["horizon_windows"].value_counts().sort_index().items()
        },
        "rows_by_role": {
            str(key): int(value)
            for key, value in contract["development_role"].value_counts().items()
        },
        "validation_reproduction_max_abs_error": reproduction_max,
        "model_construction": model_construction,
        "next_step": (
            "Fit the strong-convex graph-memory posterior on adapter_fit, choose lambda/nu "
            "on adapter_validation, and freeze B/epsilon/m/risk thresholds on "
            "adapter_calibration. Do not read the opened EEG test replay."
        ),
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            "warmup_steps": args.warmup_steps,
            "horizons": list(HORIZONS),
            "device": args.device,
            "operator": operator_classification,
            "pi": "not yet frozen",
            "nu": "not yet frozen",
            "lambda": "not yet frozen",
        },
    )
    status = [
        "# EEG mechanism-aligned contract v1",
        "",
        f"Frozen at: {summary['created_utc']}",
        "",
        "Data boundary: development/validation assets only. No test or lockbox performance was read.",
        "",
        "- Mechanism gate: GO_REUSE_OLD_MODEL",
        f"- Operator: {operator_classification}",
        "- Historical state: retrieve_states[t-1], 18x64",
        "- Current reference: reset_states[t], 18x64",
        "- Transport: Core18 identity",
        f"- Contract rows: {len(contract)}",
        f"- Validation reproduction max error: {reproduction_max:.12g}",
        "",
        "The exported unit projection is diagnostic. Exact z, curvature, and risk certificates "
        "are created only after the strong-convex adapter parameters are frozen.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
        },
    )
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
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, args.out_dir)
    logger.info("Contract rows: %d", len(contract))
    print(json.dumps(summary, indent=2, default=str))
    print(f"Output: {args.out_dir}")


if __name__ == "__main__":
    main()
