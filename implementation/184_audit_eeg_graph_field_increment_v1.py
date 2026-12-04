#!/usr/bin/env python3
"""Frozen secondary audit of graph-specific EEG field predictability.

This program does not refit or select a model.  It reads only the frozen
development/validation outputs produced by script 183 and asks whether the
selected graph-field predictor improves on the already fitted stable-scalar
dynamics baseline.  The distinction matters: improvement over persistence can
come from scalar damping alone and is not, by itself, evidence for graph-field
dynamics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIELD_ROOT = ROOT / "results" / "eeg_covariant_field_predictability_v1"
DEFAULT_OUT = ROOT / "results" / "eeg_graph_field_increment_audit_v1"
SOURCE_GO = "GO_EEG_FIELD_PREDICTABLE_DEVELOPMENT_ONLY"
REQUIRED_MODELS = ("persistence", "stable_scalar", "selected_graph_field")
EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the frozen graph-specific increment over stable-scalar EEG "
            "field dynamics without refitting or reading protected outcomes."
        )
    )
    parser.add_argument("--field-root", type=Path, default=DEFAULT_FIELD_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260722)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected_path(path: Path, label: str) -> None:
    lowered = [part.lower() for part in path.parts]
    if any(part in {"test", "testing", "lockbox", "protected"} for part in lowered):
        raise RuntimeError(f"Refusing protected {label}: {path}")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str)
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


def configure_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("eeg_graph_field_increment_audit_v1")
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


def validate_source_manifest(root: Path) -> tuple[bool, list[str]]:
    path = root / "output_sha256_manifest.json"
    if not path.exists():
        return False, ["output_sha256_manifest.json is missing"]
    manifest = read_json(path)
    errors: list[str] = []
    for name, expected in manifest.items():
        source = root / str(name)
        if not source.exists():
            errors.append(f"missing: {name}")
            continue
        actual = sha256_file(source)
        if actual != str(expected):
            errors.append(f"sha256 mismatch: {name}")
    return not errors, errors


def paired_bootstrap(
    frame: pd.DataFrame,
    column: str,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    values = frame[column].to_numpy(dtype=np.float64)
    if len(values) == 0 or not np.isfinite(values).all():
        raise RuntimeError(f"Invalid bootstrap values for {column}")
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        indices = rng.integers(0, len(values), size=len(values))
        draws[replicate] = float(values[indices].mean())
    return {
        "recordings": int(len(values)),
        "point_mean": float(values.mean()),
        "median": float(np.median(values)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "positive_recording_fraction": float(np.mean(values > 0.0)),
        "ci_lower_95": float(np.quantile(draws, 0.025)),
        "ci_upper_95": float(np.quantile(draws, 0.975)),
        "favorable_bootstrap_fraction": float(np.mean(draws > 0.0)),
        "replicates": int(replicates),
        "seed": int(seed),
    }


def metric_row(metrics: pd.DataFrame, model: str) -> pd.Series:
    selected = metrics.loc[metrics["model"].eq(model)]
    if len(selected) != 1:
        raise RuntimeError(f"Expected exactly one metric row for {model}")
    return selected.iloc[0]


def main() -> None:
    args = parse_args()
    if args.bootstrap_replicates <= 0:
        raise ValueError("bootstrap-replicates must be positive")
    field_root = resolve(args.field_root)
    output = resolve(args.out_dir)
    refuse_protected_path(field_root, "field root")
    refuse_protected_path(output, "output")

    required = (
        "summary.json",
        "config.json",
        "selected_field_model.json",
        "validation_model_metrics.csv",
        "validation_recording_metrics.csv",
        "output_sha256_manifest.json",
    )
    for name in required:
        if not (field_root / name).exists():
            raise FileNotFoundError(field_root / name)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    logger = configure_logger(output / "run.log")

    source_summary = read_json(field_root / "summary.json")
    config = read_json(field_root / "config.json")
    model = read_json(field_root / "selected_field_model.json")
    manifest_valid, manifest_errors = validate_source_manifest(field_root)
    source_hard_checks = source_summary.get("hard_checks", {})
    if source_summary.get("decision") != SOURCE_GO:
        raise RuntimeError(
            f"Source field gate is not GO: {source_summary.get('decision')}"
        )
    if not source_hard_checks or not all(bool(value) for value in source_hard_checks.values()):
        raise RuntimeError("Source field gate hard checks are incomplete")
    if not manifest_valid:
        raise RuntimeError(f"Source manifest failed: {manifest_errors}")

    metrics = pd.read_csv(field_root / "validation_model_metrics.csv")
    recording = pd.read_csv(field_root / "validation_recording_metrics.csv")
    missing_models = set(REQUIRED_MODELS) - set(metrics["model"].astype(str))
    if missing_models:
        raise RuntimeError(f"Missing validation models: {sorted(missing_models)}")

    subsets: dict[str, pd.DataFrame] = {}
    for name in REQUIRED_MODELS:
        subset = recording.loc[recording["model"].eq(name)].copy()
        if subset.duplicated(["patient", "recording"]).any():
            raise RuntimeError(f"Duplicate recording rows for {name}")
        subsets[name] = subset
    paired = subsets["persistence"].merge(
        subsets["stable_scalar"],
        on=["patient", "recording"],
        suffixes=("_persistence", "_scalar"),
        validate="one_to_one",
    ).merge(
        subsets["selected_graph_field"],
        on=["patient", "recording"],
        validate="one_to_one",
    )
    paired = paired.rename(
        columns={
            "normalized_mse": "normalized_mse_graph",
            "cosine": "cosine_graph",
            "squared_error": "squared_error_graph",
            "target_energy": "target_energy_graph",
            "transitions": "transitions_graph",
            "model": "model_graph",
        }
    )
    paired["scalar_gain_over_persistence"] = (
        paired["normalized_mse_persistence"] - paired["normalized_mse_scalar"]
    )
    paired["graph_increment_over_scalar"] = (
        paired["normalized_mse_scalar"] - paired["normalized_mse_graph"]
    )
    paired["total_graph_gain_over_persistence"] = (
        paired["normalized_mse_persistence"] - paired["normalized_mse_graph"]
    )
    paired["graph_cosine_increment_over_scalar"] = (
        paired["cosine_graph"] - paired["cosine_scalar"]
    )

    persistence = metric_row(metrics, "persistence")
    scalar = metric_row(metrics, "stable_scalar")
    graph = metric_row(metrics, "selected_graph_field")
    decomposition = {
        "pooled": {
            "scalar_gain_over_persistence": float(
                persistence["pooled_normalized_mse"]
                - scalar["pooled_normalized_mse"]
            ),
            "graph_increment_over_scalar": float(
                scalar["pooled_normalized_mse"] - graph["pooled_normalized_mse"]
            ),
            "total_graph_gain_over_persistence": float(
                persistence["pooled_normalized_mse"]
                - graph["pooled_normalized_mse"]
            ),
        },
        "macro_recording": {
            "scalar_gain_over_persistence": float(
                persistence["macro_recording_normalized_mse"]
                - scalar["macro_recording_normalized_mse"]
            ),
            "graph_increment_over_scalar": float(
                scalar["macro_recording_normalized_mse"]
                - graph["macro_recording_normalized_mse"]
            ),
            "total_graph_gain_over_persistence": float(
                persistence["macro_recording_normalized_mse"]
                - graph["macro_recording_normalized_mse"]
            ),
        },
        "macro_recording_cosine_increment_over_scalar": float(
            graph["macro_recording_cosine"] - scalar["macro_recording_cosine"]
        ),
    }
    for level in ("pooled", "macro_recording"):
        total = decomposition[level]["total_graph_gain_over_persistence"]
        increment = decomposition[level]["graph_increment_over_scalar"]
        decomposition[level]["graph_share_of_total_gain"] = (
            float(increment / total) if abs(total) > EPS else float("nan")
        )
        decomposition[level]["relative_graph_gain_over_scalar"] = float(
            increment
            / max(
                float(
                    scalar[
                        "pooled_normalized_mse"
                        if level == "pooled"
                        else "macro_recording_normalized_mse"
                    ]
                ),
                EPS,
            )
        )

    graph_bootstrap = paired_bootstrap(
        paired,
        "graph_increment_over_scalar",
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    scalar_bootstrap = paired_bootstrap(
        paired,
        "scalar_gain_over_persistence",
        args.bootstrap_replicates,
        args.bootstrap_seed + 1,
    )
    cosine_bootstrap = paired_bootstrap(
        paired,
        "graph_cosine_increment_over_scalar",
        args.bootstrap_replicates,
        args.bootstrap_seed + 2,
    )

    selected_order = int(model["order"])
    selected_alpha = float(model["alpha"])
    graph_orders = [int(value) for value in config["graph_orders"]]
    ridge_grid = [float(value) for value in config["ridge_grid"]]
    order_at_upper_boundary = selected_order == max(graph_orders)
    alpha_at_lower_boundary = selected_alpha == min(ridge_grid)
    coefficients = np.asarray(model["coefficient"], dtype=np.float64)
    feature_order = [str(value) for value in model["feature_order"]]
    if coefficients.ndim != 1 or len(coefficients) != len(feature_order):
        raise RuntimeError("Selected coefficient/feature schema mismatch")
    structural_coefficients = coefficients[1:]
    coefficient_audit = {
        "feature_order": feature_order,
        "coefficients": coefficients.tolist(),
        "response_coefficient": float(coefficients[0]),
        "structural_coefficients": structural_coefficients.tolist(),
        "structural_coefficient_l2": float(np.linalg.norm(structural_coefficients)),
        "structural_coefficient_nonzero": bool(
            np.linalg.norm(structural_coefficients) > 1.0e-12
        ),
    }

    pooled_increment = decomposition["pooled"]["graph_increment_over_scalar"]
    macro_increment = decomposition["macro_recording"][
        "graph_increment_over_scalar"
    ]
    point_pass = bool(
        pooled_increment > 0.0
        and macro_increment > 0.0
        and graph_bootstrap["positive_recording_fraction"] >= 0.60
        and coefficient_audit["structural_coefficient_nonzero"]
    )
    block_pass = bool(graph_bootstrap["ci_lower_95"] > 0.0)
    if point_pass and block_pass and order_at_upper_boundary:
        decision = (
            "GO_EEG_GRAPH_FIELD_INCREMENT_DEVELOPMENT_ONLY_"
            "GRID_CLOSURE_REQUIRED"
        )
    elif point_pass and block_pass:
        decision = "GO_EEG_GRAPH_FIELD_INCREMENT_DEVELOPMENT_ONLY"
    elif point_pass:
        decision = "BOUNDARY_EEG_GRAPH_FIELD_POINT_INCREMENT_NOT_BLOCK_STABLE"
    else:
        decision = "BOUNDARY_EEG_GRAPH_FIELD_NO_INCREMENT_OVER_SCALAR"

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "Frozen secondary audit of EEG development/validation field outputs; "
            "no refit, model selection, tensor, label, future loss, opened test, "
            "or lockbox performance read"
        ),
        "decision": decision,
        "source_decision": source_summary["decision"],
        "source_created_utc": source_summary.get("created_utc"),
        "recordings": int(len(paired)),
        "selected_order": selected_order,
        "selected_alpha": selected_alpha,
        "order_at_upper_grid_boundary": order_at_upper_boundary,
        "alpha_at_lower_grid_boundary": alpha_at_lower_boundary,
        "decomposition": decomposition,
        "graph_increment_recording_bootstrap": graph_bootstrap,
        "scalar_gain_recording_bootstrap": scalar_bootstrap,
        "graph_cosine_increment_recording_bootstrap": cosine_bootstrap,
        "coefficient_audit": coefficient_audit,
        "hard_checks": {
            "source_decision_go": True,
            "source_hard_checks_all_passed": True,
            "source_manifest_valid": manifest_valid,
            "frozen_outputs_only": True,
            "no_refit_or_model_selection": True,
            "no_mechanism_tensor_read": True,
            "no_label_or_future_loss_read": True,
            "no_test_or_lockbox_performance_read": True,
            "paired_recording_rows_complete": len(paired) > 0,
        },
        "empirical_checks": {
            "pooled_graph_increment_positive": pooled_increment > 0.0,
            "macro_graph_increment_positive": macro_increment > 0.0,
            "graph_increment_positive_recording_fraction_at_least_0_60": (
                graph_bootstrap["positive_recording_fraction"] >= 0.60
            ),
            "graph_increment_bootstrap_ci_lower_positive": block_pass,
            "structural_coefficient_nonzero": coefficient_audit[
                "structural_coefficient_nonzero"
            ],
        },
        "next_gate": (
            "Close graph-order selection on fit-only assets because the selected "
            "order is at the original grid boundary; then test whether the "
            "predicted field is dynamically observable through the frozen EEG "
            "hidden state and logit without reading labels or future loss."
            if order_at_upper_boundary
            else
            "Test whether the predicted field is dynamically observable through "
            "the frozen EEG hidden state and logit without reading labels or "
            "future loss."
        ),
        "claim_boundary": (
            "A positive result isolates structure-aware temporal prediction beyond "
            "scalar damping. It is a mechanism result, not clinical-risk evidence, "
            "and it cannot revise the opened EEG V1 boundary."
        ),
    }

    paired.to_csv(output / "paired_recording_decomposition.csv", index=False)
    write_json(output / "summary.json", summary)
    write_json(
        output / "config.json",
        {
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.bootstrap_seed,
            "source_root": str(field_root),
            "source_summary_sha256": sha256_file(field_root / "summary.json"),
            "source_model_sha256": sha256_file(
                field_root / "selected_field_model.json"
            ),
        },
    )
    write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = f"""# EEG graph-field incremental audit v1

Created at: {summary['created_utc']}

Decision: **{decision}**

This audit used only the frozen validation aggregates from stage 183.  It did
not refit a model or read tensors, labels, future loss, opened test, or lockbox
performance.

- Recordings: {len(paired)}
- Selected graph order: {selected_order}
- Order at original grid upper boundary: {order_at_upper_boundary}
- Pooled graph increment over stable scalar: {pooled_increment:.12g}
- Macro-recording graph increment over stable scalar: {macro_increment:.12g}
- Relative pooled graph gain over stable scalar: {decomposition['pooled']['relative_graph_gain_over_scalar']:.12g}
- Graph share of total pooled gain over persistence: {decomposition['pooled']['graph_share_of_total_gain']:.12g}
- Paired recording bootstrap 95% CI: [{graph_bootstrap['ci_lower_95']:.12g}, {graph_bootstrap['ci_upper_95']:.12g}]
- Positive recording fraction: {graph_bootstrap['positive_recording_fraction']:.12g}

A positive result isolates graph-aware prediction beyond scalar damping.  It is
still a mechanism result rather than a natural clinical-risk result.  If the
selected order remains at the original upper boundary, fit-only grid closure is
required before freezing the graph-field architecture.
"""
    (output / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    logger.info(
        "Decision=%s graph_increment=%.6g CI=[%.6g, %.6g]",
        decision,
        macro_increment,
        graph_bootstrap["ci_lower_95"],
        graph_bootstrap["ci_upper_95"],
    )
    manifest: dict[str, str] = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            manifest[path.name] = sha256_file(path)
    write_json(output / "output_sha256_manifest.json", manifest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
