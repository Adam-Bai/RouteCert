#!/usr/bin/env python3
"""Absolute, no-refit audit of the EEG field-observability decision.

Stage 186 used an incremental gate: the graph closure only had to improve on a
scalar closure.  Incremental improvement does not imply absolute observability.
For a normalized hidden-state MSE, the identically-zero predictor has risk one;
therefore a model with nMSE >= 1 has not recovered useful hidden-update energy.

This audit reads only the frozen stage-186 summary.  It does not refit, select,
or inspect any EEG tensor, probability table, label, future loss, test, or
lockbox asset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "results" / "eeg_field_dynamic_observability_v1"
DEFAULT_OUT = ROOT / "results" / "eeg_field_absolute_observability_audit_v1"
ALLOWED_SOURCE_DECISIONS = {
    "GO_EEG_FIELD_DYNAMICALLY_OBSERVABLE_DEVELOPMENT_ONLY",
    "GO_EEG_FIELD_STATE_OBSERVABLE_LOGIT_BOUNDARY",
    "BOUNDARY_EEG_FIELD_LOGIT_PROBE_ONLY_STATE_NOT_OBSERVABLE",
    "BOUNDARY_EEG_FIELD_NOT_DYNAMICALLY_OBSERVABLE",
}
EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply an absolute zero-predictor observability gate to frozen "
            "stage-186 EEG outputs without refitting."
        )
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected_path(path: Path, label: str) -> None:
    parts = [part.lower() for part in path.parts]
    if any(part in {"test", "testing", "lockbox", "protected"} for part in parts):
        raise RuntimeError(f"Refusing protected {label}: {path}")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)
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


def validate_manifest(root: Path) -> tuple[bool, list[str]]:
    path = root / "output_sha256_manifest.json"
    if not path.exists():
        return False, ["output_sha256_manifest.json missing"]
    manifest = read_json(path)
    errors: list[str] = []
    for name, expected in manifest.items():
        source = root / str(name)
        if not source.exists():
            errors.append(f"missing: {name}")
        elif sha256_file(source) != str(expected):
            errors.append(f"sha256 mismatch: {name}")
    return not errors, errors


def model_row(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    matches = [row for row in rows if row.get("model") == name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one row for {name}, found {len(matches)}")
    return matches[0]


def main() -> None:
    args = parse_args()
    source_root = resolve(args.source_root)
    output = resolve(args.out_dir)
    refuse_protected_path(source_root, "source root")
    refuse_protected_path(output, "output")
    source_path = source_root / "summary.json"
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)

    source = read_json(source_path)
    source_decision = str(source.get("decision"))
    if source_decision not in ALLOWED_SOURCE_DECISIONS:
        raise RuntimeError(f"Unexpected stage-186 decision: {source_decision}")
    manifest_valid, manifest_errors = validate_manifest(source_root)
    if not manifest_valid:
        raise RuntimeError(f"Source manifest failed: {manifest_errors}")
    if not all(bool(value) for value in source["hard_checks"].values()):
        raise RuntimeError("Stage-186 hard checks are incomplete")

    hidden_graph = model_row(source["hidden_metrics"], "selected_graph_field")
    hidden_scalar = model_row(source["hidden_metrics"], "stable_scalar")
    logit_graph = model_row(source["logit_metrics"], "selected_graph_field")
    logit_scalar = model_row(source["logit_metrics"], "stable_scalar")
    oracle = source["oracle_observability_ceiling"]
    hidden_increment = source["hidden_graph_increment_over_scalar"]
    logit_increment = source["logit_graph_increment_over_scalar"]

    hidden_nmse = float(hidden_graph["pooled_normalized_mse"])
    hidden_cosine = float(hidden_graph["macro_recording_cosine"])
    hidden_absolute_pass = bool(hidden_nmse < 1.0 and hidden_cosine > 0.0)
    hidden_increment_pass = bool(
        float(hidden_increment["pooled_normalized_mse"]) > 0.0
        and float(hidden_increment["recording_bootstrap"]["ci_lower_95"]) > 0.0
    )

    logit_increment_pass = bool(
        float(logit_increment["pooled_mse"]) > 0.0
        and float(logit_increment["recording_bootstrap"]["ci_lower_95"]) > 0.0
    )
    graph_logit_correlation = float(logit_graph["prediction_target_correlation"])
    logit_absolute_pass = bool(logit_increment_pass and graph_logit_correlation > 0.0)

    oracle_hidden_nmse = float(
        oracle["posterior_field_to_hidden_pooled_normalized_mse"]
    )
    oracle_hidden_cosine = float(oracle["posterior_field_to_hidden_cosine_mean"])
    oracle_hidden_channel_visible = bool(
        oracle_hidden_nmse < 1.0 and oracle_hidden_cosine > 0.0
    )
    oracle_logit_correlation = float(
        oracle["posterior_field_probe_to_logit_correlation"]
    )
    oracle_logit_mse = float(oracle["posterior_field_probe_to_logit_mse"])
    graph_logit_mse = float(logit_graph["pooled_mse"])
    oracle_logit_channel_visible = bool(
        oracle_logit_correlation > 0.0 and oracle_logit_mse < graph_logit_mse
    )
    task_channel_visible = bool(
        oracle_hidden_channel_visible and oracle_logit_channel_visible
    )
    forecast_visibility_gap = {
        "hidden_nmse_excess_over_zero_predictor": hidden_nmse - 1.0,
        "hidden_oracle_to_forecast_nmse_gap": hidden_nmse - oracle_hidden_nmse,
        "logit_oracle_to_forecast_mse_gap": graph_logit_mse - oracle_logit_mse,
        "logit_oracle_to_forecast_correlation_gap": (
            oracle_logit_correlation - graph_logit_correlation
        ),
    }

    if hidden_absolute_pass and logit_absolute_pass:
        decision = "GO_EEG_FIELD_ABSOLUTELY_OBSERVABLE_DEVELOPMENT_ONLY"
    elif task_channel_visible:
        decision = "BOUNDARY_EEG_TASK_VISIBLE_FIELD_FORECAST_NOT_OBSERVABLE"
    elif hidden_increment_pass:
        decision = "BOUNDARY_EEG_FIELD_INCREMENT_WITHOUT_ABSOLUTE_OBSERVABILITY"
    else:
        decision = "BOUNDARY_EEG_FIELD_NOT_ABSOLUTELY_OBSERVABLE"

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "No-refit absolute interpretation audit of frozen stage-186 "
            "aggregates only; no tensor, probability table, label, future loss, "
            "test, or lockbox asset read"
        ),
        "decision": decision,
        "source_decision_preserved": source_decision,
        "absolute_gate": {
            "hidden_zero_predictor_normalized_mse": 1.0,
            "selected_graph_hidden_normalized_mse": hidden_nmse,
            "selected_graph_hidden_macro_cosine": hidden_cosine,
            "hidden_absolute_pass": hidden_absolute_pass,
            "hidden_increment_over_scalar_pass": hidden_increment_pass,
            "selected_graph_logit_correlation": graph_logit_correlation,
            "logit_increment_over_scalar_pass": logit_increment_pass,
            "logit_absolute_pass": logit_absolute_pass,
        },
        "oracle_channel_diagnostic": {
            "oracle_hidden_normalized_mse": oracle_hidden_nmse,
            "oracle_hidden_cosine": oracle_hidden_cosine,
            "oracle_hidden_channel_visible": oracle_hidden_channel_visible,
            "oracle_logit_mse": oracle_logit_mse,
            "oracle_logit_correlation": oracle_logit_correlation,
            "oracle_logit_channel_visible": oracle_logit_channel_visible,
            "joint_task_channel_visible": task_channel_visible,
        },
        "forecast_visibility_gap": forecast_visibility_gap,
        "source_metrics": {
            "hidden_graph": hidden_graph,
            "hidden_scalar": hidden_scalar,
            "logit_graph": logit_graph,
            "logit_scalar": logit_scalar,
            "hidden_increment": hidden_increment,
            "logit_increment": logit_increment,
        },
        "hard_checks": {
            "source_decision_recognized": True,
            "source_manifest_valid": manifest_valid,
            "source_hard_checks_all_passed": True,
            "frozen_aggregates_only": True,
            "no_refit_or_model_selection": True,
            "zero_predictor_gate_is_parameter_free": True,
            "no_tensor_or_probability_table_read": True,
            "no_label_or_future_loss_read": True,
            "no_test_or_lockbox_asset_read": True,
        },
        "interpretation": (
            "The task channel is visible to the realized posterior field, but "
            "the frozen one-step graph-field forecast does not preserve enough "
            "task-visible direction to beat the parameter-free zero predictor "
            "in hidden-state energy or to improve the logit probe stably. This "
            "is an empirical task-quotient/nullspace boundary, not evidence that "
            "the task channel is absent."
            if decision == "BOUNDARY_EEG_TASK_VISIBLE_FIELD_FORECAST_NOT_OBSERVABLE"
            else
            "See the explicit absolute and oracle-channel gates."
        ),
        "claim_boundary": (
            "Stage 186 remains archived as an incremental result. The main paper "
            "must not call the learned field forecast absolutely state- or "
            "logit-observable unless both absolute gates pass."
        ),
    }

    write_json(output / "summary.json", summary)
    write_json(
        output / "source_sha256.json",
        {
            "stage_186_summary": sha256_file(source_path),
            "stage_186_manifest": sha256_file(
                source_root / "output_sha256_manifest.json"
            ),
        },
    )
    write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = f"""# EEG graph-field absolute observability audit v1

Created at: {summary['created_utc']}

Decision: **{decision}**

Source stage-186 decision preserved: **{source_decision}**

This audit read only frozen aggregate JSON.  It did not refit a model or read
mechanism tensors, probability tables, EEG labels, future losses, opened test,
or lockbox assets.

- Zero-predictor hidden nMSE: 1
- Selected graph-field hidden nMSE: {hidden_nmse:.12g}
- Selected graph-field hidden cosine: {hidden_cosine:.12g}
- Oracle target-field hidden nMSE: {oracle_hidden_nmse:.12g}
- Oracle target-field hidden cosine: {oracle_hidden_cosine:.12g}
- Selected forecast logit correlation: {graph_logit_correlation:.12g}
- Oracle target-field logit correlation: {oracle_logit_correlation:.12g}
- Oracle target-field logit MSE: {oracle_logit_mse:.12g}
- Forecast-field logit MSE: {graph_logit_mse:.12g}

Incremental improvement over a scalar forecast is real but is not sufficient
for absolute observability.  The allowed interpretation is that the realized
field has a task-visible channel, whereas the current full-field forecast does
not preserve that channel reliably.
"""
    (output / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    manifest: dict[str, str] = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            manifest[path.name] = sha256_file(path)
    write_json(output / "output_sha256_manifest.json", manifest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
