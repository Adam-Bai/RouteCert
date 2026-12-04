#!/usr/bin/env python3
"""Create an immutable execution seal for the PEMS-BAY field-risk lockbox.

This program reads metadata, hashes, and frozen contracts only.  It does not
open the HDF5 value dataset.  It binds the exact Stage-198 executor, source
artifacts, output path, expected rows, estimands, bootstrap settings, and
success rule before any lockbox signal or performance is accessed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "results" / "pems_bay_frozen_data_contract_v1"
DEFAULT_MODEL = ROOT / "results" / "pems_bay_dynamic_graph_memory_v1"
DEFAULT_MECHANISM = ROOT / "results" / "pems_bay_routecert_mechanism_gate_v1"
DEFAULT_CLOSURE = ROOT / "results" / "pems_bay_equivariant_matrix_field_v2"
DEFAULT_FIELD = ROOT / "results" / "pems_bay_field_validation_once_v1"
DEFAULT_RISK = ROOT / "results" / "pems_bay_field_risk_validation_once_v1"
DEFAULT_CALIBRATION = ROOT / "results" / "pems_bay_field_risk_calibration_v1"
DEFAULT_MODEL_SCRIPT = ROOT / "implementation" / "191_train_pems_bay_dynamic_graph_memory_v1.py"
DEFAULT_RISK_SCRIPT = ROOT / "implementation" / "195_evaluate_pems_bay_field_risk_validation_once_v1.py"
DEFAULT_EXECUTOR = ROOT / "implementation" / "198_execute_pems_bay_field_risk_lockbox_once_v1.py"
DEFAULT_RAW = ROOT / "data" / "traffic_real" / "pems_bay_routecert_v1" / "raw"
DEFAULT_SEAL = ROOT / "results" / "pems_bay_field_risk_lockbox_execution_seal_v1"
DEFAULT_LOCKBOX_OUT = ROOT / "results" / "pems_bay_field_risk_lockbox_once_v1"

EXPECTED_DECISIONS = {
    "data": "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT",
    "model": "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY",
    "mechanism": "GO_REUSE_PEMS_BAY_NATIVE_POSTERIOR_ADAPTER_FIT_ONLY",
    "closure": "FROZEN_PEMS_BAY_EQUIVARIANT_MATRIX_FIELD_ADAPTER_FIT_ONLY",
    "field": "GO_PEMS_BAY_TASK_VISIBLE_STRUCTURAL_FIELD_VALIDATION",
    "risk": "GO_PEMS_BAY_STRUCTURAL_FIELD_RISK_VALIDATION",
    "calibration": "FROZEN_PEMS_BAY_FIELD_RISK_CALIBRATION_DO_NOT_RETUNE",
}
EXPECTED_PRIMARY_FAMILY = {
    "L1_calibrated_risk_mse_gain": (
        "baseline calibrated MSE minus augmented calibrated MSE"
    ),
    "L2_risk_coverage_aurc_reduction": "baseline AURC minus augmented AURC",
}
EXPECTED_STATISTICS = {
    "block_length": 12,
    "bootstrap_replicates": 10000,
    "bootstrap_seed": 20260724,
    "family_alpha": 0.05,
    "multiplicity": "Holm over L1/L2",
}
EXPECTED_LOCKBOX_ANCHORS = 433
EXPECTED_LOCKBOX_ROWS = 431
EXECUTION_PARAMETERS = {
    "batch_size": 16,
    "device": "cpu",
    "cpu_threads": 8,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seal PEMS-BAY lockbox execution.")
    parser.add_argument("--data-contract-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--mechanism-root", type=Path, default=DEFAULT_MECHANISM)
    parser.add_argument("--closure-root", type=Path, default=DEFAULT_CLOSURE)
    parser.add_argument("--field-root", type=Path, default=DEFAULT_FIELD)
    parser.add_argument("--risk-root", type=Path, default=DEFAULT_RISK)
    parser.add_argument("--calibration-root", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--model-script", type=Path, default=DEFAULT_MODEL_SCRIPT)
    parser.add_argument("--risk-script", type=Path, default=DEFAULT_RISK_SCRIPT)
    parser.add_argument("--executor-script", type=Path, default=DEFAULT_EXECUTOR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--preflight-only", action="store_true")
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


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )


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


def refuse_protected_output(path: Path, label: str) -> None:
    forbidden = {"test", "testing", "protected"}
    if any(part.lower() in forbidden for part in path.parts):
        raise RuntimeError(f"Refusing {label} path: {path}")


def main() -> None:
    args = parse_args()
    roots = {
        "data": resolve(args.data_contract_root),
        "model": resolve(args.model_root),
        "mechanism": resolve(args.mechanism_root),
        "closure": resolve(args.closure_root),
        "field": resolve(args.field_root),
        "risk": resolve(args.risk_root),
        "calibration": resolve(args.calibration_root),
    }
    summaries = {name: read_json(root / "summary.json") for name, root in roots.items()}
    manifests = {name: validate_manifest(root) for name, root in roots.items()}
    executor = resolve(args.executor_script)
    model_script = resolve(args.model_script)
    risk_script = resolve(args.risk_script)
    model_environment = read_json(roots["model"] / "environment.json")
    risk_environment = read_json(roots["risk"] / "environment.json")
    raw_hdf = resolve(args.raw_dir) / "pems_bay.h5"
    seal_out = resolve(DEFAULT_SEAL)
    lockbox_out = resolve(DEFAULT_LOCKBOX_OUT)
    refuse_protected_output(seal_out, "seal output")
    refuse_protected_output(lockbox_out, "lockbox output")
    calibration_protocol_path = roots["calibration"] / "FROZEN_LOCKBOX_PROTOCOL.json"
    calibration_contract_path = roots["calibration"] / "FROZEN_CALIBRATION_CONTRACT.json"
    risk_models_path = roots["calibration"] / "FROZEN_COMPLETE_RISK_MODELS.json"
    protocol = read_json(calibration_protocol_path)
    calibration_access = summaries["calibration"]["signal_access"]
    checks = {
        "all_source_decisions_match": all(
            summaries[name].get("decision") == decision
            for name, decision in EXPECTED_DECISIONS.items()
        ),
        "all_source_manifests_valid": all(value[0] for value in manifests.values()),
        "all_source_hard_checks_passed": all(
            bool(summary.get("hard_checks"))
            and all(bool(value) for value in summary["hard_checks"].values())
            for summary in summaries.values()
        ),
        "calibration_protocol_frozen": bool(
            protocol.get("status") == "FROZEN_PRE_LOCKBOX_DO_NOT_RETUNE"
        ),
        "primary_family_matches_frozen_executor": bool(
            protocol.get("primary_family") == EXPECTED_PRIMARY_FAMILY
        ),
        "statistics_match_frozen_executor": bool(
            protocol.get("statistics") == EXPECTED_STATISTICS
        ),
        "expected_lockbox_shape_matches_frozen_executor": bool(
            int(protocol.get("expected_lockbox_anchors", -1))
            == EXPECTED_LOCKBOX_ANCHORS
            and int(protocol.get("expected_lockbox_risk_rows", -1))
            == EXPECTED_LOCKBOX_ROWS
        ),
        "executor_exists": executor.is_file(),
        "model_script_hash_matches": bool(
            model_script.is_file()
            and sha256_file(model_script) == model_environment["script_sha256"]
        ),
        "risk_script_hash_matches": bool(
            risk_script.is_file()
            and sha256_file(risk_script) == risk_environment["script_sha256"]
        ),
        "raw_hdf_hash_matches": bool(
            raw_hdf.is_file()
            and sha256_file(raw_hdf)
            == summaries["data"]["archive"]["members"]["pems_bay.h5"]["sha256"]
        ),
        "lockbox_signal_not_read": bool(
            not calibration_access["lockbox_signal_read"]
            and not protocol["lockbox_signal_read"]
        ),
        "lockbox_performance_not_read": bool(
            not calibration_access["lockbox_performance_read"]
            and not protocol["lockbox_performance_read"]
        ),
        "expected_rows_positive": int(protocol["expected_lockbox_risk_rows"]) > 0,
        "seal_output_absent": not seal_out.exists(),
        "lockbox_output_absent": not lockbox_out.exists(),
        "calibration_contract_present": calibration_contract_path.is_file(),
        "complete_risk_models_present": risk_models_path.is_file(),
    }
    preflight = {
        "created_utc": utc_now(),
        "status": "PREFLIGHT_PASS" if all(checks.values()) else "PREFLIGHT_BLOCKED",
        "checks": checks,
        "decisions": {name: value.get("decision") for name, value in summaries.items()},
        "manifest_errors": {name: value[1] for name, value in manifests.items()},
        "executor": str(executor),
        "executor_sha256": sha256_file(executor) if executor.is_file() else None,
        "seal_out": str(seal_out),
        "lockbox_out": str(lockbox_out),
        "expected_lockbox_rows": int(protocol["expected_lockbox_risk_rows"]),
        "lockbox_signal_read": False,
        "lockbox_performance_read": False,
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }
    print(json.dumps(preflight, indent=2, sort_keys=True))
    if preflight["status"] != "PREFLIGHT_PASS":
        raise RuntimeError("Execution-seal preflight did not pass")
    if args.preflight_only:
        return
    seal_out.mkdir(parents=True, exist_ok=False)
    seal = {
        "sealed_utc": utc_now(),
        "status": "SEALED_PRE_LOCKBOX_DO_NOT_RETUNE",
        "sealer_script": str(Path(__file__).resolve()),
        "sealer_script_sha256": sha256_file(Path(__file__).resolve()),
        "executor_script": str(executor),
        "executor_script_sha256": sha256_file(executor),
        "model_script": str(model_script),
        "model_script_sha256": sha256_file(model_script),
        "risk_script": str(risk_script),
        "risk_script_sha256": sha256_file(risk_script),
        "lockbox_output": str(lockbox_out),
        "raw_hdf": str(raw_hdf),
        "raw_hdf_sha256": sha256_file(raw_hdf),
        "expected_lockbox_rows": int(protocol["expected_lockbox_risk_rows"]),
        "expected_lockbox_anchors": int(protocol["expected_lockbox_anchors"]),
        "source_paths": {name: str(path) for name, path in roots.items()},
        "source_summary_sha256": {
            name: sha256_file(path / "summary.json") for name, path in roots.items()
        },
        "source_output_manifest_sha256": {
            name: sha256_file(path / "output_sha256_manifest.json")
            for name, path in roots.items()
        },
        "calibration_protocol_sha256": sha256_file(calibration_protocol_path),
        "calibration_contract_sha256": sha256_file(calibration_contract_path),
        "complete_risk_models_sha256": sha256_file(risk_models_path),
        "model_checkpoint_sha256": summaries["model"]["checkpoint_sha256"],
        "graph_contract_sha256": summaries["model"]["graph_contract_sha256"],
        "primary_family": protocol["primary_family"],
        "primary_success_rule": protocol["primary_success_rule"],
        "secondary_endpoints": protocol["secondary_endpoints"],
        "statistics": protocol["statistics"],
        "execution_parameters": EXECUTION_PARAMETERS,
        "forbidden": protocol["forbidden"],
        "calibration_descriptive_metrics": {
            "baseline": summaries["calibration"].get(
                "baseline_calibration_metrics_descriptive_only"
            ),
            "augmented": summaries["calibration"].get(
                "augmented_calibration_metrics_descriptive_only"
            ),
            "rule": (
                "descriptive calibration performance was observed before sealing "
                "but cannot add, remove, or alter the frozen lockbox claim family"
            ),
        },
        "data_access": {
            "lockbox_signal_read_by_sealer": False,
            "lockbox_performance_read_by_sealer": False,
            "lockbox_episodes_generated_by_sealer": False,
        },
        "open_marker": str(seal_out / "LOCKBOX_OPEN_MARKER.json"),
        "no_overwrite_or_rerun_path": True,
    }
    seal_path = seal_out / "LOCKBOX_EXECUTION_SEAL.json"
    write_json(seal_path, seal)
    digest = sha256_file(seal_path)
    (seal_out / "LOCKBOX_EXECUTION_SEAL.sha256").write_text(
        f"{digest}  LOCKBOX_EXECUTION_SEAL.json\n", encoding="utf-8"
    )
    write_json(seal_out / "preflight.json", preflight)
    write_json(
        seal_out / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "executor_sha256": sha256_file(executor),
        },
    )
    status = f"""# PEMS-BAY field-risk lockbox execution seal v1

Sealed at: {seal['sealed_utc']}

Decision: **SEALED_PRE_LOCKBOX_DO_NOT_RETUNE**

- Expected lockbox anchors: {seal['expected_lockbox_anchors']}
- Expected lockbox risk rows: {seal['expected_lockbox_rows']}
- Bootstrap replicates: {seal['statistics']['bootstrap_replicates']}
- Bootstrap seed: {seal['statistics']['bootstrap_seed']}
- Block length: {seal['statistics']['block_length']}
- Execution: CPU, batch size {seal['execution_parameters']['batch_size']}, \
{seal['execution_parameters']['cpu_threads']} CPU threads
- Executor SHA256: {seal['executor_script_sha256']}
- Seal SHA256: {digest}
- Lockbox signal read: False
- Lockbox performance read: False

The sealed executor may create LOCKBOX_OPEN_MARKER.json exactly once. It has no
overwrite or alternate-output authorization.

Calibration performance was descriptive and did not gate this seal. Its
direction is preserved in LOCKBOX_EXECUTION_SEAL.json.
"""
    (seal_out / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    write_json(seal_out / "output_sha256_manifest.json", output_manifest(seal_out))
    print(json.dumps(seal, indent=2, sort_keys=True))
    print("Seal SHA256:", digest)
    print("Output:", seal_out)


if __name__ == "__main__":
    main()
