from __future__ import annotations

import argparse
import hashlib
import json
import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPECTED_STATUS = "FROZEN_TGB_NATURAL_LINK_RISK_CALIBRATION_PROTOCOL"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a pre-performance semantic amendment to the frozen TGB "
            "risk protocol. The continuous balanced-log-loss target is "
            "predicted by ridge regression, so its proper evaluation score is "
            "squared error rather than a second log loss. This program reads "
            "protocol files only and has no overwrite path."
        )
    )
    parser.add_argument("--protocol-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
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


def main() -> None:
    args = parse_args()
    source_root = args.protocol_root.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    temporary = output.with_name(output.name + ".tmp")
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if output.exists() or temporary.exists():
        raise FileExistsError(
            "Amended protocol already exists; no overwrite is permitted"
        )
    manifest_ok, manifest_errors = verify_manifest(source_root)
    source = read_json(source_root / "FROZEN_PROTOCOL.json")
    if source.get("status") != EXPECTED_STATUS:
        raise RuntimeError("Unexpected source protocol status")

    evidence = source.get("evidence_boundary", {})
    access_flags = {
        key: bool(value)
        for key, value in evidence.items()
        if key.endswith("_read_by_this_program")
    }
    if any(access_flags.values()):
        raise RuntimeError(
            "The source protocol records performance access; amendment refused"
        )

    amended = deepcopy(source)
    amended["created_utc"] = utc_now()
    amended["status"] = (
        "FROZEN_TGB_NATURAL_LINK_RISK_CALIBRATION_PROTOCOL_V1_1"
    )
    amended["supersedes"] = {
        "status": source["status"],
        "protocol_path": str(source_root / "FROZEN_PROTOCOL.json"),
        "protocol_sha256": sha256_file(source_root / "FROZEN_PROTOCOL.json"),
        "reason": (
            "Pre-performance semantic correction: ridge predicts a continuous "
            "balanced-log-loss target, whose proper regression score is "
            "squared error, not another log loss."
        ),
    }
    amended["risk_models"]["proper_score"] = (
        "mean squared error for the continuous native balanced-log-loss target"
    )
    amended["risk_models"]["optional_binary_secondary"] = {
        "endpoint": (
            "severe native link failure defined by a validation-fit-only "
            "quantile, if retained before the protected seal"
        ),
        "model": "logistic regression",
        "proper_score": "binary log loss",
        "claim_status": "secondary only",
    }
    go_conditions = amended[
        "calibration_go_conditions_before_execution_seal"
    ]
    old_key = "augmented_risk_model_log_loss_gain_point_direction"
    if old_key not in go_conditions:
        raise RuntimeError("Expected risk-model log-loss key is absent")
    old_value = go_conditions.pop(old_key)
    go_conditions["augmented_risk_model_mse_gain_point_direction"] = old_value

    primary_family = amended["dependent_inference"]["primary_family"]
    expected_label = "risk_model_log_loss_gain"
    if primary_family.count(expected_label) != 1:
        raise RuntimeError("Expected one risk-model log-loss family label")
    amended["dependent_inference"]["primary_family"] = [
        "risk_model_mse_gain" if value == expected_label else value
        for value in primary_family
    ]
    amended["one_time_evaluation_claims"]["primary_2"] = (
        "certificate-augmented continuous risk prediction improves held-out "
        "mean squared error and selective AURC over output controls"
    )
    amended["amendment_boundary"] = {
        "changed": [
            "continuous risk-model proper-score name: log loss to MSE",
            "primary multiplicity-family label",
            "primary claim wording",
        ],
        "unchanged": [
            "dataset and partitions",
            "checkpoint",
            "adapter lambda and nu",
            "posterior algorithm and subspace",
            "candidate-set link loss",
            "risk target",
            "risk features",
            "ridge model",
            "alpha grid",
            "bootstrap settings",
            "success directions",
        ],
        "validation_negative_samples_read_by_amendment": False,
        "protected_signal_read_by_amendment": False,
        "protected_negative_samples_read_by_amendment": False,
        "protected_performance_read_by_amendment": False,
    }
    hard_checks = {
        "source_manifest_valid": manifest_ok,
        "source_access_flags_all_false": not any(access_flags.values()),
        "continuous_target_preserved": amended["risk_models"][
            "primary_target"
        ]
        == source["risk_models"]["primary_target"],
        "ridge_model_preserved": amended["risk_models"]["model"]
        == source["risk_models"]["model"],
        "features_preserved": amended["risk_models"]["baseline_features"]
        == source["risk_models"]["baseline_features"]
        and amended["risk_models"]["augmented_features"]
        == source["risk_models"]["augmented_features"],
        "adapter_parameters_preserved": amended["frozen_inference"][
            "lambda"
        ]
        == source["frozen_inference"]["lambda"]
        and amended["frozen_inference"]["nu"]
        == source["frozen_inference"]["nu"],
        "partitions_preserved": amended["validation_calibration"]
        == source["validation_calibration"],
        "bootstrap_preserved": amended["dependent_inference"][
            "moving_block_length_batches"
        ]
        == source["dependent_inference"]["moving_block_length_batches"]
        and amended["dependent_inference"]["bootstrap_replicates"]
        == source["dependent_inference"]["bootstrap_replicates"],
        "no_performance_asset_read": True,
    }
    if not all(hard_checks.values()):
        failed = [key for key, value in hard_checks.items() if not value]
        raise RuntimeError(f"Amendment audit failed: {failed}")
    amended["amendment_hard_checks"] = hard_checks
    amended["source_manifest_errors"] = manifest_errors

    temporary.mkdir(parents=True)
    (temporary / "FROZEN_PROTOCOL_V1_1.json").write_text(
        json.dumps(amended, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status = [
        "# TGB ROUTECERT natural link-risk protocol v1.1",
        "",
        f"Amended before performance access at: {amended['created_utc']}",
        "",
        "Decision: **FROZEN_PRE_PERFORMANCE_SEMANTIC_AMENDMENT**",
        "",
        "Correction: the ridge model predicts a continuous balanced-log-loss",
        "target, so its proper evaluation score is MSE. Binary log loss is",
        "reserved for an optional secondary severe-failure classifier.",
        "",
        "No dataset, validation negative sample, protected signal, or",
        "performance table was read. The source v1 protocol is preserved and",
        "referenced by SHA256.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    (temporary / "source_sha256.json").write_text(
        json.dumps(
            {
                "amendment_script": sha256_file(Path(__file__).resolve()),
                "source_protocol": sha256_file(
                    source_root / "FROZEN_PROTOCOL.json"
                ),
                "source_manifest": sha256_file(
                    source_root / "output_sha256_manifest.json"
                ),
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
    print(json.dumps(amended, indent=2, sort_keys=True))
    print("Output:", output)


if __name__ == "__main__":
    main()
