#!/usr/bin/env python3
"""Freeze the cross-domain covariant-field evaluation protocol.

This program reads no dataset.  It records the common G0--G4 gates, protected
data policy, domain mappings, and PEMS-BAY chronological split fractions before
new traffic performance is inspected.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "cross_domain_covariant_field_protocol_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze common ROUTECERT covariant-field gates without data access."
    )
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


def refuse_protected_path(path: Path) -> None:
    parts = [part.lower() for part in path.parts]
    if any(part in {"test", "testing", "lockbox", "protected"} for part in parts):
        raise RuntimeError(f"Refusing protected output path: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.bootstrap_replicates <= 0:
        raise ValueError("bootstrap-replicates must be positive")
    output = resolve(args.out_dir)
    refuse_protected_path(output)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)

    gates = [
        {
            "gate": "G0_MECHANISM_ALIGNMENT",
            "question": "Do L, P, state, and posterior belong to the actual inference mechanism?",
            "mandatory_checks": [
                "operator intervention changes the selected state or output",
                "node-state axis is explicit",
                "transport is independently defined and nondegenerate",
                "permutation/transport covariance passes",
            ],
            "pass_rule": "all mandatory checks pass",
        },
        {
            "gate": "G1_AMBIENT_FIELD_PREDICTABILITY",
            "question": "Is the next posterior-response field predictable beyond persistence?",
            "mandatory_checks": [
                "pooled and recording-macro nMSE improve persistence",
                "selected field nMSE is below the zero-predictor value 1",
                "recording/block bootstrap 95% lower bound on gain is positive",
            ],
            "pass_rule": "all mandatory checks pass",
        },
        {
            "gate": "G2_GRAPH_SPECIFIC_INCREMENT",
            "question": "Does structure improve prediction beyond scalar field damping?",
            "mandatory_checks": [
                "graph model beats stable-scalar baseline in pooled and macro nMSE",
                "paired block/recording bootstrap 95% lower bound is positive",
                "positive block/recording fraction is at least 0.60",
                "structural coefficient is nonzero",
                "model order is not at the upper search boundary",
            ],
            "pass_rule": "all mandatory checks pass",
        },
        {
            "gate": "G3_ABSOLUTE_OBSERVABILITY",
            "question": "Does the field forecast recover actual model-state evolution?",
            "mandatory_checks": [
                "actual-state normalized MSE is below zero-predictor value 1",
                "state-direction cosine is positive",
                "graph forecast beats scalar forecast with block-stable gain",
            ],
            "pass_rule": "all mandatory checks pass",
        },
        {
            "gate": "G4_TASK_VISIBLE_INCREMENT",
            "question": "Does the frozen field improve a task proper score beyond strong controls?",
            "mandatory_checks": [
                "task projection/probe is selected on fit only",
                "proper-score gain over confidence/current-state controls is positive",
                "paired dependent-series bootstrap 95% lower bound is positive",
                "selective risk improves at a predeclared coverage or AURC",
            ],
            "pass_rule": "all mandatory checks pass",
        },
    ]

    domains = {
        "tgb_tgbl_wiki": {
            "operator": "frozen TGN message/attention aggregation operator",
            "state": "frozen per-node TGN memory",
            "transport": "rectangular active-node identity/survival transport",
            "posterior_field": "compatibility-posterior response relative to transported memory",
            "task_endpoint": "official candidate-set balanced log loss and reciprocal rank",
            "current_evidence_status": "validation natural-risk no-go already opened; development mechanism only",
            "protected_policy": "do not open official protected test unless G0--G4 pass and an execution seal exists",
        },
        "finance": {
            "operator": "frozen dynamic risk/dependence graph operator",
            "state": "entity risk memory, with market background separated from idiosyncratic field",
            "transport": "rectangular entity-survival transport across dates",
            "posterior_field": "tail-risk posterior response relative to transported risk memory",
            "task_endpoint": "maturity-safe future tail-risk proper score; CVaR/drawdown selective risk",
            "current_evidence_status": "development-only; existing validation and portfolio dates are opened",
            "protected_policy": "a new chronological market block is required for a confirmatory claim",
        },
        "pems_bay": {
            "operator": "actual frozen traffic model propagation operator built from the PEMS-BAY sensor graph",
            "state": "actual frozen graph-memory/posterior state",
            "transport": "stable identity transport over 325 sensors",
            "posterior_field": "current-structure posterior response relative to transported traffic memory",
            "task_endpoint": "fixed-Retrieve future forecasting loss and selective risk",
            "current_evidence_status": "new dataset; download/inventory only before protocol freeze",
            "protected_policy": "final 10 percent is a one-time lockbox; no performance access before G0--G4 development gates",
        },
    }

    pems_split = {
        "unit": "chronologically ordered usable time indices after missingness rules",
        "model_train": [0.00, 0.55],
        "adapter_fit": [0.55, 0.70],
        "adapter_validation": [0.70, 0.80],
        "adapter_calibration": [0.80, 0.90],
        "lockbox": [0.90, 1.00],
        "embargo": "at every boundary, exclude at least max(history_length, prediction_horizon) source indices",
        "lockbox_access": "one execution only after frozen manifest and seal",
    }

    protocol = {
        "created_utc": utc_now(),
        "status": "FROZEN_CROSS_DOMAIN_FIELD_PROTOCOL_BEFORE_NEW_TRAFFIC_PERFORMANCE",
        "scope": "protocol metadata only; no dataset, tensor, target, prediction, or performance file read",
        "common_field_equation": (
            "q_next = a*q + b*z + sum_k c_k*L^k*q + residual, with all "
            "coefficients/order selected on fit-only chronological data"
        ),
        "common_gates": gates,
        "domains": domains,
        "pems_bay_chronological_split": pems_split,
        "statistics": {
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.bootstrap_seed,
            "resampling_unit": "domain hierarchy first, then nonoverlapping time/recording blocks",
            "minimum_positive_block_fraction": 0.60,
            "primary_confidence_level": 0.95,
            "multiplicity": "Holm for the small predeclared primary family; BH for secondary diagnostics",
        },
        "selection_policy": {
            "hyperparameters": "chronological fit-only selection",
            "complexity": "smallest model within one recording/block standard error of the fit-only best",
            "grid_boundary": "a selected upper-bound value requires closure before evaluation",
            "absolute_baseline": "zero-predictor normalized MSE equals 1",
        },
        "claim_policy": {
            "G0_only": "mechanism-aligned backend only",
            "G0_G1": "ambient field predictability",
            "G0_to_G2": "graph-specific field predictability",
            "G0_to_G3": "absolute model-state observability",
            "G0_to_G4": "task-visible reliability evidence",
            "protected_positive": "requires all gates plus a frozen one-time execution seal",
            "action_utility": "never inferred from reliability without a separately learned utility model",
        },
        "hard_checks": {
            "no_dataset_read": True,
            "no_tensor_read": True,
            "no_target_or_prediction_read": True,
            "no_performance_read": True,
            "no_protected_partition_read": True,
            "same_gates_for_all_domains": True,
            "absolute_zero_predictor_gate_included": True,
            "task_utility_separated_from_reliability": True,
        },
    }

    write_json(output / "FROZEN_PROTOCOL.json", protocol)
    with (output / "gate_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["gate", "question", "pass_rule", "mandatory_checks"],
        )
        writer.writeheader()
        for gate in gates:
            writer.writerow(
                {
                    "gate": gate["gate"],
                    "question": gate["question"],
                    "pass_rule": gate["pass_rule"],
                    "mandatory_checks": " | ".join(gate["mandatory_checks"]),
                }
            )
    with (output / "domain_contract.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "domain",
            "operator",
            "state",
            "transport",
            "posterior_field",
            "task_endpoint",
            "current_evidence_status",
            "protected_policy",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for domain, mapping in domains.items():
            writer.writerow({"domain": domain, **mapping})
    write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = f"""# Cross-domain covariant-field protocol v1

Frozen at: {protocol['created_utc']}

Status: **{protocol['status']}**

This freezer read no dataset, tensor, target, prediction, performance, test, or
lockbox asset.

Common gates:

- G0 mechanism alignment
- G1 ambient field predictability with absolute nMSE below 1
- G2 graph-specific increment over stable-scalar dynamics
- G3 absolute state observability
- G4 task-visible proper-score and selective-risk increment

PEMS-BAY is assigned a chronological 55/15/10/10/10 percent split, with the
final 10 percent reserved for one-time lockbox execution.  TGB protected test
remains closed.  Finance requires a genuinely new chronological block for any
confirmatory claim.
"""
    (output / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    manifest: dict[str, str] = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            manifest[path.name] = sha256_file(path)
    write_json(output / "output_sha256_manifest.json", manifest)
    print(json.dumps(protocol, indent=2, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()

