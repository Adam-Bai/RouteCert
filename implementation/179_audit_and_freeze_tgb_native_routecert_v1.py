#!/usr/bin/env python3
"""Audit paired native ROUTECERT-TGN runs and freeze the next evaluation gate.

This program reads only the development-only output produced by script 176.
It never imports TGB, loads a dataset, or evaluates a checkpoint.  Its purpose
is to replace an aggregate validation mean with a paired run-level audit and,
only when that audit is admissible, freeze the exact checkpoint comparison for
a later one-time protected replay.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pair and audit eta-zero versus selected-eta TGN checkpoints, "
            "then freeze a protected-replay contract without reading data."
        )
    )
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--minimum-paired-runs", type=int, default=3)
    parser.add_argument(
        "--minimum-positive-fraction", type=float, default=2.0 / 3.0
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260721)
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


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return math.nan
    center = mean(values)
    return math.sqrt(
        sum((value - center) ** 2 for value in values) / (len(values) - 1)
    )


def one_sided_sign_p(positive: int, negative: int) -> float:
    """Exact P[X >= positive], X ~ Binomial(nonzero, 1/2)."""
    nonzero = positive + negative
    if nonzero == 0:
        return 1.0
    return sum(
        math.comb(nonzero, k) for k in range(positive, nonzero + 1)
    ) / (2**nonzero)


def verify_source_manifest(root: Path) -> tuple[bool, list[str]]:
    manifest_path = root / "output_sha256_manifest.json"
    if not manifest_path.is_file():
        return False, ["missing output_sha256_manifest.json"]
    manifest = read_json(manifest_path)
    errors: list[str] = []
    for relative, expected in manifest.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(path) != expected:
            errors.append(f"sha256:{relative}")
    return not errors, errors


def output_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def immutable_configuration(metadata: dict[str, Any]) -> dict[str, Any]:
    """Fields that must match across eta arms of a paired run."""
    return {
        "dataset": metadata.get("dataset"),
        "official_source_sha256": metadata.get("official_source_sha256"),
        "generated_source_sha256": metadata.get("generated_source_sha256"),
        "validation_metric_name": metadata.get("validation_metric_name"),
        "requested_dataset_root": metadata.get("requested_dataset_root"),
        "development_node_capacity": metadata.get("development_node_capacity"),
        "development_positive_max_node_id": metadata.get(
            "development_positive_max_node_id"
        ),
        "validation_negative_max_node_id": metadata.get(
            "validation_negative_max_node_id"
        ),
        "train_rows": metadata.get("train_rows"),
        "validation_rows": metadata.get("validation_rows"),
        "configuration": metadata.get("configuration"),
        "model_components": metadata.get("model_components"),
    }


def access_is_development_only(metadata: dict[str, Any]) -> bool:
    access = metadata.get("data_access", {})
    return bool(access.get("train_used")) and bool(
        access.get("validation_used")
    ) and not any(
        bool(access.get(key))
        for key in (
            "test_subset_constructed",
            "test_negative_samples_loaded",
            "test_performance_evaluated",
            "protected_edge_or_label_used_for_training",
        )
    )


def metadata_for_record(
    root: Path, record: dict[str, Any]
) -> dict[tuple[int, int], tuple[Path, dict[str, Any]]]:
    result: dict[tuple[int, int], tuple[Path, dict[str, Any]]] = {}
    expected_eta = float(record["eta"])
    for relative in record["metadata_paths"]:
        path = root / relative
        metadata = read_json(path)
        native = metadata.get("native_routecert_training", {})
        observed_eta = float(native.get("compatibility_eta", math.nan))
        if observed_eta != expected_eta:
            raise RuntimeError(
                f"eta mismatch in {relative}: {observed_eta} != {expected_eta}"
            )
        key = (int(metadata["seed"]), int(metadata["run"]))
        if key in result:
            raise RuntimeError(f"duplicate seed/run key {key} for eta={expected_eta}")
        result[key] = (path, metadata)
    return result


def checkpoint_record(
    root: Path, metadata_path: Path, metadata: dict[str, Any]
) -> dict[str, Any]:
    checkpoint = Path(str(metadata["checkpoint_path"])).expanduser()
    # Frozen metadata may contain an absolute source path.  Prefer it when it
    # still resolves; otherwise resolve the checkpoint beside the metadata.
    if not checkpoint.is_file():
        checkpoint = metadata_path.parent / "frozen_tgn_development_only.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"checkpoint missing for {metadata_path.relative_to(root)}"
        )
    observed = sha256_file(checkpoint)
    expected = str(metadata["checkpoint_sha256"])
    if observed != expected:
        raise RuntimeError(
            f"checkpoint hash mismatch for {metadata_path.relative_to(root)}"
        )
    return {
        "metadata_path": str(metadata_path.relative_to(root)),
        "metadata_sha256": sha256_file(metadata_path),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": observed,
        "best_epoch": int(metadata["best_epoch"]),
        "best_validation_metric": float(metadata["best_validation_metric"]),
    }


def main() -> None:
    args = parse_args()
    native_root = args.native_root.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    if not (native_root / "summary.json").is_file():
        raise FileNotFoundError(native_root / "summary.json")
    if args.minimum_paired_runs < 2:
        raise ValueError("minimum-paired-runs must be at least two")
    if not 0.5 < args.minimum_positive_fraction <= 1.0:
        raise ValueError("minimum-positive-fraction must be in (0.5, 1]")
    if args.bootstrap_replicates < 1000:
        raise ValueError("bootstrap-replicates must be at least 1000")
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)

    source = read_json(native_root / "summary.json")
    selected_eta = float(source["selected_eta"])
    records = source.get("run_records", [])
    baseline_record = next(
        (row for row in records if float(row["eta"]) == 0.0), None
    )
    selected_record = next(
        (row for row in records if float(row["eta"]) == selected_eta), None
    )
    if baseline_record is None or selected_record is None:
        raise RuntimeError("Could not resolve baseline and selected eta records")

    baseline = metadata_for_record(native_root, baseline_record)
    selected = metadata_for_record(native_root, selected_record)
    baseline_keys = set(baseline)
    selected_keys = set(selected)
    common_keys = sorted(baseline_keys & selected_keys)
    paired_keys_equal = baseline_keys == selected_keys
    manifest_valid, manifest_errors = verify_source_manifest(native_root)

    rows: list[dict[str, Any]] = []
    configurations_equal = True
    access_clean = True
    checkpoint_hashes_valid = True
    protocol_checkpoints: list[dict[str, Any]] = []
    for seed, run in common_keys:
        baseline_path, baseline_meta = baseline[(seed, run)]
        selected_path, selected_meta = selected[(seed, run)]
        same_configuration = immutable_configuration(
            baseline_meta
        ) == immutable_configuration(selected_meta)
        configurations_equal &= same_configuration
        clean = access_is_development_only(
            baseline_meta
        ) and access_is_development_only(selected_meta)
        access_clean &= clean
        try:
            baseline_checkpoint = checkpoint_record(
                native_root, baseline_path, baseline_meta
            )
            selected_checkpoint = checkpoint_record(
                native_root, selected_path, selected_meta
            )
        except (FileNotFoundError, RuntimeError):
            checkpoint_hashes_valid = False
            raise
        baseline_metric = float(baseline_meta["best_validation_metric"])
        selected_metric = float(selected_meta["best_validation_metric"])
        delta = selected_metric - baseline_metric
        rows.append(
            {
                "seed": seed,
                "run": run,
                "eta_zero_metric": baseline_metric,
                "selected_eta": selected_eta,
                "selected_eta_metric": selected_metric,
                "paired_delta": delta,
                "relative_delta": delta / max(abs(baseline_metric), 1e-15),
                "direction": "positive" if delta > 0 else (
                    "negative" if delta < 0 else "tie"
                ),
                "best_epoch_eta_zero": baseline_checkpoint["best_epoch"],
                "best_epoch_selected": selected_checkpoint["best_epoch"],
                "configuration_equal": same_configuration,
                "development_access_clean": clean,
                "eta_zero_checkpoint_sha256": baseline_checkpoint[
                    "checkpoint_sha256"
                ],
                "selected_checkpoint_sha256": selected_checkpoint[
                    "checkpoint_sha256"
                ],
            }
        )
        protocol_checkpoints.append(
            {
                "seed": seed,
                "run": run,
                "eta_zero": baseline_checkpoint,
                "selected_eta": selected_eta,
                "selected": selected_checkpoint,
            }
        )

    if not rows:
        raise RuntimeError("No paired seed/run records")
    deltas = [float(row["paired_delta"]) for row in rows]
    direction_counts = Counter(str(row["direction"]) for row in rows)
    positive = direction_counts["positive"]
    negative = direction_counts["negative"]
    positive_fraction = positive / len(rows)
    rng = random.Random(args.bootstrap_seed)
    bootstrap_means = [
        mean([deltas[rng.randrange(len(deltas))] for _ in deltas])
        for _ in range(args.bootstrap_replicates)
    ]

    hard_checks = {
        "source_decision_go": source.get("decision")
        == "GO_TGB_NATIVE_ROUTECERT_DEVELOPMENT_ONLY",
        "selected_eta_positive": selected_eta > 0.0,
        "selected_eta_interior": not bool(
            source.get("selected_eta_at_upper_boundary")
        ),
        "paired_seed_run_keys_equal": paired_keys_equal,
        "minimum_paired_runs_met": len(rows) >= args.minimum_paired_runs,
        "immutable_configurations_equal": configurations_equal,
        "all_checkpoint_hashes_valid": checkpoint_hashes_valid,
        "source_output_manifest_valid": manifest_valid,
        "development_only_access_confirmed": access_clean,
        "aggregate_gain_reproduced": math.isclose(
            mean(deltas),
            float(source["validation_metric_gain_over_eta_zero"]),
            rel_tol=1e-10,
            abs_tol=1e-12,
        ),
    }
    empirical_checks = {
        "paired_mean_gain_positive": mean(deltas) > 0.0,
        "paired_positive_fraction_met": positive_fraction
        >= args.minimum_positive_fraction,
    }
    all_hard = all(hard_checks.values())
    all_empirical = all(empirical_checks.values())
    if not all_hard:
        decision = "BLOCKED_TGB_NATIVE_PAIRED_AUDIT_CONTRACT_FAILURE"
    elif not all_empirical:
        decision = "BOUNDARY_TGB_NATIVE_PAIRED_GAIN_NOT_DIRECTION_STABLE"
    else:
        decision = "GO_FREEZE_TGB_NATIVE_ONE_TIME_PROTECTED_REPLAY"

    paired_summary = {
        "paired_runs": len(rows),
        "mean_delta": mean(deltas),
        "median_delta": quantile(deltas, 0.5),
        "sample_std_delta": sample_std(deltas),
        "minimum_delta": min(deltas),
        "maximum_delta": max(deltas),
        "positive_runs": positive,
        "negative_runs": negative,
        "ties": direction_counts["tie"],
        "positive_fraction": positive_fraction,
        "exact_one_sided_sign_p": one_sided_sign_p(positive, negative),
        "bootstrap_mean_ci_lower_95": quantile(bootstrap_means, 0.025),
        "bootstrap_mean_ci_upper_95": quantile(bootstrap_means, 0.975),
        "bootstrap_favorable_fraction": sum(
            value > 0.0 for value in bootstrap_means
        ) / len(bootstrap_means),
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "small_n_warning": (
            "Only three paired runs cannot establish a conventional "
            "seed-level significance claim; this audit is an algorithm-freeze "
            "gate, not confirmatory evidence."
            if len(rows) <= 3
            else None
        ),
    }
    summary = {
        "created_utc": utc_now(),
        "scope": (
            "development-output metadata and checkpoint integrity only; no "
            "dataset, validation candidate set, test signal, test negative "
            "sample, or protected performance read"
        ),
        "decision": decision,
        "source_root": str(native_root),
        "source_summary_sha256": sha256_file(native_root / "summary.json"),
        "source_manifest_errors": manifest_errors,
        "selected_eta": selected_eta,
        "paired": paired_summary,
        "hard_checks": hard_checks,
        "empirical_checks": empirical_checks,
        "claim_boundary": (
            "The selected eta is a validation-selected algorithm setting. "
            "Passing this audit authorizes protocol freezing only; it does "
            "not establish a protected-test or natural-risk improvement."
        ),
    }

    with (output / "paired_seed_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if decision == "GO_FREEZE_TGB_NATIVE_ONE_TIME_PROTECTED_REPLAY":
        protocol = {
            "created_utc": utc_now(),
            "status": "FROZEN_TGB_NATIVE_PRE_PROTECTED_REPLAY_DO_NOT_RETUNE",
            "source_summary_sha256": summary["source_summary_sha256"],
            "audit_summary_sha256": sha256_file(output / "summary.json"),
            "algorithm_arms": [
                {"name": "native_eta_zero", "eta": 0.0},
                {"name": "native_routecert", "eta": selected_eta},
            ],
            "paired_checkpoints": protocol_checkpoints,
            "frozen_primary_metric": "official TGB mean reciprocal rank",
            "frozen_primary_contrast": (
                "paired native_routecert minus native_eta_zero MRR"
            ),
            "success_direction": "positive",
            "secondary_metrics": [
                "balanced candidate-set log loss",
                "balanced candidate-set Brier score",
            ],
            "multiplicity": (
                "MRR is the sole primary algorithm metric; secondary proper "
                "scores are descriptive unless separately amended before "
                "protected access."
            ),
            "execution_policy": {
                "one_time_only": True,
                "overwrite_forbidden": True,
                "rerun_forbidden": True,
                "eta_retuning_forbidden": True,
                "checkpoint_reselection_forbidden": True,
                "must_create_open_marker_before_dataset_access": True,
            },
            "access_at_freeze": {
                "dataset_loaded": False,
                "protected_signal_read": False,
                "protected_negative_samples_loaded": False,
                "protected_performance_read": False,
            },
            "claim_boundary": (
                "A later protected result compares a jointly trained native "
                "compatibility regularizer with its eta-zero paired control. "
                "It does not retroactively validate the post-hoc adapter."
            ),
        }
        (output / "FROZEN_PROTECTED_REPLAY_PROTOCOL.json").write_text(
            json.dumps(protocol, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    status_lines = [
        "# TGB native ROUTECERT paired-run audit v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Selected eta: {selected_eta:.12g}",
        f"- Paired runs: {len(rows)}",
        f"- Mean paired MRR delta: {mean(deltas):.12g}",
        f"- Positive run fraction: {positive_fraction:.12g}",
        f"- Exact one-sided sign-test p: "
        f"{paired_summary['exact_one_sided_sign_p']:.12g}",
        f"- Bootstrap mean 95% interval: "
        f"[{paired_summary['bootstrap_mean_ci_lower_95']:.12g}, "
        f"{paired_summary['bootstrap_mean_ci_upper_95']:.12g}]",
        "",
        "This is a development-only algorithm-freeze audit. With only three",
        "paired runs, it is not a seed-level confirmatory significance claim.",
        "No protected data or performance was read.",
    ]
    (output / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    (output / "output_sha256_manifest.json").write_text(
        json.dumps(output_manifest(output), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Output:", output)


if __name__ == "__main__":
    main()
