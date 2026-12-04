from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit a frozen TGB TGN mechanism export without reading any "
            "future-loss, negative-sample, test, or lockbox asset. Separates "
            "the temporal-GNN backend gate from the native-posterior gate."
        )
    )
    parser.add_argument("--export-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--block-length", type=int, default=5)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260720)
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


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size < 3:
        return float("nan")
    x_rank = rankdata(x)
    y_rank = rankdata(y)
    if np.std(x_rank) <= EPS or np.std(y_rank) <= EPS:
        return float("nan")
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV: {path}")
    columns = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def verify_source_manifest(root: Path) -> tuple[bool, list[str]]:
    path = root / "output_sha256_manifest.json"
    if not path.is_file():
        return False, ["missing output_sha256_manifest.json"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for relative, expected in manifest.items():
        target = root / relative
        if not target.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(target) != expected:
            errors.append(f"hash:{relative}")
    return not errors, errors


def target_attention_sum_error(
    destination: np.ndarray,
    weight: np.ndarray,
    node_count: int,
) -> float:
    sums = np.zeros(node_count, dtype=np.float64)
    np.add.at(sums, destination.astype(np.int64), weight.astype(np.float64))
    touched = np.zeros(node_count, dtype=bool)
    touched[destination.astype(np.int64)] = True
    if not touched.any():
        return float("inf")
    return float(np.max(np.abs(sums[touched] - 1.0)))


def audit_tensor_row(
    export_root: Path,
    metadata: dict[str, str],
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    tensor_path = export_root / metadata["tensor_file"]
    if not tensor_path.is_file():
        return {}, [f"missing tensor file:{tensor_path}"]
    with np.load(tensor_path, allow_pickle=False) as loaded:
        tensors = {name: loaded[name] for name in loaded.files}
    required = {
        "global_node_ids_prev",
        "global_node_ids_current",
        "memory_prev",
        "memory_current",
        "memory_transported",
        "transport_src",
        "transport_dst",
        "transport_weight",
        "operator_current_src",
        "operator_current_dst",
        "operator_current_weight",
        "old_route",
        "new_route",
        "omega_prior",
        "task_pullback",
        "defect_hidden_alignment_target",
        "nonlinearity_jvp",
        "nonlinearity_residual",
        "native_prediction",
        "native_confidence",
    }
    missing = required - set(tensors)
    if missing:
        return {}, [f"missing tensors:{sorted(missing)}"]
    for name in required:
        value = tensors[name]
        if not np.issubdtype(value.dtype, np.number):
            errors.append(f"nonnumeric:{name}")
        elif not np.isfinite(value).all():
            errors.append(f"nonfinite:{name}")

    previous_ids = tensors["global_node_ids_prev"].astype(np.int64)
    current_ids = tensors["global_node_ids_current"].astype(np.int64)
    transport_src = tensors["transport_src"].astype(np.int64)
    transport_dst = tensors["transport_dst"].astype(np.int64)
    transport_weight = tensors["transport_weight"].astype(np.float64)
    if not (
        transport_src.size == transport_dst.size == transport_weight.size
    ):
        errors.append("transport_length")
        identity_error = float("inf")
    elif transport_src.size == 0:
        errors.append("empty_transport")
        identity_error = float("inf")
    else:
        identity_error = float(
            np.max(
                np.abs(
                    previous_ids[transport_src]
                    - current_ids[transport_dst]
                )
            )
        )
        if not np.allclose(transport_weight, 1.0, atol=0.0, rtol=0.0):
            errors.append("nonidentity_transport_weight")

    memory_prev = tensors["memory_prev"].astype(np.float64)
    memory_current = tensors["memory_current"].astype(np.float64)
    memory_transported = tensors["memory_transported"].astype(np.float64)
    expected_transport = np.zeros_like(memory_current)
    if transport_src.size:
        expected_transport[transport_dst] = memory_prev[transport_src]
    memory_transport_error = float(
        np.max(np.abs(expected_transport - memory_transported))
    )
    hidden = tensors["defect_hidden_alignment_target"].astype(np.float64)
    hidden_identity_error = float(
        np.max(np.abs(hidden - (memory_current - memory_transported)))
    )
    old_route = tensors["old_route"].astype(np.float64)
    new_route = tensors["new_route"].astype(np.float64)
    omega = tensors["omega_prior"].astype(np.float64)
    omega_identity_error = float(
        np.max(np.abs(omega - (new_route - old_route)))
    )

    operator_src = tensors["operator_current_src"].astype(np.int64)
    operator_dst = tensors["operator_current_dst"].astype(np.int64)
    operator_weight = tensors["operator_current_weight"].astype(np.float64)
    if not (
        operator_src.size == operator_dst.size == operator_weight.size
    ):
        errors.append("operator_length")
        attention_error = float("inf")
    elif operator_weight.size == 0:
        errors.append("empty_operator")
        attention_error = float("inf")
    else:
        if operator_src.min() < 0 or operator_src.max() >= current_ids.size:
            errors.append("operator_src_range")
        if operator_dst.min() < 0 or operator_dst.max() >= current_ids.size:
            errors.append("operator_dst_range")
        if operator_weight.min() < -1e-8:
            errors.append("negative_attention")
        attention_error = target_attention_sum_error(
            operator_dst, operator_weight, current_ids.size
        )

    derived = {
        "row_id": int(metadata["row_id"]),
        "role": metadata["role"],
        "omega_fro": float(np.linalg.norm(omega)),
        "task_pullback_fro": float(
            np.linalg.norm(tensors["task_pullback"].astype(np.float64))
        ),
        "hidden_update_fro": float(np.linalg.norm(hidden)),
        "nonlinearity_residual_fro": float(
            np.linalg.norm(
                tensors["nonlinearity_residual"].astype(np.float64)
            )
        ),
        "transport_identity_error": identity_error,
        "memory_transport_error": memory_transport_error,
        "hidden_update_identity_error": hidden_identity_error,
        "omega_identity_error": omega_identity_error,
        "attention_target_sum_error": attention_error,
        "graph_cf_hidden_effect": float(metadata["graph_cf_hidden_effect"]),
        "permutation_state_error": float(
            metadata["permutation_state_error"]
        ),
        "permutation_prediction_error": float(
            metadata["permutation_prediction_error"]
        ),
        "attention_reconstruction_error": float(
            metadata["attention_reconstruction_error"]
        ),
        "born_nodes": int(metadata["born_nodes"]),
        "dead_nodes": int(metadata["dead_nodes"]),
        "surviving_nodes": int(metadata["surviving_nodes"]),
    }
    return derived, errors


def nonoverlapping_block_correlations(
    rows: list[dict[str, Any]],
    x_name: str,
    y_name: str,
    block_length: int,
) -> list[float]:
    correlations: list[float] = []
    roles = sorted({str(row["role"]) for row in rows})
    for role in roles:
        selected = [row for row in rows if row["role"] == role]
        for start in range(0, len(selected), block_length):
            block = selected[start:start + block_length]
            if len(block) < 3:
                continue
            value = spearman(
                np.asarray([row[x_name] for row in block]),
                np.asarray([row[y_name] for row in block]),
            )
            if np.isfinite(value):
                correlations.append(value)
    return correlations


def moving_block_indices(
    size: int,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    block_length = min(block_length, size)
    pieces: list[np.ndarray] = []
    while sum(piece.size for piece in pieces) < size:
        start = int(rng.integers(0, size))
        pieces.append(
            (start + np.arange(block_length, dtype=np.int64)) % size
        )
    return np.concatenate(pieces)[:size]


def stratified_moving_block_sample(
    rows: list[dict[str, Any]],
    block_length: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    sampled: list[dict[str, Any]] = []
    roles = []
    for row in rows:
        if row["role"] not in roles:
            roles.append(row["role"])
    for role in roles:
        selected = [row for row in rows if row["role"] == role]
        indices = moving_block_indices(len(selected), block_length, rng)
        sampled.extend(selected[int(index)] for index in indices)
    return sampled


def correlation_triplet(rows: list[dict[str, Any]]) -> dict[str, float]:
    omega = np.asarray([row["omega_fro"] for row in rows])
    pullback = np.asarray([row["task_pullback_fro"] for row in rows])
    hidden = np.asarray([row["hidden_update_fro"] for row in rows])
    return {
        "omega_to_hidden": spearman(omega, hidden),
        "omega_to_pullback": spearman(omega, pullback),
        "pullback_to_hidden": spearman(pullback, hidden),
    }


def percentile_interval(values: list[float]) -> dict[str, float]:
    finite = np.asarray(
        [value for value in values if np.isfinite(value)],
        dtype=np.float64,
    )
    if finite.size == 0:
        return {
            "mean": float("nan"),
            "ci_lower_95": float("nan"),
            "ci_upper_95": float("nan"),
        }
    return {
        "mean": float(np.mean(finite)),
        "ci_lower_95": float(np.quantile(finite, 0.025)),
        "ci_upper_95": float(np.quantile(finite, 0.975)),
    }


def main() -> None:
    args = parse_args()
    export_root = args.export_root.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    temporary = output.with_name(output.name + ".tmp")
    if not export_root.is_dir():
        raise FileNotFoundError(export_root)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    source_summary = json.loads(
        (export_root / "summary.json").read_text(encoding="utf-8")
    )
    if source_summary.get("mode") != "full":
        raise RuntimeError("Mechanism audit requires the full export")
    source_manifest_valid, source_manifest_errors = verify_source_manifest(
        export_root
    )
    metadata_rows = read_csv(export_root / "mechanism_rows.csv")
    if not metadata_rows:
        raise RuntimeError("Mechanism export is empty")
    allowed_roles = {"adapter_fit", "adapter_validation"}
    roles = {row["role"] for row in metadata_rows}
    if not roles <= allowed_roles:
        raise RuntimeError(f"Unsafe roles: {sorted(roles)}")
    if any(str(row.get("future_fixed_inference_loss", "")).strip() for row in metadata_rows):
        raise RuntimeError("Future endpoint was populated before mechanism freeze")

    audited_rows: list[dict[str, Any]] = []
    tensor_errors: list[dict[str, Any]] = []
    for metadata in metadata_rows:
        derived, errors = audit_tensor_row(export_root, metadata)
        if derived:
            audited_rows.append(derived)
        for error in errors:
            tensor_errors.append(
                {"row_id": metadata.get("row_id", ""), "error": error}
            )
    if len(audited_rows) != len(metadata_rows):
        tensor_errors.append(
            {
                "row_id": "GLOBAL",
                "error": "not_all_rows_produced_derived_metrics",
            }
        )
    write_csv(temporary / "row_level_mechanism_audit.csv", audited_rows)
    if tensor_errors:
        write_csv(temporary / "tensor_audit_errors.csv", tensor_errors)

    point = correlation_triplet(audited_rows)
    role_metrics: list[dict[str, Any]] = []
    for role in sorted(roles):
        selected = [row for row in audited_rows if row["role"] == role]
        metrics = correlation_triplet(selected)
        role_metrics.append(
            {"role": role, "rows": len(selected), **metrics}
        )
    write_csv(temporary / "role_level_alignment.csv", role_metrics)

    omega_blocks = nonoverlapping_block_correlations(
        audited_rows,
        "omega_fro",
        "hidden_update_fro",
        args.block_length,
    )
    pullback_blocks = nonoverlapping_block_correlations(
        audited_rows,
        "task_pullback_fro",
        "hidden_update_fro",
        args.block_length,
    )
    omega_positive_block_fraction = float(
        np.mean(np.asarray(omega_blocks) > 0)
    ) if omega_blocks else float("nan")
    pullback_positive_block_fraction = float(
        np.mean(np.asarray(pullback_blocks) > 0)
    ) if pullback_blocks else float("nan")

    rng = np.random.default_rng(args.bootstrap_seed)
    bootstrap_rows: list[dict[str, Any]] = []
    bootstrap_values = {
        "omega_to_hidden": [],
        "omega_to_pullback": [],
        "pullback_to_hidden": [],
    }
    for replicate in range(args.bootstrap_replicates):
        sampled = stratified_moving_block_sample(
            audited_rows, args.block_length, rng
        )
        metrics = correlation_triplet(sampled)
        bootstrap_rows.append({"replicate": replicate, **metrics})
        for name, value in metrics.items():
            bootstrap_values[name].append(value)
    write_csv(temporary / "bootstrap_replicates.csv", bootstrap_rows)
    bootstrap_summary = {
        name: percentile_interval(values)
        for name, values in bootstrap_values.items()
    }

    maxima = {
        "transport_identity_error": max(
            row["transport_identity_error"] for row in audited_rows
        ),
        "memory_transport_error": max(
            row["memory_transport_error"] for row in audited_rows
        ),
        "hidden_update_identity_error": max(
            row["hidden_update_identity_error"] for row in audited_rows
        ),
        "omega_identity_error": max(
            row["omega_identity_error"] for row in audited_rows
        ),
        "attention_target_sum_error": max(
            row["attention_target_sum_error"] for row in audited_rows
        ),
        "attention_reconstruction_error": max(
            row["attention_reconstruction_error"] for row in audited_rows
        ),
        "permutation_state_error": max(
            row["permutation_state_error"] for row in audited_rows
        ),
        "permutation_prediction_error": max(
            row["permutation_prediction_error"] for row in audited_rows
        ),
    }
    medians = {
        "graph_cf_hidden_effect": float(
            np.median(
                [row["graph_cf_hidden_effect"] for row in audited_rows]
            )
        ),
        "nonlinearity_residual_fro": float(
            np.median(
                [row["nonlinearity_residual_fro"] for row in audited_rows]
            )
        ),
    }

    thresholds = {
        "identity_tolerance": 5e-5,
        "attention_sum_tolerance": 2e-5,
        "attention_reconstruction_tolerance": 1e-6,
        "permutation_state_tolerance": 1e-5,
        "permutation_prediction_tolerance": 1e-5,
        "graph_hidden_median_relative_effect": 1e-3,
        "defect_hidden_pooled_spearman": 0.1,
        "defect_hidden_positive_block_fraction": 0.6,
        "native_pullback_hidden_pooled_spearman": 0.1,
        "native_pullback_hidden_positive_block_fraction": 0.6,
    }
    algebra_checks = {
        "source_manifest_valid": source_manifest_valid,
        "zero_tensor_audit_errors": not tensor_errors,
        "transport_is_partial_identity": (
            maxima["transport_identity_error"]
            <= thresholds["identity_tolerance"]
        ),
        "transported_memory_reconstructed": (
            maxima["memory_transport_error"]
            <= thresholds["identity_tolerance"]
        ),
        "hidden_update_reconstructed": (
            maxima["hidden_update_identity_error"]
            <= thresholds["identity_tolerance"]
        ),
        "route_defect_reconstructed": (
            maxima["omega_identity_error"]
            <= thresholds["identity_tolerance"]
        ),
        "attention_is_target_stochastic": (
            maxima["attention_target_sum_error"]
            <= thresholds["attention_sum_tolerance"]
        ),
    }
    backend_checks = {
        "algebra_contract_passed": all(algebra_checks.values()),
        "attention_reproduces_frozen_route": (
            maxima["attention_reconstruction_error"]
            <= thresholds["attention_reconstruction_tolerance"]
        ),
        "permutation_state_equivariance": (
            maxima["permutation_state_error"]
            <= thresholds["permutation_state_tolerance"]
        ),
        "permutation_prediction_invariance": (
            maxima["permutation_prediction_error"]
            <= thresholds["permutation_prediction_tolerance"]
        ),
        "material_graph_counterfactual_effect": (
            medians["graph_cf_hidden_effect"]
            >= thresholds["graph_hidden_median_relative_effect"]
        ),
        "defect_hidden_pooled_alignment": (
            point["omega_to_hidden"]
            >= thresholds["defect_hidden_pooled_spearman"]
        ),
        "defect_hidden_block_consistency": (
            omega_positive_block_fraction
            >= thresholds["defect_hidden_positive_block_fraction"]
        ),
    }
    native_posterior_checks = {
        "pullback_hidden_pooled_alignment": (
            point["pullback_to_hidden"]
            >= thresholds["native_pullback_hidden_pooled_spearman"]
        ),
        "pullback_hidden_block_consistency": (
            pullback_positive_block_fraction
            >= thresholds[
                "native_pullback_hidden_positive_block_fraction"
            ]
        ),
    }
    backend_passed = all(backend_checks.values())
    native_posterior_passed = all(native_posterior_checks.values())
    if not backend_passed:
        decision = "NO_GO_TGB_BACKEND_MECHANISM"
    elif not native_posterior_passed:
        decision = "GO_BUILD_TGB_COMPATIBILITY_POSTERIOR_ADAPTER"
    else:
        decision = "GO_TGB_NATIVE_POSTERIOR_RISK_EVALUATION"

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "Development/validation mechanism audit only. No future endpoint, "
            "negative-sample performance, test, or lockbox asset was read."
        ),
        "decision": decision,
        "source_export_decision_preserved": source_summary["decision"],
        "source_export_passed_preserved": source_summary["passed"],
        "rows": len(audited_rows),
        "roles": sorted(roles),
        "thresholds": thresholds,
        "point_alignment": point,
        "role_alignment": role_metrics,
        "block_alignment": {
            "block_length": args.block_length,
            "omega_hidden_valid_blocks": len(omega_blocks),
            "omega_hidden_positive_fraction": (
                omega_positive_block_fraction
            ),
            "pullback_hidden_valid_blocks": len(pullback_blocks),
            "pullback_hidden_positive_fraction": (
                pullback_positive_block_fraction
            ),
        },
        "bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
            **bootstrap_summary,
        },
        "maxima": maxima,
        "medians": medians,
        "source_manifest_errors": source_manifest_errors,
        "algebra_checks": algebra_checks,
        "backend_checks": backend_checks,
        "native_posterior_checks": native_posterior_checks,
        "backend_passed": backend_passed,
        "native_posterior_passed": native_posterior_passed,
        "interpretation": (
            "The backend gate asks whether the frozen TGN exposes a real, "
            "graph-sensitive, equivariant transported memory whose route "
            "defect aligns with native state displacement. The distinct "
            "native-posterior gate asks whether the ROUTECERT compatibility "
            "pullback already governs the unmodified TGN memory update. A "
            "backend pass with native-posterior failure authorizes a frozen "
            "compatibility posterior adapter; it does not relabel the native "
            "TGN as mechanism-aligned posterior inference."
        ),
        "claim_boundary": (
            "The original 171 full decision is preserved. No gate or threshold "
            "was changed after observing its result. This audit only separates "
            "two logically different predeclared mechanism questions."
        ),
    }
    (temporary / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (temporary / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status = [
        "# TGB TGN ROUTECERT mechanism gate audit v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Rows: {len(audited_rows)}",
        f"- Backend mechanism passed: {backend_passed}",
        f"- Native posterior mechanism passed: {native_posterior_passed}",
        f"- Omega-to-hidden Spearman: {point['omega_to_hidden']:.12g}",
        f"- Pullback-to-hidden Spearman: "
        f"{point['pullback_to_hidden']:.12g}",
        f"- Omega/hidden positive block fraction: "
        f"{omega_positive_block_fraction:.12g}",
        f"- Pullback/hidden positive block fraction: "
        f"{pullback_positive_block_fraction:.12g}",
        "",
        "The original 171 boundary decision remains unchanged.",
        "No future-risk or protected performance asset was read.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    hashes = {
        str(path.relative_to(temporary)): sha256_file(path)
        for path in sorted(temporary.rglob("*"))
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }
    (temporary / "output_sha256_manifest.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Output:", output)


if __name__ == "__main__":
    main()
