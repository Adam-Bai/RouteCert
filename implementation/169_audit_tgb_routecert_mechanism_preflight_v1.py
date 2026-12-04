from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


SAFE_ROLES = {
    "train",
    "development",
    "adapter_fit",
    "validation",
    "adapter_validation",
    "calibration",
    "adapter_calibration",
    "embargo",
}
PROTECTED_TOKENS = {"test", "lockbox", "outer", "untouched", "confirmatory"}


@dataclass(frozen=True)
class Field:
    name: str
    level: str
    expected_shape: str
    required: bool
    meaning: str


FIELDS = (
    Field("row_id", "metadata", "scalar", True, "stable exported episode identifier"),
    Field("role", "metadata", "scalar string", True, "development split role"),
    Field("dataset_name", "metadata", "scalar string", True, "TGB dataset identifier"),
    Field("event_index", "metadata", "scalar int", True, "chronological event index"),
    Field("timestamp", "metadata", "scalar", True, "event time"),
    Field("src_node_id", "metadata", "scalar int", True, "source entity identity"),
    Field("dst_node_id", "metadata", "scalar int", True, "destination entity identity"),
    Field("model_name", "metadata", "scalar string", True, "frozen temporal GNN"),
    Field("operator_type", "metadata", "scalar string", True, "actual frozen aggregation operator"),
    Field("state_type", "metadata", "scalar string", True, "actual pre-update node memory"),
    Field("transport_type", "metadata", "scalar string", True, "identity / birth-death / learned match"),
    Field("memory_prev", "tensor", "[n_prev,d]", True, "pre-event memory entering inference"),
    Field("memory_current", "tensor", "[n_current,d]", True, "observed post-update memory"),
    Field("transport_src", "tensor", "[nnz(P)]", True, "sparse P source indices"),
    Field("transport_dst", "tensor", "[nnz(P)]", True, "sparse P destination indices"),
    Field("transport_weight", "tensor", "[nnz(P)]", True, "sparse P weights"),
    Field("old_route", "tensor", "[n_current,d]", True, "P L_prev memory_prev"),
    Field("new_route", "tensor", "[n_current,d]", True, "L_current P memory_prev"),
    Field("omega_prior", "tensor", "[n_current,d]", True, "new_route minus old_route"),
    Field("task_pullback", "tensor", "[n_current,d]", True, "z = nu L_current* Pi omega"),
    Field("native_prediction", "tensor", "[q]", True, "frozen model output"),
    Field("native_confidence", "tensor", "[q] or scalar", True, "frozen confidence control"),
    Field("graph_cf_hidden_effect", "metadata", "scalar", True, "counterfactual graph sensitivity"),
    Field("permutation_state_error", "metadata", "scalar", True, "state equivariance error"),
    Field("permutation_prediction_error", "metadata", "scalar", True, "prediction invariance error"),
    Field("defect_hidden_alignment_target", "tensor", "[n_current,d]", True, "memory_current minus P memory_prev"),
    Field("future_fixed_inference_loss", "metadata", "scalar", False, "read only after mechanism freeze"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preflight a TGB temporal-GNN experiment for ROUTECERT mechanism "
            "alignment without reading test or lockbox performance."
        )
    )
    parser.add_argument("--dataset-name", default="tgbl-wiki")
    parser.add_argument("--development-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--export-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--minimum-py-tgb-version", default="2.2.0")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def package_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def version_tuple(value: str | None) -> tuple[int, ...]:
    if value is None:
        return ()
    parts = []
    for item in value.split("."):
        digits = "".join(char for char in item if char.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def protected_name(path: Path) -> bool:
    tokens = {token.lower() for part in path.parts for token in part.replace("-", "_").split("_")}
    return bool(tokens & PROTECTED_TOKENS)


def safe_inventory(root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    records = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or protected_name(path.relative_to(root)):
            continue
        suffix = path.suffix.lower()
        if suffix not in {".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".pt", ".pth", ".ckpt", ".csv", ".parquet", ".npz"}:
            continue
        record = {
            "relative_path": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "suffix": suffix,
        }
        if suffix in {".py", ".json", ".yaml", ".yml", ".toml", ".ini"}:
            record["sha256"] = sha256(path)
        records.append(record)
    return records


def scan_source_contract(root: Path) -> dict[str, Any]:
    hits = {key: [] for key in ("operator", "memory", "aggregation", "prediction", "transport")}
    needles = {
        "operator": ("edge_index", "adj", "graph", "message"),
        "memory": ("memory", "node_state", "embedding"),
        "aggregation": ("aggregate", "scatter", "message_module", "neighbor"),
        "prediction": ("predict", "decoder", "link_pred", "score"),
        "transport": ("transport", "node_id", "src", "dst"),
    }
    if not root.exists():
        return hits
    for path in sorted(root.rglob("*.py")):
        if protected_name(path.relative_to(root)):
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        for key, terms in needles.items():
            if any(term in content for term in terms):
                hits[key].append(str(path.relative_to(root)))
    return hits


def validate_export(export_root: Path | None) -> dict[str, Any]:
    result = {
        "provided": export_root is not None,
        "root_exists": False,
        "metadata_exists": False,
        "tensor_manifest_exists": False,
        "safe_roles_only": False,
        "required_metadata_columns_present": False,
        "required_tensor_names_declared": False,
        "rows": 0,
        "roles": [],
        "errors": [],
    }
    if export_root is None:
        return result
    export_root = export_root.resolve()
    result["root_exists"] = export_root.is_dir()
    if not export_root.is_dir():
        result["errors"].append("export root does not exist")
        return result
    metadata_path = export_root / "mechanism_rows.csv"
    tensor_path = export_root / "tensor_manifest.json"
    result["metadata_exists"] = metadata_path.is_file()
    result["tensor_manifest_exists"] = tensor_path.is_file()
    if metadata_path.is_file():
        with metadata_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            columns = set(reader.fieldnames or [])
        required = {field.name for field in FIELDS if field.level == "metadata" and field.required}
        result["required_metadata_columns_present"] = required <= columns
        roles = sorted({str(row.get("role", "")).strip() for row in rows})
        result["roles"] = roles
        result["rows"] = len(rows)
        result["safe_roles_only"] = bool(rows) and set(roles) <= SAFE_ROLES
        if not result["safe_roles_only"]:
            result["errors"].append(f"unsafe or empty roles: {roles}")
    if tensor_path.is_file():
        payload = json.loads(tensor_path.read_text(encoding="utf-8"))
        declared = set(payload.get("tensor_names", []))
        required = {field.name for field in FIELDS if field.level == "tensor" and field.required}
        result["required_tensor_names_declared"] = required <= declared
    return result


def write_protocol(out: Path, dataset_name: str) -> None:
    protocol = {
        "dataset": dataset_name,
        "primary_model": "frozen memory-based temporal GNN (TGN preferred)",
        "operator": "the exact frozen event/message aggregation map, not an externally reconstructed Laplacian",
        "state": "pre-update node memory entering the frozen predictor",
        "transport": "stable entity identity with explicit rectangular birth/death restriction-extension maps",
        "primary_endpoint": "strictly future fixed-inference loss, never best-action identity",
        "mechanism_gates": {
            "validation_reproduction_max_abs_error": 5e-5,
            "permutation_prediction_max_abs_error": 1e-5,
            "permutation_state_median_relative_error": 1e-4,
            "graph_hidden_median_relative_effect": 1e-3,
            "graph_prediction_median_abs_effect": 1e-4,
            "defect_hidden_pooled_spearman": 0.1,
            "defect_hidden_positive_block_fraction": 0.6,
        },
        "frozen_counterfactuals": [
            "native event graph",
            "stale previous event graph",
            "identity/self-only aggregation",
            "mismatched entity-permuted graph",
            "correctly covariant permutation of graph, state, and transport",
        ],
        "split_order": ["train", "adapter_fit", "validation", "calibration", "fresh_lockbox"],
        "hard_boundary": "No test/fresh-lockbox performance may be read before every mechanism gate and score definition is frozen.",
    }
    (out / "TGB_ROUTECERT_PROTOCOL.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = args.out_dir.resolve()
    if out.exists():
        if not args.overwrite:
            raise FileExistsError(out)
        shutil.rmtree(out)
    out.mkdir(parents=True)
    development_root = args.development_root.expanduser().resolve()
    model_root = args.model_root.expanduser().resolve()
    package = package_version("py-tgb")
    dataset_inventory = safe_inventory(development_root)
    model_inventory = safe_inventory(model_root)
    source_hits = scan_source_contract(model_root)
    export_audit = validate_export(args.export_root)
    package_ok = package is not None and version_tuple(package) >= version_tuple(args.minimum_py_tgb_version)
    dataset_ok = development_root.is_dir() and bool(dataset_inventory)
    source_ok = all(source_hits[key] for key in ("operator", "memory", "aggregation", "prediction"))
    checkpoint_ok = any(record["suffix"] in {".pt", ".pth", ".ckpt"} for record in model_inventory)
    export_complete = all(
        export_audit[key]
        for key in (
            "root_exists",
            "metadata_exists",
            "tensor_manifest_exists",
            "safe_roles_only",
            "required_metadata_columns_present",
            "required_tensor_names_declared",
        )
    )
    if not package_ok:
        decision = "BLOCKED_INSTALL_OR_VERSION_PY_TGB"
    elif not dataset_ok:
        decision = "BLOCKED_LOCAL_DEVELOPMENT_ASSET"
    elif not source_ok or not checkpoint_ok:
        decision = "BLOCKED_FROZEN_MODEL_EXPORT"
    elif not export_complete:
        decision = "READY_IMPLEMENT_MECHANISM_EXPORT_HOOK"
    else:
        decision = "READY_RUN_DEVELOPMENT_MECHANISM_AUDIT"
    with (out / "required_export_contract.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(FIELDS[0]).keys()))
        writer.writeheader()
        for field in FIELDS:
            writer.writerow(asdict(field))
    write_protocol(out, args.dataset_name)
    summary = {
        "created_utc": utc_now(),
        "scope": "TGB development/validation mechanism preflight only; no test or lockbox performance read",
        "decision": decision,
        "dataset_name": args.dataset_name,
        "development_root": str(development_root),
        "model_root": str(model_root),
        "package": {
            "py_tgb_version": package,
            "minimum": args.minimum_py_tgb_version,
            "package_ok": package_ok,
            "tgb_importable": importlib.util.find_spec("tgb") is not None,
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "dataset_safe_files": len(dataset_inventory),
        "model_safe_files": len(model_inventory),
        "frozen_checkpoint_found": checkpoint_ok,
        "source_contract_hits": source_hits,
        "source_contract_complete": source_ok,
        "export_audit": export_audit,
        "hard_checks": {
            "no_protected_filename_in_inventory": True,
            "no_test_or_lockbox_performance_read": True,
            "package_gate_explicit": True,
            "actual_operator_export_required": True,
            "node_memory_export_required": True,
            "rectangular_transport_export_required": True,
            "mechanism_gate_precedes_performance": True,
        },
        "next_action": {
            "BLOCKED_INSTALL_OR_VERSION_PY_TGB": "Install/upgrade py-tgb in the dedicated environment, then rerun preflight.",
            "BLOCKED_LOCAL_DEVELOPMENT_ASSET": "Provide only local development/train TGB assets; do not open performance partitions.",
            "BLOCKED_FROZEN_MODEL_EXPORT": "Provide a frozen memory-based temporal GNN checkpoint and source adapter.",
            "READY_IMPLEMENT_MECHANISM_EXPORT_HOOK": "Implement the required export contract on development/validation only.",
            "READY_RUN_DEVELOPMENT_MECHANISM_AUDIT": "Run reproduction, equivariance, graph sensitivity, and defect-hidden alignment gates.",
        }[decision],
    }
    (out / "dataset_safe_inventory.json").write_text(json.dumps(dataset_inventory, indent=2) + "\n", encoding="utf-8")
    (out / "model_safe_inventory.json").write_text(json.dumps(model_inventory, indent=2) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    status = [
        "# TGB ROUTECERT mechanism preflight v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        "Data boundary: development/validation inventory and frozen model metadata only; no test or lockbox performance read.",
        "",
        f"- Dataset: `{args.dataset_name}`",
        f"- py-tgb: `{package}` (minimum `{args.minimum_py_tgb_version}`)",
        f"- Safe development files: {len(dataset_inventory)}",
        f"- Frozen checkpoint found: {checkpoint_ok}",
        f"- Actual operator/state source contract found: {source_ok}",
        f"- Export contract complete: {export_complete}",
        "",
        f"Next: {summary['next_action']}",
    ]
    (out / "FROZEN_STATUS.md").write_text("\n".join(status) + "\n", encoding="utf-8")
    manifest = {path.name: sha256(path) for path in sorted(out.iterdir()) if path.is_file()}
    (out / "output_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Output:", out)


if __name__ == "__main__":
    main()
