from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPECTED_TRAINER_SHA256 = (
    "d1434c38e24e90390c61e4365e0d17d9"
    "2a5b8269f1dbbdb5221d1ae5b63fdfb7"
)
EXPECTED_OFFICIAL_TGN_SHA256 = (
    "23e2af35b76ae4cdd3b23bff1c932649"
    "58e0f8a1de8a64e1e0f900d33bed9c39"
)
REQUIRED_MODULES = (
    "decoder.py",
    "emb_module.py",
    "msg_func.py",
    "msg_agg.py",
    "neighbor_loader.py",
    "memory_module.py",
    "early_stopping.py",
    "time_enc.py",
)
EXPECTED_OFFICIAL_MODULE_SHA256 = {
    "decoder.py": (
        "efbf21afa5125303101a0ca03aa0df51d70fbae30e7c7c574b04e57614e56eb5"
    ),
    "early_stopping.py": (
        "61f8e147b0291268ce25b08012ca153b7e77ce4f93a26343436824819f1206cc"
    ),
    "emb_module.py": (
        "c06c570816d7792d4b9027912fe64aa75139610b9f1c2048f6024eb953f3ff86"
    ),
    "memory_module.py": (
        "e84773828444474def7ea369268b2fcd4880674210dc048164f34534ef9ae04e"
    ),
    "msg_agg.py": (
        "70813206e045d823d6b5ad65bf55012438b844f0b0acc699de3cf55dcb10f74c"
    ),
    "msg_func.py": (
        "12ea4a8359153447a2d930e39d4c640c165032fb68501f94ccffcf3ca6b42eea"
    ),
    "neighbor_loader.py": (
        "54e2ababefd7e7789a31db7aeba588f7980cbcdd55366cca533aad798885fce7"
    ),
    "time_enc.py": (
        "335e49608b251ee64a3fbcaf41f76add072234bbbfd4f4382d38df0cb1affdad"
    ),
}
PROTECTED_TOKENS = (
    "test",
    "lockbox",
    "outer",
    "untouched",
    "confirmatory",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the complete tgbl-wiki ROUTECERT runtime contract before "
            "training. Reads train/validation metadata and validation "
            "negative samples only; never loads test negatives or evaluates "
            "test performance."
        )
    )
    parser.add_argument("--trainer-script", type=Path, required=True)
    parser.add_argument("--official-source", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--generated-script",
        type=Path,
        default=None,
        help=(
            "Prepared generated trainer to audit. If omitted, use the "
            "official example directory's legacy default path."
        ),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--expected-trainer-sha256",
        default=EXPECTED_TRAINER_SHA256,
    )
    parser.add_argument(
        "--expected-official-sha256",
        default=EXPECTED_OFFICIAL_TGN_SHA256,
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def module_path(name: str) -> str | None:
    module = importlib.import_module(name)
    value = getattr(module, "__file__", None)
    return str(Path(value).resolve()) if value is not None else None


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    trainer = args.trainer_script.expanduser().resolve()
    official = args.official_source.expanduser().resolve()
    repository = args.repository_root.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    dataset_directory = dataset_root / "tgbl_wiki"
    output = args.out_dir.expanduser().resolve()

    if output.exists():
        raise FileExistsError(
            f"Audit output already exists; use a new path: {output}"
        )
    output.mkdir(parents=True)

    paths = {
        "trainer_script": trainer,
        "official_source": official,
        "repository_root": repository,
        "modules_root": repository / "modules",
        "dataset_root": dataset_root,
        "dataset_directory": dataset_directory,
        "generated_script": (
            args.generated_script.expanduser().resolve()
            if args.generated_script is not None
            else official.parent
            / ".routecert_generated"
            / "tgn_development_only_generated.py"
        ),
    }
    path_rows: list[dict[str, Any]] = []
    for label, path in paths.items():
        path_rows.append(
            {
                "label": label,
                "path": str(path),
                "exists": path.exists(),
                "is_file": path.is_file(),
                "is_dir": path.is_dir(),
                "realpath": str(path.resolve(strict=False)),
            }
        )

    missing_required_paths = [
        label
        for label in ("trainer_script", "official_source", "repository_root")
        if not paths[label].exists()
    ]
    if missing_required_paths:
        write_csv(output / "path_audit.csv", path_rows)
        raise FileNotFoundError(
            f"Missing required paths: {missing_required_paths}"
        )

    module_rows: list[dict[str, Any]] = []
    discovered_module_files = sorted(
        (repository / "modules").glob("*.py")
    )
    discovered_module_names = {path.name for path in discovered_module_files}
    module_names = sorted(discovered_module_names | set(REQUIRED_MODULES))
    for name in module_names:
        path = repository / "modules" / name
        module_rows.append(
            {
                "name": name,
                "required": name in REQUIRED_MODULES,
                "path": str(path),
                "exists": path.is_file(),
                "sha256": sha256_file(path) if path.is_file() else "",
                "expected_official_sha256": (
                    EXPECTED_OFFICIAL_MODULE_SHA256.get(name, "")
                ),
                "matches_official_main": (
                    path.is_file()
                    and name in EXPECTED_OFFICIAL_MODULE_SHA256
                    and sha256_file(path)
                    == EXPECTED_OFFICIAL_MODULE_SHA256[name]
                ),
                "size_bytes": path.stat().st_size if path.is_file() else 0,
            }
        )

    hashes = {
        "trainer_script": sha256_file(trainer),
        "official_source": sha256_file(official),
    }
    generated_path = paths["generated_script"]
    generated_source = ""
    if generated_path.is_file():
        hashes["generated_script"] = sha256_file(generated_path)
        generated_source = generated_path.read_text(encoding="utf-8")

    trainer_source = trainer.read_text(encoding="utf-8")
    official_source = official.read_text(encoding="utf-8")

    sys.path.insert(0, str(repository))
    import torch
    import torch_geometric
    import numpy as np
    import tgb.linkproppred.dataset_pyg as dataset_pyg
    from modules.neighbor_loader import LastNeighborLoader
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset

    imported_modules = {
        name: module_path(name)
        for name in (
            "torch",
            "torch_geometric",
            "tgb",
            "tgb.linkproppred.dataset",
            "tgb.linkproppred.dataset_pyg",
            "tgb.linkproppred.negative_sampler",
            "modules.neighbor_loader",
            "modules.memory_module",
            "modules.emb_module",
        )
    }

    tgb_package_root = Path(dataset_pyg.__file__).resolve().parents[1]
    loader_root = os.path.relpath(dataset_root, tgb_package_root)
    resolved_loader_directory = (
        tgb_package_root / loader_root / "tgbl_wiki"
    ).resolve()

    if not dataset_directory.is_dir():
        raise FileNotFoundError(dataset_directory)

    safe_data_rows: list[dict[str, Any]] = []
    protected_file_count = 0
    for path in sorted(dataset_directory.rglob("*")):
        if not path.is_file():
            continue
        lowered = path.name.lower()
        if any(token in lowered for token in PROTECTED_TOKENS):
            protected_file_count += 1
            continue
        safe_data_rows.append(
            {
                "relative_path": str(path.relative_to(dataset_directory)),
                "size_bytes": path.stat().st_size,
                "suffix": path.suffix.lower(),
            }
        )

    dataset = PyGLinkPropPredDataset(
        name="tgbl-wiki",
        root=loader_root,
        download=False,
    )
    train_mask = dataset.train_mask
    validation_mask = dataset.val_mask
    full_data = dataset.get_TemporalData()
    development_mask = train_mask | validation_mask
    development_data = full_data[development_mask]
    train_rows = int(train_mask.sum())
    validation_rows = int(validation_mask.sum())
    positive_max = int(
        torch.maximum(
            development_data.src.max(),
            development_data.dst.max(),
        )
    )
    development_inferred_num_nodes = int(development_data.num_nodes)
    official_unique_node_count = int(dataset.num_nodes)

    dataset.load_val_ns()
    eval_keys = sorted(dataset.negative_sampler.eval_set.keys())
    if eval_keys != ["val"]:
        raise RuntimeError(
            f"Expected only validation negatives, observed {eval_keys}"
        )
    validation_map = dataset.negative_sampler.eval_set["val"]
    negative_arrays = [
        np.asarray(values)
        for values in validation_map.values()
        if len(values) > 0
    ]
    if not negative_arrays:
        raise RuntimeError("Validation negative set is empty")
    validation_negative_max = max(
        int(values.max()) for values in negative_arrays
    )
    validation_negative_min = min(
        int(values.min()) for values in negative_arrays
    )
    validation_negative_values = sum(
        int(values.size) for values in negative_arrays
    )
    development_max = max(positive_max, validation_negative_max)
    development_capacity = development_max + 1

    probe = LastNeighborLoader(
        development_capacity,
        size=1,
        device=torch.device("cpu"),
    )
    probe_node = torch.tensor(
        [development_capacity - 1],
        dtype=torch.long,
    )
    probe_result = probe(probe_node)
    neighbor_capacity_probe_passed = (
        int(probe.neighbors.size(0)) == development_capacity
        and int(probe_result[0].max()) == development_capacity - 1
    )

    expected_repo_prefix = str(repository) + os.sep
    import_resolution_checks = {
        key: (
            value is None
            if key == "tgb"
            else value is not None and value.startswith(expected_repo_prefix)
        )
        for key, value in imported_modules.items()
        if key.startswith("modules.") or key.startswith("tgb")
    }

    generated_checks = {
        "exists": generated_path.is_file(),
        "contains_latest_validation_capacity": (
            "_routecert_validation_negative_max_node_id" in generated_source
        ),
        "contains_development_capacity": (
            "_routecert_development_node_capacity" in generated_source
        ),
        "contains_stale_unique_count_capacity": (
            "_routecert_global_num_nodes" in generated_source
        ),
        "contains_inferred_data_num_nodes": (
            "data.num_nodes" in generated_source
        ),
        "explicit_capacity_reference_count": generated_source.count(
            "_routecert_development_node_capacity"
        ),
        "explicit_capacity_used_by_neighbor_loader": (
            "LastNeighborLoader("
            "_routecert_development_node_capacity" in generated_source
        ),
        "explicit_capacity_used_by_memory": (
            "TGNMemory(\n"
            "        _routecert_development_node_capacity," in generated_source
        ),
        "explicit_capacity_used_by_assoc": (
            "torch.empty("
            "_routecert_development_node_capacity" in generated_source
        ),
        "contains_test_negative_load": (
            "dataset.load_test_ns()" in generated_source
        ),
        "contains_test_evaluation": (
            'split_mode="test"' in generated_source
            or "split_mode='test'" in generated_source
        ),
    }

    checks = {
        "trainer_hash_is_latest": (
            hashes["trainer_script"] == args.expected_trainer_sha256
        ),
        "official_tgn_hash_matches": (
            hashes["official_source"] == args.expected_official_sha256
        ),
        "all_official_modules_present": all(
            any(row["name"] == name and row["exists"] for row in module_rows)
            for name in REQUIRED_MODULES
        ),
        "all_required_modules_match_official_main": all(
            any(
                row["name"] == name and row["matches_official_main"]
                for row in module_rows
            )
            for name in REQUIRED_MODULES
        ),
        "all_tgb_and_module_imports_resolve_to_repository": all(
            import_resolution_checks.values()
        ),
        "dataset_realpath_matches_requested_root": (
            resolved_loader_directory == dataset_directory.resolve()
        ),
        "train_rows_expected": train_rows == 110232,
        "validation_rows_expected": validation_rows == 23621,
        "validation_negative_set_only": eval_keys == ["val"],
        "development_capacity_covers_positive_ids": (
            development_capacity > positive_max
        ),
        "development_capacity_covers_validation_negative_ids": (
            development_capacity > validation_negative_max
        ),
        "neighbor_loader_capacity_probe_passed": (
            neighbor_capacity_probe_passed
        ),
        "official_unique_count_not_used_as_address_capacity": (
            development_capacity != official_unique_node_count
            or development_capacity > validation_negative_max
        ),
        "latest_trainer_declares_validation_capacity": (
            "_routecert_validation_negative_max_node_id" in trainer_source
            and "_routecert_development_node_capacity" in trainer_source
        ),
        "latest_trainer_rewrites_all_node_capacity_reads": (
            'node_capacity_occurrences = transformed.count("data.num_nodes")'
            in trainer_source
            and "if node_capacity_occurrences != 3:" in trainer_source
            and '"_routecert_development_node_capacity",' in trainer_source
        ),
        "generated_script_exists": generated_path.is_file(),
        "generated_script_uses_explicit_capacity_everywhere": (
            generated_path.is_file()
            and not generated_checks["contains_inferred_data_num_nodes"]
            and generated_checks[
                "explicit_capacity_used_by_neighbor_loader"
            ]
            and generated_checks["explicit_capacity_used_by_memory"]
            and generated_checks["explicit_capacity_used_by_assoc"]
        ),
        "generated_script_has_latest_validation_capacity": (
            generated_checks["contains_latest_validation_capacity"]
            and generated_checks["contains_development_capacity"]
            and not generated_checks["contains_stale_unique_count_capacity"]
        ),
        "official_source_contains_test_but_generated_must_not": (
            "dataset.load_test_ns()" in official_source
        ),
        "no_test_negative_content_loaded": "test" not in eval_keys,
    }

    if not checks["trainer_hash_is_latest"]:
        decision = "STALE_TRAINER_SCRIPT_REPLACE_BEFORE_RUN"
    elif not all(checks.values()):
        decision = "BLOCKED_RUNTIME_CONTRACT"
    else:
        decision = "GO_RERUN_DEVELOPMENT_SMOKE"

    report = {
        "created_utc": utc_now(),
        "scope": (
            "Runtime/path/version and development-validation capacity audit; "
            "no test negatives or test performance read"
        ),
        "decision": decision,
        "environment": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cwd": str(Path.cwd()),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "torch_geometric_version": torch_geometric.__version__,
            "py_tgb_distribution_version": package_version("py-tgb"),
        },
        "hashes": hashes,
        "expected_hashes": {
            "trainer_script": args.expected_trainer_sha256,
            "official_source": args.expected_official_sha256,
        },
        "imported_modules": imported_modules,
        "import_resolution_checks": import_resolution_checks,
        "dataset_contract": {
            "requested_root": str(dataset_root),
            "dataset_directory": str(dataset_directory.resolve()),
            "tgb_package_root": str(tgb_package_root),
            "loader_root_argument": loader_root,
            "resolved_loader_directory": str(resolved_loader_directory),
            "train_rows": train_rows,
            "validation_rows": validation_rows,
            "development_positive_max_node_id": positive_max,
            "development_inferred_num_nodes": (
                development_inferred_num_nodes
            ),
            "official_unique_node_count": official_unique_node_count,
            "validation_negative_min_node_id": validation_negative_min,
            "validation_negative_max_node_id": validation_negative_max,
            "validation_negative_query_rows": len(validation_map),
            "validation_negative_values": validation_negative_values,
            "development_address_capacity": development_capacity,
            "loaded_negative_sets": eval_keys,
            "protected_named_files_excluded_from_inventory": (
                protected_file_count
            ),
        },
        "generated_script_checks": generated_checks,
        "checks": checks,
        "next_action": (
            "Replace trainer with the expected SHA256 before any training."
            if decision == "STALE_TRAINER_SCRIPT_REPLACE_BEFORE_RUN"
            else (
                "Run a new two-epoch development-only smoke directory."
                if decision == "GO_RERUN_DEVELOPMENT_SMOKE"
                else "Inspect failed checks; do not train."
            )
        ),
    }

    write_csv(output / "path_audit.csv", path_rows)
    write_csv(output / "official_module_hashes.csv", module_rows)
    write_csv(output / "safe_data_inventory.csv", safe_data_rows)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status_lines = [
        "# TGB ROUTECERT runtime contract audit v1",
        "",
        f"Created at: {report['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Trainer SHA256: `{hashes['trainer_script']}`",
        f"- Expected trainer SHA256: `{args.expected_trainer_sha256}`",
        f"- Official TGN SHA256: `{hashes['official_source']}`",
        f"- Train rows: {train_rows}",
        f"- Validation rows: {validation_rows}",
        f"- Official unique-node count: {official_unique_node_count}",
        f"- Development inferred nodes: {development_inferred_num_nodes}",
        f"- Development positive max ID: {positive_max}",
        f"- Validation-negative max ID: {validation_negative_max}",
        f"- Required development capacity: {development_capacity}",
        f"- Loaded negative sets: {eval_keys}",
        "",
        "No test negative content or test performance was read.",
    ]
    (output / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print("Output:", output)


if __name__ == "__main__":
    main()
