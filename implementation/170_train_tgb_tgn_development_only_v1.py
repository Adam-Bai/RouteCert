from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FORBIDDEN_EXECUTABLE_PATTERNS = (
    "dataset.load_test_ns()",
    "split_mode=\"test\"",
    "split_mode='test'",
    "test_loader =",
    "test_mask =",
    "test_data =",
    "perf_metric_test =",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and optionally run a TGB tgbl-wiki TGN trainer that "
            "uses train/validation only, freezes the early-stopped model, "
            "and contains no executable test path."
        )
    )
    parser.add_argument("--official-source", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help=(
            "Project-owned parent directory containing tgbl_wiki. The "
            "generated trainer converts this absolute path to the relative "
            "root expected by py-tgb."
        ),
    )
    parser.add_argument("--frozen-out", type=Path, required=True)
    parser.add_argument("--generated-script", type=Path, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("tgn_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected one {label} block, found {count}.")
    return source.replace(old, new, 1)


def build_generated_source(official: str, official_sha256: str) -> str:
    native_last_aggregator = '''class LastAggregator(torch.nn.Module):
    r"""Dependency-free equivalent of TGB's last-message aggregator.

    It selects the message at the maximum timestamp for each destination.
    Timestamp ties are resolved by the earliest source position, matching the
    stable first-maximum convention used for this frozen ROUTECERT run.
    """

    def forward(self, msg, index, t, dim_size):
        if msg.size(0) != index.numel() or t.numel() != index.numel():
            raise ValueError("msg, index, and t must have the same row count")
        out = msg.new_zeros((dim_size, msg.size(-1)))
        if t.numel() == 0:
            return out
        if not hasattr(torch.Tensor, "scatter_reduce_"):
            raise RuntimeError("Native LastAggregator requires scatter_reduce_")
        if t.dtype.is_floating_point:
            minimum = torch.finfo(t.dtype).min
        else:
            minimum = torch.iinfo(t.dtype).min
        max_t = torch.full(
            (dim_size,), minimum, dtype=t.dtype, device=t.device
        )
        max_t.scatter_reduce_(
            0, index, t, reduce="amax", include_self=True
        )
        positions = torch.arange(t.numel(), device=index.device)
        winners = t == max_t[index]
        argmax = torch.full(
            (dim_size,), t.numel(), dtype=torch.long, device=index.device
        )
        argmax.scatter_reduce_(
            0,
            index[winners],
            positions[winners],
            reduce="amin",
            include_self=True,
        )
        mask = argmax < msg.size(0)
        out[mask] = msg[argmax[mask]]
        return out


def _routecert_test_native_last_aggregator():
    messages = torch.tensor(
        [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]
    )
    groups = torch.tensor([0, 0, 2, 2], dtype=torch.long)
    timestamps = torch.tensor([5, 7, 9, 9], dtype=torch.long)
    expected = torch.tensor(
        [[2.0, 20.0], [0.0, 0.0], [3.0, 30.0], [0.0, 0.0]]
    )
    observed = LastAggregator()(messages, groups, timestamps, dim_size=4)
    if not torch.equal(observed, expected):
        raise RuntimeError(
            "Native LastAggregator self-test failed: "
            f"observed={observed.tolist()} expected={expected.tolist()}"
        )
    return True


ROUTECERT_NATIVE_LAST_AGGREGATOR_SELF_TEST = (
    _routecert_test_native_last_aggregator()
)
'''
    data_block = '''# data loading
dataset = PyGLinkPropPredDataset(name=DATA, root="datasets")
train_mask = dataset.train_mask
val_mask = dataset.val_mask
test_mask = dataset.test_mask
data = dataset.get_TemporalData()
data = data.to(device)
metric = dataset.eval_metric

train_data = data[train_mask]
val_data = data[val_mask]
test_data = data[test_mask]

train_loader = TemporalDataLoader(train_data, batch_size=BATCH_SIZE)
val_loader = TemporalDataLoader(val_data, batch_size=BATCH_SIZE)
test_loader = TemporalDataLoader(test_data, batch_size=BATCH_SIZE)
'''
    development_block = '''# data loading: ROUTECERT development-only boundary
# PyGLinkPropPredDataset exposes the official masks, but this trainer never
# constructs a test subset, never loads test negatives, and never evaluates
# test performance.  The benchmark test split remains unopened.
import tgb.linkproppred.dataset_pyg as _routecert_tgb_dataset_pyg

_routecert_data_root = Path(
    os.environ["ROUTECERT_TGB_DATA_ROOT"]
).expanduser().resolve()
_routecert_tgb_package_root = Path(
    _routecert_tgb_dataset_pyg.__file__
).resolve().parents[1]
_routecert_loader_root = os.path.relpath(
    _routecert_data_root,
    _routecert_tgb_package_root,
)
dataset = PyGLinkPropPredDataset(name=DATA, root=_routecert_loader_root)
train_mask = dataset.train_mask
val_mask = dataset.val_mask
_full_data = dataset.get_TemporalData()
metric = dataset.eval_metric

_n_train = int(train_mask.sum())
_n_validation = int(val_mask.sum())
_development_mask = train_mask | val_mask
data = _full_data[_development_mask].to(device)
del _full_data

train_data = data[:_n_train]
val_data = data[_n_train:_n_train + _n_validation]

# The integer IDs in tgbl-wiki are not guaranteed to be dense.  Tensor
# capacity therefore cannot be the number of unique IDs.  Load validation
# negatives now (and only validation negatives), then compute the exact
# development address space from train/validation positives and validation
# negative destinations.  This never reads the test negative file.
dataset.load_val_ns()
_routecert_validation_eval_set = dataset.negative_sampler.eval_set
_routecert_validation_eval_keys = sorted(
    _routecert_validation_eval_set.keys()
)
if _routecert_validation_eval_keys != ["val"]:
    raise RuntimeError(
        "Expected exactly the validation negative set; observed keys "
        f"{_routecert_validation_eval_keys}"
    )
_routecert_validation_negative_values = list(
    _routecert_validation_eval_set["val"].values()
)
if not _routecert_validation_negative_values:
    raise RuntimeError("The validation negative set is empty")
_routecert_validation_negative_max_node_id = max(
    int(np.max(np.asarray(values)))
    for values in _routecert_validation_negative_values
    if len(values) > 0
)
_routecert_development_positive_max_node_id = int(
    torch.maximum(data.src.max(), data.dst.max())
)
_routecert_development_max_node_id = max(
    _routecert_development_positive_max_node_id,
    _routecert_validation_negative_max_node_id,
)
_routecert_development_node_capacity = (
    _routecert_development_max_node_id + 1
)
if _routecert_development_node_capacity <= 0:
    raise RuntimeError("Invalid development node capacity")

# Do not assign the capacity back to TemporalData.  In PyG, num_nodes may be
# inferred from the positive edge tensors, so a scalar assignment is not a
# reliable allocation contract.  Every node-addressed runtime array below is
# rewritten to use _routecert_development_node_capacity explicitly.

print(
    "ROUTECERT development node-capacity audit:",
    {
        "positive_max": _routecert_development_positive_max_node_id,
        "validation_negative_max": (
            _routecert_validation_negative_max_node_id
        ),
        "capacity": _routecert_development_node_capacity,
        "loaded_negative_sets": _routecert_validation_eval_keys,
    },
)

train_loader = TemporalDataLoader(train_data, batch_size=BATCH_SIZE)
val_loader = TemporalDataLoader(val_data, batch_size=BATCH_SIZE)
'''
    transformed = replace_once(
        official,
        data_block,
        development_block,
        "official data-loading",
    )
    transformed = replace_once(
        transformed,
        "from modules.msg_agg import LastAggregator\n",
        native_last_aggregator + "\n",
        "torch_scatter LastAggregator import",
    )
    transformed = replace_once(
        transformed,
        "min_dst_idx, max_dst_idx = int(data.dst.min()), int(data.dst.max())",
        (
            "min_dst_idx, max_dst_idx = "
            "int(train_data.dst.min()), int(train_data.dst.max())"
        ),
        "training negative-sampling range",
    )
    transformed = replace_once(
        transformed,
        "    dataset.load_val_ns()\n",
        '''    if sorted(neg_sampler.eval_set.keys()) != ["val"]:
        raise RuntimeError(
            "Validation negatives were not exclusively preloaded"
        )
''',
        "validation-negative preload guard",
    )
    # The official trainer allocates three node-addressed objects from
    # data.num_nodes: LastNeighborLoader, TGNMemory, and assoc.  The
    # development TemporalData omits validation-only negative destinations,
    # so its inferred num_nodes can be smaller than the required address
    # capacity.  Replace all three allocations explicitly and fail closed if
    # the official source changes.
    node_capacity_occurrences = transformed.count("data.num_nodes")
    if node_capacity_occurrences != 3:
        raise RuntimeError(
            "Expected exactly three official data.num_nodes allocations "
            f"(neighbor loader, memory, assoc); found "
            f"{node_capacity_occurrences}."
        )
    transformed = transformed.replace(
        "data.num_nodes",
        "_routecert_development_node_capacity",
    )
    if "data.num_nodes" in transformed:
        raise RuntimeError(
            "Generated trainer still contains an inferred node-capacity read."
        )
    marker = "    # ==================================================== Test"
    index = transformed.find(marker)
    if index < 0:
        raise RuntimeError("Could not locate the official test-stage marker.")
    if transformed.find(marker, index + 1) >= 0:
        raise RuntimeError("Multiple test-stage markers found.")
    prefix = transformed[:index]
    appendix = f'''    # ==================================================== ROUTECERT freeze
    # Reload the validation-selected checkpoint and freeze it.  No test data,
    # negative samples, metric, or performance is accessed below.
    early_stopper.load_checkpoint(model)

    import hashlib as _routecert_hashlib
    import importlib.metadata as _routecert_metadata
    import json as _routecert_json
    from datetime import datetime as _routecert_datetime, timezone as _routecert_timezone

    _frozen_root = Path(os.environ["ROUTECERT_TGN_FROZEN_OUT"]).resolve()
    _run_root = _frozen_root / f"seed_{{SEED}}_run_{{run_idx}}"
    _run_root.mkdir(parents=True, exist_ok=False)
    _checkpoint_path = _run_root / "frozen_tgn_development_only.pth"

    torch.save(
        {{name: component.state_dict() for name, component in model.items()}},
        _checkpoint_path,
    )

    _checkpoint_sha256 = _routecert_hashlib.sha256(
        _checkpoint_path.read_bytes()
    ).hexdigest()
    _generated_source_sha256 = _routecert_hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()

    _freeze = {{
        "created_utc": _routecert_datetime.now(_routecert_timezone.utc).isoformat(),
        "status": "FROZEN_TGB_TGN_DEVELOPMENT_ONLY_NO_TEST_READ",
        "dataset": DATA,
        "model": MODEL_NAME,
        "official_source_sha256": "{official_sha256}",
        "generated_source_sha256": _generated_source_sha256,
        "checkpoint_sha256": _checkpoint_sha256,
        "checkpoint_path": str(_checkpoint_path),
        "run": int(run_idx),
        "seed": int(SEED),
        "best_epoch": int(early_stopper.best_epoch),
        "best_validation_metric": float(early_stopper.best_sofar),
        "validation_metric_name": metric,
        "validation_history": [float(value) for value in val_perf_list],
        "requested_dataset_root": str(_routecert_data_root),
        "py_tgb_relative_loader_root": _routecert_loader_root,
        "development_node_capacity": int(
            _routecert_development_node_capacity
        ),
        "development_positive_max_node_id": int(
            _routecert_development_positive_max_node_id
        ),
        "validation_negative_max_node_id": int(
            _routecert_validation_negative_max_node_id
        ),
        "development_max_addressed_node_id": int(
            _routecert_development_max_node_id
        ),
        "loaded_negative_sets": _routecert_validation_eval_keys,
        "train_rows": int(train_data.num_events),
        "validation_rows": int(val_data.num_events),
        "train_validation_seconds": float(train_val_time),
        "device": str(device),
        "torch_version": torch.__version__,
        "py_tgb_version": _routecert_metadata.version("py-tgb"),
        "configuration": {{
            "learning_rate": float(LR),
            "batch_size": int(BATCH_SIZE),
            "maximum_epochs": int(NUM_EPOCH),
            "memory_dimension": int(MEM_DIM),
            "time_dimension": int(TIME_DIM),
            "embedding_dimension": int(EMB_DIM),
            "neighbors": int(NUM_NEIGHBORS),
            "tolerance": float(TOLERANCE),
            "patience": float(PATIENCE),
        }},
        "model_components": {{
            name: component.__class__.__name__
            for name, component in model.items()
        }},
        "native_last_aggregator": {{
            "implementation": "torch.Tensor.scatter_reduce_",
            "timestamp_tie_policy": "earliest source position",
            "self_test_passed": bool(
                ROUTECERT_NATIVE_LAST_AGGREGATOR_SELF_TEST
            ),
            "torch_scatter_dependency": False,
        }},
        "data_access": {{
            "train_used": True,
            "validation_used": True,
            "test_subset_constructed": False,
            "test_negative_samples_loaded": False,
            "test_performance_evaluated": False,
            "global_node_unique_count_used_as_capacity": False,
            "development_capacity_from_positive_and_validation_ids": True,
            "protected_edge_or_label_used_for_training": False,
        }},
        "claim_boundary": (
            "Frozen development-only checkpoint selected by validation MRR. "
            "No test or lockbox performance was read."
        ),
    }}

    (_run_root / "FROZEN_CHECKPOINT.json").write_text(
        _routecert_json.dumps(_freeze, indent=2, sort_keys=True) + "\\n",
        encoding="utf-8",
    )
    (_run_root / "FROZEN_STATUS.md").write_text(
        "# TGB TGN development-only checkpoint\\n\\n"
        + f"Decision: **FROZEN_DEVELOPMENT_ONLY_NO_TEST_READ**\\n\\n"
        + f"- Seed: {{SEED}}\\n"
        + f"- Run: {{run_idx}}\\n"
        + f"- Best epoch: {{early_stopper.best_epoch}}\\n"
        + f"- Best validation {{metric}}: {{float(early_stopper.best_sofar):.10f}}\\n"
        + f"- Checkpoint SHA256: `{{_checkpoint_sha256}}`\\n\\n"
        + "No test subset, test negatives, or test performance was read.\\n",
        encoding="utf-8",
    )

    print("=" * 88)
    print("FROZEN TGB TGN DEVELOPMENT-ONLY CHECKPOINT")
    print("checkpoint =", _checkpoint_path)
    print("best epoch =", early_stopper.best_epoch)
    print("best validation", metric, "=", float(early_stopper.best_sofar))
    print("test performance read = False")
    print("=" * 88)
'''
    return prefix + appendix


def executable_test_audit(source: str) -> dict[str, Any]:
    findings = {
        pattern: source.count(pattern)
        for pattern in FORBIDDEN_EXECUTABLE_PATTERNS
    }
    tree = ast.parse(source)
    loaded_attributes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {
            "test_mask",
            "load_test_ns",
        }:
            loaded_attributes.append(node.attr)
    return {
        "forbidden_pattern_counts": findings,
        "forbidden_ast_attributes": sorted(set(loaded_attributes)),
        "passed": not any(findings.values()) and not loaded_attributes,
    }


def infer_repo_root(source: Path) -> Path:
    expected = ("tgbl-wiki", "linkproppred", "examples")
    actual = tuple(source.parents[index].name for index in range(3))
    if actual != expected:
        raise RuntimeError(
            "Official source must be TGB/examples/linkproppred/tgbl-wiki/tgn.py; "
            f"observed parent chain {actual}."
        )
    return source.parents[3]


def main() -> None:
    args = parse_args()
    source_path = args.official_source.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    frozen_out = args.frozen_out.expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    dataset_directory = dataset_root / "tgbl_wiki"
    if not dataset_directory.is_dir():
        raise FileNotFoundError(
            "Expected the downloaded dataset at "
            f"{dataset_directory}."
        )
    repo_root = infer_repo_root(source_path)
    modules_root = repo_root / "modules"
    required_modules = (
        "decoder.py",
        "emb_module.py",
        "msg_func.py",
        "msg_agg.py",
        "neighbor_loader.py",
        "memory_module.py",
        "early_stopping.py",
    )
    missing_modules = [
        name for name in required_modules
        if not (modules_root / name).is_file()
    ]
    if missing_modules:
        raise FileNotFoundError(
            "The official TGB repository-level modules/ contract is "
            f"incomplete under {modules_root}; missing {missing_modules}."
        )
    official_bytes = source_path.read_bytes()
    official_sha256 = sha256_bytes(official_bytes)
    official = official_bytes.decode("utf-8")
    generated = build_generated_source(official, official_sha256)
    audit = executable_test_audit(generated)
    if not audit["passed"]:
        raise RuntimeError(f"Generated trainer failed the no-test audit: {audit}")
    generated_path = (
        args.generated_script.expanduser().resolve()
        if args.generated_script is not None
        else source_path.parent
        / ".routecert_generated"
        / "tgn_development_only_generated.py"
    )
    generated_path.parent.mkdir(parents=True, exist_ok=True)
    generated_path.write_text(generated, encoding="utf-8")
    compile(generated, str(generated_path), "exec")
    frozen_out.mkdir(parents=True, exist_ok=True)
    preparation = {
        "created_utc": utc_now(),
        "status": "PREPARED_DEVELOPMENT_ONLY_TRAINER",
        "official_source": str(source_path),
        "official_source_sha256": official_sha256,
        "generated_script": str(generated_path),
        "generated_script_sha256": sha256_file(generated_path),
        "repository_root": str(repo_root),
        "modules_root": str(modules_root),
        "required_module_files": list(required_modules),
        "dataset_root": str(dataset_root),
        "dataset_directory": str(dataset_directory),
        "frozen_output": str(frozen_out),
        "static_no_test_audit": audit,
        "hard_checks": {
            "official_source_structurally_matched": True,
            "test_subset_not_constructed": True,
            "test_negative_samples_not_loaded": True,
            "test_performance_not_evaluated": True,
            "negative_sampling_range_train_only": True,
            "generated_source_compiles": True,
            "official_module_contract_complete": True,
            "torch_scatter_dependency_removed": True,
            "native_last_aggregator_declared": True,
            "development_capacity_uses_validation_ids_not_test_ids": True,
            "all_node_addressed_arrays_use_explicit_development_capacity": (
                "data.num_nodes" not in generated
                and generated.count(
                    "_routecert_development_node_capacity"
                ) >= 6
            ),
        },
    }
    audit_path = frozen_out / "TRAINER_PREPARATION_AUDIT.json"
    audit_path.write_text(
        json.dumps(preparation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(preparation, indent=2))
    if args.prepare_only:
        print("Prepared only; model training not started.")
        return
    tgn_args = list(args.tgn_args)
    if tgn_args and tgn_args[0] == "--":
        tgn_args = tgn_args[1:]
    environment = os.environ.copy()
    environment["ROUTECERT_TGN_FROZEN_OUT"] = str(frozen_out)
    environment["ROUTECERT_TGB_DATA_ROOT"] = str(dataset_root)
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(repo_root), existing_pythonpath) if part
    )
    command = [sys.executable, str(generated_path), *tgn_args]
    print("Launching:", " ".join(command))
    subprocess.run(
        command,
        cwd=repo_root,
        env=environment,
        check=True,
    )
    checkpoint_files = sorted(frozen_out.rglob("frozen_tgn_development_only.pth"))
    if not checkpoint_files:
        raise RuntimeError("Training completed without a frozen checkpoint.")
    final = {
        **preparation,
        "status": "TRAINING_COMPLETE_FROZEN_DEVELOPMENT_ONLY",
        "checkpoint_files": [str(path) for path in checkpoint_files],
        "checkpoint_sha256": {
            str(path): sha256_file(path)
            for path in checkpoint_files
        },
    }
    (frozen_out / "summary.json").write_text(
        json.dumps(final, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
