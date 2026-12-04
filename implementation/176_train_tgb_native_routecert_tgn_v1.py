from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any


FORBIDDEN_EXECUTABLE_PATTERNS = (
    "dataset.load_test_ns()",
    'split_mode="test"',
    "split_mode='test'",
    "test_loader =",
    "test_mask =",
    "test_data =",
    "perf_metric_test =",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train TGN with a native nonlinear intertwining penalty on "
            "train/validation only. The program derives its executable "
            "trainer from the audited 170 no-test generator, evaluates an "
            "eta grid on official validation MRR, and never constructs or "
            "reads the protected test partition."
        )
    )
    parser.add_argument("--official-source", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--base-trainer-source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--eta-grid",
        type=str,
        default="0,0.0001,0.001,0.01,0.1,1",
    )
    parser.add_argument("--minimum-common-nodes", type=int, default=8)
    parser.add_argument("--minimum-common-edges", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("tgn_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def import_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected one {label}, observed {count}")
    return source.replace(old, new, 1)


def eta_values(text: str) -> list[float]:
    values = sorted({float(item.strip()) for item in text.split(",")})
    if not values or values[0] != 0.0 or any(value < 0.0 for value in values):
        raise ValueError("eta grid must contain zero and only nonnegative values")
    if len(values) < 2:
        raise ValueError("eta grid must contain zero and a positive value")
    return values


def eta_tag(value: float) -> str:
    return format(value, ".12g").replace("-", "m").replace(".", "p")


def executable_audit(source: str) -> dict[str, Any]:
    findings = {
        pattern: source.count(pattern)
        for pattern in FORBIDDEN_EXECUTABLE_PATTERNS
    }
    tree = ast.parse(source)
    forbidden_attributes = sorted(
        {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr in {"test_mask", "load_test_ns"}
        }
    )
    return {
        "forbidden_pattern_counts": findings,
        "forbidden_ast_attributes": forbidden_attributes,
        "passed": not any(findings.values()) and not forbidden_attributes,
    }


NATIVE_TRAIN_FUNCTION = r'''def _routecert_induced_operator(
    edge_index,
    edge_t,
    edge_msg,
    local_to_common,
):
    """Restrict a local directed operator to transported common nodes."""
    if edge_index.numel() == 0:
        return (
            edge_index.new_empty((2, 0)),
            edge_t[:0],
            edge_msg[:0],
        )
    source_common = local_to_common[edge_index[0]]
    target_common = local_to_common[edge_index[1]]
    keep = (source_common >= 0) & (target_common >= 0)
    return (
        torch.stack(
            [source_common[keep], target_common[keep]],
            dim=0,
        ),
        edge_t[keep],
        edge_msg[keep],
    )


def _routecert_nonlinear_intertwining(
    previous,
    current_node_ids,
    current_edge_index,
    current_edge_t,
    current_edge_msg,
):
    """Compute G_t P M_{t-1} - P G_{t-1} M_{t-1} exactly on overlap.

    The transport is a rectangular partial identity between consecutive
    active-node sets. Both graph routes are recomputed with the current GNN
    parameters, so the penalty is differentiable and does not compare stale
    parameter versions. Node births/deaths are excluded rather than imputed.
    """
    previous_lookup = torch.full(
        (_routecert_development_node_capacity,),
        -1,
        dtype=torch.long,
        device=device,
    )
    previous_lookup[previous["node_ids"]] = torch.arange(
        previous["node_ids"].numel(), device=device
    )
    previous_positions = previous_lookup[current_node_ids]
    current_positions = torch.nonzero(
        previous_positions >= 0, as_tuple=False
    ).reshape(-1)
    if current_positions.numel() < _routecert_minimum_common_nodes:
        return None
    previous_positions = previous_positions[current_positions]
    common_count = int(current_positions.numel())

    current_to_common = torch.full(
        (current_node_ids.numel(),),
        -1,
        dtype=torch.long,
        device=device,
    )
    current_to_common[current_positions] = torch.arange(
        common_count, device=device
    )
    previous_to_common = torch.full(
        (previous["node_ids"].numel(),),
        -1,
        dtype=torch.long,
        device=device,
    )
    previous_to_common[previous_positions] = torch.arange(
        common_count, device=device
    )
    current_operator = _routecert_induced_operator(
        current_edge_index,
        current_edge_t,
        current_edge_msg,
        current_to_common,
    )
    previous_operator = _routecert_induced_operator(
        previous["edge_index"],
        previous["edge_t"],
        previous["edge_msg"],
        previous_to_common,
    )
    current_edges = int(current_operator[0].size(1))
    previous_edges = int(previous_operator[0].size(1))
    if min(current_edges, previous_edges) < _routecert_minimum_common_edges:
        return None

    # The same transported old evidence is evaluated through both operators.
    old_memory = previous["memory"][previous_positions]
    old_last_update = previous["last_update"][previous_positions]
    route_current_operator = model["gnn"](
        old_memory,
        old_last_update,
        current_operator[0],
        current_operator[1],
        current_operator[2],
    )
    route_previous_operator = model["gnn"](
        old_memory,
        old_last_update,
        previous_operator[0],
        previous_operator[1],
        previous_operator[2],
    )
    omega = route_current_operator - route_previous_operator
    scale = route_previous_operator.detach().square().mean().clamp_min(1e-12)
    normalized_defect = omega.square().mean() / scale
    return {
        "loss": normalized_defect,
        "omega_rms": torch.sqrt(omega.detach().square().mean()),
        "common_nodes": common_count,
        "current_edges": current_edges,
        "previous_edges": previous_edges,
        "current_nodes": int(current_node_ids.numel()),
        "previous_nodes": int(previous["node_ids"].numel()),
    }


def train():
    """Native task loss plus a nonlinear rectangular intertwining penalty."""
    model["memory"].train()
    model["gnn"].train()
    model["link_pred"].train()
    model["memory"].reset_state()
    neighbor_loader.reset_state()
    total_objective = 0.0
    total_link = 0.0
    total_weighted_compatibility = 0.0
    valid_compatibility_batches = 0
    total_batches = 0
    common_nodes_sum = 0
    current_nodes_sum = 0
    omega_rms_sum = 0.0
    previous = None

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        src, pos_dst, t, msg = batch.src, batch.dst, batch.t, batch.msg
        neg_dst = torch.randint(
            min_dst_idx,
            max_dst_idx + 1,
            (src.size(0),),
            dtype=torch.long,
            device=device,
        )
        n_id = torch.cat([src, pos_dst, neg_dst]).unique()
        n_id, edge_index, e_id = neighbor_loader(n_id)
        assoc[n_id] = torch.arange(n_id.size(0), device=device)
        memory_value, last_update = model["memory"](n_id)
        edge_t = data.t[e_id].to(device)
        edge_msg = data.msg[e_id].to(device)
        route = model["gnn"](
            memory_value,
            last_update,
            edge_index,
            edge_t,
            edge_msg,
        )
        pos_out = model["link_pred"](
            route[assoc[src]], route[assoc[pos_dst]]
        )
        neg_out = model["link_pred"](
            route[assoc[src]], route[assoc[neg_dst]]
        )
        link_loss = criterion(pos_out, torch.ones_like(pos_out))
        link_loss = link_loss + criterion(
            neg_out, torch.zeros_like(neg_out)
        )
        compatibility = None
        if previous is not None:
            compatibility = _routecert_nonlinear_intertwining(
                previous,
                n_id,
                edge_index,
                edge_t,
                edge_msg,
            )
        if compatibility is None:
            compatibility_loss = link_loss.new_zeros(())
        else:
            compatibility_loss = compatibility["loss"]
            valid_compatibility_batches += 1
            common_nodes_sum += compatibility["common_nodes"]
            current_nodes_sum += compatibility["current_nodes"]
            omega_rms_sum += float(compatibility["omega_rms"].cpu())
        objective = link_loss + (
            _routecert_compatibility_eta * compatibility_loss
        )

        # Save the pre-event relational snapshot. Inputs are detached because
        # official TGN training truncates the recurrent graph at every batch;
        # both operator routes are nevertheless recomputed with current GNN
        # parameters on the next batch.
        previous = {
            "node_ids": n_id.detach().clone(),
            "memory": memory_value.detach().clone(),
            "last_update": last_update.detach().clone(),
            "edge_index": edge_index.detach().clone(),
            "edge_t": edge_t.detach().clone(),
            "edge_msg": edge_msg.detach().clone(),
        }

        model["memory"].update_state(src, pos_dst, t, msg)
        neighbor_loader.insert(src, pos_dst)
        objective.backward()
        optimizer.step()
        model["memory"].detach()

        events = int(batch.num_events)
        total_batches += 1
        total_objective += float(objective.detach()) * events
        total_link += float(link_loss.detach()) * events
        total_weighted_compatibility += float(
            (_routecert_compatibility_eta * compatibility_loss).detach()
        ) * events

    audit = {
        "epoch": len(_routecert_train_audit_history) + 1,
        "eta": float(_routecert_compatibility_eta),
        "objective_loss_per_event": total_objective / train_data.num_events,
        "link_loss_per_event": total_link / train_data.num_events,
        "weighted_compatibility_loss_per_event": (
            total_weighted_compatibility / train_data.num_events
        ),
        "batches": total_batches,
        "valid_compatibility_batches": valid_compatibility_batches,
        "valid_compatibility_fraction": (
            valid_compatibility_batches / max(1, total_batches - 1)
        ),
        "mean_common_node_fraction": (
            common_nodes_sum / max(1, current_nodes_sum)
        ),
        "mean_omega_rms": (
            omega_rms_sum / max(1, valid_compatibility_batches)
        ),
    }
    _routecert_train_audit_history.append(audit)
    print("ROUTECERT native training audit:", audit)
    return audit["objective_loss_per_event"]
'''


def build_native_source(
    official: str,
    official_sha256: str,
    base_module: ModuleType,
    minimum_common_nodes: int,
    minimum_common_edges: int,
) -> str:
    generated = base_module.build_generated_source(
        official, official_sha256
    )
    start = generated.find("def train():")
    end = generated.find("@torch.no_grad()\ndef test", start)
    if start < 0 or end < 0 or end <= start:
        raise RuntimeError("Could not isolate the generated train function")
    generated = generated[:start] + NATIVE_TRAIN_FUNCTION + "\n\n" + generated[end:]
    model_marker = "MODEL_NAME = 'TGN'"
    native_config = f'''MODEL_NAME = 'TGN'
_routecert_compatibility_eta = float(
    os.environ["ROUTECERT_NATIVE_COMPATIBILITY_ETA"]
)
_routecert_minimum_common_nodes = {minimum_common_nodes}
_routecert_minimum_common_edges = {minimum_common_edges}
_routecert_train_audit_history = []
_routecert_eta_tag = format(
    _routecert_compatibility_eta, ".12g"
).replace("-", "m").replace(".", "p")
MODEL_NAME = "TGN_NATIVE_ROUTECERT_eta_" + _routecert_eta_tag'''
    generated = replace_once(
        generated,
        model_marker,
        native_config,
        "model-name configuration",
    )
    metadata_marker = '        "configuration": {'
    metadata = '''        "native_routecert_training": {
            "algorithm": (
                "nonlinear rectangular intertwining regularization over "
                "consecutive pre-event TGN neighborhoods"
            ),
            "compatibility_eta": float(_routecert_compatibility_eta),
            "minimum_common_nodes": int(_routecert_minimum_common_nodes),
            "minimum_common_edges": int(_routecert_minimum_common_edges),
            "transport": "partial identity on consecutive active-node intersection",
            "node_birth_death_policy": "exclude unmatched nodes from penalty",
            "normalization": "mean squared defect divided by detached old-route mean square",
            "training_audit_history": _routecert_train_audit_history,
        },
        "configuration": {'''
    generated = replace_once(
        generated,
        metadata_marker,
        metadata,
        "frozen metadata configuration",
    )
    compile(generated, "<native-routecert-tgn>", "exec")
    return generated


def infer_repo_root(source: Path) -> Path:
    expected = ("tgbl-wiki", "linkproppred", "examples")
    actual = tuple(source.parents[index].name for index in range(3))
    if actual != expected:
        raise RuntimeError(
            "Expected TGB/examples/linkproppred/tgbl-wiki/tgn.py; "
            f"observed parent chain {actual}"
        )
    return source.parents[3]


def output_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def main() -> None:
    args = parse_args()
    official_source = args.official_source.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    base_source = args.base_trainer_source.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    if not official_source.is_file() or not base_source.is_file():
        raise FileNotFoundError("Official TGN or audited 170 source is missing")
    if not (dataset_root / "tgbl_wiki").is_dir():
        raise FileNotFoundError(dataset_root / "tgbl_wiki")
    if args.minimum_common_nodes < 2 or args.minimum_common_edges < 0:
        raise ValueError("Invalid common-node/common-edge threshold")
    values = eta_values(args.eta_grid)
    repository = infer_repo_root(official_source)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    # Training subprocesses record absolute checkpoint paths. Build directly
    # under the final root so those frozen paths remain valid after return.
    temporary = output
    temporary.mkdir(parents=True)

    base_module = import_module(base_source, "routecert_base_trainer_170")
    official_bytes = official_source.read_bytes()
    official_sha256 = hashlib.sha256(official_bytes).hexdigest()
    generated = build_native_source(
        official_bytes.decode("utf-8"),
        official_sha256,
        base_module,
        args.minimum_common_nodes,
        args.minimum_common_edges,
    )
    audit = executable_audit(generated)
    if not audit["passed"]:
        raise RuntimeError(f"Generated trainer failed no-test audit: {audit}")
    generated_path = temporary / "tgn_native_routecert_generated.py"
    generated_path.write_text(generated, encoding="utf-8")

    preparation = {
        "created_utc": utc_now(),
        "status": "PREPARED_TGB_NATIVE_ROUTECERT_DEVELOPMENT_ONLY",
        "scope": (
            "train/validation algorithm development only; no protected test "
            "subset, negative candidates, signal, or performance read"
        ),
        "official_source": str(official_source),
        "official_source_sha256": official_sha256,
        "base_trainer_source": str(base_source),
        "base_trainer_source_sha256": sha256_file(base_source),
        "generated_source_sha256": sha256_file(generated_path),
        "repository": str(repository),
        "dataset_root": str(dataset_root),
        "eta_grid": values,
        "minimum_common_nodes": args.minimum_common_nodes,
        "minimum_common_edges": args.minimum_common_edges,
        "static_no_test_audit": audit,
        "algorithm_contract": {
            "defect": "G_t P M_{t-1} - P G_{t-1} M_{t-1}",
            "transport": "rectangular partial identity on common active nodes",
            "operators": "actual consecutive pre-event TGN neighborhood operators",
            "evidence": "previous TGN node memory and last-update state",
            "objective": "native link BCE plus eta times normalized defect energy",
            "task_alignment": "link decoder, GNN, and compatibility geometry trained jointly",
        },
        "hard_checks": {
            "base_no_test_generator_reused": True,
            "generated_source_compiles": True,
            "no_test_executable_path": audit["passed"],
            "eta_zero_baseline_present": values[0] == 0.0,
            "positive_eta_present": values[-1] > 0.0,
            "rectangular_transport_explicit": True,
            "actual_gnn_operator_used": True,
            "same_old_evidence_used_on_both_paths": True,
            "unmatched_nodes_excluded": True,
        },
    }
    (temporary / "PREPARATION_AUDIT.json").write_text(
        json.dumps(preparation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.prepare_only:
        (temporary / "summary.json").write_text(
            json.dumps(preparation, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (temporary / "output_sha256_manifest.json").write_text(
            json.dumps(output_manifest(temporary), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        print(json.dumps(preparation, indent=2, sort_keys=True))
        print("Prepared only; training not started.")
        return

    tgn_args = list(args.tgn_args)
    if tgn_args and tgn_args[0] == "--":
        tgn_args = tgn_args[1:]
    environment_base = os.environ.copy()
    environment_base["ROUTECERT_TGB_DATA_ROOT"] = str(dataset_root)
    existing_pythonpath = environment_base.get("PYTHONPATH", "")
    environment_base["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(repository), existing_pythonpath) if value
    )
    run_records: list[dict[str, Any]] = []
    for eta in values:
        tag = eta_tag(eta)
        eta_root = temporary / "eta_runs" / f"eta_{tag}"
        eta_root.mkdir(parents=True)
        environment = environment_base.copy()
        environment["ROUTECERT_NATIVE_COMPATIBILITY_ETA"] = repr(eta)
        environment["ROUTECERT_TGN_FROZEN_OUT"] = str(eta_root)
        command = [sys.executable, str(generated_path), *tgn_args]
        print("=" * 88)
        print(f"NATIVE ROUTECERT ETA={eta:.12g}")
        print("Launching:", " ".join(command))
        subprocess.run(
            command,
            cwd=repository,
            env=environment,
            check=True,
        )
        metadata_paths = sorted(eta_root.rglob("FROZEN_CHECKPOINT.json"))
        if not metadata_paths:
            raise RuntimeError(f"eta={eta} produced no frozen checkpoint")
        metrics = []
        for path in metadata_paths:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            native = metadata.get("native_routecert_training", {})
            if float(native.get("compatibility_eta", -1.0)) != eta:
                raise RuntimeError("Frozen eta metadata mismatch")
            metrics.append(float(metadata["best_validation_metric"]))
        run_records.append(
            {
                "eta": eta,
                "eta_tag": tag,
                "runs": len(metadata_paths),
                "mean_best_validation_metric": sum(metrics) / len(metrics),
                "best_validation_metrics": metrics,
                "metadata_paths": [
                    str(path.relative_to(temporary)) for path in metadata_paths
                ],
            }
        )

    ordered = sorted(
        run_records,
        key=lambda row: (-row["mean_best_validation_metric"], row["eta"]),
    )
    selected = ordered[0]
    baseline = next(row for row in run_records if row["eta"] == 0.0)
    selected_eta = float(selected["eta"])
    validation_gain = float(
        selected["mean_best_validation_metric"]
        - baseline["mean_best_validation_metric"]
    )
    upper_boundary = selected_eta == values[-1]
    if selected_eta == 0.0:
        decision = "BOUNDARY_TGB_NATIVE_ROUTECERT_NONSTRUCTURAL_SELECTED"
    elif upper_boundary:
        decision = "BOUNDARY_TGB_NATIVE_ROUTECERT_ETA_GRID_OPEN"
    elif validation_gain <= 0.0:
        decision = "BOUNDARY_TGB_NATIVE_ROUTECERT_NO_VALIDATION_GAIN"
    else:
        decision = "GO_TGB_NATIVE_ROUTECERT_DEVELOPMENT_ONLY"
    summary = {
        **preparation,
        "created_utc": utc_now(),
        "status": decision,
        "decision": decision,
        "run_records": run_records,
        "selected_eta": selected_eta,
        "selected_eta_at_upper_boundary": upper_boundary,
        "selected_mean_best_validation_metric": selected[
            "mean_best_validation_metric"
        ],
        "eta_zero_mean_best_validation_metric": baseline[
            "mean_best_validation_metric"
        ],
        "validation_metric_gain_over_eta_zero": validation_gain,
        "evidence_status": (
            "development-only model selection on official validation MRR; "
            "not natural risk calibration and not protected evidence"
        ),
        "next_gate": (
            "Only an interior positive eta with validation gain may proceed "
            "to a separately frozen task-risk evaluation protocol."
        ),
    }
    (temporary / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status = [
        "# Native ROUTECERT-TGN development v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Selected eta: {selected_eta:.12g}",
        f"- Eta-zero validation metric: "
        f"{baseline['mean_best_validation_metric']:.12g}",
        f"- Selected validation metric: "
        f"{selected['mean_best_validation_metric']:.12g}",
        f"- Validation gain over eta zero: {validation_gain:.12g}",
        f"- Selected eta at upper boundary: {upper_boundary}",
        "",
        "This stage jointly trains the native link objective and nonlinear",
        "intertwining geometry. It does not read protected test evidence.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    (temporary / "output_sha256_manifest.json").write_text(
        json.dumps(output_manifest(temporary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Output:", output)


if __name__ == "__main__":
    main()
