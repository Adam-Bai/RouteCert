#!/usr/bin/env python3
"""Adapter-fit-only CPU timing of native inference, sparse capture and route kernels.

Measures computational overhead, not full-certificate cost or policy speedup.
The native model, data partition and saved mechanism must match their manifests.
No future labels, held-out windows, predictive endpoints or thresholds are read.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

BASE_SHA = "8089384482763260f265b102b3e4fe33f41ac56697bc4850ba19efd673346903"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load_base(path):
    need(sha(path) == BASE_SHA, "Missing or changed trusted native-forward-v2 source")
    spec = importlib.util.spec_from_file_location("routecert_native_v2_checked", path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return base


@contextlib.contextmanager
def capture(model):
    """Capture references to actual sparse weights/state; no dense D/S or disk IO.

    Hooks and method wrapper are installed outside timing. No detach/clone is
    needed under inference_mode. The prediction computation is unchanged.
    """
    saved = {}
    had_local = "operator_weights" in model.__dict__
    local = model.__dict__.get("operator_weights")
    original = model.operator_weights
    def weights(embedding):
        result = original(embedding)
        saved["weights"] = result
        return result
    def hook(name):
        def record(_module, _inputs, output):
            saved[name] = output
        return record
    handles = []
    try:
        model.operator_weights = weights
        for module, name in ((model.temporal, "embedding"),
                             (model.first_norm, "h1"), (model.second_norm, "state")):
            handles.append(module.register_forward_hook(hook(name)))
        yield saved
    finally:
        for handle in handles:
            handle.remove()
        if had_local:
            model.operator_weights = local
        else:
            del model.operator_weights


def route(model, old_state, old_weight, current_weight, cached_old_product=None):
    """P=I, Pi=I, nu=1, L=I-S: Omega=S_old M-S_new M; z=(I-S_new)Omega."""
    q = model.propagate(old_state, old_weight) if cached_old_product is None else cached_old_product
    omega = q - model.propagate(old_state, current_weight)
    return omega, omega - model.propagate(omega, current_weight)


METHOD_SCOPE = {
    "native_forward": "Original float32 forward, no hooks, no dense mechanism export.",
    "sparse_capture": "Same forward plus in-memory references to actual weights, embedding, h1 and state; no serialization.",
    "encoder_operator_prefix": "Current temporal encoder and state-dependent sparse operator only.",
    "historical_product_preparation": "One extra S_old M_old product; required before the cached-product variant.",
    "route_three_products": "Omega and z from old state plus both already available operators; three sparse products.",
    "route_two_products_cached": "Same kernel with S_old M_old already cached; two sparse products; excludes cache preparation.",
    "prefix_plus_route": "Current encoder/operator plus two-product kernel, measured jointly; old product already cached.",
    "forward_capture_plus_route": "Complete forward plus sparse capture and two-product kernel, measured jointly; NOT a skipped-refresh decision.",
    "legacy_dense_capture": "Original return_mechanism=True forward including dense operator construction, for comparison only.",
}


@contextlib.contextmanager
def method(model, name, x, old_state, old_weight, current_weight, q):
    if name in ("sparse_capture", "forward_capture_plus_route"):
        with capture(model) as saved:
            def call():
                prediction = model(x)[0]
                if name == "forward_capture_plus_route":
                    return prediction, route(model, old_state, old_weight, saved["weights"], q)
                return prediction
            yield call
        return
    def prefix():
        return model.operator_weights(model.temporal(x))
    calls = {
        "native_forward": lambda: model(x)[0],
        "encoder_operator_prefix": prefix,
        "historical_product_preparation": lambda: model.propagate(old_state, old_weight),
        "route_three_products": lambda: route(model, old_state, old_weight, current_weight),
        "route_two_products_cached": lambda: route(model, old_state, old_weight, current_weight, q),
        "prefix_plus_route": lambda: route(model, old_state, old_weight, prefix(), q),
        "legacy_dense_capture": lambda: model(x, return_mechanism=True),
    }
    yield calls[name]


def environment():
    cpu = platform.processor()
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    elif sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or cpu
    return dict(python=sys.version, numpy=np.__version__, torch=torch.__version__,
                platform=platform.platform(), cpu=cpu, logical_cpu_count=os.cpu_count(),
                cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                timer="time.perf_counter_ns", timer_resolution_seconds=time.get_clock_info("perf_counter").resolution,
                device="cpu", dtype="float32", batch_size=1,
                thread_environment={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
                torch_build=torch.__config__.show())


def saved_joint_times(repo, base):
    """Read only existing pre-outcome timing metadata, not labels/performance files.

    These are original one-pass scientific-audit timings, NOT the warm native
    benchmark and NOT proof of an optimized gate's latency.
    """
    parent = repo.parent / "routecert_public_data/ogbn_arxiv/joint_correspondence_v2"
    if not parent.is_dir():
        return dict(status="KNOWN_JOINT_OUTPUT_PARENT_NOT_FOUND", runs=[])
    source_sha = "efccf545fec0b5283c192ca41caa48277c108e11b3071afae7958ac6eed5ec30"
    runs, skipped = [], []
    for folder in sorted(parent.iterdir()):
        if not folder.is_dir() or not (folder/"STATUS.json").is_file():
            continue
        if base.read_json(folder/"STATUS.json").get("complete") is not True:
            continue
        protocol = base.read_json(folder/"protocol.json")
        if protocol.get("script_sha256") != source_sha:
            skipped.append(dict(run=str(folder), reason="Different source; not pooled"))
            continue
        final = base.read_json(folder/"output_sha256_manifest.json")
        pre = base.read_json(folder/"PRE_OUTCOME_SHA256.json")
        need(final.get("PRE_OUTCOME_SHA256.json") == sha(folder/"PRE_OUTCOME_SHA256.json"), "Joint pre-outcome manifest changed")
        need(final.get("protocol.json") == pre.get("protocol.json") == sha(folder/"protocol.json"), "Joint protocol manifest mismatch")
        records, accessed = [], []
        for year in (2017, 2019):
            meta_name = f"{year}/transition_metadata.json"
            names = [meta_name] + [f"{year}/{v}/candidate_diagnostics.json" for v in
                ("recent_nonlinear", "fullspace_nonlinear", "recent_quadratic")]
            metadata = None
            for name in names:
                path = folder/name
                need(final.get(name) == pre.get(name) == sha(path), "Joint saved timing hash mismatch: " + name)
                data = base.read_json(path)
                accessed.append(name)
                if name == meta_name:
                    metadata = data
                else:
                    seconds = [float(value["seconds"]) for value in data.values()]
                    need(seconds and np.isfinite(seconds).all() and min(seconds) >= 0, "Invalid saved joint timing")
                    records.append(dict(year=year, variant=Path(name).parent.name, candidates=len(seconds),
                        recorded_candidate_seconds_sum=sum(seconds), recorded_candidate_seconds=base.stats(seconds),
                        scope="Candidate audit INCLUDING gradient/radius enclosures, refinement, full candidate solver, nominal baselines and file writes; NOT gate-only or refresh-only latency."))
            records.append(dict(year=year, transition_audit_seconds=float(metadata["audit_seconds"]),
                scope="Original transition audit, all three variants; excludes earlier graph/backbone construction and label evaluation."))
        runs.append(dict(run=str(folder), source_sha256=source_sha, timing_records=records, files_read=accessed,
            raw_labels_read=False, performance_summary_read=False))
    return dict(status="EXISTING_METADATA_COLLECTION_ONLY", runs=runs, skipped=skipped,
        not_comparable_to_warm_benchmark=True, new_label_evaluation_performed=False)


def native(args, base, cls, out):
    import h5py
    root = args.repo_root
    mr = root / "results/pems_bay_dynamic_graph_memory_v1"
    dr = root / "results/pems_bay_frozen_data_contract_v1"
    er = root / "results/pems_bay_routecert_mechanism_gate_v1"
    raw_path = root / "data/traffic_real/pems_bay_routecert_v1/raw/pems_bay.h5"
    for path in (mr, dr, er, raw_path):
        base.safe_path(path)
    mm, dm, em = [base.read_json(p / "summary.json") for p in (mr, dr, er)]
    need(not any(m.get("synthetic_fixture") for m in (mm, dm, em)), "Synthetic metadata refused")
    need(mm.get("decision") == "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY", "Unexpected model contract")
    need(dm.get("decision") == "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT", "Unexpected data contract")
    access = em["signal_access"]
    need(access.get("role") == "adapter_fit" and all(access.get(k) is False for k in
        ("lockbox_signal_read", "adapter_validation_signal_read", "adapter_calibration_signal_read",
         "future_forecasting_target_constructed", "performance_endpoint_evaluated")), "Not adapter-fit-only source")
    need(em.get("geometry") == "Pi=I and nu=1 for the mechanism gate", "Unexpected source geometry")
    need(sha(args.model_script) == base.read_json(er / "environment.json")["source_model_script_sha256"], "Model source mismatch")
    checkpoint, graph, mechanism = mr / base.CHECKPOINT, dr / "graph_contract.npz", er / base.MECHANISM
    need(sha(checkpoint) == mm["checkpoint_sha256"], "Checkpoint hash mismatch")
    need(sha(graph) == mm["graph_contract_sha256"], "Graph hash mismatch")
    need(sha(mechanism) == base.read_json(er / "output_sha256_manifest.json")[base.MECHANISM], "Mechanism hash mismatch")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    need(not ck.get("synthetic_fixture", False), "Synthetic checkpoint refused")
    need(ck["graph_contract_sha256"] == sha(graph), "Checkpoint graph mismatch")
    with np.load(graph, allow_pickle=False) as archive:
        adjacency = np.asarray(archive["adjacency"])
    need(np.array_equal(adjacency, adjacency.T), "This original full-space kernel requires the saved symmetric diffusion graph")
    ar = ck["architecture"]
    model = cls(adjacency, int(ar["history_steps"]), int(ar["prediction_horizon_steps"]),
                int(ar["hidden_dim"]), int(ar["attention_dim"]), float(ar["edge_floor"]))
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    mean, scale = base.array(ck["sensor_mean"]), base.array(ck["sensor_scale"])
    need(np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all(), "Invalid normalization")
    roles = [r for r in dm["split_contract"] if r["role"] == "adapter_fit"]
    need(len(roles) == 1, "Missing unique adapter_fit partition")
    start, end = int(roles[0]["nominal_index_start_inclusive"]), int(roles[0]["usable_source_index_end_exclusive"])
    windows, fields_read, plans, checks, timing = [], [], [], [], []
    with np.load(mechanism, allow_pickle=False) as archive, h5py.File(raw_path, "r") as hdf, torch.inference_mode():
        def read(name, selected=None):
            fields_read.append(name)
            value = np.asarray(archive[name])
            if selected is not None:
                value = value[selected].copy()
            need(np.isfinite(value).all(), "Nonfinite mechanism field: " + name)
            return value
        previous, current = read("previous_source_index"), read("current_source_index")
        need(previous.ndim == current.ndim == 1 and previous.shape == current.shape and len(current) > 0, "Invalid pair indices")
        need(np.all(current > previous), "Non-increasing transition")
        selected = np.unique(np.linspace(0, len(current)-1, min(args.anchors, len(current)), dtype=int))
        for name, expected in (("edge_row", base.array(model.edge_row)), ("edge_column", base.array(model.edge_column))):
            need(np.array_equal(read(name), expected), "Edge order mismatch")
        saved = {name: read(name, selected) for name in
                 ("M_previous", "M_current", "operator_weight_previous", "operator_weight_current", "omega_prior", "structural_gradient_z")}
        dataset = hdf[str(dm["hdf_inventory"]["hdf_group"]).strip("/")]["block0_values"]
        need(tuple(dataset.shape) == tuple(dm["hdf_inventory"]["value_shape"]), "Raw shape mismatch")
        def history(anchor):
            hi, lo = int(anchor), int(anchor)-int(ar["history_steps"])
            need(start <= lo < hi <= end, "Requested window leaves adapter_fit")
            raw = np.asarray(dataset[lo:hi, :], dtype=np.float32)
            windows.append(dict(start_inclusive=lo, end_exclusive=hi, sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
            good = np.isfinite(raw) & (raw > 0)
            x = ((np.where(good, raw, mean[None, :])-mean[None, :])/scale[None, :]).T.copy()
            return torch.from_numpy(x.astype(np.float32, copy=False)).unsqueeze(0)
        for j, index in enumerate(selected):
            xp, xc = history(previous[index]), history(current[index])
            with capture(model) as captured:
                model(xp)
                old_state, old_weight = captured["state"], captured["weights"]
                prediction = model(xc)[0]
                new_state, new_weight = captured["state"], captured["weights"]
            q = model.propagate(old_state, old_weight)
            omega, z = route(model, old_state, old_weight, new_weight, q)
            errors = {}
            for name, actual in (("M_previous", old_state), ("M_current", new_state),
                                 ("operator_weight_previous", old_weight), ("operator_weight_current", new_weight),
                                 ("omega_prior", omega), ("structural_gradient_z", z)):
                expected = torch.as_tensor(saved[name][j]).unsqueeze(0)
                errors[name] = float((actual-expected).abs().max())
                need(torch.allclose(actual, expected, atol=args.replay_atol, rtol=1e-4), "Saved mechanism replay failed: " + name)
            need(torch.equal(model(xc)[0], prediction), "Capture changes original prediction")
            for name in METHOD_SCOPE:
                with method(model, name, xc, old_state, old_weight, new_weight, q) as call:
                    result = call()
                if name in ("route_three_products", "route_two_products_cached", "prefix_plus_route"):
                    need(all(torch.equal(a, b) for a, b in zip(result, (omega, z))), "Route implementation differs: " + name)
                if name in ("sparse_capture", "forward_capture_plus_route", "legacy_dense_capture"):
                    pred = result[0] if name != "sparse_capture" else result
                    need(torch.equal(pred, prediction), "Capture prediction mismatch: " + name)
            checks.append(dict(pair_index=int(index), previous_anchor=int(previous[index]), current_anchor=int(current[index]), **errors))
            plans.append((int(index), xc, old_state, old_weight, new_weight, q))
            print(f"Replay {j+1}/{len(selected)}: pair={index}, maximum saved-field error={max(errors.values()):.3g}", flush=True)
        # Randomized method/anchor blocks; no timing-based anchor or method selection.
        rng = random.Random(args.seed)
        for round_index in range(args.rounds):
            jobs = [(plan, name) for plan in plans for name in METHOD_SCOPE]
            rng.shuffle(jobs)
            for plan, name in jobs:
                index, xc, old_state, old_weight, new_weight, q = plan
                with method(model, name, xc, old_state, old_weight, new_weight, q) as call:
                    for _ in range(args.warmup):
                        call()
                    for repeat in range(args.repeats):
                        before = time.perf_counter_ns()
                        call()
                        elapsed = time.perf_counter_ns()-before
                        timing.append(dict(round=round_index, pair_index=index, method=name, repeat=repeat, milliseconds=elapsed/1e6))
            base.write_csv(out / "timing_samples.csv", timing)
            print(f"Timing round {round_index+1}/{args.rounds}: {len(timing)} samples recorded", flush=True)
    base.write_csv(out / "replay_checks.csv", checks)
    base.write_json(out / "signal_access_audit.json", dict(role="adapter_fit", history_windows=windows,
        npz_arrays_read=sorted(set(fields_read)), future_labels_read=False,
        validation_calibration_lockbox_signal_read=False, raw_entire_file_read_or_hashed=False,
        saved_current_state_used_for_replay=True, current_forward_computed_for_benchmark=True))
    per_anchor, report = [], {}
    for plan in plans:
        index = plan[0]
        native_median = float(np.median([r["milliseconds"] for r in timing if r["pair_index"] == index and r["method"] == "native_forward"]))
        for name in METHOD_SCOPE:
            values = [r["milliseconds"] for r in timing if r["pair_index"] == index and r["method"] == name]
            st = base.stats(values)
            per_anchor.append(dict(pair_index=index, method=name, **st, median_over_same_anchor_native=st["median"]/native_median))
    base.write_csv(out / "per_anchor_timings.csv", per_anchor)
    for name, scope in METHOD_SCOPE.items():
        anchor = [r for r in per_anchor if r["method"] == name]
        report[name] = dict(scope=scope, pooled_samples_ms=base.stats([r["milliseconds"] for r in timing if r["method"] == name]),
            anchor_medians_ms=base.stats([r["median"] for r in anchor]),
            paired_median_ratio_to_native=base.stats([r["median_over_same_anchor_native"] for r in anchor]))
    b = plans[0]
    bytes_of = lambda x: x.numel()*x.element_size()
    memory = dict(description="Tensor storage counts, not measured process peak memory; replay/timing bookkeeping excluded.",
        extra_cached_old_product_bytes=bytes_of(b[5]), old_state_bytes=bytes_of(b[2]),
        one_sparse_operator_weights_bytes=bytes_of(b[3]),
        shared_edge_index_bytes=bytes_of(model.edge_row)+bytes_of(model.edge_column),
        one_dense_operator_bytes=model.nodes*model.nodes*b[3].element_size())
    return dict(decision="COMPLETE_ADAPTER_FIT_NATIVE_COST_AUDIT", anchors=len(plans), selected_pair_indices=[p[0] for p in plans],
        protocol=dict(warmup_per_block=args.warmup, repeats_per_block=args.repeats, rounds=args.rounds, order_seed=args.seed,
            order="Randomized method-anchor blocks per round; single CPU thread, batch one, inference_mode.",
            timing_excludes="Data/checkpoint loading, normalization, validation, hook installation, output serialization and compilation.",
            timing_includes="Python dispatch and tensor allocations of each stated callable; no GPU/compiled model.",
            statistics="Repeated timing observations are not independent data samples or evidence of predictive significance."),
        source_hashes=dict(audit=sha(Path(__file__)), base=sha(args.base_script), model=sha(args.model_script),
                           checkpoint=sha(checkpoint), graph=sha(graph), mechanism=sha(mechanism)),
        replay_maximum_absolute_error=max(max(r[k] for k in saved) for r in checks),
        timings=report, tensor_storage=memory, method_scope=METHOD_SCOPE,
        future_labels_read=False, full_routecert_certificate_admitted=False,
        original_canonical_forcing_identified=False, population_coverage_evaluated=False,
        compute_savings_established=False,
        interpretation="Measures access/capture and route-kernel overhead on this native model, not all contracts, full-certificate latency, statistical coverage or an implemented refresh policy speedup.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--base-script", type=Path, required=True)
    p.add_argument("--model-script", type=Path)
    p.add_argument("--anchors", type=int, default=8)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261101)
    p.add_argument("--replay-atol", type=float, default=1e-4)
    args = p.parse_args()
    need(args.anchors > 0 and args.warmup >= 0 and args.repeats > 0 and args.rounds > 0, "Invalid timing counts")
    need(np.isfinite(args.replay_atol) and 0 <= args.replay_atol <= 1e-4, "Replay tolerance may not be loosened")
    args.repo_root = args.repo_root.resolve()
    base = load_base(args.base_script)
    if args.model_script is None:
        choices = [args.repo_root / "scripts" / base.MODEL_FILE, args.repo_root / "implementation" / base.MODEL_FILE]
        args.model_script = next((path for path in choices if path.is_file()), choices[0])
    cls = base.source_class(args.model_script)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
    out = args.repo_root / "results" / ("pems_native_cost_v5_"+stamp)
    out.mkdir(parents=True, exist_ok=False)
    print("Output:", out, flush=True)
    base.write_json(out / "environment.json", environment())
    try:
        result = native(args, base, cls, out)
        result["created_utc"] = datetime.now(timezone.utc).isoformat()
        # Optional collection cannot turn an otherwise successful timing run
        # into a false failure. A mismatch is recorded and is never ignored.
        try:
            joint = saved_joint_times(args.repo_root, base)
        except Exception:
            joint = dict(status="SAVED_JOINT_METADATA_CHECK_FAILED", error=traceback.format_exc(), runs=[])
        base.write_json(out / "existing_arxiv_audit_timings.json", joint)
        result["existing_arxiv_timing_collection"] = dict(status=joint["status"], runs=len(joint["runs"]),
            meaning="Existing pre-outcome execution records, not a fresh speedup experiment")
        base.write_json(out / "summary.json", result)
        lines = ["# Native PEMS access and computation cost", "", result["decision"], "",
                 "| Measured computation | Median of anchor medians (ms) | Median paired ratio to native forward |",
                 "|---|---:|---:|"]
        for name, item in result["timings"].items():
            lines.append(f"| {name} | {item['anchor_medians_ms']['median']:.6f} | {item['paired_median_ratio_to_native']['median']:.4f} |")
        lines += ["", result["interpretation"], "", "The complete-forward-plus-route case has already computed the new state. The two-product case requires an extra historical cache product. Full certificate construction and disk export are NOT timed."]
        (out / "STATUS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        base.write_json(out / "output_sha256_manifest.json", {f.name: sha(f) for f in sorted(out.iterdir()) if f.is_file()})
        print((out / "STATUS.md").read_text(), flush=True)
        print("Output:", out, flush=True)
        return 0
    except Exception:
        base.write_json(out / "FAILED.json", dict(traceback=traceback.format_exc(), full_certificate_admitted=False))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
