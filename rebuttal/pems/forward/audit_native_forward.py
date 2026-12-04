#!/usr/bin/env python3
"""Frozen native PEMS finite-transition audit; no outcomes or full-cert PASS.

The bound is derived for the exact-real graph body with realized encoder/operator
inputs. It is evaluated numerically and checked against float64 and native
float32 replay. This does NOT certify neural floating-point forward error,
population coverage, the original posterior gradient identity, or compute savings.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import math
import platform
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CLASS_HASH = "17b33b2481ceb8600ff72e366845abbb898f925fb7442338eb79cca770220101"
MODEL_FILE = "191_train_pems_bay_dynamic_graph_memory_v1.py"
CHECKPOINT = "frozen_dynamic_graph_memory_model_train_only.pt"
MECHANISM = "adapter_fit_mechanism_contract.npz"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    require(bool(rows), "Refusing empty result CSV")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(values):
    a = np.asarray(values, dtype=float)
    require(a.size > 0 and np.isfinite(a).all(), "Empty/nonfinite summary")
    return dict(min=float(a.min()), median=float(np.median(a)), q95=float(np.quantile(a, .95)), max=float(a.max()))


def array(tensor):
    return tensor.detach().cpu().numpy()


def rownorm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def finite(*values):
    require(all(bool(torch.isfinite(v).all()) for v in values), "Nonfinite intermediate; refuse")


def source_class(path):
    text = path.read_text(encoding="utf-8")
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "DynamicGraphMemory")
    ch = hashlib.sha256(ast.get_source_segment(text, cls).encode()).hexdigest()
    require(ch == CLASS_HASH, "Model class hash changed; do not bypass this guard")
    ns = {"torch": torch, "nn": torch.nn, "F": F, "np": np}
    tree = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    exec(compile(tree, "<hash-checked-DynamicGraphMemory>", "exec"), ns)
    return ns["DynamicGraphMemory"]


def graph_body(model, embedding, weight):
    a1 = model.first_self(embedding) + model.first_graph(model.propagate(embedding, weight))
    v1 = F.gelu(a1)
    h1 = model.first_norm(v1)
    a2 = model.second_self(h1) + model.second_graph(model.propagate(h1, weight))
    v2 = h1 + F.gelu(a2)
    state = model.second_norm(v2)
    finite(a1, v1, h1, a2, v2, state)
    return dict(a1=a1, v1=v1, h1=h1, a2=a2, v2=v2, state=state)


def linear_norm(layer):
    # Both quantities are analytic spectral-norm upper bounds in real arithmetic.
    w = layer.weight
    f = torch.linalg.vector_norm(w)
    induced = torch.sqrt(w.abs().sum(0).max() * w.abs().sum(1).max())
    return torch.minimum(f, induced)


def ln_radius(layer, old_input, radius, local):
    """Global/local finite-ball LayerNorm bound, capped by its global range.

    On a ball of radius r about v0, ||C v|| >= max(||C v0||-r,0).
    Thus Lip <= max|gamma|/sqrt(eps+max(||C v0||-r,0)^2/d).
    The segment lies in this ball. Also any two normalized outputs differ
    by <= 2 sqrt(d) max|gamma|. No sampled Jacobians enter this argument.
    """
    require(layer.eps > 0, "LayerNorm epsilon must be positive")
    g = layer.weight.abs().max()
    d = old_input.shape[-1]
    if local:
        centered = old_input - old_input.mean(-1, keepdim=True)
        lower = torch.clamp(rownorm(centered) - radius, min=0.)
        gain = g / torch.sqrt(layer.eps + lower.square() / d)
    else:
        gain = torch.full_like(radius, float(g / math.sqrt(layer.eps)))
    cap = 2 * math.sqrt(d) * g
    return torch.minimum(gain * radius, cap)


def pre_refresh_bound(model, old, ep, ec, wp, wc, cached, scale):
    """Reads NO refreshed h1/state, saved M_current, or future outcome.

    All graph-body inputs are the realized float32 encoder/operator outputs,
    cast to float64. Old graph intermediates are reconstructed beforehand.
    """
    de = ec - ep
    force0 = model.propagate(ep, wc) - model.propagate(ep, wp)
    force1 = model.propagate(old["h1"], wc) - model.propagate(old["h1"], wp)
    state_input = rownorm(de)
    # Exact first-preactivation decomposition in real arithmetic; no current h1.
    da1 = F.linear(de, model.first_self.weight) + F.linear(
        model.propagate(de, wc) + force0, model.first_graph.weight)
    r_first = 2 * rownorm(da1)  # GELU slope is globally < 2.
    weights = wc.abs()
    def propagate_radii(r):
        msg = r.index_select(1, model.edge_column) * weights
        result = torch.zeros_like(r)
        result.index_add_(1, model.edge_row, msg)
        return result
    triangle_first = 2 * (linear_norm(model.first_self) * state_input
        + linear_norm(model.first_graph) * (propagate_radii(state_input) + rownorm(force0)))
    ws, wg = linear_norm(model.second_self), linear_norm(model.second_graph)
    offset = rownorm(old["state"] - cached)
    whead = model.head.weight
    beta, gamma = model.second_norm.bias, model.second_norm.weight
    task_weights = whead * gamma[None, :]
    task_centered = task_weights - task_weights.mean(-1, keepdim=True)
    # Range cap through the actual head, including the stored-cache reference.
    head_range = math.sqrt(cached.shape[-1]) * rownorm(task_centered)[None, None, :]
    head_range = head_range + F.linear(cached - beta, whead).abs()
    result = {}
    for name, first, local in (("global", triangle_first, False), ("local", r_first, True)):
        r1 = ln_radius(model.first_norm, old["v1"], first, local)
        r_v2 = r1 + 2 * (ws * r1 + wg * (propagate_radii(r1) + rownorm(force1)))
        r2 = ln_radius(model.second_norm, old["v2"], r_v2, local) + offset
        head = r2[..., None] * rownorm(whead)[None, None, :]
        head = torch.minimum(head, head_range) * scale[None, :, None]
        finite(r1, r2, head)
        result[name] = dict(layer1=r1, state=r2, prediction=head,
                            unmasked_mae=float(head.mean()), unknown_mask_mae=float(head.max()))
    result["diagnostics"] = dict(embedding_change_fro=float(torch.linalg.vector_norm(de)),
        layer0_route_forcing_fro=float(torch.linalg.vector_norm(force0)),
        layer1_route_forcing_fro=float(torch.linalg.vector_norm(force1)),
        reference_reconstruction_offset_max=float(offset.max()))
    result["force0"], result["force1"] = force0, force1
    return result


def envelope_checks(bound, old, refreshed, cached, model, scale, atol):
    actual_layer1 = rownorm(refreshed["h1"] - old["h1"])
    actual_state = rownorm(refreshed["state"] - cached)
    actual_prediction = F.linear(refreshed["state"] - cached, model.head.weight).abs() * scale[None, :, None]
    def holds(actual, upper):
        return bool((actual <= upper + atol + 1e-8 * upper).all())
    checks = {}
    for name in ("global", "local"):
        b = bound[name]
        checks.update({name + "_layer1": holds(actual_layer1, b["layer1"]),
                       name + "_state": holds(actual_state, b["state"]),
                       name + "_prediction": holds(actual_prediction, b["prediction"])})
    return checks, actual_prediction


def self_test(cls):
    checks = {}
    torch.manual_seed(20261030)
    with torch.no_grad():
        for case in range(24):
            n, d = 5 + case % 3, 4 + case % 4
            adj = np.eye(n) + np.roll(np.eye(n), 1, 0) + np.roll(np.eye(n), -1, 0)
            model = cls(adj, 4, 3, d, 3, .2).double().eval()
            xp = torch.randn(1, n, 4, dtype=torch.float64)
            xc = xp.clone() if case % 6 == 0 else xp + (0.01, .2, 1.)[case % 3] * torch.randn_like(xp)
            ep, ec = model.temporal(xp), model.temporal(xc)
            wp, wc = model.operator_weights(ep), model.operator_weights(ec)
            old = graph_body(model, ep, wp)
            cached = old["state"].clone()
            scale = torch.linspace(.5, 2., n, dtype=torch.float64)
            b = pre_refresh_bound(model, old, ep, ec, wp, wc, cached, scale)
            new = graph_body(model, ec, wc)
            got, _ = envelope_checks(b, old, new, cached, model, scale, 1e-10)
            checks[f"finite_transition_{case}"] = all(got.values())
            if case % 6 == 0:
                checks[f"zero_change_{case}"] = float(b["local"]["prediction"].max()) == 0.
            direct = model(xc, return_mechanism=True)[1]
            checks[f"class_replay_{case}"] = bool(torch.allclose(direct, new["state"], atol=1e-12, rtol=1e-12))
        # LayerNorm stress tests: small variance, large radius, nonuniform gain.
        ln = torch.nn.LayerNorm(5).double()
        ln.weight.copy_(torch.tensor([.1, 2., -3., .5, 1.], dtype=torch.float64))
        for case in range(30):
            x = torch.ones(1, 3, 5, dtype=torch.float64) + 10. ** (case % 8 - 6) * torch.randn(1, 3, 5, dtype=torch.float64)
            delta = 10. ** (case % 10 - 7) * torch.randn_like(x)
            upper = ln_radius(ln, x, rownorm(delta), True)
            checks[f"layernorm_ball_{case}"] = bool((rownorm(ln(x + delta) - ln(x)) <= upper + 1e-9).all())
    require(all(checks.values()), "Controlled software self-test failed")
    return dict(scope="controlled random-weight software QA, NOT trained PEMS evidence", checks=checks, passed=True)


def safe_path(path):
    for part in path.resolve().parts:
        p = part.lower()
        require(not any(t in p for t in ("lockbox", "protected", "fixture", "dummy", "mock"))
            and p not in {"test", "testing", "validation", "calibration", "adapter_validation", "adapter_calibration"},
            "Protected/synthetic input path refused: " + str(path))


def native(args, cls, out):
    import h5py
    root = args.repo_root
    mr = root / "results/pems_bay_dynamic_graph_memory_v1"
    dr = root / "results/pems_bay_frozen_data_contract_v1"
    er = root / "results/pems_bay_routecert_mechanism_gate_v1"
    raw_path = root / "data/traffic_real/pems_bay_routecert_v1/raw/pems_bay.h5"
    for path in (mr, dr, er, raw_path):
        safe_path(path)
    mm, dm, em = [read_json(p / "summary.json") for p in (mr, dr, er)]
    require(not any(m.get("synthetic_fixture") for m in (mm, dm, em)), "Synthetic metadata refused")
    require(mm.get("decision") == "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY", "Unexpected model contract")
    require(dm.get("decision") == "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT", "Unexpected data contract")
    ac = em["signal_access"]
    require(ac.get("role") == "adapter_fit" and all(ac.get(k) is False for k in
        ("lockbox_signal_read", "adapter_validation_signal_read", "adapter_calibration_signal_read",
         "future_forecasting_target_constructed", "performance_endpoint_evaluated")), "Source access contract is not adapter-fit-only")
    require(em.get("geometry") == "Pi=I and nu=1 for the mechanism gate", "Unexpected original geometry")
    require(digest(args.model_script) == read_json(er / "environment.json")["source_model_script_sha256"], "Source file differs from the source of the saved mechanism")
    ckpt_path, graph_path, npz_path = mr / CHECKPOINT, dr / "graph_contract.npz", er / MECHANISM
    require(digest(ckpt_path) == mm["checkpoint_sha256"], "Checkpoint hash mismatch")
    require(digest(graph_path) == mm["graph_contract_sha256"], "Graph hash mismatch")
    require(digest(npz_path) == read_json(er / "output_sha256_manifest.json")[MECHANISM], "Mechanism hash mismatch")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    require(not ck.get("synthetic_fixture", False), "Synthetic checkpoint refused")
    require(ck["graph_contract_sha256"] == digest(graph_path), "Checkpoint graph provenance mismatch")
    with np.load(graph_path, allow_pickle=False) as g:
        adj = np.asarray(g["adjacency"])
    ar = ck["architecture"]
    model32 = cls(adj, int(ar["history_steps"]), int(ar["prediction_horizon_steps"]), int(ar["hidden_dim"]), int(ar["attention_dim"]), float(ar["edge_floor"]))
    model32.load_state_dict(ck["state_dict"], strict=True)
    model32.eval()
    model = copy.deepcopy(model32).double()
    mean, scl = array(ck["sensor_mean"]), array(ck["sensor_scale"])
    require(np.isfinite(mean).all() and np.isfinite(scl).all() and (scl > 0).all(), "Invalid normalization")
    scale = torch.as_tensor(scl, dtype=torch.float64)
    roles = [r for r in dm["split_contract"] if r["role"] == "adapter_fit"]
    require(len(roles) == 1, "Missing unique adapter_fit partition")
    start, end = int(roles[0]["nominal_index_start_inclusive"]), int(roles[0]["usable_source_index_end_exclusive"])
    windows, fields_read, rows = [], [], []
    def access_report():
        write_json(out / "signal_access_audit.json", dict(role="adapter_fit", history_windows=windows,
            npz_arrays_read=sorted(fields_read), future_labels_read=False,
            validation_calibration_lockbox_signal_read=False, performance_endpoint_evaluated=False,
            raw_entire_file_read_or_hashed=False))
    with np.load(npz_path, allow_pickle=False) as archive, h5py.File(raw_path, "r") as hdf, torch.no_grad():
        def read_array(name):
            fields_read.append(name)
            value = np.asarray(archive[name])
            require(np.isfinite(value).all(), "Nonfinite mechanism field: " + name)
            return value
        previous, current = read_array("previous_source_index"), read_array("current_source_index")
        require(previous.ndim == current.ndim == 1 and previous.shape == current.shape and len(current) > 0, "Invalid pair indices")
        require(np.all(current > previous), "Non-increasing transition")
        for key, expected in (("edge_row", array(model32.edge_row)), ("edge_column", array(model32.edge_column))):
            require(np.array_equal(read_array(key), expected), "Edge ordering mismatch")
        cached_previous = read_array("M_previous")
        saved_wp = read_array("operator_weight_previous")
        selected = np.unique(np.linspace(0, len(current)-1, min(args.anchors, len(current)), dtype=int))
        dataset = hdf[str(dm["hdf_inventory"]["hdf_group"]).strip("/")]["block0_values"]
        require(tuple(dataset.shape) == tuple(dm["hdf_inventory"]["value_shape"]), "Raw shape mismatch")
        planned = []
        for pos, index in enumerate(selected, 1):
            def history(anchor):
                hi, lo = int(anchor), int(anchor)-int(ar["history_steps"])
                require(start <= lo < hi <= end, "Requested history leaves adapter_fit")
                raw = np.asarray(dataset[lo:hi, :], dtype=np.float32)
                windows.append(dict(start_inclusive=lo, end_exclusive=hi, sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
                access_report()
                good = np.isfinite(raw) & (raw > 0)
                x = ((np.where(good, raw, mean[None,:])-mean[None,:])/scl[None,:]).T.copy()
                return torch.from_numpy(x).unsqueeze(0)
            xp, xc = history(previous[index]), history(current[index])
            ep32, ec32 = model32.temporal(xp), model32.temporal(xc)
            wp32, wc32 = model32.operator_weights(ep32), model32.operator_weights(ec32)
            old32 = graph_body(model32, ep32, wp32)
            cached = torch.as_tensor(cached_previous[index], dtype=torch.float64).unsqueeze(0)
            require(cached.shape == old32["state"].shape, "Cache shape mismatch")
            old_replay = float((old32["state"].double()-cached).abs().max())
            require(old_replay <= args.replay_atol, "Old state replay mismatch")
            require(np.allclose(array(wp32)[0], saved_wp[index], atol=1e-7, rtol=1e-4), "Previous operator mismatch")
            ep, ec, wp, wc = ep32.double(), ec32.double(), wp32.double(), wc32.double()
            old = graph_body(model, ep, wp)
            before = time.perf_counter()
            bounds = pre_refresh_bound(model, old, ep, ec, wp, wc, cached, scale)
            bound_seconds = time.perf_counter()-before
            frozen = {name: dict(unmasked_mae=bounds[name]["unmasked_mae"], unknown_mask_mae=bounds[name]["unknown_mask_mae"])
                      for name in ("global", "local")}
            # Persist evidence before the REFRESH call; not external preregistration.
            freeze_path = out / f"pair_{int(index):05d}_before_refresh.json"
            write_json(freeze_path, dict(pair_index=int(index), read_current_saved_state=False,
                refreshed_graph_body_computed=False, bounds=frozen, diagnostics=bounds["diagnostics"]))
            freeze_sha = digest(freeze_path)
            planned.append((index, xc, ep, ec, wp, wc, cached, old, bounds,
                            bound_seconds, frozen, freeze_path, freeze_sha, old_replay))
            print(f"bound frozen {pos}/{len(selected)}: pair={index}, local={frozen['local']['unmasked_mae']:.6g}; no refreshed state used", flush=True)
        # ALL selected bounds are committed before reading M_current or
        # computing ANY selected current graph-body refresh.
        write_json(out / "all_bounds_before_refresh.json", dict(
            pair_records={p[11].name:p[12] for p in planned},
            current_saved_state_read=False, selected_current_graph_body_computed=False,
            meaning="program-order commitment, NOT externally timestamped preregistration"))
        saved_current, saved_wc = read_array("M_current"), read_array("operator_weight_current")
        for pos, plan in enumerate(planned, 1):
            (index, xc, ep, ec, wp, wc, cached, old, bounds,
             bound_seconds, frozen, freeze_path, freeze_sha, old_replay) = plan
            refreshed = graph_body(model, ec, wc)
            checks, actual64 = envelope_checks(bounds, old, refreshed, cached, model, scale, 1e-9)
            require(all(checks.values()), "Float64 numerical envelope check failed")
            prediction32, state32, embedding32, operator32 = model32(xc, return_mechanism=True)
            current_replay = float((state32[0]-torch.as_tensor(saved_current[index])).abs().max())
            require(current_replay <= args.replay_atol, "Current state replay mismatch")
            actual_wc = operator32[0, model32.edge_row, model32.edge_column]
            require(np.allclose(array(actual_wc), saved_wc[index], atol=1e-7, rtol=1e-4), "Current operator mismatch")
            require(torch.equal(embedding32.double(),ec) and torch.equal(actual_wc.double(),wc[0]),
                    "Realized encoder/operator inputs changed between bound construction and refresh")
            actual32 = F.linear(state32.double()-cached, model.head.weight).abs()*scale[None,:,None]
            numerical32 = bool((actual32 <= bounds["local"]["prediction"]+1e-4+1e-5*bounds["local"]["prediction"]).all())
            ident0 = model.propagate(ec,wc)-model.propagate(ep,wp)-model.propagate(ec-ep,wc)-bounds["force0"]
            ident1 = model.propagate(refreshed["h1"],wc)-model.propagate(old["h1"],wp)-model.propagate(refreshed["h1"]-old["h1"],wc)-bounds["force1"]
            for residual, reference in ((ident0,ec), (ident1,refreshed["h1"])):
                require(float(torch.linalg.vector_norm(residual)) <= 1e-9 * max(1.,float(torch.linalg.vector_norm(reference))),
                        "Per-layer finite-transition identity failed numerical check")
            row = dict(pair_index=int(index), previous_anchor=int(previous[index]), current_anchor=int(current[index]),
                old_state_replay_max_error=old_replay, current_state_replay_max_error=current_replay,
                layer0_identity_residual=float(torch.linalg.vector_norm(ident0)),
                layer1_identity_residual=float(torch.linalg.vector_norm(ident1)),
                global_unmasked_mae_upper=frozen["global"]["unmasked_mae"], local_unmasked_mae_upper=frozen["local"]["unmasked_mae"],
                local_unknown_mask_mae_upper=frozen["local"]["unknown_mask_mae"],
                actual_prediction_change_mae=float(actual32.mean()), actual_prediction_change_max=float(actual32.max()),
                local_bound_over_prediction_change=(frozen["local"]["unmasked_mae"]/float(actual32.mean()) if float(actual32.mean())>1e-12 else None),
                float64_graph_body_envelope_checks_passed=all(checks.values()), native32_envelope_with_declared_tolerance_passed=numerical32,
                native32_vs_realized_input_double_state_max_error=float((state32.double()-refreshed["state"]).abs().max()),
                bound_evaluation_seconds=bound_seconds, before_refresh_record_sha256=freeze_sha, **bounds["diagnostics"])
            rows.append(row)
            write_csv(out / "native_forward_pairs.csv", rows)
            require(digest(freeze_path)==freeze_sha, "Pre-refresh record changed")
            print(f"pair {pos}/{len(selected)}: index={index}, bound={row['local_unmasked_mae_upper']:.6g}, prediction-change={row['actual_prediction_change_mae']:.6g}, native32-check={numerical32}", flush=True)
    access_report()
    ratios = [r["local_bound_over_prediction_change"] for r in rows if r["local_bound_over_prediction_change"] is not None]
    return dict(decision="COMPLETE_NATIVE_FORWARD_FINITE_BOUND_AUDIT", pairs=len(rows),
        source_model_sha256=digest(args.model_script), checkpoint_sha256=digest(ckpt_path),
        graph_sha256=digest(graph_path), mechanism_npz_sha256=digest(npz_path),
        all_float64_graph_body_checks_passed=all(r["float64_graph_body_envelope_checks_passed"] for r in rows),
        all_native32_checks_with_declared_tolerance_passed=all(r["native32_envelope_with_declared_tolerance_passed"] for r in rows),
        local_unmasked_mae_upper=stats([r["local_unmasked_mae_upper"] for r in rows]),
        local_unknown_mask_mae_upper=stats([r["local_unknown_mask_mae_upper"] for r in rows]),
        global_unmasked_mae_upper=stats([r["global_unmasked_mae_upper"] for r in rows]),
        actual_prediction_change_mae=stats([r["actual_prediction_change_mae"] for r in rows]),
        local_bound_over_prediction_change=stats(ratios) if ratios else None,
        numerical_check_counts=dict(pairs=len(rows),
            float64_failed_pairs=sum(not r["float64_graph_body_envelope_checks_passed"] for r in rows),
            native32_failed_pairs=sum(not r["native32_envelope_with_declared_tolerance_passed"] for r in rows)),
        reference_policy="Current observation offset + frozen head applied to stored M_previous; explicitly defined reuse counterfactual, not an original cache input.",
        mathematical_scope="Exact-real two-layer graph body conditional on realized encoder/operator inputs; analytic finite-transition bounds evaluated numerically.",
        finite_precision_scope="float64 and float32 comparisons use stated diagnostic tolerances; no uniform floating-forward error budget proved.",
        pre_refresh_scope="Bounds use current encoder/operator plus old cache/intermediates; no new h1/state in the bound. Computing this information and route products costs work; no speedup claimed.",
        task_scope="Actual prediction head readout; P=I; not a new nontrivial canonical Pi or uncertain correspondence experiment.",
        original_posterior_gradient_identity="NOT_INSTANTIATED_NOT_NEEDED_FOR_THIS_EXPLICIT_FORWARD_BOUND",
        future_labels_read=False, population_coverage_evaluated=False, actual_loss_displacement_evaluated=False,
        compute_savings_established=False, full_routecert_certificate_admitted=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--model-script", type=Path)
    p.add_argument("--anchors", type=int, default=8)
    p.add_argument("--replay-atol", type=float, default=1e-4)
    p.add_argument("--self-test-only", action="store_true")
    p.add_argument("--out-parent", type=Path, help="Optional NEW-run parent; existing runs are never overwritten")
    args = p.parse_args()
    args.repo_root = args.repo_root.resolve()
    require(args.anchors>0 and math.isfinite(args.replay_atol) and args.replay_atol>0, "Invalid audit configuration")
    if args.model_script is None:
        choices = [args.repo_root/"scripts"/MODEL_FILE, args.repo_root/"implementation"/MODEL_FILE]
        args.model_script = next((q for q in choices if q.is_file()), choices[0])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    out = (args.out_parent or args.repo_root / "results") / ("pems_native_forward_v2_"+stamp)
    out.mkdir(parents=True, exist_ok=False)
    print("Output: "+str(out), flush=True)
    try:
        torch.set_num_threads(1)
        cls = source_class(args.model_script)
        tests = self_test(cls)
        write_json(out/"controlled_tool_qa.json", tests)
        print(f"Controlled tool checks: {sum(tests['checks'].values())}/{len(tests['checks'])}", flush=True)
        result = dict(decision="PASS_CONTROLLED_NATIVE_FORWARD_TOOL_QA", full_routecert_certificate_admitted=False) if args.self_test_only else native(args, cls, out)
        result.update(created_utc=datetime.now(timezone.utc).isoformat(), script_sha256=digest(Path(__file__)),
            environment=dict(python=sys.version, numpy=np.__version__, torch=torch.__version__, platform=platform.platform()),
            audit_config=dict(anchors=args.anchors, selection="uniform by pair index; not outcome-selected", replay_atol=args.replay_atol,
                float64_check_atol=1e-9, float64_check_rtol=1e-8, native32_check_atol=1e-4, native32_check_rtol=1e-5))
        write_json(out/"summary.json", result)
        (out/"STATUS.md").write_text("# PEMS native forward finite-transition audit\n\nDecision: "+result["decision"]+
            "\n\nNo future labels read. No population coverage, actual loss-displacement measurement, compute saving, or complete original RouteCert certificate claimed.\n"
            "Analytic bounds concern the exact-real graph body; numerical replay is not a certified floating-network enclosure.\n", encoding="utf-8")
        write_json(out/"output_sha256_manifest.json", {q.name:digest(q) for q in sorted(out.iterdir()) if q.is_file() and q.name!="output_sha256_manifest.json"})
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        print("Read: "+str(out/"STATUS.md"), flush=True)
        return 0 if result.get("all_native32_checks_with_declared_tolerance_passed",True) else 2
    except Exception as exc:
        traceback.print_exc()
        write_json(out/"summary.json", dict(decision="NATIVE_FORWARD_AUDIT_REFUSED_OR_ERROR", error_type=type(exc).__name__, error=str(exc), full_routecert_certificate_admitted=False))
        print("Audit stopped; inspect "+str(out/"summary.json"), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
