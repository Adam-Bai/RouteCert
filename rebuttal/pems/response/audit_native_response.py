#!/usr/bin/env python3
"""Label-free diagnostics for the frozen PEMS native response interface.

This is NOT a new coverage experiment and cannot emit PASS_FULL_CERTIFICATE.
Only adapter-fit history windows and explicitly allowlisted mechanism arrays
are read. Source, controlled architecture tests and native-data evidence are
reported separately. No old result directory is modified.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

CLASS_HASH = "17b33b2481ceb8600ff72e366845abbb898f925fb7442338eb79cca770220101"
MODEL_NAME = "191_train_pems_bay_dynamic_graph_memory_v1.py"
GATE_NAME = "192_audit_pems_bay_routecert_mechanism_gate_v1.py"
CHECKPOINT_NAME = "frozen_dynamic_graph_memory_model_train_only.pt"
NPZ_NAME = "adapter_fit_mechanism_contract.npz"
ALLOWED_FIELDS = (
    "previous_source_index", "current_source_index", "edge_row", "edge_column",
    "operator_weight_previous", "operator_weight_current", "M_previous",
    "M_current", "omega_prior", "structural_gradient_z", "hidden_update",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def qsummary(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("Nonfinite or empty diagnostic vector")
    return {"min": float(a.min()), "median": float(np.median(a)),
            "q95": float(np.quantile(a, .95)), "max": float(a.max())}


def norm(x: Any) -> float:
    return float(np.linalg.norm(np.asarray(x, dtype=float)))


def relative(x: Any, y: Any) -> float:
    return norm(np.asarray(x) - np.asarray(y)) / max(norm(x), norm(y), 1e-12)


def frobenius_upper(a: Any) -> float:
    """Outward-rounded Frobenius upper endpoint for exact stored float values."""
    arr = np.asarray(a, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite norm input")
    total = 0.
    for x in arr.ravel():
        square = np.nextafter(float(x) * float(x), np.inf)
        total = np.nextafter(total + square, np.inf)
    result = float(np.nextafter(math.sqrt(total), np.inf))
    if not math.isfinite(result):
        raise FloatingPointError("Norm upper endpoint overflows")
    return result


def last_field_lipschitz_upper(model) -> dict:
    """Global exact-real bound for the explicitly declared field injection.

    LayerNorm: Lip <= max|gamma|/sqrt(eps). Exact GELU: Lip < 2.
    Linear feature map: spectral norm <= Frobenius norm.
    This does NOT identify an original cached-route to native-update map.
    """
    gamma = model.second_norm.weight.detach().cpu().numpy()
    matrix = model.second_graph.weight.detach().cpu().numpy()
    eps = float(model.second_norm.eps)
    if eps <= 0 or not math.isfinite(eps) or not np.isfinite(gamma).all():
        raise ValueError("Invalid LayerNorm contract")
    denominator_lower = float(np.nextafter(math.sqrt(eps), -np.inf))
    if denominator_lower <= 0:
        raise ValueError("Cannot lower-bound LayerNorm epsilon square root")
    ln_upper = float(np.nextafter(float(np.max(np.abs(gamma))) / denominator_lower, np.inf))
    matrix_upper = frobenius_upper(matrix)
    product_upper = float(np.nextafter(np.nextafter(ln_upper * 2., np.inf) * matrix_upper, np.inf))
    if not math.isfinite(product_upper):
        raise FloatingPointError("Native field Lipschitz upper bound overflows")
    return {"state_lipschitz_upper": product_upper, "layernorm_upper": ln_upper,
            "gelu_upper": 2., "feature_map_frobenius_upper": matrix_upper,
            "scope": "global exact-real last-field intervention only; not an original route-to-update certificate or a native floating-forward conformance guarantee"}


def safe_native_path(path: Path) -> None:
    for part in path.resolve().parts:
        s = part.lower()
        if any(t in s for t in ("lockbox", "protected", "fixture", "dummy", "mock")) or s in {
            "test", "testing", "validation", "calibration", "adapter_validation", "adapter_calibration", "adapter_test"
        }:
            raise ValueError(f"Refusing protected or synthetic native input: {path}")


def find_source(repo: Path, explicit: Path | None, name: str) -> Path:
    candidates = [explicit] if explicit else [repo / "scripts" / name, repo / "implementation" / name]
    for path in candidates:
        if path is not None and path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Cannot find {name}; use --model-script/--gate-script")


def source_audit(model_path: Path, gate_path: Path) -> tuple[dict, ast.ClassDef]:
    text = model_path.read_text(encoding="utf-8")
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "DynamicGraphMemory")
    cls_text = ast.get_source_segment(text, cls)
    class_hash = hashlib.sha256(cls_text.encode()).hexdigest()
    if class_hash != CLASS_HASH:
        raise ValueError("Frozen model class changed: refuse to execute an unaudited class")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    gate_text = gate_path.read_text(encoding="utf-8")
    predicates = {}
    for node in ast.walk(ast.parse(gate_text)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "native_posterior_checks" for t in node.targets):
            if isinstance(node.value, ast.Dict):
                predicates = {ast.literal_eval(k): ast.get_source_segment(gate_text, v)
                              for k, v in zip(node.value.keys, node.value.values)}
    result = {
        "model_file_sha256": digest(model_path), "model_class_sha256": class_hash,
        "canonical_class_match": True, "gate_file_sha256": digest(gate_path),
        "forward_arguments": [a.arg for a in forward.args.args if a.arg != "self"],
        "native_posterior_gate_predicates": predicates,
        "source_interpretation": [
            "Forward recomputes a state from a history window and a state-dependent diffusion.",
            "Its absence of an explicit cache argument does not prove certification impossible: a reuse counterfactual may be defined through the head.",
            "The named native-posterior gate tests pooled/block alignment, not a stationary-objective or uniform inverse-response theorem.",
        ],
    }
    return result, cls


def import_torch_class(cls: ast.ClassDef):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    # Execute only the exact hash-checked model class, never the source main().
    namespace = {"np": np, "torch": torch, "nn": nn, "F": F}
    tree = ast.Module(body=[cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "<hash-checked-frozen-model-class>", "exec"), namespace)
    return namespace["DynamicGraphMemory"]


def components(model, history, weight=None):
    import torch.nn.functional as F
    e = model.temporal(history)
    if weight is None:
        weight = model.operator_weights(e)
    h = model.first_norm(F.gelu(model.first_self(e) + model.first_graph(model.propagate(e, weight))))
    message = model.propagate(h, weight)
    state = model.second_norm(h + F.gelu(model.second_self(h) + model.second_graph(message)))
    prediction = history[:, :, -1:] + model.head(state)
    return prediction, state, h, message, weight


def local_probes(model, history, directions: int, seed: int, realized=None) -> tuple[dict, list[dict]]:
    """Probe one DECLARED evidence interface, not every possible reparameterization.

    Freeze current window, attention weights and first hidden state. Add omega
    to the last-layer Laplacian field Lh = h-Sh, so the native message is
    Sh-omega. G(X,omega)=X-T(omega) has G_X=I, but its evidence derivative
    G_omega=-DT need not equal L^T omega (the original gate's nu=Pi=I).
    """
    import torch
    import torch.nn.functional as F
    model.eval()
    _, state, h, message, weight = components(model, history)
    h, message, weight = [x.detach() for x in (h, message, weight)]
    zero = torch.zeros_like(h)

    def response(omega):
        return model.second_norm(h + F.gelu(model.second_self(h) + model.second_graph(message - omega)))

    base = response(zero)
    global_field_bound = last_field_lipschitz_upper(model)
    max_base_error = float((base - state).abs().max().detach())
    S = model.dense_operator(weight)[0].detach()
    symmetry_error = float((S - S.T).abs().max())
    if symmetry_error > 1e-8:
        raise ValueError("Declared symmetric-diffusion probe requires a symmetric native operator")
    L = torch.eye(model.nodes, dtype=history.dtype) - S
    evals, evecs = torch.linalg.eigh(S)
    # Use the true leading eigenvector of the realized symmetric diffusion.
    q = evecs[:, -1]
    q = q / torch.linalg.vector_norm(q)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    probes = []
    off_diagonal = L.T.clone()
    off_diagonal.fill_diagonal_(0.)
    flat_edge = int(torch.argmax(off_diagonal.abs()))
    output_node, input_node = divmod(flat_edge, model.nodes)
    off_edge = float(off_diagonal[output_node, input_node])
    if abs(off_edge) > 1e-12:
        single = torch.zeros_like(h)
        single[0, input_node, 0] = 1.
        probes.append((f"single_node_{input_node}_to_{output_node}", single))
    if realized is not None:
        v = torch.as_tensor(realized, dtype=history.dtype).unsqueeze(0)
        if float(torch.linalg.vector_norm(v)) > 0:
            probes.append(("saved_route_field_direction", v))
    for k in range(directions):
        probes.append((f"random_{k}", torch.randn(h.shape, generator=generator, dtype=history.dtype)))
    for k in range(min(3, model.hidden_dim)):
        c = torch.zeros(model.hidden_dim, dtype=history.dtype)
        c[k] = 1.
        probes.append((f"laplacian_null_{k}", q[None, :, None] * c[None, None, :]))
    rows = []
    for name, v in probes:
        v = v / torch.linalg.vector_norm(v)
        _, derivative = torch.autograd.functional.jvp(response, zero, v, create_graph=False)
        actual = -derivative.detach()  # evidence derivative of G=X-T
        canonical = torch.einsum("ij,bjd->bid", L.T, v)
        fd_errors = []
        for step in (1e-4, 1e-5, 1e-6):
            with torch.no_grad():
                fd = -(response(step * v) - response(-step * v)) / (2 * step)
            fd_errors.append(relative(fd.numpy(), actual.numpy()))
        aa, zz = actual.numpy(), canonical.detach().numpy()
        coupling_abs_error = norm(aa - zz)
        coupling_diagnostic_match = coupling_abs_error <= 1e-6 * max(1., norm(aa), norm(zz))
        zsq = float(np.vdot(zz, zz))
        scale = float(np.vdot(aa, zz) / zsq) if zsq > 1e-24 else None
        best_residual = relative(aa, scale * zz) if scale is not None else None
        with torch.no_grad():
            output_derivative = model.head(derivative) - model.head(torch.zeros_like(derivative))
        rows.append({
            "probe": name, "canonical_forcing_norm": norm(zz),
            "native_equation_evidence_derivative_norm": norm(aa),
            "coupling_relative_mismatch": relative(aa, zz),
            "coupling_absolute_mismatch": coupling_abs_error,
            "coupling_matches_diagnostic_tolerance": coupling_diagnostic_match,
            "best_signed_scalar": scale, "best_scalar_relative_residual": best_residual,
            "best_central_difference_relative_error": min(fd_errors),
            "native_head_directional_response_norm": norm(output_derivative.numpy()),
            "native_other_node_response_norm": norm(aa[0, output_node]) if name.startswith("single_node_") else None,
            "canonical_other_node_forcing_norm": norm(zz[0, output_node]) if name.startswith("single_node_") else None,
            "state_directional_norm_over_global_upper": norm(aa) / global_field_bound["state_lipschitz_upper"],
        })
    random = [r for r in rows if r["probe"].startswith("random_")]
    null = [r for r in rows if r["probe"].startswith("laplacian_null_")]
    single_rows = [r for r in rows if r["probe"].startswith("single_node_")]
    return {
        "intervention": "additive last-layer Laplacian-field perturbation; window, attention and first hidden state fixed",
        "equation": "G(X,omega)=X-T(omega)",
        "state_jacobian": "identity exactly for this explicit residual equation",
        "posthoc_quadratic": "F_omega(X)=0.5*||X-T(omega)||^2 has global Hessian I but evidence derivative -DT(omega), not automatically L^T Pi",
        "declared_field_global_lipschitz": global_field_bound,
        "baseline_manual_vs_forward_max_abs_error": max_base_error,
        "leading_diffusion_eigenvalue": float(evals[-1]),
        "operator_symmetry_max_abs_error": symmetry_error,
        "random_coupling_mismatch": qsummary([r["coupling_relative_mismatch"] for r in random]),
        "best_fd_relative_error_max": max(r["best_central_difference_relative_error"] for r in rows),
        "null_direction_canonical_forcing_max": max(r["canonical_forcing_norm"] for r in null),
        "null_direction_native_state_response_max": max(r["native_equation_evidence_derivative_norm"] for r in null),
        "null_direction_native_head_response_max": max(r["native_head_directional_response_norm"] for r in null),
        "off_node_coupling_check": single_rows,
        "structural_obstruction": "At this post-diffusion evidence interface the native response is node-local, whereas L^T mixes nodes across every nonzero off-diagonal diffusion edge. Thus full-space equality cannot hold here; a different interface or justified restricted domain is a separate question.",
        "canonical_interface_matches_tested_directions": all(r["coupling_matches_diagnostic_tolerance"] for r in rows),
        "coupling_comparison_tolerance": "absolute error <= 1e-6*max(1,native_norm,canonical_norm); diagnostic, not interval proof",
        "scope_warning": "These controlled field perturbations are not claimed to be natural graph transitions or every reachable transport perturbation. Failure is specific to this declared interface; success on probes is not a uniform proof.",
    }, rows


def interval_head_envelope(current, previous, weight, scale) -> dict:
    """Outward-rounded linear-head enclosure for EXACT REAL saved arrays.

    This encloses only the head evaluated on stored states. It does not prove
    that a floating neural forward pass approximates an unknown ideal state.
    It is post-update and therefore makes no compute-saving claim.
    """
    a, b, w, s = [np.asarray(x, dtype=np.float64) for x in (current, previous, weight, scale)]
    if a.ndim != 2 or a.shape != b.shape or w.ndim != 2 or w.shape[1] != a.shape[1] or s.shape != (a.shape[0],):
        raise ValueError("Invalid state/head/scale shapes")
    if not all(np.isfinite(x).all() for x in (a, b, w, s)) or not (s > 0).all():
        raise ValueError("Invalid state/head/scale values")
    low = np.nextafter(a - b, -np.inf)
    high = np.nextafter(a - b, np.inf)
    out_low = np.zeros((a.shape[0], w.shape[0]))
    out_high = np.zeros_like(out_low)
    for k in range(a.shape[1]):
        wk = w[:, k][None, :]
        lo = np.where(wk >= 0, low[:, k, None], high[:, k, None])
        hi = np.where(wk >= 0, high[:, k, None], low[:, k, None])
        lo = np.nextafter(lo * wk, -np.inf)
        hi = np.nextafter(hi * wk, np.inf)
        out_low = np.nextafter(out_low + lo, -np.inf)
        out_high = np.nextafter(out_high + hi, np.inf)
    out_low = np.nextafter(out_low * s[:, None], -np.inf)
    out_high = np.nextafter(out_high * s[:, None], np.inf)
    absolute_upper = np.maximum(np.abs(out_low), np.abs(out_high))
    total = 0.
    for x in absolute_upper.ravel():
        total = np.nextafter(total + float(x), np.inf)
    mean_upper = float(np.nextafter(total / absolute_upper.size, np.inf))
    if not np.isfinite(mean_upper) or not np.isfinite(absolute_upper).all():
        raise FloatingPointError("Nonfinite interval envelope: refuse")
    return {
        "lower": out_low, "upper": out_high,
        "unmasked_raw_mae_loss_displacement_upper": mean_upper,
        "arbitrary_nonempty_mask_raw_mae_loss_displacement_upper": float(absolute_upper.max()),
    }


def self_test(model_class, args, source: dict) -> dict:
    import torch
    from fractions import Fraction
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    n, d = 7, 5
    adjacency = np.eye(n) + np.roll(np.eye(n), 1, 0) + np.roll(np.eye(n), -1, 0)
    model = model_class(adjacency, 4, 3, d, 3, .2).double().eval()
    history = torch.randn((1, n, 4), dtype=torch.float64)
    direct = model(history, return_mechanism=True)
    manual = components(model, history)
    checks = {
        "manual_state_matches_frozen_class": float((direct[1] - manual[1]).abs().max().detach()) < 1e-12,
        "manual_prediction_matches_frozen_class": float((direct[0] - manual[0]).abs().max().detach()) < 1e-12,
    }
    probe, rows = local_probes(model, history, args.probes, args.seed)
    checks["native_jvp_matches_central_differences"] = probe["best_fd_relative_error_max"] < 1e-6
    checks["directional_norms_below_analytic_global_field_bound"] = all(r["state_directional_norm_over_global_upper"] <= 1. for r in rows)
    checks["nonmatching_native_interface_detected"] = not probe["canonical_interface_matches_tested_directions"]
    checks["positive_curvature_alone_does_not_fix_coupling"] = probe["null_direction_native_state_response_max"] > 1e-8 and probe["null_direction_canonical_forcing_max"] < 1e-10
    checks["off_node_coupling_obstruction_detected"] = all(r["native_other_node_response_norm"] < 1e-12 and r["canonical_other_node_forcing_norm"] > 1e-8 for r in probe["off_node_coupling_check"]) and bool(probe["off_node_coupling_check"])
    L = torch.eye(n, dtype=torch.float64) - model.dense_operator(manual[4])[0].detach()
    v = torch.randn((1, n, d), dtype=torch.float64)
    z = torch.einsum("ij,bjd->bid", L.T, v)
    zero = torch.zeros_like(v)
    linear = lambda omega: -torch.einsum("ij,bjd->bid", L.T, omega)
    _, dl = torch.autograd.functional.jvp(linear, zero, v)
    checks["matched_linear_positive_control_passes"] = float((-dl - z).abs().max()) < 1e-12
    rng = np.random.default_rng(args.seed)
    a = rng.normal(size=(3, d)).astype(np.float32)
    b = rng.normal(size=(3, d)).astype(np.float32)
    w = rng.normal(size=(3, d)).astype(np.float32)
    s = np.asarray([.5, 1., 2.], dtype=np.float32)
    env = interval_head_envelope(a, b, w, s)
    exact_abs = []
    inside = True
    for i in range(a.shape[0]):
        for j in range(w.shape[0]):
            exact = sum((Fraction(float(a[i,k])) - Fraction(float(b[i,k]))) * Fraction(float(w[j,k])) for k in range(d)) * Fraction(float(s[i]))
            inside &= Fraction(float(env["lower"][i,j])) <= exact <= Fraction(float(env["upper"][i,j]))
            exact_abs.append(abs(exact))
    checks["interval_head_contains_exact_rational_values"] = bool(inside)
    checks["mean_envelope_dominates_exact_rational_mae"] = Fraction(env["unmasked_raw_mae_loss_displacement_upper"]) >= sum(exact_abs) / len(exact_abs)
    checks["masked_envelope_dominates_every_singleton"] = Fraction(env["arbitrary_nonempty_mask_raw_mae_loss_displacement_upper"]) >= max(exact_abs)
    try:
        validate_history_window(21, 4, 20, 30)
    except ValueError:
        checks["out_of_role_history_refused"] = True
    else:
        checks["out_of_role_history_refused"] = False
    try:
        safe_native_path(Path("/tmp/lockbox/model.pt"))
    except ValueError:
        checks["protected_native_path_refused"] = True
    else:
        checks["protected_native_path_refused"] = False
    write_csv(args.out_dir / "controlled_probe_rows.csv", rows)
    return {"decision": "PASS_TOOL_SELF_TESTS" if all(checks.values()) else "FAIL_TOOL_SELF_TESTS",
            "evidence_source": "synthetic random-weight architecture tests, NOT trained PEMS results",
            "checks": checks, "controlled_probe": probe, "source": source,
            "native_data_read": False, "future_labels_read": False, "full_certificate_admitted": False}


def validate_history_window(anchor: int, history: int, start: int, end: int) -> tuple[int, int]:
    lo, hi = anchor - history, anchor
    if not start <= lo < hi <= end:
        raise ValueError("History would cross the authorized adapter-fit role")
    return lo, hi


def check_manifest_member(root: Path, name: str) -> None:
    manifest = read_json(root / "output_sha256_manifest.json")
    if name not in manifest or digest(root / name) != manifest[name]:
        raise ValueError(f"Missing or mismatching frozen member: {root.name}/{name}")


def reject_synthetic_metadata(*records: dict) -> None:
    if any(r.get("synthetic_fixture") for r in records):
        raise ValueError("Synthetic fixtures cannot be used as native experimental evidence")


def native_paths(args) -> dict[str, Path]:
    repo = args.repo_root
    return {
        "mechanism": args.mechanism_root or repo / "results/pems_bay_routecert_mechanism_gate_v1",
        "model": args.model_root or repo / "results/pems_bay_dynamic_graph_memory_v1",
        "data": args.data_contract_root or repo / "results/pems_bay_frozen_data_contract_v1",
        "raw": args.raw_h5 or repo / "data/traffic_real/pems_bay_routecert_v1/raw/pems_bay.h5",
    }


def missing_inputs(paths: dict) -> list[str]:
    need = [paths["mechanism"] / NPZ_NAME, paths["mechanism"] / "summary.json",
            paths["mechanism"] / "output_sha256_manifest.json", paths["mechanism"] / "environment.json",
            paths["model"] / CHECKPOINT_NAME, paths["model"] / "summary.json",
            paths["data"] / "graph_contract.npz", paths["data"] / "summary.json", paths["raw"]]
    return [str(p) for p in need if not p.is_file()]


def native_audit(model_class, args, source: dict, paths: dict) -> dict:
    import torch
    import h5py
    for p in paths.values():
        safe_native_path(p)
    mech = read_json(paths["mechanism"] / "summary.json")
    access = mech.get("signal_access", {})
    if access.get("role") != "adapter_fit" or any(access.get(k) is not False for k in (
        "lockbox_signal_read", "adapter_validation_signal_read", "adapter_calibration_signal_read",
        "future_forecasting_target_constructed", "performance_endpoint_evaluated")):
        raise ValueError("Source mechanism lacks the required adapter-fit-only access contract")
    if mech.get("geometry") != "Pi=I and nu=1 for the mechanism gate":
        raise ValueError("This version audits only the original identity-projector nu=1 gate")
    check_manifest_member(paths["mechanism"], NPZ_NAME)
    model_meta = read_json(paths["model"] / "summary.json")
    data_meta = read_json(paths["data"] / "summary.json")
    reject_synthetic_metadata(mech, model_meta, data_meta)
    if model_meta.get("decision") != "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY":
        raise ValueError("Unexpected source model decision")
    if data_meta.get("decision") != "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT":
        raise ValueError("Unexpected source data decision")
    checkpoint_path = paths["model"] / CHECKPOINT_NAME
    graph_path = paths["data"] / "graph_contract.npz"
    if digest(checkpoint_path) != model_meta["checkpoint_sha256"] or digest(graph_path) != model_meta["graph_contract_sha256"]:
        raise ValueError("Frozen checkpoint/graph hash mismatch")
    # No fallback to unsafe pickle loading.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["graph_contract_sha256"] != digest(graph_path):
        raise ValueError("Checkpoint graph provenance mismatch")
    with np.load(graph_path, allow_pickle=False) as graph:
        adjacency = np.asarray(graph["adjacency"])
    arch = checkpoint["architecture"]
    model = model_class(adjacency, int(arch["history_steps"]), int(arch["prediction_horizon_steps"]),
                        int(arch["hidden_dim"]), int(arch["attention_dim"]), float(arch["edge_floor"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    torch.set_num_threads(1)
    mean = checkpoint["sensor_mean"].cpu().numpy()
    scale = checkpoint["sensor_scale"].cpu().numpy()
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Invalid frozen normalization")
    role = [r for r in data_meta["split_contract"] if r["role"] == "adapter_fit"]
    if len(role) != 1:
        raise ValueError("Missing unique adapter-fit role")
    start = int(role[0]["nominal_index_start_inclusive"])
    end = int(role[0]["usable_source_index_end_exclusive"])
    # Only the allowlisted arrays are decompressed. Forecasts and outcomes are not read.
    with np.load(paths["mechanism"] / NPZ_NAME, allow_pickle=False) as archive:
        arrays = {k: np.asarray(archive[k]) for k in ALLOWED_FIELDS}
    pair_count = len(arrays["current_source_index"])
    if pair_count < 1 or arrays["M_previous"].shape != arrays["M_current"].shape:
        raise ValueError("Invalid saved mechanism state arrays")
    if arrays["M_current"].shape != (pair_count, adjacency.shape[0], int(arch["hidden_dim"])):
        raise ValueError("Saved state shape differs from frozen architecture")
    for field in ALLOWED_FIELDS:
        if not np.isfinite(arrays[field]).all():
            raise ValueError(f"Nonfinite saved mechanism field: {field}")
    if np.any(arrays["current_source_index"] <= arrays["previous_source_index"]):
        raise ValueError("Saved state pairs must advance in time")
    selected = np.unique(np.linspace(0, pair_count - 1, min(args.anchors, pair_count), dtype=int))
    data_rows, probe_rows, probe_summaries, windows = [], [], [], []
    import copy
    double_model = copy.deepcopy(model).double()
    group = str(data_meta["hdf_inventory"]["hdf_group"]).strip("/")
    expected_shape = tuple(data_meta["hdf_inventory"]["value_shape"])
    node_count = adjacency.shape[0]
    if not np.array_equal(arrays["edge_row"], model.edge_row.numpy()) or not np.array_equal(arrays["edge_column"], model.edge_column.numpy()):
        raise ValueError("Saved mechanism edge order does not match frozen model")
    slice_digests = []
    with h5py.File(paths["raw"], "r") as hdf:
        dataset = hdf[group]["block0_values"]
        if tuple(dataset.shape) != expected_shape or dataset.shape[1] != node_count:
            raise ValueError("Raw shape differs from the declared data contract")
        def history_at(anchor):
            lo, hi = validate_history_window(int(anchor), int(arch["history_steps"]), start, end)
            raw = np.asarray(dataset[lo:hi, :], dtype=np.float32)
            windows.append({"start_inclusive": lo, "end_exclusive": hi})
            slice_digests.append(hashlib.sha256(raw.tobytes()).hexdigest())
            valid = np.isfinite(raw) & (raw > 0)
            x = ((np.where(valid, raw, mean[None,:]) - mean[None,:]) / scale[None,:]).T
            return torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
        for count, idx in enumerate(selected, 1):
            xp = history_at(arrays["previous_source_index"][idx])
            xc = history_at(arrays["current_source_index"][idx])
            with torch.no_grad():
                pp = components(model, xp)
                cc = components(model, xc)
                # A valid native counterfactual: current window with previous diffusion.
                cross = components(model, xc, pp[4])
                cross_other = components(model, xp, cc[4])
            mp, mc = pp[1][0].numpy(), cc[1][0].numpy()
            stored_p, stored_c = arrays["M_previous"][idx], arrays["M_current"][idx]
            replay_max = max(float(np.max(np.abs(mp - stored_p))), float(np.max(np.abs(mc - stored_c))))
            if replay_max > args.replay_atol:
                raise ValueError(f"Native state replay mismatch at pair {idx}: {replay_max}")
            operator_replay_error = max(
                relative(pp[4].numpy()[0], arrays["operator_weight_previous"][idx]),
                relative(cc[4].numpy()[0], arrays["operator_weight_current"][idx]),
            )
            if operator_replay_error > args.route_rtol:
                raise ValueError("Native operator replay differs from saved mechanism")
            wp = torch.from_numpy(arrays["operator_weight_previous"][idx]).unsqueeze(0)
            wc = torch.from_numpy(arrays["operator_weight_current"][idx]).unsqueeze(0)
            hist = torch.from_numpy(stored_p).unsqueeze(0)
            with torch.no_grad():
                omega = model.propagate(hist, wp) - model.propagate(hist, wc)
                z = omega - model.propagate(omega, wc)
            omega_error = relative(omega.numpy()[0], arrays["omega_prior"][idx])
            z_error = relative(z.numpy()[0], arrays["structural_gradient_z"][idx])
            if max(omega_error, z_error) > args.route_rtol:
                raise ValueError("Saved route fields do not reconstruct")
            delta = mc - mp
            graph_effect = mc - cross[1][0].numpy()
            history_effect = cross[1][0].numpy() - mp
            interaction = graph_effect - (cross_other[1][0].numpy() - mp)
            envelope = interval_head_envelope(stored_c, stored_p, model.head.weight.detach().numpy(), scale)
            probe, rows = local_probes(double_model, xc.double(), args.probes, args.seed + int(idx), arrays["omega_prior"][idx])
            if probe["best_fd_relative_error_max"] > 1e-5 or probe["baseline_manual_vs_forward_max_abs_error"] > 1e-10:
                raise ValueError("Differential diagnostic failed its own numerical validation")
            probe_summaries.append(probe)
            for row in rows:
                probe_rows.append({"pair_index": int(idx), **row})
            data_rows.append({
                "pair_index": int(idx), "previous_anchor": int(arrays["previous_source_index"][idx]),
                "current_anchor": int(arrays["current_source_index"][idx]), "state_replay_max_abs_error": replay_max,
                "operator_replay_relative_error": operator_replay_error,
                "route_omega_relative_error": omega_error, "route_z_relative_error": z_error,
                "observed_state_change_norm": norm(delta), "graph_effect_at_current_window_norm": norm(graph_effect),
                "history_effect_at_previous_operator_norm": norm(history_effect),
                "graph_history_interaction_norm": norm(interaction),
                "decomposition_absolute_residual": norm(delta - graph_effect - history_effect),
                "unmasked_raw_mae_head_envelope": envelope["unmasked_raw_mae_loss_displacement_upper"],
                "unknown_mask_raw_mae_head_envelope": envelope["arbitrary_nonempty_mask_raw_mae_loss_displacement_upper"],
                "canonical_coupling_max_relative_mismatch": probe["random_coupling_mismatch"]["max"],
                "canonical_null_forcing_max": probe["null_direction_canonical_forcing_max"],
                "native_null_head_response_max": probe["null_direction_native_head_response_max"],
            })
            print(f"native anchor {count}/{len(selected)}: pair={idx}, replay={replay_max:.3g}, coupling mismatch={probe['random_coupling_mismatch']['max']:.3g}", flush=True)
    write_csv(args.out_dir / "native_pairs.csv", data_rows)
    write_csv(args.out_dir / "native_response_probes.csv", probe_rows)
    access_result = {"role": "adapter_fit", "history_windows": windows,
                     "history_slice_sha256": slice_digests, "npz_arrays_read": list(ALLOWED_FIELDS),
                     "future_labels_read": False, "performance_endpoint_evaluated": False,
                     "validation_calibration_lockbox_signal_read": False,
                     "raw_entire_file_hashed": False,
                     "raw_hash_boundary": "Only authorized history slices hashed; whole HDF not read or rehashed"}
    write_json(args.out_dir / "signal_access_audit.json", access_result)
    whole_source_hash_matches = digest(args.model_script) == read_json(paths["mechanism"] / "environment.json").get("source_model_script_sha256")
    return {
        "decision": "COMPLETE_NATIVE_RESPONSE_DIAGNOSTIC",
        "evidence_source": "frozen trained model; adapter-fit histories and saved mechanism arrays only",
        "pairs": len(data_rows), "source": source,
        "whole_model_source_hash_matches_original": whole_source_hash_matches,
        "source_acceptance": "exact model-class hash plus checkpoint and graph hashes; whole-file hash is reported separately",
        "checkpoint_sha256": digest(checkpoint_path), "graph_sha256": digest(graph_path),
        "mechanism_npz_sha256": digest(paths["mechanism"] / NPZ_NAME),
        "state_replay_max_abs_error": max(r["state_replay_max_abs_error"] for r in data_rows),
        "local_response_tests": probe_summaries,
        "tested_canonical_interface_matches_all_directions": all(p["canonical_interface_matches_tested_directions"] for p in probe_summaries),
        "main_open_contract": "identify the actual evidence-to-state response; the declared interface is tested, not presumed canonical",
        "native_original_route_to_update_response_bound": "NOT_IDENTIFIED",
        "declared_last_field_global_bound": "analytic LayerNorm/GELU/linear envelope provided separately; not inferred from pointwise probes",
        "native_gradient_b_z_identity": "NOT_IDENTIFIED_FOR_A_DECLARED_NATIVE_ENERGY",
        "head_envelope_scope": "outward-rounded exact-real head on stored states; post-update, not a RouteCert gradient/response certificate or a floating-network error proof",
        "unknown_future_mask": "max envelope valid for any nonempty mask; mean envelope only for unmasked mean absolute loss",
        "transport_and_projector_scope": "original P=I, Pi=I, nu=1; no new correspondence or projector claim",
        "future_labels_read": False, "full_certificate_admitted": False,
        "nonclaims": ["no population coverage", "no new AURC/forecasting performance", "no compute savings", "no universal impossibility for alternative justified interfaces or restricted perturbation domains"],
    }


def finish(args, summary: dict) -> None:
    summary["created_utc"] = datetime.now(timezone.utc).isoformat()
    summary["environment"] = {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                              **{name: sys.modules[name].__version__ for name in ("torch", "h5py") if name in sys.modules}}
    summary["audit_config"] = {"seed": args.seed, "anchors": args.anchors, "probes": args.probes,
                               "state_replay_atol": args.replay_atol, "route_reconstruction_rtol": args.route_rtol,
                               "anchor_selection": "uniform index grid; no outcome-dependent selection"}
    summary["script_sha256"] = digest(Path(__file__))
    write_json(args.out_dir / "summary.json", summary)
    text = f"# PEMS native-response diagnostic\n\nDecision: {summary['decision']}\n\nFull RouteCert certificate admitted: {summary.get('full_certificate_admitted', False)}\n\n"
    text += "This report separates source facts, synthetic tool tests, and adapter-fit native diagnostics. A completed diagnostic is not a full-certificate PASS.\n"
    if summary.get("missing_required"):
        text += "\nMissing native inputs:\n\n" + "\n".join(f"- {p}" for p in summary["missing_required"]) + "\n"
    if "checks" in summary:
        text += "\nControlled tool checks:\n\n" + "\n".join(f"- {k}: {v}" for k,v in summary["checks"].items()) + "\n"
    if summary["decision"] == "COMPLETE_NATIVE_RESPONSE_DIAGNOSTIC":
        match = summary["tested_canonical_interface_matches_all_directions"]
        gates = [
            {"contract": "frozen_model_state_and_operator_replay", "status": "PASS_WITH_DECLARED_NUMERICAL_TOLERANCES", "meaning": "checkpoint/source and history reproduce saved adapter-fit states"},
            {"contract": "canonical_forcing_at_declared_evidence_interface", "status": "MATCHES_TESTED_DIRECTIONS_ONLY" if match else "MISMATCH_ON_TESTED_DIRECTIONS", "meaning": "not a uniform theorem and not a universal impossibility for different interfaces"},
            {"contract": "global_m_one_of_posthoc_output_fitting_quadratic", "status": "ALGEBRAICALLY_AVAILABLE_BUT_INSUFFICIENT", "meaning": "Hessian I does not supply the task-matched evidence derivative"},
            {"contract": "global_response_at_declared_last_field_interface", "status": "ANALYTIC_CONSERVATIVE_UPPER_PROVIDED", "meaning": "LayerNorm epsilon and gamma, GELU slope <2, and a Frobenius linear norm give a global bound for THIS intervention"},
            {"contract": "original_cached_route_to_native_update_response", "status": "NOT_IDENTIFIED", "meaning": "a bound for another field interface does not identify the original cached-state update response"},
            {"contract": "native_gradient_identity_b_plus_z", "status": "NOT_IDENTIFIED", "meaning": "no independently declared native inference energy is instantiated here"},
            {"contract": "linear_head_post_update_envelope", "status": "OUTWARD_ROUNDED_FOR_SAVED_STATES", "meaning": "valid exact-real head envelope; unknown future masks use the maximum, not the mean"},
            {"contract": "population_coverage_and_selective_risk", "status": "NOT_EVALUATED", "meaning": "no new targets, AURC or statistical coverage claim"},
        ]
        write_csv(args.out_dir / "contract_gates.csv", gates)
        text += "\nContract status:\n\n" + "\n".join(f"- {g['contract']}: {g['status']}" for g in gates) + "\n"
        text += "\nInterpretation: an observed forcing mismatch blocks importing the canonical response theorem at THIS field interface. It does not prove that the trained model admits no other justified certificate. The direct head envelope is post-update and cannot be advertised as pre-update RouteCert or compute saving.\n"
    (args.out_dir / "STATUS.md").write_text(text, encoding="utf-8")
    write_json(args.out_dir / "output_sha256_manifest.json", {p.name: digest(p) for p in sorted(args.out_dir.iterdir()) if p.is_file() and p.name != "output_sha256_manifest.json"})
    print(json.dumps({"decision": summary["decision"], "output": str(args.out_dir), "full_certificate_admitted": False}, indent=2), flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--mode", choices=["preflight", "self-test", "native"], default="preflight")
    p.add_argument("--model-script", type=Path)
    p.add_argument("--gate-script", type=Path)
    p.add_argument("--mechanism-root", type=Path)
    p.add_argument("--model-root", type=Path)
    p.add_argument("--data-contract-root", type=Path)
    p.add_argument("--raw-h5", type=Path)
    p.add_argument("--anchors", type=int, default=8)
    p.add_argument("--probes", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261030)
    p.add_argument("--replay-atol", type=float, default=1e-4)
    p.add_argument("--route-rtol", type=float, default=1e-4)
    args = p.parse_args()
    args.repo_root = args.repo_root.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.anchors < 1 or args.probes < 1 or args.replay_atol <= 0 or args.route_rtol <= 0:
        p.error("positive anchor/probe counts and tolerances required")
    if args.out_dir.exists():
        p.error("Output exists; choose a NEW directory. This tool never overwrites old runs.")
    args.out_dir.mkdir(parents=True)
    try:
        args.model_script = find_source(args.repo_root, args.model_script, MODEL_NAME)
        gate_path = find_source(args.repo_root, args.gate_script, GATE_NAME)
        source, cls = source_audit(args.model_script, gate_path)
        write_json(args.out_dir / "source_audit.json", source)
        paths = native_paths(args)
        missing = missing_inputs(paths)
        if args.mode == "preflight" or (args.mode == "native" and missing):
            summary = {"decision": "NATIVE_INPUTS_MISSING" if missing else "READY_FOR_NATIVE_DIAGNOSTIC",
                       "source": source, "missing_required": missing, "full_certificate_admitted": False,
                       "native_data_read": False, "future_labels_read": False}
            finish(args, summary)
            return 2 if missing and args.mode == "native" else 0
        model_class = import_torch_class(cls)
        if args.mode == "self-test":
            summary = self_test(model_class, args, source)
            finish(args, summary)
            return 0 if summary["decision"] == "PASS_TOOL_SELF_TESTS" else 2
        summary = native_audit(model_class, args, source, paths)
        finish(args, summary)
        return 0
    except Exception as exc:
        finish(args, {"decision": "DIAGNOSTIC_REFUSED_OR_ERROR", "error_type": type(exc).__name__,
                      "error": str(exc), "full_certificate_admitted": False,
                      "scope": "No full certificate asserted; consult any already-written source/access reports"})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
