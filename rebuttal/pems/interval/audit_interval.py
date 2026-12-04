#!/usr/bin/env python3
"""Full-cost, conditional exact-real native graph-body enclosure.

Not a pre-refresh speedup, a uniform PyTorch-float32 certificate, or the
canonical posterior branch. Only adapter-fit histories are read in native mode.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import math
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

BASE_SHA = "8089384482763260f265b102b3e4fe33f41ac56697bc4850ba19efd673346903"
ARITHMETIC = (
    "Finite binary64 inputs; round-to-nearest elementary +,-,*,/,sqrt; "
    "gradual underflow; each BLAS dot satisfies a gamma_(8k+32) error bound; "
    "no overflow/fast-math reassociation beyond that bound. exp/erf are NOT "
    "trusted: Taylor-series/remainder enclosures are used. This is conditional "
    "numerical certification, not formal verification of the software stack."
)
NONCLAIMS = (
    "Full-cost independent interval forward computation is performed BEFORE "
    "native replay. This is not an inexpensive pre-refresh decision or a "
    "compute-saving experiment. The target is the exact-real graph body and "
    "head conditional on realized float32 encoder/operator inputs. Uniform "
    "PyTorch float32 error, original canonical g=b+z, nonidentity transport, "
    "population coverage, actual target-dependent loss displacement, AURC "
    "and deployment benefit are not established."
)
U = np.finfo(np.float64).eps / 2
TINY = np.finfo(np.float64).tiny


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def down(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), -np.inf)


def up(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), np.inf)


def iv(lo, hi=None):
    lo = np.asarray(lo, dtype=np.float64)
    hi = lo.copy() if hi is None else np.asarray(hi, dtype=np.float64)
    lo, hi = np.broadcast_arrays(lo, hi)
    need(np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all(),
         "Invalid/nonfinite interval")
    return lo, hi


def add(a, b):
    return iv(down(a[0] + b[0]), up(a[1] + b[1]))


def neg(a):
    return -a[1], -a[0]


def sub(a, b):
    return add(a, neg(b))


def mul(a, b):
    p = np.stack(np.broadcast_arrays(a[0]*b[0], a[0]*b[1],
                                     a[1]*b[0], a[1]*b[1]))
    return iv(down(p.min(axis=0)), up(p.max(axis=0)))


def div(a, b):
    need(((b[0] > 0) | (b[1] < 0)).all(), "Division interval contains zero")
    return mul(a, iv(down(1 / b[1]), up(1 / b[0])))


def square(a):
    lo = np.where((a[0] <= 0) & (a[1] >= 0), 0.,
                  np.maximum(0., down(np.minimum(a[0]*a[0], a[1]*a[1]))))
    return iv(lo, up(np.maximum(a[0]*a[0], a[1]*a[1])))


def sqrt_iv(a):
    need((a[0] >= 0).all(), "Negative square-root interval")
    return iv(np.maximum(0., down(np.sqrt(a[0]))), up(np.sqrt(a[1])))


def midrad(a):
    mid = a[0] / 2 + a[1] / 2
    return mid, up(np.maximum(mid-a[0], a[1]-mid))


def gamma(k):
    q = float(up((8*k+32)*U))
    need(q < .01, "Dot-product error contract too broad")
    return float(up(q / float(down(1-q))))


def raw_sum_bounds(x, axis=-1, keepdims=False):
    k = x.shape[axis]
    g, pad = gamma(k), (8*k+32)*TINY
    s = x.sum(axis=axis, keepdims=keepdims)
    mass = up(up(np.abs(x).sum(axis=axis, keepdims=keepdims)+pad)/down(1-g))
    err = up(up(g*mass)+pad)
    return iv(down(s-err), up(s+err))


def isum(a, axis=-1, keepdims=False):
    lo = raw_sum_bounds(a[0], axis, keepdims)[0]
    hi = raw_sum_bounds(a[1], axis, keepdims)[1]
    return iv(lo, hi)


def mean(a, axis=-1, keepdims=False):
    return div(isum(a, axis, keepdims), iv(float(a[0].shape[axis])))


def mat(a, w):
    """Interval A times a fixed, exactly declared floating matrix W."""
    w = np.asarray(w, dtype=np.float64)
    mid, rad = midrad(a)
    k = w.shape[0]
    g, pad = gamma(k), (8*k+32)*TINY
    c = mid @ w
    mass = up(up(np.abs(mid) @ np.abs(w)+pad)/down(1-g))
    radius = up(up(rad @ np.abs(w)+pad)/down(1-g))
    err = up(up(g*mass)+pad)
    return iv(down(down(c-radius)-err), up(up(c+radius)+err))


def left(w, a):
    t = mat((a[0].T, a[1].T), np.asarray(w).T)
    return t[0].T, t[1].T


def expminus_point(x):
    """Enclose exp(-x), x>=0, without using a library exponential."""
    x = np.asarray(x, dtype=np.float64)
    need((x >= 0).all(), "Negative expminus argument")
    clipped = np.minimum(x, 128.)
    t = div(iv(clipped), iv(1024.))
    term, total = iv(np.ones_like(x)), iv(np.ones_like(x))
    for k in range(1, 25):
        term = div(mul(term, t), iv(float(k)))
        total = add(total, neg(term) if k % 2 else term)
    remainder = div(mul(term, t), iv(25.))[1]
    total = iv(np.maximum(0., down(total[0]-remainder)), up(total[1]+remainder))
    for _ in range(10):
        total = square(total)
    return iv(np.where(x > 128., 0., total[0]), total[1])


PI = iv(float(down(3.141592653589793)), float(up(3.141592653589793)))
SQRT2 = sqrt_iv(iv(2.))
TWOSQRTPI = div(iv(2.), sqrt_iv(PI))


def erf_point(x):
    """Positive series with geometric tail; Mills tail for |x|>6."""
    x = np.asarray(x, dtype=np.float64)
    z = np.abs(x)
    a = np.minimum(z, 6.)
    a2 = square(iv(a))
    term, total = iv(a), iv(a)
    for n in range(1, 160):
        term = div(mul(term, mul(iv(2.), a2)), iv(float(2*n+1)))
        total = add(total, term)
    next_term = div(mul(term, mul(iv(2.), a2)), iv(321.))
    q = div(mul(iv(2.), a2), iv(323.))
    tail = div(next_term, sub(iv(1.), q))
    series = iv(total[0], up(total[1]+tail[1]))
    e = iv(expminus_point(a2[1])[0], expminus_point(a2[0])[1])
    val = mul(mul(TWOSQRTPI, e), series)
    lo, hi = np.maximum(0., val[0]), np.minimum(1., val[1])
    z2 = square(iv(z))
    ep = expminus_point(z2[0])
    den = mul(iv(np.maximum(z, 1.)), sqrt_iv(PI))
    mills = div(ep, den)[1]
    lo = np.where(z > 6., np.maximum(0., down(1-mills)), lo)
    hi = np.where(z > 6., 1., hi)
    lo, hi = np.where(z == 0, 0., lo), np.where(z == 0, 0., hi)
    return iv(np.where(x < 0, -hi, lo), np.where(x < 0, -lo, hi))


def gelu(a):
    c, radius = midrad(a)
    z = div(iv(c), SQRT2)
    erf = iv(erf_point(z[0])[0], erf_point(z[1])[1])
    phi = div(add(iv(1.), erf), iv(2.))
    v = mul(iv(c), phi)
    # Exact GELU is globally 2-Lipschitz; no assumed monotonicity.
    err = up(2*radius)
    return iv(down(v[0]-err), up(v[1]+err))


def linear(a, layer):
    w = layer.weight.detach().cpu().numpy().astype(np.float64)
    y = mat(a, w.T)
    if layer.bias is not None:
        y = add(y, iv(layer.bias.detach().cpu().numpy().astype(np.float64)))
    return y


def layernorm(a, layer):
    c = sub(a, mean(a, -1, True))
    variance = mean(square(c), -1, True)
    v = div(c, sqrt_iv(add(variance, iv(float(layer.eps)))))
    g = layer.weight.detach().cpu().numpy().astype(np.float64)
    b = layer.bias.detach().cpu().numpy().astype(np.float64)
    return add(mul(v, iv(g)), iv(b))


def interval_body(model, embedding, operator):
    e = iv(embedding)
    a1 = add(linear(e, model.first_self), linear(left(operator, e), model.first_graph))
    h = layernorm(gelu(a1), model.first_norm)
    a2 = add(linear(h, model.second_self), linear(left(operator, h), model.second_graph))
    state = layernorm(add(h, gelu(a2)), model.second_norm)
    return dict(h1=h, state=state)


def abs_iv(a):
    lower = np.where((a[0] <= 0) & (a[1] >= 0), 0., np.minimum(np.abs(a[0]), np.abs(a[1])))
    return iv(lower, np.maximum(np.abs(a[0]), np.abs(a[1])))


def absmean(a):
    q = abs_iv(a)
    z = mean((q[0].ravel(), q[1].ravel()))
    return float(max(0., z[0])), float(z[1])


def head_delta(model, state, cache, scale):
    w = model.head.weight.detach().cpu().numpy().astype(np.float64)
    return mul(mat(sub(state, iv(cache)), w.T), iv(scale[:, None]))


def contains_zero(a):
    return bool(((a[0] <= 0) & (a[1] >= 0)).all())


def enclosure(model, ep, ec, sp, sc, cache, scale):
    # Full interval computation of old, input-only, and updated graph bodies.
    old = interval_body(model, ep, sp)
    input_only = interval_body(model, ec, sp)
    current = interval_body(model, ec, sc)
    total = head_delta(model, current["state"], cache, scale)
    offset = head_delta(model, old["state"], cache, scale)
    # Use interval differences for each part of the signed decomposition.
    w = model.head.weight.detach().cpu().numpy().astype(np.float64)
    project = lambda x: mul(mat(x, w.T), iv(scale[:, None]))
    input_part = project(sub(input_only["state"], old["state"]))
    graph_part = project(sub(current["state"], input_only["state"]))
    composed = add(add(offset, input_part), graph_part)
    need(((np.maximum(total[0], composed[0])) <= np.minimum(total[1], composed[1])).all(),
         "Signed input/graph/cache decomposition enclosures disagree")
    force0 = left(sc, iv(ec))
    force0 = sub(force0, left(sp, iv(ec)))
    hb, hc = input_only["h1"], current["h1"]
    force1 = sub(left(sc, hb), left(sp, hb))
    lhs = sub(left(sc, hc), left(sp, hb))
    rhs = add(left(sc, sub(hc, hb)), force1)
    need(contains_zero(sub(lhs, rhs)), "Layerwise route identity enclosure failed")
    lo, hi = absmean(total)
    return dict(current=current, old=old, input_only=input_only, total=total,
                lower=lo, upper=hi, unknown_mask_upper=float(abs_iv(total)[1].max()),
                offset_upper=absmean(offset)[1], input_upper=absmean(input_part)[1],
                graph_upper=absmean(graph_part)[1], route0_upper=absmean(force0)[1],
                route1_upper=absmean(force1)[1], route_identity_contains_zero=True,
                enclosure_span_max=float(up(total[1]-total[0]).max()))


def decimal_gelu(value):
    with localcontext() as c:
        c.prec = 90
        x = Decimal.from_float(float(value))
        pi = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628")
        z = abs(x) / Decimal(2).sqrt()
        term = total = z
        for n in range(1, 2000):
            term *= 2*z*z/Decimal(2*n+1)
            total += term
            if term < abs(total)*Decimal("1e-85"):
                break
        erf = 2/pi.sqrt()*(-z*z).exp()*total
        if x < 0:
            erf = -erf
        return x*(1+erf)/2


def selftest(base, cls):
    import torch
    checks = {}
    checks["binary64_and_gradual_underflow"] = bool(
        np.finfo(np.float64).eps == 2.**-52 and np.nextafter(0., 1.) > 0
        and np.finfo(np.float64).tiny/2 > 0 and 1.+U == 1. and 1.+2*U > 1.)
    xs = [-20., -9., -6., -2., -.8, -.001, 0., .01, .5, 1., 4., 9., 20.]
    for x in xs:
        a = gelu(iv(x))
        exact = decimal_gelu(x)
        checks["decimal_gelu_"+str(x)] = Decimal.from_float(float(a[0])) <= exact <= Decimal.from_float(float(a[1]))
    rng = np.random.default_rng(20261031)
    for k in range(8):
        a, w = rng.normal(size=(3, 5)), rng.normal(size=(5, 4))
        z = mat(iv(a), w)
        with localcontext() as c:
            c.prec = 90
            for i in range(3):
                for j in range(4):
                    exact = sum((Decimal.from_float(float(a[i,t]))*Decimal.from_float(float(w[t,j])) for t in range(5)), Decimal(0))
                    need(Decimal.from_float(float(z[0][i,j])) <= exact <= Decimal.from_float(float(z[1][i,j])), "Decimal dot QA failed")
        checks["decimal_dot_"+str(k)] = True
    torch.manual_seed(20261031)
    with torch.no_grad():
        for k in range(5):
            n, d = 4+k % 2, 4+k % 3
            adj = np.ones((n,n))
            model = cls(adj, 3, 2, d, 2, .2).double().eval()
            ep, ec = torch.randn(n,d,dtype=torch.float64), torch.randn(n,d,dtype=torch.float64)
            sp, sc = rng.uniform(.01,.4,(n,n)), rng.uniform(.01,.4,(n,n))
            def weights(s):
                return torch.from_numpy(s[base.array(model.edge_row),base.array(model.edge_column)]).unsqueeze(0)
            old = base.graph_body(model, ep.unsqueeze(0), weights(sp))
            cache = base.array(old["state"])[0]
            enc = enclosure(model, base.array(ep), base.array(ec), sp, sc, cache, np.ones(n))
            new = base.graph_body(model, ec.unsqueeze(0), weights(sc))
            actual = base.array(new["state"])[0]
            checks["controlled_state_"+str(k)] = bool(((enc["current"]["state"][0] <= actual) & (actual <= enc["current"]["state"][1])).all())
            checks["route_identity_"+str(k)] = enc["route_identity_contains_zero"]
    need(all(checks.values()), "Interval QA failed: "+str([k for k,v in checks.items() if not v]))
    return dict(scope="controlled software tests, NOT trained PEMS evidence", checks=checks, passed=True)


def native(args, base, cls, out):
    import torch
    import h5py
    root = args.repo_root
    mr, dr, er = [root/"results"/name for name in (
        "pems_bay_dynamic_graph_memory_v1", "pems_bay_frozen_data_contract_v1", "pems_bay_routecert_mechanism_gate_v1")]
    raw_path = root/"data/traffic_real/pems_bay_routecert_v1/raw/pems_bay.h5"
    for p in (mr,dr,er,raw_path): base.safe_path(p)
    read = lambda p: json.loads(Path(p).read_text())
    mm, dm, em = [read(p/"summary.json") for p in (mr,dr,er)]
    need(not any(m.get("synthetic_fixture") for m in (mm,dm,em)), "Synthetic metadata refused")
    need(mm.get("decision")=="FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY", "Wrong model contract")
    need(dm.get("decision")=="FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT", "Wrong data contract")
    ac = em["signal_access"]
    need(ac.get("role")=="adapter_fit" and all(ac.get(k) is False for k in (
        "lockbox_signal_read","adapter_validation_signal_read","adapter_calibration_signal_read",
        "future_forecasting_target_constructed","performance_endpoint_evaluated")), "Source access refused")
    need(em.get("geometry")=="Pi=I and nu=1 for the mechanism gate", "Unexpected source geometry")
    need(sha(args.model_script)==read(er/"environment.json")["source_model_script_sha256"], "Source-model mismatch")
    cp, gp, npz = mr/base.CHECKPOINT, dr/"graph_contract.npz", er/base.MECHANISM
    need(sha(cp)==mm["checkpoint_sha256"] and sha(gp)==mm["graph_contract_sha256"], "Model/graph hash mismatch")
    need(sha(npz)==read(er/"output_sha256_manifest.json")[base.MECHANISM], "Mechanism hash mismatch")
    ck = torch.load(cp, map_location="cpu", weights_only=True)
    need(not ck.get("synthetic_fixture",False), "Synthetic checkpoint refused")
    need(ck["graph_contract_sha256"]==sha(gp), "Checkpoint graph provenance mismatch")
    with np.load(gp,allow_pickle=False) as f: adj=np.asarray(f["adjacency"])
    ar=ck["architecture"]
    m32=cls(adj,int(ar["history_steps"]),int(ar["prediction_horizon_steps"]),int(ar["hidden_dim"]),int(ar["attention_dim"]),float(ar["edge_floor"]))
    m32.load_state_dict(ck["state_dict"],strict=True); m32.eval()
    model=copy.deepcopy(m32).double()
    mu, scale=base.array(ck["sensor_mean"]),base.array(ck["sensor_scale"])
    need(np.isfinite(mu).all() and np.isfinite(scale).all() and (scale>0).all(), "Invalid normalization")
    scale64=scale.astype(np.float64)
    role=[r for r in dm["split_contract"] if r["role"]=="adapter_fit"]
    need(len(role)==1,"Missing unique adapter_fit role")
    start,end=int(role[0]["nominal_index_start_inclusive"]),int(role[0]["usable_source_index_end_exclusive"])
    windows,fields,rows,plans=[],[],[],[]
    def access():
        dump(out/"signal_access_audit.json",dict(role="adapter_fit",history_windows=windows,npz_arrays_read=sorted(set(fields)),
             future_labels_read=False,validation_calibration_lockbox_signal_read=False,performance_endpoint_evaluated=False))
    with np.load(npz,allow_pickle=False) as archive,h5py.File(raw_path,"r") as hdf,torch.no_grad():
        def arr(key):
            allowed={"previous_source_index","current_source_index","edge_row","edge_column","M_previous","operator_weight_previous","M_current","operator_weight_current"}
            need(key in allowed,"Unapproved NPZ field")
            if key in {"M_current","operator_weight_current"}:
                need((out/"all_interval_bounds_before_native_replay.json").is_file(),"Current state read before interval bounds frozen")
            fields.append(key);access()
            a=np.asarray(archive[key]);need(np.isfinite(a).all(),"Nonfinite NPZ field");return a
        previous,current=arr("previous_source_index"),arr("current_source_index")
        need(previous.ndim==current.ndim==1 and previous.shape==current.shape and len(current)>0 and np.all(current>previous),"Invalid pairs")
        erow,ecol=arr("edge_row"),arr("edge_column")
        need(np.array_equal(erow,base.array(m32.edge_row)) and np.array_equal(ecol,base.array(m32.edge_column)),"Edge order mismatch")
        need(len(np.unique(erow*len(adj)+ecol))==len(erow),"Duplicate edges unsupported")
        caches,oldweights=arr("M_previous"),arr("operator_weight_previous")
        selected=np.unique(np.linspace(0,len(current)-1,min(args.anchors,len(current)),dtype=int))
        dataset=hdf[str(dm["hdf_inventory"]["hdf_group"]).strip("/")]["block0_values"]
        need(tuple(dataset.shape)==tuple(dm["hdf_inventory"]["value_shape"]),"Raw shape mismatch")
        def history(anchor):
            hi=int(anchor);lo=hi-int(ar["history_steps"])
            need(start<=lo<hi<=end,"History leaves adapter_fit")
            raw=np.asarray(dataset[lo:hi,:],dtype=np.float32)
            windows.append(dict(start_inclusive=lo,end_exclusive=hi,sha256=hashlib.sha256(raw.tobytes()).hexdigest()));access()
            good=np.isfinite(raw)&(raw>0)
            x=((np.where(good,raw,mu[None,:])-mu[None,:])/scale[None,:]).T.copy()
            return torch.from_numpy(x).unsqueeze(0)
        for pos,index in enumerate(selected,1):
            xp,xc=history(previous[index]),history(current[index])
            t=time.perf_counter();ep32,ec32=m32.temporal(xp),m32.temporal(xc)
            wp32,wc32=m32.operator_weights(ep32),m32.operator_weights(ec32)
            upstream_seconds=time.perf_counter()-t
            old32=base.graph_body(m32,ep32,wp32)
            cache=np.asarray(caches[index],dtype=np.float64)
            need(cache.shape==tuple(old32["state"].shape[1:]),"Cache shape mismatch")
            need(float((old32["state"].double()-torch.from_numpy(cache).unsqueeze(0)).abs().max())<=args.replay_atol,"Old cache replay mismatch")
            need(np.allclose(base.array(wp32)[0],oldweights[index],atol=1e-7,rtol=1e-4),"Old operator mismatch")
            ep,ec,wp,wc=ep32.double(),ec32.double(),wp32.double(),wc32.double()
            old=base.graph_body(model,ep,wp)
            t=time.perf_counter()
            legacy=base.pre_refresh_bound(model,old,ep,ec,wp,wc,torch.from_numpy(cache).unsqueeze(0),torch.from_numpy(scale64))
            legacy_seconds=time.perf_counter()-t
            sp,sc=np.zeros_like(adj,dtype=np.float64),np.zeros_like(adj,dtype=np.float64)
            sp[erow,ecol],sc[erow,ecol]=base.array(wp)[0],base.array(wc)[0]
            t=time.perf_counter()
            enc=enclosure(model,base.array(ep)[0],base.array(ec)[0],sp,sc,cache,scale64)
            interval_seconds=time.perf_counter()-t
            file=out/f"pair_{int(index):05d}_interval_before_native_replay.npz"
            with file.open("xb") as f:
                np.savez_compressed(f,prediction_delta_lower=enc["total"][0],prediction_delta_upper=enc["total"][1],
                    current_state_lower=enc["current"]["state"][0],current_state_upper=enc["current"]["state"][1])
            frozen=dict(pair_index=int(index),conditional_exact_real_unmasked_mae_loss_displacement_upper=enc["upper"],
                unknown_common_mask_mae_loss_displacement_upper=enc["unknown_mask_upper"],
                prediction_change_mean_lower=enc["lower"],interval_enclosure_span_max=enc["enclosure_span_max"],
                full_cost_current_graph_body_interval_computed=True,current_saved_state_read=False,
                native_current_forward_replayed=False,interval_seconds=interval_seconds,npz_sha256=sha(file))
            jf=file.with_suffix(".json");dump(jf,frozen)
            plans.append((int(index),xc,ec32,wc32,cache,enc,legacy,upstream_seconds,legacy_seconds,interval_seconds,jf,sha(jf)))
            print(f"interval frozen {pos}/{len(selected)}: pair={index}, upper={enc['upper']:.8g}, legacy={legacy['local']['unmasked_mae']:.8g}; full-cost interval work disclosed",flush=True)
        dump(out/"all_interval_bounds_before_native_replay.json",dict(records={p[-2].name:p[-1] for p in plans},
             independent_interval_current_graph_body_already_computed=True,native_current_forward_replayed=False,
             external_preregistration=False))
        saved_current,saved_wc=arr("M_current"),arr("operator_weight_current")
        for index,xc,ec32,wc32,cache,enc,legacy,upsecs,lsecs,isecs,jf,jsha in plans:
            t=time.perf_counter();prediction32,state32,embedding32,operator32=m32(xc,return_mechanism=True)
            native_seconds=time.perf_counter()-t
            need(float((state32[0]-torch.as_tensor(saved_current[index])).abs().max())<=args.replay_atol,"Current saved-state replay mismatch")
            need(torch.equal(embedding32,ec32),"Encoder input changed")
            ow=operator32[0,m32.edge_row,m32.edge_column]
            need(torch.equal(ow,wc32[0]) and np.allclose(base.array(ow),saved_wc[index],atol=1e-7,rtol=1e-4),"Current operator mismatch")
            # Native32 is a diagnostic, not assumed enclosed by the exact-real target.
            ns=base.array(state32)[0].astype(np.float64)
            nhead=head_delta(model,iv(ns),cache,scale64)
            native_change=(nhead[0]+nhead[1])/2
            strict_native32=bool(((enc["total"][0]<=nhead[0])&(nhead[1]<=enc["total"][1])).all())
            post_difference=abs_iv(sub(nhead,enc["total"]))[1]
            native_gap=float(np.maximum(np.maximum(enc["total"][0]-nhead[1],nhead[0]-enc["total"][1]),0).max())
            row=dict(pair_index=index,interval_mae_loss_upper=enc["upper"],unknown_mask_mae_loss_upper=enc["unknown_mask_upper"],
                prediction_change_mean_lower=enc["lower"],interval_upper_over_prediction_change_lower=(enc["upper"]/enc["lower"] if enc["lower"]>1e-12 else None),
                legacy_numeric_mae_upper=legacy["local"]["unmasked_mae"],interval_over_legacy=(enc["upper"]/legacy["local"]["unmasked_mae"] if legacy["local"]["unmasked_mae"]>0 else None),
                interval_span_max=enc["enclosure_span_max"],cache_offset_mae_upper=enc["offset_upper"],input_only_mae_upper=enc["input_upper"],
                graph_only_mae_upper=enc["graph_upper"],layer_route_identity_contains_zero=enc["route_identity_contains_zero"],
                upstream_seconds=upsecs,legacy_seconds=lsecs,interval_seconds=isecs,native_forward_seconds=native_seconds,
                native32_state_exact_head_prediction_change_mae=float(np.abs(native_change).mean()),
                native32_head_fully_inside_exact_real_interval=strict_native32,native32_exact_real_interval_gap_max=native_gap,
                post_replay_native32_head_deviation_upper_mean=float(mean(iv(post_difference.ravel()))[1]),
                frozen_json_sha256=jsha)
            need(sha(jf)==jsha,"Frozen bound record modified")
            rows.append(row)
            with (out/"pairs.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            print(f"replay pair={index}: exact-real upper={enc['upper']:.8g}; native32 head gap={native_gap:.3g}; interval cost={isecs:.3f}s",flush=True)
    access()
    def summarize(key):
        values=[r[key] for r in rows if r[key] is not None]
        return base.stats(values) if values else None
    return dict(decision="COMPLETE_CONDITIONAL_EXACT_REAL_NATIVE_INTERVAL_AUDIT",pairs=len(rows),
        conditional_exact_real_loss_displacement_envelope_constructed=True,
        interval_mae_loss_upper=summarize("interval_mae_loss_upper"),interval_over_legacy_numeric=summarize("interval_over_legacy"),
        enclosure_upper_over_prediction_change_lower=summarize("interval_upper_over_prediction_change_lower"),
        interval_seconds=summarize("interval_seconds"),native_forward_seconds=summarize("native_forward_seconds"),
        native32_strictly_enclosed_pairs=sum(r["native32_head_fully_inside_exact_real_interval"] for r in rows),
        native32_gap_max=max(r["native32_exact_real_interval_gap_max"] for r in rows),
        all_layer_route_identity_enclosures_hold=all(r["layer_route_identity_contains_zero"] for r in rows),
        source_model_sha256=sha(args.model_script),checkpoint_sha256=sha(cp),mechanism_sha256=sha(npz),
        upstream_encoder_operator_scope="Realized float32 outputs treated as fixed exact inputs; upstream arithmetic not enclosed",
        loss_scope="For any common target: unmasked mean absolute loss difference <= mean coordinate envelope; unknown nonempty common mask uses coordinate maximum",
        native32_uniform_error_certified=False,original_canonical_forcing_identified=False,
        full_original_routecert_certificate_admitted=False,actual_loss_displacement_measured=False,
        future_labels_read=False,population_coverage_evaluated=False,compute_savings_claimed=False,
        inexpensive_pre_refresh_gate_established=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root",type=Path,required=True)
    p.add_argument("--base-script",type=Path,required=True)
    p.add_argument("--model-script",type=Path)
    p.add_argument("--anchors",type=int,default=8)
    p.add_argument("--replay-atol",type=float,default=1e-4)
    p.add_argument("--self-test-only",action="store_true")
    args=p.parse_args();args.repo_root=args.repo_root.resolve()
    need(args.anchors>0 and math.isfinite(args.replay_atol) and args.replay_atol>0,"Invalid settings")
    need(args.base_script.is_file() and sha(args.base_script)==BASE_SHA,"Missing/changed original v2 script; do not bypass")
    spec=importlib.util.spec_from_file_location("checked_native_v2",args.base_script)
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    if args.model_script is None:
        candidates=[args.repo_root/"scripts"/base.MODEL_FILE,args.repo_root/"implementation"/base.MODEL_FILE]
        args.model_script=next((f for f in candidates if f.is_file()),candidates[0])
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
    out=args.repo_root/"results"/("pems_native_interval_v4_"+stamp)
    out.mkdir(parents=True,exist_ok=False)
    print("Output: "+str(out),flush=True)
    try:
        np.seterr(over="raise",invalid="raise",divide="raise",under="ignore")
        import torch
        torch.set_num_threads(1)
        cls=base.source_class(args.model_script)
        qa=selftest(base,cls);dump(out/"controlled_qa.json",qa)
        print(f"Interval tool checks: {len(qa['checks'])}/{len(qa['checks'])}",flush=True)
        result=dict(decision="PASS_CONTROLLED_INTERVAL_TOOL_QA") if args.self_test_only else native(args,base,cls,out)
        result.update(created_utc=datetime.now(timezone.utc).isoformat(),script_sha256=sha(__file__),base_sha256=BASE_SHA,
            arithmetic_contract=ARITHMETIC,nonclaims=NONCLAIMS,environment=dict(python=sys.version,numpy=np.__version__,torch=torch.__version__))
        dump(out/"summary.json",result)
        (out/"STATUS.md").write_text("# Conditional native interval audit\n\nDecision: "+result["decision"]+"\n\n"+NONCLAIMS+"\n\nArithmetic contract: "+ARITHMETIC+"\n")
        dump(out/"output_sha256_manifest.json",{f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file() and f.name!="output_sha256_manifest.json"})
        print(json.dumps(result,indent=2),flush=True)
        if (out/"pairs.csv").is_file():
            print("\n========== pairs.csv ==========\n"+(out/"pairs.csv").read_text(),flush=True)
        print("Read: "+str(out/"STATUS.md"),flush=True)
        return 0
    except Exception as exc:
        traceback.print_exc()
        dump(out/"summary.json",dict(decision="INTERVAL_AUDIT_REFUSED_OR_ERROR",error_type=type(exc).__name__,error=str(exc),full_original_routecert_certificate_admitted=False))
        print("Stopped; read "+str(out/"summary.json"),flush=True)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
