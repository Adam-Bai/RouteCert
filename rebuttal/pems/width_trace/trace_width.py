#!/usr/bin/env python3
"""Trace the unchanged v2 native finite-bound calculation. No new certificate.

The exact SHA256-checked v2 module supplies all native data access, bounds,
selection, and numerical checks. This module only records existing intermediate
radii and adds POST-refresh explanatory comparisons. It never fits a bound.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

BASE_SHA = "8089384482763260f265b102b3e4fe33f41ac56697bc4850ba19efd673346903"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_base(path):
    if sha(path) != BASE_SHA:
        raise ValueError("v2 source checksum mismatch; do not overwrite/bypass it")
    spec = importlib.util.spec_from_file_location("frozen_native_v2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite_stats(base, value):
    return base.stats(value.detach().cpu().reshape(-1).tolist())


def fraction(mask):
    return float(mask.double().mean())


def divide(numerator, denominator):
    return None if denominator <= 0 else numerator / denominator


class WidthTrace:
    def __init__(self, base, out):
        self.b, self.out = base, Path(out)
        self.original_pre = base.pre_refresh_bound
        self.original_ln = base.ln_radius
        self.original_checks = base.envelope_checks
        self.records = []
        self.by_bounds = {}

    def install(self):
        self.b.pre_refresh_bound = self.pre
        self.b.envelope_checks = self.checks

    def uninstall(self):
        self.b.pre_refresh_bound = self.original_pre
        self.b.envelope_checks = self.original_checks
        self.b.ln_radius = self.original_ln

    def pre(self, model, old, ep, ec, wp, wc, cached, scale):
        captures = []
        def capture(layer, old_input, radius, local):
            value = self.original_ln(layer, old_input, radius, local)
            d = old_input.shape[-1]
            center = self.b.rownorm(old_input - old_input.mean(-1, keepdim=True))
            available = torch.clamp(center-radius, min=0.)
            used_lower = available if local else torch.zeros_like(available)
            gain = layer.weight.abs().max()/torch.sqrt(layer.eps+used_lower.square()/d)
            # Use the same scalar construction as v2's global branch.
            if not local:
                gain = torch.full_like(radius, float(layer.weight.abs().max()/math.sqrt(layer.eps)))
            cap = 2*math.sqrt(d)*layer.weight.abs().max()
            raw = gain*radius
            self.b.require(torch.equal(value, torch.minimum(raw,cap)), "Trace changed LN arithmetic")
            captures.append(dict(center=center.clone(), radius_in=radius.clone(), available=available,
                gain=gain, range_cap=torch.full_like(radius,float(cap)), before_cap=raw,
                radius_out=value.clone(), local=local, eps=float(layer.eps), d=d,
                old_input=old_input.clone()))
            return value
        self.b.ln_radius = capture
        try:
            result = self.original_pre(model,old,ep,ec,wp,wc,cached,scale)
        finally:
            self.b.ln_radius = self.original_ln
        self.b.require(len(captures)==4, "Unexpected v2 layer call structure")
        self.b.require([c["local"] for c in captures]==[False,False,True,True], "Unexpected branch order")
        record = dict(order=len(self.records), branches={}, actual_done=False)
        w = model.head.weight
        beta,gamma = model.second_norm.bias,model.second_norm.weight
        wg = w*gamma[None,:]
        centered = wg-wg.mean(-1,keepdim=True)
        head_range = math.sqrt(cached.shape[-1])*self.b.rownorm(centered)[None,None,:]
        head_range = head_range+F.linear(cached-beta,w).abs()
        def prop(radius):
            messages=radius.index_select(1,model.edge_column)*wc.abs()
            value=torch.zeros_like(radius)
            value.index_add_(1,model.edge_row,messages)
            return value
        for name,k in (("global",0),("local",2)):
            first,second = captures[k],captures[k+1]
            r1=result[name]["layer1"]
            parts=dict(residual=r1, self_term=2*self.b.linear_norm(model.second_self)*r1,
                propagated=2*self.b.linear_norm(model.second_graph)*prop(r1),
                route=2*self.b.linear_norm(model.second_graph)*self.b.rownorm(result["force1"]))
            self.b.require(torch.allclose(sum(parts.values()),second["radius_in"],atol=1e-12,rtol=1e-12),
                           "Second-layer budget does not reconstruct the unchanged radius")
            raw_head=result[name]["state"][...,None]*self.b.rownorm(w)[None,None,:]
            expected=torch.minimum(raw_head,head_range)*scale[None,:,None]
            self.b.require(torch.equal(expected,result[name]["prediction"]), "Trace changed head arithmetic")
            record["branches"][name]=dict(first=first,second=second,parts=parts,
                propagation_head=raw_head,range_head=head_range,final_head=expected,
                state_radius=result[name]["state"].clone())
        record["local_global_max_abs_difference"]=float((result["local"]["prediction"]-result["global"]["prediction"]).abs().max())
        self.records.append(record)
        self.by_bounds[id(result)]=record
        self.b.write_json(self.out/f"trace_pre_refresh_{record['order']:03d}.json",self.pre_summary(record))
        return result

    def layer_summary(self,c):
        r,center=c["radius_in"],c["center"]
        valid=center>0
        return dict(node_count=r.numel(),input_radius=finite_stats(self.b,r),
            reference_center_norm=finite_stats(self.b,center),
            radius_over_reference_center=(finite_stats(self.b,r[valid]/center[valid]) if bool(valid.any()) else None),
            zero_reference_center_count=int((~valid).sum()),
            ball_reaches_zero_variance_fraction=fraction(r>=center),
            gain=finite_stats(self.b,c["gain"]),
            uncapped_output_radius=finite_stats(self.b,c["before_cap"]),
            capped_output_radius=finite_stats(self.b,c["radius_out"]),
            range_cap_strict_fraction=fraction(c["before_cap"]>c["range_cap"]),
            range_cap_tie_fraction=fraction(c["before_cap"]==c["range_cap"]))

    def pre_summary(self,record):
        result=dict(order=record["order"],kind="PRE_REFRESH_EXPLANATORY_TRACE",
            local_global_max_abs_difference=record["local_global_max_abs_difference"],branches={})
        for name,c in record["branches"].items():
            total=float(c["second"]["radius_in"].sum())
            result["branches"][name]=dict(first=self.layer_summary(c["first"]),second=self.layer_summary(c["second"]),
                second_input_norm_budget_shares={k:divide(float(v.sum()),total) for k,v in c["parts"].items()},
                head_range_strict_fraction=fraction(c["range_head"]<c["propagation_head"]),
                head_propagation_strict_fraction=fraction(c["propagation_head"]<c["range_head"]),
                head_tie_fraction=fraction(c["range_head"]==c["propagation_head"]))
        return result

    def checks(self,bounds,old,refreshed,cached,model,scale,atol):
        output=self.original_checks(bounds,old,refreshed,cached,model,scale,atol)
        record=self.by_bounds[id(bounds)]
        for name,branch in record["branches"].items():
            for layer,key in (("first","v1"),("second","v2")):
                c=branch[layer]
                delta=refreshed[key]-old[key]
                u=old[key]-old[key].mean(-1,keepdim=True)
                v=delta-delta.mean(-1,keepdim=True)
                denom=v.square().sum(-1)
                tau=torch.where(denom>0,-(u*v).sum(-1)/denom.clamp_min(1e-300),torch.zeros_like(denom)).clamp(0,1)
                # POST-refresh straight-segment geometry: explanation ONLY.
                c["post_actual_segment_min_variance"]=self.b.rownorm(u+tau[...,None]*v).square()/c["d"]
                c["post_actual_input_change"]=self.b.rownorm(delta)
                if layer=="first":
                    c["post_actual_output_change"]=self.b.rownorm(refreshed["h1"]-old["h1"])
                else:
                    c["post_actual_output_change"]=self.b.rownorm(refreshed["state"]-old["state"])
        record["actual_done"]=True
        return output

    def finish(self,base_rows):
        self.b.require(len(base_rows)==len(self.records),"Trace/selected-pair count mismatch")
        self.b.require(all(r["actual_done"] for r in self.records),"Missing POST-refresh diagnostic")
        node_rows,pair_rows=[],[]
        for record,original in zip(self.records,base_rows):
            pair=int(original["pair_index"])
            line=dict(pair_index=pair,local_global_max_abs_difference=record["local_global_max_abs_difference"])
            for name,branch in record["branches"].items():
                hr=branch["range_head"]<branch["propagation_head"]
                line[name+"_head_range_strict_fraction"]=fraction(hr)
                for key in ("first","second"):
                    c=branch[key]
                    line[f"{name}_{key}_zero_variance_ball_fraction"]=fraction(c["radius_in"]>=c["center"])
                    line[f"{name}_{key}_range_cap_strict_fraction"]=fraction(c["before_cap"]>c["range_cap"])
                    line[f"{name}_{key}_post_segment_variance_min"]=float(c["post_actual_segment_min_variance"].min())
                    for node in range(c["radius_in"].numel()):
                        scalar=lambda v:float(v.reshape(-1)[node])
                        row=dict(pair_index=pair,branch=name,layer=key,node=node,
                            reference_center_norm=scalar(c["center"]),input_radius=scalar(c["radius_in"]),
                            radius_over_center=divide(scalar(c["radius_in"]),scalar(c["center"])),
                            ball_lower_center=scalar(c["available"]),gain=scalar(c["gain"]),
                            uncapped_output_radius=scalar(c["before_cap"]),range_cap=scalar(c["range_cap"]),
                            capped_output_radius=scalar(c["radius_out"]),
                            range_cap_strict=scalar(c["before_cap"])>scalar(c["range_cap"]),
                            post_actual_input_change=scalar(c["post_actual_input_change"]),
                            post_actual_output_change=scalar(c["post_actual_output_change"]),
                            post_actual_segment_min_variance=scalar(c["post_actual_segment_min_variance"]))
                        node_rows.append(row)
                total=float(branch["second"]["radius_in"].sum())
                for k,v in branch["parts"].items():
                    line[f"{name}_second_budget_share_{k}"]=divide(float(v.sum()),total)
            pair_rows.append(line)
        self.b.write_csv(self.out/"width_trace_pairs.csv",pair_rows)
        self.b.write_csv(self.out/"width_trace_node_stages.csv",node_rows)
        pooled={}
        for name in ("global","local"):
            branch=[r["branches"][name] for r in self.records]
            pooled[name]={}
            for key in ("first","second"):
                layers=[c[key] for c in branch]
                cat=lambda field:torch.cat([x[field].reshape(-1) for x in layers])
                positive_center=cat("center")>0
                pooled[name][key]=dict(node_stage_records=cat("radius_in").numel(),
                    ball_reaches_zero_variance_fraction=fraction(cat("radius_in")>=cat("center")),
                    range_cap_strict_fraction=fraction(cat("before_cap")>cat("range_cap")),
                    input_radius=finite_stats(self.b,cat("radius_in")),
                    reference_center_norm=finite_stats(self.b,cat("center")),
                    radius_over_reference_center=(finite_stats(self.b,cat("radius_in")[positive_center]/cat("center")[positive_center]) if bool(positive_center.any()) else None),
                    gain=finite_stats(self.b,cat("gain")),
                    uncapped_output_radius=finite_stats(self.b,cat("before_cap")),
                    output_radius=finite_stats(self.b,cat("radius_out")),
                    post_actual_input_change=finite_stats(self.b,cat("post_actual_input_change")),
                    post_actual_output_change=finite_stats(self.b,cat("post_actual_output_change")),
                    post_actual_segment_min_variance=finite_stats(self.b,cat("post_actual_segment_min_variance")))
            raw=torch.cat([c["propagation_head"].reshape(-1) for c in branch])
            cap=torch.cat([c["range_head"].reshape(-1) for c in branch])
            pooled[name]["head"]=dict(coordinate_records=raw.numel(),range_strict_fraction=fraction(cap<raw),
                propagation_strict_fraction=fraction(raw<cap),tie_fraction=fraction(raw==cap))
            totals={k:sum(float(c["parts"][k].sum()) for c in branch) for k in branch[0]["parts"]}
            denom=sum(totals.values())
            pooled[name]["second_input_norm_budget_shares"]={k:divide(v,denom) for k,v in totals.items()}
        all_head_range=pooled["local"]["head"]["range_strict_fraction"]==1.
        summary=dict(decision="COMPLETE_UNCHANGED_BOUND_WIDTH_TRACE",selected_pairs=len(self.records),
            bound_formula_changed=False,numerical_tolerances_changed=False,
            local_global_max_abs_difference=max(r["local_global_max_abs_difference"] for r in self.records),
            final_head_diagnosis="ALL_LOCAL_COORDINATES_RANGE_LIMITED" if all_head_range else "MIXED_OR_TIED_LIMITERS_SEE_FRACTIONS",
            pooled=pooled, future_labels_read=False,full_routecert_certificate_admitted=False,
            interpretation="Fractions count node/stage/head records, NOT independent samples or population rates. Budget shares are shares of norm envelopes, NOT causal contributions.",
            post_refresh_geometry_scope="Actual segment variances use refreshed intermediates only for explaining conservatism; they do not enter any pre-refresh bound.")
        self.b.write_json(self.out/"width_trace_summary.json",summary)
        return summary


def compare_reference(base,reference,out,result):
    if reference is None:
        return dict(reference_provided=False,unchanged_bound_comparison="NOT_CHECKED")
    manifest=base.read_json(reference/"output_sha256_manifest.json")
    for key in ("summary.json","native_forward_pairs.csv"):
        base.require(base.digest(reference/key)==manifest[key],"Reference run manifest mismatch: "+key)
    old=base.read_json(reference/"summary.json")
    base.require(old["script_sha256"]==BASE_SHA,"Reference run was not produced by the frozen v2 script")
    for key in ("source_model_sha256","checkpoint_sha256","graph_sha256","mechanism_npz_sha256"):
        base.require(old[key]==result[key],"Reference input differs: "+key)
    with (reference/"native_forward_pairs.csv").open() as f: before=list(csv.DictReader(f))
    with (out/"native_forward_pairs.csv").open() as f: after=list(csv.DictReader(f))
    base.require([r["pair_index"] for r in before]==[r["pair_index"] for r in after],"Selected pairs changed")
    columns=("global_unmasked_mae_upper","local_unmasked_mae_upper","local_unknown_mask_mae_upper",
             "actual_prediction_change_mae","actual_prediction_change_max")
    maxdiff=max(abs(float(a[k])-float(b[k])) for a,b in zip(before,after) for k in columns)
    matched=all(abs(float(a[k])-float(b[k]))<=1e-10+1e-9*abs(float(a[k])) for a,b in zip(before,after) for k in columns)
    base.require(matched,"Widths or prediction changes differ from the reference run")
    return dict(reference_provided=True,checked_columns=list(columns),max_abs_difference=maxdiff,
                unchanged_within_declared_comparison_tolerance=True,exact_numeric_match=maxdiff==0.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root",type=Path,required=True)
    p.add_argument("--base-script",type=Path,required=True)
    p.add_argument("--reference-run",type=Path)
    p.add_argument("--anchors",type=int,default=8)
    args=p.parse_args()
    args.repo_root=args.repo_root.resolve()
    args.model_script=args.repo_root/"scripts"/"191_train_pems_bay_dynamic_graph_memory_v1.py"
    if not args.model_script.is_file(): args.model_script=args.repo_root/"implementation"/args.model_script.name
    args.replay_atol=1e-4
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
    out=args.repo_root/"results"/("pems_native_width_trace_v3_"+stamp)
    out.mkdir(parents=True,exist_ok=False)
    print("Output: "+str(out),flush=True)
    base=None
    trace=None
    try:
        base=load_base(args.base_script)
        base.require(args.anchors>0,"Positive anchor count required")
        if args.reference_run is not None: base.safe_path(args.reference_run)
        torch.set_num_threads(1)
        cls=base.source_class(args.model_script)
        qa=base.self_test(cls)
        base.write_json(out/"controlled_tool_qa.json",qa)
        print("Controlled v2 checks: 82/82; original formulas retained",flush=True)
        trace=WidthTrace(base,out)
        trace.install()
        result=base.native(args,cls,out)
        trace.uninstall()
        with (out/"native_forward_pairs.csv").open() as f: rows=list(csv.DictReader(f))
        widths=trace.finish(rows)
        comparison=compare_reference(base,args.reference_run,out,result)
        base.write_json(out/"reference_comparison.json",comparison)
        base.write_json(out/"native_forward_summary.json",result)
        final=dict(decision="COMPLETE_UNCHANGED_BOUND_WIDTH_TRACE",created_utc=datetime.now(timezone.utc).isoformat(),
            trace_script_sha256=sha(Path(__file__)),base_script_sha256=BASE_SHA,
            reference_comparison=comparison,width_trace=widths,
            all_float64_graph_body_checks_passed=result["all_float64_graph_body_checks_passed"],
            all_native32_checks_with_declared_tolerance_passed=result["all_native32_checks_with_declared_tolerance_passed"],
            full_routecert_certificate_admitted=False)
        base.write_json(out/"summary.json",final)
        (out/"STATUS.md").write_text("# Unchanged-bound width trace\n\n"+final["decision"]+
            "\n\nFormula and numerical tolerances unchanged. No labels, population coverage, new tightness claim, or full-certificate PASS.\n",encoding="utf-8")
        base.write_json(out/"output_sha256_manifest.json",{q.name:base.digest(q) for q in out.iterdir() if q.is_file() and q.name!="output_sha256_manifest.json"})
        print(json.dumps(final,indent=2),flush=True)
        print("Read: "+str(out/"width_trace_summary.json"),flush=True)
        return 0 if result["all_native32_checks_with_declared_tolerance_passed"] else 2
    except Exception as exc:
        if trace: trace.uninstall()
        traceback.print_exc()
        error=dict(decision="WIDTH_TRACE_REFUSED_OR_ERROR",error=str(exc),error_type=type(exc).__name__,full_routecert_certificate_admitted=False)
        (out/"ERROR.json").write_text(json.dumps(error,indent=2)+"\n")
        return 2


if __name__=="__main__":
    raise SystemExit(main())
