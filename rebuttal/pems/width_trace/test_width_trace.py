#!/usr/bin/env python3
"""Synthetic QA for the tracing module; no trained PEMS data read."""
from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import trace_width as trace

BASE=CLASS=SOURCE=V2TEST=LEGACY=None


class WidthTests(unittest.TestCase):
    def test_bitwise_identical_pre_refresh_bounds(self):
        torch.manual_seed(317)
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            reporter=trace.WidthTrace(BASE,Path(folder))
            for case in range(12):
                n,d=5+case%3,4+case%4
                adj=BASE.np.eye(n)+BASE.np.roll(BASE.np.eye(n),1,0)+BASE.np.roll(BASE.np.eye(n),-1,0)
                model=CLASS(adj,4,3,d,3,.2).double().eval()
                xp=torch.randn(1,n,4,dtype=torch.float64)
                xc=xp if case==0 else xp+.3*torch.randn_like(xp)
                ep,ec=model.temporal(xp),model.temporal(xc)
                wp,wc=model.operator_weights(ep),model.operator_weights(ec)
                old=BASE.graph_body(model,ep,wp)
                cached=old["state"].clone()
                scale=torch.ones(n,dtype=torch.float64)
                expected=BASE.pre_refresh_bound(model,old,ep,ec,wp,wc,cached,scale)
                got=reporter.pre(model,old,ep,ec,wp,wc,cached,scale)
                for branch in ("global","local"):
                    for name in ("layer1","state","prediction"):
                        self.assertTrue(torch.equal(got[branch][name],expected[branch][name]))
                new=BASE.graph_body(model,ec,wc)
                reporter.checks(got,old,new,cached,model,scale,1e-9)
            summary=reporter.finish([{"pair_index":str(i)} for i in range(12)])
            self.assertFalse(summary["bound_formula_changed"])
            self.assertEqual(summary["selected_pairs"],12)
            self.assertTrue((Path(folder)/"width_trace_node_stages.csv").is_file())
            for branch in summary["pooled"].values():
                head=branch["head"]
                self.assertAlmostEqual(head["range_strict_fraction"]+head["propagation_strict_fraction"]+head["tie_fraction"],1.)

    def test_actual_segment_minimum(self):
        # A minimum-variance path calculation is explanatory, never a bound input.
        u=torch.tensor([[[-2.,0.,2.]]],dtype=torch.float64)
        delta=-2*u
        v=delta-delta.mean(-1,keepdim=True)
        tau=(-(u*v).sum(-1)/v.square().sum(-1)).clamp(0,1)
        self.assertAlmostEqual(float(tau),.5)
        self.assertEqual(float(torch.linalg.vector_norm(u+tau[...,None]*v)),0.)

    def test_all_82_base_checks_with_hooks(self):
        with tempfile.TemporaryDirectory() as folder:
            reporter=trace.WidthTrace(BASE,Path(folder))
            reporter.install()
            try: result=BASE.self_test(CLASS)
            finally: reporter.uninstall()
            self.assertTrue(result["passed"])
            self.assertEqual(len(result["checks"]),82)
            self.assertEqual(len(reporter.records),24)
            reporter.finish([{"pair_index":str(i)} for i in range(24)])

    def test_native_shaped_pipeline_retains_v2_read_guards(self):
        # Reuse v2's SYNTHETIC integration test with its explicit fixture-only
        # provenance bypasses. Production still has no bypass switch.
        original_native=BASE.native
        finished=[]
        def traced_native(args,cls,out):
            reporter=trace.WidthTrace(BASE,out)
            reporter.install()
            try:
                value=original_native(args,cls,out)
            finally:
                reporter.uninstall()
            with (out/"native_forward_pairs.csv").open() as f:
                rows=list(BASE.csv.DictReader(f))
            finished.append(reporter.finish(rows))
            return value
        V2TEST.audit=BASE
        V2TEST.CLASS,V2TEST.SOURCE,V2TEST.LEGACY=CLASS,SOURCE,LEGACY
        with patch.object(BASE,"native",traced_native):
            case=V2TEST.ForwardAuditTests("test_read_guards_freeze_order_and_native_shaped_pipeline")
            result=unittest.TestResult()
            case.run(result)
        self.assertEqual(result.errors,[])
        self.assertEqual(result.failures,[])
        self.assertEqual(len(finished),1)
        self.assertEqual(finished[0]["selected_pairs"],2)

    def test_reference_comparison_and_manifest_refusal(self):
        with tempfile.TemporaryDirectory() as folder:
            ref,out=Path(folder)/"reference",Path(folder)/"new"
            ref.mkdir();out.mkdir()
            columns=("global_unmasked_mae_upper","local_unmasked_mae_upper","local_unknown_mask_mae_upper",
                "actual_prediction_change_mae","actual_prediction_change_max")
            row=dict(pair_index=0,**{k:1.5+i for i,k in enumerate(columns)})
            for directory in (ref,out): BASE.write_csv(directory/"native_forward_pairs.csv",[row])
            provenance={k:"fixture-hash" for k in ("source_model_sha256","checkpoint_sha256","graph_sha256","mechanism_npz_sha256")}
            BASE.write_json(ref/"summary.json",dict(script_sha256=trace.BASE_SHA,**provenance))
            BASE.write_json(ref/"output_sha256_manifest.json",{k:BASE.digest(ref/k) for k in ("summary.json","native_forward_pairs.csv")})
            result=trace.compare_reference(BASE,ref,out,provenance)
            self.assertTrue(result["exact_numeric_match"])
            BASE.write_json(ref/"summary.json",{})
            with self.assertRaisesRegex(ValueError,"manifest mismatch"):
                trace.compare_reference(BASE,ref,out,provenance)


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    global BASE,CLASS,SOURCE,V2TEST,LEGACY
    p=argparse.ArgumentParser()
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--model-source",type=Path,required=True)
    p.add_argument("--v2-tests",type=Path,required=True)
    p.add_argument("--legacy-tests",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.base.resolve().parent))
    sys.path.insert(0,str(args.legacy_tests.resolve().parent))
    BASE=trace.load_base(args.base)
    SOURCE=args.model_source.resolve()
    CLASS=BASE.source_class(SOURCE)
    V2TEST=module(args.v2_tests,"width_v2_synthetic_test")
    LEGACY=module(args.legacy_tests,"width_legacy_synthetic_fixture")
    torch.set_num_threads(1)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(WidthTests))
    BASE.write_json(args.report,dict(scope="synthetic software QA; no trained PEMS signals/checkpoints/outcomes",
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),
        base_sha256=trace.BASE_SHA,trace_sha256=trace.sha(Path(trace.__file__)),full_routecert_certificate_admitted=False))
    return 0 if result.wasSuccessful() else 2


if __name__=="__main__":
    raise SystemExit(main())
