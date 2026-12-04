#!/usr/bin/env python3
"""Controlled software QA; every native-shaped input here is SYNTHETIC."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import audit_native_forward as audit

SOURCE = CLASS = None
LEGACY = None


class ForwardAuditTests(unittest.TestCase):
    def test_controlled_math_and_replay(self):
        result = audit.self_test(CLASS)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["checks"]), 82)

    def test_protected_paths_refused(self):
        for name in ("adapter_validation", "adapter_calibration", "lockbox", "mock", "fixture", "protected"):
            with self.assertRaises(ValueError):
                audit.safe_path(Path("/tmp")/name/"input")

    def test_changed_model_source_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"model.py"
            p.write_text(SOURCE.read_text().replace("self.head(state)", "2*self.head(state)"))
            with self.assertRaisesRegex(ValueError, "class hash changed"):
                audit.source_class(p)

    def test_read_guards_freeze_order_and_native_shaped_pipeline(self):
        import h5py
        import torch
        with tempfile.TemporaryDirectory(prefix="rc_forward_synthetic_qa_") as folder:
            root = Path(folder)
            LEGACY.MODEL_CLASS, LEGACY.MODEL_SOURCE = CLASS, SOURCE
            paths, legacy_args = LEGACY.build_fixture(root)
            r = root/"results"
            r.mkdir()
            mr, dr, er = [r/name for name in ("pems_bay_dynamic_graph_memory_v1", "pems_bay_frozen_data_contract_v1", "pems_bay_routecert_mechanism_gate_v1")]
            for old,new in ((paths["model"],mr),(paths["data"],dr),(paths["mechanism"],er)):
                old.rename(new)
            raw = root/"data/traffic_real/pems_bay_routecert_v1/raw/pems_bay.h5"
            raw.parent.mkdir(parents=True)
            paths["raw"].rename(raw)
            out=root/"qa_output"
            out.mkdir()
            args=SimpleNamespace(repo_root=root,model_script=SOURCE,anchors=2,replay_atol=1e-4)
            real_load=np.load
            reads=[]
            self_outer=self
            class GuardArchive:
                def __init__(self,archive): self.archive=archive
                def __enter__(self): return self
                def __exit__(self,*unused): self.archive.close()
                def __getitem__(self,key):
                    self_outer.assertNotIn("future",key)
                    if key=="M_current":
                        self_outer.assertTrue((out/"all_bounds_before_refresh.json").is_file())
                        self_outer.assertEqual(len(list(out.glob("pair_*_before_refresh.json"))),2)
                    reads.append(key)
                    return self.archive[key]
            def guarded_load(path,*a,**kw):
                data=real_load(path,*a,**kw)
                return GuardArchive(data) if Path(path).name==audit.MECHANISM else data
            real_open=h5py.File
            windows=[]
            class Data:
                def __init__(self,data): self.data,self.shape=data,data.shape
                def __getitem__(self,key):
                    self_outer.assertEqual(len(key),2)
                    s=key[0]
                    self_outer.assertGreaterEqual(s.start,20)
                    self_outer.assertLessEqual(s.stop,50)
                    self_outer.assertEqual(s.stop-s.start,4)
                    windows.append((s.start,s.stop))
                    return self.data[key]
            class Group:
                def __init__(self,g): self.g=g
                def __getitem__(self,key):
                    self_outer.assertEqual(key,"block0_values")
                    return Data(self.g[key])
            class File:
                def __init__(self,path,mode):
                    self_outer.assertEqual(mode,"r")
                    self.f=real_open(path,mode)
                def __enter__(self): return self
                def __exit__(self,*unused): self.f.close()
                def __getitem__(self,key):
                    self_outer.assertEqual(key,"data")
                    return Group(self.f[key])
            original_require=audit.require
            def fixture_require(ok,message):
                # Deliberately bypass ONLY synthetic provenance checks INSIDE
                # this test. Production contains no option to bypass them.
                if message not in ("Synthetic metadata refused","Synthetic checkpoint refused"):
                    original_require(ok,message)
            # First prove the actual production guard refuses this fixture.
            with patch.object(audit,"safe_path",lambda path:None):
                with self.assertRaisesRegex(ValueError,"Synthetic metadata refused"):
                    audit.native(args,CLASS,out)
            with patch.object(audit,"safe_path",lambda path:None), patch.object(audit,"require",fixture_require), \
                 patch.object(np,"load",guarded_load), patch.object(h5py,"File",File):
                result=audit.native(args,CLASS,out)
            self.assertEqual(result["decision"],"COMPLETE_NATIVE_FORWARD_FINITE_BOUND_AUDIT")
            self.assertTrue(result["all_float64_graph_body_checks_passed"])
            self.assertTrue(result["all_native32_checks_with_declared_tolerance_passed"])
            self.assertFalse(result["full_routecert_certificate_admitted"])
            self.assertFalse(result["future_labels_read"])
            self.assertEqual(len(windows),4)
            access=audit.read_json(out/"signal_access_audit.json")
            self.assertFalse(access["validation_calibration_lockbox_signal_read"])
            self.assertEqual(set(reads),set(access["npz_arrays_read"]))
            self.assertNotIn("future_labels_DO_NOT_READ",reads)


def main():
    global SOURCE, CLASS, LEGACY
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-source",type=Path,required=True)
    p.add_argument("--legacy-tests",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    args=p.parse_args()
    SOURCE=args.model_source.resolve()
    CLASS=audit.source_class(SOURCE)
    sys.path.insert(0,str(args.legacy_tests.resolve().parent))
    spec=importlib.util.spec_from_file_location("legacy_fixture",args.legacy_tests)
    LEGACY=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LEGACY)
    audit.torch.set_num_threads(1)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ForwardAuditTests))
    audit.write_json(args.report,dict(scope="synthetic software QA only; no original PEMS signals/checkpoints/outcomes", tests=result.testsRun,
        errors=len(result.errors),failures=len(result.failures),passed=result.wasSuccessful(), full_routecert_certificate_admitted=False))
    return 0 if result.wasSuccessful() else 2


if __name__=="__main__":
    raise SystemExit(main())
