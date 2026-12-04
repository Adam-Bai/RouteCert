#!/usr/bin/env python3
"""Controlled tool QA only. No real PEMS outcomes or trained weights read."""
from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import audit_native_response as audit

MODEL_CLASS = None
MODEL_SOURCE = None
SOURCE_REPORT = None


def build_fixture(root: Path):
    import torch
    import h5py
    torch.manual_seed(123)
    n, d, h = 7, 5, 4
    adj = (np.eye(n) + np.roll(np.eye(n), 1, 0) + np.roll(np.eye(n), -1, 0)).astype(np.float32)
    paths = {"model": root / "model_fixture", "data": root / "data_fixture",
             "mechanism": root / "mechanism_fixture", "raw": root / "raw_fixture.h5"}
    for key in ("model", "data", "mechanism"):
        paths[key].mkdir()
    model = MODEL_CLASS(adj, h, 3, d, 3, .2).eval()
    mean, scale = np.ones(n, np.float32), np.full(n, 2., np.float32)
    rng = np.random.default_rng(456)
    raw = np.full((70, n), np.nan, dtype=np.float32)
    raw[20:50] = rng.uniform(1, 10, (30, n)).astype(np.float32)
    with h5py.File(paths["raw"], "w") as f:
        f.create_group("data").create_dataset("block0_values", data=raw)
    graph_path = paths["data"] / "graph_contract.npz"
    np.savez_compressed(graph_path, adjacency=adj)
    architecture = {"history_steps": h, "prediction_horizon_steps": 3, "hidden_dim": d,
                    "attention_dim": 3, "edge_floor": .2}
    checkpoint = {"state_dict": model.state_dict(), "architecture": architecture,
                  "sensor_mean": torch.from_numpy(mean), "sensor_scale": torch.from_numpy(scale),
                  "graph_contract_sha256": audit.digest(graph_path), "synthetic_fixture": True}
    ckpt = paths["model"] / audit.CHECKPOINT_NAME
    torch.save(checkpoint, ckpt)
    previous, current = np.array([24, 30, 36]), np.array([26, 32, 38])
    states_p, states_c, weights_p, weights_c, omegas, zs = [], [], [], [], [], []
    def history_at(i):
        return torch.from_numpy(((raw[i-h:i] - mean) / scale).T.copy()).unsqueeze(0)
    with torch.no_grad():
        for p, c in zip(previous, current):
            pp = audit.components(model, history_at(p))
            cc = audit.components(model, history_at(c))
            omega = model.propagate(pp[1], pp[4]) - model.propagate(pp[1], cc[4])
            z = omega - model.propagate(omega, cc[4])
            states_p.append(pp[1][0].numpy()); states_c.append(cc[1][0].numpy())
            weights_p.append(pp[4][0].numpy()); weights_c.append(cc[4][0].numpy())
            omegas.append(omega[0].numpy()); zs.append(z[0].numpy())
    mp, mc = np.stack(states_p), np.stack(states_c)
    npz = paths["mechanism"] / audit.NPZ_NAME
    np.savez_compressed(
        npz, previous_source_index=previous, current_source_index=current,
        edge_row=model.edge_row.numpy(), edge_column=model.edge_column.numpy(),
        operator_weight_previous=np.stack(weights_p), operator_weight_current=np.stack(weights_c),
        M_previous=mp, M_current=mc, omega_prior=np.stack(omegas),
        structural_gradient_z=np.stack(zs), hidden_update=mc-mp,
        future_labels_DO_NOT_READ=np.array([{"poison": True}], dtype=object),
    )
    access = {"role": "adapter_fit", "lockbox_signal_read": False,
              "adapter_validation_signal_read": False, "adapter_calibration_signal_read": False,
              "future_forecasting_target_constructed": False, "performance_endpoint_evaluated": False}
    audit.write_json(paths["mechanism"] / "summary.json", {"synthetic_fixture": True,
        "signal_access": access, "geometry": "Pi=I and nu=1 for the mechanism gate"})
    audit.write_json(paths["mechanism"] / "output_sha256_manifest.json", {audit.NPZ_NAME: audit.digest(npz)})
    audit.write_json(paths["mechanism"] / "environment.json", {"source_model_script_sha256": audit.digest(MODEL_SOURCE)})
    audit.write_json(paths["model"] / "summary.json", {"synthetic_fixture": True,
        "decision": "FROZEN_PEMS_BAY_DYNAMIC_GRAPH_MEMORY_MODEL_TRAIN_ONLY",
        "checkpoint_sha256": audit.digest(ckpt), "graph_contract_sha256": audit.digest(graph_path)})
    audit.write_json(paths["data"] / "summary.json", {"synthetic_fixture": True,
        "decision": "FROZEN_PEMS_BAY_DATA_GRAPH_SPLIT_CONTRACT",
        "hdf_inventory": {"hdf_group": "/data", "value_shape": [70, n]},
        "split_contract": [{"role": "adapter_fit", "nominal_index_start_inclusive": 20,
                            "usable_source_index_end_exclusive": 50}]})
    out = root / "tool_output"
    out.mkdir()
    args = SimpleNamespace(anchors=2, probes=2, seed=20261030, replay_atol=1e-4,
                           route_rtol=1e-4, model_script=MODEL_SOURCE, out_dir=out)
    return paths, args


class NativeResponseTests(unittest.TestCase):
    def test_norm_upper_against_exact_rational_square(self):
        from fractions import Fraction
        a=np.random.default_rng(7).normal(size=(7,9))
        upper=audit.frobenius_upper(a)
        exact=sum(Fraction(float(x))**2 for x in a.ravel())
        self.assertGreaterEqual(Fraction(upper)**2,exact)

    def test_interval_rejects_bad_scale(self):
        with self.assertRaises(ValueError):
            audit.interval_head_envelope(np.ones((2,3)), np.zeros((2,3)), np.ones((4,3)), np.array([1.,0.]))

    def test_interval_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            audit.interval_head_envelope(np.full((2,3),np.inf), np.zeros((2,3)), np.ones((4,3)), np.ones(2))

    def test_synthetic_metadata_is_refused(self):
        with self.assertRaises(ValueError):
            audit.reject_synthetic_metadata({"synthetic_fixture": True})

    def test_fixture_cannot_be_native_input(self):
        with self.assertRaises(ValueError):
            audit.safe_native_path(Path("/tmp/mechanism_fixture/model.pt"))
        for role in ("test", "validation", "calibration", "adapter_validation"):
            with self.assertRaises(ValueError):
                audit.safe_native_path(Path("/tmp")/role/"model.pt")

    def test_history_window_edges(self):
        self.assertEqual(audit.validate_history_window(24,4,20,50), (20,24))
        self.assertEqual(audit.validate_history_window(50,4,20,50), (46,50))
        for anchor in (20,23,51):
            with self.assertRaises(ValueError):
                audit.validate_history_window(anchor,4,20,50)

    def test_analytic_field_bound_for_finite_perturbation(self):
        import torch
        import torch.nn.functional as F
        torch.manual_seed(11)
        adjacency=np.eye(5)+np.roll(np.eye(5),1,0)+np.roll(np.eye(5),-1,0)
        model=MODEL_CLASS(adjacency,4,3,5,3,.2).double().eval()
        history=torch.randn((1,5,4),dtype=torch.float64)
        _,_,h,message,_=audit.components(model,history)
        bound=audit.last_field_lipschitz_upper(model)["state_lipschitz_upper"]
        def response(omega):
            return model.second_norm(h+F.gelu(model.second_self(h)+model.second_graph(message-omega)))
        base=response(torch.zeros_like(h))
        direction=torch.randn_like(h)
        for magnitude in (.01,.5,2.):
            omega=magnitude*direction
            self.assertLessEqual(float(torch.linalg.vector_norm(response(omega)-base).detach()),
                                 bound*float(torch.linalg.vector_norm(omega)))

    def test_synthetic_end_to_end_computation_with_read_guards(self):
        import h5py
        # These TWO provenance checks are mocked ONLY inside this synthetic
        # integration test. The production native command still refuses fixtures.
        with tempfile.TemporaryDirectory(prefix="rc_response_tool_qa_") as folder:
            paths,args=build_fixture(Path(folder))
            read_windows=[]
            real_open=h5py.File
            class GuardDataset:
                def __init__(self, dataset):
                    self.dataset=dataset
                    self.shape=dataset.shape
                def __getitem__(self, key):
                    self_outer.assertIsInstance(key,tuple)
                    times=key[0]
                    self_outer.assertIsInstance(times,slice)
                    self_outer.assertGreaterEqual(times.start,20)
                    self_outer.assertLessEqual(times.stop,50)
                    self_outer.assertEqual(times.stop-times.start,4)
                    read_windows.append((times.start,times.stop))
                    return self.dataset[key]
            class GuardGroup:
                def __init__(self, group): self.group=group
                def __getitem__(self,key):
                    self_outer.assertEqual(key,"block0_values")
                    return GuardDataset(self.group[key])
            class GuardFile:
                def __init__(self,path,mode):
                    self_outer.assertEqual(mode,"r")
                    self.handle=real_open(path,mode)
                def __enter__(self): return self
                def __exit__(self,*unused): self.handle.close()
                def __getitem__(self,key):
                    self_outer.assertEqual(key,"data")
                    return GuardGroup(self.handle[key])
            self_outer=self
            with patch.object(audit,"safe_native_path",lambda p: None), \
                 patch.object(audit,"reject_synthetic_metadata",lambda *r: None), \
                 patch.object(h5py,"File",GuardFile):
                result=audit.native_audit(MODEL_CLASS,args,SOURCE_REPORT,paths)
            self.assertEqual(result["decision"],"COMPLETE_NATIVE_RESPONSE_DIAGNOSTIC")
            self.assertFalse(result["full_certificate_admitted"])
            self.assertFalse(result["future_labels_read"])
            self.assertEqual(result["pairs"],2)
            self.assertEqual(len(read_windows),4)
            access=audit.read_json(args.out_dir/"signal_access_audit.json")
            self.assertEqual(access["npz_arrays_read"],list(audit.ALLOWED_FIELDS))
            self.assertFalse(access["validation_calibration_lockbox_signal_read"])
            self.assertTrue((args.out_dir/"native_pairs.csv").is_file())
            self.assertTrue((args.out_dir/"native_response_probes.csv").is_file())
            # A poisoned object array exists in the fixture NPZ. allow_pickle=False
            # would raise if it were ever loaded; successful execution tests the whitelist.


def main():
    global MODEL_CLASS, MODEL_SOURCE, SOURCE_REPORT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root",type=Path,required=True)
    p.add_argument("--report",type=Path)
    args=p.parse_args()
    MODEL_SOURCE=audit.find_source(args.repo_root,None,audit.MODEL_NAME)
    gate=audit.find_source(args.repo_root,None,audit.GATE_NAME)
    SOURCE_REPORT,cls=audit.source_audit(MODEL_SOURCE,gate)
    MODEL_CLASS=audit.import_torch_class(cls)
    import torch
    torch.set_num_threads(1)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(NativeResponseTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        audit.write_json(args.report,{"scope":"synthetic software QA only; no trained PEMS or real outcomes read",
            "tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),
            "passed":result.wasSuccessful(),"full_certificate_admitted":False})
    return 0 if result.wasSuccessful() else 2


if __name__=="__main__":
    raise SystemExit(main())
