# RouteCert rebuttal experiments

This directory contains source code for exploratory experiments and diagnostics
developed after submission. The original submission supplement, its file
manifest, and its evidence index are unchanged. This directory does not include
third-party datasets, patient records or derived features, checkpoints, or
rebuttal correspondence.

| Experiment | Entry point | Scope |
| --- | --- | --- |
| ogbn-arxiv joint certification | [run_joint_correspondence.py](arxiv/run_joint_correspondence.py) | Publication-year snapshots, controlled identity masking, candidate-map uncertainty, projected nonquadratic inference, and original versus residual-refined bounds. |
| ogbn-arxiv artifact audit | [verify_existing_run.py](arxiv/verify_existing_run.py) | Inspect the original run's saved manifests, thresholds, policies and recorded counts without reopening labels. |
| ogbn-arxiv reliability baselines | [routecert_reliability_comparison.py](arxiv/routecert_reliability_comparison.py) | Exploratory extension with matched-output budgets and additional reliability rankings on an already evaluated cohort. |
| PRIOS joint analysis | [routecert_prios_joint_full_v2.py](prios/routecert_prios_joint_full_v2.py) | Nonlinear adapter with controlled rectangular transport. Not the earlier quadratic MAE experiment. |
| PRIOS record diagnostics | [routecert_joint_records_diagnostics_v1.py](prios/routecert_joint_records_diagnostics_v1.py) | Checks recorded run and feature provenance before analyzing saved decisions. |
| PEMS-BAY native diagnostics | [pems/](pems/) | Native response and forward diagnostics, width tracing, interval-forward bounds, and cost instrumentation. |

## Synthetic checks

From the repository root, use Python 3.10 or later with NumPy and SciPy:

```sh
python rebuttal/arxiv/run_joint_correspondence.py --self-test
python rebuttal/arxiv/test_reliability_extension.py
python rebuttal/prios/routecert_prios_joint_full_v2.py --self-test
python rebuttal/prios/test_prios_joint_full_v2.py
```

These checks use synthetic fixtures only. They do not reproduce any reported
real-data numbers.

## Replaying archived experiments

- **arxiv:** Pass `--root` (unpacked ogbn-arxiv), `--base-model` (the archived
  classifier), and `--out-parent` to `run_joint_correspondence.py`. The
  checkpoint directory must also contain the original training protocol and
  output manifest. See [the mathematical contract](arxiv/MATH_AND_SCOPE.md).
  The run freezes its choices before parsing 2019 evaluation labels. A replay
  requires acknowledging any prior label exposure; it is not a new held-out
  evaluation. For the additional baselines, set `RC_RUN_ROOT` to a writable
  run location, `RC_JOINT_SOURCE` to the joint runner, `RC_ARXIV_ROOT` and
  `RC_BASE_MODEL` to the original inputs, and `RC_FOREGROUND=1` to run in
  the foreground.
- **Existing arxiv output:** Pass the archived run directory as `--run-root`
  to `verify_existing_run.py`. Its archived-source fingerprint is intentionally
  unchanged. If providing `--source-script`, use the original run's source,
  not the path-portable copy included here.
- **PRIOS:** Use `--features` with the authorized frozen feature directory,
  including its matching protocol. The diagnostic reads a completed analysis
  directory supplied via `--root` and checks the input provenance recorded in
  that run. This repository does not provide the upstream feature extractor,
  the original features, or the earlier quadratic analysis entry point.
- **PEMS-BAY:** NumPy, PyTorch and h5py are required. Use `--repo-root` with
  the original experiment assets, including the relevant checkpoint,
  adapter-fit contract and authorized history inputs. See [PEMS entry points](pems/README.md).

The arxiv and PRIOS launch interfaces were adapted to accept explicit input
paths. The source hashes for those public copies may therefore differ from
archived run hashes; no archived hashes have been rewritten. Finite-set
containment reflects a controlled correspondence intervention. The refined
bound is distinct from the original coarse bound, and matching output counts
does not establish equal computation cost or wall-clock savings.
