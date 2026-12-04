# Environment

The audited Ubuntu snapshot records Python 3.13.9, NumPy 2.3.5,
PyTorch 2.11.0+cu128, torch-geometric 2.8.0, matplotlib 3.10.6,
h5py 3.16.0, PyTables 3.11.1, and py-tgb 2.2.0. The original
`pip freeze` and platform inventory are retained under `environment/`.

`requirements-routecert.txt` uses portable version ranges because
several packages in the original Anaconda snapshot were represented by
nonportable local build URLs. Exact paper-facing scripts record their
own seeds and frozen contracts.

Recommended setup:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-routecert.txt
python reproduce.py verify
```

GPU use is optional for the controlled suites. Runtime measurements are
hardware-specific diagnostics, not universal complexity constants.
