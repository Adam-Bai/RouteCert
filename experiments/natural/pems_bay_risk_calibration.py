#!/usr/bin/env python3
"""Reviewer-facing entry point: pems-bay-risk-calibration."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "implementation" / '196_calibrate_pems_bay_field_risk_and_freeze_lockbox_v1.py'


def main() -> int:
    if TARGET.suffix == ".sh":
        command = ["bash", str(TARGET), *sys.argv[1:]]
        return subprocess.run(command, cwd=ROOT, check=False).returncode
    sys.argv[0] = Path(__file__).name
    source = TARGET.read_bytes()
    namespace = {
        "__name__": "__main__",
        "__file__": str(TARGET),
        "__package__": None,
    }
    exec(compile(source, str(TARGET), "exec"), namespace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
