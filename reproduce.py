#!/usr/bin/env python3
"""Reviewer-facing command dispatcher for the anonymous supplement."""

from __future__ import annotations

import argparse
import compileall
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "certified-radius": "experiments/numerical/certified_radius.py",
    "eeg-boundary": "experiments/boundary/eeg_boundary.py",
    "finance-boundary": "experiments/boundary/finance_boundary.py",
    "horizon-sensitivity": "experiments/diagnostics/horizon_sensitivity.py",
    "mechanism-boundary": "experiments/diagnostics/mechanism_boundary.py",
    "metr-la-preprocess": "experiments/data/metr_la_preprocess.py",
    "necessity-falsification": "experiments/controlled/necessity_falsification.py",
    "operational-audit": "experiments/grounded/operational_audit.py",
    "pems-bay-download": "experiments/data/pems_bay_download.py",
    "pems-bay-mechanism": "experiments/data/pems_bay_mechanism.py",
    "pems-bay-model": "experiments/data/pems_bay_model.py",
    "pems-bay-preprocess": "experiments/data/pems_bay_preprocess.py",
    "pems-bay-risk-calibration": "experiments/natural/pems_bay_risk_calibration.py",
    "pems-bay-risk-replay": "experiments/natural/pems_bay_risk_replay.py",
    "pems-bay-risk-validation": "experiments/natural/pems_bay_risk_validation.py",
    "radius-convergence": "experiments/numerical/radius_convergence.py",
    "rectangular-transport": "experiments/grounded/rectangular_transport.py",
    "reviewer-closure": "experiments/closure/reviewer_closure.py",
    "robust-transport": "experiments/controlled/robust_transport.py",
    "tgb-boundary": "experiments/boundary/tgb_boundary.py",
    "tgb-mechanism": "experiments/boundary/tgb_mechanism.py",
    "tgb-preflight": "experiments/boundary/tgb_preflight.py",
    "theorem-suite": "experiments/controlled/theorem_suite.py"
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_package() -> int:
    manifest_path = ROOT / "FILE_MANIFEST.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    for record in payload["files"]:
        path = ROOT / record["path"]
        if not path.is_file():
            errors.append(f"missing: {record['path']}")
            continue
        if path.stat().st_size != record["bytes"]:
            errors.append(f"size: {record['path']}")
        elif sha256_file(path) != record["sha256"]:
            errors.append(f"sha256: {record['path']}")
    syntax_ok = compileall.compile_dir(
        str(ROOT),
        quiet=1,
        force=True,
    )
    result = {
        "manifest_records": len(payload["files"]),
        "manifest_errors": errors,
        "python_syntax_ok": bool(syntax_ok),
        "passed": not errors and bool(syntax_ok),
    }
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


def run_named(name: str, remainder: list[str]) -> int:
    target = ROOT / COMMANDS[name]
    if not target.is_file():
        raise FileNotFoundError(target)
    if remainder and remainder[0] == "--":
        remainder = remainder[1:]
    command = [sys.executable, str(target), *remainder]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def smoke() -> int:
    suites = [
        ("theorem-suite", "theorem"),
        ("necessity-falsification", "necessity"),
        ("robust-transport", "transport"),
    ]
    with tempfile.TemporaryDirectory(prefix="routecert_smoke_") as temporary:
        temporary_path = Path(temporary)
        for name, dirname in suites:
            return_code = run_named(
                name,
                [
                    "--mode",
                    "smoke",
                    "--replicates",
                    "2",
                    "--out-dir",
                    str(temporary_path / dirname),
                    "--overwrite",
                ],
            )
            if return_code:
                return return_code
    print("PASS: controlled smoke suites")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run or inspect the anonymous RouteCert supplement."
    )
    parser.add_argument(
        "command",
        choices=["list", "verify", "smoke", *sorted(COMMANDS)],
    )
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "list":
        for name in sorted(COMMANDS):
            print(f"{name:28s} {COMMANDS[name]}")
        return 0
    if args.command == "verify":
        return verify_package()
    if args.command == "smoke":
        return smoke()
    return run_named(args.command, args.arguments)


if __name__ == "__main__":
    raise SystemExit(main())
