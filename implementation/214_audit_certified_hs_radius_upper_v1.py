#!/usr/bin/env python3
"""
Controlled audit for the certified Hilbert--Schmidt transport-radius upper bound.

This audit verifies:

1. The closed-form ||J||_HS formula matches the Frobenius norm of the
   explicit Kronecker representation.

2. epsilon * ||J||_HS never underestimates
   epsilon * ||J||_op on controlled small systems.

3. The product-norm fallback also never underestimates the exact radius.

4. A finite power iterate remains a lower diagnostic endpoint and is not
   relabeled as a certified upper radius.

No project performance data, protected outcome, calibration endpoint, or
lockbox is read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
LIB_DIR = SCRIPT_DIR / "lib"

sys.path.insert(0, str(LIB_DIR))

from routecert_certified_radius import (  # noqa: E402
    explicit_j_matrix,
    hs_ball_frobenius_upper,
    hs_ball_product_upper,
    hs_operator_frobenius_norm,
    power_singular_lower_bound,
)


def parse_int_list(value: str) -> List[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]

    if not values:
        raise argparse.ArgumentTypeError("Expected a nonempty integer list")

    if any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("All integers must be positive")

    return values


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def row_stochastic(
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    weights = rng.uniform(0.0, 1.0, size=(size, size))
    weights += np.eye(size, dtype=np.float64)
    row_sum = weights.sum(axis=1, keepdims=True)

    return weights / row_sum


def positive_semidefinite_task(
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    basis, _ = np.linalg.qr(
        rng.normal(size=(size, size))
    )
    eigenvalues = np.linspace(0.15, 1.0, size)

    return (
        basis
        @ np.diag(eigenvalues)
        @ basis.T
    )


def quantile(values: Iterable[float], level: float) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    return float(np.quantile(array, level))


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty CSV")

    fieldnames = list(rows[0].keys())
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--sizes",
        type=parse_int_list,
        default=parse_int_list("4,8,16,32"),
    )
    parser.add_argument(
        "--channels",
        type=parse_int_list,
        default=parse_int_list("1,2,4"),
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--power-iterations",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--nu",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260725,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if args.replicates <= 0:
        raise ValueError("--replicates must be positive")

    if args.power_iterations <= 0:
        raise ValueError("--power-iterations must be positive")

    if args.epsilon < 0.0:
        raise ValueError("--epsilon must be nonnegative")

    if args.nu < 0.0:
        raise ValueError("--nu must be nonnegative")

    output = args.out_dir.resolve()
    temporary = output.with_name(output.name + ".tmp")

    if output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{output} already exists; pass --overwrite"
            )

        shutil.rmtree(output)

    if temporary.exists():
        shutil.rmtree(temporary)

    temporary.mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    rows: List[Dict[str, Any]] = []

    for n_plus in args.sizes:
        n_minus = n_plus + 2

        for channels in args.channels:
            for replicate in range(args.replicates):
                l_plus = row_stochastic(rng, n_plus)
                l_minus = row_stochastic(rng, n_minus)
                pi = positive_semidefinite_task(rng, n_plus)

                x_hist = rng.normal(
                    size=(n_minus, channels)
                )
                q_minus = l_minus @ x_hist

                started = time.perf_counter_ns()

                j_matrix = explicit_j_matrix(
                    nu=args.nu,
                    l_plus=l_plus,
                    pi=pi,
                    x_hist=x_hist,
                    q_minus=q_minus,
                )

                explicit_runtime_ms = (
                    time.perf_counter_ns() - started
                ) / 1e6

                singular_values = np.linalg.svd(
                    j_matrix,
                    compute_uv=False,
                )

                exact_operator_norm = float(singular_values[0])
                exact_radius = args.epsilon * exact_operator_norm

                explicit_hs_norm = float(
                    np.linalg.norm(j_matrix, ord="fro")
                )

                closed_hs_norm = hs_operator_frobenius_norm(
                    nu=args.nu,
                    l_plus=l_plus,
                    pi=pi,
                    x_hist=x_hist,
                    q_minus=q_minus,
                )

                frobenius_upper = hs_ball_frobenius_upper(
                    epsilon=args.epsilon,
                    nu=args.nu,
                    l_plus=l_plus,
                    pi=pi,
                    x_hist=x_hist,
                    q_minus=q_minus,
                )

                product_upper = hs_ball_product_upper(
                    epsilon=args.epsilon,
                    nu=args.nu,
                    l_plus=l_plus,
                    pi=pi,
                    x_hist=x_hist,
                    q_minus=q_minus,
                )

                power_lower = (
                    args.epsilon
                    * power_singular_lower_bound(
                        j_matrix,
                        iterations=args.power_iterations,
                        seed=(
                            args.seed
                            + 100000 * n_plus
                            + 1000 * channels
                            + replicate
                        ),
                    )
                )

                tolerance = 1e-10 * max(
                    1.0,
                    exact_radius,
                    frobenius_upper,
                    product_upper,
                )

                row = {
                    "n_plus": n_plus,
                    "n_minus": n_minus,
                    "channels": channels,
                    "replicate": replicate,
                    "exact_radius": exact_radius,
                    "power_lower": power_lower,
                    "frobenius_upper": frobenius_upper,
                    "product_upper": product_upper,
                    "power_lower_le_exact": (
                        power_lower <= exact_radius + tolerance
                    ),
                    "frobenius_upper_ge_exact": (
                        frobenius_upper + tolerance >= exact_radius
                    ),
                    "product_upper_ge_exact": (
                        product_upper + tolerance >= exact_radius
                    ),
                    "closed_vs_explicit_hs_relative_error": (
                        abs(closed_hs_norm - explicit_hs_norm)
                        / max(explicit_hs_norm, 1e-15)
                    ),
                    "frobenius_upper_over_exact": (
                        frobenius_upper
                        / max(exact_radius, 1e-15)
                    ),
                    "product_upper_over_exact": (
                        product_upper
                        / max(exact_radius, 1e-15)
                    ),
                    "bracket_width_frobenius": (
                        frobenius_upper - power_lower
                    ),
                    "explicit_matrix_runtime_ms": explicit_runtime_ms,
                }

                rows.append(row)

    write_csv(
        temporary / "certified_hs_radius_rows.csv",
        rows,
    )

    formula_errors = [
        float(row["closed_vs_explicit_hs_relative_error"])
        for row in rows
    ]
    frobenius_ratios = [
        float(row["frobenius_upper_over_exact"])
        for row in rows
    ]
    product_ratios = [
        float(row["product_upper_over_exact"])
        for row in rows
    ]

    hard_checks = {
        "all_values_finite": all(
            np.isfinite(
                [
                    row["exact_radius"],
                    row["power_lower"],
                    row["frobenius_upper"],
                    row["product_upper"],
                    row[
                        "closed_vs_explicit_hs_relative_error"
                    ],
                ]
            ).all()
            for row in rows
        ),
        "power_is_lower_diagnostic": all(
            bool(row["power_lower_le_exact"])
            for row in rows
        ),
        "frobenius_upper_never_underestimates": all(
            bool(row["frobenius_upper_ge_exact"])
            for row in rows
        ),
        "product_upper_never_underestimates": all(
            bool(row["product_upper_ge_exact"])
            for row in rows
        ),
        "closed_form_matches_explicit_hs": (
            max(formula_errors) <= 1e-10
        ),
    }

    passed = all(hard_checks.values())

    summary: Dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": (
            "PASS_CERTIFIED_HS_RADIUS_UPPER_AUDIT"
            if passed
            else "FAIL_CERTIFIED_HS_RADIUS_UPPER_AUDIT"
        ),
        "scope": (
            "controlled numerical certification audit; "
            "no project performance data, protected outcome, "
            "calibration endpoint, or lockbox read"
        ),
        "formula": (
            "rho <= epsilon * ||J||_HS, with ||J||_HS "
            "computed exactly from Kronecker inner-product identities"
        ),
        "rows": len(rows),
        "sizes": args.sizes,
        "channels": args.channels,
        "replicates": args.replicates,
        "power_iterations": args.power_iterations,
        "epsilon": args.epsilon,
        "nu": args.nu,
        "maximum_closed_form_relative_error": max(
            formula_errors
        ),
        "frobenius_upper_ratio": {
            "median": quantile(frobenius_ratios, 0.50),
            "q95": quantile(frobenius_ratios, 0.95),
            "maximum": max(frobenius_ratios),
        },
        "product_upper_ratio": {
            "median": quantile(product_ratios, 0.50),
            "q95": quantile(product_ratios, 0.95),
            "maximum": max(product_ratios),
        },
        "hard_checks": hard_checks,
        "claim_boundary": (
            "The closed-form Hilbert--Schmidt quantity is a "
            "certified upper envelope, not the exact operator norm "
            "unless equality happens for the audited mechanism."
        ),
    }

    atomic_json(
        temporary / "summary.json",
        summary,
    )

    status_text = f"""# Certified Hilbert--Schmidt radius upper audit v1

Decision: **{summary["decision"]}**

Rows: {summary["rows"]}

Maximum closed-form versus explicit Hilbert--Schmidt relative error:
`{summary["maximum_closed_form_relative_error"]:.6e}`

Frobenius certified-upper / exact-radius ratio:
- median: `{summary["frobenius_upper_ratio"]["median"]:.6f}`
- q95: `{summary["frobenius_upper_ratio"]["q95"]:.6f}`
- maximum: `{summary["frobenius_upper_ratio"]["maximum"]:.6f}`

Product certified-upper / exact-radius ratio:
- median: `{summary["product_upper_ratio"]["median"]:.6f}`
- q95: `{summary["product_upper_ratio"]["q95"]:.6f}`
- maximum: `{summary["product_upper_ratio"]["maximum"]:.6f}`

This is a controlled numerical-certification audit. The finite power estimate
is retained only as a lower diagnostic endpoint. The formal certificate may
use the closed-form Hilbert--Schmidt upper envelope, a tighter independently
certified upper bracket, or refusal.
"""

    atomic_text(
        temporary / "FROZEN_STATUS.md",
        status_text,
    )

    source_inputs = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(
            Path(__file__).resolve()
        ),
        "library": str(
            (
                SCRIPT_DIR
                / "lib"
                / "routecert_certified_radius.py"
            ).resolve()
        ),
        "library_sha256": sha256_file(
            SCRIPT_DIR
            / "lib"
            / "routecert_certified_radius.py"
        ),
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "OMP_NUM_THREADS": os.environ.get(
                "OMP_NUM_THREADS"
            ),
            "OPENBLAS_NUM_THREADS": os.environ.get(
                "OPENBLAS_NUM_THREADS"
            ),
            "MKL_NUM_THREADS": os.environ.get(
                "MKL_NUM_THREADS"
            ),
        },
    }

    atomic_json(
        temporary / "source_inputs.json",
        source_inputs,
    )

    manifest: Dict[str, str] = {}

    for path in sorted(temporary.iterdir()):
        if path.is_file():
            manifest[path.name] = sha256_file(path)

    atomic_json(
        temporary / "output_sha256_manifest.json",
        manifest,
    )

    temporary.replace(output)

    print(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
    )
    print(f"Output: {output}")

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
