from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT_CONTRACT = (
    ROOT
    / "reports_full"
    / "finance_routecert_v4_input_contract"
)

DEFAULT_ADAPTER = (
    ROOT
    / "reports_full"
    / "finance_routecert_v4_graph_memory_adapter_full"
)

DEFAULT_OUT = (
    ROOT
    / "reports_full"
    / "finance_routecert_v4_negative_boundary_frozen"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the Finance ROUTECERT V4 result as a negative external-"
            "validity boundary after mechanism checks pass but validation "
            "task alignment fails. This program performs no refit or retuning."
        )
    )
    parser.add_argument(
        "--input-contract",
        type=Path,
        default=DEFAULT_INPUT_CONTRACT,
    )
    parser.add_argument(
        "--adapter-root",
        type=Path,
        default=DEFAULT_ADAPTER,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path.resolve()
    return (Path.cwd() / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")


def finite_float(value: Any, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise RuntimeError(f"Non-finite {name}: {value}")
    return result


def main() -> None:
    args = parse_args()
    input_contract = resolve(args.input_contract)
    adapter_root = resolve(args.adapter_root)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(
            f"Frozen output already exists: {out_dir}, {temporary}"
        )
    for label, path in (
        ("input contract", input_contract),
        ("adapter", adapter_root),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
    input_summary = read_json(input_contract / "summary.json")
    adapter_summary = read_json(adapter_root / "summary.json")
    grid = pd.read_csv(adapter_root / "hyperparameter_grid.csv")
    daily = pd.read_csv(adapter_root / "selected_daily_certificate_table.csv")
    required_grid_columns = {
        "lambda",
        "nu",
        "adapter_validation_retrieve_mae",
        "adapter_validation_posterior_mae",
        "adapter_calibration_retrieve_mae",
        "adapter_calibration_posterior_mae",
        "validation_mae_gain",
    }
    missing_grid = sorted(required_grid_columns - set(grid.columns))
    if missing_grid:
        raise KeyError(f"Grid missing columns: {missing_grid}")
    selected_lambda = finite_float(
        adapter_summary["selected_lambda"],
        "selected lambda",
    )
    selected_nu = finite_float(
        adapter_summary["selected_nu"],
        "selected nu",
    )
    validation_gain = finite_float(
        adapter_summary[
            "validation_mae_gain_posterior_over_retrieve"
        ],
        "validation gain",
    )
    structural_gain = finite_float(
        adapter_summary["structural_validation_gain_at_fixed_lambda"],
        "fixed-lambda structural gain",
    )
    metrics = adapter_summary["selected_metrics"]
    validation_retrieve = finite_float(
        metrics["adapter_validation_retrieve_mae"],
        "validation Retrieve MAE",
    )
    validation_posterior = finite_float(
        metrics["adapter_validation_posterior_mae"],
        "validation posterior MAE",
    )
    calibration_retrieve = finite_float(
        metrics["adapter_calibration_retrieve_mae"],
        "calibration Retrieve MAE",
    )
    calibration_posterior = finite_float(
        metrics["adapter_calibration_posterior_mae"],
        "calibration posterior MAE",
    )
    validation_deterioration = validation_posterior - validation_retrieve
    calibration_deterioration = calibration_posterior - calibration_retrieve
    relative_validation_deterioration = (
        validation_deterioration / max(validation_retrieve, 1e-15)
    )
    relative_calibration_deterioration = (
        calibration_deterioration / max(calibration_retrieve, 1e-15)
    )
    all_grid_validation_gains = pd.to_numeric(
        grid["validation_mae_gain"],
        errors="coerce",
    )
    finite_grid = all_grid_validation_gains.dropna()
    grid_positive_count = int((finite_grid > 0.0).sum())
    grid_nonpositive_fraction = float((finite_grid <= 0.0).mean())
    lambda_at_upper_boundary = bool(
        np.isclose(selected_lambda, grid["lambda"].max())
    )
    nu_at_upper_boundary = bool(
        np.isclose(selected_nu, grid["nu"].max())
    )
    mechanism_checks = {
        str(key): bool(value)
        for key, value in adapter_summary["mechanism_checks"].items()
    }
    empirical_checks = {
        str(key): bool(value)
        for key, value in adapter_summary["empirical_checks"].items()
    }
    hard_checks = {
        "input_contract_admitted_adapter_build": (
            input_summary["decision"]
            == "GO_BUILD_FINANCE_V4_GRAPH_MEMORY_ADAPTER"
        ),
        "adapter_full_contiguous_run": adapter_summary["mode"] == "full",
        "adapter_negative_gate_exact": (
            adapter_summary["decision"]
            == "NO_GO_POSTERIOR_NOT_TASK_ALIGNED_ON_VALIDATION"
        ),
        "all_mechanism_checks_passed": all(mechanism_checks.values()),
        "nonzero_structural_weight_selected": selected_nu > 0.0,
        "fixed_lambda_structural_increment_positive": structural_gain > 0.0,
        "posterior_validation_task_alignment_failed": validation_gain < 0.0,
        "validation_posterior_worse_than_retrieve": (
            validation_deterioration > 0.0
        ),
        "calibration_direction_also_negative": (
            calibration_deterioration > 0.0
        ),
        "zero_posterior_bound_violations": (
            int(adapter_summary["posterior_bound_violations"]) == 0
        ),
        "stationarity_within_tolerance": (
            finite_float(
                adapter_summary["stationarity_max_error"],
                "stationarity error",
            )
            <= 1e-6
        ),
        "no_test_rows_read": mechanism_checks.get(
            "no_test_rows_read",
            False,
        ),
        "no_fresh_lockbox_claimed": mechanism_checks.get(
            "no_fresh_lockbox_claimed",
            False,
        ),
        "input_contract_found_no_fresh_lockbox": (
            input_summary["fresh_lockbox_status"]
            == "NO_FRESH_LOCKBOX_IDENTIFIED_FROM_EXISTING_ASSETS"
        ),
    }
    if not all(hard_checks.values()):
        failed = [key for key, value in hard_checks.items() if not value]
        raise RuntimeError(f"Cannot freeze boundary; failed checks: {failed}")
    decision = (
        "FROZEN_NEGATIVE_BOUNDARY_MECHANISM_VALID_TASK_ALIGNMENT_FAILED"
    )
    boundary = {
        "frozen_utc": utc_now(),
        "decision": decision,
        "domain": "full-market A-share finance",
        "evidence_class": (
            "development-only natural-data negative boundary"
        ),
        "mechanism_status": (
            "PASS: exact sparse operator, rectangular stable-identity "
            "transport, causal posterior memory, zero theorem-bound "
            "violations, and converged posterior solves"
        ),
        "task_alignment_status": (
            "FAIL: selected posterior did not improve fixed Retrieve on "
            "adapter_validation; calibration retained the negative direction"
        ),
        "selected_lambda": selected_lambda,
        "selected_nu": selected_nu,
        "validation_retrieve_mae": validation_retrieve,
        "validation_posterior_mae": validation_posterior,
        "validation_absolute_deterioration": validation_deterioration,
        "validation_relative_deterioration": relative_validation_deterioration,
        "calibration_retrieve_mae": calibration_retrieve,
        "calibration_posterior_mae": calibration_posterior,
        "calibration_absolute_deterioration": calibration_deterioration,
        "calibration_relative_deterioration": relative_calibration_deterioration,
        "fixed_lambda_structural_gain_over_nu_zero": structural_gain,
        "grid_rows": int(len(grid)),
        "grid_positive_validation_gain_count": grid_positive_count,
        "grid_nonpositive_validation_gain_fraction": grid_nonpositive_fraction,
        "lambda_at_grid_upper_boundary": lambda_at_upper_boundary,
        "nu_at_grid_upper_boundary": nu_at_upper_boundary,
        "dates": int(adapter_summary["dates"]),
        "entity_rows": int(adapter_summary["entity_rows"]),
        "operator_defect_median": finite_float(
            adapter_summary["operator_defect_median"],
            "operator defect median",
        ),
        "omega_median": finite_float(
            adapter_summary["omega_median"],
            "omega median",
        ),
        "z_median": finite_float(
            adapter_summary["z_median"],
            "z median",
        ),
        "mechanism_checks": mechanism_checks,
        "empirical_checks": empirical_checks,
        "hard_checks": hard_checks,
        "fresh_lockbox_status": (
            "NO_FRESH_LOCKBOX_IDENTIFIED_FROM_EXISTING_ASSETS"
        ),
        "paper_role": (
            "boundary or supplement; excluded from positive cross-domain "
            "confidence-complementarity counts"
        ),
        "allowed_claim": (
            "In full-market A-share development data, a mechanism-aligned "
            "graph-memory adapter satisfied all algebraic and optimization "
            "checks, and the structural term modestly improved the posterior "
            "relative to the same-lambda nonstructural adapter. However, the "
            "complete posterior remained worse than fixed Retrieve on both "
            "validation and calibration, so finance is retained as a negative "
            "task-alignment boundary."
        ),
        "forbidden_claims": [
            "Finance ROUTECERT improves future risk",
            "finance fresh-lockbox confirmation",
            "deployment-ready trading certificate",
            "best action or trade direction from reliability",
            "cross-domain positive replication in finance",
        ],
        "retuning_prohibited": True,
        "prohibited_post_freeze_changes": [
            "operator definition",
            "state definition",
            "endpoint",
            "horizon",
            "lambda or nu grid",
            "split or embargo",
            "loss used for task-alignment admission",
        ],
    }
    temporary.mkdir(parents=True, exist_ok=False)
    write_json(temporary / "FINANCE_NEGATIVE_BOUNDARY.json", boundary)
    paper_row = pd.DataFrame(
        [
            {
                "domain": "Finance",
                "experiment": "mechanism-aligned graph-memory adapter",
                "evidence_status": "negative boundary",
                "mechanism_alignment": "PASS",
                "posterior_bounds": "0 violations",
                "validation_task_alignment": "FAIL",
                "validation_retrieve_mae": validation_retrieve,
                "validation_posterior_mae": validation_posterior,
                "validation_relative_change": relative_validation_deterioration,
                "calibration_retrieve_mae": calibration_retrieve,
                "calibration_posterior_mae": calibration_posterior,
                "calibration_relative_change": relative_calibration_deterioration,
                "structural_gain_at_fixed_lambda": structural_gain,
                "fresh_lockbox": False,
                "positive_claim_counted": False,
                "paper_location": "boundary/supplement",
            }
        ]
    )
    paper_row.to_csv(
        temporary / "paper_boundary_row.csv",
        index=False,
    )
    claim_text = [
        "# Finance V4 paper language",
        "",
        "## Allowed statement",
        "",
        boundary["allowed_claim"],
        "",
        "## Interpretation",
        "",
        "This result separates mechanism validity from task validity. The "
        "operator, transport, state, posterior gradient, and curvature chain "
        "was internally coherent, but the chosen posterior objective was not "
        "a better task reference than fixed Retrieve. Algebraic compatibility "
        "alone is therefore insufficient for a positive risk claim.",
        "",
        "## Prohibited statements",
        "",
    ]
    claim_text.extend(
        f"- {statement}" for statement in boundary["forbidden_claims"]
    )
    (temporary / "PAPER_LANGUAGE.md").write_text(
        "\n".join(claim_text) + "\n",
        encoding="utf-8",
    )
    status = [
        "# Finance ROUTECERT V4 frozen negative boundary",
        "",
        f"Frozen at: {boundary['frozen_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Dates: {boundary['dates']}",
        f"- Entity rows: {boundary['entity_rows']}",
        f"- Selected lambda: {selected_lambda}",
        f"- Selected nu: {selected_nu}",
        "- Posterior-bound violations: 0",
        "- All mechanism checks: PASS",
        "- Validation posterior task alignment: FAIL",
        "- Calibration direction: also negative",
        "- Fresh lockbox: unavailable",
        "",
        "Finance is frozen as a negative boundary. It is excluded from "
        "positive cross-domain counts and must not be retuned on the existing "
        "dates.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n",
        encoding="utf-8",
    )
    source_files = [
        input_contract / "summary.json",
        input_contract / "development_date_manifest.csv",
        adapter_root / "summary.json",
        adapter_root / "hyperparameter_grid.csv",
        adapter_root / "selected_daily_certificate_table.csv",
        adapter_root / "selected_entity_contract.parquet",
        adapter_root / "selected_operator_contract.npz",
    ]
    source_manifest_rows = []
    for path in source_files:
        if not path.exists():
            raise FileNotFoundError(path)
        source_manifest_rows.append(
            {
                "path": str(path),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    pd.DataFrame(source_manifest_rows).to_csv(
        temporary / "frozen_source_sha256.csv",
        index=False,
    )
    output_manifest_rows = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            output_manifest_rows.append(
                {
                    "file": path.name,
                    "bytes": int(path.stat().st_size),
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(output_manifest_rows).to_csv(
        temporary / "output_sha256.csv",
        index=False,
    )
    os.replace(temporary, out_dir)
    print((out_dir / "FROZEN_STATUS.md").read_text(encoding="utf-8"))
    print(json.dumps(boundary, indent=2, ensure_ascii=False))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
