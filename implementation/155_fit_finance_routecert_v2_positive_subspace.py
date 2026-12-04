from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "reports_full" / "finance_dynamic_risk_contract_v1"
DEFAULT_OUT = ROOT / "reports_full" / "finance_routecert_v2_positive_subspace"
DEFAULT_V1_HELPER = Path(__file__).with_name("152_fit_finance_tap_routecert_v1.py")
EPS = 1e-12
PROTECTED_TOKENS = {
    "lockbox",
    "untouched",
    "outer",
    "heldout",
    "held_out",
    "holdout",
    "confirmatory",
    "final_test",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Development-only finance ROUTECERT v2 retrofit. Learn a variable-"
            "rank positive task subspace using a fit-only moving-block bootstrap "
            "threshold; use identity/base ROUTECERT fallback when no direction "
            "survives. No test, lockbox, action utility, or return direction is read."
        )
    )
    parser.add_argument("--risk-contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--v1-helper", type=Path, default=DEFAULT_V1_HELPER)
    parser.add_argument("--neighbor-k", type=int, default=6)
    parser.add_argument("--lambda-grid", type=str, default="0,0.1,0.3,1,3,10")
    parser.add_argument("--nu-grid", type=str, default="0.1,0.3,1,3,10")
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260719)
    parser.add_argument("--bootstrap-block-length", type=int, default=10)
    parser.add_argument("--threshold-quantile", type=float, default=0.95)
    parser.add_argument("--threshold-multiplier", type=float, default=1.0)
    parser.add_argument("--cg-relative-tolerance", type=float, default=1e-8)
    parser.add_argument("--cg-absolute-tolerance", type=float, default=1e-10)
    parser.add_argument("--cg-maximum-iterations", type=int, default=400)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize(value: str) -> str:
    import re

    return re.sub(
        r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value.lower())
    ).strip("_")


def path_is_protected(path: Path) -> bool:
    value = normalize(str(path))
    return any(token in value for token in PROTECTED_TOKENS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def setup_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("finance_routecert_v2_positive_subspace")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def load_v1_helper(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("finance_tap_v1_helper", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load helper module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    required = {
        "load_days",
        "learn_alignment_matrix",
        "alignment_eigendecomposition",
        "projector_from_rank",
        "run_trajectory",
        "summarize",
    }
    missing = sorted(name for name in required if not hasattr(module, name))
    if missing:
        raise RuntimeError(f"Helper missing required functions: {missing}")
    return module


def parse_grid(value: str, name: str) -> list[float]:
    result = sorted(
        {float(item.strip()) for item in value.split(",") if item.strip()}
    )
    if not result or min(result) < 0.0:
        raise ValueError(f"Invalid {name}: {value}")
    return result


def circular_block_indices(
    rng: np.random.Generator,
    length: int,
    block_length: int,
) -> np.ndarray:
    if length <= 0:
        raise ValueError("length must be positive")
    block_length = min(max(1, block_length), length)
    pieces: list[np.ndarray] = []
    count = 0
    while count < length:
        start = int(rng.integers(0, length))
        block = (start + np.arange(block_length)) % length
        pieces.append(block)
        count += len(block)
    return np.concatenate(pieces)[:length]


def fit_only_alignment_error_budget(
    contributions: list[np.ndarray],
    reference: np.ndarray,
    replicates: int,
    seed: int,
    block_length: int,
    quantile: float,
) -> tuple[pd.DataFrame, float]:
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    if not 0.5 < quantile < 1.0:
        raise ValueError("threshold quantile must lie strictly between 0.5 and 1")
    stack = np.stack(contributions).astype(np.float64)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for replicate in range(replicates):
        indices = circular_block_indices(
            rng,
            length=len(stack),
            block_length=block_length,
        )
        estimate = np.mean(stack[indices], axis=0)
        estimate = 0.5 * (estimate + estimate.T)
        rows.append(
            {
                "replicate": replicate,
                "matrix_error_op": float(np.linalg.norm(estimate - reference, ord=2)),
                "matrix_error_fro": float(
                    np.linalg.norm(estimate - reference, ord="fro")
                ),
            }
        )
    table = pd.DataFrame(rows)
    budget = float(table["matrix_error_op"].quantile(quantile))
    return table, budget


def bootstrap_projector_diagnostic(
    contributions: list[np.ndarray],
    reference_projector: np.ndarray,
    threshold: float,
    replicates: int,
    seed: int,
    block_length: int,
) -> pd.DataFrame:
    stack = np.stack(contributions).astype(np.float64)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for replicate in range(replicates):
        indices = circular_block_indices(
            rng,
            length=len(stack),
            block_length=block_length,
        )
        matrix = np.mean(stack[indices], axis=0)
        matrix = 0.5 * (matrix + matrix.T)
        values, vectors = np.linalg.eigh(matrix)
        order = np.argsort(values)[::-1]
        values = values[order]
        vectors = vectors[:, order]
        rank = int(np.sum(values > threshold))
        if rank:
            basis = vectors[:, :rank]
            projector = basis @ basis.T
        else:
            projector = np.zeros_like(matrix)
        rows.append(
            {
                "replicate": replicate,
                "selected_rank": rank,
                "projector_error_op": float(
                    np.linalg.norm(projector - reference_projector, ord=2)
                ),
                "leading_eigenvalue": float(values[0]),
                "smallest_selected_eigenvalue": (
                    float(values[rank - 1]) if rank else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    contract_root = resolve(args.risk_contract)
    out_dir = resolve(args.out_dir)
    helper_path = resolve(args.v1_helper)
    if path_is_protected(contract_root) or path_is_protected(out_dir):
        raise RuntimeError("Protected path refused")
    if not helper_path.exists():
        raise FileNotFoundError(helper_path)
    if not contract_root.exists():
        raise FileNotFoundError(contract_root)
    source_summary = json.loads(
        (contract_root / "summary.json").read_text(encoding="utf-8")
    )
    if source_summary.get("decision") != "GO_FIT_TAP_ROUTECERT_DEVELOPMENT_ONLY":
        raise RuntimeError(
            f"Risk contract gate failed: {source_summary.get('decision')}"
        )
    horizon_sessions = int(source_summary.get("horizon_sessions", 0))
    if horizon_sessions <= 0:
        raise RuntimeError("Source contract has no valid maturity horizon")
    if args.bootstrap_block_length < horizon_sessions:
        raise ValueError(
            "The moving-block length cannot be shorter than the frozen "
            f"risk horizon ({horizon_sessions} sessions)"
        )
    if args.threshold_multiplier < 1.0:
        raise ValueError(
            "threshold-multiplier must be at least one; the selection "
            "threshold cannot be smaller than the fit-only error radius"
        )
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output already exists: {out_dir}; use --overwrite")
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(temporary / "audit.log")
    helper = load_v1_helper(helper_path)
    lambda_grid = parse_grid(args.lambda_grid, "lambda grid")
    nu_grid = parse_grid(args.nu_grid, "nu grid")
    logger.info(
        "Finance ROUTECERT v2 start: lambda=%s nu=%s bootstrap=%d block=%d",
        lambda_grid,
        nu_grid,
        args.bootstrap_replicates,
        args.bootstrap_block_length,
    )

    days = helper.load_days(contract_root, args.neighbor_k, logger)
    role_counts = pd.Series([day.role for day in days]).value_counts()
    for role in helper.ROLES:
        if int(role_counts.get(role, 0)) == 0:
            raise RuntimeError(f"No {role} dates")
    alignment, contributions, contribution_dates, fit_rows = (
        helper.learn_alignment_matrix(days)
    )
    eigenvalues, eigenvectors = helper.alignment_eigendecomposition(alignment)
    bootstrap, raw_error_budget = fit_only_alignment_error_budget(
        contributions=contributions,
        reference=alignment,
        replicates=args.bootstrap_replicates,
        seed=args.bootstrap_seed,
        block_length=args.bootstrap_block_length,
        quantile=args.threshold_quantile,
    )
    threshold = args.threshold_multiplier * raw_error_budget
    selected_rank = int(np.sum(eigenvalues > threshold))
    channels = tuple(helper.CHANNELS)
    if selected_rank > 0:
        selected_basis, selected_projector = helper.projector_from_rank(
            eigenvectors, selected_rank
        )
    else:
        selected_basis = np.zeros((0, len(channels)), dtype=np.float64)
        selected_projector = np.zeros(
            (len(channels), len(channels)), dtype=np.float64
        )
    bootstrap_projector = bootstrap_projector_diagnostic(
        contributions=contributions,
        reference_projector=selected_projector,
        threshold=threshold,
        replicates=args.bootstrap_replicates,
        seed=args.bootstrap_seed + 1,
        block_length=args.bootstrap_block_length,
    )
    bootstrap.to_csv(temporary / "fit_alignment_block_bootstrap.csv", index=False)
    bootstrap_projector.to_csv(
        temporary / "fit_projector_block_bootstrap.csv", index=False
    )
    pd.DataFrame(
        {
            "component": np.arange(1, len(channels) + 1),
            "eigenvalue": eigenvalues,
            "fit_only_threshold": threshold,
            "selected": eigenvalues > threshold,
            **{
                f"loading_{channel}": eigenvectors[index]
                for index, channel in enumerate(channels)
            },
        }
    ).to_csv(temporary / "task_alignment_eigendecomposition.csv", index=False)

    # The rank and task geometry are fit-only. Validation may select only the
    # posterior strengths. The explicit nu=0 trajectory remains a competitor.
    grid_rows: list[dict[str, Any]] = []
    empty_basis = np.zeros((0, len(channels)), dtype=np.float64)
    for lambda_value in lambda_grid:
        result = helper.run_trajectory(
            days,
            empty_basis,
            lambda_value,
            0.0,
            args,
            keep_entity=False,
        )
        row = helper.summarize(result, 0, lambda_value, 0.0)
        row["candidate"] = "base_nonstructural"
        grid_rows.append(row)
    if selected_rank > 0:
        for lambda_value in lambda_grid:
            for nu_value in nu_grid:
                result = helper.run_trajectory(
                    days,
                    selected_basis,
                    lambda_value,
                    nu_value,
                    args,
                    keep_entity=False,
                )
                row = helper.summarize(
                    result,
                    selected_rank,
                    lambda_value,
                    nu_value,
                )
                row["candidate"] = "positive_task_subspace"
                grid_rows.append(row)
                logger.info(
                    "rank=%d lambda=%.6g nu=%.6g validation_mse=%.10g",
                    selected_rank,
                    lambda_value,
                    nu_value,
                    row["adapter_validation_posterior_mse"],
                )
    grid = pd.DataFrame(grid_rows).sort_values(
        ["adapter_validation_posterior_mse", "candidate", "nu", "lambda"],
        kind="mergesort",
    ).reset_index(drop=True)
    grid.to_csv(temporary / "hyperparameter_grid.csv", index=False)
    selected = grid.iloc[0]
    final_rank = int(selected["rank"])
    final_lambda = float(selected["lambda"])
    final_nu = float(selected["nu"])
    final_basis = selected_basis if final_rank > 0 and final_nu > 0.0 else empty_basis
    final_projector = (
        selected_projector
        if final_rank > 0 and final_nu > 0.0
        else np.zeros_like(selected_projector)
    )
    final_result = helper.run_trajectory(
        days,
        final_basis,
        final_lambda,
        final_nu,
        args,
        keep_entity=True,
    )
    final_metrics = helper.summarize(
        final_result,
        final_rank,
        final_lambda,
        final_nu,
    )
    final_result.daily.to_csv(
        temporary / "selected_daily_mechanism.csv", index=False
    )
    if final_result.entity is None:
        raise RuntimeError("Entity certificate was not produced")
    final_result.entity.to_parquet(
        temporary / "selected_entity_certificate.parquet", index=False
    )
    np.savez_compressed(
        temporary / "frozen_positive_task_subspace.npz",
        channels=np.asarray(channels),
        alignment_matrix=alignment,
        alignment_eigenvalues=eigenvalues,
        alignment_eigenvectors=eigenvectors,
        fit_only_error_budget=np.asarray(raw_error_budget),
        fit_only_threshold=np.asarray(threshold),
        fit_selected_rank=np.asarray(selected_rank),
        selected_basis=selected_basis,
        selected_projector=selected_projector,
        final_basis=final_basis,
        final_projector=final_projector,
        contribution_dates=np.asarray(contribution_dates, dtype="datetime64[ns]"),
    )

    same_lambda_base = grid.loc[
        (grid["candidate"] == "base_nonstructural")
        & np.isclose(grid["lambda"], final_lambda)
        & np.isclose(grid["nu"], 0.0)
    ]
    same_lambda_base_mse = (
        float(same_lambda_base.iloc[0]["adapter_validation_posterior_mse"])
        if len(same_lambda_base) == 1
        else np.nan
    )
    structural_mse_gain = (
        same_lambda_base_mse
        - float(final_metrics["adapter_validation_posterior_mse"])
        if np.isfinite(same_lambda_base_mse)
        else np.nan
    )
    validation_gain_over_retrieve_mse = float(
        final_metrics["adapter_validation_retrieve_mse"]
        - final_metrics["adapter_validation_posterior_mse"]
    )
    validation_gain_over_current_mse = float(
        final_metrics["adapter_validation_current_mse"]
        - final_metrics["adapter_validation_posterior_mse"]
    )
    checks = {
        "development_only": True,
        "no_test_or_lockbox_performance_read": True,
        "rank_selected_fit_only": True,
        "threshold_selected_fit_only": True,
        "projector_symmetric": bool(
            np.allclose(selected_projector, selected_projector.T, atol=1e-10)
        ),
        "projector_idempotent": bool(
            np.allclose(
                selected_projector @ selected_projector,
                selected_projector,
                atol=1e-8,
            )
        ),
        "selected_eigenvalues_above_threshold": bool(
            selected_rank == 0
            or np.all(eigenvalues[:selected_rank] > threshold)
        ),
        "unselected_eigenvalues_not_above_threshold": bool(
            selected_rank == len(eigenvalues)
            or np.all(eigenvalues[selected_rank:] <= threshold)
        ),
        "zero_posterior_bound_violations": int(final_metrics["bound_violations"])
        == 0,
        "stationarity_within_tolerance": float(
            final_metrics["stationarity_max_error"]
        )
        <= 1e-5,
        "all_cg_solves_converged": int(
            final_metrics["cg_nonconverged_channels"]
        )
        == 0,
    }
    selected_structural_model = bool(final_rank > 0 and final_nu > 0.0)
    nu_at_upper_grid_boundary = bool(
        selected_structural_model and np.isclose(final_nu, max(nu_grid))
    )
    lambda_at_upper_grid_boundary = bool(
        np.isclose(final_lambda, max(lambda_grid))
    )
    empirical_go_conditions = {
        "positive_task_subspace_identified": selected_rank > 0,
        "structural_model_selected": selected_structural_model,
        "posterior_beats_retrieve_on_validation_mse": (
            validation_gain_over_retrieve_mse > 0.0
        ),
        "posterior_beats_current_on_validation_mse": (
            validation_gain_over_current_mse > 0.0
        ),
        "structure_beats_same_lambda_nonstructural_on_validation_mse": bool(
            np.isfinite(structural_mse_gain) and structural_mse_gain > 0.0
        ),
        "nu_not_at_upper_grid_boundary": not nu_at_upper_grid_boundary,
        "lambda_not_at_upper_grid_boundary": not lambda_at_upper_grid_boundary,
    }
    if not all(checks.values()):
        decision = "BLOCKED_MECHANISM_OR_PROTOCOL_CHECK_FAILURE"
    elif selected_rank == 0:
        decision = "BOUNDARY_NO_POSITIVE_TASK_SUBSPACE_BASE_ROUTECERT_ONLY"
    elif final_rank == 0 or final_nu == 0.0:
        decision = "BOUNDARY_POSITIVE_SUBSPACE_FOUND_BUT_STRUCTURE_NOT_SELECTED"
    elif structural_mse_gain <= 0.0:
        decision = "BOUNDARY_STRUCTURE_NO_VALIDATION_PROPER_SCORE_GAIN"
    elif (
        validation_gain_over_retrieve_mse <= 0.0
        or validation_gain_over_current_mse <= 0.0
    ):
        decision = "BOUNDARY_POSTERIOR_DOES_NOT_BEAT_ALL_PRIMARY_BASELINES"
    elif nu_at_upper_grid_boundary or lambda_at_upper_grid_boundary:
        decision = "BOUNDARY_HYPERPARAMETER_GRID_EDGE_REACHED"
    else:
        decision = "GO_FINANCE_V2_DEVELOPMENT_ONLY_CALIBRATION_REQUIRED"
    calibration_metrics = {
        key: value
        for key, value in final_metrics.items()
        if key.startswith("adapter_calibration_")
    }
    summary = {
        "created_utc": utc_now(),
        "algorithm": "ROUTECERT v2 positive task-subspace retrofit",
        "decision": decision,
        "scope": (
            "Development-only maturity-safe dynamic-risk inference. Task "
            "geometry and its moving-block bootstrap threshold use adapter_fit "
            "only; validation selects lambda/nu by MSE; calibration is reported "
            "without retuning. No protected performance was read."
        ),
        "fresh_lockbox_status": "NO_FRESH_LOCKBOX_IDENTIFIED_FROM_EXISTING_ASSETS",
        "risk_endpoint": (
            "five-session future total/downside/idiosyncratic log-volatility; "
            "validation selection uses squared error as a proper conditional-mean score"
        ),
        "task_geometry_status": (
            "empirical moving-block-bootstrap positive subspace; not a "
            "distribution-free time-series confidence theorem"
        ),
        "fit_only_alignment_error_budget": raw_error_budget,
        "fit_only_threshold": threshold,
        "fit_only_selected_rank": selected_rank,
        "alignment_eigenvalues": eigenvalues.tolist(),
        "final_rank": final_rank,
        "final_lambda": final_lambda,
        "final_nu": final_nu,
        "validation_gain_over_retrieve_mse": validation_gain_over_retrieve_mse,
        "validation_gain_over_current_mse": validation_gain_over_current_mse,
        "structural_gain_over_same_lambda_nonstructural_mse": structural_mse_gain,
        "nu_at_upper_grid_boundary": nu_at_upper_grid_boundary,
        "lambda_at_upper_grid_boundary": lambda_at_upper_grid_boundary,
        "empirical_go_conditions": empirical_go_conditions,
        "calibration_metrics_without_retuning": calibration_metrics,
        "bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
            "moving_block_length": args.bootstrap_block_length,
            "threshold_quantile": args.threshold_quantile,
            "threshold_multiplier": args.threshold_multiplier,
            "selected_rank_frequency": {
                str(int(key)): int(value)
                for key, value in bootstrap_projector["selected_rank"]
                .value_counts()
                .sort_index()
                .items()
            },
            "projector_error_q95": float(
                bootstrap_projector["projector_error_op"].quantile(0.95)
            ),
        },
        "fit_alignment_entity_rows": int(fit_rows),
        "dates": len(days),
        "entity_rows": int(len(final_result.entity)),
        "checks": checks,
        "final_metrics": final_metrics,
        "source_contract": str(contract_root),
        "source_contract_sha256": sha256_file(contract_root / "summary.json"),
        "v1_helper": str(helper_path),
        "v1_helper_sha256": sha256_file(helper_path),
        "limitations": [
            "The current state dimension is the existing three-risk contract, not the final d>3 graph encoder required by the full finance v2 protocol.",
            "The task threshold is an empirical moving-block bootstrap radius, not a finite-sample dependent-series theorem.",
            "Existing assets provide no fresh prospective lockbox.",
            "No return-direction, portfolio, trading-action, or deployment claim is supported.",
        ],
    }
    write_json(temporary / "summary.json", summary)
    status_lines = [
        "# Finance ROUTECERT v2 positive-subspace retrofit",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "Evidence status: **DEVELOPMENT ONLY; NO FRESH LOCKBOX**",
        "",
        f"- Fit-only threshold: {threshold:.12g}",
        f"- Fit-only selected rank: {selected_rank}",
        f"- Final lambda: {final_lambda:.12g}",
        f"- Final nu: {final_nu:.12g}",
        f"- Validation MSE gain over Retrieve: {validation_gain_over_retrieve_mse:.12g}",
        f"- Validation MSE gain over current risk: {validation_gain_over_current_mse:.12g}",
        f"- Structural MSE gain over same-lambda nonstructural: {structural_mse_gain:.12g}",
        f"- Nu at upper grid boundary: {nu_at_upper_grid_boundary}",
        f"- Lambda at upper grid boundary: {lambda_at_upper_grid_boundary}",
        "",
        "This script removes the fixed-rank/full-rank ambiguity. It selects only ",
        "directions above a fit-only moving-block bootstrap threshold and safely ",
        "falls back when none survives. It is an honest three-risk-state retrofit, ",
        "not yet the final higher-dimensional graph-memory finance experiment.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n",
        encoding="utf-8",
    )
    write_json(
        temporary / "environment.json",
        {
            "created_utc": utc_now(),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    manifest: list[dict[str, Any]] = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(manifest).to_csv(temporary / "output_sha256.csv", index=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
