from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRAPH_ROOT = ROOT / "reports_full" / "finance_routecert_v4_graph_memory_adapter"
DEFAULT_OUT = ROOT / "reports_full" / "finance_task_quotient_decision_v1"
EPS = 1e-12
PROTECTED = (
    "test",
    "lockbox",
    "heldout",
    "held_out",
    "outer",
    "untouched",
    "confirmatory",
)


@dataclass
class Day:
    source_time: pd.Timestamp
    role: str
    entities: np.ndarray
    previous_positions: np.ndarray
    operator: sparse.csr_matrix
    current_evidence: np.ndarray
    future_target: np.ndarray
    old_transported_memory: np.ndarray
    old_posterior_state: np.ndarray
    background_basis_max: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Development-only finance-native quotient graph-memory posterior "
            "and reliability-aware portfolio decision diagnostic."
        )
    )
    parser.add_argument("--graph-root", type=Path, default=DEFAULT_GRAPH_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--background-ranks", default="0,1,2,4")
    parser.add_argument("--background-filter-steps", type=int, default=8)
    parser.add_argument("--kappa-grid", default="0,0.1,0.3,1,3")
    parser.add_argument("--lambda-value", type=float, default=None)
    parser.add_argument("--nu-value", type=float, default=None)
    parser.add_argument("--inner-validation-fraction", type=float, default=0.20)
    parser.add_argument("--rebalance-stride", type=int, default=5)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0)
    parser.add_argument("--cvar-alpha", type=float, default=0.90)
    parser.add_argument("--risk-aversion", type=float, default=0.50)
    parser.add_argument("--drawdown-aversion", type=float, default=0.25)
    parser.add_argument("--cg-relative-tolerance", type=float, default=1e-8)
    parser.add_argument("--cg-maximum-iterations", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected(path: Path, label: str) -> None:
    lowered = str(path).lower()
    if any(token in lowered for token in PROTECTED):
        raise RuntimeError(f"Refusing protected {label}: {path}")


def parse_int_grid(value: str) -> list[int]:
    result = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not result or min(result) < 0:
        raise ValueError(f"Invalid integer grid: {value}")
    return result


def parse_float_grid(value: str) -> list[float]:
    result = sorted(
        {float(item.strip()) for item in value.split(",") if item.strip()}
    )
    if not result or min(result) < 0.0:
        raise ValueError(f"Invalid float grid: {value}")
    return result


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def configure_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("finance_task_quotient_decision")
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


def q_apply(vector: np.ndarray, basis: np.ndarray) -> np.ndarray:
    if basis.shape[1] == 0:
        return np.asarray(vector, dtype=np.float64).copy()
    return vector - basis @ (basis.T @ vector)


def p_apply(vector: np.ndarray, previous_positions: np.ndarray) -> np.ndarray:
    result = np.zeros(len(previous_positions), dtype=np.float64)
    retained = previous_positions >= 0
    result[retained] = vector[previous_positions[retained]]
    return result


def canonicalize_basis(vectors: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis with deterministic column signs."""
    vectors = np.asarray(vectors, dtype=np.float64)
    q, _ = np.linalg.qr(vectors, mode="reduced")
    for column in range(q.shape[1]):
        pivot = int(np.argmax(np.abs(q[:, column])))
        if q[pivot, column] < 0.0:
            q[:, column] *= -1.0
    return q


def deterministic_cosine_block(n: int, rank: int) -> np.ndarray:
    grid = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    block = np.empty((n, rank), dtype=np.float64)
    block[:, 0] = 1.0
    for column in range(1, rank):
        block[:, column] = np.cos(np.pi * column * grid)
    return canonicalize_basis(block)


def transport_background_start(
    previous_basis: np.ndarray | None,
    previous_positions: np.ndarray,
    rank: int,
) -> np.ndarray:
    n = len(previous_positions)
    deterministic = deterministic_cosine_block(n, rank)
    if previous_basis is None or previous_basis.shape[1] < rank:
        return deterministic
    transported = np.zeros((n, rank), dtype=np.float64)
    retained = previous_positions >= 0
    transported[retained] = previous_basis[previous_positions[retained], :rank]
    # A small deterministic component supplies new entities and prevents rank
    # loss after births/deaths.  It contains no performance information.
    return canonicalize_basis(transported + 1e-3 * deterministic)


def operator_filtered_background_basis(
    operator: sparse.csr_matrix,
    maximum_rank: int,
    initial_basis: np.ndarray | None,
    filter_steps: int,
) -> np.ndarray:
    n = operator.shape[0]
    maximum_rank = min(maximum_rank, max(0, n - 2))
    if maximum_rank == 0:
        return np.zeros((n, 0), dtype=np.float64)
    if filter_steps <= 0:
        raise ValueError("background_filter_steps must be positive")
    symmetric = sparse.csr_matrix(0.5 * (operator + operator.T))
    basis = (
        deterministic_cosine_block(n, maximum_rank)
        if initial_basis is None
        else canonicalize_basis(initial_basis[:, :maximum_rank])
    )
    # ||A||_infinity upper-bounds the spectral radius for this symmetric
    # operator.  Thus I-A/rho is a stable low-pass filter for the PSD graph
    # Laplacian contract.  Fixed iterations give deterministic linear sparse
    # complexity and avoid a data-dependent convergence stopping rule.
    spectral_upper = float(np.max(np.asarray(abs(symmetric).sum(axis=1)).ravel()))
    if spectral_upper <= EPS:
        return basis
    for _ in range(filter_steps):
        basis = basis - symmetric.dot(basis) / spectral_upper
        basis = canonicalize_basis(basis)
    # Rayleigh--Ritz rotation changes only coordinates within the learned
    # nuisance subspace and makes the output order deterministic.
    reduced = basis.T @ symmetric.dot(basis)
    values, rotation = np.linalg.eigh(0.5 * (reduced + reduced.T))
    basis = basis @ rotation[:, np.argsort(values)]
    return canonicalize_basis(basis)


def load_days(
    graph_root: Path,
    maximum_rank: int,
    filter_steps: int,
    logger: logging.Logger,
) -> list[Day]:
    entity_path = graph_root / "selected_entity_contract.parquet"
    operator_path = graph_root / "selected_operator_contract.npz"
    if not entity_path.exists() or not operator_path.exists():
        raise FileNotFoundError(
            f"Expected {entity_path.name} and {operator_path.name} in {graph_root}"
        )
    entity = pd.read_parquet(entity_path)
    entity["source_time"] = pd.to_datetime(entity["source_time"]).dt.normalize()
    with np.load(operator_path, allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    source_times = pd.to_datetime(arrays["source_times"]).normalize()
    roles = arrays["development_roles"].astype(str)
    entity_offsets = arrays["entity_offsets"].astype(np.int64)
    indptr_offsets = arrays["indptr_offsets"].astype(np.int64)
    index_offsets = arrays["index_offsets"].astype(np.int64)
    days: list[Day] = []
    for index, source_time in enumerate(source_times):
        entity_start, entity_end = entity_offsets[index : index + 2]
        indptr_start, indptr_end = indptr_offsets[index : index + 2]
        index_start, index_end = index_offsets[index : index + 2]
        entities = arrays["entities"][entity_start:entity_end].astype(str)
        previous_positions = arrays["previous_positions"][entity_start:entity_end].astype(
            np.int64
        )
        indptr = arrays["laplacian_indptr"][indptr_start:indptr_end].astype(np.int64)
        indices = arrays["laplacian_indices"][index_start:index_end].astype(np.int32)
        data = arrays["laplacian_data"][index_start:index_end].astype(np.float64)
        operator = sparse.csr_matrix(
            (data, indices, indptr), shape=(len(entities), len(entities))
        )
        group = entity.loc[entity["source_time"].eq(source_time)].copy()
        if len(group) != len(entities):
            raise RuntimeError(
                f"Entity/operator row mismatch at {source_time}: {len(group)} vs {len(entities)}"
            )
        order_lookup = {str(value): position for position, value in enumerate(group["entity_id"])}
        try:
            order = [order_lookup[str(value)] for value in entities]
        except KeyError as exc:
            raise RuntimeError(f"Entity alignment failure at {source_time}: {exc}") from exc
        group = group.iloc[order].reset_index(drop=True)
        day = Day(
            source_time=pd.Timestamp(source_time),
            role=str(roles[index]),
            entities=entities,
            previous_positions=previous_positions,
            operator=operator,
            current_evidence=group["current_evidence"].to_numpy(dtype=np.float64),
            future_target=group["future_target_development_only"].to_numpy(
                dtype=np.float64
            ),
            old_transported_memory=group["transported_memory"].to_numpy(
                dtype=np.float64
            ),
            old_posterior_state=group["posterior_state"].to_numpy(dtype=np.float64),
        )
        previous_basis = days[-1].background_basis_max if days else None
        initial_basis = transport_background_start(
            previous_basis,
            previous_positions,
            maximum_rank,
        )
        day.background_basis_max = operator_filtered_background_basis(
            operator,
            maximum_rank,
            initial_basis,
            filter_steps,
        )
        orthogonality_error = np.linalg.norm(
            day.background_basis_max.T @ day.background_basis_max
            - np.eye(maximum_rank),
            ord=2,
        )
        if not np.isfinite(orthogonality_error) or orthogonality_error > 1e-9:
            raise RuntimeError(
                f"Background basis orthogonality failure at {source_time}: "
                f"{orthogonality_error:.3e}"
            )
        days.append(day)
        if (index + 1) % 50 == 0 or index + 1 == len(source_times):
            logger.info("Prepared operator backgrounds: %d/%d", index + 1, len(source_times))
    return days


def solve_residual_posterior(
    operator: sparse.csr_matrix,
    basis: np.ndarray,
    current_residual: np.ndarray,
    transported_residual: np.ndarray,
    target_diffusion: np.ndarray,
    lambda_value: float,
    nu_value: float,
    relative_tolerance: float,
    maximum_iterations: int,
) -> tuple[np.ndarray, int, float]:
    def lq(vector: np.ndarray) -> np.ndarray:
        return q_apply(operator.dot(q_apply(vector, basis)), basis)

    def lq_t(vector: np.ndarray) -> np.ndarray:
        return q_apply(operator.T.dot(q_apply(vector, basis)), basis)

    rhs = (
        current_residual
        + lambda_value * transported_residual
        + nu_value * lq_t(target_diffusion)
    )

    def matvec(vector: np.ndarray) -> np.ndarray:
        return (
            (1.0 + lambda_value) * vector
            + nu_value * lq_t(lq(vector))
        )

    linear_operator = sparse_linalg.LinearOperator(
        shape=operator.shape, matvec=matvec, dtype=np.float64
    )
    initial = (
        current_residual + lambda_value * transported_residual
    ) / max(1.0 + lambda_value, EPS)
    solution, info = sparse_linalg.cg(
        linear_operator,
        rhs,
        x0=initial,
        rtol=relative_tolerance,
        atol=1e-11,
        maxiter=maximum_iterations,
    )
    stationarity = float(np.linalg.norm(matvec(solution) - rhs))
    return q_apply(np.asarray(solution), basis), int(info), stationarity


def run_trajectory(
    days: list[Day],
    rank: int,
    lambda_value: float,
    nu_value: float,
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    previous_state: np.ndarray | None = None
    previous_operator: sparse.csr_matrix | None = None
    previous_basis: np.ndarray | None = None
    for day_index, day in enumerate(days):
        if day.background_basis_max is None:
            raise RuntimeError("Missing finance background basis")
        basis = day.background_basis_max[:, :rank]
        background_current = day.current_evidence - q_apply(day.current_evidence, basis)
        current_residual = q_apply(day.current_evidence, basis)
        if previous_state is None or previous_operator is None or previous_basis is None:
            transported_full = day.current_evidence.copy()
            transported_residual = current_residual.copy()
            target_diffusion = q_apply(day.operator.dot(current_residual), basis)
            omega = np.zeros_like(current_residual)
            z = np.zeros_like(current_residual)
            leakage = np.zeros_like(current_residual)
            residual_star = current_residual.copy()
            cg_info = 0
            stationarity = 0.0
        else:
            transported_full = p_apply(previous_state, day.previous_positions)
            previous_residual = q_apply(previous_state, previous_basis)
            transported_residual = q_apply(
                p_apply(previous_residual, day.previous_positions), basis
            )
            previous_diffusion_q = q_apply(
                previous_operator.dot(previous_residual), previous_basis
            )
            target_diffusion = q_apply(
                p_apply(previous_diffusion_q, day.previous_positions), basis
            )

            def lq_current(vector: np.ndarray) -> np.ndarray:
                return q_apply(day.operator.dot(q_apply(vector, basis)), basis)

            omega = lq_current(transported_residual) - target_diffusion
            z = nu_value * q_apply(day.operator.T.dot(omega), basis)
            full_projected = q_apply(
                day.operator.dot(transported_full)
                - p_apply(
                    previous_operator.dot(previous_state),
                    day.previous_positions,
                ),
                basis,
            )
            leakage = full_projected - omega
            residual_star, cg_info, stationarity = solve_residual_posterior(
                day.operator,
                basis,
                current_residual,
                transported_residual,
                target_diffusion,
                lambda_value,
                nu_value,
                args.cg_relative_tolerance,
                args.cg_maximum_iterations,
            )
        posterior_state = background_current + residual_star
        certificate = np.abs(z) + np.abs(leakage)
        rows.append(
            pd.DataFrame(
                {
                    "source_time": day.source_time,
                    "development_role": day.role,
                    "entity_id": day.entities,
                    "background_rank": rank,
                    "current_evidence": day.current_evidence,
                    "future_target": day.future_target,
                    "retrieve_state": transported_full,
                    "old_full_posterior_state": day.old_posterior_state,
                    "quotient_posterior_state": posterior_state,
                    "quotient_omega": omega,
                    "quotient_z": z,
                    "background_total_leakage": leakage,
                    "entity_certificate": certificate,
                    "cg_info": cg_info,
                    "stationarity_error": stationarity,
                }
            )
        )
        previous_state = posterior_state
        previous_operator = day.operator
        previous_basis = basis
    return pd.concat(rows, ignore_index=True)


def portfolio_weights(
    score: np.ndarray,
    certificate: np.ndarray | None,
    kappa: float,
) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    standardized = (score - np.mean(score)) / max(float(np.std(score)), 1e-8)
    if certificate is not None and kappa > 0.0:
        ranks = pd.Series(certificate).rank(pct=True, method="average").to_numpy(
            dtype=np.float64
        )
        standardized = standardized * np.exp(-kappa * ranks)
    standardized -= np.mean(standardized)
    denominator = float(np.sum(np.abs(standardized)))
    if denominator <= EPS:
        return np.zeros_like(standardized)
    return standardized / denominator


def empirical_cvar(losses: np.ndarray, alpha: float) -> float:
    losses = np.sort(np.asarray(losses, dtype=np.float64))
    count = max(1, int(math.ceil((1.0 - alpha) * len(losses))))
    return float(np.mean(losses[-count:]))


def maximum_drawdown(returns: np.ndarray) -> float:
    cumulative = np.concatenate([[0.0], np.cumsum(np.asarray(returns, dtype=np.float64))])
    running_peak = np.maximum.accumulate(cumulative)
    return float(np.max(running_peak - cumulative))


def evaluate_portfolio(
    table: pd.DataFrame,
    role: str,
    score_column: str,
    certificate_column: str | None,
    kappa: float,
    args: argparse.Namespace,
) -> tuple[dict[str, float], pd.DataFrame]:
    role_table = table.loc[table["development_role"].eq(role)].copy()
    dates = sorted(role_table["source_time"].unique())[:: args.rebalance_stride]
    previous_weights: dict[str, float] = {}
    rows = []
    cost_rate = args.transaction_cost_bps / 10000.0
    for source_time in dates:
        group = role_table.loc[role_table["source_time"].eq(source_time)].copy()
        group = group.sort_values("entity_id", kind="mergesort")
        certificate = (
            group[certificate_column].to_numpy(dtype=np.float64)
            if certificate_column is not None
            else None
        )
        weights = portfolio_weights(
            group[score_column].to_numpy(dtype=np.float64), certificate, kappa
        )
        entity_ids = group["entity_id"].astype(str).to_numpy()
        previous_aligned = np.asarray(
            [previous_weights.get(entity_id, 0.0) for entity_id in entity_ids],
            dtype=np.float64,
        )
        disappeared = sum(
            abs(weight)
            for entity_id, weight in previous_weights.items()
            if entity_id not in set(entity_ids)
        )
        turnover = float(np.sum(np.abs(weights - previous_aligned)) + disappeared)
        gross_return = float(
            np.dot(weights, group["future_target"].to_numpy(dtype=np.float64))
        )
        net_return = gross_return - cost_rate * turnover
        rows.append(
            {
                "source_time": source_time,
                "gross_return": gross_return,
                "turnover": turnover,
                "transaction_cost": cost_rate * turnover,
                "net_return": net_return,
            }
        )
        previous_weights = {
            entity_id: float(weight) for entity_id, weight in zip(entity_ids, weights)
        }
    series = pd.DataFrame(rows)
    returns = series["net_return"].to_numpy(dtype=np.float64)
    losses = -returns
    standard_deviation = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    cvar = empirical_cvar(losses, args.cvar_alpha)
    drawdown = maximum_drawdown(returns)
    metrics = {
        "dates": int(len(series)),
        "mean_net_return": float(np.mean(returns)),
        "net_return_std": standard_deviation,
        "mean_over_std": float(np.mean(returns) / max(standard_deviation, EPS)),
        "cvar_loss": cvar,
        "maximum_drawdown": drawdown,
        "mean_turnover": float(series["turnover"].mean()),
        "cumulative_net_return_additive": float(np.sum(returns)),
        "selection_utility": float(
            np.mean(returns)
            - args.risk_aversion * cvar
            - args.drawdown_aversion * drawdown
        ),
    }
    return metrics, series


def main() -> None:
    args = parse_args()
    graph_root = resolve(args.graph_root)
    out_dir = resolve(args.out_dir)
    for label, path in (("graph root", graph_root), ("output", out_dir)):
        refuse_protected(path, label)
    summary_path = graph_root / "summary.json"
    for path in (
        summary_path,
        graph_root / "selected_entity_contract.parquet",
        graph_root / "selected_operator_contract.npz",
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    lambda_value = float(
        args.lambda_value
        if args.lambda_value is not None
        else source_summary["selected_lambda"]
    )
    nu_value = float(
        args.nu_value if args.nu_value is not None else source_summary["selected_nu"]
    )
    ranks = parse_int_grid(args.background_ranks)
    kappas = parse_float_grid(args.kappa_grid)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_dir}; use --overwrite")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(temporary / "audit.log")
    logger.info(
        "Finance quotient decision start: ranks=%s lambda=%.6g nu=%.6g",
        ranks,
        lambda_value,
        nu_value,
    )
    days = load_days(
        graph_root,
        max(ranks),
        args.background_filter_steps,
        logger,
    )
    role_counts = pd.Series([day.role for day in days]).value_counts().to_dict()
    for role in ("adapter_fit", "adapter_validation", "adapter_calibration"):
        if role_counts.get(role, 0) == 0:
            raise RuntimeError(f"Missing finance role: {role}")
    trajectories = []
    for rank in ranks:
        logger.info("Run quotient graph-memory trajectory rank=%d", rank)
        trajectory = run_trajectory(days, rank, lambda_value, nu_value, args)
        trajectories.append(trajectory)
    all_entities = pd.concat(trajectories, ignore_index=True)
    if not (all_entities["cg_info"] == 0).all():
        raise RuntimeError("At least one quotient posterior CG solve failed")
    fit_dates = sorted(
        all_entities.loc[
            all_entities["development_role"].eq("adapter_fit"), "source_time"
        ].unique()
    )
    cut = max(
        1,
        min(
            len(fit_dates) - 1,
            int(math.floor((1.0 - args.inner_validation_fraction) * len(fit_dates))),
        ),
    )
    selection_dates = set(fit_dates[cut:])
    selection_table = all_entities.loc[
        all_entities["source_time"].isin(selection_dates)
    ].copy()
    selection_table["development_role"] = "inner_fit_selection"
    selection_rows = []
    for rank in ranks:
        rank_table = selection_table.loc[selection_table["background_rank"].eq(rank)]
        for kappa in kappas:
            metrics, _ = evaluate_portfolio(
                rank_table,
                "inner_fit_selection",
                "quotient_posterior_state",
                "entity_certificate",
                kappa,
                args,
            )
            selection_rows.append(
                {"background_rank": rank, "kappa": kappa, **metrics}
            )
    selection = pd.DataFrame(selection_rows).sort_values(
        ["selection_utility", "cvar_loss", "maximum_drawdown", "background_rank", "kappa"],
        ascending=[False, True, True, True, True],
        kind="mergesort",
    )
    selected_rank = int(selection.iloc[0]["background_rank"])
    selected_kappa = float(selection.iloc[0]["kappa"])
    selected_entities = all_entities.loc[
        all_entities["background_rank"].eq(selected_rank)
    ].copy()
    validation_rows = []
    portfolio_series_rows = []
    for strategy, score_column, certificate_column, kappa in (
        ("current_evidence", "current_evidence", None, 0.0),
        ("transported_retrieve", "retrieve_state", None, 0.0),
        ("old_full_posterior", "old_full_posterior_state", None, 0.0),
        ("quotient_posterior", "quotient_posterior_state", None, 0.0),
        (
            "task_quotient_robust",
            "quotient_posterior_state",
            "entity_certificate",
            selected_kappa,
        ),
    ):
        metrics, series = evaluate_portfolio(
            selected_entities,
            "adapter_validation",
            score_column,
            certificate_column,
            kappa,
            args,
        )
        validation_rows.append(
            {
                "strategy": strategy,
                "background_rank": selected_rank,
                "kappa": kappa,
                **metrics,
            }
        )
        series["strategy"] = strategy
        portfolio_series_rows.append(series)
    validation = pd.DataFrame(validation_rows)
    series = pd.concat(portfolio_series_rows, ignore_index=True)
    lookup = validation.set_index("strategy")
    robust = lookup.loc["task_quotient_robust"]
    current = lookup.loc["current_evidence"]
    old = lookup.loc["old_full_posterior"]
    robust_improves_current_tail = bool(
        robust["cvar_loss"] < current["cvar_loss"]
        and robust["maximum_drawdown"] < current["maximum_drawdown"]
    )
    robust_improves_old_utility = bool(
        robust["selection_utility"] > old["selection_utility"]
    )
    hard_checks = {
        "development_only": True,
        "no_test_or_lockbox_performance_read": True,
        "actual_sparse_operator_used": True,
        "rectangular_entity_transport_used": True,
        "background_rank_selected_inner_fit_only": True,
        "kappa_selected_inner_fit_only": True,
        "all_cg_solves_converged": bool((all_entities["cg_info"] == 0).all()),
        "stationarity_finite": bool(
            np.isfinite(all_entities["stationarity_error"]).all()
        ),
        "nonoverlapping_rebalance_stride_not_shorter_than_horizon": bool(
            args.rebalance_stride >= 5
        ),
    }
    if all(hard_checks.values()) and robust_improves_current_tail and robust_improves_old_utility:
        decision = "GO_FINANCE_TASK_QUOTIENT_DECISION_DEVELOPMENT_ONLY"
    elif all(hard_checks.values()) and robust_improves_current_tail:
        decision = "BOUNDARY_FINANCE_TAIL_IMPROVES_BUT_UTILITY_NOT_ESTABLISHED"
    elif all(hard_checks.values()):
        decision = "BOUNDARY_FINANCE_TASK_QUOTIENT_NO_TAIL_INCREMENT"
    else:
        decision = "BLOCKED_FINANCE_TASK_QUOTIENT_HARD_CHECK"
    selection.to_csv(temporary / "inner_fit_rank_kappa_selection.csv", index=False)
    validation.to_csv(temporary / "validation_portfolio_metrics.csv", index=False)
    series.to_csv(temporary / "validation_portfolio_series.csv", index=False)
    all_entities.to_parquet(
        temporary / "task_quotient_entity_contract.parquet", index=False
    )
    summary = {
        "created_utc": utc_now(),
        "scope": (
            "Finance development-only graph-memory and portfolio diagnostic; "
            "no test, lockbox, action-utility test, or protected performance was read."
        ),
        "decision": decision,
        "lambda": lambda_value,
        "nu": nu_value,
        "background_basis_method": (
            "rectangular-transport warm start followed by a fixed-step "
            "deterministic sparse diffusion low-pass filter"
        ),
        "background_filter_steps": int(args.background_filter_steps),
        "selected_background_rank": selected_rank,
        "selected_kappa": selected_kappa,
        "selection_role": "chronological tail of adapter_fit only",
        "rebalance_stride": args.rebalance_stride,
        "transaction_cost_bps": args.transaction_cost_bps,
        "cvar_alpha": args.cvar_alpha,
        "role_date_counts": role_counts,
        "hard_checks": hard_checks,
        "robust_improves_current_tail_on_validation": robust_improves_current_tail,
        "robust_improves_old_posterior_utility_on_validation": robust_improves_old_utility,
        "validation_metrics": validation_rows,
        "claim_boundary": (
            "Development-only evidence. The portfolio is a frozen research long-short "
            "decision layer with explicit costs and non-overlapping five-session targets; "
            "it is not a deployment or fresh-lockbox claim."
        ),
    }
    write_json(temporary / "summary.json", summary)
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(
            [
                "# Finance task-conditioned quotient ROUTECERT v1",
                "",
                f"Created at: {summary['created_utc']}",
                "",
                f"Decision: **{decision}**",
                f"Selected background rank: {selected_rank}",
                f"Selected reliability kappa: {selected_kappa}",
                "",
                "Evidence status: development only; no fresh lockbox.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    source_rows = []
    for path in (
        summary_path,
        graph_root / "selected_entity_contract.parquet",
        graph_root / "selected_operator_contract.npz",
    ):
        source_rows.append({"file": str(path), "sha256": sha256_file(path)})
    pd.DataFrame(source_rows).to_csv(temporary / "source_sha256.csv", index=False)
    output_rows = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            output_rows.append(
                {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    pd.DataFrame(output_rows).to_csv(temporary / "output_sha256.csv", index=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
