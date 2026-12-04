from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "reports_full" / "finance_dynamic_risk_contract_v1"
DEFAULT_OUT = ROOT / "reports_full" / "finance_tap_routecert_v1"
EPS = 1e-12
CHANNELS = ("total", "downside", "idiosyncratic")
ROLES = ("adapter_fit", "adapter_validation", "adapter_calibration")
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


@dataclass
class Day:
    source_time: pd.Timestamp
    role: str
    entities: np.ndarray
    board: np.ndarray
    current: np.ndarray
    target: np.ndarray
    signature: np.ndarray
    operator: sparse.csr_matrix


@dataclass
class TrajectoryResult:
    daily: pd.DataFrame
    entity: pd.DataFrame | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit development-only TAP-ROUTECERT: a non-degenerate learned "
            "task projector Pi=B^T B inside a sparse dynamic-risk posterior."
        )
    )
    parser.add_argument("--risk-contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--neighbor-k", type=int, default=6)
    parser.add_argument("--lambda-grid", type=str, default="1,10,30")
    parser.add_argument("--nu-grid", type=str, default="0.1,1,3")
    parser.add_argument("--rank-grid", type=str, default="1,2,3")
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260719)
    parser.add_argument("--cg-relative-tolerance", type=float, default=1e-8)
    parser.add_argument("--cg-absolute-tolerance", type=float, default=1e-10)
    parser.add_argument("--cg-maximum-iterations", type=int, default=400)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize(value: str) -> str:
    return re.sub(
        r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value.lower())
    ).strip("_")


def path_is_protected(path: Path) -> bool:
    value = normalize(str(path))
    return any(token in value for token in PROTECTED_TOKENS)


def parse_float_grid(value: str, name: str) -> list[float]:
    grid = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    if not grid or min(grid) < 0.0:
        raise ValueError(f"Invalid {name}: {value}")
    return grid


def parse_rank_grid(value: str) -> list[int]:
    grid = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not grid or min(grid) < 1 or max(grid) > len(CHANNELS):
        raise ValueError(f"Ranks must lie in [1,{len(CHANNELS)}]")
    return grid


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
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def setup_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("finance_tap_routecert")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def robust_standardize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    median = np.nanmedian(matrix, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(matrix - median), axis=0, keepdims=True)
    std = np.nanstd(matrix, axis=0, keepdims=True)
    scale = np.maximum(1.4826 * mad, std)
    scale = np.maximum(scale, EPS)
    result = (matrix - median) / scale
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def build_operator(
    board: np.ndarray,
    signature: np.ndarray,
    neighbor_k: int,
) -> sparse.csr_matrix:
    n_nodes = len(board)
    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for board_value in np.unique(board):
        indices = np.flatnonzero(board == board_value)
        if len(indices) <= 1:
            continue
        local = robust_standardize(signature[indices])
        k = min(neighbor_k + 1, len(indices))
        distances, neighbors = cKDTree(local).query(local, k=k)
        if k == 1:
            continue
        distances = np.asarray(distances)[:, 1:]
        neighbors = np.asarray(neighbors)[:, 1:]
        source = np.repeat(indices, distances.shape[1])
        target = indices[neighbors.reshape(-1)]
        distance = distances.reshape(-1)
        positive = distance[distance > EPS]
        scale = max(float(np.median(positive)) if len(positive) else 1.0, 0.1)
        weight = np.exp(-distance / scale)
        rows.extend([source, target])
        columns.extend([target, source])
        weights.extend([weight, weight])
    if not rows:
        return sparse.csr_matrix((n_nodes, n_nodes), dtype=np.float64)
    adjacency = sparse.coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
        shape=(n_nodes, n_nodes),
        dtype=np.float64,
    ).tocsr()
    adjacency.sum_duplicates()
    adjacency.setdiag(0.0)
    adjacency.eliminate_zeros()
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    positive = degree > EPS
    inv_sqrt = np.zeros_like(degree)
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    normalized = sparse.diags(inv_sqrt) @ adjacency @ sparse.diags(inv_sqrt)
    operator = sparse.diags(positive.astype(np.float64)) - normalized
    operator = operator.tocsr()
    operator.sum_duplicates()
    operator.eliminate_zeros()
    return operator


def load_days(contract_root: Path, neighbor_k: int, logger: logging.Logger) -> list[Day]:
    table = pd.read_parquet(contract_root / "development_risk_state_contract.parquet")
    table["source_time"] = pd.to_datetime(table["source_time"]).dt.normalize()
    required = {
        "source_time",
        "development_role",
        "entity_id",
        "board",
        "rolling_market_beta",
        *{f"U_{channel}" for channel in CHANNELS},
        *{f"Y_{channel}" for channel in CHANNELS},
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise KeyError(f"Risk contract missing: {missing}")
    protected = set(table["development_role"].astype(str).unique()) - {
        *ROLES,
        "embargo_fit_to_validation",
        "embargo_validation_to_calibration",
    }
    if protected:
        raise RuntimeError(f"Unexpected/protected roles entered memory: {protected}")
    days: list[Day] = []
    for source_time, group in table.groupby("source_time", sort=True):
        group = group.sort_values("entity_id", kind="mergesort")
        roles = group["development_role"].astype(str).unique()
        if len(roles) != 1:
            raise RuntimeError(f"Date has multiple roles: {source_time}")
        current = group[[f"U_{channel}" for channel in CHANNELS]].to_numpy(
            dtype=np.float64
        )
        target = group[[f"Y_{channel}" for channel in CHANNELS]].to_numpy(
            dtype=np.float64
        )
        signature = np.column_stack(
            [current, group["rolling_market_beta"].to_numpy(dtype=np.float64)]
        )
        finite = np.isfinite(current).all() and np.isfinite(target).all()
        finite = finite and np.isfinite(signature).all()
        if not finite:
            raise RuntimeError(f"Non-finite day: {source_time}")
        operator = build_operator(
            group["board"].astype(str).to_numpy(), signature, neighbor_k
        )
        days.append(
            Day(
                source_time=pd.Timestamp(source_time),
                role=str(roles[0]),
                entities=group["entity_id"].astype(str).to_numpy(),
                board=group["board"].astype(str).to_numpy(),
                current=current,
                target=target,
                signature=signature,
                operator=operator,
            )
        )
        if len(days) % 50 == 0:
            logger.info("Prepared %d risk operators", len(days))
    if len(days) < 10:
        raise RuntimeError("Too few risk days")
    return days


def transport_pair(
    current_entities: np.ndarray,
    previous_entities: np.ndarray,
    previous_state: np.ndarray,
    previous_diffusion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    previous_position = pd.Index(previous_entities).get_indexer(current_entities)
    retained = previous_position >= 0
    memory = np.zeros((len(current_entities), previous_state.shape[1]))
    diffusion = np.zeros_like(memory)
    memory[retained] = previous_state[previous_position[retained]]
    diffusion[retained] = previous_diffusion[previous_position[retained]]
    return previous_position, retained, memory, diffusion


def learn_alignment_matrix(
    days: list[Day],
) -> tuple[np.ndarray, list[np.ndarray], list[pd.Timestamp], int]:
    contributions: list[np.ndarray] = []
    dates: list[pd.Timestamp] = []
    row_count = 0
    previous: Day | None = None
    for day in days:
        if previous is not None and day.role == "adapter_fit":
            _, retained, memory, previous_diffusion = transport_pair(
                day.entities,
                previous.entities,
                previous.current,
                previous.operator.dot(previous.current),
            )
            omega = day.operator.dot(memory) - previous_diffusion
            structural_update = -day.operator.T.dot(omega)
            oracle_update = day.target - memory
            valid = retained & np.isfinite(oracle_update).all(axis=1)
            if valid.any():
                cross = structural_update[valid].T @ oracle_update[valid]
                symmetric = 0.5 * (cross + cross.T)
                contributions.append(symmetric / float(valid.sum()))
                dates.append(day.source_time)
                row_count += int(valid.sum())
        previous = day
    if not contributions:
        raise RuntimeError("No adapter_fit alignment contributions")
    matrix = np.mean(np.stack(contributions), axis=0)
    return 0.5 * (matrix + matrix.T), contributions, dates, row_count


def alignment_eigendecomposition(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], eigenvectors[:, order]


def projector_from_rank(eigenvectors: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    basis = eigenvectors[:, :rank].T
    projector = basis.T @ basis
    return basis, 0.5 * (projector + projector.T)


def solve_projected_posterior(
    operator: sparse.csr_matrix,
    current: np.ndarray,
    memory: np.ndarray,
    previous_diffusion: np.ndarray,
    basis: np.ndarray,
    lambda_value: float,
    nu_value: float,
    args: argparse.Namespace,
) -> tuple[np.ndarray, int]:
    projected_current = current @ basis.T
    projected_memory = memory @ basis.T
    projected_previous_diffusion = previous_diffusion @ basis.T
    projected_solution = np.empty_like(projected_current)
    nonconverged = 0
    n_nodes = len(current)

    def matvec(vector: np.ndarray) -> np.ndarray:
        return (
            (1.0 + lambda_value) * vector
            + nu_value * operator.T.dot(operator.dot(vector))
        )

    hessian = sparse_linalg.LinearOperator(
        (n_nodes, n_nodes), matvec=matvec, rmatvec=matvec, dtype=np.float64
    )
    for channel in range(basis.shape[0]):
        rhs = (
            projected_current[:, channel]
            + lambda_value * projected_memory[:, channel]
            + nu_value
            * operator.T.dot(projected_previous_diffusion[:, channel])
        )
        initial = (
            projected_current[:, channel]
            + lambda_value * projected_memory[:, channel]
        ) / (1.0 + lambda_value)
        solution, info = sparse_linalg.cg(
            hessian,
            rhs,
            x0=initial,
            rtol=args.cg_relative_tolerance,
            atol=args.cg_absolute_tolerance,
            maxiter=args.cg_maximum_iterations,
        )
        if info < 0:
            raise RuntimeError(f"CG failed with info={info}")
        nonconverged += int(info != 0)
        projected_solution[:, channel] = solution
    projector = basis.T @ basis
    current_null = current - current @ projector
    memory_null = memory - memory @ projector
    null_solution = (current_null + lambda_value * memory_null) / (
        1.0 + lambda_value
    )
    return projected_solution @ basis + null_solution, nonconverged


def run_trajectory(
    days: list[Day],
    basis: np.ndarray,
    lambda_value: float,
    nu_value: float,
    args: argparse.Namespace,
    keep_entity: bool,
) -> TrajectoryResult:
    projector = basis.T @ basis
    previous_entities: np.ndarray | None = None
    previous_state: np.ndarray | None = None
    previous_operator: sparse.csr_matrix | None = None
    rows: list[dict[str, Any]] = []
    entity_frames: list[pd.DataFrame] = []
    for day in days:
        n_nodes = len(day.entities)
        if previous_entities is None:
            retained = np.zeros(n_nodes, dtype=bool)
            memory = np.zeros_like(day.current)
            previous_diffusion = np.zeros_like(day.current)
            operator_defect = np.nan
        else:
            previous_position, retained, memory, previous_diffusion = transport_pair(
                day.entities,
                previous_entities,
                previous_state,
                previous_operator.dot(previous_state),
            )
            transport = sparse.csr_matrix(
                (
                    np.ones(int(retained.sum())),
                    (np.flatnonzero(retained), previous_position[retained]),
                ),
                shape=(n_nodes, len(previous_entities)),
            )
            defect = day.operator @ transport - transport @ previous_operator
            operator_defect = float(np.sqrt(defect.multiply(defect).sum()))
        omega = day.operator.dot(memory) - previous_diffusion
        z = nu_value * day.operator.T.dot(omega @ projector)
        b = memory - day.current
        gradient = b + z
        posterior, nonconverged = solve_projected_posterior(
            day.operator,
            day.current,
            memory,
            previous_diffusion,
            basis,
            lambda_value,
            nu_value,
            args,
        )
        compatibility = day.operator.dot(posterior) - previous_diffusion
        stationarity = (
            posterior
            - day.current
            + lambda_value * (posterior - memory)
            + nu_value * day.operator.T.dot(compatibility @ projector)
        )
        displacement = float(np.linalg.norm(posterior - memory))
        gradient_norm = float(np.linalg.norm(gradient))
        m_lower = 1.0 + lambda_value
        m_upper = 1.0 + lambda_value + 4.0 * nu_value
        lower = gradient_norm / m_upper
        upper = gradient_norm / m_lower
        valid = retained & np.isfinite(day.target).all(axis=1)
        metrics: dict[str, float] = {}
        for name, state in (
            ("retrieve", memory),
            ("current", day.current),
            ("posterior", posterior),
        ):
            error = state[valid] - day.target[valid]
            metrics[f"{name}_mae"] = (
                float(np.mean(np.abs(error))) if valid.any() else np.nan
            )
            metrics[f"{name}_mse"] = (
                float(np.mean(error**2)) if valid.any() else np.nan
            )
        rows.append(
            {
                "source_time": day.source_time,
                "development_role": day.role,
                "nodes": n_nodes,
                "retained_nodes": int(retained.sum()),
                "operator_nnz": int(day.operator.nnz),
                "operator_defect_fro": operator_defect,
                "omega_fro": float(np.linalg.norm(omega)),
                "z_fro": float(np.linalg.norm(z)),
                "b_fro": float(np.linalg.norm(b)),
                "gradient_fro": gradient_norm,
                "posterior_displacement": displacement,
                "posterior_lower_bound": lower,
                "posterior_upper_bound": upper,
                "posterior_lower_slack": displacement - lower,
                "posterior_upper_slack": upper - displacement,
                "stationarity_error": float(np.linalg.norm(stationarity)),
                "cg_nonconverged_channels": nonconverged,
                **metrics,
            }
        )
        if keep_entity:
            omega_norm = np.linalg.norm(omega, axis=1)
            z_norm = np.linalg.norm(z, axis=1)
            b_norm = np.linalg.norm(b, axis=1)
            displacement_norm = np.linalg.norm(posterior - memory, axis=1)
            frame = pd.DataFrame(
                {
                    "source_time": day.source_time,
                    "development_role": day.role,
                    "entity_id": day.entities,
                    "retained": retained,
                    "omega_norm": omega_norm,
                    "z_norm": z_norm,
                    "b_norm": b_norm,
                    "displacement_norm": displacement_norm,
                    "conditional_certificate": (b_norm + z_norm) / m_lower,
                    "retrieve_future_mae": np.mean(
                        np.abs(memory - day.target), axis=1
                    ),
                    "current_future_mae": np.mean(
                        np.abs(day.current - day.target), axis=1
                    ),
                    "posterior_future_mae": np.mean(
                        np.abs(posterior - day.target), axis=1
                    ),
                }
            )
            for index, channel in enumerate(CHANNELS):
                frame[f"memory_{channel}"] = memory[:, index]
                frame[f"current_{channel}"] = day.current[:, index]
                frame[f"posterior_{channel}"] = posterior[:, index]
                frame[f"target_{channel}"] = day.target[:, index]
            entity_frames.append(frame)
        previous_entities = day.entities
        previous_state = posterior
        previous_operator = day.operator
    entity = pd.concat(entity_frames, ignore_index=True) if keep_entity else None
    return TrajectoryResult(pd.DataFrame(rows), entity)


def summarize(
    result: TrajectoryResult,
    rank: int,
    lambda_value: float,
    nu_value: float,
) -> dict[str, Any]:
    daily = result.daily
    row: dict[str, Any] = {
        "rank": rank,
        "lambda": lambda_value,
        "nu": nu_value,
        "bound_violations": int(
            (
                (daily["posterior_lower_slack"] < -1e-7)
                | (daily["posterior_upper_slack"] < -1e-7)
            ).sum()
        ),
        "stationarity_max_error": float(daily["stationarity_error"].max()),
        "cg_nonconverged_channels": int(
            daily["cg_nonconverged_channels"].sum()
        ),
    }
    for role in ROLES:
        subset = daily.loc[daily["development_role"] == role]
        for metric in (
            "retrieve_mae",
            "current_mae",
            "posterior_mae",
            "retrieve_mse",
            "current_mse",
            "posterior_mse",
        ):
            row[f"{role}_{metric}"] = float(subset[metric].mean())
    row["validation_gain_over_retrieve"] = (
        row["adapter_validation_retrieve_mae"]
        - row["adapter_validation_posterior_mae"]
    )
    row["validation_gain_over_current"] = (
        row["adapter_validation_current_mae"]
        - row["adapter_validation_posterior_mae"]
    )
    return row


def bootstrap_projector_error(
    contributions: list[np.ndarray],
    reference_matrix: np.ndarray,
    rank: int,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    eigenvalues, eigenvectors = alignment_eigendecomposition(reference_matrix)
    _, reference = projector_from_rank(eigenvectors, rank)
    if rank == len(CHANNELS):
        gap = np.inf
        return pd.DataFrame(
            [{"replicate": 0, "matrix_error": 0.0, "projector_error": 0.0}]
        ), {
            "eigen_gap": float("inf"),
            "matrix_error_q95": 0.0,
            "projector_error_q95": 0.0,
            "davis_kahan_projector_error_upper": 0.0,
        }
    gap = float(eigenvalues[rank - 1] - eigenvalues[rank])
    stack = np.stack(contributions)
    rng = np.random.default_rng(seed)
    rows = []
    for replicate in range(replicates):
        sample = rng.integers(0, len(stack), size=len(stack))
        matrix = np.mean(stack[sample], axis=0)
        values, vectors = alignment_eigendecomposition(matrix)
        del values
        _, projector = projector_from_rank(vectors, rank)
        rows.append(
            {
                "replicate": replicate,
                "matrix_error": float(
                    np.linalg.norm(matrix - reference_matrix, ord=2)
                ),
                "projector_error": float(
                    np.linalg.norm(projector - reference, ord=2)
                ),
            }
        )
    table = pd.DataFrame(rows)
    matrix_q95 = float(table["matrix_error"].quantile(0.95))
    projector_q95 = float(table["projector_error"].quantile(0.95))
    dk_upper = min(2.0, 2.0 * matrix_q95 / max(gap, EPS))
    return table, {
        "eigen_gap": gap,
        "matrix_error_q95": matrix_q95,
        "projector_error_q95": projector_q95,
        "davis_kahan_projector_error_upper": dk_upper,
    }


def main() -> None:
    args = parse_args()
    contract_root = resolve(args.risk_contract)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(f"Output already exists: {out_dir}, {temporary}")
    if path_is_protected(contract_root) or path_is_protected(out_dir):
        raise RuntimeError("Protected path refused")
    source_summary = json.loads(
        (contract_root / "summary.json").read_text(encoding="utf-8")
    )
    if source_summary["decision"] != "GO_FIT_TAP_ROUTECERT_DEVELOPMENT_ONLY":
        raise RuntimeError(f"Risk contract gate failed: {source_summary['decision']}")
    temporary.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(temporary / "audit.log")
    lambda_grid = parse_float_grid(args.lambda_grid, "lambda grid")
    nu_grid = parse_float_grid(args.nu_grid, "nu grid")
    rank_grid = parse_rank_grid(args.rank_grid)
    logger.info(
        "Start TAP-ROUTECERT: lambda=%s nu=%s rank=%s",
        lambda_grid,
        nu_grid,
        rank_grid,
    )
    days = load_days(contract_root, args.neighbor_k, logger)
    role_counts = pd.Series([day.role for day in days]).value_counts()
    for role in ROLES:
        if role_counts.get(role, 0) == 0:
            raise RuntimeError(f"No {role} dates")

    alignment, contributions, contribution_dates, fit_rows = learn_alignment_matrix(days)
    eigenvalues, eigenvectors = alignment_eigendecomposition(alignment)
    pd.DataFrame(
        {
            "component": np.arange(1, len(CHANNELS) + 1),
            "eigenvalue": eigenvalues,
            **{
                f"loading_{channel}": eigenvectors[index]
                for index, channel in enumerate(CHANNELS)
            },
        }
    ).to_csv(temporary / "task_alignment_eigendecomposition.csv", index=False)

    grid_rows: list[dict[str, Any]] = []
    # Nonstructural candidates are explicit competitors, not rank-zero projectors.
    empty_basis = np.zeros((0, len(CHANNELS)), dtype=np.float64)
    for lambda_value in lambda_grid:
        result = run_trajectory(
            days, empty_basis, lambda_value, 0.0, args, keep_entity=False
        )
        grid_rows.append(summarize(result, 0, lambda_value, 0.0))
    for rank in rank_grid:
        basis, _ = projector_from_rank(eigenvectors, rank)
        for lambda_value in lambda_grid:
            for nu_value in nu_grid:
                result = run_trajectory(
                    days,
                    basis,
                    lambda_value,
                    nu_value,
                    args,
                    keep_entity=False,
                )
                row = summarize(result, rank, lambda_value, nu_value)
                grid_rows.append(row)
                logger.info(
                    "rank=%d lambda=%.6g nu=%.6g validation_mae=%.10g "
                    "gain_retrieve=%.10g gain_current=%.10g",
                    rank,
                    lambda_value,
                    nu_value,
                    row["adapter_validation_posterior_mae"],
                    row["validation_gain_over_retrieve"],
                    row["validation_gain_over_current"],
                )
    grid = pd.DataFrame(grid_rows).sort_values(
        ["adapter_validation_posterior_mae", "rank", "nu", "lambda"],
        kind="mergesort",
    ).reset_index(drop=True)
    grid.to_csv(temporary / "hyperparameter_grid.csv", index=False)
    selected = grid.iloc[0]
    selected_rank = int(selected["rank"])
    selected_lambda = float(selected["lambda"])
    selected_nu = float(selected["nu"])
    if selected_rank > 0:
        selected_basis, selected_projector = projector_from_rank(
            eigenvectors, selected_rank
        )
    else:
        selected_basis = empty_basis
        selected_projector = np.zeros((len(CHANNELS), len(CHANNELS)))
    selected_result = run_trajectory(
        days,
        selected_basis,
        selected_lambda,
        selected_nu,
        args,
        keep_entity=True,
    )
    selected_summary = summarize(
        selected_result,
        selected_rank,
        selected_lambda,
        selected_nu,
    )
    selected_result.daily.to_csv(
        temporary / "selected_daily_mechanism.csv", index=False
    )
    assert selected_result.entity is not None
    selected_result.entity.to_parquet(
        temporary / "selected_entity_certificate.parquet", index=False
    )
    np.savez_compressed(
        temporary / "frozen_task_projector.npz",
        channels=np.asarray(CHANNELS),
        alignment_matrix=alignment,
        alignment_eigenvalues=eigenvalues,
        alignment_eigenvectors=eigenvectors,
        selected_basis=selected_basis,
        selected_projector=selected_projector,
        contribution_dates=np.asarray(contribution_dates, dtype="datetime64[ns]"),
    )

    if selected_rank > 0:
        bootstrap, projection_error = bootstrap_projector_error(
            contributions,
            alignment,
            selected_rank,
            args.bootstrap_replicates,
            args.bootstrap_seed,
        )
    else:
        bootstrap = pd.DataFrame(
            [{"replicate": 0, "matrix_error": 0.0, "projector_error": 0.0}]
        )
        projection_error = {
            "eigen_gap": 0.0,
            "matrix_error_q95": 0.0,
            "projector_error_q95": 0.0,
            "davis_kahan_projector_error_upper": 0.0,
        }
    bootstrap.to_csv(temporary / "task_projector_bootstrap.csv", index=False)

    same_lambda_nonstructural = grid.loc[
        (grid["rank"] == 0)
        & np.isclose(grid["lambda"], selected_lambda)
        & np.isclose(grid["nu"], 0.0)
    ]
    if len(same_lambda_nonstructural) == 1:
        structural_gain = float(
            same_lambda_nonstructural.iloc[0][
                "adapter_validation_posterior_mae"
            ]
            - selected_summary["adapter_validation_posterior_mae"]
        )
    else:
        structural_gain = np.nan
    checks = {
        "development_only": True,
        "no_test_performance_read": True,
        "projector_is_symmetric": bool(
            np.allclose(selected_projector, selected_projector.T, atol=1e-10)
        ),
        "projector_is_idempotent": bool(
            np.allclose(
                selected_projector @ selected_projector,
                selected_projector,
                atol=1e-8,
            )
        ),
        "projector_trace_equals_rank": bool(
            np.isclose(np.trace(selected_projector), selected_rank, atol=1e-8)
        ),
        "zero_posterior_bound_violations": selected_summary["bound_violations"]
        == 0,
        "stationarity_within_tolerance": selected_summary[
            "stationarity_max_error"
        ]
        <= 1e-5,
        "all_cg_solves_converged": selected_summary[
            "cg_nonconverged_channels"
        ]
        == 0,
    }
    empirical_checks = {
        "nonzero_task_projector_selected": selected_rank > 0,
        "nonzero_structure_selected": selected_nu > 0.0,
        "posterior_beats_retrieve_on_validation": selected_summary[
            "validation_gain_over_retrieve"
        ]
        > 0.0,
        "posterior_beats_current_risk_on_validation": selected_summary[
            "validation_gain_over_current"
        ]
        > 0.0,
        "structure_beats_same_lambda_nonstructural": bool(
            np.isfinite(structural_gain) and structural_gain > 0.0
        ),
        "learned_projector_is_strict_low_rank": 0 < selected_rank < len(CHANNELS),
        "positive_selected_alignment_eigenvalue": bool(
            selected_rank > 0 and eigenvalues[selected_rank - 1] > 0.0
        ),
    }
    if all(checks.values()) and all(empirical_checks.values()):
        decision = "GO_TAP_ROUTECERT_DEVELOPMENT_ONLY_CALIBRATION_REQUIRED"
    elif all(checks.values()) and selected_rank == len(CHANNELS):
        decision = "BOUNDARY_FULL_RANK_IDENTITY_SELECTED_NO_TASK_SUBSPACE_GAIN"
    elif all(checks.values()):
        decision = "NO_GO_TAP_TASK_ALIGNMENT_NOT_ESTABLISHED"
    else:
        decision = "BLOCKED_TAP_MECHANISM_CHECK_FAILURE"
    output_summary = {
        "created_utc": utc_now(),
        "algorithm": "TAP-ROUTECERT (Task-Aligned Projected ROUTECERT)",
        "decision": decision,
        "scope": (
            "Development-only dynamic-risk posterior. The task projector was "
            "fit only from maturity-safe adapter_fit risk targets; validation "
            "selected rank/lambda/nu; calibration was not used for model selection."
        ),
        "fresh_lockbox_status": "NO_FRESH_LOCKBOX_IDENTIFIED_FROM_EXISTING_ASSETS",
        "risk_channels": list(CHANNELS),
        "task_projector": "Pi=B^T B with B B^T=I_r",
        "anti_collapse_constraints": [
            "Pi is an orthogonal projector",
            "trace(Pi)=rank",
            "rank is selected from {1,2,3}; rank zero is only an explicit baseline",
        ],
        "alignment_objective": (
            "Top eigenspace of the symmetric fit-only cross moment between "
            "the unit structural correction -L^T Omega and the matured oracle "
            "risk correction Y-PM_prev."
        ),
        "selected_rank": selected_rank,
        "selected_lambda": selected_lambda,
        "selected_nu": selected_nu,
        "selected_projector": selected_projector.tolist(),
        "alignment_eigenvalues": eigenvalues.tolist(),
        "fit_alignment_entity_rows": fit_rows,
        "validation_gain_over_retrieve": selected_summary[
            "validation_gain_over_retrieve"
        ],
        "validation_gain_over_current": selected_summary[
            "validation_gain_over_current"
        ],
        "structural_gain_over_same_lambda_nonstructural": structural_gain,
        "projector_error_budget": projection_error,
        "projector_error_to_z_rule": (
            "epsilon_z,Pi <= nu ||L|| ||Omega|| "
            "epsilon_Pi with ||L||<=2 for normalized Laplacians"
        ),
        "checks": checks,
        "empirical_checks": empirical_checks,
        "selected_metrics": selected_summary,
        "dates": len(days),
        "entity_rows": int(len(selected_result.entity)),
        "operator": (
            "Sparse symmetric normalized Laplacian of within-board KNN in "
            "causal total/downside/idiosyncratic risk plus market-beta space"
        ),
        "transport": (
            "Rectangular stable-ticker identity; births map to zero and task "
            "evaluation uses retained entities"
        ),
        "forbidden_claim": (
            "fresh lockbox, deployment-ready risk certificate, return direction, "
            "portfolio utility, or action selection"
        ),
    }
    write_json(temporary / "summary.json", output_summary)
    status = [
        "# Finance TAP-ROUTECERT v1",
        "",
        f"Created at: {output_summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "Evidence status: **DEVELOPMENT ONLY; NO FRESH LOCKBOX**",
        "",
        f"- Selected task rank: {selected_rank}",
        f"- Selected lambda: {selected_lambda}",
        f"- Selected nu: {selected_nu}",
        "- Validation gain over Retrieve: "
        f"{selected_summary['validation_gain_over_retrieve']}",
        "- Validation gain over current causal risk: "
        f"{selected_summary['validation_gain_over_current']}",
        "- Structural gain over same-lambda nonstructural posterior: "
        f"{structural_gain}",
        f"- Posterior-bound violations: {selected_summary['bound_violations']}",
        "",
        "TAP-ROUTECERT learns a non-degenerate task subspace on adapter_fit, "
        "freezes it, and inserts the resulting projector into the exact "
        "compatibility posterior and z certificate. Validation selects only "
        "rank/lambda/nu. Calibration and a genuinely fresh lockbox remain required.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    manifest_rows = []
    for path in sorted(temporary.iterdir()):
        if path.is_file():
            manifest_rows.append({"file": path.name, "sha256": sha256_file(path)})
    pd.DataFrame(manifest_rows).to_csv(
        temporary / "output_sha256.csv", index=False
    )
    temporary.replace(out_dir)
    logger.info("TAP-ROUTECERT complete: %s", out_dir)
    print(json.dumps(output_summary, indent=2, ensure_ascii=False))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
