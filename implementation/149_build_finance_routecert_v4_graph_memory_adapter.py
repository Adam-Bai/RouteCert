from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT_CONTRACT = (
    ROOT
    / "reports_full"
    / "finance_routecert_v4_input_contract"
)

DEFAULT_OUT = (
    ROOT
    / "reports_full"
    / "finance_routecert_v4_graph_memory_adapter"
)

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

EPS = 1e-12


@dataclass
class DayData:
    source_time: pd.Timestamp
    role: str
    entities: np.ndarray
    current_evidence: np.ndarray
    target: np.ndarray
    board: np.ndarray
    rolling_mean: np.ndarray
    rolling_volatility: np.ndarray
    operator: sparse.csr_matrix


@dataclass
class DayResult:
    source_time: pd.Timestamp
    role: str
    entities: np.ndarray
    retained: np.ndarray
    previous_position: np.ndarray
    current_evidence: np.ndarray
    target: np.ndarray
    transported_memory: np.ndarray
    posterior_state: np.ndarray
    b: np.ndarray
    omega: np.ndarray
    z: np.ndarray
    operator_defect_fro: float
    gradient_norm: float
    displacement: float
    posterior_lower_bound: float
    posterior_upper_bound: float
    stationarity_error: float
    retrieve_mae: float
    retrieve_mse: float
    posterior_mae: float
    posterior_mse: float
    posterior_objective_excess: float
    cg_info: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a development-only Finance ROUTECERT V4 graph-memory "
            "adapter with exact model-internal L, P, state, omega, z, and "
            "posterior quantities. Test rows are filtered at Parquet read."
        )
    )
    parser.add_argument(
        "--input-contract",
        type=Path,
        default=DEFAULT_INPUT_CONTRACT,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
    )
    parser.add_argument(
        "--lookback-sessions",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--neighbor-k",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--lambda-grid",
        type=str,
        default="0,0.1,1,10",
    )
    parser.add_argument(
        "--nu-grid",
        type=str,
        default="0,0.1,1",
    )
    parser.add_argument(
        "--maximum-entities",
        type=int,
        default=0,
        help="Zero uses all development entities; smoke defaults to 800.",
    )
    parser.add_argument(
        "--smoke-dates-per-role",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--cg-relative-tolerance",
        type=float,
        default=1e-9,
    )
    parser.add_argument(
        "--cg-absolute-tolerance",
        type=float,
        default=1e-11,
    )
    parser.add_argument(
        "--cg-maximum-iterations",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260719,
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path.resolve()
    return (Path.cwd() / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize(value: str) -> str:
    return re.sub(
        r"_+",
        "_",
        re.sub(r"[^a-z0-9]+", "_", value.lower()),
    ).strip("_")


def path_is_protected(path: Path) -> bool:
    value = normalize(str(path))
    return any(token in value for token in PROTECTED_TOKENS)


def parse_grid(value: str, name: str) -> list[float]:
    result = sorted(
        {
            float(item.strip())
            for item in value.split(",")
            if item.strip()
        }
    )
    if not result or min(result) < 0.0:
        raise ValueError(f"Invalid {name}: {value}")
    return result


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
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")


def setup_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("finance_routecert_v4_adapter")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)sZ %(levelname)s %(message)s"
    )
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def parquet_schema(path: Path) -> dict[str, str]:
    try:
        import pyarrow.parquet as pq

        schema = pq.read_schema(path)
        return {
            str(name): str(schema.field(name).type)
            for name in schema.names
        }
    except Exception as exc:
        raise RuntimeError(
            f"Metadata-only Parquet schema read failed for {path}: {exc!r}"
        ) from exc


def parquet_filter_value(dtype: str, value: pd.Timestamp) -> Any:
    lowered = dtype.lower()
    if "timestamp" in lowered:
        return value.to_pydatetime()
    if "date" in lowered:
        return value.date()
    if "string" in lowered:
        return value.date().isoformat()
    raise RuntimeError(
        f"Unsupported date dtype for safe filtered read: {dtype}"
    )


def read_development_predictions(
    path: Path,
    columns: list[str],
) -> pd.DataFrame:
    table = pd.read_parquet(
        path,
        columns=columns,
        filters=[("split", "==", "development")],
    )
    if "split" not in table:
        raise RuntimeError("Prediction split column was not read")
    values = set(table["split"].astype(str).unique())
    if values != {"development"}:
        raise RuntimeError(
            f"Protected/non-development rows entered memory: {values}"
        )
    return table


def read_market_history(
    path: Path,
    columns: list[str],
    minimum_date: pd.Timestamp,
    maximum_date: pd.Timestamp,
) -> pd.DataFrame:
    schema = parquet_schema(path)
    date_dtype = schema["Date"]
    lower = parquet_filter_value(date_dtype, minimum_date)
    upper = parquet_filter_value(date_dtype, maximum_date)
    table = pd.read_parquet(
        path,
        columns=columns,
        filters=[
            ("Date", ">=", lower),
            ("Date", "<=", upper),
        ],
    )
    table["Date"] = pd.to_datetime(
        table["Date"],
        errors="coerce",
    ).dt.normalize()
    if table["Date"].min() < minimum_date:
        raise RuntimeError("Market lower-date filter was not respected")
    if table["Date"].max() > maximum_date:
        raise RuntimeError("Market upper-date filter was not respected")
    return table


def choose_smoke_dates(
    manifest: pd.DataFrame,
    per_role: int,
) -> set[pd.Timestamp]:
    selected: set[pd.Timestamp] = set()
    for role in (
        "adapter_fit",
        "adapter_validation",
        "adapter_calibration",
    ):
        values = manifest.loc[
            manifest["development_role"] == role,
            "source_time",
        ].sort_values()
        if len(values) < per_role:
            raise RuntimeError(
                f"Not enough {role} dates for smoke mode"
            )
        positions = np.linspace(
            0,
            len(values) - 1,
            per_role,
        ).round().astype(int)
        selected.update(pd.Timestamp(value) for value in values.iloc[positions])
    # Include the immediate chronological predecessor when available so the
    # first sampled role date has a genuine transport pair.
    all_dates = manifest["source_time"].sort_values().tolist()
    index = {pd.Timestamp(value): i for i, value in enumerate(all_dates)}
    extra: set[pd.Timestamp] = set()
    for value in selected:
        position = index[value]
        if position > 0:
            extra.add(pd.Timestamp(all_dates[position - 1]))
    return selected | extra


def rolling_operator_features(
    market: pd.DataFrame,
    lookback: int,
) -> pd.DataFrame:
    market = (
        market.sort_values(["Ticker", "Date"])
        .reset_index(drop=True)
        .copy()
    )
    market["Daily_Return"] = pd.to_numeric(
        market["Daily_Return"],
        errors="coerce",
    )
    grouped = market.groupby("Ticker", sort=False)["Daily_Return"]
    shifted = grouped.shift(1)
    market["rolling_mean"] = (
        shifted.groupby(market["Ticker"])
        .rolling(lookback, min_periods=max(5, lookback // 2))
        .mean()
        .reset_index(level=0, drop=True)
    )
    market["rolling_volatility"] = (
        shifted.groupby(market["Ticker"])
        .rolling(lookback, min_periods=max(5, lookback // 2))
        .std(ddof=0)
        .reset_index(level=0, drop=True)
    )
    return market[
        [
            "Date",
            "Ticker",
            "rolling_mean",
            "rolling_volatility",
        ]
    ]


def robust_standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    scale = max(1.4826 * mad, np.nanstd(values), EPS)
    result = (values - median) / scale
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def build_operator(
    board: np.ndarray,
    rolling_mean: np.ndarray,
    rolling_volatility: np.ndarray,
    neighbor_k: int,
) -> sparse.csr_matrix:
    n_nodes = len(board)
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    data_parts: list[np.ndarray] = []
    board = np.asarray(board).astype(str)
    for board_value in np.unique(board):
        indices = np.flatnonzero(board == board_value)
        if len(indices) <= 1:
            continue
        mean_z = robust_standardize(rolling_mean[indices])
        volatility_z = robust_standardize(rolling_volatility[indices])
        score = mean_z + volatility_z
        order = indices[np.argsort(score, kind="mergesort")]
        ordered_score = score[np.argsort(score, kind="mergesort")]
        local_differences = np.abs(np.diff(ordered_score))
        scale = max(np.nanmedian(local_differences), 0.1)
        for offset in range(1, min(neighbor_k, len(order) - 1) + 1):
            left = order[:-offset]
            right = order[offset:]
            distance = np.abs(ordered_score[:-offset] - ordered_score[offset:])
            weight = np.exp(-distance / scale)
            row_parts.extend([left, right])
            col_parts.extend([right, left])
            data_parts.extend([weight, weight])
    if not row_parts:
        return sparse.csr_matrix((n_nodes, n_nodes), dtype=np.float64)
    rows = np.concatenate(row_parts)
    columns = np.concatenate(col_parts)
    weights = np.concatenate(data_parts)
    adjacency = sparse.coo_matrix(
        (weights, (rows, columns)),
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
    normalized_adjacency = (
        sparse.diags(inv_sqrt)
        @ adjacency
        @ sparse.diags(inv_sqrt)
    ).tocsr()
    laplacian_diagonal = positive.astype(np.float64)
    operator = (
        sparse.diags(laplacian_diagonal)
        - normalized_adjacency
    ).tocsr()
    operator.sum_duplicates()
    operator.eliminate_zeros()
    return operator


def prepare_days(
    prediction_table: pd.DataFrame,
    operator_features: pd.DataFrame,
    manifest: pd.DataFrame,
    neighbor_k: int,
    allowed_dates: set[pd.Timestamp] | None,
    maximum_entities: int,
    logger: logging.Logger,
) -> list[DayData]:
    prediction_table = prediction_table.copy()
    prediction_table["Date"] = pd.to_datetime(
        prediction_table["Date"],
        errors="coerce",
    ).dt.normalize()
    prediction_table["Ticker"] = prediction_table["Ticker"].astype(str)
    prediction_table = prediction_table.merge(
        operator_features,
        on=["Date", "Ticker"],
        how="left",
        validate="one_to_one",
    )
    manifest_map = manifest.set_index("source_time")[
        "development_role"
    ].to_dict()
    if allowed_dates is not None:
        prediction_table = prediction_table.loc[
            prediction_table["Date"].isin(allowed_dates)
        ].copy()
    if maximum_entities > 0:
        counts = prediction_table["Ticker"].value_counts()
        chosen = set(counts.head(maximum_entities).index.astype(str))
        prediction_table = prediction_table.loc[
            prediction_table["Ticker"].isin(chosen)
        ].copy()
    if prediction_table.duplicated(["Date", "Ticker"]).any():
        raise RuntimeError("Duplicate Date/Ticker rows in development predictions")
    prediction_table["pred"] = pd.to_numeric(
        prediction_table["pred"],
        errors="coerce",
    )
    prediction_table["fwd_ret_5d"] = pd.to_numeric(
        prediction_table["fwd_ret_5d"],
        errors="coerce",
    )
    if not np.isfinite(prediction_table["pred"]).all():
        raise RuntimeError("Non-finite frozen base predictions")
    for column in ("rolling_mean", "rolling_volatility"):
        prediction_table[column] = prediction_table.groupby(
            "Date"
        )[column].transform(lambda values: values.fillna(values.median()))
        prediction_table[column] = prediction_table[column].fillna(0.0)
    days: list[DayData] = []
    for date, group in prediction_table.groupby("Date", sort=True):
        source_time = pd.Timestamp(date)
        if source_time not in manifest_map:
            continue
        group = group.sort_values("Ticker", kind="mergesort")
        board_column = (
            "market_board"
            if "market_board" in group
            else "listing_board"
        )
        board = group[board_column].fillna("UNKNOWN").astype(str).to_numpy()
        rolling_mean = group["rolling_mean"].to_numpy(dtype=np.float64)
        rolling_volatility = group["rolling_volatility"].to_numpy(
            dtype=np.float64
        )
        operator = build_operator(
            board,
            rolling_mean,
            rolling_volatility,
            neighbor_k,
        )
        days.append(
            DayData(
                source_time=source_time,
                role=str(manifest_map[source_time]),
                entities=group["Ticker"].astype(str).to_numpy(),
                current_evidence=group["pred"].to_numpy(dtype=np.float64),
                target=group["fwd_ret_5d"].to_numpy(dtype=np.float64),
                board=board,
                rolling_mean=rolling_mean,
                rolling_volatility=rolling_volatility,
                operator=operator,
            )
        )
        if len(days) % 50 == 0:
            logger.info("Prepared %d daily sparse operators", len(days))
    if len(days) < 3:
        raise RuntimeError("Too few daily operators")
    return days


def solve_posterior(
    operator: sparse.csr_matrix,
    current_evidence: np.ndarray,
    transported_memory: np.ndarray,
    transported_previous_diffusion: np.ndarray,
    lambda_value: float,
    nu_value: float,
    cg_relative_tolerance: float,
    cg_absolute_tolerance: float,
    cg_maximum_iterations: int,
) -> tuple[np.ndarray, int]:
    rhs = (
        current_evidence
        + lambda_value * transported_memory
        + nu_value
        * operator.T.dot(transported_previous_diffusion)
    )
    if nu_value == 0.0:
        return rhs / (1.0 + lambda_value), 0
    n_nodes = len(current_evidence)

    def matvec(vector: np.ndarray) -> np.ndarray:
        return (
            (1.0 + lambda_value) * vector
            + nu_value * operator.T.dot(operator.dot(vector))
        )

    hessian = sparse_linalg.LinearOperator(
        shape=(n_nodes, n_nodes),
        matvec=matvec,
        rmatvec=matvec,
        dtype=np.float64,
    )
    initial = (
        current_evidence
        + lambda_value * transported_memory
    ) / (1.0 + lambda_value)
    solution, info = sparse_linalg.cg(
        hessian,
        rhs,
        x0=initial,
        rtol=cg_relative_tolerance,
        atol=cg_absolute_tolerance,
        maxiter=cg_maximum_iterations,
    )
    if info < 0:
        raise RuntimeError(f"CG failed with info={info}")
    return np.asarray(solution, dtype=np.float64), int(info)


def objective_value(
    state: np.ndarray,
    current_evidence: np.ndarray,
    transported_memory: np.ndarray,
    operator: sparse.csr_matrix,
    transported_previous_diffusion: np.ndarray,
    lambda_value: float,
    nu_value: float,
) -> float:
    observation = state - current_evidence
    memory = state - transported_memory
    compatibility = operator.dot(state) - transported_previous_diffusion
    return float(
        0.5 * observation.dot(observation)
        + 0.5 * lambda_value * memory.dot(memory)
        + 0.5 * nu_value * compatibility.dot(compatibility)
    )


def run_trajectory(
    days: list[DayData],
    lambda_value: float,
    nu_value: float,
    args: argparse.Namespace,
    *,
    keep_vectors: bool,
) -> tuple[pd.DataFrame, list[DayResult]]:
    previous_entities: np.ndarray | None = None
    previous_state: np.ndarray | None = None
    previous_operator: sparse.csr_matrix | None = None
    rows: list[dict[str, Any]] = []
    results: list[DayResult] = []
    for day_index, day in enumerate(days):
        n_nodes = len(day.entities)
        if previous_entities is None:
            previous_position = np.full(n_nodes, -1, dtype=np.int64)
            retained = np.zeros(n_nodes, dtype=bool)
            transported_memory = np.zeros(n_nodes, dtype=np.float64)
            transported_previous_diffusion = np.zeros(
                n_nodes,
                dtype=np.float64,
            )
            operator_defect_fro = float("nan")
        else:
            previous_index = pd.Index(previous_entities)
            previous_position = previous_index.get_indexer(day.entities)
            retained = previous_position >= 0
            transported_memory = np.zeros(n_nodes, dtype=np.float64)
            transported_previous_diffusion = np.zeros(
                n_nodes,
                dtype=np.float64,
            )
            transported_memory[retained] = previous_state[
                previous_position[retained]
            ]
            previous_diffusion = previous_operator.dot(previous_state)
            transported_previous_diffusion[retained] = previous_diffusion[
                previous_position[retained]
            ]
            transport = sparse.csr_matrix(
                (
                    np.ones(int(retained.sum()), dtype=np.float64),
                    (
                        np.flatnonzero(retained),
                        previous_position[retained],
                    ),
                ),
                shape=(n_nodes, len(previous_entities)),
            )
            if keep_vectors:
                defect = day.operator @ transport - transport @ previous_operator
                operator_defect_fro = float(
                    np.sqrt(defect.multiply(defect).sum())
                )
            else:
                operator_defect_fro = float("nan")
        omega = (
            day.operator.dot(transported_memory)
            - transported_previous_diffusion
        )
        b = transported_memory - day.current_evidence
        z = nu_value * day.operator.T.dot(omega)
        gradient = b + z
        posterior_state, cg_info = solve_posterior(
            day.operator,
            day.current_evidence,
            transported_memory,
            transported_previous_diffusion,
            lambda_value,
            nu_value,
            args.cg_relative_tolerance,
            args.cg_absolute_tolerance,
            args.cg_maximum_iterations,
        )
        compatibility_posterior = (
            day.operator.dot(posterior_state)
            - transported_previous_diffusion
        )
        stationarity = (
            posterior_state
            - day.current_evidence
            + lambda_value * (posterior_state - transported_memory)
            + nu_value * day.operator.T.dot(compatibility_posterior)
        )
        stationarity_error = float(np.linalg.norm(stationarity))
        displacement = float(
            np.linalg.norm(posterior_state - transported_memory)
        )
        gradient_norm = float(np.linalg.norm(gradient))
        m_lower = 1.0 + lambda_value
        m_upper = 1.0 + lambda_value + 4.0 * nu_value
        lower_bound = gradient_norm / m_upper
        upper_bound = gradient_norm / m_lower
        finite_target = np.isfinite(day.target)
        evaluation = retained & finite_target
        if evaluation.any():
            retrieve_error = transported_memory[evaluation] - day.target[evaluation]
            posterior_error = posterior_state[evaluation] - day.target[evaluation]
            retrieve_mae = float(np.mean(np.abs(retrieve_error)))
            retrieve_mse = float(np.mean(retrieve_error**2))
            posterior_mae = float(np.mean(np.abs(posterior_error)))
            posterior_mse = float(np.mean(posterior_error**2))
        else:
            retrieve_mae = float("nan")
            retrieve_mse = float("nan")
            posterior_mae = float("nan")
            posterior_mse = float("nan")
        objective_retrieve = objective_value(
            transported_memory,
            day.current_evidence,
            transported_memory,
            day.operator,
            transported_previous_diffusion,
            lambda_value,
            nu_value,
        )
        objective_posterior = objective_value(
            posterior_state,
            day.current_evidence,
            transported_memory,
            day.operator,
            transported_previous_diffusion,
            lambda_value,
            nu_value,
        )
        posterior_objective_excess = max(
            objective_retrieve - objective_posterior,
            0.0,
        )
        row = {
            "source_time": day.source_time,
            "development_role": day.role,
            "nodes": n_nodes,
            "retained_nodes": int(retained.sum()),
            "retention_fraction": float(retained.mean()),
            "operator_nnz": int(day.operator.nnz),
            "operator_defect_fro": operator_defect_fro,
            "omega_fro": float(np.linalg.norm(omega)),
            "z_fro": float(np.linalg.norm(z)),
            "b_fro": float(np.linalg.norm(b)),
            "gradient_norm": gradient_norm,
            "posterior_displacement": displacement,
            "posterior_lower_bound": lower_bound,
            "posterior_upper_bound": upper_bound,
            "posterior_lower_slack": displacement - lower_bound,
            "posterior_upper_slack": upper_bound - displacement,
            "stationarity_error": stationarity_error,
            "retrieve_mae": retrieve_mae,
            "retrieve_mse": retrieve_mse,
            "posterior_mae": posterior_mae,
            "posterior_mse": posterior_mse,
            "posterior_objective_excess": posterior_objective_excess,
            "cg_info": cg_info,
            "lambda": lambda_value,
            "nu": nu_value,
        }
        rows.append(row)
        if keep_vectors:
            results.append(
                DayResult(
                    source_time=day.source_time,
                    role=day.role,
                    entities=day.entities,
                    retained=retained,
                    previous_position=previous_position,
                    current_evidence=day.current_evidence,
                    target=day.target,
                    transported_memory=transported_memory,
                    posterior_state=posterior_state,
                    b=b,
                    omega=omega,
                    z=z,
                    operator_defect_fro=operator_defect_fro,
                    gradient_norm=gradient_norm,
                    displacement=displacement,
                    posterior_lower_bound=lower_bound,
                    posterior_upper_bound=upper_bound,
                    stationarity_error=stationarity_error,
                    retrieve_mae=retrieve_mae,
                    retrieve_mse=retrieve_mse,
                    posterior_mae=posterior_mae,
                    posterior_mse=posterior_mse,
                    posterior_objective_excess=posterior_objective_excess,
                    cg_info=cg_info,
                )
            )
        previous_entities = day.entities
        previous_state = posterior_state
        previous_operator = day.operator
    return pd.DataFrame(rows), results


def summarize_grid(
    daily: pd.DataFrame,
    lambda_value: float,
    nu_value: float,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "lambda": lambda_value,
        "nu": nu_value,
        "posterior_bound_violations": int(
            (
                (daily["posterior_lower_slack"] < -1e-7)
                | (daily["posterior_upper_slack"] < -1e-7)
            ).sum()
        ),
        "stationarity_max_error": float(
            daily["stationarity_error"].max()
        ),
        "cg_nonconverged_dates": int((daily["cg_info"] != 0).sum()),
    }
    for role in (
        "adapter_fit",
        "adapter_validation",
        "adapter_calibration",
    ):
        subset = daily.loc[daily["development_role"] == role]
        for metric in (
            "retrieve_mae",
            "retrieve_mse",
            "posterior_mae",
            "posterior_mse",
        ):
            row[f"{role}_{metric}"] = float(subset[metric].mean())
    row["validation_mae_gain"] = (
        row["adapter_validation_retrieve_mae"]
        - row["adapter_validation_posterior_mae"]
    )
    return row


def entity_contract_table(results: list[DayResult]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for result in results:
        frames.append(
            pd.DataFrame(
                {
                    "source_time": result.source_time,
                    "development_role": result.role,
                    "entity_id": result.entities,
                    "retained_from_previous": result.retained,
                    "previous_position": result.previous_position,
                    "current_evidence": result.current_evidence,
                    "future_target_development_only": result.target,
                    "transported_memory": result.transported_memory,
                    "posterior_state": result.posterior_state,
                    "b": result.b,
                    "omega": result.omega,
                    "z": result.z,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def save_operator_contract(
    path: Path,
    days: list[DayData],
    results: list[DayResult],
) -> None:
    entity_offsets = [0]
    indptr_offsets = [0]
    index_offsets = [0]
    entities: list[np.ndarray] = []
    previous_positions: list[np.ndarray] = []
    indptr_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    data_parts: list[np.ndarray] = []
    for day, result in zip(days, results):
        operator = day.operator.tocsr()
        entities.append(day.entities.astype("U32"))
        previous_positions.append(result.previous_position.astype(np.int32))
        indptr_parts.append(operator.indptr.astype(np.int64))
        index_parts.append(operator.indices.astype(np.int32))
        data_parts.append(operator.data.astype(np.float64))
        entity_offsets.append(entity_offsets[-1] + len(day.entities))
        indptr_offsets.append(indptr_offsets[-1] + len(operator.indptr))
        index_offsets.append(index_offsets[-1] + len(operator.indices))
    np.savez_compressed(
        path,
        source_times=np.asarray(
            [day.source_time.to_datetime64() for day in days]
        ),
        development_roles=np.asarray([day.role for day in days], dtype="U48"),
        entity_offsets=np.asarray(entity_offsets, dtype=np.int64),
        entities=np.concatenate(entities),
        previous_positions=np.concatenate(previous_positions),
        indptr_offsets=np.asarray(indptr_offsets, dtype=np.int64),
        index_offsets=np.asarray(index_offsets, dtype=np.int64),
        laplacian_indptr=np.concatenate(indptr_parts),
        laplacian_indices=np.concatenate(index_parts),
        laplacian_data=np.concatenate(data_parts),
    )


def main() -> None:
    args = parse_args()
    input_contract = resolve(args.input_contract)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(f"Output already exists: {out_dir}, {temporary}")
    if not input_contract.exists():
        raise FileNotFoundError(input_contract)
    if path_is_protected(input_contract) or path_is_protected(out_dir):
        raise RuntimeError("Protected path refused")
    summary = json.loads(
        (input_contract / "summary.json").read_text(encoding="utf-8")
    )
    if summary["decision"] != "GO_BUILD_FINANCE_V4_GRAPH_MEMORY_ADAPTER":
        raise RuntimeError(
            f"Input contract gate failed: {summary['decision']}"
        )
    if summary["fresh_lockbox_status"] != (
        "NO_FRESH_LOCKBOX_IDENTIFIED_FROM_EXISTING_ASSETS"
    ):
        raise RuntimeError(
            "Unexpected fresh-lockbox state; this program is development-only"
        )
    predictions_path = Path(summary["predictions_path"]).resolve()
    market_path = Path(summary["market_path"]).resolve()
    if path_is_protected(predictions_path) or path_is_protected(market_path):
        raise RuntimeError("Protected input path refused")
    temporary.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(temporary / "audit.log")
    lambda_grid = parse_grid(args.lambda_grid, "lambda grid")
    nu_grid = parse_grid(args.nu_grid, "nu grid")
    logger.info(
        "Start Finance V4 adapter: mode=%s lambda=%s nu=%s",
        args.mode,
        lambda_grid,
        nu_grid,
    )
    manifest = pd.read_csv(
        input_contract / "development_date_manifest.csv",
        parse_dates=[
            "source_time",
            "label_maturity_time",
            "latest_matured_source_time",
        ],
    )
    maturity_guard = manifest["maturity_guard"].map(
        lambda value: (
            value
            if isinstance(value, (bool, np.bool_))
            else str(value).strip().lower() == "true"
        )
    )
    if not maturity_guard.all():
        raise RuntimeError("Input maturity guard failed")
    prediction_columns = [
        "Date",
        "Ticker",
        "market_board",
        "listing_board",
        "pred",
        "fwd_ret_5d",
        "split",
    ]
    predictions = read_development_predictions(
        predictions_path,
        prediction_columns,
    )
    predictions["Date"] = pd.to_datetime(
        predictions["Date"],
        errors="coerce",
    ).dt.normalize()
    role_date_set = set(manifest["source_time"])
    predictions = predictions.loc[
        predictions["Date"].isin(role_date_set)
    ].copy()
    minimum_date = pd.Timestamp(manifest["source_time"].min()) - pd.Timedelta(
        days=max(60, 4 * args.lookback_sessions)
    )
    maximum_date = pd.Timestamp(manifest["source_time"].max())
    market = read_market_history(
        market_path,
        ["Date", "Ticker", "Daily_Return"],
        minimum_date,
        maximum_date,
    )
    market["Ticker"] = market["Ticker"].astype(str)
    operator_features = rolling_operator_features(
        market,
        args.lookback_sessions,
    )
    del market
    allowed_dates: set[pd.Timestamp] | None = None
    maximum_entities = args.maximum_entities
    if args.mode == "smoke":
        allowed_dates = choose_smoke_dates(
            manifest,
            args.smoke_dates_per_role,
        )
        if maximum_entities == 0:
            maximum_entities = 800
    days = prepare_days(
        predictions,
        operator_features,
        manifest,
        args.neighbor_k,
        allowed_dates,
        maximum_entities,
        logger,
    )
    del predictions
    del operator_features
    role_counts = pd.Series([day.role for day in days]).value_counts()
    for role in (
        "adapter_fit",
        "adapter_validation",
        "adapter_calibration",
    ):
        if role_counts.get(role, 0) == 0:
            raise RuntimeError(f"No {role} days survived adapter preparation")
    grid_rows: list[dict[str, Any]] = []
    for lambda_value in lambda_grid:
        for nu_value in nu_grid:
            daily, _ = run_trajectory(
                days,
                lambda_value,
                nu_value,
                args,
                keep_vectors=False,
            )
            row = summarize_grid(daily, lambda_value, nu_value)
            grid_rows.append(row)
            logger.info(
                "Grid lambda=%.6g nu=%.6g validation posterior MAE=%.12g "
                "gain=%.12g",
                lambda_value,
                nu_value,
                row["adapter_validation_posterior_mae"],
                row["validation_mae_gain"],
            )
    grid = pd.DataFrame(grid_rows)
    grid = grid.sort_values(
        [
            "adapter_validation_posterior_mae",
            "nu",
            "lambda",
        ],
        kind="mergesort",
    ).reset_index(drop=True)
    selected_lambda = float(grid.iloc[0]["lambda"])
    selected_nu = float(grid.iloc[0]["nu"])
    logger.info(
        "Selected lambda=%.6g nu=%.6g using validation posterior MAE",
        selected_lambda,
        selected_nu,
    )
    selected_daily, selected_results = run_trajectory(
        days,
        selected_lambda,
        selected_nu,
        args,
        keep_vectors=True,
    )
    selected_summary = summarize_grid(
        selected_daily,
        selected_lambda,
        selected_nu,
    )
    same_lambda_nu_zero = grid.loc[
        np.isclose(grid["lambda"], selected_lambda)
        & np.isclose(grid["nu"], 0.0)
    ]
    if len(same_lambda_nu_zero) == 1:
        structural_validation_gain_at_fixed_lambda = float(
            same_lambda_nu_zero.iloc[0][
                "adapter_validation_posterior_mae"
            ]
            - selected_summary["adapter_validation_posterior_mae"]
        )
    else:
        structural_validation_gain_at_fixed_lambda = float("nan")
    grid.to_csv(temporary / "hyperparameter_grid.csv", index=False)
    selected_daily.to_csv(
        temporary / "selected_daily_certificate_table.csv",
        index=False,
    )
    entity_table = entity_contract_table(selected_results)
    entity_table.to_parquet(
        temporary / "selected_entity_contract.parquet",
        index=False,
    )
    save_operator_contract(
        temporary / "selected_operator_contract.npz",
        days,
        selected_results,
    )
    posterior_bound_violations = int(
        (
            (selected_daily["posterior_lower_slack"] < -1e-7)
            | (selected_daily["posterior_upper_slack"] < -1e-7)
        ).sum()
    )
    structure_selected = selected_nu > 0.0
    mechanism_checks = {
        "development_rows_only": True,
        "no_test_rows_read": True,
        "actual_sparse_operator_enters_posterior": structure_selected,
        "causal_previous_posterior_state_enters_objective": True,
        "stable_identity_transport_explicit": True,
        "zero_posterior_bound_violations": posterior_bound_violations == 0,
        "stationarity_within_tolerance": bool(
            selected_daily["stationarity_error"].max() <= 1e-6
        ),
        "all_cg_solves_converged": bool(
            (selected_daily["cg_info"] == 0).all()
        ),
        "fit_validation_calibration_present": True,
        "no_fresh_lockbox_claimed": True,
    }
    empirical_checks = {
        "posterior_improves_retrieve_on_validation": bool(
            selected_summary["validation_mae_gain"] > 0.0
        ),
        "nonzero_nu_improves_same_lambda_on_validation": bool(
            np.isfinite(structural_validation_gain_at_fixed_lambda)
            and structural_validation_gain_at_fixed_lambda > 0.0
        ),
    }
    mechanism_passed = structure_selected and all(mechanism_checks.values())
    if args.mode == "smoke" and mechanism_passed:
        decision = "SMOKE_PASS_FULL_CONTIGUOUS_RUN_REQUIRED"
    elif args.mode == "full" and mechanism_passed and all(
        empirical_checks.values()
    ):
        decision = "GO_FINANCE_V4_MECHANISM_CONTRACT_DEVELOPMENT_ONLY"
    elif args.mode == "full" and mechanism_passed:
        decision = "NO_GO_POSTERIOR_NOT_TASK_ALIGNED_ON_VALIDATION"
    elif not structure_selected:
        decision = "NO_GO_STRUCTURE_NOT_SELECTED_ON_VALIDATION"
    else:
        decision = "BLOCKED_MECHANISM_CHECK_FAILURE"
    output_summary = {
        "created_utc": utc_now(),
        "scope": (
            "Development-only Finance V4 graph-memory adapter. The prediction "
            "Parquet was filtered to split=development at read time. No test, "
            "fresh lockbox, action utility, or protected performance was read."
        ),
        "mode": args.mode,
        "decision": decision,
        "fresh_lockbox_status": (
            "NO_FRESH_LOCKBOX_IDENTIFIED_FROM_EXISTING_ASSETS"
        ),
        "selected_lambda": selected_lambda,
        "selected_nu": selected_nu,
        "validation_mae_gain_posterior_over_retrieve": float(
            selected_summary["validation_mae_gain"]
        ),
        "structural_validation_gain_at_fixed_lambda": (
            structural_validation_gain_at_fixed_lambda
        ),
        "selection_rule": (
            "Minimum mean daily posterior MAE on adapter_validation; ties use "
            "smaller nu then smaller lambda. Calibration is not used for "
            "hyperparameter selection."
        ),
        "lookback_sessions": args.lookback_sessions,
        "neighbor_k": args.neighbor_k,
        "operator": (
            "symmetric normalized Laplacian of within-board sparse neighbors "
            "ranked by trailing-return mean plus volatility; all rolling "
            "features are shifted one session"
        ),
        "transport": (
            "rectangular stable-ticker identity mapping; births map to zero and "
            "evaluation uses retained entities"
        ),
        "state": (
            "causally recurrent previous posterior; current observation is the "
            "frozen base prediction"
        ),
        "Pi": "identity",
        "m_lower": 1.0 + selected_lambda,
        "m_upper_conservative": 1.0 + selected_lambda + 4.0 * selected_nu,
        "dates": len(days),
        "entity_rows": int(len(entity_table)),
        "role_counts": {
            str(key): int(value)
            for key, value in role_counts.items()
        },
        "posterior_bound_violations": posterior_bound_violations,
        "stationarity_max_error": float(
            selected_daily["stationarity_error"].max()
        ),
        "operator_defect_median": float(
            selected_daily["operator_defect_fro"].median()
        ),
        "omega_median": float(selected_daily["omega_fro"].median()),
        "z_median": float(selected_daily["z_fro"].median()),
        "selected_metrics": selected_summary,
        "mechanism_checks": mechanism_checks,
        "empirical_checks": empirical_checks,
        "statistical_operator_state_error_budget": "pending",
        "allowed_claim": (
            "development-only natural-data mechanism contract if decision is GO"
        ),
        "forbidden_claim": (
            "fresh lockbox, deployment-ready finance certificate, best trade "
            "direction, or action selection"
        ),
    }
    write_json(temporary / "summary.json", output_summary)
    status = [
        "# Finance ROUTECERT V4 graph-memory adapter",
        "",
        f"Created at: {output_summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "Evidence status: **DEVELOPMENT ONLY; NO FRESH LOCKBOX**",
        "",
        f"- Selected lambda: {selected_lambda}",
        f"- Selected nu: {selected_nu}",
        "- Validation Retrieve-minus-posterior MAE gain: "
        f"{selected_summary['validation_mae_gain']}",
        "- Fixed-lambda structural gain over nu=0: "
        f"{structural_validation_gain_at_fixed_lambda}",
        f"- Dates: {len(days)}",
        f"- Entity rows: {len(entity_table)}",
        f"- Posterior-bound violations: {posterior_bound_violations}",
        f"- Maximum stationarity error: {output_summary['stationarity_max_error']}",
        "",
        "The sparse operator, rectangular stable-identity transport, and "
        "causally recurrent posterior state are model-internal components of "
        "the frozen adapter objective. Smoke mode is computational validation "
        "only; task alignment is decided only on the full contiguous run. If "
        "nu=0 is selected, or the full posterior does not beat Retrieve, "
        "finance remains a negative boundary.",
        "",
        "No existing asset provides a fresh finance lockbox.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n",
        encoding="utf-8",
    )
    manifest_rows = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest_rows.append(
                {
                    "file": path.name,
                    "bytes": int(path.stat().st_size),
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(
        temporary / "output_sha256.csv",
        index=False,
    )
    os.replace(temporary, out_dir)
    print((out_dir / "FROZEN_STATUS.md").read_text(encoding="utf-8"))
    print(json.dumps(output_summary, indent=2, ensure_ascii=False))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
