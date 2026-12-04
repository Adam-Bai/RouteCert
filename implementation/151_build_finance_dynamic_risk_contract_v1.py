from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "reports_full" / "finance_routecert_v4_input_contract"
DEFAULT_OUT = ROOT / "reports_full" / "finance_dynamic_risk_contract_v1"
EPS = 1e-8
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
            "Build a development-only, maturity-safe, three-channel finance "
            "risk-state contract for TAP-ROUTECERT. No prediction target, "
            "action utility, test performance, or protected split is read."
        )
    )
    parser.add_argument("--input-contract", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--lookback-sessions", type=int, default=40)
    parser.add_argument("--horizon-sessions", type=int, default=5)
    parser.add_argument(
        "--minimum-history-sessions",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--maximum-entities",
        type=int,
        default=0,
        help="Zero keeps every eligible development entity.",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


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
    logger = logging.getLogger("finance_dynamic_risk_contract")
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


def parquet_schema(path: Path) -> dict[str, str]:
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    return {str(name): str(schema.field(name).type) for name in schema.names}


def parquet_filter_value(dtype: str, value: pd.Timestamp) -> Any:
    lowered = dtype.lower()
    if "timestamp" in lowered:
        return value.to_pydatetime()
    if "date" in lowered:
        return value.date()
    if "string" in lowered:
        return value.date().isoformat()
    raise RuntimeError(f"Unsupported date dtype: {dtype}")


def read_development_identity(
    path: Path,
    allowed_dates: set[pd.Timestamp],
) -> pd.DataFrame:
    schema = parquet_schema(path)
    columns = ["Date", "Ticker", "split"]
    if "market_board" in schema:
        columns.append("market_board")
    if "listing_board" in schema:
        columns.append("listing_board")
    table = pd.read_parquet(
        path,
        columns=columns,
        filters=[("split", "==", "development")],
    )
    values = set(table["split"].astype(str).unique())
    if values != {"development"}:
        raise RuntimeError(f"Protected rows entered identity table: {values}")
    table["Date"] = pd.to_datetime(table["Date"], errors="coerce").dt.normalize()
    table["Ticker"] = table["Ticker"].astype(str)
    table = table.loc[table["Date"].isin(allowed_dates)].copy()
    board_column = "market_board" if "market_board" in table else "listing_board"
    table["board"] = table[board_column].fillna("UNKNOWN").astype(str)
    result = table[["Date", "Ticker", "board"]].drop_duplicates()
    if result.duplicated(["Date", "Ticker"]).any():
        raise RuntimeError("Board identity is not unique by Date/Ticker")
    return result


def read_market(
    path: Path,
    minimum_date: pd.Timestamp,
    maximum_date: pd.Timestamp,
) -> pd.DataFrame:
    schema = parquet_schema(path)
    date_dtype = schema["Date"]
    lower = parquet_filter_value(date_dtype, minimum_date)
    upper = parquet_filter_value(date_dtype, maximum_date)
    table = pd.read_parquet(
        path,
        columns=["Date", "Ticker", "Daily_Return"],
        filters=[("Date", ">=", lower), ("Date", "<=", upper)],
    )
    table["Date"] = pd.to_datetime(table["Date"], errors="coerce").dt.normalize()
    table["Ticker"] = table["Ticker"].astype(str)
    table["Daily_Return"] = pd.to_numeric(
        table["Daily_Return"], errors="coerce"
    )
    table = table.dropna(subset=["Date", "Ticker", "Daily_Return"])
    if table.duplicated(["Date", "Ticker"]).any():
        raise RuntimeError("Market table is not unique by Date/Ticker")
    if table["Date"].min() < minimum_date or table["Date"].max() > maximum_date:
        raise RuntimeError("Market date filter was not respected")
    return table.sort_values(["Ticker", "Date"], kind="mergesort")


def add_risk_features(
    market: pd.DataFrame,
    lookback: int,
    horizon: int,
    minimum_history: int,
) -> pd.DataFrame:
    market = market.copy()
    market_return = market.groupby("Date", sort=False)["Daily_Return"].median()
    market = market.join(market_return.rename("market_return"), on="Date")
    market["idiosyncratic_return"] = (
        market["Daily_Return"] - market["market_return"]
    )
    market["return_sq"] = market["Daily_Return"] ** 2
    market["downside_sq"] = np.minimum(market["Daily_Return"], 0.0) ** 2
    market["idiosyncratic_sq"] = market["idiosyncratic_return"] ** 2

    grouped = market.groupby("Ticker", sort=False)
    for source, target in (
        ("return_sq", "current_total_variance"),
        ("downside_sq", "current_downside_variance"),
        ("idiosyncratic_sq", "current_idiosyncratic_variance"),
    ):
        shifted = grouped[source].shift(1)
        market[target] = (
            shifted.groupby(market["Ticker"])
            .rolling(lookback, min_periods=minimum_history)
            .mean()
            .reset_index(level=0, drop=True)
        )

    market_product = market["Daily_Return"] * market["market_return"]
    shifted_product = market_product.groupby(market["Ticker"]).shift(1)
    shifted_market_sq = (
        market["market_return"] ** 2
    ).groupby(market["Ticker"]).shift(1)
    covariance = (
        shifted_product.groupby(market["Ticker"])
        .rolling(lookback, min_periods=minimum_history)
        .mean()
        .reset_index(level=0, drop=True)
    )
    market_variance = (
        shifted_market_sq.groupby(market["Ticker"])
        .rolling(lookback, min_periods=minimum_history)
        .mean()
        .reset_index(level=0, drop=True)
    )
    market["rolling_market_beta"] = covariance / np.maximum(
        market_variance, EPS
    )

    for source, target in (
        ("return_sq", "future_total_variance"),
        ("downside_sq", "future_downside_variance"),
        ("idiosyncratic_sq", "future_idiosyncratic_variance"),
    ):
        accumulator = np.zeros(len(market), dtype=np.float64)
        valid = np.ones(len(market), dtype=bool)
        for step in range(1, horizon + 1):
            shifted = grouped[source].shift(-step).to_numpy(dtype=np.float64)
            accumulator += np.nan_to_num(shifted, nan=0.0)
            valid &= np.isfinite(shifted)
        values = accumulator / float(horizon)
        values[~valid] = np.nan
        market[target] = values

    risk_columns = [
        "current_total_variance",
        "current_downside_variance",
        "current_idiosyncratic_variance",
        "future_total_variance",
        "future_downside_variance",
        "future_idiosyncratic_variance",
    ]
    for column in risk_columns:
        market[column.replace("variance", "log_volatility")] = np.log(
            np.sqrt(np.maximum(market[column], 0.0)) + EPS
        )
    return market


def main() -> None:
    args = parse_args()
    input_contract = resolve(args.input_contract)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(f"Output already exists: {out_dir}, {temporary}")
    if path_is_protected(input_contract) or path_is_protected(out_dir):
        raise RuntimeError("Protected path refused")
    summary = json.loads(
        (input_contract / "summary.json").read_text(encoding="utf-8")
    )
    if summary["decision"] != "GO_BUILD_FINANCE_V4_GRAPH_MEMORY_ADAPTER":
        raise RuntimeError(f"Input gate failed: {summary['decision']}")
    if args.horizon_sessions != int(summary["horizon_sessions"]):
        raise RuntimeError(
            "The risk horizon must equal the maturity-frozen input horizon"
        )
    predictions_path = Path(summary["predictions_path"]).resolve()
    market_path = Path(summary["market_path"]).resolve()
    if any(
        path_is_protected(path)
        for path in (predictions_path, market_path)
    ):
        raise RuntimeError("Protected input path refused")

    temporary.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(temporary / "audit.log")
    manifest = pd.read_csv(
        input_contract / "development_date_manifest.csv",
        parse_dates=[
            "source_time",
            "label_maturity_time",
            "latest_matured_source_time",
        ],
    )
    guard = manifest["maturity_guard"].map(
        lambda value: value
        if isinstance(value, (bool, np.bool_))
        else str(value).strip().lower() == "true"
    )
    if not guard.all():
        raise RuntimeError("Input maturity guard failed")
    allowed_dates = set(pd.to_datetime(manifest["source_time"]).dt.normalize())
    identity = read_development_identity(predictions_path, allowed_dates)
    if args.maximum_entities > 0:
        counts = identity["Ticker"].value_counts()
        chosen = set(counts.head(args.maximum_entities).index.astype(str))
        identity = identity.loc[identity["Ticker"].isin(chosen)].copy()

    minimum_date = pd.Timestamp(manifest["source_time"].min()) - pd.Timedelta(
        days=max(120, 4 * args.lookback_sessions)
    )
    maximum_date = pd.Timestamp(manifest["label_maturity_time"].max())
    market = read_market(market_path, minimum_date, maximum_date)
    market = add_risk_features(
        market,
        args.lookback_sessions,
        args.horizon_sessions,
        args.minimum_history_sessions,
    )
    keep_columns = [
        "Date",
        "Ticker",
        "current_total_log_volatility",
        "current_downside_log_volatility",
        "current_idiosyncratic_log_volatility",
        "future_total_log_volatility",
        "future_downside_log_volatility",
        "future_idiosyncratic_log_volatility",
        "rolling_market_beta",
    ]
    contract = identity.merge(
        market[keep_columns],
        on=["Date", "Ticker"],
        how="left",
        validate="one_to_one",
    )
    role_map = manifest.set_index("source_time")["development_role"].to_dict()
    maturity_map = manifest.set_index("source_time")["label_maturity_time"].to_dict()
    contract["development_role"] = contract["Date"].map(role_map)
    contract["label_maturity_time"] = contract["Date"].map(maturity_map)
    current_columns = [
        "current_total_log_volatility",
        "current_downside_log_volatility",
        "current_idiosyncratic_log_volatility",
    ]
    future_columns = [
        "future_total_log_volatility",
        "future_downside_log_volatility",
        "future_idiosyncratic_log_volatility",
    ]
    finite = np.isfinite(
        contract[current_columns + future_columns + ["rolling_market_beta"]]
        .to_numpy(dtype=np.float64)
    ).all(axis=1)
    contract = contract.loc[finite].copy()
    if contract.empty:
        raise RuntimeError("No finite risk-state rows survived")
    if set(contract["development_role"].dropna().unique()) & {
        "test",
        "lockbox",
    }:
        raise RuntimeError("Protected role entered risk contract")
    for role in (
        "adapter_fit",
        "adapter_validation",
        "adapter_calibration",
    ):
        if not (contract["development_role"] == role).any():
            raise RuntimeError(f"No rows survived for {role}")

    rename = {
        "Date": "source_time",
        "Ticker": "entity_id",
        "current_total_log_volatility": "U_total",
        "current_downside_log_volatility": "U_downside",
        "current_idiosyncratic_log_volatility": "U_idiosyncratic",
        "future_total_log_volatility": "Y_total",
        "future_downside_log_volatility": "Y_downside",
        "future_idiosyncratic_log_volatility": "Y_idiosyncratic",
    }
    contract = contract.rename(columns=rename)
    contract = contract.sort_values(
        ["source_time", "entity_id"], kind="mergesort"
    ).reset_index(drop=True)
    contract.to_parquet(
        temporary / "development_risk_state_contract.parquet",
        index=False,
    )
    date_summary = (
        contract.groupby(["source_time", "development_role"], sort=True)
        .agg(
            entities=("entity_id", "size"),
            median_total_risk=("U_total", "median"),
            median_future_total_risk=("Y_total", "median"),
        )
        .reset_index()
    )
    date_summary.to_csv(temporary / "development_date_summary.csv", index=False)
    role_counts = {
        str(key): int(value)
        for key, value in date_summary["development_role"].value_counts().items()
    }
    output_summary = {
        "created_utc": utc_now(),
        "decision": "GO_FIT_TAP_ROUTECERT_DEVELOPMENT_ONLY",
        "scope": (
            "Development-only dynamic risk-state contract. Identity/board "
            "came from prediction rows filtered to split=development. Targets "
            "are derived only from maturity-safe future market returns for "
            "development dates. No prediction target, action utility, test "
            "performance, or protected split was read."
        ),
        "fresh_lockbox_status": "NO_FRESH_LOCKBOX_IDENTIFIED_FROM_EXISTING_ASSETS",
        "lookback_sessions": args.lookback_sessions,
        "horizon_sessions": args.horizon_sessions,
        "risk_channels": ["total", "downside", "idiosyncratic"],
        "state_transform": "log(sqrt(mean squared return) + 1e-8)",
        "dates": int(contract["source_time"].nunique()),
        "entity_rows": int(len(contract)),
        "role_date_counts": role_counts,
        "source_input_contract": str(input_contract),
        "predictions_path_identity_only": str(predictions_path),
        "market_path": str(market_path),
        "checks": {
            "development_identity_filter_enforced": True,
            "maturity_guard_valid": True,
            "three_current_risk_channels_finite": True,
            "three_future_risk_channels_finite": True,
            "test_performance_read": False,
            "action_utility_read": False,
            "prediction_target_read": False,
        },
    }
    write_json(temporary / "summary.json", output_summary)
    status = [
        "# Finance dynamic-risk contract v1",
        "",
        f"Created at: {output_summary['created_utc']}",
        "",
        "Decision: **GO_FIT_TAP_ROUTECERT_DEVELOPMENT_ONLY**",
        "",
        f"- Dates: {output_summary['dates']}",
        f"- Entity rows: {output_summary['entity_rows']}",
        f"- Lookback: {args.lookback_sessions} sessions",
        f"- Horizon: {args.horizon_sessions} sessions",
        "- State: total, downside, and idiosyncratic log volatility",
        "",
        "This contract replaces the failed return-direction posterior with a "
        "maturity-safe dynamic-risk inference problem. It remains development "
        "only and does not create a fresh lockbox.",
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
    logger.info("Risk contract complete: %s", out_dir)
    print(json.dumps(output_summary, indent=2, ensure_ascii=False))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
