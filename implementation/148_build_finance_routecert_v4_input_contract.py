from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PREDICTIONS = (
    ROOT
    / "data"
    / "features_full"
    / "full_a_share_predictions_v1_transition_partition.parquet"
)

DEFAULT_MARKET = (
    ROOT
    / "data"
    / "external"
    / "market_emotion_features"
    / "a_share_daily_clean_minimal_qfq.parquet"
)

DEFAULT_OUT = (
    ROOT
    / "reports_full"
    / "finance_routecert_v4_input_contract"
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

FORBIDDEN_SPLIT_TOKENS = PROTECTED_TOKENS | {
    "test",
    "evaluation",
    "eval",
}

DATE_ALIASES = (
    "Date",
    "date",
    "trade_date",
    "model_date",
    "source_time",
)

ENTITY_ALIASES = (
    "Ticker",
    "ticker",
    "code",
    "symbol",
    "stock_id",
    "entity_id",
)

SPLIT_ALIASES = (
    "split",
    "analysis_split",
    "evaluation_stage",
)

BOARD_ALIASES = (
    "market_board",
    "listing_board",
    "board_id",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a metadata-only, maturity-safe input contract for the "
            "Finance ROUTECERT V4 graph-memory adapter. No target, residual, "
            "future loss, or protected performance column is read."
        )
    )
    parser.add_argument(
        "--finance-root",
        type=Path,
        default=ROOT,
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
    )
    parser.add_argument(
        "--market",
        type=Path,
        default=DEFAULT_MARKET,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
    )
    parser.add_argument(
        "--horizon-sessions",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--fit-fraction",
        type=float,
        default=0.70,
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.15,
    )
    parser.add_argument(
        "--minimum-role-dates",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--maximum-exposure-files",
        type=int,
        default=500,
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
            "A metadata-only Parquet schema reader is required; refusing "
            f"to fall back to a full-column read for {path}: {exc!r}"
        ) from exc


def csv_schema(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path, nrows=0)
    return {
        str(name): str(dtype)
        for name, dtype in frame.dtypes.items()
    }


def schema_for(path: Path) -> dict[str, str]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return parquet_schema(path)
    if suffix == ".csv":
        return csv_schema(path)
    return {}


def find_column(
    columns: list[str],
    aliases: tuple[str, ...],
    *,
    required: bool,
) -> str | None:
    exact = {str(column): str(column) for column in columns}
    normalized = {normalize(column): column for column in columns}
    for alias in aliases:
        if alias in exact:
            return exact[alias]
        key = normalize(alias)
        if key in normalized:
            return normalized[key]
    if required:
        raise KeyError(
            f"None of {aliases} found in columns: {columns}"
        )
    return None


def read_selected(
    path: Path,
    columns: list[str],
) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path, columns=columns)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, usecols=columns)
    raise ValueError(f"Unsupported table: {path}")


def standardize_metadata(
    path: Path,
    *,
    require_entity: bool,
    require_split: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    schema = schema_for(path)
    columns = list(schema)
    date_column = find_column(
        columns,
        DATE_ALIASES,
        required=True,
    )
    entity_column = find_column(
        columns,
        ENTITY_ALIASES,
        required=require_entity,
    )
    split_column = find_column(
        columns,
        SPLIT_ALIASES,
        required=require_split,
    )
    board_columns = [
        column
        for alias in BOARD_ALIASES
        for column in [find_column(columns, (alias,), required=False)]
        if column is not None
    ]
    selected = [date_column]
    if entity_column is not None:
        selected.append(entity_column)
    if split_column is not None:
        selected.append(split_column)
    selected.extend(board_columns)
    selected = list(dict.fromkeys(selected))
    table = read_selected(path, selected)
    rename = {date_column: "source_time"}
    if entity_column is not None:
        rename[entity_column] = "entity_id"
    if split_column is not None:
        rename[split_column] = "source_split"
    for index, column in enumerate(board_columns):
        rename[column] = f"board_{index}"
    table = table.rename(columns=rename)
    table["source_time"] = pd.to_datetime(
        table["source_time"],
        errors="coerce",
    ).dt.normalize()
    table = table.loc[table["source_time"].notna()].copy()
    if "entity_id" in table:
        table["entity_id"] = table["entity_id"].astype(str)
    if "source_split" in table:
        missing_split = table["source_split"].isna()
        table["source_split"] = table["source_split"].astype(str).str.strip()
        table.loc[missing_split, "source_split"] = "__MISSING__"
    audit = {
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "schema": schema,
        "rows_metadata_read": int(len(table)),
        "date_column": date_column,
        "entity_column": entity_column,
        "split_column": split_column,
        "board_columns": board_columns,
        "minimum_date": (
            table["source_time"].min().date().isoformat()
            if len(table)
            else None
        ),
        "maximum_date": (
            table["source_time"].max().date().isoformat()
            if len(table)
            else None
        ),
        "unique_dates": int(table["source_time"].nunique()),
        "unique_entities": (
            int(table["entity_id"].nunique())
            if "entity_id" in table
            else None
        ),
    }
    return table, audit


def split_is_safe(value: str) -> bool:
    normalized = normalize(value)
    if normalized in {"", "nan", "none", "missing"}:
        return False
    parts = set(normalized.split("_"))
    return not bool(parts.intersection(FORBIDDEN_SPLIT_TOKENS))


def build_development_roles(
    safe_dates: list[pd.Timestamp],
    all_dates: list[pd.Timestamp],
    horizon: int,
    fit_fraction: float,
    validation_fraction: float,
    minimum_role_dates: int,
) -> pd.DataFrame:
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if not (0.0 < fit_fraction < 1.0):
        raise ValueError("fit_fraction must be in (0, 1)")
    if not (0.0 < validation_fraction < 1.0):
        raise ValueError("validation_fraction must be in (0, 1)")
    if fit_fraction + validation_fraction >= 1.0:
        raise ValueError("fit + validation fractions must be below one")
    safe_dates = sorted(pd.Timestamp(value) for value in safe_dates)
    all_dates = sorted(pd.Timestamp(value) for value in all_dates)
    if len(safe_dates) < 3 * minimum_role_dates + 2 * horizon:
        raise RuntimeError(
            "Too few safe dates for fit/validation/calibration plus embargos: "
            f"{len(safe_dates)}"
        )
    fit_stop = max(
        minimum_role_dates,
        int(np.floor(fit_fraction * len(safe_dates))),
    )
    validation_stop = max(
        fit_stop + horizon + minimum_role_dates,
        int(
            np.floor(
                (fit_fraction + validation_fraction)
                * len(safe_dates)
            )
        ),
    )
    calibration_start = validation_stop + horizon
    if len(safe_dates) - calibration_start < minimum_role_dates:
        calibration_start = len(safe_dates) - minimum_role_dates
        validation_stop = calibration_start - horizon
    validation_start = fit_stop + horizon
    if validation_stop - validation_start < minimum_role_dates:
        raise RuntimeError("Validation role is too short after embargo")
    all_index = {value: index for index, value in enumerate(all_dates)}
    rows: list[dict[str, Any]] = []
    for index, source_time in enumerate(safe_dates):
        if index < fit_stop:
            role = "adapter_fit"
        elif index < validation_start:
            role = "embargo_fit_to_validation"
        elif index < validation_stop:
            role = "adapter_validation"
        elif index < calibration_start:
            role = "embargo_validation_to_calibration"
        else:
            role = "adapter_calibration"
        global_index = all_index[source_time]
        maturity_index = global_index + horizon
        label_maturity_time = (
            all_dates[maturity_index]
            if maturity_index < len(all_dates)
            else pd.NaT
        )
        latest_matured_index = global_index - horizon
        latest_matured_source = (
            all_dates[latest_matured_index]
            if latest_matured_index >= 0
            else pd.NaT
        )
        rows.append(
            {
                "source_time": source_time,
                "development_role": role,
                "horizon_sessions": horizon,
                "label_maturity_time": label_maturity_time,
                "latest_matured_source_time": latest_matured_source,
                "maturity_guard": (
                    bool(latest_matured_source <= source_time)
                    if pd.notna(latest_matured_source)
                    else False
                ),
            }
        )
    return pd.DataFrame(rows)


def identity_retention(
    metadata: pd.DataFrame,
    allowed_dates: set[pd.Timestamp],
) -> pd.DataFrame:
    selected = metadata.loc[
        metadata["source_time"].isin(allowed_dates),
        ["source_time", "entity_id"],
    ].drop_duplicates()
    groups = {
        pd.Timestamp(date): set(group["entity_id"].astype(str))
        for date, group in selected.groupby("source_time", sort=True)
    }
    dates = sorted(groups)
    rows: list[dict[str, Any]] = []
    for previous, current in zip(dates[:-1], dates[1:]):
        old = groups[previous]
        new = groups[current]
        intersection = old.intersection(new)
        union = old.union(new)
        rows.append(
            {
                "previous_time": previous,
                "current_time": current,
                "previous_entities": len(old),
                "current_entities": len(new),
                "retained_entities": len(intersection),
                "births": len(new - old),
                "deaths": len(old - new),
                "retention_from_previous": (
                    len(intersection) / max(len(old), 1)
                ),
                "jaccard": len(intersection) / max(len(union), 1),
            }
        )
    return pd.DataFrame(rows)


def date_only_exposure_scan(
    finance_root: Path,
    maximum_files: int,
) -> pd.DataFrame:
    roots = [
        finance_root / "reports_full",
        finance_root / "data" / "diagnostics_full",
    ]
    rows: list[dict[str, Any]] = []
    files_seen = 0
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if files_seen >= maximum_files:
                break
            if (
                not path.is_file()
                or path.suffix.lower() not in {".csv", ".parquet"}
                or path_is_protected(path)
            ):
                continue
            try:
                schema = schema_for(path)
                date_column = find_column(
                    list(schema),
                    DATE_ALIASES,
                    required=False,
                )
                if date_column is None:
                    continue
                files_seen += 1
                dates = read_selected(path, [date_column])[date_column]
                dates = pd.to_datetime(dates, errors="coerce").dropna()
                rows.append(
                    {
                        "path": str(path),
                        "rows_date_only_read": int(len(dates)),
                        "minimum_date": (
                            dates.min().date().isoformat()
                            if len(dates)
                            else None
                        ),
                        "maximum_date": (
                            dates.max().date().isoformat()
                            if len(dates)
                            else None
                        ),
                        "unique_dates": int(dates.nunique()),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "path": str(path),
                        "rows_date_only_read": 0,
                        "minimum_date": None,
                        "maximum_date": None,
                        "unique_dates": 0,
                        "error": repr(exc),
                    }
                )
    return pd.DataFrame(rows)


def source_candidates(finance_root: Path) -> pd.DataFrame:
    patterns = re.compile(
        r"full_a_share_predictions_v1|fwd_ret_5d|Future_Return_5D|"
        r"LightGBM|XGBoost|CatBoost|Ridge|RandomForest|market_board|"
        r"Daily_Return",
        re.IGNORECASE,
    )
    rows: list[dict[str, Any]] = []
    for path in sorted((finance_root / "implementation").glob("*.py")):
        if path.name.startswith(("147_", "148_")):
            continue
        lines = path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
        for line_number, line in enumerate(lines, start=1):
            if patterns.search(line):
                rows.append(
                    {
                        "file": str(path),
                        "line": line_number,
                        "text": line.strip()[:500],
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    finance_root = resolve(args.finance_root)
    predictions_path = resolve(args.predictions)
    market_path = resolve(args.market)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(
            f"Output already exists: {out_dir}, {temporary}"
        )
    for label, path in (
        ("finance root", finance_root),
        ("predictions", predictions_path),
        ("market", market_path),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
        if path_is_protected(path):
            raise RuntimeError(f"Refusing protected {label}: {path}")
    prediction_metadata, prediction_audit = standardize_metadata(
        predictions_path,
        require_entity=True,
        require_split=True,
    )
    market_metadata, market_audit = standardize_metadata(
        market_path,
        require_entity=True,
        require_split=False,
    )
    prediction_schema = prediction_audit["schema"]
    market_schema = market_audit["schema"]
    if "source_split" in prediction_metadata:
        split_values = sorted(
            prediction_metadata["source_split"].dropna().unique().tolist()
        )
        safe_split_values = [
            value for value in split_values if split_is_safe(value)
        ]
        safe_prediction_metadata = prediction_metadata.loc[
            prediction_metadata["source_split"].isin(safe_split_values)
        ].copy()
    else:
        split_values = []
        safe_split_values = []
        safe_prediction_metadata = prediction_metadata.copy()
    if safe_prediction_metadata.empty:
        raise RuntimeError(
            "No development-safe rows remain after split filtering"
        )
    all_dates = sorted(
        set(prediction_metadata["source_time"])
        | set(market_metadata["source_time"])
    )
    safe_dates = sorted(
        safe_prediction_metadata["source_time"].unique().tolist()
    )
    roles = build_development_roles(
        safe_dates=safe_dates,
        all_dates=all_dates,
        horizon=args.horizon_sessions,
        fit_fraction=args.fit_fraction,
        validation_fraction=args.validation_fraction,
        minimum_role_dates=args.minimum_role_dates,
    )
    non_embargo = roles.loc[
        ~roles["development_role"].str.startswith("embargo")
    ].copy()
    fit_dates = non_embargo.loc[
        non_embargo["development_role"] == "adapter_fit"
    ]
    validation_dates = non_embargo.loc[
        non_embargo["development_role"] == "adapter_validation"
    ]
    calibration_dates = non_embargo.loc[
        non_embargo["development_role"] == "adapter_calibration"
    ]
    fit_matures_before_validation = bool(
        fit_dates["label_maturity_time"].max()
        < validation_dates["source_time"].min()
    )
    validation_matures_before_calibration = bool(
        validation_dates["label_maturity_time"].max()
        < calibration_dates["source_time"].min()
    )
    role_dates = set(non_embargo["source_time"])
    retention = identity_retention(
        safe_prediction_metadata,
        role_dates,
    )
    exposure = date_only_exposure_scan(
        finance_root,
        args.maximum_exposure_files,
    )
    source_hits = source_candidates(finance_root)
    market_date_set = set(market_metadata["source_time"])
    prediction_date_set = set(safe_prediction_metadata["source_time"])
    aligned_dates = prediction_date_set.intersection(market_date_set)
    daily_return_column = find_column(
        list(market_schema),
        ("Daily_Return", "Adj_Daily_Return", "Log_Return"),
        required=False,
    )
    prediction_column = find_column(
        list(prediction_schema),
        ("pred", "prediction", "score"),
        required=False,
    )
    label_column = find_column(
        list(prediction_schema),
        ("fwd_ret_5d", "Future_Return_5D", "target"),
        required=False,
    )
    exposure_max = None
    if not exposure.empty and exposure["maximum_date"].notna().any():
        exposure_max = pd.to_datetime(
            exposure["maximum_date"],
            errors="coerce",
        ).max()
    data_max = pd.Timestamp(prediction_metadata["source_time"].max())
    fresh_tail_dates = (
        sorted(date for date in prediction_date_set if date > exposure_max)
        if exposure_max is not None and pd.notna(exposure_max)
        else []
    )
    checks = {
        "prediction_current_evidence_available": prediction_column is not None,
        "five_session_label_declared_in_schema": label_column is not None,
        "daily_return_operator_input_available": daily_return_column is not None,
        "stable_entity_identity_available": "entity_id" in prediction_metadata,
        "development_safe_rows_available": len(safe_prediction_metadata) > 0,
        "fit_validation_calibration_roles_available": set(
            non_embargo["development_role"]
        ) == {
            "adapter_fit",
            "adapter_validation",
            "adapter_calibration",
        },
        "market_prediction_date_alignment_available": len(aligned_dates) > 0,
        "maturity_mapping_complete_for_development_roles": bool(
            non_embargo["label_maturity_time"].notna().all()
        ),
        "row_level_maturity_guard_valid": bool(
            non_embargo["maturity_guard"].all()
        ),
        "fit_labels_mature_before_validation": (
            fit_matures_before_validation
        ),
        "validation_labels_mature_before_calibration": (
            validation_matures_before_calibration
        ),
    }
    core_ready = all(checks.values())
    decision = (
        "GO_BUILD_FINANCE_V4_GRAPH_MEMORY_ADAPTER"
        if core_ready
        else "BLOCKED_INPUT_CONTRACT_INCOMPLETE"
    )
    fresh_lockbox_status = (
        "CANDIDATE_UNEXPOSED_TAIL_METADATA_ONLY"
        if len(fresh_tail_dates) >= args.minimum_role_dates
        else "NO_FRESH_LOCKBOX_IDENTIFIED_FROM_EXISTING_ASSETS"
    )
    temporary.mkdir(parents=True, exist_ok=False)
    roles.to_csv(
        temporary / "development_date_manifest.csv",
        index=False,
    )
    retention.to_csv(
        temporary / "stable_identity_retention.csv",
        index=False,
    )
    exposure.to_csv(
        temporary / "legacy_date_exposure_inventory.csv",
        index=False,
    )
    source_hits.to_csv(
        temporary / "source_model_candidates.csv",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "source": "predictions",
                **prediction_audit,
            },
            {
                "source": "market",
                **market_audit,
            },
        ]
    ).to_csv(
        temporary / "input_source_inventory.csv",
        index=False,
    )
    summary = {
        "created_utc": utc_now(),
        "scope": (
            "Metadata, identity, split, source-code, and date exposure only. "
            "No target, residual, future loss, action utility, test "
            "performance, or protected file was read."
        ),
        "decision": decision,
        "fresh_lockbox_status": fresh_lockbox_status,
        "predictions_path": str(predictions_path),
        "market_path": str(market_path),
        "source_split_values_metadata_only": split_values,
        "safe_split_values": safe_split_values,
        "prediction_column": prediction_column,
        "label_column_schema_only": label_column,
        "daily_return_operator_input_column": daily_return_column,
        "horizon_sessions": args.horizon_sessions,
        "prediction_rows_metadata_only": int(len(prediction_metadata)),
        "development_safe_rows_metadata_only": int(
            len(safe_prediction_metadata)
        ),
        "development_safe_dates": int(len(safe_dates)),
        "aligned_market_prediction_dates": int(len(aligned_dates)),
        "development_role_counts": {
            str(key): int(value)
            for key, value in roles["development_role"].value_counts().items()
        },
        "median_entity_retention": (
            float(retention["retention_from_previous"].median())
            if len(retention)
            else None
        ),
        "minimum_entity_retention": (
            float(retention["retention_from_previous"].min())
            if len(retention)
            else None
        ),
        "legacy_maximum_exposed_date_metadata_only": (
            exposure_max.date().isoformat()
            if exposure_max is not None and pd.notna(exposure_max)
            else None
        ),
        "prediction_maximum_date": data_max.date().isoformat(),
        "fresh_tail_candidate_dates": int(len(fresh_tail_dates)),
        "checks": checks,
        "next_stage": (
            "Construct sparse rolling relation operators from development "
            "daily returns, use frozen base predictions as current evidence, "
            "use the causally recurrent posterior state as memory, and fit a "
            "strongly convex graph-memory adapter on adapter_fit only."
        ),
        "forbidden_claim": (
            "Existing action selection, trading direction, and legacy UID "
            "results are not a Finance ROUTECERT V4 result."
        ),
    }
    write_json(temporary / "summary.json", summary)
    status = [
        "# Finance ROUTECERT V4 input and maturity contract",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        f"Fresh-lockbox status: **{fresh_lockbox_status}**",
        "",
        f"- Safe development dates: {len(safe_dates)}",
        f"- Market/prediction aligned dates: {len(aligned_dates)}",
        f"- Median adjacent-date entity retention: {summary['median_entity_retention']}",
        f"- Horizon: {args.horizon_sessions} trading sessions",
        f"- Metadata-only fresh-tail candidates: {len(fresh_tail_dates)}",
        "",
        "This contract read no target, residual, future loss, action utility, "
        "protected performance, or test-performance column.",
        "",
        "The next admissible model is a strongly convex graph-memory adapter "
        "whose sparse relation operator and historical state actually enter "
        "the inference objective. Legacy residual UID proxies remain boundary "
        "evidence only.",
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
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
