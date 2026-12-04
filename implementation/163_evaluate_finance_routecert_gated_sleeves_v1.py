from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "reports_full" / "finance_task_quotient_decision_streaming_v1"
DEFAULT_OUT = ROOT / "reports_full" / "finance_routecert_gated_sleeves_v1"
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Development-only reliability-gated mixture of aggressive current "
            "evidence and conservative quotient posterior using five staggered sleeves."
        )
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--gate-max-grid", default="0.25,0.5,0.75,1")
    parser.add_argument("--gate-slope-grid", default="0.5,1,2,4")
    parser.add_argument("--gate-threshold-grid", default="-1,0,1")
    parser.add_argument("--static-mixture-grid", default="0,0.25,0.5,0.75,1")
    parser.add_argument("--inner-validation-fraction", type=float, default=0.20)
    parser.add_argument("--horizon-sessions", type=int, default=5)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0)
    parser.add_argument("--cvar-alpha", type=float, default=0.90)
    parser.add_argument("--risk-aversion", type=float, default=0.50)
    parser.add_argument("--drawdown-aversion", type=float, default=0.25)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def parse_grid(value: str) -> list[float]:
    grid = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    if not grid or not np.isfinite(grid).all():
        raise ValueError(f"Invalid grid: {value}")
    return grid


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def portfolio_weights(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    centered = score - np.mean(score)
    scale = float(np.sum(np.abs(centered)))
    return np.zeros_like(centered) if scale <= EPS else centered / scale


def mix_weights(current: np.ndarray, quotient: np.ndarray, gate: float) -> np.ndarray:
    mixed = (1.0 - gate) * current + gate * quotient
    mixed -= np.mean(mixed)
    scale = float(np.sum(np.abs(mixed)))
    return np.zeros_like(mixed) if scale <= EPS else mixed / scale


def sigmoid(value: float) -> float:
    if value >= 0.0:
        inverse = math.exp(-value)
        return 1.0 / (1.0 + inverse)
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def empirical_cvar(losses: np.ndarray, alpha: float) -> float:
    losses = np.sort(np.asarray(losses, dtype=np.float64))
    count = max(1, int(math.ceil((1.0 - alpha) * len(losses))))
    return float(np.mean(losses[-count:]))


def maximum_drawdown(returns: np.ndarray) -> float:
    cumulative = np.concatenate([[0.0], np.cumsum(returns)])
    return float(np.max(np.maximum.accumulate(cumulative) - cumulative))


def performance_metrics(series: pd.DataFrame, args: argparse.Namespace) -> dict[str, float]:
    returns = series["net_return"].to_numpy(dtype=np.float64)
    cvar = empirical_cvar(-returns, args.cvar_alpha)
    drawdown = maximum_drawdown(returns)
    mean_return = float(np.mean(returns))
    penalty = args.risk_aversion * cvar + args.drawdown_aversion * drawdown
    standard_deviation = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    return {
        "dates": int(len(series)),
        "mean_net_return": mean_return,
        "net_return_std": standard_deviation,
        "mean_over_std": mean_return / max(standard_deviation, EPS),
        "cvar_loss": cvar,
        "maximum_drawdown": drawdown,
        "tail_penalty": penalty,
        "selection_utility": mean_return - penalty,
        "mean_turnover": float(series["turnover"].mean()),
        "cumulative_net_return_additive": float(np.sum(returns)),
    }


def prepare_daily_contract(entity: pd.DataFrame, selected_rank: int) -> pd.DataFrame:
    table = entity.loc[entity["background_rank"].eq(selected_rank)].copy()
    table["source_time"] = pd.to_datetime(table["source_time"]).dt.normalize()
    rows = []
    for (source_time, role), group in table.groupby(
        ["source_time", "development_role"], sort=True
    ):
        group = group.sort_values("entity_id", kind="mergesort")
        certificate = group["entity_certificate"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "source_time": source_time,
                "development_role": role,
                "entity_ids": group["entity_id"].astype(str).to_numpy(),
                "future_target": group["future_target"].to_numpy(dtype=np.float64),
                "current_weights": portfolio_weights(
                    group["current_evidence"].to_numpy(dtype=np.float64)
                ),
                "quotient_weights": portfolio_weights(
                    group["quotient_posterior_state"].to_numpy(dtype=np.float64)
                ),
                "certificate_statistic": float(
                    np.log1p(np.quantile(np.maximum(certificate, 0.0), 0.90))
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("source_time").reset_index(drop=True)


def simulate_sleeves(
    daily: pd.DataFrame,
    gate_values: dict[pd.Timestamp, float],
    strategy: str,
    args: argparse.Namespace,
) -> pd.DataFrame:
    previous_by_sleeve: list[dict[str, float]] = [
        {} for _ in range(args.horizon_sessions)
    ]
    cost_rate = args.transaction_cost_bps / 10000.0
    rows = []
    for global_index, row in daily.iterrows():
        current = np.asarray(row["current_weights"], dtype=np.float64)
        quotient = np.asarray(row["quotient_weights"], dtype=np.float64)
        gate = float(gate_values[pd.Timestamp(row["source_time"])])
        if strategy == "current_evidence":
            weights = current
        elif strategy == "quotient_posterior":
            weights = quotient
        else:
            weights = mix_weights(current, quotient, gate)
        entity_ids = np.asarray(row["entity_ids"], dtype=str)
        previous = previous_by_sleeve[global_index % args.horizon_sessions]
        aligned = np.asarray([previous.get(entity, 0.0) for entity in entity_ids])
        current_ids = set(entity_ids)
        disappeared = sum(
            abs(weight) for entity, weight in previous.items() if entity not in current_ids
        )
        turnover = float(np.sum(np.abs(weights - aligned)) + disappeared)
        gross_horizon_return = float(
            np.dot(weights, np.asarray(row["future_target"], dtype=np.float64))
        )
        # One of five equally funded sleeves matures per session.
        net_return = (
            gross_horizon_return - cost_rate * turnover
        ) / args.horizon_sessions
        rows.append(
            {
                "source_time": row["source_time"],
                "development_role": row["development_role"],
                "strategy": strategy,
                "gate": gate,
                "gross_horizon_return": gross_horizon_return,
                "turnover": turnover,
                "net_return": net_return,
            }
        )
        previous_by_sleeve[global_index % args.horizon_sessions] = {
            entity: float(weight) for entity, weight in zip(entity_ids, weights)
        }
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    source = resolve(args.source_root)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    summary_path = source / "summary.json"
    entity_path = source / "task_quotient_entity_contract.parquet"
    for path in (summary_path, entity_path):
        if not path.exists():
            raise FileNotFoundError(path)
    source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if source_summary.get("decision") != "GO_FINANCE_TASK_QUOTIENT_DECISION_DEVELOPMENT_ONLY":
        raise RuntimeError("Source development gate did not pass")
    if args.horizon_sessions != 5:
        raise RuntimeError("This frozen development contract has a five-session target")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_dir}; use --overwrite")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)

    selected_rank = int(source_summary["selected_background_rank"])
    entity = pd.read_parquet(entity_path)
    daily = prepare_daily_contract(entity, selected_rank)
    fit_dates = sorted(
        daily.loc[daily["development_role"].eq("adapter_fit"), "source_time"].unique()
    )
    cut = max(
        1,
        min(
            len(fit_dates) - 1,
            int(math.floor((1.0 - args.inner_validation_fraction) * len(fit_dates))),
        ),
    )
    gate_fit_dates = set(fit_dates[:cut])
    selection_dates = set(fit_dates[cut:])
    fit_statistics = daily.loc[
        daily["source_time"].isin(gate_fit_dates), "certificate_statistic"
    ].to_numpy(dtype=np.float64)
    location = float(np.median(fit_statistics))
    mad = float(np.median(np.abs(fit_statistics - location)))
    scale = max(1.4826 * mad, float(np.std(fit_statistics)), 1e-8)
    daily["certificate_z"] = (daily["certificate_statistic"] - location) / scale

    gate_max_grid = parse_grid(args.gate_max_grid)
    slope_grid = parse_grid(args.gate_slope_grid)
    threshold_grid = parse_grid(args.gate_threshold_grid)
    static_grid = parse_grid(args.static_mixture_grid)
    candidate_rows = []
    candidate_series: dict[tuple[float, float, float], pd.DataFrame] = {}
    for maximum in gate_max_grid:
        for slope in slope_grid:
            for threshold in threshold_grid:
                key = (maximum, slope, threshold)
                gate_values = {
                    pd.Timestamp(row.source_time): maximum
                    * sigmoid(slope * (float(row.certificate_z) - threshold))
                    for row in daily.itertuples()
                }
                series = simulate_sleeves(daily, gate_values, "certificate_gate", args)
                candidate_series[key] = series
                selection = series.loc[series["source_time"].isin(selection_dates)]
                candidate_rows.append(
                    {
                        "gate_max": maximum,
                        "gate_slope": slope,
                        "gate_threshold_z": threshold,
                        **performance_metrics(selection, args),
                    }
                )
    gate_selection = pd.DataFrame(candidate_rows).sort_values(
        ["selection_utility", "tail_penalty", "gate_max", "gate_slope", "gate_threshold_z"],
        ascending=[False, True, True, True, True],
        kind="mergesort",
    )
    best = gate_selection.iloc[0]
    best_key = (
        float(best["gate_max"]),
        float(best["gate_slope"]),
        float(best["gate_threshold_z"]),
    )
    selected_gate_series = candidate_series[best_key]

    static_rows = []
    static_series: dict[float, pd.DataFrame] = {}
    for mixture in static_grid:
        gate_values = {
            pd.Timestamp(source_time): mixture for source_time in daily["source_time"]
        }
        series = simulate_sleeves(daily, gate_values, "static_mixture", args)
        static_series[mixture] = series
        selection = series.loc[series["source_time"].isin(selection_dates)]
        static_rows.append(
            {"static_mixture": mixture, **performance_metrics(selection, args)}
        )
    static_selection = pd.DataFrame(static_rows).sort_values(
        ["selection_utility", "tail_penalty", "static_mixture"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    selected_static = float(static_selection.iloc[0]["static_mixture"])

    zero_gate = {pd.Timestamp(value): 0.0 for value in daily["source_time"]}
    one_gate = {pd.Timestamp(value): 1.0 for value in daily["source_time"]}
    series_map = {
        "current_evidence": simulate_sleeves(daily, zero_gate, "current_evidence", args),
        "quotient_posterior": simulate_sleeves(
            daily, one_gate, "quotient_posterior", args
        ),
        "fit_selected_static_mixture": static_series[selected_static],
        "certificate_gated_mixture": selected_gate_series,
    }
    validation_rows = []
    output_series = []
    for strategy, series in series_map.items():
        validation = series.loc[
            series["development_role"].eq("adapter_validation")
        ].copy()
        validation["strategy"] = strategy
        validation_rows.append(
            {
                "strategy": strategy,
                "selected_background_rank": selected_rank,
                **performance_metrics(validation, args),
            }
        )
        output_series.append(validation)
    validation = pd.DataFrame(validation_rows)
    validation_series = pd.concat(output_series, ignore_index=True)
    lookup = validation.set_index("strategy")
    gated = lookup.loc["certificate_gated_mixture"]
    current = lookup.loc["current_evidence"]
    static = lookup.loc["fit_selected_static_mixture"]
    quotient = lookup.loc["quotient_posterior"]
    comparisons = []
    for name, baseline in (
        ("gated_minus_current", current),
        ("gated_minus_static", static),
        ("gated_minus_quotient", quotient),
    ):
        comparisons.append(
            {
                "comparison": name,
                **{
                    f"delta_{column}": float(gated[column] - baseline[column])
                    for column in (
                        "mean_net_return",
                        "cvar_loss",
                        "maximum_drawdown",
                        "tail_penalty",
                        "selection_utility",
                    )
                },
            }
        )
    comparison_table = pd.DataFrame(comparisons)
    improves_current_tail = bool(
        gated["cvar_loss"] < current["cvar_loss"]
        and gated["maximum_drawdown"] < current["maximum_drawdown"]
    )
    improves_current_utility = bool(
        gated["selection_utility"] > current["selection_utility"]
    )
    incremental_over_static = bool(
        gated["selection_utility"] > static["selection_utility"]
        and gated["tail_penalty"] < static["tail_penalty"]
    )
    if improves_current_tail and improves_current_utility and incremental_over_static:
        decision = "GO_FINANCE_CERTIFICATE_GATING_DEVELOPMENT_ONLY"
    elif improves_current_tail and incremental_over_static:
        decision = "BOUNDARY_GATING_INCREMENTAL_BUT_CURRENT_UTILITY_NOT_IMPROVED"
    elif improves_current_tail:
        decision = "BOUNDARY_GATING_TAIL_ONLY_NO_STATIC_INCREMENT"
    else:
        decision = "BOUNDARY_FINANCE_CERTIFICATE_GATING_NO_INCREMENT"

    gate_selection.to_csv(temporary / "inner_fit_gate_selection.csv", index=False)
    static_selection.to_csv(temporary / "inner_fit_static_selection.csv", index=False)
    validation.to_csv(temporary / "validation_metrics.csv", index=False)
    comparison_table.to_csv(temporary / "validation_comparisons.csv", index=False)
    validation_series.to_csv(temporary / "validation_series.csv", index=False)
    summary = {
        "created_utc": utc_now(),
        "scope": (
            "Finance development-only reliability-gated staggered-sleeve diagnostic; "
            "no test, lockbox, calibration performance, or protected split was read."
        ),
        "decision": decision,
        "selected_background_rank": selected_rank,
        "selected_gate": {
            "maximum": best_key[0],
            "slope": best_key[1],
            "threshold_z": best_key[2],
        },
        "selected_static_mixture": selected_static,
        "certificate_normalization": {
            "source": "early adapter_fit only",
            "location": location,
            "scale": scale,
            "statistic": "log1p(cross-sectional q90 entity certificate)",
        },
        "validation_dates": int(
            daily["development_role"].eq("adapter_validation").sum()
        ),
        "horizon_sessions": args.horizon_sessions,
        "transaction_cost_bps": args.transaction_cost_bps,
        "improves_current_tail_point": improves_current_tail,
        "improves_current_utility_point": improves_current_utility,
        "incremental_over_fit_selected_static_mixture_point": incremental_over_static,
        "source_summary_sha256": sha256_file(summary_path),
        "claim_boundary": (
            "This is an explicitly post-boundary development iteration. The gate "
            "controls trust between two frozen inference states and does not infer "
            "action direction from reliability alone. Any favorable validation result "
            "requires a separate paired block audit and a future untouched period."
        ),
    }
    write_json(temporary / "summary.json", summary)
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(
            [
                "# Finance reliability-gated staggered sleeves v1",
                "",
                f"Created at: {summary['created_utc']}",
                "",
                f"Decision: **{decision}**",
                "",
                f"- Selected rank: {selected_rank}",
                f"- Selected gate: {summary['selected_gate']}",
                f"- Selected static mixture: {selected_static}",
                f"- Validation dates: {summary['validation_dates']}",
                f"- Improves current tail: {improves_current_tail}",
                f"- Improves current utility: {improves_current_utility}",
                f"- Incremental over static mixture: {incremental_over_static}",
                "",
                "Development only; any positive result requires block audit and a fresh period.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        path.name: sha256_file(path)
        for path in sorted(temporary.iterdir())
        if path.is_file()
    }
    write_json(temporary / "output_sha256_manifest.json", manifest)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    temporary.replace(out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
