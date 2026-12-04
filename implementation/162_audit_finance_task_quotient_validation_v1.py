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
DEFAULT_OUT = ROOT / "reports_full" / "finance_task_quotient_validation_block_audit_v1"
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Paired moving-block validation audit separating the finance "
            "quotient-posterior gain from the certificate's marginal gain."
        )
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260722)
    parser.add_argument("--block-length", type=int, default=2)
    parser.add_argument("--cvar-alpha", type=float, default=0.90)
    parser.add_argument("--risk-aversion", type=float, default=0.50)
    parser.add_argument("--drawdown-aversion", type=float, default=0.25)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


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


def empirical_cvar(losses: np.ndarray, alpha: float) -> float:
    losses = np.sort(np.asarray(losses, dtype=np.float64))
    count = max(1, int(math.ceil((1.0 - alpha) * len(losses))))
    return float(np.mean(losses[-count:]))


def maximum_drawdown(returns: np.ndarray) -> float:
    cumulative = np.concatenate([[0.0], np.cumsum(returns)])
    drawdown = np.maximum.accumulate(cumulative) - cumulative
    return float(np.max(drawdown))


def metrics(
    returns: np.ndarray,
    cvar_alpha: float,
    risk_aversion: float,
    drawdown_aversion: float,
) -> dict[str, float]:
    returns = np.asarray(returns, dtype=np.float64)
    cvar = empirical_cvar(-returns, cvar_alpha)
    drawdown = maximum_drawdown(returns)
    tail_penalty = risk_aversion * cvar + drawdown_aversion * drawdown
    mean_return = float(np.mean(returns))
    return {
        "mean_net_return": mean_return,
        "cvar_loss": cvar,
        "maximum_drawdown": drawdown,
        "tail_penalty": tail_penalty,
        "selection_utility": mean_return - tail_penalty,
    }


def circular_block_indices(
    rng: np.random.Generator,
    n: int,
    block_length: int,
) -> np.ndarray:
    blocks = int(math.ceil(n / block_length))
    starts = rng.integers(0, n, size=blocks)
    indices = np.concatenate(
        [(start + np.arange(block_length, dtype=np.int64)) % n for start in starts]
    )
    return indices[:n]


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    m = len(ordered)
    for index, (name, value) in enumerate(ordered):
        candidate = min(1.0, (m - index) * value)
        running = max(running, candidate)
        adjusted[name] = running
    return adjusted


def main() -> None:
    args = parse_args()
    source = resolve(args.source_root)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    summary_path = source / "summary.json"
    series_path = source / "validation_portfolio_series.csv"
    for path in (summary_path, series_path):
        if not path.exists():
            raise FileNotFoundError(path)
    source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if source_summary.get("decision") != "GO_FINANCE_TASK_QUOTIENT_DECISION_DEVELOPMENT_ONLY":
        raise RuntimeError("Source development gate did not pass")
    if args.block_length < 2:
        raise ValueError("Use at least two non-overlapping five-session observations")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_dir}; use --overwrite")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)

    table = pd.read_csv(series_path)
    table["source_time"] = pd.to_datetime(table["source_time"])
    pivot = table.pivot(index="source_time", columns="strategy", values="net_return")
    required = [
        "current_evidence",
        "old_full_posterior",
        "quotient_posterior",
        "task_quotient_robust",
    ]
    missing = [name for name in required if name not in pivot.columns]
    if missing:
        raise RuntimeError(f"Missing strategies: {missing}")
    pivot = pivot[required].sort_index()
    if pivot.isna().any().any():
        raise RuntimeError("Strategy/date alignment contains missing returns")
    n = len(pivot)
    if n != 14:
        raise RuntimeError(f"Expected 14 frozen validation rebalances, got {n}")

    comparisons = {
        "quotient_minus_current": ("quotient_posterior", "current_evidence"),
        "robust_minus_quotient": ("task_quotient_robust", "quotient_posterior"),
        "robust_minus_current": ("task_quotient_robust", "current_evidence"),
        "robust_minus_old_posterior": (
            "task_quotient_robust",
            "old_full_posterior",
        ),
    }
    point_metrics = {
        strategy: metrics(
            pivot[strategy].to_numpy(dtype=np.float64),
            args.cvar_alpha,
            args.risk_aversion,
            args.drawdown_aversion,
        )
        for strategy in required
    }
    point_rows = []
    for comparison, (candidate, baseline) in comparisons.items():
        row = {"comparison": comparison, "candidate": candidate, "baseline": baseline}
        for metric_name in point_metrics[candidate]:
            row[f"delta_{metric_name}"] = (
                point_metrics[candidate][metric_name]
                - point_metrics[baseline][metric_name]
            )
        point_rows.append(row)
    point = pd.DataFrame(point_rows)

    rng = np.random.default_rng(args.bootstrap_seed)
    bootstrap_rows = []
    values = {name: pivot[name].to_numpy(dtype=np.float64) for name in required}
    for replicate in range(args.bootstrap_replicates):
        indices = circular_block_indices(rng, n, args.block_length)
        sampled_metrics = {
            strategy: metrics(
                returns[indices],
                args.cvar_alpha,
                args.risk_aversion,
                args.drawdown_aversion,
            )
            for strategy, returns in values.items()
        }
        for comparison, (candidate, baseline) in comparisons.items():
            row = {"replicate": replicate, "comparison": comparison}
            for metric_name in sampled_metrics[candidate]:
                row[f"delta_{metric_name}"] = (
                    sampled_metrics[candidate][metric_name]
                    - sampled_metrics[baseline][metric_name]
                )
            bootstrap_rows.append(row)
    bootstrap = pd.DataFrame(bootstrap_rows)

    summary_rows = []
    for comparison in comparisons:
        subset = bootstrap.loc[bootstrap["comparison"].eq(comparison)]
        point_row = point.loc[point["comparison"].eq(comparison)].iloc[0]
        for metric_name in point_metrics[required[0]]:
            column = f"delta_{metric_name}"
            samples = subset[column].to_numpy(dtype=np.float64)
            favorable = samples > 0.0 if metric_name in {
                "mean_net_return",
                "selection_utility",
            } else samples < 0.0
            summary_rows.append(
                {
                    "comparison": comparison,
                    "metric": metric_name,
                    "point_delta": float(point_row[column]),
                    "ci_lower_95": float(np.quantile(samples, 0.025)),
                    "ci_upper_95": float(np.quantile(samples, 0.975)),
                    "favorable_fraction": float(np.mean(favorable)),
                    "p_one_sided": float((1.0 + np.sum(~favorable)) / (len(samples) + 1.0)),
                }
            )
    bootstrap_summary = pd.DataFrame(summary_rows)

    primary_names = ["quotient_minus_current", "robust_minus_quotient"]
    primary = bootstrap_summary.loc[
        bootstrap_summary["comparison"].isin(primary_names)
        & bootstrap_summary["metric"].eq("tail_penalty")
    ].copy()
    adjusted = holm_adjust(
        {
            row["comparison"]: float(row["p_one_sided"])
            for _, row in primary.iterrows()
        }
    )
    bootstrap_summary["holm_primary_tail_q"] = np.nan
    for comparison, q_value in adjusted.items():
        mask = bootstrap_summary["comparison"].eq(comparison) & bootstrap_summary[
            "metric"
        ].eq("tail_penalty")
        bootstrap_summary.loc[mask, "holm_primary_tail_q"] = q_value

    lookup = bootstrap_summary.set_index(["comparison", "metric"])
    quotient_tail = lookup.loc[("quotient_minus_current", "tail_penalty")]
    certificate_tail = lookup.loc[("robust_minus_quotient", "tail_penalty")]
    quotient_stable = bool(
        quotient_tail["point_delta"] < 0.0
        and quotient_tail["ci_upper_95"] < 0.0
        and quotient_tail["holm_primary_tail_q"] <= 0.05
    )
    certificate_stable = bool(
        certificate_tail["point_delta"] < 0.0
        and certificate_tail["ci_upper_95"] < 0.0
        and certificate_tail["holm_primary_tail_q"] <= 0.05
    )
    certificate_point = bool(certificate_tail["point_delta"] < 0.0)
    if quotient_stable and certificate_stable:
        decision = "GO_FINANCE_POSTERIOR_AND_CERTIFICATE_TAIL_BLOCK_STABLE"
    elif quotient_stable and certificate_point:
        decision = "GO_FINANCE_POSTERIOR_TAIL_STABLE_CERTIFICATE_POINT_ONLY"
    elif quotient_stable:
        decision = "GO_FINANCE_POSTERIOR_TAIL_STABLE_CERTIFICATE_NO_INCREMENT"
    else:
        decision = "BOUNDARY_FINANCE_TAIL_GAIN_NOT_BLOCK_STABLE"

    point.to_csv(temporary / "point_comparison_deltas.csv", index=False)
    bootstrap.to_csv(temporary / "bootstrap_replicates.csv", index=False)
    bootstrap_summary.to_csv(temporary / "bootstrap_summary.csv", index=False)
    summary = {
        "created_utc": utc_now(),
        "scope": (
            "Frozen development-validation paired moving-block audit; no model, "
            "rank, kappa, posterior, decision objective, or protected split was retuned."
        ),
        "decision": decision,
        "validation_rebalances": n,
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "block_length_in_five_session_rebalances": args.block_length,
        "source_summary_sha256": sha256_file(summary_path),
        "quotient_posterior_tail_block_stable": quotient_stable,
        "certificate_incremental_tail_block_stable": certificate_stable,
        "certificate_incremental_tail_point_favorable": certificate_point,
        "claim_boundary": (
            "A posterior-level task-adaptation gain and a certificate-marginal gain "
            "are separate claims. Only comparisons whose paired interval excludes "
            "zero may be called block-stable. Fourteen validation rebalances remain "
            "small-sample development evidence, not a fresh lockbox."
        ),
    }
    write_json(temporary / "summary.json", summary)
    lines = [
        "# Finance task-conditioned quotient validation block audit",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Validation rebalances: {n}",
        f"- Bootstrap replicates: {args.bootstrap_replicates}",
        f"- Block length: {args.block_length} five-session rebalances",
        f"- Quotient posterior tail gain block-stable: {quotient_stable}",
        f"- Certificate marginal tail gain block-stable: {certificate_stable}",
        f"- Certificate marginal tail point favorable: {certificate_point}",
        "",
        "The posterior adaptation and certificate shrinkage are audited separately.",
        "This is development-only evidence and not a fresh lockbox.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
