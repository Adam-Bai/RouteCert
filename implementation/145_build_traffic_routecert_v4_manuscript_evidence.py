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
DEFAULT_FINAL_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_final_frozen"
)
DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_manuscript_evidence_frozen"
)

PRIMARY_MAP = (
    (
        "model_complementarity_mse",
        "primary_model_complementarity",
        "mse",
        "delta_mse_augmented_minus_core",
    ),
    (
        "model_complementarity_aurc",
        "primary_model_complementarity",
        "aurc",
        "delta_aurc_augmented_minus_core",
    ),
    (
        "model_complementarity_risk50",
        "primary_model_complementarity",
        "risk_at_50",
        "delta_risk50_augmented_minus_core",
    ),
    (
        "direct_routecert_vs_confidence_aurc",
        "primary_direct_confirmation",
        "aurc",
        "delta_direct_aurc_routecert_minus_confidence",
    ),
    (
        "direct_routecert_vs_confidence_risk50",
        "primary_direct_confirmation",
        "risk_at_50",
        "delta_direct_risk50_routecert_minus_confidence",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build immutable manuscript tables from the already frozen Traffic "
            "ROUTECERT V4 lockbox audit. No model, episode, bootstrap, or "
            "statistical result is recomputed."
        )
    )
    parser.add_argument("--final-root", type=Path, default=DEFAULT_FINAL_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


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
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def verify_manifest(root: Path) -> dict[str, str]:
    table = pd.read_csv(root / "output_sha256.csv")
    if not {"file", "sha256"}.issubset(table.columns):
        raise RuntimeError("Malformed final-freeze manifest")
    verified: dict[str, str] = {}
    for row in table.itertuples(index=False):
        path = root / str(row.file)
        actual = sha256_file(path)
        if actual != str(row.sha256):
            raise RuntimeError(f"Final-freeze hash mismatch: {path}")
        verified[path.name] = actual
    return verified


def exact_row(table: pd.DataFrame, family: str, metric: str) -> pd.Series:
    selected = table.loc[(table["family"] == family) & (table["metric"] == metric)]
    if len(selected) != 1:
        raise RuntimeError(f"Expected exactly one row: family={family} metric={metric}")
    return selected.iloc[0]


def fmt(value: float) -> str:
    if abs(value) < 1e-3:
        return f"{value:.3e}"
    return f"{value:.4f}"


def main() -> None:
    args = parse_args()
    final_root = resolve(args.final_root)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(
            "Manuscript evidence output already exists and cannot be replaced: "
            f"{out_dir}, {temporary}"
        )
    required = (
        final_root / "FINAL_FROZEN_LOCKBOX_SUMMARY.json",
        final_root / "paper_ready_lockbox_metrics.csv",
        final_root / "bootstrap_summary_direction_corrected.csv",
        final_root / "hard_checks.csv",
        final_root / "output_sha256.csv",
    )
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    verified = verify_manifest(final_root)
    summary = read_json(final_root / "FINAL_FROZEN_LOCKBOX_SUMMARY.json")
    if summary.get("status") != "FINAL_LOCKBOX_RESULT_FROZEN_DO_NOT_RERUN":
        raise RuntimeError("Final lockbox audit is not frozen")
    if summary.get("decision") != "LOCKBOX_COMPLEMENTARITY_PASS":
        raise RuntimeError("Frozen lockbox decision is not the expected pass")
    hard_checks = pd.read_csv(final_root / "hard_checks.csv")
    if not hard_checks["passed"].astype(bool).all():
        raise RuntimeError("At least one final-freeze hard check is false")

    point_table = pd.read_csv(final_root / "paper_ready_lockbox_metrics.csv")
    bootstrap = pd.read_csv(
        final_root / "bootstrap_summary_direction_corrected.csv"
    ).set_index("comparison")
    frozen_primary = summary["primary_results"]
    primary_rows: list[dict[str, Any]] = []
    for label, family, metric, comparison in PRIMARY_MAP:
        point = exact_row(point_table, family, metric)
        inference = bootstrap.loc[comparison]
        frozen = frozen_primary[comparison]
        full_delta = float(point["delta_augmented_minus_baseline"])
        baseline = float(point["baseline_value"])
        relative_reduction = -full_delta / baseline if baseline > 0.0 else np.nan
        row = {
            "result": label,
            "metric": metric,
            "baseline": str(point["baseline"]),
            "augmented": str(point["augmented"]),
            "baseline_value": baseline,
            "augmented_value": float(point["augmented_value"]),
            "full_sample_delta": full_delta,
            "relative_reduction_percent": 100.0 * relative_reduction,
            "bootstrap_mean_delta": float(inference["mean"]),
            "bootstrap_ci_lower_95": float(inference["ci_lower_95"]),
            "bootstrap_ci_upper_95": float(inference["ci_upper_95"]),
            "bootstrap_favorable_fraction": float(
                inference["favorable_fraction"]
            ),
            "p_one_sided": float(frozen["p_one_sided"]),
            "holm_primary_p": float(frozen["holm_primary_p"]),
            "passed": bool(frozen["passed"]),
            "reporting_note": (
                "full_sample_delta is the manuscript point estimate; "
                "bootstrap_mean_delta is not the point estimate"
            ),
        }
        if not (
            row["passed"]
            and row["full_sample_delta"] < 0.0
            and row["bootstrap_ci_upper_95"] < 0.0
            and row["holm_primary_p"] < 0.05
        ):
            raise RuntimeError(f"Primary manuscript row failed: {label}")
        primary_rows.append(row)
    primary_table = pd.DataFrame(primary_rows)

    secondary_rows: list[dict[str, Any]] = []
    secondary_map = {
        "brier": "delta_brier_augmented_minus_core",
        "log_loss": "delta_logloss_augmented_minus_core",
        "auc": "delta_auc_augmented_minus_core",
        "average_precision": "delta_ap_augmented_minus_core",
    }
    for metric, comparison in secondary_map.items():
        point = exact_row(point_table, "secondary_binary", metric)
        inference = bootstrap.loc[comparison]
        baseline = float(point["baseline_value"])
        augmented = float(point["augmented_value"])
        delta = augmented - baseline
        secondary_rows.append(
            {
                "metric": metric,
                "baseline_value": baseline,
                "augmented_value": augmented,
                "full_sample_delta": delta,
                "favorable_direction": str(point["favorable_direction"]),
                "bootstrap_ci_lower_95": float(inference["ci_lower_95"]),
                "bootstrap_ci_upper_95": float(inference["ci_upper_95"]),
                "bootstrap_favorable_fraction": float(
                    inference["favorable_fraction"]
                ),
                "p_one_sided_direction_corrected": float(
                    inference["p_one_sided_direction_corrected"]
                ),
                "claim_status": "descriptive_secondary_no_multiplicity_claim",
            }
        )
    secondary_table = pd.DataFrame(secondary_rows)

    temporary.mkdir(parents=True, exist_ok=False)
    primary_table.to_csv(temporary / "table_primary_lockbox.csv", index=False)
    secondary_table.to_csv(temporary / "table_secondary_binary.csv", index=False)

    markdown_lines = [
        "# Traffic ROUTECERT V4 manuscript evidence",
        "",
        "Status: frozen one-time lockbox; never rerun.",
        "",
        "## Primary results",
        "",
        "| Comparison | Baseline | ROUTECERT | Full-sample delta | Relative reduction | 95% block-bootstrap CI | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary_rows:
        markdown_lines.append(
            "| "
            + str(row["result"])
            + " | "
            + fmt(float(row["baseline_value"]))
            + " | "
            + fmt(float(row["augmented_value"]))
            + " | "
            + fmt(float(row["full_sample_delta"]))
            + " | "
            + f"{float(row['relative_reduction_percent']):.1f}%"
            + " | ["
            + fmt(float(row["bootstrap_ci_lower_95"]))
            + ", "
            + fmt(float(row["bootstrap_ci_upper_95"]))
            + "] | "
            + f"{float(row['holm_primary_p']):.6f} |"
        )
    markdown_lines.extend(
        [
            "",
            "All five comparisons were frozen before opening, used 5,000 paired moving-block bootstrap replicates (block length 22), and retained a strictly favorable 95% interval after Holm family-wise correction.",
            "",
            "## Paper-ready claim",
            "",
            "On the fresh exact-internal METR-LA-grounded semi-real lockbox, adding ROUTECERT to frozen confidence and current-state controls reduced continuous-loss MSE by 14.6%, AURC by 51.5%, and risk at 50% coverage by 77.4%. Direct ROUTECERT ranking reduced AURC by 81.4% and risk at 50% coverage by 90.3% relative to confidence. All five pre-specified comparisons had strictly favorable moving-block bootstrap intervals and Holm-adjusted p = 0.0009998.",
            "",
            "## Required qualification",
            "",
            "The certificate was not significantly better than raw graph drift, binary endpoints were secondary, and this exact-internal grounded semi-real result is not a natural deployment guarantee.",
            "",
            "## Reporting convention",
            "",
            "Use `full_sample_delta` as the point estimate and the paired block-bootstrap quantiles as the confidence interval. The historical `primary_results.point_delta` field is the bootstrap mean delta and must not be copied as the full-sample point estimate.",
        ]
    )
    (temporary / "MANUSCRIPT_EVIDENCE.md").write_text(
        "\n".join(markdown_lines) + "\n", encoding="utf-8"
    )

    latex_lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Comparison & Baseline & ROUTECERT & Rel. red. & 95\% CI of $\Delta$ \\",
        r"\midrule",
    ]
    labels = {
        "model_complementarity_mse": "MSE (augmented vs. core)",
        "model_complementarity_aurc": "AURC (augmented vs. core)",
        "model_complementarity_risk50": "Risk@50 (augmented vs. core)",
        "direct_routecert_vs_confidence_aurc": "AURC (direct vs. confidence)",
        "direct_routecert_vs_confidence_risk50": "Risk@50 (direct vs. confidence)",
    }
    for row in primary_rows:
        latex_lines.append(
            labels[str(row["result"])]
            + " & "
            + fmt(float(row["baseline_value"]))
            + " & "
            + fmt(float(row["augmented_value"]))
            + " & "
            + f"{float(row['relative_reduction_percent']):.1f}\\%"
            + " & $["
            + fmt(float(row["bootstrap_ci_lower_95"]))
            + ", "
            + fmt(float(row["bootstrap_ci_upper_95"]))
            + "]$ \\\\"
        )
    latex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    (temporary / "table_primary_lockbox.tex").write_text(
        "\n".join(latex_lines) + "\n", encoding="utf-8"
    )

    evidence_summary = {
        "created_utc": utc_now(),
        "status": "MANUSCRIPT_EVIDENCE_FROZEN",
        "source_final_root": str(final_root),
        "source_manifest_verified": bool(verified),
        "source_summary_sha256": sha256_file(
            final_root / "FINAL_FROZEN_LOCKBOX_SUMMARY.json"
        ),
        "primary_rows": len(primary_table),
        "secondary_rows": len(secondary_table),
        "all_primary_passed": bool(primary_table["passed"].all()),
        "point_estimate_rule": "full-sample delta from paper_ready_lockbox_metrics.csv",
        "interval_rule": "paired moving-block bootstrap quantiles",
        "multiplicity_rule": "Holm over five frozen primary comparisons",
        "non_claims": summary["preserved_non_claims"],
    }
    write_json(temporary / "summary.json", evidence_summary)
    manifest_rows = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest_rows.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(
        temporary / "output_sha256.csv", index=False
    )
    os.replace(temporary, out_dir)
    print((out_dir / "MANUSCRIPT_EVIDENCE.md").read_text(encoding="utf-8"))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
