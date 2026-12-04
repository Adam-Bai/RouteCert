#!/usr/bin/env python3
"""Build claim-bounded LaTeX/Markdown snippets from P1 development audits.

The script refuses to emit manuscript-ready prose unless all three source
summaries have PASS decisions. It does not modify the main manuscript.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--horizon-root", type=Path, required=True)
    p.add_argument("--ablation-root", type=Path, required=True)
    p.add_argument("--radius-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args()


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(x: float, digits: int = 4) -> str:
    return f"{float(x):.{digits}g}"


def main():
    args = parse_args()
    h = read_json(args.horizon_root / "summary.json")
    a = read_json(args.ablation_root / "summary.json")
    r = read_json(args.radius_root / "summary.json")
    expected = {
        "horizon": "PASS_DEVELOPMENT_HORIZON_SWEEP",
        "ablation": "PASS_PEMS_BAY_ADAPTER_FIT_OMEGA_TO_Z_ABLATION",
        "radius": "PASS_EXACT_RADIUS_CONVERGENCE_RUNTIME_AUDIT",
    }
    actual = {"horizon": h.get("decision"), "ablation": a.get("decision"), "radius": r.get("decision")}
    failures = {k: (actual[k], expected[k]) for k in expected if actual[k] != expected[k]}
    if failures:
        raise RuntimeError(f"P1 sources are not all admitted: {failures}")

    out = args.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    hrows = sorted(h["grouped"], key=lambda x: int(x["horizon"]))
    first, last = hrows[0], hrows[-1]

    point = a["point_task_hidden_update_spearman"]
    diffs = a["paired_block_bootstrap_differences"]
    z_omega = diffs["z_minus_omega_task_spearman"]
    task_z_z = diffs["task_z_minus_z_task_spearman"]

    conv = pd.read_csv(args.radius_root / r["grouped_file"])
    audit_it = int(r["audit_iteration"])
    target = conv.loc[conv["iterations"].eq(audit_it)].copy()
    small = target.loc[target["reference_type"].eq("explicit_svd")]
    largest = target.sort_values("nodes").iloc[-1]
    max_small_q95 = float(small["relative_error_q95"].max())

    tex = rf"""% Generated from development/controlled P1 audits. Do not relabel as lockbox evidence.
\paragraph{{Horizon dependence (development only).}}
Across predeclared horizons $h\in\{{{','.join(str(x['horizon']) for x in hrows)}\}}$,
both certificate branches retain zero violations and zero curvature failures.
The separated median width changes from ${fmt(first['separated_width_median'])}$ at
$h={first['horizon']}$ to ${fmt(last['separated_width_median'])}$ at
$h={last['horizon']}$, while the corresponding certification fraction under the
single descriptive longest-horizon ceiling changes from
${100*first['certified_fraction']:.1f}\%$ to ${100*last['certified_fraction']:.1f}\%$.
This is a development-only sensitivity analysis and does not retune a protected threshold.

\paragraph{{$D\!\to\!\Omega\!\to\!z$ mechanism ablation (adapter fit only).}}
On {a['rows']} frozen PEMS-BAY adapter-fit mechanism pairs, Spearman association
with the task-projected hidden update is
${fmt(point['operator_defect'])}$ for the operator defect,
${fmt(point['omega'])}$ for $\Omega$,
${fmt(point['z'])}$ for $z$, and
${fmt(point['task_z'])}$ after the frozen task projection.
The paired moving-block difference $z-\Omega$ has point value
${fmt(z_omega['point_difference'])}$ and 95\% interval
$[{fmt(z_omega['ci_lower_95'])},{fmt(z_omega['ci_upper_95'])}]$; the additional
task-projection difference has point value ${fmt(task_z_z['point_difference'])}$
and interval $[{fmt(task_z_z['ci_lower_95'])},{fmt(task_z_z['ci_upper_95'])}]$.
These are label-free mechanism diagnostics, not forecasting or future-risk results.

\paragraph{{Exact-radius convergence and runtime (controlled).}}
At {audit_it} power iterations, the maximum 95th-percentile relative error over
small systems with explicit-SVD references is ${fmt(max_small_q95)}$.
For the largest audited system ($n={int(largest['nodes'])}$), median matrix-free
runtime is ${fmt(largest['runtime_ms_median'])}\,ms$ against a
{largest['reference_type'].replace('_','-')} reference. Exactness refers to the
variational target; these measurements document the numerical oracle used for
the Hilbert--Schmidt transport family.
"""
    (out / "p1_results_snippets.tex").write_text(tex, encoding="utf-8")

    md = f"""# RouteCert P1 integration summary

All sources passed their declared boundaries.

- Horizon sweep: {len(hrows)} horizons, {h['rows_per_horizon']} rows per horizon, zero separated/joint violations.
- Adapter-fit ablation: {a['rows']} rows, no future target or protected performance read.
- Radius audit: target iteration {audit_it}; largest node count {int(largest['nodes'])}.

The generated LaTeX is development/controlled prose only and must not be described as a new lockbox result.
"""
    (out / "P1_INTEGRATION.md").write_text(md, encoding="utf-8")
    print(out / "p1_results_snippets.tex")


if __name__ == "__main__":
    main()
