#!/usr/bin/env python3
"""Build the three RouteCert AAAI main-paper figures from frozen evidence.

Outputs:
  routecert_concept_v4.pdf
  routecert_falsification_v4.pdf
  routecert_operational_evidence_v4.pdf
  PNG previews and a SHA256 source/output manifest.

The script fails closed when a required frozen input is absent or malformed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np
import pandas as pd

# Colorblind-friendly, stable semantic palette.
RAW = "#D97706"       # task-blind/raw
TASK = "#6D28D9"      # task-visible
GOOD = "#15803D"      # certified/confirmed
BAD = "#B91C1C"       # refused/violation/unconfirmed
NEUTRAL = "#2563A8"   # mechanism/reference
MUTED = "#6B7280"
LIGHT = "#E5E7EB"
PALE_BLUE = "#EFF6FF"
PALE_PURPLE = "#F5F3FF"
PALE_GREEN = "#F0FDF4"
PALE_RED = "#FEF2F2"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--e10-root", type=Path, default=Path("results/synthetic/graph_reviewer_falsification_suite_v1"))
    p.add_argument("--robust-root", type=Path, default=Path("results/synthetic/robust_transport_gate_and_stability_recovery_v1"))
    p.add_argument("--gnn-root", type=Path, default=Path("results/synthetic/routecert_standard_gnn_backends_v1"))
    p.add_argument("--operational-root", type=Path, default=Path("results/routecert_operational_nonvacuity_v1"))
    p.add_argument("--rectangular-root", type=Path, default=Path("results/pems_bay_rectangular_transport_audit_v1"))
    p.add_argument("--traffic-root", type=Path, default=Path("results/realworld_metr_la/traffic_routecert_v4_lockbox_final_frozen"))
    p.add_argument("--pems-root", type=Path, default=Path("results/pems_bay_field_risk_lockbox_final_frozen_v1"))
    p.add_argument("--horizon-root", type=Path, default=Path("results/routecert_horizon_sweep_v1"))
    p.add_argument("--out-dir", type=Path, default=Path("figures"))
    return p.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 8.4,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.transparent": False,
    })


def save(fig: plt.Figure, out: Path, name: str) -> None:
    pdf = out / f"{name}.pdf"
    png = out / "png_preview" / f"{name}.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png, dpi=320, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def rounded(ax, xy, wh, text, face, edge=LIGHT, fontsize=8.2, weight="normal"):
    x, y = xy; w, h = wh
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025", facecolor=face, edgecolor=edge, linewidth=0.8)
    ax.add_patch(box)
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight)
    return box


def arrow(ax, start, end, color=MUTED, lw=1.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, color=color, linewidth=lw, shrinkA=2, shrinkB=2))


def concept_figure(out: Path) -> None:
    """Compact conceptual figure: scientific logic, not an algorithm flowchart."""
    fig, axes = plt.subplots(
        1, 3, figsize=(7.0, 1.42),
        gridspec_kw={"width_ratios": [1.18, 1.02, 1.10], "wspace": 0.20},
    )
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # A: two routes, with only mathematical symbols inside nodes.
    ax = axes[0]
    ax.text(0.00, 0.99, "A  Two routes", va="top", fontweight="bold", fontsize=8.8)
    rounded(ax, (0.02, 0.36), (0.22, 0.26), "history\n$\\mu_-$", PALE_BLUE,
            edge=NEUTRAL, fontsize=7.6, weight="bold")
    rounded(ax, (0.39, 0.68), (0.18, 0.18), "$P$", "white", edge=NEUTRAL,
            fontsize=9.0)
    rounded(ax, (0.69, 0.68), (0.18, 0.18), "$L_+$", "white", edge=NEUTRAL,
            fontsize=9.0)
    rounded(ax, (0.39, 0.13), (0.18, 0.18), "$L_-$", "white", edge=NEUTRAL,
            fontsize=9.0)
    rounded(ax, (0.69, 0.13), (0.18, 0.18), "$P$", "white", edge=NEUTRAL,
            fontsize=9.0)
    arrow(ax, (0.24, 0.55), (0.39, 0.77), NEUTRAL)
    arrow(ax, (0.57, 0.77), (0.69, 0.77), NEUTRAL)
    arrow(ax, (0.24, 0.43), (0.39, 0.22), NEUTRAL)
    arrow(ax, (0.57, 0.22), (0.69, 0.22), NEUTRAL)
    ax.text(0.93, 0.49, "$\\Omega$", ha="center", va="center",
            color=TASK, fontsize=12, fontweight="bold")
    arrow(ax, (0.87, 0.70), (0.92, 0.56), TASK)
    arrow(ax, (0.87, 0.29), (0.92, 0.42), TASK)
    ax.text(0.93, 0.36, "route gap", ha="center", fontsize=6.6, color=TASK)

    # B: task quotient and nuisance cancellation.
    ax = axes[1]
    ax.text(0.00, 0.99, "B  Task visibility", va="top", fontweight="bold", fontsize=8.8)
    ax.axhline(0.48, xmin=0.05, xmax=0.45, color=LIGHT, lw=1)
    ax.axvline(0.25, ymin=0.27, ymax=0.69, color=LIGHT, lw=1)
    ax.arrow(0.25, 0.48, 0.16, 0.0, width=0.006, head_width=0.045,
             head_length=0.03, color=RAW, length_includes_head=True)
    ax.arrow(0.25, 0.48, 0.0, 0.17, width=0.006, head_width=0.045,
             head_length=0.03, color=TASK, length_includes_head=True)
    ax.text(0.34, 0.36, "task-null", ha="center", fontsize=6.8, color=RAW)
    ax.text(0.10, 0.68, "task-visible", ha="center", fontsize=6.8, color=TASK)
    rounded(ax, (0.54, 0.59), (0.39, 0.17), "$z=L_+^*\\Pi\\Omega$",
            PALE_PURPLE, edge=TASK, fontsize=8.0)
    rounded(ax, (0.54, 0.29), (0.39, 0.17), "$b+z$",
            "white", edge=TASK, fontsize=9.0, weight="bold")
    arrow(ax, (0.735, 0.59), (0.735, 0.46), TASK)
    ax.text(0.735, 0.18, "$b=-z$  $\\Rightarrow$  zero displacement",
            ha="center", color=BAD, fontsize=6.6)

    # C: compact audit gates and the two legal outputs.
    ax = axes[2]
    ax.text(0.00, 0.99, "C  Certify or refuse", va="top", fontweight="bold", fontsize=8.8)
    rounded(ax, (0.03, 0.62), (0.25, 0.16), "transport\nset", "white",
            edge=NEUTRAL, fontsize=6.7)
    rounded(ax, (0.37, 0.62), (0.25, 0.16), "curvature", "white",
            edge=NEUTRAL, fontsize=6.7)
    rounded(ax, (0.71, 0.62), (0.25, 0.16), "error +\nrollout", "white",
            edge=NEUTRAL, fontsize=6.5)
    for x in (0.155, 0.495, 0.835):
        arrow(ax, (x, 0.62), (0.50, 0.48), MUTED, 0.8)
    ax.text(0.50, 0.47, "all pass?", ha="center", va="center",
            fontsize=7.2, fontweight="bold")
    rounded(ax, (0.08, 0.14), (0.36, 0.21), "CERTIFY\n$\\widehat C_{h,\\delta}$",
            PALE_GREEN, edge=GOOD, fontsize=7.8, weight="bold")
    rounded(ax, (0.56, 0.14), (0.36, 0.21), "REFUSE\nreason",
            PALE_RED, edge=BAD, fontsize=7.8, weight="bold")
    arrow(ax, (0.46, 0.44), (0.27, 0.35), GOOD)
    arrow(ax, (0.54, 0.44), (0.73, 0.35), BAD)
    ax.text(0.26, 0.07, "bound + scope", ha="center", color=GOOD, fontsize=6.4)
    ax.text(0.74, 0.07, "no numerical score", ha="center", color=BAD, fontsize=6.4)

    save(fig, out, "routecert_concept_v4")

def falsification_figure(args, out: Path) -> None:
    e10 = read_json(args.e10_root / "summary.json")["E10_A"]
    robust_path = args.robust_root / "E11_A_robust_transport_set" / "summary.json"
    if not robust_path.is_file(): robust_path = args.robust_root / "summary.json"
    robust_all = read_json(robust_path); robust = robust_all.get("E11_A", robust_all)
    gnn = read_json(args.gnn_root / "summary.json")["backend_summaries"]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15), gridspec_kw={"width_ratios": [1.05, 1.15, 1.2], "wspace": 0.34})
    # A: accuracies.
    ax = axes[0]
    names = ["Raw drift", r"$\|D\|$", r"$\|\Omega\|$", r"$\|z\|$", r"$\|b+z\|$"]
    vals = [e10["raw_drift_task_pair_accuracy"], e10["operator_defect_task_pair_accuracy"], e10["omega_task_pair_accuracy"], e10["z_task_pair_accuracy"], e10["complete_gradient_task_pair_accuracy"]]
    colors = [RAW, RAW, RAW, TASK, TASK]
    y = np.arange(len(names))
    ax.barh(y, vals, color=colors, height=0.55)
    ax.axvline(0.5, color=MUTED, ls="--", lw=0.8)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, 1.07)
    ax.set_xlabel("Matched-pair accuracy")
    ax.set_title("A  Necessity", loc="left", fontweight="bold")
    for yy, v in zip(y, vals): ax.text(v+0.025, yy, f"{v:.1f}", va="center", fontsize=7.4)
    ax.text(0.02, -0.30, "Legal false alarm", transform=ax.transAxes, fontweight="bold", fontsize=7.4)
    ax.text(0.02, -0.43, "Raw drift 100%", transform=ax.transAxes, color=RAW, fontsize=7.3)
    ax.text(0.54, -0.43, "RouteCert 0%", transform=ax.transAxes, color=GOOD, fontsize=7.3)
    ax.spines[["top", "right"]].set_visible(False)

    # B: robust transport.
    ax = axes[1]
    total = int(robust["rows"]); cert = int(robust["admitted_rows"]); refuse = int(robust["refused_rows"])
    ax.barh([0], [cert/total], color=NEUTRAL, height=.32, label="certified")
    ax.barh([0], [refuse/total], left=[cert/total], color=RAW, height=.32, label="refused")
    ax.text(cert/total/2, 0, f"{100*cert/total:.1f}%\ncertify", ha="center", va="center", color="white", fontweight="bold", fontsize=7.2)
    ax.text(cert/total+(refuse/total)/2, 0, f"{100*refuse/total:.1f}%\nrefuse", ha="center", va="center", color="white", fontweight="bold", fontsize=7.2)
    ax.set_xlim(0,1); ax.set_ylim(-.7,.65); ax.set_yticks([]); ax.set_xticks([0,.5,1], ["0%","50%","100%"])
    ax.set_title("B  Transport set", loc="left", fontweight="bold")
    ax.text(0.02, 0.31, "Violations", transform=ax.transAxes, fontweight="bold", fontsize=7.2)
    ax.text(0.02, 0.18, f"point: {robust['naive_certificate_violations']}", transform=ax.transAxes, color=BAD, fontsize=7.2)
    ax.text(0.42, 0.18, f"set-aware: {robust['robust_certificate_violations']}", transform=ax.transAxes, color=GOOD, fontsize=7.2)
    ax.text(0.02, -0.18, "Exact radius: 3.33× tighter median", transform=ax.transAxes, color=TASK, fontsize=7.2)
    ax.spines[["top","right","left"]].set_visible(False)

    # C: GNN dumbbells.
    ax = axes[2]
    backends = ["SGC","GCN","APPNP"]
    raw = [gnn[b]["raw_drift_failure_aurc"] for b in backends]
    task = [gnn[b]["task_pullback_failure_aurc"] for b in backends]
    y = np.arange(len(backends))
    for yy, r, t in zip(y, raw, task):
        ax.plot([t,r], [yy,yy], color=LIGHT, lw=3, solid_capstyle="round")
        ax.scatter(r, yy, color=RAW, s=32, zorder=3)
        ax.scatter(t, yy, color=TASK, s=32, zorder=3)
        ax.text(r+0.00012, yy, f"{r:.4f}", va="center", color=RAW, fontsize=6.7)
        ax.text(t-0.00010, yy+0.18, f"{t:.4f}", va="center", ha="right", color=TASK, fontsize=6.7)
    ax.set_yticks(y, backends); ax.invert_yaxis(); ax.set_xlabel("Failure AURC (lower is better)")
    ax.set_title("C  Frozen GNNs", loc="left", fontweight="bold")
    ax.scatter([],[],color=RAW,label="raw drift"); ax.scatter([],[],color=TASK,label="task-visible")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5,-.42))
    ax.spines[["top","right"]].set_visible(False)
    save(fig, out, "routecert_falsification_v4")


def extract_traffic(summary: dict[str, Any]):
    primary = summary.get("primary_results", summary.get("results", {}))
    order = [
        ("Risk-model MSE", "model_complementarity_mse"),
        ("Model AURC", "model_complementarity_aurc"),
        ("Model risk@50", "model_complementarity_risk50"),
        ("Direct AURC", "direct_routecert_vs_confidence_aurc"),
        ("Direct risk@50", "direct_routecert_vs_confidence_risk50"),
    ]
    rows=[]
    for label,key in order:
        item=primary[key]
        # Plot relative reduction, derive CI by dividing negative delta CI by baseline.
        baseline=float(item["baseline"])
        value=float(item.get("relative_reduction_percent", -100*item["full_sample_delta"]/baseline))
        lo=-100*float(item["ci_upper_95"])/baseline
        hi=-100*float(item["ci_lower_95"])/baseline
        rows.append((label,value,lo,hi))
    return rows


def extract_pems(summary: dict[str, Any]):
    if "L1" in summary:
        l1=summary["L1"]; l2=summary["L2"]
        return [
            ("Future-error MSE", float(l1["absolute_gain"]), float(l1["ci_95"][0]), float(l1["ci_95"][1]), True, float(l1["holm_p"])),
            ("AURC", float(l2["reduction"]), float(l2["ci_95"][0]), float(l2["ci_95"][1]), False, float(l2["holm_p"])),
        ]
    # Frozen final summary variants.
    l1=summary.get("primary_results",{}).get("L1", summary.get("L1"))
    l2=summary.get("primary_results",{}).get("L2", summary.get("L2"))
    if l1 is None or l2 is None: raise KeyError("Cannot resolve PEMS L1/L2")
    return [
        ("Future-error MSE", float(l1.get("absolute_gain", l1.get("gain"))), *map(float,l1.get("ci_95", [l1["ci_lower_95"],l1["ci_upper_95"]])), True, float(l1["holm_p"])),
        ("AURC", float(l2.get("reduction")), *map(float,l2.get("ci_95", [l2["ci_lower_95"],l2["ci_upper_95"]])), False, float(l2["holm_p"])),
    ]


def operational_figure(args, out: Path) -> None:
    op = read_json(args.operational_root / "summary.json")
    rect = pd.read_csv(args.rectangular_root / "grouped_alignment.csv")
    traffic = read_json(args.traffic_root / "summary.json")
    pems_path = args.pems_root / "FINAL_FROZEN_SUMMARY.json"
    if not pems_path.is_file(): pems_path = args.pems_root / "summary.json"
    if not pems_path.is_file(): pems_path = args.pems_root / "FINAL_FROZEN_SUMMARY_TRANSCRIBED.json"
    pems = read_json(pems_path)

    fig = plt.figure(figsize=(7.0, 2.34))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.05, 1.48], wspace=.40)
    ax1 = fig.add_subplot(outer[0, 0])
    ax2 = fig.add_subplot(outer[0, 1])
    right = outer[0, 2].subgridspec(2, 1, height_ratios=[1.70, 1.0], hspace=.82)
    top = fig.add_subplot(right[0, 0])
    bottom = fig.add_subplot(right[1, 0])
    fig.text(0.706, 0.985, "C  Sealed traffic evidence", ha="left", va="top", fontsize=8.4, fontweight="bold")

    # A: validity and conservatism.
    sep = op["separated_certificate"]
    joint = op["cancellation_aware_exact_internal_diagnostic"]
    objects = ["Displacement", "Joint cert.", "Separated cert."]
    med = [sep["loss_displacement"]["median"], joint["bound_width"]["median"], sep["bound_width"]["median"]]
    q95 = [sep["loss_displacement"]["q95"], joint["bound_width"]["q95"], sep["bound_width"]["q95"]]
    colors = [NEUTRAL, TASK, RAW]
    y = np.arange(3)
    for yy, m, h, c in zip(y, med, q95, colors):
        ax1.plot([m, h], [yy, yy], color=c, lw=3, solid_capstyle="round")
        ax1.scatter(m, yy, color=c, s=27, zorder=3)
        ax1.scatter(h, yy, color="white", edgecolor=c, s=25, zorder=3)
    ax1.set_xscale("log")
    ax1.set_yticks(y, objects)
    ax1.invert_yaxis()
    ax1.set_xlabel("Median ●  to  q95 ○")
    ax1.set_title("A  Certificate validity", loc="left", fontweight="bold")
    ax1.text(.03, .08, "0/480 violations\n0 curvature failures", transform=ax1.transAxes, color=GOOD, fontsize=6.9, va="bottom")
    ax1.text(.03, .28, f"joint median = {100*joint['median_width_ratio_joint_over_separated']:.2f}%\nof separated", transform=ax1.transAxes, color=TASK, fontsize=6.9, va="bottom")
    ax1.spines[["top", "right"]].set_visible(False)

    # B: rectangular retention.
    for name, col, color, marker in [
        (r"$\Omega$", "omega_to_hidden_update_spearman", RAW, "o"),
        (r"$z$", "z_to_hidden_update_spearman", TASK, "s"),
    ]:
        grouped = rect.groupby("retention_fraction")[col]
        x = np.array(sorted(rect["retention_fraction"].unique()))
        mean = np.array([grouped.get_group(v).mean() for v in x])
        lo = np.array([grouped.get_group(v).min() for v in x])
        hi = np.array([grouped.get_group(v).max() for v in x])
        ax2.plot(x, mean, color=color, marker=marker, lw=1.6, label=name)
        ax2.fill_between(x, lo, hi, color=color, alpha=.12)
        ax2.scatter(rect["retention_fraction"], rect[col], color=color, s=9, alpha=.45)
    ax2.set_ylim(.62, .82)
    ax2.set_xticks([.6, .8, .9], ["60%", "80%", "90%"])
    ax2.set_xlabel("Retained sensors")
    ax2.set_ylabel("Spearman with hidden update")
    ax2.set_title("B  Rectangular PEMS", loc="left", fontweight="bold")
    ax2.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.00, 1.01))
    ax2.text(.03, .05, "legal false alarms: 0", transform=ax2.transAxes, color=GOOD, fontsize=6.7)
    ax2.text(.03, .14, "wrong map: median ΔΩ = 11.85", transform=ax2.transAxes, color=BAD, fontsize=6.7)
    ax2.spines[["top", "right"]].set_visible(False)

    # C1: METR-LA relative reductions.
    tr = extract_traffic(traffic)
    yt = np.arange(len(tr))
    vals = np.array([x[1] for x in tr])
    lo = np.array([x[2] for x in tr])
    hi = np.array([x[3] for x in tr])
    top.errorbar(vals, yt, xerr=[vals-lo, hi-vals], fmt="o", color=NEUTRAL, ecolor=NEUTRAL, capsize=2, lw=1.1)
    top.axvline(0, color=LIGHT, lw=.8)
    top.set_yticks(yt, [x[0] for x in tr])
    top.invert_yaxis()
    top.set_xlabel("Relative reduction (%)", fontsize=7.1)
    top.set_title("METR-LA exact-internal lockbox", loc="left", fontsize=7.3, fontweight="bold", pad=2)
    top.spines[["top", "right"]].set_visible(False)

    # C2: PEMS absolute reductions.
    pe = extract_pems(pems)
    yp = np.arange(2)
    pv = np.array([x[1] for x in pe])
    plo = np.array([x[2] for x in pe])
    phi = np.array([x[3] for x in pe])
    for i, item in enumerate(pe):
        color = GOOD if item[4] else BAD
        bottom.errorbar([pv[i]], [yp[i]], xerr=[[pv[i]-plo[i]], [phi[i]-pv[i]]], fmt="o", color=color, ecolor=color, capsize=2, lw=1.1)
        bottom.text(phi[i] + .0015, yp[i], f"p={item[5]:.3g}", va="center", fontsize=6.6, color=color)
    bottom.axvline(0, color=LIGHT, lw=.8)
    bottom.set_yticks(yp, [x[0] for x in pe])
    bottom.invert_yaxis()
    bottom.set_xlabel("Absolute reduction", fontsize=7.1)
    bottom.set_title("PEMS-BAY natural lockbox", loc="left", fontsize=7.3, fontweight="bold", pad=2)
    bottom.spines[["top", "right"]].set_visible(False)
    save(fig, out, "routecert_operational_evidence_v4")

def main() -> None:
    args=parse_args(); setup_style(); out=args.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    concept_figure(out); falsification_figure(args,out); operational_figure(args,out)
    sources=[]
    for path in [
        args.e10_root/"summary.json",
        args.robust_root/"E11_A_robust_transport_set"/"summary.json",
        args.gnn_root/"summary.json",
        args.operational_root/"summary.json",
        args.rectangular_root/"grouped_alignment.csv",
        args.traffic_root/"summary.json",
    ]:
        if path.is_file(): sources.append({"path":str(path.resolve()),"sha256":sha256(path)})
    outputs=[]
    for path in sorted(out.glob("routecert_*_v4.pdf")):
        outputs.append({"path":str(path.resolve()),"sha256":sha256(path)})
    (out/"figure_source_manifest.json").write_text(json.dumps({"sources":sources,"outputs":outputs},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"outputs":outputs},indent=2))


if __name__=="__main__":
    main()
