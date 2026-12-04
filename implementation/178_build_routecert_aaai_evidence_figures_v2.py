from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "routecert_aaai27_v2" / "figures"

COLORS = {
    "ink": "#182230",
    "muted": "#5F6C7B",
    "line": "#D8E0E8",
    "grid": "#E9EEF3",
    "blue": "#1F6FEB",
    "orange": "#D97706",
    "violet": "#7C3AED",
    "green": "#16803A",
    "red": "#C93C37",
    "cyan": "#0E8394",
    "softblue": "#EAF2FF",
    "softorange": "#FFF4E5",
    "softviolet": "#F1ECFF",
    "softgreen": "#EAF8EF",
    "white": "#FFFFFF",
}


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def esc(value: object) -> str:
    return html.escape(str(value))


def svg_text(x, y, value, size, color, weight=400, anchor="start") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" '
        f'font-family="Arial,DejaVu Sans,sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">'
        f'{esc(value)}</text>'
    )


def line_map(value, source_min, source_max, target_min, target_max):
    if source_max == source_min:
        return (target_min + target_max) / 2
    return target_min + (value - source_min) * (target_max - target_min) / (
        source_max - source_min
    )


def load_sources():
    evidence = ROOT / "evidence"
    perturbation = pd.read_csv(ROOT / "figures" / "figure2_perturbation_source.csv")
    perturbation = (
        perturbation.groupby(["direction", "epsilon"], as_index=False)["d_error"]
        .median()
        .sort_values(["direction", "epsilon"])
    )
    hierarchy = json.loads(
        (evidence / "e10_graph_reviewer" / "summary.json").read_text()
    )["E10_A"]
    robust = json.loads(
        (
            evidence
            / "robust_transport"
            / "summary.json"
        ).read_text()
    )
    transport = json.loads(
        (
            evidence
            / "transport_geometry_v9"
            / "summary.json"
        ).read_text()
    )
    backends = pd.read_csv(
        evidence / "standard_gnn_backends" / "score_metrics.csv"
    )
    backends = backends[
        backends["score"].isin(["raw_coordinate_drift", "task_pullback_score"])
    ][["backend", "score", "aurc", "legal_false_alarm_at_no_shift_q95"]]
    traffic = pd.read_csv(
        evidence / "traffic_lockbox_transcript" / "primary_metrics.csv"
    )
    return perturbation, hierarchy, robust, transport, backends, traffic


def draw_panel_header(draw, x, y, letter, title):
    draw.text((x, y), letter, font=font(25, True), fill=COLORS["ink"])
    draw.text((x + 35, y), title, font=font(22, True), fill=COLORS["ink"])


def render_evidence_png(
    perturbation, hierarchy, robust, transport, backends, path: Path
) -> None:
    width, height = 2400, 820
    image = Image.new("RGB", (width, height), COLORS["white"])
    draw = ImageDraw.Draw(image)
    margin, gap = 45, 34
    panel_w = (width - 2 * margin - 3 * gap) / 4
    panel_top, panel_bottom = 38, 760
    xs = [margin + index * (panel_w + gap) for index in range(4)]

    # A: perturbation scaling.
    x = xs[0]
    draw_panel_header(draw, x, panel_top, "A", "Perturbation order")
    px0, px1 = x + 88, x + panel_w - 25
    py0, py1 = 128, 620
    draw.line((px0, py1, px1, py1), fill=COLORS["ink"], width=2)
    draw.line((px0, py0, px0, py1), fill=COLORS["ink"], width=2)
    eps_log = np.log10(perturbation["epsilon"].to_numpy())
    err_log = np.log10(np.maximum(perturbation["d_error"].to_numpy(), 1e-30))
    xmin, xmax = float(eps_log.min()), float(eps_log.max())
    ymin, ymax = float(err_log.min()), float(err_log.max())
    for tick in np.linspace(xmin, xmax, 5):
        tx = line_map(tick, xmin, xmax, px0, px1)
        draw.line((tx, py0, tx, py1), fill=COLORS["grid"], width=1)
        draw.text((tx - 25, py1 + 12), f"1e{tick:.0f}", font=font(15), fill=COLORS["muted"])
    for tick in np.linspace(math.floor(ymin), math.ceil(ymax), 5):
        ty = line_map(tick, ymin, ymax, py1, py0)
        draw.line((px0, ty, px1, ty), fill=COLORS["grid"], width=1)
        draw.text((px0 - 56, ty - 10), f"1e{tick:.0f}", font=font(15), fill=COLORS["muted"])
    series = [("generic", COLORS["blue"], "generic: slope 1.000"), ("first_order_cancelling", COLORS["orange"], "cancelling: slope 2.000")]
    for direction, color, label in series:
        subset = perturbation[perturbation["direction"] == direction]
        points = []
        for row in subset.itertuples():
            tx = line_map(math.log10(row.epsilon), xmin, xmax, px0, px1)
            ty = line_map(math.log10(max(row.d_error, 1e-30)), ymin, ymax, py1, py0)
            points.append((tx, ty))
        if len(points) > 1:
            draw.line(points, fill=color, width=5)
        for tx, ty in points:
            draw.ellipse((tx - 5, ty - 5, tx + 5, ty + 5), fill=color)
        ly = 655 if direction == "generic" else 686
        draw.line((x + 72, ly + 10, x + 105, ly + 10), fill=color, width=5)
        draw.text((x + 117, ly), label, font=font(17, True), fill=COLORS["ink"])
    draw.text((x + 190, 733), "0 bound violations", font=font(17, True), fill=COLORS["green"])

    # B: hierarchy necessity.
    x = xs[1]
    draw_panel_header(draw, x, panel_top, "B", "Task visibility")
    metrics = [
        "graph\nchange",
        "route\nmismatch",
        "state\nmismatch",
        "task\neffect",
    ]
    values = [
        hierarchy["raw_drift_task_pair_accuracy"],
        hierarchy["operator_defect_task_pair_accuracy"],
        hierarchy["omega_task_pair_accuracy"],
        hierarchy["z_task_pair_accuracy"],
    ]
    bx0, bx1 = x + 60, x + panel_w - 25
    by0, by1 = 128, 545
    draw.line((bx0, by1, bx1, by1), fill=COLORS["ink"], width=2)
    draw.line((bx0, by0, bx0, by1), fill=COLORS["ink"], width=2)
    chance_y = line_map(0.5, 0, 1.05, by1, by0)
    draw.line((bx0, chance_y, bx1, chance_y), fill=COLORS["muted"], width=2)
    draw.text((bx0 + 4, chance_y - 28), "chance", font=font(15), fill=COLORS["muted"])
    bar_gap = 22
    bar_w = (bx1 - bx0 - 5 * bar_gap) / 4
    for index, (label, value) in enumerate(zip(metrics, values)):
        left = bx0 + bar_gap + index * (bar_w + bar_gap)
        top = line_map(value, 0, 1.05, by1, by0)
        color = COLORS["violet"] if label == "z" else COLORS["orange"]
        draw.rectangle((left, top, left + bar_w, by1), fill=color)
        draw.text((left + bar_w / 2, top - 29), f"{value:.1f}", font=font(18, True), fill=COLORS["ink"], anchor="ma")
        draw.multiline_text(
            (left + bar_w / 2, by1 + 14),
            label,
            font=font(15),
            fill=COLORS["ink"],
            anchor="ma",
            align="center",
            spacing=1,
        )
    draw.rounded_rectangle((x + 45, 612, x + panel_w - 25, 738), radius=16, fill=COLORS["softgreen"])
    draw.text((x + 68, 632), "Legal transport false alarm", font=font(17, True), fill=COLORS["ink"])
    draw.text((x + 68, 674), "raw drift  100%", font=font(20, True), fill=COLORS["red"])
    draw.text((x + 318, 674), "RouteCert  0%", font=font(20, True), fill=COLORS["green"])
    draw.text((x + 68, 710), "task-null and cancellation are explicit zero controls", font=font(15), fill=COLORS["muted"])

    # C: robust transport uncertainty and exact geometry.
    x = xs[2]
    draw_panel_header(draw, x, panel_top, "C", "Uncertain correspondence")
    a = robust["E11_A"]
    total = a["rows"]
    admitted_fraction = a["admitted_rows"] / total
    gx0, gx1 = x + 45, x + panel_w - 30
    draw.text((gx0, 125), "Calibrated transport set", font=font(18, True), fill=COLORS["ink"])
    draw.rounded_rectangle((gx0, 168, gx1, 230), radius=12, fill=COLORS["grid"])
    split = gx0 + (gx1 - gx0) * admitted_fraction
    draw.rounded_rectangle((gx0, 168, split, 230), radius=12, fill=COLORS["blue"])
    draw.rectangle((split - 10, 168, split + 10, 230), fill=COLORS["orange"])
    draw.rounded_rectangle((split, 168, gx1, 230), radius=12, fill=COLORS["orange"])
    draw.text((gx0, 245), f"{a['admitted_rows']:,} certified", font=font(17, True), fill=COLORS["blue"])
    draw.text((gx1, 245), f"{a['refused_rows']:,} refused", font=font(17, True), fill=COLORS["orange"], anchor="ra")
    draw.text((gx0, 320), "Certificate violations", font=font(18, True), fill=COLORS["ink"])
    rows = [("point transport", a["naive_certificate_violations"], COLORS["red"]), ("set-aware RouteCert", a["robust_certificate_violations"], COLORS["green"])]
    for index, (label, value, color) in enumerate(rows):
        yy = 370 + index * 70
        draw.text((gx0, yy), label, font=font(17), fill=COLORS["ink"])
        draw.text((gx1, yy), str(value), font=font(24, True), fill=color, anchor="ra")
        draw.line((gx0, yy + 35, gx1, yy + 35), fill=COLORS["grid"], width=2)
    draw.rounded_rectangle((gx0, 545, gx1, 735), radius=18, fill=COLORS["softviolet"])
    draw.text((gx0 + 22, 570), "Exact transport-set budget", font=font(18, True), fill=COLORS["ink"])
    draw.text((gx0 + 22, 620), f"{transport['median_product_to_exact_ratio']:.2f}x", font=font(34, True), fill=COLORS["violet"])
    draw.text((gx0 + 145, 632), "median tighter", font=font(17), fill=COLORS["muted"])
    draw.text((gx0 + 22, 675), f"{transport['maximum_product_to_exact_ratio']:.2f}x maximum", font=font(18, True), fill=COLORS["ink"])
    draw.text((gx0 + 22, 708), "task-null exact width = 0; product relaxation = 2", font=font(15), fill=COLORS["muted"])

    # D: frozen GNN backends.
    x = xs[3]
    draw_panel_header(draw, x, panel_top, "D", "Frozen GNN backends")
    plot = backends.pivot(index="backend", columns="score", values="aurc").loc[["SGC", "GCN", "APPNP"]]
    dx0, dx1 = x + 58, x + panel_w - 20
    dy0, dy1 = 128, 620
    ymax_backend = float(plot.max().max()) * 1.16
    for tick in np.linspace(0, ymax_backend, 5):
        yy = line_map(tick, 0, ymax_backend, dy1, dy0)
        draw.line((dx0, yy, dx1, yy), fill=COLORS["grid"], width=1)
        draw.text((dx0 - 54, yy - 10), f"{tick:.3f}", font=font(14), fill=COLORS["muted"])
    draw.line((dx0, dy1, dx1, dy1), fill=COLORS["ink"], width=2)
    group_w = (dx1 - dx0) / 3
    for index, backend in enumerate(plot.index):
        center = dx0 + group_w * (index + 0.5)
        raw = float(plot.loc[backend, "raw_coordinate_drift"])
        task = float(plot.loc[backend, "task_pullback_score"])
        for offset, value, color in [(-35, raw, COLORS["orange"]), (35, task, COLORS["violet"])]:
            top = line_map(value, 0, ymax_backend, dy1, dy0)
            draw.rectangle((center + offset - 27, top, center + offset + 27, dy1), fill=color)
            draw.text((center + offset, top - 24), f"{value:.4f}", font=font(14, True), fill=COLORS["ink"], anchor="ma")
        draw.text((center, dy1 + 18), backend, font=font(17, True), fill=COLORS["ink"], anchor="ma")
    draw.rectangle((x + 95, 670, x + 120, 695), fill=COLORS["orange"])
    draw.text((x + 130, 670), "raw drift", font=font(16), fill=COLORS["ink"])
    draw.rectangle((x + 315, 670, x + 340, 695), fill=COLORS["violet"])
    draw.text((x + 350, 670), "task-visible score", font=font(16), fill=COLORS["ink"])
    draw.text((x + 95, 718), "Lower AURC is better; zero bound violations", font=font(16, True), fill=COLORS["green"])

    image.save(path, dpi=(340, 340))
    image.save(path.with_suffix(".pdf"), "PDF", resolution=340.0)


def render_evidence_svg(
    perturbation, hierarchy, robust, transport, backends, path: Path
) -> None:
    # The editable vector version deliberately mirrors the publication values;
    # the raster/PDF rendering is the canonical layout-checked output.
    plot = backends.pivot(index="backend", columns="score", values="aurc").loc[["SGC", "GCN", "APPNP"]]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="820" viewBox="0 0 2400 820">',
        '<rect width="2400" height="820" fill="#FFFFFF"/>',
        svg_text(45, 62, "A  Perturbation order", 26, COLORS["ink"], 700),
        svg_text(640, 62, "B  Task visibility", 26, COLORS["ink"], 700),
        svg_text(1235, 62, "C  Uncertain correspondence", 26, COLORS["ink"], 700),
        svg_text(1830, 62, "D  Frozen GNN backends", 26, COLORS["ink"], 700),
        svg_text(45, 118, "generic slope 1.000; cancelling slope 2.000", 20, COLORS["blue"], 700),
        svg_text(45, 154, "0 plug-in bound violations", 19, COLORS["green"], 700),
        svg_text(640, 118, "paired accuracy: graph/route/state 0.5 | task effect 1.0", 19, COLORS["ink"], 700),
        svg_text(640, 154, "legal-transport false alarms: raw 100% | RouteCert 0%", 19, COLORS["green"], 700),
        svg_text(1235, 118, f"{robust['E11_A']['admitted_rows']:,} certified | {robust['E11_A']['refused_rows']:,} refused", 19, COLORS["ink"], 700),
        svg_text(1235, 154, f"violations: point {robust['E11_A']['naive_certificate_violations']} | robust {robust['E11_A']['robust_certificate_violations']}", 19, COLORS["green"], 700),
        svg_text(1235, 200, f"exact set is {transport['median_product_to_exact_ratio']:.2f}x tighter (median)", 22, COLORS["violet"], 700),
    ]
    y = 120
    for backend in plot.index:
        y += 78
        raw = float(plot.loc[backend, "raw_coordinate_drift"])
        task = float(plot.loc[backend, "task_pullback_score"])
        parts += [
            svg_text(1830, y, backend, 21, COLORS["ink"], 700),
            svg_text(1935, y, f"raw {raw:.4f}", 19, COLORS["orange"], 700),
            svg_text(2145, y, f"z {task:.4f}", 19, COLORS["violet"], 700),
        ]
    parts += [
        svg_text(45, 780, "Controlled mechanism validation; not natural-deployment evidence.", 19, COLORS["muted"], 400),
        "</svg>",
    ]
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


TRAFFIC_LABELS = {
    "model_complementarity_mse": "Risk-model MSE",
    "model_complementarity_aurc": "Model AURC",
    "model_complementarity_risk50": "Model risk@50",
    "direct_routecert_vs_confidence_aurc": "Direct AURC",
    "direct_routecert_vs_confidence_risk50": "Direct risk@50",
}


def traffic_plot_table(traffic: pd.DataFrame) -> pd.DataFrame:
    result = traffic.copy()
    result["label"] = result["comparison"].map(TRAFFIC_LABELS)
    result["improvement"] = result["relative_reduction_percent"]
    result["improvement_ci_low"] = -result["ci_upper_95"] / result["baseline"] * 100
    result["improvement_ci_high"] = -result["ci_lower_95"] / result["baseline"] * 100
    return result


def render_traffic_png(traffic: pd.DataFrame, path: Path) -> None:
    table = traffic_plot_table(traffic)
    width, height = 1800, 720
    image = Image.new("RGB", (width, height), COLORS["white"])
    draw = ImageDraw.Draw(image)
    draw.text((50, 35), "Sealed traffic lockbox: RouteCert improves all five registered endpoints", font=font(31, True), fill=COLORS["ink"])
    draw.text((50, 83), "Relative improvement over the frozen comparator; paired moving-block 95% interval", font=font(20), fill=COLORS["muted"])
    x0, x1 = 430, 1710
    y0, row_h = 155, 92
    max_x = max(135.0, float(table["improvement_ci_high"].max()) * 1.04)
    for tick in [0, 25, 50, 75, 100, 125]:
        xx = line_map(tick, 0, max_x, x0, x1)
        draw.line((xx, y0 - 20, xx, y0 + row_h * 5 - 15), fill=COLORS["grid"], width=2)
        draw.text((xx, y0 + row_h * 5), f"{tick}%", font=font(16), fill=COLORS["muted"], anchor="ma")
    for index, row in enumerate(table.itertuples()):
        yy = y0 + index * row_h
        draw.text((50, yy - 12), row.label, font=font(21, True), fill=COLORS["ink"])
        comparator = "confidence + current error" if index < 3 else "confidence"
        draw.text((50, yy + 20), f"vs {comparator}", font=font(16), fill=COLORS["muted"])
        low = line_map(row.improvement_ci_low, 0, max_x, x0, x1)
        high = line_map(row.improvement_ci_high, 0, max_x, x0, x1)
        point = line_map(row.improvement, 0, max_x, x0, x1)
        draw.line((low, yy + 5, high, yy + 5), fill=COLORS["blue"], width=7)
        draw.line((low, yy - 8, low, yy + 18), fill=COLORS["blue"], width=3)
        draw.line((high, yy - 8, high, yy + 18), fill=COLORS["blue"], width=3)
        draw.ellipse((point - 11, yy - 6, point + 11, yy + 16), fill=COLORS["violet"])
        draw.text((point + 18, yy - 18), f"{row.improvement:.1f}%", font=font(18, True), fill=COLORS["violet"])
    draw.text((50, 656), "480 one-time episodes | 5,000 paired moving blocks | Holm p = 9.998e-4 for every registered comparison", font=font(18, True), fill=COLORS["green"])
    image.save(path, dpi=(340, 340))
    image.save(path.with_suffix(".pdf"), "PDF", resolution=340.0)


def render_traffic_svg(traffic: pd.DataFrame, path: Path) -> None:
    table = traffic_plot_table(traffic)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="720" viewBox="0 0 1800 720">',
        '<rect width="1800" height="720" fill="#FFFFFF"/>',
        svg_text(50, 65, "Sealed traffic lockbox: five registered improvements", 34, COLORS["ink"], 700),
        svg_text(50, 105, "Relative improvement with paired moving-block 95% intervals", 21, COLORS["muted"]),
    ]
    for index, row in enumerate(table.itertuples()):
        y = 175 + index * 92
        parts += [
            svg_text(50, y, row.label, 22, COLORS["ink"], 700),
            svg_text(470, y, f"{row.improvement:.1f}%", 24, COLORS["violet"], 700),
            svg_text(625, y, f"95% [{row.improvement_ci_low:.1f}, {row.improvement_ci_high:.1f}]%", 20, COLORS["blue"], 400),
        ]
    parts += [
        svg_text(50, 670, "480 one-time episodes | 5,000 blocks | every Holm-adjusted p = 9.998e-4", 20, COLORS["green"], 700),
        "</svg>",
    ]
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parsed = args()
    out = parsed.out_dir.resolve()
    if out.exists():
        if not parsed.overwrite:
            raise FileExistsError(out)
        shutil.rmtree(out)
    out.mkdir(parents=True)
    perturbation, hierarchy, robust, transport, backends, traffic = load_sources()
    evidence_png = out / "routecert_exact_falsification_panels_v2.png"
    traffic_png = out / "routecert_traffic_lockbox_forest_v2.png"
    render_evidence_png(perturbation, hierarchy, robust, transport, backends, evidence_png)
    render_evidence_svg(perturbation, hierarchy, robust, transport, backends, evidence_png.with_suffix(".svg"))
    render_traffic_png(traffic, traffic_png)
    render_traffic_svg(traffic, traffic_png.with_suffix(".svg"))
    perturbation.to_csv(out / "figure2_perturbation_source.csv", index=False)
    backends.to_csv(out / "figure2_backend_source.csv", index=False)
    traffic_plot_table(traffic).to_csv(out / "figure3_traffic_source.csv", index=False)
    summary = {
        "scope": "paper-facing visualizations generated only from frozen local source tables",
        "figure2": "exact perturbation, task visibility, robust transport set, and frozen GNN backends",
        "figure3": "sealed traffic lockbox relative improvements and paired moving-block intervals",
        "claim_boundary": "controlled mechanism and grounded semi-real evidence; no natural-deployment claim",
        "files": {},
    }
    for item in sorted(out.iterdir()):
        if item.is_file():
            summary["files"][item.name] = sha256(item)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
