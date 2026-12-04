from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


DEFAULT_E10 = Path("work/e10_full")
DEFAULT_ROBUST = Path("outputs/robust_transport_gate_and_stability_recovery_v1")
DEFAULT_OUT = Path("outputs/routecert_algorithm_main_figure_v1")

REGIMES = (
    "legal_transport",
    "evidence_null",
    "task_null",
    "task_visible",
    "cancellation",
    "reference_only",
    "mechanism_off",
)

LABELS = {
    "legal_transport": "Legal transport",
    "evidence_null": "Evidence-null state",
    "task_null": "Task nullspace",
    "task_visible": "Task-visible defect",
    "cancellation": "Gradient cancellation",
    "reference_only": "Reference-only shift",
    "mechanism_off": "Mechanism disabled",
}

FIELDS = (
    ("raw_graph_drift_fro", "Raw drift"),
    ("operator_defect_fro", "D"),
    ("omega_norm", "Omega"),
    ("z_norm", "z"),
    ("b_norm", "b"),
    ("complete_gradient_norm", "b+z"),
    ("head_loss_displacement", "Loss shift"),
)

COLORS = {
    "ink": "#142033",
    "muted": "#607087",
    "line": "#D7E0EA",
    "panel": "#F6F8FB",
    "blue": "#2563EB",
    "cyan": "#0891B2",
    "violet": "#7C3AED",
    "rose": "#DB2777",
    "amber": "#D97706",
    "red": "#DC2626",
    "green": "#15803D",
    "white": "#FFFFFF",
    "softblue": "#EFF6FF",
    "softred": "#FEF2F2",
    "softgreen": "#F0FDF4",
    "softviolet": "#F5F3FF",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e10-root", type=Path, default=DEFAULT_E10)
    parser.add_argument("--robust-root", type=Path, default=DEFAULT_ROBUST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def font(size: int, bold: bool = False):
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def svg_text(x, y, text, size, color, weight=400, anchor="start") -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="Arial,DejaVu Sans,sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{color}" '
        f'text-anchor="{anchor}">{html.escape(text)}</text>'
    )


def svg_box(x, y, w, h, fill, stroke, title, lines, accent) -> list[str]:
    items = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{fill}" stroke="{stroke}" stroke-width="2"/>',
        f'<rect x="{x}" y="{y}" width="8" height="{h}" rx="4" fill="{accent}"/>',
        svg_text(x + 28, y + 42, title, 24, COLORS["ink"], 700),
    ]
    for index, line in enumerate(lines):
        items.append(svg_text(x + 28, y + 76 + 28 * index, line, 18, COLORS["muted"]))
    return items


def arrow(x1, y1, x2, y2, color=COLORS["muted"], dashed=False) -> str:
    dash = ' stroke-dasharray="8 8"' if dashed else ""
    return (
        f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{color}" stroke-width="3" '
        f'fill="none" marker-end="url(#arrow)"{dash}/>'
    )


def load_inputs(e10_root: Path, robust_root: Path):
    e10_path = e10_root / "E10_A_matched_hierarchy" / "replicate_level_results.csv"
    robust_path = robust_root / "summary.json"
    if not e10_path.exists():
        raise FileNotFoundError(e10_path)
    if not robust_path.exists():
        raise FileNotFoundError(robust_path)
    e10 = pd.read_csv(e10_path)
    medians = e10.groupby("regime", as_index=False)[[field for field, _ in FIELDS]].median()
    medians = medians.set_index("regime").loc[list(REGIMES)].reset_index()
    robust = json.loads(robust_path.read_text(encoding="utf-8"))
    return medians, robust, e10_path, robust_path


def render_svg(robust: dict, path: Path) -> None:
    w, h = 2400, 1180
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#607087"/></marker></defs>',
        f'<rect width="100%" height="100%" fill="{COLORS["white"]}"/>',
        svg_text(70, 82, "ROUTECERT: certify transported evidence, or refuse safely", 42, COLORS["ink"], 700),
        svg_text(70, 126, "Transport → Compare → Project → Calibrate, with a correspondence-confidence gate", 23, COLORS["muted"]),
    ]

    y, bw, bh, gap = 235, 380, 250, 48
    xs = [70 + i * (bw + gap) for i in range(5)]
    boxes = [
        ("1  Transport", ("μ̄ₜ = P̂ₜ μₜ₋₁", "Pₜ ∈ U(P̂ₜ, rₜ)", "stable / rectangular identity"), COLORS["softblue"], COLORS["blue"]),
        ("2  Compare", ("Ω̂ₜ⁻ = Lₜ μ̄ₜ − P̂ₜ Lₜ₋₁ μₜ₋₁", "two relational routes", "no dense Dₜ required"), "#ECFEFF", COLORS["cyan"]),
        ("3  Project", ("ẑₜ = ν Lₜ* Πₜ Ω̂ₜ⁻", "realized evidence state", "task-visible geometry"), COLORS["softviolet"], COLORS["violet"]),
        ("4  Calibrate", ("Crob = Lℓ Lr,h / m̲ ×", "(B̄ + ‖ẑ‖ + εPz + εother)", "reference risk stays separate"), "#FFF7ED", COLORS["amber"]),
        ("5  Decide", ("small certificate → accept", "large certificate → abstain", "failed audit → refuse to certify"), COLORS["softgreen"], COLORS["green"]),
    ]
    for x, (title, lines, fill, accent) in zip(xs, boxes):
        parts.extend(svg_box(x, y, bw, bh, fill, COLORS["line"], title, lines, accent))
    for index in range(4):
        parts.append(arrow(xs[index] + bw, y + bh / 2, xs[index + 1] - 12, y + bh / 2))

    gate_y = 565
    parts += [
        f'<rect x="70" y="{gate_y}" width="2080" height="215" rx="20" fill="{COLORS["panel"]}" stroke="{COLORS["line"]}" stroke-width="2"/>',
        svg_text(100, gate_y + 45, "Mechanism + correspondence gate", 25, COLORS["ink"], 700),
        svg_text(100, gate_y + 82, "operator resolved", 18, COLORS["green"], 700),
        svg_text(330, gate_y + 82, "node state exposed", 18, COLORS["green"], 700),
        svg_text(570, gate_y + 82, "equivariance verified", 18, COLORS["green"], 700),
        svg_text(835, gate_y + 82, "graph-sensitive", 18, COLORS["green"], 700),
        svg_text(1060, gate_y + 82, "P-set calibrated", 18, COLORS["green"], 700),
        svg_text(1300, gate_y + 82, "width below frozen τ", 18, COLORS["green"], 700),
        f'<rect x="100" y="{gate_y + 112}" width="900" height="70" rx="14" fill="{COLORS["softgreen"]}" stroke="#86EFAC"/>',
        svg_text(130, gate_y + 156, "PASS  →  emit robust horizon certificate", 22, COLORS["green"], 700),
        f'<rect x="1040" y="{gate_y + 112}" width="1075" height="70" rx="14" fill="{COLORS["softred"]}" stroke="#FCA5A5"/>',
        svg_text(1070, gate_y + 156, "FAIL / broad U(P)  →  REFUSE-TO-CERTIFY", 22, COLORS["red"], 700),
        arrow(2120, gate_y + 147, 2260, gate_y + 147, COLORS["red"], True),
        svg_text(2280, gate_y + 138, "not a domain", 16, COLORS["red"], 700),
        svg_text(2280, gate_y + 164, "action selector", 16, COLORS["red"], 700),
    ]

    a = robust["E11_A"]
    d = robust["E11_D"]
    ribbon_y = 845
    parts += [
        svg_text(70, ribbon_y, "Exact falsification evidence", 25, COLORS["ink"], 700),
        f'<rect x="70" y="{ribbon_y + 25}" width="2260" height="210" rx="20" fill="#111827"/>',
        svg_text(105, ribbon_y + 75, "Robust set", 18, "#93C5FD", 700),
        svg_text(105, ribbon_y + 112, f'{a["robust_certificate_violations"]} bound violations / {a["rows"]:,} trials', 27, COLORS["white"], 700),
        svg_text(105, ribbon_y + 151, f'{a["refused_rows"]:,} broad-set cases refused', 19, "#CBD5E1"),
        svg_text(720, ribbon_y + 75, "Point transport", 18, "#FCA5A5", 700),
        svg_text(720, ribbon_y + 112, f'{a["naive_certificate_violations"]} failures without set width', 27, COLORS["white"], 700),
        svg_text(720, ribbon_y + 151, "miscalibration is a hard boundary", 19, "#CBD5E1"),
        svg_text(1395, ribbon_y + 75, "Graph-stability recovery", 18, "#C4B5FD", 700),
        svg_text(1395, ribbon_y + 112, "‖D‖op = sup‖μ‖=1 ‖Dμ‖", 27, COLORS["white"], 700),
        svg_text(1395, ribbon_y + 151, f'median realized / uniform = {d["median_state_to_uniform_ratio"]:.2f}', 19, "#CBD5E1"),
        svg_text(1395, ribbon_y + 181, f'median task / realized = {d["median_task_to_state_ratio"]:.2f}', 19, "#CBD5E1"),
    ]
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_png(path: Path, robust: dict) -> None:
    image = Image.new("RGB", (2400, 1180), COLORS["white"])
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), "ROUTECERT: certify transported evidence, or refuse safely", font=font(44, True), fill=COLORS["ink"])
    draw.text((70, 105), "Transport → Compare → Project → Calibrate, with a correspondence-confidence gate", font=font(24), fill=COLORS["muted"])
    titles = ["1  Transport", "2  Compare", "3  Project", "4  Calibrate", "5  Decide"]
    details = [
        ["mu_bar = P_hat mu", "P in U(P_hat,r)", "stable/rectangular ID"],
        ["Omega = L mu_bar", "- P_hat L_prev mu", "no dense D needed"],
        ["z_hat = nu L* Pi Omega", "realized state", "task geometry"],
        ["C_rob scales with", "Bbar + ||z_hat|| + errors", "risk separated"],
        ["accept / abstain", "failed gate:", "REFUSE"],
    ]
    accents = [COLORS["blue"], COLORS["cyan"], COLORS["violet"], COLORS["amber"], COLORS["green"]]
    fills = [COLORS["softblue"], "#ECFEFF", COLORS["softviolet"], "#FFF7ED", COLORS["softgreen"]]
    x0, y, bw, bh, gap = 70, 235, 380, 250, 48
    for index in range(5):
        x = x0 + index * (bw + gap)
        draw.rounded_rectangle((x, y, x + bw, y + bh), radius=18, fill=fills[index], outline=COLORS["line"], width=3)
        draw.rectangle((x, y, x + 9, y + bh), fill=accents[index])
        draw.text((x + 28, y + 24), titles[index], font=font(27, True), fill=COLORS["ink"])
        for line_index, line in enumerate(details[index]):
            draw.text((x + 28, y + 82 + line_index * 40), line, font=font(20), fill=COLORS["muted"])
        if index < 4:
            draw.line((x + bw + 5, y + bh // 2, x + bw + gap - 12, y + bh // 2), fill=COLORS["muted"], width=4)
            draw.polygon([(x + bw + gap - 12, y + bh // 2), (x + bw + gap - 27, y + bh // 2 - 10), (x + bw + gap - 27, y + bh // 2 + 10)], fill=COLORS["muted"])
    draw.rounded_rectangle((70, 565, 2150, 780), radius=20, fill=COLORS["panel"], outline=COLORS["line"], width=3)
    draw.text((100, 590), "Mechanism + correspondence gate", font=font(29, True), fill=COLORS["ink"])
    gate_text = "operator resolved   -   node state exposed   -   equivariant   -   graph-sensitive   -   P-set calibrated   -   width <= tau"
    draw.text((100, 650), gate_text, font=font(20, True), fill=COLORS["green"])
    draw.rounded_rectangle((100, 700, 1000, 760), radius=14, fill=COLORS["softgreen"], outline="#86EFAC", width=2)
    draw.text((130, 714), "PASS → emit robust horizon certificate", font=font(23, True), fill=COLORS["green"])
    draw.rounded_rectangle((1040, 700, 2115, 760), radius=14, fill=COLORS["softred"], outline="#FCA5A5", width=2)
    draw.text((1070, 714), "FAIL / broad set → REFUSE-TO-CERTIFY", font=font(23, True), fill=COLORS["red"])
    draw.text((2190, 700), "not an", font=font(18, True), fill=COLORS["red"])
    draw.text((2190, 730), "action selector", font=font(18, True), fill=COLORS["red"])
    draw.text((70, 815), "Exact falsification evidence", font=font(29, True), fill=COLORS["ink"])
    draw.rounded_rectangle((70, 855, 2330, 1080), radius=20, fill="#111827")
    a, d = robust["E11_A"], robust["E11_D"]
    columns = [
        (105, "Robust transport set", f'{a["robust_certificate_violations"]} violations / {a["rows"]:,}', f'{a["refused_rows"]:,} broad cases refused', "#93C5FD"),
        (790, "Point transport", f'{a["naive_certificate_violations"]} naive failures', "falsely narrow sets can break coverage", "#FCA5A5"),
        (1450, "Stability hierarchy", "||D||_op = sup ||D mu||", f'task/state={d["median_task_to_state_ratio"]:.2f}; state/uniform={d["median_state_to_uniform_ratio"]:.2f}', "#C4B5FD"),
    ]
    for x, title, primary, secondary, color in columns:
        draw.text((x, 885), title, font=font(21, True), fill=color)
        draw.text((x, 930), primary, font=font(29, True), fill=COLORS["white"])
        draw.text((x, 985), secondary, font=font(19), fill="#CBD5E1")
    image.save(path, dpi=(220, 220))


def render_compact_publication_pdf(path: Path) -> None:
    """Render the compact, publication-facing algorithm figure as vector PDF.

    The SVG and PNG previews above are intentionally roomy for design review.
    This drawing is proportioned for the short, full-width Figure 1 slot in the
    AAAI paper so the actual algorithm can be understood without a page-long
    flowchart.  The content mirrors Algorithm 1: audited admission, two-route
    comparison, task projection, robustification, calibration, then either a
    scoped certificate or a refusal with no numerical score.
    """
    width, height = 7.0 * inch, 1.56 * inch
    pdf = canvas.Canvas(str(path), pagesize=(width, height), pageCompression=1)
    pdf.setTitle("RouteCert algorithm flow")
    pdf.setAuthor("Anonymous AAAI submission")

    def color(value: str):
        return HexColor(value)

    def text(
        x: float,
        y: float,
        value: str,
        size: float,
        fill: str = "#142033",
        bold: bool = False,
        centre: bool = False,
    ) -> None:
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        pdf.setFillColor(color(fill))
        if centre:
            pdf.drawCentredString(x, y, value)
        else:
            pdf.drawString(x, y, value)

    def rounded_box(
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        stroke: str,
        title: str,
        note: str,
        title_size: float = 7.3,
    ) -> None:
        pdf.setLineWidth(0.55)
        pdf.setFillColor(color(fill))
        pdf.setStrokeColor(color(stroke))
        pdf.roundRect(x, y, w, h, 3.0, stroke=1, fill=1)
        text(x + w / 2, y + h - 8.3, title, title_size, bold=True, centre=True)
        note_y = y + 4.7 if h <= 20 else y + 6.1
        text(x + w / 2, note_y, note, 5.7, "#607087", centre=True)

    def arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        fill: str = "#607087",
    ) -> None:
        pdf.setStrokeColor(color(fill))
        pdf.setLineWidth(0.7)
        pdf.line(x1, y1, x2, y2)
        if abs(x2 - x1) >= abs(y2 - y1):
            sign = 1.0 if x2 >= x1 else -1.0
            pdf.line(x2, y2, x2 - 3.0 * sign, y2 + 1.7)
            pdf.line(x2, y2, x2 - 3.0 * sign, y2 - 1.7)
        else:
            sign = 1.0 if y2 >= y1 else -1.0
            pdf.line(x2, y2, x2 + 1.7, y2 - 3.0 * sign)
            pdf.line(x2, y2, x2 - 1.7, y2 - 3.0 * sign)

    # Offline contract: it is frozen before the online score is ever computed.
    pdf.setFillColor(color("#F6F8FB"))
    pdf.setStrokeColor(color("#D7E0EA"))
    pdf.roundRect(8, height - 17, width - 16, 11, 3.0, stroke=1, fill=1)
    text(
        14,
        height - 13.5,
        "OFFLINE (development + calibration): freeze operator/state/transport/task contracts; error, curvature, rollout budgets; refusal ceilings.",
        5.8,
        "#42516A",
    )

    text(
        8,
        height - 29,
        "TWO ROUTES:  L_t (P_t mu_-)    versus    P_t (L_- mu_-)",
        7.6,
        bold=True,
    )
    text(width - 71, height - 29, "audited online record", 5.5, "#607087")

    y, h = 37, 28
    widths = (40, 42, 40, 39, 48, 42)
    starts = [8]
    for box_width in widths[:-1]:
        starts.append(starts[-1] + box_width + 5)
    titles = ("Gate", "Transport", "Compare", "Project", "Robustify", "Calibrate")
    notes = (
        "admit?",
        "align state",
        "route gap",
        "task effect",
        "all mappings",
        "loss bound",
    )
    fills = ("#F6F8FB", "#EFF6FF", "#ECFEFF", "#F5F3FF", "#FFF7ED", "#FFF7ED")
    accents = ("#607087", "#2563EB", "#0891B2", "#7C3AED", "#D97706", "#D97706")
    for x, box_width, title, note, fill, accent in zip(
        starts, widths, titles, notes, fills, accents
    ):
        rounded_box(x, y, box_width, h, fill, accent, title, note)
    for index in range(len(starts) - 1):
        arrow(
            starts[index] + widths[index] + 0.6,
            y + h / 2,
            starts[index + 1] - 1.1,
            y + h / 2,
        )

    # Certification and refusal are deliberate, equally weighted outputs.
    output_x = starts[-1] + widths[-1] + 8
    rounded_box(
        output_x,
        y + 10,
        88,
        21,
        "#F0FDF4",
        "#15803D",
        "CERTIFY",
        "bound + scope",
        6.2,
    )
    arrow(
        starts[-1] + widths[-1] + 0.7,
        y + h / 2,
        output_x - 1.1,
        y + h / 2,
        "#15803D",
    )
    rounded_box(
        output_x,
        y - 19,
        88,
        19,
        "#FEF2F2",
        "#DC2626",
        "REFUSE",
        "reason, no score",
        6.2,
    )
    # Failed admission and unavailable/broad budgets merge below the pipeline
    # before reaching the equally deliberate refusal output.
    pdf.setStrokeColor(color("#DC2626"))
    pdf.setLineWidth(0.7)
    refusal_y = y - 7.0
    pdf.line(starts[0] + widths[0] / 2, y, starts[0] + widths[0] / 2, refusal_y)
    pdf.line(starts[-1] + widths[-1] / 2, y, starts[-1] + widths[-1] / 2, refusal_y)
    pdf.line(starts[0] + widths[0] / 2, refusal_y, output_x - 1.1, refusal_y)
    arrow(output_x - 1.1, refusal_y, output_x - 0.1, refusal_y, "#DC2626")

    text(
        8,
        13,
        "Compare the two routes; project only their realized state mismatch into the task.",
        5.8,
        "#42516A",
    )
    text(
        8,
        5,
        "Attention allocates relevance; RouteCert audits historical validity.",
        5.5,
        "#607087",
    )
    text(
        width - 218,
        5,
        "Neither output predicts correctness or chooses an action.",
        5.5,
        "#607087",
    )
    pdf.showPage()
    pdf.save()


def make_table(medians: pd.DataFrame, csv_path: Path, tex_path: Path) -> None:
    output = medians.copy()
    output.insert(1, "label", output["regime"].map(LABELS))
    for field, _ in FIELDS:
        output[field] = output[field].map(lambda x: 0.0 if abs(x) < 5e-10 else float(x))
    output.to_csv(csv_path, index=False)
    lines = [
        "% Compact seven-regime necessity table; generated from E10-A medians.",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Regime & Raw & $D$ & $\\Omega$ & $z$ & $b$ & $b+z$ & $\\Delta\\ell$ \\\\",
        "\\midrule",
    ]
    for _, row in output.iterrows():
        values = []
        for field, _ in FIELDS:
            value = row[field]
            values.append("0" if value == 0 else f"{value:.3g}")
        lines.append(f'{row["label"]} & ' + " & ".join(values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = args.out_dir.resolve()
    if out.exists():
        if not args.overwrite:
            raise FileExistsError(out)
        shutil.rmtree(out)
    out.mkdir(parents=True)
    medians, robust, e10_path, robust_path = load_inputs(args.e10_root.resolve(), args.robust_root.resolve())
    svg = out / "routecert_algorithm_main_figure.svg"
    png = out / "routecert_algorithm_main_figure.png"
    publication_pdf = out / "routecert_algorithm_main_v3.pdf"
    render_svg(robust, svg)
    render_png(png, robust)
    render_compact_publication_pdf(publication_pdf)
    make_table(medians, out / "seven_regime_necessity_table.csv", out / "seven_regime_necessity_table.tex")
    manifest = {
        "created_utc": utc_now(),
        "scope": "paper-facing algorithm flow and compact necessity table",
        "source_e10": str(e10_path),
        "source_robust": str(robust_path),
        "robust_suite_passed": bool(robust["passed"]),
        "files": {},
    }
    for path in sorted(out.iterdir()):
        if path.is_file():
            manifest["files"][path.name] = sha256(path)
    (out / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print("Output:", out)


if __name__ == "__main__":
    main()
