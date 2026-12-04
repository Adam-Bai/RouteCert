from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_E10 = ROOT / "results" / "synthetic" / "graph_reviewer_falsification_suite_v1"
DEFAULT_BACKENDS = ROOT / "results" / "synthetic" / "routecert_standard_gnn_backends_v1"
DEFAULT_OUT = ROOT / "results" / "paper_evidence" / "routecert_seven_cell_figure_v1"


REGIME_ORDER = (
    "legal_transport",
    "evidence_null",
    "task_null",
    "task_visible",
    "cancellation",
    "reference_only",
    "mechanism_off",
)

REGIME_LABELS = {
    "legal_transport": "Legal transport",
    "evidence_null": "Evidence null",
    "task_null": "Task nullspace",
    "task_visible": "Task visible",
    "cancellation": "Gradient cancellation",
    "reference_only": "Reference-only shift",
    "mechanism_off": "Mechanism off",
}

COLUMNS = (
    ("raw_graph_drift_fro", "Raw drift", "structure"),
    ("operator_defect_fro", "Defect D", "structure"),
    ("omega_norm", "Evidence Ω", "evidence"),
    ("z_norm", "Task pullback z", "task"),
    ("b_norm", "Nuisance b", "reference"),
    ("complete_gradient_norm", "Gradient b+z", "gradient"),
    ("head_loss_displacement", "Failure Δℓ", "failure"),
)

PALETTE = {
    "ink": "#172033",
    "muted": "#64748B",
    "line": "#DCE3ED",
    "panel": "#F8FAFC",
    "structure": "#2563EB",
    "evidence": "#0891B2",
    "task": "#7C3AED",
    "reference": "#D97706",
    "gradient": "#DB2777",
    "failure": "#DC2626",
    "success": "#15803D",
    "warning": "#B45309",
    "white": "#FFFFFF",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the seven-regime ROUTECERT hierarchy figure and the "
            "SGC/GCN/APPNP validation strip without requiring LaTeX."
        )
    )
    parser.add_argument("--e10-root", type=Path, default=DEFAULT_E10)
    parser.add_argument("--backend-root", type=Path, default=DEFAULT_BACKENDS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[index : index + 2], 16) for index in (0, 2, 4))


def blend(color: str, fraction: float) -> str:
    rgb = np.asarray(hex_to_rgb(color), dtype=np.float64)
    white = np.asarray((255.0, 255.0, 255.0))
    mixed = white * (1.0 - fraction) + rgb * fraction
    return "#" + "".join(f"{int(round(item)):02X}" for item in mixed)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
        )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def compact_number(value: float) -> str:
    if abs(value) < 5e-10:
        return "0"
    if abs(value) < 1e-3:
        return f"{value:.1e}"
    if abs(value) < 0.10:
        return f"{value:.3f}"
    return f"{value:.2f}"


def median_hierarchy(e10_root: Path) -> pd.DataFrame:
    path = e10_root / "E10_A_matched_hierarchy" / "replicate_level_results.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    table = pd.read_csv(path)
    missing = set(REGIME_ORDER) - set(table["regime"].unique())
    if missing:
        raise RuntimeError(f"Missing hierarchy regimes: {sorted(missing)}")
    value_columns = [column for column, _, _ in COLUMNS]
    grouped = table.groupby("regime", as_index=False)[value_columns].median()
    grouped["regime"] = pd.Categorical(
        grouped["regime"], categories=REGIME_ORDER, ordered=True
    )
    grouped = grouped.sort_values("regime").reset_index(drop=True)
    grouped["regime"] = grouped["regime"].astype(str)
    return grouped


def backend_strip(backend_root: Path) -> pd.DataFrame:
    metrics_path = backend_root / "score_metrics.csv"
    ladder_path = backend_root / "risk_model_ladder.csv"
    rows_path = backend_root / "episode_level_results.csv"
    for path in (metrics_path, ladder_path, rows_path):
        if not path.exists():
            raise FileNotFoundError(path)
    metrics = pd.read_csv(metrics_path)
    ladder = pd.read_csv(ladder_path)
    rows = pd.read_csv(rows_path)
    output = []
    for backend in ("SGC", "GCN", "APPNP"):
        backend_metrics = metrics[metrics["backend"] == backend].set_index("score")
        backend_ladder = ladder[
            (ladder["backend"] == backend)
            & (ladder["baseline"] == "confidence_current")
        ].iloc[0]
        backend_rows = rows[rows["backend"] == backend]
        legal = backend_rows[backend_rows["family"] == "legal_permutation"]
        visible = backend_rows[backend_rows["family"] == "task_visible_structure"]
        null = backend_rows[backend_rows["family"] == "task_null_structure"]
        output.append(
            {
                "backend": backend,
                "bound_violations": int(
                    backend_rows["output_bound_violation"].sum()
                    + backend_rows["hidden_bound_violation"].sum()
                ),
                "legal_max_failure": float(legal["output_failure"].max()),
                "raw_legal_false_alarm": float(
                    backend_metrics.loc[
                        "raw_coordinate_drift", "legal_false_alarm_at_no_shift_q95"
                    ]
                ),
                "routecert_legal_false_alarm": float(
                    backend_metrics.loc[
                        "structural_routecert", "legal_false_alarm_at_no_shift_q95"
                    ]
                ),
                "raw_failure_aurc": float(
                    backend_metrics.loc["raw_coordinate_drift", "aurc"]
                ),
                "task_pullback_aurc": float(
                    backend_metrics.loc["task_pullback_score", "aurc"]
                ),
                "mse_gain": float(backend_ladder["mse_gain"]),
                "aurc_gain": float(backend_ladder["aurc_gain"]),
                "visible_to_null_failure_ratio": float(
                    visible["output_failure"].median()
                    / max(null["output_failure"].median(), 1e-12)
                ),
            }
        )
    return pd.DataFrame(output)


def svg_text(
    x: float,
    y: float,
    text: str,
    size: int,
    color: str,
    weight: int = 400,
    anchor: str = "start",
) -> str:
    safe = html.escape(text)
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial,DejaVu Sans,sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{color}" '
        f'text-anchor="{anchor}">{safe}</text>'
    )


def render_svg(hierarchy: pd.DataFrame, backends: pd.DataFrame, path: Path) -> None:
    width, height = 2200, 1050
    left, top = 52, 176
    label_width, cell_width, row_height = 255, 154, 82
    heatmap_width = label_width + cell_width * len(COLUMNS)
    backend_x = left + heatmap_width + 50
    backend_width = width - backend_x - 52
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        svg_text(left, 72, "ROUTECERT resolves a strict hierarchy of relational change", 38, PALETTE["ink"], 700),
        svg_text(
            left,
            112,
            "A graph can change without evidence failure; evidence can fail without task impact; task impact can cancel before risk.",
            22,
            PALETTE["muted"],
        ),
        svg_text(left, 150, "a  Seven-regime falsification map", 20, PALETTE["ink"], 700),
    ]
    for column_index, (_, label, _) in enumerate(COLUMNS):
        x = left + label_width + column_index * cell_width + cell_width / 2
        parts.append(svg_text(x, top - 20, label, 16, PALETTE["ink"], 700, "middle"))
    maxima = {
        column: max(float(hierarchy[column].max()), 1e-12)
        for column, _, _ in COLUMNS
    }
    for row_index, row in hierarchy.iterrows():
        y = top + row_index * row_height
        parts.append(
            f'<rect x="{left}" y="{y}" width="{heatmap_width}" height="{row_height - 6}" rx="10" fill="{PALETTE["panel"]}"/>'
        )
        parts.append(
            svg_text(
                left + 14,
                y + 48,
                REGIME_LABELS[str(row["regime"])],
                17,
                PALETTE["ink"],
                700,
            )
        )
        for column_index, (column, _, family) in enumerate(COLUMNS):
            value = float(row[column])
            fraction = 0.0 if abs(value) < 5e-10 else max(0.18, min(0.88, value / maxima[column]))
            fill = PALETTE["white"] if fraction == 0 else blend(PALETTE[family], fraction)
            x = left + label_width + column_index * cell_width + 7
            parts.append(
                f'<rect x="{x}" y="{y + 8}" width="{cell_width - 14}" height="{row_height - 22}" rx="9" fill="{fill}" stroke="{PALETTE["line"]}"/>'
            )
            text_color = PALETTE["ink"] if fraction < 0.55 else PALETTE["white"]
            parts.append(
                svg_text(
                    x + (cell_width - 14) / 2,
                    y + 47,
                    compact_number(value),
                    17,
                    text_color,
                    700,
                    "middle",
                )
            )
    parts.extend(
        [
            svg_text(backend_x, 150, "b  Frozen standard GNN backends", 20, PALETTE["ink"], 700),
            f'<rect x="{backend_x}" y="{top}" width="{backend_width}" height="{row_height * 4.38}" rx="14" fill="{PALETTE["panel"]}" stroke="{PALETTE["line"]}"/>',
            svg_text(backend_x + 20, top + 38, "Backend", 15, PALETTE["muted"], 700),
            svg_text(backend_x + 150, top + 38, "Bounds", 15, PALETTE["muted"], 700),
            svg_text(backend_x + 285, top + 38, "Legal FA", 15, PALETTE["muted"], 700),
            svg_text(backend_x + 430, top + 38, "ΔMSE", 15, PALETTE["muted"], 700),
        ]
    )
    for index, row in backends.iterrows():
        y = top + 84 + index * 82
        parts.append(svg_text(backend_x + 20, y, str(row["backend"]), 21, PALETTE["ink"], 700))
        parts.append(svg_text(backend_x + 150, y, str(int(row["bound_violations"])), 20, PALETTE["success"], 700))
        legal = f'{int(round(100 * row["raw_legal_false_alarm"]))}%→{int(round(100 * row["routecert_legal_false_alarm"]))}%'
        parts.append(svg_text(backend_x + 285, y, legal, 18, PALETTE["success"], 700))
        parts.append(svg_text(backend_x + 430, y, f'+{row["mse_gain"]:.1e}', 18, PALETTE["success"], 700))
        bar_y = y + 20
        bar_x = backend_x + 20
        bar_w = backend_width - 40
        ratio = min(1.0, row["task_pullback_aurc"] / max(row["raw_failure_aurc"], 1e-12))
        parts.append(f'<rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="12" rx="6" fill="#E2E8F0"/>')
        parts.append(f'<rect x="{bar_x}" y="{bar_y}" width="{bar_w * ratio:.1f}" height="12" rx="6" fill="{PALETTE["task"]}"/>')
        parts.append(svg_text(bar_x, bar_y + 34, f'failure AURC: raw {row["raw_failure_aurc"]:.4f} → task {row["task_pullback_aurc"]:.4f}', 14, PALETTE["muted"]))
    note_y = top + row_height * 4.54
    parts.extend(
        [
            f'<rect x="{backend_x}" y="{note_y}" width="{backend_width}" height="190" rx="14" fill="#FFF7ED" stroke="#FED7AA"/>',
            svg_text(backend_x + 20, note_y + 38, "Interpretation", 18, PALETTE["warning"], 700),
            svg_text(backend_x + 20, note_y + 74, "• Raw/spectral drift answers structural OOD.", 15, PALETTE["ink"]),
            svg_text(backend_x + 20, note_y + 106, "• Ω answers state-specific incompatibility.", 15, PALETTE["ink"]),
            svg_text(backend_x + 20, note_y + 138, "• z and b+z answer task-visible posterior shift.", 15, PALETTE["ink"]),
            svg_text(backend_x + 20, note_y + 170, "• A wrong P can still create a false certificate: gate it.", 15, PALETTE["ink"]),
        ]
    )
    footer_y = 925
    parts.extend(
        [
            f'<line x1="{left}" y1="{footer_y}" x2="{width - left}" y2="{footer_y}" stroke="{PALETTE["line"]}"/>',
            svg_text(left, footer_y + 38, "Exact synthetic falsification (E10-A) + frozen-backend validation (SGC/GCN/APPNP)", 16, PALETTE["muted"]),
            svg_text(left, footer_y + 72, "Claim boundary: mechanism validation, not natural-data superiority or deployment readiness.", 16, PALETTE["muted"]),
        ]
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: Any, fill: str, anchor: str | None = None) -> None:
    draw.text(xy, text, font=font, fill=fill, anchor=anchor)


def render_png(hierarchy: pd.DataFrame, backends: pd.DataFrame, path: Path) -> None:
    width, height = 2200, 1050
    image = Image.new("RGB", (width, height), PALETTE["white"])
    draw = ImageDraw.Draw(image)
    title = load_font(40, bold=True)
    subtitle = load_font(22)
    section = load_font(20, bold=True)
    header = load_font(16, bold=True)
    body = load_font(17)
    body_bold = load_font(17, bold=True)
    small = load_font(14)
    left, top = 52, 176
    label_width, cell_width, row_height = 255, 154, 82
    heatmap_width = label_width + cell_width * len(COLUMNS)
    backend_x = left + heatmap_width + 50
    backend_width = width - backend_x - 52
    draw_text(draw, (left, 40), "ROUTECERT resolves a strict hierarchy of relational change", title, PALETTE["ink"])
    draw_text(draw, (left, 92), "A graph can change without evidence failure; evidence can fail without task impact; task impact can cancel before risk.", subtitle, PALETTE["muted"])
    draw_text(draw, (left, 132), "a  Seven-regime falsification map", section, PALETTE["ink"])
    for column_index, (_, label, _) in enumerate(COLUMNS):
        x = left + label_width + column_index * cell_width + cell_width // 2
        draw_text(draw, (x, top - 24), label, header, PALETTE["ink"], "mm")
    maxima = {column: max(float(hierarchy[column].max()), 1e-12) for column, _, _ in COLUMNS}
    for row_index, row in hierarchy.iterrows():
        y = top + row_index * row_height
        draw.rounded_rectangle((left, y, left + heatmap_width, y + row_height - 6), radius=10, fill=PALETTE["panel"])
        draw_text(draw, (left + 14, y + 26), REGIME_LABELS[str(row["regime"])], body_bold, PALETTE["ink"])
        for column_index, (column, _, family) in enumerate(COLUMNS):
            value = float(row[column])
            fraction = 0.0 if abs(value) < 5e-10 else max(0.18, min(0.88, value / maxima[column]))
            fill = PALETTE["white"] if fraction == 0 else blend(PALETTE[family], fraction)
            x = left + label_width + column_index * cell_width + 7
            draw.rounded_rectangle((x, y + 8, x + cell_width - 14, y + row_height - 14), radius=9, fill=fill, outline=PALETTE["line"], width=1)
            text_color = PALETTE["ink"] if fraction < 0.55 else PALETTE["white"]
            draw_text(draw, (x + (cell_width - 14) // 2, y + 37), compact_number(value), body_bold, text_color, "mm")
    draw_text(draw, (backend_x, 132), "b  Frozen standard GNN backends", section, PALETTE["ink"])
    draw.rounded_rectangle((backend_x, top, backend_x + backend_width, top + int(row_height * 4.38)), radius=14, fill=PALETTE["panel"], outline=PALETTE["line"])
    for x, label in ((20, "Backend"), (150, "Bounds"), (285, "Legal FA"), (430, "ΔMSE")):
        draw_text(draw, (backend_x + x, top + 18), label, header, PALETTE["muted"])
    for index, row in backends.iterrows():
        y = top + 65 + index * 82
        draw_text(draw, (backend_x + 20, y), str(row["backend"]), load_font(21, True), PALETTE["ink"])
        draw_text(draw, (backend_x + 150, y), str(int(row["bound_violations"])), load_font(20, True), PALETTE["success"])
        legal = f'{int(round(100 * row["raw_legal_false_alarm"]))}%→{int(round(100 * row["routecert_legal_false_alarm"]))}%'
        draw_text(draw, (backend_x + 285, y), legal, body_bold, PALETTE["success"])
        draw_text(draw, (backend_x + 430, y), f'+{row["mse_gain"]:.1e}', body_bold, PALETTE["success"])
        bar_x, bar_y, bar_w = backend_x + 20, y + 27, backend_width - 40
        draw.rounded_rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + 12), radius=6, fill="#E2E8F0")
        ratio = min(1.0, row["task_pullback_aurc"] / max(row["raw_failure_aurc"], 1e-12))
        draw.rounded_rectangle((bar_x, bar_y, bar_x + int(bar_w * ratio), bar_y + 12), radius=6, fill=PALETTE["task"])
        draw_text(draw, (bar_x, bar_y + 17), f'failure AURC: raw {row["raw_failure_aurc"]:.4f} → task {row["task_pullback_aurc"]:.4f}', small, PALETTE["muted"])
    note_y = top + int(row_height * 4.54)
    draw.rounded_rectangle((backend_x, note_y, backend_x + backend_width, note_y + 190), radius=14, fill="#FFF7ED", outline="#FED7AA")
    draw_text(draw, (backend_x + 20, note_y + 18), "Interpretation", load_font(18, True), PALETTE["warning"])
    notes = [
        "• Raw/spectral drift answers structural OOD.",
        "• Ω answers state-specific incompatibility.",
        "• z and b+z answer task-visible posterior shift.",
        "• A wrong P can still create a false certificate: gate it.",
    ]
    for index, note in enumerate(notes):
        draw_text(draw, (backend_x + 20, note_y + 56 + 32 * index), note, header, PALETTE["ink"])
    footer_y = 925
    draw.line((left, footer_y, width - left, footer_y), fill=PALETTE["line"], width=2)
    draw_text(draw, (left, footer_y + 18), "Exact synthetic falsification (E10-A) + frozen-backend validation (SGC/GCN/APPNP)", header, PALETTE["muted"])
    draw_text(draw, (left, footer_y + 51), "Claim boundary: mechanism validation, not natural-data superiority or deployment readiness.", header, PALETTE["muted"])
    image.save(path, dpi=(220, 220))
    image.save(path.with_suffix(".pdf"), "PDF", resolution=220.0)


def caption_tex() -> str:
    return r"""\textbf{ROUTECERT resolves a strict hierarchy of relational change.}
\textbf{(a)} Median exact-synthetic quantities across seven matched regimes.
Legal transport can produce raw coordinate drift while the transported defect is
zero. A nonzero defect can vanish on the realized evidence, a nonzero evidence
defect can lie in the task nullspace, and a nonzero task pullback can be cancelled
by the nuisance gradient. Reference-only change causes loss displacement without a
structural defect, whereas switching off the structural mechanism makes a nonzero
evidence defect operationally inert. \textbf{(b)} The transported-message-passing
bound has zero numerical violations on frozen SGC, GCN, and APPNP backends,
eliminates legal-transport false alarms relative to raw coordinate drift, and adds
failure-ranking information beyond confidence/current controls. These are controlled
mechanism validations, not natural-data superiority or deployment claims.
"""


def main() -> None:
    args = parse_args()
    e10_root = args.e10_root.expanduser().resolve()
    backend_root = args.backend_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    temporary = Path(str(out_dir) + ".tmp")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_dir}")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    hierarchy = median_hierarchy(e10_root)
    backends = backend_strip(backend_root)
    hierarchy.to_csv(temporary / "seven_cell_source.csv", index=False)
    backends.to_csv(temporary / "backend_strip_source.csv", index=False)
    render_svg(hierarchy, backends, temporary / "routecert_seven_cell_main_figure.svg")
    render_png(hierarchy, backends, temporary / "routecert_seven_cell_main_figure.png")
    (temporary / "figure_caption.tex").write_text(caption_tex(), encoding="utf-8")
    notes = "\n".join(
        [
            "# ROUTECERT seven-cell figure v1",
            "",
            f"Created at: {utc_now()}",
            "",
            "- Panel a uses medians from E10-A matched hierarchy.",
            "- Panel b uses validation-only score and risk-model outputs from the frozen SGC/GCN/APPNP suite.",
            "- The heatmap prints unnormalized medians; color intensity is normalized within each column only.",
            "- PNG and PDF are Overleaf-ready; SVG remains the editable vector master.",
            "- No LaTeX compilation is performed.",
            "",
        ]
    )
    (temporary / "FIGURE_NOTES.md").write_text(notes, encoding="utf-8")
    summary = {
        "created_utc": utc_now(),
        "e10_root": str(e10_root),
        "backend_root": str(backend_root),
        "regimes": list(REGIME_ORDER),
        "backends": backends["backend"].tolist(),
        "outputs": [
            "routecert_seven_cell_main_figure.svg",
            "routecert_seven_cell_main_figure.png",
            "routecert_seven_cell_main_figure.pdf",
            "figure_caption.tex",
        ],
        "claim_boundary": "controlled mechanism validation; not natural-data superiority",
    }
    write_json(temporary / "summary.json", summary)
    manifest = {
        path.name: sha256_file(path)
        for path in sorted(temporary.iterdir())
        if path.is_file()
    }
    write_json(temporary / "output_sha256_manifest.json", manifest)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
