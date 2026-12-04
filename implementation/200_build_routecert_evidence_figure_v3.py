from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "figures"
INK = "#182230"
MUTED = "#5F6C7B"
GRID = "#E2E8F0"
BLUE = "#1F6FEB"
GREEN = "#16803A"
RED = "#C93C37"
WHITE = "#FFFFFF"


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def map_x(value: float, lo: float, hi: float, x0: float, x1: float) -> float:
    return x0 + (value - lo) * (x1 - x0) / (hi - lo)


def svg_text(x: float, y: float, value: str, size: int, color: str, weight=400, anchor="start") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial,DejaVu Sans,sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">'
        f"{html.escape(value)}</text>"
    )


def render_png(traffic: list[dict[str, str]], pems: list[dict[str, str]], path: Path) -> None:
    width, height = 2400, 760
    image = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((45, 32), "A  METR-LA exact-internal grounded lockbox", font=font(30, True), fill=INK)
    draw.text((1450, 32), "B  PEMS-BAY one-time natural lockbox", font=font(30, True), fill=INK)

    x0, x1 = 520, 1370
    y0, row_h = 145, 92
    for tick in (0, 25, 50, 75, 100, 125):
        xx = map_x(tick, 0, 145, x0, x1)
        draw.line((xx, 115, xx, 590), fill=GRID, width=2)
        draw.text((xx, 606), f"{tick}%", font=font(17), fill=MUTED, anchor="ma")
    draw.text(
        ((x0 + x1) / 2, 640),
        "relative reduction vs frozen control",
        font=font(17),
        fill=MUTED,
        anchor="ma",
    )
    for index, row in enumerate(traffic[:5]):
        yy = y0 + index * row_h
        point = float(row["improvement"])
        low = float(row["improvement_ci_low"])
        high = float(row["improvement_ci_high"])
        draw.text((48, yy - 13), row["label"], font=font(21, True), fill=INK)
        low_x = map_x(low, 0, 145, x0, x1)
        high_x = map_x(high, 0, 145, x0, x1)
        point_x = map_x(point, 0, 145, x0, x1)
        draw.line((low_x, yy, high_x, yy), fill=BLUE, width=6)
        draw.line((low_x, yy - 13, low_x, yy + 13), fill=BLUE, width=3)
        draw.line((high_x, yy - 13, high_x, yy + 13), fill=BLUE, width=3)
        draw.ellipse((point_x - 9, yy - 9, point_x + 9, yy + 9), fill=BLUE)
        draw.text((point_x + 16, yy - 14), f"{point:.1f}%", font=font(18, True), fill=BLUE)
    draw.text((48, 676), "All five registered comparisons pass Holm correction.", font=font(18, True), fill=GREEN)
    draw.text((48, 708), "No significant increment over the strongest raw-drift baseline.", font=font(17), fill=MUTED)

    px0, px1 = 1780, 2345
    zero = map_x(0.0, -0.02, 0.045, px0, px1)
    draw.line((zero, 118, zero, 500), fill=INK, width=2)
    for tick in (-0.02, 0.0, 0.02, 0.04):
        xx = map_x(tick, -0.02, 0.045, px0, px1)
        draw.line((xx, 118, xx, 500), fill=GRID, width=2)
        draw.text((xx, 520), f"{tick:.2f}", font=font(17), fill=MUTED, anchor="ma")
    draw.text(
        ((px0 + px1) / 2, 550),
        "absolute reduction (positive favors augmented)",
        font=font(17),
        fill=MUTED,
        anchor="ma",
    )
    labels = ["Future-error MSE", "AURC"]
    ys = [225, 405]
    colors = [GREEN, RED]
    for index, row in enumerate(pems):
        point = float(row["effect"])
        low = float(row["ci_lower_95"])
        high = float(row["ci_upper_95"])
        yy = ys[index]
        draw.text((1452, yy - 14), labels[index], font=font(21, True), fill=INK)
        low_x = map_x(low, -0.02, 0.045, px0, px1)
        high_x = map_x(high, -0.02, 0.045, px0, px1)
        point_x = map_x(point, -0.02, 0.045, px0, px1)
        draw.line((low_x, yy, high_x, yy), fill=colors[index], width=7)
        draw.line((low_x, yy - 14, low_x, yy + 14), fill=colors[index], width=3)
        draw.line((high_x, yy - 14, high_x, yy + 14), fill=colors[index], width=3)
        draw.ellipse((point_x - 10, yy - 10, point_x + 10, yy + 10), fill=colors[index])
    draw.text((1452, 586), "Future-error MSE: 3.94% relative gain.", font=font(19, True), fill=GREEN)
    draw.text((1452, 624), "Selective-risk reduction: not confirmed.", font=font(19, True), fill=RED)
    draw.text((1452, 676), "One-time seal | 10,000 moving-block replicates", font=font(17), fill=MUTED)
    draw.text((1452, 708), "No retuning, endpoint substitution, or rerun.", font=font(17), fill=MUTED)
    image.save(path, dpi=(340, 340))
    image.save(path.with_suffix(".pdf"), "PDF", resolution=340.0)


def render_svg(traffic: list[dict[str, str]], pems: list[dict[str, str]], path: Path) -> None:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="760" viewBox="0 0 2400 760">',
        '<rect width="2400" height="760" fill="#FFFFFF"/>',
        svg_text(45, 62, "A  METR-LA exact-internal grounded lockbox", 30, INK, 700),
        svg_text(1450, 62, "B  PEMS-BAY one-time natural lockbox", 30, INK, 700),
    ]
    for index, row in enumerate(traffic[:5]):
        y = 150 + index * 92
        parts += [
            svg_text(48, y, row["label"], 22, INK, 700),
            svg_text(520, y, f'{float(row["improvement"]):.1f}%', 24, BLUE, 700),
            svg_text(665, y, f'95% [{float(row["improvement_ci_low"]):.1f}, {float(row["improvement_ci_high"]):.1f}]%', 20, MUTED),
        ]
    parts += [
        svg_text(48, 680, "All five registered comparisons pass Holm correction.", 19, GREEN, 700),
        svg_text(48, 714, "No significant increment over the strongest raw-drift baseline.", 18, MUTED),
    ]
    for index, row in enumerate(pems):
        y = 235 + index * 180
        label = "Future-error MSE" if index == 0 else "AURC"
        color = GREEN if index == 0 else RED
        parts += [
            svg_text(1452, y, label, 22, INK, 700),
            svg_text(1780, y, f'effect {float(row["effect"]):+.5f}', 23, color, 700),
            svg_text(1780, y + 38, f'95% [{float(row["ci_lower_95"]):+.5f}, {float(row["ci_upper_95"]):+.5f}]', 18, MUTED),
        ]
    parts += [
        svg_text(1452, 586, "Future-error MSE: 3.94% relative gain.", 20, GREEN, 700),
        svg_text(1452, 624, "Selective-risk reduction: not confirmed.", 20, RED, 700),
        svg_text(1452, 680, "One-time seal | 10,000 moving-block replicates", 18, MUTED),
        svg_text(1452, 714, "No retuning, endpoint substitution, or rerun.", 18, MUTED),
        "</svg>",
    ]
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    traffic = rows(output / "figure3_traffic_source.csv")
    pems = rows(output / "figure3_pems_lockbox_source.csv")
    base = output / "routecert_evidence_ladder_v3"
    render_png(traffic, pems, base.with_suffix(".png"))
    render_svg(traffic, pems, base.with_suffix(".svg"))
    manifest = {
        "scope": "METR-LA grounded semi-real evidence and PEMS-BAY one-time natural lockbox",
        "source_files": {
            "figure3_traffic_source.csv": sha256(output / "figure3_traffic_source.csv"),
            "figure3_pems_lockbox_source.csv": sha256(output / "figure3_pems_lockbox_source.csv"),
        },
        "outputs": {
            path.name: sha256(path)
            for path in [base.with_suffix(".pdf"), base.with_suffix(".svg"), base.with_suffix(".png")]
        },
        "claim_boundary": (
            "PEMS future-error MSE gain confirmed; selective-risk reduction "
            "not confirmed; no deployment claim"
        ),
    }
    (output / "figure3_v3_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
