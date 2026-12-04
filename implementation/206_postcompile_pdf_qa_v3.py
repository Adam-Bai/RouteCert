#!/usr/bin/env python3
"""Block visibly stale or structurally invalid AAAI submission PDFs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pypdf import PdfReader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pdf = args.pdf.resolve()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    reader = PdfReader(pdf)
    page_text = [(page.extract_text() or "") for page in reader.pages]
    text = "\n".join(page_text)
    references_pages = [
        index
        for index, value in enumerate(page_text, start=1)
        if re.search(r"(?m)^\s*References\s*$", value)
    ]
    unresolved = sorted(set(re.findall(r"\(\?+\)", text)))
    draft_graphics = sorted(
        set(re.findall(r"figures/routecert_[^\s]+", text))
    )
    internal_experiment_codes = sorted(
        set(re.findall(r"\bE\d+(?:[-–][A-Z])?\b", text))
    )
    internal_endpoint_codes = sorted(set(re.findall(r"\bL[12]\b", text)))
    first_references_page = references_pages[0] if references_pages else None

    checks = {
        "pdf_has_pages": len(reader.pages) > 0,
        "references_found": first_references_page is not None,
        "seven_content_pages_then_references": first_references_page == 8,
        "no_unresolved_citation_tokens": not unresolved,
        "no_draft_graphic_filename_boxes": not draft_graphics,
        "no_internal_experiment_codes": not internal_experiment_codes,
        "no_internal_endpoint_codes": not internal_endpoint_codes,
    }
    report = {
        "pdf": str(pdf),
        "pages": len(reader.pages),
        "first_references_page": first_references_page,
        "unresolved_citation_tokens": unresolved,
        "draft_graphic_filename_boxes": draft_graphics,
        "internal_experiment_codes": internal_experiment_codes,
        "internal_endpoint_codes": internal_endpoint_codes,
        "checks": checks,
        "passed": all(checks.values()),
        "visual_boundary": (
            "This text-level postcompile audit does not replace inspection of "
            "equation, table, float, and margin geometry at 100% zoom."
        ),
    }
    (out / "POSTCOMPILE_PDF_QA_V3.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# RouteCert V3 postcompile PDF QA",
        "",
        f"- PDF: `{pdf.name}`",
        f"- Pages: {len(reader.pages)}",
        f"- First references page: {first_references_page}",
        f"- Unresolved citation tokens: {unresolved or 'none'}",
        f"- Draft graphic boxes: {draft_graphics or 'none'}",
        f"- Internal experiment codes: {internal_experiment_codes or 'none'}",
        f"- Internal endpoint codes: {internal_endpoint_codes or 'none'}",
        "",
        "## Hard checks",
        "",
    ]
    lines.extend(f"- {name}: {value}" for name, value in checks.items())
    lines += [
        "",
        f"Decision: **{'PASS' if report['passed'] else 'BLOCKED'}**",
        "",
        report["visual_boundary"],
        "",
    ]
    (out / "POSTCOMPILE_PDF_QA_V3.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
