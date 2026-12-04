#!/usr/bin/env python3
"""Flag source-level overflow risks before the official Overleaf render.

This is deliberately conservative: LaTeX source line length does not determine
the final paragraph layout, but a long unbreakable display, algorithm line, URL,
or identifier often does.  The report is a preflight aid, not a substitute for
the final AAAI-27 PDF inspection.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


DISPLAY_ENVS = {
    "equation",
    "equation*",
    "align",
    "align*",
    "gather",
    "gather*",
    "algorithmic",
}
BEGIN_RE = re.compile(r"\\begin\{([^}]+)\}")
END_RE = re.compile(r"\\end\{([^}]+)\}")
UNBREAKABLE_RE = re.compile(r"(?<!\\)[^\s{}]{58,}")


def write_markdown(path: Path, report: dict[str, object]) -> None:
    lines = [
        "# RouteCert V3 source-layout preflight",
        "",
        "This audit flags source-level overflow risks only. Final float placement,",
        "line breaks, and overfull boxes must be checked by compiling the official",
        "AAAI-27 kit on Overleaf.",
        "",
        f"- Display/algorithm source lines checked: {report['display_lines_checked']}",
        f"- Long display/algorithm lines: {len(report['long_display_lines'])}",
        f"- Long unbreakable text tokens: {len(report['unbreakable_tokens'])}",
        "",
        "## Required Overleaf checks",
        "",
        "1. Search the build log for `Overfull \\hbox` and resolve every material warning.",
        "2. Inspect the certificate, mixing, attention, and Algorithm 1 lines at 100% zoom.",
        "3. Confirm technical content ends on page 7 and references begin afterwards.",
        "4. Inspect the loaded vector Figure 1 at 100% zoom; its CERTIFY and REFUSE cards must remain equally legible.",
        "",
        "## Flagged items",
        "",
    ]
    flagged = report["long_display_lines"] + report["unbreakable_tokens"]
    if not flagged:
        lines.append("No source-level high-risk item was found.")
    else:
        for item in flagged:
            lines.append(
                f"- line {item['line']}: `{item['text']}` ({item['reason']})"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--display-line-limit", type=int, default=78)
    args = parser.parse_args()

    text = args.tex.read_text(encoding="utf-8")
    environment: list[str] = []
    display_lines_checked = 0
    long_display_lines: list[dict[str, object]] = []
    unbreakable_tokens: list[dict[str, object]] = []

    for number, raw in enumerate(text.splitlines(), start=1):
        for match in BEGIN_RE.finditer(raw):
            environment.append(match.group(1))
        stripped = raw.strip()
        active_display = any(item in DISPLAY_ENVS for item in environment)
        if active_display and stripped and not stripped.startswith("%"):
            display_lines_checked += 1
            visible = re.sub(r"\s+", " ", stripped)
            if len(visible) > args.display_line_limit:
                long_display_lines.append(
                    {
                        "line": number,
                        "text": visible,
                        "reason": f"display/algorithm source length > {args.display_line_limit}",
                    }
                )
        scan_text = "" if stripped.startswith("\\includegraphics") else stripped
        for token in UNBREAKABLE_RE.findall(scan_text):
            if token.startswith("http") or "_" in token or "\\text" in token:
                unbreakable_tokens.append(
                    {
                        "line": number,
                        "text": token,
                        "reason": "long unbreakable source token",
                    }
                )
        for match in END_RE.finditer(raw):
            name = match.group(1)
            if name in environment:
                environment.reverse()
                environment.remove(name)
                environment.reverse()

    report: dict[str, object] = {
        "source": str(args.tex),
        "display_line_limit": args.display_line_limit,
        "display_lines_checked": display_lines_checked,
        "long_display_lines": long_display_lines,
        "unbreakable_tokens": unbreakable_tokens,
        "passed_source_preflight": not long_display_lines and not unbreakable_tokens,
        "compile_boundary": "Official AAAI-27 Overleaf rendering remains required.",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "LAYOUT_LINT_V3.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown(args.out_dir / "LAYOUT_LINT_V3.md", report)
    print(json.dumps(report, indent=2))
    if not report["passed_source_preflight"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
