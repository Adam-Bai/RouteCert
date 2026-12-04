from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "packages"
FIXED_TIME = (2026, 7, 23, 0, 0, 0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def admissible(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if not path.is_file():
        return False
    if path.name == ".DS_Store":
        return False
    if relative.parts and relative.parts[0] == "packages":
        return False
    if path.name == "SOURCE_MANIFEST.sha256":
        return False
    if path.suffix in {".pyc", ".zip"}:
        return False
    if "__pycache__" in relative.parts:
        return False
    return True


def write_source_manifest(files: list[Path]) -> Path:
    path = ROOT / "SOURCE_MANIFEST.sha256"
    lines = [f"{sha256(item)}  {item.relative_to(ROOT).as_posix()}" for item in files]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_zip(path: Path, files: list[Path]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for source in sorted(files, key=lambda item: item.relative_to(ROOT).as_posix()):
            relative = source.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(relative, FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, source.read_bytes())


def write_sidecar(path: Path) -> Path:
    sidecar = path.with_name(path.name + ".sha256")
    sidecar.write_text(f"{sha256(path)}  {path.name}\n", encoding="utf-8")
    return sidecar


def main() -> None:
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    source_files = sorted(
        (path for path in ROOT.rglob("*") if admissible(path)),
        key=lambda item: item.relative_to(ROOT).as_posix(),
    )
    source_manifest = write_source_manifest(source_files)

    overleaf_relative = [
        "routecert_aaai27_submission_v3.tex",
        "aaai2027.bib",
        "aaai2027.bst",
        "aaai2027.sty",
        "ReproducibilityChecklist.tex",
        "README.md",
        "SUBMISSION_READINESS_V3.md",
        "prompts/routecert_algorithm_figure_prompt_v3.md",
        "figures/routecert_algorithm_main_v3.pdf",
        "figures/routecert_exact_falsification_panels_v2.pdf",
        "figures/routecert_evidence_ladder_v3.pdf",
        "figures/figure3_traffic_source.csv",
        "figures/figure3_pems_lockbox_source.csv",
        "figures/figure3_v3_manifest.json",
        "supplement/routecert_theory_v11_supplement.tex",
        "REPRODUCIBILITY_CHECKLIST_DRAFT_V3.md",
        "SOURCE_MANIFEST.sha256",
    ]
    overleaf_files = [ROOT / relative for relative in overleaf_relative]
    missing = [str(path.relative_to(ROOT)) for path in overleaf_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Overleaf assets: {missing}")

    overleaf_archive = PACKAGE_DIR / "routecert_aaai27_v3_overleaf_source.zip"
    full_archive = PACKAGE_DIR / "routecert_aaai27_v3_full_audit_package.zip"
    write_zip(overleaf_archive, overleaf_files)
    write_zip(full_archive, source_files + [source_manifest])
    overleaf_sidecar = write_sidecar(overleaf_archive)
    full_sidecar = write_sidecar(full_archive)

    report = {
        "status": "BUILT_REVIEWER_CLOSURE_PENDING_UBUNTU_AND_OVERLEAF",
        "blockers": [
            "original Ubuntu lockbox evidence bundle",
            "Ubuntu operational nonvacuity and latency audit from script 207",
            "official Overleaf compile and seven-page visual QA",
        ],
        "overleaf": {
            "path": overleaf_archive.relative_to(ROOT).as_posix(),
            "sha256": sha256(overleaf_archive),
            "sha256_sidecar": overleaf_sidecar.relative_to(ROOT).as_posix(),
            "files": len(overleaf_files),
        },
        "full_audit": {
            "path": full_archive.relative_to(ROOT).as_posix(),
            "sha256": sha256(full_archive),
            "sha256_sidecar": full_sidecar.relative_to(ROOT).as_posix(),
            "files": len(source_files) + 1,
        },
        "source_manifest": {
            "path": source_manifest.relative_to(ROOT).as_posix(),
            "sha256": sha256(source_manifest),
            "entries": len(source_files),
        },
    }
    (PACKAGE_DIR / "PACKAGE_MANIFEST.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
