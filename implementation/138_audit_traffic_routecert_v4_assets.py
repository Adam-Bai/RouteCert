from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


BBY_ROOT = Path.home() / "anonymous_workspace" / "bby"
DEFAULT_OUT = (
    BBY_ROOT
    / "tqr3_eeg"
    / "results"
    / "traffic_routecert_v4_asset_audit"
)

SEARCH_ROOTS = (
    BBY_ROOT / "tqr3_eeg" / "results" / "realworld_metr_la",
    BBY_ROOT / "tqr3_eeg" / "implementation",
    BBY_ROOT / "pewm-finance" / "reports_full",
    BBY_ROOT / "pewm-finance" / "implementation",
    BBY_ROOT / "tqr3h-paper" / "results" / "paper_evidence" / "traffic",
    BBY_ROOT / "tqr3h-paper" / "src" / "traffic",
    BBY_ROOT / "tqr3h-paper" / "src" / "natural_traffic",
)

DATA_SUFFIXES = {".csv", ".json", ".npz", ".parquet"}
SOURCE_SUFFIXES = {".py"}
NAME_TOKENS = (
    "traffic",
    "metr",
    "intertwining",
    "routecert",
    "certificate",
    "exact",
    "semireal",
    "semi_real",
    "b21",
    "b22",
    "episode",
)

# Any path with these tokens is inventory-only. Its contents are never opened.
PROTECTED_TOKENS = (
    "lockbox",
    "test",
    "heldout",
    "held_out",
    "outer",
    "untouched",
    "222_anchors",
    "untouched_anchors",
    "fresh",
    "confirmatory",
)

# Field families required to build the Theory V4 certificate. Aliases are
# intentionally broad because this stage is schema discovery, not computation.
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "split": ("split", "partition", "development_role", "analysis_split"),
    "episode_id": ("episode_id", "episode", "anchor_index", "tensor_index"),
    "horizon": ("horizon", "horizon_steps", "horizon_windows", "forecast_horizon"),
    "L_prev": ("l_prev", "l_previous", "laplacian_prev", "operator_prev"),
    "L_current": ("l_curr", "l_current", "laplacian_current", "operator_current"),
    "P": ("p_true", "p_t", "transport", "transport_matrix"),
    "mu_prev": ("mu_prev", "mu_previous", "m_prev", "state_prev"),
    "mu_reference": ("mu_transport", "mu_transported", "mu_reference", "bar_mu"),
    "mu_star": ("mu_star", "mu_current_star", "posterior_star", "posterior_mode"),
    "omega": ("omega_prior", "omega_minus", "evidence_defect", "omega"),
    "Pi": ("pi", "pi_t", "task_geometry"),
    "nu": ("nu", "nu_t", "structural_gradient_scale"),
    "z": ("z_true", "z_hat", "z_norm", "structural_gradient"),
    "b": ("b_true", "b_hat", "b_norm", "nuisance_gradient"),
    "m": ("curvature_min", "m_t", "m_lower", "curvature_lower"),
    "M": ("curvature_max", "big_m", "smoothness_upper"),
    "epsilon_z": ("epsilon_z", "z_error_budget", "epsilon_z_hp"),
    "confidence": ("confidence", "historical_confidence", "prediction_confidence"),
    "reference_risk": ("reference_risk", "retrieve_loss", "loss_retrieve"),
    "future_loss": ("future_loss", "future_failure", "target_loss", "oracle_loss"),
    "rollout_constant": ("l_rollout", "l_r_h", "rollout_lipschitz"),
    "loss_constant": ("l_loss", "loss_lipschitz"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inventory traffic ROUTECERT assets without reading any protected "
            "test, held-out, outer, untouched, anchor, confirmatory, or lockbox file."
        )
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-files", type=int, default=5000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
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


def configure_logging(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("traffic_routecert_asset_audit")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(out_dir / "audit.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def protected_reason(path: Path) -> str | None:
    normalized_parts = [normalize_name(part) for part in path.parts]
    normalized_name = normalize_name(path.name)
    for token in PROTECTED_TOKENS:
        normalized_token = normalize_name(token)
        if any(normalized_token in part for part in normalized_parts):
            return token
        if normalized_token in normalized_name:
            return token
    return None


def relevant_name(path: Path) -> bool:
    normalized = normalize_name(str(path))
    return any(normalize_name(token) in normalized for token in NAME_TOKENS)


def discover_files(max_files: int) -> list[Path]:
    files: list[Path] = []
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix not in DATA_SUFFIXES | SOURCE_SUFFIXES:
                continue
            if suffix in SOURCE_SUFFIXES or relevant_name(path):
                files.append(path.resolve())
                if len(files) >= max_files:
                    return sorted(set(files))
    return sorted(set(files))


def csv_columns(path: Path) -> tuple[list[str], str | None]:
    try:
        frame = pd.read_csv(path, nrows=0)
        return [str(column) for column in frame.columns], None
    except Exception as exc:  # schema audit must continue across damaged legacy files
        return [], repr(exc)


def parquet_columns(path: Path) -> tuple[list[str], str | None]:
    try:
        import pyarrow.parquet as parquet

        schema = parquet.ParquetFile(path).schema_arrow
        return [str(name) for name in schema.names], None
    except Exception as exc:
        return [], repr(exc)


def json_schema(path: Path) -> tuple[list[str], str, str | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return [str(key) for key in payload.keys()], "object", None
        if isinstance(payload, list):
            keys: set[str] = set()
            for item in payload[:10]:
                if isinstance(item, dict):
                    keys.update(str(key) for key in item.keys())
            return sorted(keys), "list", None
        return [], type(payload).__name__, None
    except Exception as exc:
        return [], "error", repr(exc)


def npz_schema(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    try:
        rows = []
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                array = archive[key]
                rows.append(
                    {
                        "key": str(key),
                        "shape": "x".join(str(value) for value in array.shape),
                        "dtype": str(array.dtype),
                        "ndim": int(array.ndim),
                    }
                )
        return rows, None
    except Exception as exc:
        return [], repr(exc)


def python_schema(path: Path) -> tuple[list[str], list[str], str | None]:
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        functions = sorted(
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        )
        string_literals = sorted(
            {
                node.value
                for node in ast.walk(tree)
                if isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and len(node.value) <= 100
            }
        )
        return functions, string_literals, None
    except Exception as exc:
        return [], [], repr(exc)


def aliases_present(names: Iterable[str]) -> dict[str, list[str]]:
    normalized_to_original: dict[str, list[str]] = {}
    for name in names:
        normalized_to_original.setdefault(normalize_name(str(name)), []).append(str(name))
    output: dict[str, list[str]] = {}
    for family, aliases in FIELD_ALIASES.items():
        matches: list[str] = []
        normalized_aliases = [normalize_name(alias) for alias in aliases]
        for normalized_name_value, originals in normalized_to_original.items():
            if any(
                alias == normalized_name_value
                or alias in normalized_name_value
                or normalized_name_value in alias
                for alias in normalized_aliases
            ):
                matches.extend(originals)
        output[family] = sorted(set(matches))
    return output


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out_dir)
    reason = protected_reason(out_dir)
    if reason is not None:
        raise RuntimeError(f"Output path itself is protected ({reason}): {out_dir}")
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {out_dir}; use --overwrite")
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(temporary)

    files = discover_files(args.max_files)
    logger.info("Discovered %d relevant data/source files", len(files))
    inventory_rows: list[dict[str, Any]] = []
    schema_rows: list[dict[str, Any]] = []
    npz_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    field_rows: list[dict[str, Any]] = []

    for number, path in enumerate(files, start=1):
        protection = protected_reason(path)
        safe_to_open = protection is None
        stat = path.stat()
        inventory_rows.append(
            {
                "path": str(path),
                "suffix": path.suffix.lower(),
                "bytes": int(stat.st_size),
                "modified_utc": datetime.fromtimestamp(
                    stat.st_mtime, timezone.utc
                ).isoformat(),
                "safe_to_open": safe_to_open,
                "protected_reason": protection,
                "content_opened": False,
            }
        )
        if not safe_to_open:
            continue

        suffix = path.suffix.lower()
        names: list[str] = []
        error: str | None = None
        schema_kind = suffix.lstrip(".")
        if suffix == ".csv":
            names, error = csv_columns(path)
        elif suffix == ".parquet":
            names, error = parquet_columns(path)
        elif suffix == ".json":
            names, schema_kind, error = json_schema(path)
        elif suffix == ".npz":
            entries, error = npz_schema(path)
            names = [entry["key"] for entry in entries]
            for entry in entries:
                npz_rows.append({"path": str(path), **entry})
        elif suffix == ".py":
            functions, literals, error = python_schema(path)
            names = functions + literals
            source_rows.append(
                {
                    "path": str(path),
                    "functions": "|".join(functions),
                    "matched_literals": "|".join(
                        literal
                        for literal in literals
                        if any(
                            normalize_name(alias) in normalize_name(literal)
                            for aliases in FIELD_ALIASES.values()
                            for alias in aliases
                        )
                    ),
                    "parse_error": error,
                }
            )

        for name in names:
            schema_rows.append(
                {
                    "path": str(path),
                    "schema_kind": schema_kind,
                    "name": name,
                    "schema_error": error,
                }
            )
        matches = aliases_present(names)
        field_row: dict[str, Any] = {
            "path": str(path),
            "parent": str(path.parent),
            "suffix": suffix,
            "schema_names": len(names),
            "schema_error": error,
        }
        score = 0
        for family in FIELD_ALIASES:
            present = bool(matches[family])
            field_row[f"has_{family}"] = present
            field_row[f"match_{family}"] = "|".join(matches[family])
            score += int(present)
        field_row["field_coverage_score"] = score
        field_rows.append(field_row)
        inventory_rows[-1]["content_opened"] = True
        if number % 250 == 0:
            logger.info("Inspected %d/%d file paths", number, len(files))

    inventory = pd.DataFrame(
        inventory_rows,
        columns=[
            "path",
            "suffix",
            "bytes",
            "modified_utc",
            "safe_to_open",
            "protected_reason",
            "content_opened",
        ],
    )
    schemas = pd.DataFrame(schema_rows)
    npz_frame = pd.DataFrame(npz_rows)
    sources = pd.DataFrame(source_rows)
    fields = pd.DataFrame(field_rows)
    inventory.to_csv(temporary / "candidate_file_inventory.csv", index=False)
    schemas.to_csv(temporary / "schema_name_inventory.csv", index=False)
    npz_frame.to_csv(temporary / "npz_tensor_inventory.csv", index=False)
    sources.to_csv(temporary / "source_script_inventory.csv", index=False)
    fields.to_csv(temporary / "traffic_routecert_field_matrix.csv", index=False)

    directory_rows: list[dict[str, Any]] = []
    if not fields.empty:
        data_fields = fields.loc[fields["suffix"].isin(DATA_SUFFIXES)].copy()
        for parent, group in data_fields.groupby("parent", sort=True):
            row: dict[str, Any] = {
                "directory": str(parent),
                "safe_data_files": int(len(group)),
            }
            score = 0
            for family in FIELD_ALIASES:
                present = bool(group[f"has_{family}"].astype(bool).any())
                matches = sorted(
                    {
                        match
                        for value in group[f"match_{family}"].fillna("").astype(str)
                        for match in value.split("|")
                        if match
                    }
                )
                row[f"has_{family}"] = present
                row[f"match_{family}"] = "|".join(matches)
                score += int(present)
            row["field_coverage_score"] = score
            directory_rows.append(row)
    directory_matrix = pd.DataFrame(directory_rows)
    directory_matrix.to_csv(
        temporary / "traffic_routecert_directory_matrix.csv", index=False
    )

    protected = inventory.loc[~inventory["safe_to_open"].astype(bool)].copy()
    protected.to_csv(temporary / "protected_path_inventory_unopened.csv", index=False)
    safe_inventory = inventory.loc[inventory["safe_to_open"].astype(bool)].copy()
    safe_inventory.to_csv(temporary / "safe_path_inventory.csv", index=False)

    if directory_matrix.empty:
        recommendation: dict[str, Any] = {
            "status": "NO_SAFE_SCHEMA_CANDIDATE",
            "recommended_path": None,
        }
    else:
        ranked_directories = directory_matrix.sort_values(
            ["field_coverage_score", "safe_data_files", "directory"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
        top = ranked_directories.iloc[0]
        files_in_top = fields.loc[
            fields["parent"].eq(str(top["directory"]))
            & fields["suffix"].isin(DATA_SUFFIXES)
        ].sort_values(
            ["field_coverage_score", "schema_names", "path"],
            ascending=[False, False, True],
        )
        top_file = None if files_in_top.empty else str(files_in_top.iloc[0]["path"])
        recommendation = {
            "status": "SAFE_SCHEMA_CANDIDATE_FOUND",
            "recommended_path": str(top["directory"]),
            "recommended_top_file": top_file,
            "field_coverage_score": int(top["field_coverage_score"]),
            "safe_data_files": int(top["safe_data_files"]),
            "present_families": [
                family
                for family in FIELD_ALIASES
                if bool(top[f"has_{family}"])
            ],
            "missing_families": [
                family
                for family in FIELD_ALIASES
                if not bool(top[f"has_{family}"])
            ],
            "next_gate": (
                "Use only development/calibration partitions from this candidate. "
                "Do not open any path listed in protected_path_inventory_unopened.csv."
            ),
        }
        ranked_directories.head(50).to_csv(
            temporary / "top_50_schema_candidates.csv", index=False
        )
    write_json(temporary / "recommended_source.json", recommendation)

    summary = {
        "created_utc": utc_now(),
        "scope": "traffic ROUTECERT asset schema audit",
        "search_roots": [str(path) for path in SEARCH_ROOTS],
        "files_discovered": int(len(inventory)),
        "safe_files_opened_for_schema_only": int(
            inventory["content_opened"].astype(bool).sum()
        ),
        "protected_files_inventory_only": int(len(protected)),
        "protected_file_contents_opened": 0,
        "field_matrix_rows": int(len(fields)),
        "directory_matrix_rows": int(len(directory_matrix)),
        "recommendation": recommendation,
        "boundary": (
            "Protected paths were identified from names only and never opened. "
            "CSV files were read with nrows=0; NPZ arrays were opened only for "
            "keys/shapes/dtypes; no performance computation was performed."
        ),
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            "search_roots": [str(path) for path in SEARCH_ROOTS],
            "name_tokens": list(NAME_TOKENS),
            "protected_tokens": list(PROTECTED_TOKENS),
            "field_aliases": FIELD_ALIASES,
            "max_files": args.max_files,
        },
    )
    status_lines = [
        "# Traffic ROUTECERT V4 asset audit",
        "",
        f"Frozen at: {summary['created_utc']}",
        "",
        f"- Files discovered: {summary['files_discovered']}",
        (
            "- Safe files opened for schema only: "
            f"{summary['safe_files_opened_for_schema_only']}"
        ),
        (
            "- Protected files inventoried but unopened: "
            f"{summary['protected_files_inventory_only']}"
        ),
        "- Protected file contents opened: 0",
        f"- Recommendation status: {recommendation['status']}",
        f"- Recommended source: {recommendation.get('recommended_path')}",
        "",
        "This is a read-only schema audit. It does not authorize opening a fresh ",
        "lockbox or computing any protected performance result.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    output_manifest = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            output_manifest.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(output_manifest).to_csv(
        temporary / "output_sha256.csv", index=False
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
