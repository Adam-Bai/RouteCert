from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "reports_full" / "finance_routecert_v4_asset_audit"

DATA_SUFFIXES = {".csv", ".parquet", ".npz", ".json"}
PROTECTED_TOKENS = {
    "lockbox",
    "untouched",
    "outer",
    "heldout",
    "held_out",
    "confirmatory",
    "final_test",
}
INVALID_HISTORY_TOKENS = {
    "pre_leakage_fix",
    "before_fix",
    "deprecated",
    "obsolete",
}

FIELD_ALIASES = {
    "L_prev": {
        "l_prev",
        "l_previous",
        "laplacian_prev",
        "operator_prev",
        "relation_operator_prev",
    },
    "L_current": {
        "l_current",
        "l_curr",
        "laplacian_current",
        "operator_current",
        "relation_operator_current",
    },
    "P": {"p", "p_t", "transport", "transport_matrix", "transport_operator"},
    "mu_prev": {
        "mu_prev",
        "mu_previous",
        "evidence_prev",
        "memory_prev",
        "state_prev",
    },
    "Pi": {"pi", "pi_t", "task_metric", "projection_metric"},
    "omega": {"omega", "omega_prior", "evidence_defect"},
    "z": {"z", "z_true", "z_hat", "structural_gradient"},
    "b": {"b", "b_true", "b_hat", "nuisance_gradient"},
    "m": {"m", "m_lower", "curvature_min", "curvature_lower_bound"},
    "epsilon_z": {"epsilon_z", "epsilon_z_total", "z_error_budget"},
    "split": {"split", "analysis_split", "development_role"},
    "horizon": {"horizon", "horizon_days", "horizon_steps", "label_horizon"},
    "confidence": {"confidence", "prediction_confidence", "uncertainty"},
    "reference_risk": {"reference_risk", "baseline_risk", "transported_reference_risk"},
    "future_loss": {"future_loss", "future_risk", "future_failure", "target_loss"},
    "source_time": {"source_time", "date", "trade_date", "timestamp", "asof_date"},
    "maturity_time": {"maturity_time", "label_maturity_date", "available_date"},
    "entity_id": {"entity_id", "stock_id", "symbol", "ticker", "security_id"},
}

SOURCE_PATTERNS = {
    "maturity_guard": re.compile(
        r"matur|available_date|label_maturity|u\s*\+\s*h\s*<=\s*t|u\s*\+\s*h\s*≤\s*t",
        re.IGNORECASE,
    ),
    "shift_or_lag": re.compile(r"\.shift\s*\(|\blag[_\s]*(?:1|5|h)\b|e_?t[_-]?h", re.IGNORECASE),
    "horizon": re.compile(r"horizon|forward[_\s-]*(?:return|loss)|future[_\s-]*(?:loss|risk)", re.IGNORECASE),
    "residual": re.compile(r"residual|prediction[_\s-]*error|forecast[_\s-]*error", re.IGNORECASE),
    "intertwining": re.compile(r"intertwin|routecert|omega|structural_gradient|epsilon_z", re.IGNORECASE),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit legacy finance assets for Theory V4 ROUTECERT admission. "
            "Protected performance files are not opened; non-protected data "
            "files are inspected at schema/key/shape level only."
        )
    )
    parser.add_argument("--finance-root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-source-hits-per-file", type=int, default=40)
    parser.add_argument("--max-npz-schema-mb", type=float, default=256.0)
    parser.add_argument("--max-json-schema-mb", type=float, default=32.0)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def normalize(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value.lower())).strip("_")


def path_has_token(path: Path, tokens: set[str]) -> bool:
    normalized = normalize(str(path))
    return any(token in normalized for token in tokens)


def fields_from_names(names: list[str]) -> dict[str, bool]:
    normalized = {normalize(name) for name in names}
    return {
        field: bool(normalized.intersection(aliases))
        for field, aliases in FIELD_ALIASES.items()
    }


def inspect_csv_schema(path: Path) -> tuple[list[str], dict[str, str]]:
    frame = pd.read_csv(path, nrows=0)
    return list(frame.columns), {str(name): str(dtype) for name, dtype in frame.dtypes.items()}


def inspect_parquet_schema(path: Path) -> tuple[list[str], dict[str, str]]:
    try:
        import pyarrow.parquet as parquet

        schema = parquet.read_schema(path)
        names = list(schema.names)
        return names, {name: str(schema.field(name).type) for name in names}
    except Exception as exc:
        return [], {"schema_error": repr(exc)}


def inspect_npz_schema(path: Path) -> tuple[list[str], dict[str, str], dict[str, list[int]]]:
    with np.load(path, allow_pickle=False) as archive:
        names = list(archive.files)
        dtypes = {name: str(archive[name].dtype) for name in names}
        shapes = {name: list(archive[name].shape) for name in names}
    return names, dtypes, shapes


def inspect_json_keys(path: Path) -> tuple[list[str], dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(payload), {str(key): type(value).__name__ for key, value in payload.items()}
    return [], {"root_type": type(payload).__name__}


def source_hits(finance_root: Path, maximum: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(finance_root.rglob("*.py")):
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        count = 0
        for line_number, line in enumerate(lines, start=1):
            categories = [name for name, pattern in SOURCE_PATTERNS.items() if pattern.search(line)]
            if not categories:
                continue
            rows.append(
                {
                    "file": str(path),
                    "line": line_number,
                    "categories": "|".join(categories),
                    "text": line.strip()[:500],
                }
            )
            count += 1
            if count >= maximum:
                break
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    finance_root = resolve(args.finance_root)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if not finance_root.exists():
        raise FileNotFoundError(finance_root)
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(
            f"Finance V4 audit output already exists: {out_dir}, {temporary}"
        )

    inventory_rows: list[dict[str, Any]] = []
    protected_skipped = 0
    inspected = 0
    for path in sorted(finance_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in DATA_SUFFIXES:
            continue
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        protected = path_has_token(path, PROTECTED_TOKENS)
        invalid_history = path_has_token(path, INVALID_HISTORY_TOKENS)
        names: list[str] = []
        schema: dict[str, str] = {}
        shapes: dict[str, list[int]] = {}
        error = ""
        inspection = "filename_only_protected"
        if protected:
            protected_skipped += 1
        else:
            try:
                if path.suffix.lower() == ".csv":
                    names, schema = inspect_csv_schema(path)
                elif path.suffix.lower() == ".parquet":
                    names, schema = inspect_parquet_schema(path)
                elif path.suffix.lower() == ".npz":
                    if path.stat().st_size > args.max_npz_schema_mb * 1024**2:
                        inspection = "filename_only_npz_size_guard"
                    else:
                        names, schema, shapes = inspect_npz_schema(path)
                else:
                    if path.stat().st_size > args.max_json_schema_mb * 1024**2:
                        inspection = "filename_only_json_size_guard"
                    else:
                        names, schema = inspect_json_keys(path)
                if not inspection.startswith("filename_only"):
                    inspection = "schema_only"
                    inspected += 1
            except Exception as exc:
                error = repr(exc)
                inspection = "schema_error"
        fields = fields_from_names(names)
        exact_tensor_fields = {
            field: fields[field] for field in ("L_prev", "L_current", "P", "mu_prev")
        }
        complete_tensor_names = all(exact_tensor_fields.values())
        matrix_shapes = 0
        if path.suffix.lower() == ".npz":
            for key, shape in shapes.items():
                if normalize(key) in set().union(
                    FIELD_ALIASES["L_prev"],
                    FIELD_ALIASES["L_current"],
                    FIELD_ALIASES["P"],
                ) and len(shape) >= 2:
                    matrix_shapes += 1
        matrix_capable = complete_tensor_names and (
            path.suffix.lower() == ".npz" and matrix_shapes >= 3
        )
        row: dict[str, Any] = {
            "path": str(path),
            "suffix": path.suffix.lower(),
            "bytes": path.stat().st_size,
            "protected_by_name": protected,
            "invalid_pre_fix_history": invalid_history,
            "inspection": inspection,
            "schema_error": error,
            "field_count": int(sum(fields.values())),
            "complete_L_P_mu_names": complete_tensor_names,
            "matrix_capable_exact_contract": matrix_capable,
            "schema_names": "|".join(names),
            "schema_types": json.dumps(schema, sort_keys=True),
            "npz_shapes": json.dumps(shapes, sort_keys=True),
        }
        row.update({f"has_{field}": value for field, value in fields.items()})
        inventory_rows.append(row)
    inventory = pd.DataFrame(inventory_rows)
    if inventory.empty:
        raise RuntimeError("No finance data artifacts were found")

    safe = inventory.loc[
        (~inventory["protected_by_name"])
        & (~inventory["invalid_pre_fix_history"])
        & (inventory["inspection"] == "schema_only")
    ].copy()
    safe = safe.sort_values(
        ["matrix_capable_exact_contract", "field_count", "bytes"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    timing_hits = source_hits(finance_root, args.max_source_hits_per_file)
    maturity_hits = (
        int(timing_hits["categories"].str.contains("maturity_guard").sum())
        if not timing_hits.empty
        else 0
    )
    lag_hits = (
        int(timing_hits["categories"].str.contains("shift_or_lag").sum())
        if not timing_hits.empty
        else 0
    )
    exact_candidates = safe.loc[safe["matrix_capable_exact_contract"]]
    complete_name_candidates = safe.loc[safe["complete_L_P_mu_names"]]

    if len(exact_candidates) > 0 and maturity_hits > 0:
        decision = "CONDITIONAL_GO_EXACT_CONTRACT_REQUIRES_ROW_LEVEL_MATURITY_PROOF"
    elif len(exact_candidates) > 0:
        decision = "NO_GO_MATURITY_GUARD_NOT_ESTABLISHED"
    else:
        decision = "NO_GO_LEGACY_PROXY_ONLY_REBUILD_FINANCE_V4_CONTRACT"

    required_contract = pd.DataFrame(
        [
            {
                "field": field,
                "required": True,
                "reason": reason,
            }
            for field, reason in (
                ("source_time", "as-of timing and chronological split"),
                ("maturity_time", "prove label/residual availability at certificate time"),
                ("entity_id", "stable security identity or explicit rectangular transport"),
                ("L_prev", "actual previous model propagation operator"),
                ("L_current", "actual current model propagation operator"),
                ("P", "independently specified legal transport"),
                ("mu_prev", "actual model evidence state before the update"),
                ("Pi", "task geometry used by the posterior"),
                ("omega", "evidence-level incompatibility"),
                ("z", "task-projected structural gradient"),
                ("b", "nuisance gradient or calibrated upper budget"),
                ("m", "curvature lower bound"),
                ("epsilon_z", "operator/state/transport estimation error budget"),
                ("reference_risk", "separate reference risk from displacement"),
                ("future_loss", "absolute fixed-inference future risk, not best action"),
                ("confidence", "native model uncertainty baseline"),
                ("split", "train/validation/calibration/fresh lockbox separation"),
                ("horizon", "maturity-safe fixed horizon"),
            )
        ]
    )

    temporary.mkdir(parents=True, exist_ok=False)
    inventory.to_csv(temporary / "finance_asset_inventory.csv", index=False)
    safe.head(100).to_csv(temporary / "top_safe_candidates.csv", index=False)
    timing_hits.to_csv(temporary / "source_timing_and_routecert_hits.csv", index=False)
    required_contract.to_csv(temporary / "required_finance_v4_contract.csv", index=False)

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "schema/key/shape and source-timing audit only; protected performance "
            "files were not opened and no new lockbox was read"
        ),
        "finance_root": str(finance_root),
        "decision": decision,
        "files_found": len(inventory),
        "safe_schema_files_inspected": inspected,
        "protected_files_skipped": protected_skipped,
        "safe_complete_name_candidates": len(complete_name_candidates),
        "safe_matrix_capable_exact_contracts": len(exact_candidates),
        "source_maturity_guard_hits": maturity_hits,
        "source_shift_or_lag_hits": lag_hits,
        "legacy_asset_status": (
            "Existing finance selector/deployment/bridge results may be retained "
            "as historical or boundary evidence, but cannot be promoted to a "
            "Theory V4 ROUTECERT result without an exact mechanism contract and "
            "row-level maturity proof."
        ),
        "next_stage": (
            "Build a maturity-safe development contract using matured residuals "
            "e_{t-h}, actual model operators/states, absolute fixed-inference "
            "future loss, and an untouched chronological lockbox."
        ),
    }
    with (temporary / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    status_lines = [
        "# Finance ROUTECERT V4 asset and maturity audit",
        "",
        f"Audited at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Data artifacts found: {len(inventory)}",
        f"- Safe schema/key/shape inspections: {inspected}",
        f"- Protected files not opened: {protected_skipped}",
        f"- Complete L_prev/L_current/P/mu_prev name candidates: {len(complete_name_candidates)}",
        f"- Matrix-capable exact contracts: {len(exact_candidates)}",
        f"- Source maturity-guard hits: {maturity_hits}",
        "",
        "Existing finance outputs are not discarded. They remain legacy stress, selector, and boundary evidence. They are excluded from the frozen V4 claim matrix until an exact model-internal operator/state contract and row-level maturity proof are established.",
        "",
        "The primary finance endpoint must be absolute future failure or tail risk of a fixed inference rule. Action direction and best-trade selection remain separate utility questions.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    manifest_rows = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest_rows.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(
        temporary / "output_sha256.csv", index=False
    )
    os.replace(temporary, out_dir)
    print((out_dir / "FROZEN_STATUS.md").read_text(encoding="utf-8"))
    print("\nTOP SAFE CANDIDATES\n")
    print(
        safe.head(20)[
            [
                "path",
                "suffix",
                "field_count",
                "complete_L_P_mu_names",
                "matrix_capable_exact_contract",
            ]
        ].to_string(index=False)
    )
    print("\nOutput:", out_dir)


if __name__ == "__main__":
    main()
