from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_ROOT = (
    ROOT
    / "checkpoints"
    / "shared_rr_v4_pooled_event_matched"
)

RESULT_ROOT = (
    ROOT
    / "results"
    / "shared_rr_v4_pooled_event_matched"
)

OUT_DIR = (
    ROOT
    / "results"
    / "forensic_audit_v4"
    / "training_artifact_audit"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


def fmt_time(path: Path) -> str:
    try:
        return datetime.fromtimestamp(
            path.stat().st_mtime
        ).isoformat(timespec="seconds")
    except OSError:
        return "UNKNOWN"


def read_text_preview(path: Path, n_lines: int = 30) -> str:
    try:
        lines = path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()

        return "\n".join(lines[:n_lines])
    except Exception as exc:
        return f"[READ FAILED] {exc}"


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "checkpoint_path": str(path),
        "filename": path.name,
        "modified_at": fmt_time(path),
        "size_mb": round(path.stat().st_size / 1024**2, 3),
    }

    try:
        obj = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if not isinstance(obj, dict):
            row["load_status"] = (
                f"loaded_non_dict:{type(obj).__name__}"
            )
            return row

        row["load_status"] = "OK"
        row["checkpoint_keys"] = "|".join(
            sorted(map(str, obj.keys()))
        )

        candidate_keys = [
            "epoch",
            "best_epoch",
            "global_step",
            "seed",
            "hidden_dim",
            "dropout",
            "best_val_score",
            "best_val_auprc",
            "selection_score",
            "selection_metric",
            "train_loss",
            "val_loss",
        ]

        for key in candidate_keys:
            if key in obj:
                value = obj[key]

                if isinstance(value, (int, float, str, bool)):
                    row[key] = value
                else:
                    row[key] = f"<{type(value).__name__}>"

        if "patient_normalizers" in obj:
            normalizers = obj["patient_normalizers"]

            if isinstance(normalizers, dict):
                row["normalizer_patients"] = "|".join(
                    sorted(map(str, normalizers.keys()))
                )

        if "model_state_dict" in obj:
            state_dict = obj["model_state_dict"]

            if isinstance(state_dict, dict):
                row["n_model_tensors"] = len(state_dict)

    except Exception as exc:
        row["load_status"] = f"FAILED: {type(exc).__name__}: {exc}"

    return row


def inspect_tabular_file(path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "path": str(path),
        "filename": path.name,
        "modified_at": fmt_time(path),
        "size_kb": round(path.stat().st_size / 1024, 2),
    }

    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        elif path.suffix.lower() == ".json":
            payload = json.loads(
                path.read_text(encoding="utf-8")
            )

            row["json_type"] = type(payload).__name__

            if isinstance(payload, dict):
                row["json_keys"] = "|".join(
                    sorted(map(str, payload.keys()))
                )

            return row
        else:
            row["status"] = "SKIPPED_NON_TABULAR"
            return row

        row["status"] = "OK"
        row["n_rows"] = len(df)
        row["n_columns"] = len(df.columns)
        row["columns"] = "|".join(map(str, df.columns))

        epoch_columns = [
            c for c in df.columns
            if str(c).lower() in {
                "epoch",
                "epochs",
                "train_epoch",
                "selected_epoch",
                "best_epoch",
            }
        ]

        if epoch_columns:
            col = epoch_columns[0]
            numeric = pd.to_numeric(
                df[col],
                errors="coerce",
            )

            row["epoch_column"] = col
            row["epoch_min"] = (
                float(numeric.min())
                if numeric.notna().any()
                else None
            )
            row["epoch_max"] = (
                float(numeric.max())
                if numeric.notna().any()
                else None
            )
            row["epoch_n_unique"] = int(
                numeric.dropna().nunique()
            )

        score_candidates = [
            c for c in df.columns
            if any(
                token in str(c).lower()
                for token in [
                    "auprc",
                    "auroc",
                    "loss",
                    "selection",
                    "metric",
                ]
            )
        ]

        row["score_columns"] = "|".join(
            map(str, score_candidates[:20])
        )

    except Exception as exc:
        row["status"] = f"FAILED: {type(exc).__name__}: {exc}"

    return row


def main() -> None:
    print("\n===== V4 TRAINING ARTIFACT FORENSIC AUDIT =====")
    print(f"Checkpoint root: {CHECKPOINT_ROOT}")
    print(f"Result root:     {RESULT_ROOT}")

    checkpoint_files = []

    if CHECKPOINT_ROOT.exists():
        checkpoint_files = sorted(
            [
                p for p in CHECKPOINT_ROOT.rglob("*")
                if p.is_file()
                and p.suffix.lower() in {
                    ".pt",
                    ".pth",
                    ".ckpt",
                    ".bin",
                }
            ]
        )

    print(f"\nCheckpoint files found: {len(checkpoint_files)}")

    checkpoint_rows = [
        inspect_checkpoint(path)
        for path in checkpoint_files
    ]

    checkpoint_df = pd.DataFrame(checkpoint_rows)

    if len(checkpoint_df):
        display_columns = [
            c for c in [
                "filename",
                "modified_at",
                "size_mb",
                "epoch",
                "best_epoch",
                "global_step",
                "seed",
                "best_val_score",
                "best_val_auprc",
                "selection_score",
                "selection_metric",
                "hidden_dim",
                "dropout",
                "load_status",
            ]
            if c in checkpoint_df.columns
        ]

        print("\n===== CHECKPOINT SUMMARY =====")
        print(
            checkpoint_df[
                display_columns
            ].to_string(index=False)
        )

        checkpoint_df.to_csv(
            OUT_DIR / "checkpoint_inventory.csv",
            index=False,
        )
    else:
        print("[WARNING] No checkpoints found.")

    artifact_files = []

    for root in [CHECKPOINT_ROOT, RESULT_ROOT]:
        if root.exists():
            artifact_files.extend(
                [
                    p for p in root.rglob("*")
                    if p.is_file()
                    and p.suffix.lower() in {
                        ".csv",
                        ".json",
                    }
                ]
            )

    artifact_files = sorted(set(artifact_files))

    print(f"\nCSV/JSON artifacts found: {len(artifact_files)}")

    artifact_rows = [
        inspect_tabular_file(path)
        for path in artifact_files
    ]

    artifact_df = pd.DataFrame(artifact_rows)

    if len(artifact_df):
        display_columns = [
            c for c in [
                "filename",
                "modified_at",
                "n_rows",
                "epoch_column",
                "epoch_min",
                "epoch_max",
                "epoch_n_unique",
                "score_columns",
                "status",
                "json_keys",
            ]
            if c in artifact_df.columns
        ]

        print("\n===== CSV / JSON ARTIFACT SUMMARY =====")
        print(
            artifact_df[
                display_columns
            ].to_string(index=False)
        )

        artifact_df.to_csv(
            OUT_DIR / "artifact_inventory.csv",
            index=False,
        )

    suspicious = []

    for row in checkpoint_rows:
        filename = str(row.get("filename", ""))
        epoch = row.get("epoch", None)
        best_epoch = row.get("best_epoch", None)

        if "best" in filename.lower():
            suspicious.append(
                {
                    "checkpoint": filename,
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "interpretation": (
                        "Inspect whether this is a smoke-run "
                        "or final selected checkpoint."
                    ),
                }
            )

    suspicious_df = pd.DataFrame(suspicious)

    if len(suspicious_df):
        print("\n===== BEST-CHECKPOINT FLAGS =====")
        print(suspicious_df.to_string(index=False))

        suspicious_df.to_csv(
            OUT_DIR / "best_checkpoint_flags.csv",
            index=False,
        )

    script_path = (
        ROOT
        / "implementation"
        / "34_train_shared_rr_v4_pooled_event_matched.py"
    )

    print("\n===== TRAINING SCRIPT PREVIEW =====")

    if script_path.exists():
        preview = read_text_preview(script_path, n_lines=260)

        key_lines = []

        for line_no, line in enumerate(
            preview.splitlines(),
            start=1,
        ):
            lower = line.lower()

            if any(
                term in lower
                for term in [
                    "num_epochs",
                    "epochs",
                    "checkpoint",
                    "best",
                    "selection",
                    "early",
                    "seed",
                    "save",
                ]
            ):
                key_lines.append(f"{line_no:04d}: {line}")

        print("\n".join(key_lines[:100]))

        (OUT_DIR / "train_script_preview.txt").write_text(
            preview + "\n",
            encoding="utf-8",
        )

    else:
        print(f"[MISSING] {script_path}")

    print(f"\n[OK] Saved audit files to: {OUT_DIR}")


if __name__ == "__main__":
    main()
