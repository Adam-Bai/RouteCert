from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    ROOT
    / "metadata"
    / "chbmit_main_window_manifest.csv"
)

OUT_DIR = ROOT / "metadata" / "v2_bridge_audit"


def print_column_profile(df: pd.DataFrame, column: str) -> None:
    series = df[column]

    print("\n" + "=" * 90)
    print(f"COLUMN: {column}")
    print(f"dtype: {series.dtype}")
    print(f"missing: {int(series.isna().sum())} / {len(series)}")
    print(f"unique: {series.nunique(dropna=False)}")

    if series.nunique(dropna=False) <= 30:
        print("\nValue counts:")
        print(
            series.astype("string")
            .fillna("<NA>")
            .value_counts(dropna=False)
            .to_string()
        )


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MANIFEST_PATH)

    print("\n===== V2 BRIDGE MANIFEST SOURCE AUDIT =====")
    print(f"Path: {MANIFEST_PATH}")
    print(f"Rows: {len(df):,}")
    print(f"Columns ({len(df.columns)}):")
    print(df.columns.tolist())

    print("\n===== FIRST 8 ROWS =====")
    print(df.head(8).to_string(index=False))

    candidate_columns = [
        column
        for column in df.columns
        if any(
            token in column.lower()
            for token in [
                "label",
                "status",
                "type",
                "class",
                "exclude",
                "valid",
                "guard",
                "ictal",
                "post",
                "pre",
                "split",
                "selected",
                "train",
                "eval",
                "window",
                "start",
                "end",
            ]
        )
    ]

    print("\n===== CANDIDATE SEMANTIC COLUMNS =====")
    print(candidate_columns)

    for column in candidate_columns:
        print_column_profile(df, column)

    label_candidates = [
        column
        for column in df.columns
        if "label" in column.lower()
    ]

    print("\n===== ROWS WITH NULL LABEL CANDIDATES =====")

    for column in label_candidates:
        null_rows = df[df[column].isna()].copy()

        print("\n" + "-" * 90)
        print(f"Label column: {column}")
        print(f"Null-label rows: {len(null_rows):,}")

        if len(null_rows) == 0:
            continue

        display_columns = [
            c
            for c in [
                "patient",
                "recording",
                "recording_index",
                "split",
                "window_index",
                "window_start_sec",
                "window_end_sec",
                column,
            ]
            if c in null_rows.columns
        ]

        extra_columns = [
            c
            for c in candidate_columns
            if c not in display_columns
        ][:10]

        display_columns += extra_columns

        print(
            null_rows[display_columns]
            .head(30)
            .to_string(index=False)
        )

    print("\n===== PER-PATIENT NULL-LABEL COUNTS =====")

    for column in label_candidates:
        if "patient" in df.columns:
            summary = (
                df.assign(_null=df[column].isna())
                .groupby("patient", as_index=False)["_null"]
                .sum()
            )

            print(f"\nLabel column: {column}")
            print(summary.to_string(index=False))

    df.to_csv(
        OUT_DIR / "source_manifest_snapshot.csv",
        index=False,
    )

    print("\n[OK] Audit complete.")
    print(
        "Paste the terminal output from the sections "
        "'CANDIDATE SEMANTIC COLUMNS' and "
        "'ROWS WITH NULL LABEL CANDIDATES'."
    )


if __name__ == "__main__":
    main()
