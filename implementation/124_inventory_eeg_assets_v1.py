from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_ROOT = (
    Path(__file__).resolve().parents[1]
)

DEFAULT_OUT = (
    DEFAULT_ROOT
    / "results"
    / "eeg_asset_inventory_v1"
)

KEYWORDS = [
    "eeg",
    "seed",
    "deap",
    "dreamer",
    "emotion",
    "subject",
    "session",
    "trial",
    "channel",
    "electrode",
    "connectivity",
    "adjacency",
    "graph",
    "laplacian",
    "feature",
    "prob",
    "prediction",
    "split",
    "checkpoint",
]

EXTENSIONS = {
    ".npy",
    ".npz",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".mat",
    ".h5",
    ".hdf5",
    ".parquet",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".ckpt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
    )

    parser.add_argument(
        "--max-files",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def keyword_score(path: Path) -> int:
    text = str(path).lower()

    return sum(
        keyword in text
        for keyword in KEYWORDS
    )


def human_size(size: int) -> str:
    units = [
        "B",
        "KB",
        "MB",
        "GB",
        "TB",
    ]

    value = float(size)

    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"

        value /= 1024.0

    return f"{size} B"


def inspect_npy(path: Path) -> dict[str, Any]:
    array = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )

    return {
        "shape": list(
            array.shape
        ),
        "dtype": str(
            array.dtype
        ),
        "ndim": int(
            array.ndim
        ),
    }


def inspect_npz(path: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "keys": [],
        "arrays": {},
    }

    with np.load(
        path,
        allow_pickle=True,
    ) as archive:
        payload["keys"] = list(
            archive.files
        )

        for key in archive.files[:100]:
            try:
                array = archive[key]

                payload["arrays"][key] = {
                    "shape": list(
                        array.shape
                    ),
                    "dtype": str(
                        array.dtype
                    ),
                    "ndim": int(
                        array.ndim
                    ),
                }

            except Exception as exc:
                payload["arrays"][key] = {
                    "error": repr(
                        exc
                    )
                }

    return payload


def inspect_csv(
    path: Path,
    delimiter: str,
) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
        newline="",
    ) as handle:
        reader = csv.reader(
            handle,
            delimiter=delimiter,
        )

        rows = []

        for _, row in zip(
            range(6),
            reader,
        ):
            rows.append(
                row
            )

    header = (
        rows[0]
        if rows
        else []
    )

    return {
        "header": header[:200],
        "sample_rows": rows[1:4],
        "sample_column_count": (
            len(header)
            if header
            else 0
        ),
    }


def inspect_json(path: Path) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as handle:
        payload = json.load(
            handle
        )

    if isinstance(
        payload,
        dict,
    ):
        return {
            "type": "dict",
            "keys": list(
                payload.keys()
            )[:200],
        }

    if isinstance(
        payload,
        list,
    ):
        return {
            "type": "list",
            "length": len(
                payload
            ),
            "first_type": (
                type(
                    payload[0]
                ).__name__
                if payload
                else None
            ),
        }

    return {
        "type": type(
            payload
        ).__name__,
    }


def inspect_mat(path: Path) -> dict[str, Any]:
    try:
        from scipy.io import whosmat

        entries = whosmat(
            path
        )

        return {
            "variables": [
                {
                    "name": name,
                    "shape": list(
                        shape
                    ),
                    "class": class_name,
                }
                for name, shape, class_name
                in entries[:200]
            ]
        }

    except Exception as exc:
        return {
            "error": repr(
                exc
            ),
            "note": (
                "May be an HDF5-backed MATLAB v7.3 file."
            ),
        }


def inspect_hdf5(path: Path) -> dict[str, Any]:
    try:
        import h5py

        datasets = []

        with h5py.File(
            path,
            "r",
        ) as handle:

            def visitor(
                name: str,
                obj: Any,
            ) -> None:
                if (
                    isinstance(
                        obj,
                        h5py.Dataset,
                    )
                    and len(
                        datasets
                    ) < 200
                ):
                    datasets.append(
                        {
                            "name": name,
                            "shape": list(
                                obj.shape
                            ),
                            "dtype": str(
                                obj.dtype
                            ),
                        }
                    )

            handle.visititems(
                visitor
            )

        return {
            "datasets": datasets
        }

    except Exception as exc:
        return {
            "error": repr(
                exc
            )
        }


def inspect_parquet(path: Path) -> dict[str, Any]:
    try:
        import pandas as pd

        frame = pd.read_parquet(
            path
        )

        return {
            "shape": list(
                frame.shape
            ),
            "columns": list(
                frame.columns
            )[:200],
            "dtypes": {
                str(column): str(
                    dtype
                )
                for column, dtype
                in frame.dtypes.items()
            },
        }

    except Exception as exc:
        return {
            "error": repr(
                exc
            )
        }


def inspect_file(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()

    try:
        if suffix == ".npy":
            return inspect_npy(
                path
            )

        if suffix == ".npz":
            return inspect_npz(
                path
            )

        if suffix == ".csv":
            return inspect_csv(
                path,
                ",",
            )

        if suffix == ".tsv":
            return inspect_csv(
                path,
                "\t",
            )

        if suffix == ".json":
            return inspect_json(
                path
            )

        if suffix == ".mat":
            return inspect_mat(
                path
            )

        if suffix in {
            ".h5",
            ".hdf5",
        }:
            return inspect_hdf5(
                path
            )

        if suffix == ".parquet":
            return inspect_parquet(
                path
            )

        if suffix in {
            ".yaml",
            ".yml",
        }:
            text = path.read_text(
                encoding="utf-8",
                errors="replace",
            )

            return {
                "preview": text[:4000]
            }

        if suffix in {
            ".pt",
            ".pth",
            ".ckpt",
            ".pkl",
            ".pickle",
        }:
            return {
                "inspection": (
                    "Not deserialized during read-only "
                    "inventory for safety."
                )
            }

        return {}

    except Exception as exc:
        return {
            "error": repr(
                exc
            )
        }


def main() -> None:
    args = parse_args()

    if not args.root.exists():
        raise FileNotFoundError(
            args.root
        )

    if (
        args.out_dir.exists()
        and any(
            args.out_dir.iterdir()
        )
        and not args.overwrite
    ):
        raise FileExistsError(
            f"{args.out_dir} is non-empty. "
            "Use --overwrite."
        )

    args.out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    candidates = []

    excluded_parts = {
        ".git",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
    }

    for path in args.root.rglob("*"):
        if not path.is_file():
            continue

        if any(
            part in excluded_parts
            for part in path.parts
        ):
            continue

        if path.suffix.lower() not in EXTENSIONS:
            continue

        score = keyword_score(
            path
        )

        candidates.append(
            (
                score,
                path.stat().st_size,
                path,
            )
        )

    candidates.sort(
        key=lambda item: (
            -item[0],
            -item[1],
            str(
                item[2]
            ),
        )
    )

    candidates = candidates[
        :args.max_files
    ]

    records = []

    for index, (
        score,
        size,
        path,
    ) in enumerate(
        candidates,
        start=1,
    ):
        relative = path.relative_to(
            args.root
        )

        record = {
            "path": str(
                relative
            ),
            "absolute_path": str(
                path.resolve()
            ),
            "suffix": path.suffix.lower(),
            "size_bytes": int(
                size
            ),
            "size_human": human_size(
                size
            ),
            "keyword_score": int(
                score
            ),
            "inspection": inspect_file(
                path
            ),
        }

        records.append(
            record
        )

        if (
            index == 1
            or index % 100 == 0
            or index == len(
                candidates
            )
        ):
            print(
                f"Inspected "
                f"{index:4d}/"
                f"{len(candidates)}"
            )

    inventory_path = (
        args.out_dir
        / "eeg_asset_inventory.json"
    )

    inventory_path.write_text(
        json.dumps(
            {
                "root": str(
                    args.root.resolve()
                ),
                "n_candidates": len(
                    records
                ),
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    summary_rows = []

    for record in records:
        inspection = record[
            "inspection"
        ]

        shape = None
        keys = None

        if isinstance(
            inspection,
            dict,
        ):
            shape = inspection.get(
                "shape"
            )

            keys = inspection.get(
                "keys"
            )

        summary_rows.append(
            {
                "path": record[
                    "path"
                ],
                "suffix": record[
                    "suffix"
                ],
                "size_human": record[
                    "size_human"
                ],
                "keyword_score": record[
                    "keyword_score"
                ],
                "shape": json.dumps(
                    shape,
                    ensure_ascii=False,
                ),
                "keys": json.dumps(
                    keys,
                    ensure_ascii=False,
                ),
                "inspection_error": (
                    inspection.get(
                        "error"
                    )
                    if isinstance(
                        inspection,
                        dict,
                    )
                    else None
                ),
            }
        )

    with (
        args.out_dir
        / "eeg_asset_inventory.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(
                summary_rows[0].keys()
            )
            if summary_rows
            else [
                "path",
                "suffix",
                "size_human",
                "keyword_score",
                "shape",
                "keys",
                "inspection_error",
            ],
        )

        writer.writeheader()

        writer.writerows(
            summary_rows
        )

    top = records[:80]

    report = [
        "# EEG asset inventory",
        "",
        f"- Root: `{args.root.resolve()}`",
        f"- Candidate files inspected: {len(records)}",
        "",
        "## Highest-priority candidates",
        "",
    ]

    for record in top:
        inspection = record[
            "inspection"
        ]

        description = ""

        if isinstance(
            inspection,
            dict,
        ):
            if "shape" in inspection:
                description += (
                    f" shape={inspection['shape']}"
                )

            if "keys" in inspection:
                description += (
                    f" keys={inspection['keys'][:15]}"
                )

            if "variables" in inspection:
                variable_names = [
                    item["name"]
                    for item in inspection[
                        "variables"
                    ][:15]
                ]

                description += (
                    f" variables={variable_names}"
                )

            if "datasets" in inspection:
                dataset_names = [
                    item["name"]
                    for item in inspection[
                        "datasets"
                    ][:15]
                ]

                description += (
                    f" datasets={dataset_names}"
                )

        report.append(
            (
                f"- `{record['path']}` "
                f"({record['size_human']}, "
                f"score={record['keyword_score']})"
                f"{description}"
            )
        )

    (
        args.out_dir
        / "EEG_ASSET_INVENTORY.md"
    ).write_text(
        "\n".join(
            report
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("EEG ASSET INVENTORY COMPLETE")
    print("=" * 80)
    print(
        "JSON:",
        inventory_path,
    )
    print(
        "CSV:",
        args.out_dir
        / "eeg_asset_inventory.csv",
    )
    print(
        "Report:",
        args.out_dir
        / "EEG_ASSET_INVENTORY.md",
    )


if __name__ == "__main__":
    main()
