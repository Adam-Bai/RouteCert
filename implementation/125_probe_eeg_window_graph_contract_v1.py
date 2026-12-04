from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = (
    Path(__file__).resolve().parents[1]
)

RAW_ROOT = (
    Path.home() / "routecert_data" / "chbmit_eeg_raw"
)

PREDICTION_ROOT = (
    ROOT
    / "results"
    / "shared_rr_v4_pooled_event_matched"
    / "seed_20260701"
)

GRAPH_V2_ROOT = (
    ROOT
    / "processed"
    / "core18_graph_v2_bridge"
)

GRAPH_V1_ROOT = (
    ROOT
    / "processed"
    / "core18_graph_v1"
)

LATENT_ROOT = (
    ROOT
    / "processed"
    / "core18_shared_rr_latents_v1"
)

DEFAULT_OUT = (
    ROOT
    / "results"
    / "eeg_window_graph_contract_probe_v1"
)

PREDICTION_FILES = {
    "validation":
        PREDICTION_ROOT
        / "val_predictions.csv",

    "test":
        PREDICTION_ROOT
        / "test_predictions.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(
                block
            )

    return digest.hexdigest()


def write_json(
    path: Path,
    payload: Any,
) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def inspect_npz(
    path: Path,
    *,
    n_prediction_rows: int,
    maximum_window_index: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(
            path.resolve()
        ),
        "size_bytes": int(
            path.stat().st_size
        ),
        "sha256": sha256_file(
            path
        ),
        "keys": [],
        "arrays": {},
        "candidate_window_arrays": [],
        "exact_prediction_length_arrays": [],
        "candidate_graph_arrays": [],
        "candidate_node_arrays": [],
        "candidate_metadata_arrays": [],
        "object_arrays": [],
    }

    with np.load(
        path,
        allow_pickle=True,
    ) as archive:
        result["keys"] = sorted(
            archive.files
        )

        for key in archive.files:
            try:
                array = archive[key]

                shape = tuple(
                    int(value)
                    for value in array.shape
                )

                dtype = str(
                    array.dtype
                )

                result["arrays"][key] = {
                    "shape": list(
                        shape
                    ),
                    "dtype": dtype,
                    "ndim": int(
                        array.ndim
                    ),
                    "first_dimension": (
                        int(
                            shape[0]
                        )
                        if shape
                        else None
                    ),
                }

                if array.dtype == object:
                    result[
                        "object_arrays"
                    ].append(
                        key
                    )

                if (
                    array.ndim >= 1
                    and shape[0]
                    > maximum_window_index
                ):
                    result[
                        "candidate_window_arrays"
                    ].append(
                        key
                    )

                if (
                    array.ndim >= 1
                    and shape[0]
                    == n_prediction_rows
                ):
                    result[
                        "exact_prediction_length_arrays"
                    ].append(
                        key
                    )

                if (
                    array.ndim == 3
                    and shape[1] == shape[2]
                    and shape[1] in {
                        5,
                        18,
                    }
                ):
                    result[
                        "candidate_graph_arrays"
                    ].append(
                        key
                    )

                if (
                    array.ndim == 3
                    and shape[1] in {
                        5,
                        18,
                    }
                    and shape[2] != shape[1]
                ):
                    result[
                        "candidate_node_arrays"
                    ].append(
                        key
                    )

                lower = key.lower()

                if any(
                    token in lower
                    for token in [
                        "window",
                        "start",
                        "end",
                        "time",
                        "label",
                        "channel",
                        "region",
                        "record",
                        "patient",
                        "sfreq",
                    ]
                ):
                    result[
                        "candidate_metadata_arrays"
                    ].append(
                        key
                    )

            except Exception as exc:
                result["arrays"][key] = {
                    "error": repr(
                        exc
                    )
                }

    return result


def schema_signature(
    inspection: dict[str, Any],
) -> str:
    signature = []

    for key in sorted(
        inspection["arrays"]
    ):
        payload = inspection[
            "arrays"
        ][key]

        if "error" in payload:
            signature.append(
                (
                    key,
                    "ERROR",
                )
            )

        else:
            signature.append(
                (
                    key,
                    tuple(
                        payload["shape"][1:]
                    ),
                    payload["dtype"],
                )
            )

    return json.dumps(
        signature,
        sort_keys=True,
    )


def candidate_temporal_contracts(
    inspection: dict[str, Any],
    n_prediction_rows: int,
    maximum_window_index: int,
) -> list[dict[str, Any]]:
    candidates = []

    for key, payload in inspection[
        "arrays"
    ].items():
        if "error" in payload:
            continue

        shape = payload[
            "shape"
        ]

        if not shape:
            continue

        first_dimension = int(
            shape[0]
        )

        candidates.append(
            {
                "key": key,
                "shape": shape,
                "dtype": payload[
                    "dtype"
                ],
                "covers_max_window_index": bool(
                    first_dimension
                    > maximum_window_index
                ),
                "equals_prediction_row_count": bool(
                    first_dimension
                    == n_prediction_rows
                ),
                "first_dimension_minus_prediction_rows": int(
                    first_dimension
                    - n_prediction_rows
                ),
                "first_dimension_minus_max_index_plus_one": int(
                    first_dimension
                    - (
                        maximum_window_index
                        + 1
                    )
                ),
            }
        )

    return candidates


def find_latent_candidates(
    patient: str,
    recording: str,
) -> list[str]:
    stem = Path(
        recording
    ).stem

    matches = []

    if not LATENT_ROOT.exists():
        return matches

    for seed_dir in sorted(
        LATENT_ROOT.glob(
            "seed_*"
        )
    ):
        path = (
            seed_dir
            / patient
            / f"{stem}.npz"
        )

        if path.exists():
            matches.append(
                str(
                    path.resolve()
                )
            )

    return matches


def main() -> None:
    args = parse_args()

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

    prediction_frames = []

    for split_name, path in (
        PREDICTION_FILES.items()
    ):
        if not path.exists():
            raise FileNotFoundError(
                path
            )

        frame = pd.read_csv(
            path
        )

        required = {
            "patient",
            "recording",
            "window_index",
            "window_start_sec",
            "window_end_sec",
            "sequence_id",
            "label",
            "p_reset",
            "p_retrieve",
        }

        missing = sorted(
            required
            - set(
                frame.columns
            )
        )

        if missing:
            raise KeyError(
                f"{path} missing: {missing}"
            )

        frame = frame.copy()

        frame[
            "analysis_split"
        ] = split_name

        prediction_frames.append(
            frame
        )

    predictions = pd.concat(
        prediction_frames,
        axis=0,
        ignore_index=True,
    )

    predictions[
        "recording_key"
    ] = (
        predictions[
            "patient"
        ].astype(
            str
        )
        + "/"
        + predictions[
            "recording"
        ].astype(
            str
        )
    )

    key_columns = [
        "analysis_split",
        "patient",
        "recording",
        "window_index",
    ]

    if predictions.duplicated(
        key_columns
    ).any():
        duplicates = predictions.loc[
            predictions.duplicated(
                key_columns,
                keep=False,
            ),
            key_columns,
        ]

        raise RuntimeError(
            "Prediction key is not unique:\n"
            + duplicates.head(
                20
            ).to_string(
                index=False
            )
        )

    recording_rows = []

    schema_groups: dict[
        str,
        list[str],
    ] = defaultdict(
        list
    )

    detailed_inspections = {}

    grouped = predictions.groupby(
        [
            "analysis_split",
            "patient",
            "recording",
        ],
        sort=True,
    )

    for group_index, (
        (
            split_name,
            patient,
            recording,
        ),
        frame,
    ) in enumerate(
        grouped,
        start=1,
    ):
        stem = Path(
            recording
        ).stem

        graph_v2_path = (
            GRAPH_V2_ROOT
            / patient
            / f"{stem}.npz"
        )

        graph_v1_path = (
            GRAPH_V1_ROOT
            / patient
            / f"{stem}.npz"
        )

        raw_edf_path = (
            RAW_ROOT
            / patient
            / recording
        )

        n_rows = int(
            len(
                frame
            )
        )

        minimum_window_index = int(
            frame[
                "window_index"
            ].min()
        )

        maximum_window_index = int(
            frame[
                "window_index"
            ].max()
        )

        expected_contiguous_count = int(
            maximum_window_index
            - minimum_window_index
            + 1
        )

        window_index_unique = bool(
            frame[
                "window_index"
            ].is_unique
        )

        window_indices_contiguous = bool(
            n_rows
            == expected_contiguous_count
            and minimum_window_index
            == 0
        )

        start_step = frame[
            "window_start_sec"
        ].sort_values().diff().dropna()

        median_start_step = (
            float(
                start_step.median()
            )
            if len(
                start_step
            )
            else None
        )

        v2_inspection = None
        v2_signature = None

        if graph_v2_path.exists():
            v2_inspection = inspect_npz(
                graph_v2_path,
                n_prediction_rows=n_rows,
                maximum_window_index=(
                    maximum_window_index
                ),
            )

            v2_signature = schema_signature(
                v2_inspection
            )

            schema_groups[
                v2_signature
            ].append(
                (
                    f"{split_name}/"
                    f"{patient}/"
                    f"{recording}"
                )
            )

            detailed_inspections[
                (
                    f"{split_name}/"
                    f"{patient}/"
                    f"{recording}"
                )
            ] = {
                "inspection":
                    v2_inspection,

                "temporal_candidates":
                    candidate_temporal_contracts(
                        v2_inspection,
                        n_prediction_rows=n_rows,
                        maximum_window_index=(
                            maximum_window_index
                        ),
                    ),
            }

        latent_candidates = (
            find_latent_candidates(
                patient,
                recording,
            )
        )

        recording_rows.append(
            {
                "analysis_split":
                    split_name,

                "patient":
                    patient,

                "recording":
                    recording,

                "recording_key":
                    f"{patient}/{recording}",

                "prediction_rows":
                    n_rows,

                "minimum_window_index":
                    minimum_window_index,

                "maximum_window_index":
                    maximum_window_index,

                "window_index_unique":
                    window_index_unique,

                "window_indices_contiguous_from_zero":
                    window_indices_contiguous,

                "minimum_window_start_sec":
                    float(
                        frame[
                            "window_start_sec"
                        ].min()
                    ),

                "maximum_window_end_sec":
                    float(
                        frame[
                            "window_end_sec"
                        ].max()
                    ),

                "median_window_start_step_sec":
                    median_start_step,

                "positive_windows":
                    int(
                        frame[
                            "label"
                        ].sum()
                    ),

                "positive_fraction":
                    float(
                        frame[
                            "label"
                        ].mean()
                    ),

                "graph_v2_exists":
                    graph_v2_path.exists(),

                "graph_v2_path":
                    str(
                        graph_v2_path.resolve()
                    ),

                "graph_v1_exists":
                    graph_v1_path.exists(),

                "graph_v1_path":
                    str(
                        graph_v1_path.resolve()
                    ),

                "raw_edf_exists":
                    raw_edf_path.exists(),

                "raw_edf_path":
                    str(
                        raw_edf_path.resolve()
                    ),

                "latent_candidate_count":
                    len(
                        latent_candidates
                    ),

                "latent_candidates":
                    json.dumps(
                        latent_candidates,
                        ensure_ascii=False,
                    ),

                "v2_schema_signature":
                    v2_signature,

                "v2_keys":
                    (
                        json.dumps(
                            v2_inspection[
                                "keys"
                            ],
                            ensure_ascii=False,
                        )
                        if v2_inspection
                        else None
                    ),

                "v2_candidate_window_arrays":
                    (
                        json.dumps(
                            v2_inspection[
                                "candidate_window_arrays"
                            ],
                            ensure_ascii=False,
                        )
                        if v2_inspection
                        else None
                    ),

                "v2_exact_prediction_length_arrays":
                    (
                        json.dumps(
                            v2_inspection[
                                "exact_prediction_length_arrays"
                            ],
                            ensure_ascii=False,
                        )
                        if v2_inspection
                        else None
                    ),

                "v2_candidate_graph_arrays":
                    (
                        json.dumps(
                            v2_inspection[
                                "candidate_graph_arrays"
                            ],
                            ensure_ascii=False,
                        )
                        if v2_inspection
                        else None
                    ),

                "v2_candidate_node_arrays":
                    (
                        json.dumps(
                            v2_inspection[
                                "candidate_node_arrays"
                            ],
                            ensure_ascii=False,
                        )
                        if v2_inspection
                        else None
                    ),

                "v2_object_arrays":
                    (
                        json.dumps(
                            v2_inspection[
                                "object_arrays"
                            ],
                            ensure_ascii=False,
                        )
                        if v2_inspection
                        else None
                    ),
            }
        )

        if (
            group_index == 1
            or group_index % 10 == 0
            or group_index == grouped.ngroups
        ):
            print(
                f"Inspected recording "
                f"{group_index:3d}/"
                f"{grouped.ngroups}"
            )

    recording_contract = pd.DataFrame(
        recording_rows
    )

    recording_contract.to_csv(
        args.out_dir
        / "recording_source_contract.csv",
        index=False,
    )

    schema_summary = []

    for signature_index, (
        signature,
        recordings,
    ) in enumerate(
        sorted(
            schema_groups.items(),
            key=lambda item: (
                -len(
                    item[1]
                ),
                item[0],
            )
        ),
        start=1,
    ):
        representative = recordings[
            0
        ]

        representative_payload = (
            detailed_inspections[
                representative
            ]
        )

        schema_summary.append(
            {
                "schema_id":
                    f"schema_{signature_index:03d}",

                "recording_count":
                    len(
                        recordings
                    ),

                "representative_recording":
                    representative,

                "recordings":
                    recordings,

                "keys":
                    representative_payload[
                        "inspection"
                    ][
                        "keys"
                    ],

                "arrays":
                    representative_payload[
                        "inspection"
                    ][
                        "arrays"
                    ],

                "candidate_window_arrays":
                    representative_payload[
                        "inspection"
                    ][
                        "candidate_window_arrays"
                    ],

                "exact_prediction_length_arrays":
                    representative_payload[
                        "inspection"
                    ][
                        "exact_prediction_length_arrays"
                    ],

                "candidate_graph_arrays":
                    representative_payload[
                        "inspection"
                    ][
                        "candidate_graph_arrays"
                    ],

                "candidate_node_arrays":
                    representative_payload[
                        "inspection"
                    ][
                        "candidate_node_arrays"
                    ],

                "candidate_metadata_arrays":
                    representative_payload[
                        "inspection"
                    ][
                        "candidate_metadata_arrays"
                    ],

                "object_arrays":
                    representative_payload[
                        "inspection"
                    ][
                        "object_arrays"
                    ],

                "temporal_candidates":
                    representative_payload[
                        "temporal_candidates"
                    ],
            }
        )

    write_json(
        args.out_dir
        / "graph_v2_schema_signatures.json",
        {
            "schema_count":
                len(
                    schema_summary
                ),

            "schemas":
                schema_summary,
        },
    )

    write_json(
        args.out_dir
        / "detailed_recording_inspections.json",
        detailed_inspections,
    )

    split_summary = (
        recording_contract.groupby(
            "analysis_split"
        )
        .agg(
            recordings=(
                "recording",
                "count",
            ),
            patients=(
                "patient",
                "nunique",
            ),
            prediction_rows=(
                "prediction_rows",
                "sum",
            ),
            positive_windows=(
                "positive_windows",
                "sum",
            ),
            graph_v2_coverage=(
                "graph_v2_exists",
                "mean",
            ),
            graph_v1_coverage=(
                "graph_v1_exists",
                "mean",
            ),
            raw_edf_coverage=(
                "raw_edf_exists",
                "mean",
            ),
            contiguous_window_fraction=(
                "window_indices_contiguous_from_zero",
                "mean",
            ),
            latent_recording_fraction=(
                "latent_candidate_count",
                lambda series: float(
                    np.mean(
                        np.asarray(
                            series
                        )
                        > 0
                    )
                ),
            ),
        )
        .reset_index()
    )

    split_summary.to_csv(
        args.out_dir
        / "split_source_summary.csv",
        index=False,
    )

    graph_coverage = float(
        recording_contract[
            "graph_v2_exists"
        ].mean()
    )

    raw_coverage = float(
        recording_contract[
            "raw_edf_exists"
        ].mean()
    )

    total_recordings = int(
        len(
            recording_contract
        )
    )

    total_rows = int(
        recording_contract[
            "prediction_rows"
        ].sum()
    )

    val_recordings = set(
        recording_contract.loc[
            recording_contract[
                "analysis_split"
            ].eq(
                "validation"
            ),
            "recording_key",
        ]
    )

    test_recordings = set(
        recording_contract.loc[
            recording_contract[
                "analysis_split"
            ].eq(
                "test"
            ),
            "recording_key",
        ]
    )

    overlap = sorted(
        val_recordings
        & test_recordings
    )

    hard_contract = {
        "total_recordings":
            total_recordings,

        "total_prediction_rows":
            total_rows,

        "validation_recordings":
            len(
                val_recordings
            ),

        "test_recordings":
            len(
                test_recordings
            ),

        "validation_test_recording_overlap":
            overlap,

        "graph_v2_recording_coverage":
            graph_coverage,

        "raw_edf_recording_coverage":
            raw_coverage,

        "graph_v2_schema_count":
            len(
                schema_summary
            ),

        "all_prediction_keys_unique":
            True,

        "source_status":
            (
                "Previously analyzed held-out "
                "validation/test predictions."
            ),
    }

    write_json(
        args.out_dir
        / "probe_contract.json",
        hard_contract,
    )

    assert total_recordings == 72
    assert len(
        val_recordings
    ) == 8
    assert len(
        test_recordings
    ) == 64
    assert not overlap
    assert graph_coverage == 1.0
    assert raw_coverage == 1.0

    report = [
        "# EEG window/graph contract probe",
        "",
        f"- Total prediction rows: {total_rows}",
        f"- Total recordings: {total_recordings}",
        f"- Validation recordings: {len(val_recordings)}",
        f"- Test recordings: {len(test_recordings)}",
        (
            "- Validation/test recording overlap: "
            f"{len(overlap)}"
        ),
        (
            "- Graph-v2 recording coverage: "
            f"{graph_coverage:.6f}"
        ),
        (
            "- Raw EDF recording coverage: "
            f"{raw_coverage:.6f}"
        ),
        (
            "- Distinct graph-v2 schemas: "
            f"{len(schema_summary)}"
        ),
        "",
        "## Split summary",
        "",
        split_summary.to_markdown(
            index=False
        ),
        "",
        "## Schema signatures",
        "",
    ]

    for schema in schema_summary:
        report.extend(
            [
                (
                    f"### {schema['schema_id']} "
                    f"({schema['recording_count']} recordings)"
                ),
                "",
                (
                    "- Representative: "
                    f"`{schema['representative_recording']}`"
                ),
                (
                    "- Keys: "
                    f"`{schema['keys']}`"
                ),
                (
                    "- Candidate graph arrays: "
                    f"`{schema['candidate_graph_arrays']}`"
                ),
                (
                    "- Candidate node arrays: "
                    f"`{schema['candidate_node_arrays']}`"
                ),
                (
                    "- Candidate window arrays: "
                    f"`{schema['candidate_window_arrays']}`"
                ),
                (
                    "- Exact prediction-length arrays: "
                    f"`{schema['exact_prediction_length_arrays']}`"
                ),
                (
                    "- Candidate metadata arrays: "
                    f"`{schema['candidate_metadata_arrays']}`"
                ),
                (
                    "- Object arrays: "
                    f"`{schema['object_arrays']}`"
                ),
                "",
                "Array schema:",
                "",
                "```text",
            ]
        )

        for key, payload in (
            schema["arrays"].items()
        ):
            report.append(
                f"{key:36s} {payload}"
            )

        report.extend(
            [
                "```",
                "",
            ]
        )

    (
        args.out_dir
        / "EEG_WINDOW_GRAPH_PROBE.md"
    ).write_text(
        "\n".join(
            report
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 84)
    print("EEG WINDOW/GRAPH CONTRACT PROBE COMPLETE")
    print("=" * 84)

    print(
        split_summary.to_string(
            index=False
        )
    )

    print()
    print(
        "Total recordings:",
        total_recordings,
    )

    print(
        "Graph-v2 coverage:",
        graph_coverage,
    )

    print(
        "Raw EDF coverage:",
        raw_coverage,
    )

    print(
        "Schema count:",
        len(
            schema_summary
        ),
    )

    print(
        "Val/test recording overlap:",
        overlap,
    )

    print()
    print(
        "Report:",
        args.out_dir
        / "EEG_WINDOW_GRAPH_PROBE.md",
    )


if __name__ == "__main__":
    main()
