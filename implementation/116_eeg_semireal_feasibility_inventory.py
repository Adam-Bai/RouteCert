from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
PROCESSED = ROOT / "processed"
METADATA = ROOT / "metadata"

CANDIDATE_PATH = (
    RESULTS
    / "eeg_a_trainonly_memory_candidates_v1"
    / "eeg_a_trainonly_candidates.csv"
)

EVENT_CHUNK_PATH = (
    METADATA
    / "chbmit_v4_pooled_event_matched_chunks.csv"
)

CACHE_ROOT = (
    PROCESSED
    / "core18_graph_v2_bridge"
)

OUT_DIR = (
    RESULTS
    / "eeg_semireal_feasibility_inventory_v1"
)


def list_npz_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.npz"))


def inspect_npz(path: Path) -> dict:
    archive = np.load(path, allow_pickle=False)

    info = {
        "path": str(path),
        "keys": list(archive.files),
        "arrays": {},
    }

    for key in archive.files:
        array = archive[key]
        info["arrays"][key] = {
            "shape": tuple(array.shape),
            "dtype": str(array.dtype),
        }

    return info


def summarize_candidate_table(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    summary_rows = []

    for column in frame.columns:
        series = frame[column]

        summary_rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "n_unique": int(series.nunique(dropna=True)),
                "example": (
                    str(series.dropna().iloc[0])
                    if series.notna().any()
                    else ""
                ),
            }
        )

    return pd.DataFrame(summary_rows)


def detect_role_column(
    frame: pd.DataFrame,
) -> str | None:
    candidates = [
        "role",
        "chunk_role",
        "sample_role",
        "candidate_role",
        "label",
    ]

    for column in candidates:
        if column in frame.columns:
            return column

    return None


def detect_event_column(
    frame: pd.DataFrame,
) -> str | None:
    candidates = [
        "origin_event_id",
        "event_id",
        "seizure_id",
        "origin_event",
    ]

    for column in candidates:
        if column in frame.columns:
            return column

    return None


def main() -> None:
    for path in [
        CANDIDATE_PATH,
        EVENT_CHUNK_PATH,
        CACHE_ROOT,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    candidates = pd.read_csv(CANDIDATE_PATH)
    chunks = pd.read_csv(EVENT_CHUNK_PATH)

    candidate_schema = summarize_candidate_table(candidates)
    chunk_schema = summarize_candidate_table(chunks)

    role_column = detect_role_column(candidates)
    event_column = detect_event_column(candidates)

    candidate_role_summary = pd.DataFrame()

    if role_column is not None:
        group_columns = [role_column]

        if event_column is not None:
            group_columns.append(event_column)

        candidate_role_summary = (
            candidates.groupby(
                group_columns,
                dropna=False,
            )
            .size()
            .reset_index(name="n")
        )

    npz_files = list_npz_files(CACHE_ROOT)

    if len(npz_files) == 0:
        raise RuntimeError(
            f"No .npz cache files found under {CACHE_ROOT}"
        )

    sample_files = npz_files[:5]
    cache_samples = []

    for path in sample_files:
        cache_samples.append(inspect_npz(path))

    cache_rows = []

    for item in cache_samples:
        for key, details in item["arrays"].items():
            cache_rows.append(
                {
                    "cache_file": Path(item["path"]).name,
                    "array_key": key,
                    "shape": str(details["shape"]),
                    "dtype": details["dtype"],
                }
            )

    cache_schema = pd.DataFrame(cache_rows)

    # Search for common EEG graph/cache fields and inspect one
    # representative adjacency numerically.
    representative = np.load(
        npz_files[0],
        allow_pickle=False,
    )

    adjacency_key = None

    for key in [
        "A",
        "adjacency",
        "graph",
        "A_coh",
        "A_plv",
    ]:
        if key in representative.files:
            adjacency_key = key
            break

    adjacency_summary = {}

    if adjacency_key is not None:
        adjacency = representative[adjacency_key]

        if adjacency.ndim >= 3:
            sample_adjacency = adjacency[0]
        else:
            sample_adjacency = adjacency

        adjacency_summary = {
            "adjacency_key": adjacency_key,
            "sample_shape": tuple(sample_adjacency.shape),
            "min": float(np.nanmin(sample_adjacency)),
            "max": float(np.nanmax(sample_adjacency)),
            "mean": float(np.nanmean(sample_adjacency)),
            "symmetric_max_abs_error": float(
                np.nanmax(
                    np.abs(
                        sample_adjacency
                        - sample_adjacency.T
                    )
                )
            ),
            "diagonal_mean": float(
                np.nanmean(np.diag(sample_adjacency))
            ),
            "offdiagonal_nonzero_fraction": float(
                np.mean(
                    np.abs(
                        sample_adjacency[
                            ~np.eye(
                                sample_adjacency.shape[0],
                                dtype=bool,
                            )
                        ]
                    ) > 1e-10
                )
            ),
        }

    # Candidate-chunk overlap audit. We do not assume exact key names;
    # this reports common identifier columns that can later connect
    # event chunks to graph cache files.
    identifier_candidates = [
        "patient_id",
        "patient",
        "recording",
        "recording_id",
        "recording_name",
        "source_file",
        "edf_file",
        "sequence_id",
        "sequence",
        "chunk_id",
        "chunk_index",
        "origin_event_id",
        "event_id",
        "start_index",
        "end_index",
        "start_time",
        "end_time",
    ]

    candidate_identifiers = [
        col
        for col in identifier_candidates
        if col in candidates.columns
    ]

    chunk_identifiers = [
        col
        for col in identifier_candidates
        if col in chunks.columns
    ]

    protocol = {
        "purpose": (
            "EEG semi-real feasibility audit only. "
            "No training, no validation/test evaluation, "
            "no modification of existing models."
        ),
        "candidate_source": str(CANDIDATE_PATH),
        "event_chunk_source": str(EVENT_CHUNK_PATH),
        "cache_root": str(CACHE_ROOT),
        "candidate_rows": int(len(candidates)),
        "event_chunk_rows": int(len(chunks)),
        "cache_npz_files": int(len(npz_files)),
        "candidate_role_column": role_column,
        "candidate_event_column": event_column,
        "candidate_identifier_columns": candidate_identifiers,
        "event_chunk_identifier_columns": chunk_identifiers,
        "adjacency_summary": adjacency_summary,
    }

    candidate_schema.to_csv(
        OUT_DIR / "candidate_schema.csv",
        index=False,
    )

    chunk_schema.to_csv(
        OUT_DIR / "event_chunk_schema.csv",
        index=False,
    )

    candidate_role_summary.to_csv(
        OUT_DIR / "candidate_role_summary.csv",
        index=False,
    )

    cache_schema.to_csv(
        OUT_DIR / "cache_sample_schema.csv",
        index=False,
    )

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-SR0 TRAIN-ONLY CANDIDATE INVENTORY =====")
    print(f"candidate_rows={len(candidates)}")
    print(f"candidate_columns={list(candidates.columns)}")
    print(
        f"role_column={role_column}; "
        f"event_column={event_column}"
    )

    if role_column is not None:
        print("\n===== EEG-SR0 CANDIDATE ROLE COUNTS =====")
        print(
            candidates[role_column]
            .value_counts(dropna=False)
            .to_string()
        )

    if event_column is not None:
        print("\n===== EEG-SR0 EVENT COVERAGE =====")
        print(
            candidates.groupby(event_column)
            .size()
            .describe()
            .to_string()
        )

    print("\n===== EEG-SR0 CANDIDATE SCHEMA =====")
    print(candidate_schema.to_string(index=False))

    print("\n===== EEG-SR0 EVENT-CHUNK INVENTORY =====")
    print(f"event_chunk_rows={len(chunks)}")
    print(f"event_chunk_columns={list(chunks.columns)}")

    print("\n===== EEG-SR0 CACHE INVENTORY =====")
    print(f"cache_npz_files={len(npz_files)}")
    print(
        "sample_cache_files="
        + "\n".join(
            str(path.relative_to(ROOT))
            for path in sample_files
        )
    )

    print("\n===== EEG-SR0 CACHE SAMPLE SCHEMA =====")
    print(cache_schema.to_string(index=False))

    print("\n===== EEG-SR0 ADJACENCY AUDIT =====")
    print(json.dumps(adjacency_summary, indent=2))

    print("\n===== EEG-SR0 JOIN-KEY CANDIDATES =====")
    print(
        json.dumps(
            {
                "candidate_identifiers": (
                    candidate_identifiers
                ),
                "event_chunk_identifiers": (
                    chunk_identifiers
                ),
            },
            indent=2,
        )
    )

    print(f"\n[OK] Inventory written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
