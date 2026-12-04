from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CACHE_ROOT = (
    ROOT
    / "processed"
    / "core18_graph_v2_bridge"
)

CANDIDATE_PATH = (
    ROOT
    / "results"
    / "eeg_a_trainonly_memory_candidates_v1"
    / "eeg_a_trainonly_candidates.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "eeg_sr2_channel_region_audit_v1"
)

DERIVATION_GROUPS = {
    "left_anterior_chain": {
        "FP1-F7",
        "FP1-F3",
        "F3-C3",
        "F7-T7",
    },
    "left_posterior_chain": {
        "T7-P7",
        "P7-O1",
        "C3-P3",
        "P3-O1",
    },
    "right_anterior_chain": {
        "FP2-F8",
        "FP2-F4",
        "F4-C4",
        "F8-T8",
    },
    "right_posterior_chain": {
        "T8-P8",
        "P8-O2",
        "C4-P4",
        "P4-O2",
    },
    "midline_chain": {
        "FZ-CZ",
        "CZ-PZ",
    },
}



def cache_path(patient: str, recording: str) -> Path:
    return (
        CACHE_ROOT
        / patient
        / f"{Path(recording).stem}.npz"
    )


def normalize_channel_name(name: str) -> str:
    value = str(name).upper().strip()

    for prefix in [
        "EEG ",
        "EEG-",
        "EEG_",
    ]:
        value = value.replace(prefix, "")

    value = value.replace("-REF", "")
    value = value.replace("-LE", "")
    value = value.replace(" ", "")
    value = value.replace(".", "")

    # Legacy 10-20 aliases.
    aliases = {
        "T7": "T3",
        "T8": "T4",
        "P7": "T5",
        "P8": "T6",
    }

    return aliases.get(value, value)


def find_channel_list(metadata: dict) -> list[str] | None:
    candidate_keys = [
        "channels",
        "channel_names",
        "selected_channels",
        "core_channels",
        "electrodes",
    ]

    for key in candidate_keys:
        value = metadata.get(key)

        if isinstance(value, list) and len(value) > 0:
            return [str(item) for item in value]

    # Nested search for channel-like lists.
    for _, value in metadata.items():
        if isinstance(value, dict):
            for key in candidate_keys:
                nested = value.get(key)

                if (
                    isinstance(nested, list)
                    and len(nested) > 0
                ):
                    return [str(item) for item in nested]

    return None


def region_of(channel: str) -> str:
    normalized = normalize_channel_name(channel)

    for region, names in DERIVATION_GROUPS.items():
        if normalized in names:
            return region

    return "other"


    for region, names in REGION_RULES.items():
        if normalized in names:
            return region

    return "other"


def summarize_graph(
    graph: np.ndarray,
    channels: list[str],
) -> pd.DataFrame:
    rows = []

    normalized = [
        normalize_channel_name(channel)
        for channel in channels
    ]

    regions = [
        region_of(channel)
        for channel in normalized
    ]

    n_nodes = len(channels)

    for left in sorted(set(regions)):
        for right in sorted(set(regions)):
            indices_left = [
                index
                for index, region in enumerate(regions)
                if region == left
            ]

            indices_right = [
                index
                for index, region in enumerate(regions)
                if region == right
            ]

            if len(indices_left) == 0 or len(indices_right) == 0:
                continue

            block = graph[
                np.ix_(indices_left, indices_right)
            ].copy()

            if left == right:
                diagonal = np.eye(
                    len(indices_left),
                    dtype=bool,
                )

                if block.shape == diagonal.shape:
                    block = block[~diagonal]

            if block.size == 0:
                continue

            rows.append(
                {
                    "region_from": left,
                    "region_to": right,
                    "n_from": len(indices_left),
                    "n_to": len(indices_right),
                    "mean_weight": float(block.mean()),
                    "std_weight": float(block.std()),
                    "nonzero_fraction": float(
                        np.mean(np.abs(block) > 1e-10)
                    ),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    if not CACHE_ROOT.exists():
        raise FileNotFoundError(CACHE_ROOT)

    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(CANDIDATE_PATH)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    candidates = pd.read_csv(CANDIDATE_PATH)

    recordings = (
        candidates[
            ["patient", "recording"]
        ]
        .drop_duplicates()
        .sort_values(["patient", "recording"])
        .reset_index(drop=True)
    )

    metadata_rows = []
    regional_graph_rows = []
    channel_counter = Counter()

    for _, row in recordings.iterrows():
        patient = str(row["patient"])
        recording = str(row["recording"])

        path = cache_path(patient, recording)

        if not path.exists():
            metadata_rows.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "cache_found": False,
                    "channel_count": np.nan,
                    "channels": "",
                }
            )
            continue

        archive = np.load(path, allow_pickle=False)

        raw_metadata = str(archive["metadata_json"].item())
        metadata = json.loads(raw_metadata)

        channels = find_channel_list(metadata)

        if channels is None:
            metadata_rows.append(
                {
                    "patient": patient,
                    "recording": recording,
                    "cache_found": True,
                    "channel_count": np.nan,
                    "channels": "",
                    "metadata_keys": ",".join(
                        sorted(metadata.keys())
                    ),
                }
            )
            continue

        normalized = [
            normalize_channel_name(channel)
            for channel in channels
        ]

        channel_counter.update(normalized)

        region_counts = Counter(
            region_of(channel)
            for channel in normalized
        )

        row_metadata = {
            "patient": patient,
            "recording": recording,
            "cache_found": True,
            "channel_count": len(channels),
            "channels": " | ".join(channels),
            "normalized_channels": " | ".join(normalized),
            "other_n": region_counts["other"],
            "metadata_keys": ",".join(
                sorted(metadata.keys())
            ),
        }

        for region in DERIVATION_GROUPS:
            row_metadata[f"{region}_n"] = int(
                region_counts[region]
            )

        metadata_rows.append(row_metadata)

        for graph_key in ["A", "A_coh", "A_plv"]:
            if graph_key not in archive.files:
                continue

            graph = archive[graph_key].astype(
                np.float64
            ).mean(axis=0)

            regional = summarize_graph(
                graph,
                channels,
            )

            regional["patient"] = patient
            regional["recording"] = recording
            regional["graph_key"] = graph_key

            regional_graph_rows.append(regional)

    recording_summary = pd.DataFrame(metadata_rows)

    channel_summary = pd.DataFrame(
        [
            {
                "normalized_channel": channel,
                "recording_count": count,
                "region": region_of(channel),
            }
            for channel, count in sorted(
                channel_counter.items()
            )
        ]
    )

    regional_summary = pd.concat(
        regional_graph_rows,
        ignore_index=True,
    )

    cross_recording_region_summary = (
        regional_summary.groupby(
            [
                "graph_key",
                "region_from",
                "region_to",
            ],
            dropna=False,
        )
        .agg(
            n_recordings=("recording", "nunique"),
            mean_weight=("mean_weight", "mean"),
            std_across_recordings=(
                "mean_weight",
                "std",
            ),
            mean_nonzero_fraction=(
                "nonzero_fraction",
                "mean",
            ),
        )
        .reset_index()
    )

    feasibility = {
        "n_train_only_recordings": int(
            len(recordings)
        ),
        "channel_count_values": sorted(
            recording_summary[
                "channel_count"
            ]
            .dropna()
            .unique()
            .tolist()
        ),
        "region_coverage": {
            region: int(
                (
                    recording_summary[
                        f"{region}_n"
                    ]
                    .fillna(0)
                    > 0
                ).sum()
            )
            for region in DERIVATION_GROUPS
        },
        "sr2_region_generator_admissible": bool(
            all(
                (
                    recording_summary[
                        f"{region}_n"
                    ]
                    .fillna(0)
                    >= 2
                ).all()
                for region in [
                    "left_anterior_chain",
                    "left_posterior_chain",
                    "right_anterior_chain",
                    "right_posterior_chain",
                ]
            )
        ),
        "interpretation": (
            "Admissible means every train-only recording contains "
            "at least two bipolar derivations in each major left/right "
            "anterior/posterior chain, allowing chain-supported local "
            "repair and broad cross-chain reconfiguration."
        ),
    }

    recording_summary.to_csv(
        OUT_DIR / "recording_channel_metadata.csv",
        index=False,
    )

    channel_summary.to_csv(
        OUT_DIR / "channel_frequency.csv",
        index=False,
    )

    regional_summary.to_csv(
        OUT_DIR / "recording_region_graph_summary.csv",
        index=False,
    )

    cross_recording_region_summary.to_csv(
        OUT_DIR / "cross_recording_region_graph_summary.csv",
        index=False,
    )

    (
        OUT_DIR / "feasibility.json"
    ).write_text(
        json.dumps(feasibility, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-SR2 CHANNEL INVENTORY =====")
    print(
        recording_summary[
            [
                "patient",
                "recording",
                "channel_count",
                "normalized_channels",
                "left_anterior_chain_n",
                "left_posterior_chain_n",
                "right_anterior_chain_n",
                "right_posterior_chain_n",
                "midline_chain_n",
                "other_n",
            ]
        ]
        .to_string(index=False)
    )

    print("\n===== EEG-SR2 CHANNEL FREQUENCY =====")
    print(channel_summary.to_string(index=False))

    print("\n===== EEG-SR2 REGION GRAPH SUMMARY =====")
    print(
        cross_recording_region_summary
        .round(6)
        .to_string(index=False)
    )

    print("\n===== EEG-SR2 FEASIBILITY DECISION =====")
    print(json.dumps(feasibility, indent=2))

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
