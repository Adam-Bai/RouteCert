from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"

CANDIDATE_PATH = (
    ROOT
    / "results"
    / "eeg_a_trainonly_memory_candidates_v1"
    / "eeg_a_trainonly_candidates.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "eeg_a_repair_complexity_trainonly_v1"
)

TOPK_EDGE_VALUES = [5, 10, 20, 30, 50]
TOPK_NODE_VALUES = [1, 2, 3, 5, 8]
RANK_VALUES = [1, 2, 3, 4, 6, 8]

BOOTSTRAP_SEED = 20261014
BOOTSTRAP_REPEATS = 5000
EPS = 1e-12


def cache_path(patient: str, recording: str) -> Path:
    return CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def upper_triangle_values(matrix: np.ndarray) -> np.ndarray:
    n = matrix.shape[0]
    rows, cols = np.triu_indices(n, k=1)
    return matrix[rows, cols]


def energy_fraction_topk(
    values: np.ndarray,
    k: int,
) -> float:
    squared = np.square(np.abs(values.astype(np.float64)))

    if squared.size == 0:
        return np.nan

    k = min(k, squared.size)

    top = np.partition(squared, -k)[-k:].sum()

    return float(top / max(float(squared.sum()), EPS))


def residual_metrics(
    residual: np.ndarray,
) -> dict[str, float]:
    singular = np.linalg.svd(
        residual.astype(np.float64),
        compute_uv=False,
    )

    singular_energy = np.square(singular)
    total_energy = max(float(singular_energy.sum()), EPS)

    offdiag = upper_triangle_values(residual)
    row_energy = np.square(residual).sum(axis=1)

    output = {
        "residual_fro": float(
            np.linalg.norm(residual, ord="fro")
        ),
        "residual_abs_mean": float(
            np.mean(np.abs(offdiag))
        ),
        "residual_edge_nonzero_fraction": float(
            np.mean(np.abs(offdiag) > 1e-8)
        ),
    }

    for rank in RANK_VALUES:
        output[f"rank{rank}_energy_fraction"] = float(
            singular_energy[:rank].sum() / total_energy
        )

    for k in TOPK_EDGE_VALUES:
        output[f"top{k}_edge_energy_fraction"] = (
            energy_fraction_topk(offdiag, k)
        )

    for k in TOPK_NODE_VALUES:
        output[f"top{k}_node_energy_fraction"] = (
            energy_fraction_topk(np.sqrt(row_energy), k)
        )

    return output


def build_candidate_metrics(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for _, item in candidates.iterrows():
        if str(item["status"]) != "ok":
            continue

        patient = str(item["patient"])
        recording = str(item["recording"])
        path = cache_path(patient, recording)

        if not path.exists():
            raise FileNotFoundError(path)

        with np.load(path, allow_pickle=False) as z:
            windows = z["window_index"].astype(np.int32)
            adjacency = z["A"].astype(np.float32)

        lookup = {
            int(window): index
            for index, window in enumerate(windows)
        }

        old_windows = np.arange(
            int(item["old_start_window_index"]),
            int(item["old_end_window_index"]) + 1,
            dtype=np.int32,
        )

        local_windows = np.arange(
            int(item["local_start_window_index"]),
            int(item["local_end_window_index"]) + 1,
            dtype=np.int32,
        )

        old_positions = np.asarray(
            [lookup[int(win)] for win in old_windows],
            dtype=np.int32,
        )

        local_positions = np.asarray(
            [lookup[int(win)] for win in local_windows],
            dtype=np.int32,
        )

        a_old = adjacency[old_positions].mean(axis=0)
        a_local = adjacency[local_positions].mean(axis=0)

        residual = a_local - a_old

        row = {
            "chunk_id": str(item["chunk_id"]),
            "patient": patient,
            "recording": recording,
            "recording_index": int(item["recording_index"]),
            "role": str(item["role"]),
            "event_band": str(item["event_band"]),
            "origin_event_patient": str(
                item["origin_event_patient"]
            ),
            "origin_event_recording": str(
                item["origin_event_recording"]
            ),
            "origin_event_seizure_index": int(
                item["origin_event_seizure_index"]
            ),
            "origin_event_key": (
                f"{item['origin_event_patient']}|"
                f"{item['origin_event_recording']}|"
                f"{int(item['origin_event_seizure_index'])}"
            ),
            "memory_has_guard_windows": bool(
                item["memory_has_guard_windows"]
            ),
        }

        row.update(residual_metrics(residual))
        rows.append(row)

    output = pd.DataFrame(rows)

    if output.empty:
        raise RuntimeError("No valid EEG-A candidates.")

    return output


def paired_event_differences(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    metric_columns = [
        column
        for column in metrics.columns
        if (
            column == "residual_fro"
            or column == "residual_abs_mean"
            or column == "residual_edge_nonzero_fraction"
            or column.endswith("_energy_fraction")
        )
    ]

    rows: list[dict] = []

    for event_key, group in metrics.groupby(
        "origin_event_key",
        sort=True,
    ):
        positive = group[group["role"].eq("positive")]
        negative = group[group["role"].eq("negative")]

        if len(positive) != 1 or len(negative) != 3:
            raise RuntimeError(
                "Expected one positive and three matched negatives for "
                f"{event_key}, got pos={len(positive)}, neg={len(negative)}"
            )

        pos = positive.iloc[0]
        neg_mean = negative[metric_columns].mean(axis=0)

        row = {
            "origin_event_key": event_key,
            "patient": str(pos["patient"]),
        }

        for column in metric_columns:
            row[f"positive_{column}"] = float(pos[column])
            row[f"negative_mean_{column}"] = float(
                neg_mean[column]
            )
            row[f"positive_minus_negative_{column}"] = float(
                pos[column] - neg_mean[column]
            )

        rows.append(row)

    output = pd.DataFrame(rows)

    if len(output) != 16:
        raise RuntimeError(
            f"Expected 16 origin events, got {len(output)}"
        )

    return output


def bootstrap_summary(
    differences: pd.DataFrame,
) -> pd.DataFrame:
    difference_columns = [
        column
        for column in differences.columns
        if column.startswith("positive_minus_negative_")
    ]

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(differences)

    rows = []

    for column in difference_columns:
        values = differences[column].to_numpy(dtype=np.float64)
        observed = float(values.mean())

        boot = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)

        for repeat in range(BOOTSTRAP_REPEATS):
            idx = rng.integers(0, n, size=n)
            boot[repeat] = values[idx].mean()

        low, high = np.quantile(boot, [0.025, 0.975])

        rows.append(
            {
                "metric": column.replace(
                    "positive_minus_negative_",
                    "",
                ),
                "mean_positive_minus_negative": observed,
                "median_positive_minus_negative": float(
                    np.median(values)
                ),
                "bootstrap_ci_95_lower": float(low),
                "bootstrap_ci_95_upper": float(high),
                "n_origin_events": int(n),
                "bootstrap_repeats": BOOTSTRAP_REPEATS,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(CANDIDATE_PATH)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            "Output directory is non-empty: "
            f"{OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    candidates = pd.read_csv(CANDIDATE_PATH)

    if not candidates["status"].eq("ok").all():
        raise RuntimeError(
            "Candidate file contains invalid rows. "
            "Do not silently exclude them."
        )

    metrics = build_candidate_metrics(candidates)
    differences = paired_event_differences(metrics)
    bootstrap = bootstrap_summary(differences)

    metrics.to_csv(
        OUT_DIR / "candidate_repair_complexity_metrics.csv",
        index=False,
    )

    differences.to_csv(
        OUT_DIR / "paired_positive_minus_negative_metrics.csv",
        index=False,
    )

    bootstrap.to_csv(
        OUT_DIR / "paired_metric_bootstrap_summary.csv",
        index=False,
    )

    role_summary = (
        metrics.groupby(
            ["role", "event_band"],
            dropna=False,
        )
        .mean(
            numeric_only=True,
        )
        .reset_index()
    )

    role_summary.to_csv(
        OUT_DIR / "role_complexity_summary.csv",
        index=False,
    )

    key_metrics = [
        "residual_fro",
        "rank1_energy_fraction",
        "rank2_energy_fraction",
        "rank4_energy_fraction",
        "top10_edge_energy_fraction",
        "top20_edge_energy_fraction",
        "top3_node_energy_fraction",
        "top5_node_energy_fraction",
    ]

    print("\n===== EEG REPAIR-COMPLEXITY AUDIT =====")
    print("Split usage: train only")
    print("Validation usage: none")
    print("Test usage: none")
    print("Inference target: repair representation, not alpha/Gate.")

    print("\n===== ROLE-LEVEL COMPLEXITY =====")
    print(
        role_summary[
            [
                "role",
                "event_band",
                *key_metrics,
            ]
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== EVENT-PAIRED POSITIVE MINUS NEGATIVE =====")
    print(
        bootstrap[
            bootstrap["metric"].isin(key_metrics)
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== INTERPRETATION GUIDE =====")
    print(
        "- Low-rank repair is plausible only if rank-k energy is "
        "substantially concentrated and meaningfully differs by event state."
    )
    print(
        "- Edge-sparse repair is plausible if top-k edge energy is "
        "substantially more concentrated than rank-k energy."
    )
    print(
        "- Channel-local repair is plausible if top-k node energy is "
        "strongly concentrated."
    )
    print(
        "- This audit does not select alpha, rank, sparsity, or a Gate."
    )

    protocol = {
        "scope": (
            "EEG train-only repair-complexity audit."
        ),
        "candidate_source": str(CANDIDATE_PATH),
        "split_usage": "train only",
        "validation_usage": "none",
        "test_usage": "none",
        "paired_unit": (
            "One positive pre-onset chunk versus three matched "
            "negative chunks from the same origin seizure event."
        ),
        "rank_values": RANK_VALUES,
        "topk_edge_values": TOPK_EDGE_VALUES,
        "topk_node_values": TOPK_NODE_VALUES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "no_hyperparameter_selection": True,
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print(
        "\n[OK] Role summary: "
        f"{OUT_DIR / 'role_complexity_summary.csv'}"
    )
    print(
        "[OK] Paired bootstrap: "
        f"{OUT_DIR / 'paired_metric_bootstrap_summary.csv'}"
    )


if __name__ == "__main__":
    main()
