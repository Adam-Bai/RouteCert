from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = (
    Path(__file__).resolve().parents[1]
)

PREDICTION_ROOT = (
    ROOT
    / "results"
    / "shared_rr_v4_pooled_event_matched"
    / "seed_20260701"
)

VALIDATION_PREDICTIONS = (
    PREDICTION_ROOT
    / "val_predictions.csv"
)

TEST_PREDICTIONS = (
    PREDICTION_ROOT
    / "test_predictions.csv"
)

FORWARD_MANIFEST = (
    ROOT
    / "metadata"
    / "chbmit_v2_forward_bridge_manifest.csv"
)

GRAPH_ROOT = (
    ROOT
    / "processed"
    / "core18_graph_v2_bridge"
)

TRAINING_SCRIPT = (
    ROOT
    / "implementation"
    / "34_train_shared_rr_v4_pooled_event_matched.py"
)

DEFAULT_OUT = (
    ROOT
    / "results"
    / "eeg_intertwining_contract_v1"
)

PATIENTS = [
    "chb01",
    "chb03",
    "chb05",
    "chb08",
    "chb10",
]

N_NODES = 18
N_FEATURES = 9
ACTIVITY_INDEX = 6
FUTURE_HORIZON = 5
EPS = 1e-10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the frozen CHB-MIT EEG intertwining "
            "data contract."
        )
    )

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


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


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


def transform_features(
    x: np.ndarray,
) -> np.ndarray:
    """
    Exactly reproduce the feature transform used by script 34.
    """
    x = np.asarray(
        x,
        dtype=np.float32,
    ).copy()

    x[
        ...,
        ACTIVITY_INDEX,
    ] = np.log1p(
        np.clip(
            x[
                ...,
                ACTIVITY_INDEX,
            ],
            0.0,
            None,
        )
    )

    return x


def cache_path(
    patient: str,
    recording: str,
) -> Path:
    return (
        GRAPH_ROOT
        / patient
        / f"{Path(recording).stem}.npz"
    )


def read_metadata_json(
    archive: np.lib.npyio.NpzFile,
) -> dict[str, Any]:
    raw = archive[
        "metadata_json"
    ]

    text = str(
        raw.item()
    )

    return json.loads(
        text
    )


def load_cache(
    patient: str,
    recording: str,
) -> dict[str, Any]:
    path = cache_path(
        patient,
        recording,
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    with np.load(
        path,
        allow_pickle=False,
    ) as archive:
        payload = {
            "path":
                path,

            "X":
                transform_features(
                    archive[
                        "X"
                    ]
                ),

            "A":
                archive[
                    "A"
                ].astype(
                    np.float64
                ),

            "label":
                archive[
                    "label"
                ].astype(
                    np.int8
                ),

            "eval_include":
                archive[
                    "eval_include"
                ].astype(
                    bool
                ),

            "is_guard_bridge":
                archive[
                    "is_guard_bridge"
                ].astype(
                    bool
                ),

            "selected_for_training":
                archive[
                    "selected_for_training"
                ].astype(
                    bool
                ),

            "window_index":
                archive[
                    "window_index"
                ].astype(
                    np.int64
                ),

            "window_start_sec":
                archive[
                    "window_start_sec"
                ].astype(
                    np.float64
                ),

            "window_end_sec":
                archive[
                    "window_end_sec"
                ].astype(
                    np.float64
                ),

            "sequence_id":
                archive[
                    "sequence_id"
                ].astype(
                    np.int64
                ),

            "metadata":
                read_metadata_json(
                    archive
                ),
        }

    n = len(
        payload[
            "window_index"
        ]
    )

    expected_shapes = {
        "X": (
            n,
            N_NODES,
            N_FEATURES,
        ),
        "A": (
            n,
            N_NODES,
            N_NODES,
        ),
        "label": (
            n,
        ),
        "eval_include": (
            n,
        ),
        "is_guard_bridge": (
            n,
        ),
        "selected_for_training": (
            n,
        ),
        "window_start_sec": (
            n,
        ),
        "window_end_sec": (
            n,
        ),
        "sequence_id": (
            n,
        ),
    }

    for key, expected in (
        expected_shapes.items()
    ):
        actual = payload[
            key
        ].shape

        if actual != expected:
            raise RuntimeError(
                f"{path}: {key} shape "
                f"{actual}, expected {expected}"
            )

    if not np.isfinite(
        payload[
            "X"
        ]
    ).all():
        raise RuntimeError(
            f"Non-finite X: {path}"
        )

    if not np.isfinite(
        payload[
            "A"
        ]
    ).all():
        raise RuntimeError(
            f"Non-finite A: {path}"
        )

    if not pd.Index(
        payload[
            "window_index"
        ]
    ).is_unique:
        raise RuntimeError(
            f"Duplicate cache window_index: {path}"
        )

    if np.any(
        payload[
            "eval_include"
        ]
        & payload[
            "is_guard_bridge"
        ]
    ):
        raise RuntimeError(
            f"Guard leaked into eval_include: {path}"
        )

    if np.any(
        payload[
            "label"
        ][
            payload[
                "eval_include"
            ]
        ]
        < 0
    ):
        raise RuntimeError(
            f"Negative evaluation label: {path}"
        )

    return payload


def training_recordings() -> pd.DataFrame:
    if not FORWARD_MANIFEST.exists():
        raise FileNotFoundError(
            FORWARD_MANIFEST
        )

    manifest = pd.read_csv(
        FORWARD_MANIFEST
    )

    required = {
        "patient",
        "recording",
        "split",
        "forward_include",
    }

    missing = sorted(
        required
        - set(
            manifest.columns
        )
    )

    if missing:
        raise KeyError(
            "Forward manifest missing columns: "
            + ", ".join(
                missing
            )
        )

    train = manifest.loc[
        manifest[
            "patient"
        ].isin(
            PATIENTS
        )
        & manifest[
            "split"
        ].astype(
            str
        ).str.lower().eq(
            "train"
        )
        & manifest[
            "forward_include"
        ].astype(
            bool
        ),
        [
            "patient",
            "recording",
        ],
    ].drop_duplicates()

    train = train.sort_values(
        [
            "patient",
            "recording",
        ]
    ).reset_index(
        drop=True
    )

    if train.empty:
        raise RuntimeError(
            "No train recordings found."
        )

    missing_patients = sorted(
        set(
            PATIENTS
        )
        - set(
            train[
                "patient"
            ]
        )
    )

    if missing_patients:
        raise RuntimeError(
            "Patients without train recordings: "
            + ", ".join(
                missing_patients
            )
        )

    return train


def compute_patient_normalizers(
    train_recordings: pd.DataFrame,
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    pd.DataFrame,
]:
    """
    Reproduce script 34:
    all forward windows and all 18 nodes from train recordings
    contribute to the patient-specific feature normalizer.
    """
    sums = {
        patient: np.zeros(
            N_FEATURES,
            dtype=np.float64,
        )
        for patient in PATIENTS
    }

    square_sums = {
        patient: np.zeros(
            N_FEATURES,
            dtype=np.float64,
        )
        for patient in PATIENTS
    }

    counts = {
        patient: 0
        for patient in PATIENTS
    }

    audit_rows = []

    for index, row in train_recordings.iterrows():
        patient = str(
            row[
                "patient"
            ]
        )

        recording = str(
            row[
                "recording"
            ]
        )

        cache = load_cache(
            patient,
            recording,
        )

        values = cache[
            "X"
        ].reshape(
            -1,
            N_FEATURES,
        ).astype(
            np.float64
        )

        sums[
            patient
        ] += values.sum(
            axis=0
        )

        square_sums[
            patient
        ] += np.square(
            values
        ).sum(
            axis=0
        )

        counts[
            patient
        ] += len(
            values
        )

        audit_rows.append(
            {
                "patient":
                    patient,

                "recording":
                    recording,

                "cache_path":
                    str(
                        cache[
                            "path"
                        ].resolve()
                    ),

                "n_windows":
                    int(
                        len(
                            cache[
                                "X"
                            ]
                        )
                    ),

                "n_node_feature_rows":
                    int(
                        len(
                            values
                        )
                    ),

                "cache_sha256":
                    sha256_file(
                        cache[
                            "path"
                        ]
                    ),
            }
        )

        if (
            index == 0
            or (index + 1) % 25 == 0
            or index + 1 == len(
                train_recordings
            )
        ):
            print(
                "Normalizer pass:",
                index + 1,
                "/",
                len(
                    train_recordings
                ),
            )

    normalizers = {}

    for patient in PATIENTS:
        count = counts[
            patient
        ]

        if count <= 0:
            raise RuntimeError(
                f"No normalizer samples for {patient}"
            )

        mean = (
            sums[
                patient
            ]
            / count
        )

        variance = (
            square_sums[
                patient
            ]
            / count
            - np.square(
                mean
            )
        )

        std = np.sqrt(
            np.clip(
                variance,
                1e-6,
                None,
            )
        )

        normalizers[
            patient
        ] = (
            mean.astype(
                np.float64
            ),
            std.astype(
                np.float64
            ),
        )

    return (
        normalizers,
        pd.DataFrame(
            audit_rows
        ),
    )


def normalize_x(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (
        (
            x.astype(
                np.float64
            )
            - mean[
                None,
                None,
                :,
            ]
        )
        / std[
            None,
            None,
            :,
        ]
    )


def fit_train_only_pca(
    train_recordings: pd.DataFrame,
    normalizers: dict[
        str,
        tuple[
            np.ndarray,
            np.ndarray,
        ],
    ],
) -> dict[str, Any]:
    """
    Label-free train-only PCA on normalized node-feature vectors.
    Streaming 9x9 second moment avoids loading all recordings.
    """
    feature_sum = np.zeros(
        N_FEATURES,
        dtype=np.float64,
    )

    second_moment = np.zeros(
        (
            N_FEATURES,
            N_FEATURES,
        ),
        dtype=np.float64,
    )

    count = 0

    for index, row in train_recordings.iterrows():
        patient = str(
            row[
                "patient"
            ]
        )

        recording = str(
            row[
                "recording"
            ]
        )

        cache = load_cache(
            patient,
            recording,
        )

        mean, std = normalizers[
            patient
        ]

        values = normalize_x(
            cache[
                "X"
            ],
            mean,
            std,
        ).reshape(
            -1,
            N_FEATURES,
        )

        feature_sum += values.sum(
            axis=0
        )

        second_moment += (
            values.T
            @ values
        )

        count += len(
            values
        )

        if (
            index == 0
            or (index + 1) % 25 == 0
            or index + 1 == len(
                train_recordings
            )
        ):
            print(
                "PCA pass:",
                index + 1,
                "/",
                len(
                    train_recordings
                ),
            )

    global_mean = (
        feature_sum
        / count
    )

    covariance = (
        second_moment
        / count
        - np.outer(
            global_mean,
            global_mean,
        )
    )

    covariance = (
        0.5
        * (
            covariance
            + covariance.T
        )
    )

    eigenvalues, eigenvectors = np.linalg.eigh(
        covariance
    )

    order = np.argsort(
        eigenvalues
    )[
        ::-1
    ]

    eigenvalues = eigenvalues[
        order
    ]

    eigenvectors = eigenvectors[
        :,
        order,
    ]

    direction = eigenvectors[
        :,
        0,
    ].astype(
        np.float64
    )

    largest_loading_index = int(
        np.argmax(
            np.abs(
                direction
            )
        )
    )

    if direction[
        largest_loading_index
    ] < 0:
        direction = (
            -direction
        )

    direction /= max(
        float(
            np.linalg.norm(
                direction
            )
        ),
        EPS,
    )

    explained_fraction = float(
        eigenvalues[0]
        / max(
            eigenvalues.sum(),
            EPS,
        )
    )

    return {
        "sample_count":
            int(
                count
            ),

        "global_mean":
            global_mean,

        "covariance":
            covariance,

        "eigenvalues":
            eigenvalues,

        "pc1_direction":
            direction,

        "pc1_explained_variance_fraction":
            explained_fraction,

        "sign_rule":
            (
                "The largest-magnitude loading is positive."
            ),
    }


def normalized_laplacian_batch(
    adjacency: np.ndarray,
) -> tuple[
    np.ndarray,
    dict[str, float],
]:
    """
    Use a symmetric normalized relational operator.

    A is expected to be a non-negative connectivity matrix.
    Tiny negative floating-point values are clipped to zero.
    """
    adjacency = np.asarray(
        adjacency,
        dtype=np.float64,
    )

    minimum_weight = float(
        adjacency.min()
    )

    if minimum_weight < -1e-5:
        raise RuntimeError(
            "Materially negative graph weights detected: "
            f"{minimum_weight}"
        )

    adjacency = np.clip(
        adjacency,
        0.0,
        None,
    )

    asymmetry = float(
        np.max(
            np.abs(
                adjacency
                - np.swapaxes(
                    adjacency,
                    1,
                    2,
                )
            )
        )
    )

    symmetric = (
        0.5
        * (
            adjacency
            + np.swapaxes(
                adjacency,
                1,
                2,
            )
        )
    )

    diagonal = np.diagonal(
        symmetric,
        axis1=1,
        axis2=2,
    ).copy()

    indices = np.arange(
        symmetric.shape[1]
    )

    symmetric[
        :,
        indices,
        indices,
    ] = 0.0

    degree = symmetric.sum(
        axis=2
    )

    inverse_sqrt_degree = np.zeros_like(
        degree
    )

    positive = degree > EPS

    inverse_sqrt_degree[
        positive
    ] = (
        1.0
        / np.sqrt(
            degree[
                positive
            ]
        )
    )

    normalized_adjacency = (
        inverse_sqrt_degree[
            :,
            :,
            None,
        ]
        * symmetric
        * inverse_sqrt_degree[
            :,
            None,
            :,
        ]
    )

    identity = np.eye(
        symmetric.shape[1],
        dtype=np.float64,
    )[
        None,
        :,
        :,
    ]

    laplacian = (
        identity
        - normalized_adjacency
    )

    audit = {
        "minimum_raw_weight":
            minimum_weight,

        "maximum_raw_asymmetry":
            asymmetry,

        "maximum_removed_diagonal":
            float(
                np.max(
                    np.abs(
                        diagonal
                    )
                )
            ),

        "minimum_degree":
            float(
                degree.min()
            ),

        "zero_degree_fraction":
            float(
                np.mean(
                    ~positive
                )
            ),
    }

    return (
        laplacian,
        audit,
    )


def build_future_endpoints(
    prediction: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """
    Strictly future endpoint:
    rows i+1 through i+H must:
    - exist;
    - belong to the same sequence;
    - have consecutive window_index values.
    """
    n = len(
        prediction
    )

    horizon = FUTURE_HORIZON

    p_retrieve = prediction[
        "p_retrieve"
    ].to_numpy(
        dtype=np.float64
    )

    p_reset = prediction[
        "p_reset"
    ].to_numpy(
        dtype=np.float64
    )

    label = prediction[
        "label"
    ].to_numpy(
        dtype=np.float64
    )

    window_index = prediction[
        "window_index"
    ].to_numpy(
        dtype=np.int64
    )

    sequence_id = prediction[
        "sequence_id"
    ].to_numpy(
        dtype=np.int64
    )

    eligible = np.zeros(
        n,
        dtype=bool,
    )

    retrieve_brier = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    reset_brier = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    future_positive_count = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    for index in range(
        n
    ):
        end = (
            index
            + horizon
            + 1
        )

        if end > n:
            continue

        positions = np.arange(
            index + 1,
            end,
        )

        expected_window_index = (
            window_index[
                index
            ]
            + np.arange(
                1,
                horizon + 1,
            )
        )

        if not np.array_equal(
            window_index[
                positions
            ],
            expected_window_index,
        ):
            continue

        if not np.all(
            sequence_id[
                positions
            ]
            == sequence_id[
                index
            ]
        ):
            continue

        future_label = label[
            positions
        ]

        retrieve_brier[
            index
        ] = float(
            np.mean(
                np.square(
                    p_retrieve[
                        positions
                    ]
                    - future_label
                )
            )
        )

        reset_brier[
            index
        ] = float(
            np.mean(
                np.square(
                    p_reset[
                        positions
                    ]
                    - future_label
                )
            )
        )

        future_positive_count[
            index
        ] = float(
            future_label.sum()
        )

        eligible[
            index
        ] = True

    signed_excess = (
        retrieve_brier
        - reset_brier
    )

    positive_excess = np.maximum(
        signed_excess,
        0.0,
    )

    ratio = (
        retrieve_brier
        + EPS
    ) / (
        reset_brier
        + EPS
    )

    log_excess_ratio = np.log(
        np.maximum(
            ratio,
            1.0,
        )
    )

    return {
        "future_endpoint_eligible":
            eligible,

        "future_retrieve_brier_h5":
            retrieve_brier,

        "future_reset_brier_h5":
            reset_brier,

        "future_signed_excess_h5":
            signed_excess,

        "future_positive_excess_h5":
            positive_excess,

        "future_ratio_h5":
            ratio,

        "future_log_excess_ratio_h5":
            log_excess_ratio,

        "future_positive_count_h5":
            future_positive_count,
    }


def align_prediction_to_cache(
    prediction: pd.DataFrame,
    cache: dict[str, Any],
) -> np.ndarray:
    lookup = pd.Series(
        np.arange(
            len(
                cache[
                    "window_index"
                ]
            )
        ),
        index=cache[
            "window_index"
        ],
    )

    positions = lookup.reindex(
        prediction[
            "window_index"
        ].to_numpy()
    )

    if positions.isna().any():
        missing = prediction.loc[
            positions.isna(),
            "window_index",
        ].tolist()

        raise RuntimeError(
            "Prediction windows missing from cache: "
            f"{missing[:20]}"
        )

    positions_array = positions.to_numpy(
        dtype=np.int64
    )

    if not np.all(
        cache[
            "eval_include"
        ][
            positions_array
        ]
    ):
        raise RuntimeError(
            "Prediction contains non-evaluation cache rows."
        )

    if np.any(
        cache[
            "is_guard_bridge"
        ][
            positions_array
        ]
    ):
        raise RuntimeError(
            "Prediction contains guard rows."
        )

    cache_label = cache[
        "label"
    ][
        positions_array
    ]

    prediction_label = prediction[
        "label"
    ].to_numpy(
        dtype=np.int8
    )

    if not np.array_equal(
        cache_label,
        prediction_label,
    ):
        raise RuntimeError(
            "Prediction/cache label mismatch."
        )

    cache_sequence = cache[
        "sequence_id"
    ][
        positions_array
    ]

    prediction_sequence = prediction[
        "sequence_id"
    ].to_numpy(
        dtype=np.int64
    )

    if not np.array_equal(
        cache_sequence,
        prediction_sequence,
    ):
        raise RuntimeError(
            "Prediction/cache sequence mismatch."
        )

    start_error = float(
        np.max(
            np.abs(
                cache[
                    "window_start_sec"
                ][
                    positions_array
                ]
                - prediction[
                    "window_start_sec"
                ].to_numpy(
                    dtype=np.float64
                )
            )
        )
    )

    end_error = float(
        np.max(
            np.abs(
                cache[
                    "window_end_sec"
                ][
                    positions_array
                ]
                - prediction[
                    "window_end_sec"
                ].to_numpy(
                    dtype=np.float64
                )
            )
        )
    )

    if start_error > 1e-4:
        raise RuntimeError(
            f"window_start_sec mismatch: {start_error}"
        )

    if end_error > 1e-4:
        raise RuntimeError(
            f"window_end_sec mismatch: {end_error}"
        )

    return positions_array


def build_recording_contract(
    *,
    split_name: str,
    prediction: pd.DataFrame,
    normalizer: tuple[
        np.ndarray,
        np.ndarray,
    ],
    pc1_direction: np.ndarray,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    patient = str(
        prediction[
            "patient"
        ].iloc[
            0
        ]
    )

    recording = str(
        prediction[
            "recording"
        ].iloc[
            0
        ]
    )

    prediction = prediction.sort_values(
        "window_index"
    ).reset_index(
        drop=True
    )

    cache = load_cache(
        patient,
        recording,
    )

    positions = align_prediction_to_cache(
        prediction,
        cache,
    )

    mean, std = normalizer

    normalized_x = normalize_x(
        cache[
            "X"
        ],
        mean,
        std,
    )

    mu_pc1 = np.einsum(
        "tnf,f->tn",
        normalized_x,
        pc1_direction,
    )

    mu_activity = normalized_x[
        :,
        :,
        ACTIVITY_INDEX,
    ]

    laplacian, graph_audit = (
        normalized_laplacian_batch(
            cache[
                "A"
            ]
        )
    )

    n_prediction = len(
        prediction
    )

    previous_cache_position = np.full(
        n_prediction,
        -1,
        dtype=np.int64,
    )

    structural_eligible = np.zeros(
        n_prediction,
        dtype=bool,
    )

    for index, current_position in enumerate(
        positions
    ):
        previous_position = (
            current_position
            - 1
        )

        if previous_position < 0:
            continue

        if (
            cache[
                "sequence_id"
            ][
                previous_position
            ]
            != cache[
                "sequence_id"
            ][
                current_position
            ]
        ):
            continue

        if (
            cache[
                "window_index"
            ][
                current_position
            ]
            - cache[
                "window_index"
            ][
                previous_position
            ]
            != 1
        ):
            continue

        previous_cache_position[
            index
        ] = previous_position

        structural_eligible[
            index
        ] = True

    operator_defect_fro = np.full(
        n_prediction,
        np.nan,
        dtype=np.float64,
    )

    raw_adjacency_drift_fro = np.full(
        n_prediction,
        np.nan,
        dtype=np.float64,
    )

    evidence_pc1_raw = np.full(
        n_prediction,
        np.nan,
        dtype=np.float64,
    )

    evidence_pc1_relative = np.full(
        n_prediction,
        np.nan,
        dtype=np.float64,
    )

    evidence_activity_raw = np.full(
        n_prediction,
        np.nan,
        dtype=np.float64,
    )

    evidence_activity_relative = np.full(
        n_prediction,
        np.nan,
        dtype=np.float64,
    )

    previous_state_pc1_norm = np.full(
        n_prediction,
        np.nan,
        dtype=np.float64,
    )

    previous_state_activity_norm = np.full(
        n_prediction,
        np.nan,
        dtype=np.float64,
    )

    eligible_indices = np.flatnonzero(
        structural_eligible
    )

    if len(
        eligible_indices
    ):
        current_positions = positions[
            eligible_indices
        ]

        previous_positions = (
            previous_cache_position[
                eligible_indices
            ]
        )

        defect = (
            laplacian[
                current_positions
            ]
            - laplacian[
                previous_positions
            ]
        )

        adjacency_drift = (
            cache[
                "A"
            ][
                current_positions
            ]
            - cache[
                "A"
            ][
                previous_positions
            ]
        )

        previous_pc1 = mu_pc1[
            previous_positions
        ]

        previous_activity = mu_activity[
            previous_positions
        ]

        omega_pc1 = np.einsum(
            "bij,bj->bi",
            defect,
            previous_pc1,
        )

        omega_activity = np.einsum(
            "bij,bj->bi",
            defect,
            previous_activity,
        )

        pc1_norm = np.linalg.norm(
            previous_pc1,
            axis=1,
        )

        activity_norm = np.linalg.norm(
            previous_activity,
            axis=1,
        )

        pc1_evidence_norm = np.linalg.norm(
            omega_pc1,
            axis=1,
        )

        activity_evidence_norm = np.linalg.norm(
            omega_activity,
            axis=1,
        )

        operator_defect_fro[
            eligible_indices
        ] = np.linalg.norm(
            defect,
            axis=(
                1,
                2,
            ),
        )

        raw_adjacency_drift_fro[
            eligible_indices
        ] = np.linalg.norm(
            adjacency_drift,
            axis=(
                1,
                2,
            ),
        )

        evidence_pc1_raw[
            eligible_indices
        ] = pc1_evidence_norm

        evidence_pc1_relative[
            eligible_indices
        ] = (
            pc1_evidence_norm
            / (
                pc1_norm
                + EPS
            )
        )

        evidence_activity_raw[
            eligible_indices
        ] = activity_evidence_norm

        evidence_activity_relative[
            eligible_indices
        ] = (
            activity_evidence_norm
            / (
                activity_norm
                + EPS
            )
        )

        previous_state_pc1_norm[
            eligible_indices
        ] = pc1_norm

        previous_state_activity_norm[
            eligible_indices
        ] = activity_norm

    future = build_future_endpoints(
        prediction
    )

    contract_eligible = (
        structural_eligible
        & future[
            "future_endpoint_eligible"
        ]
    )

    p_retrieve = prediction[
        "p_retrieve"
    ].to_numpy(
        dtype=np.float64
    )

    p_reset = prediction[
        "p_reset"
    ].to_numpy(
        dtype=np.float64
    )

    label = prediction[
        "label"
    ].to_numpy(
        dtype=np.float64
    )

    output = prediction.copy()

    output[
        "analysis_split"
    ] = split_name

    output[
        "cache_position"
    ] = positions

    output[
        "previous_cache_position"
    ] = previous_cache_position

    output[
        "structural_eligible"
    ] = structural_eligible

    output[
        "future_endpoint_eligible"
    ] = future[
        "future_endpoint_eligible"
    ]

    output[
        "contract_eligible"
    ] = contract_eligible

    output[
        "raw_adjacency_drift_fro"
    ] = raw_adjacency_drift_fro

    output[
        "operator_defect_fro"
    ] = operator_defect_fro

    output[
        "evidence_pc1_raw"
    ] = evidence_pc1_raw

    output[
        "evidence_pc1_relative"
    ] = evidence_pc1_relative

    output[
        "evidence_activity_raw"
    ] = evidence_activity_raw

    output[
        "evidence_activity_relative"
    ] = evidence_activity_relative

    output[
        "previous_state_pc1_norm"
    ] = previous_state_pc1_norm

    output[
        "previous_state_activity_norm"
    ] = previous_state_activity_norm

    output[
        "prediction_uncertainty"
    ] = (
        1.0
        - np.abs(
            2.0
            * p_retrieve
            - 1.0
        )
    )

    output[
        "branch_disagreement"
    ] = np.abs(
        p_reset
        - p_retrieve
    )

    output[
        "retrieve_confidence"
    ] = np.abs(
        2.0
        * p_retrieve
        - 1.0
    )

    output[
        "current_retrieve_brier"
    ] = np.square(
        p_retrieve
        - label
    )

    output[
        "current_reset_brier"
    ] = np.square(
        p_reset
        - label
    )

    output[
        "current_signed_excess"
    ] = (
        output[
            "current_retrieve_brier"
        ]
        - output[
            "current_reset_brier"
        ]
    )

    for key, values in future.items():
        output[
            key
        ] = values

    output[
        "log_operator_defect"
    ] = np.log1p(
        output[
            "operator_defect_fro"
        ]
    )

    output[
        "log_evidence_pc1_raw"
    ] = np.log1p(
        output[
            "evidence_pc1_raw"
        ]
    )

    output[
        "log_evidence_pc1_relative"
    ] = np.log1p(
        output[
            "evidence_pc1_relative"
        ]
    )

    output[
        "log_evidence_activity_raw"
    ] = np.log1p(
        output[
            "evidence_activity_raw"
        ]
    )

    output[
        "log_evidence_activity_relative"
    ] = np.log1p(
        output[
            "evidence_activity_relative"
        ]
    )

    audit = {
        "analysis_split":
            split_name,

        "patient":
            patient,

        "recording":
            recording,

        "prediction_rows":
            int(
                len(
                    prediction
                )
            ),

        "cache_rows":
            int(
                len(
                    cache[
                        "window_index"
                    ]
                )
            ),

        "cache_eval_rows":
            int(
                cache[
                    "eval_include"
                ].sum()
            ),

        "cache_guard_rows":
            int(
                cache[
                    "is_guard_bridge"
                ].sum()
            ),

        "structural_eligible_rows":
            int(
                structural_eligible.sum()
            ),

        "future_endpoint_eligible_rows":
            int(
                future[
                    "future_endpoint_eligible"
                ].sum()
            ),

        "contract_eligible_rows":
            int(
                contract_eligible.sum()
            ),

        "positive_windows":
            int(
                prediction[
                    "label"
                ].sum()
            ),

        "graph_audit":
            graph_audit,

        "cache_path":
            str(
                cache[
                    "path"
                ].resolve()
            ),

        "cache_sha256":
            sha256_file(
                cache[
                    "path"
                ]
            ),

        "channels":
            cache[
                "metadata"
            ].get(
                "channels"
            ),

        "feature_names":
            cache[
                "metadata"
            ].get(
                "feature_names"
            ),
    }

    return (
        output,
        audit,
    )


def build_split_contract(
    *,
    split_name: str,
    prediction_path: Path,
    normalizers: dict[
        str,
        tuple[
            np.ndarray,
            np.ndarray,
        ],
    ],
    pc1_direction: np.ndarray,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    frame = pd.read_csv(
        prediction_path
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
            f"{prediction_path} missing: {missing}"
        )

    if frame.duplicated(
        [
            "patient",
            "recording",
            "window_index",
        ]
    ).any():
        raise RuntimeError(
            f"Duplicate prediction keys: {prediction_path}"
        )

    outputs = []
    audits = []

    grouped = frame.groupby(
        [
            "patient",
            "recording",
        ],
        sort=True,
    )

    for index, (
        (
            patient,
            recording,
        ),
        group,
    ) in enumerate(
        grouped,
        start=1,
    ):
        if patient not in normalizers:
            raise RuntimeError(
                f"Missing normalizer for {patient}"
            )

        output, audit = (
            build_recording_contract(
                split_name=split_name,
                prediction=group,
                normalizer=normalizers[
                    patient
                ],
                pc1_direction=(
                    pc1_direction
                ),
            )
        )

        outputs.append(
            output
        )

        audits.append(
            audit
        )

        print(
            f"{split_name}: "
            f"{index:3d}/"
            f"{grouped.ngroups} "
            f"{patient}/{recording} "
            f"eligible="
            f"{int(output['contract_eligible'].sum())}/"
            f"{len(output)}"
        )

    contract = pd.concat(
        outputs,
        axis=0,
        ignore_index=True,
    )

    contract = contract.sort_values(
        [
            "patient",
            "recording",
            "window_index",
        ]
    ).reset_index(
        drop=True
    )

    audit_frame = pd.DataFrame(
        audits
    )

    return (
        contract,
        audit_frame,
    )


def main() -> None:
    args = parse_args()

    required_files = [
        VALIDATION_PREDICTIONS,
        TEST_PREDICTIONS,
        FORWARD_MANIFEST,
        TRAINING_SCRIPT,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                path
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

    train_recordings = (
        training_recordings()
    )

    print(
        "Train recordings:",
        len(
            train_recordings
        ),
    )

    normalizers, train_source_audit = (
        compute_patient_normalizers(
            train_recordings
        )
    )

    pca = fit_train_only_pca(
        train_recordings,
        normalizers,
    )

    pc1_direction = pca[
        "pc1_direction"
    ]

    validation_contract, validation_audit = (
        build_split_contract(
            split_name="validation",
            prediction_path=(
                VALIDATION_PREDICTIONS
            ),
            normalizers=normalizers,
            pc1_direction=(
                pc1_direction
            ),
        )
    )

    test_contract, test_audit = (
        build_split_contract(
            split_name="test",
            prediction_path=(
                TEST_PREDICTIONS
            ),
            normalizers=normalizers,
            pc1_direction=(
                pc1_direction
            ),
        )
    )

    validation_keys = set(
        zip(
            validation_contract[
                "patient"
            ],
            validation_contract[
                "recording"
            ],
        )
    )

    test_keys = set(
        zip(
            test_contract[
                "patient"
            ],
            test_contract[
                "recording"
            ],
        )
    )

    overlap = sorted(
        validation_keys
        & test_keys
    )

    if overlap:
        raise RuntimeError(
            "Validation/test recording overlap: "
            f"{overlap}"
        )

    eligible_columns = [
        "operator_defect_fro",
        "evidence_pc1_raw",
        "evidence_pc1_relative",
        "evidence_activity_raw",
        "evidence_activity_relative",
        "future_retrieve_brier_h5",
        "future_reset_brier_h5",
        "future_log_excess_ratio_h5",
    ]

    for split_name, contract in [
        (
            "validation",
            validation_contract,
        ),
        (
            "test",
            test_contract,
        ),
    ]:
        eligible = contract.loc[
            contract[
                "contract_eligible"
            ]
        ]

        if eligible.empty:
            raise RuntimeError(
                f"No eligible rows in {split_name}"
            )

        if not np.isfinite(
            eligible[
                eligible_columns
            ].to_numpy(
                dtype=np.float64
            )
        ).all():
            raise RuntimeError(
                f"Non-finite eligible values in {split_name}"
            )

    validation_contract.to_csv(
        args.out_dir
        / "validation_intertwining_contract.csv",
        index=False,
    )

    test_contract.to_csv(
        args.out_dir
        / "test_intertwining_contract.csv",
        index=False,
    )

    validation_audit.to_csv(
        args.out_dir
        / "validation_recording_audit.csv",
        index=False,
    )

    test_audit.to_csv(
        args.out_dir
        / "test_recording_audit.csv",
        index=False,
    )

    train_recordings.to_csv(
        args.out_dir
        / "train_recordings.csv",
        index=False,
    )

    train_source_audit.to_csv(
        args.out_dir
        / "train_source_audit.csv",
        index=False,
    )

    normalizer_payload = {}

    for patient, (
        mean,
        std,
    ) in normalizers.items():
        normalizer_payload[
            f"{patient}_mean"
        ] = mean

        normalizer_payload[
            f"{patient}_std"
        ] = std

    normalizer_payload[
        "pc1_direction"
    ] = pc1_direction

    normalizer_payload[
        "pc1_eigenvalues"
    ] = pca[
        "eigenvalues"
    ]

    normalizer_payload[
        "pca_global_mean"
    ] = pca[
        "global_mean"
    ]

    normalizer_payload[
        "pca_covariance"
    ] = pca[
        "covariance"
    ]

    np.savez_compressed(
        args.out_dir
        / "train_only_state_definition.npz",
        **normalizer_payload,
    )

    source_hashes = [
        {
            "role":
                "validation_predictions",

            "path":
                str(
                    VALIDATION_PREDICTIONS.resolve()
                ),

            "sha256":
                sha256_file(
                    VALIDATION_PREDICTIONS
                ),
        },
        {
            "role":
                "test_predictions",

            "path":
                str(
                    TEST_PREDICTIONS.resolve()
                ),

            "sha256":
                sha256_file(
                    TEST_PREDICTIONS
                ),
        },
        {
            "role":
                "forward_manifest",

            "path":
                str(
                    FORWARD_MANIFEST.resolve()
                ),

            "sha256":
                sha256_file(
                    FORWARD_MANIFEST
                ),
        },
        {
            "role":
                "original_training_script",

            "path":
                str(
                    TRAINING_SCRIPT.resolve()
                ),

            "sha256":
                sha256_file(
                    TRAINING_SCRIPT
                ),
        },
    ]

    pd.DataFrame(
        source_hashes
    ).to_csv(
        args.out_dir
        / "primary_source_hashes.csv",
        index=False,
    )

    summary_rows = []

    for split_name, contract in [
        (
            "validation",
            validation_contract,
        ),
        (
            "test",
            test_contract,
        ),
    ]:
        summary_rows.append(
            {
                "analysis_split":
                    split_name,

                "prediction_rows":
                    int(
                        len(
                            contract
                        )
                    ),

                "recordings":
                    int(
                        contract[
                            [
                                "patient",
                                "recording",
                            ]
                        ].drop_duplicates().shape[
                            0
                        ]
                    ),

                "patients":
                    int(
                        contract[
                            "patient"
                        ].nunique()
                    ),

                "positive_windows":
                    int(
                        contract[
                            "label"
                        ].sum()
                    ),

                "structural_eligible_rows":
                    int(
                        contract[
                            "structural_eligible"
                        ].sum()
                    ),

                "future_endpoint_eligible_rows":
                    int(
                        contract[
                            "future_endpoint_eligible"
                        ].sum()
                    ),

                "contract_eligible_rows":
                    int(
                        contract[
                            "contract_eligible"
                        ].sum()
                    ),

                "contract_eligible_fraction":
                    float(
                        contract[
                            "contract_eligible"
                        ].mean()
                    ),
            }
        )

    split_summary = pd.DataFrame(
        summary_rows
    )

    split_summary.to_csv(
        args.out_dir
        / "split_contract_summary.csv",
        index=False,
    )

    all_audits = pd.concat(
        [
            validation_audit,
            test_audit,
        ],
        axis=0,
        ignore_index=True,
    )

    channel_signatures = {
        json.dumps(
            channels,
            ensure_ascii=False,
        )
        for channels in all_audits[
            "channels"
        ]
        if isinstance(
            channels,
            list,
        )
    }

    feature_signatures = {
        json.dumps(
            features,
            ensure_ascii=False,
        )
        for features in all_audits[
            "feature_names"
        ]
        if isinstance(
            features,
            list,
        )
    }

    graph_max_asymmetry = max(
        float(
            payload[
                "maximum_raw_asymmetry"
            ]
        )
        for payload in all_audits[
            "graph_audit"
        ]
    )

    graph_min_weight = min(
        float(
            payload[
                "minimum_raw_weight"
            ]
        )
        for payload in all_audits[
            "graph_audit"
        ]
    )

    graph_max_diagonal = max(
        float(
            payload[
                "maximum_removed_diagonal"
            ]
        )
        for payload in all_audits[
            "graph_audit"
        ]
    )

    protocol = {
        "created_utc":
            utc_now(),

        "dataset":
            "CHB-MIT",

        "patients":
            PATIENTS,

        "node_count":
            N_NODES,

        "feature_count":
            N_FEATURES,

        "correspondence":
            "Stable canonical Core18 montage; P_t = I_18.",

        "operator":
            (
                "Symmetric normalized Laplacian of A after "
                "zeroing the diagonal."
            ),

        "state_definition":
            (
                "Patient-normalized node features projected "
                "onto a label-free train-only global PC1."
            ),

        "state_projection_source":
            "Train recordings only.",

        "activity_ablation":
            (
                "Patient-normalized feature index 6, matching "
                "the transformed Hjorth activity convention."
            ),

        "primary_future_horizon_windows":
            FUTURE_HORIZON,

        "nominal_stride_sec":
            2.0,

        "nominal_future_horizon_sec":
            10.0,

        "primary_future_endpoint":
            "future_log_excess_ratio_h5",

        "endpoint_definition":
            (
                "log(max((mean future retrieve Brier + eps) / "
                "(mean future reset Brier + eps), 1)); "
                "future rows t+1,...,t+5 only."
            ),

        "strict_future_condition":
            (
                "Five future prediction rows must be in the "
                "same sequence and have consecutive window indices."
            ),

        "primary_candidate_structural_scores": [
            "log_evidence_pc1_raw",
            "log_evidence_pc1_relative",
        ],

        "predeclared_structural_ablations": [
            "log_operator_defect",
            "log_evidence_activity_raw",
            "log_evidence_activity_relative",
            "raw_adjacency_drift_fro",
        ],

        "predeclared_prediction_baselines": [
            "prediction_uncertainty",
            "branch_disagreement",
        ],

        "diagnostic_non_deployable_baselines": [
            "current_retrieve_brier",
            "current_signed_excess",
        ],

        "validation_status":
            "Development and calibration split.",

        "test_status":
            (
                "Previously analyzed held-out test replay; "
                "not a fresh lockbox."
            ),

        "split_summary":
            split_summary.to_dict(
                orient="records"
            ),

        "validation_test_recording_overlap":
            overlap,

        "channel_signature_count":
            len(
                channel_signatures
            ),

        "feature_signature_count":
            len(
                feature_signatures
            ),

        "graph_audit": {
            "minimum_weight":
                graph_min_weight,

            "maximum_asymmetry":
                graph_max_asymmetry,

            "maximum_removed_diagonal":
                graph_max_diagonal,
        },

        "pc1": {
            "sample_count":
                pca[
                    "sample_count"
                ],

            "direction":
                pc1_direction.tolist(),

            "explained_variance_fraction":
                pca[
                    "pc1_explained_variance_fraction"
                ],

            "eigenvalues":
                pca[
                    "eigenvalues"
                ].tolist(),

            "sign_rule":
                pca[
                    "sign_rule"
                ],
        },

        "warning":
            (
                "This contract does not claim an exact posterior "
                "curvature certificate. It measures relational "
                "evidence incompatibility in a stable montage."
            ),
    }

    write_json(
        args.out_dir
        / "eeg_intertwining_protocol.json",
        protocol,
    )

    report = [
        "# EEG intertwining contract v1",
        "",
        "## Scope",
        "",
        (
            "CHB-MIT canonical Core18 montage with stable "
            "within-recording correspondence."
        ),
        "",
        "## Split status",
        "",
        split_summary.to_markdown(
            index=False
        ),
        "",
        "Validation and test have no overlapping recordings.",
        "",
        "The test set is a previously analyzed held-out replay, "
        "not a fresh lockbox.",
        "",
        "## Structural definition",
        "",
        r"\[",
        r"P_t=I_{18},",
        r"\qquad",
        r"D_t=L_t-L_{t-1},",
        r"\qquad",
        r"\Omega_t^-=D_t\mu_{t-1}.",
        r"\]",
        "",
        (
            "The state projection and patient normalizers use "
            "train recordings only and do not use labels."
        ),
        "",
        "## Future endpoint",
        "",
        r"\[",
        r"Y_{t,5}=",
        r"\log\max\left\{",
        r"\frac{R_{t,5}^{\mathrm{retrieve}}+\epsilon}",
        r"{R_{t,5}^{\mathrm{reset}}+\epsilon},",
        r"1",
        r"\right\}.",
        r"\]",
        "",
        (
            "Only the five strictly future, consecutive, "
            "same-sequence evaluation windows are used."
        ),
        "",
        "## Important evidence boundary",
        "",
        (
            "This real EEG contract supports an operational "
            "evidence-compatibility test. It does not establish "
            "the exact posterior curvature bound used in the "
            "controlled traffic benchmark."
        ),
    ]

    (
        args.out_dir
        / "EEG_INTERTWINING_CONTRACT.md"
    ).write_text(
        "\n".join(
            report
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 88)
    print("EEG INTERTWINING CONTRACT COMPLETE")
    print("=" * 88)

    print(
        split_summary.to_string(
            index=False
        )
    )

    print()
    print(
        "Train recordings:",
        len(
            train_recordings
        ),
    )

    print(
        "PC1 explained variance:",
        pca[
            "pc1_explained_variance_fraction"
        ],
    )

    print(
        "PC1 direction:",
        pc1_direction,
    )

    print(
        "Graph minimum weight:",
        graph_min_weight,
    )

    print(
        "Graph maximum asymmetry:",
        graph_max_asymmetry,
    )

    print(
        "Graph maximum removed diagonal:",
        graph_max_diagonal,
    )

    print(
        "Channel signature count:",
        len(
            channel_signatures
        ),
    )

    print(
        "Feature signature count:",
        len(
            feature_signatures
        ),
    )

    print(
        "\nOutput:",
        args.out_dir,
    )


if __name__ == "__main__":
    main()
