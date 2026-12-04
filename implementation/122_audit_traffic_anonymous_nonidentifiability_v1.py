from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scipy.stats import spearmanr

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


ROOT = (
    Path(__file__).resolve().parents[1]
)

GENERATOR_PATH = (
    ROOT
    / "implementation"
    / "119_build_traffic_intertwining_exact_benchmark_v2.py"
)

PRELOCKBOX_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_prelockbox"
)

PRELOCKBOX_TABLE = (
    PRELOCKBOX_ROOT
    / "episode_certificate_analysis_table.csv"
)

LOCKBOX_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_lockbox_final"
)

LOCKBOX_TABLE = (
    LOCKBOX_ROOT
    / "lockbox_episode_predictions.csv"
)

FROZEN_PROTOCOL = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_certificate_calibration_v1"
    / "frozen_protocol.json"
)

DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_anonymous_nonidentifiability_v1"
)

EPS = 1e-12

COVERAGE_GRID = np.asarray(
    [
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        1.00,
    ],
    dtype=np.float64,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit anonymous relational non-identifiability "
            "under prediction-preserving coordinate changes."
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


def load_generator(path: Path):
    spec = importlib.util.spec_from_file_location(
        "traffic_intertwining_v2",
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import generator: {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    return module


def read_json(path: Path) -> Any:
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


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
        )
        + "\n",
        encoding="utf-8",
    )


def find_compact_npz(
    root: Path,
    expected_rows: int,
) -> Path:
    """
    Locate the compact episode archive.

    Search recursively because different generator versions may
    place the archive in a subdirectory. The project artifacts are
    trusted local files, so object metadata arrays are permitted,
    although all arrays used by this audit must be numerical.
    """
    required = {
        "old_diag",
        "old_edges",
        "true_diag",
        "true_edges",
        "mu_prev",
        "mu_star",
        "anonymous_permutation",
    }

    candidates = sorted(
        root.rglob("*.npz")
    )

    if not candidates:
        raise RuntimeError(
            f"No NPZ files exist anywhere under {root}"
        )

    matches = []
    diagnostics = []

    for candidate in candidates:
        record = {
            "path": str(candidate),
            "load_error": None,
            "keys": [],
            "candidate_row_counts": {},
            "missing_required": [],
        }

        try:
            with np.load(
                candidate,
                allow_pickle=True,
            ) as archive:
                keys = set(
                    archive.files
                )

                record["keys"] = sorted(
                    keys
                )

                record["missing_required"] = sorted(
                    required - keys
                )

                for key in sorted(
                    required & keys
                ):
                    array = archive[key]

                    if array.ndim >= 1:
                        record[
                            "candidate_row_counts"
                        ][key] = int(
                            array.shape[0]
                        )

                if not required.issubset(
                    keys
                ):
                    diagnostics.append(
                        record
                    )
                    continue

                row_counts = {
                    int(
                        archive[key].shape[0]
                    )
                    for key in required
                }

                if len(row_counts) != 1:
                    record["load_error"] = (
                        "Required arrays have inconsistent "
                        f"first dimensions: {sorted(row_counts)}"
                    )

                    diagnostics.append(
                        record
                    )
                    continue

                row_count = next(
                    iter(row_counts)
                )

                if row_count == expected_rows:
                    matches.append(
                        candidate
                    )
                else:
                    record["load_error"] = (
                        f"Row count is {row_count}, "
                        f"expected {expected_rows}"
                    )

                diagnostics.append(
                    record
                )

        except Exception as exc:
            record["load_error"] = repr(
                exc
            )

            diagnostics.append(
                record
            )

    if len(matches) == 1:
        print(
            "Located compact NPZ:",
            matches[0],
        )

        return matches[0]

    print()
    print("=" * 80)
    print("NPZ SEARCH DIAGNOSTICS")
    print("=" * 80)

    for record in diagnostics:
        print()
        print("Path:", record["path"])

        if record["load_error"]:
            print(
                "Issue:",
                record["load_error"],
            )

        print(
            "Missing required keys:",
            record["missing_required"],
        )

        print(
            "Candidate row counts:",
            record["candidate_row_counts"],
        )

        print(
            "All keys:",
            record["keys"],
        )

    raise RuntimeError(
        "Expected exactly one compact NPZ with "
        f"{expected_rows} rows under {root}; "
        f"found {len(matches)} exact matches."
    )



def reconstruct_graph(
    *,
    diag: np.ndarray,
    edges: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
) -> np.ndarray:
    n_nodes = len(
        diag
    )

    graph = np.zeros(
        (
            n_nodes,
            n_nodes,
        ),
        dtype=np.float64,
    )

    graph[
        np.arange(
            n_nodes
        ),
        np.arange(
            n_nodes
        ),
    ] = np.asarray(
        diag,
        dtype=np.float64,
    )

    graph[
        edge_target,
        edge_source,
    ] = np.asarray(
        edges,
        dtype=np.float64,
    )

    return graph


def safe_spearman(
    y_true: np.ndarray,
    score: np.ndarray,
) -> float:
    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    score = np.asarray(
        score,
        dtype=np.float64,
    )

    mask = (
        np.isfinite(
            y_true
        )
        & np.isfinite(
            score
        )
    )

    y_true = y_true[
        mask
    ]

    score = score[
        mask
    ]

    if (
        len(y_true) < 3
        or np.std(
            y_true
        ) <= EPS
        or np.std(
            score
        ) <= EPS
    ):
        return float(
            "nan"
        )

    return float(
        spearmanr(
            y_true,
            score,
        ).statistic
    )


def normalized_aurc(
    y_true: np.ndarray,
    risk_score: np.ndarray,
) -> tuple[
    float,
    dict[str, float],
]:
    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    risk_score = np.asarray(
        risk_score,
        dtype=np.float64,
    )

    order = np.argsort(
        risk_score,
        kind="mergesort",
    )

    sorted_risk = y_true[
        order
    ]

    risk_values = []
    risk_at = {}

    for coverage in COVERAGE_GRID:
        count = max(
            1,
            int(
                np.ceil(
                    coverage
                    * len(
                        sorted_risk
                    )
                )
            ),
        )

        value = float(
            np.mean(
                sorted_risk[
                    :count
                ]
            )
        )

        risk_values.append(
            value
        )

        risk_at[
            f"risk_at_{int(coverage * 100)}"
        ] = value

    risk_values = np.asarray(
        risk_values,
        dtype=np.float64,
    )

    if hasattr(
        np,
        "trapezoid",
    ):
        area = float(
            np.trapezoid(
                risk_values,
                COVERAGE_GRID,
            )
        )

    else:
        area = float(
            np.trapz(
                risk_values,
                COVERAGE_GRID,
            )
        )

    width = float(
        COVERAGE_GRID[-1]
        - COVERAGE_GRID[0]
    )

    return (
        area
        / max(
            width,
            EPS,
        ),
        risk_at,
    )


def evaluate_score(
    *,
    y_continuous: np.ndarray,
    y_binary: np.ndarray,
    score: np.ndarray,
) -> dict[str, float | None]:
    score = np.asarray(
        score,
        dtype=np.float64,
    )

    aurc, risk_at = normalized_aurc(
        y_continuous,
        score,
    )

    if (
        len(
            np.unique(
                y_binary
            )
        )
        == 2
        and np.std(
            score
        )
        > EPS
    ):
        auc = float(
            roc_auc_score(
                y_binary,
                score,
            )
        )

        ap = float(
            average_precision_score(
                y_binary,
                score,
            )
        )

    else:
        auc = None
        ap = None

    return {
        "spearman":
            safe_spearman(
                y_continuous,
                score,
            ),

        "aurc":
            aurc,

        "risk_at_20":
            risk_at[
                "risk_at_20"
            ],

        "risk_at_50":
            risk_at[
                "risk_at_50"
            ],

        "risk_at_80":
            risk_at[
                "risk_at_80"
            ],

        "severe_auc":
            auc,

        "severe_ap":
            ap,
    }


def audit_dataset(
    *,
    dataset_name: str,
    table_path: Path,
    compact_path: Path,
    severe_threshold: float,
    generator,
    static_graph: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    table = pd.read_csv(
        table_path
    )

    if (
        "future_log_excess_ratio"
        not in table.columns
    ):
        eps = 1e-10

        table[
            "future_log_excess_ratio"
        ] = np.log(
            np.maximum(
                (
                    table[
                        "loss_retrieve"
                    ]
                    + eps
                )
                / (
                    table[
                        "loss_oracle_mean"
                    ]
                    + eps
                ),
                1.0,
            )
        )

    table[
        "severe_failure"
    ] = (
        table[
            "future_log_excess_ratio"
        ]
        >= severe_threshold
    ).astype(
        np.int64
    )

    required_columns = {
        "episode_id",
        "intended_regime",
        "operator_defect_fro",
        "evidence_defect_norm",
        "certificate_structural_only",
        "confidence_ensemble",
        "future_log_excess_ratio",
        "severe_failure",
        "anonymous_identity_defect_fro",
    }

    missing_columns = sorted(
        required_columns
        - set(
            table.columns
        )
    )

    if missing_columns:
        raise KeyError(
            f"{dataset_name}: missing columns "
            + ", ".join(
                missing_columns
            )
        )

    rows = []

    with np.load(
        compact_path,
        allow_pickle=False,
    ) as arrays:
        if (
            arrays[
                "mu_star"
            ].shape[0]
            != len(
                table
            )
        ):
            raise RuntimeError(
                f"{dataset_name}: table and NPZ "
                "row counts differ."
            )

        for index in range(
            len(
                table
            )
        ):
            old_graph = reconstruct_graph(
                diag=arrays[
                    "old_diag"
                ][
                    index
                ],
                edges=arrays[
                    "old_edges"
                ][
                    index
                ],
                edge_target=edge_target,
                edge_source=edge_source,
            )

            true_graph = reconstruct_graph(
                diag=arrays[
                    "true_diag"
                ][
                    index
                ],
                edges=arrays[
                    "true_edges"
                ][
                    index
                ],
                edge_target=edge_target,
                edge_source=edge_source,
            )

            mu_prev = np.asarray(
                arrays[
                    "mu_prev"
                ][
                    index
                ],
                dtype=np.float64,
            )

            mu_star = np.asarray(
                arrays[
                    "mu_star"
                ][
                    index
                ],
                dtype=np.float64,
            )

            permutation = np.asarray(
                arrays[
                    "anonymous_permutation"
                ][
                    index
                ],
                dtype=np.int64,
            )

            q = generator.permutation_matrix(
                permutation
            )

            # For Q[i, p(i)] = 1:
            #
            # Q A Q^T = A[p, p]
            # Q x = x[p].
            row_to_column = np.argmax(
                q,
                axis=1,
            )

            old_laplacian = (
                generator.normalized_laplacian(
                    old_graph
                )
            )

            true_laplacian = (
                generator.normalized_laplacian(
                    true_graph
                )
            )

            original_defect = (
                true_laplacian
                - old_laplacian
            )

            anonymous_laplacian = (
                true_laplacian[
                    np.ix_(
                        row_to_column,
                        row_to_column,
                    )
                ]
            )

            # Wrong assumption: current anonymous coordinates
            # are treated as though they were aligned with the
            # previous sensor coordinates.
            identity_transport_defect = (
                anonymous_laplacian
                - old_laplacian
            )

            correct_omega = (
                original_defect
                @ mu_prev
            )

            identity_transport_omega = (
                identity_transport_defect
                @ mu_prev
            )

            correct_defect_fro = float(
                np.linalg.norm(
                    original_defect,
                    ord="fro",
                )
            )

            anonymous_identity_defect_fro = float(
                np.linalg.norm(
                    identity_transport_defect,
                    ord="fro",
                )
            )

            correct_evidence_norm = float(
                np.linalg.norm(
                    correct_omega
                )
            )

            anonymous_identity_evidence_norm = float(
                np.linalg.norm(
                    identity_transport_omega
                )
            )

            # =================================================
            # Matched prediction experiment
            #
            # The stable-coordinate and anonymous-coordinate
            # systems generate exactly the same predictions
            # after transforming state and prediction head by Q.
            # =================================================

            anonymous_graph = (
                true_graph[
                    np.ix_(
                        row_to_column,
                        row_to_column,
                    )
                ]
            )

            episode_id = int(
                table.iloc[
                    index
                ][
                    "episode_id"
                ]
            )

            head_rng = np.random.default_rng(
                8_000_003
                + episode_id
            )

            head = head_rng.normal(
                size=len(
                    mu_star
                )
            )

            head /= max(
                float(
                    np.linalg.norm(
                        head
                    )
                ),
                EPS,
            )

            anonymous_head = head[
                row_to_column
            ]

            stable_state = (
                mu_star.copy()
            )

            anonymous_state = (
                mu_star[
                    row_to_column
                ].copy()
            )

            maximum_state_error = 0.0
            maximum_prediction_error = 0.0

            for _ in range(
                3
            ):
                stable_state = (
                    true_graph
                    @ stable_state
                )

                anonymous_state = (
                    anonymous_graph
                    @ anonymous_state
                )

                transformed_stable = (
                    stable_state[
                        row_to_column
                    ]
                )

                state_error = float(
                    np.max(
                        np.abs(
                            anonymous_state
                            - transformed_stable
                        )
                    )
                )

                stable_prediction = float(
                    head
                    @ stable_state
                )

                anonymous_prediction = float(
                    anonymous_head
                    @ anonymous_state
                )

                prediction_error = abs(
                    stable_prediction
                    - anonymous_prediction
                )

                maximum_state_error = max(
                    maximum_state_error,
                    state_error,
                )

                maximum_prediction_error = max(
                    maximum_prediction_error,
                    prediction_error,
                )

            source_row = table.iloc[
                index
            ]

            rows.append(
                {
                    "dataset":
                        dataset_name,

                    "episode_id":
                        episode_id,

                    "intended_regime":
                        source_row[
                            "intended_regime"
                        ],

                    "future_log_excess_ratio":
                        float(
                            source_row[
                                "future_log_excess_ratio"
                            ]
                        ),

                    "severe_failure":
                        int(
                            source_row[
                                "severe_failure"
                            ]
                        ),

                    "negative_confidence":
                        float(
                            -source_row[
                                "confidence_ensemble"
                            ]
                        ),

                    "structural_certificate":
                        float(
                            np.log1p(
                                max(
                                    float(
                                        source_row[
                                            "certificate_structural_only"
                                        ]
                                    ),
                                    0.0,
                                )
                            )
                        ),

                    "correct_operator_defect":
                        float(
                            np.log1p(
                                max(
                                    correct_defect_fro,
                                    0.0,
                                )
                            )
                        ),

                    "correct_evidence_defect":
                        float(
                            np.log1p(
                                max(
                                    correct_evidence_norm,
                                    0.0,
                                )
                            )
                        ),

                    "anonymous_identity_operator_defect":
                        float(
                            np.log1p(
                                max(
                                    anonymous_identity_defect_fro,
                                    0.0,
                                )
                            )
                        ),

                    "anonymous_identity_evidence_defect":
                        float(
                            np.log1p(
                                max(
                                    anonymous_identity_evidence_norm,
                                    0.0,
                                )
                            )
                        ),

                    "correct_operator_defect_raw":
                        correct_defect_fro,

                    "anonymous_identity_operator_defect_raw":
                        anonymous_identity_defect_fro,

                    "correct_evidence_defect_raw":
                        correct_evidence_norm,

                    "anonymous_identity_evidence_defect_raw":
                        anonymous_identity_evidence_norm,

                    "operator_reconstruction_error":
                        abs(
                            correct_defect_fro
                            - float(
                                source_row[
                                    "operator_defect_fro"
                                ]
                            )
                        ),

                    "evidence_reconstruction_error":
                        abs(
                            correct_evidence_norm
                            - float(
                                source_row[
                                    "evidence_defect_norm"
                                ]
                            )
                        ),

                    "anonymous_csv_reconstruction_error":
                        abs(
                            anonymous_identity_defect_fro
                            - float(
                                source_row[
                                    "anonymous_identity_defect_fro"
                                ]
                            )
                        ),

                    "prediction_state_equivariance_error":
                        maximum_state_error,

                    "prediction_scalar_invariance_error":
                        maximum_prediction_error,
                }
            )

            if (
                index == 0
                or (index + 1) % 160 == 0
                or index + 1 == len(
                    table
                )
            ):
                print(
                    f"{dataset_name}: "
                    f"{index + 1:4d}/"
                    f"{len(table)}"
                )

    audit = pd.DataFrame(
        rows
    )

    y_continuous = audit[
        "future_log_excess_ratio"
    ].to_numpy(
        dtype=np.float64
    )

    y_binary = audit[
        "severe_failure"
    ].to_numpy(
        dtype=np.int64
    )

    score_columns = {
        "negative_confidence":
            "negative_confidence",

        "structural_certificate":
            "structural_certificate",

        "correct_operator_defect":
            "correct_operator_defect",

        "correct_evidence_defect":
            "correct_evidence_defect",

        "anonymous_identity_operator_defect":
            "anonymous_identity_operator_defect",

        "anonymous_identity_evidence_defect":
            "anonymous_identity_evidence_defect",
    }

    score_metrics = {}

    for score_name, column in (
        score_columns.items()
    ):
        score_metrics[
            score_name
        ] = evaluate_score(
            y_continuous=y_continuous,
            y_binary=y_binary,
            score=audit[
                column
            ].to_numpy(
                dtype=np.float64
            ),
        )

    structural_change = (
        ~audit[
            "intended_regime"
        ].eq(
            "retrieve"
        )
    ).astype(
        np.int64
    )

    structural_change_metrics = {}

    for score_name in [
        "correct_operator_defect",
        "correct_evidence_defect",
        "anonymous_identity_operator_defect",
        "anonymous_identity_evidence_defect",
    ]:
        score = audit[
            score_name
        ].to_numpy(
            dtype=np.float64
        )

        structural_change_metrics[
            score_name
        ] = {
            "auc": float(
                roc_auc_score(
                    structural_change,
                    score,
                )
            ),

            "average_precision": float(
                average_precision_score(
                    structural_change,
                    score,
                )
            ),
        }

    retrieve = audit.loc[
        audit[
            "intended_regime"
        ].eq(
            "retrieve"
        )
    ]

    summary = {
        "dataset":
            dataset_name,

        "n":
            int(
                len(
                    audit
                )
            ),

        "severe_count":
            int(
                audit[
                    "severe_failure"
                ].sum()
            ),

        "maximum_prediction_state_equivariance_error":
            float(
                audit[
                    "prediction_state_equivariance_error"
                ].max()
            ),

        "maximum_prediction_scalar_invariance_error":
            float(
                audit[
                    "prediction_scalar_invariance_error"
                ].max()
            ),

        "maximum_operator_reconstruction_error":
            float(
                audit[
                    "operator_reconstruction_error"
                ].max()
            ),

        "maximum_evidence_reconstruction_error":
            float(
                audit[
                    "evidence_reconstruction_error"
                ].max()
            ),

        "maximum_anonymous_csv_reconstruction_error":
            float(
                audit[
                    "anonymous_csv_reconstruction_error"
                ].max()
            ),

        "retrieve_correct_operator_defect_max":
            float(
                retrieve[
                    "correct_operator_defect_raw"
                ].max()
            ),

        "retrieve_anonymous_identity_operator_defect_mean":
            float(
                retrieve[
                    "anonymous_identity_operator_defect_raw"
                ].mean()
            ),

        "retrieve_anonymous_identity_operator_defect_min":
            float(
                retrieve[
                    "anonymous_identity_operator_defect_raw"
                ].min()
            ),

        "retrieve_identity_false_alarm_fraction_at_1e_minus_6":
            float(
                retrieve[
                    "anonymous_identity_operator_defect_raw"
                ].gt(
                    1e-6
                ).mean()
            ),

        "score_metrics":
            score_metrics,

        "structural_change_metrics":
            structural_change_metrics,
    }

    # Exact theorem and reconstruction checks.
    assert (
        summary[
            "maximum_prediction_state_equivariance_error"
        ]
        <= 5e-5
    )

    assert (
        summary[
            "maximum_prediction_scalar_invariance_error"
        ]
        <= 5e-5
    )

    assert (
        summary[
            "maximum_operator_reconstruction_error"
        ]
        <= 5e-5
    )

    assert (
        summary[
            "maximum_evidence_reconstruction_error"
        ]
        <= 5e-5
    )

    assert (
        summary[
            "maximum_anonymous_csv_reconstruction_error"
        ]
        <= 5e-5
    )

    assert (
        summary[
            "retrieve_correct_operator_defect_max"
        ]
        <= 5e-6
    )

    return (
        audit,
        summary,
    )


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

    generator = load_generator(
        GENERATOR_PATH
    )

    protocol = read_json(
        FROZEN_PROTOCOL
    )

    severe_threshold = float(
        protocol[
            "severe_failure_threshold"
        ]
    )

    config = generator.Config(
        seed=20260717
    )

    contract = generator.load_contract(
        generator.CONTRACT_PATH,
        generator.METADATA_PATH,
        config,
    )

    static_graph = contract[
        "static_graph"
    ]

    edge_target, edge_source = (
        generator.edge_support(
            static_graph
        )
    )

    prelockbox_rows = len(
        pd.read_csv(
            PRELOCKBOX_TABLE,
            usecols=[
                "episode_id"
            ],
        )
    )

    lockbox_rows = len(
        pd.read_csv(
            LOCKBOX_TABLE,
            usecols=[
                "episode_id"
            ],
        )
    )

    prelockbox_npz = find_compact_npz(
        PRELOCKBOX_ROOT,
        prelockbox_rows,
    )

    lockbox_npz = find_compact_npz(
        LOCKBOX_ROOT,
        lockbox_rows,
    )

    print(
        "Pre-lockbox NPZ:",
        prelockbox_npz,
    )

    print(
        "Lockbox NPZ:",
        lockbox_npz,
    )

    prelockbox_audit, prelockbox_summary = (
        audit_dataset(
            dataset_name="prelockbox",
            table_path=PRELOCKBOX_TABLE,
            compact_path=prelockbox_npz,
            severe_threshold=severe_threshold,
            generator=generator,
            static_graph=static_graph,
            edge_target=edge_target,
            edge_source=edge_source,
        )
    )

    lockbox_audit, lockbox_summary = (
        audit_dataset(
            dataset_name="lockbox_posthoc_theorem_audit",
            table_path=LOCKBOX_TABLE,
            compact_path=lockbox_npz,
            severe_threshold=severe_threshold,
            generator=generator,
            static_graph=static_graph,
            edge_target=edge_target,
            edge_source=edge_source,
        )
    )

    combined = pd.concat(
        [
            prelockbox_audit,
            lockbox_audit,
        ],
        axis=0,
        ignore_index=True,
    )

    combined.to_csv(
        args.out_dir
        / "anonymous_nonidentifiability_episode_audit.csv",
        index=False,
    )

    write_json(
        args.out_dir
        / "prelockbox_anonymous_summary.json",
        prelockbox_summary,
    )

    write_json(
        args.out_dir
        / "lockbox_posthoc_anonymous_summary.json",
        lockbox_summary,
    )

    write_json(
        args.out_dir
        / "combined_summary.json",
        {
            "status": (
                "Deterministic theorem audit. "
                "The lockbox portion is explicitly post hoc "
                "because the primary lockbox had already been opened."
            ),
            "severe_threshold":
                severe_threshold,
            "prelockbox":
                prelockbox_summary,
            "lockbox_posthoc":
                lockbox_summary,
        },
    )

    report_lines = [
        "# Anonymous non-identifiability audit",
        "",
        (
            "This is a deterministic theorem audit. "
            "The lockbox component is labeled post hoc and is "
            "not added to the preregistered primary lockbox claims."
        ),
        "",
        "## Prediction equivalence",
        "",
        (
            "- Pre-lockbox maximum scalar prediction error: "
            f"{prelockbox_summary['maximum_prediction_scalar_invariance_error']:.12e}"
        ),
        (
            "- Post-hoc lockbox maximum scalar prediction error: "
            f"{lockbox_summary['maximum_prediction_scalar_invariance_error']:.12e}"
        ),
        "",
        "## Retrieve false structural alarms under identity transport",
        "",
        (
            "- Pre-lockbox correct retrieve defect max: "
            f"{prelockbox_summary['retrieve_correct_operator_defect_max']:.12e}"
        ),
        (
            "- Pre-lockbox anonymous identity-defect mean: "
            f"{prelockbox_summary['retrieve_anonymous_identity_operator_defect_mean']:.8f}"
        ),
        (
            "- Pre-lockbox identity false-alarm fraction: "
            f"{prelockbox_summary['retrieve_identity_false_alarm_fraction_at_1e_minus_6']:.6f}"
        ),
        (
            "- Post-hoc lockbox anonymous identity-defect mean: "
            f"{lockbox_summary['retrieve_anonymous_identity_operator_defect_mean']:.8f}"
        ),
        (
            "- Post-hoc lockbox identity false-alarm fraction: "
            f"{lockbox_summary['retrieve_identity_false_alarm_fraction_at_1e_minus_6']:.6f}"
        ),
        "",
        "## Interpretation",
        "",
        (
            "Prediction behavior is invariant under the anonymous "
            "coordinate transformation, but the transport defect is "
            "not identifiable without the correspondence Q. Treating "
            "anonymous coordinates as aligned creates large spurious "
            "defects even for exact retrieve episodes."
        ),
    ]

    (
        args.out_dir
        / "ANONYMOUS_AUDIT_REPORT.md"
    ).write_text(
        "\n".join(
            report_lines
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("ANONYMOUS NON-IDENTIFIABILITY AUDIT COMPLETE")
    print("=" * 80)

    for name, summary in [
        (
            "PRELOCKBOX",
            prelockbox_summary,
        ),
        (
            "LOCKBOX POSTHOC",
            lockbox_summary,
        ),
    ]:
        print()
        print(name)

        print(
            "prediction invariance error:",
            summary[
                "maximum_prediction_scalar_invariance_error"
            ],
        )

        print(
            "retrieve correct defect max:",
            summary[
                "retrieve_correct_operator_defect_max"
            ],
        )

        print(
            "retrieve anonymous defect mean:",
            summary[
                "retrieve_anonymous_identity_operator_defect_mean"
            ],
        )

        print(
            "retrieve identity false-alarm fraction:",
            summary[
                "retrieve_identity_false_alarm_fraction_at_1e_minus_6"
            ],
        )

        print(
            "\nSevere-failure score metrics:"
        )

        metrics_frame = pd.DataFrame(
            summary[
                "score_metrics"
            ]
        ).T

        print(
            metrics_frame[
                [
                    "spearman",
                    "aurc",
                    "risk_at_50",
                    "severe_auc",
                    "severe_ap",
                ]
            ].to_string()
        )

        print(
            "\nStructural-change identification:"
        )

        print(
            pd.DataFrame(
                summary[
                    "structural_change_metrics"
                ]
            ).T.to_string()
        )

    print(
        "\nOutput:",
        args.out_dir,
    )


if __name__ == "__main__":
    main()
