from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = (
    Path(__file__).resolve().parents[1]
)

DEFAULT_OUT = (
    ROOT
    / "results"
    / "synthetic"
    / "intertwining_theorem_suite_v1"
)

SEED = 20260718
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run exact synthetic theorem-aligned experiments "
            "for intertwining reliability."
        )
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--nodes",
        type=int,
        default=32,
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


def spectral_norm(
    matrix: np.ndarray,
) -> float:
    return float(
        np.linalg.norm(
            matrix,
            ord=2,
        )
    )


def unit_vector(
    vector: np.ndarray,
) -> np.ndarray:
    norm = float(
        np.linalg.norm(
            vector
        )
    )

    if norm <= EPS:
        raise RuntimeError(
            "Cannot normalize a zero vector."
        )

    return (
        vector
        / norm
    )


def permutation_matrix(
    permutation: np.ndarray,
) -> np.ndarray:
    n = len(
        permutation
    )

    return np.eye(
        n,
        dtype=np.float64,
    )[
        permutation
    ]


def random_laplacian(
    n: int,
    rng: np.random.Generator,
    edge_probability: float = 0.15,
) -> np.ndarray:
    """
    Create a symmetric normalized graph Laplacian.

    A weighted ring is always included so every node has
    positive degree.
    """
    adjacency = np.zeros(
        (
            n,
            n,
        ),
        dtype=np.float64,
    )

    upper_mask = (
        rng.random(
            (
                n,
                n,
            )
        )
        < edge_probability
    )

    upper_mask = np.triu(
        upper_mask,
        k=1,
    )

    upper_weights = rng.uniform(
        0.05,
        1.0,
        size=(
            n,
            n,
        ),
    )

    upper = np.where(
        upper_mask,
        upper_weights,
        0.0,
    )

    adjacency += (
        upper
        + upper.T
    )

    for i in range(
        n
    ):
        j = (
            i + 1
        ) % n

        weight = float(
            rng.uniform(
                0.25,
                1.0,
            )
        )

        adjacency[i, j] += (
            weight
        )

        adjacency[j, i] += (
            weight
        )

    degree = adjacency.sum(
        axis=1
    )

    inverse_sqrt_degree = (
        1.0
        / np.sqrt(
            np.maximum(
                degree,
                EPS,
            )
        )
    )

    normalized_adjacency = (
        inverse_sqrt_degree[:, None]
        * adjacency
        * inverse_sqrt_degree[None, :]
    )

    laplacian = (
        np.eye(
            n,
            dtype=np.float64,
        )
        - normalized_adjacency
    )

    return (
        0.5
        * (
            laplacian
            + laplacian.T
        )
    )


def random_matrix_with_spectral_norm(
    n: int,
    target_norm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    matrix = rng.normal(
        size=(
            n,
            n,
        )
    )

    current_norm = spectral_norm(
        matrix
    )

    return (
        matrix
        * target_norm
        / max(
            current_norm,
            EPS,
        )
    )


def random_vector_with_norm(
    n: int,
    target_norm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    vector = unit_vector(
        rng.normal(
            size=n
        )
    )

    return (
        target_norm
        * vector
    )


# ============================================================
# E1–E2: exact transport and anonymous non-identifiability
# ============================================================

def run_exact_anonymous_experiment(
    *,
    trials: int,
    nodes: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows = []

    for trial in range(
        trials
    ):
        l_prev = random_laplacian(
            nodes,
            rng,
        )

        permutation = rng.permutation(
            nodes
        )

        q = permutation_matrix(
            permutation
        )

        l_curr = (
            q
            @ l_prev
            @ q.T
        )

        correct_transport = (
            q
        )

        correct_defect = (
            l_curr
            @ correct_transport
            - correct_transport
            @ l_prev
        )

        identity_defect = (
            l_curr
            - l_prev
        )

        mu_prev = rng.normal(
            size=nodes
        )

        mu_curr = (
            q
            @ mu_prev
        )

        prediction_head = unit_vector(
            rng.normal(
                size=nodes
            )
        )

        anonymous_head = (
            q
            @ prediction_head
        )

        stable_prediction = float(
            prediction_head
            @ mu_prev
        )

        anonymous_prediction = float(
            anonymous_head
            @ mu_curr
        )

        correct_omega = (
            correct_defect
            @ mu_prev
        )

        identity_omega = (
            identity_defect
            @ mu_prev
        )

        rows.append(
            {
                "trial":
                    trial,

                "correct_defect_fro":
                    float(
                        np.linalg.norm(
                            correct_defect,
                            ord="fro",
                        )
                    ),

                "identity_defect_fro":
                    float(
                        np.linalg.norm(
                            identity_defect,
                            ord="fro",
                        )
                    ),

                "correct_omega_norm":
                    float(
                        np.linalg.norm(
                            correct_omega
                        )
                    ),

                "identity_omega_norm":
                    float(
                        np.linalg.norm(
                            identity_omega
                        )
                    ),

                "prediction_invariance_error":
                    abs(
                        stable_prediction
                        - anonymous_prediction
                    ),

                "state_transport_error":
                    float(
                        np.max(
                            np.abs(
                                mu_curr
                                - q @ mu_prev
                            )
                        )
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# E3: perturbation stability
# ============================================================

def run_perturbation_experiment(
    *,
    trials: int,
    nodes: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    noise_scales = [
        1e-5,
        3e-5,
        1e-4,
        3e-4,
        1e-3,
        3e-3,
        1e-2,
        3e-2,
        1e-1,
    ]

    repetitions = max(
        50,
        trials // 3,
    )

    rows = []

    for noise_scale in noise_scales:
        for repetition in range(
            repetitions
        ):
            l_prev = random_laplacian(
                nodes,
                rng,
            )

            l_curr = random_laplacian(
                nodes,
                rng,
            )

            q = permutation_matrix(
                rng.permutation(
                    nodes
                )
            )

            transport = (
                q
            )

            defect = (
                l_curr
                @ transport
                - transport
                @ l_prev
            )

            e_prev = (
                random_matrix_with_spectral_norm(
                    nodes,
                    noise_scale,
                    rng,
                )
            )

            e_curr = (
                random_matrix_with_spectral_norm(
                    nodes,
                    noise_scale,
                    rng,
                )
            )

            e_transport = (
                random_matrix_with_spectral_norm(
                    nodes,
                    noise_scale,
                    rng,
                )
            )

            l_prev_hat = (
                l_prev
                + e_prev
            )

            l_curr_hat = (
                l_curr
                + e_curr
            )

            transport_hat = (
                transport
                + e_transport
            )

            defect_hat = (
                l_curr_hat
                @ transport_hat
                - transport_hat
                @ l_prev_hat
            )

            defect_error = spectral_norm(
                defect_hat
                - defect
            )

            # Exact first- and second-order expansion:
            #
            # Dhat-D =
            # E1 P + L1 F + E1 F
            # - F L0 - P E0 - F E0.
            perturbation_bound = (
                spectral_norm(
                    e_curr
                )
                * spectral_norm(
                    transport
                )

                + spectral_norm(
                    l_curr
                )
                * spectral_norm(
                    e_transport
                )

                + spectral_norm(
                    e_curr
                )
                * spectral_norm(
                    e_transport
                )

                + spectral_norm(
                    e_transport
                )
                * spectral_norm(
                    l_prev
                )

                + spectral_norm(
                    transport
                )
                * spectral_norm(
                    e_prev
                )

                + spectral_norm(
                    e_transport
                )
                * spectral_norm(
                    e_prev
                )
            )

            mu = rng.normal(
                size=nodes
            )

            mu_error = random_vector_with_norm(
                nodes,
                noise_scale
                * max(
                    float(
                        np.linalg.norm(
                            mu
                        )
                    ),
                    1.0,
                ),
                rng,
            )

            mu_hat = (
                mu
                + mu_error
            )

            omega = (
                defect
                @ mu
            )

            omega_hat = (
                defect_hat
                @ mu_hat
            )

            omega_error = float(
                np.linalg.norm(
                    omega_hat
                    - omega
                )
            )

            omega_bound = (
                defect_error
                * float(
                    np.linalg.norm(
                        mu
                    )
                )

                + spectral_norm(
                    defect_hat
                )
                * float(
                    np.linalg.norm(
                        mu_error
                    )
                )
            )

            rows.append(
                {
                    "noise_scale":
                        noise_scale,

                    "repetition":
                        repetition,

                    "defect_error":
                        defect_error,

                    "defect_bound":
                        perturbation_bound,

                    "defect_bound_pass":
                        int(
                            defect_error
                            <= perturbation_bound
                            + 1e-10
                        ),

                    "defect_bound_ratio":
                        defect_error
                        / max(
                            perturbation_bound,
                            EPS,
                        ),

                    "omega_error":
                        omega_error,

                    "omega_bound":
                        omega_bound,

                    "omega_bound_pass":
                        int(
                            omega_error
                            <= omega_bound
                            + 1e-10
                        ),

                    "omega_bound_ratio":
                        omega_error
                        / max(
                            omega_bound,
                            EPS,
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# E4: posterior bounds, cancellation, and curvature
# ============================================================

def orthogonal_component(
    *,
    reference: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    direction = rng.normal(
        size=len(
            reference
        )
    )

    denominator = max(
        float(
            reference
            @ reference
        ),
        EPS,
    )

    direction = (
        direction
        - (
            float(
                direction
                @ reference
            )
            / denominator
        )
        * reference
    )

    return unit_vector(
        direction
    )


def run_posterior_experiment(
    *,
    trials: int,
    nodes: int,
    rng: np.random.Generator,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    cancellation_ratios = [
        0.0,
        0.25,
        0.50,
        0.75,
        0.90,
        1.00,
        1.10,
        1.25,
    ]

    generic_rows = []

    repetitions = max(
        50,
        trials // 2,
    )

    for cancellation_ratio in (
        cancellation_ratios
    ):
        for repetition in range(
            repetitions
        ):
            curvature_min = float(
                np.exp(
                    rng.uniform(
                        math.log(
                            0.25
                        ),
                        math.log(
                            2.0
                        ),
                    )
                )
            )

            curvature_max = (
                4.0
                * curvature_min
            )

            h_diag = rng.uniform(
                curvature_min,
                curvature_max,
                size=nodes,
            )

            z_norm = float(
                np.exp(
                    rng.uniform(
                        math.log(
                            0.1
                        ),
                        math.log(
                            3.0
                        ),
                    )
                )
            )

            z = random_vector_with_norm(
                nodes,
                z_norm,
                rng,
            )

            perpendicular = (
                orthogonal_component(
                    reference=z,
                    rng=rng,
                )
            )

            # b contains a tunable cancelling component plus
            # a small orthogonal nuisance component.
            b = (
                -cancellation_ratio
                * z
                + 0.10
                * z_norm
                * perpendicular
            )

            gradient = (
                b
                + z
            )

            displacement = (
                gradient
                / h_diag
            )

            gradient_norm = float(
                np.linalg.norm(
                    gradient
                )
            )

            displacement_norm = float(
                np.linalg.norm(
                    displacement
                )
            )

            lower_bound = (
                gradient_norm
                / curvature_max
            )

            upper_bound = (
                gradient_norm
                / curvature_min
            )

            dominance_lower = (
                max(
                    float(
                        np.linalg.norm(
                            z
                        )
                        - np.linalg.norm(
                            b
                        )
                    ),
                    0.0,
                )
                / curvature_max
            )

            structural_only_upper = (
                float(
                    np.linalg.norm(
                        z
                    )
                )
                / curvature_min
            )

            decomposed_upper = (
                float(
                    np.linalg.norm(
                        z
                    )
                    + np.linalg.norm(
                        b
                    )
                )
                / curvature_min
            )

            prediction_head = unit_vector(
                rng.normal(
                    size=nodes
                )
            )

            scalar_risk = abs(
                float(
                    prediction_head
                    @ displacement
                )
            )

            generic_rows.append(
                {
                    "cancellation_ratio":
                        cancellation_ratio,

                    "repetition":
                        repetition,

                    "curvature_min":
                        curvature_min,

                    "curvature_max":
                        curvature_max,

                    "z_norm":
                        float(
                            np.linalg.norm(
                                z
                            )
                        ),

                    "b_norm":
                        float(
                            np.linalg.norm(
                                b
                            )
                        ),

                    "gradient_norm":
                        gradient_norm,

                    "posterior_displacement":
                        displacement_norm,

                    "posterior_lower":
                        lower_bound,

                    "posterior_upper":
                        upper_bound,

                    "dominance_lower":
                        dominance_lower,

                    "structural_only_upper":
                        structural_only_upper,

                    "decomposed_upper":
                        decomposed_upper,

                    "scalar_risk":
                        scalar_risk,

                    "posterior_bound_pass":
                        int(
                            lower_bound
                            <= displacement_norm
                            + 1e-10
                            and displacement_norm
                            <= upper_bound
                            + 1e-10
                        ),

                    "dominance_bound_pass":
                        int(
                            dominance_lower
                            <= displacement_norm
                            + 1e-10
                        ),

                    "risk_bound_pass":
                        int(
                            scalar_risk
                            <= displacement_norm
                            + 1e-10
                        ),

                    "structural_over_exact_ratio":
                        structural_only_upper
                        / max(
                            upper_bound,
                            EPS,
                        ),
                }
            )

    curvature_rows = []

    curvature_values = [
        0.125,
        0.25,
        0.50,
        1.0,
        2.0,
        4.0,
        8.0,
    ]

    fixed_gradient = random_vector_with_norm(
        nodes,
        1.0,
        rng,
    )

    for curvature in curvature_values:
        displacement = (
            fixed_gradient
            / curvature
        )

        curvature_rows.append(
            {
                "curvature":
                    curvature,

                "gradient_norm":
                    float(
                        np.linalg.norm(
                            fixed_gradient
                        )
                    ),

                "posterior_displacement":
                    float(
                        np.linalg.norm(
                            displacement
                        )
                    ),

                "curvature_times_displacement":
                    float(
                        curvature
                        * np.linalg.norm(
                            displacement
                        )
                    ),
            }
        )

    return (
        pd.DataFrame(
            generic_rows
        ),
        pd.DataFrame(
            curvature_rows
        ),
    )


# ============================================================
# E5: reliability and action utility are distinct objects
# ============================================================

def action_name(
    index: int,
) -> str:
    return [
        "retrieve",
        "repair",
        "reset",
    ][index]


def run_utility_separation_experiment(
    *,
    trials: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Construct paired environments with exactly the same reliability
    certificate but different action-cost structures.

    The certificate is therefore insufficient to determine the
    utility-optimal action without the utility context.
    """
    certificate = rng.uniform(
        0.0,
        1.0,
        size=trials,
    )

    rows = []

    for pair_id, value in enumerate(
        certificate
    ):
        # Context A:
        # retrieval is cheap for small defect; repair dominates
        # after the reliability degradation becomes substantial.
        losses_a = np.asarray(
            [
                0.05
                + 1.20
                * value,

                0.22
                + 0.35
                * value,

                0.55
                + 0.05
                * value,
            ],
            dtype=np.float64,
        )

        # Context B:
        # the external action costs differ, while the structural
        # reliability certificate is exactly unchanged.
        losses_b = np.asarray(
            [
                0.18
                + 0.80
                * value,

                0.05
                + 0.55
                * value,

                0.10
                + 0.10
                * value,
            ],
            dtype=np.float64,
        )

        oracle_a = int(
            np.argmin(
                losses_a
            )
        )

        oracle_b = int(
            np.argmin(
                losses_b
            )
        )

        for context, losses, oracle in [
            (
                "A",
                losses_a,
                oracle_a,
            ),
            (
                "B",
                losses_b,
                oracle_b,
            ),
        ]:
            sorted_losses = np.sort(
                losses
            )

            rows.append(
                {
                    "pair_id":
                        pair_id,

                    "utility_context":
                        context,

                    "certificate":
                        value,

                    "loss_retrieve":
                        float(
                            losses[0]
                        ),

                    "loss_repair":
                        float(
                            losses[1]
                        ),

                    "loss_reset":
                        float(
                            losses[2]
                        ),

                    "oracle_action":
                        action_name(
                            oracle
                        ),

                    "oracle_margin":
                        float(
                            sorted_losses[1]
                            - sorted_losses[0]
                        ),

                    "paired_oracle_changed":
                        int(
                            oracle_a
                            != oracle_b
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


def summarize_results(
    *,
    exact: pd.DataFrame,
    perturbation: pd.DataFrame,
    posterior: pd.DataFrame,
    curvature: pd.DataFrame,
    utility: pd.DataFrame,
) -> dict[str, Any]:
    exact_summary = {
        "trials":
            int(
                len(
                    exact
                )
            ),

        "maximum_correct_defect":
            float(
                exact[
                    "correct_defect_fro"
                ].max()
            ),

        "maximum_correct_omega":
            float(
                exact[
                    "correct_omega_norm"
                ].max()
            ),

        "maximum_prediction_invariance_error":
            float(
                exact[
                    "prediction_invariance_error"
                ].max()
            ),

        "identity_false_alarm_fraction":
            float(
                exact[
                    "identity_defect_fro"
                ].gt(
                    1e-8
                ).mean()
            ),

        "identity_defect_mean":
            float(
                exact[
                    "identity_defect_fro"
                ].mean()
            ),
    }

    perturbation_grouped = (
        perturbation.groupby(
            "noise_scale"
        )
        .agg(
            defect_error_mean=(
                "defect_error",
                "mean",
            ),
            defect_bound_mean=(
                "defect_bound",
                "mean",
            ),
            omega_error_mean=(
                "omega_error",
                "mean",
            ),
            omega_bound_mean=(
                "omega_bound",
                "mean",
            ),
        )
        .reset_index()
    )

    positive = (
        perturbation_grouped[
            "defect_error_mean"
        ]
        > 0.0
    )

    defect_log_slope = float(
        np.polyfit(
            np.log(
                perturbation_grouped.loc[
                    positive,
                    "noise_scale",
                ]
            ),
            np.log(
                perturbation_grouped.loc[
                    positive,
                    "defect_error_mean",
                ]
            ),
            deg=1,
        )[0]
    )

    omega_positive = (
        perturbation_grouped[
            "omega_error_mean"
        ]
        > 0.0
    )

    omega_log_slope = float(
        np.polyfit(
            np.log(
                perturbation_grouped.loc[
                    omega_positive,
                    "noise_scale",
                ]
            ),
            np.log(
                perturbation_grouped.loc[
                    omega_positive,
                    "omega_error_mean",
                ]
            ),
            deg=1,
        )[0]
    )

    perturbation_summary = {
        "rows":
            int(
                len(
                    perturbation
                )
            ),

        "defect_bound_coverage":
            float(
                perturbation[
                    "defect_bound_pass"
                ].mean()
            ),

        "omega_bound_coverage":
            float(
                perturbation[
                    "omega_bound_pass"
                ].mean()
            ),

        "maximum_defect_bound_ratio":
            float(
                perturbation[
                    "defect_bound_ratio"
                ].max()
            ),

        "maximum_omega_bound_ratio":
            float(
                perturbation[
                    "omega_bound_ratio"
                ].max()
            ),

        "defect_log_log_slope":
            defect_log_slope,

        "omega_log_log_slope":
            omega_log_slope,
    }

    cancellation_summary = (
        posterior.groupby(
            "cancellation_ratio"
        )
        .agg(
            posterior_displacement_mean=(
                "posterior_displacement",
                "mean",
            ),
            gradient_norm_mean=(
                "gradient_norm",
                "mean",
            ),
            structural_over_exact_ratio_median=(
                "structural_over_exact_ratio",
                "median",
            ),
        )
        .reset_index()
        .to_dict(
            orient="records"
        )
    )

    curvature_log_slope = float(
        np.polyfit(
            np.log(
                curvature[
                    "curvature"
                ]
            ),
            np.log(
                curvature[
                    "posterior_displacement"
                ]
            ),
            deg=1,
        )[0]
    )

    posterior_summary = {
        "rows":
            int(
                len(
                    posterior
                )
            ),

        "posterior_bound_coverage":
            float(
                posterior[
                    "posterior_bound_pass"
                ].mean()
            ),

        "dominance_bound_coverage":
            float(
                posterior[
                    "dominance_bound_pass"
                ].mean()
            ),

        "risk_bound_coverage":
            float(
                posterior[
                    "risk_bound_pass"
                ].mean()
            ),

        "curvature_log_log_slope":
            curvature_log_slope,

        "maximum_curvature_times_displacement_error":
            float(
                np.max(
                    np.abs(
                        curvature[
                            "curvature_times_displacement"
                        ]
                        - 1.0
                    )
                )
            ),

        "cancellation_sweep":
            cancellation_summary,
    }

    paired = (
        utility.groupby(
            "pair_id"
        )[
            "paired_oracle_changed"
        ]
        .first()
    )

    utility_summary = {
        "pairs":
            int(
                len(
                    paired
                )
            ),

        "paired_oracle_change_fraction":
            float(
                paired.mean()
            ),

        "certificate_pairwise_max_error":
            float(
                utility.groupby(
                    "pair_id"
                )[
                    "certificate"
                ]
                .agg(
                    lambda series: (
                        series.max()
                        - series.min()
                    )
                )
                .max()
            ),

        "oracle_counts_by_context":
            (
                utility.groupby(
                    [
                        "utility_context",
                        "oracle_action",
                    ]
                )
                .size()
                .unstack(
                    fill_value=0
                )
                .to_dict(
                    orient="index"
                )
            ),
    }

    return {
        "created_utc":
            utc_now(),

        "E1_E2_exact_anonymous":
            exact_summary,

        "E3_perturbation":
            perturbation_summary,

        "E4_posterior":
            posterior_summary,

        "E5_reliability_utility_separation":
            utility_summary,
    }


def validate_summary(
    summary: dict[str, Any],
) -> None:
    exact = summary[
        "E1_E2_exact_anonymous"
    ]

    perturbation = summary[
        "E3_perturbation"
    ]

    posterior = summary[
        "E4_posterior"
    ]

    utility = summary[
        "E5_reliability_utility_separation"
    ]

    assert (
        exact[
            "maximum_correct_defect"
        ]
        <= 1e-10
    )

    assert (
        exact[
            "maximum_correct_omega"
        ]
        <= 1e-10
    )

    assert (
        exact[
            "maximum_prediction_invariance_error"
        ]
        <= 1e-10
    )

    assert (
        exact[
            "identity_false_alarm_fraction"
        ]
        >= 0.99
    )

    assert (
        perturbation[
            "defect_bound_coverage"
        ]
        == 1.0
    )

    assert (
        perturbation[
            "omega_bound_coverage"
        ]
        == 1.0
    )

    assert (
        0.85
        <= perturbation[
            "defect_log_log_slope"
        ]
        <= 1.20
    )

    assert (
        0.85
        <= perturbation[
            "omega_log_log_slope"
        ]
        <= 1.20
    )

    assert (
        posterior[
            "posterior_bound_coverage"
        ]
        == 1.0
    )

    assert (
        posterior[
            "dominance_bound_coverage"
        ]
        == 1.0
    )

    assert (
        posterior[
            "risk_bound_coverage"
        ]
        == 1.0
    )

    assert abs(
        posterior[
            "curvature_log_log_slope"
        ]
        + 1.0
    ) <= 1e-10

    assert (
        posterior[
            "maximum_curvature_times_displacement_error"
        ]
        <= 1e-10
    )

    assert (
        utility[
            "certificate_pairwise_max_error"
        ]
        <= 1e-12
    )

    assert (
        utility[
            "paired_oracle_change_fraction"
        ]
        >= 0.95
    )


def main() -> None:
    args = parse_args()

    if args.trials < 50:
        raise ValueError(
            "--trials must be at least 50."
        )

    if args.nodes < 8:
        raise ValueError(
            "--nodes must be at least 8."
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

    rng = np.random.default_rng(
        SEED
    )

    print(
        "Running E1–E2 exact transport and anonymity..."
    )

    exact = run_exact_anonymous_experiment(
        trials=args.trials,
        nodes=args.nodes,
        rng=rng,
    )

    print(
        "Running E3 perturbation stability..."
    )

    perturbation = run_perturbation_experiment(
        trials=args.trials,
        nodes=args.nodes,
        rng=rng,
    )

    print(
        "Running E4 posterior and cancellation..."
    )

    posterior, curvature = (
        run_posterior_experiment(
            trials=args.trials,
            nodes=args.nodes,
            rng=rng,
        )
    )

    print(
        "Running E5 reliability–utility separation..."
    )

    utility = (
        run_utility_separation_experiment(
            trials=max(
                1000,
                args.trials,
            ),
            rng=rng,
        )
    )

    summary = summarize_results(
        exact=exact,
        perturbation=perturbation,
        posterior=posterior,
        curvature=curvature,
        utility=utility,
    )

    validate_summary(
        summary
    )

    exact.to_csv(
        args.out_dir
        / "E1_E2_exact_anonymous.csv",
        index=False,
    )

    perturbation.to_csv(
        args.out_dir
        / "E3_perturbation_stability.csv",
        index=False,
    )

    posterior.to_csv(
        args.out_dir
        / "E4_posterior_cancellation.csv",
        index=False,
    )

    curvature.to_csv(
        args.out_dir
        / "E4_curvature_scaling.csv",
        index=False,
    )

    utility.to_csv(
        args.out_dir
        / "E5_reliability_utility_separation.csv",
        index=False,
    )

    write_json(
        args.out_dir
        / "summary.json",
        summary,
    )

    report = [
        "# Synthetic intertwining theorem suite",
        "",
        "## E1–E2: exactness and anonymity",
        "",
        (
            "- Maximum correct defect: "
            f"{summary['E1_E2_exact_anonymous']['maximum_correct_defect']:.12e}"
        ),
        (
            "- Maximum prediction invariance error: "
            f"{summary['E1_E2_exact_anonymous']['maximum_prediction_invariance_error']:.12e}"
        ),
        (
            "- Identity-transport false-alarm fraction: "
            f"{summary['E1_E2_exact_anonymous']['identity_false_alarm_fraction']:.6f}"
        ),
        "",
        "## E3: perturbation stability",
        "",
        (
            "- Defect-bound coverage: "
            f"{summary['E3_perturbation']['defect_bound_coverage']:.6f}"
        ),
        (
            "- Evidence-bound coverage: "
            f"{summary['E3_perturbation']['omega_bound_coverage']:.6f}"
        ),
        (
            "- Defect error log-log slope: "
            f"{summary['E3_perturbation']['defect_log_log_slope']:.6f}"
        ),
        (
            "- Evidence error log-log slope: "
            f"{summary['E3_perturbation']['omega_log_log_slope']:.6f}"
        ),
        "",
        "## E4: posterior displacement",
        "",
        (
            "- Posterior-bound coverage: "
            f"{summary['E4_posterior']['posterior_bound_coverage']:.6f}"
        ),
        (
            "- Dominance-bound coverage: "
            f"{summary['E4_posterior']['dominance_bound_coverage']:.6f}"
        ),
        (
            "- Risk-bound coverage: "
            f"{summary['E4_posterior']['risk_bound_coverage']:.6f}"
        ),
        (
            "- Curvature scaling slope: "
            f"{summary['E4_posterior']['curvature_log_log_slope']:.6f}"
        ),
        "",
        "## E5: reliability versus utility",
        "",
        (
            "- Paired oracle-action change fraction: "
            f"{summary['E5_reliability_utility_separation']['paired_oracle_change_fraction']:.6f}"
        ),
        (
            "- Maximum paired certificate difference: "
            f"{summary['E5_reliability_utility_separation']['certificate_pairwise_max_error']:.12e}"
        ),
        "",
        "All hard theorem-suite assertions passed.",
    ]

    (
        args.out_dir
        / "THEOREM_SUITE_REPORT.md"
    ).write_text(
        "\n".join(
            report
        )
        + "\n",
        encoding="utf-8",
    )

    output_hashes = {}

    for path in sorted(
        args.out_dir.iterdir()
    ):
        if path.is_file():
            output_hashes[
                path.name
            ] = sha256_file(
                path
            )

    write_json(
        args.out_dir
        / "sha256_manifest.json",
        output_hashes,
    )

    print()
    print("=" * 80)
    print("SYNTHETIC THEOREM SUITE PASSED")
    print("=" * 80)

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print(
        "Output:",
        args.out_dir,
    )


if __name__ == "__main__":
    main()
