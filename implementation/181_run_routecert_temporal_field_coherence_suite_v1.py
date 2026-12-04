#!/usr/bin/env python3
"""Exact synthetic checks for temporal task-field coherence.

This suite extends instantaneous ROUTECERT geometry to driven relational
systems.  It does not read project data.  The experiments separate:

* instantaneous structural amplitude;
* finite-horizon task observability;
* transported temporal coherence;
* current-only horizon non-identifiability; and
* horizon-matched low-frequency spectral mass.

The suite is theorem validation, not natural-domain performance evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "synthetic" / "routecert_temporal_field_coherence_v1"
EPS = 1.0e-12


@dataclass(frozen=True)
class Config:
    seed: int = 20260722
    smoke_replicates: int = 8
    full_replicates: int = 200
    minimum_state_dimension: int = 4
    maximum_state_dimension: int = 10
    response_dimension: int = 3
    horizons: tuple[int, ...] = (8, 16, 32)
    spectral_grid_size_smoke: int = 8192
    spectral_grid_size_full: int = 32768
    numeric_tolerance: float = 5.0e-9
    spectral_tolerance: float = 2.0e-7
    gaussian_delta: float = 1.0e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run exact temporal task-field coherence, dynamic observability, "
            "current-only impossibility, and spectral accumulation checks."
        )
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--replicates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def logger_for(path: Path) -> logging.Logger:
    logger = logging.getLogger("routecert_temporal_field_coherence_v1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def orthogonal(rng: np.random.Generator, dimension: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= EPS:
        raise ValueError("Cannot normalize a zero vector")
    return vector / norm


def perpendicular_unit(
    rng: np.random.Generator,
    direction: np.ndarray,
) -> np.ndarray:
    candidate = rng.normal(size=direction.shape)
    candidate = candidate - direction * float(direction @ candidate)
    if float(np.linalg.norm(candidate)) <= EPS:
        candidate = np.roll(direction, 1)
        candidate = candidate - direction * float(direction @ candidate)
    return unit(candidate)


def fro_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord="fro"))


def current_relational_signature(
    rng: np.random.Generator,
    config: Config,
) -> dict[str, np.ndarray | float]:
    """Construct one exact instantaneous D -> omega -> z -> q chain."""
    n = int(
        rng.integers(
            config.minimum_state_dimension,
            config.maximum_state_dimension + 1,
        )
    )
    q_previous = orthogonal(rng, n)
    q_current = orthogonal(rng, n)
    l_previous = q_previous @ np.diag(rng.uniform(0.1, 1.0, n)) @ q_previous.T
    l_current = q_current @ np.diag(rng.uniform(0.1, 1.0, n)) @ q_current.T
    state = unit(rng.normal(size=n))
    defect = l_current - l_previous
    omega = defect @ state
    nu = float(rng.uniform(0.25, 1.25))
    z = nu * l_current.T @ omega
    hessian_factor = rng.normal(size=(n, n))
    hessian = hessian_factor.T @ hessian_factor + 0.5 * np.eye(n)
    structural_impulse = -np.linalg.solve(hessian, z)
    readout = rng.normal(size=(config.response_dimension, n))
    response = readout @ structural_impulse
    if float(np.linalg.norm(response)) <= 1.0e-8:
        readout[0] += structural_impulse
        response = readout @ structural_impulse
    return {
        "state_dimension": float(n),
        "defect": defect,
        "omega": omega,
        "z": z,
        "hessian": hessian,
        "structural_impulse": structural_impulse,
        "response": response,
        "defect_norm": fro_norm(defect),
        "omega_norm": float(np.linalg.norm(omega)),
        "z_norm": float(np.linalg.norm(z)),
        "impulse_norm": float(np.linalg.norm(structural_impulse)),
    }


def phase_vectors(
    rng: np.random.Generator,
    regime: str,
    horizon: int,
    initial_direction: np.ndarray,
) -> np.ndarray:
    """Return unit response directions sharing the same first direction."""
    second = perpendicular_unit(rng, initial_direction)
    vectors = np.zeros((horizon, len(initial_direction)), dtype=np.float64)
    vectors[0] = initial_direction
    if regime == "persistent":
        vectors[:] = initial_direction
    elif regime == "slow_rotation":
        angles = np.linspace(0.0, math.pi / 2.0, horizon)
        vectors = (
            np.cos(angles)[:, None] * initial_direction[None, :]
            + np.sin(angles)[:, None] * second[None, :]
        )
    elif regime == "random_phase":
        for index in range(1, horizon):
            vectors[index] = unit(rng.normal(size=len(initial_direction)))
    elif regime == "alternating":
        for index in range(horizon):
            vectors[index] = ((-1.0) ** index) * initial_direction
    elif regime == "paired_cancellation":
        for index in range(0, horizon, 2):
            direction = (
                initial_direction
                if index == 0
                else unit(rng.normal(size=len(initial_direction)))
            )
            vectors[index] = direction
            vectors[index + 1] = -direction
    else:
        raise ValueError(f"Unknown phase regime: {regime}")
    return vectors


def run_e12_a(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Same instantaneous evidence, different future phase and coherence."""
    regimes = (
        "persistent",
        "slow_rotation",
        "random_phase",
        "alternating",
        "paired_cancellation",
    )
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    signature_spreads: list[float] = []
    for replicate in range(replicates):
        seed = config.seed + 10_000 + replicate
        seeds.append({"check": "E12_A", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        horizon = int(rng.choice(config.horizons))
        signature = current_relational_signature(rng, config)
        response = np.asarray(signature["response"], dtype=np.float64)
        amplitude = float(np.linalg.norm(response))
        initial_direction = unit(response)
        replicate_rows: list[dict[str, Any]] = []
        for regime in regimes:
            directions = phase_vectors(
                rng,
                regime,
                horizon,
                initial_direction,
            )
            contributions = amplitude * directions
            amplitude_sum = float(
                np.linalg.norm(contributions, axis=1).sum()
            )
            response_sum = contributions.sum(axis=0)
            cumulative_response = float(np.linalg.norm(response_sum))
            coherence = cumulative_response / max(amplitude_sum, EPS)
            identity_error = abs(cumulative_response - amplitude_sum * coherence)
            row = {
                "check": "E12_A_phase_coherence",
                "replicate": replicate,
                "seed": seed,
                "regime": regime,
                "horizon": horizon,
                "state_dimension": int(signature["state_dimension"]),
                "instantaneous_defect_norm": signature["defect_norm"],
                "instantaneous_omega_norm": signature["omega_norm"],
                "instantaneous_z_norm": signature["z_norm"],
                "instantaneous_impulse_norm": signature["impulse_norm"],
                "instantaneous_task_response_norm": amplitude,
                "amplitude_sum": amplitude_sum,
                "coherence": coherence,
                "cumulative_task_response": cumulative_response,
                "coherence_identity_error": identity_error,
                "passed": identity_error <= config.numeric_tolerance,
            }
            rows.append(row)
            replicate_rows.append(row)
        for column in (
            "instantaneous_defect_norm",
            "instantaneous_omega_norm",
            "instantaneous_z_norm",
            "instantaneous_impulse_norm",
            "instantaneous_task_response_norm",
        ):
            values = [float(row[column]) for row in replicate_rows]
            signature_spreads.append(max(values) - min(values))

    table = pd.DataFrame(rows)
    aggregate = (
        table.groupby("regime", sort=False)
        .agg(
            rows=("replicate", "size"),
            coherence_mean=("coherence", "mean"),
            coherence_median=("coherence", "median"),
            cumulative_response_mean=("cumulative_task_response", "mean"),
        )
        .reset_index()
    )
    persistent = table.loc[table["regime"] == "persistent", "coherence"]
    slow = table.loc[table["regime"] == "slow_rotation", "coherence"]
    alternating = table.loc[table["regime"] == "alternating", "coherence"]
    paired = table.loc[table["regime"] == "paired_cancellation", "coherence"]
    summary = {
        "experiment": "E12-A identical instantaneous evidence, different future phase",
        "rows": len(table),
        "maximum_coherence_identity_error": float(
            table["coherence_identity_error"].max()
        ),
        "maximum_instantaneous_signature_spread": float(max(signature_spreads)),
        "persistent_coherence_minimum": float(persistent.min()),
        "slow_rotation_coherence_range": [float(slow.min()), float(slow.max())],
        "alternating_coherence_maximum": float(alternating.max()),
        "paired_cancellation_coherence_maximum": float(paired.max()),
        "by_regime": aggregate.to_dict(orient="records"),
        "passed": bool(
            table["passed"].all()
            and max(signature_spreads) <= config.numeric_tolerance
            and persistent.min() >= 1.0 - config.numeric_tolerance
            and alternating.max() <= config.numeric_tolerance
            and paired.max() <= config.numeric_tolerance
        ),
    }
    return table, summary, seeds


def run_e12_b(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Exact finite-horizon observability Gramian and task-null direction."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 20_000 + replicate
        seeds.append({"check": "E12_B", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(
            rng.integers(
                max(4, config.minimum_state_dimension),
                config.maximum_state_dimension + 1,
            )
        )
        horizon = int(rng.choice(config.horizons))
        basis = orthogonal(rng, n)
        eigenvalues = rng.uniform(0.35, 0.95, size=n)
        dynamics = basis @ np.diag(eigenvalues) @ basis.T
        readout = basis[:, 0][None, :]
        gramian = np.zeros((n, n), dtype=np.float64)
        power = np.eye(n, dtype=np.float64)
        for _ in range(horizon):
            gramian += power.T @ readout.T @ readout @ power
            power = dynamics @ power

        directions = {
            "visible": basis[:, 0],
            "task_null": basis[:, -1],
        }
        for direction_name, direction in directions.items():
            direct_energy = 0.0
            power = np.eye(n, dtype=np.float64)
            for _ in range(horizon):
                output = readout @ power @ direction
                direct_energy += float(output @ output)
                power = dynamics @ power
            gramian_energy = float(direction @ gramian @ direction)
            identity_error = abs(direct_energy - gramian_energy)
            rows.append(
                {
                    "check": "E12_B_dynamic_observability",
                    "replicate": replicate,
                    "seed": seed,
                    "direction": direction_name,
                    "state_dimension": n,
                    "horizon": horizon,
                    "instantaneous_z_norm": float(np.linalg.norm(direction)),
                    "direct_output_energy": direct_energy,
                    "gramian_output_energy": gramian_energy,
                    "observability_identity_error": identity_error,
                    "passed": identity_error <= config.numeric_tolerance,
                }
            )
    table = pd.DataFrame(rows)
    visible = table.loc[table["direction"] == "visible", "direct_output_energy"]
    task_null = table.loc[table["direction"] == "task_null", "direct_output_energy"]
    summary = {
        "experiment": "E12-B dynamic task observability versus task-null geometry",
        "rows": len(table),
        "maximum_observability_identity_error": float(
            table["observability_identity_error"].max()
        ),
        "visible_energy_minimum": float(visible.min()),
        "task_null_energy_maximum": float(task_null.max()),
        "equal_instantaneous_z_norm": bool(
            np.allclose(
                table.loc[table["direction"] == "visible", "instantaneous_z_norm"],
                table.loc[table["direction"] == "task_null", "instantaneous_z_norm"],
                atol=config.numeric_tolerance,
                rtol=0.0,
            )
        ),
        "passed": bool(
            table["passed"].all()
            and visible.min() > 0.0
            and task_null.max() <= config.numeric_tolerance
        ),
    }
    return table, summary, seeds


def run_e12_c(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Sharp two-point current-only horizon non-identifiability check."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 30_000 + replicate
        seeds.append({"check": "E12_C", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        horizon = int(rng.choice(config.horizons))
        direction = unit(rng.normal(size=config.response_dimension))
        amplitude = float(rng.uniform(0.1, 2.0))
        persistent = amplitude * np.tile(direction, (horizon, 1))
        alternating = np.vstack(
            [amplitude * ((-1.0) ** index) * direction for index in range(horizon)]
        )
        persistent_target = float(np.linalg.norm(persistent.sum(axis=0)))
        alternating_target = float(np.linalg.norm(alternating.sum(axis=0)))
        target_gap = abs(persistent_target - alternating_target)
        lower_bound = 0.5 * target_gap
        sharp_shared_estimator = 0.5 * (
            persistent_target + alternating_target
        )
        error_persistent = abs(sharp_shared_estimator - persistent_target)
        error_alternating = abs(sharp_shared_estimator - alternating_target)
        minimax_error = max(error_persistent, error_alternating)
        equality_error = abs(minimax_error - lower_bound)
        rows.append(
            {
                "check": "E12_C_current_only_impossibility",
                "replicate": replicate,
                "seed": seed,
                "horizon": horizon,
                "shared_current_vector_norm": amplitude,
                "shared_per_step_amplitude": amplitude,
                "persistent_horizon_target": persistent_target,
                "alternating_horizon_target": alternating_target,
                "target_gap": target_gap,
                "two_point_lower_bound": lower_bound,
                "sharp_shared_estimator": sharp_shared_estimator,
                "sharp_minimax_error": minimax_error,
                "sharpness_equality_error": equality_error,
                "passed": bool(
                    alternating_target <= config.numeric_tolerance
                    and equality_error <= config.numeric_tolerance
                ),
            }
        )
    table = pd.DataFrame(rows)
    summary = {
        "experiment": "E12-C sharp current-only horizon non-identifiability",
        "rows": len(table),
        "maximum_alternating_target": float(
            table["alternating_horizon_target"].max()
        ),
        "maximum_sharpness_equality_error": float(
            table["sharpness_equality_error"].max()
        ),
        "minimum_target_gap": float(table["target_gap"].min()),
        "lower_bound": "half the separation of the two horizon targets",
        "interpretation": (
            "The two systems expose the same current vector and per-step "
            "amplitude. Persistent and alternating futures nevertheless have "
            "different horizon effects, and the midpoint estimator attains "
            "the sharp two-point lower bound."
        ),
        "passed": bool(table["passed"].all()),
    }
    return table, summary, seeds


def run_e12_d(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Tight pairwise-alignment lower bound for coherent accumulation."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 40_000 + replicate
        seeds.append({"check": "E12_D", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        horizon = int(rng.integers(3, 10))
        gamma = float(rng.uniform(0.0, 0.9))
        amplitudes = rng.uniform(0.1, 2.0, size=horizon)
        directions = np.zeros((horizon, horizon + 1), dtype=np.float64)
        directions[:, 0] = math.sqrt(gamma)
        for index in range(horizon):
            directions[index, index + 1] = math.sqrt(1.0 - gamma)
        vectors = amplitudes[:, None] * directions
        actual_squared = float(np.linalg.norm(vectors.sum(axis=0)) ** 2)
        diagonal = float(np.sum(amplitudes**2))
        pair_sum = float(
            sum(
                amplitudes[i] * amplitudes[j]
                for i in range(horizon)
                for j in range(i + 1, horizon)
            )
        )
        lower_squared = diagonal + 2.0 * gamma * pair_sum
        upper_squared = float(amplitudes.sum() ** 2)
        lower_equality_error = abs(actual_squared - lower_squared)
        gram = directions @ directions.T
        mask = ~np.eye(horizon, dtype=bool)
        pairwise_cosine_error = float(np.max(np.abs(gram[mask] - gamma)))
        rows.append(
            {
                "check": "E12_D_pairwise_coherence_bound",
                "replicate": replicate,
                "seed": seed,
                "horizon": horizon,
                "gamma": gamma,
                "actual_squared_response": actual_squared,
                "lower_squared_response": lower_squared,
                "upper_squared_response": upper_squared,
                "lower_equality_error": lower_equality_error,
                "upper_bound_slack": upper_squared - actual_squared,
                "pairwise_cosine_error": pairwise_cosine_error,
                "passed": bool(
                    lower_equality_error <= config.numeric_tolerance
                    and upper_squared + config.numeric_tolerance >= actual_squared
                    and pairwise_cosine_error <= config.numeric_tolerance
                ),
            }
        )
    table = pd.DataFrame(rows)
    summary = {
        "experiment": "E12-D tight pairwise-alignment accumulation bound",
        "rows": len(table),
        "maximum_lower_equality_error": float(table["lower_equality_error"].max()),
        "minimum_upper_bound_slack": float(table["upper_bound_slack"].min()),
        "maximum_pairwise_cosine_error": float(
            table["pairwise_cosine_error"].max()
        ),
        "passed": bool(table["passed"].all()),
    }
    return table, summary, seeds


def dirichlet_squared(omega: np.ndarray, horizon: int) -> np.ndarray:
    denominator = np.sin(omega / 2.0)
    numerator = np.sin(horizon * omega / 2.0)
    result = np.empty_like(omega)
    near_zero = np.abs(denominator) <= 1.0e-12
    result[near_zero] = float(horizon**2)
    result[~near_zero] = (numerator[~near_zero] / denominator[~near_zero]) ** 2
    return result


def shifted_ar1_spectrum(
    omega: np.ndarray,
    rho: float,
    center: float,
) -> np.ndarray:
    denominator = 1.0 + rho**2 - 2.0 * rho * np.cos(omega - center)
    return (1.0 - rho**2) / (2.0 * math.pi * denominator)


def run_e12_e(
    config: Config,
    replicates: int,
    grid_size: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Fejer spectral identity and horizon-matched low-frequency mass."""
    phase_map = {
        "low_frequency_persistent": 0.0,
        "mid_frequency_rotating": math.pi / 2.0,
        "high_frequency_alternating": math.pi,
    }
    omega_grid = np.linspace(-math.pi, math.pi, grid_size, endpoint=False)
    delta_omega = 2.0 * math.pi / grid_size
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    ordering_checks: list[bool] = []
    for replicate in range(replicates):
        seed = config.seed + 50_000 + replicate
        seeds.append({"check": "E12_E", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        horizon = int(rng.choice(config.horizons))
        rho = float(rng.uniform(0.6, 0.95))
        kernel = dirichlet_squared(omega_grid, horizon)
        replicate_values: dict[str, float] = {}
        for regime, center in phase_map.items():
            lags = np.arange(horizon, dtype=np.float64)
            covariance = rho**lags * np.cos(center * lags)
            time_domain = float(
                horizon * covariance[0]
                + 2.0
                * np.sum((horizon - lags[1:]) * covariance[1:])
            )
            spectrum = 0.5 * (
                shifted_ar1_spectrum(omega_grid, rho, center)
                + shifted_ar1_spectrum(omega_grid, rho, -center)
            )
            frequency_domain = float(np.sum(kernel * spectrum) * delta_omega)
            total_spectral_mass = float(np.sum(spectrum) * delta_omega)
            low_frequency_mask = np.abs(omega_grid) <= math.pi / horizon
            low_frequency_mass = float(
                np.sum(spectrum[low_frequency_mask]) * delta_omega
            )
            identity_error = abs(time_domain - frequency_domain)
            replicate_values[regime] = time_domain
            rows.append(
                {
                    "check": "E12_E_spectral_accumulation",
                    "replicate": replicate,
                    "seed": seed,
                    "regime": regime,
                    "horizon": horizon,
                    "rho": rho,
                    "center_frequency": center,
                    "instantaneous_variance": covariance[0],
                    "time_domain_expected_sum_energy": time_domain,
                    "frequency_domain_expected_sum_energy": frequency_domain,
                    "spectral_identity_error": identity_error,
                    "total_spectral_mass": total_spectral_mass,
                    "low_frequency_mass": low_frequency_mass,
                    "passed": bool(
                        identity_error <= config.spectral_tolerance
                        and abs(total_spectral_mass - 1.0)
                        <= config.spectral_tolerance
                    ),
                }
            )
        ordering_checks.append(
            replicate_values["low_frequency_persistent"]
            > replicate_values["mid_frequency_rotating"]
            > replicate_values["high_frequency_alternating"]
        )
    table = pd.DataFrame(rows)
    spectral_correlation = float(
        table[
            ["low_frequency_mass", "time_domain_expected_sum_energy"]
        ].corr(method="spearman").iloc[0, 1]
    )
    within_replicate_correlations = [
        float(
            group[
                ["low_frequency_mass", "time_domain_expected_sum_energy"]
            ].corr(method="spearman").iloc[0, 1]
        )
        for _, group in table.groupby("replicate")
    ]
    summary = {
        "experiment": "E12-E Fejer spectral accumulation and low-frequency mass",
        "rows": len(table),
        "spectral_grid_size": grid_size,
        "maximum_spectral_identity_error": float(
            table["spectral_identity_error"].max()
        ),
        "maximum_total_spectral_mass_error": float(
            np.max(np.abs(table["total_spectral_mass"] - 1.0))
        ),
        "low_frequency_mass_to_accumulation_spearman": spectral_correlation,
        "within_replicate_spearman_minimum": float(
            min(within_replicate_correlations)
        ),
        "frequency_ordering_fraction": float(np.mean(ordering_checks)),
        "same_instantaneous_variance": bool(
            np.allclose(table["instantaneous_variance"], 1.0)
        ),
        "interpretation": (
            "All regimes have unit instantaneous variance.  The finite-horizon "
            "sum energy equals the Fejer-kernel spectral integral; moving the "
            "same marginal energy away from zero frequency suppresses horizon "
            "accumulation."
        ),
        "passed": bool(
            table["passed"].all()
            and all(ordering_checks)
            and min(within_replicate_correlations) >= 1.0 - 1.0e-12
        ),
    }
    return table, summary, seeds


def run_e12_f(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Known-Gaussian predictable-field radius sanity check."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 60_000 + replicate
        seeds.append({"check": "E12_F", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        dimension = int(rng.integers(2, 8))
        horizon = int(rng.choice(config.horizons))
        sigma = float(rng.uniform(0.01, 0.25))
        amplitude = float(rng.uniform(0.05, 0.5))
        direction = unit(rng.normal(size=dimension))
        mean_fields = amplitude * np.tile(direction, (horizon, 1))
        innovations = rng.normal(scale=sigma, size=(horizon, dimension))
        mean_sum = mean_fields.sum(axis=0)
        innovation_sum = innovations.sum(axis=0)
        actual_sum = mean_sum + innovation_sum
        radius = sigma * math.sqrt(horizon) * (
            math.sqrt(dimension)
            + math.sqrt(2.0 * math.log(1.0 / config.gaussian_delta))
        )
        certificate = float(np.linalg.norm(mean_sum)) + radius
        actual_norm = float(np.linalg.norm(actual_sum))
        innovation_norm = float(np.linalg.norm(innovation_sum))
        rows.append(
            {
                "check": "E12_F_predictable_field_radius",
                "replicate": replicate,
                "seed": seed,
                "dimension": dimension,
                "horizon": horizon,
                "sigma": sigma,
                "delta": config.gaussian_delta,
                "predictable_sum_norm": float(np.linalg.norm(mean_sum)),
                "innovation_sum_norm": innovation_norm,
                "gaussian_radius": radius,
                "actual_sum_norm": actual_norm,
                "certificate": certificate,
                "certificate_slack": certificate - actual_norm,
                "radius_violation": innovation_norm > radius,
                "passed": actual_norm <= certificate + config.numeric_tolerance,
            }
        )
    table = pd.DataFrame(rows)
    summary = {
        "experiment": "E12-F predictable mean field plus known-Gaussian radius",
        "rows": len(table),
        "delta": config.gaussian_delta,
        "radius_violations": int(table["radius_violation"].sum()),
        "certificate_violations": int((~table["passed"]).sum()),
        "minimum_certificate_slack": float(table["certificate_slack"].min()),
        "interpretation": (
            "This is a sanity check under a known isotropic Gaussian innovation "
            "law, not a data-derived dependent-stream calibration theorem."
        ),
        "passed": bool(table["passed"].all()),
    }
    return table, summary, seeds


def make_figure(
    output: Path,
    phase_table: pd.DataFrame,
    observability_table: pd.DataFrame,
    spectral_table: pd.DataFrame,
) -> None:
    regime_order = [
        "persistent",
        "slow_rotation",
        "random_phase",
        "alternating",
        "paired_cancellation",
    ]
    phase_summary = (
        phase_table.groupby("regime")["coherence"].mean().reindex(regime_order)
    )
    observable_summary = observability_table.groupby("direction")[
        "direct_output_energy"
    ].mean()
    spectral_order = [
        "low_frequency_persistent",
        "mid_frequency_rotating",
        "high_frequency_alternating",
    ]
    spectral_summary = (
        spectral_table.groupby("regime")["time_domain_expected_sum_energy"]
        .mean()
        .reindex(spectral_order)
    )

    width, height = 1200, 350
    panel_width = 360
    panel_lefts = [35, 420, 805]
    baseline = 275
    chart_height = 205
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#20242a}.title{font-size:17px;font-weight:700}.label{font-size:12px}.axis{stroke:#555;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}</style>',
    ]

    panels = [
        (
            "Same instantaneous evidence",
            list(phase_summary.values),
            ["persist", "rotate", "random", "alternate", "cancel"],
            ["#2468a2", "#4f92c7", "#8fb9d8", "#d77a61", "#a84448"],
            "temporal coherence",
        ),
        (
            "Equal structural magnitude",
            [observable_summary["visible"], observable_summary["task_null"]],
            ["visible", "task null"],
            ["#2f8f6b", "#9a9a9a"],
            "horizon output energy",
        ),
        (
            "Same instantaneous variance",
            list(spectral_summary.values),
            ["low", "mid", "high"],
            ["#345995", "#e6a43b", "#b64b54"],
            "accumulated energy",
        ),
    ]
    for left, panel in zip(panel_lefts, panels):
        title, values, labels, colors, y_label = panel
        maximum = max(max(values), EPS)
        if y_label == "temporal coherence":
            maximum = 1.0
        svg.append(f'<text x="{left + panel_width / 2:.1f}" y="26" text-anchor="middle" class="title">{title}</text>')
        svg.append(f'<line x1="{left}" y1="{baseline}" x2="{left + panel_width}" y2="{baseline}" class="axis"/>')
        svg.append(f'<line x1="{left}" y1="{baseline - chart_height}" x2="{left}" y2="{baseline}" class="axis"/>')
        svg.append(f'<line x1="{left}" y1="{baseline - chart_height}" x2="{left + panel_width}" y2="{baseline - chart_height}" class="grid"/>')
        svg.append(f'<text x="{left - 6}" y="{baseline - chart_height + 4}" text-anchor="end" class="label">{maximum:.2g}</text>')
        svg.append(f'<text x="{left - 6}" y="{baseline + 4}" text-anchor="end" class="label">0</text>')
        count = len(values)
        slot = panel_width / count
        bar_width = slot * 0.58
        for index, (value, label, color) in enumerate(zip(values, labels, colors)):
            bar_height = chart_height * float(value) / maximum
            x = left + index * slot + (slot - bar_width) / 2.0
            y = baseline - bar_height
            svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="{color}"/>')
            svg.append(f'<text x="{x + bar_width / 2:.2f}" y="{baseline + 19}" text-anchor="middle" class="label">{label}</text>')
        svg.append(f'<text x="{left + panel_width / 2:.1f}" y="330" text-anchor="middle" class="label">{y_label}</text>')
    svg.append("</svg>")
    (output / "temporal_field_coherence_suite.svg").write_text(
        "\n".join(svg) + "\n",
        encoding="utf-8",
    )


def write_frozen_status(output: Path, summary: dict[str, Any]) -> None:
    decision = "PASS" if summary["passed"] else "FAIL"
    content = f"""# ROUTECERT temporal task-field coherence suite v1

Created at: {summary['created_utc']}

Decision: **{decision}**

Scope: exact synthetic theorem and mechanism validation only.  No natural,
test, lockbox, label, or protected performance asset was read.

- Replicates: {summary['replicates']}
- Phase/coherence identity failures: {summary['E12_A']['failures']}
- Dynamic observability failures: {summary['E12_B']['failures']}
- Current-only impossibility failures: {summary['E12_C']['failures']}
- Pairwise coherence-bound failures: {summary['E12_D']['failures']}
- Spectral identity/order failures: {summary['E12_E']['failures']}
- Predictable-field certificate failures: {summary['E12_F']['failures']}

Interpretation: instantaneous incompatibility amplitude alone does not identify
horizon task risk.  Horizon response additionally depends on dynamic task
observability and transported temporal coherence.  The natural-domain claim
that traffic has higher coherence than EEG, TGB, or finance is not tested here.
"""
    (output / "FROZEN_STATUS.md").write_text(content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = Config(seed=args.seed)
    replicates = (
        args.replicates
        if args.replicates is not None
        else (
            config.full_replicates
            if args.mode == "full"
            else config.smoke_replicates
        )
    )
    if replicates <= 0:
        raise ValueError("replicates must be positive")

    output = args.out_dir.expanduser().resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    logger = logger_for(output / "run.log")
    logger.info(
        "Temporal task-field coherence suite start: mode=%s replicates=%d seed=%d",
        args.mode,
        replicates,
        config.seed,
    )

    spectral_grid_size = (
        config.spectral_grid_size_full
        if args.mode == "full"
        else config.spectral_grid_size_smoke
    )

    phase, summary_a, seeds_a = run_e12_a(config, replicates)
    logger.info(
        "E12-A passed=%s max identity error=%.3e",
        summary_a["passed"],
        summary_a["maximum_coherence_identity_error"],
    )
    observability, summary_b, seeds_b = run_e12_b(config, replicates)
    logger.info(
        "E12-B passed=%s max identity error=%.3e",
        summary_b["passed"],
        summary_b["maximum_observability_identity_error"],
    )
    impossibility, summary_c, seeds_c = run_e12_c(config, replicates)
    logger.info(
        "E12-C passed=%s max sharpness error=%.3e",
        summary_c["passed"],
        summary_c["maximum_sharpness_equality_error"],
    )
    pairwise, summary_d, seeds_d = run_e12_d(config, replicates)
    logger.info(
        "E12-D passed=%s max equality error=%.3e",
        summary_d["passed"],
        summary_d["maximum_lower_equality_error"],
    )
    spectral, summary_e, seeds_e = run_e12_e(
        config,
        replicates,
        spectral_grid_size,
    )
    logger.info(
        "E12-E passed=%s max spectral error=%.3e",
        summary_e["passed"],
        summary_e["maximum_spectral_identity_error"],
    )
    predictable, summary_f, seeds_f = run_e12_f(config, replicates)
    logger.info(
        "E12-F passed=%s certificate violations=%d",
        summary_f["passed"],
        summary_f["certificate_violations"],
    )

    tables = [
        phase,
        observability,
        impossibility,
        pairwise,
        spectral,
        predictable,
    ]
    combined = pd.concat(tables, ignore_index=True, sort=False)
    combined.to_csv(output / "replicate_level_results.csv", index=False)
    phase.to_csv(output / "phase_coherence_results.csv", index=False)
    observability.to_csv(output / "dynamic_observability_results.csv", index=False)
    impossibility.to_csv(output / "current_only_impossibility_results.csv", index=False)
    pairwise.to_csv(output / "pairwise_coherence_bound_results.csv", index=False)
    spectral.to_csv(output / "spectral_accumulation_results.csv", index=False)
    predictable.to_csv(output / "predictable_field_radius_results.csv", index=False)

    figure_source = pd.concat(
        [
            phase[
                [
                    "check",
                    "replicate",
                    "regime",
                    "horizon",
                    "coherence",
                    "cumulative_task_response",
                ]
            ],
            spectral[
                [
                    "check",
                    "replicate",
                    "regime",
                    "horizon",
                    "low_frequency_mass",
                    "time_domain_expected_sum_energy",
                ]
            ],
        ],
        ignore_index=True,
        sort=False,
    )
    figure_source.to_csv(output / "figure_source.csv", index=False)

    # Keep each failure count tied to its own acceptance table.
    summary_a["failures"] = int((~phase["passed"]).sum())
    summary_b["failures"] = int((~observability["passed"]).sum())
    summary_c["failures"] = int((~impossibility["passed"]).sum())
    summary_d["failures"] = int((~pairwise["passed"]).sum())
    summary_e["failures"] = int((~spectral["passed"]).sum())
    summary_f["failures"] = int((~predictable["passed"]).sum())

    overall_passed = all(
        item["passed"]
        for item in (summary_a, summary_b, summary_c, summary_d, summary_e, summary_f)
    )
    summary = {
        "created_utc": utc_now(),
        "scope": "exact synthetic theorem and mechanism validation only",
        "mode": args.mode,
        "replicates": replicates,
        "seed": config.seed,
        "rows": len(combined),
        "E12_A": summary_a,
        "E12_B": summary_b,
        "E12_C": summary_c,
        "E12_D": summary_d,
        "E12_E": summary_e,
        "E12_F": summary_f,
        "natural_domain_hypothesis_status": (
            "untested: no claim that traffic has higher task-field coherence "
            "than EEG, TGB, or finance"
        ),
        "passed": overall_passed,
    }

    write_json(output / "config.json", asdict(config))
    write_json(
        output / "environment.json",
        {
            "created_utc": summary["created_utc"],
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "cwd": os.getcwd(),
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    pd.DataFrame(
        seeds_a + seeds_b + seeds_c + seeds_d + seeds_e + seeds_f
    ).to_csv(output / "seed_manifest.csv", index=False)
    write_json(output / "summary.json", summary)
    write_frozen_status(output, summary)
    make_figure(output, phase, observability, spectral)

    logger.info("Suite complete: passed=%s rows=%d", overall_passed, len(combined))
    manifest: dict[str, str] = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            manifest[path.name] = sha256_file(path)
    write_json(output / "output_sha256_manifest.json", manifest)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {output}")
    if not overall_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
