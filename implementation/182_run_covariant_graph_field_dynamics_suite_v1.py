#!/usr/bin/env python3
"""Exact validation for the minimal covariant graph-field extension.

The suite is deliberately narrower than a full PINN--GNN paper.  It verifies
the mathematical bridge needed by the AAAI ROUTECERT submission:

* covariance of transported graph-field derivatives and equation residuals;
* recovery of the static posterior as the quasi-static equilibrium;
* the damped-field energy identity;
* residual-to-trajectory stability bounds;
* fit-only sparse recovery of a graph-field equation; and
* a minimal permutation-equivariant learned graph closure.

No project data, label, test, lockbox, or protected performance asset is read.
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
DEFAULT_OUT = ROOT / "results" / "synthetic" / "covariant_graph_field_dynamics_v1"
EPS = 1.0e-12


@dataclass(frozen=True)
class Config:
    seed: int = 20260722
    smoke_replicates: int = 8
    full_replicates: int = 200
    minimum_dimension: int = 4
    maximum_dimension: int = 10
    covariance_steps: int = 7
    formula_steps: int = 280
    formula_fit_fraction: float = 0.70
    formula_dt: float = 0.02
    formula_threshold: float = 1.0e-8
    numeric_tolerance: float = 5.0e-9
    recovery_tolerance: float = 2.0e-7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run exact covariance, equilibrium, energy, stability, sparse "
            "equation recovery, and graph-closure checks."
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
    logger = logging.getLogger("covariant_graph_field_dynamics_v1")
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


def symmetric_positive(
    rng: np.random.Generator,
    dimension: int,
    minimum: float,
    maximum: float,
) -> np.ndarray:
    basis = orthogonal(rng, dimension)
    values = rng.uniform(minimum, maximum, size=dimension)
    return basis @ np.diag(values) @ basis.T


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= EPS:
        raise ValueError("Cannot normalize a zero vector")
    return vector / norm


def spectral_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord=2))


def normalized_laplacian_like(
    rng: np.random.Generator,
    dimension: int,
) -> np.ndarray:
    raw = rng.uniform(0.0, 1.0, size=(dimension, dimension))
    adjacency = 0.5 * (raw + raw.T)
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    laplacian = np.diag(degree) - adjacency
    return laplacian / max(spectral_norm(laplacian), EPS)


def covariant_velocity(
    fields: list[np.ndarray],
    transports: list[np.ndarray | None],
    dt: float,
) -> list[np.ndarray | None]:
    velocities: list[np.ndarray | None] = [None]
    for index in range(1, len(fields)):
        transport = transports[index]
        if transport is None:
            raise RuntimeError(f"Missing transport at step {index}")
        velocities.append((fields[index] - transport @ fields[index - 1]) / dt)
    return velocities


def covariant_acceleration(
    velocities: list[np.ndarray | None],
    transports: list[np.ndarray | None],
    dt: float,
) -> list[np.ndarray | None]:
    accelerations: list[np.ndarray | None] = [None, None]
    for index in range(2, len(velocities)):
        current = velocities[index]
        previous = velocities[index - 1]
        transport = transports[index]
        if current is None or previous is None or transport is None:
            raise RuntimeError(f"Missing velocity/transport at step {index}")
        accelerations.append((current - transport @ previous) / dt)
    return accelerations


def run_e13_a(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Gauge covariance of field derivatives and dynamic residual."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 10_000 + replicate
        seeds.append({"check": "E13_A", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        steps = config.covariance_steps
        dt = float(rng.uniform(0.05, 0.25))
        fields = [rng.normal(size=n) for _ in range(steps + 1)]
        transports: list[np.ndarray | None] = [None]
        transports.extend(orthogonal(rng, n) for _ in range(steps))
        velocities = covariant_velocity(fields, transports, dt)
        accelerations = covariant_acceleration(velocities, transports, dt)

        masses = [symmetric_positive(rng, n, 0.5, 1.5) for _ in range(steps + 1)]
        damping = [symmetric_positive(rng, n, 0.2, 1.0) for _ in range(steps + 1)]
        stiffness = [symmetric_positive(rng, n, 0.5, 2.0) for _ in range(steps + 1)]
        forcing = [rng.normal(size=n) for _ in range(steps + 1)]
        closure = [rng.normal(size=n) for _ in range(steps + 1)]
        gauges = [orthogonal(rng, n) for _ in range(steps + 1)]

        transformed_fields = [gauges[t] @ fields[t] for t in range(steps + 1)]
        transformed_transports: list[np.ndarray | None] = [None]
        for t in range(1, steps + 1):
            transport = transports[t]
            assert transport is not None
            transformed_transports.append(
                gauges[t] @ transport @ gauges[t - 1].T
            )
        transformed_velocities = covariant_velocity(
            transformed_fields,
            transformed_transports,
            dt,
        )
        transformed_accelerations = covariant_acceleration(
            transformed_velocities,
            transformed_transports,
            dt,
        )

        velocity_error = 0.0
        acceleration_error = 0.0
        residual_error = 0.0
        for t in range(1, steps + 1):
            velocity = velocities[t]
            transformed_velocity = transformed_velocities[t]
            assert velocity is not None and transformed_velocity is not None
            velocity_error = max(
                velocity_error,
                float(np.linalg.norm(transformed_velocity - gauges[t] @ velocity)),
            )
        for t in range(2, steps + 1):
            velocity = velocities[t]
            acceleration = accelerations[t]
            transformed_velocity = transformed_velocities[t]
            transformed_acceleration = transformed_accelerations[t]
            assert velocity is not None and acceleration is not None
            assert transformed_velocity is not None and transformed_acceleration is not None
            residual = (
                masses[t] @ acceleration
                + damping[t] @ velocity
                + stiffness[t] @ fields[t]
                + forcing[t]
                - closure[t]
            )
            transformed_mass = gauges[t] @ masses[t] @ gauges[t].T
            transformed_damping = gauges[t] @ damping[t] @ gauges[t].T
            transformed_stiffness = gauges[t] @ stiffness[t] @ gauges[t].T
            transformed_residual = (
                transformed_mass @ transformed_acceleration
                + transformed_damping @ transformed_velocity
                + transformed_stiffness @ transformed_fields[t]
                + gauges[t] @ forcing[t]
                - gauges[t] @ closure[t]
            )
            acceleration_error = max(
                acceleration_error,
                float(
                    np.linalg.norm(
                        transformed_acceleration - gauges[t] @ acceleration
                    )
                ),
            )
            residual_error = max(
                residual_error,
                float(np.linalg.norm(transformed_residual - gauges[t] @ residual)),
            )
        passed = max(velocity_error, acceleration_error, residual_error) <= config.numeric_tolerance
        rows.append(
            {
                "check": "E13_A_covariant_field_equation",
                "replicate": replicate,
                "seed": seed,
                "dimension": n,
                "steps": steps,
                "dt": dt,
                "velocity_covariance_error": velocity_error,
                "acceleration_covariance_error": acceleration_error,
                "residual_covariance_error": residual_error,
                "passed": passed,
            }
        )
    table = pd.DataFrame(rows)
    summary = {
        "experiment": "E13-A covariant derivatives and graph-field residual",
        "rows": len(table),
        "maximum_velocity_covariance_error": float(table["velocity_covariance_error"].max()),
        "maximum_acceleration_covariance_error": float(table["acceleration_covariance_error"].max()),
        "maximum_residual_covariance_error": float(table["residual_covariance_error"].max()),
        "passed": bool(table["passed"].all()),
    }
    return table, summary, seeds


def run_e13_b(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Static posterior recovery as zero-velocity equilibrium."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 20_000 + replicate
        seeds.append({"check": "E13_B", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        stiffness = symmetric_positive(rng, n, 0.25, 2.5)
        b = rng.normal(size=n)
        z = rng.normal(size=n)
        total_force = b + z
        equilibrium = -np.linalg.solve(stiffness, total_force)
        residual = stiffness @ equilibrium + total_force
        eigenvalues = np.linalg.eigvalsh(stiffness)
        minimum = float(eigenvalues[0])
        maximum = float(eigenvalues[-1])
        displacement = float(np.linalg.norm(equilibrium))
        force_norm = float(np.linalg.norm(total_force))
        lower = force_norm / maximum
        upper = force_norm / minimum
        passed = bool(
            np.linalg.norm(residual) <= config.numeric_tolerance
            and displacement + config.numeric_tolerance >= lower
            and displacement <= upper + config.numeric_tolerance
        )
        rows.append(
            {
                "check": "E13_B_quasistatic_posterior_limit",
                "replicate": replicate,
                "seed": seed,
                "dimension": n,
                "equilibrium_residual": float(np.linalg.norm(residual)),
                "force_norm": force_norm,
                "displacement": displacement,
                "posterior_lower": lower,
                "posterior_upper": upper,
                "lower_slack": displacement - lower,
                "upper_slack": upper - displacement,
                "passed": passed,
            }
        )
    table = pd.DataFrame(rows)
    summary = {
        "experiment": "E13-B quasi-static recovery of the ROUTECERT posterior",
        "rows": len(table),
        "maximum_equilibrium_residual": float(table["equilibrium_residual"].max()),
        "minimum_lower_slack": float(table["lower_slack"].min()),
        "minimum_upper_slack": float(table["upper_slack"].min()),
        "passed": bool(table["passed"].all()),
    }
    return table, summary, seeds


def run_e13_c(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Continuous damped-field energy identity at arbitrary states."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 30_000 + replicate
        seeds.append({"check": "E13_C", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        mass = symmetric_positive(rng, n, 0.5, 1.5)
        damping = symmetric_positive(rng, n, 0.1, 1.0)
        stiffness = symmetric_positive(rng, n, 0.25, 2.0)
        field = rng.normal(size=n)
        velocity = rng.normal(size=n)
        acceleration = -np.linalg.solve(
            mass,
            damping @ velocity + stiffness @ field,
        )
        energy = 0.5 * float(velocity @ mass @ velocity) + 0.5 * float(
            field @ stiffness @ field
        )
        derivative_direct = float(
            velocity @ mass @ acceleration + velocity @ stiffness @ field
        )
        derivative_dissipation = -float(velocity @ damping @ velocity)
        identity_error = abs(derivative_direct - derivative_dissipation)
        passed = bool(
            identity_error <= config.numeric_tolerance
            and energy > 0.0
            and derivative_direct <= config.numeric_tolerance
        )
        rows.append(
            {
                "check": "E13_C_energy_dissipation",
                "replicate": replicate,
                "seed": seed,
                "dimension": n,
                "energy": energy,
                "energy_derivative_direct": derivative_direct,
                "energy_derivative_dissipation": derivative_dissipation,
                "energy_identity_error": identity_error,
                "passed": passed,
            }
        )
    table = pd.DataFrame(rows)
    summary = {
        "experiment": "E13-C damped graph-field energy identity",
        "rows": len(table),
        "maximum_energy_identity_error": float(table["energy_identity_error"].max()),
        "maximum_energy_derivative": float(table["energy_derivative_direct"].max()),
        "passed": bool(table["passed"].all()),
    }
    return table, summary, seeds


def trajectory_error(
    operator: np.ndarray,
    initial_error: np.ndarray,
    residuals: np.ndarray,
) -> np.ndarray:
    error = initial_error.copy()
    for residual in residuals:
        error = operator @ error + residual
    return error


def run_e13_d(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Sharp stable residual-to-trajectory propagation bound."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 40_000 + replicate
        seeds.append({"check": "E13_D", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        horizon = int(rng.integers(4, 16))
        rho = float(rng.uniform(0.35, 0.92))
        initial_scale = float(rng.uniform(0.05, 1.0))
        residual_scales = rng.uniform(0.0, 0.25, size=horizon)
        direction = unit(rng.normal(size=n))

        constructions = {
            "aligned_sharp": (
                rho * np.eye(n),
                initial_scale * direction,
                residual_scales[:, None] * direction[None, :],
            ),
            "generic": (
                rho * orthogonal(rng, n),
                initial_scale * unit(rng.normal(size=n)),
                rng.normal(size=(horizon, n)),
            ),
        }
        generic_residuals = constructions["generic"][2]
        generic_norms = np.linalg.norm(generic_residuals, axis=1)
        generic_residuals = generic_residuals * (
            residual_scales / np.maximum(generic_norms, EPS)
        )[:, None]
        constructions["generic"] = (
            constructions["generic"][0],
            constructions["generic"][1],
            generic_residuals,
        )

        for construction, (operator, initial_error, residuals) in constructions.items():
            final_error = trajectory_error(operator, initial_error, residuals)
            bound = rho**horizon * float(np.linalg.norm(initial_error))
            bound += float(
                sum(
                    rho ** (horizon - 1 - index) * np.linalg.norm(residual)
                    for index, residual in enumerate(residuals)
                )
            )
            actual = float(np.linalg.norm(final_error))
            slack = bound - actual
            equality_error = abs(bound - actual) if construction == "aligned_sharp" else math.nan
            passed = bool(
                slack >= -config.numeric_tolerance
                and (
                    construction != "aligned_sharp"
                    or equality_error <= config.numeric_tolerance
                )
            )
            rows.append(
                {
                    "check": "E13_D_residual_trajectory_bound",
                    "replicate": replicate,
                    "seed": seed,
                    "construction": construction,
                    "dimension": n,
                    "horizon": horizon,
                    "contraction": rho,
                    "actual_final_error": actual,
                    "trajectory_error_bound": bound,
                    "bound_slack": slack,
                    "sharp_equality_error": equality_error,
                    "passed": passed,
                }
            )
    table = pd.DataFrame(rows)
    sharp = table.loc[table["construction"] == "aligned_sharp"]
    summary = {
        "experiment": "E13-D stable residual-to-trajectory bound and sharpness",
        "rows": len(table),
        "minimum_bound_slack": float(table["bound_slack"].min()),
        "maximum_sharp_equality_error": float(sharp["sharp_equality_error"].max()),
        "passed": bool(table["passed"].all()),
    }
    return table, summary, seeds


FORMULA_NAMES = ("velocity", "field", "L_field", "forcing", "L2_field", "tanh_field")


def simulate_formula_system(
    rng: np.random.Generator,
    config: Config,
    dimension: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    laplacian = normalized_laplacian_like(rng, dimension)
    gamma = float(rng.uniform(0.4, 1.2))
    kappa_zero = float(rng.uniform(0.5, 1.4))
    kappa_graph = float(rng.uniform(0.15, 0.65))
    forcing_gain = float(rng.uniform(0.5, 1.5))
    true_coefficients = np.array(
        [-gamma, -kappa_zero, -kappa_graph, forcing_gain, 0.0, 0.0],
        dtype=np.float64,
    )
    field = rng.normal(scale=0.5, size=dimension)
    velocity = rng.normal(scale=0.25, size=dimension)
    forcing = rng.normal(scale=0.5, size=dimension)
    designs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    times: list[int] = []
    for step in range(config.formula_steps):
        forcing = 0.7 * forcing + rng.normal(scale=0.4, size=dimension)
        l_field = laplacian @ field
        design = np.column_stack(
            [
                velocity,
                field,
                l_field,
                forcing,
                laplacian @ l_field,
                np.tanh(field),
            ]
        )
        acceleration = design @ true_coefficients
        designs.append(design)
        targets.append(acceleration)
        times.extend([step] * dimension)
        velocity = velocity + config.formula_dt * acceleration
        field = field + config.formula_dt * velocity
    return (
        np.vstack(designs),
        np.concatenate(targets),
        np.asarray(times, dtype=np.int64),
        true_coefficients,
    )


def run_e13_e(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Fit-only sparse recovery of a shared graph-field equation."""
    rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 50_000 + replicate
        seeds.append({"check": "E13_E", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        design, target, times, truth = simulate_formula_system(rng, config, n)
        cutoff_step = int(config.formula_fit_fraction * config.formula_steps)
        fit_mask = times < cutoff_step
        validation_mask = ~fit_mask
        fit_design = design[fit_mask]
        fit_target = target[fit_mask]
        validation_design = design[validation_mask]
        validation_target = target[validation_mask]
        full_coefficients = np.linalg.lstsq(fit_design, fit_target, rcond=None)[0]
        selected = np.abs(full_coefficients) > config.formula_threshold
        if not np.any(selected):
            selected = np.zeros_like(selected)
        selected_coefficients = np.zeros_like(full_coefficients)
        if np.any(selected):
            selected_coefficients[selected] = np.linalg.lstsq(
                fit_design[:, selected],
                fit_target,
                rcond=None,
            )[0]
        prediction = validation_design @ selected_coefficients
        validation_mse = float(np.mean((prediction - validation_target) ** 2))
        coefficient_error = float(np.max(np.abs(selected_coefficients - truth)))
        true_support = np.abs(truth) > config.formula_threshold
        support_exact = bool(np.array_equal(selected, true_support))
        passed = bool(
            support_exact
            and coefficient_error <= config.recovery_tolerance
            and validation_mse <= config.numeric_tolerance
        )
        rows.append(
            {
                "check": "E13_E_sparse_equation_recovery",
                "replicate": replicate,
                "seed": seed,
                "dimension": n,
                "fit_steps": cutoff_step,
                "validation_steps": config.formula_steps - cutoff_step,
                "selected_rank": int(selected.sum()),
                "true_rank": int(true_support.sum()),
                "support_exact": support_exact,
                "maximum_coefficient_error": coefficient_error,
                "validation_mse": validation_mse,
                "passed": passed,
            }
        )
        for index, name in enumerate(FORMULA_NAMES):
            coefficient_rows.append(
                {
                    "replicate": replicate,
                    "seed": seed,
                    "term": name,
                    "true_coefficient": truth[index],
                    "full_fit_coefficient": full_coefficients[index],
                    "selected": bool(selected[index]),
                    "refit_coefficient": selected_coefficients[index],
                }
            )
    table = pd.DataFrame(rows)
    coefficients = pd.DataFrame(coefficient_rows)
    summary = {
        "experiment": "E13-E fit-only sparse graph-field equation recovery",
        "rows": len(table),
        "operator_library": list(FORMULA_NAMES),
        "support_recovery_fraction": float(table["support_exact"].mean()),
        "maximum_coefficient_error": float(table["maximum_coefficient_error"].max()),
        "maximum_validation_mse": float(table["validation_mse"].max()),
        "selection_boundary": "support selected on the chronological fit prefix only",
        "passed": bool(table["passed"].all()),
    }
    return table, coefficients, summary, seeds


def relu(values: np.ndarray) -> np.ndarray:
    return np.maximum(values, 0.0)


def graph_closure_features(adjacency: np.ndarray, field: np.ndarray) -> np.ndarray:
    activated = relu(field)
    return np.column_stack(
        [
            activated,
            adjacency @ activated,
            relu(adjacency @ field),
        ]
    )


def run_e13_f(
    config: Config,
    replicates: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Minimal learned permutation-equivariant graph-neural closure."""
    rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 60_000 + replicate
        seeds.append({"check": "E13_F", "replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        raw = rng.uniform(0.0, 1.0, size=(n, n))
        adjacency = 0.5 * (raw + raw.T)
        np.fill_diagonal(adjacency, 1.0)
        adjacency /= max(spectral_norm(adjacency), EPS)
        truth = rng.uniform(-1.0, 1.0, size=3)
        fit_fields = rng.normal(size=(80, n))
        validation_fields = rng.normal(size=(30, n))
        fit_design = np.vstack(
            [graph_closure_features(adjacency, field) for field in fit_fields]
        )
        fit_target = fit_design @ truth
        learned = np.linalg.lstsq(fit_design, fit_target, rcond=None)[0]
        validation_design = np.vstack(
            [graph_closure_features(adjacency, field) for field in validation_fields]
        )
        validation_target = validation_design @ truth
        validation_prediction = validation_design @ learned
        validation_mse = float(
            np.mean((validation_prediction - validation_target) ** 2)
        )

        permutation_indices = rng.permutation(n)
        permutation = np.eye(n)[permutation_indices]
        transformed_adjacency = permutation @ adjacency @ permutation.T
        probe = rng.normal(size=n)
        original_closure = graph_closure_features(adjacency, probe) @ learned
        transformed_closure = (
            graph_closure_features(transformed_adjacency, permutation @ probe)
            @ learned
        )
        equivariance_error = float(
            np.linalg.norm(transformed_closure - permutation @ original_closure)
        )
        coefficient_error = float(np.max(np.abs(learned - truth)))
        passed = bool(
            validation_mse <= config.numeric_tolerance
            and equivariance_error <= config.numeric_tolerance
            and coefficient_error <= config.recovery_tolerance
        )
        rows.append(
            {
                "check": "E13_F_graph_neural_closure",
                "replicate": replicate,
                "seed": seed,
                "dimension": n,
                "validation_mse": validation_mse,
                "equivariance_error": equivariance_error,
                "maximum_coefficient_error": coefficient_error,
                "passed": passed,
            }
        )
        for index, term in enumerate(("relu_q", "A_relu_q", "relu_Aq")):
            coefficient_rows.append(
                {
                    "replicate": replicate,
                    "seed": seed,
                    "term": term,
                    "true_coefficient": truth[index],
                    "learned_coefficient": learned[index],
                }
            )
    table = pd.DataFrame(rows)
    coefficients = pd.DataFrame(coefficient_rows)
    summary = {
        "experiment": "E13-F minimal permutation-equivariant graph closure",
        "rows": len(table),
        "maximum_validation_mse": float(table["validation_mse"].max()),
        "maximum_equivariance_error": float(table["equivariance_error"].max()),
        "maximum_coefficient_error": float(table["maximum_coefficient_error"].max()),
        "interpretation": (
            "This is a one-layer shared graph closure validating the interface "
            "between the equation residual and a permutation-equivariant learned "
            "component. It is not a full natural-domain PINN--GNN result."
        ),
        "passed": bool(table["passed"].all()),
    }
    return table, coefficients, summary, seeds


def write_frozen_status(output: Path, summary: dict[str, Any]) -> None:
    decision = "PASS" if summary["passed"] else "FAIL"
    content = f"""# Covariant graph-field dynamics suite v1

Created at: {summary['created_utc']}

Decision: **{decision}**

Scope: exact synthetic theorem and minimal learned-closure validation only.
No natural, test, lockbox, label, or protected performance asset was read.

- Replicates: {summary['replicates']}
- Total rows: {summary['rows']}
- Covariance failures: {summary['E13_A']['failures']}
- Quasi-static posterior failures: {summary['E13_B']['failures']}
- Energy-identity failures: {summary['E13_C']['failures']}
- Residual-bound failures: {summary['E13_D']['failures']}
- Sparse-equation recovery failures: {summary['E13_E']['failures']}
- Graph-closure failures: {summary['E13_F']['failures']}

Interpretation: the dynamic extension is algebraically compatible with the
existing ROUTECERT posterior theory. The static posterior is its equilibrium
limit, stable residuals have controlled trajectory error, and a fixed shared
graph-operator library can recover the generating equation in exact synthetic
data. This does not establish a natural-domain PINN--GNN improvement.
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
        "Covariant graph-field dynamics suite start: mode=%s replicates=%d seed=%d",
        args.mode,
        replicates,
        config.seed,
    )

    covariance, summary_a, seeds_a = run_e13_a(config, replicates)
    logger.info(
        "E13-A passed=%s max residual covariance error=%.3e",
        summary_a["passed"],
        summary_a["maximum_residual_covariance_error"],
    )
    equilibrium, summary_b, seeds_b = run_e13_b(config, replicates)
    logger.info(
        "E13-B passed=%s max equilibrium residual=%.3e",
        summary_b["passed"],
        summary_b["maximum_equilibrium_residual"],
    )
    energy, summary_c, seeds_c = run_e13_c(config, replicates)
    logger.info(
        "E13-C passed=%s max energy identity error=%.3e",
        summary_c["passed"],
        summary_c["maximum_energy_identity_error"],
    )
    trajectory, summary_d, seeds_d = run_e13_d(config, replicates)
    logger.info(
        "E13-D passed=%s max sharpness error=%.3e",
        summary_d["passed"],
        summary_d["maximum_sharp_equality_error"],
    )
    formula, formula_coefficients, summary_e, seeds_e = run_e13_e(
        config,
        replicates,
    )
    logger.info(
        "E13-E passed=%s support recovery=%.3f max coefficient error=%.3e",
        summary_e["passed"],
        summary_e["support_recovery_fraction"],
        summary_e["maximum_coefficient_error"],
    )
    closure, closure_coefficients, summary_f, seeds_f = run_e13_f(
        config,
        replicates,
    )
    logger.info(
        "E13-F passed=%s max equivariance error=%.3e",
        summary_f["passed"],
        summary_f["maximum_equivariance_error"],
    )

    tables = [covariance, equilibrium, energy, trajectory, formula, closure]
    combined = pd.concat(tables, ignore_index=True, sort=False)
    combined.to_csv(output / "replicate_level_results.csv", index=False)
    covariance.to_csv(output / "covariance_results.csv", index=False)
    equilibrium.to_csv(output / "quasistatic_results.csv", index=False)
    energy.to_csv(output / "energy_results.csv", index=False)
    trajectory.to_csv(output / "residual_trajectory_results.csv", index=False)
    formula.to_csv(output / "equation_recovery_results.csv", index=False)
    formula_coefficients.to_csv(output / "equation_coefficients.csv", index=False)
    closure.to_csv(output / "graph_closure_results.csv", index=False)
    closure_coefficients.to_csv(output / "graph_closure_coefficients.csv", index=False)
    pd.concat(
        [
            formula[
                [
                    "check",
                    "replicate",
                    "selected_rank",
                    "maximum_coefficient_error",
                    "validation_mse",
                ]
            ],
            closure[
                [
                    "check",
                    "replicate",
                    "maximum_coefficient_error",
                    "validation_mse",
                    "equivariance_error",
                ]
            ],
        ],
        ignore_index=True,
        sort=False,
    ).to_csv(output / "figure_source.csv", index=False)

    summary_a["failures"] = int((~covariance["passed"]).sum())
    summary_b["failures"] = int((~equilibrium["passed"]).sum())
    summary_c["failures"] = int((~energy["passed"]).sum())
    summary_d["failures"] = int((~trajectory["passed"]).sum())
    summary_e["failures"] = int((~formula["passed"]).sum())
    summary_f["failures"] = int((~closure["passed"]).sum())
    overall_passed = all(
        item["passed"]
        for item in (summary_a, summary_b, summary_c, summary_d, summary_e, summary_f)
    )
    summary = {
        "created_utc": utc_now(),
        "scope": "exact synthetic covariant field dynamics and minimal learned closure",
        "mode": args.mode,
        "replicates": replicates,
        "seed": config.seed,
        "rows": len(combined),
        "E13_A": summary_a,
        "E13_B": summary_b,
        "E13_C": summary_c,
        "E13_D": summary_d,
        "E13_E": summary_e,
        "E13_F": summary_f,
        "claim_boundary": (
            "The suite validates the minimal dynamic bridge for the AAAI paper; "
            "full PINN--GNN and additional natural domains remain journal scope."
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
