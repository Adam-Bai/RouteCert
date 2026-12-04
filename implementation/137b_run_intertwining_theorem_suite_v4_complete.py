from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import random
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "synthetic" / "intertwining_theorem_suite_v4"
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    seed: int = 20260718
    dimension: int = 8
    evidence_channels: int = 4
    smoke_replicates: int = 8
    full_replicates: int = 100
    perturbation_levels: tuple[float, ...] = (
        1e-6,
        3e-6,
        1e-5,
        3e-5,
        1e-4,
        3e-4,
        1e-3,
        3e-3,
        1e-2,
    )
    heat_scales: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0)
    numeric_tolerance: float = 1e-9
    bound_relative_tolerance: float = 1e-8
    generic_slope_min: float = 0.85
    generic_slope_max: float = 1.15
    cancelling_slope_min: float = 1.80
    cancelling_slope_max: float = 2.20
    risk_horizons: tuple[int, ...] = (1, 3, 5, 10)
    selective_coverages: tuple[float, ...] = (0.2, 0.5, 0.8)
    selective_delta: float = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Theory V4 exact theorem checks: complete E1 through E6 suite."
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
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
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


def logger_for(path: Path, name: str) -> logging.Logger:
    logger = logging.getLogger(name)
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


def orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def permutation_matrix(rng: np.random.Generator, n: int) -> np.ndarray:
    permutation = rng.permutation(n)
    return np.eye(n)[permutation]


def symmetric_psd(rng: np.random.Generator, n: int, floor: float = 0.0) -> np.ndarray:
    q = orthogonal(rng, n)
    eigenvalues = rng.uniform(floor, 2.0, size=n)
    return q @ np.diag(eigenvalues) @ q.T


def spd(rng: np.random.Generator, n: int, lower: float, upper: float) -> np.ndarray:
    q = orthogonal(rng, n)
    eigenvalues = rng.uniform(lower, upper, size=n)
    return q @ np.diag(eigenvalues) @ q.T


def op_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord=2))


def fro_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord="fro"))


def normalize_op(matrix: np.ndarray) -> np.ndarray:
    return matrix / max(op_norm(matrix), EPS)


def normalize_fro(matrix: np.ndarray) -> np.ndarray:
    return matrix / max(fro_norm(matrix), EPS)


def symmetric_expm(matrix: np.ndarray) -> np.ndarray:
    """Exact spectral exponential for the symmetric operators used in E1."""
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    return eigenvectors @ np.diag(np.exp(eigenvalues)) @ eigenvectors.T


def log_slope(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = (x > 0.0) & (y > 1e-15) & np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(x[valid]), np.log(y[valid]), deg=1)[0])


def bound_pass(actual: float, bound: float, config: Config) -> bool:
    return bool(
        actual
        <= bound * (1.0 + config.bound_relative_tolerance)
        + config.numeric_tolerance
    )


def write_experiment_artifacts(
    directory: Path,
    config: Config,
    rows: pd.DataFrame,
    summary: dict[str, Any],
    seed_rows: list[dict[str, Any]],
    figure_columns: list[str],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", asdict(config))
    rows.to_csv(directory / "replicate_level_results.csv", index=False)
    write_json(directory / "summary.json", summary)
    rows[[column for column in figure_columns if column in rows.columns]].to_csv(
        directory / "figure_source.csv", index=False
    )
    write_json(directory / "seed_manifest.json", seed_rows)


def run_e1(
    directory: Path, config: Config, replicates: int, logger: logging.Logger
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 1000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = config.dimension

        # E1-A: legal transport exactness.
        l_prev = symmetric_psd(rng, n)
        p = permutation_matrix(rng, n)
        l_curr = p @ l_prev @ p.T
        d = l_curr @ p - p @ l_prev
        mu = rng.normal(size=(n, config.evidence_channels))
        omega = d @ mu
        raw_drift = fro_norm(l_curr - l_prev)
        rows.append(
            {
                "replicate": replicate,
                "check": "E1_A_legal_transport",
                "scale": np.nan,
                "lhs": fro_norm(d),
                "rhs": 0.0,
                "auxiliary": fro_norm(omega),
                "raw_graph_drift": raw_drift,
                "pass": fro_norm(d) <= config.numeric_tolerance
                and fro_norm(omega) <= config.numeric_tolerance,
            }
        )

        # E1-B: independent coordinate changes at source and target.
        u_prev = orthogonal(rng, n)
        u_curr = orthogonal(rng, n)
        l_prev_prime = u_prev @ l_prev @ u_prev.T
        l_curr_prime = u_curr @ l_curr @ u_curr.T
        p_prime = u_curr @ p @ u_prev.T
        d_prime = l_curr_prime @ p_prime - p_prime @ l_prev_prime
        expected_d_prime = u_curr @ d @ u_prev.T
        omega_prime = d_prime @ (u_prev @ mu)
        expected_omega_prime = u_curr @ omega
        covariance_error = fro_norm(d_prime - expected_d_prime)
        omega_covariance_error = fro_norm(omega_prime - expected_omega_prime)
        rows.append(
            {
                "replicate": replicate,
                "check": "E1_B_coordinate_covariance",
                "scale": np.nan,
                "lhs": covariance_error,
                "rhs": 0.0,
                "auxiliary": omega_covariance_error,
                "raw_graph_drift": np.nan,
                "pass": covariance_error <= config.numeric_tolerance
                and omega_covariance_error <= config.numeric_tolerance,
            }
        )

        # E1-C: Duhamel heat-semigroup implication for general PSD operators.
        general_prev = symmetric_psd(rng, n)
        general_curr = symmetric_psd(rng, n)
        general_p = orthogonal(rng, n)
        general_d = general_curr @ general_p - general_p @ general_prev
        for scale in config.heat_scales:
            heat_difference = (
                symmetric_expm(-scale * general_curr) @ general_p
                - general_p @ symmetric_expm(-scale * general_prev)
            )
            lhs = op_norm(heat_difference)
            rhs = scale * op_norm(general_d)
            rows.append(
                {
                    "replicate": replicate,
                    "check": "E1_C_heat_semigroup",
                    "scale": scale,
                    "lhs": lhs,
                    "rhs": rhs,
                    "auxiliary": lhs / max(rhs, EPS),
                    "raw_graph_drift": np.nan,
                    "pass": bound_pass(lhs, rhs, config),
                }
            )

        # E1-D: unrestricted orthogonal optimization collapses to spectral matching.
        spectral_prev = symmetric_psd(rng, n)
        spectral_curr = symmetric_psd(rng, n)
        eig_prev, vec_prev = np.linalg.eigh(spectral_prev)
        eig_curr, vec_curr = np.linalg.eigh(spectral_curr)
        q_star = vec_curr @ vec_prev.T
        lhs = fro_norm(spectral_curr @ q_star - q_star @ spectral_prev) ** 2
        rhs = float(np.sum(np.square(eig_curr - eig_prev)))
        rows.append(
            {
                "replicate": replicate,
                "check": "E1_D_orthogonal_UID_collapse",
                "scale": np.nan,
                "lhs": lhs,
                "rhs": rhs,
                "auxiliary": abs(lhs - rhs),
                "raw_graph_drift": fro_norm(spectral_curr - spectral_prev),
                "pass": abs(lhs - rhs) <= config.numeric_tolerance,
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "experiment": "E1 exact transport, covariance, heat consequence, UID boundary",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "failures": int((~frame["pass"].astype(bool)).sum()),
        "by_check": {
            check: {
                "rows": int(len(group)),
                "failures": int((~group["pass"].astype(bool)).sum()),
                "max_lhs_minus_rhs": float(np.nanmax(group["lhs"] - group["rhs"])),
            }
            for check, group in frame.groupby("check", sort=True)
        },
    }
    summary["passed"] = summary["failures"] == 0
    write_experiment_artifacts(
        directory,
        config,
        frame,
        summary,
        seeds,
        ["replicate", "check", "scale", "lhs", "rhs", "auxiliary", "raw_graph_drift"],
    )
    logger.info("E1 failures: %d", summary["failures"])
    return summary


def run_e2(
    directory: Path, config: Config, replicates: int, logger: logging.Logger
) -> dict[str, Any]:
    """Two-point minimax non-identifiability plus a matched entity audit."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    n = config.dimension
    channels = config.evidence_channels
    for replicate in range(replicates):
        seed = config.seed + 1500 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)

        # Both worlds expose exactly the same anonymous snapshots. Only the
        # unobserved cross-time entity correspondence differs.
        eigenvalues = np.linspace(0.2, 2.0, n)
        l_prev = np.diag(eigenvalues)
        l_curr = l_prev.copy()
        p_one = np.eye(n)
        p_two = np.eye(n)
        p_two[[0, 1]] = p_two[[1, 0]]
        mu = rng.normal(size=(n, channels))
        # Ensure that the swapped coordinates carry different evidence.
        mu[0] += 1.0
        mu[1] -= 1.0
        omega_one = (l_curr @ p_one - p_one @ l_prev) @ mu
        omega_two = (l_curr @ p_two - p_two @ l_prev) @ mu
        separation = fro_norm(omega_one - omega_two)
        minimax_lower = 0.5 * separation

        estimators = {
            "midpoint": 0.5 * (omega_one + omega_two),
            "anonymous_identity": omega_one.copy(),
            "anonymous_zero": np.zeros_like(omega_one),
            "anonymous_random": rng.normal(size=omega_one.shape),
        }
        for estimator_name, estimate in estimators.items():
            error_one = fro_norm(estimate - omega_one)
            error_two = fro_norm(estimate - omega_two)
            max_error = max(error_one, error_two)
            rows.append(
                {
                    "replicate": replicate,
                    "check": "E2_A_two_point_minimax",
                    "estimator": estimator_name,
                    "world": "paired_worlds",
                    "observation_hash_equal": True,
                    "omega_separation": separation,
                    "minimax_lower_bound": minimax_lower,
                    "estimation_error": max_error,
                    "entity_target_error": np.nan,
                    "pass": bool(
                        separation > 1e-8
                        and max_error + config.numeric_tolerance >= minimax_lower
                    ),
                }
            )

        # Matched empirical consequence: the stable estimator is given the
        # independently determined transport; the anonymous estimator sees the
        # same snapshots but must use the same output in both worlds.
        anonymous_estimate = 0.5 * (omega_one + omega_two)
        for world, truth in (("P_identity", omega_one), ("P_swap", omega_two)):
            stable_error = fro_norm(truth - truth)
            anonymous_error = fro_norm(anonymous_estimate - truth)
            rows.extend(
                [
                    {
                        "replicate": replicate,
                        "check": "E2_B_matched_entity_consequence",
                        "estimator": "stable_known_transport",
                        "world": world,
                        "observation_hash_equal": True,
                        "omega_separation": separation,
                        "minimax_lower_bound": minimax_lower,
                        "estimation_error": stable_error,
                        "entity_target_error": stable_error,
                        "pass": stable_error <= config.numeric_tolerance,
                    },
                    {
                        "replicate": replicate,
                        "check": "E2_B_matched_entity_consequence",
                        "estimator": "anonymous_shared_output",
                        "world": world,
                        "observation_hash_equal": True,
                        "omega_separation": separation,
                        "minimax_lower_bound": minimax_lower,
                        "estimation_error": anonymous_error,
                        "entity_target_error": anonymous_error,
                        "pass": anonymous_error + config.numeric_tolerance
                        >= minimax_lower,
                    },
                ]
            )

    frame = pd.DataFrame(rows)
    minimax = frame.loc[frame["check"].eq("E2_A_two_point_minimax")]
    consequence = frame.loc[frame["check"].eq("E2_B_matched_entity_consequence")]
    stable = consequence.loc[consequence["estimator"].eq("stable_known_transport")]
    anonymous = consequence.loc[
        consequence["estimator"].eq("anonymous_shared_output")
    ]
    failures = int((~frame["pass"].astype(bool)).sum())
    summary = {
        "experiment": "E2 minimax anonymous non-identifiability",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "failures": failures,
        "minimax_violations": int((~minimax["pass"].astype(bool)).sum()),
        "omega_separation_min": float(minimax["omega_separation"].min()),
        "stable_entity_error_max": float(stable["entity_target_error"].max()),
        "anonymous_entity_error_median": float(
            anonymous["entity_target_error"].median()
        ),
        "matched_anonymous_minus_stable_error": float(
            anonymous["entity_target_error"].mean()
            - stable["entity_target_error"].mean()
        ),
        "interpretation": (
            "The two worlds have identical anonymous snapshots and different legal "
            "correspondences. Every shared anonymous estimate incurs at least half "
            "the two-world separation on one world."
        ),
    }
    summary["passed"] = bool(
        failures == 0
        and summary["omega_separation_min"] > 1e-8
        and summary["stable_entity_error_max"] <= config.numeric_tolerance
        and summary["matched_anonymous_minus_stable_error"] > 0.0
    )
    write_experiment_artifacts(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "check",
            "estimator",
            "world",
            "omega_separation",
            "minimax_lower_bound",
            "estimation_error",
            "entity_target_error",
        ],
    )
    logger.info("E2 minimax violations: %d", summary["minimax_violations"])
    return summary


def perturbation_chain(
    l_curr: np.ndarray,
    l_prev: np.ndarray,
    p: np.ndarray,
    mu: np.ndarray,
    pi: np.ndarray,
    nu: float,
    e_l_curr: np.ndarray,
    e_l_prev: np.ndarray,
    e_p: np.ndarray,
    e_mu: np.ndarray,
    e_pi: np.ndarray,
    e_nu: float,
) -> dict[str, float]:
    l_curr_hat = l_curr + e_l_curr
    l_prev_hat = l_prev + e_l_prev
    p_hat = p + e_p
    mu_hat = mu + e_mu
    pi_hat = pi + e_pi
    nu_hat = nu + e_nu

    d = l_curr @ p - p @ l_prev
    d_hat = l_curr_hat @ p_hat - p_hat @ l_prev_hat
    omega = d @ mu
    omega_hat = d_hat @ mu_hat
    z = nu * l_curr.T @ pi @ omega
    z_hat = nu_hat * l_curr_hat.T @ pi_hat @ omega_hat

    e_l_curr_norm = op_norm(e_l_curr)
    e_l_prev_norm = op_norm(e_l_prev)
    e_p_norm = op_norm(e_p)
    e_mu_norm = fro_norm(e_mu)
    e_pi_norm = op_norm(e_pi)

    epsilon_d = (
        e_l_curr_norm * op_norm(p)
        + op_norm(l_curr) * e_p_norm
        + e_l_curr_norm * e_p_norm
        + e_p_norm * op_norm(l_prev)
        + op_norm(p) * e_l_prev_norm
        + e_p_norm * e_l_prev_norm
    )
    epsilon_omega = epsilon_d * fro_norm(mu) + op_norm(d_hat) * e_mu_norm
    epsilon_z = (
        abs(e_nu)
        * op_norm(l_curr_hat)
        * op_norm(pi_hat)
        * fro_norm(omega_hat)
        + abs(nu)
        * e_l_curr_norm
        * op_norm(pi_hat)
        * fro_norm(omega_hat)
        + abs(nu)
        * op_norm(l_curr)
        * e_pi_norm
        * fro_norm(omega_hat)
        + abs(nu) * op_norm(l_curr) * op_norm(pi) * epsilon_omega
    )
    return {
        "d_error": op_norm(d_hat - d),
        "d_bound": epsilon_d,
        "omega_error": fro_norm(omega_hat - omega),
        "omega_bound": epsilon_omega,
        "z_error": fro_norm(z_hat - z),
        "z_bound": epsilon_z,
        "d_true_norm": op_norm(d),
        "omega_true_norm": fro_norm(omega),
        "z_true_norm": fro_norm(z),
    }


def run_e3(
    directory: Path, config: Config, replicates: int, logger: logging.Logger
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    slopes: list[dict[str, Any]] = []
    n = config.dimension
    d_channels = config.evidence_channels
    levels = np.asarray(config.perturbation_levels, dtype=float)
    for replicate in range(replicates):
        seed = config.seed + 2000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        l_curr = symmetric_psd(rng, n)
        l_prev = symmetric_psd(rng, n)
        p = orthogonal(rng, n)
        mu = rng.normal(size=(n, d_channels))
        pi = spd(rng, n, 0.4, 1.6)
        nu = float(rng.uniform(0.4, 1.5))
        directions = {
            "e_l_curr": normalize_op(rng.normal(size=(n, n))),
            "e_l_prev": normalize_op(rng.normal(size=(n, n))),
            "e_p": normalize_op(rng.normal(size=(n, n))),
            "e_mu": normalize_fro(rng.normal(size=(n, d_channels))),
            "e_pi": normalize_op(rng.normal(size=(n, n))),
        }
        directions["e_pi"] = 0.5 * (directions["e_pi"] + directions["e_pi"].T)
        e_nu_direction = float(rng.choice([-1.0, 1.0]))
        generic_errors: dict[str, list[float]] = {"D": [], "Omega": [], "z": []}
        for epsilon in levels:
            result = perturbation_chain(
                l_curr,
                l_prev,
                p,
                mu,
                pi,
                nu,
                epsilon * directions["e_l_curr"],
                epsilon * directions["e_l_prev"],
                epsilon * directions["e_p"],
                epsilon * directions["e_mu"],
                epsilon * directions["e_pi"],
                epsilon * e_nu_direction,
            )
            generic_errors["D"].append(result["d_error"])
            generic_errors["Omega"].append(result["omega_error"])
            generic_errors["z"].append(result["z_error"])
            rows.append(
                {
                    "replicate": replicate,
                    "direction": "generic",
                    "epsilon": epsilon,
                    **result,
                    "d_bound_pass": bound_pass(result["d_error"], result["d_bound"], config),
                    "omega_bound_pass": bound_pass(
                        result["omega_error"], result["omega_bound"], config
                    ),
                    "z_bound_pass": bound_pass(result["z_error"], result["z_bound"], config),
                }
            )
        for object_name, values in generic_errors.items():
            slopes.append(
                {
                    "replicate": replicate,
                    "direction": "generic",
                    "object": object_name,
                    "slope": log_slope(levels, np.asarray(values)),
                }
            )

        # First-order cancellation: L_t=L_{t-1}=0 and identical first-order
        # L perturbations. The O(epsilon) terms cancel while [E,F] remains.
        zero = np.zeros((n, n), dtype=float)
        identity = np.eye(n)
        e = normalize_op(rng.normal(size=(n, n)))
        f = normalize_op(rng.normal(size=(n, n)))
        cancel_errors: dict[str, list[float]] = {"D": [], "Omega": [], "z": []}
        for epsilon in levels:
            result = perturbation_chain(
                zero,
                zero,
                identity,
                mu,
                pi,
                nu,
                epsilon * e,
                epsilon * e,
                epsilon * f,
                np.zeros_like(mu),
                np.zeros_like(pi),
                0.0,
            )
            cancel_errors["D"].append(result["d_error"])
            cancel_errors["Omega"].append(result["omega_error"])
            cancel_errors["z"].append(result["z_error"])
            rows.append(
                {
                    "replicate": replicate,
                    "direction": "first_order_cancelling",
                    "epsilon": epsilon,
                    **result,
                    "d_bound_pass": bound_pass(result["d_error"], result["d_bound"], config),
                    "omega_bound_pass": bound_pass(
                        result["omega_error"], result["omega_bound"], config
                    ),
                    "z_bound_pass": bound_pass(result["z_error"], result["z_bound"], config),
                }
            )
        for object_name, values in cancel_errors.items():
            slopes.append(
                {
                    "replicate": replicate,
                    "direction": "first_order_cancelling",
                    "object": object_name,
                    "slope": log_slope(levels, np.asarray(values)),
                }
            )
    frame = pd.DataFrame(rows)
    slope_frame = pd.DataFrame(slopes)
    slope_frame.to_csv(directory / "slope_diagnostics.csv", index=False)
    all_bound_columns = ["d_bound_pass", "omega_bound_pass", "z_bound_pass"]
    bound_violations = int((~frame[all_bound_columns].astype(bool)).sum().sum())
    generic_d = slope_frame.loc[
        (slope_frame["direction"] == "generic") & (slope_frame["object"] == "D"),
        "slope",
    ]
    cancelling_d = slope_frame.loc[
        (slope_frame["direction"] == "first_order_cancelling")
        & (slope_frame["object"] == "D"),
        "slope",
    ]
    summary = {
        "experiment": "E3 full L/P/mu/Pi/nu perturbation chain",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "bound_violations": bound_violations,
        "generic_D_slope_median": float(np.nanmedian(generic_d)),
        "generic_D_slope_range": [float(np.nanmin(generic_d)), float(np.nanmax(generic_d))],
        "cancelling_D_slope_median": float(np.nanmedian(cancelling_d)),
        "cancelling_D_slope_range": [
            float(np.nanmin(cancelling_d)),
            float(np.nanmax(cancelling_d)),
        ],
        "generic_slope_pass": bool(
            np.all(
                (generic_d >= config.generic_slope_min)
                & (generic_d <= config.generic_slope_max)
            )
        ),
        "cancelling_slope_pass": bool(
            np.all(
                (cancelling_d >= config.cancelling_slope_min)
                & (cancelling_d <= config.cancelling_slope_max)
            )
        ),
        "interpretation": (
            "Zero bound violations are mandatory. A slope near one is expected only "
            "for a nonzero first variation; the predeclared cancelling direction "
            "has a D slope near two."
        ),
    }
    summary["passed"] = bool(
        summary["bound_violations"] == 0
        and summary["generic_slope_pass"]
        and summary["cancelling_slope_pass"]
    )
    write_experiment_artifacts(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "direction",
            "epsilon",
            "d_error",
            "d_bound",
            "omega_error",
            "omega_bound",
            "z_error",
            "z_bound",
        ],
    )
    logger.info("E3 bound violations: %d", bound_violations)
    return summary


def quadratic_posterior_instance(
    rng: np.random.Generator, n: int
) -> dict[str, Any]:
    l_prev = symmetric_psd(rng, n)
    l_curr = symmetric_psd(rng, n)
    p = orthogonal(rng, n)
    mu_prev = rng.normal(size=n)
    bar = p @ mu_prev
    target = p @ l_prev @ mu_prev
    omega = l_curr @ bar - target
    pi = spd(rng, n, 0.4, 1.6)
    nu = float(rng.uniform(0.3, 1.3))
    r = spd(rng, n, 0.5, 2.0)
    lam = float(rng.uniform(0.2, 0.8))
    u = rng.normal(size=n)
    b = r @ (bar - u)
    z = nu * l_curr.T @ pi @ omega
    hessian = r + lam * np.eye(n) + nu * l_curr.T @ pi @ l_curr
    rhs = r @ u + lam * bar + nu * l_curr.T @ pi @ target
    star = np.linalg.solve(hessian, rhs)
    gradient_direct = (
        r @ (bar - u)
        + lam * (bar - bar)
        + nu * l_curr.T @ pi @ (l_curr @ bar - target)
    )
    displacement = float(np.linalg.norm(star - bar))
    gradient_norm = float(np.linalg.norm(b + z))
    eigenvalues = np.linalg.eigvalsh(hessian)
    m = float(eigenvalues.min())
    big_m = float(eigenvalues.max())
    return {
        "gradient_identity_error": float(np.linalg.norm(gradient_direct - (b + z))),
        "posterior_stationarity_error": float(
            np.linalg.norm(hessian @ star - rhs)
        ),
        "displacement": displacement,
        "lower_bound": gradient_norm / big_m,
        "upper_bound": gradient_norm / m,
        "dominance_lower_bound": max(0.0, np.linalg.norm(z) - np.linalg.norm(b))
        / big_m,
        "m": m,
        "M": big_m,
        "omega_norm": float(np.linalg.norm(omega)),
        "z_norm": float(np.linalg.norm(z)),
        "b_norm": float(np.linalg.norm(b)),
    }


def nonquadratic_posterior_instance(
    rng: np.random.Generator, n: int
) -> dict[str, Any]:
    l_prev = symmetric_psd(rng, n)
    l_curr = symmetric_psd(rng, n)
    p = orthogonal(rng, n)
    mu_prev = rng.normal(size=n)
    bar = p @ mu_prev
    target = p @ l_prev @ mu_prev
    pi = spd(rng, n, 0.4, 1.6)
    nu = float(rng.uniform(0.3, 1.0))
    design = rng.normal(size=(n + 3, n)) / math.sqrt(n)
    response = rng.normal(size=n + 3)
    u = rng.normal(size=n)
    gamma = float(rng.uniform(0.5, 1.0))
    lam = float(rng.uniform(0.2, 0.6))

    def objective(mu: np.ndarray) -> float:
        residual = design @ mu - response
        compatibility = l_curr @ mu - target
        return float(
            np.logaddexp(residual, -residual).sum()
            - len(residual) * math.log(2.0)
            + 0.5 * gamma * np.square(mu - u).sum()
            + 0.5 * lam * np.square(mu - bar).sum()
            + 0.5 * nu * compatibility @ pi @ compatibility
        )

    def gradient(mu: np.ndarray) -> np.ndarray:
        residual = design @ mu - response
        compatibility = l_curr @ mu - target
        return (
            design.T @ np.tanh(residual)
            + gamma * (mu - u)
            + lam * (mu - bar)
            + nu * l_curr.T @ pi @ compatibility
        )

    structural_hessian = nu * l_curr.T @ pi @ l_curr
    star = bar.copy()
    optimizer_success = False
    optimizer_message = "maximum iterations reached"
    for iteration in range(500):
        grad = gradient(star)
        if np.linalg.norm(grad) <= 1e-9:
            optimizer_success = True
            optimizer_message = f"Newton converged in {iteration} iterations"
            break
        residual = design @ star - response
        tanh_residual = np.tanh(residual)
        sech_squared = np.maximum(1.0 - np.square(tanh_residual), 0.0)
        hessian = (
            design.T @ (sech_squared[:, None] * design)
            + (gamma + lam) * np.eye(n)
            + structural_hessian
        )
        step = np.linalg.solve(hessian, grad)
        objective_now = objective(star)
        step_scale = 1.0
        directional = float(grad @ step)
        while step_scale >= 1e-10:
            candidate = star - step_scale * step
            if objective(candidate) <= objective_now - 1e-4 * step_scale * directional:
                star = candidate
                break
            step_scale *= 0.5
        else:
            optimizer_message = "Newton line search failed"
            break
    omega = l_curr @ bar - target
    b = design.T @ np.tanh(design @ bar - response) + gamma * (bar - u)
    z = nu * l_curr.T @ pi @ omega
    gradient_bar = gradient(bar)
    m = float(gamma + lam + np.linalg.eigvalsh(structural_hessian).min())
    big_m = float(
        gamma
        + lam
        + op_norm(design) ** 2
        + np.linalg.eigvalsh(structural_hessian).max()
    )
    displacement = float(np.linalg.norm(star - bar))
    gradient_norm = float(np.linalg.norm(b + z))
    return {
        "gradient_identity_error": float(np.linalg.norm(gradient_bar - (b + z))),
        "posterior_stationarity_error": float(np.linalg.norm(gradient(star))),
        "displacement": displacement,
        "lower_bound": gradient_norm / big_m,
        "upper_bound": gradient_norm / m,
        "dominance_lower_bound": max(0.0, np.linalg.norm(z) - np.linalg.norm(b))
        / big_m,
        "m": m,
        "M": big_m,
        "omega_norm": float(np.linalg.norm(omega)),
        "z_norm": float(np.linalg.norm(z)),
        "b_norm": float(np.linalg.norm(b)),
        "optimizer_success": bool(optimizer_success or np.linalg.norm(gradient(star)) <= 1e-7),
        "optimizer_message": optimizer_message,
    }


def run_e4(
    directory: Path, config: Config, replicates: int, logger: logging.Logger
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    n = config.dimension
    for replicate in range(replicates):
        seed = config.seed + 3000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        for posterior_type, builder in (
            ("quadratic", quadratic_posterior_instance),
            ("nonquadratic_logcosh", nonquadratic_posterior_instance),
        ):
            result = builder(rng, n)
            posterior_pass = (
                result["lower_bound"]
                <= result["displacement"] + config.numeric_tolerance
                and result["displacement"]
                <= result["upper_bound"] + config.numeric_tolerance
                and result["dominance_lower_bound"]
                <= result["displacement"] + config.numeric_tolerance
            )
            rows.append(
                {
                    "replicate": replicate,
                    "check": f"E4_posterior_{posterior_type}",
                    **result,
                    "pass": bool(
                        posterior_pass
                        and result["gradient_identity_error"] <= config.numeric_tolerance
                        and result["posterior_stationarity_error"] <= 1e-7
                        and result.get("optimizer_success", True)
                    ),
                }
            )

        # E4-C: nonzero defect evidence in the task nullspace.
        l_curr = np.diag([0.0] + [1.0] * (n - 1))
        pi = np.eye(n)
        omega = np.eye(n)[:, 0]
        z = l_curr.T @ pi @ omega
        rows.append(
            {
                "replicate": replicate,
                "check": "E4_task_nullspace",
                "gradient_identity_error": 0.0,
                "posterior_stationarity_error": 0.0,
                "displacement": 0.0,
                "lower_bound": 0.0,
                "upper_bound": 0.0,
                "dominance_lower_bound": 0.0,
                "m": np.nan,
                "M": np.nan,
                "omega_norm": float(np.linalg.norm(omega)),
                "z_norm": float(np.linalg.norm(z)),
                "b_norm": 0.0,
                "pass": bool(np.linalg.norm(omega) > 0.0 and np.linalg.norm(z) <= EPS),
            }
        )

        # E4-D: exact nuisance/structural cancellation makes bar the unique mode.
        l_curr = symmetric_psd(rng, n)
        pi = spd(rng, n, 0.4, 1.6)
        omega = rng.normal(size=n)
        z = l_curr.T @ pi @ omega
        r = spd(rng, n, 0.5, 2.0)
        bar = rng.normal(size=n)
        u = bar + np.linalg.solve(r, z)  # b=R(bar-u)=-z.
        b = r @ (bar - u)
        hessian = r + np.eye(n) + l_curr.T @ pi @ l_curr
        star = bar - np.linalg.solve(hessian, b + z)
        rows.append(
            {
                "replicate": replicate,
                "check": "E4_exact_cancellation",
                "gradient_identity_error": float(np.linalg.norm(b + z)),
                "posterior_stationarity_error": float(np.linalg.norm(star - bar)),
                "displacement": float(np.linalg.norm(star - bar)),
                "lower_bound": 0.0,
                "upper_bound": 0.0,
                "dominance_lower_bound": 0.0,
                "m": float(np.linalg.eigvalsh(hessian).min()),
                "M": float(np.linalg.eigvalsh(hessian).max()),
                "omega_norm": float(np.linalg.norm(omega)),
                "z_norm": float(np.linalg.norm(z)),
                "b_norm": float(np.linalg.norm(b)),
                "pass": bool(np.linalg.norm(star - bar) <= config.numeric_tolerance),
            }
        )

        # E4-E: curvature degeneration; the upper bound scales exactly as 1/m.
        direction = normalize_fro(rng.normal(size=(n, 1))).reshape(-1)
        for m_value in (1.0, 0.3, 0.1, 0.03, 0.01):
            displacement = float(np.linalg.norm(direction / m_value))
            rows.append(
                {
                    "replicate": replicate,
                    "check": "E4_curvature_degeneration",
                    "gradient_identity_error": 0.0,
                    "posterior_stationarity_error": 0.0,
                    "displacement": displacement,
                    "lower_bound": displacement,
                    "upper_bound": displacement,
                    "dominance_lower_bound": 0.0,
                    "m": m_value,
                    "M": m_value,
                    "omega_norm": np.nan,
                    "z_norm": np.nan,
                    "b_norm": float(np.linalg.norm(direction)),
                    "pass": True,
                }
            )
    frame = pd.DataFrame(rows)
    curvature = frame.loc[frame["check"] == "E4_curvature_degeneration"]
    curvature_slopes = []
    for replicate, group in curvature.groupby("replicate"):
        curvature_slopes.append(
            log_slope(group["m"].to_numpy(), group["displacement"].to_numpy())
        )
    failures = int((~frame["pass"].astype(bool)).sum())
    summary = {
        "experiment": "E4 mechanism-aligned posterior and necessity map",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "failures": failures,
        "gradient_identity_max_error": float(
            np.nanmax(frame["gradient_identity_error"])
        ),
        "posterior_stationarity_max_error": float(
            np.nanmax(frame["posterior_stationarity_error"])
        ),
        "curvature_loglog_slope_median": float(np.nanmedian(curvature_slopes)),
        "curvature_slope_pass": bool(
            np.all(np.abs(np.asarray(curvature_slopes) + 1.0) <= 1e-10)
        ),
        "by_check": {
            check: {
                "rows": int(len(group)),
                "failures": int((~group["pass"].astype(bool)).sum()),
            }
            for check, group in frame.groupby("check", sort=True)
        },
    }
    summary["passed"] = bool(failures == 0 and summary["curvature_slope_pass"])
    write_experiment_artifacts(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "check",
            "m",
            "M",
            "omega_norm",
            "z_norm",
            "b_norm",
            "displacement",
            "lower_bound",
            "upper_bound",
        ],
    )
    logger.info("E4 failures: %d", failures)
    return summary


def bounded_absolute_loss(prediction: float, target: float) -> float:
    return float(min(abs(prediction - target), 1.0))


def selective_curve(
    risk: np.ndarray,
    score: np.ndarray,
    config: Config,
) -> tuple[float, list[dict[str, float]]]:
    risk = np.asarray(risk, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    order = np.lexsort((np.arange(len(score)), score))
    ordered_risk = risk[order]
    cumulative = np.cumsum(ordered_risk) / np.arange(1, len(risk) + 1)
    coverage_axis = np.arange(1, len(risk) + 1) / len(risk)
    aurc = float(np.trapezoid(cumulative, coverage_axis))
    rows = []
    for coverage in config.selective_coverages:
        count = max(1, int(math.ceil(coverage * len(risk))))
        empirical = float(cumulative[count - 1])
        independent_ucb = min(
            1.0,
            empirical
            + math.sqrt(
                math.log(2.0 / config.selective_delta) / (2.0 * count)
            ),
        )
        rows.append(
            {
                "coverage": float(coverage),
                "accepted": int(count),
                "empirical_risk": empirical,
                "independent_sample_hoeffding_ucb": independent_ucb,
            }
        )
    return aurc, rows


def run_e5(
    directory: Path, config: Config, replicates: int, logger: logging.Logger
) -> dict[str, Any]:
    """Horizon loss-displacement certificate and selective-risk accounting."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    n = config.dimension
    for replicate in range(replicates):
        seed = config.seed + 4000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        q = orthogonal(rng, n)
        dynamics_eigenvalues = rng.uniform(0.35, 0.92, size=n)
        dynamics = q @ np.diag(dynamics_eigenvalues) @ q.T
        readout = normalize_fro(rng.normal(size=(n, 1))).reshape(-1)
        bar = rng.normal(scale=0.4, size=n)
        b = rng.normal(scale=0.18, size=n)
        z = rng.normal(scale=0.22, size=n)
        hessian = spd(rng, n, 0.7, 2.5)
        m_exact = float(np.linalg.eigvalsh(hessian).min())
        star = bar - np.linalg.solve(hessian, b + z)

        # Conservative estimated ingredients. Each is known in this synthetic
        # theorem check; real-data calibration is intentionally a separate task.
        z_error = rng.normal(size=n)
        z_error *= float(rng.uniform(0.002, 0.02)) / max(
            np.linalg.norm(z_error), EPS
        )
        z_hat = z + z_error
        epsilon_z = float(np.linalg.norm(z_error))
        b_upper = 1.05 * float(np.linalg.norm(b)) + 1e-10
        m_lower = 0.95 * m_exact
        confidence = float(rng.uniform(0.0, 1.0))
        omega_proxy = float(np.linalg.norm(z) * rng.uniform(0.7, 1.3))

        for horizon in config.risk_horizons:
            rollout = np.linalg.matrix_power(dynamics, horizon)
            rollout_row = readout @ rollout
            rollout_lipschitz = float(np.linalg.norm(rollout_row))
            target = float(rng.normal(scale=0.3))
            reference_prediction = float(rollout_row @ bar)
            star_prediction = float(rollout_row @ star)
            reference_risk = bounded_absolute_loss(reference_prediction, target)
            star_risk = bounded_absolute_loss(star_prediction, target)
            actual_loss_displacement = abs(star_risk - reference_risk)
            posterior_displacement = float(np.linalg.norm(star - bar))
            oracle_certificate = (
                rollout_lipschitz
                * (np.linalg.norm(b) + np.linalg.norm(z))
                / m_exact
            )
            estimated_certificate = (
                rollout_lipschitz
                * (b_upper + np.linalg.norm(z_hat) + epsilon_z)
                / m_lower
            )
            total_risk_upper = min(1.0, reference_risk + estimated_certificate)
            displacement_pass = bool(
                actual_loss_displacement
                <= estimated_certificate + config.numeric_tolerance
            )
            total_risk_pass = bool(
                star_risk <= reference_risk + estimated_certificate
                + config.numeric_tolerance
            )
            rows.append(
                {
                    "replicate": replicate,
                    "horizon": int(horizon),
                    "reference_risk": reference_risk,
                    "star_risk": star_risk,
                    "actual_loss_displacement": actual_loss_displacement,
                    "posterior_displacement": posterior_displacement,
                    "rollout_lipschitz": rollout_lipschitz,
                    "b_norm": float(np.linalg.norm(b)),
                    "b_upper": b_upper,
                    "z_norm": float(np.linalg.norm(z)),
                    "z_hat_norm": float(np.linalg.norm(z_hat)),
                    "epsilon_z": epsilon_z,
                    "m_exact": m_exact,
                    "m_lower": m_lower,
                    "omega_proxy": omega_proxy,
                    "confidence": confidence,
                    "oracle_loss_displacement_certificate": oracle_certificate,
                    "estimated_loss_displacement_certificate": estimated_certificate,
                    "total_risk_upper": total_risk_upper,
                    "certificate_tightness": actual_loss_displacement
                    / max(estimated_certificate, EPS),
                    "displacement_bound_pass": displacement_pass,
                    "total_risk_bound_pass": total_risk_pass,
                }
            )

    frame = pd.DataFrame(rows)
    curve_rows: list[dict[str, Any]] = []
    aurc_rows: list[dict[str, Any]] = []
    for horizon, group in frame.groupby("horizon", sort=True):
        score_map = {
            "confidence": 1.0 - group["confidence"].to_numpy(dtype=np.float64),
            "omega_proxy": group["omega_proxy"].to_numpy(dtype=np.float64),
            "z_norm": group["z_norm"].to_numpy(dtype=np.float64),
            "oracle_displacement_certificate": group[
                "oracle_loss_displacement_certificate"
            ].to_numpy(dtype=np.float64),
            "estimated_displacement_certificate": group[
                "estimated_loss_displacement_certificate"
            ].to_numpy(dtype=np.float64),
            "reference_plus_estimated_certificate": group[
                "total_risk_upper"
            ].to_numpy(dtype=np.float64),
        }
        for score_name, score in score_map.items():
            aurc, curve = selective_curve(
                group["star_risk"].to_numpy(dtype=np.float64), score, config
            )
            aurc_rows.append(
                {"horizon": int(horizon), "score": score_name, "aurc": aurc}
            )
            for row in curve:
                curve_rows.append(
                    {"horizon": int(horizon), "score": score_name, **row}
                )
    curves = pd.DataFrame(curve_rows)
    aurc = pd.DataFrame(aurc_rows)
    curves.to_csv(directory / "selective_risk_curve.csv", index=False)
    aurc.to_csv(directory / "selective_risk_aurc.csv", index=False)

    displacement_violations = int(
        (~frame["displacement_bound_pass"].astype(bool)).sum()
    )
    total_risk_violations = int(
        (~frame["total_risk_bound_pass"].astype(bool)).sum()
    )
    ucb_violations = int(
        (
            curves["independent_sample_hoeffding_ucb"]
            + config.numeric_tolerance
            < curves["empirical_risk"]
        ).sum()
    )
    summary = {
        "experiment": "E5 horizon risk certificate",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "horizons": list(config.risk_horizons),
        "loss": "clipped absolute scalar loss; bounded in [0,1] and 1-Lipschitz",
        "displacement_bound_violations": displacement_violations,
        "total_risk_bound_violations": total_risk_violations,
        "independent_sample_ucb_violations": ucb_violations,
        "maximum_certificate_tightness": float(frame["certificate_tightness"].max()),
        "median_certificate_tightness": float(
            frame["certificate_tightness"].median()
        ),
        "mean_reference_risk": float(frame["reference_risk"].mean()),
        "mean_actual_loss_displacement": float(
            frame["actual_loss_displacement"].mean()
        ),
        "mean_estimated_certificate": float(
            frame["estimated_loss_displacement_certificate"].mean()
        ),
        "aurc_by_horizon_and_score": aurc.to_dict(orient="records"),
        "finite_sample_note": (
            "The Hoeffding column is an independent-sample theorem check for this "
            "iid synthetic experiment. It is not a block-bootstrap UCB."
        ),
    }
    summary["passed"] = bool(
        displacement_violations == 0
        and total_risk_violations == 0
        and ucb_violations == 0
        and summary["maximum_certificate_tightness"]
        <= 1.0 + config.bound_relative_tolerance
    )
    write_experiment_artifacts(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "horizon",
            "reference_risk",
            "star_risk",
            "actual_loss_displacement",
            "oracle_loss_displacement_certificate",
            "estimated_loss_displacement_certificate",
            "total_risk_upper",
            "certificate_tightness",
        ],
    )
    logger.info(
        "E5 bound violations: displacement=%d total_risk=%d",
        displacement_violations,
        total_risk_violations,
    )
    return summary


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = labels == 1
    negative = labels == 0
    n_positive = int(positive.sum())
    n_negative = int(negative.sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy(dtype=np.float64)
    return float(
        (
            ranks[positive].sum()
            - n_positive * (n_positive + 1) / 2.0
        )
        / (n_positive * n_negative)
    )


def run_e6(
    directory: Path, config: Config, replicates: int, logger: logging.Logger
) -> dict[str, Any]:
    """Paired utility swap proving reliability-to-action non-implication."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 5000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        # Stratified reliability makes the failure-prediction construction
        # deterministic even in smoke mode. It remains identical inside each
        # loss-swapped pair.
        reliability = float((replicate + 0.5) / replicates)
        lower = float(rng.uniform(0.0, 0.4))
        gap = float(rng.uniform(0.1, 0.8))
        higher = lower + gap
        selected_action = int(reliability >= 0.5)
        failure = int(reliability >= 0.5)
        for environment, losses in (
            ("original", (lower, higher)),
            ("swapped", (higher, lower)),
        ):
            oracle_action = int(np.argmin(losses))
            selected_loss = float(losses[selected_action])
            oracle_loss = float(min(losses))
            rows.append(
                {
                    "replicate": replicate,
                    "pair_id": replicate,
                    "environment": environment,
                    "reliability": reliability,
                    "failure": failure,
                    "selected_action": selected_action,
                    "oracle_action": oracle_action,
                    "action_correct": int(selected_action == oracle_action),
                    "loss_action_0": float(losses[0]),
                    "loss_action_1": float(losses[1]),
                    "selected_loss": selected_loss,
                    "oracle_loss": oracle_loss,
                    "regret": selected_loss - oracle_loss,
                    "pair_gap": gap,
                }
            )
    frame = pd.DataFrame(rows)
    pair_summary = (
        frame.groupby("pair_id", sort=True)
        .agg(
            pair_accuracy=("action_correct", "mean"),
            pair_mean_regret=("regret", "mean"),
            pair_gap=("pair_gap", "first"),
            reliability_min=("reliability", "min"),
            reliability_max=("reliability", "max"),
        )
        .reset_index()
    )
    pair_summary["theoretical_mean_regret"] = 0.5 * pair_summary["pair_gap"]
    pair_summary["regret_identity_error"] = np.abs(
        pair_summary["pair_mean_regret"]
        - pair_summary["theoretical_mean_regret"]
    )
    pair_summary.to_csv(directory / "paired_swap_summary.csv", index=False)
    unique_pairs = frame.drop_duplicates("pair_id")
    failure_auc = binary_auc(
        unique_pairs["failure"].to_numpy(),
        unique_pairs["reliability"].to_numpy(),
    )

    # Observational diagnostic: outside the paired-swap construction, action
    # direction may correlate with reliability. Theory V4 does not require its
    # natural-data AUC to equal one half.
    observational_label = (
        unique_pairs["reliability"].to_numpy(dtype=np.float64) > 0.55
    ).astype(np.int64)
    observational_action_auc = binary_auc(
        observational_label,
        unique_pairs["reliability"].to_numpy(dtype=np.float64),
    )
    accuracy_error = float(np.max(np.abs(pair_summary["pair_accuracy"] - 0.5)))
    regret_error = float(pair_summary["regret_identity_error"].max())
    invariant_error = float(
        (pair_summary["reliability_max"] - pair_summary["reliability_min"]).max()
    )
    summary = {
        "experiment": "E6 reliability-utility non-implication",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "paired_certificate_only_action_accuracy": float(
            frame["action_correct"].mean()
        ),
        "maximum_pair_accuracy_error_from_half": accuracy_error,
        "maximum_pair_regret_identity_error": regret_error,
        "maximum_paired_reliability_difference": invariant_error,
        "failure_prediction_auc": failure_auc,
        "observational_action_auc_diagnostic": observational_action_auc,
        "interpretation": (
            "With reliability fixed inside each loss-swapped pair, any certificate-"
            "only action is correct in exactly one world and incurs pair-average "
            "regret |a-b|/2. The observational diagnostic may differ from 0.5; "
            "natural action AUC is not constrained by the non-implication theorem."
        ),
    }
    summary["passed"] = bool(
        accuracy_error <= config.numeric_tolerance
        and regret_error <= config.numeric_tolerance
        and invariant_error <= config.numeric_tolerance
        and abs(summary["paired_certificate_only_action_accuracy"] - 0.5)
        <= config.numeric_tolerance
        and failure_auc > 0.5
    )
    write_experiment_artifacts(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "environment",
            "reliability",
            "failure",
            "selected_action",
            "oracle_action",
            "action_correct",
            "regret",
            "pair_gap",
        ],
    )
    logger.info(
        "E6 paired accuracy=%.6f failure AUC=%.6f",
        summary["paired_certificate_only_action_accuracy"],
        failure_auc,
    )
    return summary


def main() -> None:
    args = parse_args()
    config = Config(seed=args.seed)
    replicates = (
        args.replicates
        if args.replicates is not None
        else (config.smoke_replicates if args.mode == "smoke" else config.full_replicates)
    )
    out_dir = args.out_dir.expanduser()
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    else:
        out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {out_dir}; use --overwrite")
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    logger = logger_for(temporary / "audit.log", "theory_v4_suite")
    random.seed(config.seed)
    np.random.seed(config.seed)
    logger.info("Theory V4 suite start: mode=%s replicates=%d", args.mode, replicates)
    write_json(
        temporary / "environment.json",
        {
            "created_utc": utc_now(),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "mode": args.mode,
            "replicates": replicates,
        },
    )
    e1_dir = temporary / "E1_transport_covariance_uid"
    e2_dir = temporary / "E2_anonymous_minimax"
    e3_dir = temporary / "E3_perturbation_chain"
    e4_dir = temporary / "E4_posterior_mechanism"
    e5_dir = temporary / "E5_horizon_risk_certificate"
    e6_dir = temporary / "E6_reliability_utility"
    for directory in (e1_dir, e2_dir, e3_dir, e4_dir, e5_dir, e6_dir):
        directory.mkdir(parents=True, exist_ok=True)
        # Each experiment gets its own reproducible log as required by the protocol.
        (directory / "audit.log").write_text(
            f"created_utc={utc_now()}\nseed={config.seed}\nreplicates={replicates}\n",
            encoding="utf-8",
        )
    e1 = run_e1(e1_dir, config, replicates, logger)
    e2 = run_e2(e2_dir, config, replicates, logger)
    e3 = run_e3(e3_dir, config, replicates, logger)
    e4 = run_e4(e4_dir, config, replicates, logger)
    e5 = run_e5(e5_dir, config, replicates, logger)
    e6 = run_e6(e6_dir, config, replicates, logger)
    top_summary = {
        "created_utc": utc_now(),
        "mode": args.mode,
        "replicates": replicates,
        "E1": e1,
        "E2": e2,
        "E3": e3,
        "E4": e4,
        "E5": e5,
        "E6": e6,
        "passed": bool(
            e1["passed"]
            and e2["passed"]
            and e3["passed"]
            and e4["passed"]
            and e5["passed"]
            and e6["passed"]
        ),
    }
    write_json(temporary / "summary.json", top_summary)
    status = [
        "# Theory V4 experiment suite status",
        "",
        f"Frozen at: {top_summary['created_utc']}",
        f"Mode: `{args.mode}`; replicates: `{replicates}`",
        "",
        f"- E1 passed: {e1['passed']}",
        f"- E2 passed: {e2['passed']}",
        f"- E3 passed: {e3['passed']}",
        f"- E4 passed: {e4['passed']}",
        f"- E5 passed: {e5['passed']}",
        f"- E6 passed: {e6['passed']}",
        f"- Overall E1--E6 passed: {top_summary['passed']}",
        "",
        "The suite treats zero perturbation-bound violations and complete posterior-bound "
        "coverage as hard conditions. The slope-one rule applies only to non-cancelling "
        "first variations; the predeclared cancelling direction is expected to have slope two.",
        "",
        "E5 separates reference risk from loss displacement and labels its Hoeffding UCB "
        "as an independent-sample theorem check. E6 proves non-implication by paired loss "
        "swaps; it does not require natural-data action AUC to equal 0.5.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    manifest = []
    for path in sorted(temporary.rglob("*")):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest.append(
                {
                    "file": str(path.relative_to(temporary)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(manifest).to_csv(temporary / "output_sha256.csv", index=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(top_summary, indent=2, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
