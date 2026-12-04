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
DEFAULT_OUT = ROOT / "results" / "synthetic" / "task_quotient_routecert_e9"
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    seed: int = 20260719
    smoke_replicates: int = 12
    full_replicates: int = 300
    minimum_dimension: int = 5
    maximum_dimension: int = 12
    evidence_channels: int = 4
    numeric_tolerance: float = 3e-9
    relative_tolerance: float = 2e-8
    cvar_alpha: float = 0.90


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exact Theory V6 checks for background-quotient defects, leakage, "
            "task visibility, decision sensitivity, nonsmooth composite "
            "posteriors, CVaR stability, and drawdown path-risk bounds."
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
            ensure_ascii=False,
            indent=2,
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


def configure_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("task_quotient_routecert_e9")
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


def op_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord=2))


def fro_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord="fro"))


def orthonormal_basis(
    rng: np.random.Generator,
    rows: int,
    columns: int,
) -> np.ndarray:
    if columns == 0:
        return np.zeros((rows, 0), dtype=np.float64)
    q, _ = np.linalg.qr(rng.normal(size=(rows, columns)))
    return q[:, :columns]


def projector_from_basis(basis: np.ndarray) -> np.ndarray:
    return basis @ basis.T


def random_projector(
    rng: np.random.Generator,
    dimension: int,
    rank: int,
) -> np.ndarray:
    return projector_from_basis(orthonormal_basis(rng, dimension, rank))


def tolerance_pass(
    error: float,
    reference: float,
    config: Config,
) -> bool:
    return bool(
        error
        <= config.numeric_tolerance
        + config.relative_tolerance * max(abs(reference), 1.0)
    )


def write_experiment(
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
    pd.DataFrame(seed_rows).to_csv(directory / "seed_manifest.csv", index=False)
    available = [column for column in figure_columns if column in rows.columns]
    rows[available].to_csv(directory / "figure_source.csv", index=False)
    (directory / "audit.log").write_text(
        "\n".join(
            [
                f"created_utc={summary['created_utc']}",
                f"experiment={summary['experiment']}",
                f"rows={len(rows)}",
                f"passed={summary['passed']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def run_e9_a(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Rectangular background-quotient identity with explicit leakage."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 10_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        source_n = int(
            rng.integers(config.minimum_dimension, config.maximum_dimension + 1)
        )
        target_n = int(
            rng.integers(config.minimum_dimension, config.maximum_dimension + 1)
        )
        if target_n == source_n:
            target_n = (
                target_n + 1
                if target_n < config.maximum_dimension
                else target_n - 1
            )
        source_background_rank = int(rng.integers(1, source_n - 1))
        target_background_rank = int(rng.integers(1, target_n - 1))
        background_source = random_projector(
            rng, source_n, source_background_rank
        )
        background_target = random_projector(
            rng, target_n, target_background_rank
        )
        q_source = np.eye(source_n) - background_source
        q_target = np.eye(target_n) - background_target
        l_source = rng.normal(size=(source_n, source_n))
        l_target = rng.normal(size=(target_n, target_n))
        transport = rng.normal(size=(target_n, source_n))
        defect = l_target @ transport - transport @ l_source

        quotient_l_source = q_source @ l_source @ q_source
        quotient_l_target = q_target @ l_target @ q_target
        quotient_transport = q_target @ transport @ q_source
        quotient_defect = (
            quotient_l_target @ quotient_transport
            - quotient_transport @ quotient_l_source
        )
        outgoing_leakage = (
            q_target @ l_target @ background_target @ transport @ q_source
        )
        incoming_leakage = (
            q_target @ transport @ background_source @ l_source @ q_source
        )
        projected_defect = q_target @ defect @ q_source
        reconstructed = quotient_defect + outgoing_leakage - incoming_leakage
        identity_error = fro_norm(projected_defect - reconstructed)
        leakage_bound = (
            fro_norm(quotient_defect)
            + fro_norm(outgoing_leakage)
            + fro_norm(incoming_leakage)
        )
        projected_norm = fro_norm(projected_defect)
        bound_slack = leakage_bound - projected_norm
        passed = bool(
            tolerance_pass(identity_error, projected_norm, config)
            and bound_slack >= -config.numeric_tolerance
        )
        rows.append(
            {
                "replicate": replicate,
                "seed": seed,
                "source_dimension": source_n,
                "target_dimension": target_n,
                "rectangular": source_n != target_n,
                "source_background_rank": source_background_rank,
                "target_background_rank": target_background_rank,
                "projected_defect_fro": projected_norm,
                "quotient_defect_fro": fro_norm(quotient_defect),
                "outgoing_leakage_fro": fro_norm(outgoing_leakage),
                "incoming_leakage_fro": fro_norm(incoming_leakage),
                "identity_error_fro": identity_error,
                "triangle_bound": leakage_bound,
                "bound_slack": bound_slack,
                "passed": passed,
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "experiment": "E9-A rectangular background-quotient leakage identity",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "rectangular_fraction": float(frame["rectangular"].mean()),
        "maximum_identity_error": float(frame["identity_error_fro"].max()),
        "minimum_bound_slack": float(frame["bound_slack"].min()),
        "failures": int((~frame["passed"]).sum()),
    }
    summary["passed"] = bool(
        summary["failures"] == 0 and summary["rectangular_fraction"] == 1.0
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "projected_defect_fro",
            "quotient_defect_fro",
            "outgoing_leakage_fro",
            "incoming_leakage_fro",
            "triangle_bound",
        ],
    )
    logger.info(
        "E9-A failures=%d max identity error=%.3e",
        summary["failures"],
        summary["maximum_identity_error"],
    )
    return summary


def run_e9_b(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Invariant background construction: both leakage terms are exactly zero."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 20_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        background_rank = int(rng.integers(1, n - 1))
        basis = orthonormal_basis(rng, n, n)
        background_basis = basis[:, :background_rank]
        residual_basis = basis[:, background_rank:]
        background = projector_from_basis(background_basis)
        q = projector_from_basis(residual_basis)

        def block_operator() -> np.ndarray:
            bg = rng.normal(size=(background_rank, background_rank))
            residual_n = n - background_rank
            residual = rng.normal(size=(residual_n, residual_n))
            return (
                background_basis @ bg @ background_basis.T
                + residual_basis @ residual @ residual_basis.T
            )

        l_prev = block_operator()
        l_current = block_operator()
        p_bg = rng.normal(size=(background_rank, background_rank))
        residual_n = n - background_rank
        p_residual = rng.normal(size=(residual_n, residual_n))
        transport = (
            background_basis @ p_bg @ background_basis.T
            + residual_basis @ p_residual @ residual_basis.T
        )
        defect = l_current @ transport - transport @ l_prev
        quotient_defect = (
            (q @ l_current @ q) @ (q @ transport @ q)
            - (q @ transport @ q) @ (q @ l_prev @ q)
        )
        outgoing = q @ l_current @ background @ transport @ q
        incoming = q @ transport @ background @ l_prev @ q
        projected = q @ defect @ q
        equality_error = fro_norm(projected - quotient_defect)
        leakage_norm = fro_norm(outgoing) + fro_norm(incoming)
        passed = bool(
            tolerance_pass(equality_error, fro_norm(projected), config)
            and tolerance_pass(leakage_norm, 0.0, config)
        )
        rows.append(
            {
                "replicate": replicate,
                "seed": seed,
                "dimension": n,
                "background_rank": background_rank,
                "projected_defect_fro": fro_norm(projected),
                "quotient_defect_fro": fro_norm(quotient_defect),
                "leakage_fro": leakage_norm,
                "equality_error_fro": equality_error,
                "passed": passed,
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "experiment": "E9-B invariant-background zero-leakage reduction",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "maximum_leakage": float(frame["leakage_fro"].max()),
        "maximum_equality_error": float(frame["equality_error_fro"].max()),
        "failures": int((~frame["passed"]).sum()),
    }
    summary["passed"] = bool(summary["failures"] == 0)
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "background_rank",
            "projected_defect_fro",
            "quotient_defect_fro",
            "leakage_fro",
        ],
    )
    logger.info(
        "E9-B failures=%d max leakage=%.3e",
        summary["failures"],
        summary["maximum_leakage"],
    )
    return summary


def run_e9_c(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """One common evidence defect with visible and task-null projections."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 30_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        channels = config.evidence_channels
        l_current = rng.normal(size=(n, n))
        omega = rng.normal(size=(n, channels))
        y = l_current.T @ omega
        y_vector = y.reshape(-1)
        y_norm = float(np.linalg.norm(y_vector))
        if y_norm <= EPS:
            raise RuntimeError("Degenerate task-visibility construction")
        visible_direction = y_vector / y_norm
        random_direction = rng.normal(size=y_vector.shape)
        random_direction -= visible_direction * np.dot(
            visible_direction, random_direction
        )
        null_direction = random_direction / max(
            float(np.linalg.norm(random_direction)), EPS
        )
        gamma_visible = np.outer(visible_direction, visible_direction)
        gamma_null = np.outer(null_direction, null_direction)
        # Gamma is an explicit downstream projector on the vectorized
        # structural gradient.  It is kept distinct from Pi, which weights
        # the compatibility residual before applying L*.  Conflating the two
        # would require additional range/invertibility assumptions on L*.
        z_visible = gamma_visible @ y_vector
        z_null = gamma_null @ y_vector
        visible_ratio = float(np.linalg.norm(z_visible) / y_norm)
        null_ratio = float(np.linalg.norm(z_null) / y_norm)
        raw_evidence_norm = fro_norm(omega)
        passed = bool(
            raw_evidence_norm > EPS
            and abs(visible_ratio - 1.0) <= config.numeric_tolerance
            and null_ratio <= config.numeric_tolerance
        )
        for task_name, task_ratio, z_norm in (
            ("visible_task", visible_ratio, float(np.linalg.norm(z_visible))),
            ("task_nullspace", null_ratio, float(np.linalg.norm(z_null))),
        ):
            rows.append(
                {
                    "replicate": replicate,
                    "seed": seed,
                    "task": task_name,
                    "dimension": n,
                    "evidence_channels": channels,
                    "omega_fro": raw_evidence_norm,
                    "unprojected_task_gradient_norm": y_norm,
                    "task_projected_z_norm": z_norm,
                    "task_visibility_ratio": task_ratio,
                    "passed": passed,
                }
            )
    frame = pd.DataFrame(rows)
    visible = frame[frame["task"] == "visible_task"]
    null = frame[frame["task"] == "task_nullspace"]
    summary = {
        "experiment": "E9-C task visibility and exact task-nullspace boundary",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "minimum_visible_ratio": float(visible["task_visibility_ratio"].min()),
        "maximum_null_ratio": float(null["task_visibility_ratio"].max()),
        "nonzero_evidence_fraction": float((frame["omega_fro"] > EPS).mean()),
        "failures": int((~frame["passed"]).sum()),
    }
    summary["passed"] = bool(summary["failures"] == 0)
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "task",
            "omega_fro",
            "task_projected_z_norm",
            "task_visibility_ratio",
        ],
    )
    logger.info(
        "E9-C failures=%d max null ratio=%.3e",
        summary["failures"],
        summary["maximum_null_ratio"],
    )
    return summary


def run_e9_d(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Sharp certificate-to-decision sensitivity and quadratic regret."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 40_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        alpha = float(rng.uniform(0.2, 2.0))
        cross_lipschitz = float(rng.uniform(0.3, 2.5))
        certificate = float(rng.uniform(0.1, 2.0))
        direction = rng.normal(size=n)
        direction /= max(float(np.linalg.norm(direction)), EPS)
        mu_reference = rng.normal(size=n)
        mu_true = mu_reference + certificate * direction
        cross_map = cross_lipschitz * np.eye(n)
        action_reference = cross_map @ mu_reference / alpha
        action_true = cross_map @ mu_true / alpha
        action_displacement = float(
            np.linalg.norm(action_true - action_reference)
        )
        action_bound = cross_lipschitz * certificate / alpha
        decision_hessian = alpha * np.eye(n)

        def decision_objective(action: np.ndarray, mu: np.ndarray) -> float:
            return float(
                0.5 * action @ decision_hessian @ action
                - action @ cross_map @ mu
            )

        regret = decision_objective(action_reference, mu_true) - decision_objective(
            action_true, mu_true
        )
        regret_bound = 0.5 * alpha * action_bound**2
        displacement_error = abs(action_displacement - action_bound)
        regret_error = abs(regret - regret_bound)
        passed = bool(
            tolerance_pass(displacement_error, action_bound, config)
            and tolerance_pass(regret_error, regret_bound, config)
        )
        rows.append(
            {
                "replicate": replicate,
                "seed": seed,
                "dimension": n,
                "decision_strong_convexity": alpha,
                "cross_gradient_lipschitz": cross_lipschitz,
                "state_certificate": certificate,
                "action_displacement": action_displacement,
                "action_sensitivity_bound": action_bound,
                "action_equality_error": displacement_error,
                "decision_regret": regret,
                "quadratic_regret_bound": regret_bound,
                "regret_equality_error": regret_error,
                "passed": passed,
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "experiment": "E9-D sharp certificate-to-decision sensitivity",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "maximum_action_equality_error": float(frame["action_equality_error"].max()),
        "maximum_regret_equality_error": float(frame["regret_equality_error"].max()),
        "failures": int((~frame["passed"]).sum()),
    }
    summary["passed"] = bool(summary["failures"] == 0)
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "state_certificate",
            "action_displacement",
            "action_sensitivity_bound",
            "decision_regret",
            "quadratic_regret_bound",
        ],
    )
    logger.info(
        "E9-D failures=%d max action equality error=%.3e",
        summary["failures"],
        summary["maximum_action_equality_error"],
    )
    return summary


def soft_threshold(value: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(value) * np.maximum(np.abs(value) - threshold, 0.0)


def minimum_norm_l1_subgradient(
    point: np.ndarray,
    smooth_gradient: np.ndarray,
    l1_weight: float,
) -> np.ndarray:
    result = smooth_gradient.copy()
    positive = point > 0.0
    negative = point < 0.0
    zero = ~(positive | negative)
    result[positive] += l1_weight
    result[negative] -= l1_weight
    # At zero choose the subgradient in [-gamma, gamma] minimizing the
    # residual norm coordinatewise.
    result[zero] = soft_threshold(smooth_gradient[zero], l1_weight)
    return result


def run_e9_e(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Nonsmooth strongly-convex composite posterior via exact proximal form."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 50_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        diagonal = rng.uniform(0.3, 3.0, size=n)
        strong_monotonicity = float(diagonal.min())
        l1_weight = float(rng.uniform(0.02, 0.4))
        center = rng.normal(size=n)
        reference = rng.normal(size=n)
        # F(x)=1/2 sum h_i (x_i-center_i)^2 + gamma ||x||_1.
        solution = soft_threshold(center, l1_weight / diagonal)
        smooth_gradient_reference = diagonal * (reference - center)
        residual = minimum_norm_l1_subgradient(
            reference, smooth_gradient_reference, l1_weight
        )
        displacement = float(np.linalg.norm(solution - reference))
        residual_norm = float(np.linalg.norm(residual))
        upper_bound = residual_norm / strong_monotonicity
        bound_slack = upper_bound - displacement
        stationarity_residual = minimum_norm_l1_subgradient(
            solution,
            diagonal * (solution - center),
            l1_weight,
        )
        stationarity_error = float(np.linalg.norm(stationarity_residual))
        passed = bool(
            bound_slack >= -config.numeric_tolerance
            and tolerance_pass(stationarity_error, residual_norm, config)
        )
        rows.append(
            {
                "replicate": replicate,
                "seed": seed,
                "dimension": n,
                "strong_monotonicity": strong_monotonicity,
                "l1_weight": l1_weight,
                "reference_residual_norm": residual_norm,
                "posterior_displacement": displacement,
                "strong_monotone_upper_bound": upper_bound,
                "bound_slack": bound_slack,
                "stationarity_error": stationarity_error,
                "solution_zero_fraction": float(np.mean(solution == 0.0)),
                "passed": passed,
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "experiment": "E9-E nonsmooth strongly-monotone posterior bound",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "minimum_bound_slack": float(frame["bound_slack"].min()),
        "maximum_stationarity_error": float(frame["stationarity_error"].max()),
        "mean_solution_zero_fraction": float(frame["solution_zero_fraction"].mean()),
        "failures": int((~frame["passed"]).sum()),
    }
    summary["passed"] = bool(summary["failures"] == 0)
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "l1_weight",
            "reference_residual_norm",
            "posterior_displacement",
            "strong_monotone_upper_bound",
            "solution_zero_fraction",
        ],
    )
    logger.info(
        "E9-E failures=%d min bound slack=%.3e",
        summary["failures"],
        summary["minimum_bound_slack"],
    )
    return summary


def empirical_cvar(losses: np.ndarray, alpha: float) -> float:
    losses = np.asarray(losses, dtype=np.float64).reshape(-1)
    # The convex auxiliary representation is exact for the empirical law.
    candidates = np.unique(losses)
    values = [
        eta + np.maximum(losses - eta, 0.0).mean() / (1.0 - alpha)
        for eta in candidates
    ]
    return float(min(values))


def maximum_drawdown_from_increments(increments: np.ndarray) -> float:
    cumulative = np.concatenate(
        [np.asarray([0.0]), np.cumsum(np.asarray(increments, dtype=np.float64))]
    )
    running_peak = np.maximum.accumulate(cumulative)
    return float(np.max(running_peak - cumulative))


def run_e9_f(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """CVaR sup-norm stability and maximum-drawdown path bound."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 60_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        horizon = int(rng.integers(4, 40))
        first = rng.normal(scale=0.05, size=horizon)
        second = first + rng.normal(scale=0.015, size=horizon)
        sup_difference = float(np.max(np.abs(first - second)))
        cvar_first = empirical_cvar(first, config.cvar_alpha)
        cvar_second = empirical_cvar(second, config.cvar_alpha)
        cvar_difference = abs(cvar_first - cvar_second)
        cvar_slack = sup_difference - cvar_difference
        mdd_first = maximum_drawdown_from_increments(first)
        mdd_second = maximum_drawdown_from_increments(second)
        mdd_difference = abs(mdd_first - mdd_second)
        increment_l2 = float(np.linalg.norm(first - second))
        mdd_bound = 2.0 * math.sqrt(horizon) * increment_l2
        mdd_slack = mdd_bound - mdd_difference
        passed = bool(
            cvar_slack >= -config.numeric_tolerance
            and mdd_slack >= -config.numeric_tolerance
        )
        rows.append(
            {
                "replicate": replicate,
                "seed": seed,
                "horizon": horizon,
                "cvar_alpha": config.cvar_alpha,
                "cvar_difference": cvar_difference,
                "cvar_sup_norm_bound": sup_difference,
                "cvar_bound_slack": cvar_slack,
                "drawdown_difference": mdd_difference,
                "increment_l2_difference": increment_l2,
                "drawdown_path_bound": mdd_bound,
                "drawdown_bound_slack": mdd_slack,
                "passed": passed,
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "experiment": "E9-F CVaR and maximum-drawdown risk stability",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "minimum_cvar_bound_slack": float(frame["cvar_bound_slack"].min()),
        "minimum_drawdown_bound_slack": float(
            frame["drawdown_bound_slack"].min()
        ),
        "failures": int((~frame["passed"]).sum()),
        "interpretation": (
            "Empirical CVaR is one-Lipschitz in scenario sup norm. Maximum "
            "drawdown of cumulative additive paths is bounded by twice the "
            "cumulative-path sup norm, hence by 2*sqrt(h)*increment-L2."
        ),
    }
    summary["passed"] = bool(summary["failures"] == 0)
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "horizon",
            "cvar_difference",
            "cvar_sup_norm_bound",
            "drawdown_difference",
            "drawdown_path_bound",
        ],
    )
    logger.info(
        "E9-F failures=%d min CVaR slack=%.3e min MDD slack=%.3e",
        summary["failures"],
        summary["minimum_cvar_bound_slack"],
        summary["minimum_drawdown_bound_slack"],
    )
    return summary


def main() -> None:
    args = parse_args()
    config = Config(seed=args.seed)
    replicates = (
        args.replicates
        if args.replicates is not None
        else (
            config.smoke_replicates
            if args.mode == "smoke"
            else config.full_replicates
        )
    )
    out_dir = args.out_dir.expanduser()
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_dir}; use --overwrite")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(temporary / "audit.log")
    logger.info(
        "Task-quotient ROUTECERT E9 start: mode=%s replicates=%d seed=%d",
        args.mode,
        replicates,
        config.seed,
    )
    summaries = {
        "E9_A": run_e9_a(
            temporary / "E9_A_background_quotient_identity",
            config,
            replicates,
            logger,
        ),
        "E9_B": run_e9_b(
            temporary / "E9_B_zero_leakage_reduction",
            config,
            replicates,
            logger,
        ),
        "E9_C": run_e9_c(
            temporary / "E9_C_task_visibility",
            config,
            replicates,
            logger,
        ),
        "E9_D": run_e9_d(
            temporary / "E9_D_decision_sensitivity",
            config,
            replicates,
            logger,
        ),
        "E9_E": run_e9_e(
            temporary / "E9_E_nonsmooth_posterior",
            config,
            replicates,
            logger,
        ),
        "E9_F": run_e9_f(
            temporary / "E9_F_tail_and_drawdown_risk",
            config,
            replicates,
            logger,
        ),
    }
    summary = {
        "created_utc": utc_now(),
        "mode": args.mode,
        "replicates": replicates,
        "seed": config.seed,
        "scope": "exact synthetic Theory V6 and algorithm validation only",
        **summaries,
        "passed": bool(all(item["passed"] for item in summaries.values())),
        "domain_adaptation_gate": (
            "Only after all E9 checks pass may finance, EEG, and traffic "
            "contracts use background quotienting or decision adapters."
        ),
    }
    write_json(temporary / "summary.json", summary)
    write_json(temporary / "config.json", asdict(config))
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    status_lines = [
        "# Task-conditioned quotient ROUTECERT E9",
        "",
        f"Frozen at: {summary['created_utc']}",
        "",
        f"Decision: **{'PASS' if summary['passed'] else 'FAIL'}**",
        f"Mode: `{args.mode}`",
        f"Replicates per check: {replicates}",
        "",
        "Validated layers:",
        "",
        "- rectangular background-quotient leakage identity",
        "- invariant-background zero-leakage reduction",
        "- task visibility and exact task-nullspace boundary",
        "- sharp certificate-to-decision sensitivity",
        "- nonsmooth strongly-monotone posterior bound",
        "- CVaR and maximum-drawdown path-risk stability",
        "",
        "This is exact synthetic evidence, not a real-domain performance claim.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    manifest_rows = []
    for path in sorted(temporary.rglob("*")):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest_rows.append(
                {
                    "file": str(path.relative_to(temporary)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(
        temporary / "output_sha256.csv", index=False
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
