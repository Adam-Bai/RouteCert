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
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = (
    ROOT
    / "results"
    / "synthetic"
    / "graph_reviewer_falsification_suite_v1"
)
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    seed: int = 20260719
    smoke_replicates: int = 8
    full_replicates: int = 200
    severities: tuple[float, ...] = (0.25, 0.50, 1.00)
    tv_levels: tuple[float, ...] = (
        0.0,
        0.10,
        0.25,
        0.50,
        0.75,
        0.95,
        1.0,
    )
    random_estimators_per_tv: int = 4
    mpnn_layers: int = 3
    mpnn_hidden_channels: int = 6
    operator_mismatch_levels: tuple[float, ...] = (
        0.0,
        0.02,
        0.05,
        0.10,
        0.20,
        0.35,
        0.50,
        0.75,
        1.00,
    )
    operator_gate_threshold: float = 0.10
    numeric_tolerance: float = 5e-9
    relative_tolerance: float = 5e-8
    legal_transport_false_alarm_limit: float = 0.01
    smoke_complexity_sizes: tuple[int, ...] = (128, 256, 512)
    full_complexity_sizes: tuple[int, ...] = (
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
    )
    complexity_degrees: tuple[int, ...] = (8, 16)
    complexity_channels: tuple[int, ...] = (16, 64)
    complexity_dense_maximum_n: int = 512
    complexity_smoke_repeats: int = 1
    complexity_full_repeats: int = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exact graph-reviewer falsification checks for ROUTECERT: "
            "matched task-null/task-visible systems, correspondence-to-"
            "posterior minimax, transported MPNN recursion, operator-gate "
            "placebos, functional-map ambiguity, and sparse scaling."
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


def configure_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("graph_reviewer_falsification_suite_v1")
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


def nontrivial_swap() -> np.ndarray:
    return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)


def posterior_row(
    *,
    replicate: int,
    seed: int,
    severity: float,
    regime: str,
    l_source: np.ndarray,
    l_target: np.ndarray,
    transport: np.ndarray,
    mu_source: np.ndarray,
    pi: np.ndarray,
    nu: float,
    base_curvature: float,
    nuisance_gradient: np.ndarray,
    head: np.ndarray,
    config: Config,
) -> dict[str, Any]:
    mu_bar = transport @ mu_source
    defect = l_target @ transport - transport @ l_source
    omega = defect @ mu_source
    z = nu * l_target.T @ pi @ omega
    hessian = (
        base_curvature * np.eye(l_target.shape[0])
        + nu * l_target.T @ pi @ l_target
    )
    total_gradient = nuisance_gradient + z
    displacement = -np.linalg.solve(hessian, total_gradient)
    displacement_norm = float(np.linalg.norm(displacement))
    curvature = np.linalg.eigvalsh(0.5 * (hessian + hessian.T))
    curvature_min = float(curvature.min())
    curvature_max = float(curvature.max())
    gradient_norm = float(np.linalg.norm(total_gradient))
    lower_bound = gradient_norm / curvature_max
    upper_bound = gradient_norm / curvature_min
    head_norm = float(np.linalg.norm(head))
    loss_displacement = float(abs(head @ displacement))
    horizon_certificate = head_norm * upper_bound
    bound_pass = bool(
        displacement_norm >= lower_bound - config.numeric_tolerance
        and displacement_norm <= upper_bound + config.numeric_tolerance
        and loss_displacement <= horizon_certificate + config.numeric_tolerance
    )
    return {
        "replicate": replicate,
        "seed": seed,
        "severity": severity,
        "regime": regime,
        "raw_graph_drift_op": op_norm(l_target - l_source),
        "raw_graph_drift_fro": fro_norm(l_target - l_source),
        "operator_defect_op": op_norm(defect),
        "operator_defect_fro": fro_norm(defect),
        "omega_norm": float(np.linalg.norm(omega)),
        "z_norm": float(np.linalg.norm(z)),
        "b_norm": float(np.linalg.norm(nuisance_gradient)),
        "complete_gradient_norm": gradient_norm,
        "posterior_displacement": displacement_norm,
        "head_loss_displacement": loss_displacement,
        "posterior_lower_bound": lower_bound,
        "posterior_upper_bound": upper_bound,
        "horizon_certificate": horizon_certificate,
        "curvature_min": curvature_min,
        "curvature_max": curvature_max,
        "head_norm": head_norm,
        "transport_norm": op_norm(transport),
        "mu_bar_norm": float(np.linalg.norm(mu_bar)),
        "bound_pass": bound_pass,
    }


def pair_discrimination(
    frame: pd.DataFrame,
    score: str,
) -> float:
    pivot = frame.pivot_table(
        index=["replicate", "severity"],
        columns="regime",
        values=score,
        aggfunc="first",
    )
    difference = pivot["task_visible"] - pivot["task_null"]
    values = np.where(
        difference > 1e-12,
        1.0,
        np.where(difference < -1e-12, 0.0, 0.5),
    )
    return float(np.mean(values))


def run_e10_a(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Seven-cell matched falsification of graph-, evidence-, and task-blind scores."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    identity = np.eye(2, dtype=np.float64)
    swap = nontrivial_swap()
    mu = np.array([1.0, 0.0], dtype=np.float64)
    pi = np.diag([1.0, 0.0])
    head = np.array([1.0, 0.0], dtype=np.float64)
    zero = np.zeros(2, dtype=np.float64)
    for replicate in range(replicates):
        seed = config.seed + 10_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        base_curvature = float(rng.uniform(0.75, 2.0))
        nu = float(rng.uniform(0.25, 1.0))
        legal_eigenvalues = np.sort(rng.uniform(0.2, 1.7, size=2))
        if abs(legal_eigenvalues[1] - legal_eigenvalues[0]) < 0.2:
            legal_eigenvalues[1] += 0.35
        for severity in config.severities:
            # Legal reparameterization: raw coordinates move, both paths commute.
            legal_source = severity * np.diag(legal_eigenvalues)
            legal_target = swap @ legal_source @ swap.T
            rows.append(
                posterior_row(
                    replicate=replicate,
                    seed=seed,
                    severity=severity,
                    regime="legal_transport",
                    l_source=legal_source,
                    l_target=legal_target,
                    transport=swap,
                    mu_source=mu,
                    pi=pi,
                    nu=nu,
                    base_curvature=base_curvature,
                    nuisance_gradient=zero,
                    head=head,
                    config=config,
                )
            )

            # D is nonzero, but the carried evidence lies in its kernel.
            evidence_null = severity * np.diag([0.0, 1.0])
            rows.append(
                posterior_row(
                    replicate=replicate,
                    seed=seed,
                    severity=severity,
                    regime="evidence_null",
                    l_source=np.zeros((2, 2)),
                    l_target=evidence_null,
                    transport=identity,
                    mu_source=mu,
                    pi=pi,
                    nu=nu,
                    base_curvature=base_curvature,
                    nuisance_gradient=zero,
                    head=head,
                    config=config,
                )
            )

            # These matrices have identical spectra, operator/Frobenius norms,
            # raw drift, D norm, omega norm, head norm, and curvature spectrum.
            task_null = severity * swap
            task_visible = severity * np.diag([1.0, -1.0])
            rows.append(
                posterior_row(
                    replicate=replicate,
                    seed=seed,
                    severity=severity,
                    regime="task_null",
                    l_source=np.zeros((2, 2)),
                    l_target=task_null,
                    transport=identity,
                    mu_source=mu,
                    pi=pi,
                    nu=nu,
                    base_curvature=base_curvature,
                    nuisance_gradient=zero,
                    head=head,
                    config=config,
                )
            )
            visible = posterior_row(
                replicate=replicate,
                seed=seed,
                severity=severity,
                regime="task_visible",
                l_source=np.zeros((2, 2)),
                l_target=task_visible,
                transport=identity,
                mu_source=mu,
                pi=pi,
                nu=nu,
                base_curvature=base_curvature,
                nuisance_gradient=zero,
                head=head,
                config=config,
            )
            rows.append(visible)

            z_visible = np.array(
                [visible["z_norm"], 0.0],
                dtype=np.float64,
            )
            rows.append(
                posterior_row(
                    replicate=replicate,
                    seed=seed,
                    severity=severity,
                    regime="cancellation",
                    l_source=np.zeros((2, 2)),
                    l_target=task_visible,
                    transport=identity,
                    mu_source=mu,
                    pi=pi,
                    nu=nu,
                    base_curvature=base_curvature,
                    nuisance_gradient=-z_visible,
                    head=head,
                    config=config,
                )
            )

            reference_operator = severity * np.diag([1.0, -1.0])
            rows.append(
                posterior_row(
                    replicate=replicate,
                    seed=seed,
                    severity=severity,
                    regime="reference_only",
                    l_source=reference_operator,
                    l_target=reference_operator,
                    transport=identity,
                    mu_source=mu,
                    pi=pi,
                    nu=nu,
                    base_curvature=base_curvature,
                    nuisance_gradient=severity * head,
                    head=head,
                    config=config,
                )
            )

            rows.append(
                posterior_row(
                    replicate=replicate,
                    seed=seed,
                    severity=severity,
                    regime="mechanism_off",
                    l_source=np.zeros((2, 2)),
                    l_target=task_visible,
                    transport=identity,
                    mu_source=mu,
                    pi=pi,
                    nu=0.0,
                    base_curvature=base_curvature,
                    nuisance_gradient=zero,
                    head=head,
                    config=config,
                )
            )
    frame = pd.DataFrame(rows)
    matched = frame[frame["regime"].isin(["task_null", "task_visible"])]
    metric_match_errors: dict[str, float] = {}
    for column in (
        "raw_graph_drift_op",
        "raw_graph_drift_fro",
        "operator_defect_op",
        "operator_defect_fro",
        "omega_norm",
        "curvature_min",
        "curvature_max",
        "head_norm",
    ):
        pivot = matched.pivot_table(
            index=["replicate", "severity"],
            columns="regime",
            values=column,
            aggfunc="first",
        )
        metric_match_errors[column] = float(
            np.max(np.abs(pivot["task_visible"] - pivot["task_null"]))
        )
    legal = frame[frame["regime"] == "legal_transport"]
    legal_routecert_false_alarm = float(
        (legal["horizon_certificate"] > config.numeric_tolerance).mean()
    )
    legal_raw_drift_alarm = float(
        (legal["raw_graph_drift_op"] > config.numeric_tolerance).mean()
    )
    cancellation = frame[frame["regime"] == "cancellation"]
    mechanism_off = frame[frame["regime"] == "mechanism_off"]
    task_null = frame[frame["regime"] == "task_null"]
    task_visible = frame[frame["regime"] == "task_visible"]
    summary = {
        "experiment": "E10-A seven-cell matched graph-reviewer falsification",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "regimes": sorted(frame["regime"].unique().tolist()),
        "posterior_bound_violations": int((~frame["bound_pass"]).sum()),
        "matched_metric_maximum_errors": metric_match_errors,
        "raw_drift_task_pair_accuracy": pair_discrimination(
            matched, "raw_graph_drift_op"
        ),
        "operator_defect_task_pair_accuracy": pair_discrimination(
            matched, "operator_defect_op"
        ),
        "omega_task_pair_accuracy": pair_discrimination(matched, "omega_norm"),
        "z_task_pair_accuracy": pair_discrimination(matched, "z_norm"),
        "complete_gradient_task_pair_accuracy": pair_discrimination(
            matched, "complete_gradient_norm"
        ),
        "legal_routecert_false_alarm_fraction": legal_routecert_false_alarm,
        "legal_raw_drift_alarm_fraction": legal_raw_drift_alarm,
        "task_null_maximum_z": float(task_null["z_norm"].max()),
        "task_visible_minimum_z": float(task_visible["z_norm"].min()),
        "cancellation_maximum_complete_gradient": float(
            cancellation["complete_gradient_norm"].max()
        ),
        "cancellation_maximum_displacement": float(
            cancellation["posterior_displacement"].max()
        ),
        "mechanism_off_maximum_certificate": float(
            mechanism_off["horizon_certificate"].max()
        ),
        "interpretation": (
            "Raw graph drift, operator norm, and evidence norm are exactly "
            "matched between task-null and task-visible instances. Only the "
            "task pullback z separates them; only b+z handles cancellation."
        ),
    }
    summary["passed"] = bool(
        summary["posterior_bound_violations"] == 0
        and max(metric_match_errors.values()) <= 5e-9
        and abs(summary["raw_drift_task_pair_accuracy"] - 0.5) <= 1e-12
        and abs(summary["operator_defect_task_pair_accuracy"] - 0.5) <= 1e-12
        and abs(summary["omega_task_pair_accuracy"] - 0.5) <= 1e-12
        and summary["z_task_pair_accuracy"] == 1.0
        and legal_routecert_false_alarm
        <= config.legal_transport_false_alarm_limit
        and summary["task_null_maximum_z"] <= config.numeric_tolerance
        and summary["task_visible_minimum_z"] > config.numeric_tolerance
        and summary["cancellation_maximum_complete_gradient"]
        <= config.numeric_tolerance
        and summary["cancellation_maximum_displacement"]
        <= config.numeric_tolerance
        and summary["mechanism_off_maximum_certificate"]
        <= config.numeric_tolerance
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "severity",
            "regime",
            "raw_graph_drift_op",
            "operator_defect_op",
            "omega_norm",
            "z_norm",
            "complete_gradient_norm",
            "head_loss_displacement",
            "horizon_certificate",
        ],
    )
    logger.info(
        "E10-A failures=%d legal false alarm=%.6f z-pair accuracy=%.3f",
        summary["posterior_bound_violations"],
        legal_routecert_false_alarm,
        summary["z_task_pair_accuracy"],
    )
    return summary


def exact_binary_vector_risks(
    q0: float,
    q1: float,
    target0: np.ndarray,
    target1: np.ndarray,
    estimate0: np.ndarray,
    estimate1: np.ndarray,
) -> tuple[float, float]:
    risk0 = (
        (1.0 - q0) * np.linalg.norm(estimate0 - target0)
        + q0 * np.linalg.norm(estimate1 - target0)
    )
    risk1 = (
        (1.0 - q1) * np.linalg.norm(estimate0 - target1)
        + q1 * np.linalg.norm(estimate1 - target1)
    )
    return float(risk0), float(risk1)


def run_e10_b(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Sharp correspondence-to-posterior Le Cam lower bound."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    mu = np.array([1.0, 0.0])
    l_source = np.array([[0.0, 0.0], [1.0, 0.0]])
    p0 = np.eye(2)
    p1 = np.diag([1.0, -1.0])
    l_target = np.eye(2)
    pi = np.eye(2)
    for replicate in range(replicates):
        seed = config.seed + 20_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        nu = float(rng.uniform(0.2, 1.0))
        smoothness = float(rng.uniform(nu + 0.5, nu + 3.0))
        mu_bar0 = p0 @ mu
        mu_bar1 = p1 @ mu
        omega0 = l_target @ mu_bar0 - p0 @ l_source @ mu
        omega1 = l_target @ mu_bar1 - p1 @ l_source @ mu
        z0 = nu * l_target.T @ pi @ omega0
        z1 = nu * l_target.T @ pi @ omega1
        posterior0 = mu_bar0 - z0 / smoothness
        posterior1 = mu_bar1 - z1 / smoothness
        separation = float(np.linalg.norm(posterior0 - posterior1))
        curvature_lower = float(np.linalg.norm(z0 - z1) / smoothness)
        state_transport_error = float(np.linalg.norm(mu_bar0 - mu_bar1))
        relation_transport_difference = float(
            np.linalg.norm(p0 @ l_source @ mu - p1 @ l_source @ mu)
        )
        for tv in config.tv_levels:
            q0 = 0.5 * (1.0 - tv)
            q1 = 0.5 * (1.0 + tv)
            lower_bound = 0.5 * curvature_lower * (1.0 - tv)
            candidates: list[tuple[str, np.ndarray, np.ndarray]] = [
                ("sharp_likelihood_rule", posterior0, posterior1)
            ]
            direction = posterior1 - posterior0
            for index in range(config.random_estimators_per_tv):
                alpha0, alpha1 = rng.uniform(-0.5, 1.5, size=2)
                candidates.append(
                    (
                        f"random_{index}",
                        posterior0 + alpha0 * direction,
                        posterior0 + alpha1 * direction,
                    )
                )
            for estimator_kind, estimate0, estimate1 in candidates:
                risk0, risk1 = exact_binary_vector_risks(
                    q0,
                    q1,
                    posterior0,
                    posterior1,
                    estimate0,
                    estimate1,
                )
                maximum_risk = max(risk0, risk1)
                slack = maximum_risk - lower_bound
                equality_error = (
                    abs(maximum_risk - lower_bound)
                    if estimator_kind == "sharp_likelihood_rule"
                    else np.nan
                )
                passed = bool(
                    state_transport_error <= config.numeric_tolerance
                    and relation_transport_difference > config.numeric_tolerance
                    and tolerance_pass(
                        abs(separation - curvature_lower),
                        separation,
                        config,
                    )
                    and slack >= -config.numeric_tolerance
                    and (
                        estimator_kind != "sharp_likelihood_rule"
                        or tolerance_pass(equality_error, lower_bound, config)
                    )
                )
                rows.append(
                    {
                        "replicate": replicate,
                        "seed": seed,
                        "tv": tv,
                        "nu": nu,
                        "smoothness_M": smoothness,
                        "state_transport_error": state_transport_error,
                        "relation_transport_difference": (
                            relation_transport_difference
                        ),
                        "z_separation": float(np.linalg.norm(z0 - z1)),
                        "posterior_separation": separation,
                        "curvature_separation_lower_bound": curvature_lower,
                        "estimator_kind": estimator_kind,
                        "risk_model_0": risk0,
                        "risk_model_1": risk1,
                        "maximum_risk": maximum_risk,
                        "minimax_lower_bound": lower_bound,
                        "bound_slack": slack,
                        "sharp_equality_error": equality_error,
                        "passed": passed,
                    }
                )
    frame = pd.DataFrame(rows)
    sharp = frame[frame["estimator_kind"] == "sharp_likelihood_rule"]
    summary = {
        "experiment": "E10-B correspondence-to-posterior sharp minimax",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "tv_levels": list(config.tv_levels),
        "failures": int((~frame["passed"]).sum()),
        "maximum_state_transport_error": float(
            frame["state_transport_error"].max()
        ),
        "minimum_relation_transport_difference": float(
            frame["relation_transport_difference"].min()
        ),
        "maximum_curvature_equality_error": float(
            np.max(
                np.abs(
                    frame["posterior_separation"]
                    - frame["curvature_separation_lower_bound"]
                )
            )
        ),
        "minimum_estimator_slack": float(frame["bound_slack"].min()),
        "maximum_sharp_equality_error": float(
            sharp["sharp_equality_error"].max()
        ),
        "lower_bound": "||z0-z1|| * (1-TV) / (2M)",
        "interpretation": (
            "The two transports agree on the transported state but disagree "
            "on transported relational evidence. The sharp TV lower bound "
            "therefore propagates to the mechanism-aligned posterior."
        ),
    }
    summary["passed"] = bool(
        summary["failures"] == 0
        and summary["maximum_state_transport_error"]
        <= config.numeric_tolerance
        and summary["minimum_relation_transport_difference"] > 0.0
        and summary["maximum_curvature_equality_error"]
        <= config.numeric_tolerance
        and summary["maximum_sharp_equality_error"]
        <= config.numeric_tolerance
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "tv",
            "estimator_kind",
            "posterior_separation",
            "maximum_risk",
            "minimax_lower_bound",
            "bound_slack",
        ],
    )
    logger.info(
        "E10-B failures=%d maximum sharp error=%.3e",
        summary["failures"],
        summary["maximum_sharp_equality_error"],
    )
    return summary


def scaled_random_operator(
    rng: np.random.Generator,
    rows: int,
    columns: int,
    maximum_norm: float,
) -> np.ndarray:
    matrix = rng.normal(size=(rows, columns))
    return matrix * (maximum_norm / max(op_norm(matrix), EPS))


def random_permutation(rng: np.random.Generator, n: int) -> np.ndarray:
    order = rng.permutation(n)
    return np.eye(n)[order]


def partial_injection(
    rng: np.random.Generator,
    n_target: int,
    n_source: int,
) -> np.ndarray:
    target_rows = rng.choice(n_target, size=n_source, replace=False)
    matrix = np.zeros((n_target, n_source), dtype=np.float64)
    matrix[target_rows, np.arange(n_source)] = 1.0
    return matrix


def row_stochastic(
    rng: np.random.Generator,
    n_target: int,
    n_source: int,
) -> np.ndarray:
    matrix = rng.uniform(0.0, 1.0, size=(n_target, n_source))
    return matrix / np.maximum(matrix.sum(axis=1, keepdims=True), EPS)


def relu(array: np.ndarray) -> np.ndarray:
    return np.maximum(array, 0.0)


def run_e10_c(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Layerwise rectangular transported-MPNN recursion."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 30_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n_source = int(rng.integers(4, 9))
        channels = config.mpnn_hidden_channels
        for transport_kind in (
            "legal_permutation",
            "partial_injection",
            "soft_transport",
            "directed_identity",
        ):
            if transport_kind in ("legal_permutation", "directed_identity"):
                n_target = n_source
            else:
                n_target = n_source + int(rng.integers(1, 4))
            if transport_kind == "legal_permutation":
                transport = random_permutation(rng, n_source)
            elif transport_kind == "partial_injection":
                transport = partial_injection(rng, n_target, n_source)
            elif transport_kind == "soft_transport":
                transport = row_stochastic(rng, n_target, n_source)
            else:
                transport = np.eye(n_source)
            h_source = rng.normal(size=(n_source, channels))
            if transport_kind == "legal_permutation":
                h_target = transport @ h_source
            else:
                h_target = (
                    transport @ h_source
                    + 0.03 * rng.normal(size=(n_target, channels))
                )
            recursive_bound = fro_norm(h_target - transport @ h_source)
            for layer in range(config.mpnn_layers):
                l_source = scaled_random_operator(
                    rng, n_source, n_source, maximum_norm=0.85
                )
                if transport_kind == "legal_permutation":
                    l_target = transport @ l_source @ transport.T
                else:
                    l_target = scaled_random_operator(
                        rng, n_target, n_target, maximum_norm=0.85
                    )
                weight = scaled_random_operator(
                    rng, channels, channels, maximum_norm=0.90
                )
                source_linear = l_source @ h_source @ weight
                target_linear = l_target @ h_target @ weight
                h_source_next = relu(source_linear)
                h_target_next = relu(target_linear)
                error_current = h_target - transport @ h_source
                error_next = h_target_next - transport @ h_source_next
                defect = l_target @ transport - transport @ l_source
                activation_residual = (
                    relu(transport @ source_linear)
                    - transport @ relu(source_linear)
                )
                a_coefficient = op_norm(l_target) * op_norm(weight)
                forcing = op_norm(weight) * fro_norm(defect @ h_source)
                activation_error = fro_norm(activation_residual)
                one_step_bound = (
                    a_coefficient * fro_norm(error_current)
                    + forcing
                    + activation_error
                )
                recursive_bound = (
                    a_coefficient * recursive_bound
                    + forcing
                    + activation_error
                )
                actual_error = fro_norm(error_next)
                residual_expected_zero = transport_kind in (
                    "legal_permutation",
                    "partial_injection",
                    "directed_identity",
                )
                passed = bool(
                    actual_error
                    <= one_step_bound
                    + config.numeric_tolerance
                    + config.relative_tolerance * max(one_step_bound, 1.0)
                    and actual_error
                    <= recursive_bound
                    + config.numeric_tolerance
                    + config.relative_tolerance * max(recursive_bound, 1.0)
                    and (
                        not residual_expected_zero
                        or activation_error
                        <= config.numeric_tolerance
                    )
                )
                rows.append(
                    {
                        "replicate": replicate,
                        "seed": seed,
                        "transport_kind": transport_kind,
                        "layer": layer,
                        "n_source": n_source,
                        "n_target": n_target,
                        "transport_norm": op_norm(transport),
                        "operator_defect_fro": fro_norm(defect),
                        "state_specific_forcing": fro_norm(defect @ h_source),
                        "activation_transport_residual": activation_error,
                        "actual_hidden_transport_error": actual_error,
                        "one_step_bound": one_step_bound,
                        "unrolled_recursive_bound": recursive_bound,
                        "one_step_slack": one_step_bound - actual_error,
                        "unrolled_slack": recursive_bound - actual_error,
                        "passed": passed,
                    }
                )
                h_source = h_source_next
                h_target = h_target_next
    frame = pd.DataFrame(rows)
    legal = frame[frame["transport_kind"] == "legal_permutation"]
    soft = frame[frame["transport_kind"] == "soft_transport"]
    nonsoft = frame[frame["transport_kind"] != "soft_transport"]
    summary = {
        "experiment": "E10-C rectangular transported-MPNN hidden-state bound",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "failures": int((~frame["passed"]).sum()),
        "minimum_one_step_slack": float(frame["one_step_slack"].min()),
        "minimum_unrolled_slack": float(frame["unrolled_slack"].min()),
        "legal_permutation_maximum_hidden_error": float(
            legal["actual_hidden_transport_error"].max()
        ),
        "legal_permutation_maximum_defect": float(
            legal["operator_defect_fro"].max()
        ),
        "nonsoft_maximum_activation_transport_residual": float(
            nonsoft["activation_transport_residual"].max()
        ),
        "soft_positive_activation_residual_fraction": float(
            (soft["activation_transport_residual"] > config.numeric_tolerance).mean()
        ),
        "supports_rectangular_transport": True,
        "requires_self_adjoint_operator": False,
        "interpretation": (
            "D_l H_s^l is the state-specific forcing term. Coordinate "
            "transports commute with ReLU, while soft transports require the "
            "explicit activation-transport residual."
        ),
    }
    summary["passed"] = bool(
        summary["failures"] == 0
        and summary["legal_permutation_maximum_hidden_error"]
        <= config.numeric_tolerance
        and summary["legal_permutation_maximum_defect"]
        <= config.numeric_tolerance
        and summary["nonsoft_maximum_activation_transport_residual"]
        <= config.numeric_tolerance
        and summary["soft_positive_activation_residual_fraction"] > 0.5
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "transport_kind",
            "layer",
            "operator_defect_fro",
            "state_specific_forcing",
            "activation_transport_residual",
            "actual_hidden_transport_error",
            "one_step_bound",
            "unrolled_recursive_bound",
        ],
    )
    logger.info(
        "E10-C failures=%d legal hidden max=%.3e soft residual fraction=%.3f",
        summary["failures"],
        summary["legal_permutation_maximum_hidden_error"],
        summary["soft_positive_activation_residual_fraction"],
    )
    return summary


def run_e10_d(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Operator misspecification sweep with an explicit refusal gate."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    mu = np.array([1.0, 0.0])
    pi = np.diag([1.0, 0.0])
    true_operator = np.diag([1.0, -1.0])
    wrong_operator = nontrivial_swap()
    for replicate in range(replicates):
        seed = config.seed + 40_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        nu = float(rng.uniform(0.25, 1.0))
        curvature = float(rng.uniform(0.75, 2.0))
        omega_true = true_operator @ mu
        z_true = nu * true_operator.T @ pi @ omega_true
        hessian_true = (
            curvature * np.eye(2)
            + nu * true_operator.T @ pi @ true_operator
        )
        displacement_true = -np.linalg.solve(hessian_true, z_true)
        actual = float(abs(displacement_true[0]))
        for level in config.operator_mismatch_levels:
            certificate_operator = (
                (1.0 - level) * true_operator + level * wrong_operator
            )
            mismatch_ratio = op_norm(certificate_operator - true_operator) / max(
                op_norm(true_operator), EPS
            )
            omega_hat = certificate_operator @ mu
            z_hat = nu * certificate_operator.T @ pi @ omega_hat
            epsilon_z = float(np.linalg.norm(z_hat - z_true))
            naive_certificate = float(np.linalg.norm(z_hat) / curvature)
            corrected_certificate = float(
                (np.linalg.norm(z_hat) + epsilon_z) / curvature
            )
            gate_refused = bool(
                mismatch_ratio > config.operator_gate_threshold + 1e-12
            )
            corrected_cover = bool(
                actual <= corrected_certificate + config.numeric_tolerance
            )
            admissible = not gate_refused
            passed = bool(corrected_cover and (gate_refused == (not admissible)))
            rows.append(
                {
                    "replicate": replicate,
                    "seed": seed,
                    "mixing_level": level,
                    "operator_mismatch_ratio": mismatch_ratio,
                    "gate_threshold": config.operator_gate_threshold,
                    "gate_refused": gate_refused,
                    "admissible": admissible,
                    "z_true_norm": float(np.linalg.norm(z_true)),
                    "z_hat_norm": float(np.linalg.norm(z_hat)),
                    "epsilon_z_exact": epsilon_z,
                    "actual_head_displacement": actual,
                    "naive_certificate": naive_certificate,
                    "corrected_certificate": corrected_certificate,
                    "naive_violation": actual
                    > naive_certificate + config.numeric_tolerance,
                    "corrected_violation": not corrected_cover,
                    "passed": passed,
                }
            )
    frame = pd.DataFrame(rows)
    admitted = frame[~frame["gate_refused"]]
    refused = frame[frame["gate_refused"]]
    summary = {
        "experiment": "E10-D operator-misspecification gate and corrected budget",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "failures": int((~frame["passed"]).sum()),
        "naive_certificate_violations": int(frame["naive_violation"].sum()),
        "corrected_certificate_violations": int(
            frame["corrected_violation"].sum()
        ),
        "admitted_rows": int(len(admitted)),
        "refused_rows": int(len(refused)),
        "maximum_admitted_mismatch_ratio": float(
            admitted["operator_mismatch_ratio"].max()
        ),
        "minimum_refused_mismatch_ratio": float(
            refused["operator_mismatch_ratio"].min()
        ),
        "gate_threshold": config.operator_gate_threshold,
        "mechanism_off_placebo_location": "E10-A mechanism_off regime",
        "interpretation": (
            "A certificate using a misspecified operator is not silently "
            "reported. Exact z error restores the conditional bound, and the "
            "mechanism gate refuses operators beyond the frozen threshold."
        ),
    }
    summary["passed"] = bool(
        summary["failures"] == 0
        and summary["corrected_certificate_violations"] == 0
        and summary["admitted_rows"] > 0
        and summary["refused_rows"] > 0
        and summary["maximum_admitted_mismatch_ratio"]
        <= config.operator_gate_threshold + 1e-12
        and summary["minimum_refused_mismatch_ratio"]
        > config.operator_gate_threshold
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "mixing_level",
            "operator_mismatch_ratio",
            "gate_refused",
            "actual_head_displacement",
            "naive_certificate",
            "corrected_certificate",
        ],
    )
    logger.info(
        "E10-D corrected violations=%d refused rows=%d",
        summary["corrected_certificate_violations"],
        summary["refused_rows"],
    )
    return summary


def permutation_matrix(order: list[int]) -> np.ndarray:
    return np.eye(len(order), dtype=np.float64)[order]


def run_e10_e(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Functional-map objective ambiguity versus entity evidence semantics."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    identity = np.eye(3)
    p12 = permutation_matrix([1, 0, 2])
    p23 = permutation_matrix([0, 2, 1])
    mu_equal_objective = np.array([1.0, 0.0, 0.0])
    mu_automorphism = np.array([0.0, 1.0, 0.0])
    for replicate in range(replicates):
        seed = config.seed + 50_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        gap = float(rng.uniform(0.3, 2.0))
        l_distinct = np.diag([0.0, gap, 2.0 * gap])
        candidates = {
            "swap_12": p12,
            "swap_23": p23,
        }
        for name, transport in candidates.items():
            defect = l_distinct @ transport - transport @ l_distinct
            omega = defect @ mu_equal_objective
            rows.append(
                {
                    "replicate": replicate,
                    "seed": seed,
                    "construction": "equal_objective_different_evidence",
                    "candidate": name,
                    "commutator_fro": fro_norm(defect),
                    "commutator_op": op_norm(defect),
                    "entity_omega_norm": float(np.linalg.norm(omega)),
                    "transport_error_from_identity": fro_norm(
                        transport - identity
                    ),
                    "anchor_cost": float(
                        np.linalg.norm(transport @ mu_equal_objective - mu_equal_objective)
                    ),
                }
            )
        l_repeated = np.diag([0.0, gap, gap])
        for name, transport in {
            "identity": identity,
            "wrong_automorphism": p23,
        }.items():
            defect = l_repeated @ transport - transport @ l_repeated
            omega = defect @ mu_automorphism
            rows.append(
                {
                    "replicate": replicate,
                    "seed": seed,
                    "construction": "zero_commutator_wrong_entity_semantics",
                    "candidate": name,
                    "commutator_fro": fro_norm(defect),
                    "commutator_op": op_norm(defect),
                    "entity_omega_norm": float(np.linalg.norm(omega)),
                    "transport_error_from_identity": fro_norm(
                        transport - identity
                    ),
                    "anchor_cost": float(
                        np.linalg.norm(transport @ mu_automorphism - mu_automorphism)
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    equal_case = frame[
        frame["construction"] == "equal_objective_different_evidence"
    ]
    equal_pivot = equal_case.pivot_table(
        index="replicate",
        columns="candidate",
        values=["commutator_fro", "entity_omega_norm"],
        aggfunc="first",
    )
    objective_difference = np.abs(
        equal_pivot[("commutator_fro", "swap_12")]
        - equal_pivot[("commutator_fro", "swap_23")]
    )
    evidence_difference = np.abs(
        equal_pivot[("entity_omega_norm", "swap_12")]
        - equal_pivot[("entity_omega_norm", "swap_23")]
    )
    auto_case = frame[
        frame["construction"] == "zero_commutator_wrong_entity_semantics"
    ]
    wrong_auto = auto_case[auto_case["candidate"] == "wrong_automorphism"]
    identity_auto = auto_case[auto_case["candidate"] == "identity"]
    summary = {
        "experiment": "E10-E functional-map objective and entity-semantic ambiguity",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "maximum_equal_objective_difference": float(objective_difference.max()),
        "minimum_equal_objective_evidence_difference": float(
            evidence_difference.min()
        ),
        "wrong_automorphism_maximum_commutator": float(
            wrong_auto["commutator_fro"].max()
        ),
        "wrong_automorphism_minimum_transport_error": float(
            wrong_auto["transport_error_from_identity"].min()
        ),
        "wrong_automorphism_minimum_anchor_cost": float(
            wrong_auto["anchor_cost"].min()
        ),
        "identity_maximum_anchor_cost": float(identity_auto["anchor_cost"].max()),
        "interpretation": (
            "Equal commutator objectives can hide different entity-level "
            "evidence effects. With repeated spectrum, a wrong automorphism "
            "can have zero commutator, so entity semantics require independent "
            "anchors or longitudinal identity."
        ),
    }
    summary["passed"] = bool(
        summary["maximum_equal_objective_difference"]
        <= config.numeric_tolerance
        and summary["minimum_equal_objective_evidence_difference"]
        > config.numeric_tolerance
        and summary["wrong_automorphism_maximum_commutator"]
        <= config.numeric_tolerance
        and summary["wrong_automorphism_minimum_transport_error"] > 0.0
        and summary["wrong_automorphism_minimum_anchor_cost"] > 0.0
        and summary["identity_maximum_anchor_cost"] <= config.numeric_tolerance
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "construction",
            "candidate",
            "commutator_fro",
            "entity_omega_norm",
            "transport_error_from_identity",
            "anchor_cost",
        ],
    )
    logger.info(
        "E10-E equal-objective error=%.3e evidence difference min=%.3e",
        summary["maximum_equal_objective_difference"],
        summary["minimum_equal_objective_evidence_difference"],
    )
    return summary


def sparse_edges(
    rng: np.random.Generator,
    n: int,
    degree: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = n * degree
    source = np.repeat(np.arange(n, dtype=np.int64), degree)
    target = rng.integers(0, n, size=count, dtype=np.int64)
    weights = rng.normal(size=count).astype(np.float64) / math.sqrt(degree)
    return source, target, weights


def sparse_apply(
    edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    values: np.ndarray,
    n_target: int,
) -> np.ndarray:
    source, target, weights = edges
    output = np.zeros((n_target, values.shape[1]), dtype=np.float64)
    np.add.at(output, target, weights[:, None] * values[source])
    return output


def injection_apply(mapping: np.ndarray, values: np.ndarray, n_target: int) -> np.ndarray:
    output = np.zeros((n_target, values.shape[1]), dtype=np.float64)
    output[mapping] = values
    return output


def dense_from_edges(
    edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    n: int,
) -> np.ndarray:
    source, target, weights = edges
    matrix = np.zeros((n, n), dtype=np.float64)
    np.add.at(matrix, (target, source), weights)
    return matrix


def median_runtime(function: Callable[[], Any], repeats: int) -> float:
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def run_e10_f(
    directory: Path,
    config: Config,
    mode: str,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Sparse implicit rectangular ROUTECERT scaling and dense reconstruction."""
    sizes = (
        config.smoke_complexity_sizes
        if mode == "smoke"
        else config.full_complexity_sizes
    )
    repeats = (
        config.complexity_smoke_repeats
        if mode == "smoke"
        else config.complexity_full_repeats
    )
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for n in sizes:
        for degree in config.complexity_degrees:
            for channels in config.complexity_channels:
                seed = config.seed + 60_000 + n + 100 * degree + channels
                seeds.append(
                    {
                        "n_source": n,
                        "degree": degree,
                        "channels": channels,
                        "seed": seed,
                    }
                )
                rng = np.random.default_rng(seed)
                n_target = n + max(1, n // 20)
                mapping = rng.choice(n_target, size=n, replace=False)
                source_edges = sparse_edges(rng, n, degree)
                target_edges = sparse_edges(rng, n_target, degree)
                evidence = rng.normal(size=(n, channels))

                def implicit_value() -> np.ndarray:
                    transported = injection_apply(mapping, evidence, n_target)
                    target_term = sparse_apply(
                        target_edges, transported, n_target
                    )
                    source_term = sparse_apply(source_edges, evidence, n)
                    return target_term - injection_apply(
                        mapping, source_term, n_target
                    )

                implicit_result = implicit_value()
                implicit_seconds = median_runtime(implicit_value, repeats)
                dense_seconds = np.nan
                dense_error = np.nan
                if n <= config.complexity_dense_maximum_n:
                    l_source = dense_from_edges(source_edges, n)
                    l_target = dense_from_edges(target_edges, n_target)
                    transport = np.zeros((n_target, n), dtype=np.float64)
                    transport[mapping, np.arange(n)] = 1.0

                    def dense_value() -> np.ndarray:
                        dense_defect = l_target @ transport - transport @ l_source
                        return dense_defect @ evidence

                    dense_result = dense_value()
                    dense_seconds = median_runtime(dense_value, repeats)
                    dense_error = fro_norm(dense_result - implicit_result)
                edge_count = len(source_edges[0]) + len(target_edges[0]) + n
                implicit_storage = (
                    source_edges[0].nbytes
                    + source_edges[1].nbytes
                    + source_edges[2].nbytes
                    + target_edges[0].nbytes
                    + target_edges[1].nbytes
                    + target_edges[2].nbytes
                    + mapping.nbytes
                )
                dense_storage = 8 * (
                    n * n + n_target * n_target + n_target * n
                )
                passed = bool(
                    np.isfinite(implicit_seconds)
                    and implicit_seconds >= 0.0
                    and (
                        np.isnan(dense_error)
                        or tolerance_pass(
                            float(dense_error), fro_norm(implicit_result), config
                        )
                    )
                )
                rows.append(
                    {
                        "n_source": n,
                        "n_target": n_target,
                        "degree": degree,
                        "channels": channels,
                        "seed": seed,
                        "edge_transport_entries": edge_count,
                        "implicit_seconds_median": implicit_seconds,
                        "dense_seconds_median": dense_seconds,
                        "dense_reconstruction_error": dense_error,
                        "implicit_estimated_storage_bytes": implicit_storage,
                        "dense_estimated_storage_bytes": dense_storage,
                        "storage_ratio_dense_over_implicit": dense_storage
                        / max(implicit_storage, 1),
                        "time_per_sparse_entry_channel": implicit_seconds
                        / max(edge_count * channels, 1),
                        "omega_fro": fro_norm(implicit_result),
                        "passed": passed,
                    }
                )
    frame = pd.DataFrame(rows)
    slopes: list[dict[str, Any]] = []
    for (degree, channels), group in frame.groupby(["degree", "channels"]):
        if len(group) >= 3 and (group["implicit_seconds_median"] > 0).all():
            slope = float(
                np.polyfit(
                    np.log(group["n_source"].to_numpy(dtype=np.float64)),
                    np.log(
                        group["implicit_seconds_median"].to_numpy(
                            dtype=np.float64
                        )
                    ),
                    1,
                )[0]
            )
            slopes.append(
                {"degree": degree, "channels": channels, "loglog_slope": slope}
            )
    slope_values = [item["loglog_slope"] for item in slopes]
    dense_rows = frame[frame["dense_reconstruction_error"].notna()]
    summary = {
        "experiment": "E10-F sparse implicit rectangular scaling",
        "created_utc": utc_now(),
        "mode": mode,
        "rows": int(len(frame)),
        "sizes": list(sizes),
        "degrees": list(config.complexity_degrees),
        "channels": list(config.complexity_channels),
        "timing_repeats": repeats,
        "failures": int((~frame["passed"]).sum()),
        "maximum_dense_reconstruction_error": float(
            dense_rows["dense_reconstruction_error"].max()
        ),
        "minimum_dense_storage_advantage": float(
            frame["storage_ratio_dense_over_implicit"].min()
        ),
        "loglog_slopes": slopes,
        "median_loglog_slope": (
            float(np.median(slope_values)) if slope_values else None
        ),
        "complexity_claim": (
            "The implicit computation forms L_t(PH)-P(L_sH) without "
            "constructing dense D; storage is linear in sparse operator, "
            "transport, and state sizes. Wall-clock slopes are diagnostic."
        ),
    }
    summary["passed"] = bool(
        summary["failures"] == 0
        and summary["maximum_dense_reconstruction_error"]
        <= config.numeric_tolerance
        + config.relative_tolerance
        * max(float(dense_rows["omega_fro"].max()), 1.0)
        and summary["minimum_dense_storage_advantage"] > 1.0
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "n_source",
            "degree",
            "channels",
            "implicit_seconds_median",
            "dense_seconds_median",
            "storage_ratio_dense_over_implicit",
            "time_per_sparse_entry_channel",
        ],
    )
    logger.info(
        "E10-F failures=%d dense error max=%.3e median slope=%s",
        summary["failures"],
        summary["maximum_dense_reconstruction_error"],
        summary["median_loglog_slope"],
    )
    return summary


def frozen_status(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Graph Reviewer Falsification Suite v1",
            "",
            f"Created at: {summary['created_utc']}",
            "",
            f"Decision: **{'PASS' if summary['passed'] else 'FAIL'}**",
            "",
            "Scope: exact synthetic theorem, falsification, and algorithm checks.",
            "No natural test, lockbox, clinical, financial, or protected performance was read.",
            "",
            f"- E10-A matched hierarchy passed: {summary['E10_A']['passed']}",
            f"- E10-B posterior minimax passed: {summary['E10_B']['passed']}",
            f"- E10-C transported MPNN passed: {summary['E10_C']['passed']}",
            f"- E10-D operator gate passed: {summary['E10_D']['passed']}",
            f"- E10-E functional ambiguity passed: {summary['E10_E']['passed']}",
            f"- E10-F sparse scaling passed: {summary['E10_F']['passed']}",
            "",
            "Claim boundary:",
            "This suite does not claim that commutators, functional maps, or GNN",
            "stability are new. It verifies the strict distinction between graph",
            "change, carried-evidence incompatibility, task-visible forcing, total",
            "posterior gradient, and a conditional displacement certificate.",
            "",
        ]
    )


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
    out_dir = args.out_dir.expanduser().resolve()
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output exists; use --overwrite to replace development output: {out_dir}"
        )
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(temporary / "run.log")
    logger.info(
        "Graph reviewer suite start: mode=%s replicates=%d seed=%d",
        args.mode,
        replicates,
        config.seed,
    )
    e10_a = run_e10_a(temporary / "E10_A_matched_hierarchy", config, replicates, logger)
    e10_b = run_e10_b(temporary / "E10_B_posterior_minimax", config, replicates, logger)
    e10_c = run_e10_c(temporary / "E10_C_transported_MPNN", config, replicates, logger)
    e10_d = run_e10_d(temporary / "E10_D_operator_gate", config, replicates, logger)
    e10_e = run_e10_e(temporary / "E10_E_functional_ambiguity", config, replicates, logger)
    e10_f = run_e10_f(temporary / "E10_F_sparse_scaling", config, args.mode, logger)
    summary = {
        "created_utc": utc_now(),
        "mode": args.mode,
        "replicates": replicates,
        "seed": config.seed,
        "scope": (
            "exact synthetic graph-reviewer falsification and algorithm checks only"
        ),
        "E10_A": e10_a,
        "E10_B": e10_b,
        "E10_C": e10_c,
        "E10_D": e10_d,
        "E10_E": e10_e,
        "E10_F": e10_f,
    }
    summary["passed"] = bool(
        all(
            item["passed"]
            for item in (e10_a, e10_b, e10_c, e10_d, e10_e, e10_f)
        )
    )
    write_json(temporary / "summary.json", summary)
    write_json(temporary / "config.json", asdict(config))
    write_json(
        temporary / "environment.json",
        {
            "created_utc": utc_now(),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pid": os.getpid(),
        },
    )
    (temporary / "FROZEN_STATUS.md").write_text(
        frozen_status(summary), encoding="utf-8"
    )
    manifest: dict[str, str] = {}
    for path in sorted(temporary.rglob("*")):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            manifest[str(path.relative_to(temporary))] = sha256_file(path)
    write_json(temporary / "output_sha256_manifest.json", manifest)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print("Output:", out_dir)
    if not summary["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
