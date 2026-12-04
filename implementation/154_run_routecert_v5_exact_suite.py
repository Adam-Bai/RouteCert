from __future__ import annotations

import argparse
import hashlib
import json
import logging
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
DEFAULT_OUT = ROOT / "results" / "synthetic" / "routecert_v5_exact_suite"
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    seed: int = 20260719
    smoke_replicates: int = 8
    full_replicates: int = 200
    minimum_dimension: int = 4
    maximum_dimension: int = 10
    evidence_channels: int = 3
    minimum_horizon: int = 3
    maximum_horizon: int = 7
    accumulation_steps: int = 8
    contraction_scales: tuple[float, ...] = (0.75, 0.90)
    expansion_scales: tuple[float, ...] = (1.10, 1.25)
    tv_levels: tuple[float, ...] = (0.0, 0.10, 0.25, 0.50, 0.75, 0.95, 1.0)
    random_estimators_per_tv: int = 8
    numeric_tolerance: float = 2e-9
    relative_tolerance: float = 1e-8
    projector_tolerance: float = 2e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Theory V5 exact checks: multi-step defect cocycle, streaming "
            "accumulation, sharp noisy-correspondence minimax lower bound, "
            "posterior sharpness, and certified positive task subspaces."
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
    logger = logging.getLogger("routecert_v5_exact_suite")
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


def orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def symmetric_with_spectrum(
    rng: np.random.Generator,
    eigenvalues: np.ndarray,
) -> np.ndarray:
    q = orthogonal(rng, len(eigenvalues))
    return q @ np.diag(eigenvalues) @ q.T


def symmetric_psd(rng: np.random.Generator, n: int) -> np.ndarray:
    return symmetric_with_spectrum(rng, rng.uniform(0.05, 2.0, size=n))


def normalized_rectangular(
    rng: np.random.Generator,
    n_target: int,
    n_source: int,
    maximum_norm: float,
) -> np.ndarray:
    matrix = rng.normal(size=(n_target, n_source))
    scale = max(op_norm(matrix), EPS)
    return matrix * (maximum_norm / scale)


def transport_product(
    transports: list[np.ndarray | None],
    dimensions: list[int],
    start: int,
    end: int,
) -> np.ndarray:
    """Return P_{end:start}, mapping the space at start to the space at end."""
    if end < start:
        raise ValueError("end must be at least start")
    product = np.eye(dimensions[start], dtype=np.float64)
    for index in range(start + 1, end + 1):
        transport = transports[index]
        if transport is None:
            raise RuntimeError(f"Missing transport at index {index}")
        product = transport @ product
    return product


def tolerance_pass(actual: float, reference: float, config: Config) -> bool:
    return bool(
        actual
        <= config.numeric_tolerance
        + config.relative_tolerance * max(abs(reference), 1.0)
    )


def write_experiment(
    directory: Path,
    config: Config,
    rows: pd.DataFrame,
    summary: dict[str, Any],
    seeds: list[dict[str, Any]],
    figure_columns: list[str],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", asdict(config))
    rows.to_csv(directory / "replicate_level_results.csv", index=False)
    write_json(directory / "summary.json", summary)
    write_json(directory / "seed_manifest.json", seeds)
    available = [column for column in figure_columns if column in rows.columns]
    rows[available].to_csv(directory / "figure_source.csv", index=False)
    (directory / "audit.log").write_text(
        "\n".join(
            [
                f"created_utc={summary['created_utc']}",
                f"experiment={summary['experiment']}",
                f"passed={summary['passed']}",
                f"rows={len(rows)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def run_e8_a(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Rectangular cocycle, streaming recursion, and additive norm bound."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 10_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        horizon = int(
            rng.integers(config.minimum_horizon, config.maximum_horizon + 1)
        )
        dimensions = rng.integers(
            config.minimum_dimension,
            config.maximum_dimension + 1,
            size=horizon + 1,
        ).tolist()
        if len(set(dimensions)) == 1:
            dimensions[-1] = (
                dimensions[-1] + 1
                if dimensions[-1] < config.maximum_dimension
                else dimensions[-1] - 1
            )

        operators = [symmetric_psd(rng, n) for n in dimensions]
        transports: list[np.ndarray | None] = [None]
        for index in range(1, horizon + 1):
            maximum_norm = float(rng.uniform(0.45, 0.95))
            transports.append(
                normalized_rectangular(
                    rng,
                    dimensions[index],
                    dimensions[index - 1],
                    maximum_norm,
                )
            )

        defects: list[np.ndarray | None] = [None]
        for index in range(1, horizon + 1):
            transport = transports[index]
            assert transport is not None
            defects.append(
                operators[index] @ transport
                - transport @ operators[index - 1]
            )

        dense_transport = transport_product(
            transports, dimensions, start=0, end=horizon
        )
        dense_defect = (
            operators[horizon] @ dense_transport
            - dense_transport @ operators[0]
        )
        cocycle = np.zeros_like(dense_defect)
        for index in range(1, horizon + 1):
            left = transport_product(
                transports, dimensions, start=index, end=horizon
            )
            right = transport_product(
                transports, dimensions, start=0, end=index - 1
            )
            defect = defects[index]
            assert defect is not None
            cocycle += left @ defect @ right

        mu_source = rng.normal(
            size=(dimensions[0], config.evidence_channels)
        )
        mu_path = [mu_source]
        for index in range(1, horizon + 1):
            transport = transports[index]
            assert transport is not None
            mu_path.append(transport @ mu_path[-1])

        streaming = np.zeros_like(mu_source)
        for index in range(1, horizon + 1):
            transport = transports[index]
            defect = defects[index]
            assert transport is not None and defect is not None
            streaming = transport @ streaming + defect @ mu_path[index - 1]

        dense_omega = dense_defect @ mu_source
        cocycle_error = fro_norm(dense_defect - cocycle)
        streaming_error = fro_norm(dense_omega - streaming)
        recursion_error = 0.0
        if horizon >= 2:
            previous_transport = transport_product(
                transports, dimensions, start=0, end=horizon - 1
            )
            previous_defect = (
                operators[horizon - 1] @ previous_transport
                - previous_transport @ operators[0]
            )
            final_transport = transports[horizon]
            final_defect = defects[horizon]
            assert final_transport is not None and final_defect is not None
            recursive = (
                final_defect @ previous_transport
                + final_transport @ previous_defect
            )
            recursion_error = fro_norm(dense_defect - recursive)

        norm_bound = 0.0
        for index in range(1, horizon + 1):
            left = transport_product(
                transports, dimensions, start=index, end=horizon
            )
            defect = defects[index]
            assert defect is not None
            norm_bound += op_norm(left) * fro_norm(
                defect @ mu_path[index - 1]
            )
        bound_slack = norm_bound - fro_norm(dense_omega)
        passed = bool(
            tolerance_pass(cocycle_error, fro_norm(dense_defect), config)
            and tolerance_pass(streaming_error, fro_norm(dense_omega), config)
            and tolerance_pass(recursion_error, fro_norm(dense_defect), config)
            and bound_slack >= -config.numeric_tolerance
        )
        rows.append(
            {
                "replicate": replicate,
                "seed": seed,
                "horizon": horizon,
                "dimensions": "|".join(str(value) for value in dimensions),
                "is_rectangular_chain": len(set(dimensions)) > 1,
                "cocycle_error_fro": cocycle_error,
                "recursion_error_fro": recursion_error,
                "streaming_error_fro": streaming_error,
                "dense_defect_fro": fro_norm(dense_defect),
                "dense_omega_fro": fro_norm(dense_omega),
                "additive_bound": norm_bound,
                "bound_slack": bound_slack,
                "passed": passed,
            }
        )

    frame = pd.DataFrame(rows)
    summary = {
        "experiment": "E8-A rectangular multi-step cocycle and streaming recursion",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "rectangular_chain_fraction": float(frame["is_rectangular_chain"].mean()),
        "maximum_cocycle_error": float(frame["cocycle_error_fro"].max()),
        "maximum_recursion_error": float(frame["recursion_error_fro"].max()),
        "maximum_streaming_error": float(frame["streaming_error_fro"].max()),
        "minimum_bound_slack": float(frame["bound_slack"].min()),
        "failures": int((~frame["passed"]).sum()),
    }
    summary["passed"] = bool(
        summary["failures"] == 0
        and summary["rectangular_chain_fraction"] == 1.0
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "horizon",
            "cocycle_error_fro",
            "recursion_error_fro",
            "streaming_error_fro",
            "dense_omega_fro",
            "additive_bound",
        ],
    )
    logger.info(
        "E8-A failures=%d max cocycle error=%.3e",
        summary["failures"],
        summary["maximum_cocycle_error"],
    )
    return summary


def run_e8_b(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Exact aligned construction for contraction versus expansion."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    scales = config.contraction_scales + config.expansion_scales
    for replicate in range(replicates):
        seed = config.seed + 20_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        local_defect_scale = float(rng.uniform(0.02, 0.08))
        mu_source = rng.normal(size=(n, 1))
        mu_source /= max(fro_norm(mu_source), EPS)
        initial = symmetric_psd(rng, n)
        for scale in scales:
            transport = scale * np.eye(n)
            operators = [initial]
            transports: list[np.ndarray | None] = [None]
            defects: list[np.ndarray | None] = [None]
            for _ in range(1, config.accumulation_steps + 1):
                operators.append(
                    operators[-1]
                    + (local_defect_scale / scale) * np.eye(n)
                )
                transports.append(transport)
                defects.append(
                    operators[-1] @ transport
                    - transport @ operators[-2]
                )
            dimensions = [n] * (config.accumulation_steps + 1)
            dense_transport = transport_product(
                transports,
                dimensions,
                start=0,
                end=config.accumulation_steps,
            )
            dense_defect = (
                operators[-1] @ dense_transport
                - dense_transport @ operators[0]
            )
            dense_omega = dense_defect @ mu_source
            mu_path = [mu_source]
            for index in range(1, config.accumulation_steps + 1):
                mu_path.append(transport @ mu_path[-1])
            propagated_sum = 0.0
            unweighted_sum = 0.0
            for index in range(1, config.accumulation_steps + 1):
                defect = defects[index]
                assert defect is not None
                local = fro_norm(defect @ mu_path[index - 1])
                left_power = config.accumulation_steps - index
                propagated_sum += (scale**left_power) * local
                unweighted_sum += local
            expected = (
                config.accumulation_steps
                * local_defect_scale
                * scale ** (config.accumulation_steps - 1)
            )
            omega_norm = fro_norm(dense_omega)
            identity_error = abs(omega_norm - expected)
            if scale < 1.0:
                regime = "contractive"
                regime_inequality = propagated_sum <= (
                    unweighted_sum + config.numeric_tolerance
                )
            else:
                regime = "expansive"
                regime_inequality = propagated_sum >= (
                    unweighted_sum - config.numeric_tolerance
                )
            passed = bool(
                tolerance_pass(identity_error, expected, config)
                and tolerance_pass(
                    abs(omega_norm - propagated_sum), propagated_sum, config
                )
                and regime_inequality
            )
            rows.append(
                {
                    "replicate": replicate,
                    "seed": seed,
                    "regime": regime,
                    "transport_scale": scale,
                    "horizon": config.accumulation_steps,
                    "local_defect_scale": local_defect_scale,
                    "omega_fro": omega_norm,
                    "expected_aligned_omega": expected,
                    "propagated_additive_bound": propagated_sum,
                    "unweighted_local_sum": unweighted_sum,
                    "propagation_ratio": propagated_sum
                    / max(unweighted_sum, EPS),
                    "identity_error": identity_error,
                    "regime_inequality": regime_inequality,
                    "passed": passed,
                }
            )
    frame = pd.DataFrame(rows)
    paired = frame.pivot_table(
        index="replicate",
        columns="regime",
        values="omega_fro",
        aggfunc="mean",
    )
    amplification_dominates = bool(
        (paired["expansive"] > paired["contractive"]).all()
    )
    summary = {
        "experiment": "E8-B contractive additive accumulation and expansive amplification",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "failures": int((~frame["passed"]).sum()),
        "contractive_max_propagation_ratio": float(
            frame.loc[frame["regime"] == "contractive", "propagation_ratio"].max()
        ),
        "expansive_min_propagation_ratio": float(
            frame.loc[frame["regime"] == "expansive", "propagation_ratio"].min()
        ),
        "expansive_omega_exceeds_contractive_for_every_replicate": (
            amplification_dominates
        ),
        "interpretation": (
            "The construction aligns all local contributions. Contractive "
            "transports cannot exceed the unweighted local sum, whereas "
            "expansive transports amplify it. This is a controlled mechanism "
            "check, not a claim that every expansive chain must have larger defect."
        ),
    }
    summary["passed"] = bool(
        summary["failures"] == 0
        and summary["contractive_max_propagation_ratio"] <= 1.0 + 1e-10
        and summary["expansive_min_propagation_ratio"] >= 1.0 - 1e-10
        and amplification_dominates
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "regime",
            "transport_scale",
            "omega_fro",
            "unweighted_local_sum",
            "propagation_ratio",
        ],
    )
    logger.info(
        "E8-B failures=%d contractive ratio max=%.6f expansive ratio min=%.6f",
        summary["failures"],
        summary["contractive_max_propagation_ratio"],
        summary["expansive_min_propagation_ratio"],
    )
    return summary


def exact_binary_risks(
    q0: float,
    q1: float,
    target_separation: float,
    estimate_at_zero: float,
    estimate_at_one: float,
) -> tuple[float, float]:
    risk0 = (
        (1.0 - q0) * abs(estimate_at_zero)
        + q0 * abs(estimate_at_one)
    )
    risk1 = (
        (1.0 - q1) * abs(estimate_at_zero - target_separation)
        + q1 * abs(estimate_at_one - target_separation)
    )
    return float(risk0), float(risk1)


def run_e8_c(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Sharp TV minimax curve plus adversarial random-estimator checks."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 30_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        separation = float(rng.uniform(0.5, 2.0))
        for tv in config.tv_levels:
            q0 = 0.5 * (1.0 - tv)
            q1 = 0.5 * (1.0 + tv)
            sharp_bound = 0.5 * separation * (1.0 - tv)
            candidate_estimators: list[tuple[str, float, float]] = [
                ("sharp_likelihood_rule", 0.0, separation)
            ]
            for estimator_index in range(config.random_estimators_per_tv):
                estimate0, estimate1 = rng.uniform(
                    -0.5 * separation,
                    1.5 * separation,
                    size=2,
                )
                candidate_estimators.append(
                    (
                        f"random_{estimator_index}",
                        float(estimate0),
                        float(estimate1),
                    )
                )
            for estimator_kind, estimate0, estimate1 in candidate_estimators:
                risk0, risk1 = exact_binary_risks(
                    q0,
                    q1,
                    separation,
                    estimate0,
                    estimate1,
                )
                maximum_risk = max(risk0, risk1)
                slack = maximum_risk - sharp_bound
                equality_error = (
                    abs(maximum_risk - sharp_bound)
                    if estimator_kind == "sharp_likelihood_rule"
                    else np.nan
                )
                passed = bool(
                    slack >= -config.numeric_tolerance
                    and (
                        estimator_kind != "sharp_likelihood_rule"
                        or tolerance_pass(equality_error, sharp_bound, config)
                    )
                )
                rows.append(
                    {
                        "replicate": replicate,
                        "seed": seed,
                        "tv": tv,
                        "q0": q0,
                        "q1": q1,
                        "target_separation": separation,
                        "estimator_kind": estimator_kind,
                        "estimate_at_zero": estimate0,
                        "estimate_at_one": estimate1,
                        "risk_model_0": risk0,
                        "risk_model_1": risk1,
                        "maximum_risk": maximum_risk,
                        "sharp_lower_bound": sharp_bound,
                        "bound_slack": slack,
                        "equality_error": equality_error,
                        "passed": passed,
                    }
                )
    frame = pd.DataFrame(rows)
    sharp = frame[frame["estimator_kind"] == "sharp_likelihood_rule"]
    summary = {
        "experiment": "E8-C sharp noisy-correspondence minimax lower bound",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "tv_levels": list(config.tv_levels),
        "lower_bound": "Delta * (1 - total_variation) / 2",
        "failures": int((~frame["passed"]).sum()),
        "minimum_random_estimator_slack": float(frame["bound_slack"].min()),
        "maximum_sharp_construction_equality_error": float(
            sharp["equality_error"].max()
        ),
        "identical_law_ratio": float(
            (
                sharp.loc[sharp["tv"] == 0.0, "maximum_risk"]
                / sharp.loc[sharp["tv"] == 0.0, "target_separation"]
            ).mean()
        ),
        "interpretation": (
            "A maximal-coupling proof strengthens the preliminary quarter-Delta "
            "constant to the sharp half-Delta constant. The symmetric Bernoulli "
            "experiment and likelihood rule attain equality at every TV level."
        ),
    }
    summary["passed"] = bool(
        summary["failures"] == 0
        and summary["maximum_sharp_construction_equality_error"]
        <= config.numeric_tolerance
        and abs(summary["identical_law_ratio"] - 0.5)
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
            "maximum_risk",
            "sharp_lower_bound",
            "bound_slack",
        ],
    )
    logger.info(
        "E8-C failures=%d maximum equality error=%.3e",
        summary["failures"],
        summary["maximum_sharp_construction_equality_error"],
    )
    return summary


def run_e8_d(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Equality constructions for both curvature constants."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 40_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(config.minimum_dimension, config.maximum_dimension + 1))
        curvature_min = float(rng.uniform(0.2, 1.0))
        curvature_max = float(rng.uniform(curvature_min + 0.5, curvature_min + 3.0))
        eigenvalues = np.linspace(curvature_min, curvature_max, n)
        q = orthogonal(rng, n)
        hessian = q @ np.diag(eigenvalues) @ q.T
        gradient_norm = float(rng.uniform(0.5, 2.0))
        for construction, eigen_index, expected_denominator in (
            ("lower_bound_equality", n - 1, curvature_max),
            ("upper_bound_equality", 0, curvature_min),
        ):
            gradient = gradient_norm * q[:, eigen_index]
            displacement = -np.linalg.solve(hessian, gradient)
            displacement_norm = float(np.linalg.norm(displacement))
            lower_bound = gradient_norm / curvature_max
            upper_bound = gradient_norm / curvature_min
            expected = gradient_norm / expected_denominator
            equality_error = abs(displacement_norm - expected)
            stationarity_error = float(
                np.linalg.norm(hessian @ displacement + gradient)
            )
            passed = bool(
                tolerance_pass(equality_error, expected, config)
                and tolerance_pass(stationarity_error, gradient_norm, config)
                and displacement_norm >= lower_bound - config.numeric_tolerance
                and displacement_norm <= upper_bound + config.numeric_tolerance
            )
            rows.append(
                {
                    "replicate": replicate,
                    "seed": seed,
                    "construction": construction,
                    "dimension": n,
                    "curvature_min": curvature_min,
                    "curvature_max": curvature_max,
                    "gradient_norm": gradient_norm,
                    "displacement_norm": displacement_norm,
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "expected_equality_value": expected,
                    "equality_error": equality_error,
                    "stationarity_error": stationarity_error,
                    "passed": passed,
                }
            )
    frame = pd.DataFrame(rows)
    by_construction = {}
    for name, group in frame.groupby("construction", sort=True):
        by_construction[name] = {
            "rows": int(len(group)),
            "maximum_equality_error": float(group["equality_error"].max()),
            "maximum_stationarity_error": float(group["stationarity_error"].max()),
            "failures": int((~group["passed"]).sum()),
        }
    summary = {
        "experiment": "E8-D sharp posterior curvature constants",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "by_construction": by_construction,
        "maximum_equality_error": float(frame["equality_error"].max()),
        "maximum_stationarity_error": float(frame["stationarity_error"].max()),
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
            "construction",
            "curvature_min",
            "curvature_max",
            "gradient_norm",
            "displacement_norm",
            "expected_equality_value",
        ],
    )
    logger.info(
        "E8-D failures=%d maximum equality error=%.3e",
        summary["failures"],
        summary["maximum_equality_error"],
    )
    return summary


def random_symmetric_perturbation(
    rng: np.random.Generator,
    n: int,
    requested_norm: float,
) -> np.ndarray:
    raw = rng.normal(size=(n, n))
    raw = 0.5 * (raw + raw.T)
    return raw * (requested_norm / max(op_norm(raw), EPS))


def spectral_projector_above(
    matrix: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    selected = eigenvalues > threshold
    if selected.any():
        basis = eigenvectors[:, selected]
        projector = basis @ basis.T
    else:
        basis = np.zeros((matrix.shape[0], 0), dtype=np.float64)
        projector = np.zeros_like(matrix)
    return projector, eigenvalues, basis


def run_e8_e(
    directory: Path,
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Positive-alignment recovery, projector coverage, and safe fallback."""
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for replicate in range(replicates):
        seed = config.seed + 50_000 + replicate
        seeds.append({"replicate": replicate, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(rng.integers(max(5, config.minimum_dimension), config.maximum_dimension + 1))
        error_budget = float(rng.uniform(0.01, 0.04))
        threshold = 1.25 * error_budget
        rank = int(rng.integers(1, n - 1))
        positive = np.linspace(
            threshold + 4.0 * error_budget,
            threshold + 7.0 * error_budget,
            rank,
        )
        nonpositive = np.linspace(-4.0 * error_budget, 0.0, n - rank)
        spectrum = np.concatenate([nonpositive, positive])
        q = orthogonal(rng, n)
        population = q @ np.diag(spectrum) @ q.T
        perturbation = random_symmetric_perturbation(
            rng, n, requested_norm=error_budget
        )
        empirical = population + perturbation
        empirical_projector, empirical_values, empirical_basis = (
            spectral_projector_above(empirical, threshold)
        )
        population_projector = q[:, -rank:] @ q[:, -rank:].T
        selected_rank = empirical_basis.shape[1]
        selected_rayleigh = (
            np.diag(empirical_basis.T @ population @ empirical_basis)
            if selected_rank
            else np.asarray([], dtype=np.float64)
        )
        minimum_population_alignment = (
            float(selected_rayleigh.min()) if selected_rank else np.nan
        )
        objective_value = float(
            np.trace(empirical_projector @ empirical)
            - threshold * np.trace(empirical_projector)
        )
        spectral_value = float(np.maximum(empirical_values - threshold, 0.0).sum())
        objective_error = abs(objective_value - spectral_value)
        projector_error = op_norm(empirical_projector - population_projector)
        population_gap = float(positive.min() - nonpositive.max())
        projector_bound = 2.0 * op_norm(perturbation) / population_gap
        positivity_margin = (
            minimum_population_alignment if selected_rank else -np.inf
        )
        recovery_pass = bool(
            selected_rank == rank
            and positivity_margin > 0.0
            and tolerance_pass(objective_error, spectral_value, config)
            and projector_error
            <= projector_bound * (1.0 + config.relative_tolerance)
            + config.projector_tolerance
        )
        rows.append(
            {
                "replicate": replicate,
                "seed": seed,
                "case": "positive_recovery",
                "dimension": n,
                "population_positive_rank": rank,
                "selected_rank": selected_rank,
                "error_budget": error_budget,
                "actual_error_norm": op_norm(perturbation),
                "threshold": threshold,
                "minimum_selected_population_alignment": minimum_population_alignment,
                "objective_value": objective_value,
                "spectral_optimum_value": spectral_value,
                "objective_error": objective_error,
                "projector_error": projector_error,
                "projector_bound": projector_bound,
                "fallback_triggered": False,
                "passed": recovery_pass,
            }
        )

        # No certified positive direction: the algorithm must retain identity
        # ROUTECERT and report the boundary rather than force a TAP projector.
        fallback_spectrum = np.linspace(-3.0 * error_budget, 0.0, n)
        fallback_population = q @ np.diag(fallback_spectrum) @ q.T
        fallback_perturbation = random_symmetric_perturbation(
            rng, n, requested_norm=error_budget
        )
        fallback_empirical = fallback_population + fallback_perturbation
        fallback_projector, fallback_values, fallback_basis = (
            spectral_projector_above(fallback_empirical, threshold)
        )
        fallback_rank = fallback_basis.shape[1]
        fallback_objective = float(
            np.trace(fallback_projector @ fallback_empirical)
            - threshold * np.trace(fallback_projector)
        )
        fallback_spectral_value = float(
            np.maximum(fallback_values - threshold, 0.0).sum()
        )
        fallback_pass = bool(
            fallback_rank == 0
            and fro_norm(fallback_projector) <= config.numeric_tolerance
            and tolerance_pass(
                abs(fallback_objective - fallback_spectral_value),
                fallback_spectral_value,
                config,
            )
        )
        rows.append(
            {
                "replicate": replicate,
                "seed": seed,
                "case": "no_signal_fallback",
                "dimension": n,
                "population_positive_rank": 0,
                "selected_rank": fallback_rank,
                "error_budget": error_budget,
                "actual_error_norm": op_norm(fallback_perturbation),
                "threshold": threshold,
                "minimum_selected_population_alignment": np.nan,
                "objective_value": fallback_objective,
                "spectral_optimum_value": fallback_spectral_value,
                "objective_error": abs(
                    fallback_objective - fallback_spectral_value
                ),
                "projector_error": 0.0,
                "projector_bound": 0.0,
                "fallback_triggered": fallback_rank == 0,
                "passed": fallback_pass,
            }
        )
    frame = pd.DataFrame(rows)
    recovery = frame[frame["case"] == "positive_recovery"]
    fallback = frame[frame["case"] == "no_signal_fallback"]
    summary = {
        "experiment": "E8-E certified positive task subspace and safe fallback",
        "created_utc": utc_now(),
        "replicates": replicates,
        "rows": int(len(frame)),
        "failures": int((~frame["passed"]).sum()),
        "rank_recovery_fraction": float(
            (
                recovery["selected_rank"]
                == recovery["population_positive_rank"]
            ).mean()
        ),
        "positive_population_alignment_fraction": float(
            (recovery["minimum_selected_population_alignment"] > 0.0).mean()
        ),
        "projector_bound_violations": int(
            (
                recovery["projector_error"]
                > recovery["projector_bound"]
                + config.projector_tolerance
            ).sum()
        ),
        "maximum_objective_identity_error": float(frame["objective_error"].max()),
        "fallback_fraction": float(fallback["fallback_triggered"].mean()),
        "interpretation": (
            "The variable-rank projector selects only empirically positive "
            "directions above a fit-only error threshold. When none survives, "
            "the task subspace is declared unidentified and the base identity "
            "ROUTECERT geometry is retained."
        ),
    }
    summary["passed"] = bool(
        summary["failures"] == 0
        and summary["rank_recovery_fraction"] == 1.0
        and summary["positive_population_alignment_fraction"] == 1.0
        and summary["projector_bound_violations"] == 0
        and summary["fallback_fraction"] == 1.0
    )
    write_experiment(
        directory,
        config,
        frame,
        summary,
        seeds,
        [
            "replicate",
            "case",
            "population_positive_rank",
            "selected_rank",
            "error_budget",
            "threshold",
            "minimum_selected_population_alignment",
            "projector_error",
            "projector_bound",
        ],
    )
    logger.info(
        "E8-E failures=%d projector violations=%d fallback fraction=%.3f",
        summary["failures"],
        summary["projector_bound_violations"],
        summary["fallback_fraction"],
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
    if replicates <= 0:
        raise ValueError("replicates must be positive")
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
    logger = logger_for(temporary / "audit.log")
    random.seed(config.seed)
    np.random.seed(config.seed)
    logger.info(
        "Theory V5 exact suite start: mode=%s replicates=%d seed=%d",
        args.mode,
        replicates,
        config.seed,
    )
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
            "seed": config.seed,
            "scope": "exact synthetic theorem and algorithm validation only",
        },
    )

    e8_a = run_e8_a(
        temporary / "E8_A_multistep_cocycle",
        config,
        replicates,
        logger,
    )
    e8_b = run_e8_b(
        temporary / "E8_B_accumulation_geometry",
        config,
        replicates,
        logger,
    )
    e8_c = run_e8_c(
        temporary / "E8_C_noisy_correspondence_minimax",
        config,
        replicates,
        logger,
    )
    e8_d = run_e8_d(
        temporary / "E8_D_posterior_sharpness",
        config,
        replicates,
        logger,
    )
    e8_e = run_e8_e(
        temporary / "E8_E_positive_task_subspace",
        config,
        replicates,
        logger,
    )
    top_summary = {
        "created_utc": utc_now(),
        "mode": args.mode,
        "replicates": replicates,
        "seed": config.seed,
        "scope": "exact synthetic theorem and algorithm validation only",
        "E8_A": e8_a,
        "E8_B": e8_b,
        "E8_C": e8_c,
        "E8_D": e8_d,
        "E8_E": e8_e,
        "theory_revision": {
            "noisy_correspondence_constant": (
                "strengthened from Delta*(1-TV)/4 to the sharp "
                "Delta*(1-TV)/2 by maximal coupling"
            )
        },
    }
    top_summary["passed"] = bool(
        e8_a["passed"]
        and e8_b["passed"]
        and e8_c["passed"]
        and e8_d["passed"]
        and e8_e["passed"]
    )
    write_json(temporary / "summary.json", top_summary)
    status_lines = [
        "# ROUTECERT Theory V5 exact-suite status",
        "",
        f"Frozen at: {top_summary['created_utc']}",
        "",
        f"Decision: **{'PASS' if top_summary['passed'] else 'FAIL'}**",
        "",
        f"- Mode: `{args.mode}`",
        f"- Replicates per construction: `{replicates}`",
        f"- E8-A rectangular cocycle passed: `{e8_a['passed']}`",
        f"- E8-B accumulation geometry passed: `{e8_b['passed']}`",
        f"- E8-C sharp noisy minimax passed: `{e8_c['passed']}`",
        f"- E8-D curvature sharpness passed: `{e8_d['passed']}`",
        f"- E8-E positive task subspace passed: `{e8_e['passed']}`",
        "",
        "The noisy-correspondence lower-bound constant was strengthened during ",
        "proof audit from one quarter to the sharp one half via maximal coupling.",
        "",
        "This suite is exact synthetic theorem/algorithm evidence. It does not ",
        "constitute natural-domain predictive evidence or a novelty claim by itself.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n",
        encoding="utf-8",
    )
    manifest: list[dict[str, Any]] = []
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
    print(json.dumps(top_summary, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
