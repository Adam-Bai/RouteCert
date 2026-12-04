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
DEFAULT_OUT = (
    ROOT
    / "results"
    / "synthetic"
    / "robust_transport_gate_and_stability_recovery_v1"
)
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    seed: int = 20260720
    smoke_replicates: int = 20
    full_replicates: int = 500
    dimension: int = 6
    severities: tuple[float, ...] = (0.10, 0.30, 0.60)
    mixing_levels: tuple[float, ...] = (
        0.0,
        0.02,
        0.05,
        0.10,
        0.20,
        0.35,
        0.50,
        0.75,
    )
    uncertainty_samples: int = 12
    maximum_admitted_radius: float = 0.25
    maximum_admitted_z_width: float = 0.75
    numeric_tolerance: float = 5e-9
    relative_tolerance: float = 5e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate robust ROUTECERT over transport confidence sets, the "
            "safe-refusal gate, confidence-set misspecification boundary, "
            "sharpness, and the exact relationship to task-blind GNN stability."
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
            sort_keys=True,
            ensure_ascii=False,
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
    logger = logging.getLogger("robust_transport_gate_v1")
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


def tolerance(config: Config, *values: float) -> float:
    return config.numeric_tolerance + config.relative_tolerance * max(
        1.0, *(abs(value) for value in values)
    )


def random_symmetric_operator(
    rng: np.random.Generator,
    dimension: int,
) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    eigenvalues = rng.uniform(0.15, 1.15, size=dimension)
    return q @ np.diag(eigenvalues) @ q.T


def random_permutation(
    rng: np.random.Generator,
    dimension: int,
) -> np.ndarray:
    order = rng.permutation(dimension)
    return np.eye(dimension)[order]


def distinct_permutation(
    rng: np.random.Generator,
    dimension: int,
    reference: np.ndarray,
) -> np.ndarray:
    for _ in range(100):
        candidate = random_permutation(rng, dimension)
        if op_norm(candidate - reference) > 0.5:
            return candidate
    return np.roll(reference, shift=1, axis=0)


def z_value(
    source_operator: np.ndarray,
    target_operator: np.ndarray,
    transport: np.ndarray,
    evidence: np.ndarray,
    task_metric: np.ndarray,
    nu: float,
) -> np.ndarray:
    omega = (
        target_operator @ transport
        - transport @ source_operator
    ) @ evidence
    return nu * target_operator.T @ task_metric @ omega


def transport_z_width(
    source_operator: np.ndarray,
    target_operator: np.ndarray,
    evidence: np.ndarray,
    task_metric: np.ndarray,
    nu: float,
    radius: float,
) -> float:
    return float(
        nu
        * op_norm(target_operator)
        * op_norm(task_metric)
        * (op_norm(target_operator) + op_norm(source_operator))
        * radius
        * float(np.linalg.norm(evidence))
    )


def posterior_and_loss(
    target_operator: np.ndarray,
    task_metric: np.ndarray,
    nu: float,
    base_curvature: float,
    nuisance: np.ndarray,
    z_true: np.ndarray,
    head: np.ndarray,
) -> tuple[float, float, float]:
    hessian = (
        base_curvature * np.eye(target_operator.shape[0])
        + nu * target_operator.T @ task_metric @ target_operator
    )
    displacement = -np.linalg.solve(hessian, nuisance + z_true)
    curvature_min = float(
        np.linalg.eigvalsh(0.5 * (hessian + hessian.T)).min()
    )
    return (
        float(np.linalg.norm(displacement)),
        float(abs(head @ displacement)),
        curvature_min,
    )


def random_ball_sample(
    rng: np.random.Generator,
    center: np.ndarray,
    radius: float,
) -> np.ndarray:
    direction = rng.normal(size=center.shape)
    direction /= max(op_norm(direction), EPS)
    magnitude = radius * rng.uniform(0.0, 1.0)
    return center + magnitude * direction


def robust_rows(
    config: Config,
    replicates: int,
    logger: logging.Logger,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for replicate in range(replicates):
        rng = np.random.default_rng(config.seed + 7_919 * replicate)
        dimension = config.dimension
        source = random_symmetric_operator(rng, dimension)
        true_transport = random_permutation(rng, dimension)
        wrong_transport = distinct_permutation(rng, dimension, true_transport)
        evidence = rng.normal(size=dimension)
        evidence /= max(float(np.linalg.norm(evidence)), EPS)
        pi_diagonal = rng.uniform(0.40, 1.40, size=dimension)
        task_metric = np.diag(pi_diagonal)
        nu = float(rng.uniform(0.40, 1.20))
        base_curvature = float(rng.uniform(0.80, 1.60))
        head = rng.normal(size=dimension)
        head /= max(float(np.linalg.norm(head)), EPS)
        nuisance = rng.normal(size=dimension)
        nuisance *= rng.uniform(0.0, 0.08) / max(float(np.linalg.norm(nuisance)), EPS)
        direction = rng.normal(size=(dimension, dimension))
        direction = 0.5 * (direction + direction.T)
        direction /= max(fro_norm(direction), EPS)

        for severity in config.severities:
            target = (
                true_transport @ source @ true_transport.T
                + severity * direction
            )
            z_true = z_value(
                source,
                target,
                true_transport,
                evidence,
                task_metric,
                nu,
            )
            displacement, actual_loss, curvature_min = posterior_and_loss(
                target,
                task_metric,
                nu,
                base_curvature,
                nuisance,
                z_true,
                head,
            )
            nuisance_upper = float(np.linalg.norm(nuisance))
            for family in ("shrinkage", "wrong_permutation_mix"):
                for mixing in config.mixing_levels:
                    if family == "shrinkage":
                        estimate = (1.0 - mixing) * true_transport
                    else:
                        estimate = (
                            (1.0 - mixing) * true_transport
                            + mixing * wrong_transport
                        )
                    true_radius = op_norm(estimate - true_transport)
                    reported_radius = true_radius
                    z_hat = z_value(
                        source,
                        target,
                        estimate,
                        evidence,
                        task_metric,
                        nu,
                    )
                    z_width = transport_z_width(
                        source,
                        target,
                        evidence,
                        task_metric,
                        nu,
                        reported_radius,
                    )
                    naive_certificate = (
                        float(np.linalg.norm(head))
                        / base_curvature
                        * (nuisance_upper + float(np.linalg.norm(z_hat)))
                    )
                    robust_certificate = (
                        float(np.linalg.norm(head))
                        / base_curvature
                        * (
                            nuisance_upper
                            + float(np.linalg.norm(z_hat))
                            + z_width
                        )
                    )
                    admitted = bool(
                        reported_radius <= config.maximum_admitted_radius
                        and z_width <= config.maximum_admitted_z_width
                    )
                    maximum_sample_excess = -math.inf
                    sampled_violations = 0
                    for _ in range(config.uncertainty_samples):
                        sample = random_ball_sample(
                            rng,
                            estimate,
                            reported_radius,
                        )
                        z_sample = z_value(
                            source,
                            target,
                            sample,
                            evidence,
                            task_metric,
                            nu,
                        )
                        error = float(np.linalg.norm(z_sample - z_hat))
                        maximum_sample_excess = max(
                            maximum_sample_excess,
                            error - z_width,
                        )
                        sampled_violations += int(
                            error
                            > z_width
                            + tolerance(config, error, z_width)
                        )
                    row_tolerance = tolerance(
                        config,
                        actual_loss,
                        robust_certificate,
                    )
                    rows.append(
                        {
                            "replicate": replicate,
                            "seed": config.seed + 7_919 * replicate,
                            "family": family,
                            "severity": severity,
                            "mixing": mixing,
                            "true_transport_error": true_radius,
                            "reported_radius": reported_radius,
                            "truth_in_confidence_set": True,
                            "transport_estimate_norm": op_norm(estimate),
                            "z_true_norm": float(np.linalg.norm(z_true)),
                            "z_hat_norm": float(np.linalg.norm(z_hat)),
                            "z_error": float(np.linalg.norm(z_true - z_hat)),
                            "z_width": z_width,
                            "nuisance_upper": nuisance_upper,
                            "curvature_lower": base_curvature,
                            "actual_curvature_min": curvature_min,
                            "posterior_displacement": displacement,
                            "actual_head_loss": actual_loss,
                            "naive_certificate": naive_certificate,
                            "robust_certificate": robust_certificate,
                            "gate_admitted": admitted,
                            "gate_refused": not admitted,
                            "naive_violation": bool(
                                actual_loss > naive_certificate + row_tolerance
                            ),
                            "robust_violation": bool(
                                actual_loss > robust_certificate + row_tolerance
                            ),
                            "z_width_violation": bool(
                                float(np.linalg.norm(z_true - z_hat))
                                > z_width + row_tolerance
                            ),
                            "sampled_set_violations": sampled_violations,
                            "maximum_sample_excess": maximum_sample_excess,
                        }
                    )
        if (replicate + 1) % max(1, replicates // 4) == 0:
            logger.info("E11-A completed %d/%d replicates", replicate + 1, replicates)
    return pd.DataFrame(rows)


def misspecified_rows(config: Config, replicates: int) -> pd.DataFrame:
    rows = []
    for replicate in range(replicates):
        rng = np.random.default_rng(config.seed + 1_000_003 + replicate)
        true_transport = 1.0
        estimate = float(rng.uniform(0.0, 0.20))
        true_radius = abs(true_transport - estimate)
        reported_radius = 0.20 * true_radius
        source = 0.0
        target = float(rng.uniform(0.80, 1.20))
        evidence = float(rng.uniform(0.80, 1.20))
        task_metric = 1.0
        nu = float(rng.uniform(0.80, 1.20))
        coefficient = nu * target * task_metric * (target - source) * evidence
        z_true = coefficient * true_transport
        z_hat = coefficient * estimate
        reported_width = abs(coefficient) * reported_radius
        actual_loss = abs(z_true)
        robust_certificate = abs(z_hat) + reported_width
        correct_width = abs(coefficient) * true_radius
        rows.append(
            {
                "replicate": replicate,
                "true_transport": true_transport,
                "transport_estimate": estimate,
                "true_radius": true_radius,
                "reported_radius": reported_radius,
                "truth_in_reported_set": bool(true_radius <= reported_radius),
                "coefficient": coefficient,
                "actual_loss": actual_loss,
                "miscalibrated_certificate": robust_certificate,
                "correct_certificate": abs(z_hat) + correct_width,
                "miscalibrated_violation": bool(
                    actual_loss
                    > robust_certificate
                    + tolerance(config, actual_loss, robust_certificate)
                ),
                "correct_violation": bool(
                    actual_loss
                    > abs(z_hat)
                    + correct_width
                    + tolerance(config, actual_loss, abs(z_hat) + correct_width)
                ),
            }
        )
    return pd.DataFrame(rows)


def sharp_rows(config: Config, replicates: int) -> pd.DataFrame:
    rows = []
    for replicate in range(replicates):
        rng = np.random.default_rng(config.seed + 2_000_003 + replicate)
        coefficient = float(rng.uniform(0.20, 2.00))
        estimate = float(rng.uniform(-0.50, 0.50))
        radius = float(rng.uniform(0.01, 0.80))
        sign = 1.0 if coefficient * estimate >= 0 else -1.0
        if abs(estimate) < 1e-10:
            sign = 1.0
        maximizer = estimate + sign * radius
        exact_supremum = abs(coefficient * maximizer)
        analytic_bound = abs(coefficient * estimate) + abs(coefficient) * radius
        rows.append(
            {
                "replicate": replicate,
                "coefficient": coefficient,
                "estimate": estimate,
                "radius": radius,
                "maximizer": maximizer,
                "exact_supremum": exact_supremum,
                "analytic_bound": analytic_bound,
                "equality_error": abs(exact_supremum - analytic_bound),
                "passed": bool(
                    abs(exact_supremum - analytic_bound)
                    <= tolerance(config, exact_supremum, analytic_bound)
                ),
            }
        )
    return pd.DataFrame(rows)


def stability_recovery_rows(config: Config, replicates: int) -> pd.DataFrame:
    rows = []
    for replicate in range(replicates):
        rng = np.random.default_rng(config.seed + 3_000_003 + replicate)
        dimension = config.dimension
        source = random_symmetric_operator(rng, dimension)
        target = random_symmetric_operator(rng, dimension)
        transport = random_permutation(rng, dimension)
        defect = target @ transport - transport @ source
        _, singular_values, right_vectors_t = np.linalg.svd(defect)
        top_state = right_vectors_t[0]
        uniform_bound = op_norm(defect)
        attained = float(np.linalg.norm(defect @ top_state))
        random_state = rng.normal(size=dimension)
        random_state /= max(float(np.linalg.norm(random_state)), EPS)
        state_specific = float(np.linalg.norm(defect @ random_state))
        task_vector = rng.normal(size=dimension)
        task_vector /= max(float(np.linalg.norm(task_vector)), EPS)
        task_visible = float(abs(task_vector @ defect @ random_state))
        task_blind_bound = uniform_bound
        rows.append(
            {
                "replicate": replicate,
                "uniform_operator_bound": uniform_bound,
                "top_singular_attainment": attained,
                "recovery_error": abs(uniform_bound - attained),
                "state_specific_defect": state_specific,
                "task_visible_defect": task_visible,
                "state_to_uniform_ratio": state_specific / max(uniform_bound, EPS),
                "task_to_state_ratio": task_visible / max(state_specific, EPS),
                "state_bound_pass": bool(
                    state_specific
                    <= task_blind_bound
                    + tolerance(config, state_specific, task_blind_bound)
                ),
                "task_bound_pass": bool(
                    task_visible
                    <= state_specific
                    + tolerance(config, task_visible, state_specific)
                ),
            }
        )
    return pd.DataFrame(rows)


def experiment_summary(
    name: str,
    rows: pd.DataFrame,
    payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment": name,
        "created_utc": utc_now(),
        "rows": int(len(rows)),
        **payload,
    }


def write_experiment(
    root: Path,
    name: str,
    rows: pd.DataFrame,
    summary: dict[str, Any],
    config: Config,
) -> None:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    rows.to_csv(directory / "replicate_level_results.csv", index=False)
    rows.to_csv(directory / "figure_source.csv", index=False)
    write_json(directory / "summary.json", summary)
    write_json(directory / "config.json", asdict(config))
    (directory / "audit.log").write_text(
        "\n".join(
            [
                f"created_utc={summary['created_utc']}",
                f"experiment={summary['experiment']}",
                f"rows={summary['rows']}",
                f"passed={summary['passed']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def frozen_status(summary: dict[str, Any]) -> str:
    lines = [
        "# Robust transport-set ROUTECERT and stability recovery v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Hard checks",
        "",
    ]
    for name, value in summary["hard_checks"].items():
        lines.append(f"- {name}: {value}")
    lines.extend(
        [
            "",
            "The robust certificate is valid conditional on the true transport "
            "belonging to the declared uncertainty set. Broad sets are refused. "
            "Undercoverage is demonstrated when that set is deliberately "
            "miscalibrated.",
            "",
            "The stability-recovery check shows that the conventional operator "
            "perturbation norm is the supremum of the state-specific defect over "
            "unit evidence states; task projection is a further strict contraction.",
            "",
        ]
    )
    return "\n".join(lines)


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
    out_dir = args.out_dir.expanduser().resolve()
    temporary = Path(str(out_dir) + ".tmp")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(out_dir)
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(temporary / "run.log")
    logger.info(
        "Robust transport gate suite start: mode=%s replicates=%d seed=%d",
        args.mode,
        replicates,
        config.seed,
    )

    robust = robust_rows(config, replicates, logger)
    robust_summary = experiment_summary(
        "E11-A robust transport confidence set and refusal gate",
        robust,
        {
            "robust_certificate_violations": int(robust["robust_violation"].sum()),
            "z_width_violations": int(robust["z_width_violation"].sum()),
            "sampled_set_violations": int(robust["sampled_set_violations"].sum()),
            "naive_certificate_violations": int(robust["naive_violation"].sum()),
            "admitted_rows": int(robust["gate_admitted"].sum()),
            "refused_rows": int(robust["gate_refused"].sum()),
            "maximum_sample_excess": float(robust["maximum_sample_excess"].max()),
            "passed": bool(
                robust["robust_violation"].sum() == 0
                and robust["z_width_violation"].sum() == 0
                and robust["sampled_set_violations"].sum() == 0
                and robust["gate_refused"].sum() > 0
                and robust["naive_violation"].sum() > 0
            ),
        },
    )
    write_experiment(temporary, "E11_A_robust_transport_set", robust, robust_summary, config)
    logger.info(
        "E11-A robust violations=%d naive violations=%d admitted=%d refused=%d",
        robust_summary["robust_certificate_violations"],
        robust_summary["naive_certificate_violations"],
        robust_summary["admitted_rows"],
        robust_summary["refused_rows"],
    )

    misspecified = misspecified_rows(config, replicates)
    misspecified_summary = experiment_summary(
        "E11-B confidence-set misspecification boundary",
        misspecified,
        {
            "miscalibrated_violations": int(
                misspecified["miscalibrated_violation"].sum()
            ),
            "correct_radius_violations": int(misspecified["correct_violation"].sum()),
            "truth_outside_reported_fraction": float(
                1.0 - misspecified["truth_in_reported_set"].mean()
            ),
            "passed": bool(
                misspecified["miscalibrated_violation"].sum() > 0
                and misspecified["correct_violation"].sum() == 0
            ),
        },
    )
    write_experiment(
        temporary,
        "E11_B_misspecified_confidence_set",
        misspecified,
        misspecified_summary,
        config,
    )
    logger.info(
        "E11-B miscalibrated violations=%d correct-radius violations=%d",
        misspecified_summary["miscalibrated_violations"],
        misspecified_summary["correct_radius_violations"],
    )

    sharp = sharp_rows(config, replicates)
    sharp_summary = experiment_summary(
        "E11-C sharp scalar robust-width construction",
        sharp,
        {
            "maximum_equality_error": float(sharp["equality_error"].max()),
            "failures": int((~sharp["passed"]).sum()),
            "passed": bool(sharp["passed"].all()),
        },
    )
    write_experiment(temporary, "E11_C_sharpness", sharp, sharp_summary, config)
    logger.info(
        "E11-C maximum equality error=%.3e",
        sharp_summary["maximum_equality_error"],
    )

    recovery = stability_recovery_rows(config, replicates)
    recovery_summary = experiment_summary(
        "E11-D graph-stability recovery and task contraction",
        recovery,
        {
            "maximum_recovery_error": float(recovery["recovery_error"].max()),
            "state_bound_violations": int((~recovery["state_bound_pass"]).sum()),
            "task_bound_violations": int((~recovery["task_bound_pass"]).sum()),
            "median_state_to_uniform_ratio": float(
                recovery["state_to_uniform_ratio"].median()
            ),
            "median_task_to_state_ratio": float(
                recovery["task_to_state_ratio"].median()
            ),
            "passed": bool(
                recovery["state_bound_pass"].all()
                and recovery["task_bound_pass"].all()
                and recovery["recovery_error"].max()
                <= tolerance(
                    config,
                    recovery["uniform_operator_bound"].max(),
                )
            ),
        },
    )
    write_experiment(
        temporary,
        "E11_D_stability_recovery",
        recovery,
        recovery_summary,
        config,
    )
    logger.info(
        "E11-D maximum recovery error=%.3e",
        recovery_summary["maximum_recovery_error"],
    )

    hard_checks = {
        "robust_set_zero_certificate_violations": bool(
            robust_summary["robust_certificate_violations"] == 0
        ),
        "robust_set_zero_z_width_violations": bool(
            robust_summary["z_width_violations"] == 0
        ),
        "sampled_uncertainty_set_zero_violations": bool(
            robust_summary["sampled_set_violations"] == 0
        ),
        "naive_point_transport_can_fail": bool(
            robust_summary["naive_certificate_violations"] > 0
        ),
        "broad_transport_sets_are_refused": bool(
            robust_summary["refused_rows"] > 0
        ),
        "misspecified_set_can_break_coverage": bool(
            misspecified_summary["miscalibrated_violations"] > 0
        ),
        "corrected_set_restores_coverage": bool(
            misspecified_summary["correct_radius_violations"] == 0
        ),
        "robust_width_constant_is_sharp": bool(sharp_summary["passed"]),
        "classical_stability_recovered_exactly": bool(recovery_summary["passed"]),
    }
    summary = {
        "created_utc": utc_now(),
        "scope": "exact synthetic theorem and algorithm validation only",
        "mode": args.mode,
        "replicates": replicates,
        "seed": config.seed,
        "E11_A": robust_summary,
        "E11_B": misspecified_summary,
        "E11_C": sharp_summary,
        "E11_D": recovery_summary,
        "hard_checks": hard_checks,
        "passed": bool(all(hard_checks.values())),
        "claim_boundary": (
            "Coverage is conditional on the true transport lying inside the "
            "declared uncertainty set. The safe gate refuses broad sets; it "
            "cannot repair a falsely narrow confidence set."
        ),
    }
    write_json(temporary / "config.json", asdict(config))
    write_json(temporary / "summary.json", summary)
    (temporary / "FROZEN_STATUS.md").write_text(
        frozen_status(summary), encoding="utf-8"
    )
    pd.DataFrame(
        [
            {
                "replicate": replicate,
                "seed": config.seed + replicate,
            }
            for replicate in range(replicates)
        ]
    ).to_csv(temporary / "seed_manifest.csv", index=False)
    write_json(
        temporary / "environment.json",
        {
            "created_utc": utc_now(),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "command": " ".join(sys.argv),
        },
    )
    manifest = {
        path.relative_to(temporary).as_posix(): sha256_file(path)
        for path in sorted(temporary.rglob("*"))
        if path.is_file()
    }
    write_json(temporary / "output_sha256_manifest.json", manifest)
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
