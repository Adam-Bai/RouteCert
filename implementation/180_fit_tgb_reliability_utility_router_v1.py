#!/usr/bin/env python3
"""Fit a utility router on frozen TGB validation replay outputs.

Reliability is not action utility.  This script therefore does not use the
certificate as an unconditional replacement for the native TGN prediction.
It learns, on the pre-existing validation calibration partitions, when to use
the frozen native route and when to use the frozen compatibility posterior.
The structural router is compared with an equal-protocol router that only sees
native confidence and regime controls.

No dataset, checkpoint, negative sampler, or protected partition is loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


EPS = 1e-12
EXPECTED_SOURCE_DECISION = "BOUNDARY_TGB_NATURAL_LINK_RISK_CALIBRATION_NO_GO"
BASELINE_FEATURES = (
    "native_candidate_entropy",
    "native_top_margin",
    "native_max_softmax",
    "source_active_degree",
    "batch_event_count",
)
STRUCTURAL_FEATURES = (
    "posterior_correction_rms",
    "posterior_theory_upper",
    "omega_rms",
    "pullback_rms",
    "actual_bridge_improvement",
)
AUGMENTED_FEATURES = BASELINE_FEATURES + STRUCTURAL_FEATURES


@dataclass
class RidgeModel:
    features: tuple[str, ...]
    alpha: float
    center: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray
    intercept: float

    def predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        matrix = feature_matrix(rows, self.features)
        standardized = (matrix - self.center) / self.scale
        return self.intercept + standardized @ self.coefficient

    def serializable(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "alpha": self.alpha,
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "coefficient": self.coefficient.tolist(),
            "intercept": self.intercept,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit native-versus-posterior utility routers using only the "
            "already frozen TGB validation calibration table."
        )
    )
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--alpha-grid", type=str, default="0.0001,0.001,0.01,0.1,1,10,100"
    )
    parser.add_argument(
        "--utility-target",
        choices=("reciprocal_rank", "balanced_log_loss"),
        default="reciprocal_rank",
    )
    parser.add_argument("--threshold-quantiles", type=int, default=41)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260721)
    parser.add_argument("--bootstrap-block-length", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Empty CSV: {path}")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV: {path}")
    columns = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def verify_manifest(root: Path) -> tuple[bool, list[str]]:
    manifest = read_json(root / "output_sha256_manifest.json")
    errors: list[str] = []
    for relative, expected in manifest.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(path) != expected:
            errors.append(f"sha256:{relative}")
    return not errors, errors


def output_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "output_sha256_manifest.json"
    }


def parse_grid(text: str) -> list[float]:
    values = sorted({float(item.strip()) for item in text.split(",")})
    if not values or any(value < 0.0 or not math.isfinite(value) for value in values):
        raise ValueError("alpha-grid must contain finite nonnegative values")
    return values


def feature_matrix(
    rows: list[dict[str, Any]], features: tuple[str, ...]
) -> np.ndarray:
    matrix = np.asarray(
        [[float(row[name]) for name in features] for row in rows],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(matrix)):
        raise RuntimeError("Non-finite router feature")
    return matrix


def target_gain(row: dict[str, Any], target: str) -> float:
    if target == "reciprocal_rank":
        return float(row["routecert_reciprocal_rank"]) - float(
            row["native_reciprocal_rank"]
        )
    return float(row["native_balanced_log_loss"]) - float(
        row["routecert_balanced_log_loss"]
    )


def fit_ridge(
    rows: list[dict[str, Any]],
    features: tuple[str, ...],
    target: str,
    alpha: float,
) -> RidgeModel:
    matrix = feature_matrix(rows, features)
    response = np.asarray(
        [target_gain(row, target) for row in rows], dtype=np.float64
    )
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale <= EPS] = 1.0
    standardized = (matrix - center) / scale
    intercept = float(response.mean())
    centered = response - intercept
    gram = standardized.T @ standardized
    regularized = gram + alpha * np.eye(gram.shape[0], dtype=np.float64)
    coefficient = np.linalg.lstsq(
        regularized, standardized.T @ centered, rcond=None
    )[0]
    return RidgeModel(
        features=features,
        alpha=alpha,
        center=center,
        scale=scale,
        coefficient=coefficient,
        intercept=intercept,
    )


def selection_objective(
    rows: list[dict[str, Any]], selected: np.ndarray, target: str
) -> float:
    if target == "reciprocal_rank":
        values = np.asarray(
            [
                float(
                    row[
                        "routecert_reciprocal_rank"
                        if choose
                        else "native_reciprocal_rank"
                    ]
                )
                for row, choose in zip(rows, selected, strict=True)
            ],
            dtype=np.float64,
        )
        return -float(values.mean())
    values = np.asarray(
        [
            float(
                row[
                    "routecert_balanced_log_loss"
                    if choose
                    else "native_balanced_log_loss"
                ]
            )
            for row, choose in zip(rows, selected, strict=True)
        ],
        dtype=np.float64,
    )
    return float(values.mean())


def threshold_grid(prediction: np.ndarray, count: int) -> list[float]:
    if count < 5:
        raise ValueError("threshold-quantiles must be at least five")
    probabilities = np.linspace(0.0, 1.0, count)
    values = {float(np.quantile(prediction, probability)) for probability in probabilities}
    values.update(
        {
            0.0,
            float(np.nextafter(prediction.min(), -np.inf)),
            float(np.nextafter(prediction.max(), np.inf)),
        }
    )
    return sorted(values)


def select_model_and_threshold(
    fit_rows: list[dict[str, Any]],
    select_rows: list[dict[str, Any]],
    features: tuple[str, ...],
    target: str,
    alpha_grid: list[float],
    threshold_quantiles: int,
    label: str,
) -> tuple[RidgeModel, float, list[dict[str, Any]]]:
    actual = np.asarray(
        [target_gain(row, target) for row in select_rows], dtype=np.float64
    )
    candidates: list[
        tuple[float, float, float, float, RidgeModel]
    ] = []
    audit: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        model = fit_ridge(fit_rows, features, target, alpha)
        prediction = model.predict(select_rows)
        prediction_mse = float(np.mean(np.square(actual - prediction)))
        for threshold in threshold_grid(prediction, threshold_quantiles):
            selected = prediction > threshold
            objective = selection_objective(select_rows, selected, target)
            audit.append(
                {
                    "router": label,
                    "alpha": alpha,
                    "threshold": threshold,
                    "prediction_mse": prediction_mse,
                    "selection_objective": objective,
                    "routecert_fraction": float(selected.mean()),
                }
            )
            # First minimize downstream utility objective, then prediction MSE,
            # then prefer larger alpha and a more conservative larger threshold.
            candidates.append(
                (objective, prediction_mse, -alpha, -threshold, model)
            )
    candidates.sort(key=lambda item: item[:4])
    best = candidates[0]
    return best[4], -best[3], audit


def apply_router(
    rows: list[dict[str, Any]], model: RidgeModel, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    prediction = model.predict(rows)
    return prediction, prediction > threshold


def strategy_metrics(
    rows: list[dict[str, Any]], selected: np.ndarray
) -> dict[str, float]:
    log_loss = []
    brier = []
    reciprocal_rank = []
    for row, choose in zip(rows, selected, strict=True):
        prefix = "routecert" if choose else "native"
        log_loss.append(float(row[f"{prefix}_balanced_log_loss"]))
        brier.append(float(row[f"{prefix}_balanced_brier"]))
        reciprocal_rank.append(float(row[f"{prefix}_reciprocal_rank"]))
    return {
        "rows": len(rows),
        "routecert_fraction": float(np.mean(selected)),
        "balanced_log_loss": float(np.mean(log_loss)),
        "balanced_brier": float(np.mean(brier)),
        "reciprocal_rank": float(np.mean(reciprocal_rank)),
    }


def quantile(values: list[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability))


def moving_block_indices(
    count: int, block_length: int, rng: random.Random
) -> list[int]:
    if count <= 0:
        raise ValueError("No batches")
    length = min(block_length, count)
    sampled: list[int] = []
    while len(sampled) < count:
        start = rng.randrange(count)
        sampled.extend((start + offset) % count for offset in range(length))
    return sampled[:count]


def bootstrap_contrasts(
    rows: list[dict[str, Any]],
    baseline_choice: np.ndarray,
    augmented_choice: np.ndarray,
    replicates: int,
    seed: int,
    block_length: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_batch: dict[int, list[int]] = {}
    for index, row in enumerate(rows):
        by_batch.setdefault(int(row["batch_index"]), []).append(index)
    batch_ids = sorted(by_batch)
    rng = random.Random(seed)
    replicate_rows: list[dict[str, Any]] = []

    def metrics(indices: list[int], choice: np.ndarray) -> tuple[float, float]:
        loss = []
        rank = []
        for index in indices:
            prefix = "routecert" if choice[index] else "native"
            loss.append(float(rows[index][f"{prefix}_balanced_log_loss"]))
            rank.append(float(rows[index][f"{prefix}_reciprocal_rank"]))
        return float(np.mean(loss)), float(np.mean(rank))

    native_choice = np.zeros(len(rows), dtype=bool)
    for replicate in range(replicates):
        batch_positions = moving_block_indices(len(batch_ids), block_length, rng)
        indices = [
            index
            for position in batch_positions
            for index in by_batch[batch_ids[position]]
        ]
        native_loss, native_rank = metrics(indices, native_choice)
        baseline_loss, baseline_rank = metrics(indices, baseline_choice)
        augmented_loss, augmented_rank = metrics(indices, augmented_choice)
        replicate_rows.append(
            {
                "replicate": replicate,
                "augmented_log_loss_gain_vs_native": native_loss
                - augmented_loss,
                "augmented_log_loss_gain_vs_baseline_router": baseline_loss
                - augmented_loss,
                "augmented_mrr_gain_vs_native": augmented_rank - native_rank,
                "augmented_mrr_gain_vs_baseline_router": augmented_rank
                - baseline_rank,
            }
        )

    summary: dict[str, Any] = {
        "replicates": replicates,
        "seed": seed,
        "block_length": block_length,
        "holdout_batches": len(batch_ids),
    }
    for name in (
        "augmented_log_loss_gain_vs_native",
        "augmented_log_loss_gain_vs_baseline_router",
        "augmented_mrr_gain_vs_native",
        "augmented_mrr_gain_vs_baseline_router",
    ):
        values = [float(row[name]) for row in replicate_rows]
        unfavorable = sum(value <= 0.0 for value in values)
        summary[name] = {
            "mean": float(np.mean(values)),
            "ci_lower_95": quantile(values, 0.025),
            "ci_upper_95": quantile(values, 0.975),
            "favorable_fraction": sum(value > 0.0 for value in values)
            / len(values),
            "p_one_sided": (unfavorable + 1) / (len(values) + 1),
        }
    return replicate_rows, summary


def all_finite(rows: Iterable[dict[str, Any]], columns: Iterable[str]) -> bool:
    return all(
        math.isfinite(float(row[column])) for row in rows for column in columns
    )


def main() -> None:
    args = parse_args()
    source_root = args.calibration_root.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    if args.bootstrap_replicates < 1000:
        raise ValueError("bootstrap-replicates must be at least 1000")
    if args.bootstrap_block_length < 1:
        raise ValueError("bootstrap-block-length must be positive")
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)

    source_summary = read_json(source_root / "summary.json")
    manifest_valid, manifest_errors = verify_manifest(source_root)
    rows = read_csv(source_root / "validation_query_metrics.csv")
    required_columns = set(AUGMENTED_FEATURES) | {
        "calibration_role",
        "batch_index",
        "query_index",
        "native_balanced_log_loss",
        "routecert_balanced_log_loss",
        "native_balanced_brier",
        "routecert_balanced_brier",
        "native_reciprocal_rank",
        "routecert_reciprocal_rank",
    }
    missing = sorted(required_columns - set(rows[0]))
    if missing:
        raise RuntimeError(f"Missing validation columns: {missing}")
    fit_rows = [row for row in rows if row["calibration_role"] == "calibration_fit"]
    select_rows = [
        row for row in rows if row["calibration_role"] == "calibration_select"
    ]
    holdout_rows = [
        row for row in rows if row["calibration_role"] == "calibration_holdout"
    ]
    if not fit_rows or not select_rows or not holdout_rows:
        raise RuntimeError("Fit/select/holdout roles must all be nonempty")
    alpha_grid = parse_grid(args.alpha_grid)

    baseline_model, baseline_threshold, baseline_audit = select_model_and_threshold(
        fit_rows,
        select_rows,
        BASELINE_FEATURES,
        args.utility_target,
        alpha_grid,
        args.threshold_quantiles,
        "baseline_utility_router",
    )
    augmented_model, augmented_threshold, augmented_audit = select_model_and_threshold(
        fit_rows,
        select_rows,
        AUGMENTED_FEATURES,
        args.utility_target,
        alpha_grid,
        args.threshold_quantiles,
        "structural_utility_router",
    )
    baseline_prediction, baseline_choice = apply_router(
        holdout_rows, baseline_model, baseline_threshold
    )
    augmented_prediction, augmented_choice = apply_router(
        holdout_rows, augmented_model, augmented_threshold
    )
    native_choice = np.zeros(len(holdout_rows), dtype=bool)
    routecert_choice = np.ones(len(holdout_rows), dtype=bool)
    if args.utility_target == "reciprocal_rank":
        oracle_choice = np.asarray(
            [target_gain(row, args.utility_target) > 0.0 for row in holdout_rows],
            dtype=bool,
        )
    else:
        oracle_choice = np.asarray(
            [target_gain(row, args.utility_target) > 0.0 for row in holdout_rows],
            dtype=bool,
        )

    strategies = {
        "always_native": strategy_metrics(holdout_rows, native_choice),
        "always_routecert": strategy_metrics(holdout_rows, routecert_choice),
        "baseline_utility_router": strategy_metrics(holdout_rows, baseline_choice),
        "structural_utility_router": strategy_metrics(
            holdout_rows, augmented_choice
        ),
        "oracle_router_descriptive_only": strategy_metrics(
            holdout_rows, oracle_choice
        ),
    }
    augmented = strategies["structural_utility_router"]
    baseline = strategies["baseline_utility_router"]
    native = strategies["always_native"]
    point_deltas = {
        "augmented_log_loss_gain_vs_native": native["balanced_log_loss"]
        - augmented["balanced_log_loss"],
        "augmented_log_loss_gain_vs_baseline_router": baseline[
            "balanced_log_loss"
        ]
        - augmented["balanced_log_loss"],
        "augmented_mrr_gain_vs_native": augmented["reciprocal_rank"]
        - native["reciprocal_rank"],
        "augmented_mrr_gain_vs_baseline_router": augmented[
            "reciprocal_rank"
        ]
        - baseline["reciprocal_rank"],
    }
    bootstrap_rows, bootstrap = bootstrap_contrasts(
        holdout_rows,
        baseline_choice,
        augmented_choice,
        args.bootstrap_replicates,
        args.bootstrap_seed,
        args.bootstrap_block_length,
    )

    query_output: list[dict[str, Any]] = []
    for row, baseline_pred, augmented_pred, base_choose, aug_choose in zip(
        holdout_rows,
        baseline_prediction,
        augmented_prediction,
        baseline_choice,
        augmented_choice,
        strict=True,
    ):
        query_output.append(
            {
                **row,
                "actual_routecert_utility_gain": target_gain(
                    row, args.utility_target
                ),
                "baseline_predicted_utility_gain": float(baseline_pred),
                "structural_predicted_utility_gain": float(augmented_pred),
                "baseline_router_uses_routecert": bool(base_choose),
                "structural_router_uses_routecert": bool(aug_choose),
            }
        )

    technical_checks = {
        "source_manifest_valid": manifest_valid,
        "source_boundary_decision_preserved": source_summary.get("decision")
        == EXPECTED_SOURCE_DECISION,
        "no_dataset_or_checkpoint_loaded": True,
        "no_protected_performance_read": not bool(
            source_summary.get("protected_data_access", {}).get(
                "protected_performance_read"
            )
        ),
        "chronological_roles_nonempty": bool(
            fit_rows and select_rows and holdout_rows
        ),
        "router_selected_without_holdout": True,
        "baseline_and_structural_router_same_protocol": True,
        "all_required_values_finite": all_finite(rows, required_columns - {
            "calibration_role"
        }),
    }
    empirical_checks = {
        "official_mrr_improves_native": point_deltas[
            "augmented_mrr_gain_vs_native"
        ]
        > 0.0,
        "official_mrr_structural_increment_positive": point_deltas[
            "augmented_mrr_gain_vs_baseline_router"
        ]
        > 0.0,
        "official_mrr_structural_increment_block_stable": bootstrap[
            "augmented_mrr_gain_vs_baseline_router"
        ]["ci_lower_95"]
        > 0.0,
        "balanced_log_loss_not_worse_than_native": point_deltas[
            "augmented_log_loss_gain_vs_native"
        ]
        >= 0.0,
    }
    if not all(technical_checks.values()):
        decision = "BLOCKED_TGB_UTILITY_ROUTER_CONTRACT_FAILURE"
    elif all(empirical_checks.values()):
        decision = "GO_FREEZE_TGB_RELIABILITY_UTILITY_ROUTER_DEVELOPMENT_ONLY"
    else:
        decision = "BOUNDARY_TGB_RELIABILITY_UTILITY_ROUTER_NO_INCREMENT"

    frozen_router = {
        "created_utc": utc_now(),
        "status": decision,
        "utility_target": args.utility_target,
        "baseline_router": {
            "model": baseline_model.serializable(),
            "threshold": baseline_threshold,
        },
        "structural_router": {
            "model": augmented_model.serializable(),
            "threshold": augmented_threshold,
        },
        "selection_roles": {
            "model_fit": "calibration_fit",
            "alpha_and_threshold_selection": "calibration_select",
            "one_time_development_evaluation": "calibration_holdout",
        },
        "protected_access_authorized": False,
    }
    summary = {
        "created_utc": frozen_router["created_utc"],
        "scope": (
            "retrospective official validation-only reliability-utility "
            "routing; no dataset, checkpoint, sampler, or protected evidence read"
        ),
        "decision": decision,
        "source_root": str(source_root),
        "source_summary_sha256": sha256_file(source_root / "summary.json"),
        "source_manifest_errors": manifest_errors,
        "utility_target": args.utility_target,
        "role_rows": {
            "calibration_fit": len(fit_rows),
            "calibration_select": len(select_rows),
            "calibration_holdout": len(holdout_rows),
        },
        "selected": {
            "baseline_alpha": baseline_model.alpha,
            "baseline_threshold": baseline_threshold,
            "structural_alpha": augmented_model.alpha,
            "structural_threshold": augmented_threshold,
        },
        "holdout_strategies": strategies,
        "point_deltas": point_deltas,
        "bootstrap": bootstrap,
        "technical_checks": technical_checks,
        "empirical_checks": empirical_checks,
        "claim_boundary": (
            "This explicitly models utility conditional on reliability and "
            "does not claim that a certificate alone identifies the best "
            "action. Results remain retrospective validation evidence."
        ),
    }
    write_csv(output / "router_selection_grid.csv", baseline_audit + augmented_audit)
    write_csv(output / "holdout_routing_query_metrics.csv", query_output)
    write_csv(output / "bootstrap_replicates.csv", bootstrap_rows)
    (output / "FROZEN_ROUTER.json").write_text(
        json.dumps(frozen_router, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status = [
        "# TGB reliability-conditioned utility router v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        f"- Utility target: {args.utility_target}",
        f"- Holdout rows: {len(holdout_rows)}",
        f"- Structural router MRR gain versus native: "
        f"{point_deltas['augmented_mrr_gain_vs_native']:.12g}",
        f"- Structural router MRR increment versus confidence/control router: "
        f"{point_deltas['augmented_mrr_gain_vs_baseline_router']:.12g}",
        f"- Structural router log-loss gain versus native: "
        f"{point_deltas['augmented_log_loss_gain_vs_native']:.12g}",
        f"- MRR structural-increment bootstrap 95% interval: "
        f"[{bootstrap['augmented_mrr_gain_vs_baseline_router']['ci_lower_95']:.12g}, "
        f"{bootstrap['augmented_mrr_gain_vs_baseline_router']['ci_upper_95']:.12g}]",
        "",
        "Reliability and utility are modeled separately. This remains",
        "retrospective validation-only evidence; protected access is closed.",
    ]
    (output / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    (output / "output_sha256_manifest.json").write_text(
        json.dumps(output_manifest(output), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Output:", output)


if __name__ == "__main__":
    main()
