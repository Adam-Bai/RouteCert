from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_OUT = Path("results/synthetic/tap_routecert_algorithm_suite_v1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "E7 synthetic verification for TAP-ROUTECERT: Ky-Fan optimality, "
            "anti-collapse, coordinate covariance, task-subspace recovery, "
            "Davis-Kahan error control, and selective-risk gain."
        )
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write empty CSV")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def orthogonal(rng: np.random.Generator, dimension: int) -> np.ndarray:
    matrix = rng.normal(size=(dimension, dimension))
    q, r = np.linalg.qr(matrix)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


def leading_projector(matrix: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    matrix = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    basis = vectors[:, :rank]
    return basis @ basis.T, values


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        rank = 0.5 * (start + stop - 1) + 1.0
        ranks[order[start:stop]] = rank
        start = stop
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(np.asarray(x, dtype=np.float64))
    ry = rankdata(np.asarray(y, dtype=np.float64))
    rx -= rx.mean()
    ry -= ry.mean()
    denominator = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(rx.dot(ry) / max(denominator, 1e-15))


def aurc(score: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(score, kind="mergesort")
    cumulative = np.cumsum(risk[order]) / np.arange(1, len(risk) + 1)
    return float(np.mean(cumulative))


def one_replicate(
    seed: int,
    sample_size: int,
    dimension: int,
    rank: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    rotation = orthogonal(rng, dimension)
    true_basis = rotation[:, :rank]
    true_projector = true_basis @ true_basis.T

    # Task directions have unit variance; nuisance directions have much larger
    # variance, making the identity score a deliberately strong but misaligned
    # raw-defect baseline.
    task = rng.normal(size=(sample_size, dimension)) @ true_projector
    nuisance = 3.0 * rng.normal(size=(sample_size, dimension)) @ (
        np.eye(dimension) - true_projector
    )
    structural = task + nuisance
    correction = task + 0.20 * rng.normal(size=(sample_size, dimension))
    alignment = 0.5 * (
        structural.T @ correction + correction.T @ structural
    ) / float(sample_size)
    learned_projector, eigenvalues = leading_projector(alignment, rank)
    projector_error = float(
        np.linalg.norm(learned_projector - true_projector, ord=2)
    )
    matrix_error = float(np.linalg.norm(alignment - true_projector, ord=2))
    gap = 1.0
    davis_kahan_upper = 2.0 * matrix_error / gap
    dk_applicable = matrix_error < gap / 2.0
    dk_violation = bool(
        dk_applicable and projector_error > davis_kahan_upper + 1e-10
    )

    # Ky-Fan global optimality is checked against many random rank-r projectors.
    learned_objective = float(np.trace(learned_projector @ alignment))
    random_best = -np.inf
    for _ in range(200):
        candidate_basis = orthogonal(rng, dimension)[:, :rank]
        candidate = candidate_basis @ candidate_basis.T
        random_best = max(random_best, float(np.trace(candidate @ alignment)))
    ky_fan_slack = learned_objective - random_best

    # Orthogonal feature reparameterization must transform the learned geometry
    # and projected score covariantly.
    coordinate = orthogonal(rng, dimension)
    rotated_alignment = coordinate @ alignment @ coordinate.T
    rotated_projector, _ = leading_projector(rotated_alignment, rank)
    covariance_error = float(
        np.linalg.norm(
            rotated_projector - coordinate @ learned_projector @ coordinate.T,
            ord=2,
        )
    )

    test_size = 4000
    test_task = rng.normal(size=(test_size, dimension)) @ true_projector
    test_nuisance = 3.0 * rng.normal(size=(test_size, dimension)) @ (
        np.eye(dimension) - true_projector
    )
    test_structural = test_task + test_nuisance
    risk = np.linalg.norm(test_task, axis=1)
    risk += 0.03 * np.abs(rng.normal(size=test_size))
    identity_score = np.linalg.norm(test_structural, axis=1)
    learned_score = np.linalg.norm(test_structural @ learned_projector, axis=1)
    oracle_score = np.linalg.norm(test_structural @ true_projector, axis=1)
    identity_spearman = spearman(identity_score, risk)
    learned_spearman = spearman(learned_score, risk)
    identity_aurc = aurc(identity_score, risk)
    learned_aurc = aurc(learned_score, risk)
    oracle_aurc = aurc(oracle_score, risk)

    return {
        "seed": seed,
        "sample_size": sample_size,
        "dimension": dimension,
        "rank": rank,
        "projector_trace": float(np.trace(learned_projector)),
        "projector_idempotence_error": float(
            np.linalg.norm(
                learned_projector @ learned_projector - learned_projector,
                ord=2,
            )
        ),
        "projector_error": projector_error,
        "matrix_error": matrix_error,
        "davis_kahan_upper": davis_kahan_upper,
        "davis_kahan_applicable": dk_applicable,
        "davis_kahan_violation": dk_violation,
        "eigen_gap_empirical": float(eigenvalues[rank - 1] - eigenvalues[rank]),
        "ky_fan_slack_over_random": ky_fan_slack,
        "coordinate_covariance_error": covariance_error,
        "identity_spearman": identity_spearman,
        "learned_spearman": learned_spearman,
        "spearman_gain": learned_spearman - identity_spearman,
        "identity_aurc": identity_aurc,
        "learned_aurc": learned_aurc,
        "oracle_aurc": oracle_aurc,
        "aurc_gain_identity_minus_learned": identity_aurc - learned_aurc,
    }


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.expanduser()
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if args.overwrite:
        import shutil

        if out_dir.exists():
            shutil.rmtree(out_dir)
        if temporary.exists():
            shutil.rmtree(temporary)
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(f"Output already exists: {out_dir}, {temporary}")
    temporary.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger("tap_routecert_e7")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(temporary / "audit.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    replicates = 10 if args.mode == "smoke" else 100
    sample_sizes = [200, 800, 3200]
    rows: list[dict[str, Any]] = []
    for replicate in range(replicates):
        for sample_size in sample_sizes:
            rows.append(
                one_replicate(
                    args.seed + 1000 * replicate + sample_size,
                    sample_size,
                    dimension=8,
                    rank=2,
                )
            )
    write_csv(temporary / "replicate_level_results.csv", rows)
    applicable = [row for row in rows if row["davis_kahan_applicable"]]
    largest = [row for row in rows if row["sample_size"] == max(sample_sizes)]
    checks = {
        "anti_collapse_trace_exact": max(
            abs(row["projector_trace"] - row["rank"]) for row in rows
        )
        <= 1e-8,
        "projector_idempotence": max(
            row["projector_idempotence_error"] for row in rows
        )
        <= 1e-10,
        "ky_fan_optimality": min(row["ky_fan_slack_over_random"] for row in rows)
        >= -1e-10,
        "coordinate_covariance": max(
            row["coordinate_covariance_error"] for row in rows
        )
        <= 1e-8,
        "zero_davis_kahan_violations": sum(
            int(row["davis_kahan_violation"]) for row in applicable
        )
        == 0,
        "task_subspace_recovery": float(
            np.median([row["projector_error"] for row in largest])
        )
        <= 0.12,
        "learned_projection_improves_spearman": float(
            np.median([row["spearman_gain"] for row in largest])
        )
        >= 0.35,
        "learned_projection_improves_aurc": float(
            np.median(
                [row["aurc_gain_identity_minus_learned"] for row in largest]
            )
        )
        > 0.0,
    }
    summary = {
        "created_utc": utc_now(),
        "experiment": "E7 TAP-ROUTECERT algorithmic verification",
        "mode": args.mode,
        "replicates_per_sample_size": replicates,
        "sample_sizes": sample_sizes,
        "rows": len(rows),
        "davis_kahan_applicable_rows": len(applicable),
        "davis_kahan_violations": sum(
            int(row["davis_kahan_violation"]) for row in applicable
        ),
        "largest_n_projector_error_median": float(
            np.median([row["projector_error"] for row in largest])
        ),
        "largest_n_spearman_gain_median": float(
            np.median([row["spearman_gain"] for row in largest])
        ),
        "largest_n_aurc_gain_median": float(
            np.median(
                [row["aurc_gain_identity_minus_learned"] for row in largest]
            )
        ),
        "checks": checks,
        "passed": bool(all(checks.values())),
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            "seed": args.seed,
            "dimension": 8,
            "rank": 2,
            "sample_sizes": sample_sizes,
            "replicates": replicates,
            "task_variance": 1.0,
            "nuisance_standard_deviation": 3.0,
            "correction_noise_standard_deviation": 0.20,
        },
    )
    np.savetxt(
        temporary / "seed_manifest.csv",
        np.asarray([[row["seed"], row["sample_size"]] for row in rows], dtype=int),
        fmt="%d",
        delimiter=",",
        header="seed,sample_size",
        comments="",
    )
    status = [
        "# TAP-ROUTECERT algorithm suite v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        f"- Rows: {summary['rows']}",
        f"- Davis-Kahan violations: {summary['davis_kahan_violations']}",
        "- Largest-n median projector error: "
        f"{summary['largest_n_projector_error_median']}",
        "- Largest-n median Spearman gain over identity: "
        f"{summary['largest_n_spearman_gain_median']}",
        "- Largest-n median AURC gain over identity: "
        f"{summary['largest_n_aurc_gain_median']}",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )
    manifest_rows = []
    for path in sorted(temporary.iterdir()):
        if path.is_file():
            manifest_rows.append({"file": path.name, "sha256": sha256_file(path)})
    write_csv(temporary / "output_sha256.csv", manifest_rows)
    temporary.replace(out_dir)
    logger.info("E7 complete: passed=%s", summary["passed"])
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
