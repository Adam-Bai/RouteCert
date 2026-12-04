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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXACT_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_pilot90"
)
DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_contract_pilot90"
)

EPS = 1e-12
NUMERIC_TOLERANCE = 2e-5
SPLITS = ("inner_train", "validation", "calibration")
PROTECTED_TOKENS = (
    "lockbox",
    "test",
    "heldout",
    "held_out",
    "outer",
    "untouched",
    "confirmatory",
)
VALIDATION_COVERAGES = (0.2, 0.5, 0.8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct the frozen traffic exact-v2 compact operators and build a "
            "Theory V4 horizon ROUTECERT contract. Protected performance assets are "
            "refused. Pilot output is development evidence, not a fresh lockbox."
        )
    )
    parser.add_argument("--exact-root", type=Path, default=DEFAULT_EXACT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def protected_reason(path: Path) -> str | None:
    safe_prelockbox_markers = (
        "prelockbox",
        "pre_lockbox",
        "pre-lockbox",
    )
    lowered = [part.lower() for part in path.parts]
    for token in PROTECTED_TOKENS:
        for part in lowered:
            audited_part = part
            if token == "lockbox":
                for marker in safe_prelockbox_markers:
                    audited_part = audited_part.replace(
                        marker,
                        "preboundary",
                    )
            if token in audited_part:
                return token
    return None


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def configure_logging(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("traffic_routecert_v4_contract")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(out_dir / "audit.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def row_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix / np.maximum(matrix.sum(axis=1, keepdims=True), EPS)


def restore_graph(
    diagonal: np.ndarray,
    edge_values: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    graph = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    graph[edge_target, edge_source] = edge_values
    np.fill_diagonal(graph, diagonal)
    graph = np.maximum(graph, 0.0)
    return row_normalize(graph)


def normalized_laplacian(graph: np.ndarray) -> np.ndarray:
    adjacency = np.maximum(0.5 * (graph + graph.T), 0.0)
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    positive = degree > EPS
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    normalized = inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    laplacian = np.eye(graph.shape[0], dtype=np.float64) - normalized
    return 0.5 * (laplacian + laplacian.T)


def bounded_absolute(value: float) -> float:
    # Clipping preserves 1-Lipschitzness and permits bounded-risk UCBs later.
    return float(min(abs(value), 1.0))


def horizon_quantities(
    graph: np.ndarray,
    prediction_head: np.ndarray,
    reference: np.ndarray,
    star: np.ndarray,
    future_target: np.ndarray,
) -> dict[str, float]:
    horizon = len(future_target)
    reference_state = reference.copy()
    star_state = star.copy()
    rollout_row = prediction_head.copy()
    reference_losses = []
    star_losses = []
    lipschitz_terms = []
    for step in range(horizon):
        reference_state = graph @ reference_state
        star_state = graph @ star_state
        rollout_row = rollout_row @ graph
        target_scalar = float(prediction_head @ future_target[step])
        reference_losses.append(
            bounded_absolute(float(prediction_head @ reference_state) - target_scalar)
        )
        star_losses.append(
            bounded_absolute(float(prediction_head @ star_state) - target_scalar)
        )
        lipschitz_terms.append(float(np.linalg.norm(rollout_row)))
    reference_risk = float(np.mean(reference_losses))
    star_risk = float(np.mean(star_losses))
    return {
        "horizon_reference_risk": reference_risk,
        "horizon_star_risk": star_risk,
        "horizon_loss_displacement": abs(star_risk - reference_risk),
        "rollout_lipschitz": float(np.mean(lipschitz_terms)),
    }


def selective_metrics(risk: np.ndarray, score: np.ndarray) -> dict[str, float]:
    risk = np.asarray(risk, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    order = np.lexsort((np.arange(len(score)), score))
    ordered = risk[order]
    cumulative = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    coverage_axis = np.arange(1, len(ordered) + 1) / len(ordered)
    trapezoid = getattr(np, "trapezoid", np.trapz)
    output = {"aurc": float(trapezoid(cumulative, coverage_axis))}
    for coverage in VALIDATION_COVERAGES:
        count = max(1, int(math.ceil(coverage * len(ordered))))
        output[f"risk_at_{int(coverage * 100)}"] = float(cumulative[count - 1])
        output[f"accepted_at_{int(coverage * 100)}"] = int(count)
    return output


def block_bootstrap_max_upper(
    calibration: pd.DataFrame,
    column: str,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float, pd.DataFrame]:
    ordered = calibration.sort_values(["anchor_index", "episode_id"])
    values = ordered[column].to_numpy(dtype=np.float64)
    if len(values) == 0:
        raise RuntimeError("Empty calibration partition")
    block_length = max(1, int(round(math.sqrt(len(values)))))
    starts = np.arange(max(1, len(values) - block_length + 1))
    rows = []
    for replicate in range(replicates):
        sampled: list[float] = []
        while len(sampled) < len(values):
            start = int(rng.choice(starts))
            sampled.extend(values[start : start + block_length].tolist())
        sample = np.asarray(sampled[: len(values)], dtype=np.float64)
        rows.append(
            {
                "replicate": replicate,
                "sample_max": float(sample.max()),
                "sample_q95": float(np.quantile(sample, 0.95)),
                "block_length": block_length,
            }
        )
    frame = pd.DataFrame(rows)
    observed_max = float(values.max())
    bootstrap_upper = float(frame["sample_max"].quantile(0.95))
    return max(observed_max, bootstrap_upper), frame


def load_compact(exact_root: Path, split: str) -> dict[str, np.ndarray]:
    path = exact_root / f"{split}_episodes_compact.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def main() -> None:
    args = parse_args()
    exact_root = resolve(args.exact_root)
    out_dir = resolve(args.out_dir)
    for path, label in ((exact_root, "exact root"), (out_dir, "output")):
        reason = protected_reason(path)
        if reason is not None:
            raise RuntimeError(f"Refusing protected {label} ({reason}): {path}")

    manifest_path = exact_root / "manifest.json"
    summary_path = exact_root / "summary.json"
    table_path = exact_root / "episode_certificate_table.csv"
    graph_path = exact_root / "graph_contract.npz"
    audit_path = exact_root / "inner_train_full_matrix_audit.npz"
    for path in (manifest_path, summary_path, table_path, graph_path, audit_path):
        if not path.exists():
            raise FileNotFoundError(path)

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {out_dir}; use --overwrite")
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(temporary)
    rng = np.random.default_rng(args.seed)

    manifest = read_json(manifest_path)
    original_summary = read_json(summary_path)
    table = pd.read_csv(table_path)
    if set(table["split"].astype(str).unique()) != set(SPLITS):
        raise RuntimeError(
            f"Expected only {SPLITS}; got {sorted(table['split'].unique())}"
        )
    if table["split"].astype(str).str.contains("lockbox|test", case=False).any():
        raise RuntimeError("Protected split row found in exact table")
    if table["episode_id"].duplicated().any():
        raise RuntimeError("episode_id is not unique")

    config = manifest["config"]
    nu = float(config["structural_gradient_scale"])
    configured_m_lower = float(config["curvature_min"])
    with np.load(graph_path, allow_pickle=False) as graph_archive:
        edge_target = np.asarray(graph_archive["edge_target"], dtype=np.int64)
        edge_source = np.asarray(graph_archive["edge_source"], dtype=np.int64)
        static_graph = np.asarray(graph_archive["static_graph"], dtype=np.float64)
    n_nodes = int(manifest["n_nodes"])
    if static_graph.shape != (n_nodes, n_nodes):
        raise RuntimeError("Graph contract node mismatch")

    # Only the frozen dense-audit subset needs its reconstructed matrices kept
    # in memory.  Loading these identifiers up front avoids retaining three
    # 207x207 float64 matrices for every episode in a large pre-lockbox run.
    with np.load(audit_path, allow_pickle=False) as audit_archive:
        dense_expected = {
            key: np.asarray(audit_archive[key]) for key in audit_archive.files
        }
    dense_episode_ids = np.asarray(dense_expected["episode_id"], dtype=np.int64)
    dense_episode_id_set = {int(value) for value in dense_episode_ids}

    result_rows: list[dict[str, Any]] = []
    reconstruction_tensors: dict[int, dict[str, np.ndarray]] = {}
    compact_hashes = []
    for split in SPLITS:
        compact_path = exact_root / f"{split}_episodes_compact.npz"
        compact = load_compact(exact_root, split)
        compact_hashes.append(
            {"split": split, "path": str(compact_path), "sha256": sha256_file(compact_path)}
        )
        split_table = table.loc[table["split"].astype(str).eq(split)].copy()
        if len(split_table) != len(compact["mu_prev"]):
            raise RuntimeError(
                f"Compact/table length mismatch for {split}: "
                f"{len(compact['mu_prev'])} versus {len(split_table)}"
            )
        logger.info("Reconstruct split=%s rows=%d", split, len(split_table))
        for compact_index, (_, source_row) in enumerate(split_table.iterrows()):
            episode_id = int(source_row["episode_id"])
            graph_old = restore_graph(
                compact["old_diag"][compact_index],
                compact["old_edges"][compact_index],
                edge_target,
                edge_source,
                n_nodes,
            )
            graph_true = restore_graph(
                compact["true_diag"][compact_index],
                compact["true_edges"][compact_index],
                edge_target,
                edge_source,
                n_nodes,
            )
            l_prev = normalized_laplacian(graph_old)
            l_current = normalized_laplacian(graph_true)
            defect = l_current - l_prev  # stable METR-LA identity transport
            mu_prev = np.asarray(compact["mu_prev"][compact_index], dtype=np.float64)
            mu_transport = np.asarray(
                compact["mu_transport"][compact_index], dtype=np.float64
            )
            mu_star = np.asarray(compact["mu_star"][compact_index], dtype=np.float64)
            omega = defect @ mu_prev
            z = nu * l_current.T @ omega
            h_diag = np.asarray(compact["h_diag"][compact_index], dtype=np.float64)
            gradient = h_diag * (mu_transport - mu_star)
            b = gradient - z
            prediction_head = np.asarray(
                compact["prediction_head"][compact_index], dtype=np.float64
            )
            future_target = np.asarray(
                compact["future_target_residual"][compact_index], dtype=np.float64
            )
            horizon = horizon_quantities(
                graph_true,
                prediction_head,
                mu_transport,
                mu_star,
                future_target,
            )
            gradient_norm = float(np.linalg.norm(gradient))
            m_exact = float(h_diag.min())
            big_m = float(h_diag.max())
            displacement = float(np.linalg.norm(mu_star - mu_transport))
            stored_omega = np.asarray(
                compact["omega_prior"][compact_index], dtype=np.float64
            )
            stored_z = np.asarray(compact["z_true"][compact_index], dtype=np.float64)
            stored_b = np.asarray(compact["b_true"][compact_index], dtype=np.float64)
            if episode_id in dense_episode_id_set:
                reconstruction_tensors[episode_id] = {
                    "L_prev": l_prev,
                    "L_current": l_current,
                    "D": defect,
                }
            result_rows.append(
                {
                    **source_row.to_dict(),
                    "compact_index": compact_index,
                    "nu": nu,
                    "m_exact_reconstructed": m_exact,
                    "M_exact_reconstructed": big_m,
                    "omega_norm_reconstructed": float(np.linalg.norm(omega)),
                    "z_norm_reconstructed": float(np.linalg.norm(z)),
                    "b_norm_reconstructed": float(np.linalg.norm(b)),
                    "gradient_norm_reconstructed": gradient_norm,
                    "posterior_displacement_reconstructed": displacement,
                    "posterior_lower_reconstructed": gradient_norm / big_m,
                    "posterior_upper_reconstructed": gradient_norm / m_exact,
                    "source_omega_norm_error": abs(
                        float(source_row["evidence_defect_norm"])
                        - float(np.linalg.norm(omega))
                    ),
                    "source_z_norm_error": abs(
                        float(source_row["z_norm"]) - float(np.linalg.norm(z))
                    ),
                    "source_b_norm_error": abs(
                        float(source_row["b_norm"]) - float(np.linalg.norm(b))
                    ),
                    "source_gradient_norm_error": abs(
                        float(source_row["gradient_norm"]) - gradient_norm
                    ),
                    "source_displacement_error": abs(
                        float(source_row["posterior_displacement"]) - displacement
                    ),
                    "omega_vector_error": float(np.linalg.norm(omega - stored_omega)),
                    "z_vector_error": float(np.linalg.norm(z - stored_z)),
                    "b_vector_error": float(np.linalg.norm(b - stored_b)),
                    "mu_transport_identity_error": float(
                        np.linalg.norm(mu_transport - mu_prev)
                    ),
                    "head_unit_norm_error": abs(float(np.linalg.norm(prediction_head)) - 1.0),
                    **horizon,
                }
            )

    contract = pd.DataFrame(result_rows).sort_values("episode_id").reset_index(drop=True)
    missing_dense = dense_episode_id_set - set(reconstruction_tensors)
    if missing_dense:
        raise RuntimeError(
            "Dense-audit episode IDs are absent from the compact contract: "
            f"{sorted(missing_dense)}"
        )
    dense_rows = []
    for dense_index, episode_id in enumerate(dense_episode_ids):
        reconstructed = reconstruction_tensors[int(episode_id)]
        dense_rows.append(
            {
                "episode_id": int(episode_id),
                "L_prev_error": float(
                    np.linalg.norm(
                        reconstructed["L_prev"]
                        - np.asarray(
                            dense_expected["L_prev_full"][dense_index],
                            dtype=np.float64,
                        )
                    )
                ),
                "L_current_error": float(
                    np.linalg.norm(
                        reconstructed["L_current"]
                        - np.asarray(
                            dense_expected["L_curr_full"][dense_index],
                            dtype=np.float64,
                        )
                    )
                ),
                "D_error": float(
                    np.linalg.norm(
                        reconstructed["D"]
                        - np.asarray(
                            dense_expected["D_full"][dense_index],
                            dtype=np.float64,
                        )
                    )
                ),
                "P_identity_error": float(
                    np.linalg.norm(
                        np.asarray(
                            dense_expected["P_true_full"][dense_index],
                            dtype=np.float64,
                        )
                        - np.eye(n_nodes)
                    )
                ),
                "Pi_identity_error": float(
                    np.linalg.norm(
                        np.asarray(
                            dense_expected["Pi_full"][dense_index],
                            dtype=np.float64,
                        )
                        - np.eye(n_nodes)
                    )
                ),
            }
        )
    dense_audit = pd.DataFrame(dense_rows)

    max_numeric_z_error = float(contract["z_vector_error"].max())
    epsilon_z_numeric = max_numeric_z_error + 1e-8
    inner_train = contract.loc[contract["split"].eq("inner_train")].copy()
    validation = contract.loc[contract["split"].eq("validation")].copy()
    calibration = contract.loc[contract["split"].eq("calibration")].copy()
    b_dev_upper = float(inner_train["b_norm_reconstructed"].max())
    b_final_upper, bootstrap = block_bootstrap_max_upper(
        calibration,
        "b_norm_reconstructed",
        args.bootstrap_replicates,
        rng,
    )
    bootstrap.to_csv(temporary / "calibration_b_block_bootstrap.csv", index=False)

    contract["certificate_oracle_horizon"] = (
        contract["rollout_lipschitz"]
        * contract["gradient_norm_reconstructed"]
        / contract["m_exact_reconstructed"]
    )
    contract["certificate_structural_horizon"] = (
        contract["rollout_lipschitz"]
        * contract["z_norm_reconstructed"]
        / configured_m_lower
    )
    contract["certificate_routecert_development"] = (
        contract["rollout_lipschitz"]
        * (b_dev_upper + contract["z_norm_reconstructed"] + epsilon_z_numeric)
        / configured_m_lower
    )
    contract["certificate_routecert_frozen_calibration"] = (
        contract["rollout_lipschitz"]
        * (b_final_upper + contract["z_norm_reconstructed"] + epsilon_z_numeric)
        / configured_m_lower
    )
    contract["total_risk_upper_oracle_reference_development"] = np.minimum(
        1.0,
        contract["horizon_reference_risk"]
        + contract["certificate_routecert_development"],
    )
    contract["oracle_horizon_bound_pass"] = (
        contract["horizon_loss_displacement"]
        <= contract["certificate_oracle_horizon"] + NUMERIC_TOLERANCE
    )
    contract["development_routecert_bound_pass"] = (
        contract["horizon_loss_displacement"]
        <= contract["certificate_routecert_development"] + NUMERIC_TOLERANCE
    )

    # Refresh the split views after adding every certificate column.  The
    # earlier copies are intentionally used only to calibrate B; pandas copies
    # do not inherit columns subsequently added to ``contract``.
    validation = contract.loc[contract["split"].eq("validation")].copy()

    validation_rows = []
    validation_scores = {
        "confidence": 1.0 - validation["confidence_ensemble"].to_numpy(dtype=np.float64),
        "raw_graph_drift": validation["raw_graph_drift"].to_numpy(dtype=np.float64),
        "omega": validation["omega_norm_reconstructed"].to_numpy(dtype=np.float64),
        "z": validation["z_norm_reconstructed"].to_numpy(dtype=np.float64),
        "oracle_horizon_certificate": validation[
            "certificate_oracle_horizon"
        ].to_numpy(dtype=np.float64),
        "development_routecert": validation[
            "certificate_routecert_development"
        ].to_numpy(dtype=np.float64),
    }
    validation_target = validation["horizon_loss_displacement"].to_numpy(dtype=np.float64)
    for score_name, score in validation_scores.items():
        validation_rows.append(
            {
                "score": score_name,
                "target": "horizon_loss_displacement",
                "status": "development_validation_only",
                **selective_metrics(validation_target, score),
            }
        )
    validation_metrics = pd.DataFrame(validation_rows)
    validation_metrics.to_csv(
        temporary / "validation_displacement_selective_metrics.csv", index=False
    )

    contract.to_csv(temporary / "traffic_routecert_v4_episode_contract.csv", index=False)
    dense_audit.to_csv(temporary / "dense_reconstruction_audit.csv", index=False)
    pd.DataFrame(compact_hashes).to_csv(temporary / "compact_source_sha256.csv", index=False)

    reconstruction_checks = {
        "omega_vector_error_max": float(contract["omega_vector_error"].max()),
        "z_vector_error_max": float(contract["z_vector_error"].max()),
        "b_vector_error_max": float(contract["b_vector_error"].max()),
        "mu_transport_identity_error_max": float(
            contract["mu_transport_identity_error"].max()
        ),
        "head_unit_norm_error_max": float(contract["head_unit_norm_error"].max()),
        "source_omega_norm_error_max": float(
            contract["source_omega_norm_error"].max()
        ),
        "source_z_norm_error_max": float(contract["source_z_norm_error"].max()),
        "source_b_norm_error_max": float(contract["source_b_norm_error"].max()),
        "source_gradient_norm_error_max": float(
            contract["source_gradient_norm_error"].max()
        ),
        "source_displacement_error_max": float(
            contract["source_displacement_error"].max()
        ),
        "dense_L_prev_error_max": float(dense_audit["L_prev_error"].max()),
        "dense_L_current_error_max": float(dense_audit["L_current_error"].max()),
        "dense_D_error_max": float(dense_audit["D_error"].max()),
        "dense_P_identity_error_max": float(dense_audit["P_identity_error"].max()),
        "dense_Pi_identity_error_max": float(dense_audit["Pi_identity_error"].max()),
    }
    hard_checks = {
        "all_omega_reconstructed": reconstruction_checks["omega_vector_error_max"]
        <= NUMERIC_TOLERANCE,
        "all_z_reconstructed": reconstruction_checks["z_vector_error_max"]
        <= NUMERIC_TOLERANCE,
        "all_b_reconstructed": reconstruction_checks["b_vector_error_max"]
        <= NUMERIC_TOLERANCE,
        "table_compact_row_alignment_verified": max(
            reconstruction_checks["source_omega_norm_error_max"],
            reconstruction_checks["source_z_norm_error_max"],
            reconstruction_checks["source_b_norm_error_max"],
            reconstruction_checks["source_gradient_norm_error_max"],
            reconstruction_checks["source_displacement_error_max"],
        )
        <= NUMERIC_TOLERANCE,
        "identity_transport_verified": reconstruction_checks[
            "mu_transport_identity_error_max"
        ]
        <= NUMERIC_TOLERANCE,
        "prediction_head_unit_norm_verified": reconstruction_checks[
            "head_unit_norm_error_max"
        ]
        <= NUMERIC_TOLERANCE,
        "configured_curvature_lower_bound_valid": bool(
            (contract["m_exact_reconstructed"] + NUMERIC_TOLERANCE >= configured_m_lower).all()
        ),
        "all_dense_L_prev_reconstructed": reconstruction_checks[
            "dense_L_prev_error_max"
        ]
        <= NUMERIC_TOLERANCE,
        "all_dense_L_current_reconstructed": reconstruction_checks[
            "dense_L_current_error_max"
        ]
        <= NUMERIC_TOLERANCE,
        "all_dense_D_reconstructed": reconstruction_checks["dense_D_error_max"]
        <= NUMERIC_TOLERANCE,
        "P_identity_verified": reconstruction_checks["dense_P_identity_error_max"]
        <= NUMERIC_TOLERANCE,
        "Pi_identity_verified": reconstruction_checks["dense_Pi_identity_error_max"]
        <= NUMERIC_TOLERANCE,
        "oracle_horizon_bound_zero_violations": bool(
            contract["oracle_horizon_bound_pass"].all()
        ),
    }
    passed = bool(all(hard_checks.values()))
    calibration_constants = {
        "nu": nu,
        "Pi": f"identity_{n_nodes}",
        "m_lower_configured": configured_m_lower,
        "epsilon_z_numeric_conditional": epsilon_z_numeric,
        "B_development_inner_train_max": b_dev_upper,
        "B_frozen_calibration_block_bootstrap_max_upper": b_final_upper,
        "B_bootstrap_replicates": args.bootstrap_replicates,
        "loss": "mean clipped absolute scalar-head horizon loss",
        "loss_lipschitz": 1.0,
        "rollout_lipschitz": "episode-specific exact mean ||w^T G^k||_2",
        "statistical_graph_state_error_budget": "not yet available",
        "certificate_status": (
            "Conditional on the frozen semi-real graph/state contract. Numeric "
            "reconstruction error is budgeted; statistical graph/state estimation "
            "error remains pending."
        ),
    }
    write_json(temporary / "calibration_constants.json", calibration_constants)
    summary = {
        "created_utc": utc_now(),
        "source": str(exact_root),
        "evidence_status": (
            "Development pilot contract; not a fresh lockbox and not a natural "
            "traffic performance claim."
        ),
        "episodes": int(len(contract)),
        "split_counts": {
            str(key): int(value) for key, value in contract["split"].value_counts().items()
        },
        "reconstruction_checks": reconstruction_checks,
        "hard_checks": hard_checks,
        "passed": passed,
        "oracle_horizon_bound_violations": int(
            (~contract["oracle_horizon_bound_pass"].astype(bool)).sum()
        ),
        "development_routecert_bound_violations_all_splits": int(
            (~contract["development_routecert_bound_pass"].astype(bool)).sum()
        ),
        "calibration_constants": calibration_constants,
        "validation_displacement_selective_metrics": validation_rows,
        "next_gate": (
            "After this pilot passes, regenerate a larger frozen pre-lockbox exact-v2 "
            "contract with script 119. Freeze all constants on calibration, then open "
            "a genuinely untouched traffic time range once."
        ),
        "original_summary_sha256": sha256_file(summary_path),
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            "numeric_tolerance": NUMERIC_TOLERANCE,
            "validation_coverages": list(VALIDATION_COVERAGES),
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "protected_tokens": list(PROTECTED_TOKENS),
        },
    )
    status_lines = [
        "# Traffic ROUTECERT V4 compact-contract reconstruction",
        "",
        f"Frozen at: {summary['created_utc']}",
        "",
        f"Decision: **{'PASS' if passed else 'FAIL'}**",
        "",
        f"- Source episodes: {len(contract)}",
        f"- Dense audit episodes: {len(dense_audit)}",
        f"- Maximum omega reconstruction error: {reconstruction_checks['omega_vector_error_max']:.12g}",
        f"- Maximum z reconstruction error: {reconstruction_checks['z_vector_error_max']:.12g}",
        f"- Maximum dense L_prev error: {reconstruction_checks['dense_L_prev_error_max']:.12g}",
        f"- Maximum dense L_current error: {reconstruction_checks['dense_L_current_error_max']:.12g}",
        f"- Oracle horizon-bound violations: {summary['oracle_horizon_bound_violations']}",
        "",
        "This is a development pilot and conditional semi-real certificate. No test, ",
        "outer, untouched, confirmatory, or lockbox performance asset was read. ",
        "Statistical graph/state estimation error is not yet budgeted.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    source_rows = []
    for label, path in (
        ("manifest", manifest_path),
        ("summary", summary_path),
        ("episode_table", table_path),
        ("graph_contract", graph_path),
        ("dense_audit", audit_path),
    ):
        source_rows.append(
            {"label": label, "path": str(path), "sha256": sha256_file(path)}
        )
    pd.DataFrame(source_rows).to_csv(temporary / "source_sha256.csv", index=False)
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    output_manifest = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            output_manifest.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(output_manifest).to_csv(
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
