from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
HELPER = ROOT / "implementation" / "139_build_traffic_routecert_v4_contract.py"
DEFAULT_EXACT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_prelockbox_v4_n1440"
)
DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_task_quotient_routecert_v1"
)
EPS = 1e-12
SAFE_SPLITS = ("inner_train", "validation", "calibration")
PROTECTED = ("test", "outer", "untouched", "heldout", "confirmatory")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Development/pre-lockbox traffic task-conditioned quotient "
            "ROUTECERT diagnostic. No generated or opened lockbox row is read."
        )
    )
    parser.add_argument("--exact-root", type=Path, default=DEFAULT_EXACT)
    parser.add_argument("--v4-helper", type=Path, default=HELPER)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--background-ranks", default="0,1,2,4,8")
    parser.add_argument("--inner-validation-fraction", type=float, default=0.20)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected(path: Path, label: str) -> None:
    lowered = str(path).lower()
    for token in PROTECTED:
        if token in lowered:
            raise RuntimeError(f"Refusing protected {label} ({token}): {path}")
    # "prelockbox" is a development protocol marker, not a lockbox read.
    scrubbed = lowered.replace("prelockbox", "preboundary")
    if "lockbox" in scrubbed:
        raise RuntimeError(f"Refusing protected {label} (lockbox): {path}")


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_ranks(value: str) -> list[int]:
    ranks = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not ranks or min(ranks) < 0:
        raise ValueError(f"Invalid background ranks: {value}")
    return ranks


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


def configure_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("traffic_task_quotient_routecert")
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


def q_apply(vector: np.ndarray, basis: np.ndarray) -> np.ndarray:
    if basis.shape[1] == 0:
        return vector.copy()
    return vector - basis @ (basis.T @ vector)


def background_basis(mean_operator: np.ndarray, rank: int) -> np.ndarray:
    if rank == 0:
        return np.zeros((mean_operator.shape[0], 0), dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(
        0.5 * (mean_operator + mean_operator.T)
    )
    order = np.argsort(eigenvalues)
    return eigenvectors[:, order[:rank]]


def quotient_episode(
    l_prev: np.ndarray,
    l_current: np.ndarray,
    mu_prev: np.ndarray,
    b_true: np.ndarray,
    prediction_head: np.ndarray,
    basis: np.ndarray,
    nu: float,
) -> dict[str, float]:
    background_mu = (
        basis @ (basis.T @ mu_prev)
        if basis.shape[1]
        else np.zeros_like(mu_prev)
    )
    residual_mu = q_apply(mu_prev, basis)

    def lq(operator: np.ndarray, vector: np.ndarray) -> np.ndarray:
        return q_apply(operator @ q_apply(vector, basis), basis)

    omega_q = lq(l_current, residual_mu) - lq(l_prev, residual_mu)
    z_q = nu * q_apply(l_current.T @ q_apply(omega_q, basis), basis)
    state_leakage = q_apply((l_current - l_prev) @ background_mu, basis)
    projected_full = q_apply((l_current - l_prev) @ mu_prev, basis)
    identity_error = float(
        np.linalg.norm(projected_full - omega_q - state_leakage)
    )
    b_q = q_apply(b_true, basis)
    head_q = q_apply(prediction_head, basis)
    head_norm = float(np.linalg.norm(head_q))
    task_z = float(abs(np.dot(head_q, z_q)) / max(head_norm, EPS))
    z_norm = float(np.linalg.norm(z_q))
    return {
        "quotient_omega_norm": float(np.linalg.norm(omega_q)),
        "quotient_z_norm": z_norm,
        "background_state_leakage_norm": float(np.linalg.norm(state_leakage)),
        "quotient_b_norm": float(np.linalg.norm(b_q)),
        "task_projected_z_abs": task_z,
        "task_visibility_ratio": task_z / max(z_norm, EPS),
        "quotient_identity_error": identity_error,
    }


def selective_metrics(target: np.ndarray, score: np.ndarray) -> dict[str, float]:
    target = np.asarray(target, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    order = np.lexsort((np.arange(len(score)), score))
    ordered = target[order]
    curve = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)

    def risk_at(coverage: float) -> float:
        count = max(1, int(math.ceil(coverage * len(ordered))))
        return float(curve[count - 1])

    target_rank = pd.Series(target).rank(method="average").to_numpy(dtype=np.float64)
    score_rank = pd.Series(score).rank(method="average").to_numpy(dtype=np.float64)
    correlation = (
        float(np.corrcoef(target_rank, score_rank)[0, 1])
        if np.std(target_rank) > EPS and np.std(score_rank) > EPS
        else float("nan")
    )
    return {
        "spearman": correlation,
        "aurc": float(np.mean(curve)),
        "risk_at_20": risk_at(0.20),
        "risk_at_50": risk_at(0.50),
        "risk_at_80": risk_at(0.80),
    }


def main() -> None:
    args = parse_args()
    exact_root = resolve(args.exact_root)
    helper_path = resolve(args.v4_helper)
    out_dir = resolve(args.out_dir)
    for label, path in (
        ("exact root", exact_root),
        ("helper", helper_path),
        ("output", out_dir),
    ):
        refuse_protected(path, label)
    required = [
        exact_root / "manifest.json",
        exact_root / "episode_certificate_table.csv",
        exact_root / "graph_contract.npz",
    ] + [exact_root / f"{split}_episodes_compact.npz" for split in SAFE_SPLITS]
    for path in required + [helper_path]:
        if not path.exists():
            raise FileNotFoundError(path)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_dir}; use --overwrite")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(temporary / "audit.log")
    helper = import_module(helper_path, "traffic_routecert_v4_helper_for_q")
    manifest = json.loads((exact_root / "manifest.json").read_text(encoding="utf-8"))
    table = pd.read_csv(exact_root / "episode_certificate_table.csv")
    table = table.loc[table["split"].isin(SAFE_SPLITS)].copy()
    if table["split"].astype(str).str.contains("lockbox|test", case=False).any():
        raise RuntimeError("Protected split row survived traffic filter")
    with np.load(exact_root / "graph_contract.npz", allow_pickle=False) as archive:
        edge_target = np.asarray(archive["edge_target"], dtype=np.int64)
        edge_source = np.asarray(archive["edge_source"], dtype=np.int64)
    n_nodes = int(manifest["n_nodes"])
    nu = float(manifest["config"]["structural_gradient_scale"])
    ranks = parse_ranks(args.background_ranks)
    if max(ranks) >= n_nodes:
        raise ValueError("Background rank must be smaller than n_nodes")
    logger.info(
        "Read traffic pre-lockbox development splits only: rows=%d ranks=%s",
        len(table),
        ranks,
    )
    reconstructed: list[dict[str, Any]] = []
    inner_l_sum = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    inner_l_count = 0
    for split in SAFE_SPLITS:
        compact = helper.load_compact(exact_root, split)
        split_table = table.loc[table["split"].eq(split)].copy()
        if len(split_table) != len(compact["mu_prev"]):
            raise RuntimeError(f"Compact/table mismatch for {split}")
        for compact_index, (_, source_row) in enumerate(split_table.iterrows()):
            graph_old = helper.restore_graph(
                compact["old_diag"][compact_index],
                compact["old_edges"][compact_index],
                edge_target,
                edge_source,
                n_nodes,
            )
            graph_true = helper.restore_graph(
                compact["true_diag"][compact_index],
                compact["true_edges"][compact_index],
                edge_target,
                edge_source,
                n_nodes,
            )
            l_prev = helper.normalized_laplacian(graph_old)
            l_current = helper.normalized_laplacian(graph_true)
            if split == "inner_train":
                inner_l_sum += l_current
                inner_l_count += 1
            mu_prev = np.asarray(compact["mu_prev"][compact_index], dtype=np.float64)
            mu_transport = np.asarray(
                compact["mu_transport"][compact_index], dtype=np.float64
            )
            mu_star = np.asarray(compact["mu_star"][compact_index], dtype=np.float64)
            h_diag = np.asarray(compact["h_diag"][compact_index], dtype=np.float64)
            full_z = nu * l_current.T @ ((l_current - l_prev) @ mu_prev)
            gradient = h_diag * (mu_transport - mu_star)
            b_true = gradient - full_z
            prediction_head = np.asarray(
                compact["prediction_head"][compact_index], dtype=np.float64
            )
            future_target = np.asarray(
                compact["future_target_residual"][compact_index], dtype=np.float64
            )
            horizon = helper.horizon_quantities(
                graph_true,
                prediction_head,
                mu_transport,
                mu_star,
                future_target,
            )
            reconstructed.append(
                {
                    **source_row.to_dict(),
                    "compact_index": compact_index,
                    "l_prev": l_prev,
                    "l_current": l_current,
                    "mu_prev": mu_prev,
                    "b_true": b_true,
                    "prediction_head": prediction_head,
                    "horizon_loss_displacement_recomputed": horizon[
                        "horizon_loss_displacement"
                    ],
                    "rollout_lipschitz_recomputed": horizon["rollout_lipschitz"],
                }
            )
    if inner_l_count == 0:
        raise RuntimeError("No inner_train operator for background basis")
    mean_operator = inner_l_sum / inner_l_count
    basis_by_rank = {rank: background_basis(mean_operator, rank) for rank in ranks}
    scalar_rows: list[dict[str, Any]] = []
    for item in reconstructed:
        for rank, basis in basis_by_rank.items():
            features = quotient_episode(
                item["l_prev"],
                item["l_current"],
                item["mu_prev"],
                item["b_true"],
                item["prediction_head"],
                basis,
                nu,
            )
            scalar_rows.append(
                {
                    **{
                        key: value
                        for key, value in item.items()
                        if key
                        not in {
                            "l_prev",
                            "l_current",
                            "mu_prev",
                            "b_true",
                            "prediction_head",
                        }
                    },
                    "background_rank": rank,
                    **features,
                    "task_quotient_score": (
                        item["rollout_lipschitz_recomputed"]
                        * (
                            features["quotient_b_norm"]
                            + features["task_projected_z_abs"]
                            + features["background_state_leakage_norm"]
                        )
                    ),
                    "norm_quotient_score": (
                        item["rollout_lipschitz_recomputed"]
                        * (
                            features["quotient_b_norm"]
                            + features["quotient_z_norm"]
                            + features["background_state_leakage_norm"]
                        )
                    ),
                }
            )
    scalar = pd.DataFrame(scalar_rows)
    inner_ids = (
        table.loc[table["split"].eq("inner_train")]
        .sort_values("episode_id")["episode_id"]
        .to_numpy()
    )
    cut = max(
        1,
        min(
            len(inner_ids) - 1,
            int(math.floor((1.0 - args.inner_validation_fraction) * len(inner_ids))),
        ),
    )
    selection_ids = set(int(value) for value in inner_ids[cut:])
    selection_rows: list[dict[str, Any]] = []
    target = "horizon_loss_displacement_recomputed"
    for rank in ranks:
        subset = scalar.loc[
            scalar["background_rank"].eq(rank)
            & scalar["episode_id"].isin(selection_ids)
        ]
        for score in ("task_quotient_score", "norm_quotient_score"):
            metrics = selective_metrics(subset[target].to_numpy(), subset[score].to_numpy())
            selection_rows.append(
                {
                    "background_rank": rank,
                    "score": score,
                    "rows": int(len(subset)),
                    **metrics,
                }
            )
    selection = pd.DataFrame(selection_rows)
    selected = selection.sort_values(
        ["aurc", "risk_at_50", "background_rank", "score"],
        kind="mergesort",
    ).iloc[0]
    selected_rank = int(selected["background_rank"])
    selected_score = str(selected["score"])
    validation = scalar.loc[
        scalar["split"].eq("validation")
        & scalar["background_rank"].isin([0, selected_rank])
    ].copy()
    validation_rows = []
    score_specs = [
        ("confidence", None),
        ("raw_graph_drift", None),
        ("rank0_task_score", (0, "task_quotient_score")),
        ("selected_task_quotient", (selected_rank, selected_score)),
    ]
    for label, spec in score_specs:
        if label == "confidence":
            subset = validation.loc[validation["background_rank"].eq(0)].copy()
            score_values = 1.0 - subset["confidence_ensemble"].to_numpy(dtype=np.float64)
        elif label == "raw_graph_drift":
            subset = validation.loc[validation["background_rank"].eq(0)].copy()
            score_values = subset["raw_graph_drift"].to_numpy(dtype=np.float64)
        else:
            assert spec is not None
            rank, column = spec
            subset = validation.loc[validation["background_rank"].eq(rank)].copy()
            score_values = subset[column].to_numpy(dtype=np.float64)
        metrics = selective_metrics(subset[target].to_numpy(), score_values)
        validation_rows.append(
            {
                "score": label,
                "background_rank": 0 if spec is None else spec[0],
                "score_column": label if spec is None else spec[1],
                "rows": int(len(subset)),
                **metrics,
            }
        )
    validation_metrics = pd.DataFrame(validation_rows)
    lookup = validation_metrics.set_index("score")
    selected_metrics = lookup.loc["selected_task_quotient"]
    rank0_metrics = lookup.loc["rank0_task_score"]
    quotient_improves_rank0 = bool(
        selected_metrics["aurc"] < rank0_metrics["aurc"]
        and selected_metrics["risk_at_50"] <= rank0_metrics["risk_at_50"]
    )
    hard_checks = {
        "only_inner_validation_calibration_splits_read": True,
        "no_generated_or_opened_lockbox_read": True,
        "background_basis_fit_inner_train_only": True,
        "background_rank_selected_inner_train_tail_only": True,
        "all_quotient_identities_within_tolerance": bool(
            scalar["quotient_identity_error"].max() <= 1e-7
        ),
        "all_metrics_finite": bool(
            np.isfinite(
                validation_metrics.select_dtypes(include=[np.number]).to_numpy()
            ).all()
        ),
    }
    if all(hard_checks.values()) and quotient_improves_rank0:
        decision = "GO_TRAFFIC_TASK_QUOTIENT_DEVELOPMENT_ONLY"
    elif all(hard_checks.values()):
        decision = "BOUNDARY_TRAFFIC_QUOTIENT_NOT_BETTER_THAN_RANK0"
    else:
        decision = "BLOCKED_TRAFFIC_TASK_QUOTIENT_HARD_CHECK"
    scalar.to_csv(temporary / "episode_task_quotient_contract.csv", index=False)
    selection.to_csv(temporary / "inner_train_rank_selection.csv", index=False)
    validation_metrics.to_csv(temporary / "validation_selective_metrics.csv", index=False)
    np.savez_compressed(
        temporary / "frozen_background_bases.npz",
        **{f"rank_{rank}": basis for rank, basis in basis_by_rank.items()},
    )
    summary = {
        "created_utc": utc_now(),
        "scope": (
            "METR-LA-grounded semi-real pre-lockbox development splits only; "
            "no generated or opened lockbox episode was read."
        ),
        "decision": decision,
        "source_rows": int(len(table)),
        "selected_background_rank": selected_rank,
        "selected_score": selected_score,
        "selected_on": "chronological tail of inner_train only",
        "quotient_improves_rank0_on_validation": quotient_improves_rank0,
        "hard_checks": hard_checks,
        "maximum_quotient_identity_error": float(
            scalar["quotient_identity_error"].max()
        ),
        "validation_metrics": validation_rows,
        "claim_boundary": (
            "Development-only quotient/task adaptation. It neither changes nor "
            "reinterprets the already sealed traffic lockbox."
        ),
    }
    write_json(temporary / "summary.json", summary)
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(
            [
                "# Traffic task-conditioned quotient ROUTECERT v1",
                "",
                f"Created at: {summary['created_utc']}",
                "",
                f"Decision: **{decision}**",
                f"Selected background rank: {selected_rank}",
                f"Selected score: `{selected_score}`",
                "",
                "No generated or opened lockbox episode was read.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    source_rows = [
        {"file": str(path), "sha256": sha256_file(path)} for path in required + [helper_path]
    ]
    pd.DataFrame(source_rows).to_csv(temporary / "source_sha256.csv", index=False)
    output_rows = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            output_rows.append(
                {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    pd.DataFrame(output_rows).to_csv(temporary / "output_sha256.csv", index=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
