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
DEFAULT_CONTRACT = ROOT / "results" / "eeg_mechanism_aligned_contract_v1"
DEFAULT_ADAPTER = ROOT / "results" / "eeg_convex_routecert_adapter_v1"
DEFAULT_OUT = ROOT / "results" / "eeg_task_quotient_routecert_v1"
EPS = 1e-12
PROTECTED = ("test", "lockbox", "heldout", "held_out", "final_test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Development-only EEG background-quotient and task-visibility "
            "ROUTECERT diagnostic. It never reads the opened EEG test replay."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--adapter-root", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--background-ranks", default="0,1,2,3,4")
    parser.add_argument("--alpha-grid", default="0.01,0.1,1,10,100,1000")
    parser.add_argument("--inner-validation-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected(path: Path, label: str) -> None:
    normalized = str(path).lower()
    if any(token in normalized for token in PROTECTED):
        raise RuntimeError(f"Refusing protected {label}: {path}")


def parse_int_grid(value: str) -> list[int]:
    result = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not result or min(result) < 0:
        raise ValueError(f"Invalid integer grid: {value}")
    return result


def parse_float_grid(value: str) -> list[float]:
    result = sorted(
        {float(item.strip()) for item in value.split(",") if item.strip()}
    )
    if not result or min(result) < 0.0:
        raise ValueError(f"Invalid float grid: {value}")
    return result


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
    logger = logging.getLogger("eeg_task_quotient_routecert")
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


def spectral_background_basis(states: np.ndarray, rank: int) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    nodes = states.shape[1]
    if rank == 0:
        return np.zeros((nodes, 0), dtype=np.float64)
    observations = np.transpose(states, (0, 2, 1)).reshape(-1, nodes)
    second_moment = observations.T @ observations / max(len(observations), 1)
    eigenvalues, eigenvectors = np.linalg.eigh(
        0.5 * (second_moment + second_moment.T)
    )
    return eigenvectors[:, -rank:]


def quotient_features(
    indices: np.ndarray,
    tensors: dict[str, np.ndarray],
    basis: np.ndarray,
    nu: float,
) -> pd.DataFrame:
    nodes = tensors["M_prev"].shape[1]
    background = basis @ basis.T
    q = np.eye(nodes, dtype=np.float64) - background
    rows: list[dict[str, float | int]] = []
    maximum_identity_error = 0.0
    for tensor_index in indices:
        m_prev = tensors["M_prev"][tensor_index]
        u_current = tensors["U_current_reset"][tensor_index]
        retrieve_current = tensors["M_retrieve_current"][tensor_index]
        l_prev = tensors["L_prev"][tensor_index]
        l_current = tensors["L_current"][tensor_index]
        defect = l_current - l_prev
        q_m = q @ m_prev
        l_prev_q = q @ l_prev @ q
        l_current_q = q @ l_current @ q
        omega_q = (l_current_q - l_prev_q) @ q_m
        z_q = nu * l_current_q.T @ omega_q
        projected_full_omega = q @ defect @ m_prev
        state_background_leakage = q @ defect @ background @ m_prev
        reconstructed = omega_q + state_background_leakage
        identity_error = float(np.linalg.norm(projected_full_omega - reconstructed))
        maximum_identity_error = max(maximum_identity_error, identity_error)
        b_q = q @ (m_prev - u_current)
        hidden_update = q @ (retrieve_current - m_prev)
        hidden_norm = float(np.linalg.norm(hidden_update))
        z_norm = float(np.linalg.norm(z_q))
        task_projection = float(
            abs(np.vdot(z_q.reshape(-1), hidden_update.reshape(-1)))
            / max(hidden_norm, EPS)
        )
        task_visibility = task_projection / max(z_norm, EPS)
        rows.append(
            {
                "tensor_index": int(tensor_index),
                "quotient_omega_norm": float(np.linalg.norm(omega_q)),
                "quotient_z_norm": z_norm,
                "background_state_leakage_norm": float(
                    np.linalg.norm(state_background_leakage)
                ),
                "projected_full_omega_norm": float(
                    np.linalg.norm(projected_full_omega)
                ),
                "quotient_b_norm": float(np.linalg.norm(b_q)),
                "task_projected_z_norm": task_projection,
                "task_visibility_ratio": task_visibility,
                "hidden_update_norm_quotient": hidden_norm,
                "quotient_identity_error": identity_error,
            }
        )
    frame = pd.DataFrame(rows)
    frame.attrs["maximum_identity_error"] = maximum_identity_error
    return frame


def recording_weights(frame: pd.DataFrame) -> np.ndarray:
    keys = frame["patient"].astype(str) + "|" + frame["recording"].astype(str)
    counts = keys.map(keys.value_counts()).to_numpy(dtype=np.float64)
    weights = 1.0 / np.maximum(counts, 1.0)
    return weights / max(float(weights.mean()), EPS)


def fit_ridge(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    mean = np.average(x, axis=0, weights=weights)
    centered = x - mean
    scale = np.sqrt(np.average(np.square(centered), axis=0, weights=weights))
    scale = np.maximum(scale, 1e-8)
    standardized = centered / scale
    y_mean = float(np.average(y, weights=weights))
    root_weight = np.sqrt(weights)
    x_weighted = standardized * root_weight[:, None]
    y_weighted = (y - y_mean) * root_weight
    gram = x_weighted.T @ x_weighted + alpha * np.eye(x.shape[1])
    coefficient = np.linalg.pinv(gram, rcond=1e-12) @ (
        x_weighted.T @ y_weighted
    )
    return {
        "mean": mean,
        "scale": scale,
        "coefficient": coefficient,
        "intercept": y_mean,
        "alpha": float(alpha),
    }


def predict_ridge(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    standardized = (
        np.asarray(x, dtype=np.float64) - np.asarray(model["mean"])
    ) / np.asarray(model["scale"])
    return float(model["intercept"]) + standardized @ np.asarray(
        model["coefficient"]
    )


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x_rank = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    y_rank = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    if np.std(x_rank) <= EPS or np.std(y_rank) <= EPS:
        return float("nan")
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def selective_metrics(target: np.ndarray, score: np.ndarray) -> dict[str, float]:
    target = np.asarray(target, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    order = np.lexsort((np.arange(len(score)), score))
    ordered = target[order]
    curve = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)

    def risk_at(coverage: float) -> float:
        count = max(1, int(math.ceil(coverage * len(ordered))))
        return float(curve[count - 1])

    return {
        "mse": float(np.mean(np.square(score - target))),
        "spearman": spearman(score, target),
        "aurc": float(np.mean(curve)),
        "risk_at_20": risk_at(0.20),
        "risk_at_50": risk_at(0.50),
        "risk_at_80": risk_at(0.80),
    }


def macro_metrics(frame: pd.DataFrame, target: str, score: str) -> dict[str, float]:
    rows = []
    for _, group in frame.groupby(["patient", "recording"], sort=True):
        if len(group) < 3:
            continue
        rows.append(selective_metrics(group[target].to_numpy(), group[score].to_numpy()))
    if not rows:
        return {
            "macro_recording_mse": float("nan"),
            "macro_recording_spearman": float("nan"),
            "macro_recording_aurc": float("nan"),
            "macro_recording_risk_at_50": float("nan"),
        }
    metrics = pd.DataFrame(rows)
    return {
        "macro_recording_mse": float(metrics["mse"].mean()),
        "macro_recording_spearman": float(metrics["spearman"].mean()),
        "macro_recording_aurc": float(metrics["aurc"].mean()),
        "macro_recording_risk_at_50": float(metrics["risk_at_50"].mean()),
    }


def chronological_inner_split(
    frame: pd.DataFrame,
    fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values(["tensor_index"], kind="mergesort")
    cut = max(1, min(len(ordered) - 1, int(math.floor((1.0 - fraction) * len(ordered)))))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def model_metrics(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    features: list[str],
    target: str,
    alphas: list[float],
) -> tuple[dict[str, Any], dict[str, float]]:
    best_model: dict[str, Any] | None = None
    best_metrics: dict[str, float] | None = None
    for alpha in alphas:
        model = fit_ridge(
            train[features].to_numpy(dtype=np.float64),
            train[target].to_numpy(dtype=np.float64),
            recording_weights(train),
            alpha,
        )
        prediction = predict_ridge(
            model, evaluation[features].to_numpy(dtype=np.float64)
        )
        scored = evaluation[["patient", "recording", target]].copy()
        scored["score"] = prediction
        metrics = selective_metrics(scored[target].to_numpy(), prediction)
        metrics.update(macro_metrics(scored, target, "score"))
        metrics["alpha"] = float(alpha)
        if best_metrics is None or (
            metrics["macro_recording_mse"], metrics["mse"], alpha
        ) < (
            best_metrics["macro_recording_mse"],
            best_metrics["mse"],
            best_metrics["alpha"],
        ):
            best_model = model
            best_metrics = metrics
    assert best_model is not None and best_metrics is not None
    return best_model, best_metrics


def main() -> None:
    args = parse_args()
    contract_root = resolve(args.contract_root)
    adapter_root = resolve(args.adapter_root)
    out_dir = resolve(args.out_dir)
    for label, path in (
        ("contract root", contract_root),
        ("adapter root", adapter_root),
        ("output", out_dir),
    ):
        refuse_protected(path, label)
    contract_path = contract_root / "validation_mechanism_contract.csv"
    tensor_path = contract_root / "mechanism_anchor_tensors.npz"
    adapter_summary_path = adapter_root / "summary.json"
    e9_status = ROOT / "results" / "synthetic" / "task_quotient_routecert_e9" / "summary.json"
    for path in (contract_path, tensor_path, adapter_summary_path):
        if not path.exists():
            raise FileNotFoundError(path)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_dir}; use --overwrite")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(temporary / "audit.log")
    logger.info("Read EEG development/validation mechanism contract only")
    contract = pd.read_csv(contract_path).sort_values("tensor_index").reset_index(drop=True)
    with np.load(tensor_path, allow_pickle=False) as archive:
        tensors = {key: np.asarray(archive[key], dtype=np.float64) for key in archive.files}
    required = {
        "M_prev",
        "U_current_reset",
        "M_retrieve_current",
        "L_prev",
        "L_current",
    }
    if not required.issubset(tensors):
        raise KeyError(f"Missing tensors: {sorted(required - set(tensors))}")
    adapter_summary = json.loads(adapter_summary_path.read_text(encoding="utf-8"))
    selected_nu = float(adapter_summary["selected_nu"])
    ranks = parse_int_grid(args.background_ranks)
    alphas = parse_float_grid(args.alpha_grid)
    nodes = tensors["M_prev"].shape[1]
    if max(ranks) >= nodes:
        raise ValueError("Background rank must be smaller than the node dimension")
    baseline_features = [
        "historical_retrieve_probability",
        "historical_confidence",
        "current_retrieve_probability",
        "current_confidence",
        "current_branch_probability_disagreement",
    ]
    quotient_columns = [
        "log_quotient_omega",
        "log_quotient_z",
        "log_background_leakage",
        "log_task_projected_z",
        "task_visibility_ratio",
    ]
    target = "future_retrieve_brier_absolute"
    for column in baseline_features + [target]:
        if column not in contract:
            raise KeyError(f"Missing contract column: {column}")
    candidate_rows: list[dict[str, Any]] = []
    selected_by_horizon: dict[int, dict[str, Any]] = {}
    all_feature_frames: list[pd.DataFrame] = []
    validation_rows: list[dict[str, Any]] = []
    for horizon in sorted(contract["horizon_windows"].unique()):
        horizon_table = contract.loc[contract["horizon_windows"].eq(horizon)].copy()
        fit_all = horizon_table.loc[
            horizon_table["development_role"].eq("adapter_fit")
        ].copy()
        validation = horizon_table.loc[
            horizon_table["development_role"].eq("adapter_validation")
        ].copy()
        inner_train, inner_validation = chronological_inner_split(
            fit_all, args.inner_validation_fraction
        )
        for rank in ranks:
            basis = spectral_background_basis(
                tensors["M_prev"][inner_train["tensor_index"].to_numpy(dtype=np.int64)],
                rank,
            )
            indices = pd.concat([inner_train, inner_validation])["tensor_index"].to_numpy(
                dtype=np.int64
            )
            features = quotient_features(indices, tensors, basis, selected_nu)
            table = pd.concat([inner_train, inner_validation]).merge(
                features, on="tensor_index", how="left", validate="one_to_one"
            )
            for raw, logged in (
                ("quotient_omega_norm", "log_quotient_omega"),
                ("quotient_z_norm", "log_quotient_z"),
                ("background_state_leakage_norm", "log_background_leakage"),
                ("task_projected_z_norm", "log_task_projected_z"),
            ):
                table[logged] = np.log1p(table[raw])
            inner_train_aug = table.loc[
                table["tensor_index"].isin(inner_train["tensor_index"])
            ]
            inner_validation_aug = table.loc[
                table["tensor_index"].isin(inner_validation["tensor_index"])
            ]
            _, metrics = model_metrics(
                inner_train_aug,
                inner_validation_aug,
                baseline_features + quotient_columns,
                target,
                alphas,
            )
            candidate_rows.append(
                {
                    "horizon_windows": int(horizon),
                    "background_rank": rank,
                    "selected_alpha": metrics["alpha"],
                    "inner_validation_mse": metrics["mse"],
                    "inner_validation_macro_recording_mse": metrics[
                        "macro_recording_mse"
                    ],
                    "inner_validation_aurc": metrics["aurc"],
                    "inner_validation_risk_at_50": metrics["risk_at_50"],
                    "maximum_quotient_identity_error": float(
                        features["quotient_identity_error"].max()
                    ),
                }
            )
        candidates_h = pd.DataFrame(candidate_rows)
        candidates_h = candidates_h.loc[candidates_h["horizon_windows"].eq(horizon)]
        selected = candidates_h.sort_values(
            [
                "inner_validation_macro_recording_mse",
                "inner_validation_mse",
                "background_rank",
            ],
            kind="mergesort",
        ).iloc[0]
        selected_rank = int(selected["background_rank"])
        selected_alpha = float(selected["selected_alpha"])
        selected_by_horizon[int(horizon)] = {
            "background_rank": selected_rank,
            "alpha": selected_alpha,
        }
        basis = spectral_background_basis(
            tensors["M_prev"][fit_all["tensor_index"].to_numpy(dtype=np.int64)],
            selected_rank,
        )
        usable = horizon_table.loc[
            horizon_table["development_role"].isin(
                ["adapter_fit", "adapter_validation", "adapter_calibration"]
            )
        ].copy()
        features = quotient_features(
            usable["tensor_index"].to_numpy(dtype=np.int64),
            tensors,
            basis,
            selected_nu,
        )
        usable = usable.merge(features, on="tensor_index", validate="one_to_one")
        usable["background_rank"] = selected_rank
        for raw, logged in (
            ("quotient_omega_norm", "log_quotient_omega"),
            ("quotient_z_norm", "log_quotient_z"),
            ("background_state_leakage_norm", "log_background_leakage"),
            ("task_projected_z_norm", "log_task_projected_z"),
        ):
            usable[logged] = np.log1p(usable[raw])
        all_feature_frames.append(usable)
        fit_final = usable.loc[usable["development_role"].eq("adapter_fit")]
        validation_final = usable.loc[
            usable["development_role"].eq("adapter_validation")
        ].copy()
        for family, features_used in (
            ("baseline_output", baseline_features),
            (
                "augmented_task_quotient_routecert",
                baseline_features + quotient_columns,
            ),
        ):
            model = fit_ridge(
                fit_final[features_used].to_numpy(dtype=np.float64),
                fit_final[target].to_numpy(dtype=np.float64),
                recording_weights(fit_final),
                selected_alpha,
            )
            prediction = predict_ridge(
                model, validation_final[features_used].to_numpy(dtype=np.float64)
            )
            scored = validation_final[["patient", "recording", target]].copy()
            scored["score"] = prediction
            metrics = selective_metrics(scored[target].to_numpy(), prediction)
            metrics.update(macro_metrics(scored, target, "score"))
            validation_rows.append(
                {
                    "horizon_windows": int(horizon),
                    "model_family": family,
                    "background_rank": selected_rank,
                    "selected_alpha": selected_alpha,
                    **metrics,
                }
            )
        logger.info(
            "Horizon %s selected background rank=%d alpha=%.6g",
            horizon,
            selected_rank,
            selected_alpha,
        )
    candidates = pd.DataFrame(candidate_rows)
    validation_metrics = pd.DataFrame(validation_rows)
    feature_contract = pd.concat(all_feature_frames, ignore_index=True)
    deltas = []
    for horizon, group in validation_metrics.groupby("horizon_windows", sort=True):
        lookup = group.set_index("model_family")
        baseline = lookup.loc["baseline_output"]
        augmented = lookup.loc["augmented_task_quotient_routecert"]
        deltas.append(
            {
                "horizon_windows": int(horizon),
                "delta_mse_augmented_minus_baseline": float(
                    augmented["mse"] - baseline["mse"]
                ),
                "delta_spearman_augmented_minus_baseline": float(
                    augmented["spearman"] - baseline["spearman"]
                ),
                "delta_aurc_augmented_minus_baseline": float(
                    augmented["aurc"] - baseline["aurc"]
                ),
                "delta_risk50_augmented_minus_baseline": float(
                    augmented["risk_at_50"] - baseline["risk_at_50"]
                ),
                "delta_macro_mse_augmented_minus_baseline": float(
                    augmented["macro_recording_mse"]
                    - baseline["macro_recording_mse"]
                ),
                "delta_macro_aurc_augmented_minus_baseline": float(
                    augmented["macro_recording_aurc"]
                    - baseline["macro_recording_aurc"]
                ),
            }
        )
    delta_frame = pd.DataFrame(deltas)
    candidates.to_csv(temporary / "background_rank_inner_selection.csv", index=False)
    validation_metrics.to_csv(temporary / "validation_metrics.csv", index=False)
    delta_frame.to_csv(temporary / "validation_deltas.csv", index=False)
    feature_contract.to_csv(temporary / "task_quotient_feature_contract.csv", index=False)
    hard_checks = {
        "development_validation_only": True,
        "no_opened_test_replay_read": True,
        "background_rank_selected_inner_fit_only": True,
        "background_basis_refit_adapter_fit_only": True,
        "all_quotient_identities_within_tolerance": bool(
            feature_contract["quotient_identity_error"].max() <= 1e-7
        ),
        "finite_validation_metrics": bool(
            np.isfinite(
                validation_metrics.select_dtypes(include=[np.number]).to_numpy()
            ).all()
        ),
    }
    all_primary_improve = bool(
        (
            (delta_frame["delta_mse_augmented_minus_baseline"] < 0.0)
            & (delta_frame["delta_aurc_augmented_minus_baseline"] < 0.0)
            & (delta_frame["delta_risk50_augmented_minus_baseline"] <= 0.0)
        ).all()
    )
    any_horizon_improves = bool(
        (
            (delta_frame["delta_mse_augmented_minus_baseline"] < 0.0)
            & (delta_frame["delta_aurc_augmented_minus_baseline"] < 0.0)
        ).any()
    )
    if all(hard_checks.values()) and all_primary_improve:
        decision = "GO_EEG_TASK_QUOTIENT_ALL_HORIZONS_DEVELOPMENT_ONLY"
    elif all(hard_checks.values()) and any_horizon_improves:
        decision = "GO_EEG_TASK_QUOTIENT_SELECTED_HORIZON_DEVELOPMENT_ONLY"
    elif all(hard_checks.values()):
        decision = "BOUNDARY_EEG_TASK_QUOTIENT_NO_INCREMENT"
    else:
        decision = "BLOCKED_EEG_TASK_QUOTIENT_HARD_CHECK"
    summary = {
        "created_utc": utc_now(),
        "scope": (
            "EEG development/validation only. No opened test replay or lockbox "
            "performance was read."
        ),
        "decision": decision,
        "selected_nu_from_frozen_adapter": selected_nu,
        "selected_by_horizon": selected_by_horizon,
        "hard_checks": hard_checks,
        "validation_deltas": deltas,
        "interpretation": (
            "This diagnoses whether removal of fit-only common node modes, explicit "
            "background-state leakage, and current hidden-update task projection add "
            "validation value beyond frozen output confidence. It is not a fresh "
            "clinical lockbox claim."
        ),
    }
    write_json(temporary / "summary.json", summary)
    status = [
        "# EEG task-conditioned quotient ROUTECERT v1",
        "",
        f"Created at: {summary['created_utc']}",
        "",
        f"Decision: **{decision}**",
        "",
        "Data boundary: development/validation only; the opened EEG test replay was not read.",
        "",
        "This stage tests fit-only background quotienting, explicit state leakage, and",
        "task projection onto the frozen model's current hidden update.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text("\n".join(status) + "\n", encoding="utf-8")
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    source_rows = []
    for label, path in (
        ("contract", contract_path),
        ("tensors", tensor_path),
        ("adapter_summary", adapter_summary_path),
    ):
        source_rows.append({"label": label, "path": str(path), "sha256": sha256_file(path)})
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
