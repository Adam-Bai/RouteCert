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
CONTRACT_ROOT = ROOT / "results" / "eeg_mechanism_aligned_contract_v1"
DEFAULT_OUT = ROOT / "results" / "eeg_convex_routecert_adapter_v1"
LAMBDA_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
NU_GRID = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
RIDGE_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit and freeze a strong-convex EEG graph-memory adapter using only "
            "the development/validation mechanism contract. No test asset is read."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=CONTRACT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_test_path(path: Path, label: str) -> None:
    parts = [part.lower() for part in path.parts]
    name = path.name.lower()
    if (
        any(part in {"test", "testing", "lockbox"} for part in parts)
        or name.startswith("test_")
        or "test_predictions" in name
        or "lockbox" in name
    ):
        raise RuntimeError(f"Refusing {label} test/lockbox path: {path}")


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


def configure_logging(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("eeg_convex_routecert")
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


def recording_weights(frame: pd.DataFrame) -> np.ndarray:
    keys = frame["patient"].astype(str) + "|" + frame["recording"].astype(str)
    counts = keys.map(keys.value_counts()).to_numpy(dtype=np.float64)
    weights = 1.0 / np.maximum(counts, 1.0)
    return weights / max(weights.mean(), EPS)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(values * weights) / np.sum(weights))


def adapter_solution(
    m_prev: np.ndarray,
    u_current: np.ndarray,
    l_prev: np.ndarray,
    l_current: np.ndarray,
    lam: float,
    nu: float,
) -> dict[str, Any]:
    nodes = l_current.shape[0]
    target = l_prev @ m_prev
    omega = l_current @ m_prev - target
    b = m_prev - u_current
    z = nu * l_current.T @ omega
    hessian = (1.0 + lam) * np.eye(nodes) + nu * l_current.T @ l_current
    rhs = u_current + lam * m_prev + nu * l_current.T @ target
    star = np.linalg.solve(hessian, rhs)
    gradient = b + z
    displacement = float(np.linalg.norm(star - m_prev))
    gradient_norm = float(np.linalg.norm(gradient))
    eigenvalues = np.linalg.eigvalsh(hessian)
    m_exact = float(eigenvalues.min())
    big_m = float(eigenvalues.max())
    stationarity = float(np.linalg.norm(hessian @ star - rhs))
    return {
        "star": star,
        "b": b,
        "z": z,
        "omega": omega,
        "displacement": displacement,
        "gradient_norm": gradient_norm,
        "lower_bound": gradient_norm / big_m,
        "upper_bound": gradient_norm / m_exact,
        "m_exact": m_exact,
        "M_exact": big_m,
        "stationarity_error": stationarity,
    }


def normalized_state_error(predicted: np.ndarray, observed: np.ndarray) -> float:
    return float(
        np.square(predicted - observed).sum()
        / max(np.square(observed).sum(), EPS)
    )


def macro_mean(frame: pd.DataFrame, column: str) -> float:
    return float(
        frame.groupby(["patient", "recording"], sort=True)[column].mean().mean()
    )


def fit_ridge(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> dict[str, np.ndarray | float]:
    weights = np.asarray(weights, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean = np.average(x, axis=0, weights=weights)
    centered = x - mean
    scale = np.sqrt(np.average(np.square(centered), axis=0, weights=weights))
    scale = np.maximum(scale, 1e-8)
    standardized = centered / scale
    y_mean = float(np.average(y, weights=weights))
    root_w = np.sqrt(weights)[:, None]
    xw = standardized * root_w
    yw = (y - y_mean) * root_w[:, 0]
    coefficient = np.linalg.solve(
        xw.T @ xw + alpha * np.eye(x.shape[1]), xw.T @ yw
    )
    return {
        "mean": mean,
        "scale": scale,
        "coefficient": coefficient,
        "intercept_standardized": y_mean,
        "alpha": float(alpha),
    }


def ridge_predict(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    standardized = (
        np.asarray(x, dtype=np.float64) - np.asarray(model["mean"])
    ) / np.asarray(model["scale"])
    return float(model["intercept_standardized"]) + standardized @ np.asarray(
        model["coefficient"]
    )


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return float("nan")
    x_rank = pd.Series(x[valid]).rank(method="average").to_numpy(dtype=np.float64)
    y_rank = pd.Series(y[valid]).rank(method="average").to_numpy(dtype=np.float64)
    if np.std(x_rank) <= EPS or np.std(y_rank) <= EPS:
        return float("nan")
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def selective_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    order = np.lexsort((np.arange(len(score)), score))
    ordered_y = y[order]
    cumulative_risk = np.cumsum(ordered_y) / np.arange(1, len(y) + 1)

    def risk_at(coverage: float) -> float:
        count = max(1, int(math.ceil(coverage * len(y))))
        return float(ordered_y[:count].mean())

    return {
        "mse": float(np.mean(np.square(score - y))),
        "spearman": spearman(score, y),
        "aurc": float(cumulative_risk.mean()),
        "risk_at_20": risk_at(0.20),
        "risk_at_50": risk_at(0.50),
        "risk_at_80": risk_at(0.80),
    }


def macro_metrics(frame: pd.DataFrame, target: str, score: str) -> dict[str, float]:
    rows = []
    for _, group in frame.groupby(["patient", "recording"], sort=True):
        if len(group) >= 3:
            rows.append(
                selective_metrics(group[target].to_numpy(), group[score].to_numpy())
            )
    return {
        f"macro_recording_{key}": float(np.nanmean([row[key] for row in rows]))
        for key in ("mse", "spearman", "aurc", "risk_at_50")
    }


def model_to_json(model: dict[str, Any], feature_names: list[str]) -> dict[str, Any]:
    return {
        "features": feature_names,
        "mean": np.asarray(model["mean"]).tolist(),
        "scale": np.asarray(model["scale"]).tolist(),
        "coefficient": np.asarray(model["coefficient"]).tolist(),
        "intercept_standardized": float(model["intercept_standardized"]),
        "alpha": float(model["alpha"]),
    }


def bootstrap_b_upper(
    calibration: pd.DataFrame,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float, pd.DataFrame]:
    grouped = [
        group["b_norm"].to_numpy(dtype=np.float64)
        for _, group in calibration.groupby(["patient", "recording"], sort=True)
    ]
    observed = float(np.quantile(np.concatenate(grouped), 0.95))
    rows = []
    for replicate in range(replicates):
        indices = rng.integers(0, len(grouped), size=len(grouped))
        values = np.concatenate([grouped[index] for index in indices])
        rows.append(
            {
                "replicate": replicate,
                "b_q95": float(np.quantile(values, 0.95)),
            }
        )
    frame = pd.DataFrame(rows)
    upper = float(frame["b_q95"].quantile(0.95))
    return max(observed, upper), frame


def main() -> None:
    args = parse_args()
    args.contract_root = resolve(args.contract_root)
    args.out_dir = resolve(args.out_dir)
    refuse_test_path(args.contract_root, "contract")
    refuse_test_path(args.out_dir, "output")
    contract_path = args.contract_root / "validation_mechanism_contract.csv"
    tensor_path = args.contract_root / "mechanism_anchor_tensors.npz"
    contract_status = args.contract_root / "FROZEN_STATUS.md"
    for path in (contract_path, tensor_path, contract_status):
        if not path.exists():
            raise FileNotFoundError(path)

    temporary = args.out_dir.with_name(args.out_dir.name + ".tmp")
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {args.out_dir}; use --overwrite")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(temporary)
    rng = np.random.default_rng(args.seed)
    contract = pd.read_csv(contract_path).sort_values("tensor_index").reset_index(drop=True)
    if not contract["analysis_scope"].eq("development_validation_only").all():
        raise RuntimeError("Contract contains data outside development/validation")
    with np.load(tensor_path, allow_pickle=False) as archive:
        tensors = {key: np.asarray(archive[key], dtype=np.float64) for key in archive.files}
    required = {
        "M_prev",
        "U_current_reset",
        "M_retrieve_current",
        "L_prev",
        "L_current",
        "omega_prior",
        "unit_projection",
    }
    if not required.issubset(tensors):
        raise KeyError(f"Tensor contract missing: {sorted(required - set(tensors))}")
    if any(len(value) != len(contract) for value in tensors.values()):
        raise RuntimeError("Tensor arrays do not align with the contract table")
    logger.info("Loaded %d mechanism rows", len(contract))

    # Select lambda and nu only by frozen-state emulation, never by future labels.
    unique_mask = ~contract.duplicated(
        ["patient", "recording", "anchor_cache_index"], keep="first"
    )
    unique_indices = np.flatnonzero(unique_mask.to_numpy())
    candidate_rows = []
    for lam in LAMBDA_GRID:
        for nu in NU_GRID:
            evaluation_rows = []
            for index in unique_indices:
                result = adapter_solution(
                    tensors["M_prev"][index],
                    tensors["U_current_reset"][index],
                    tensors["L_prev"][index],
                    tensors["L_current"][index],
                    lam,
                    nu,
                )
                evaluation_rows.append(
                    {
                        "patient": contract.at[index, "patient"],
                        "recording": contract.at[index, "recording"],
                        "development_role": contract.at[index, "development_role"],
                        "normalized_state_mse": normalized_state_error(
                            result["star"], tensors["M_retrieve_current"][index]
                        ),
                    }
                )
            evaluation = pd.DataFrame(evaluation_rows)
            row = {"lambda": lam, "nu": nu}
            for role in ("adapter_fit", "adapter_validation", "adapter_calibration"):
                selected = evaluation.loc[evaluation["development_role"].eq(role)]
                row[f"{role}_macro_normalized_state_mse"] = macro_mean(
                    selected, "normalized_state_mse"
                )
                row[f"{role}_rows"] = int(len(selected))
            candidate_rows.append(row)
        logger.info("Completed lambda=%g", lam)
    candidates = pd.DataFrame(candidate_rows).sort_values(
        [
            "adapter_validation_macro_normalized_state_mse",
            "adapter_fit_macro_normalized_state_mse",
            "lambda",
            "nu",
        ]
    )
    selected_candidate = candidates.iloc[0]
    selected_lambda = float(selected_candidate["lambda"])
    selected_nu = float(selected_candidate["nu"])
    candidates.to_csv(temporary / "adapter_candidate_grid.csv", index=False)
    logger.info("Selected lambda=%g nu=%g", selected_lambda, selected_nu)

    posterior_rows = []
    numeric_z_errors = []
    for index, row in contract.iterrows():
        result = adapter_solution(
            tensors["M_prev"][index],
            tensors["U_current_reset"][index],
            tensors["L_prev"][index],
            tensors["L_current"][index],
            selected_lambda,
            selected_nu,
        )
        stored_projection = selected_nu * tensors["unit_projection"][index]
        numeric_z_errors.append(float(np.linalg.norm(result["z"] - stored_projection)))
        posterior_rows.append(
            {
                "tensor_index": int(row["tensor_index"]),
                "patient": row["patient"],
                "recording": row["recording"],
                "anchor_cache_index": int(row["anchor_cache_index"]),
                "horizon_windows": int(row["horizon_windows"]),
                "development_role": row["development_role"],
                "b_norm": float(np.linalg.norm(result["b"])),
                "z_norm": float(np.linalg.norm(result["z"])),
                "gradient_norm": result["gradient_norm"],
                "posterior_displacement": result["displacement"],
                "posterior_lower_bound": result["lower_bound"],
                "posterior_upper_bound": result["upper_bound"],
                "curvature_min_exact": result["m_exact"],
                "curvature_max_exact": result["M_exact"],
                "stationarity_error": result["stationarity_error"],
                "adapter_state_normalized_mse": normalized_state_error(
                    result["star"], tensors["M_retrieve_current"][index]
                ),
            }
        )
    posterior = pd.DataFrame(posterior_rows)
    posterior["bound_pass"] = (
        posterior["posterior_lower_bound"]
        <= posterior["posterior_displacement"] + 1e-9
    ) & (
        posterior["posterior_displacement"]
        <= posterior["posterior_upper_bound"] + 1e-9
    )
    if not posterior["bound_pass"].all():
        raise RuntimeError("Posterior bound violation detected")
    if posterior["stationarity_error"].max() > 1e-7:
        raise RuntimeError("Posterior stationarity error exceeds tolerance")

    calibration_unique = posterior.loc[
        posterior["development_role"].eq("adapter_calibration")
    ].drop_duplicates(["patient", "recording", "anchor_cache_index"])
    b_upper, b_bootstrap = bootstrap_b_upper(
        calibration_unique, args.bootstrap_replicates, rng
    )
    epsilon_z_numeric = float(max(numeric_z_errors) + 1e-10)
    m_global_lower = 1.0 + selected_lambda
    posterior["posterior_certificate_observed_nuisance"] = (
        posterior["b_norm"] + posterior["z_norm"] + epsilon_z_numeric
    ) / m_global_lower
    posterior["posterior_certificate_calibrated_b_upper"] = (
        b_upper + posterior["z_norm"] + epsilon_z_numeric
    ) / m_global_lower
    augmented = contract.merge(
        posterior,
        on=[
            "tensor_index",
            "patient",
            "recording",
            "anchor_cache_index",
            "horizon_windows",
            "development_role",
        ],
        how="left",
        validate="one_to_one",
    )
    posterior.to_csv(temporary / "posterior_episode_results.csv", index=False)
    augmented.to_csv(temporary / "posterior_certificate_contract.csv", index=False)
    b_bootstrap.to_csv(temporary / "b_upper_bootstrap.csv", index=False)

    baseline_features = [
        "historical_retrieve_probability",
        "historical_confidence",
        "current_retrieve_probability",
        "current_confidence",
        "current_branch_probability_disagreement",
    ]
    augmented_features = baseline_features + ["log_posterior_certificate"]
    augmented["log_posterior_certificate"] = np.log1p(
        augmented["posterior_certificate_calibrated_b_upper"]
    )
    tuning_rows = []
    metric_rows = []
    final_models: dict[str, Any] = {}
    calibration_thresholds: dict[str, Any] = {}
    target = "future_retrieve_brier_absolute"
    for horizon in sorted(augmented["horizon_windows"].unique()):
        horizon_table = augmented.loc[augmented["horizon_windows"].eq(horizon)].copy()
        fit = horizon_table.loc[horizon_table["development_role"].eq("adapter_fit")]
        validation = horizon_table.loc[
            horizon_table["development_role"].eq("adapter_validation")
        ].copy()
        calibration = horizon_table.loc[
            horizon_table["development_role"].eq("adapter_calibration")
        ].copy()
        for family, features in (
            ("baseline_output", baseline_features),
            ("augmented_posterior_certificate", augmented_features),
        ):
            for alpha in RIDGE_GRID:
                model = fit_ridge(
                    fit[features].to_numpy(),
                    fit[target].to_numpy(),
                    recording_weights(fit),
                    alpha,
                )
                prediction = ridge_predict(model, validation[features].to_numpy())
                scored = validation[["patient", "recording", target]].copy()
                scored["score"] = prediction
                metrics = selective_metrics(scored[target].to_numpy(), prediction)
                metrics.update(macro_metrics(scored, target, "score"))
                tuning_rows.append(
                    {
                        "horizon_windows": int(horizon),
                        "model_family": family,
                        "alpha": alpha,
                        **metrics,
                    }
                )
        tuning = pd.DataFrame(tuning_rows)
        for family, features in (
            ("baseline_output", baseline_features),
            ("augmented_posterior_certificate", augmented_features),
        ):
            candidates_family = tuning.loc[
                tuning["horizon_windows"].eq(horizon)
                & tuning["model_family"].eq(family)
            ].sort_values(["macro_recording_mse", "mse", "alpha"])
            selected_alpha = float(candidates_family.iloc[0]["alpha"])
            selected_model = fit_ridge(
                fit[features].to_numpy(),
                fit[target].to_numpy(),
                recording_weights(fit),
                selected_alpha,
            )
            validation_prediction = ridge_predict(
                selected_model, validation[features].to_numpy()
            )
            scored = validation[["patient", "recording", target]].copy()
            scored["score"] = validation_prediction
            metrics = selective_metrics(scored[target].to_numpy(), validation_prediction)
            metrics.update(macro_metrics(scored, target, "score"))
            metric_rows.append(
                {
                    "horizon_windows": int(horizon),
                    "model_family": family,
                    "selected_alpha": selected_alpha,
                    "status": "exploratory_validation_selected_on_same_partition",
                    **metrics,
                }
            )
            fit_plus_validation = horizon_table.loc[
                horizon_table["development_role"].isin(
                    ["adapter_fit", "adapter_validation"]
                )
            ]
            final_model = fit_ridge(
                fit_plus_validation[features].to_numpy(),
                fit_plus_validation[target].to_numpy(),
                recording_weights(fit_plus_validation),
                selected_alpha,
            )
            final_models[f"h{int(horizon)}_{family}"] = model_to_json(
                final_model, features
            )
            calibration_prediction = ridge_predict(
                final_model, calibration[features].to_numpy()
            )
            calibration_thresholds[f"h{int(horizon)}_{family}"] = {
                "coverage_20": float(np.quantile(calibration_prediction, 0.20)),
                "coverage_50": float(np.quantile(calibration_prediction, 0.50)),
                "coverage_80": float(np.quantile(calibration_prediction, 0.80)),
                "rows": int(len(calibration)),
                "note": "Frozen on adapter_calibration; no performance claim on this partition",
            }

    tuning_frame = pd.DataFrame(tuning_rows)
    metrics_frame = pd.DataFrame(metric_rows)
    tuning_frame.to_csv(temporary / "risk_model_tuning.csv", index=False)
    metrics_frame.to_csv(temporary / "exploratory_validation_metrics.csv", index=False)
    write_json(temporary / "frozen_risk_models.json", final_models)
    write_json(temporary / "calibration_thresholds.json", calibration_thresholds)
    calibration_constants = {
        "lambda": selected_lambda,
        "nu": selected_nu,
        "Pi": "identity_18",
        "observation_weight": 1.0,
        "m_global_lower": m_global_lower,
        "b_quantile": 0.95,
        "b_bootstrap_upper_95": b_upper,
        "b_bootstrap_replicates": args.bootstrap_replicates,
        "epsilon_z_numeric_conditional_on_frozen_operator_state": epsilon_z_numeric,
        "risk_multiplier_status": (
            "L_loss times L_rollout_h is not yet bounded. This artifact is a posterior-"
            "displacement certificate, not the final horizon risk certificate C_t,h."
        ),
        "unbudgeted_error": (
            "Statistical error of the estimated EEG graph/state is not bounded here. "
            "The certificate is conditional on the frozen cached operator and state."
        ),
    }
    write_json(temporary / "calibration_constants.json", calibration_constants)
    summary = {
        "created_utc": utc_now(),
        "scope": "development/validation only; no test or lockbox performance read",
        "selected_lambda": selected_lambda,
        "selected_nu": selected_nu,
        "adapter_selection_target": (
            "recording-macro normalized state MSE against frozen retrieve_states; "
            "future labels were not used"
        ),
        "selected_candidate": selected_candidate.to_dict(),
        "posterior_bound_violations": int((~posterior["bound_pass"]).sum()),
        "stationarity_max_error": float(posterior["stationarity_error"].max()),
        "calibration_constants": calibration_constants,
        "exploratory_validation_metrics": metric_rows,
        "evidence_status": (
            "Exploratory development evidence only. Adapter parameters and risk thresholds "
            "are now frozen for a genuinely untouched subject/recording lockbox."
        ),
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            "lambda_grid": list(LAMBDA_GRID),
            "nu_grid": list(NU_GRID),
            "ridge_grid": list(RIDGE_GRID),
            "bootstrap_replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "baseline_features": baseline_features,
            "augmented_features": augmented_features,
        },
    )
    source_manifest = []
    for label, path in (
        ("contract_csv", contract_path),
        ("contract_tensors", tensor_path),
        ("contract_status", contract_status),
    ):
        source_manifest.append({"label": label, "path": str(path), "sha256": sha256_file(path)})
    pd.DataFrame(source_manifest).to_csv(temporary / "source_sha256.csv", index=False)
    status = [
        "# EEG convex ROUTECERT posterior adapter v1",
        "",
        f"Frozen at: {summary['created_utc']}",
        "",
        "Data boundary: development/validation only. No test or lockbox performance was read.",
        "",
        f"- Selected lambda: {selected_lambda}",
        f"- Selected nu: {selected_nu}",
        "- Pi: identity",
        f"- Global analytic curvature lower bound: {m_global_lower}",
        f"- Posterior-bound violations: {summary['posterior_bound_violations']}",
        f"- Maximum stationarity error: {summary['stationarity_max_error']:.12g}",
        f"- Calibration B upper: {b_upper:.12g}",
        f"- Conditional numeric epsilon_z: {epsilon_z_numeric:.12g}",
        "",
        "This stage freezes a posterior-displacement certificate. The horizon risk multiplier "
        "L_loss times L_rollout_h remains pending, so this is not yet the final C_t,h.",
        "",
        "Adapter selection used frozen-state emulation, not future labels. Risk-model results "
        "are exploratory validation diagnostics. Final claims require a genuinely untouched "
        "subject/recording lockbox.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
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
    manifest = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest.append(
                {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    pd.DataFrame(manifest).to_csv(temporary / "output_sha256.csv", index=False)
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, args.out_dir)
    print(json.dumps(summary, indent=2, default=str))
    print(f"Output: {args.out_dir}")


if __name__ == "__main__":
    main()
