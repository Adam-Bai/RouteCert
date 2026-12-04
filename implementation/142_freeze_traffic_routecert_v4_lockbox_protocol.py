from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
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
DEFAULT_CONTRACT_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_prelockbox_n1440"
)
DEFAULT_LADDER_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_model_ladder_n1440"
)
DEFAULT_STRONG_BASELINE_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_prelockbox_analysis_n1440"
)
DEFAULT_ANALYSIS_MODULE = ROOT / "implementation" / "140_analyze_traffic_routecert_v4_prelockbox.py"
DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_protocol_frozen"
)

CORE_FEATURES = (
    "confidence_risk",
    "log_current_error",
    "log_history_fit_normalized",
    "log_forecast_disagreement",
)
FINAL_AUGMENTED_FEATURES = CORE_FEATURES + ("log_frozen_routecert",)
COVERAGES = (0.2, 0.5, 0.8)
PROTECTED_SPLITS = {"lockbox", "test", "heldout", "held_out", "outer", "untouched"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the Traffic ROUTECERT V4 lockbox protocol after development "
            "model selection. This script uses inner-train and validation for the "
            "final refit and calibration only for constants, affine calibration, "
            "the severe threshold, and acceptance thresholds. It never reads a "
            "protected split."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=DEFAULT_CONTRACT_ROOT)
    parser.add_argument("--ladder-root", type=Path, default=DEFAULT_LADDER_ROOT)
    parser.add_argument("--strong-baseline-root", type=Path, default=DEFAULT_STRONG_BASELINE_ROOT)
    parser.add_argument("--analysis-module", type=Path, default=DEFAULT_ANALYSIS_MODULE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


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


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("traffic_routecert_analysis140", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def affine_calibrator(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    centered = prediction - float(np.mean(prediction))
    denominator = float(centered @ centered)
    if denominator <= 1e-18:
        slope = 0.0
    else:
        slope = max(0.0, float(centered @ (target - float(np.mean(target))) / denominator))
    intercept = float(np.mean(target) - slope * np.mean(prediction))
    return {"intercept": intercept, "slope": slope, "clip_lower": 0.0, "clip_upper": 1.0}


def apply_affine(calibrator: dict[str, float], prediction: np.ndarray) -> np.ndarray:
    value = calibrator["intercept"] + calibrator["slope"] * prediction
    return np.clip(value, calibrator["clip_lower"], calibrator["clip_upper"])


def serialize_model(module, model: dict[str, Any], features: tuple[str, ...]) -> dict[str, Any]:
    return module.serializable_model(model, features)


def main() -> None:
    args = parse_args()
    contract_root = resolve(args.contract_root)
    ladder_root = resolve(args.ladder_root)
    strong_root = resolve(args.strong_baseline_root)
    analysis_module_path = resolve(args.analysis_module)
    out_dir = resolve(args.out_dir)
    paths = {
        "episode_contract": contract_root / "traffic_routecert_v4_episode_contract.csv",
        "contract_summary": contract_root / "summary.json",
        "calibration_constants": contract_root / "calibration_constants.json",
        "ladder_summary": ladder_root / "summary.json",
        "ladder_models": ladder_root / "development_model_ladder.json",
        "ladder_bootstrap": ladder_root / "paired_block_bootstrap_summary.csv",
        "strong_summary": strong_root / "summary.json",
        "analysis_module": analysis_module_path,
    }
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(path)

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {out_dir}; use --overwrite")
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)

    module = load_module(analysis_module_path)
    contract_summary = read_json(paths["contract_summary"])
    constants = read_json(paths["calibration_constants"])
    ladder_summary = read_json(paths["ladder_summary"])
    ladder_models = read_json(paths["ladder_models"])
    strong_summary = read_json(paths["strong_summary"])
    if not bool(contract_summary.get("passed")):
        raise RuntimeError("ROUTECERT reconstruction did not pass")
    if not bool(ladder_summary.get("success", {}).get("confidence_complementarity_pass")):
        raise RuntimeError("Confidence complementarity gate did not pass")
    if bool(strong_summary.get("success", {}).get("primary_continuous_and_aurc_pass")):
        raise RuntimeError(
            "Expected the frozen stronger-baseline experiment to remain a no-incremental-pass boundary"
        )

    raw = pd.read_csv(paths["episode_contract"])
    splits = set(raw["split"].astype(str).str.lower().unique())
    if splits & PROTECTED_SPLITS:
        raise RuntimeError(f"Protected split present: {sorted(splits)}")
    expected = {"inner_train", "validation", "calibration"}
    if splits != expected:
        raise RuntimeError(f"Expected exactly {sorted(expected)}; got {sorted(splits)}")

    table = module.add_features(raw)
    table["log_frozen_routecert"] = np.log1p(
        np.maximum(
            table["certificate_routecert_frozen_calibration"].to_numpy(dtype=np.float64),
            0.0,
        )
    )
    split_order = pd.Categorical(
        table["split"], categories=["inner_train", "validation", "calibration"], ordered=True
    )
    table = table.assign(_split_order=split_order).sort_values(
        ["_split_order", "anchor_index", "episode_id"]
    ).drop(columns="_split_order").reset_index(drop=True)
    development = table.loc[table["split"].isin(["inner_train", "validation"])].copy()
    calibration = table.loc[table["split"].eq("calibration")].copy()
    target_name = "horizon_loss_displacement"

    selected_core_alpha = float(ladder_models["core"]["ridge"]["alpha"])
    selected_routecert_alpha = float(ladder_models["core_plus_routecert"]["ridge"]["alpha"])
    selected_core_l2 = float(ladder_models["core"]["logistic"]["l2"])
    selected_routecert_l2 = float(ladder_models["core_plus_routecert"]["logistic"]["l2"])

    development_target = development[target_name].to_numpy(dtype=np.float64)
    calibration_target = calibration[target_name].to_numpy(dtype=np.float64)
    core_development_matrix = development.loc[:, CORE_FEATURES].to_numpy(dtype=np.float64)
    routecert_development_matrix = development.loc[:, FINAL_AUGMENTED_FEATURES].to_numpy(dtype=np.float64)
    core_calibration_matrix = calibration.loc[:, CORE_FEATURES].to_numpy(dtype=np.float64)
    routecert_calibration_matrix = calibration.loc[:, FINAL_AUGMENTED_FEATURES].to_numpy(dtype=np.float64)

    final_core_ridge = module.fit_ridge(
        core_development_matrix, development_target, selected_core_alpha
    )
    final_routecert_ridge = module.fit_ridge(
        routecert_development_matrix, development_target, selected_routecert_alpha
    )
    core_calibration_raw = module.predict_ridge(final_core_ridge, core_calibration_matrix)
    routecert_calibration_raw = module.predict_ridge(
        final_routecert_ridge, routecert_calibration_matrix
    )
    core_affine = affine_calibrator(core_calibration_raw, calibration_target)
    routecert_affine = affine_calibrator(routecert_calibration_raw, calibration_target)
    core_calibrated = apply_affine(core_affine, core_calibration_raw)
    routecert_calibrated = apply_affine(routecert_affine, routecert_calibration_raw)

    severe_threshold = float(np.quantile(calibration_target, 0.90))
    development_severe = (development_target >= severe_threshold).astype(np.int64)
    calibration_severe = (calibration_target >= severe_threshold).astype(np.int64)
    final_core_logistic = module.fit_logistic(
        core_development_matrix, development_severe, selected_core_l2
    )
    final_routecert_logistic = module.fit_logistic(
        routecert_development_matrix, development_severe, selected_routecert_l2
    )
    core_probability_raw = module.predict_logistic(final_core_logistic, core_calibration_matrix)
    routecert_probability_raw = module.predict_logistic(
        final_routecert_logistic, routecert_calibration_matrix
    )
    # One-dimensional Platt layers are calibration-only and remain secondary
    # because the validation Brier gate did not pass.
    core_logit = np.log(np.clip(core_probability_raw, 1e-9, 1 - 1e-9) / np.clip(1 - core_probability_raw, 1e-9, 1 - 1e-9))[:, None]
    routecert_logit = np.log(np.clip(routecert_probability_raw, 1e-9, 1 - 1e-9) / np.clip(1 - routecert_probability_raw, 1e-9, 1 - 1e-9))[:, None]
    core_platt = module.fit_logistic(core_logit, calibration_severe, 1e-6)
    routecert_platt = module.fit_logistic(routecert_logit, calibration_severe, 1e-6)

    routecert_direct = calibration[
        "certificate_routecert_frozen_calibration"
    ].to_numpy(dtype=np.float64)
    acceptance_thresholds = {
        f"coverage_{int(coverage * 100)}": float(np.quantile(routecert_direct, coverage))
        for coverage in COVERAGES
    }
    core_risk_thresholds = {
        f"coverage_{int(coverage * 100)}": float(np.quantile(core_calibrated, coverage))
        for coverage in COVERAGES
    }
    augmented_risk_thresholds = {
        f"coverage_{int(coverage * 100)}": float(np.quantile(routecert_calibrated, coverage))
        for coverage in COVERAGES
    }

    final_models = {
        "continuous_primary": {
            "core": serialize_model(module, final_core_ridge, CORE_FEATURES),
            "core_plus_routecert": serialize_model(
                module, final_routecert_ridge, FINAL_AUGMENTED_FEATURES
            ),
            "core_affine_calibrator": core_affine,
            "routecert_affine_calibrator": routecert_affine,
        },
        "binary_secondary": {
            "severe_threshold": severe_threshold,
            "core": serialize_model(module, final_core_logistic, CORE_FEATURES),
            "core_plus_routecert": serialize_model(
                module, final_routecert_logistic, FINAL_AUGMENTED_FEATURES
            ),
            "core_platt": serialize_model(module, core_platt, ("raw_logit",)),
            "routecert_platt": serialize_model(
                module, routecert_platt, ("raw_logit",)
            ),
            "status": "secondary because validation Brier gain did not pass",
        },
    }
    write_json(temporary / "frozen_models.json", final_models)

    thresholds = {
        "direct_routecert_acceptance": acceptance_thresholds,
        "core_calibrated_risk_acceptance": core_risk_thresholds,
        "augmented_calibrated_risk_acceptance": augmented_risk_thresholds,
        "severe_failure_threshold_calibration_q90": severe_threshold,
        "tie_policy": "stable episode_id order after ascending score",
    }
    write_json(temporary / "frozen_thresholds.json", thresholds)

    calibration_diagnostics = {
        "status": "calibration-only diagnostic; not performance evidence",
        "rows": len(calibration),
        "core_mse_after_affine": module.mse(calibration_target, core_calibrated),
        "routecert_mse_after_affine": module.mse(
            calibration_target, routecert_calibrated
        ),
        "severe_count": int(calibration_severe.sum()),
        "severe_fraction": float(calibration_severe.mean()),
    }
    write_json(temporary / "calibration_diagnostics_not_evidence.json", calibration_diagnostics)

    epsilon_numeric = float(constants["epsilon_z_numeric_conditional"])
    error_budget = {
        "certificate_scope": "conditional exact-internal semi-real ROUTECERT",
        "operator_observation": "L_prev and L_current are exact model-internal operators exposed by the frozen generator",
        "state_observation": "mu_prev is the exact model-internal transported state exposed by the frozen generator",
        "transport_observation": "P is exact identity for stable METR-LA sensor identity",
        "Pi": constants["Pi"],
        "nu": float(constants["nu"]),
        "m_lower": float(constants["m_lower_configured"]),
        "B_calibration_upper": float(
            constants["B_frozen_calibration_block_bootstrap_max_upper"]
        ),
        "epsilon_z_numeric": epsilon_numeric,
        "epsilon_z_statistical_conditional": 0.0,
        "epsilon_z_total_conditional": epsilon_numeric,
        "natural_deployment_statistical_budget": "not established",
        "allowed_claim": "exact-internal grounded semi-real lockbox",
        "forbidden_claim": "deployment-ready natural traffic certificate",
    }
    write_json(temporary / "frozen_error_budget.json", error_budget)

    hard_checks = {
        "source_contract_passed": True,
        "confidence_complementarity_passed": True,
        "stronger_raw_drift_increment_not_claimed": not bool(
            strong_summary.get("success", {}).get("primary_continuous_and_aurc_pass")
        ),
        "calibration_rows_available": len(calibration) > 0,
        "no_protected_split_present": not bool(splits & PROTECTED_SPLITS),
        "all_final_parameters_finite": bool(
            np.isfinite(
                np.concatenate(
                    [
                        np.asarray(final_core_ridge["coefficient"]),
                        np.asarray(final_routecert_ridge["coefficient"]),
                        np.asarray(final_core_logistic["coefficient"]),
                        np.asarray(final_routecert_logistic["coefficient"]),
                    ]
                )
            ).all()
        ),
        "conditional_error_budget_closed": math.isfinite(epsilon_numeric),
    }
    if not all(hard_checks.values()):
        raise RuntimeError(f"Freeze hard check failed: {hard_checks}")

    source_hashes = {
        label: {"path": str(path), "sha256": sha256_file(path)}
        for label, path in paths.items()
    }
    write_json(temporary / "source_hashes.json", source_hashes)
    protocol = {
        "created_utc": utc_now(),
        "status": "FROZEN_PRE_LOCKBOX_DO_NOT_RETUNE",
        "scope": "METR-LA-grounded semi-real exact-internal ROUTECERT",
        "development_rows": len(development),
        "calibration_rows": len(calibration),
        "protected_rows_read": 0,
        "primary_lockbox_endpoints": [
            "continuous MSE: frozen core_plus_routecert versus frozen core",
            "AURC and risk@50: frozen augmented risk and direct ROUTECERT rankings",
        ],
        "secondary_lockbox_endpoints": [
            "binary Brier, log loss, ROC-AUC, and average precision",
            "risk@20 and risk@80",
            "direct ROUTECERT versus raw graph drift",
        ],
        "primary_direction": "lower MSE, lower AURC, and lower risk@50",
        "multiple_testing": "Holm across the primary endpoint family",
        "models": final_models,
        "thresholds": thresholds,
        "error_budget": error_budget,
        "hard_checks": hard_checks,
        "source_hashes": source_hashes,
        "non_claims": [
            "No significant increment beyond a baseline already containing raw graph drift was established.",
            "Validation Brier gain did not pass its primary gate.",
            "The exact-internal semi-real certificate is not a deployment-ready natural traffic certificate.",
        ],
        "mutation_policy": (
            "After this freeze, no feature, transform, coefficient, B bound, epsilon_z, "
            "curvature bound, threshold, endpoint, direction, or bootstrap family may "
            "change before the one-time lockbox replay."
        ),
    }
    write_json(temporary / "FROZEN_PROTOCOL.json", protocol)
    status_lines = [
        "# Traffic ROUTECERT V4 lockbox protocol",
        "",
        f"Frozen at: {protocol['created_utc']}",
        "",
        "Decision: **FROZEN_PRE_LOCKBOX_DO_NOT_RETUNE**",
        "",
        f"- Development rows used for final refit: {len(development)}",
        f"- Calibration rows used only for calibration/freeze: {len(calibration)}",
        "- Protected rows read: 0",
        f"- Conditional epsilon_z: {epsilon_numeric:.12g}",
        f"- Frozen B upper: {error_budget['B_calibration_upper']:.12g}",
        f"- Severe threshold: {severe_threshold:.12g}",
        "",
        "Primary lockbox claims are continuous proper-score and selective-risk complementarity versus confidence/current controls.",
        "The stronger raw-drift boundary remains negative and cannot be relabeled.",
        "The certificate is exact-internal grounded semi-real evidence, not a natural deployment guarantee.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text("\n".join(status_lines) + "\n", encoding="utf-8")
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
                {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    pd.DataFrame(output_manifest).to_csv(temporary / "output_sha256.csv", index=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, out_dir)
    print(json.dumps(protocol, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
