#!/usr/bin/env python3
"""Close the EEG graph-field order grid without reusing validation selection.

Stage 183 selected graph order two at the upper edge of its original grid.
Stage 184 then established a frozen graph-specific increment over scalar
damping.  This program closes that architecture ambiguity by:

1. selecting order and ridge strength only on a chronological split of the
   original ``adapter_fit`` transitions;
2. using a predeclared one-standard-error rule to prefer the smallest graph
   polynomial order supported by fit-only evidence; and
3. evaluating the frozen closure once on ``adapter_calibration`` transitions,
   whose field-prediction performance was not evaluated by stage 183.

The program reads no EEG labels, future loss, opened test, or lockbox
performance.  The calibration role is endpoint-held-out for this graph-field
closure, but is not claimed to be a globally fresh clinical lockbox.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "results" / "eeg_mechanism_aligned_contract_v1"
DEFAULT_ADAPTER = ROOT / "results" / "eeg_convex_routecert_adapter_v1"
DEFAULT_FIELD_ROOT = ROOT / "results" / "eeg_covariant_field_predictability_v1"
DEFAULT_INCREMENT_ROOT = ROOT / "results" / "eeg_graph_field_increment_audit_v1"
DEFAULT_FIELD_SCRIPT = ROOT / "implementation" / "183_fit_eeg_covariant_field_predictability_v1.py"
DEFAULT_OUT = ROOT / "results" / "eeg_graph_field_grid_closure_v1"
SAFE_COLUMNS = (
    "tensor_index",
    "analysis_scope",
    "patient",
    "recording",
    "run_number",
    "sequence_id",
    "anchor_cache_index",
    "window_index",
    "horizon_windows",
    "relative_recording_position",
    "development_role",
    "operator_type",
    "state_type",
)
ORDER_GRID = tuple(range(0, 7))
RIDGE_GRID = (0.0, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0, 100.0)
SOURCE_FIELD_GO = "GO_EEG_FIELD_PREDICTABLE_DEVELOPMENT_ONLY"
SOURCE_INCREMENT_GO = (
    "GO_EEG_GRAPH_FIELD_INCREMENT_DEVELOPMENT_ONLY_GRID_CLOSURE_REQUIRED"
)
EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Close the EEG graph-field order grid on adapter_fit only and "
            "evaluate the frozen closure on adapter_calibration."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--adapter-root", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--field-root", type=Path, default=DEFAULT_FIELD_ROOT)
    parser.add_argument("--increment-root", type=Path, default=DEFAULT_INCREMENT_ROOT)
    parser.add_argument("--field-script", type=Path, default=DEFAULT_FIELD_SCRIPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--inner-fit-fraction", type=float, default=0.80)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260722)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_protected_path(path: Path, label: str) -> None:
    parts = [part.lower() for part in path.parts]
    if any(part in {"test", "testing", "lockbox", "protected"} for part in parts):
        raise RuntimeError(f"Refusing protected {label}: {path}")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str)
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


def validate_manifest(root: Path) -> tuple[bool, list[str]]:
    manifest_path = root / "output_sha256_manifest.json"
    if not manifest_path.exists():
        return False, ["output_sha256_manifest.json missing"]
    manifest = read_json(manifest_path)
    errors: list[str] = []
    for name, expected in manifest.items():
        path = root / str(name)
        if not path.exists():
            errors.append(f"missing: {name}")
        elif sha256_file(path) != str(expected):
            errors.append(f"sha256 mismatch: {name}")
    return not errors, errors


def load_field_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("routecert_field_stage_183", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load field module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = (
        "reconstruct_fields",
        "make_transitions",
        "fit_graph_model",
        "predict_graph_model",
        "fit_stable_scalar",
        "evaluate_model",
        "model_to_json",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(f"Stage 183 module missing functions: {missing}")
    return module


def configure_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("eeg_graph_field_grid_closure_v1")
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


def chronological_inner_split(
    fit: pd.DataFrame,
    fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    inner_train_rows: list[pd.DataFrame] = []
    inner_validation_rows: list[pd.DataFrame] = []
    groups = [
        "patient",
        "recording",
        "run_number",
        "sequence_id",
        "horizon_windows",
    ]
    for _, group in fit.groupby(groups, sort=True):
        group = group.sort_values("source_anchor_cache_index", kind="mergesort")
        if len(group) < 2:
            inner_train_rows.append(group)
            continue
        cut = max(1, min(len(group) - 1, int(math.floor(fraction * len(group)))))
        inner_train_rows.append(group.iloc[:cut])
        inner_validation_rows.append(group.iloc[cut:])
    if not inner_train_rows or not inner_validation_rows:
        raise RuntimeError("Chronological inner-fit split is empty")
    return (
        pd.concat(inner_train_rows, ignore_index=True),
        pd.concat(inner_validation_rows, ignore_index=True),
    )


def recording_sem(recording: pd.DataFrame) -> float:
    values = recording["normalized_mse"].to_numpy(dtype=np.float64)
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def paired_recording_bootstrap(
    scalar: pd.DataFrame,
    graph: pd.DataFrame,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    paired = scalar.merge(
        graph,
        on=["patient", "recording"],
        suffixes=("_scalar", "_graph"),
        validate="one_to_one",
    )
    paired["graph_increment_over_scalar"] = (
        paired["normalized_mse_scalar"] - paired["normalized_mse_graph"]
    )
    paired["graph_cosine_increment_over_scalar"] = (
        paired["cosine_graph"] - paired["cosine_scalar"]
    )
    gains = paired["graph_increment_over_scalar"].to_numpy(dtype=np.float64)
    if len(gains) == 0 or not np.isfinite(gains).all():
        raise RuntimeError("Invalid paired calibration recording gains")
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        index = rng.integers(0, len(gains), size=len(gains))
        draws[replicate] = float(gains[index].mean())
    result = {
        "recordings": int(len(gains)),
        "point_macro_gain": float(gains.mean()),
        "median_gain": float(np.median(gains)),
        "minimum_gain": float(gains.min()),
        "maximum_gain": float(gains.max()),
        "positive_recording_fraction": float(np.mean(gains > 0.0)),
        "ci_lower_95": float(np.quantile(draws, 0.025)),
        "ci_upper_95": float(np.quantile(draws, 0.975)),
        "favorable_bootstrap_fraction": float(np.mean(draws > 0.0)),
        "replicates": int(replicates),
        "seed": int(seed),
    }
    return paired, result


def main() -> None:
    args = parse_args()
    if not 0.5 <= args.inner_fit_fraction < 1.0:
        raise ValueError("inner-fit-fraction must lie in [0.5, 1)")
    if args.bootstrap_replicates <= 0:
        raise ValueError("bootstrap-replicates must be positive")
    contract_root = resolve(args.contract_root)
    adapter_root = resolve(args.adapter_root)
    field_root = resolve(args.field_root)
    increment_root = resolve(args.increment_root)
    field_script = resolve(args.field_script)
    output = resolve(args.out_dir)
    for label, path in (
        ("contract root", contract_root),
        ("adapter root", adapter_root),
        ("field root", field_root),
        ("increment root", increment_root),
        ("field script", field_script),
        ("output", output),
    ):
        refuse_protected_path(path, label)

    contract_path = contract_root / "validation_mechanism_contract.csv"
    tensor_path = contract_root / "mechanism_anchor_tensors.npz"
    adapter_summary_path = adapter_root / "summary.json"
    for path in (
        contract_path,
        tensor_path,
        adapter_summary_path,
        field_root / "summary.json",
        field_root / "environment.json",
        increment_root / "summary.json",
        field_script,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    logger = configure_logger(output / "run.log")

    field_summary = read_json(field_root / "summary.json")
    field_environment = read_json(field_root / "environment.json")
    increment_summary = read_json(increment_root / "summary.json")
    field_manifest_valid, field_manifest_errors = validate_manifest(field_root)
    increment_manifest_valid, increment_manifest_errors = validate_manifest(
        increment_root
    )
    if field_summary.get("decision") != SOURCE_FIELD_GO:
        raise RuntimeError(f"Unexpected field decision: {field_summary.get('decision')}")
    if increment_summary.get("decision") != SOURCE_INCREMENT_GO:
        raise RuntimeError(
            f"Unexpected increment decision: {increment_summary.get('decision')}"
        )
    if not field_manifest_valid:
        raise RuntimeError(f"Field manifest failed: {field_manifest_errors}")
    if not increment_manifest_valid:
        raise RuntimeError(f"Increment manifest failed: {increment_manifest_errors}")
    if not all(bool(value) for value in field_summary["hard_checks"].values()):
        raise RuntimeError("Stage 183 hard checks are incomplete")
    if not all(bool(value) for value in increment_summary["hard_checks"].values()):
        raise RuntimeError("Stage 184 hard checks are incomplete")
    field_script_hash_matches = bool(
        sha256_file(field_script) == str(field_environment.get("script_sha256", ""))
    )
    if not field_script_hash_matches:
        raise RuntimeError(
            "The supplied stage 183 implementation does not match the frozen "
            "source environment hash"
        )

    module = load_field_module(field_script)
    contract = pd.read_csv(contract_path, usecols=list(SAFE_COLUMNS))
    contract = contract.sort_values("tensor_index", kind="mergesort").reset_index(
        drop=True
    )
    if not contract["analysis_scope"].eq("development_validation_only").all():
        raise RuntimeError("Contract contains non-development rows")
    roles = set(contract["development_role"].astype(str).str.lower().unique())
    if roles & {"test", "testing", "lockbox", "protected"}:
        raise RuntimeError("Protected role found in mechanism contract")
    adapter_summary = read_json(adapter_summary_path)
    lam = float(adapter_summary["selected_lambda"])
    nu = float(adapter_summary["selected_nu"])
    if not np.isclose(lam, float(field_summary["frozen_lambda"])):
        raise RuntimeError("Frozen lambda differs from stage 183")
    if not np.isclose(nu, float(field_summary["frozen_nu"])):
        raise RuntimeError("Frozen nu differs from stage 183")

    with np.load(tensor_path, allow_pickle=False) as archive:
        required_tensors = {"M_prev", "U_current_reset", "L_prev", "L_current"}
        if not required_tensors.issubset(archive.files):
            raise KeyError(
                f"Missing tensors: {sorted(required_tensors - set(archive.files))}"
            )
        tensors = {
            name: np.asarray(archive[name], dtype=np.float64)
            for name in required_tensors
        }
    if any(len(values) != len(contract) for values in tensors.values()):
        raise RuntimeError("Tensor/metadata row mismatch")
    responses, forces = module.reconstruct_fields(tensors, lam, nu)
    operators = tensors["L_current"]
    transitions = module.make_transitions(contract)
    fit = transitions.loc[transitions["development_role"].eq("adapter_fit")].copy()
    calibration = transitions.loc[
        transitions["development_role"].eq("adapter_calibration")
    ].copy()
    if fit.empty or calibration.empty:
        raise RuntimeError("Fit and calibration transitions are required")
    inner_train, inner_validation = chronological_inner_split(
        fit, args.inner_fit_fraction
    )
    logger.info(
        "Fit-only grid closure: fit=%d inner_train=%d inner_validation=%d calibration=%d",
        len(fit),
        len(inner_train),
        len(inner_validation),
        len(calibration),
    )

    tuning_rows: list[dict[str, Any]] = []
    for order in ORDER_GRID:
        for alpha in RIDGE_GRID:
            candidate = module.fit_graph_model(
                inner_train, responses, forces, operators, order, alpha
            )
            metrics, recording = module.evaluate_model(
                inner_validation,
                responses,
                lambda source, current=candidate: module.predict_graph_model(
                    current, source, responses, forces, operators
                ),
                "candidate",
            )
            tuning_rows.append(
                {
                    "order": int(order),
                    "alpha": float(alpha),
                    **metrics,
                    "recording_sem_normalized_mse": recording_sem(recording),
                }
            )
    tuning = pd.DataFrame(tuning_rows)
    best = tuning.sort_values(
        ["macro_recording_normalized_mse", "order", "alpha"],
        kind="mergesort",
    ).iloc[0]
    one_se_threshold = float(
        best["macro_recording_normalized_mse"]
        + best["recording_sem_normalized_mse"]
    )
    eligible = tuning.loc[
        tuning["macro_recording_normalized_mse"] <= one_se_threshold + 1.0e-15
    ].copy()
    minimum_order = int(eligible["order"].min())
    selected_row = eligible.loc[eligible["order"].eq(minimum_order)].sort_values(
        ["macro_recording_normalized_mse", "alpha"], kind="mergesort"
    ).iloc[0]
    selected_order = int(selected_row["order"])
    selected_alpha = float(selected_row["alpha"])
    selected_model = module.fit_graph_model(
        fit, responses, forces, operators, selected_order, selected_alpha
    )
    stable_scalar = float(module.fit_stable_scalar(fit, responses))
    order_at_upper_boundary = selected_order == max(ORDER_GRID)
    alpha_at_lower_boundary = selected_alpha == min(RIDGE_GRID)

    predictors = {
        "persistence": lambda source: responses[source],
        "stable_scalar": lambda source: stable_scalar * responses[source],
        "selected_graph_field": lambda source: module.predict_graph_model(
            selected_model, source, responses, forces, operators
        ),
    }
    calibration_metrics: list[dict[str, Any]] = []
    recording_results: dict[str, pd.DataFrame] = {}
    for name, predictor in predictors.items():
        metrics, recording = module.evaluate_model(
            calibration, responses, predictor, name
        )
        calibration_metrics.append(metrics)
        recording_results[name] = recording
    metric_frame = pd.DataFrame(calibration_metrics)
    scalar_metrics = next(
        row for row in calibration_metrics if row["model"] == "stable_scalar"
    )
    graph_metrics = next(
        row
        for row in calibration_metrics
        if row["model"] == "selected_graph_field"
    )
    persistence_metrics = next(
        row for row in calibration_metrics if row["model"] == "persistence"
    )
    pooled_increment = float(
        scalar_metrics["pooled_normalized_mse"]
        - graph_metrics["pooled_normalized_mse"]
    )
    macro_increment = float(
        scalar_metrics["macro_recording_normalized_mse"]
        - graph_metrics["macro_recording_normalized_mse"]
    )
    total_gain = float(
        persistence_metrics["pooled_normalized_mse"]
        - graph_metrics["pooled_normalized_mse"]
    )
    paired, bootstrap = paired_recording_bootstrap(
        recording_results["stable_scalar"],
        recording_results["selected_graph_field"],
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    coefficient = np.asarray(selected_model["coefficient"], dtype=np.float64)
    structural_coefficient_nonzero = bool(np.linalg.norm(coefficient[1:]) > 1.0e-12)
    point_pass = bool(
        pooled_increment > 0.0
        and macro_increment > 0.0
        and bootstrap["positive_recording_fraction"] >= 0.60
        and structural_coefficient_nonzero
    )
    block_pass = bool(bootstrap["ci_lower_95"] > 0.0)
    if point_pass and block_pass and not order_at_upper_boundary:
        decision = "GO_EEG_GRAPH_FIELD_GRID_CLOSED_DEVELOPMENT_ONLY"
    elif point_pass and block_pass:
        decision = "BOUNDARY_EEG_GRAPH_FIELD_ORDER_GRID_REMAINS_OPEN"
    elif point_pass:
        decision = "BOUNDARY_EEG_GRAPH_FIELD_CALIBRATION_GAIN_NOT_BLOCK_STABLE"
    else:
        decision = "BOUNDARY_EEG_GRAPH_FIELD_CALIBRATION_NO_INCREMENT"

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "EEG graph-field fit-only order closure and endpoint-held-out "
            "adapter_calibration replay; no labels, future loss, opened test, "
            "or lockbox performance read"
        ),
        "decision": decision,
        "source_field_decision": field_summary["decision"],
        "source_increment_decision": increment_summary["decision"],
        "selection": {
            "role": "adapter_fit only",
            "policy": (
                "smallest graph order within one recording-level standard error "
                "of the best chronological inner-fit candidate; within that "
                "order choose the lowest inner-fit macro recording nMSE"
            ),
            "order_grid": list(ORDER_GRID),
            "ridge_grid": list(RIDGE_GRID),
            "best_unconstrained_order": int(best["order"]),
            "best_unconstrained_alpha": float(best["alpha"]),
            "best_unconstrained_macro_nmse": float(
                best["macro_recording_normalized_mse"]
            ),
            "best_recording_sem": float(best["recording_sem_normalized_mse"]),
            "one_se_threshold": one_se_threshold,
            "eligible_candidates": int(len(eligible)),
            "selected_order": selected_order,
            "selected_alpha": selected_alpha,
            "order_at_upper_grid_boundary": order_at_upper_boundary,
            "alpha_at_lower_grid_boundary": alpha_at_lower_boundary,
        },
        "frozen_adapter": {"lambda": lam, "nu": nu},
        "stable_scalar": stable_scalar,
        "transition_counts": {
            "adapter_fit": int(len(fit)),
            "inner_train": int(len(inner_train)),
            "inner_validation": int(len(inner_validation)),
            "adapter_calibration": int(len(calibration)),
        },
        "calibration_metrics": calibration_metrics,
        "calibration_graph_increment_over_scalar": {
            "pooled_normalized_mse": pooled_increment,
            "macro_recording_normalized_mse": macro_increment,
            "relative_pooled_gain_over_scalar": float(
                pooled_increment
                / max(float(scalar_metrics["pooled_normalized_mse"]), EPS)
            ),
            "total_pooled_gain_over_persistence": total_gain,
            "graph_share_of_total_pooled_gain": (
                float(pooled_increment / total_gain)
                if abs(total_gain) > EPS
                else float("nan")
            ),
            "macro_recording_cosine_increment": float(
                graph_metrics["macro_recording_cosine"]
                - scalar_metrics["macro_recording_cosine"]
            ),
        },
        "calibration_recording_bootstrap": bootstrap,
        "coefficient_audit": {
            **module.model_to_json(selected_model),
            "structural_coefficient_l2": float(np.linalg.norm(coefficient[1:])),
            "structural_coefficient_nonzero": structural_coefficient_nonzero,
        },
        "hard_checks": {
            "source_field_decision_go": True,
            "source_increment_decision_go": True,
            "source_field_manifest_valid": field_manifest_valid,
            "source_increment_manifest_valid": increment_manifest_valid,
            "stage_183_implementation_hash_matches": field_script_hash_matches,
            "frozen_stage_183_implementation_reused": True,
            "adapter_parameters_preserved": True,
            "selection_uses_adapter_fit_only": True,
            "one_standard_error_policy_predeclared": True,
            "adapter_validation_performance_not_evaluated": True,
            "calibration_not_used_for_selection": True,
            "label_and_future_loss_not_read": True,
            "opened_test_or_lockbox_performance_not_read": True,
        },
        "empirical_checks": {
            "selected_order_not_at_upper_grid_boundary": not order_at_upper_boundary,
            "pooled_calibration_increment_positive": pooled_increment > 0.0,
            "macro_calibration_increment_positive": macro_increment > 0.0,
            "positive_recording_fraction_at_least_0_60": (
                bootstrap["positive_recording_fraction"] >= 0.60
            ),
            "recording_bootstrap_ci_lower_positive": block_pass,
            "structural_coefficient_nonzero": structural_coefficient_nonzero,
        },
        "next_gate": (
            "Freeze the selected graph-field closure and test dynamic "
            "observability through the actual EEG hidden-state and logit maps "
            "without reading labels or future loss."
            if decision == "GO_EEG_GRAPH_FIELD_GRID_CLOSED_DEVELOPMENT_ONLY"
            else
            "Retain the graph-field result as a development boundary and do not "
            "advance to a task-risk claim."
        ),
        "claim_boundary": (
            "This closes a graph-field mechanism on an endpoint-held-out "
            "development role. It is not a clinical-risk result and the opened "
            "EEG V1 boundary remains unchanged."
        ),
    }

    tuning.sort_values(
        ["macro_recording_normalized_mse", "order", "alpha"],
        kind="mergesort",
    ).to_csv(output / "fit_only_order_tuning.csv", index=False)
    metric_frame.to_csv(output / "calibration_model_metrics.csv", index=False)
    paired.to_csv(output / "calibration_paired_recording_metrics.csv", index=False)
    write_json(output / "selected_graph_field_model.json", module.model_to_json(selected_model))
    write_json(output / "summary.json", summary)
    write_json(
        output / "config.json",
        {
            "order_grid": list(ORDER_GRID),
            "ridge_grid": list(RIDGE_GRID),
            "inner_fit_fraction": args.inner_fit_fraction,
            "selection_policy": "smallest order within one SE of fit-only best",
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.bootstrap_seed,
        },
    )
    write_json(
        output / "source_sha256.json",
        {
            "contract_metadata": sha256_file(contract_path),
            "mechanism_tensors": sha256_file(tensor_path),
            "adapter_summary": sha256_file(adapter_summary_path),
            "stage_183_summary": sha256_file(field_root / "summary.json"),
            "stage_184_summary": sha256_file(increment_root / "summary.json"),
            "stage_183_implementation": sha256_file(field_script),
        },
    )
    write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    status = f"""# EEG graph-field order-grid closure v1

Created at: {summary['created_utc']}

Decision: **{decision}**

Selection used only the chronological `adapter_fit` role.  The frozen model was
then evaluated once on the field-prediction endpoint in `adapter_calibration`.
No label, future loss, opened EEG test, or lockbox performance was read.

- Selected order: {selected_order}
- Selected alpha: {selected_alpha:.12g}
- Order at expanded-grid upper boundary: {order_at_upper_boundary}
- Calibration pooled graph increment over scalar: {pooled_increment:.12g}
- Calibration macro graph increment over scalar: {macro_increment:.12g}
- Paired recording bootstrap 95% CI: [{bootstrap['ci_lower_95']:.12g}, {bootstrap['ci_upper_95']:.12g}]
- Positive recording fraction: {bootstrap['positive_recording_fraction']:.12g}

This is an endpoint-held-out development mechanism result, not a natural
clinical-risk or fresh-lockbox result.  The opened EEG V1 boundary is unchanged.
"""
    (output / "FROZEN_STATUS.md").write_text(status, encoding="utf-8")
    logger.info(
        "Decision=%s order=%d alpha=%g increment=%.6g CI=[%.6g, %.6g]",
        decision,
        selected_order,
        selected_alpha,
        macro_increment,
        bootstrap["ci_lower_95"],
        bootstrap["ci_upper_95"],
    )
    manifest: dict[str, str] = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "output_sha256_manifest.json":
            manifest[path.name] = sha256_file(path)
    write_json(output / "output_sha256_manifest.json", manifest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
