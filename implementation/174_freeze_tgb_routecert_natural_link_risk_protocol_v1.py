from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPECTED_ADAPTER_DECISION = (
    "GO_TGB_COMPATIBILITY_POSTERIOR_GRID_CLOSED_DEVELOPMENT_ONLY"
)
EXPECTED_GATE_DECISION = "GO_BUILD_TGB_COMPATIBILITY_POSTERIOR_ADAPTER"
EXPECTED_EXPORT_DECISION = "BOUNDARY_TGB_MECHANISM_GATE_NOT_PASSED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the TGB natural link-risk calibration protocol after the "
            "mechanism gate and compatibility-posterior grid closure. This "
            "program reads protocol metadata only. It never loads a dataset, "
            "negative sampler, future endpoint, or performance table."
        )
    )
    parser.add_argument("--export-root", type=Path, required=True)
    parser.add_argument("--gate-root", type=Path, required=True)
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--ridge-alpha-grid",
        default="0,0.0001,0.001,0.01,0.1,1,10,100",
    )
    parser.add_argument("--calibration-fit-fraction", type=float, default=0.60)
    parser.add_argument(
        "--calibration-select-fraction", type=float, default=0.20
    )
    parser.add_argument(
        "--calibration-holdout-fraction", type=float, default=0.20
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260721)
    parser.add_argument("--moving-block-length-batches", type=int, default=5)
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


def parse_grid(text: str) -> list[float]:
    values = sorted({float(piece.strip()) for piece in text.split(",")})
    if not values or any(value < 0 for value in values):
        raise ValueError("ridge-alpha-grid must be finite and nonnegative")
    return values


def verify_manifest(root: Path) -> tuple[bool, list[str]]:
    manifest_path = root / "output_sha256_manifest.json"
    if not manifest_path.is_file():
        return False, ["missing:output_sha256_manifest.json"]
    manifest = read_json(manifest_path)
    errors: list[str] = []
    for relative, expected in manifest.items():
        target = root / relative
        if not target.is_file():
            errors.append(f"missing:{relative}")
        elif sha256_file(target) != expected:
            errors.append(f"hash:{relative}")
    return not errors, errors


def output_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.name not in {
            "output_sha256_manifest.json",
            "PROTOCOL_EXECUTION_SEAL.sha256",
        }
    }


def main() -> None:
    args = parse_args()
    export_root = args.export_root.expanduser().resolve()
    gate_root = args.gate_root.expanduser().resolve()
    adapter_root = args.adapter_root.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    temporary = output.with_name(output.name + ".tmp")
    for root in (export_root, gate_root, adapter_root):
        if not root.is_dir():
            raise FileNotFoundError(root)
    if output.exists() or temporary.exists():
        raise FileExistsError(
            "Protocol output already exists. A frozen protocol has no "
            "overwrite or rerun path."
        )

    fractions = (
        args.calibration_fit_fraction,
        args.calibration_select_fraction,
        args.calibration_holdout_fraction,
    )
    if any(value <= 0 or value >= 1 for value in fractions):
        raise ValueError("Each calibration fraction must lie in (0,1)")
    if abs(sum(fractions) - 1.0) > 1e-12:
        raise ValueError("Calibration fractions must sum to one")
    if args.bootstrap_replicates < 1000:
        raise ValueError("At least 1000 bootstrap replicates are required")
    if args.moving_block_length_batches < 1:
        raise ValueError("Moving-block length must be positive")
    alpha_grid = parse_grid(args.ridge_alpha_grid)

    export_manifest_ok, export_manifest_errors = verify_manifest(export_root)
    gate_manifest_ok, gate_manifest_errors = verify_manifest(gate_root)
    adapter_manifest_ok, adapter_manifest_errors = verify_manifest(adapter_root)
    export_summary = read_json(export_root / "summary.json")
    gate_summary = read_json(gate_root / "summary.json")
    adapter_summary = read_json(adapter_root / "summary.json")
    adapter_selection = read_json(
        adapter_root / "FROZEN_ADAPTER_SELECTION.json"
    )
    export_config = read_json(export_root / "config.json")
    checkpoint_metadata_path = Path(
        str(export_config["checkpoint_metadata"])
    ).expanduser().resolve()
    checkpoint_path = Path(str(export_config["checkpoint"])).expanduser().resolve()
    checkpoint_metadata = read_json(checkpoint_metadata_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    hard_checks = {
        "source_export_manifest_valid": export_manifest_ok,
        "source_gate_manifest_valid": gate_manifest_ok,
        "source_adapter_manifest_valid": adapter_manifest_ok,
        "source_171_boundary_preserved": export_summary.get("decision")
        == EXPECTED_EXPORT_DECISION,
        "source_172_gate_authorizes_adapter": gate_summary.get("decision")
        == EXPECTED_GATE_DECISION,
        "source_backend_gate_passed": gate_summary.get("backend_passed") is True,
        "source_native_posterior_gate_failed": gate_summary.get(
            "native_posterior_passed"
        )
        is False,
        "adapter_grid_closed": adapter_summary.get("decision")
        == EXPECTED_ADAPTER_DECISION,
        "adapter_lambda_not_at_upper_boundary": adapter_summary.get(
            "lambda_at_upper_grid_boundary"
        )
        is False,
        "adapter_nu_not_at_upper_boundary": adapter_summary.get(
            "nu_at_upper_grid_boundary"
        )
        is False,
        "adapter_all_hard_checks_passed": all(
            bool(value)
            for value in adapter_summary.get("hard_checks", {}).values()
        ),
        "adapter_all_empirical_go_checks_passed": all(
            bool(value)
            for value in adapter_summary.get("empirical_go_checks", {}).values()
        ),
        "adapter_selection_fit_only": adapter_selection.get("selection_role")
        == "adapter_fit only",
        "checkpoint_hash_matches_export": sha256_file(checkpoint_path)
        == export_summary.get("checkpoint_sha256"),
        "checkpoint_is_development_only_frozen": checkpoint_metadata.get(
            "status"
        )
        == "FROZEN_TGB_TGN_DEVELOPMENT_ONLY_NO_TEST_READ",
        "no_dataset_loaded_by_freezer": True,
        "no_negative_sampler_loaded_by_freezer": True,
        "no_validation_performance_read_by_freezer": True,
        "no_protected_performance_read_by_freezer": True,
    }
    if not all(hard_checks.values()):
        failed = [key for key, value in hard_checks.items() if not value]
        raise RuntimeError(f"Refusing protocol freeze; failed checks: {failed}")

    temporary.mkdir(parents=True)
    created = utc_now()
    adapter_lambda = float(adapter_summary["selected_lambda"])
    adapter_nu = float(adapter_summary["selected_nu"])
    batch_size = int(checkpoint_metadata["configuration"]["batch_size"])
    protocol = {
        "created_utc": created,
        "status": "FROZEN_TGB_NATURAL_LINK_RISK_CALIBRATION_PROTOCOL",
        "scope": (
            "tgbl-wiki natural link prediction, validation-only calibration "
            "followed by a separately sealed one-time official evaluation"
        ),
        "evidence_boundary": {
            "mechanism_evidence": "development-only positive-event replay",
            "calibration_evidence": (
                "official validation candidate sets; retrospective because "
                "the checkpoint epoch was already selected on validation MRR"
            ),
            "protected_evidence": (
                "not opened by this protocol freezer and not authorized until "
                "the calibration coefficients and execution seal are frozen"
            ),
            "validation_negative_samples_read_by_this_program": False,
            "protected_signal_read_by_this_program": False,
            "protected_negative_samples_read_by_this_program": False,
            "protected_performance_read_by_this_program": False,
        },
        "frozen_sources": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "export_root": str(export_root),
            "export_summary_sha256": sha256_file(export_root / "summary.json"),
            "gate_root": str(gate_root),
            "gate_summary_sha256": sha256_file(gate_root / "summary.json"),
            "adapter_root": str(adapter_root),
            "adapter_summary_sha256": sha256_file(
                adapter_root / "summary.json"
            ),
            "adapter_selection_sha256": sha256_file(
                adapter_root / "FROZEN_ADAPTER_SELECTION.json"
            ),
        },
        "frozen_inference": {
            "native_model": "official frozen TGB TGN",
            "batch_size": batch_size,
            "history_update_order": (
                "score each chronological batch from pre-event memory and "
                "history graph, then update memory and neighbor state"
            ),
            "transport": (
                "rectangular partial identity on surviving global node IDs; "
                "zero initialization for born active nodes"
            ),
            "operator": "exact frozen nonlinear TransformerConv route",
            "posterior_subspace": (
                "orthonormal span(native TGN update, exact compatibility VJP)"
            ),
            "posterior_objective": (
                "0.5||Delta-Delta_native||^2 + lambda/2||Delta||^2 + "
                "nu/2||Omega+JDelta||^2"
            ),
            "lambda": adapter_lambda,
            "nu": adapter_nu,
            "Pi": "identity route-embedding geometry",
            "same_lambda_nonstructural_control": {
                "lambda": adapter_lambda,
                "nu": 0.0,
            },
            "native_control": {"lambda": 0.0, "nu": 0.0},
        },
        "candidate_set_scoring": {
            "positive": "observed destination for each source-time query",
            "negatives": "official split-specific fixed negative destinations",
            "link_score": "frozen LinkPredictor logit",
            "balanced_log_loss": (
                "0.5*softplus(-positive_logit) + "
                "0.5*mean(softplus(negative_logits))"
            ),
            "balanced_brier": (
                "0.5*(1-sigmoid(positive_logit))^2 + "
                "0.5*mean(sigmoid(negative_logits)^2)"
            ),
            "reciprocal_rank": (
                "one divided by one plus the number of negative logits "
                "not smaller than the positive logit; stable tie policy"
            ),
        },
        "primary_algorithm_claims": [
            {
                "name": "structural_proper_score_gain",
                "contrast": (
                    "same-lambda nonstructural balanced log loss minus "
                    "ROUTECERT posterior balanced log loss"
                ),
                "favorable_direction": "positive",
            },
            {
                "name": "full_algorithm_proper_score_gain",
                "contrast": (
                    "native TGN balanced log loss minus ROUTECERT posterior "
                    "balanced log loss"
                ),
                "favorable_direction": "positive",
            },
        ],
        "secondary_algorithm_endpoints": [
            "balanced Brier score",
            "official reciprocal rank and MRR",
            "prediction-change magnitude",
            "posterior stationarity",
            "posterior bound coverage",
        ],
        "certificate_scores": {
            "primary": (
                "RMS native-to-ROUTECERT posterior correction over active "
                "node-memory entries"
            ),
            "theory_secondary": (
                "projected gradient norm divided by projected minimum "
                "Gauss-Newton curvature"
            ),
            "mechanism_secondary": [
                "RMS exact nonlinear route defect",
                "RMS exact compatibility pullback",
                "actual native-minus-posterior bridge improvement",
            ],
        },
        "risk_models": {
            "primary_target": "native TGN per-query balanced log loss",
            "baseline_features": [
                "candidate-score softmax entropy",
                "top1-minus-top2 candidate-score margin",
                "maximum candidate softmax probability",
                "source active-neighborhood size",
                "batch event count",
            ],
            "augmented_features": [
                "all baseline features",
                "primary posterior-correction certificate",
            ],
            "secondary_augmented_features": [
                "all baseline features",
                "all predeclared certificate scores",
            ],
            "model": "standardized ridge with unpenalized intercept",
            "ridge_alpha_grid": alpha_grid,
            "standardization": "fit partition only; zero-scale fallback to one",
        },
        "validation_calibration": {
            "ordering": "strict chronological batch order",
            "fit_fraction": fractions[0],
            "select_fraction": fractions[1],
            "holdout_fraction": fractions[2],
            "fit_use": "fit standardization and coefficients for every alpha",
            "select_use": "select alpha separately for each frozen model",
            "holdout_use": (
                "single development-only comparison; no endpoint, feature, "
                "score, or model change afterward"
            ),
            "claim_status": (
                "development screen only, never called a fresh lockbox"
            ),
        },
        "selective_risk": {
            "sort_direction": "ascending predicted risk",
            "coverages": [0.2, 0.5, 0.8],
            "aurc_grid": "all attainable holdout prefixes",
            "tie_policy": (
                "stable chronological query index after ascending score"
            ),
        },
        "dependent_inference": {
            "unit": "chronological batch",
            "moving_block_length_batches": args.moving_block_length_batches,
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.bootstrap_seed,
            "primary_family": [
                "structural_proper_score_gain",
                "risk_model_log_loss_gain",
            ],
            "primary_multiplicity": "Holm family-wise correction",
            "secondary_multiplicity": "Benjamini-Hochberg",
        },
        "calibration_go_conditions_before_execution_seal": {
            "all_tensor_and_replay_contracts_pass": True,
            "all_posterior_solves_converge": True,
            "posterior_bound_violations": 0,
            "structural_log_loss_gain_point_direction": "positive",
            "augmented_risk_model_log_loss_gain_point_direction": "positive",
            "augmented_risk_model_aurc_delta_direction": "negative",
            "no_protected_asset_read": True,
        },
        "one_time_evaluation_claims": {
            "primary_1": (
                "ROUTECERT posterior improves balanced log loss over the "
                "same-lambda nonstructural posterior"
            ),
            "primary_2": (
                "certificate-augmented risk prediction improves held-out "
                "risk-model log loss and selective AURC over output controls"
            ),
            "secondary": [
                "ROUTECERT posterior versus native TGN balanced log loss",
                "balanced Brier score",
                "MRR",
                "risk at 20, 50, and 80 percent coverage",
            ],
            "forbidden": [
                "deployment-ready guarantee",
                "universal superiority over confidence",
                "certificate alone identifies optimal action",
            ],
        },
        "hard_checks": hard_checks,
    }
    (temporary / "FROZEN_PROTOCOL.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    source_hashes = {
        "protocol_freezer": sha256_file(Path(__file__).resolve()),
        "export_summary": sha256_file(export_root / "summary.json"),
        "gate_summary": sha256_file(gate_root / "summary.json"),
        "adapter_summary": sha256_file(adapter_root / "summary.json"),
        "adapter_selection": sha256_file(
            adapter_root / "FROZEN_ADAPTER_SELECTION.json"
        ),
        "checkpoint": sha256_file(checkpoint_path),
        "checkpoint_metadata": sha256_file(checkpoint_metadata_path),
    }
    (temporary / "source_sha256.json").write_text(
        json.dumps(source_hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    status_lines = [
        "# TGB ROUTECERT natural link-risk protocol v1",
        "",
        f"Frozen at: {created}",
        "",
        "Decision: **FROZEN_VALIDATION_CALIBRATION_PROTOCOL_DO_NOT_RETUNE**",
        "",
        f"- Adapter lambda: {adapter_lambda:.12g}",
        f"- Adapter nu: {adapter_nu:.12g}",
        f"- Frozen TGN batch size: {batch_size}",
        f"- Ridge alpha grid: {alpha_grid}",
        f"- Calibration fractions: {fractions}",
        f"- Bootstrap replicates: {args.bootstrap_replicates}",
        f"- Moving-block length: {args.moving_block_length_batches} batches",
        "- Validation performance read by this freezer: False",
        "- Protected performance read by this freezer: False",
        "",
        "Primary algorithm endpoint: balanced candidate-set log loss.",
        "Primary reliability endpoint: certificate-complementary prediction",
        "of native TGN link loss and the resulting selective-risk AURC.",
        "",
        "This protocol does not authorize protected evaluation. A separate",
        "execution seal may be created only after validation calibration has",
        "frozen all coefficients, thresholds, and normalizers.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    warning_lines = [
        "# Protected evaluation remains closed",
        "",
        "Do not load protected negative samples or compute protected metrics.",
        "The next authorized stage is validation-only calibration under",
        "FROZEN_PROTOCOL.json. It must emit frozen coefficients and a complete",
        "hash manifest before a one-time execution seal can be created.",
    ]
    (temporary / "PROTECTED_EVALUATION_DO_NOT_OPEN.md").write_text(
        "\n".join(warning_lines) + "\n", encoding="utf-8"
    )
    manifest = output_manifest(temporary)
    (temporary / "output_sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    protocol_hash = sha256_file(temporary / "FROZEN_PROTOCOL.json")
    final_protocol_path = output / "FROZEN_PROTOCOL.json"
    (temporary / "PROTOCOL_EXECUTION_SEAL.sha256").write_text(
        f"{protocol_hash}  {final_protocol_path}\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    print(json.dumps(protocol, indent=2, sort_keys=True))
    print("Output:", output)


if __name__ == "__main__":
    main()
