from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYNTHETIC = (
    ROOT / "results" / "synthetic" / "intertwining_theorem_suite_v4_e1_e6"
)
DEFAULT_TRAFFIC = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_manuscript_evidence_frozen"
)
DEFAULT_EEG_AUDIT = ROOT / "results" / "eeg_model_mechanism_alignment_audit_v1"
DEFAULT_EEG_ADAPTER = ROOT / "results" / "eeg_convex_routecert_adapter_v1"
DEFAULT_EEG_GROUNDED = ROOT / "results" / "eeg_grounded_semireal_routecert_v1"
DEFAULT_EEG_V1 = ROOT / "results" / "eeg_intertwining_test_replay_v1"
DEFAULT_OUT = ROOT / "results" / "routecert_v4_cross_experiment_evidence_frozen"

THEORY_EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a frozen Theory V4 claim-evidence matrix from summary-level "
            "synthetic, traffic, and EEG artifacts. No raw signal, episode, "
            "test prediction, or lockbox model is opened or recomputed."
        )
    )
    parser.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC)
    parser.add_argument("--traffic-root", type=Path, default=DEFAULT_TRAFFIC)
    parser.add_argument("--eeg-audit-root", type=Path, default=DEFAULT_EEG_AUDIT)
    parser.add_argument("--eeg-adapter-root", type=Path, default=DEFAULT_EEG_ADAPTER)
    parser.add_argument("--eeg-grounded-root", type=Path, default=DEFAULT_EEG_GROUNDED)
    parser.add_argument("--eeg-v1-root", type=Path, default=DEFAULT_EEG_V1)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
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
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def verify_manifest(root: Path) -> tuple[str, dict[str, str]]:
    csv_path = root / "output_sha256.csv"
    json_path = root / "output_sha256_manifest.json"
    entries: list[tuple[str, str]] = []
    manifest_type: str
    if csv_path.exists():
        table = pd.read_csv(csv_path)
        if not {"file", "sha256"}.issubset(table.columns):
            raise RuntimeError(f"Malformed SHA256 CSV: {csv_path}")
        entries = [(str(row.file), str(row.sha256)) for row in table.itertuples()]
        manifest_type = "output_sha256.csv"
    elif json_path.exists():
        payload = read_json(json_path)
        entries = [(str(name), str(value)) for name, value in payload.items()]
        manifest_type = "output_sha256_manifest.json"
    else:
        raise FileNotFoundError(f"No supported output manifest in {root}")
    verified: dict[str, str] = {}
    for name, expected in entries:
        path = root / name
        if not path.exists():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"Hash mismatch: {path}")
        verified[name] = actual
    return manifest_type, verified


def finite(value: Any, default: float = np.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def main() -> None:
    args = parse_args()
    roots = {
        "synthetic": resolve(args.synthetic_root),
        "traffic": resolve(args.traffic_root),
        "eeg_audit": resolve(args.eeg_audit_root),
        "eeg_adapter": resolve(args.eeg_adapter_root),
        "eeg_grounded": resolve(args.eeg_grounded_root),
        "eeg_v1": resolve(args.eeg_v1_root),
    }
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(
            "Cross-experiment evidence output already exists and cannot be replaced: "
            f"{out_dir}, {temporary}"
        )

    files = {
        "synthetic": roots["synthetic"] / "summary.json",
        "traffic": roots["traffic"] / "summary.json",
        "traffic_primary": roots["traffic"] / "table_primary_lockbox.csv",
        "eeg_audit": roots["eeg_audit"] / "summary.json",
        "eeg_gate": roots["eeg_audit"] / "mechanism_gate_decision.json",
        "eeg_adapter": roots["eeg_adapter"] / "summary.json",
        "eeg_grounded": roots["eeg_grounded"] / "summary.json",
        "eeg_v1": roots["eeg_v1"] / "final_test_replay_report.json",
    }
    for path in files.values():
        if not path.exists():
            raise FileNotFoundError(path)

    manifests: dict[str, dict[str, Any]] = {}
    for name, root in roots.items():
        manifest_type, verified = verify_manifest(root)
        manifests[name] = {
            "root": str(root),
            "manifest": manifest_type,
            "files_verified": len(verified),
        }

    synthetic = read_json(files["synthetic"])
    traffic = read_json(files["traffic"])
    traffic_primary = pd.read_csv(files["traffic_primary"])
    eeg_audit = read_json(files["eeg_audit"])
    eeg_gate = read_json(files["eeg_gate"])
    eeg_adapter = read_json(files["eeg_adapter"])
    eeg_grounded = read_json(files["eeg_grounded"])
    eeg_v1 = read_json(files["eeg_v1"])

    hard_checks: dict[str, bool] = {
        "all_manifests_verified": all(
            value["files_verified"] > 0 for value in manifests.values()
        ),
        "synthetic_overall_pass": bool(synthetic.get("passed")),
        "synthetic_e1_e6_present": all(name in synthetic for name in THEORY_EXPERIMENTS),
        "synthetic_e1_e6_pass": all(
            bool(synthetic.get(name, {}).get("passed")) for name in THEORY_EXPERIMENTS
        ),
        "traffic_manuscript_frozen": traffic.get("status")
        == "MANUSCRIPT_EVIDENCE_FROZEN",
        "traffic_all_primary_pass": bool(traffic.get("all_primary_passed")),
        "traffic_five_primary_rows": int(traffic.get("primary_rows", -1)) == 5,
        "eeg_gate_go_reuse": eeg_gate.get("decision") == "GO_REUSE_OLD_MODEL",
        "eeg_gate_all_checks": all(
            bool(value) for value in eeg_gate.get("checks", {}).values()
        ),
        "eeg_audit_summary_agrees": eeg_audit.get("decision")
        == "GO_REUSE_OLD_MODEL",
        "eeg_adapter_zero_posterior_violations": int(
            eeg_adapter.get("posterior_bound_violations", -1)
        )
        == 0,
        "eeg_adapter_is_exploratory": "Exploratory" in str(
            eeg_adapter.get("evidence_status", "")
        ),
        "eeg_grounded_pass": bool(eeg_grounded.get("passed")),
        "eeg_grounded_zero_posterior_violations": int(
            eeg_grounded.get("posterior_bound_violations", -1)
        )
        == 0,
        "eeg_v1_not_fresh_lockbox": "not a fresh lockbox" in str(
            eeg_v1.get("status", "")
        ).lower(),
        "eeg_v1_primary_not_passed": not bool(
            eeg_v1.get("success_rules", {}).get("all_primary_rules_pass", True)
        ),
    }
    if not all(hard_checks.values()):
        failures = [name for name, passed in hard_checks.items() if not passed]
        raise RuntimeError(f"Cross-experiment hard checks failed: {failures}")

    e1 = synthetic["E1"]
    e2 = synthetic["E2"]
    e3 = synthetic["E3"]
    e4 = synthetic["E4"]
    e5 = synthetic["E5"]
    e6 = synthetic["E6"]
    grounded_checks = eeg_grounded.get("checks", {})
    mechanism_chain = {
        str(row["regime"]): row for row in eeg_grounded.get("mechanism_chain", [])
    }
    traffic_lookup = traffic_primary.set_index("result")

    claim_rows = [
        {
            "claim_id": "C1",
            "claim": "Legal transport is exact and coordinate-covariant; raw drift can be nonzero.",
            "theory_evidence": "E1 exact transport, covariance, heat-semigroup, and UID-boundary checks",
            "synthetic_status": "PASS",
            "grounded_real_status": "EEG semi-real pure transport PASS",
            "primary_statistic": "E1 failures=0; EEG pure-transport omega=0 and posterior displacement≈0",
            "evidence_level": "theorem_acceptance_plus_grounded_mechanism",
            "paper_status": "MAIN_CLAIM",
        },
        {
            "claim_id": "C2",
            "claim": "Entity-level defect is minimax non-identifiable from anonymous snapshots alone.",
            "theory_evidence": "E2 two-world minimax lower bound",
            "synthetic_status": "PASS",
            "grounded_real_status": "matched natural entity-level consequence not frozen",
            "primary_statistic": (
                f"min separation={finite(e2.get('omega_separation_min')):.4f}; "
                f"anonymous-stable error gap={finite(e2.get('matched_anonymous_minus_stable_error')):.4f}"
            ),
            "evidence_level": "theorem_acceptance",
            "paper_status": "MAIN_THEOREM_EMPIRICAL_STRESS_PENDING",
        },
        {
            "claim_id": "C3",
            "claim": "L/P/mu/Pi/nu estimation errors propagate through D, omega, and z under explicit bounds.",
            "theory_evidence": "E3 full perturbation chain",
            "synthetic_status": "PASS",
            "grounded_real_status": "traffic numeric reconstruction PASS; statistical graph/state budget pending",
            "primary_statistic": (
                f"violations={int(e3.get('bound_violations', -1))}; "
                f"generic slope={finite(e3.get('generic_D_slope_median')):.4f}; "
                f"cancelling slope={finite(e3.get('cancelling_D_slope_median')):.4f}"
            ),
            "evidence_level": "theorem_acceptance_plus_conditional_numeric_audit",
            "paper_status": "MAIN_CLAIM_WITH_CONDITIONAL_BOUNDARY",
        },
        {
            "claim_id": "C4",
            "claim": "Mechanism-aligned structural gradient controls posterior displacement subject to curvature and cancellation.",
            "theory_evidence": "E4 quadratic/nonquadratic posterior and necessity map",
            "synthetic_status": "PASS",
            "grounded_real_status": "EEG mechanism gate GO and grounded semi-real chain PASS",
            "primary_statistic": (
                f"E4 failures={int(e4.get('failures', -1))}; "
                f"EEG local z→displacement rho="
                f"{finite(mechanism_chain.get('local_repair', {}).get('z_to_displacement_spearman')):.4f}"
            ),
            "evidence_level": "theorem_acceptance_plus_grounded_mechanism",
            "paper_status": "MAIN_CLAIM",
        },
        {
            "claim_id": "C5",
            "claim": "The calibrated horizon certificate bounds loss displacement and complements confidence under aligned conditions.",
            "theory_evidence": "E5 horizon risk certificate",
            "synthetic_status": "PASS",
            "grounded_real_status": "fresh exact-internal METR-LA lockbox PASS",
            "primary_statistic": (
                f"E5 displacement/total violations="
                f"{int(e5.get('displacement_bound_violations', -1))}/"
                f"{int(e5.get('total_risk_bound_violations', -1))}; "
                f"traffic AURC reduction="
                f"{finite(traffic_lookup.loc['model_complementarity_aurc', 'relative_reduction_percent']):.1f}%"
            ),
            "evidence_level": "theorem_acceptance_plus_fresh_conditional_lockbox",
            "paper_status": "MAIN_EMPIRICAL_CLAIM",
        },
        {
            "claim_id": "C6",
            "claim": "Reliability does not identify optimal action utility.",
            "theory_evidence": "E6 paired loss-swap non-implication",
            "synthetic_status": "PASS",
            "grounded_real_status": "natural action AUC intentionally unconstrained",
            "primary_statistic": (
                f"paired action accuracy={finite(e6.get('paired_certificate_only_action_accuracy')):.3f}; "
                f"failure AUC={finite(e6.get('failure_prediction_auc')):.3f}"
            ),
            "evidence_level": "theorem_acceptance",
            "paper_status": "MAIN_BOUNDARY_CLAIM",
        },
        {
            "claim_id": "M1",
            "claim": "Operator, node state, equivariance, and hidden-update alignment are empirically admissible in the frozen EEG model.",
            "theory_evidence": "Theory V4 mechanism-alignment gate",
            "synthetic_status": "not applicable",
            "grounded_real_status": "GO_REUSE_OLD_MODEL",
            "primary_statistic": (
                f"graph hidden effect={finite(eeg_gate.get('statistics', {}).get('graph_hidden_median_relative_effect')):.4f}; "
                f"defect-hidden rho={finite(eeg_gate.get('statistics', {}).get('defect_hidden_pooled_spearman')):.4f}"
            ),
            "evidence_level": "development_validation_mechanism_audit",
            "paper_status": "SUPPORTING_MECHANISM_RESULT",
        },
        {
            "claim_id": "B1",
            "claim": "A raw-feature proxy on an output-coupled EEG endpoint need not complement uncertainty.",
            "theory_evidence": "mechanism-alignment necessity boundary",
            "synthetic_status": "not applicable",
            "grounded_real_status": "EEG V1 negative boundary",
            "primary_statistic": (
                f"certificate rho={finite(eeg_v1.get('primary_results', {}).get('certificate_spearman')):.4f}; "
                f"uncertainty rho={finite(eeg_v1.get('primary_results', {}).get('uncertainty_spearman')):.4f}"
            ),
            "evidence_level": "previously_analyzed_heldout_boundary",
            "paper_status": "BOUNDARY_RESULT_NOT_POSITIVE_CLAIM",
        },
        {
            "claim_id": "B2",
            "claim": "ROUTECERT superiority to raw graph drift is not established.",
            "theory_evidence": "novelty/empirical boundary",
            "synthetic_status": "not applicable",
            "grounded_real_status": "traffic head-to-head non-significant",
            "primary_statistic": "raw-drift non-claim frozen before and after lockbox",
            "evidence_level": "fresh_lockbox_boundary",
            "paper_status": "MANDATORY_NON_CLAIM",
        },
        {
            "claim_id": "P1",
            "claim": "Deployment-ready natural-domain risk control.",
            "theory_evidence": "requires statistical operator/state error and natural reference-risk validation",
            "synthetic_status": "not sufficient",
            "grounded_real_status": "PENDING",
            "primary_statistic": "not established",
            "evidence_level": "pending",
            "paper_status": "FORBIDDEN_CLAIM",
        },
    ]
    claim_table = pd.DataFrame(claim_rows)

    domain_rows = [
        {
            "domain": "synthetic",
            "mechanism_alignment": "exact by construction",
            "evidence_status": "E1-E6 all pass",
            "confirmatory_level": "theorem numerical acceptance",
            "positive_claim": "all stated theorem checks",
            "mandatory_boundary": "iid finite-sample UCB is not a time-series bootstrap guarantee",
        },
        {
            "domain": "traffic",
            "mechanism_alignment": "exact-internal L, P=I, mu, Pi, z, curvature",
            "evidence_status": "fresh one-time lockbox pass",
            "confirmatory_level": "grounded semi-real conditional lockbox",
            "positive_claim": "confidence/current-control complementarity",
            "mandatory_boundary": "not superior to raw drift; not natural deployment",
        },
        {
            "domain": "EEG mechanism audit",
            "mechanism_alignment": "operator/state/equivariance/hidden-update gate passed",
            "evidence_status": "development-validation GO_REUSE_OLD_MODEL",
            "confirmatory_level": "mechanism admissibility",
            "positive_claim": "existing model is eligible for aligned experiments",
            "mandatory_boundary": "not future-risk efficacy",
        },
        {
            "domain": "EEG grounded semi-real",
            "mechanism_alignment": "convex posterior with exact state/operator",
            "evidence_status": "mechanism-chain pass",
            "confirmatory_level": "theorem-aligned mechanism validation",
            "positive_claim": "omega→z→displacement→posterior-excess chain",
            "mandatory_boundary": "posterior-objective excess is not clinical loss",
        },
        {
            "domain": "EEG natural V1",
            "mechanism_alignment": "proxy state/operator and action-relative endpoint",
            "evidence_status": "negative boundary",
            "confirmatory_level": "previously analyzed held-out replay",
            "positive_claim": "none",
            "mandatory_boundary": "must not be retuned or relabeled as a fresh lockbox",
        },
        {
            "domain": "EEG natural V2",
            "mechanism_alignment": "adapter frozen; horizon multiplier/statistical budget incomplete",
            "evidence_status": "exploratory validation only",
            "confirmatory_level": "pending untouched subject/recording",
            "positive_claim": "none yet",
            "mandatory_boundary": "no natural future-risk claim",
        },
    ]
    domain_table = pd.DataFrame(domain_rows)

    inventory_rows = [
        {
            "mainpaper_item": "Theory verification figure",
            "source": "synthetic E1/E3/E4/E5",
            "status": "READY",
            "content": "transport exactness; perturbation slopes; posterior/risk bound coverage",
        },
        {
            "mainpaper_item": "Anonymous identifiability theorem",
            "source": "synthetic E2 plus Theory V4 proof",
            "status": "READY_THEOREM",
            "content": "minimax two-world lower bound; natural matched stress still optional",
        },
        {
            "mainpaper_item": "Traffic lockbox table/curve",
            "source": "traffic manuscript evidence",
            "status": "READY",
            "content": "MSE/AURC/risk@50 complementarity and direct confidence comparison",
        },
        {
            "mainpaper_item": "EEG mechanism result",
            "source": "mechanism gate plus grounded semi-real",
            "status": "READY_SUPPORTING",
            "content": "real node state/operator gate and controlled causal chain",
        },
        {
            "mainpaper_item": "External-validity boundary",
            "source": "EEG V1",
            "status": "READY_BOUNDARY",
            "content": "misaligned proxy does not beat strongly output-coupled uncertainty",
        },
        {
            "mainpaper_item": "Natural deployment claim",
            "source": "none",
            "status": "FORBIDDEN",
            "content": "statistical graph/state budget and untouched natural lockbox absent",
        },
    ]
    inventory_table = pd.DataFrame(inventory_rows)

    temporary.mkdir(parents=True, exist_ok=False)
    claim_table.to_csv(temporary / "claim_evidence_matrix.csv", index=False)
    domain_table.to_csv(temporary / "domain_evidence_matrix.csv", index=False)
    inventory_table.to_csv(temporary / "mainpaper_result_inventory.csv", index=False)
    pd.DataFrame(
        [{"check": key, "passed": value} for key, value in hard_checks.items()]
    ).to_csv(temporary / "hard_checks.csv", index=False)
    write_json(temporary / "source_manifest_audit.json", manifests)

    latex_lines = [
        r"\begin{tabular}{p{0.06\linewidth}p{0.36\linewidth}p{0.18\linewidth}p{0.26\linewidth}}",
        r"\toprule",
        r"ID & Claim & Status & Evidence \\",
        r"\midrule",
    ]
    for row in claim_rows:
        status = str(row["paper_status"]).replace("_", r"\_")
        claim = str(row["claim"]).replace("%", r"\%").replace("→", r"$\to$")
        evidence = str(row["primary_statistic"]).replace("%", r"\%").replace("→", r"$\to$")
        latex_lines.append(
            f"{row['claim_id']} & {claim} & {status} & {evidence} \\\\"
        )
    latex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (temporary / "table_claim_evidence.tex").write_text(
        "\n".join(latex_lines) + "\n", encoding="utf-8"
    )

    boundary_lines = [
        "# ROUTECERT V4 final claim boundary",
        "",
        f"Frozen at: {utc_now()}",
        "",
        "## Claims supported for the main paper",
        "",
        "1. Legal transport exactness, coordinate covariance, and the UID boundary.",
        "2. Minimax non-identifiability of entity-level defect from anonymous snapshots.",
        "3. Explicit perturbation propagation from L/P/mu/Pi/nu to D, omega, and z.",
        "4. Mechanism-aligned posterior displacement with nullspace, cancellation, and curvature boundaries.",
        "5. Horizon risk certification and confidence complementarity on the fresh exact-internal traffic lockbox.",
        "6. Reliability-utility non-implication under paired loss swaps.",
        "7. EEG mechanism admissibility and grounded controlled-chain validation.",
        "",
        "## Mandatory negative and conditional statements",
        "",
        "- ROUTECERT was not significantly better than raw graph drift in the frozen traffic head-to-head.",
        "- EEG V1 did not provide meaningful incremental value over output uncertainty.",
        "- EEG grounded semi-real excess is a posterior-objective quantity, not clinical loss.",
        "- Natural graph/state estimation error remains unbudgeted in the real domains.",
        "- No deployment-ready natural-domain guarantee has been established.",
        "- Reliability does not determine the best action; natural action AUC need not equal 0.5.",
        "",
        "## Abstract-safe empirical sentence",
        "",
        "On a fresh exact-internal METR-LA-grounded semi-real lockbox, ROUTECERT complemented frozen confidence and current-state controls, reducing continuous-loss MSE by 14.6%, AURC by 51.5%, and risk at 50% coverage by 77.4%; a mechanism-misaligned EEG proxy provides a complementary negative boundary.",
    ]
    (temporary / "FINAL_CLAIM_BOUNDARY.md").write_text(
        "\n".join(boundary_lines) + "\n", encoding="utf-8"
    )

    skeleton_lines = [
        "# AAAI main-paper result skeleton",
        "",
        "## Result 1: theorem acceptance",
        "",
        "E1--E6 passed all predeclared numerical checks: exact transport/covariance, minimax anonymous non-identifiability, complete perturbation bounds, posterior necessity cases, horizon risk bounds, and reliability-utility non-implication.",
        "",
        "## Result 2: fresh aligned traffic lockbox",
        "",
        "Adding ROUTECERT to confidence/current controls reduced MSE by 14.6%, AURC by 51.5%, and risk@50 by 77.4%. Direct ROUTECERT reduced AURC by 81.4% and risk@50 by 90.3% relative to confidence. All five frozen comparisons had favorable block-bootstrap intervals and Holm-adjusted p=0.0009998.",
        "",
        "## Result 3: mechanism alignment matters",
        "",
        "The frozen EEG architecture exposed an 18x64 retrieve state, responded materially to its internally normalized adjacency, was permutation-compatible, and passed defect-to-hidden-update alignment. An EEG-grounded semi-real posterior then exhibited the full omega-to-z-to-displacement-to-excess chain with zero posterior-bound violations.",
        "",
        "## Result 4: external-validity boundary",
        "",
        "A prior EEG proxy based on raw-feature compatibility failed to complement a strongly output-coupled uncertainty baseline. This negative result is retained: compatibility becomes operational only when operator, evidence state, posterior update, and failure endpoint share the same mechanism.",
        "",
        "## Limitations sentence",
        "",
        "The real-domain evidence is conditional on frozen model-internal operators and states; statistical graph/state estimation error and natural deployment guarantees remain open, and the certificate does not identify optimal action utility.",
    ]
    (temporary / "AAAI_RESULT_SKELETON.md").write_text(
        "\n".join(skeleton_lines) + "\n", encoding="utf-8"
    )

    summary = {
        "created_utc": utc_now(),
        "status": "ROUTECERT_V4_CROSS_EXPERIMENT_EVIDENCE_FROZEN",
        "synthetic_e1_e6_pass": True,
        "traffic_fresh_lockbox_pass": True,
        "eeg_mechanism_gate": "GO_REUSE_OLD_MODEL",
        "eeg_grounded_mechanism_pass": True,
        "eeg_v1_status": "negative boundary; not fresh",
        "natural_deployment_status": "not established",
        "claims": len(claim_table),
        "main_claims": int(claim_table["paper_status"].str.startswith("MAIN").sum()),
        "mandatory_nonclaims": ["B2", "P1"],
        "source_manifests": manifests,
    }
    write_json(temporary / "summary.json", summary)
    manifest_rows = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            manifest_rows.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(
        temporary / "output_sha256.csv", index=False
    )
    os.replace(temporary, out_dir)
    print((out_dir / "FINAL_CLAIM_BOUNDARY.md").read_text(encoding="utf-8"))
    print("\nCLAIM MATRIX\n")
    print(claim_table.to_string(index=False))
    print("\nOutput:", out_dir)


if __name__ == "__main__":
    main()
