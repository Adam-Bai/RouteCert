from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCKBOX_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_once_n480"
)
DEFAULT_SEAL_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_execution_seal"
)
DEFAULT_PROTOCOL_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_protocol_frozen"
)
DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_final_frozen"
)

PRIMARY_COMPARISONS = (
    "delta_mse_augmented_minus_core",
    "delta_aurc_augmented_minus_core",
    "delta_risk50_augmented_minus_core",
    "delta_direct_aurc_routecert_minus_confidence",
    "delta_direct_risk50_routecert_minus_confidence",
)

POSITIVE_IS_FAVORABLE = {
    "delta_auc_augmented_minus_core",
    "delta_ap_augmented_minus_core",
}

EXPECTED_ROWS = 480
EXPECTED_ID_START = 1440
EXPECTED_ID_END = 1919
EXPECTED_REGIME_COUNT = 160
EXPECTED_BOOTSTRAP_REPLICATES = 5000
EXPECTED_BOOTSTRAP_SEED = 20260720
EXPECTED_BLOCK_LENGTH = 22
NUMERIC_TOLERANCE = 2e-5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only audit and final freeze of the completed Traffic "
            "ROUTECERT V4 lockbox. This program never regenerates episodes, "
            "refits models, changes thresholds, or rewrites the source result."
        )
    )
    parser.add_argument("--lockbox-root", type=Path, default=DEFAULT_LOCKBOX_ROOT)
    parser.add_argument("--seal-root", type=Path, default=DEFAULT_SEAL_ROOT)
    parser.add_argument("--protocol-root", type=Path, default=DEFAULT_PROTOCOL_ROOT)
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
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def verify_csv_manifest(root: Path) -> dict[str, str]:
    manifest_path = root / "output_sha256.csv"
    table = pd.read_csv(manifest_path)
    if not {"file", "sha256"}.issubset(table.columns):
        raise RuntimeError(f"Malformed SHA256 manifest: {manifest_path}")
    verified: dict[str, str] = {}
    for row in table.itertuples(index=False):
        path = root / str(row.file)
        if not path.exists():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != str(row.sha256):
            raise RuntimeError(
                f"Hash mismatch: {path}: expected={row.sha256} actual={actual}"
            )
        verified[path.name] = actual
    return verified


def corrected_bootstrap_summary(replicates: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in (value for value in replicates.columns if value != "replicate"):
        values = pd.to_numeric(replicates[column], errors="coerce").dropna().to_numpy(
            dtype=np.float64
        )
        if len(values) == 0:
            raise RuntimeError(f"No finite bootstrap values: {column}")
        positive = column in POSITIVE_IS_FAVORABLE
        if positive:
            favorable = values > 0.0
            unfavorable_count = int(np.sum(values <= 0.0))
            direction = "positive"
        else:
            favorable = values < 0.0
            unfavorable_count = int(np.sum(values >= 0.0))
            direction = "negative"
        rows.append(
            {
                "comparison": column,
                "family": "primary" if column in PRIMARY_COMPARISONS else "secondary",
                "favorable_direction": direction,
                "n_valid": int(len(values)),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "ci_lower_95": float(np.quantile(values, 0.025)),
                "ci_upper_95": float(np.quantile(values, 0.975)),
                "favorable_fraction": float(np.mean(favorable)),
                "p_one_sided_direction_corrected": float(
                    (unfavorable_count + 1) / (len(values) + 1)
                ),
                "inference_status": (
                    "frozen_primary_unchanged"
                    if column in PRIMARY_COMPARISONS
                    else "descriptive_secondary_no_multiplicity_claim"
                ),
            }
        )
    return pd.DataFrame(rows)


def metric_value(table: pd.DataFrame, key: str, column: str) -> float:
    selected = table.loc[table.iloc[:, 0].astype(str) == key, column]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one row for {key} in {column}")
    return float(selected.iloc[0])


def main() -> None:
    args = parse_args()
    lockbox_root = resolve(args.lockbox_root)
    seal_root = resolve(args.seal_root)
    protocol_root = resolve(args.protocol_root)
    out_dir = resolve(args.out_dir)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if out_dir.exists() or temporary.exists():
        raise FileExistsError(
            "Final lockbox freeze output already exists and cannot be replaced: "
            f"{out_dir}, {temporary}"
        )

    required = (
        lockbox_root / "FINAL_LOCKBOX_REPORT.json",
        lockbox_root / "FINAL_LOCKBOX_STATUS.md",
        lockbox_root / "lockbox_paired_block_bootstrap_replicates.csv",
        lockbox_root / "lockbox_paired_block_bootstrap_summary.csv",
        lockbox_root / "lockbox_continuous_metrics.csv",
        lockbox_root / "lockbox_direct_score_metrics.csv",
        lockbox_root / "lockbox_binary_metrics.json",
        lockbox_root / "output_sha256.csv",
        seal_root / "LOCKBOX_EXECUTION_SEAL.json",
        seal_root / "LOCKBOX_REPLAY_EXECUTABLE_ATTESTATION.json",
        seal_root / "LOCKBOX_OPENED_DO_NOT_RERUN.json",
        protocol_root / "FROZEN_PROTOCOL.json",
    )
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    verified_outputs = verify_csv_manifest(lockbox_root)
    report_path = lockbox_root / "FINAL_LOCKBOX_REPORT.json"
    report = read_json(report_path)
    seal_path = seal_root / "LOCKBOX_EXECUTION_SEAL.json"
    seal = read_json(seal_path)
    attestation_path = seal_root / "LOCKBOX_REPLAY_EXECUTABLE_ATTESTATION.json"
    attestation = read_json(attestation_path)
    marker = read_json(seal_root / "LOCKBOX_OPENED_DO_NOT_RERUN.json")
    protocol_path = protocol_root / "FROZEN_PROTOCOL.json"
    protocol = read_json(protocol_path)

    hard_checks: dict[str, bool] = {
        "source_output_manifest_verified": bool(verified_outputs),
        "report_complete_status": report.get("status")
        == "LOCKBOX_REPLAY_COMPLETE_DO_NOT_RERUN",
        "marker_complete_status": marker.get("status") == "COMPLETE_DO_NOT_RERUN",
        "report_hash_matches_marker": sha256_file(report_path)
        == marker.get("final_report_sha256"),
        "base_seal_hash_matches_report": sha256_file(seal_path)
        == report.get("seal_sha256"),
        "protocol_hash_matches_report": sha256_file(protocol_path)
        == report.get("protocol_sha256"),
        "attestation_hash_matches_report": sha256_file(attestation_path)
        == report.get("replay_attestation_sha256"),
        "replay_hash_matches_attestation": report.get("replay_script_sha256")
        == attestation.get("replay_executable", {}).get("sha256"),
        "rows_exact": int(report.get("rows", -1)) == EXPECTED_ROWS,
        "global_id_start_exact": int(report.get("global_episode_id_start", -1))
        == EXPECTED_ID_START,
        "global_id_end_exact": int(report.get("global_episode_id_end", -1))
        == EXPECTED_ID_END,
        "balanced_regime_counts": report.get("regime_counts")
        == {
            "repair": EXPECTED_REGIME_COUNT,
            "reset": EXPECTED_REGIME_COUNT,
            "retrieve": EXPECTED_REGIME_COUNT,
        },
        "bootstrap_replicates_exact": int(
            report.get("bootstrap", {}).get("replicates", -1)
        )
        == EXPECTED_BOOTSTRAP_REPLICATES,
        "bootstrap_seed_exact": int(
            report.get("bootstrap", {}).get("seed", -1)
        )
        == EXPECTED_BOOTSTRAP_SEED,
        "block_length_exact": int(
            report.get("bootstrap", {}).get("block_length", -1)
        )
        == EXPECTED_BLOCK_LENGTH,
        "model_complementarity_pass": bool(
            report.get("model_complementarity_pass")
        ),
        "direct_confidence_confirmation_pass": bool(
            report.get("direct_routecert_confidence_confirmation_pass")
        ),
        "non_claims_unchanged": report.get("non_claims_preserved")
        == protocol.get("non_claims"),
        "reconstruction_within_tolerance": max(
            float(value) for value in report.get("reconstruction_checks", {}).values()
        )
        <= NUMERIC_TOLERANCE,
        "base_seal_reports_no_preopen_access": not any(
            bool(value) for value in seal.get("data_access", {}).values()
        ),
    }
    primary = report.get("primary_results", {})
    # The replay JSON is serialized with sorted keys, so order is not part of
    # the frozen contract; exact membership and cardinality are.
    hard_checks["primary_comparison_names_exact"] = (
        len(primary) == len(PRIMARY_COMPARISONS)
        and set(primary) == set(PRIMARY_COMPARISONS)
    )
    hard_checks["all_five_primary_passed"] = all(
        bool(primary.get(name, {}).get("passed")) for name in PRIMARY_COMPARISONS
    )
    hard_checks["all_primary_ci_upper_negative"] = all(
        float(primary.get(name, {}).get("ci_upper_95", np.inf)) < 0.0
        for name in PRIMARY_COMPARISONS
    )
    hard_checks["all_primary_holm_below_005"] = all(
        float(primary.get(name, {}).get("holm_primary_p", 1.0)) < 0.05
        for name in PRIMARY_COMPARISONS
    )
    if not all(hard_checks.values()):
        failures = [name for name, value in hard_checks.items() if not value]
        raise RuntimeError(f"Final lockbox freeze hard checks failed: {failures}")

    bootstrap = pd.read_csv(
        lockbox_root / "lockbox_paired_block_bootstrap_replicates.csv"
    )
    if len(bootstrap) != EXPECTED_BOOTSTRAP_REPLICATES:
        raise RuntimeError("Bootstrap replicate count differs from frozen protocol")
    if not bootstrap["replicate"].equals(
        pd.Series(np.arange(EXPECTED_BOOTSTRAP_REPLICATES), name="replicate")
    ):
        raise RuntimeError("Bootstrap replicate IDs are not exact 0..4999")
    corrected = corrected_bootstrap_summary(bootstrap)
    corrected_lookup = corrected.set_index("comparison")
    original = pd.read_csv(
        lockbox_root / "lockbox_paired_block_bootstrap_summary.csv"
    ).set_index("comparison")
    for comparison in PRIMARY_COMPARISONS:
        for column in ("mean", "median", "ci_lower_95", "ci_upper_95"):
            if not np.isclose(
                float(corrected_lookup.loc[comparison, column]),
                float(original.loc[comparison, column]),
                rtol=0.0,
                atol=1e-15,
            ):
                raise RuntimeError(
                    f"Primary summary changed during direction audit: "
                    f"{comparison} {column}"
                )

    continuous = pd.read_csv(lockbox_root / "lockbox_continuous_metrics.csv")
    direct = pd.read_csv(lockbox_root / "lockbox_direct_score_metrics.csv")
    binary = read_json(lockbox_root / "lockbox_binary_metrics.json")
    paper_rows: list[dict[str, Any]] = []
    for metric in ("mse", "aurc", "risk_at_50"):
        core = metric_value(continuous, "core", metric)
        augmented = metric_value(continuous, "core_plus_routecert", metric)
        paper_rows.append(
            {
                "family": "primary_model_complementarity",
                "metric": metric,
                "baseline": "core confidence/current controls",
                "augmented": "core plus ROUTECERT",
                "baseline_value": core,
                "augmented_value": augmented,
                "delta_augmented_minus_baseline": augmented - core,
                "favorable_direction": "negative",
                "claim_status": "frozen_primary_pass",
            }
        )
    for metric in ("aurc", "risk_at_50"):
        confidence = metric_value(direct, "confidence", metric)
        routecert = metric_value(direct, "direct_routecert", metric)
        paper_rows.append(
            {
                "family": "primary_direct_confirmation",
                "metric": metric,
                "baseline": "confidence",
                "augmented": "direct ROUTECERT",
                "baseline_value": confidence,
                "augmented_value": routecert,
                "delta_augmented_minus_baseline": routecert - confidence,
                "favorable_direction": "negative",
                "claim_status": "frozen_primary_pass",
            }
        )
    for metric, favorable in (
        ("brier", "negative"),
        ("log_loss", "negative"),
        ("auc", "positive"),
        ("average_precision", "positive"),
    ):
        core = float(binary["core"][metric])
        augmented = float(binary["core_plus_routecert"][metric])
        paper_rows.append(
            {
                "family": "secondary_binary",
                "metric": metric,
                "baseline": "core confidence/current controls",
                "augmented": "core plus ROUTECERT",
                "baseline_value": core,
                "augmented_value": augmented,
                "delta_augmented_minus_baseline": augmented - core,
                "favorable_direction": favorable,
                "claim_status": "descriptive_secondary_not_primary",
            }
        )

    temporary.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(
        [{"check": key, "passed": value} for key, value in hard_checks.items()]
    ).to_csv(temporary / "hard_checks.csv", index=False)
    corrected.to_csv(
        temporary / "bootstrap_summary_direction_corrected.csv", index=False
    )
    pd.DataFrame(paper_rows).to_csv(
        temporary / "paper_ready_lockbox_metrics.csv", index=False
    )

    auc_row = corrected_lookup.loc["delta_auc_augmented_minus_core"]
    ap_row = corrected_lookup.loc["delta_ap_augmented_minus_core"]
    summary = {
        "created_utc": utc_now(),
        "status": "FINAL_LOCKBOX_RESULT_FROZEN_DO_NOT_RERUN",
        "decision": "LOCKBOX_COMPLEMENTARITY_PASS",
        "scope": report["scope"],
        "rows": EXPECTED_ROWS,
        "primary_results": primary,
        "all_five_primary_passed": True,
        "source_result_sha256": sha256_file(report_path),
        "source_output_manifest_verified": True,
        "secondary_direction_correction": {
            "issue": (
                "The original generic bootstrap reporter labeled every delta "
                "as negative-is-favorable. AUC and AP are positive-is-favorable."
            ),
            "primary_inference_affected": False,
            "source_replay_modified": False,
            "auc_corrected_one_sided_p": float(
                auc_row["p_one_sided_direction_corrected"]
            ),
            "ap_corrected_one_sided_p": float(
                ap_row["p_one_sided_direction_corrected"]
            ),
            "multiplicity_status": "descriptive secondary; no confirmatory claim",
        },
        "preserved_non_claims": report["non_claims_preserved"],
        "allowed_claim": (
            "On the fresh exact-internal grounded semi-real traffic lockbox, "
            "ROUTECERT complemented frozen confidence/current controls for "
            "continuous proper-score prediction and selective risk."
        ),
        "forbidden_claim": (
            "This does not establish superiority to raw graph drift or a "
            "deployment-ready natural traffic guarantee."
        ),
    }
    write_json(temporary / "FINAL_FROZEN_LOCKBOX_SUMMARY.json", summary)

    status_lines = [
        "# Traffic ROUTECERT V4 final frozen lockbox result",
        "",
        f"Frozen at: {summary['created_utc']}",
        "",
        "Decision: **LOCKBOX_COMPLEMENTARITY_PASS**",
        "",
        "- Episodes: 480",
        "- Global IDs: 1440--1919",
        "- Balanced regimes: 160 Retrieve / 160 Repair / 160 Reset",
        "- Frozen primary comparisons passed: 5 / 5",
        "- Moving-block bootstrap: 5,000 replicates, block length 22",
        "- All primary 95% confidence intervals are strictly favorable",
        "- All primary Holm-adjusted p-values: 0.00099980004",
        "- Exact reconstruction checks passed",
        "",
        "## Allowed claim",
        "",
        summary["allowed_claim"],
        "",
        "## Mandatory boundaries",
        "",
        "- No significant increment beyond a baseline already containing raw graph drift was established.",
        "- The binary endpoints remain secondary; validation Brier did not pass its original primary gate.",
        "- This is exact-internal grounded semi-real evidence, not a natural deployment guarantee.",
        "- The lockbox must never be regenerated or replayed.",
        "",
        "## Reporting correction",
        "",
        "The original generic bootstrap table used negative-is-favorable for every delta. AUC and AP require positive-is-favorable. This final audit corrects only those two secondary direction labels and one-sided descriptive p-values. All five frozen primary estimates, intervals, Holm p-values, and decisions are unchanged.",
    ]
    (temporary / "FINAL_FROZEN_LOCKBOX_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "audit_script": str(Path(__file__).resolve()),
            "audit_script_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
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
    print((out_dir / "FINAL_FROZEN_LOCKBOX_STATUS.md").read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
