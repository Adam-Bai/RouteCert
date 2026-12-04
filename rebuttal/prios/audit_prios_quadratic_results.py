"""Recovered descriptive audit of saved quadratic PRIOS results."""
import argparse
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import numpy as np

parser = argparse.ArgumentParser(description="Audit saved quadratic PRIOS comparison tables.")
parser.add_argument("--analysis-dir", type=Path, required=True, help="Existing quadratic analysis directory")
A = parser.parse_args().analysis_dir.resolve()

def read_csv(name):
    with (A / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

patients = read_csv("patient_results.csv")
methods = read_csv("all_method_comparisons.csv")
subjects = sorted(r["subject"] for r in patients)

assert len(subjects) == len(set(subjects)) == 7

lookup = {}
for r in methods:
    key = (r["subject"], r["method"])
    if key in lookup:
        raise ValueError(f"Duplicate comparison row: {key}")
    lookup[key] = float(r["MAE_uV_equivalent"])

def contrast(first, second):
    values = np.array([
        lookup[(subject, first)] - lookup[(subject, second)]
        for subject in subjects
    ])
    rng = np.random.default_rng(20261026)
    boot = values[
        rng.integers(0, len(values), size=(5000, len(values)))
    ].mean(axis=1)
    return {
        "contrast": f"{first} minus {second}; negative favors first",
        "per_patient": dict(zip(subjects, values.tolist())),
        "patient_macro_difference_uV_equivalent": float(values.mean()),
        "descriptive_bootstrap_95_interval": [
            float(x) for x in np.quantile(boot, [0.025, 0.975])
        ],
        "patients_favoring_first": int((values < 0).sum()),
        "patients_favoring_second": int((values > 0).sum()),
        "ties": int((values == 0).sum()),
    }

diagnostics = []
for r in patients:
    n = int(r["target_pulses"])
    k = int(r["fixed_budget_updates"])
    refused = int(r["refused_by_width_ceiling"])
    unsafe_reuse = int(r["fixed_budget_reused_but_width_refused"])

    assert unsafe_reuse == max(0, refused - k)

    value = r["median_positive_row_joint_bound_over_displacement"]
    diagnostics.append({
        "subject": r["subject"],
        "target_pulses": n,
        "fixed_budget_updates": k,
        "width_admitted": int(r["certified_by_width_ceiling"]),
        "width_refused": refused,
        "refusal_fraction": refused / n,
        "fixed_budget_reused_but_width_refused": unsafe_reuse,
        "all_width_refusals_fit_in_fixed_budget": refused <= k,
        "median_joint_width_uV_equivalent": float(
            r["median_joint_width_uV_equivalent"]
        ),
        "median_positive_row_bound_over_displacement": (
            float(value) if value else None
        ),
        "point_bound_exceedances": int(
            r["observed_point_joint_bound_exceedances"]
        ),
        "joint_interval_checks_passed": int(
            r["joint_bound_interval_checks_passed"]
        ),
    })

total = sum(r["target_pulses"] for r in diagnostics)

report = {
    "status": "POST_EVALUATION_DESCRIPTIVE_AUDIT_ONLY",
    "models_refit": False,
    "thresholds_changed": False,
    "raw_signals_read": False,
    "total_target_pulses": total,
    "total_width_admitted": sum(r["width_admitted"] for r in diagnostics),
    "total_width_refused": sum(r["width_refused"] for r in diagnostics),
    "total_fixed_budget_reused_but_width_refused": sum(
        r["fixed_budget_reused_but_width_refused"] for r in diagnostics
    ),
    "patient_macro_fixed_update_fraction": float(np.mean([
        r["fixed_budget_updates"] / r["target_pulses"]
        for r in diagnostics
    ])),
    "patient_macro_ceiling_refusal_fraction": float(np.mean([
        r["refusal_fraction"] for r in diagnostics
    ])),
    "per_patient_certificate_diagnostics": diagnostics,
    "paired_comparisons": [
        contrast("joint_bound", "raw_graph_drift"),
        contrast("joint_bound", "random_expectation"),
        contrast("joint_bound", "early_change"),
        contrast("joint_bound", "baseline_noise"),
        contrast("joint_bound", "gradient_norm"),
        contrast("always_update", "no_graph_current"),
        contrast("ceiling_policy", "raw_same_ceiling_budget"),
    ],
    "boundary": (
        "Additional contrasts are descriptive post-evaluation diagnostics, "
        "not new preregistered primary endpoints. "
        "No clinical, prospective, or population-coverage claim."
    ),
}

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
OUT = A.parent / f"post_evaluation_audit_{stamp}"
OUT.mkdir(exist_ok=False)

manifest = {}
for path in sorted(A.iterdir()):
    if path.is_file() and path.suffix in {".json", ".csv"}:
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

(OUT / "ANALYSIS_FILE_SHA256.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)
(OUT / "FOLLOWUP_AUDIT.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
    encoding="utf-8",
)

print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
print("\nOUTPUT:", OUT)
