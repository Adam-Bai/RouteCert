# Claim-to-command map

| Manuscript claim | Reviewer command | Included evidence | Scope / nonclaim |
|---|---|---|---|
| Transport covariance and the E1--E6 perturbation chain | `python reproduce.py theorem-suite` | `evidence/results/synthetic/intertwining_theorem_suite_v4_e1_e6` | Controlled theorem and implementation falsification. |
| Task-blind statistics are insufficient; cancellation matters | `python reproduce.py necessity-falsification` | `evidence/results/synthetic/graph_reviewer_falsification_suite_v1` | Controlled matched-system evidence. |
| Transport uncertainty must be charged or refused | `python reproduce.py robust-transport` | `evidence/results/synthetic/robust_transport_gate_and_stability_recovery_v1` | Controlled transport-set evidence. |
| Finite exposed-mechanism bounds and certify/refuse behavior | `python reproduce.py operational-audit` | `evidence/results/routecert_operational_nonvacuity_v1` | METR-LA development/validation only; not protected performance. |
| Grounded legal rectangular transport and wrong-correspondence placebo | `python reproduce.py rectangular-transport` | `evidence/results/pems_bay_rectangular_transport_audit_v1` | Artificial retention on frozen PEMS-BAY adapter-fit states. |
| Horizon sensitivity without a universal monotonicity claim | `python reproduce.py horizon-sensitivity` | `evidence/results/routecert_operational_nonvacuity_v1` | Development-only adapter-specific diagnostic. |
| State realization helps, while task projection need not improve every proxy | `python reproduce.py mechanism-boundary` | `evidence/results/pems_bay_routecert_mechanism_gate_v1` | Adapter-fit auxiliary endpoint; not future risk. |
| Exact-radius convergence and certified Hilbert--Schmidt envelope | `python reproduce.py certified-radius` | `evidence/results/certified_hs_radius_upper_v1` | Controlled numerical-certification evidence. |
| Reviewer-closure width, coverage, refresh, and finite-sample contracts | `python reproduce.py reviewer-closure` | `evidence/results/routecert_reviewer_closure_v1` | Development-only unless an independently supplied mixing contract admits. |
| Natural PEMS-BAY structural-feature complementarity | `python reproduce.py pems-bay-risk-replay` | `evidence/results/pems_bay_routecert_mechanism_gate_v1` | Frozen risk-model evidence; not full certificate coverage. |
| EEG, finance, and TGB claim boundaries | `python reproduce.py eeg-boundary / finance-boundary / tgb-boundary` | `evidence/results/eeg_field_absolute_observability_audit_v1 and evidence/results/tgb_*` | Boundary and negative evidence; no cross-domain utility claim. |

Commands that require arguments expose their frozen interface with:

```bash
python reproduce.py <command> -- --help
```

The historical numeric filenames are implementation provenance, not
the reviewer interface.
