# Robust transport-set ROUTECERT and stability recovery v1

Created at: 2026-07-20T03:28:03.142368+00:00

Decision: **PASS**

## Hard checks

- robust_set_zero_certificate_violations: True
- robust_set_zero_z_width_violations: True
- sampled_uncertainty_set_zero_violations: True
- naive_point_transport_can_fail: True
- broad_transport_sets_are_refused: True
- misspecified_set_can_break_coverage: True
- corrected_set_restores_coverage: True
- robust_width_constant_is_sharp: True
- classical_stability_recovered_exactly: True

The robust certificate is valid conditional on the true transport belonging to the declared uncertainty set. Broad sets are refused. Undercoverage is demonstrated when that set is deliberately miscalibrated.

The stability-recovery check shows that the conventional operator perturbation norm is the supremum of the state-specific defect over unit evidence states; task projection is a further strict contraction.
