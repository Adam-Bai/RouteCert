# ROUTECERT standard GNN backend validation v1

Created at: 2026-07-19T19:57:47.481642+00:00

Decision: **PASS**

Backends: SGC, GCN, APPNP.

This suite separates two questions:

1. Is the graph structurally out of distribution?
2. Does transported evidence become task-visible to the frozen backend?

## Hard checks

- zero_output_bound_violations: True
- zero_hidden_bound_violations: True
- legal_transport_prediction_invariant: True
- legal_transport_certificate_zero: True
- rectangular_transport_exercised: True
- wrong_correspondence_detectably_nonzero: True
- all_backends_exercised: True

## Empirical diagnostics

- routecert_improves_confidence_current_mse_on_at_least_two_backends: True
- routecert_legal_false_alarm_below_raw_for_all_backends: True

Claim boundary: exact synthetic multi-backend mechanism validation only; 
not a natural-data superiority claim and not a fresh lockbox.
