# Native width trace v3: diagnostics without changing v2 bounds

This extension imports only the SHA256-checked released v2 file. It does not
replace its formulas, thresholds, anchor selection, source/data guards, or
numerical tolerances. Every original LayerNorm result is delegated to v2,
reconstructed independently for diagnostics, and checked for bitwise equality.
The output prediction envelope is also checked for bitwise equality.

## Questions answered

- At each layer, how large is the input uncertainty radius relative to the norm
  of the centered old LayerNorm input?
- Does that ball include zero centered variance, forcing the local gain back
  to the epsilon-only worst-case denominator?
- Does the LayerNorm output use its radius/gain bound or its global range cap?
- Does the final prediction bound use the propagated radius or the independent
  LayerNorm/head range cap?
- Which terms dominate the second-layer input NORM ENVELOPE: residual,
  self-feature map, propagated state radius, or realized operator forcing?
- Is the actual straight segment between old and refreshed LayerNorm inputs
  less degenerate than the pre-refresh uncertainty ball? This last comparison
  is POST-refresh explanation only and is never substituted into a bound.

## Outputs

- `width_trace_summary.json`: pooled branch/layer/head limiter fractions and
  radius/gain statistics. Counts are coordinate records, not independent data.
- `width_trace_pairs.csv`: one row per selected anchor pair.
- `width_trace_node_stages.csv`: per-node, per-branch, per-layer explanation,
  explicitly separating pre-bound quantities from POST-refresh comparisons.
- `trace_pre_refresh_*.json`: summaries committed during bound construction,
  before the original native refresh branch.
- `reference_comparison.json`: compare original widths and prediction changes
  with the specified previous v2 run, after validating that run's manifests.
- Original v2 reports remain available in the NEW result folder. No old output
  is edited or overwritten.

The original script hash is
`8089384482763260f265b102b3e4fe33f41ac56697bc4850ba19efd673346903`.
The reference run is explicitly supplied, not picked by its performance.

## Scope

This is an explanatory replay of the same 8 adapter-fit anchor pairs. It is
not a new confirmatory evaluation, an improvement claim, or a full certificate.
No future labels, calibration, validation, or lockbox signals are accessed.
The exact-real versus numerical replay limitation of v2 is unchanged.

The locally passing tests include preservation of all 82 v2 controlled checks,
bitwise matching of all bounds on 12 synthetic transitions, and retention of
the guarded synthetic native-shaped data-access/freeze-order tests. Synthetic
QA is not evidence about the trained PEMS model; that diagnosis requires the
user's Ubuntu run.
