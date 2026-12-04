# PEMS-BAY diagnostics

These commands use the original data and model provenance checks. Set
`PEMS_REPO` to the experiment root containing the authorized local inputs.
Where supported, pass `--model-script` to select the matching original
model source. See `--help` on each entry point for further options.

```sh
BASE=rebuttal/pems/forward/audit_native_forward.py

python rebuttal/pems/response/audit_native_response.py \
  --repo-root "$PEMS_REPO" --out-dir /path/to/new-output --mode native
python "$BASE" --repo-root "$PEMS_REPO"
python rebuttal/pems/width_trace/trace_width.py \
  --repo-root "$PEMS_REPO" --base-script "$BASE"
python rebuttal/pems/interval/audit_interval.py \
  --repo-root "$PEMS_REPO" --base-script "$BASE"
python rebuttal/pems/cost/audit_cost.py \
  --repo-root "$PEMS_REPO" --base-script "$BASE"
```

- [Response](response/MATH_AND_SCOPE.md): tests the response at a specified
  native interface. This does not establish the full canonical posterior contract.
- [Forward](forward/MATH_AND_SCOPE.md) and [width trace](width_trace/README.md):
  conditional forward bounds and diagnostics explaining where width enters.
- [Interval forward](interval/MATH_AND_SCOPE.md): a full-cost conditional bound
  for the declared numerical model, not an inexpensive pre-update gate.
- [Cost](cost/METHOD_AND_SCOPE.md): native capture and sparse-kernel overhead,
  not the cost of a full certificate or proof of speedup.

The forward source is preserved byte-for-byte so the dependents' import
fingerprint remains valid. These are diagnostics, not a new natural
lockbox evaluation. Do not redistribute restricted inputs.
