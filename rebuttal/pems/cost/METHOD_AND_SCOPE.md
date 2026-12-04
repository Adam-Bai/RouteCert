# Native PEMS deployment-cost audit v5

## Question addressed

How much CPU work is required to capture the realized sparse operator and states,
and to evaluate the original identity/full-space route kernel, relative to the
same model's native forward? This isolates computational observability from the
additional mathematical contracts needed for full certification.

## Protocol

- Frozen original float32 DynamicGraphMemory; source class and all input manifests checked.
- Eight uniformly selected adapter-fit transition indices. No labels, future
  targets, validation/calibration/lockbox windows or predictive endpoints.
- Batch one, CPU one thread, inference mode. Five warmup calls per block;
  50 timed calls per block; three randomized method-anchor rounds. Raw samples,
  per-anchor medians/p95, paired native ratios and hardware/library provenance saved.
- No compilation. Loading, validation, hook installation, normalization, disk
  serialization and report generation are outside the measured callables.
- Sparse capture adds references to actual tensors during the unchanged forward;
  it does not clone, serialize, recompute states or construct dense operators.
  Calling `return_mechanism=True` separately measures the original dense-export option.

## Kernels

With `L=I-S`, `P=I`, `Pi=I`, `nu=1`, for cached final state `M`:

`Omega = S_old M - S_new M`, `z = Omega - S_new Omega`.

This is three sparse propagations. If `q_old=S_old M` is separately prepared and
cached, it is two. Cache preparation time and extra tensor bytes are reported;
the original forward does NOT automatically compute `S_old M_final`.
The encoder/operator prefix plus kernel, and full forward plus kernel, are each
timed as an actual joint callable, not by adding independent timing medians.

## Claim boundaries

This is an overhead benchmark for a particular ordinary nonlinear native model.
It does not certify curvature, identify canonical forcing with native response,
validate uncertainty calibration, benchmark a nonidentity transport support oracle,
or time construction of a full RouteCert certificate. A tensor being accessible
does not make its mathematical contract established. Timings do not establish
refresh-policy savings. The full-forward-plus-kernel case already computes the
current state. Runtime repetitions are not independent prediction examples.
Tensor storage counts are not measured peak resident memory.

The earlier v4 interval audit performs full candidate computations and has a
different implementation/target. Its 4.85-second observed median may be cited
separately as that audit's full-cost timing, not compared as a warm benchmark or
claimed to be the cost of the original sparse route kernel.

## Reading results

`STATUS.md` is the short table. `summary.json` gives method scopes and paired
ratios; `timing_samples.csv` contains all measurements. `replay_checks.csv`
verifies saved states, sparse operators, Omega and z within declared diagnostic
tolerances. No result has been measured on the real Ubuntu PEMS data until the
user runs the launcher. Mac QA uses synthetic fixtures and is marked accordingly.

## Existing joint-audit costs

If the known sibling `routecert_public_data/ogbn_arxiv/joint_correspondence_v2`
folder exists, collect only completed, matching-source runs' original
`transition_metadata.json` and `candidate_diagnostics.json` timing fields.
Verify timing files against BOTH pre-outcome and final manifests. Never parse
`summary.json`, `methods.csv`, labels, candidate arrays or decisions. Save the
collection separately as `existing_arxiv_audit_timings.json`.

These original per-candidate timings include refinement, full solver, radius
enclosures, nominal controls and file writes. Transition totals additionally
include all three ablations. They disclose the scientific audit's cost, not an
optimized decision policy's marginal cost, and are not pooled with warm timings.
Different-source runs are skipped rather than silently treated as comparable.
