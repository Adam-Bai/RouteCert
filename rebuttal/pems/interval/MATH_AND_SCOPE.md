# Native PEMS: full-cost conditional interval-forward audit

## What the new experiment can close

This is an explicit-forward backend for the unchanged frozen model's two graph
layers and head, conditional on its realized float32 encoder and diffusion
outputs. It is not a proof of the canonical posterior identity at the old
exported final-state field. It does not add a convex adapter to the predictor.

For each selected transition the reference is the actual saved old cache. The
same current observation offset and head bias are used for reuse and update,
so they cancel in exact-real prediction differences. Sensor scales are applied
explicitly. The true target is not needed for the loss-displacement upper bound.

## Complete finite decomposition

Let A=T(E_old,S_old), B=T(E_new,S_old), C=T(E_new,S_new). The cache M_old need
not equal exact-real A: it is the actual stored finite vector. The signed head
difference is decomposed as

    R(C-M_old) = R(A-M_old) + R(B-A) + R(C-B).

The first term pays for the cache/reference offset, the second changes the
embedding at fixed old operator, and the third changes the operator at fixed
current embedding. This is a specified decomposition order, not a causal
attribution or a percentage of observed forecast errors.

On the graph-only B-to-C path, each layer satisfies

    S_new H_C - S_old H_B
      = S_new(H_C-H_B) + (S_new-S_old)H_B.

The script propagates the actual feature coordinates through the entire
nonlinear body rather than reducing each layer to an isotropic norm ball.
It saves the first- and second-layer forcing envelopes and checks the second
identity by an interval residual containing zero. An identity check is software
QA, not a replacement for the algebraic proof.

## Numerical enclosure

All input endpoints are finite dyadic floating-point values interpreted as
exact declared model inputs. For an interval X, midpoint c and outward radius
r, fixed W, and rounded dot product D=fl(cW), the script encloses

    XW in D +/- (r |W| + gamma_k |c| |W| + underflow allowance).

The nonnegative dot products in the allowances are themselves upper-bounded
using their gamma error model. The code uses gamma_(8k+32), a deliberately
conservative endpoint for k-term products. Elementary endpoint operations are
rounded outward with nextafter. This assumes the stated standard arithmetic
model; it is not formal verification of a particular BLAS/software stack.

GELU is evaluated independently of PyTorch's or NumPy's transcendental kernels.
For x>=0,

    erf(x) = 2/sqrt(pi) exp(-x^2)
             sum_{n>=0} 2^n x^(2n+1)/(2n+1)!!.

For x<=6 the positive series is summed through n=159. The remaining sum is
bounded by its next term divided by one minus the next ratio, since subsequent
ratios decrease. For x>6, erfc(x)<=exp(-x^2)/(x sqrt(pi)) supplies the tail.
Odd symmetry handles negative arguments. exp(-t) uses a 24-degree Taylor
expansion at t/1024, a Lagrange remainder, and ten outward squarings. Arguments
beyond 128 use a conservative positive tail rather than numerical underflow.
The global 2-Lipschitz GELU envelope covers the input interval about its midpoint;
no false monotonicity assumption is used for negative GELU arguments.

LayerNorm is interval-evaluated by centering, squaring, averaging, adding its
strictly positive declared epsilon, square-root enclosure, division and affine
scaling. No refreshed segment variance is substituted into an earlier budget.

## Loss and mask

If signed raw-unit prediction differences lie in [l_j,u_j], define
c_j=max(|l_j|,|u_j|). For any common target y,

    |MAE(y_update,y)-MAE(y_reuse,y)| <= mean_j c_j.

For any unknown nonempty common mask, max_j c_j is safe. No future labels or
masks are read. The lower endpoint for mean absolute prediction change is NOT
a lower bound on loss displacement. Their ratio measures interval enclosure
precision, not downstream predictive benefit or statistical coverage.

## Program order and computational cost

All interval bounds are saved and hashed before loading saved M_current or
executing the original current native-forward replay. HOWEVER, independent
interval evaluation has already computed the current body in full. The JSON
records explicitly declare this. The bound is a full-cost certification result,
not a cheap pre-refresh gate and not an externally preregistered result.
Three interval-body passes, upstream work, the old comparator and native replay
are timed separately. No ratio is described as an end-to-end speedup.

## Float32 limitation

The exact-real network conditional on realized encoder/operator outputs and
the original float32 execution are different numerical targets. A tight
exact-real interval may exclude float32 values by a small rounding difference.
The script reports this honestly rather than increasing a tolerance to turn
the result into a PASS. A post-replay discrepancy is diagnostic, not a
pre-update uniform float32 error budget. Native32 comparisons apply an
independently enclosed exact-real head to its finite state; they do not certify
the machine-rounded upstream encoder, state update and readout together.

## Data and provenance

Only uniformly selected adapter-fit history pairs are used. Production verifies
the released v2 source hash, model class/source, checkpoint, graph and mechanism
hashes. It rejects synthetic metadata and uses a strict NPZ field whitelist.
The current-state read is guarded by the saved all-bounds commitment. Histories
must remain inside the adapter-fit role. No validation, calibration, lockbox,
future outcomes or future masks are accessed.

## Acceptance labels

- PASS_CONTROLLED_INTERVAL_TOOL_QA: software QA only.
- COMPLETE_CONDITIONAL_EXACT_REAL_NATIVE_INTERVAL_AUDIT: conditional mathematical
  forward/loss envelopes constructed on the declared transitions.
- INTERVAL_AUDIT_REFUSED_OR_ERROR: contract check or calculation failed.

No label means full original RouteCert, naturally nonidentity correspondence,
nontrivial canonical projection, population coverage, improved AURC, cheap reuse
or deployment utility has been established. Those are separate claims.
