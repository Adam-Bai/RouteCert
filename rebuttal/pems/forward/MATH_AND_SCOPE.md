# Native PEMS finite-transition audit: derivation and scope

This is a new explicit-forward backend audit. It does not assert that a neural
network is the minimizer of the paper's canonical compatibility posterior.

## Reference and evaluated update

Use the current observation offset in both predictions. The reuse branch reads
the frozen head at saved `M_previous`. The refresh branch executes the original
frozen network on the current history. This is an explicitly introduced cache
counterfactual; the original source `forward` has no previous-cache input.

The encoder and attention are executed before computing the bound. Their
realized float32 embeddings and operator coefficients become declared numerical
inputs to the two-layer graph body. No encoder/attention inverse response or
unchanged-attention assumption is made. The full graph body is not refreshed
until all selected bounds have been written and hashed. This program order is
not independent preregistration or a trusted external timestamp.

## Exact-real graph-body recursion

Let `e_-`, `e_+` be the embeddings and `S_-`, `S_+` the realized diffusions.
Let `h_-` be the old first-layer state. Define

    delta_e = e_+ - e_-
    Omega_0 = (S_+ - S_-) e_-
    Omega_1 = (S_+ - S_-) h_-.

Then for either corresponding layer state H:

    S_+ H_+ - S_- H_- = S_+(H_+-H_-) + (S_+-S_-)H_-.

These are actual finite algebraic identities, not correlations or infinitesimal
tests. They involve the states that enter each native graph layer, NOT merely
the exported final-state Omega from the earlier experiment.

For the first preactivation, bias cancels:

    delta_a1 = W_self1 delta_e + W_graph1(S_+ delta_e + Omega_0).

Exact GELU has global derivative absolute value below 2. Consequently each
node's first LayerNorm input difference has norm at most

    t1_i = 2 ||delta_a1_i||_2.

The global comparison instead uses triangle and linear-norm envelopes for
`delta_a1`. Calculating `delta_a1` can cost as much as some first-layer work;
the local branch's tighter decomposition is not advertised as free computation.

For a LayerNorm input reference v0 and radius r, write C for feature centering,
`d` for feature dimension, `g = max|gamma|`, and epsilon for the frozen positive
LayerNorm constant. Every point on the input segment obeys

    ||Cv|| >= max(||Cv0|| - r, 0).

The derivative of `Cv / sqrt(epsilon+||Cv||^2/d)` has operator norm no larger
than the reciprocal denominator. Therefore a valid finite ball bound is

    K(v0,r) = g / sqrt(epsilon + max(||Cv0||-r,0)^2/d).
    output_radius <= min(K(v0,r) r, 2 sqrt(d) g).

This proves the LOCAL branch's finite-segment bound without sampling Jacobians.
The GLOBAL comparison uses `g/sqrt(epsilon)` before the same range cap.

Let r1_i bound each first hidden-state difference. Let `a=||W_self2||_2` and
`b=||W_graph2||_2`; the code upper-bounds these norms by the smaller of their
Frobenius norm and `sqrt(||W||_1 ||W||_infinity)`. By the residual connection,
the second LayerNorm input difference obeys

    t2_i <= r1_i + 2 [a r1_i + b ((|S_+|r1)_i + ||Omega_1_i||_2)].

Apply the same finite LayerNorm ball bound. Add the old graph body's deviation
from the stored cache as an explicit reference-offset budget, obtaining r2_i
relative to that cache.

## Native readout and loss-displacement implication

For head row w_h and positive frozen raw-unit scale s_i:

    |delta_y_ih| <= s_i ||w_h||_2 r2_i.

A second task-readout cap follows because LayerNorm's normalized feature vector
has zero mean and norm at most sqrt(d):

    |w_h^T (M_new_i - M_cache_i)|
      <= sqrt(d) ||C(gamma * w_h)||_2
         + |w_h^T(M_cache_i-beta)|.

The smaller of the two readout bounds is used. Current observation offsets and
the head bias are identical on both branches and cancel in real arithmetic.
For any common target, the unmasked mean absolute loss difference is bounded
by the mean of these coordinate bounds. For any unknown nonempty common mask,
the maximum coordinate bound is valid. Without future labels the script does
NOT measure actual loss displacement, loss-bound tightness, or coverage.

## What is and is not verified

The formulas are mathematical envelopes for the exact-real graph body. Their
implementation is evaluated in float64 using numerical reference intermediates.
It is NOT a rigorous interval enclosure of GELU, LayerNorm, reference-state
reconstruction, or the complete floating forward pass. Numerical tolerances are
reported and never described as formal error budgets. Both a float64 replay
and the original float32 model are checked; tests do not prove uniform machine
arithmetic soundness.

Data access is limited to adapter-fit history windows, declared graph/weights,
and explicitly requested saved mechanism arrays. No labels, later performance
partitions, calibration, or lockbox are read. Source class, whole source,
checkpoint, graph, and mechanism archive provenance are checked. Production
refuses synthetic fixtures. A source/model/hash failure is not bypassed.

Even a successful finite-transition numerical audit does not instantiate the
original canonical posterior identity g=b+z, nonidentity transport uncertainty,
a nontrivial canonical projector, statistical population coverage, AURC
improvement, deployment validation, or compute savings. The returned decision
is an audit completion label, not a full RouteCert certificate PASS.
