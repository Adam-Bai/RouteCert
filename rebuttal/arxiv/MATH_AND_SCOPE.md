# Mathematical specification and scope

## 1. Objective, interfaces and initialization

For each current snapshot, L and R are the frozen float64 matrices produced by the declared graph construction. S and the teacher q are also frozen float64 inputs. The exact mathematical objective interpreted by the numerical solver is

\[
F_P(U)=\frac12\|U-S\|_F^2+
\eta\sum_i[\operatorname{lse}(U_i)-q_i^\top U_i]
+\frac{\nu}{2}\|L(U-a)-PL_-H_-\|_\Pi^2.
\]

The cached state H_- is the actual stored finite state, not an assumed exact previous minimizer. Matrices and states are treated as exact inputs to this model-relative audit; statistical model correctness is not asserted.

The candidate maps all inject into the same retained-node support, so a is fixed across this family and is nonzero only on newly appearing nodes. At \(\bar U(P)=PH_-+a\), the structural residual is exactly

\[
\Omega(P)=LPH_--PL_-H_-.
\]

Thus \(z(P)=\nu L^\top\Pi\Omega(P)\), \(b(P)=\nabla\Phi(\bar U(P))\), and \(g(P)=b(P)+z(P)\).

The change of variables \(V=U-a\), together with translating the base objective and readout, recovers the paper's reference \(PH_-\) and structural energy. This is a fixed-support, finite-candidate instance; it is not an unproved statement about arbitrary P-dependent initialization.

## 2. Curvature and solver

For every perturbation V,

\[
D^2F_P(U)[V,V]=\|V\|_F^2+
\eta\sum_iV_i^\top C_i(U)V_i+
\nu\|\Pi LV\|_F^2\ge\|V\|_F^2.
\]

This proves m=1 globally, uniformly over candidates. Teacher q enters only the linear term; freezing its implemented coefficients does not alter convexity.

An available global upper endpoint is

\[
M\le1+\eta/2+\nu\|L\|_1\|L\|_\infty.
\]

The code reports an upward-enclosed endpoint for the stored numerical operator. The ideal normalized graph construction has the familiar tighter bound, but the numerical certificate does not rely on a claim that a rounded sparse matrix has exactly the ideal spectral norm.

Forward iterations use the frozen step 8/13. Residual refinement is valid from an independently enclosed residual at the computed point; it does not assume the iterate followed an exact contraction. A full candidate solution is accepted only when its enclosed gradient norm is at most \(\epsilon_s=10^{-6}\). Otherwise the response/numerical contract refuses.

Strong convexity gives \(\|U-U^\star(P)\|_F\le\|\nabla F_P(U)\|_F\).

## 3. Finite candidate uncertainty and original branches

Let nominal P0 be fixed independently of outcomes. Enumeration yields upper endpoints for

\[
B=\max_{P\in\mathcal U}\|b(P)\|_F,\quad
\rho_z=\max_{P\in\mathcal U}\|z(P)-z(P_0)\|_F,\quad
\rho_g=\max_{P\in\mathcal U}\|g(P)-g(P_0)\|_F.
\]

The code uses direct finite-family evaluation with numerical enclosures. Nonlinear b(P) is not linearized and its change is not discarded.

The original forcing budgets are

\[
A_{\rm sep}=B+\|z(P_0)\|+\rho_z+\epsilon_s,\qquad
A_{\rm joint}=\|g(P_0)\|+\rho_g+\epsilon_s.
\]

For node readout \(r_i(U)=R_{i:}U\), cross-entropy is globally \(\sqrt2\)-Lipschitz in logits. Hence

\[
C_{j,i}=\sqrt2\|R_{i:}\|_2 A_j
\]

bounds the matched-reference finite-solver displacement, with explicit readout-rounding endpoint corrections included in the implemented numeric bounds.

The best original branch takes the minimum only over separately valid budgets. Original-branch gates are reported independently from refinement gates.

## 4. Matched versus fixed references

Original matched-reference displacement for candidate P is

\[
|\ell(R\widehat U_P,y)-\ell(R\bar U(P),y)|.
\]

Actual nominal reuse instead emits \(r_0^{\rm reuse}\), the implemented nominal readout. Therefore an operational fixed-reference bound must control

\[
|\ell(R\widehat U_P,y)-\ell(r_0^{\rm reuse},y)|
\]

uniformly over the family. A reference-shift term converts the original bound. A separate fixed-reference bound is formed for the implemented nominal updated output \(r_0^{\rm update}\).

It is not valid to relabel a matched-reference bound as a bound relative to nominal deployed outputs without paying this reference shift.

## 5. Additional residual-refined branch

For each candidate, compute K=12 forward steps and enclose the residual at U_K. Strong convexity and the triangle inequality give a readout movement bound using:

- movement from the computed U_K readout to the selected implemented reference output;
- readout rounding at U_K;
- the enclosed gradient residual multiplied by \(\|R_{i:}\|_2\);
- the prescribed finite-solver residual allowance;
- rounding at the evaluated candidate solution's readout.

Taking the maximum over candidates gives a uniform fixed-reference upper bound. This is an additional computational refinement, not the unchanged original Algorithm 1.

No assertion of an exact solve or an unverified long-iteration reference is used.

## 6. Actions and information separation

The candidate-key uncertainty is created before outcomes are examined. A private evaluator key determines the controlled renumbering of the historical state and historical operator. The nominal audit always uses key0; its decisions never select a candidate using the true key or outcome labels.

Main family: keys 0,2,4,6. Wide family: all eight cyclic keys. Truth is sampled from the main family. Finite-set coverage is guaranteed by this controlled intervention, not inferred for naturally ambiguous identities.

The singleton point case is unsupported by the public masking interface and is forced to contract refusal, independently of whether it happens to contain the realized key.

A supported policy:
1. Reuses nominal output if its fixed-reference bound meets the frozen ceiling.
2. Otherwise emits nominal updated output only if its own fixed-reference bound meets that ceiling.
3. Otherwise remains unresolved and refuses.

Oracle-aligned updated predictions are evaluator-only references, never policy refresh outputs.

## 7. Numerical enclosures

Assumptions: finite float64 inputs, standard round-to-nearest sum/product model, no unbounded fast-math transformations, and gradual underflow for the elementwise interval routines. The program checks an elementary gradual-underflow condition.

For a sparse dot product with k terms, the code uses a conservative gamma(2k+4) bound and outward endpoint operations. It bounds propagated input intervals and arithmetic error separately.

Transcendental enclosures do not assume NumPy exp/log are certified:
- Stable exponentials use a degree-12 Taylor polynomial at x/1024 for x>=-128, a rational remainder bound, and ten interval squarings.
- Smaller arguments use a valid positive tail bound.
- Logarithms use binary range reduction and the atanh series with a rational remainder.
- ln(2) is enclosed from the same rational series.
- Square-root endpoints are checked against exact integer-ratio comparisons.

Ordinary exp/log remain in the forward solver and descriptive point metrics, but gradient/loss certification uses the independent enclosures.

This is a numerical error envelope under stated arithmetic assumptions, not formal verification of the software stack. Self-tests compare to 80-digit Decimal references and exercise the joint pipeline on artificial data. They are not real-data outcomes.

## 8. Falsification checks

- Structural task-null residuals have zero projected pullback.
- Matched renumbering preserves the reference and relational field.
- A legal rectangular coordinate-change fixture encloses zero route discrepancy.
- A separate exact quadratic counterexample has rho_z=0 and rho_g>0; the naive joint radius substitution yields zero while the certified positive loss-displacement lower endpoint exceeds it.

None of these algebraic controls is reported as an independent natural-data utility result.

## 9. Nonclaims

The experiment does not supply naturally occurring identity ambiguity, a beta-mixing population guarantee, arbitrary nonconvex neural certification, online selective-solver speedup, or causal/clinical benefit. Snapshot reconstruction and released embeddings do not establish strict historical event-time availability.

Width quantiles define a frozen engineering budget, not a statistical error-coverage probability. Node counts in one graph are not independent repeated trials.

