# ROUTECERT AAAI scope freeze v12

## One flag for the paper

Confidence measures certainty inside a model. ROUTECERT asks whether the
historical evidence supporting that prediction still transports through the
current relational system. Instantaneous incompatibility matters for horizon
risk only when it is task-visible and temporally coherent.

The complete paper chain is

\[
D_t
\longrightarrow
\Omega_t^-
\longrightarrow
z_t
\longrightarrow
q_t^{\rm str}
\longrightarrow
\text{observable coherent response}
\longrightarrow
C_{t,h}^{\rm risk}.
\]

This is the only primary story. Traffic, EEG, TGB, and finance are evidence
about this chain, not four separate application papers.

## What remains in the AAAI paper

### Core definitions

\[
D_t=L_tP_t-P_tL_{t-1},
\qquad
\Omega_t^-=D_t\mu_{t-1},
\qquad
z_t=\nu_tL_t^*\Pi_t\Omega_t^-.
\]

The structural posterior response is

\[
q_t^{\rm str}=-H_t^{-1}z_t.
\]

### Core theory

1. Legal-transport exactness and coordinate covariance.
2. Anonymous/noisy correspondence non-identifiability.
3. Full perturbation chain from operator/state/transport error to task force.
4. Posterior displacement and conditional horizon-risk certificate.
5. Task-nullspace, cancellation, low-curvature, and utility boundaries.
6. Dynamic observability and temporal-coherence necessity.
7. A short corollary showing that the static posterior is the quasi-static
   equilibrium of a covariant graph-field equation.

### Core algorithm

ROUTECERT remains the named algorithm:

\[
\text{Transport}
\rightarrow
\text{Compare}
\rightarrow
\text{Project}
\rightarrow
\text{Calibrate}.
\]

The optional learned extension is described as a field-aware ROUTECERT module,
not as a replacement algorithm. It learns only the temporal evolution and
innovation radius of the mathematically defined structural response field.

### Core empirical evidence

1. Exact theorem suites: invariance, perturbation, posterior, robust transport,
   task geometry, dynamic observability, coherence, and residual propagation.
2. METR-LA-grounded exact-internal semi-real lockbox: the primary positive
   evidence, stated with its exact scope and without a deployment claim.
3. EEG, TGB, and finance: mechanism gates and honest natural-domain boundaries.
   Negative natural results cannot be retuned or relabeled.

## What is not allowed in the AAAI claims

- No claim that ROUTECERT is universally better than confidence or raw drift.
- No claim that reliability alone identifies the best action.
- No claim that the traffic certificate is a natural deployment guarantee.
- No claim that EEG, TGB, or finance has a positive natural-risk result when it
  does not.
- No claim that traffic has higher field coherence than other domains until a
  development-only field audit measures it.
- No claim that the proposed graph-field equation is a physical law. It is a
  mechanism-informed covariant dynamical model.
- No protected/test performance access before the model, field definition,
  horizon, uncertainty budget, and execution protocol are frozen.

## Minimal dynamical extension for AAAI

For a structural response field in changing evidence spaces, define

\[
\nabla_t^Pq_t
=
\frac{q_t-P_tq_{t-1}}{\Delta t}.
\]

The development model class is

\[
M_t(\nabla_t^P)^2q_t
+\Gamma_t\nabla_t^Pq_t
+\mathcal K_t(L_t)q_t
=-(b_t+z_t)+r_\theta(X_t,L_t,q_t).
\]

AAAI needs only four facts about this equation:

1. its residual is covariant under legal coordinate changes;
2. its zero-velocity equilibrium recovers the existing posterior response;
3. positive damping produces an energy/stability bound;
4. a bounded learned residual produces a bounded trajectory and risk error.

The main paper should not contain a complete PINN architecture search or a
large symbolic-regression section. A fixed operator library and a compact
synthetic recovery experiment are sufficient to establish algorithmic
feasibility.

## Journal reserve

The following are deliberately reserved for a later journal paper:

1. Full PINN--GNN training and neural-operator solvers.
2. Continuous-time stochastic graph bundles and nonlinear SPDE analysis.
3. Joint discovery of transport, field dynamics, and task observability.
4. Switching and multiscale field equations.
5. Weather, communication networks, power grids, and additional physical or
   cyber-physical domains.
6. Rectangular node birth/death field solvers at scale.
7. Long-horizon online adaptation and deployment guarantees.
8. A full causal treatment of interventions and action utility.

The journal thesis can be broader: evolving relational intelligence requires
both an evidence transport geometry and a learned task-field dynamics. The AAAI
paper establishes the transport reliability problem, its mathematical limits,
and the minimal dynamic bridge.

## Execution order before submission

1. Preserve and hash the original traffic lockbox evidence bundle.
2. Complete the exact graph-field dynamics suite without natural data.
3. Export development-only field contracts for each natural domain.
4. Gate field predictability and task observability before any risk evaluation.
5. Run a new performance partition only if its protocol is frozen and it has
   not previously been opened.
6. Update the seven-page paper only after the evidence ledger is frozen.

## Main-paper space budget

- Problem and main figure: 1.0 page.
- Definitions and structural theory: 1.5 pages.
- Posterior/risk and dynamic corollary: 1.25 pages.
- Algorithm and protocol: 0.75 page.
- Exact experiments and mechanism table: 1.0 page.
- Traffic lockbox and cross-domain boundaries: 1.1 pages.
- Related work, limitations, and conclusion: 0.4 page.

Full proofs, the complete dynamic equation suite, formula recovery, EEG/TGB/
finance diagnostics, and all secondary visualizations belong in the supplement.
