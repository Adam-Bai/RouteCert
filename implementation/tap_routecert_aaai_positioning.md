# TAP-ROUTECERT: AAAI positioning freeze

## Main algorithmic claim

TAP-ROUTECERT learns a non-degenerate task subspace for transported evidence
incompatibility, freezes that subspace before calibration, propagates its
estimation error into the structural-gradient budget, and then certifies
posterior-to-horizon loss displacement.

The four operations remain:

> Transport -> Compare -> Project -> Calibrate

The `Project` operation is now an identifiable algorithm rather than a fixed
identity geometry.

## Contribution boundary

Do not claim that the algebraic commutator itself is new. The defensible novelty
is the combination of:

1. evidence-specific cross-time incompatibility;
2. a fixed-rank task-optimal spectral projector;
3. anti-collapse constraints `Pi^2=Pi`, `Pi*=Pi`, `tr(Pi)=r`;
4. Davis--Kahan projector uncertainty entering `epsilon_z`;
5. the posterior-displacement and horizon-risk certificate;
6. explicit nullspace, cancellation, curvature, identifiability, and utility
   boundaries.

## Finance redesign

The failed return-direction posterior remains frozen negative evidence.
Finance v2 uses a three-channel dynamic risk state:

- total log volatility;
- downside log volatility;
- idiosyncratic log volatility.

The sparse operator is a normalized Laplacian of causal within-board nearest
neighbors in risk-state and market-beta space. Stable ticker identity gives a
rectangular transport under births and deaths. Mature future five-session risk
is used only on `adapter_fit` to learn task geometry and on validation to select
rank/lambda/nu.

## Hard go conditions

Finance v2 is promoted beyond a boundary only if all are true:

1. a strict low-rank projector is selected;
2. nonzero structural regularization is selected;
3. the posterior beats stale Retrieve on validation;
4. the posterior beats the current causal risk estimate on validation;
5. it beats the same-lambda nonstructural posterior;
6. stationarity and posterior bounds have zero violations;
7. calibration closes nuisance, projector, operator, and state error budgets;
8. a genuinely fresh finance lockbox is obtained.

No result may be relabeled as return-direction, trading-action, portfolio
utility, deployment, or fresh-lockbox evidence.
