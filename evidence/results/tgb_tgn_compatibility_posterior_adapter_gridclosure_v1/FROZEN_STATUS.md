# TGB TGN compatibility posterior adapter grid closure v1

Created at: 2026-07-20T07:38:55.613418+00:00

Decision: **GO_TGB_COMPATIBILITY_POSTERIOR_GRID_CLOSED_DEVELOPMENT_ONLY**

- Rows: 67
- Selected lambda: 1
- Selected nu: 1
- Lambda at upper grid boundary: False
- Nu at upper grid boundary: False
- Selection role: adapter_fit only
- Validation bridge delta vs same-lambda nonstructural: -1.4252530088
- Validation compatibility delta vs same-lambda nonstructural: -3.48781905323
- Validation bridge bootstrap 95% CI: [-1.46998586009, -1.22622756846]
- Maximum autograd adjoint identity error: 1.12634357397e-05

The original 171 boundary result remains unchanged. This stage asks
whether an explicit compatibility posterior repairs the missing native
posterior mechanism; it does not evaluate future link risk.
