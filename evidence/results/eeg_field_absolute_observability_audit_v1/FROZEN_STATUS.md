# EEG graph-field absolute observability audit v1

Created at: 2026-07-22T02:36:14.891052+00:00

Decision: **BOUNDARY_EEG_TASK_VISIBLE_FIELD_FORECAST_NOT_OBSERVABLE**

Source stage-186 decision preserved: **GO_EEG_FIELD_STATE_OBSERVABLE_LOGIT_BOUNDARY**

This audit read only frozen aggregate JSON.  It did not refit a model or read
mechanism tensors, probability tables, EEG labels, future losses, opened test,
or lockbox assets.

- Zero-predictor hidden nMSE: 1
- Selected graph-field hidden nMSE: 1.0650427984
- Selected graph-field hidden cosine: 0.00901024199486
- Oracle target-field hidden nMSE: 0.902612996579
- Oracle target-field hidden cosine: 0.260763696528
- Selected forecast logit correlation: 0.00869445203859
- Oracle target-field logit correlation: 0.828948154462
- Oracle target-field logit MSE: 2.18971267387e-05
- Forecast-field logit MSE: 0.000106721236657

Incremental improvement over a scalar forecast is real but is not sufficient
for absolute observability.  The allowed interpretation is that the realized
field has a task-visible channel, whereas the current full-field forecast does
not preserve that channel reliably.
