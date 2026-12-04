# TAP-ROUTECERT E7 full verification

Run time: 2026-07-19T03:10:06Z

Status: **PASS**

- 100 Monte Carlo replicates at each of 200, 800, and 3,200 fit samples
- 300 total replicate rows
- 295 rows in the declared Davis--Kahan applicability region
- 0 Davis--Kahan violations
- median rank-two projector error at 3,200 samples: 0.0749462
- median Spearman gain over the identity projection: 0.895580
- median AURC improvement over the identity projection: 0.452418

All preregistered checks passed:

1. exact anti-collapse trace constraint;
2. projector idempotence;
3. Ky--Fan fixed-rank optimality;
4. orthogonal feature-coordinate covariance;
5. zero Davis--Kahan violations;
6. task-subspace recovery;
7. improved selective-risk ranking under task-null nuisance.

The experiment is a synthetic algorithmic verification. It does not establish
natural-domain efficacy or replace calibration and a fresh lockbox.
