# Theory V4 experiment suite status

Frozen at: 2026-07-18T23:37:04.439272+00:00
Mode: `full`; replicates: `100`

- E1 passed: True
- E2 passed: True
- E3 passed: True
- E4 passed: True
- E5 passed: True
- E6 passed: True
- Overall E1--E6 passed: True

The suite treats zero perturbation-bound violations and complete posterior-bound coverage as hard conditions. The slope-one rule applies only to non-cancelling first variations; the predeclared cancelling direction is expected to have slope two.

E5 separates reference risk from loss displacement and labels its Hoeffding UCB as an independent-sample theorem check. E6 proves non-implication by paired loss swaps; it does not require natural-data action AUC to equal 0.5.
