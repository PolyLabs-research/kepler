# Groups: salt 55, 1000 questions per cell

**PASSED** against benchmark/marks.toml [groups_anchored].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| false_verdict_cell_max | 0.0180 | <= 0.03 | pass |
| undecided_cell_max | 0.0050 | <= 0.02 | pass |
| right_mean | 0.9433 | >= 0.85 | pass |
| right_with_5_or_more_runs_min | 0.9160 | >= 0.8 | pass |
| gain_over_unanchored | 0.8528 | >= 0.5 | pass |
| tie_reject_1_cell_max | 0.0180 | <= 0.025 | pass |
| all_ties_reject_1_max | 0.0110 | <= 0.025 | pass |
| right_where_exponents_differ_at_10_runs | 0.8650 | >= 0.7 | pass |

The test that the groups share the exponent (rate), at the 1% level: where they do it should reject 1% of the time; in "exponent differs" they do not, and the more the better. Then how often the shared constant's 95% interval holds the truth, and the held-out test of the true pattern's fit over every group's new settings at the 1% level. Each cell: varying / anchored (held out: varying / anchored).

| Situation | Runs | Tie rejected at 1% | Coverage | Held out rejected at 1% |
| --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.003 / 0.004 | 0.947 / 0.962 | 0.014 / 0.015 |
| shared exponent | 5 | 0.009 / 0.008 | 0.947 / 0.951 | 0.013 / 0.012 |
| shared exponent | 10 | 0.012 / 0.012 | 0.940 / 0.942 | 0.011 / 0.012 |
| all shared | 3 | 0.007 / 0.009 | 0.953 / 0.953 | 0.015 / 0.015 |
| all shared | 5 | 0.005 / 0.005 | 0.947 / 0.947 | 0.011 / 0.012 |
| all shared | 10 | 0.009 / 0.008 | 0.960 / 0.960 | 0.006 / 0.006 |
| groups scatter differently | 3 | 0.019 / 0.018 | 0.945 / 0.956 | 0.013 / 0.011 |
| groups scatter differently | 5 | 0.007 / 0.007 | 0.955 / 0.958 | 0.007 / 0.008 |
| groups scatter differently | 10 | 0.009 / 0.009 | 0.943 / 0.945 | 0.017 / 0.016 |
| scatter follows the mean | 3 | 0.014 / 0.010 | 0.938 / 0.940 | 0.007 / 0.008 |
| scatter follows the mean | 5 | 0.015 / 0.016 | 0.945 / 0.945 | 0.007 / 0.007 |
| scatter follows the mean | 10 | 0.010 / 0.010 | 0.950 / 0.950 | 0.012 / 0.014 |
| exponent differs | 3 | 0.203 / 0.207 | - / - | - / - |
| exponent differs | 5 | 0.472 / 0.481 | - / - | - / - |
| exponent differs | 10 | 0.873 / 0.865 | - / - | - / - |

The verdict (right / undecided / hidden / false, as shares of the questions; `false` is the one that claims a difference which is not there):

| Situation | Runs | varying | anchored |
| --- | --- | --- | --- |
| shared exponent | 3 | 0.02 / 0.88 / 0.09 / 0.00 | 0.91 / 0.00 / 0.09 / 0.00 |
| shared exponent | 5 | 0.04 / 0.95 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| shared exponent | 10 | 0.10 / 0.89 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 3 | 0.99 / 0.00 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 5 | 0.99 / 0.00 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 10 | 0.99 / 0.01 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.01 |
| groups scatter differently | 3 | 0.02 / 0.58 / 0.39 / 0.02 | 0.59 / 0.01 / 0.39 / 0.02 |
| groups scatter differently | 5 | 0.03 / 0.89 / 0.08 / 0.01 | 0.92 / 0.00 / 0.08 / 0.01 |
| groups scatter differently | 10 | 0.05 / 0.94 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 3 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 5 | 0.98 / 0.00 / 0.00 / 0.02 | 0.98 / 0.00 / 0.00 / 0.02 |
| scatter follows the mean | 10 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| exponent differs | 3 | 0.02 / 0.70 / 0.28 / 0.00 | 0.21 / 0.00 / 0.79 / 0.00 |
| exponent differs | 5 | 0.06 / 0.42 / 0.52 / 0.00 | 0.48 / 0.00 / 0.52 / 0.00 |
| exponent differs | 10 | 0.35 / 0.02 / 0.63 / 0.00 | 0.86 / 0.00 / 0.14 / 0.00 |

Kepler b3f563202da14120cf3c40da518a55490f408309 (uncommitted changes: False), Python 3.12.3, 2460 s.
