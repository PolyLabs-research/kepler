# Groups: salt 54, 1000 questions per cell

**PASSED** against benchmark/marks.toml [groups_anchored].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| false_verdict_cell_max | 0.0170 | <= 0.03 | pass |
| undecided_cell_max | 0.0050 | <= 0.02 | pass |
| right_mean | 0.9400 | >= 0.85 | pass |
| right_with_5_or_more_runs_min | 0.9200 | >= 0.8 | pass |
| gain_over_unanchored | 0.8453 | >= 0.5 | pass |
| tie_reject_1_cell_max | 0.0170 | <= 0.025 | pass |
| all_ties_reject_1_max | 0.0090 | <= 0.025 | pass |
| right_where_exponents_differ_at_10_runs | 0.8620 | >= 0.7 | pass |

The test that the groups share the exponent (rate), at the 1% level: where they do it should reject 1% of the time; in "exponent differs" they do not, and the more the better. Then how often the shared constant's 95% interval holds the truth, and the held-out test of the true pattern's fit over every group's new settings at the 1% level. Each cell: varying / anchored (held out: varying / anchored).

| Situation | Runs | Tie rejected at 1% | Coverage | Held out rejected at 1% |
| --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.016 / 0.017 | 0.952 / 0.969 | 0.013 / 0.013 |
| shared exponent | 5 | 0.014 / 0.012 | 0.952 / 0.957 | 0.012 / 0.012 |
| shared exponent | 10 | 0.012 / 0.011 | 0.961 / 0.964 | 0.009 / 0.010 |
| all shared | 3 | 0.006 / 0.006 | 0.946 / 0.946 | 0.015 / 0.015 |
| all shared | 5 | 0.006 / 0.007 | 0.949 / 0.949 | 0.012 / 0.013 |
| all shared | 10 | 0.002 / 0.003 | 0.954 / 0.954 | 0.013 / 0.013 |
| groups scatter differently | 3 | 0.009 / 0.011 | 0.953 / 0.958 | 0.011 / 0.011 |
| groups scatter differently | 5 | 0.013 / 0.009 | 0.958 / 0.960 | 0.009 / 0.003 |
| groups scatter differently | 10 | 0.010 / 0.011 | 0.956 / 0.956 | 0.011 / 0.012 |
| scatter follows the mean | 3 | 0.018 / 0.016 | 0.949 / 0.953 | 0.007 / 0.007 |
| scatter follows the mean | 5 | 0.010 / 0.010 | 0.955 / 0.955 | 0.010 / 0.011 |
| scatter follows the mean | 10 | 0.012 / 0.014 | 0.951 / 0.951 | 0.014 / 0.013 |
| exponent differs | 3 | 0.217 / 0.220 | - / - | - / - |
| exponent differs | 5 | 0.448 / 0.451 | - / - | - / - |
| exponent differs | 10 | 0.862 / 0.862 | - / - | - / - |

The verdict (right / undecided / hidden / false, as shares of the questions; `false` is the one that claims a difference which is not there):

| Situation | Runs | varying | anchored |
| --- | --- | --- | --- |
| shared exponent | 3 | 0.02 / 0.89 / 0.07 / 0.02 | 0.90 / 0.00 / 0.08 / 0.02 |
| shared exponent | 5 | 0.04 / 0.95 / 0.00 / 0.01 | 0.98 / 0.00 / 0.00 / 0.01 |
| shared exponent | 10 | 0.10 / 0.89 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 3 | 0.99 / 0.00 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 5 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.00 |
| all shared | 10 | 0.99 / 0.01 / 0.00 / 0.00 | 0.99 / 0.01 / 0.00 / 0.00 |
| groups scatter differently | 3 | 0.03 / 0.53 / 0.43 / 0.01 | 0.56 / 0.00 / 0.43 / 0.01 |
| groups scatter differently | 5 | 0.02 / 0.89 / 0.07 / 0.01 | 0.92 / 0.00 / 0.07 / 0.01 |
| groups scatter differently | 10 | 0.06 / 0.93 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 3 | 0.98 / 0.00 / 0.00 / 0.02 | 0.98 / 0.00 / 0.00 / 0.02 |
| scatter follows the mean | 5 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 10 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| exponent differs | 3 | 0.03 / 0.64 / 0.33 / 0.00 | 0.22 / 0.00 / 0.78 / 0.00 |
| exponent differs | 5 | 0.06 / 0.43 / 0.51 / 0.00 | 0.45 / 0.00 / 0.55 / 0.00 |
| exponent differs | 10 | 0.29 / 0.03 / 0.68 / 0.00 | 0.86 / 0.00 / 0.14 / 0.00 |

Kepler e142659e273f88510e396ebbbe53b917ba73dd96 (uncommitted changes: False), Python 3.12.3, 1992 s.
