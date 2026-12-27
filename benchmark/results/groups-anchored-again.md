# Groups: salt 57, 1000 questions per cell

**PASSED** against benchmark/marks.toml [groups_anchored].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| false_verdict_cell_max | 0.0150 | <= 0.03 | pass |
| undecided_cell_max | 0.0050 | <= 0.02 | pass |
| right_mean | 0.9422 | >= 0.85 | pass |
| right_with_5_or_more_runs_min | 0.9030 | >= 0.8 | pass |
| gain_over_unanchored | 0.8580 | >= 0.5 | pass |
| tie_reject_1_cell_max | 0.0150 | <= 0.025 | pass |
| all_ties_reject_1_max | 0.0170 | <= 0.025 | pass |
| right_where_exponents_differ_at_10_runs | 0.8640 | >= 0.7 | pass |

The test that the groups share the exponent (rate), at the 1% level: where they do it should reject 1% of the time; in "exponent differs" they do not, and the more the better. Then how often the shared constant's 95% interval holds the truth, and the held-out test of the true pattern's fit over every group's new settings at the 1% level. Each cell: varying / anchored (held out: varying / anchored).

| Situation | Runs | Tie rejected at 1% | Coverage | Held out rejected at 1% |
| --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.007 / 0.007 | 0.972 / 0.972 | 0.012 / 0.012 |
| shared exponent | 5 | 0.013 / 0.013 | 0.951 / 0.951 | 0.016 / 0.016 |
| shared exponent | 10 | 0.011 / 0.011 | 0.955 / 0.955 | 0.015 / 0.015 |
| all shared | 3 | 0.010 / 0.010 | 0.956 / 0.956 | 0.006 / 0.006 |
| all shared | 5 | 0.003 / 0.003 | 0.951 / 0.951 | 0.016 / 0.016 |
| all shared | 10 | 0.012 / 0.012 | 0.949 / 0.949 | 0.012 / 0.012 |
| groups scatter differently | 3 | 0.006 / 0.006 | 0.972 / 0.972 | 0.009 / 0.009 |
| groups scatter differently | 5 | 0.012 / 0.012 | 0.955 / 0.955 | 0.012 / 0.012 |
| groups scatter differently | 10 | 0.013 / 0.013 | 0.961 / 0.961 | 0.007 / 0.007 |
| scatter follows the mean | 3 | 0.015 / 0.015 | 0.954 / 0.954 | 0.004 / 0.004 |
| scatter follows the mean | 5 | 0.007 / 0.007 | 0.950 / 0.950 | 0.009 / 0.009 |
| scatter follows the mean | 10 | 0.013 / 0.013 | 0.950 / 0.950 | 0.011 / 0.011 |
| exponent differs | 3 | 0.212 / 0.212 | - / - | - / - |
| exponent differs | 5 | 0.478 / 0.478 | - / - | - / - |
| exponent differs | 10 | 0.864 / 0.864 | - / - | - / - |

The verdict (right / undecided / hidden / false, as shares of the questions; `false` is the one that claims a difference which is not there):

| Situation | Runs | varying | anchored |
| --- | --- | --- | --- |
| shared exponent | 3 | 0.01 / 0.90 / 0.08 / 0.01 | 0.91 / 0.00 / 0.08 / 0.01 |
| shared exponent | 5 | 0.04 / 0.94 / 0.00 / 0.01 | 0.98 / 0.00 / 0.00 / 0.01 |
| shared exponent | 10 | 0.08 / 0.91 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 3 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 5 | 0.99 / 0.00 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.00 |
| all shared | 10 | 0.98 / 0.01 / 0.00 / 0.01 | 0.98 / 0.01 / 0.00 / 0.01 |
| groups scatter differently | 3 | 0.01 / 0.59 / 0.39 / 0.01 | 0.60 / 0.00 / 0.39 / 0.01 |
| groups scatter differently | 5 | 0.02 / 0.88 / 0.09 / 0.01 | 0.90 / 0.00 / 0.09 / 0.01 |
| groups scatter differently | 10 | 0.05 / 0.94 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 3 | 0.98 / 0.00 / 0.00 / 0.01 | 0.98 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 5 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 10 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| exponent differs | 3 | 0.02 / 0.67 / 0.31 / 0.00 | 0.21 / 0.00 / 0.79 / 0.00 |
| exponent differs | 5 | 0.07 / 0.41 / 0.52 / 0.00 | 0.48 / 0.00 / 0.52 / 0.00 |
| exponent differs | 10 | 0.31 / 0.03 / 0.66 / 0.00 | 0.86 / 0.00 / 0.14 / 0.00 |

Kepler b529e36b17d5f7e7f92d10872011c91af757bc56 (uncommitted changes: False), Python 3.12.3, 3658 s.
