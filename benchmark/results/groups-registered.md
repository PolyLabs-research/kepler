# Groups: salt 52, 2000 questions per cell

**PASSED** against benchmark/marks.toml [groups].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| varying_tie_reject_1_cell_max | 0.0135 | <= 0.02 | pass |
| varying_tie_reject_1_mean | 0.0107 | 0.006 to 0.014 | pass |
| varying_tie_reject_5_cell_max | 0.0610 | <= 0.075 | pass |
| varying_coverage_min | 0.9454 | >= 0.925 | pass |
| varying_held_reject_1_cell_max | 0.0150 | <= 0.02 | pass |
| varying_held_reject_1_mean | 0.0107 | 0.006 to 0.014 | pass |
| varying_false_verdict_cell_max | 0.0150 | <= 0.03 | pass |
| pooled_plain_tie_reject_1_cell_max | 0.0145 | <= 0.025 | pass |
| pooled_plain_held_reject_1_cell_max | 0.0100 | <= 0.02 | pass |
| today_tie_reject_1_at_3_runs | 0.3389 | >= 0.15 | pass |
| pooled_follows_mean_held_reject_1 | 0.9897 | >= 0.5 | pass |
| pooled_follows_mean_tie_reject_1 | 0.0836 | >= 0.03 | pass |
| varying_power_at_10_runs | 0.8670 | >= 0.75 | pass |
| varying_power_below_pooled | 0.0185 | <= 0.05 | pass |

The test that the groups share the exponent (rate), at the 1% level: where they do it should reject 1% of the time; in "exponent differs" they do not, and the more the better. Then how often the true sharing pattern is the one chosen, how often the shared constant's 95% interval holds the truth, and the held-out test of the true pattern's fit over every group's new settings at the 1% level.

| Situation | Runs | Tie rejected at 1%: today | pooled | varying | True pattern chosen: today | pooled | varying | Coverage: today | pooled | varying | Held out rejected at 1%: pooled | varying |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.333 | 0.009 | 0.009 | 0.49 | 0.64 | 0.63 | 0.578 | 0.951 | 0.952 | 0.009 | 0.011 |
| shared exponent | 5 | 0.115 | 0.006 | 0.006 | 0.65 | 0.71 | 0.70 | 0.781 | 0.950 | 0.953 | 0.009 | 0.007 |
| shared exponent | 10 | 0.043 | 0.013 | 0.013 | 0.76 | 0.79 | 0.79 | 0.891 | 0.951 | 0.950 | 0.010 | 0.013 |
| all shared | 3 | 0.324 | 0.010 | 0.009 | 0.49 | 0.99 | 0.97 | 0.481 | 0.956 | 0.959 | 0.007 | 0.011 |
| all shared | 5 | 0.111 | 0.015 | 0.013 | 0.82 | 0.99 | 0.98 | 0.723 | 0.951 | 0.952 | 0.007 | 0.008 |
| all shared | 10 | 0.041 | 0.009 | 0.007 | 0.96 | 0.99 | 0.99 | 0.883 | 0.960 | 0.960 | 0.004 | 0.008 |
| groups scatter differently | 3 | 0.339 | 0.021 | 0.012 | 0.44 | 0.50 | 0.49 | 0.626 | 0.945 | 0.953 | 0.030 | 0.015 |
| groups scatter differently | 5 | 0.130 | 0.023 | 0.011 | 0.60 | 0.64 | 0.60 | 0.802 | 0.948 | 0.951 | 0.033 | 0.013 |
| groups scatter differently | 10 | 0.036 | 0.017 | 0.011 | 0.70 | 0.70 | 0.68 | 0.895 | 0.955 | 0.957 | 0.025 | 0.012 |
| scatter follows the mean | 3 | 0.360 | 0.075 | 0.012 | 0.72 | 0.94 | 0.91 | 0.554 | 0.849 | 0.952 | 0.983 | 0.013 |
| scatter follows the mean | 5 | 0.131 | 0.088 | 0.013 | 0.92 | 0.94 | 0.93 | 0.766 | 0.844 | 0.951 | 0.991 | 0.011 |
| scatter follows the mean | 10 | 0.051 | 0.087 | 0.012 | 0.98 | 0.95 | 0.93 | 0.888 | 0.857 | 0.945 | 0.995 | 0.007 |
| exponent differs | 3 | 0.649 | 0.235 | 0.216 | 0.22 | 0.01 | 0.03 | - | - | - | - | - |
| exponent differs | 5 | 0.673 | 0.457 | 0.449 | 0.15 | 0.03 | 0.04 | - | - | - | - | - |
| exponent differs | 10 | 0.896 | 0.876 | 0.867 | 0.27 | 0.17 | 0.19 | - | - | - | - | - |

The verdict (right / undecided / hidden / false, as shares of the questions; `false` is the one that claims a difference which is not there):

| Situation | Runs | today | pooled | varying |
| --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.13 / 0.52 / 0.01 / 0.33 | 0.02 / 0.90 / 0.07 / 0.01 | 0.02 / 0.88 / 0.09 / 0.01 |
| shared exponent | 5 | 0.13 / 0.75 / 0.00 / 0.11 | 0.05 / 0.94 / 0.00 / 0.01 | 0.05 / 0.95 / 0.00 / 0.01 |
| shared exponent | 10 | 0.18 / 0.78 / 0.00 / 0.04 | 0.11 / 0.88 / 0.00 / 0.01 | 0.10 / 0.89 / 0.00 / 0.01 |
| all shared | 3 | 0.41 / 0.24 / 0.00 / 0.35 | 0.99 / 0.01 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 5 | 0.75 / 0.14 / 0.00 / 0.11 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 10 | 0.93 / 0.04 / 0.00 / 0.03 | 0.99 / 0.00 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.00 |
| groups scatter differently | 3 | 0.11 / 0.52 / 0.03 / 0.34 | 0.03 / 0.71 / 0.24 / 0.02 | 0.02 / 0.56 / 0.40 / 0.01 |
| groups scatter differently | 5 | 0.09 / 0.77 / 0.01 / 0.13 | 0.04 / 0.91 / 0.03 / 0.02 | 0.02 / 0.89 / 0.08 / 0.01 |
| groups scatter differently | 10 | 0.11 / 0.85 / 0.00 / 0.04 | 0.08 / 0.90 / 0.00 / 0.02 | 0.05 / 0.94 / 0.00 / 0.01 |
| scatter follows the mean | 3 | 0.64 / 0.00 / 0.00 / 0.36 | 0.92 / 0.00 / 0.00 / 0.08 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 5 | 0.87 / 0.00 / 0.00 / 0.13 | 0.91 / 0.00 / 0.00 / 0.09 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 10 | 0.95 / 0.00 / 0.00 / 0.05 | 0.91 / 0.00 / 0.00 / 0.09 | 0.99 / 0.00 / 0.00 / 0.01 |
| exponent differs | 3 | 0.30 / 0.15 / 0.55 / 0.00 | 0.03 / 0.71 / 0.26 / 0.00 | 0.02 / 0.65 / 0.33 / 0.00 |
| exponent differs | 5 | 0.24 / 0.14 / 0.62 / 0.00 | 0.07 / 0.43 / 0.50 / 0.00 | 0.06 / 0.43 / 0.51 / 0.00 |
| exponent differs | 10 | 0.43 / 0.01 / 0.56 / 0.00 | 0.32 / 0.02 / 0.66 / 0.00 | 0.31 / 0.02 / 0.67 / 0.00 |

Kepler 18fd6672d1c2079f10a62d8aae42c00cb4ceb4b7 (uncommitted changes: False), Python 3.12.3, 3146 s.
