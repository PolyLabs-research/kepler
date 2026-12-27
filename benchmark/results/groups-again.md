# Groups: salt 56, 2000 questions per cell

**PASSED** against benchmark/marks.toml [groups].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| varying_tie_reject_1_cell_max | 0.0120 | <= 0.02 | pass |
| varying_tie_reject_1_mean | 0.0096 | 0.006 to 0.014 | pass |
| varying_tie_reject_5_cell_max | 0.0555 | <= 0.075 | pass |
| varying_coverage_min | 0.9415 | >= 0.925 | pass |
| varying_held_reject_1_cell_max | 0.0150 | <= 0.02 | pass |
| varying_held_reject_1_mean | 0.0102 | 0.006 to 0.014 | pass |
| varying_false_verdict_cell_max | 0.0125 | <= 0.03 | pass |
| pooled_plain_tie_reject_1_cell_max | 0.0115 | <= 0.025 | pass |
| pooled_plain_held_reject_1_cell_max | 0.0115 | <= 0.02 | pass |
| today_tie_reject_1_at_3_runs | 0.3310 | >= 0.15 | pass |
| pooled_follows_mean_held_reject_1 | 0.9890 | >= 0.5 | pass |
| pooled_follows_mean_tie_reject_1 | 0.0821 | >= 0.03 | pass |
| varying_power_at_10_runs | 0.8585 | >= 0.75 | pass |
| varying_power_below_pooled | 0.0255 | <= 0.05 | pass |

The test that the groups share the exponent (rate), at the 1% level: where they do it should reject 1% of the time; in "exponent differs" they do not, and the more the better. Then how often the shared constant's 95% interval holds the truth, and the held-out test of the true pattern's fit over every group's new settings at the 1% level. Each cell: today / pooled / varying / anchored (held out: pooled / varying / anchored).

| Situation | Runs | Tie rejected at 1% | Coverage | Held out rejected at 1% |
| --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.328 / 0.011 / 0.009 / 0.009 | 0.584 / 0.959 / 0.970 / 0.970 | 0.011 / 0.013 / 0.013 |
| shared exponent | 5 | 0.118 / 0.010 / 0.009 / 0.009 | 0.795 / 0.958 / 0.966 / 0.966 | 0.007 / 0.009 / 0.009 |
| shared exponent | 10 | 0.037 / 0.010 / 0.010 / 0.010 | 0.890 / 0.951 / 0.954 / 0.954 | 0.009 / 0.008 / 0.008 |
| all shared | 3 | 0.317 / 0.009 / 0.008 / 0.008 | 0.481 / 0.950 / 0.957 / 0.957 | 0.007 / 0.010 / 0.010 |
| all shared | 5 | 0.119 / 0.010 / 0.010 / 0.010 | 0.748 / 0.951 / 0.954 / 0.954 | 0.006 / 0.007 / 0.007 |
| all shared | 10 | 0.034 / 0.007 / 0.006 / 0.006 | 0.876 / 0.939 / 0.942 / 0.942 | 0.011 / 0.009 / 0.009 |
| groups scatter differently | 3 | 0.333 / 0.020 / 0.011 / 0.011 | 0.601 / 0.948 / 0.964 / 0.964 | 0.034 / 0.012 / 0.012 |
| groups scatter differently | 5 | 0.123 / 0.024 / 0.012 / 0.012 | 0.795 / 0.946 / 0.956 / 0.956 | 0.033 / 0.011 / 0.011 |
| groups scatter differently | 10 | 0.042 / 0.017 / 0.009 / 0.009 | 0.894 / 0.943 / 0.949 / 0.949 | 0.038 / 0.015 / 0.015 |
| scatter follows the mean | 3 | 0.347 / 0.076 / 0.011 / 0.011 | 0.551 / 0.838 / 0.956 / 0.956 | 0.982 / 0.011 / 0.011 |
| scatter follows the mean | 5 | 0.133 / 0.086 / 0.012 / 0.012 | 0.775 / 0.843 / 0.947 / 0.947 | 0.994 / 0.008 / 0.008 |
| scatter follows the mean | 10 | 0.045 / 0.084 / 0.008 / 0.008 | 0.880 / 0.859 / 0.956 / 0.956 | 0.990 / 0.009 / 0.009 |
| exponent differs | 3 | 0.659 / 0.254 / 0.228 / 0.228 | - / - / - / - | - / - / - |
| exponent differs | 5 | 0.691 / 0.508 / 0.488 / 0.488 | - / - / - / - | - / - / - |
| exponent differs | 10 | 0.900 / 0.864 / 0.859 / 0.859 | - / - / - / - | - / - / - |

The verdict (right / undecided / hidden / false, as shares of the questions; `false` is the one that claims a difference which is not there):

| Situation | Runs | today | pooled | varying | anchored |
| --- | --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.66 / 0.00 / 0.01 / 0.33 | 0.03 / 0.90 / 0.06 / 0.01 | 0.02 / 0.88 / 0.09 / 0.01 | 0.90 / 0.00 / 0.09 / 0.01 |
| shared exponent | 5 | 0.88 / 0.00 / 0.00 / 0.12 | 0.03 / 0.96 / 0.00 / 0.01 | 0.03 / 0.96 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| shared exponent | 10 | 0.96 / 0.00 / 0.00 / 0.04 | 0.10 / 0.89 / 0.00 / 0.01 | 0.10 / 0.89 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 3 | 0.40 / 0.07 / 0.00 / 0.52 | 0.99 / 0.00 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 5 | 0.76 / 0.06 / 0.00 / 0.18 | 0.99 / 0.00 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.00 |
| all shared | 10 | 0.93 / 0.02 / 0.00 / 0.05 | 0.99 / 0.01 / 0.00 / 0.00 | 0.99 / 0.01 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.01 |
| groups scatter differently | 3 | 0.63 / 0.01 / 0.03 / 0.33 | 0.02 / 0.69 / 0.27 / 0.02 | 0.01 / 0.55 / 0.43 / 0.01 | 0.56 / 0.00 / 0.43 / 0.01 |
| groups scatter differently | 5 | 0.87 / 0.00 / 0.00 / 0.12 | 0.04 / 0.90 / 0.04 / 0.02 | 0.03 / 0.88 / 0.08 / 0.01 | 0.91 / 0.00 / 0.08 / 0.01 |
| groups scatter differently | 10 | 0.96 / 0.00 / 0.00 / 0.04 | 0.09 / 0.90 / 0.00 / 0.02 | 0.05 / 0.94 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 3 | 0.65 / 0.00 / 0.00 / 0.35 | 0.92 / 0.00 / 0.00 / 0.08 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 5 | 0.87 / 0.00 / 0.00 / 0.13 | 0.91 / 0.00 / 0.00 / 0.09 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 10 | 0.96 / 0.00 / 0.00 / 0.04 | 0.92 / 0.00 / 0.00 / 0.08 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| exponent differs | 3 | 0.66 / 0.00 / 0.34 / 0.00 | 0.02 / 0.69 / 0.29 / 0.00 | 0.02 / 0.67 / 0.31 / 0.00 | 0.23 / 0.00 / 0.77 / 0.00 |
| exponent differs | 5 | 0.69 / 0.00 / 0.31 / 0.00 | 0.07 / 0.38 / 0.55 / 0.00 | 0.07 / 0.40 / 0.53 / 0.00 | 0.49 / 0.00 / 0.51 / 0.00 |
| exponent differs | 10 | 0.90 / 0.00 / 0.10 / 0.00 | 0.33 / 0.02 / 0.65 / 0.00 | 0.32 / 0.03 / 0.65 / 0.00 | 0.86 / 0.00 / 0.14 / 0.00 |

Kepler b529e36b17d5f7e7f92d10872011c91af757bc56 (uncommitted changes: False), Python 3.12.3, 9405 s.
