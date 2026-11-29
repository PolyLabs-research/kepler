# Scatter that changes with x: salt 42, 2000 questions per cell

**PASSED** against benchmark/marks.toml [scatter].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| varying_reject_1_cell_max | 0.0176 | <= 0.02 | pass |
| varying_reject_1_mean | 0.0116 | 0.007 to 0.013 | pass |
| varying_reject_5_cell_max | 0.0673 | <= 0.075 | pass |
| varying_coverage_min | 0.9315 | >= 0.925 | pass |
| pooled_growing_reject_1_min | 0.6148 | >= 0.25 | pass |
| pooled_shrinking_reject_1_max | 0.0005 | <= 0.003 | pass |

How often the true law failed its held-out test at the 1% level (it should be 1%), the worst share of 95% intervals holding the true value, and how often a wrong law failed at the 1% level (the more the better).

| Situation | Runs | True law rejected at 1%: pooled | varying | at 5%: varying | Coverage: pooled | varying | Wrong law rejected: pooled | varying |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| relative | 3 | 0.011 | 0.011 | 0.050 | 0.944 | 0.948 | 0.011 | 0.011 |
| relative | 5 | 0.011 | 0.011 | 0.049 | 0.943 | 0.949 | 0.018 | 0.017 |
| relative | 10 | 0.011 | 0.011 | 0.050 | 0.944 | 0.945 | 0.034 | 0.031 |
| absolute, rising | 3 | 0.001 | 0.012 | 0.056 | 0.893 | 0.941 | 1.000 | 1.000 |
| absolute, rising | 5 | 0.000 | 0.013 | 0.062 | 0.892 | 0.950 | 1.000 | 1.000 |
| absolute, rising | 10 | 0.001 | 0.011 | 0.058 | 0.871 | 0.931 | 1.000 | 1.000 |
| absolute, falling | 3 | 0.701 | 0.013 | 0.044 | 0.869 | 0.956 | 1.000 | 1.000 |
| absolute, falling | 5 | 0.740 | 0.011 | 0.049 | 0.856 | 0.952 | 1.000 | 1.000 |
| absolute, falling | 10 | 0.779 | 0.006 | 0.045 | 0.845 | 0.953 | 1.000 | 1.000 |
| shot noise | 3 | 0.002 | 0.013 | 0.058 | 0.911 | 0.952 | 1.000 | 1.000 |
| shot noise | 5 | 0.001 | 0.009 | 0.048 | 0.902 | 0.960 | 1.000 | 1.000 |
| shot noise | 10 | 0.000 | 0.018 | 0.067 | 0.865 | 0.936 | 1.000 | 1.000 |
| relative, linear | 3 | 0.432 | 0.013 | 0.045 | 0.887 | 0.951 | 0.470 | 0.033 |
| relative, linear | 5 | 0.513 | 0.011 | 0.052 | 0.891 | 0.958 | 0.596 | 0.061 |
| relative, linear | 10 | 0.523 | 0.013 | 0.056 | 0.877 | 0.949 | 0.727 | 0.148 |

Kepler 5545264c38f7f45467ad6e70f0096a9d09d8a117 (uncommitted changes: False), Python 3.12.3, 719 s.
