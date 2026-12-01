# Medians: salt 64, 1000 questions per cell

**PASSED** against benchmark/marks.toml [medians].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| median_reject_1_cell_max | 0.0080 | <= 0.015 | pass |
| median_reject_1_mean | 0.0049 | 0.002 to 0.012 | pass |
| median_reject_5_cell_max | 0.0470 | <= 0.065 | pass |
| median_coverage_min | 0.9440 | >= 0.93 | pass |
| median_far_runs_power_at_100 | 0.8890 | >= 0.8 | pass |

How often the true law failed its held-out test at the 1% and 5% levels (it should be 1% and 5%), how often all its constants' 95% intervals held the truth together (no truth where the summary's target has no closed form), and how often a wrong law failed at the 1% level. Each cell: mean / median.

| Situation | Runs | True law rejected at 1% | at 5% | Coverage | Wrong law rejected at 1% |
| --- | --- | --- | --- | --- | --- |
| normal | 10 | 0.012 / 0.004 | 0.048 / 0.028 | 0.954 / 0.950 | 0.040 / 0.013 |
| normal | 20 | 0.006 / 0.002 | 0.044 / 0.028 | 0.944 / 0.961 | 0.066 / 0.015 |
| normal | 40 | 0.007 / 0.006 | 0.062 / 0.037 | 0.920 / 0.952 | 0.212 / 0.065 |
| normal | 100 | 0.007 / 0.006 | 0.058 / 0.039 | 0.948 / 0.956 | 0.680 / 0.291 |
| skewed | 10 | 0.009 / 0.004 | 0.035 / 0.031 | 0.933 / 0.952 | 0.584 / 0.430 |
| skewed | 20 | 0.014 / 0.008 | 0.060 / 0.033 | 0.950 / 0.959 | 0.969 / 0.866 |
| skewed | 40 | 0.014 / 0.008 | 0.046 / 0.043 | 0.932 / 0.945 | 1.000 / 1.000 |
| skewed | 100 | 0.009 / 0.007 | 0.045 / 0.039 | 0.939 / 0.950 | 1.000 / 1.000 |
| far runs | 10 | 0.005 / 0.001 | 0.024 / 0.022 | - / 0.965 | 0.018 / 0.021 |
| far runs | 20 | 0.004 / 0.005 | 0.031 / 0.032 | - / 0.961 | 0.081 / 0.097 |
| far runs | 40 | 0.005 / 0.000 | 0.037 / 0.027 | - / 0.965 | 0.276 / 0.354 |
| far runs | 100 | 0.006 / 0.005 | 0.042 / 0.047 | - / 0.944 | 0.819 / 0.889 |
| discrete | 10 | 0.004 / 0.007 | 0.041 / 0.037 | - / - | 0.582 / 0.407 |
| discrete | 20 | 0.011 / 0.004 | 0.044 / 0.026 | - / - | 0.968 / 0.868 |
| discrete | 40 | 0.010 / 0.004 | 0.045 / 0.032 | - / - | 1.000 / 0.999 |
| discrete | 100 | 0.013 / 0.007 | 0.052 / 0.038 | - / - | 1.000 / 1.000 |

Kepler 75fe1bed8f31692404ed6a9982266f460df8d9a8 (uncommitted changes: False), Python 3.12.3, 742 s.
