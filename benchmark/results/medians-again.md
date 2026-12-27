# Medians: salt 65, 1000 questions per cell

**PASSED** against benchmark/marks.toml [medians].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| median_reject_1_cell_max | 0.0120 | <= 0.015 | pass |
| median_reject_1_mean | 0.0060 | 0.002 to 0.012 | pass |
| median_reject_5_cell_max | 0.0470 | <= 0.065 | pass |
| median_coverage_min | 0.9470 | >= 0.93 | pass |
| median_far_runs_power_at_100 | 0.9000 | >= 0.8 | pass |

How often the true law failed its held-out test at the 1% and 5% levels (it should be 1% and 5%), how often all its constants' 95% intervals held the truth together (no truth where the summary's target has no closed form), and how often a wrong law failed at the 1% level. Each cell: mean / median.

| Situation | Runs | True law rejected at 1% | at 5% | Coverage | Wrong law rejected at 1% |
| --- | --- | --- | --- | --- | --- |
| normal | 10 | 0.013 / 0.004 | 0.058 / 0.033 | 0.934 / 0.959 | 0.035 / 0.016 |
| normal | 20 | 0.008 / 0.005 | 0.051 / 0.030 | 0.938 / 0.966 | 0.062 / 0.018 |
| normal | 40 | 0.009 / 0.006 | 0.049 / 0.030 | 0.934 / 0.959 | 0.230 / 0.074 |
| normal | 100 | 0.008 / 0.009 | 0.049 / 0.030 | 0.942 / 0.954 | 0.685 / 0.304 |
| skewed | 10 | 0.006 / 0.005 | 0.040 / 0.034 | 0.939 / 0.956 | 0.600 / 0.398 |
| skewed | 20 | 0.006 / 0.007 | 0.037 / 0.032 | 0.949 / 0.962 | 0.983 / 0.886 |
| skewed | 40 | 0.013 / 0.004 | 0.053 / 0.040 | 0.954 / 0.967 | 1.000 / 1.000 |
| skewed | 100 | 0.011 / 0.006 | 0.059 / 0.047 | 0.945 / 0.951 | 1.000 / 1.000 |
| far runs | 10 | 0.000 / 0.005 | 0.027 / 0.021 | - / 0.975 | 0.020 / 0.025 |
| far runs | 20 | 0.008 / 0.003 | 0.039 / 0.028 | - / 0.959 | 0.079 / 0.091 |
| far runs | 40 | 0.004 / 0.012 | 0.035 / 0.037 | - / 0.969 | 0.254 / 0.323 |
| far runs | 100 | 0.011 / 0.011 | 0.057 / 0.037 | - / 0.947 | 0.807 / 0.900 |
| discrete | 10 | 0.005 / 0.002 | 0.050 / 0.032 | - / - | 0.582 / 0.386 |
| discrete | 20 | 0.003 / 0.005 | 0.034 / 0.025 | - / - | 0.970 / 0.864 |
| discrete | 40 | 0.007 / 0.006 | 0.043 / 0.027 | - / - | 1.000 / 0.999 |
| discrete | 100 | 0.009 / 0.006 | 0.047 / 0.033 | - / - | 1.000 / 1.000 |

Kepler b529e36b17d5f7e7f92d10872011c91af757bc56 (uncommitted changes: False), Python 3.12.3, 1468 s.
