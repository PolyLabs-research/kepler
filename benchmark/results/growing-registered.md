# Counts and successes: salt 37, 2000 questions per cell

**PASSED** against benchmark/marks.toml [tallies_growing].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| reject_1_cell_max | 0.0190 | <= 0.03 | pass |
| reject_1_mean | 0.0106 | 0.008 to 0.016 | pass |
| growing_reject_1_mean | 0.0147 | <= 0.025 | pass |
| growing_constant_over_tallies | 5.8068 | >= 3.0 | pass |
| one_dispersion_reject_1_mean | 0.0113 | <= 0.016 | pass |
| reject_5_cell_max | 0.0770 | <= 0.09 | pass |
| coverage_min | 0.9340 | >= 0.905 | pass |

How often the true law failed its held-out test at the 1% level (it should be 1%), the worst share of 95% intervals holding the true value, and for counts how often a wrong law (a straight line) failed at the 1% level (the more the better).

| Situation | Runs | True law rejected at 1%: values | constant | tallies | at 5%: tallies | Coverage: constant | tallies | Wrong law rejected: constant | tallies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes-no | 20 | 0.000 | 0.004 | 0.004 | 0.046 | 0.948 | 0.948 | - | - |
| yes-no | 50 | 0.000 | 0.010 | 0.010 | 0.048 | 0.946 | 0.946 | - | - |
| yes-no | 200 | 0.000 | 0.011 | 0.011 | 0.053 | 0.949 | 0.949 | - | - |
| batch, binomial | 3 | 0.000 | 0.005 | 0.005 | 0.028 | 0.956 | 0.956 | - | - |
| batch, binomial | 5 | 0.000 | 0.002 | 0.002 | 0.029 | 0.949 | 0.949 | - | - |
| batch, binomial | 10 | 0.000 | 0.009 | 0.009 | 0.040 | 0.948 | 0.948 | - | - |
| batch, extra | 3 | 0.001 | 0.015 | 0.015 | 0.065 | 0.949 | 0.949 | - | - |
| batch, extra | 5 | 0.000 | 0.010 | 0.010 | 0.061 | 0.943 | 0.943 | - | - |
| batch, extra | 10 | 0.000 | 0.011 | 0.011 | 0.051 | 0.947 | 0.947 | - | - |
| counts, Poisson | 3 | 0.137 | 0.009 | 0.017 | 0.066 | 0.946 | 0.940 | 0.011 | 0.024 |
| counts, Poisson | 5 | 0.137 | 0.003 | 0.008 | 0.049 | 0.951 | 0.945 | 0.030 | 0.046 |
| counts, Poisson | 10 | 0.161 | 0.007 | 0.013 | 0.058 | 0.941 | 0.941 | 0.151 | 0.176 |
| counts, extra | 3 | 0.135 | 0.009 | 0.009 | 0.046 | 0.952 | 0.942 | 0.010 | 0.009 |
| counts, extra | 5 | 0.172 | 0.011 | 0.013 | 0.058 | 0.952 | 0.942 | 0.013 | 0.011 |
| counts, extra | 10 | 0.164 | 0.009 | 0.007 | 0.049 | 0.942 | 0.934 | 0.030 | 0.022 |
| counts, growing | 3 | 0.350 | 0.070 | 0.019 | 0.077 | 0.949 | 0.941 | 0.072 | 0.011 |
| counts, growing | 5 | 0.374 | 0.075 | 0.011 | 0.051 | 0.949 | 0.945 | 0.069 | 0.004 |
| counts, growing | 10 | 0.415 | 0.110 | 0.013 | 0.051 | 0.951 | 0.944 | 0.114 | 0.003 |

Kepler 5f2cfd50acabbbf9337629b8b878363a59227a97 (uncommitted changes: False), Python 3.12.3, 5278 s.
