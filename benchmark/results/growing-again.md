# Counts and successes: salt 39, 2000 questions per cell

**PASSED** against benchmark/marks.toml [tallies_growing].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| reject_1_cell_max | 0.0220 | <= 0.03 | pass |
| reject_1_mean | 0.0118 | 0.008 to 0.016 | pass |
| growing_reject_1_mean | 0.0182 | <= 0.025 | pass |
| growing_constant_over_tallies | 5.2294 | >= 3.0 | pass |
| one_dispersion_reject_1_mean | 0.0124 | <= 0.016 | pass |
| reject_5_cell_max | 0.0730 | <= 0.09 | pass |
| coverage_min | 0.9265 | >= 0.905 | pass |

How often the true law failed its held-out test at the 1% level (it should be 1%), the worst share of 95% intervals holding the true value, and for counts how often a wrong law (a straight line) failed at the 1% level (the more the better).

| Situation | Runs | True law rejected at 1%: values | constant | tallies | at 5%: tallies | Coverage: constant | tallies | Wrong law rejected: constant | tallies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes-no | 20 | 0.000 | 0.013 | 0.013 | 0.043 | 0.948 | 0.948 | - | - |
| yes-no | 50 | 0.000 | 0.011 | 0.011 | 0.056 | 0.950 | 0.950 | - | - |
| yes-no | 200 | 0.000 | 0.009 | 0.009 | 0.053 | 0.950 | 0.950 | - | - |
| batch, binomial | 3 | 0.000 | 0.004 | 0.004 | 0.030 | 0.953 | 0.953 | - | - |
| batch, binomial | 5 | 0.000 | 0.006 | 0.006 | 0.029 | 0.955 | 0.955 | - | - |
| batch, binomial | 10 | 0.000 | 0.007 | 0.007 | 0.039 | 0.953 | 0.953 | - | - |
| batch, extra | 3 | 0.002 | 0.013 | 0.013 | 0.059 | 0.945 | 0.945 | - | - |
| batch, extra | 5 | 0.000 | 0.009 | 0.009 | 0.052 | 0.944 | 0.944 | - | - |
| batch, extra | 10 | 0.000 | 0.011 | 0.011 | 0.056 | 0.944 | 0.944 | - | - |
| counts, Poisson | 3 | 0.138 | 0.004 | 0.013 | 0.057 | 0.949 | 0.938 | 0.011 | 0.025 |
| counts, Poisson | 5 | 0.142 | 0.007 | 0.013 | 0.055 | 0.950 | 0.942 | 0.037 | 0.055 |
| counts, Poisson | 10 | 0.169 | 0.008 | 0.011 | 0.052 | 0.950 | 0.949 | 0.152 | 0.177 |
| counts, extra | 3 | 0.129 | 0.007 | 0.010 | 0.045 | 0.950 | 0.935 | 0.009 | 0.007 |
| counts, extra | 5 | 0.155 | 0.010 | 0.011 | 0.058 | 0.943 | 0.934 | 0.013 | 0.011 |
| counts, extra | 10 | 0.186 | 0.014 | 0.017 | 0.057 | 0.936 | 0.926 | 0.032 | 0.029 |
| counts, growing | 3 | 0.326 | 0.069 | 0.019 | 0.073 | 0.950 | 0.937 | 0.072 | 0.011 |
| counts, growing | 5 | 0.406 | 0.107 | 0.022 | 0.070 | 0.940 | 0.936 | 0.110 | 0.009 |
| counts, growing | 10 | 0.426 | 0.109 | 0.013 | 0.053 | 0.951 | 0.943 | 0.136 | 0.002 |

Kepler b529e36b17d5f7e7f92d10872011c91af757bc56 (uncommitted changes: False), Python 3.12.3, 9094 s.
