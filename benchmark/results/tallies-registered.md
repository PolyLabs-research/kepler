# Counts and successes: salt 34, 2000 questions per cell

**PASSED** against benchmark/marks.toml [tallies] (the marks leave out "counts, growing", the situation kepler.tallies does not model).

| Check | Value | Mark | |
| --- | --- | --- | --- |
| tallies_reject_1_cell_max | 0.0135 | <= 0.02 | pass |
| tallies_reject_1_mean | 0.0080 | 0.006 to 0.013 | pass |
| tallies_reject_5_cell_max | 0.0545 | <= 0.075 | pass |
| tallies_coverage_min | 0.9370 | >= 0.925 | pass |
| values_counts_reject_1_min | 0.1496 | >= 0.05 | pass |

How often the true law failed its held-out test at the 1% and 5% levels, and the worst share of 95% intervals holding the true value.

| Situation | Runs | Rejected at 1%: values | tallies | Rejected at 5%: values | tallies | Coverage: values | tallies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yes-no | 20 | 0.000 | 0.007 | 0.000 | 0.044 | 0.886 | 0.944 |
| yes-no | 50 | 0.000 | 0.009 | 0.000 | 0.053 | 0.893 | 0.944 |
| yes-no | 200 | 0.000 | 0.008 | 0.000 | 0.054 | 0.896 | 0.950 |
| batch, binomial | 3 | 0.000 | 0.003 | 0.001 | 0.029 | 0.896 | 0.950 |
| batch, binomial | 5 | 0.000 | 0.005 | 0.000 | 0.037 | 0.877 | 0.950 |
| batch, binomial | 10 | 0.000 | 0.005 | 0.000 | 0.039 | 0.882 | 0.941 |
| batch, extra | 3 | 0.001 | 0.013 | 0.003 | 0.051 | 0.863 | 0.939 |
| batch, extra | 5 | 0.000 | 0.013 | 0.002 | 0.046 | 0.883 | 0.943 |
| batch, extra | 10 | 0.000 | 0.010 | 0.001 | 0.054 | 0.881 | 0.941 |
| counts, Poisson | 3 | 0.121 | 0.007 | 0.259 | 0.029 | 0.945 | 0.944 |
| counts, Poisson | 5 | 0.144 | 0.005 | 0.304 | 0.036 | 0.946 | 0.948 |
| counts, Poisson | 10 | 0.164 | 0.007 | 0.309 | 0.041 | 0.958 | 0.962 |
| counts, extra | 3 | 0.131 | 0.009 | 0.281 | 0.052 | 0.942 | 0.955 |
| counts, extra | 5 | 0.154 | 0.009 | 0.302 | 0.054 | 0.951 | 0.937 |
| counts, extra | 10 | 0.183 | 0.009 | 0.334 | 0.052 | 0.947 | 0.946 |
| counts, growing | 3 | 0.352 | 0.073 | 0.505 | 0.214 | 0.908 | 0.938 |
| counts, growing | 5 | 0.380 | 0.080 | 0.545 | 0.226 | 0.934 | 0.946 |
| counts, growing | 10 | 0.408 | 0.115 | 0.559 | 0.268 | 0.943 | 0.957 |

Kepler 1acd74748980bd4ee34bccf3af7991b7b49574b5 (uncommitted changes: False), Python 3.12.3, 995 s.
