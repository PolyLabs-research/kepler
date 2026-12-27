# Counts and successes: salt 38, 2000 questions per cell

**PASSED** against benchmark/marks.toml [tallies] (the marks leave out "counts, growing", which the method registered there did not model).

| Check | Value | Mark | |
| --- | --- | --- | --- |
| tallies_reject_1_cell_max | 0.0175 | <= 0.02 | pass |
| tallies_reject_1_mean | 0.0096 | 0.006 to 0.013 | pass |
| tallies_reject_5_cell_max | 0.0580 | <= 0.075 | pass |
| tallies_coverage_min | 0.9270 | >= 0.925 | pass |
| values_counts_reject_1_min | 0.1538 | >= 0.05 | pass |

How often the true law failed its held-out test at the 1% level (it should be 1%), the worst share of 95% intervals holding the true value, and for counts how often a wrong law (a straight line) failed at the 1% level (the more the better).

| Situation | Runs | True law rejected at 1%: values | constant | tallies | at 5%: tallies | Coverage: constant | tallies | Wrong law rejected: constant | tallies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes-no | 20 | 0.000 | 0.008 | 0.008 | 0.044 | 0.948 | 0.948 | - | - |
| yes-no | 50 | 0.000 | 0.011 | 0.011 | 0.051 | 0.946 | 0.946 | - | - |
| yes-no | 200 | 0.000 | 0.008 | 0.008 | 0.044 | 0.945 | 0.945 | - | - |
| batch, binomial | 3 | 0.000 | 0.004 | 0.004 | 0.030 | 0.950 | 0.950 | - | - |
| batch, binomial | 5 | 0.000 | 0.005 | 0.005 | 0.037 | 0.949 | 0.949 | - | - |
| batch, binomial | 10 | 0.000 | 0.004 | 0.004 | 0.037 | 0.952 | 0.952 | - | - |
| batch, extra | 3 | 0.002 | 0.018 | 0.018 | 0.058 | 0.938 | 0.938 | - | - |
| batch, extra | 5 | 0.000 | 0.013 | 0.013 | 0.058 | 0.942 | 0.942 | - | - |
| batch, extra | 10 | 0.000 | 0.009 | 0.009 | 0.054 | 0.944 | 0.944 | - | - |
| counts, Poisson | 3 | 0.127 | 0.002 | 0.010 | 0.054 | 0.949 | 0.940 | 0.012 | 0.025 |
| counts, Poisson | 5 | 0.149 | 0.004 | 0.011 | 0.048 | 0.945 | 0.937 | 0.035 | 0.060 |
| counts, Poisson | 10 | 0.188 | 0.004 | 0.008 | 0.053 | 0.946 | 0.941 | 0.157 | 0.183 |
| counts, extra | 3 | 0.129 | 0.011 | 0.011 | 0.050 | 0.942 | 0.927 | 0.011 | 0.011 |
| counts, extra | 5 | 0.156 | 0.006 | 0.011 | 0.051 | 0.949 | 0.936 | 0.010 | 0.007 |
| counts, extra | 10 | 0.174 | 0.012 | 0.013 | 0.052 | 0.941 | 0.933 | 0.034 | 0.025 |
| counts, growing | 3 | 0.345 | 0.080 | 0.019 | 0.067 | 0.945 | 0.936 | 0.075 | 0.013 |
| counts, growing | 5 | 0.384 | 0.080 | 0.015 | 0.057 | 0.942 | 0.934 | 0.086 | 0.007 |
| counts, growing | 10 | 0.419 | 0.115 | 0.013 | 0.063 | 0.953 | 0.944 | 0.120 | 0.003 |

Kepler b529e36b17d5f7e7f92d10872011c91af757bc56 (uncommitted changes: False), Python 3.12.3, 6841 s.
