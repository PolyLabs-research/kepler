# Counts and successes: salt 33, 1000 questions per cell

How often the true law failed its held-out test at the 1% and 5% levels, and the worst share of 95% intervals holding the true value.

| Situation | Runs | Rejected at 1%: values | tallies | Rejected at 5%: values | tallies | Coverage: values | tallies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yes-no | 20 | 0.000 | 0.010 | 0.000 | 0.042 | 0.869 | 0.947 |
| yes-no | 50 | 0.000 | 0.010 | 0.000 | 0.040 | 0.894 | 0.946 |
| yes-no | 200 | 0.000 | 0.008 | 0.000 | 0.054 | 0.895 | 0.943 |
| batch, binomial | 3 | 0.000 | 0.004 | 0.000 | 0.033 | 0.883 | 0.940 |
| batch, binomial | 5 | 0.000 | 0.007 | 0.000 | 0.046 | 0.909 | 0.959 |
| batch, binomial | 10 | 0.000 | 0.007 | 0.000 | 0.039 | 0.895 | 0.959 |
| batch, extra | 3 | 0.000 | 0.010 | 0.001 | 0.059 | 0.881 | 0.952 |
| batch, extra | 5 | 0.000 | 0.011 | 0.003 | 0.046 | 0.880 | 0.945 |
| batch, extra | 10 | 0.000 | 0.014 | 0.001 | 0.047 | 0.877 | 0.940 |
| counts, Poisson | 3 | 0.131 | 0.005 | 0.262 | 0.031 | 0.949 | 0.945 |
| counts, Poisson | 5 | 0.133 | 0.007 | 0.277 | 0.028 | 0.955 | 0.944 |
| counts, Poisson | 10 | 0.154 | 0.008 | 0.321 | 0.037 | 0.947 | 0.954 |
| counts, extra | 3 | 0.120 | 0.012 | 0.276 | 0.052 | 0.951 | 0.942 |
| counts, extra | 5 | 0.137 | 0.006 | 0.298 | 0.045 | 0.955 | 0.955 |
| counts, extra | 10 | 0.172 | 0.010 | 0.330 | 0.051 | 0.944 | 0.950 |
| counts, growing | 3 | 0.346 | 0.076 | 0.499 | 0.211 | 0.917 | 0.943 |
| counts, growing | 5 | 0.389 | 0.083 | 0.563 | 0.224 | 0.935 | 0.961 |
| counts, growing | 10 | 0.424 | 0.095 | 0.583 | 0.265 | 0.947 | 0.961 |

Kepler f4c9eab27ae4bdd99db38e2bc069fc8df562b1bc (uncommitted changes: False), Python 3.12.3, 494 s.
