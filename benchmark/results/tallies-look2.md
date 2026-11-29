# Counts and successes: salt 32, 1000 questions per cell

How often the true law failed its held-out test at the 1% and 5% levels, and the worst share of 95% intervals holding the true value.

| Situation | Runs | Rejected at 1%: values | tallies | Rejected at 5%: values | tallies | Coverage: values | tallies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yes-no | 20 | 0.000 | 0.006 | 0.000 | 0.053 | 0.885 | 0.941 |
| yes-no | 50 | 0.000 | 0.016 | 0.000 | 0.062 | 0.889 | 0.948 |
| yes-no | 200 | 0.000 | 0.010 | 0.000 | 0.033 | 0.885 | 0.941 |
| batch, binomial | 3 | 0.000 | 0.005 | 0.001 | 0.027 | 0.895 | 0.952 |
| batch, binomial | 5 | 0.000 | 0.007 | 0.000 | 0.038 | 0.897 | 0.954 |
| batch, binomial | 10 | 0.000 | 0.004 | 0.000 | 0.039 | 0.900 | 0.947 |
| batch, extra | 3 | 0.000 | 0.024 | 0.004 | 0.083 | 0.862 | 0.939 |
| batch, extra | 5 | 0.001 | 0.017 | 0.002 | 0.051 | 0.871 | 0.923 |
| batch, extra | 10 | 0.000 | 0.013 | 0.000 | 0.055 | 0.889 | 0.940 |
| counts, Poisson | 3 | 0.119 | 0.005 | 0.277 | 0.028 | 0.947 | 0.949 |
| counts, Poisson | 5 | 0.146 | 0.006 | 0.297 | 0.036 | 0.954 | 0.951 |
| counts, Poisson | 10 | 0.194 | 0.009 | 0.341 | 0.041 | 0.929 | 0.938 |
| counts, extra | 3 | 0.126 | 0.018 | 0.299 | 0.066 | 0.912 | 0.936 |
| counts, extra | 5 | 0.157 | 0.015 | 0.319 | 0.061 | 0.949 | 0.939 |
| counts, extra | 10 | 0.173 | 0.012 | 0.302 | 0.052 | 0.945 | 0.945 |
| counts, growing | 3 | 0.342 | 0.112 | 0.523 | 0.261 | 0.911 | 0.942 |
| counts, growing | 5 | 0.378 | 0.121 | 0.552 | 0.273 | 0.932 | 0.946 |
| counts, growing | 10 | 0.419 | 0.143 | 0.588 | 0.295 | 0.930 | 0.952 |

Kepler 60469f0dc0bb1b008faa9ebc00f4572b712af162 (uncommitted changes: False), Python 3.12.3, 210 s.
