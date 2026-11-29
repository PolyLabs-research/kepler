# Counts and successes: salt 31, 1000 questions per cell

How often the true law failed its held-out test at the 1% and 5% levels, and the worst share of 95% intervals holding the true value.

| Situation | Runs | Rejected at 1%: values | tallies | Rejected at 5%: values | tallies | Coverage: values | tallies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yes-no | 20 | 0.001 | 0.088 | 0.002 | 0.137 | 0.878 | 0.944 |
| yes-no | 50 | 0.000 | 0.047 | 0.000 | 0.096 | 0.875 | 0.941 |
| yes-no | 200 | 0.000 | 0.019 | 0.000 | 0.055 | 0.898 | 0.942 |
| batch, binomial | 3 | 0.000 | 0.022 | 0.000 | 0.056 | 0.898 | 0.964 |
| batch, binomial | 5 | 0.000 | 0.021 | 0.000 | 0.056 | 0.890 | 0.954 |
| batch, binomial | 10 | 0.000 | 0.024 | 0.000 | 0.065 | 0.884 | 0.948 |
| batch, extra | 3 | 0.000 | 0.067 | 0.000 | 0.109 | 0.865 | 0.937 |
| batch, extra | 5 | 0.000 | 0.065 | 0.000 | 0.113 | 0.876 | 0.939 |
| batch, extra | 10 | 0.000 | 0.049 | 0.000 | 0.087 | 0.880 | 0.937 |
| counts, Poisson | 3 | 0.108 | 0.008 | 0.299 | 0.059 | 0.939 | 0.951 |
| counts, Poisson | 5 | 0.145 | 0.009 | 0.316 | 0.047 | 0.952 | 0.950 |
| counts, Poisson | 10 | 0.183 | 0.007 | 0.338 | 0.047 | 0.956 | 0.951 |
| counts, extra | 3 | 0.134 | 0.017 | 0.290 | 0.076 | 0.937 | 0.941 |
| counts, extra | 5 | 0.163 | 0.018 | 0.318 | 0.064 | 0.944 | 0.936 |
| counts, extra | 10 | 0.153 | 0.016 | 0.300 | 0.059 | 0.950 | 0.954 |
| counts, growing | 3 | 0.352 | 0.166 | 0.517 | 0.281 | 0.905 | 0.944 |
| counts, growing | 5 | 0.391 | 0.153 | 0.538 | 0.294 | 0.937 | 0.957 |
| counts, growing | 10 | 0.438 | 0.176 | 0.582 | 0.317 | 0.938 | 0.948 |

Kepler e0f553a69972c76ada42a6c32201c78c4b0f995b (uncommitted changes: False), Python 3.12.3, 142 s.
