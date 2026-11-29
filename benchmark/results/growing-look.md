# Counts and successes: salt 35, 1000 questions per cell

How often the true law failed its held-out test at the 1% level (it should be 1%), the worst share of 95% intervals holding the true value, and for counts how often a wrong law (a straight line) failed at the 1% level (the more the better).

| Situation | Runs | True law rejected at 1%: values | constant | tallies | at 5%: tallies | Coverage: constant | tallies | Wrong law rejected: constant | tallies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes-no | 20 | 0.000 | 0.006 | 0.006 | 0.039 | 0.946 | 0.946 | - | - |
| yes-no | 50 | 0.000 | 0.008 | 0.008 | 0.043 | 0.953 | 0.953 | - | - |
| yes-no | 200 | 0.000 | 0.009 | 0.009 | 0.047 | 0.947 | 0.947 | - | - |
| batch, binomial | 3 | 0.000 | 0.002 | 0.002 | 0.028 | 0.954 | 0.954 | - | - |
| batch, binomial | 5 | 0.000 | 0.008 | 0.008 | 0.031 | 0.944 | 0.944 | - | - |
| batch, binomial | 10 | 0.000 | 0.005 | 0.005 | 0.034 | 0.947 | 0.947 | - | - |
| batch, extra | 3 | 0.000 | 0.010 | 0.010 | 0.055 | 0.944 | 0.944 | - | - |
| batch, extra | 5 | 0.001 | 0.008 | 0.008 | 0.049 | 0.920 | 0.920 | - | - |
| batch, extra | 10 | 0.000 | 0.013 | 0.013 | 0.051 | 0.938 | 0.938 | - | - |
| counts, Poisson | 3 | 0.117 | 0.005 | 0.018 | 0.062 | 0.934 | 0.924 | 0.009 | 0.033 |
| counts, Poisson | 5 | 0.147 | 0.006 | 0.015 | 0.049 | 0.947 | 0.938 | 0.030 | 0.054 |
| counts, Poisson | 10 | 0.156 | 0.004 | 0.014 | 0.051 | 0.949 | 0.943 | 0.165 | 0.183 |
| counts, extra | 3 | 0.150 | 0.013 | 0.011 | 0.056 | 0.940 | 0.927 | 0.015 | 0.006 |
| counts, extra | 5 | 0.142 | 0.013 | 0.007 | 0.050 | 0.922 | 0.910 | 0.014 | 0.007 |
| counts, extra | 10 | 0.185 | 0.010 | 0.009 | 0.045 | 0.955 | 0.948 | 0.032 | 0.017 |
| counts, growing | 3 | 0.340 | 0.073 | 0.027 | 0.081 | 0.943 | 0.935 | 0.079 | 0.020 |
| counts, growing | 5 | 0.389 | 0.084 | 0.026 | 0.077 | 0.935 | 0.928 | 0.084 | 0.013 |
| counts, growing | 10 | 0.425 | 0.101 | 0.014 | 0.062 | 0.951 | 0.945 | 0.110 | 0.005 |

Kepler 88f83a044b01ac573403a99622d87c5b7d1be2ec (uncommitted changes: False), Python 3.12.3, 1305 s.
