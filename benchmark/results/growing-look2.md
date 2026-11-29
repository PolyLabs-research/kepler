# Counts and successes: salt 36, 1000 questions per cell

How often the true law failed its held-out test at the 1% level (it should be 1%), the worst share of 95% intervals holding the true value, and for counts how often a wrong law (a straight line) failed at the 1% level (the more the better).

| Situation | Runs | True law rejected at 1%: values | constant | tallies | at 5%: tallies | Coverage: constant | tallies | Wrong law rejected: constant | tallies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yes-no | 20 | 0.000 | 0.007 | 0.007 | 0.047 | 0.943 | 0.943 | - | - |
| yes-no | 50 | 0.000 | 0.018 | 0.018 | 0.053 | 0.948 | 0.948 | - | - |
| yes-no | 200 | 0.000 | 0.005 | 0.005 | 0.047 | 0.949 | 0.949 | - | - |
| batch, binomial | 3 | 0.000 | 0.003 | 0.003 | 0.022 | 0.949 | 0.949 | - | - |
| batch, binomial | 5 | 0.000 | 0.006 | 0.006 | 0.033 | 0.940 | 0.940 | - | - |
| batch, binomial | 10 | 0.000 | 0.005 | 0.005 | 0.039 | 0.947 | 0.947 | - | - |
| batch, extra | 3 | 0.000 | 0.014 | 0.014 | 0.066 | 0.949 | 0.949 | - | - |
| batch, extra | 5 | 0.000 | 0.008 | 0.008 | 0.048 | 0.940 | 0.940 | - | - |
| batch, extra | 10 | 0.000 | 0.013 | 0.013 | 0.047 | 0.933 | 0.933 | - | - |
| counts, Poisson | 3 | 0.129 | 0.008 | 0.010 | 0.050 | 0.941 | 0.932 | 0.010 | 0.024 |
| counts, Poisson | 5 | 0.143 | 0.005 | 0.011 | 0.055 | 0.957 | 0.948 | 0.031 | 0.048 |
| counts, Poisson | 10 | 0.155 | 0.002 | 0.003 | 0.039 | 0.947 | 0.943 | 0.148 | 0.162 |
| counts, extra | 3 | 0.130 | 0.011 | 0.017 | 0.058 | 0.941 | 0.936 | 0.011 | 0.011 |
| counts, extra | 5 | 0.166 | 0.011 | 0.014 | 0.060 | 0.937 | 0.929 | 0.018 | 0.013 |
| counts, extra | 10 | 0.171 | 0.009 | 0.015 | 0.060 | 0.937 | 0.930 | 0.027 | 0.027 |
| counts, growing | 3 | 0.341 | 0.076 | 0.021 | 0.073 | 0.930 | 0.919 | 0.078 | 0.011 |
| counts, growing | 5 | 0.373 | 0.086 | 0.022 | 0.061 | 0.957 | 0.951 | 0.092 | 0.007 |
| counts, growing | 10 | 0.407 | 0.097 | 0.017 | 0.054 | 0.949 | 0.939 | 0.117 | 0.003 |

Kepler 4f4a92bf81c47bf8621b3bf2653c416057d6440e (uncommitted changes: False), Python 3.12.3, 2576 s.
