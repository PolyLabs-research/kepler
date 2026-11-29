# Scatter that changes with x: salt 41, 1000 questions per cell

How often the true law failed its held-out test at the 1% level (it should be 1%), the worst share of 95% intervals holding the true value, and how often a wrong law failed at the 1% level (the more the better).

| Situation | Runs | True law rejected at 1%: pooled | varying | at 5%: varying | Coverage: pooled | varying | Wrong law rejected: pooled | varying |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| relative | 3 | 0.014 | 0.013 | 0.042 | 0.953 | 0.954 | 0.015 | 0.017 |
| relative | 5 | 0.011 | 0.012 | 0.048 | 0.952 | 0.954 | 0.012 | 0.013 |
| relative | 10 | 0.007 | 0.007 | 0.049 | 0.947 | 0.948 | 0.033 | 0.023 |
| absolute, rising | 3 | 0.000 | 0.009 | 0.051 | 0.913 | 0.958 | 1.000 | 1.000 |
| absolute, rising | 5 | 0.000 | 0.006 | 0.046 | 0.907 | 0.955 | 1.000 | 1.000 |
| absolute, rising | 10 | 0.000 | 0.016 | 0.063 | 0.888 | 0.941 | 1.000 | 1.000 |
| absolute, falling | 3 | 0.666 | 0.011 | 0.046 | 0.864 | 0.957 | 1.000 | 0.999 |
| absolute, falling | 5 | 0.736 | 0.009 | 0.038 | 0.858 | 0.938 | 1.000 | 1.000 |
| absolute, falling | 10 | 0.758 | 0.007 | 0.043 | 0.840 | 0.947 | 1.000 | 1.000 |
| shot noise | 3 | 0.001 | 0.011 | 0.050 | 0.906 | 0.959 | 1.000 | 1.000 |
| shot noise | 5 | 0.000 | 0.008 | 0.044 | 0.911 | 0.963 | 1.000 | 1.000 |
| shot noise | 10 | 0.000 | 0.014 | 0.062 | 0.870 | 0.942 | 1.000 | 1.000 |
| relative, linear | 3 | 0.442 | 0.013 | 0.047 | 0.878 | 0.950 | 0.485 | 0.037 |
| relative, linear | 5 | 0.476 | 0.012 | 0.058 | 0.884 | 0.945 | 0.574 | 0.075 |
| relative, linear | 10 | 0.521 | 0.009 | 0.044 | 0.897 | 0.955 | 0.717 | 0.141 |

Kepler 30d9501afadc329e079aa3e9543ba64d9392fcd0 (uncommitted changes: False), Python 3.12.3, 359 s.
