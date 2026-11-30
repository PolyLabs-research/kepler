# Groups: salt 51, 1000 questions per cell

The test that the groups share the exponent (rate), at the 1% level: where they do it should reject 1% of the time; in "exponent differs" they do not, and the more the better. Then how often the true sharing pattern is the one chosen, how often the shared constant's 95% interval holds the truth, and the held-out test of the true pattern's fit over every group's new settings at the 1% level.

| Situation | Runs | Tie rejected at 1%: today | pooled | varying | True pattern chosen: today | pooled | varying | Coverage: today | pooled | varying | Held out rejected at 1%: pooled | varying |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.338 | 0.017 | 0.016 | 0.48 | 0.61 | 0.59 | 0.551 | 0.952 | 0.958 | 0.010 | 0.013 |
| shared exponent | 5 | 0.133 | 0.012 | 0.011 | 0.64 | 0.68 | 0.69 | 0.776 | 0.966 | 0.968 | 0.003 | 0.012 |
| shared exponent | 10 | 0.032 | 0.005 | 0.005 | 0.77 | 0.79 | 0.79 | 0.877 | 0.942 | 0.941 | 0.013 | 0.012 |
| all shared | 3 | 0.310 | 0.011 | 0.010 | 0.51 | 0.99 | 0.97 | 0.493 | 0.966 | 0.965 | 0.008 | 0.009 |
| all shared | 5 | 0.097 | 0.010 | 0.008 | 0.83 | 0.99 | 0.99 | 0.751 | 0.946 | 0.946 | 0.008 | 0.009 |
| all shared | 10 | 0.036 | 0.013 | 0.013 | 0.97 | 1.00 | 0.99 | 0.882 | 0.948 | 0.948 | 0.010 | 0.006 |
| groups scatter differently | 3 | 0.357 | 0.022 | 0.007 | 0.43 | 0.49 | 0.48 | 0.592 | 0.956 | 0.965 | 0.032 | 0.012 |
| groups scatter differently | 5 | 0.123 | 0.016 | 0.005 | 0.59 | 0.63 | 0.58 | 0.805 | 0.953 | 0.959 | 0.021 | 0.007 |
| groups scatter differently | 10 | 0.047 | 0.022 | 0.012 | 0.69 | 0.72 | 0.68 | 0.893 | 0.952 | 0.954 | 0.030 | 0.007 |
| scatter follows the mean | 3 | 0.357 | 0.093 | 0.010 | 0.72 | 0.94 | 0.89 | 0.557 | 0.857 | 0.964 | 0.978 | 0.011 |
| scatter follows the mean | 5 | 0.131 | 0.066 | 0.007 | 0.93 | 0.96 | 0.93 | 0.762 | 0.861 | 0.950 | 0.987 | 0.012 |
| scatter follows the mean | 10 | 0.041 | 0.083 | 0.012 | 0.98 | 0.95 | 0.94 | 0.903 | 0.848 | 0.942 | 0.993 | 0.008 |
| exponent differs | 3 | 0.644 | 0.237 | 0.218 | 0.21 | 0.02 | 0.04 | - | - | - | - | - |
| exponent differs | 5 | 0.668 | 0.465 | 0.453 | 0.12 | 0.02 | 0.04 | - | - | - | - | - |
| exponent differs | 10 | 0.897 | 0.863 | 0.859 | 0.26 | 0.16 | 0.17 | - | - | - | - | - |

The verdict (right / undecided / hidden / false, as shares of the questions; `false` is the one that claims a difference which is not there):

| Situation | Runs | today | pooled | varying |
| --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.12 / 0.54 / 0.01 / 0.34 | 0.02 / 0.90 / 0.07 / 0.02 | 0.02 / 0.88 / 0.09 / 0.02 |
| shared exponent | 5 | 0.12 / 0.74 / 0.00 / 0.13 | 0.04 / 0.95 / 0.00 / 0.01 | 0.04 / 0.95 / 0.00 / 0.01 |
| shared exponent | 10 | 0.17 / 0.80 / 0.00 / 0.03 | 0.12 / 0.88 / 0.00 / 0.01 | 0.11 / 0.88 / 0.00 / 0.01 |
| all shared | 3 | 0.43 / 0.24 / 0.00 / 0.33 | 0.99 / 0.01 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.00 |
| all shared | 5 | 0.78 / 0.13 / 0.00 / 0.10 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 10 | 0.93 / 0.04 / 0.00 / 0.03 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| groups scatter differently | 3 | 0.09 / 0.53 / 0.03 / 0.36 | 0.03 / 0.67 / 0.27 / 0.02 | 0.03 / 0.54 / 0.42 / 0.01 |
| groups scatter differently | 5 | 0.11 / 0.77 / 0.00 / 0.12 | 0.03 / 0.92 / 0.04 / 0.02 | 0.03 / 0.89 / 0.08 / 0.01 |
| groups scatter differently | 10 | 0.11 / 0.84 / 0.00 / 0.05 | 0.09 / 0.89 / 0.00 / 0.02 | 0.05 / 0.93 / 0.00 / 0.01 |
| scatter follows the mean | 3 | 0.64 / 0.00 / 0.00 / 0.36 | 0.91 / 0.00 / 0.00 / 0.09 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 5 | 0.87 / 0.00 / 0.00 / 0.13 | 0.93 / 0.00 / 0.00 / 0.07 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 10 | 0.96 / 0.00 / 0.00 / 0.04 | 0.92 / 0.00 / 0.00 / 0.08 | 0.99 / 0.00 / 0.00 / 0.01 |
| exponent differs | 3 | 0.30 / 0.14 / 0.55 / 0.00 | 0.03 / 0.70 / 0.27 / 0.00 | 0.03 / 0.63 / 0.34 / 0.00 |
| exponent differs | 5 | 0.21 / 0.15 / 0.64 / 0.00 | 0.06 / 0.44 / 0.50 / 0.00 | 0.06 / 0.44 / 0.50 / 0.00 |
| exponent differs | 10 | 0.46 / 0.01 / 0.53 / 0.00 | 0.32 / 0.02 / 0.65 / 0.00 | 0.31 / 0.03 / 0.67 / 0.00 |

Kepler 603ec60c0d14974fc3b1a8fa8016c0974834aaf5 (uncommitted changes: False), Python 3.12.3, 1912 s.
