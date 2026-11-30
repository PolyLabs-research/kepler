# Groups: salt 53, 400 questions per cell

The test that the groups share the exponent (rate), at the 1% level: where they do it should reject 1% of the time; in "exponent differs" they do not, and the more the better. Then how often the shared constant's 95% interval holds the truth, and the held-out test of the true pattern's fit over every group's new settings at the 1% level. Each cell: varying / anchored (held out: varying / anchored).

| Situation | Runs | Tie rejected at 1% | Coverage | Held out rejected at 1% |
| --- | --- | --- | --- | --- |
| shared exponent | 3 | 0.007 / 0.007 | 0.950 / 0.963 | 0.010 / 0.010 |
| shared exponent | 5 | 0.015 / 0.013 | 0.953 / 0.953 | 0.015 / 0.015 |
| shared exponent | 10 | 0.007 / 0.007 | 0.943 / 0.943 | 0.018 / 0.015 |
| all shared | 3 | 0.007 / 0.005 | 0.940 / 0.940 | 0.015 / 0.018 |
| all shared | 5 | 0.005 / 0.005 | 0.953 / 0.953 | 0.013 / 0.013 |
| all shared | 10 | 0.007 / 0.007 | 0.960 / 0.960 | 0.013 / 0.018 |
| groups scatter differently | 3 | 0.003 / 0.005 | 0.960 / 0.965 | 0.010 / 0.013 |
| groups scatter differently | 5 | 0.010 / 0.013 | 0.958 / 0.963 | 0.010 / 0.010 |
| groups scatter differently | 10 | 0.010 / 0.007 | 0.963 / 0.963 | 0.010 / 0.010 |
| scatter follows the mean | 3 | 0.015 / 0.013 | 0.942 / 0.942 | 0.013 / 0.010 |
| scatter follows the mean | 5 | 0.005 / 0.005 | 0.935 / 0.935 | 0.015 / 0.015 |
| scatter follows the mean | 10 | 0.010 / 0.007 | 0.948 / 0.948 | 0.000 / 0.000 |
| exponent differs | 3 | 0.230 / 0.240 | - / - | - / - |
| exponent differs | 5 | 0.435 / 0.445 | - / - | - / - |
| exponent differs | 10 | 0.870 / 0.855 | - / - | - / - |

The verdict (right / undecided / hidden / false, as shares of the questions; `false` is the one that claims a difference which is not there):

| Situation | Runs | varying | anchored |
| --- | --- | --- | --- |
| shared exponent | 3 | 0.02 / 0.89 / 0.09 / 0.01 | 0.91 / 0.00 / 0.09 / 0.01 |
| shared exponent | 5 | 0.03 / 0.95 / 0.00 / 0.01 | 0.98 / 0.00 / 0.00 / 0.01 |
| shared exponent | 10 | 0.10 / 0.89 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 3 | 0.99 / 0.01 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 5 | 0.99 / 0.01 / 0.00 / 0.00 | 0.99 / 0.00 / 0.00 / 0.01 |
| all shared | 10 | 0.98 / 0.01 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| groups scatter differently | 3 | 0.02 / 0.57 / 0.41 / 0.00 | 0.57 / 0.00 / 0.42 / 0.01 |
| groups scatter differently | 5 | 0.02 / 0.89 / 0.08 / 0.01 | 0.91 / 0.00 / 0.08 / 0.01 |
| groups scatter differently | 10 | 0.06 / 0.93 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 3 | 0.98 / 0.00 / 0.00 / 0.02 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 5 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| scatter follows the mean | 10 | 0.99 / 0.00 / 0.00 / 0.01 | 0.99 / 0.00 / 0.00 / 0.01 |
| exponent differs | 3 | 0.02 / 0.63 / 0.34 / 0.00 | 0.24 / 0.00 / 0.76 / 0.00 |
| exponent differs | 5 | 0.04 / 0.43 / 0.52 / 0.00 | 0.45 / 0.00 / 0.56 / 0.00 |
| exponent differs | 10 | 0.29 / 0.03 / 0.68 / 0.00 | 0.85 / 0.00 / 0.14 / 0.00 |

Kepler 31c2fa1e3bc409c302487f2bc3d79c4c18f75176 (uncommitted changes: False), Python 3.12.3, 2891 s.
