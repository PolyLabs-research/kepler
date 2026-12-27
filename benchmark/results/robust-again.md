# Outlying runs: salt 16, 2000 questions per cell

**PASSED** against benchmark/marks.toml [robust_dof].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| robust_reject_1_normal_max | 0.0150 | <= 0.02 | pass |
| robust_reject_1_cell_max | 0.0235 | <= 0.025 | pass |
| robust_reject_1_mean | 0.0118 | 0.008 to 0.014 | pass |
| robust_coverage_cell_min | 0.9395 | >= 0.925 | pass |
| cost_on_normal_max | 1.0461 | <= 1.06 | pass |
| gain_on_heavy_tails_mean | 0.6953 | <= 0.8 | pass |
| plain_wild_reject_1_min | 0.0947 | >= 0.05 | pass |

How often the true law failed its held-out test at the 1% level, the worst share of 95% intervals holding the true value, and the median width of the exponent's interval (robust over plain).

## Scatter: normal

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.009 | 0.005 | 0.943 | 0.948 | 1.046 |
| power | 4 | 0.008 | 0.009 | 0.951 | 0.953 | 1.039 |
| power | 5 | 0.015 | 0.015 | 0.946 | 0.948 | 1.028 |
| power | 8 | 0.013 | 0.013 | 0.954 | 0.951 | 1.029 |
| power | 20 | 0.011 | 0.014 | 0.945 | 0.945 | 1.025 |
| exponential | 3 | 0.011 | 0.009 | 0.940 | 0.941 | 1.041 |
| exponential | 4 | 0.011 | 0.009 | 0.945 | 0.949 | 1.031 |
| exponential | 5 | 0.011 | 0.011 | 0.954 | 0.957 | 1.030 |
| exponential | 8 | 0.009 | 0.009 | 0.955 | 0.953 | 1.034 |
| exponential | 20 | 0.009 | 0.009 | 0.958 | 0.957 | 1.028 |
| logarithmic | 3 | 0.007 | 0.005 | 0.952 | 0.956 | 1.042 |
| logarithmic | 4 | 0.011 | 0.009 | 0.947 | 0.950 | 1.034 |
| logarithmic | 5 | 0.009 | 0.011 | 0.941 | 0.946 | 1.034 |
| logarithmic | 8 | 0.009 | 0.013 | 0.962 | 0.960 | 1.027 |
| logarithmic | 20 | 0.005 | 0.004 | 0.947 | 0.951 | 1.026 |

## Scatter: wild

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.104 | 0.014 | 0.970 | 0.955 | 0.812 |
| power | 4 | 0.112 | 0.018 | 0.964 | 0.949 | 0.653 |
| power | 5 | 0.106 | 0.009 | 0.966 | 0.955 | 0.603 |
| power | 8 | 0.109 | 0.015 | 0.966 | 0.953 | 0.540 |
| power | 20 | 0.049 | 0.009 | 0.955 | 0.951 | 0.482 |
| exponential | 3 | 0.102 | 0.015 | 0.965 | 0.956 | 0.814 |
| exponential | 4 | 0.102 | 0.017 | 0.967 | 0.954 | 0.692 |
| exponential | 5 | 0.081 | 0.012 | 0.961 | 0.951 | 0.576 |
| exponential | 8 | 0.098 | 0.011 | 0.955 | 0.951 | 0.551 |
| exponential | 20 | 0.043 | 0.011 | 0.945 | 0.940 | 0.477 |
| logarithmic | 3 | 0.121 | 0.015 | 0.951 | 0.940 | 0.824 |
| logarithmic | 4 | 0.112 | 0.024 | 0.958 | 0.956 | 0.681 |
| logarithmic | 5 | 0.125 | 0.016 | 0.962 | 0.953 | 0.609 |
| logarithmic | 8 | 0.089 | 0.011 | 0.958 | 0.952 | 0.543 |
| logarithmic | 20 | 0.065 | 0.009 | 0.951 | 0.953 | 0.485 |

## Scatter: t3

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.035 | 0.011 | 0.960 | 0.960 | 0.966 |
| power | 4 | 0.038 | 0.013 | 0.952 | 0.952 | 0.926 |
| power | 5 | 0.046 | 0.013 | 0.951 | 0.955 | 0.901 |
| power | 8 | 0.033 | 0.011 | 0.948 | 0.953 | 0.845 |
| power | 20 | 0.026 | 0.013 | 0.952 | 0.953 | 0.803 |
| exponential | 3 | 0.038 | 0.010 | 0.954 | 0.954 | 0.971 |
| exponential | 4 | 0.035 | 0.015 | 0.953 | 0.955 | 0.921 |
| exponential | 5 | 0.034 | 0.015 | 0.952 | 0.950 | 0.897 |
| exponential | 8 | 0.033 | 0.014 | 0.945 | 0.950 | 0.848 |
| exponential | 20 | 0.020 | 0.008 | 0.955 | 0.954 | 0.807 |
| logarithmic | 3 | 0.037 | 0.012 | 0.956 | 0.959 | 0.962 |
| logarithmic | 4 | 0.037 | 0.015 | 0.950 | 0.953 | 0.924 |
| logarithmic | 5 | 0.037 | 0.012 | 0.954 | 0.949 | 0.894 |
| logarithmic | 8 | 0.043 | 0.009 | 0.953 | 0.952 | 0.848 |
| logarithmic | 20 | 0.036 | 0.011 | 0.956 | 0.951 | 0.803 |

Kepler b529e36b17d5f7e7f92d10872011c91af757bc56 (uncommitted changes: False), Python 3.12.3, 669 s.
