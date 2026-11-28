# Outlying runs: salt 13, 2000 questions per cell

**PASSED** against benchmark/marks.toml [robust].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| robust_reject_1_normal_max | 0.0165 | <= 0.025 | pass |
| robust_reject_1_cell_max | 0.0280 | <= 0.04 | pass |
| robust_reject_1_mean | 0.0160 | 0.008 to 0.02 | pass |
| robust_coverage_cell_min | 0.9335 | >= 0.92 | pass |
| cost_on_normal_max | 1.0228 | <= 1.05 | pass |
| gain_on_heavy_tails_mean | 0.6880 | <= 0.8 | pass |
| plain_wild_reject_1_min | 0.0958 | >= 0.05 | pass |

How often the true law failed its held-out test at the 1% level, the worst share of 95% intervals holding the true value, and the median width of the exponent's interval (robust over plain).

## Scatter: normal

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.009 | 0.015 | 0.955 | 0.950 | 1.001 |
| power | 4 | 0.004 | 0.009 | 0.955 | 0.949 | 1.002 |
| power | 5 | 0.007 | 0.013 | 0.939 | 0.935 | 1.004 |
| power | 8 | 0.009 | 0.010 | 0.941 | 0.935 | 1.016 |
| power | 20 | 0.009 | 0.011 | 0.945 | 0.940 | 1.021 |
| exponential | 3 | 0.009 | 0.016 | 0.947 | 0.939 | 0.996 |
| exponential | 4 | 0.007 | 0.009 | 0.947 | 0.943 | 1.002 |
| exponential | 5 | 0.009 | 0.017 | 0.950 | 0.948 | 1.008 |
| exponential | 8 | 0.012 | 0.015 | 0.944 | 0.942 | 1.013 |
| exponential | 20 | 0.010 | 0.009 | 0.948 | 0.949 | 1.019 |
| logarithmic | 3 | 0.006 | 0.013 | 0.951 | 0.949 | 0.999 |
| logarithmic | 4 | 0.011 | 0.015 | 0.951 | 0.943 | 0.998 |
| logarithmic | 5 | 0.013 | 0.017 | 0.942 | 0.936 | 1.011 |
| logarithmic | 8 | 0.011 | 0.009 | 0.951 | 0.949 | 1.012 |
| logarithmic | 20 | 0.010 | 0.012 | 0.944 | 0.949 | 1.023 |

## Scatter: wild

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.108 | 0.024 | 0.962 | 0.948 | 0.798 |
| power | 4 | 0.116 | 0.021 | 0.962 | 0.947 | 0.655 |
| power | 5 | 0.116 | 0.013 | 0.969 | 0.955 | 0.603 |
| power | 8 | 0.099 | 0.014 | 0.960 | 0.948 | 0.524 |
| power | 20 | 0.063 | 0.015 | 0.943 | 0.948 | 0.476 |
| exponential | 3 | 0.098 | 0.025 | 0.957 | 0.940 | 0.746 |
| exponential | 4 | 0.086 | 0.022 | 0.954 | 0.933 | 0.638 |
| exponential | 5 | 0.102 | 0.015 | 0.962 | 0.955 | 0.590 |
| exponential | 8 | 0.086 | 0.016 | 0.955 | 0.956 | 0.521 |
| exponential | 20 | 0.048 | 0.008 | 0.952 | 0.950 | 0.478 |
| logarithmic | 3 | 0.122 | 0.024 | 0.960 | 0.951 | 0.803 |
| logarithmic | 4 | 0.119 | 0.025 | 0.963 | 0.947 | 0.650 |
| logarithmic | 5 | 0.115 | 0.013 | 0.959 | 0.953 | 0.610 |
| logarithmic | 8 | 0.097 | 0.014 | 0.955 | 0.947 | 0.539 |
| logarithmic | 20 | 0.064 | 0.013 | 0.949 | 0.951 | 0.488 |

## Scatter: t3

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.040 | 0.028 | 0.948 | 0.934 | 0.923 |
| power | 4 | 0.032 | 0.024 | 0.961 | 0.956 | 0.892 |
| power | 5 | 0.030 | 0.017 | 0.952 | 0.945 | 0.872 |
| power | 8 | 0.036 | 0.017 | 0.944 | 0.939 | 0.849 |
| power | 20 | 0.029 | 0.010 | 0.950 | 0.944 | 0.806 |
| exponential | 3 | 0.032 | 0.019 | 0.955 | 0.948 | 0.912 |
| exponential | 4 | 0.036 | 0.024 | 0.953 | 0.949 | 0.898 |
| exponential | 5 | 0.025 | 0.013 | 0.943 | 0.944 | 0.872 |
| exponential | 8 | 0.033 | 0.015 | 0.951 | 0.947 | 0.845 |
| exponential | 20 | 0.020 | 0.008 | 0.945 | 0.953 | 0.805 |
| logarithmic | 3 | 0.037 | 0.019 | 0.950 | 0.942 | 0.918 |
| logarithmic | 4 | 0.038 | 0.021 | 0.946 | 0.945 | 0.883 |
| logarithmic | 5 | 0.032 | 0.014 | 0.948 | 0.947 | 0.860 |
| logarithmic | 8 | 0.046 | 0.021 | 0.947 | 0.951 | 0.845 |
| logarithmic | 20 | 0.033 | 0.016 | 0.946 | 0.943 | 0.800 |

Kepler 642892e61ad58c47d34ebf6fefaeef4aff0c7835 (uncommitted changes: False), Python 3.12.3, 387 s.
