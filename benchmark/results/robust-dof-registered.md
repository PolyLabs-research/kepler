# Outlying runs: salt 15, 2000 questions per cell

**PASSED** against benchmark/marks.toml [robust_dof].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| robust_reject_1_normal_max | 0.0135 | <= 0.02 | pass |
| robust_reject_1_cell_max | 0.0230 | <= 0.025 | pass |
| robust_reject_1_mean | 0.0124 | 0.008 to 0.014 | pass |
| robust_coverage_cell_min | 0.9400 | >= 0.925 | pass |
| cost_on_normal_max | 1.0503 | <= 1.06 | pass |
| gain_on_heavy_tails_mean | 0.6978 | <= 0.8 | pass |
| plain_wild_reject_1_min | 0.0941 | >= 0.05 | pass |

How often the true law failed its held-out test at the 1% level, the worst share of 95% intervals holding the true value, and the median width of the exponent's interval (robust over plain).

## Scatter: normal

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.009 | 0.007 | 0.950 | 0.949 | 1.049 |
| power | 4 | 0.013 | 0.011 | 0.943 | 0.944 | 1.038 |
| power | 5 | 0.008 | 0.011 | 0.940 | 0.942 | 1.030 |
| power | 8 | 0.011 | 0.008 | 0.957 | 0.956 | 1.026 |
| power | 20 | 0.008 | 0.005 | 0.949 | 0.949 | 1.028 |
| exponential | 3 | 0.008 | 0.003 | 0.951 | 0.955 | 1.050 |
| exponential | 4 | 0.009 | 0.007 | 0.953 | 0.957 | 1.032 |
| exponential | 5 | 0.010 | 0.013 | 0.942 | 0.946 | 1.035 |
| exponential | 8 | 0.009 | 0.009 | 0.955 | 0.954 | 1.029 |
| exponential | 20 | 0.011 | 0.011 | 0.948 | 0.951 | 1.029 |
| logarithmic | 3 | 0.009 | 0.007 | 0.952 | 0.950 | 1.047 |
| logarithmic | 4 | 0.007 | 0.009 | 0.951 | 0.950 | 1.037 |
| logarithmic | 5 | 0.013 | 0.009 | 0.947 | 0.946 | 1.032 |
| logarithmic | 8 | 0.011 | 0.011 | 0.944 | 0.940 | 1.027 |
| logarithmic | 20 | 0.013 | 0.011 | 0.950 | 0.951 | 1.026 |

## Scatter: wild

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.111 | 0.015 | 0.955 | 0.946 | 0.825 |
| power | 4 | 0.110 | 0.019 | 0.961 | 0.946 | 0.636 |
| power | 5 | 0.102 | 0.009 | 0.967 | 0.956 | 0.596 |
| power | 8 | 0.100 | 0.012 | 0.963 | 0.947 | 0.528 |
| power | 20 | 0.057 | 0.007 | 0.950 | 0.946 | 0.480 |
| exponential | 3 | 0.089 | 0.023 | 0.954 | 0.945 | 0.830 |
| exponential | 4 | 0.098 | 0.019 | 0.956 | 0.949 | 0.665 |
| exponential | 5 | 0.085 | 0.014 | 0.957 | 0.945 | 0.613 |
| exponential | 8 | 0.088 | 0.013 | 0.961 | 0.953 | 0.543 |
| exponential | 20 | 0.051 | 0.013 | 0.955 | 0.950 | 0.484 |
| logarithmic | 3 | 0.121 | 0.014 | 0.961 | 0.959 | 0.818 |
| logarithmic | 4 | 0.116 | 0.020 | 0.963 | 0.949 | 0.664 |
| logarithmic | 5 | 0.122 | 0.015 | 0.959 | 0.951 | 0.622 |
| logarithmic | 8 | 0.106 | 0.009 | 0.949 | 0.943 | 0.550 |
| logarithmic | 20 | 0.058 | 0.013 | 0.951 | 0.952 | 0.485 |

## Scatter: t3

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.035 | 0.015 | 0.944 | 0.945 | 0.963 |
| power | 4 | 0.043 | 0.019 | 0.953 | 0.959 | 0.924 |
| power | 5 | 0.045 | 0.011 | 0.959 | 0.960 | 0.902 |
| power | 8 | 0.033 | 0.015 | 0.947 | 0.946 | 0.859 |
| power | 20 | 0.029 | 0.014 | 0.945 | 0.949 | 0.803 |
| exponential | 3 | 0.042 | 0.014 | 0.961 | 0.965 | 0.965 |
| exponential | 4 | 0.032 | 0.011 | 0.953 | 0.956 | 0.930 |
| exponential | 5 | 0.032 | 0.014 | 0.951 | 0.947 | 0.891 |
| exponential | 8 | 0.029 | 0.011 | 0.950 | 0.953 | 0.850 |
| exponential | 20 | 0.031 | 0.007 | 0.942 | 0.955 | 0.802 |
| logarithmic | 3 | 0.047 | 0.020 | 0.956 | 0.956 | 0.972 |
| logarithmic | 4 | 0.041 | 0.015 | 0.962 | 0.957 | 0.925 |
| logarithmic | 5 | 0.035 | 0.015 | 0.951 | 0.952 | 0.893 |
| logarithmic | 8 | 0.038 | 0.014 | 0.951 | 0.951 | 0.856 |
| logarithmic | 20 | 0.030 | 0.014 | 0.947 | 0.946 | 0.806 |

Kepler a7ec01dcb861c14fec36ca7ab2160e9e03c139d1 (uncommitted changes: False), Python 3.12.3, 420 s.
