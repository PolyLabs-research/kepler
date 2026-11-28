# Outlying runs: salt 14, 1000 questions per cell

How often the true law failed its held-out test at the 1% level, the worst share of 95% intervals holding the true value, and the median width of the exponent's interval (robust over plain).

## Scatter: normal

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.009 | 0.004 | 0.939 | 0.947 | 1.047 |
| power | 4 | 0.013 | 0.011 | 0.950 | 0.952 | 1.023 |
| power | 5 | 0.021 | 0.014 | 0.941 | 0.943 | 1.030 |
| power | 8 | 0.009 | 0.004 | 0.946 | 0.948 | 1.028 |
| power | 20 | 0.012 | 0.011 | 0.941 | 0.936 | 1.026 |
| exponential | 3 | 0.008 | 0.008 | 0.950 | 0.951 | 1.038 |
| exponential | 4 | 0.007 | 0.006 | 0.954 | 0.959 | 1.036 |
| exponential | 5 | 0.009 | 0.008 | 0.946 | 0.951 | 1.037 |
| exponential | 8 | 0.012 | 0.013 | 0.938 | 0.935 | 1.026 |
| exponential | 20 | 0.016 | 0.014 | 0.937 | 0.945 | 1.028 |
| logarithmic | 3 | 0.009 | 0.007 | 0.949 | 0.953 | 1.050 |
| logarithmic | 4 | 0.011 | 0.010 | 0.942 | 0.947 | 1.036 |
| logarithmic | 5 | 0.008 | 0.008 | 0.949 | 0.949 | 1.034 |
| logarithmic | 8 | 0.014 | 0.013 | 0.949 | 0.954 | 1.028 |
| logarithmic | 20 | 0.006 | 0.010 | 0.951 | 0.942 | 1.030 |

## Scatter: wild

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.121 | 0.018 | 0.965 | 0.960 | 0.854 |
| power | 4 | 0.117 | 0.013 | 0.964 | 0.945 | 0.684 |
| power | 5 | 0.103 | 0.005 | 0.962 | 0.959 | 0.609 |
| power | 8 | 0.098 | 0.013 | 0.956 | 0.947 | 0.553 |
| power | 20 | 0.058 | 0.010 | 0.954 | 0.945 | 0.485 |
| exponential | 3 | 0.101 | 0.020 | 0.953 | 0.955 | 0.837 |
| exponential | 4 | 0.109 | 0.016 | 0.962 | 0.944 | 0.710 |
| exponential | 5 | 0.102 | 0.012 | 0.955 | 0.936 | 0.640 |
| exponential | 8 | 0.089 | 0.013 | 0.957 | 0.940 | 0.524 |
| exponential | 20 | 0.063 | 0.013 | 0.951 | 0.945 | 0.483 |
| logarithmic | 3 | 0.114 | 0.009 | 0.956 | 0.958 | 0.836 |
| logarithmic | 4 | 0.113 | 0.020 | 0.954 | 0.950 | 0.687 |
| logarithmic | 5 | 0.107 | 0.013 | 0.962 | 0.951 | 0.616 |
| logarithmic | 8 | 0.092 | 0.012 | 0.952 | 0.955 | 0.535 |
| logarithmic | 20 | 0.069 | 0.011 | 0.949 | 0.962 | 0.482 |

## Scatter: t3

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.032 | 0.015 | 0.953 | 0.952 | 0.964 |
| power | 4 | 0.035 | 0.015 | 0.954 | 0.948 | 0.926 |
| power | 5 | 0.037 | 0.017 | 0.958 | 0.965 | 0.899 |
| power | 8 | 0.029 | 0.011 | 0.951 | 0.949 | 0.845 |
| power | 20 | 0.030 | 0.010 | 0.940 | 0.948 | 0.812 |
| exponential | 3 | 0.039 | 0.007 | 0.941 | 0.946 | 0.964 |
| exponential | 4 | 0.032 | 0.012 | 0.946 | 0.949 | 0.938 |
| exponential | 5 | 0.038 | 0.017 | 0.944 | 0.938 | 0.890 |
| exponential | 8 | 0.038 | 0.011 | 0.956 | 0.950 | 0.854 |
| exponential | 20 | 0.022 | 0.010 | 0.945 | 0.947 | 0.805 |
| logarithmic | 3 | 0.037 | 0.012 | 0.952 | 0.964 | 0.959 |
| logarithmic | 4 | 0.044 | 0.014 | 0.948 | 0.953 | 0.924 |
| logarithmic | 5 | 0.036 | 0.009 | 0.941 | 0.944 | 0.880 |
| logarithmic | 8 | 0.034 | 0.015 | 0.946 | 0.939 | 0.848 |
| logarithmic | 20 | 0.027 | 0.006 | 0.951 | 0.950 | 0.804 |

Kepler 9d4931a8c67880241910f1e8d1cac2ecf83d0412 (uncommitted changes: True), Python 3.12.3, 209 s.
