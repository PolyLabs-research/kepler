# Outlying runs: salt 11, 1000 questions per cell

How often the true law failed its held-out test at the 1% level, the worst share of 95% intervals holding the true value, and the median width of the exponent's interval (robust over plain).

## Scatter: normal

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.012 | 0.018 | 0.954 | 0.945 | 0.978 |
| power | 4 | 0.010 | 0.015 | 0.961 | 0.947 | 0.982 |
| power | 5 | 0.007 | 0.013 | 0.939 | 0.930 | 0.984 |
| power | 8 | 0.010 | 0.013 | 0.944 | 0.934 | 0.997 |
| power | 20 | 0.010 | 0.010 | 0.946 | 0.947 | 1.012 |
| exponential | 3 | 0.011 | 0.019 | 0.942 | 0.936 | 0.983 |
| exponential | 4 | 0.012 | 0.018 | 0.946 | 0.944 | 0.985 |
| exponential | 5 | 0.011 | 0.018 | 0.951 | 0.944 | 0.980 |
| exponential | 8 | 0.007 | 0.010 | 0.956 | 0.956 | 0.993 |
| exponential | 20 | 0.013 | 0.014 | 0.938 | 0.933 | 1.013 |
| logarithmic | 3 | 0.010 | 0.016 | 0.947 | 0.941 | 0.981 |
| logarithmic | 4 | 0.008 | 0.011 | 0.953 | 0.938 | 0.987 |
| logarithmic | 5 | 0.010 | 0.013 | 0.956 | 0.951 | 0.990 |
| logarithmic | 8 | 0.013 | 0.015 | 0.951 | 0.945 | 0.998 |
| logarithmic | 20 | 0.007 | 0.008 | 0.935 | 0.937 | 1.009 |

## Scatter: wild

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.126 | 0.029 | 0.965 | 0.941 | 0.815 |
| power | 4 | 0.117 | 0.038 | 0.974 | 0.945 | 0.683 |
| power | 5 | 0.095 | 0.022 | 0.963 | 0.954 | 0.573 |
| power | 8 | 0.102 | 0.012 | 0.959 | 0.944 | 0.516 |
| power | 20 | 0.057 | 0.012 | 0.946 | 0.935 | 0.481 |
| exponential | 3 | 0.092 | 0.025 | 0.953 | 0.929 | 0.727 |
| exponential | 4 | 0.112 | 0.024 | 0.962 | 0.937 | 0.691 |
| exponential | 5 | 0.096 | 0.017 | 0.960 | 0.944 | 0.562 |
| exponential | 8 | 0.101 | 0.013 | 0.959 | 0.940 | 0.546 |
| exponential | 20 | 0.060 | 0.016 | 0.951 | 0.954 | 0.478 |
| logarithmic | 3 | 0.120 | 0.026 | 0.950 | 0.924 | 0.751 |
| logarithmic | 4 | 0.129 | 0.026 | 0.935 | 0.927 | 0.673 |
| logarithmic | 5 | 0.130 | 0.019 | 0.941 | 0.936 | 0.602 |
| logarithmic | 8 | 0.097 | 0.018 | 0.945 | 0.943 | 0.533 |
| logarithmic | 20 | 0.057 | 0.014 | 0.951 | 0.951 | 0.474 |

## Scatter: t3

| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |
| --- | --- | --- | --- | --- | --- | --- |
| power | 3 | 0.032 | 0.024 | 0.940 | 0.931 | 0.886 |
| power | 4 | 0.036 | 0.019 | 0.950 | 0.934 | 0.873 |
| power | 5 | 0.041 | 0.016 | 0.948 | 0.937 | 0.852 |
| power | 8 | 0.023 | 0.014 | 0.950 | 0.941 | 0.825 |
| power | 20 | 0.020 | 0.014 | 0.955 | 0.954 | 0.800 |
| exponential | 3 | 0.031 | 0.027 | 0.952 | 0.940 | 0.903 |
| exponential | 4 | 0.033 | 0.018 | 0.956 | 0.937 | 0.846 |
| exponential | 5 | 0.033 | 0.027 | 0.939 | 0.931 | 0.840 |
| exponential | 8 | 0.030 | 0.017 | 0.956 | 0.954 | 0.821 |
| exponential | 20 | 0.027 | 0.014 | 0.958 | 0.954 | 0.795 |
| logarithmic | 3 | 0.040 | 0.021 | 0.965 | 0.946 | 0.882 |
| logarithmic | 4 | 0.041 | 0.023 | 0.959 | 0.947 | 0.865 |
| logarithmic | 5 | 0.037 | 0.021 | 0.954 | 0.943 | 0.857 |
| logarithmic | 8 | 0.031 | 0.015 | 0.939 | 0.941 | 0.823 |
| logarithmic | 20 | 0.024 | 0.009 | 0.955 | 0.950 | 0.793 |

Kepler a9cbb86f77c12a59ee174bb3700565121faf83ec (uncommitted changes: False), Python 3.12.3, 202 s.
