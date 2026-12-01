# Medians: salt 63, 1000 questions per cell

How often the true law failed its held-out test at the 1% and 5% levels (it should be 1% and 5%), how often all its constants' 95% intervals held the truth together (no truth where the summary's target has no closed form), and how often a wrong law failed at the 1% level. Each cell: mean / median.

| Situation | Runs | True law rejected at 1% | at 5% | Coverage | Wrong law rejected at 1% |
| --- | --- | --- | --- | --- | --- |
| normal | 10 | 0.011 / 0.005 | 0.061 / 0.030 | 0.944 / 0.957 | 0.039 / 0.011 |
| normal | 20 | 0.011 / 0.002 | 0.060 / 0.032 | 0.954 / 0.953 | 0.076 / 0.026 |
| normal | 40 | 0.008 / 0.006 | 0.053 / 0.029 | 0.936 / 0.952 | 0.209 / 0.054 |
| normal | 100 | 0.007 / 0.008 | 0.044 / 0.035 | 0.938 / 0.959 | 0.667 / 0.319 |
| skewed | 10 | 0.006 / 0.002 | 0.049 / 0.037 | 0.955 / 0.959 | 0.607 / 0.425 |
| skewed | 20 | 0.003 / 0.001 | 0.042 / 0.019 | 0.953 / 0.963 | 0.975 / 0.874 |
| skewed | 40 | 0.012 / 0.003 | 0.042 / 0.019 | 0.934 / 0.955 | 1.000 / 0.999 |
| skewed | 100 | 0.011 / 0.009 | 0.046 / 0.029 | 0.956 / 0.966 | 1.000 / 1.000 |
| far runs | 10 | 0.004 / 0.004 | 0.018 / 0.022 | - / 0.967 | 0.021 / 0.017 |
| far runs | 20 | 0.005 / 0.003 | 0.031 / 0.036 | - / 0.960 | 0.071 / 0.094 |
| far runs | 40 | 0.005 / 0.003 | 0.030 / 0.032 | - / 0.949 | 0.272 / 0.330 |
| far runs | 100 | 0.008 / 0.009 | 0.042 / 0.046 | - / 0.941 | 0.821 / 0.902 |
| discrete | 10 | 0.009 / 0.008 | 0.043 / 0.034 | - / - | 0.633 / 0.446 |
| discrete | 20 | 0.006 / 0.003 | 0.040 / 0.031 | - / - | 0.973 / 0.874 |
| discrete | 40 | 0.009 / 0.001 | 0.042 / 0.033 | - / - | 1.000 / 1.000 |
| discrete | 100 | 0.008 / 0.004 | 0.053 / 0.035 | - / - | 1.000 / 1.000 |

Kepler 4a185526abab22643ffb8f487e54fd047f87df01 (uncommitted changes: False), Python 3.12.3, 740 s.
