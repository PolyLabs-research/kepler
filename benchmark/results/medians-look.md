# Medians: salt 61, 1000 questions per cell

How often the true law failed its held-out test at the 1% and 5% levels (it should be 1% and 5%), how often all its constants' 95% intervals held the truth together (no truth where the summary's target has no closed form), and how often a wrong law failed at the 1% level. Each cell: mean / median.

| Situation | Runs | True law rejected at 1% | at 5% | Coverage | Wrong law rejected at 1% |
| --- | --- | --- | --- | --- | --- |
| normal | 10 | 0.012 / 0.007 | 0.064 / 0.030 | 0.951 / 0.947 | 0.034 / 0.017 |
| normal | 20 | 0.008 / 0.015 | 0.055 / 0.059 | 0.947 / 0.928 | 0.077 / 0.049 |
| normal | 40 | 0.009 / 0.014 | 0.049 / 0.047 | 0.933 / 0.915 | 0.204 / 0.108 |
| normal | 100 | 0.014 / 0.020 | 0.053 / 0.069 | 0.946 / 0.926 | 0.699 / 0.447 |
| skewed | 10 | 0.008 / 0.007 | 0.039 / 0.029 | 0.942 / 0.950 | 0.611 / 0.415 |
| skewed | 20 | 0.006 / 0.017 | 0.048 / 0.043 | 0.941 / 0.931 | 0.971 / 0.899 |
| skewed | 40 | 0.005 / 0.015 | 0.046 / 0.050 | 0.949 / 0.918 | 1.000 / 1.000 |
| skewed | 100 | 0.012 / 0.020 | 0.053 / 0.078 | 0.933 / 0.922 | 1.000 / 1.000 |
| far runs | 10 | 0.000 / 0.003 | 0.029 / 0.024 | - / 0.940 | 0.015 / 0.033 |
| far runs | 20 | 0.003 / 0.012 | 0.028 / 0.043 | - / 0.941 | 0.077 / 0.187 |
| far runs | 40 | 0.008 / 0.017 | 0.033 / 0.058 | - / 0.925 | 0.266 / 0.433 |
| far runs | 100 | 0.007 / 0.022 | 0.029 / 0.067 | - / 0.928 | 0.820 / 0.954 |
| discrete | 10 | 0.010 / 0.010 | 0.053 / 0.034 | - / - | 0.624 / 0.425 |
| discrete | 20 | 0.010 / 0.013 | 0.062 / 0.057 | - / - | 0.967 / 0.879 |
| discrete | 40 | 0.008 / 0.019 | 0.043 / 0.060 | - / - | 1.000 / 0.999 |
| discrete | 100 | 0.008 / 0.014 | 0.045 / 0.054 | - / - | 1.000 / 1.000 |

Kepler 886c9dd10a2ceb21b05d203862801240ec840174 (uncommitted changes: False), Python 3.12.3, 452 s.
