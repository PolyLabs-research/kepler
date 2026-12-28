# Scatter that changes with x: salt 44, 2000 questions per cell

**PASSED** against benchmark/marks.toml [scatter].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| varying_reject_1_cell_max | 0.0156 | <= 0.02 | pass |
| varying_reject_1_mean | 0.0100 | 0.007 to 0.013 | pass |
| varying_reject_5_cell_max | 0.0720 | <= 0.075 | pass |
| varying_coverage_min | 0.9366 | >= 0.925 | pass |
| pooled_growing_reject_1_min | 0.6103 | >= 0.25 | pass |
| pooled_shrinking_reject_1_max | 0.0005 | <= 0.003 | pass |

How often the true law failed its held-out test at the 1% level (it should be 1%), the worst share of 95% intervals holding the true value, and how often a wrong law failed at the 1% level (the more the better).

| Situation | Runs | True law rejected at 1%: pooled | varying | at 5%: varying | Coverage: pooled | varying | Wrong law rejected: pooled | varying |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| relative | 3 | 0.009 | 0.007 | 0.045 | 0.956 | 0.966 | 0.011 | 0.009 |
| relative | 5 | 0.012 | 0.008 | 0.052 | 0.951 | 0.959 | 0.019 | 0.011 |
| relative | 10 | 0.009 | 0.008 | 0.041 | 0.949 | 0.953 | 0.027 | 0.026 |
| absolute, rising | 3 | 0.002 | 0.011 | 0.051 | 0.888 | 0.950 | 1.000 | 1.000 |
| absolute, rising | 5 | 0.002 | 0.011 | 0.056 | 0.901 | 0.949 | 1.000 | 1.000 |
| absolute, rising | 10 | 0.000 | 0.013 | 0.072 | 0.882 | 0.938 | 1.000 | 1.000 |
| absolute, falling | 3 | 0.693 | 0.006 | 0.040 | 0.863 | 0.967 | 1.000 | 1.000 |
| absolute, falling | 5 | 0.731 | 0.008 | 0.053 | 0.848 | 0.962 | 1.000 | 1.000 |
| absolute, falling | 10 | 0.774 | 0.007 | 0.046 | 0.847 | 0.952 | 1.000 | 1.000 |
| shot noise | 3 | 0.000 | 0.012 | 0.055 | 0.903 | 0.965 | 1.000 | 1.000 |
| shot noise | 5 | 0.000 | 0.011 | 0.045 | 0.901 | 0.964 | 1.000 | 1.000 |
| shot noise | 10 | 0.000 | 0.016 | 0.072 | 0.866 | 0.937 | 1.000 | 1.000 |
| relative, linear | 3 | 0.447 | 0.011 | 0.051 | 0.880 | 0.950 | 0.482 | 0.036 |
| relative, linear | 5 | 0.500 | 0.011 | 0.051 | 0.892 | 0.954 | 0.588 | 0.061 |
| relative, linear | 10 | 0.516 | 0.011 | 0.051 | 0.892 | 0.952 | 0.729 | 0.149 |

Kepler b529e36b17d5f7e7f92d10872011c91af757bc56 (uncommitted changes: False), Python 3.12.3, 1543 s.
