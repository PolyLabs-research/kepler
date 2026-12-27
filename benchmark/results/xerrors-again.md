# Errors in x: salt 23, 2000 questions per cell

**FAILED** against benchmark/marks.toml [xerrors].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| effective_held_1_max | 0.0125 | <= 0.025 | pass |
| effective_gof_1_max | 0.0115 | <= 0.02 | pass |
| effective_coverage_min | 0.9365 | >= 0.93 | pass |
| effective_bias_max | 0.0059 | <= 0.005 | FAIL |
| ignore_large_gof_1_min | 0.5825 | >= 0.3 | pass |

| Case | sigma_x | Fit fails at 1%: ignore | effective | Held-out fails at 1%: ignore | effective | Coverage: ignore | effective | Bias of slope: ignore | effective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| line | 0.1 | 0.017 | 0.011 | 0.015 | 0.009 | 0.940 | 0.949 | -0.0010 | -0.0003 |
| line | 0.3 | 0.101 | 0.009 | 0.070 | 0.008 | 0.868 | 0.944 | -0.0066 | -0.0004 |
| line | 0.6 | 0.583 | 0.011 | 0.371 | 0.011 | 0.689 | 0.936 | -0.0195 | +0.0059 |
| power | 0.01 | 0.095 | 0.006 | 0.073 | 0.013 | 0.881 | 0.947 | +0.0002 | +0.0002 |
| power | 0.03 | 0.834 | 0.007 | 0.582 | 0.010 | 0.580 | 0.951 | -0.0007 | -0.0001 |
| power | 0.06 | 0.992 | 0.006 | 0.909 | 0.006 | 0.326 | 0.941 | -0.0019 | +0.0005 |

Kepler b529e36b17d5f7e7f92d10872011c91af757bc56 (uncommitted changes: False), Python 3.12.3, 152 s.
