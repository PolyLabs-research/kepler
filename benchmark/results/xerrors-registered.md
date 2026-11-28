# Errors in x: salt 22, 2000 questions per cell

**FAILED** against benchmark/marks.toml [xerrors].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| effective_held_1_max | 0.0120 | <= 0.025 | pass |
| effective_gof_1_max | 0.0105 | <= 0.02 | pass |
| effective_coverage_min | 0.9395 | >= 0.93 | pass |
| effective_bias_max | 0.0057 | <= 0.005 | FAIL |
| ignore_large_gof_1_min | 0.5765 | >= 0.3 | pass |

| Case | sigma_x | Fit fails at 1%: ignore | effective | Held-out fails at 1%: ignore | effective | Coverage: ignore | effective | Bias of slope: ignore | effective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| line | 0.1 | 0.018 | 0.010 | 0.013 | 0.009 | 0.935 | 0.944 | +0.0006 | +0.0013 |
| line | 0.3 | 0.119 | 0.006 | 0.070 | 0.009 | 0.873 | 0.950 | -0.0049 | +0.0015 |
| line | 0.6 | 0.577 | 0.009 | 0.370 | 0.011 | 0.677 | 0.947 | -0.0197 | +0.0057 |
| power | 0.01 | 0.093 | 0.009 | 0.063 | 0.008 | 0.866 | 0.940 | -0.0000 | +0.0001 |
| power | 0.03 | 0.834 | 0.005 | 0.605 | 0.012 | 0.553 | 0.954 | -0.0006 | -0.0000 |
| power | 0.06 | 0.993 | 0.011 | 0.905 | 0.010 | 0.338 | 0.950 | -0.0019 | +0.0004 |

Kepler 150e8ed4cf5e506baa55550dff531535e10fe92b (uncommitted changes: False), Python 3.12.3, 39 s.
