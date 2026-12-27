# The same measurements in ten units

Kepler 1d378fc92dd23314d3f77b3544168a06128b3b1f, Python 3.12.3, salt 82, 20 questions a cell, 3719 s.

| | Share |
| --- | --- |
| another law ranked first | 0.00% |
| a law refused in one unit only | 0.04% |
| a law's curve off by over a thousandth of its standard error | 0.06% |
| a band wider or narrower by over a thousandth | 0.06% |
| a chance (held out, lack of fit) off by over 0.001 | 0.03% |
| the true law refused | 0.14% |
| nonsense accepted | 11.90% |
| nonsense judged otherwise than in the first unit | 0.50% |

**FAILED** against benchmark/marks.toml [units].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| best_otherwise | 0.0000 | <= 0.002 | pass |
| refused_otherwise | 0.0004 | <= 0.002 | pass |
| curve_off | 0.0006 | <= 0.002 | pass |
| band_off | 0.0006 | <= 0.01 | pass |
| chance_off | 0.0003 | <= 0.002 | pass |
| true_refused | 0.0014 | <= 0.005 | pass |
| nonsense_accepted | 0.1190 | <= 0.01 | FAIL |
| nonsense_otherwise | 0.0050 | <= 0.01 | pass |

## The same answer

Each question read in ten units; differences from the first reading.

| True law | Scatter | Read by | Questions | Best otherwise | Refused otherwise | Curve, most (s.e.) | Band, most | Chance, most | True law refused |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant | share of y | fit_runs | 20 | 0 of 180 | 4 of 1620 | 1.4e-02 | 8.8e-03 | 2.2e-03 | 0 of 200 |
| constant | share of y | fit | 20 | 0 of 180 | 5 of 1620 | 2.4e-07 | 3.5e-07 | 0.0e+00 | 0 of 200 |
| constant | the same everywhere | fit_runs | 20 | 0 of 180 | 7 of 1620 | 2.8e-07 | 4.9e-07 | 0.0e+00 | 0 of 200 |
| constant | the same everywhere | fit | 20 | 0 of 180 | 8 of 1620 | 2.1e-02 | 2.8e-02 | 0.0e+00 | 0 of 200 |
| logarithmic | share of y | fit_runs | 20 | 0 of 180 | 0 of 1620 | 3.3e-12 | 6.2e-09 | 0.0e+00 | 0 of 200 |
| logarithmic | share of y | fit | 20 | 0 of 180 | 0 of 1620 | 1.1e-12 | 6.2e-12 | 0.0e+00 | 0 of 200 |
| logarithmic | the same everywhere | fit_runs | 20 | 0 of 180 | 0 of 1620 | 5.7e-12 | 3.2e-09 | 0.0e+00 | 0 of 200 |
| logarithmic | the same everywhere | fit | 20 | 0 of 180 | 0 of 1620 | 6.6e-13 | 6.8e-13 | 0.0e+00 | 0 of 200 |
| linear | share of y | fit_runs | 20 | 0 of 180 | 0 of 1620 | 1.6e-11 | 1.4e-10 | 0.0e+00 | 0 of 200 |
| linear | share of y | fit | 20 | 0 of 180 | 0 of 1620 | 3.7e-13 | 7.1e-13 | 0.0e+00 | 0 of 200 |
| linear | the same everywhere | fit_runs | 20 | 0 of 180 | 0 of 1620 | 1.3e-11 | 2.1e-09 | 0.0e+00 | 0 of 200 |
| linear | the same everywhere | fit | 20 | 0 of 180 | 0 of 1620 | 1.4e-12 | 6.2e-12 | 0.0e+00 | 0 of 200 |
| power | share of y | fit_runs | 20 | 0 of 180 | 0 of 1620 | 1.5e-12 | 7.9e-09 | 0.0e+00 | 0 of 200 |
| power | share of y | fit | 20 | 0 of 180 | 0 of 1620 | 1.0e-12 | 1.1e-12 | 0.0e+00 | 0 of 200 |
| power | the same everywhere | fit_runs | 20 | 0 of 180 | 0 of 1620 | 6.1e-12 | 1.2e-09 | 0.0e+00 | 0 of 200 |
| power | the same everywhere | fit | 20 | 0 of 180 | 0 of 1620 | 7.2e-13 | 5.7e-13 | 0.0e+00 | 0 of 200 |
| exponential | share of y | fit_runs | 20 | 0 of 180 | 0 of 1620 | 1.9e-12 | 4.2e-09 | 0.0e+00 | 0 of 200 |
| exponential | share of y | fit | 20 | 0 of 180 | 0 of 1620 | 2.3e-12 | 1.9e-11 | 0.0e+00 | 0 of 200 |
| exponential | the same everywhere | fit_runs | 20 | 0 of 180 | 0 of 1620 | 6.1e-12 | 2.9e-09 | 0.0e+00 | 0 of 200 |
| exponential | the same everywhere | fit | 20 | 0 of 180 | 0 of 1620 | 7.1e-13 | 8.3e-13 | 0.0e+00 | 0 of 200 |
| exponential_area | share of y | fit_runs | 20 | 0 of 180 | 0 of 1620 | 2.3e-12 | 8.7e-11 | 0.0e+00 | 0 of 200 |
| exponential_area | share of y | fit | 20 | 0 of 180 | 0 of 1620 | 5.3e-13 | 3.2e-12 | 0.0e+00 | 0 of 200 |
| exponential_area | the same everywhere | fit_runs | 20 | 0 of 180 | 0 of 1620 | 2.0e-12 | 3.7e-11 | 0.0e+00 | 0 of 200 |
| exponential_area | the same everywhere | fit | 20 | 0 of 180 | 0 of 1620 | 7.0e-13 | 4.0e-13 | 0.0e+00 | 0 of 200 |
| shifted_power | share of y | fit_runs | 20 | 0 of 180 | 0 of 1620 | 2.6e-12 | 6.6e-11 | 0.0e+00 | 10 of 200 |
| shifted_power | share of y | fit | 20 | 0 of 180 | 0 of 1620 | 1.7e-12 | 8.6e-13 | 0.0e+00 | 0 of 200 |
| shifted_power | the same everywhere | fit_runs | 20 | 0 of 180 | 0 of 1620 | 1.6e-07 | 1.2e-07 | 0.0e+00 | 0 of 200 |
| shifted_power | the same everywhere | fit | 20 | 0 of 180 | 0 of 1620 | 5.6e-08 | 2.2e-08 | 0.0e+00 | 0 of 200 |
| relaxation | share of y | fit_runs | 20 | 0 of 180 | 0 of 1620 | 2.0e-12 | 1.8e-08 | 0.0e+00 | 0 of 200 |
| relaxation | share of y | fit | 20 | 0 of 180 | 0 of 1620 | 1.5e-12 | 9.4e-12 | 0.0e+00 | 0 of 200 |
| relaxation | the same everywhere | fit_runs | 20 | 0 of 180 | 0 of 1620 | 4.7e-12 | 2.4e-09 | 0.0e+00 | 0 of 200 |
| relaxation | the same everywhere | fit | 20 | 0 of 180 | 0 of 1620 | 6.1e-13 | 5.1e-13 | 0.0e+00 | 0 of 200 |
| logistic | share of y | fit_runs | 20 | 0 of 180 | 0 of 1620 | 1.1e-11 | 5.0e-10 | 0.0e+00 | 0 of 200 |
| logistic | share of y | fit | 20 | 0 of 180 | 0 of 1620 | 9.0e-13 | 5.5e-13 | 0.0e+00 | 0 of 200 |
| logistic | the same everywhere | fit_runs | 20 | 0 of 180 | 0 of 1620 | 6.5e-12 | 6.7e-10 | 0.0e+00 | 0 of 200 |
| logistic | the same everywhere | fit | 20 | 0 of 180 | 0 of 1620 | 5.7e-13 | 3.0e-13 | 0.0e+00 | 0 of 200 |

## Nonsense

| What | Accepted | Judged otherwise in another unit |
| --- | --- | --- |
| a decay over before the first measurement | 99 of 200 | 5 of 200 |
| an algebraic decay that imitates an exponential one | 10 of 200 | 0 of 200 |
| a logistic without a top | 10 of 200 | 0 of 200 |
| a shifted power that imitates a logarithm | 0 of 200 | 0 of 200 |
| a relaxation of data that never vary | 0 of 200 | 0 of 200 |
