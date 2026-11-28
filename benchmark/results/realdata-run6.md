# Kepler on real data with known answers

Kepler 642892e61ad58c47d34ebf6fefaeef4aff0c7835, Python 3.12.3, 2 s.

## Certified fits (NIST StRD, nonlinear regression)

**PASSED** against benchmark/marks.toml [certified].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| constants_lre | 6.42 | >= 4.0 | pass |
| stderr_lre | 5.49 | >= 3.0 | pass |
| silent_failures | 0 | <= 0 | pass |

Digits right (LRE, at most 11) of the worst constant and the worst standard error; *flagged* means the fit said it had failed.

| Problem | Difficulty | Data | Start 1: constants | errors | flagged | Start 2: constants | errors | flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Misra1a | lower | observed | 10.3 | 10.0 |  | 11.0 | 10.8 |  |
| Chwirut2 | lower | observed | 8.8 | 9.2 |  | 8.6 | 9.0 |  |
| Chwirut1 | lower | observed | 8.6 | 9.0 |  | 10.0 | 10.3 |  |
| Lanczos3 | lower | generated | 7.6 | 7.6 |  | 6.4 | 6.4 |  |
| Gauss1 | lower | generated | 10.6 | 10.6 |  | 10.6 | 10.4 |  |
| Gauss2 | lower | generated | 10.0 | 9.9 |  | 10.3 | 10.5 |  |
| DanWood | lower | observed | 10.0 | 10.1 |  | 8.7 | 8.8 |  |
| Misra1b | lower | observed | 9.2 | 9.0 |  | 11.0 | 10.8 |  |
| Kirby2 | average | observed | 7.4 | 7.8 |  | 10.0 | 10.4 |  |
| Hahn1 | average | observed | 8.0 | 8.6 |  | 9.8 | 9.1 |  |
| Nelson | average | observed | 9.5 | 9.5 |  | 9.4 | 9.5 |  |
| MGH17 | average | generated | 7.9 | 7.5 |  | 9.3 | 8.8 |  |
| Lanczos1 | average | generated | 10.6 | 3.1 |  | 10.6 | 5.5 |  |
| Lanczos2 | average | generated | 8.5 | 8.5 |  | 10.4 | 10.2 |  |
| Gauss3 | average | generated | 9.2 | 8.6 |  | 10.4 | 10.2 |  |
| Misra1c | average | observed | 10.8 | 10.6 |  | 10.8 | 10.6 |  |
| Misra1d | average | observed | 11.0 | 11.0 |  | 11.0 | 11.0 |  |
| Roszman1 | average | observed | 10.2 | 10.5 |  | 7.1 | 7.6 |  |
| ENSO | average | observed | 6.8 | 7.9 |  | 6.8 | 7.9 |  |
| MGH09 | higher | generated | 7.6 | 7.7 |  | 7.7 | 7.8 |  |
| Thurber | higher | observed | 7.8 | 7.1 |  | 7.4 | 6.8 |  |
| BoxBOD | higher | observed | 8.8 | 8.8 |  | 8.6 | 8.5 |  |
| Rat42 | higher | observed | 9.2 | 8.8 |  | 9.6 | 9.2 |  |
| MGH10 | higher | generated | 10.1 | 10.3 |  | 8.6 | 8.7 |  |
| Eckerle4 | higher | observed | 9.6 | 9.6 |  | 9.6 | 9.6 |  |
| Rat43 | higher | observed | 8.1 | 8.2 |  | 8.3 | 8.5 |  |
| Bennett5 | higher | observed | 9.7 | 9.5 |  | 10.1 | 9.9 |  |

## Laws with known answers

| Set | n | Known law | First by BIC | Known law's place | Known constants in their 95% interval |
| --- | --- | --- | --- | --- | --- |
| planets | 9 | power | power | 1 | b = 1.5: fitted 1.5002 [1.498, 1.5024] yes |
| jupiter_regular | 8 | power | power | 1 | b = 1.5: fitted 1.5002 [1.4971, 1.5033] yes |
| jupiter_irregular | 107 | power | power | 1 | b = 1.5: fitted 1.5004 [1.5004, 1.5005] NO |
| capacitor | 50 | exponential | relaxation | 2 | - |
| cooling | 222 | relaxation | relaxation | 1 | - |
| puromycin_treated | 12 | michaelis_menten | logarithmic | 2 | - |
| puromycin_untreated | 11 | michaelis_menten | logarithmic | 5 | - |

What was expected, written before the run (benchmark/datasets.py):

- **planets**: power law first; exponent within 0.001 of 1.5. Whether 1.5 lies inside its 95% interval is not expected either way: the data have 4 to 7 figures, enough to see the planets' masses.
- **jupiter_regular**: power law first; exponent within 0.005 of 1.5.
- **jupiter_irregular**: power law first; exponent near 1.5, but the Sun's pull may move it outside its interval.
- **capacitor**: exponential first (or relaxation with its asymptote near zero).
- **cooling**: relaxation first among the library's laws, with clear misfit: the known answer is that the simple law is not exact.
- **puromycin_treated**: Michaelis-Menten first (it is not in Kepler's library and is offered here as one more candidate, the same for every set).
- **puromycin_untreated**: Michaelis-Menten first.

## Constants measured again and again

| Series | n | True | Mean and 95% interval | Holds it | Misses by (s.e.) | Robust (Huber) and 95% interval | Holds it | Misses by (s.e.) | Median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| newcomb | 66 | 33.02 | 26.21 [23.57, 28.85] | NO | +5.1 | 27.39 [26.09, 28.69] | NO | +8.7 | 27 |
| michelson | 100 | 734.5 | 852.4 [836.7, 868.1] | NO | -14.9 | 852.4 [835.9, 868.9] | NO | -14.2 | 850 |
| cavendish | 29 | 5.517 | 5.448 [5.364, 5.532] | yes | +1.7 | 5.459 [5.372, 5.545] | yes | +1.4 | 5.46 |

michelson: 5 groups with means 909.0, 856.0, 845.0, 820.5, 831.5; the groups differ beyond their runs' scatter with F = 4.29 on (4, 95), p = 0.0031; equal scatter: p = 0.021 (largest over smallest standard deviation 1.94).

What was expected, written before the run:

- **newcomb**: two wild runs (-44 and -2) pull the mean down; Stigler found most estimators miss the true value for this series.
- **michelson**: a famous systematic error: the measurements sit well above the true value, and the experiments differ from one another.
- **cavendish**: close to the true value; Cavendish's own mean was 5.48 (with one value he misread as 5.88, kept here as he analysed it).
