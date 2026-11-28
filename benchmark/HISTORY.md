# Benchmark history

Every run of the benchmark against its marks (`marks.toml`), failures included, with what was
changed between runs and why. The marks are never edited to make a run pass.

## Real data, run 1, 2026-11-28: certified part FAILED

Kepler 3a0b614 (the marks committed with it, before the run). Full result in
`results/realdata-run1.md`.

| Check | Value | Mark | |
| --- | --- | --- | --- |
| constants_lre (start 2, worst problem) | 3.06 (ENSO) | >= 4.0 | FAIL |
| stderr_lre (start 2, worst problem) | 2.46 (Lanczos1) | >= 3.0 | FAIL |
| silent_failures (either start) | 5 | 0 | FAIL |

The silent failures: ENSO and MGH09 from both starts (3 to 4 digits, reported as success) and
MGH10 from NIST's first, distant start (no digit right, reported as success). The other 24
problems were right to 4.4 to 10.6 digits from both starts.

The law and constant parts have no marks yet (a first look). What they showed:

- **Kepler's third law**: the power law first for the planets, for Jupiter's regular moons and
  for its irregular moons. The exponent 1.5002 [1.4980, 1.5024] for the planets and 1.5002
  [1.4971, 1.5033] for the regular moons, both holding 1.5; 1.4953 [1.4943, 1.4963] for the
  irregular moons, which the Sun disturbs, not holding it. All three as expected beforehand.
- **Capacitor**: relaxation first, exponential second (192 BIC points behind).
- **Cooling mug**: relaxation first.
- **Puromycin**: not as expected. A logarithm first for both enzymes; Michaelis-Menten second
  (1.9 BIC points behind) for the treated enzyme and fifth for the untreated one. The sets have
  two runs at each concentration, which this part did not use, and they were fitted in log space
  because every value is positive, where Bates and Watts fitted them on the linear scale.
- **Constants**: Newcomb's 95% interval misses the true value by 5.1 standard errors (two wild
  runs, and a median that misses too), Michelson's by 14.9 (his famous systematic error), and
  Cavendish's holds it. Michelson's five experiments differ beyond their own scatter (lack of
  fit p = 0.003). As Stigler (1977) found and as expected.

### Diagnosis (after the run, exploratory)

Each failed problem was refitted with SciPy directly, outside Kepler:

- **ENSO and MGH09** stop on SciPy's default `ftol` (the sum of squares changes by less than
  one part in 10^8). In a flat valley the sum of squares settles long before the constants:
  ENSO's had 8.5 digits right and its constants 3.1. With every tolerance at 1e-15, ENSO's
  constants come out to 6.8 digits and MGH09's to 7.7, in about twice the evaluations.
- **Lanczos1**'s standard errors (2.5 digits) follow its sum of squares (2.2 digits): NIST made
  these data almost exactly, so the residuals are tiny and the optimiser's default `gtol`
  stopped while they were still shrinking. With 1e-15 the sum of squares has 5.2 digits. (The
  first guess, that double precision could do no better, was wrong.)
- **MGH10 from start 1**: plain SciPy from the same start converges, to 10 digits. Kepler does
  not, because it clips every residual to +-10^6 before the optimiser sees it. MGH10's
  residuals at that start are about 1.7 x 10^7, so the optimiser sees a flat cost, stops, and
  Kepler calls it a success. The same absolute clip is in four places (fitting, joint, and two
  in refine). Kepler also never looks at the optimiser's status, so a fit that runs out of
  evaluations is reported as converged.

Two changes follow, made one at a time with the benchmark run after each:

1. every least-squares call with ftol, xtol and gtol at 1e-15;
2. residuals clipped only where they would overflow, and a fit that runs out of evaluations
   flagged as not converged.
