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

## Real data, run 2, 2026-11-28: certified part FAILED (one mark)

Kepler 942018c: change 1 alone, every least-squares call at 1e-15. `results/realdata-run2.md`.
Constants right to at least 6.42 digits (ENSO 6.8, MGH09 7.7) and standard errors to at least
5.49 (Lanczos1 5.5): both marks pass. One silent failure is left, MGH10 from its first start,
which the tolerance cannot touch: the clipped residuals.

## Real data, run 3, 2026-11-28: certified part PASSED; a new problem in the law part

Kepler e23bea1: change 2, residuals clipped by the problem's own scale, and a fit that runs
out of evaluations flagged. `results/realdata-run3.md`. All three certified marks pass: worst
constant 6.42 digits, worst standard error 5.49, no silent failure (MGH10 from its first start
now right to 10.1 digits).

But the power law dropped from first to fifth for Jupiter's irregular moons: its fit was now
flagged for running out of evaluations. Two causes, found in turn:

- Change 1 had put the tight tolerances into refine too, which differences its Jacobian
  numerically and cannot meet them. Corrected in c57385e (run 4): tolerances of 1e-15 only
  where the Jacobian is analytic. Run 4 was otherwise the same as run 3, and the power law was
  still flagged.
- Given 20,000 evaluations instead of 2,000, the fit converges, at an exponent of **1.5004, not
  1.4953**. Runs 1 and 2 had reported an unconverged fit as the answer, a silent failure in the
  law part that the convergence check exposed. The cause: Kepler's guess helper moved any
  starting value below 1e-9 of the largest y to a thousandth of it, so the right guess for the
  amplitude (6.4e-9, in kilometres and days) became 0.77, and the fit started eight orders of
  magnitude away. Change 3 (a660574): only an exact zero is moved.

So run 1's reading of the irregular moons (1.4953, the Sun's pull as expected) was wrong: it
read an unconverged fit.

## Real data, run 5, 2026-11-28: certified part PASSED

Kepler a660574 (changes 1 to 3). `results/realdata-run5.md`. Certified: worst constant 6.42
digits (Lanczos3), worst standard error 5.49 (Lanczos1), no silent failures; every problem
from either start right to at least 6.4 digits except Lanczos1's standard errors from start 1
(3.1; the mark is for start 2).

Law part (a first look, no marks): the power law first for the planets (exponent 1.5002
[1.4980, 1.5024]), for Jupiter's regular moons (1.5002 [1.4971, 1.5033]) and for its irregular
moons (1.5004 [1.50040, 1.50050], which excludes 1.5: as allowed for beforehand, and the Sun's
pull is the expected reason, not checked here). Capacitor: relaxation first, exponential
second. Cooling: relaxation first. Puromycin: a logarithm first, Michaelis-Menten second and
fifth; not as expected, and not yet looked into.

Constants: unchanged from run 1.

Not fixed, and worth knowing: refine's Jacobian is numerical, and a constant far below 1 makes
it poor (SciPy's difference step is then larger than the constant). With a good guess this no
longer matters here; a polish with Kepler's analytic Jacobian after refine would remove it.
