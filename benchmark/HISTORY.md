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

### Two expectations not met in the law part (looked at after run 5, exploratory)

- **Capacitor.** Expected: exponential decay to zero, or relaxation with its asymptote near
  zero. Found: relaxation, with an asymptote of 0.277 V [0.267, 0.288], 192 BIC points ahead
  of plain exponential decay. The fifty readings cover one second (about 2.3 time constants)
  and end at 1.24 V, so the asymptote is an extrapolation, but a well-determined one. Why the
  voltage levels off above zero is not known here (a meter offset, the capacitor's own
  absorption, or the discharge path are possibilities); the data's documentation does not say.
  The known answer as stated was too strict, or the data hold something it leaves out.
- **Puromycin.** Expected: Michaelis-Menten first. The sets have two runs at most
  concentrations, which the law part ignored, so they were refitted with `kepler.fit_runs`, on
  both scales. Michaelis-Menten passes the lack-of-fit test against the runs' own scatter
  (treated: p = 0.79 in log space, 0.45 linear; untreated: 0.37, 0.34), and so does the
  logarithm (0.96, 0.56; 0.95, 0.82), which still ranks first, by 1.0 to 1.1 BIC points for
  the treated enzyme and 4.3 to 4.8 for the untreated. Over 0.02 to 1.1 ppm these twelve and
  eleven points cannot tell the two laws apart. The research-loop's own rule would answer
  "inconclusive" here, which is the honest answer; "the known law ranks first" asks more of
  the data than they hold. A score for this part should be whether the known law survives
  (lack of fit, held-out test) and whether the data could have told it from the others.

## Calibration, registered run, 2026-11-28: PASSED

Salt 2 (a stream no run had used), 2000 questions per cell, the first look's laws, settings and
spreads, Kepler 679a9f5 with a clean tree, judged against `marks.toml` [calibration], which was
committed (1a77e2e) before the run. Full result in `results/calibration-registered.md`.

| Check | Value | Mark | |
| --- | --- | --- | --- |
| reject_1_cell_max | 0.0155 | <= 0.02 | pass |
| reject_1_mean | 0.0099 | 0.008 to 0.012 | pass |
| reject_5_cell_max | 0.0590 | <= 0.07 | pass |
| reject_5_mean | 0.0499 | 0.045 to 0.055 | pass |
| coverage_cell_min | 0.9360 | >= 0.93 | pass |
| coverage_mean_min | 0.9494 | >= 0.945 | pass |
| today_3_runs_reject_1_min | 0.1611 | >= 0.05 | pass |

A true law's held-out test at the 1% level, averaged over the six laws and both spreads:

| Runs per setting | 1 | 2 | 3 | 4 | 5 | 8 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| today (lattice-lab, research-loop) | 0.92% | 4.55% | 16.1% | 5.81% | 5.28% | 1.71% | 0.78% |
| kepler.runs | 0.92% | 0.93% | 1.07% | 0.96% | 1.02% | 1.00% | 1.00% |
| kepler.runs judged by chi-square | 8.77% | 6.55% | 3.68% | 2.48% | 2.15% | 1.55% | 1.18% |

The last row is the pooled scatter treated as exact: pooling alone halves the trouble at three
runs, and the F distribution does the rest. The first look (salt 1) is borne out on fresh
draws. With one run per setting both ways are the same (the scatter about the law, with F).

What this does and does not say: the tests are calibrated when the scatter is normal on the fit
scale and the same at every setting. Heavy tails, scatter that changes with x, and settings
that vary beyond their runs were not tried; `Runs.homogeneity()` and `lack_of_fit` are there to
notice the last two.

## Outlying runs: robust summaries, first look and registered run, 2026-11-28

`summarise(..., robust=True)`: each setting's value a Huber location (c = 1.345) with one scale
shared by every setting (Huber's Proposal 2 on N - K degrees of freedom), the variance from the
sandwich formula. `robust.py` scores it beside the plain summaries for three laws, 3 to 20 runs
per setting and three kinds of scatter: normal, wild (5% of runs with ten times the scatter)
and t3 (heavy tails throughout).

**First look** (salt 11, 1000 questions per cell, `results/robust-look.md`): with wild runs plain
means made a true law fail its held-out test at the 1% level 5.7% to 13% of the time, robust
summaries 1.2% to 3.8%, with intervals about half as wide from 8 runs; with t3 scatter plain 2%
to 4%, robust 0.9% to 2.7%; with normal scatter robust ran a little hot at 3 to 5 runs (1.3% to
1.9%) and cost at most 1% in width. Huber's small-sample correction of the sandwich (K^2, Robust
Statistics 1981, sec. 7.6) was then added, and checked on salt 12 at 3 to 5 runs (normal: 1.0%
to 2.1%; wild: 1.0% to 3.1%). The marks were written after that and before the registered run.

**Registered run: PASSED** (salt 13, 2000 questions per cell, Kepler 642892e with a clean tree,
`results/robust-registered.md`).

| Check | Value | Mark | |
| --- | --- | --- | --- |
| robust_reject_1_normal_max | 0.0165 | <= 0.025 | pass |
| robust_reject_1_cell_max | 0.0280 | <= 0.04 | pass |
| robust_reject_1_mean | 0.0160 | 0.008 to 0.02 | pass |
| robust_coverage_cell_min | 0.9335 | >= 0.92 | pass |
| cost_on_normal_max | 1.0228 | <= 1.05 | pass |
| gain_on_heavy_tails_mean | 0.6880 | <= 0.8 | pass |
| plain_wild_reject_1_min | 0.0958 | >= 0.05 | pass |

A true law's held-out test at the 1% level, averaged over the three laws:

| Runs per setting | 3 | 4 | 5 | 8 | 20 |
| --- | --- | --- | --- | --- | --- |
| normal scatter: plain | 0.80% | 0.77% | 0.97% | 1.03% | 0.95% |
| normal scatter: robust | 1.47% | 1.10% | 1.52% | 1.17% | 1.08% |
| wild runs: plain | 10.9% | 10.7% | 11.1% | 9.4% | 5.8% |
| wild runs: robust | 2.4% | 2.3% | 1.4% | 1.5% | 1.2% |
| t3 scatter: plain | 3.6% | 3.6% | 2.9% | 3.9% | 2.7% |
| t3 scatter: robust | 2.2% | 2.3% | 1.5% | 1.8% | 1.1% |

So: on clean runs robust summaries cost at most 2% in interval width and run a little hot at 3
to 5 runs (up to about 1.5 times the nominal rate); where runs can go wild they turn a broken
test (about ten times the nominal rate) into a nearly honest one, with intervals 0.48 to 0.80 of
the plain ones; and even plain heavy tails make the plain test two to four times too eager. Not
done: an effective degrees of freedom for the robust scale, which is the likely remaining cause
of the excess at 3 to 5 runs.

## Real data, run 6, 2026-11-28: certified part PASSED

Kepler 642892e (robust summaries added). `results/realdata-run6.md`. Certified, law and
constant parts unchanged from run 5; the constant part now gives the robust estimate beside the
mean. Newcomb's two wild runs no longer pull it down: 27.39 [26.09, 28.69] where the mean is
26.21 [23.57, 28.85], an interval half as wide, and like every estimator Stigler tried it still
misses the true 33.02 (by 8.7 standard errors: the whole series is off). Michelson's robust
estimate is his mean (no gross outliers; the error is systematic), and Cavendish's holds the true
value either way.

## Outlying runs: the robust error's degrees of freedom, registered run, 2026-11-28: PASSED

The registered robust run left one thing: on clean runs the robust test ran a little hot at 3 to
5 runs per setting (up to 1.5% at the 1% level). The cause, worked out after it: Huber's
Proposal 2 scale is less steady than a standard deviation, with an asymptotic efficiency of 0.658
for normal scatter at c = 1.345 (from c; a simulation at 400 runs gives 0.657), so the variance
built from it is as variable as a pooled variance on 0.658 of its degrees of freedom, and the F
reference on N - K was too light in the tail. The size of the predicted excess (about 1.9% at 3
runs, 1.6% at 5, 1.1% at 20) matched what was seen. Change (a7ec01d): robust runs use 0.658
(N - K) degrees of freedom (`Runs.error_dof`). Looked at on salt 14 (`results/robust-dof-look.md`),
marks written after that look and before the registered run.

Registered run (salt 15, 2000 questions per cell, Kepler a7ec01d with a clean tree,
`results/robust-dof-registered.md`), against `marks.toml` [robust_dof]:

| Check | Value | Mark | |
| --- | --- | --- | --- |
| robust_reject_1_normal_max | 0.0135 | <= 0.02 | pass |
| robust_reject_1_cell_max | 0.0230 | <= 0.025 | pass |
| robust_reject_1_mean | 0.0124 | 0.008 to 0.014 | pass |
| robust_coverage_cell_min | 0.9400 | >= 0.925 | pass |
| cost_on_normal_max | 1.0503 | <= 1.06 | pass |
| gain_on_heavy_tails_mean | 0.6978 | <= 0.8 | pass |
| plain_wild_reject_1_min | 0.0941 | >= 0.05 | pass |

A true law's held-out test at the 1% level, averaged over the three laws, plain / robust:

| Runs per setting | 3 | 4 | 5 | 8 | 20 |
| --- | --- | --- | --- | --- | --- |
| normal scatter | 0.9% / 0.6% | 0.9% / 0.9% | 1.0% / 1.1% | 1.1% / 0.9% | 1.1% / 0.9% |
| wild runs | 10.7% / 1.7% | 10.8% / 1.9% | 10.3% / 1.3% | 9.8% / 1.1% | 5.5% / 1.1% |
| t3 scatter | 4.1% / 1.6% | 3.9% / 1.5% | 3.7% / 1.3% | 3.3% / 1.3% | 3.0% / 1.2% |

The price of honest degrees of freedom is width on clean runs: the robust intervals are now 3% to
5% wider than the plain ones there (t on fewer degrees of freedom), against 0.48 to 0.83 of the
plain width with wild runs and 0.80 to 0.97 with t3 scatter.

## Errors in x: first look and registered run, 2026-11-28: FAILED (one mark of five)

`fit(..., sigma_x=...)`: each residual over sqrt(sigma^2 + (f'(x) sigma_x)^2), the law's slope
taken at the constants being fitted (for a straight line the maximum-likelihood fit with errors
in both; it agrees with a direct minimisation and with SciPy's ODRPACK to 6e-7). `xerrors.py`
scores it against leaving the x errors out, for a line on the linear scale and a power law on
the log scale, one measurement at each of 8 settings with known errors in x and y.

**First look** (salt 21, 1000 questions per cell, `results/xerrors-look.md`): with x errors left
out a true law failed its goodness of fit at the 1% level up to 55% (line) and 99% (power law) of
the time, its held-out test up to 38% and 91%, and the constants' 95% intervals held the truth as
little as 69% and 31% of the time; with the effective variance, fit 0.5% to 1.4%, held-out 0.8%
to 1.7%, coverage 93.7% to 94.8%.

**Registered run: FAILED** (salt 22, 2000 questions per cell, Kepler 150e8ed with a clean tree,
`results/xerrors-registered.md`), against `marks.toml` [xerrors]:

| Check | Value | Mark | |
| --- | --- | --- | --- |
| effective_held_1_max | 0.0120 | <= 0.025 | pass |
| effective_gof_1_max | 0.0105 | <= 0.02 | pass |
| effective_coverage_min | 0.9395 | >= 0.93 | pass |
| effective_bias_max | 0.0057 | <= 0.005 | **FAIL** |
| ignore_large_gof_1_min | 0.5765 | >= 0.3 | pass |

The failure: for the line with the largest x errors (0.6 against settings 1.4 apart) the slope's
mean relative error was +0.57%, against a mark of 0.5% set from the look's +0.27%. Looked at
after the run, on the registered run's own draws for that cell: the median error is +0.07%, the
10% trimmed mean +0.32%, the mean +0.57% (Monte Carlo error 0.18%), the largest single error 31%.
So the effective-variance slope is centred on the truth, and its mean is pulled up by a long
right tail, the known shape of slopes fitted with errors in both variables; at 0.08 of the
slope's standard error (7.6%) it does not touch the tests or the intervals, which passed. The
mark measured the mean, which was the wrong statistic for this estimator; it stays as written,
and the run stays failed. Leaving the x errors out is biased by any measure: mean -2.0%, median
-2.4%.

## Counts and successes (kepler.tallies): three looks and a registered run, 2026-11-29: PASSED

`kepler.tallies`: runs that give successes out of trials, or counts over an exposure, fitted by
binomial or Poisson likelihood on each setting's totals, with a dispersion estimated from the
runs against their own setting's pooled proportion (fixed at 1 for yes/no runs, which cannot
show it). `tallies.py` scores it against today's way, each run's outcome taken as a value
(kepler.runs), in six situations: yes/no runs, binomial batches with and without extra variation,
and counts that are Poisson, have a constant dispersion, or have a variance growing with the
square of the mean (which kepler.tallies does not model).

**First look** (salt 31, 1000 questions per cell, `results/tallies-look.md`), held-out test by the
chi-square: right for counts (0.7% to 1.8% at the 1% level, against 11% to 18% taken as values),
wrong for probabilities: yes/no runs 8.8% at 20 runs per setting, batches 2% to 7%. The held-out
settings lie where the probability is near 0 or 1, and few events are expected there. Change:
the test's p by simulation, the predictions drawn with their uncertainty on the logit (log)
scale and the runs drawn about them.

**Second look** (salt 32, `results/tallies-look2.md`): yes/no 0.6% to 1.6%, batches 0.4% to 0.7%;
with the dispersion estimated from few runs still up to 2.4% (batches with extra variation, 3
runs). Two changes: the dispersion's own sampling distribution simulated from the fit settings'
design (Pearson's estimate from runs that vary more than chance has a longer tail than a
chi-square's), and each simulated draw scaling the predictions' covariance by its dispersion over
the estimated one.

**Third look** (salt 33, `results/tallies-look3.md`): over the 15 cells inside the model the true
law failed at the 1% level 0.86% of the time on average and 1.4% at worst; the marks were written
after it.

**Registered run: PASSED** (salt 34, 2000 questions per cell, Kepler 1acd747 with a clean tree,
`results/tallies-registered.md`), against `marks.toml` [tallies]:

| Check | Value | Mark | |
| --- | --- | --- | --- |
| tallies_reject_1_cell_max | 0.0135 | <= 0.02 | pass |
| tallies_reject_1_mean | 0.0080 | 0.006 to 0.013 | pass |
| tallies_reject_5_cell_max | 0.0545 | <= 0.075 | pass |
| tallies_coverage_min | 0.9370 | >= 0.925 | pass |
| values_counts_reject_1_min | 0.1496 | >= 0.05 | pass |

A true law's held-out test at the 1% level, values / tallies, at the fewest runs of each:
yes/no (20 runs) 0.0% / 0.7%; binomial batches (3) 0.0% / 0.3%; batches with extra variation (3)
0.1% / 1.3%; Poisson counts (3) 12.1% / 0.7%; counts with constant extra variation (3) 13.1% /
0.9%. Taken as values, proportions never let a true law fail and their constants' intervals held
the truth only 86% to 90% of the time; counts let it fail twelve to eighteen times too often.

Not modelled, and measured: counts whose variance grows with the square of the mean (each run
with a rate of its own drawn about the law) make a true law fail 7.3% to 11.5% of the time at the
1% level as tallies (35% to 41% as values). A variance that follows the mean, rather than one
dispersion for every setting, is the next step for it, and the same step serves values whose
scatter changes with x.

## Counts whose dispersion grows with the count: two looks and a registered run, 2026-11-29: PASSED

The limit the registered run above measured. `kepler.tallies` now lets the dispersion follow the
count, D(m) = phi + psi m for a run's expected count m (psi = 0 is the one dispersion of before,
psi > 0 a variance with a term in the square of the mean), fitted to each setting's own
dispersion estimate. The law's constants stay the plain Poisson fit's; their covariance is a
sandwich with each setting's D; at a held-out test the function is fitted again to the fit
settings' runs and the new settings' runs together, and the test's p comes from simulating the
whole procedure. `tallies.py` scores it ("tallies") beside the one dispersion of the registered
run ("constant", `fit_tally(..., growing=False)`), with a wrong law (a straight line for the
counts) beside the true one.

**First look** (salt 35, 1000 questions per cell, Kepler 88f83a0, `results/growing-look.md`). A
true law failing its held-out test at the 1% level, constant / growing, at 3, 5 and 10 runs:

| Counts | 3 runs | 5 runs | 10 runs |
| --- | --- | --- | --- |
| Poisson | 0.5% / 1.8% | 0.6% / 1.5% | 0.4% / 1.4% |
| constant extra variation | 1.3% / 1.1% | 1.3% / 0.7% | 1.0% / 0.9% |
| variance growing with the square of the mean | 7.3% / 2.7% | 8.4% / 2.6% | 10.1% / 1.4% |

Better where it was meant to be, but not at the level, and it costs Poisson counts what the
registered method gave them (1.4% to 1.8% where they had 0.4% to 0.6%). Intervals hold the truth
91% to 95% of the time (92% to 96% before). Successes are untouched (they keep one dispersion).
No marks were written after this look.

Looked at after it, on scratch streams (811, 812; 3000 questions per cell): three things in the
simulation that gives the test its p did not follow the procedure it stands for.

- A simulated world whose estimated dispersion was below 1 drew plain Poisson runs, while its
  predictions scattered by the estimate. Poisson counts give an estimate below 1 half the time.
  Now such a world's counts are binomial with the estimate's variance. Poisson counts, 3 runs:
  1.7% -> 1.2%.
- The false rejections came from samples whose dispersion at the furthest settings was estimated
  low (lowest fifth of the estimates: 6.2% rejected; highest fifth: 0.5%), and the estimate is
  low on average too (median 14.4 where the truth is 17.9: a setting's Pearson estimate divides
  by its own mean, which is high when its runs scatter high). Now each simulated world's
  dispersion is drawn from what the runs leave open: the estimate turned about what it comes
  out as in a world that has it. Growing counts, 3 runs: 2.3% -> 1.8%.
- 85% of the false rejections had the furthest setting above its prediction. Counts this
  scattered are skewed: fit runs that happen to lie low give both a low prediction and a low
  dispersion, and the simulation drew the prediction's error on its own. Now the law is fitted
  again in each simulated world, one step from the fitted constants. Growing counts, 3 runs:
  1.8% -> 1.6%; 5 runs: 2.0% -> 1.5%.

With the true dispersion given to the simulation in place of the estimate, the same stream gives
1.3%: about half of what is left is not knowing the dispersion, and the rest the simulation's
one-step fit.

**Second look** (salt 36, 1000 questions per cell, Kepler 4f4a92b, `results/growing-look2.md`),
constant / growing:

| Counts | 3 runs | 5 runs | 10 runs |
| --- | --- | --- | --- |
| Poisson | 0.8% / 1.0% | 0.5% / 1.1% | 0.2% / 0.3% |
| constant extra variation | 1.1% / 1.7% | 1.1% / 1.4% | 0.9% / 1.5% |
| variance growing with the square of the mean | 7.6% / 2.1% | 8.6% / 2.2% | 9.7% / 1.7% |

Over all 18 cells the true law fails 1.16% of the time at the 1% level. Growing counts are a
quarter of what they were and still twice the level; counts with one dispersion pay about half
a point for the second number that is estimated. At the 5% level 7.3% at worst; intervals hold
the truth 92% to 95% of the time. The wrong law (a straight line, off by a tenth at the furthest
setting) is rejected about as rarely by both ways for Poisson counts (1% to 16%); for growing
counts the constant way's 8% to 12% was its false rejections, not power. The marks for a
registered run were written after this look (`marks.toml` [tallies_growing]).

**Registered run: PASSED** (salt 37, 2000 questions per cell, Kepler 5f2cfd5 with a clean tree,
`results/growing-registered.md`), against `marks.toml` [tallies_growing]:

| Check | Value | Mark | |
| --- | --- | --- | --- |
| reject_1_cell_max | 0.0190 | <= 0.03 | pass |
| reject_1_mean | 0.0106 | 0.008 to 0.016 | pass |
| growing_reject_1_mean | 0.0147 | <= 0.025 | pass |
| growing_constant_over_tallies | 5.8068 | >= 3.0 | pass |
| one_dispersion_reject_1_mean | 0.0113 | <= 0.016 | pass |
| reject_5_cell_max | 0.0770 | <= 0.09 | pass |
| coverage_min | 0.9340 | >= 0.905 | pass |

A true law's held-out test at the 1% level, constant / growing, at 3, 5 and 10 runs: Poisson
counts 0.9%, 0.3%, 0.7% / 1.7%, 0.8%, 1.3%; counts with one dispersion 0.9%, 1.1%, 0.9% / 0.9%,
1.3%, 0.7%; counts whose variance grows with the square of the mean 7.0%, 7.5%, 11.0% / 1.9%,
1.1%, 1.3%. Each constant's 95% interval holds the truth at least 93.4% of the time in every
cell. Growing counts came out nearer the level than in the second look, which was of the same
method (1.5% on average against 2.0%); the two together put them at 1.6%, which is what to
expect.

What it costs: Poisson counts, which the one dispersion tested a little below the level (0.6%
on average), are tested a little above it (1.3%). What it does not buy: power in this design.
The wrong law, a straight line, is rejected 1% to 18% of the time for Poisson counts by either
way, and for growing counts less often than the true law is (0.2% to 1.1%): a line that
overshoots by a tenth sits better with counts that are skewed upward than the truth does. Three
runs of counts that scatter like these cannot tell the two laws apart.

## Scatter that changes with x (kepler.runs, varying=True): a look and a registered run, 2026-11-29: PASSED

The other limit: `kepler.runs` pooled one variance over every setting on the fit scale.
`scatter.py` draws data from a known law whose runs do not scatter alike at every setting, in
five situations at 3, 5 and 10 runs per setting (a control with the same scatter everywhere;
constant absolute noise on a rising and on a falling signal, fitted in log space; shot noise;
a constant percentage fitted on the linear scale), and scores the pooled way beside
`fit_runs(..., varying=True)`: a run's variance a power of its setting's mean, fitted to the
settings' own variance estimates, the law's constants unchanged, their covariance a sandwich,
the held-out test's p from simulating the whole procedure.

The method was tried first as a prototype outside the package on scratch streams (901 to 903),
in two forms: the constants from the count-weighted fit, or from a fit weighted by the fitted
variances. Both tested a true law at the level; the count-weighted one's intervals held the
truth more often (92% to 97% against 90% to 95%) and the other rejected a wrong law a little
more often (24% against 15% in the one situation where either had less than full power). The
count-weighted one went in.

**First look** (salt 41, 1000 questions per cell, Kepler 30d9501, `results/scatter-look.md`). A
true law failing its held-out test at the 1% level, pooled / varying:

| Scatter on the fit scale | 3 runs | 5 runs | 10 runs |
| --- | --- | --- | --- |
| the same everywhere (the control) | 1.4% / 1.3% | 1.1% / 1.2% | 0.7% / 0.7% |
| absolute noise, signal rising: shrinks toward the new settings | 0.0% / 0.9% | 0.0% / 0.6% | 0.0% / 1.6% |
| absolute noise, signal falling: grows toward them | 66.6% / 1.1% | 73.6% / 0.9% | 75.8% / 0.7% |
| shot noise: shrinks | 0.1% / 1.1% | 0.0% / 0.8% | 0.0% / 1.4% |
| a constant percentage on the linear scale: grows | 44.2% / 1.3% | 47.6% / 1.2% | 52.1% / 0.9% |

Varying over the 15 cells: 1.05% on average and 1.6% at worst at the 1% level, 4.9% and 6.3% at
the 5% level; each constant's 95% interval holds the truth 93.8% to 97.7% of the time (pooled:
down to 84.0%). In the control it costs nothing: the same false rejections and the same power
against the wrong law (1.7%, 1.3%, 2.3% against 1.5%, 1.2%, 3.3%). Where the pooled way never
let a true law fail, both ways reject the wrong law every time. The marks for a registered run
were written after this look (`marks.toml` [scatter]).

**Registered run: PASSED** (salt 42, 2000 questions per cell, Kepler 5545264 with a clean tree,
`results/scatter-registered.md`), against `marks.toml` [scatter]:

| Check | Value | Mark | |
| --- | --- | --- | --- |
| varying_reject_1_cell_max | 0.0176 | <= 0.02 | pass |
| varying_reject_1_mean | 0.0116 | 0.007 to 0.013 | pass |
| varying_reject_5_cell_max | 0.0673 | <= 0.075 | pass |
| varying_coverage_min | 0.9315 | >= 0.925 | pass |
| pooled_growing_reject_1_min | 0.6148 | >= 0.25 | pass |
| pooled_shrinking_reject_1_max | 0.0005 | <= 0.003 | pass |

A true law's held-out test at the 1% level, pooled / varying, at 3, 5 and 10 runs: the control
1.1% / 1.1% at each; absolute noise on a rising signal 0.1%, 0.0%, 0.1% / 1.2%, 1.3%, 1.1%; on a
falling signal 70%, 74%, 78% / 1.3%, 1.1%, 0.6%; shot noise 0.2%, 0.1%, 0.0% / 1.3%, 0.9%, 1.8%; a
constant percentage on the linear scale 43%, 51%, 52% / 1.3%, 1.1%, 1.3%. Each constant's 95%
interval holds the truth 93.1% to 96.0% of the time with varying, 84.5% to 94.4% pooled. In the
control the wrong law is rejected as often either way (1.1%, 1.7%, 3.1% against 1.1%, 1.8%,
3.4%).

Not in the marks, and measured: where the pooled way rejected a wrong law 47% to 73% of the time
(a constant percentage on the linear scale) varying rejects it 3% to 15% of the time. The pooled
figure is not power: it rejected the true law there 43% to 52% of the time. The honest test has
little power in that situation at these numbers of runs.

The run was made from a second checkout of the marks' commit, so that work could go on in the
first; the count run above was made the same way.

## Groups (kepler.groups): a look and a registered run, 2026-11-30: PASSED

`kepler.joint` fits one law across groups and compares which constants they share, with each
row's error given and taken as exact. `kepler.groups` makes the errors from repeated runs (one
variance pooled over every setting of every group, or "varying": a level for each group and a
power of the setting's mean) and tests a tie by the extra sum of squares. `groups.py` scores
both beside today's way (each setting's own standard error taken as exact, the likelihood ratio
against the chi-square) for three groups at 3, 5 and 10 runs per setting, in five situations:
an exponent the groups share with an amplitude each; one law for all; the shared exponent with
groups that scatter differently; a rate shared where the scatter follows the mean; and
exponents that differ, for power.

Before the look, on scratch streams (951 to 953, 150 to 300 questions per cell): today's way
rejected a true tie on the exponent 32% to 39% of the time at the 1% level with 3 runs. The
pattern `compare_sharing` picks was also looked at: between "one exponent, an amplitude each"
(true) and "one amplitude, an exponent each" (false), which have as many constants, BIC named
the false one about three times in ten whatever the errors, since a power law's amplitude at
x = 1 and its exponent trade off over x = 8 to 32. `sharing_verdict` was written for that: it
reports what the tests support (a rejected tie is a difference; an unrejected one is "not
distinguished") and names no pattern when the data allow several. "Exponent differs" was made
less noisy (scatter 0.2, from 0.35) so that the tie on it can be rejected at all.

**First look** (salt 51, 1000 questions per cell, Kepler 603ec60, `results/groups-look.md`). The
tie on a shared exponent rejected at the 1% level, today / pooled / varying:

| | 3 runs | 5 runs | 10 runs |
| --- | --- | --- | --- |
| shared exponent | 33.8% / 1.7% / 1.6% | 13.3% / 1.2% / 1.1% | 3.2% / 0.5% / 0.5% |
| all shared | 31.0% / 1.1% / 1.0% | 9.7% / 1.0% / 0.8% | 3.6% / 1.3% / 1.3% |
| groups scatter differently | 35.7% / 2.2% / 0.7% | 12.3% / 1.6% / 0.5% | 4.7% / 2.2% / 1.2% |
| scatter follows the mean | 35.7% / 9.3% / 1.0% | 13.1% / 6.6% / 0.7% | 4.1% / 8.3% / 1.2% |

Varying over those twelve cells: the tie rejected 0.97% of the time on average at the 1% level
(1.6% at worst) and 4.8% at the 5% level (6.2% at worst); the shared constant's 95% interval
holds the truth 94.1% to 96.8% of the time (today: 49% to 90%; pooled: 85% to 86% where the
scatter follows the mean); the held-out test of the true pattern's fit, over nine new settings
at once, rejects 0.98% of the time (1.3% at worst), where pooled rejects 2.1% to 3.2% when the
groups scatter differently and 98% to 99% when the scatter follows the mean.

The verdict claims a difference that is not there at most 1.7% of the time with varying, and
31% to 36% of the time today with 3 runs. In "shared exponent" it is right 2% to 11% of the
time and undecided 88% to 95%: with these data nobody can say whether it is the amplitude or
the exponent that differs, and it says so. Where the constants are far from x's range (the
rate in "scatter follows the mean") it is right 99% of the time.

Power, where the exponents differ: the tie rejected at the 1% level 22%, 45% and 86% of the
time with varying (pooled: 24%, 47%, 86%; today's 64%, 67% and 90% are bought with its false
rejections). The marks for a registered run were written after this look (`marks.toml`
[groups]).

**Registered run: PASSED** (salt 52, 2000 questions per cell, Kepler 18fd667 with a clean tree,
`results/groups-registered.md`), against `marks.toml` [groups]:

| Check | Value | Mark | |
| --- | --- | --- | --- |
| varying_tie_reject_1_cell_max | 0.0135 | <= 0.02 | pass |
| varying_tie_reject_1_mean | 0.0107 | 0.006 to 0.014 | pass |
| varying_tie_reject_5_cell_max | 0.0610 | <= 0.075 | pass |
| varying_coverage_min | 0.9454 | >= 0.925 | pass |
| varying_held_reject_1_cell_max | 0.0150 | <= 0.02 | pass |
| varying_held_reject_1_mean | 0.0107 | 0.006 to 0.014 | pass |
| varying_false_verdict_cell_max | 0.0150 | <= 0.03 | pass |
| pooled_plain_tie_reject_1_cell_max | 0.0145 | <= 0.025 | pass |
| pooled_plain_held_reject_1_cell_max | 0.0100 | <= 0.02 | pass |
| today_tie_reject_1_at_3_runs | 0.3389 | >= 0.15 | pass |
| pooled_follows_mean_held_reject_1 | 0.9897 | >= 0.5 | pass |
| pooled_follows_mean_tie_reject_1 | 0.0836 | >= 0.03 | pass |
| varying_power_at_10_runs | 0.8670 | >= 0.75 | pass |
| varying_power_below_pooled | 0.0185 | <= 0.05 | pass |

Over the twelve cells where the groups share the exponent, the tie rejected at the 1% level:
today 32% to 36% with 3 runs, 11% to 13% with 5 and 3.6% to 5.1% with 10; varying 0.6% to 1.35%
in every cell. The shared constant's 95% interval holds the truth 48% to 90% of the time today
and 94.5% to 96.0% with varying. The held-out test of the true pattern's fit rejects 0.7% to
1.5% of the time with varying. The verdict claims a difference that is not there 33% to 36% of
the time today with 3 runs, and 0.45% to 1.5% with varying.

Pooled is honest where its model holds (0.6% to 1.5%), a little hot where the groups scatter
differently (the tie 1.7% to 2.3%, the held-out test 2.5% to 3.3%), and wrong where the scatter
follows the mean (the tie 7.5% to 8.8%, the held-out test 98% to 99.5%, intervals at 84% to
86%).

Power, the tie that is false rejected at the 1% level with 3, 5 and 10 runs: varying 22%, 45%,
87%; pooled 24%, 46%, 88%.

What the verdict can and cannot say, measured: where a shared exponent comes with an amplitude
for each group it is right only 2% to 10% of the time and undecided 88% to 95%, because these
data do not tell an amplitude apart from an exponent, and it says so; where the constants are
well separated (a rate, with the amplitude at x = 0 close to the data) it is right 99% of the
time. The run was made from a second checkout of the marks' commit.

## Groups, the level compared inside the data (anchor): a look and a registered run, 2026-11-30: PASSED

The limit the registered run above measured: where the groups share an exponent and have an
amplitude each, the verdict was right 2% to 10% of the time and undecided 88% to 95%. A power
law's amplitude is its value at x = 1, far from data at x = 8 to 32, and out there it trades off
with the exponent, so that "one exponent, an amplitude each" cannot be told from "one
amplitude, an exponent each". `anchor="centre"` writes the law about the middle of the settings
(a (x / 16)^b), through whichever constant scales or shifts it, so that the constant is the
law's value there. No fit changes, nor the tie on the exponent; the tie on the first constant
now asks whether the groups are level with each other where they were measured. `groups.py`
scores it as a fourth way, "anchored", beside "varying" (the same without the anchor).

On a scratch stream first (954, 150 questions per cell): right 94% to 100% in "shared
exponent", false at most 3%.

**First look** (salt 53, 400 questions per cell, Kepler 31c2fa1, `results/groups-anchored-look.md`;
a first attempt at 1000 per cell was stopped after a minute and a half of computing, when four
other jobs on the machine left it an eighth of a core). The verdict names the true pattern,
varying / anchored, at 3, 5 and 10 runs:

| | 3 runs | 5 runs | 10 runs |
| --- | --- | --- | --- |
| shared exponent | 2% / 91% | 3% / 98% | 10% / 99% |
| all shared | 99% / 99% | 99% / 99% | 98% / 99% |
| groups scatter differently | 2% / 57% | 2% / 91% | 6% / 99% |
| scatter follows the mean | 98% / 99% | 99% / 99% | 99% / 99% |
| exponent differs (nothing shared) | 2% / 24% | 4% / 45% | 29% / 86% |

Anchored, it is undecided in at most 0.25% of the questions of any cell (unanchored: up to 95%),
and claims a difference that is not there at most 1.3% of the time. What is left when it is not
right is "hidden": with 3 runs the levels' difference, or the exponents', is often too small to
show, and it says "not distinguished". The tie on the exponent is rejected as before (0.8% on
average where it is true, 1.3% at worst), and tying everything where one law holds for all,
1.0% to 1.25%. The marks for a registered run were written after this look (`marks.toml`
[groups_anchored]).

**Registered run: PASSED** (salt 54, 1000 questions per cell, Kepler e142659 with a clean tree,
`results/groups-anchored-registered.md`), against `marks.toml` [groups_anchored]:

| Check | Value | Mark | |
| --- | --- | --- | --- |
| false_verdict_cell_max | 0.0170 | <= 0.03 | pass |
| undecided_cell_max | 0.0050 | <= 0.02 | pass |
| right_mean | 0.9400 | >= 0.85 | pass |
| right_with_5_or_more_runs_min | 0.9200 | >= 0.8 | pass |
| gain_over_unanchored | 0.8453 | >= 0.5 | pass |
| tie_reject_1_cell_max | 0.0170 | <= 0.025 | pass |
| all_ties_reject_1_max | 0.0090 | <= 0.025 | pass |
| right_where_exponents_differ_at_10_runs | 0.8620 | >= 0.7 | pass |

Where the groups share an exponent and have an amplitude each, the verdict names that, at 3, 5
and 10 runs, 90%, 98% and 99% of the time (unanchored 2%, 4%, 10%), and with groups that
scatter differently 56%, 92% and 99% (3%, 2%, 6%). It is undecided in at most 0.5% of the
questions of any cell. What it gets wrong it gets wrong by saying too little: with 3 runs the
levels' difference is often not shown, and the groups are then "not distinguished".

## Medians (summary="median"): two looks and a registered run, 2026-12-01: PASSED

`summarise(..., summary="median")` makes each setting's value its runs' median, with its own
error from its runs by Maritz and Jarrett. `medians.py` scores it beside the means (with a
variance that follows the mean) in four situations: normal scatter on the log scale; skewed
scatter (a Gumbel, the shape of a settling time) on the linear scale; one run in twenty going
three times too large; and the skewed law in whole numbers, at 10, 20, 40 and 100 runs per
setting.

**First look** (salt 61, 1000 questions per cell, Kepler 886c9dd, `results/medians-look.md`),
with each median's error taken as known. The medians ran hot, and hotter with more runs: a true
law failed its held-out test at the 1% level 0.3% to 1.0% of the time with 10 runs, 1.2% to
1.9% with 20 and 40, and 1.4% to 2.2% with 100; the constants' intervals held the truth
together 91.5% to 95% of the time. Looked at after it (4,000 samples a size): the Maritz-Jarrett
error is noisy, its relative spread 33% at 10 runs, 22% at 100 and still 16% at 400, and runs
high with few runs (by 26% at 10, 15% at 20, 5% at 100). With few runs the high bias hid the
noise; with many it did not.

Two changes. The errors are pooled over the settings as a mean's scatter is: n times a median's
variance is a variance estimate of one run's worth, worth 1 / (2 r^2) degrees of freedom for
its relative spread r (11 at 100 runs), and the variance that follows the setting's mean is
fitted to them; the constants are the count-weighted fit's and the tests come from simulating
the procedure. And the error's bias at few runs is divided out (1 + 2.4 / n). On scratch
streams after both (995, 996; 300 a cell): 0% to 1.0% at the 1% level, intervals 94% to 97%.

**Second look** (salt 63, 1000 questions per cell, Kepler 4a18552, `results/medians-look2.md`),
of the pooled errors. A true law fails its held-out test at the 1% level 0.1% to 0.9% of the
time (0.44% on average) and at the 5% level 1.9% to 4.6%; the constants' intervals hold the
truth together 94.1% to 96.7% of the time. So the medians' tests are now honest and a little
cold. What the median buys and costs against the mean (which, with a variance that follows the
mean, was honest in every cell, the far runs included): with one run in twenty going far it
rejects the wrong law more often at 20 runs and up (90% against 82% at 100); with normal
scatter less often (32% against 67% at 100), as a median's lesser efficiency predicts. The
marks for a registered run were written after this look (`marks.toml` [medians]).

**Registered run: PASSED** (salt 64, 1000 questions per cell, Kepler 75fe1be with a clean tree,
`results/medians-registered.md`), against `marks.toml` [medians]:

| Check | Value | Mark | |
| --- | --- | --- | --- |
| median_reject_1_cell_max | 0.0080 | <= 0.015 | pass |
| median_reject_1_mean | 0.0049 | 0.002 to 0.012 | pass |
| median_reject_5_cell_max | 0.0470 | <= 0.065 | pass |
| median_coverage_min | 0.9440 | >= 0.93 | pass |
| median_far_runs_power_at_100 | 0.8890 | >= 0.8 | pass |

On medians a true law fails its held-out test at the 1% level 0% to 0.8% of the time, at the 5%
level 2.2% to 4.7%, from 10 runs a setting up, and the constants' intervals hold the truth
together 94.4% to 96.5% of the time. Against the means: with one run in twenty going far the
median rejects the wrong law more often (89% against 82% at 100 runs); with normal scatter less
often (29% against 68%). The run was made from a second checkout of the marks' commit.

## Where a law is scored when the scatter varies: two looks and a registered run, 2026-12-24 and 25: PASSED

Found from research-loop on 2026-12-24. An early version of its `lab go`, which scored laws as
Kepler did, was asked about a straight line whose runs all have the same error (3x plus noise of 1,
2 to 50, in log space), and in 6 of 18 questions it ruled the line out for a law with one constant
more.

With `varying=True` a law's constants are weighted by the numbers of runs and its score by each
setting's own variance ("Scatter that changes with x", above, says why). So a law was scored at
constants that are not the best it can do by that score. Where the variances differ a lot the
constants follow the noisy settings, the law misses the quiet ones by more than their small errors
allow, and a law with one constant more, which can follow both, came out far ahead. It needs no
uneven runs, and more runs do not cure it. Fits to medians and grouped fits with `scatter="varying"`
had the same fault.

**Tried first and not taken: other constants.** Weighting the constants themselves by the variances
(the form set aside in November) mended the score, and three independent reviews of it, with some
40 scripts of their own, found what it cost:

- A setting's own mean sets its own weight, so where the scatter is a large share of the value the
  curve is pulled low, and the pull does not shrink as settings are added. With 30% scatter on the
  linear scale a line's slope was inside its 95% interval 89.8% of the time (94.1% weighted by the
  runs), and a law that is a constant, with 20% scatter in log space, 88.8% (96.4%).
- Where no power of the mean describes the scatter the fit fell back on the numbers of runs, and the
  score had the fault again (15% to 19% in the worst cases).
- A fit that starts from given constants is not screened for cancelling terms, so laws that had been
  refused were eligible; a law without a starting guess raised an error; and the outcome could
  depend on the order of the rows.

What it would gain is in the constants. For a line with the same error everywhere, fitted in log
space, the slope's mean square error would be about a tenth of the present one and the other
constant's four tenths; for such an exponential, six tenths. That is still to be had, with weights
taken at the law's own fitted values, which held the truth 95% of the time in the reviewers' trial.

**What changed: the place of the score.** The sum of squares, BIC and AICc are taken at the
constants that make that sum least, found from the reported ones. By that change alone (2b68584) the
reported constants, their errors, the held-out test, lack of fit and the tests of ties are what they
were to the last bit, on 1,200 fits of eight laws to 150 random data sets and 320 grouped fits, and
on 583 more by a reviewer. (The mend of the errors, below, moves those in their last digits, and by
more where a law's constants are barely determined.) So the registered runs above on held-out tests,
intervals and ties still say what they said. What can move is what BIC chooses: the pattern named by
`compare_sharing_runs(..., scatter="varying")`, and with it a verdict that rests on BIC, so
`groups.py` was run again (below).

A law that owes its score to terms that cancel, or to a fit that did not converge, is refused like
any other such law: that is, when no sound constants score within a point of it. In 1,440 fits of
true laws with three constants it never happened; it does for a true law whose terms nearly cancel,
as in any near-logarithm, and those were refused now and again before (the last table). Grouped fits
are not looked at for cancelling terms, before or now.

Lack of fit was moved to the same constants at first, and put back: it held its level there too, and
saw a wrong law no more often (a straight line against a power law, the same error everywhere and 15%
scatter, 3 and 5 runs a setting: 40%, 87%, 14%, 50% of the time, against 65%, 93%, 15%, 58% at the
reported constants; 200 questions each).

**Two looks**, 200 questions per cell: salt 71 (Kepler 3dbd6dc, `results/scoring-look.md`), and after
a second review salt 73 (c9adac0, `results/scoring-look2.md`), which has the new situations. How often
the true law is ten BIC points behind one that contains it, scored at the reported constants / at
its best (the second look; the first says the same):

| Situation | 3 runs each | 5 each | 60 at the two noisiest | 60 at the two quietest |
| --- | --- | --- | --- | --- |
| line, same error everywhere, log space | 16.0% / 1.5% | 15.0% / 0.0% | 20.0% / 0.0% | 2.0% / 0.5% |
| the same, by medians (12 each) | | 14.0% / 0.0% | 13.0% / 0.0% | 8.0% / 0.0% |
| three such lines, grouped | | 21.5% / 0.0% | 23.5% / 0.0% | 2.0% / 0.0% |
| exponential, same error everywhere, log space | 4.5% / 3.0% | 2.0% / 1.0% | 2.0% / 0.0% | 1.0% / 0.5% |
| power law, shot noise | 4.0% / 1.0% | 0.5% / 0.0% | 1.0% / 0.0% | 1.5% / 0.5% |
| line, 15% scatter, linear scale | 7.0% / 2.5% | 8.5% / 0.0% | 5.5% / 0.5% | 1.5% / 0.0% |
| line, 30% scatter, linear scale | 6.5% / 0.0% | 4.5% / 0.0% | 6.0% / 0.5% | 3.5% / 1.0% |
| whole numbers | 6.5% / 0.5% | 12.0% / 0.0% | 10.0% / 1.0% | 1.5% / 0.0% |
| a constant, against a line | 2.5% / 2.0% | 0.5% / 0.5% | 0.5% / 0.5% | 0.0% / 0.0% |
| power law, runs all alike (the control) | 1.5% / 0.0% | 0.0% / 0.0% | 1.0% / 0.5% | 0.0% / 0.0% |

**What it costs.** Ten points are harder to come by.

- A wrong law of the same size as the true one is ruled out in 75% of questions, averaged over the
  cells, against 81%; with 30% scatter and 5 runs in 10% against 48.5%. That was not power that has
  been lost: there the wrong law ruled out the *true* one in 5.5% of questions, and now in 0.5%. At
  equal rates of wrong rulings the new score sees more, in all but shot noise, where the two are
  level (a reviewer's simulation, 15 cells of 10,000 data sets for each truth).
- Where the law with a constant more is the true one, 10 + 6 x^0.6 against a line, it is found less
  often: with 15% scatter in 38.5% of questions at 5 runs (65.5% before) and 75% with 60 at either end
  (86.5% and 91.5%); with 30% scatter in 1% to 9% (6.5% to 33.5%). Most of that was overconfidence
  too, but at 30% scatter a part was real: with each score's margin set so that a true line is ruled
  out 1% of the time, the old one found a law of this kind in 18% of questions at 3 runs and 42% at 5,
  the new one in 12% and 40% (with 15% scatter it is the other way round, 76% against 82% and 97%
  against 99%; a reviewer's simulation).
- Fitting with varying scatter takes about twice as long: each law is fitted twice.

**What is left.**

- With few runs ten points are worth less than they say, because the score takes the variances as
  known: a likelihood 150 times as large if they were, but in the reviewer's simulation 38 right
  rulings to one wrong at 3 runs a setting, 63 to 1 at 5 and 104 to 1 at 20 (before: 6 to 1 at 3 runs,
  and 5 to 1 at 5 and at 20). A true law is ruled out by one that contains it about 1% of the time
  with 3 runs. Profiling the variances' common level out, (nu + K) ln(nu + S) for the sum S, would halve
  that at no new fit, and is the next step to look at.
- The curve reported is not the one scored, and where the variances differ a lot the two can lie far
  apart: for a line with the same error everywhere, in log space, ten points or more in a third of
  questions. `dispersion_design["rss_reported"]` says how far.
- Where no power of the mean describes the scatter, wrong variances give wrong scores wherever they
  are taken: up to 23% (32% before) with most runs in the middle where the scatter is least.

The marks for a registered run were written after the second look (`marks.toml` [scoring]).

**Registered run: PASSED** (salt 72, 1000 questions per cell, Kepler b3f5632 with a clean tree,
`results/scoring-registered.md`), against `marks.toml` [scoring]:

| Check | Value | Mark | |
| --- | --- | --- | --- |
| ruled_out_cell_max | 0.0150 | <= 0.03 | pass |
| ruled_out_mean | 0.0029 | <= 0.006 | pass |
| by_wrong_cell_max | 0.0030 | <= 0.02 | pass |
| by_wrong_mean | 0.0004 | <= 0.003 | pass |
| wrong_out_mean | 0.7537 | >= 0.70 | pass |
| wrong_out_line_15 | 0.8180 | >= 0.72 | pass |
| bent_15_found | 0.3950 | >= 0.28 | pass |
| reported_line_min | 0.1563 | >= 0.12 | pass |
| reported_medians_min | 0.1315 | >= 0.07 | pass |
| reported_groups_min | 0.2425 | >= 0.15 | pass |
| others_ruled_out_more | 0.0100 | <= 0.03 | pass |
| newly_refused_max | 0.0000 | <= 0.005 | pass |

A true law was ten BIC points behind one that contains it in 0.29% of questions, averaged over the 38
cells where the scatter is a power of the mean, and in 1.5% at worst (a constant, 3 runs a setting);
at the reported constants in 6.0%, and in 26.9% at worst (three groups, most runs at the noisy end).
By a wrong law of its own size it was ruled out in 0.04% (0.9% before). It ruled that wrong law out in
75% (81% before), and a law with one constant more was found, where it was the true one, in 40% of
questions with 15% scatter and 5 runs (64% before).

**Grouped comparisons again: PASSED** (`groups.py --methods varying,anchored`, salt 55, 1000 questions
per cell, Kepler b3f5632, `results/groups-scored-registered.md`), against the marks of 2026-11-30
(`marks.toml` [groups_anchored]), all eight, with figures close to those of that run (salt 54): the
verdict names the true pattern in 94.3% of questions (94.0% then), is undecided in 0.5% at worst
(0.5%), and claims a difference that is not there in 1.8% at worst (1.7%). Where the exponents differ it
says so with 10 runs in 86.5% (86.2%).

### Faults found on the way

Two are mended:

- **Errors of constants of very different sizes.** The errors that come from runs invert the law's
  gradient squared, and with an amplitude of 3e-8 or less beside an exponent, or of 1e9 (1e6 on the
  linear scale), the inverse dropped the smaller direction. The exponent's error came out as 1e-17 or
  a tenth of itself, unflagged, and a true power law (a x^1.5, noise of 2% to 13% of the value, 7
  settings of 5 runs) failed its held-out test at the 1% level in 42 to 51 of 60 cases; now in 0 or 1.
- **Runs that repeat exactly.** Three runs of 0.1 have a mean of 0.10000000000000002, and the
  difference was taken for scatter: on the linear scale an exactly right law failed lack of fit and
  its held-out test at p below 1e-8. Runs within 64 units in the last place of each other (a part in
  1e14) now have no scatter. A first limit of a part in 1e12 took a frequency read to 3e-13 for exact
  and rejected a true line in 29 of 60 cases; a limit of 4 units rejected one whose runs differed only
  in the order of a sum.

None of the registered runs above on single laws is touched: `scatter.py` and `medians.py` give the
same numbers with the published code and this branch, in all 31 cells (salt 4100, 60 questions
each).

One is not: **a fit in large or small units may stop early.** Kepler's refinement takes slopes by
differences over a step that is fixed for constants below 1, and stops when the gradient is below a
fixed size. From about 1e9 up a straight line in log space comes back at its starting guess, marked
as a success: of 40 true lines the slope's 95% interval held 27 at 1e10, against 39 in the unit 1.
The score of a fit with varying scatter is right there now, and its reported constants are not. On
the real data above, the shifted power law of Jupiter's irregular moons does not converge with
distances in kilometres and is refused; in units of 10 million km it converges and stands 66 BIC
points ahead of the plain power law, as it does in a fit made without Kepler. A mend was tried
(finishing such fits with exact slopes, and judging with the gradient's columns at one size whether
constants can be told apart) and taken out: a third review found it accepting laws that are rightly
refused, relaxation laws over calendar years 38 times in 280 random data sets among them. It needs
one rule for every unit, and every run above made again. Until then, give Kepler x and y in units that
keep the constants between about 1e-6 and 1e6. (Both have been done: see the next section.)

## One rule for every unit: a look, a registered run and three reviews, 2026-12-25 to 27: 7 of 8 marks

The last section ended with a fault left open: a fit in large or small units may stop early. It turned
out to be one of many of its kind. Kepler was read line by line for bare numbers, and the same
measurements were told in many units, x and y times anything from 1e-19 to 1e19. More than sixty places
gave another answer in another unit. The ones that mattered most, each seen on data:

- the refinement of every equation stopped when a gradient that carries the unit of y was below a fixed
  size, took slopes by differences over a step that is fixed for constants below 1, and judged whether
  constants can be told apart from columns of very different sizes;
- starting guesses: exponents, rates and time constants tried at fixed values, and floors of 1e-9 and
  1e-12 under amplitudes, times and variances;
- groups: whether two power laws share an amplitude was asked at x = 1, wherever the unit puts that, and
  a group with larger numbers than the others spoilt the variances of all of them (at a ratio of 1e4 a
  true law failed its held-out test at the 1% level in 32 of 60 cases, and a wrong one passed in 23);
- printed equations rounded to six figures, with calendar years as x: the curve that was printed was not
  the one that was fitted.

**What was done.**

- One solver for all of it (`kepler/solve.py`): exact slopes, residuals and constants in the data's own
  sizes, and three questions without units: has it converged, can the constants be told apart, does an
  error reach further than the curve it speaks of. Laws are written about where the data show them while
  they are fitted.
- Every start is followed a little way and the best taken to its end. A law of one's own, which comes with
  one start, and an equation typed with its numbers are also looked for from a few places beside it, and a
  constant that is a place or a scale in x from places across the settings. An end that fits far better is
  taken, whatever is known of the constants there.
- A curve at its limit is accepted, such as a step between two settings or a decay that is over before the
  second one. How far its constants may be off cannot be told from slopes there. Each is moved away from its
  value, the others following, for as long as the curve passes the settings as well as the best one does (1.9
  errors over all of them). The errors and the bands take in every curve on the way, and between two settings
  where those curves part by more than three errors the fit says that the data do not tell how it goes
  (`Fit.gaps`). The same is done where one setting has just caught the edge of a step: a best fit exists then,
  and the errors by its slopes are far too small. `as_good_at` tells those curves at any setting, and the band
  beyond the last one goes by them too.
- `rank` says so when a law that it refused fits better than its winner. Settings are one setting when they
  agree to twelve figures.

**The look** (`units.py`, salt 81, 6 questions per cell, Kepler 9514f31, `results/units-look.md`). 36
cells: nine true laws, two kinds of scatter, runs and single readings. In 1,944 readings the same law was
first in all ten units, the same laws were refused, and no curve moved by a thousandth of its standard
error. The published version, asked the same questions (`results/units-before.md`), put another law first
in 38.6% of the readings in another unit, refused a law in one unit and not in the first in 34.3%, and
refused the true law in 33.9%.

**Registered run** (salt 82, 20 questions per cell, Kepler b529e36, marks `[units]` committed before it,
`results/units-registered.md`): **7 of 8 marks passed, one missed.** In 6,480 readings no other law came
first in another unit, no curve, band or chance moved, and a law was refused in one unit and not in the
first in 0.01% of 58,320 fits. The true law was refused in 0.14% (one question of 720, the same in all ten
units).

*The miss:* nonsense was accepted in 2 of 100 questions, where the mark allowed 1. In both, a law was called
sound with a constant whose error is 125 and 128 times the constant itself (an algebraic decay that imitates
an exponential one, and a logistic whose top the data do not reach); the benchmark draws its line at 100. Both
are judged the same in all ten units, and the error that is printed beside the constant says how little is
known of it. The mark had been set from a look at 30 questions with none accepted, too few to tell 0 from 2 in
100. The line in the code was not moved afterwards: a registered miss stays one.

**The other registered benchmarks again**, with new streams and the code of the run (b529e36), against the
marks that stood. All marks passed in calibration (salt 3), scatter (44), robust fits (16), tallies (38 and
39), medians (65), scoring (74, all 12), groups (56, all 14; 57, all 8) and on NIST's problems. One was missed,
the one that was missed in November too: errors in x (salt 23) bias the slope of a line by 0.59% where sigma_x
is 0.6, and the mark allows 0.5% (it was 0.57%). That is the method's own approximation and no matter of units.

**Three reviews.** Each time reviewers with no part in the work looked for faults by running it, and a sceptic
tried to refute what they found.

- *Before the run* (four reviewers): 37 faults, most of them new. The first version refused a step between two
  settings in 10 to 26 of 40 cases (the published version in 2 to 14), fast decays in 6 to 16 (0 to 11) and
  exact swings in 97 of 100, and called the wrong law that was left certain. Counts at the edge of zero got
  intervals that never held the truth.
- *After the run* (three reviewers, twice): 31 and 26 findings, all but one confirmed. Most were about curves at
  their limit: errors that the slopes gave and that did not hold beside a jump, in single fits, runs, groups
  and ties; a jump of one group that hid what another one left open; laws of one's own that stopped at the
  wrong place more often than with the published version.
- *Once more* (three reviewers): 13 findings, all confirmed. Bands of counts and successes beside a jump had no
  width, or no end; a joint fit knew the curve of a group that has fewer settings than constants of its own; a
  joint fit of runs that had been refused still gave small errors and was tested.

All are mended but those named at the end. The published version has many of them too, since it either refuses a
curve at its limit or gives it the errors of its slopes.

**Then research-loop was fitted with it,** and four more came up, in laws of one's own above all. They are mended
in the code of today, each with its tests:

- *The same step told twice.* A step with its levels exchanged and a steepness below nothing is the same curve,
  and the walk from the one passed to the other: the data seemed not to tell the levels (in 12 of 120 random sets, now in 1).
- *A better end put aside.* From one start a step beside a slope ended as a gentle step elsewhere in 33 of 120
  random sets (in 41 with five runs at each setting), with up to a thousand times the sum of squares, and one
  whose place is written as a scale, `c + a/(1 + (m/x)**k)`, in 5 of 120 (3). The right end had been seen, and was
  left for saying nothing of the steepness, or its place had not been looked at (now none of these 480, but one).
- *Beyond the last setting.* A power so steep that all of its rise lies between the last two settings has an
  amplitude at x = 1 that no computer number holds. The curves that say that it may be steeper still were left out
  for that, and a true law was up to a hundred errors off a little further on.
- *A decay that may bend either way.* Two pairs of settings, or three settings of which two are nearly one, allow a
  decay, a straight line and a rise that is over early. The walk ended at the line, and a small group's true law
  failed its held-out test. It now goes on by way of the line.

**What the code of today gives** (Kepler 87d18e5), on questions that no mark was set on. The code was changed
after the registered run (a0612fb, then the reviews and what is told above), so that run speaks for b529e36 alone.

| | published | registered run | now |
| --- | --- | --- | --- |
| NIST's 27 problems from the far starts: not solved | 0 | 1 | 0 |
| one constant of the start 100 to 1,000,000 times wrong, 480 fits: best fit found and sound | 216 | 281 | 480 |
| five laws with two rates or a step, 1,000 far starts: best sum found | 742 | 778 | 956 |
| the same: another end called sound | 13 | 58 | 33 |
| true steps and decays at their limit, single, in runs and in groups, 600 fits: refused | 224 | 92 | 0 |
| a step as a law of one's own, one start, 1,893 fits: best sum found and sound | 1,433 | | 1,839 |
| the same: another end called sound | 36 | | 2 |
| seven other shapes as laws of one's own, 1,680 fits: best sum found and sound | 1,521 | | 1,665 |
| the same: another end called sound | 108 | | 9 |
| typed equations with rough numbers, 1,600 fits: best sum found and sound | 1,446 | | 1,564 |
| the same: another end called sound | 73 | | 26 |

*In ordinary units* (4,840 fits of 440 random data sets, eleven laws each) no fit that both versions call sound
ends with a larger sum of squares than the published one, and 54 end with a smaller one. 254 that were refused
are sound. 196 that were sound are refused: in 192 of them an error was larger than the constant it belongs to,
in half of them more than ten thousand times. It takes two thirds longer (211 s against 126 s), since every
start is followed and what is as good is walked along; exact data take a sixth of the time (97 s against 578 s
for 1,100 fits). The four mends told above add a twentieth to the time of a fit. NIST's 27 problems: every constant
right to 10.3 digits from both starts, where the least was 6.4 from the near one.

*Errors at a limit.* Steps of half a spacing to two spacings, 308 random sets: the 95% bands hold the true curve
in 94% of places at the settings, 95% between and 94% beyond them (published 85%, 83% and 85%). Of twelve other
kinds of law, as many sets each, they hold it in 89% to 96% (published 86% to 97%). Held-out tests of true
steps at their limit, 200 sets of pooled runs, fall below 1% in 1.5% and below 5% in 3.0%; the published version
refuses 81 of them, and of the other 119 a true step fails in 21% and 25%.

*Counts and successes beside a jump*, 120 sets of each kind: the 95% bands miss the true rate at 4.8% of the
settings for counts, 8.6% for successes and 5.9% for successes with a top of their own (published 6.2%, 5.2% and
5.4%, with 2, 18 and 24 of 120 sets refused). A true law's held-out test falls below 1% in none of 317 sets of
successes and in 1.6% of 320 of counts. The published test stops with an error in 73 of 391 such cases.

*The questions of the registered run asked again* (the same salt, so the same data): another law came first in
another unit in none of the 6,480 readings, and seven of the eight marks pass again. A law was refused in one
unit and not in the first in 24 of 58,320 fits (0.04%, where the mark allows 0.2% and the registered run had
0.01%). In all 24 the truth is a level, which cannot settle the constants of the law that was asked: a shifted
power law, and once a relaxation. Such a law's curve moved in 4 readings, by at most 0.02 of its standard error,
its band by at most 2.8%, and a chance in 2, by 0.002. The true law was refused in the same one question of 720.
The mark that fails is the one that failed before: nonsense is accepted in 8.0% of 1,000 readings, where 1% is
allowed and the registered run had 2.0%. All of the increase is one kind, a relaxation asked of 21 calendar
years in which nothing happens. The registered version was stuck at its start there and refused the fit; this
one finds the least-squares curve, which follows the scatter, and only the size of the errors beside its
constants shows that nothing is known of them.

*The look's questions* (salt 81) asked again, 1,944 readings: no other law came first, no curve, band or
chance moved, and the true law was never refused. In 2 of 17,496 fits a shifted power law asked of a level
was accepted in one unit and refused in the other nine (none in the look). Nonsense was accepted in 5.7% of
300 readings (none in the look), all of it the relaxation over calendar years that is told of above, and in
3 of them it was judged otherwise than in the first unit.

*The other registered benchmarks*, a tenth of the size and on the same streams as the code of the registered
run: of 5,956 numbers 5,947 are the same to the last digit, seven agree to nine digits, and two, in the tallies
that grow, differ by one data set of 200. On NIST's problems and the real data the same law comes first
everywhere, and MGH17 is now solved from its far start.

*Relaxations over calendar years.* A mend was taken out in the last section because it accepted them 38 times in
280 random data sets, where the published version refuses all, the 70 true relaxations among them. This one
accepts 155 of the 280 (70 each of a level, a line, growth to a limit and a random walk). In 75 of the 155 an
error is more than a hundred times its constant: the amplitude belongs to the year 0, and is known that badly.
Beside a constant and a line the relaxation comes first in 30 of the 70 sets that are one and in 7 of the random
walks, and in none of the levels and lines. With x counted from the first year it is accepted in 265 of 280.

**What is left**, known and not mended:

- *A step whose edge one setting has just caught, under noise of a tenth of its height or more.* Where the fit
  tells no gap, the steepness has an error more than three times too small in 17 of 24 such fits, and its
  interval holds the true one in 65% of them. The bands hold (95%).
- *Fits that ran off.* 1 or 2 of 80 finite-size laws of successes are called sound with a constant of 5e44, give
  or take 2e60.
- *Far starts.* The best curve is missed and another one called sound in 33 of 1,000 hard questions (13 in the
  published version, which refuses 292); four of the 33 are laws at their limit.
- *Groups with exactly as many settings as constants of their own,* two of them nearly the same: a constant is
  more than five errors off in 3 of 27, and new runs of the true law fall below 0.1% in 2 (the published version
  refuses 23 of 30).
- *Beyond the last setting of a very steep power* the true curve is more than 2.58 errors off in 1 to 4 of 100
  (1 would be chance): the curves that are taken for as good end at 1.9 errors.
- *A steep power with a level under it, with x near 1e-6 or 1e6:* refused in 12 and 18 of 36 fits, none of them
  with x near 1. The amplitude belongs to x = 1, and no computer number holds it; the message says to give x in
  another unit.
- *Counts on steps one and a half to three spacings wide:* a true law falls below 1% in 1.9% to 3.0% of
  held-out tests (published 3.3%).
- *Finite-size laws of successes:* the errors of the constants may be three times too small, though the bands
  hold.
- *A Hill law typed as (k/x)^n on a level:* the verdict differs with the unit in about 1 of 40 to 120 sets. A
  joint fit of steps can, rarely, converge in one unit and stop in another, where it is refused.
- *Curves that several constants make steep, in more than one variable:* refused nearly always, as before.
- *A constant that a fit did not finish with, or that the data do not reach,* is refused in every unit, where
  before it was sometimes let through in one of them.
