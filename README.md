# Kepler

Kepler finds closed-form laws in numerical data. It has two halves:

- **The `kepler` library** (`src/kepler`) is the classical half. It fits a law's constants
  with error bars, ranks rival laws, predicts with a confidence band, and says before an
  experiment whether the design can decide between them. It also finds exact laws in integer
  data, conserved quantities, and known numbers among fitted constants. It needs numpy, scipy
  and sympy only.
- **Galileo Trainer** (`galileo_minimal/`) trains transformer models that propose formulas from
  data, and an MCP server through which a language model can propose an equation and have
  `kepler` fit it.

**Findings so far.** Used by lattice-lab ([polylabs-research.net](https://polylabs-research.net)) on
LatticeLife's cellular automata, the library has found several things. Each was tested by
predictions registered before the runs:
- exact period laws for parity rules on three lattices, several of them since proved;
- period laws for 42 linear rules, 38 never studied, confirmed blind at thousands of new sizes;
- a logarithmic settling-time law with universal fluctuations;
- a conserved parity.

See [What it has found](#what-it-has-found).

## The `kepler` library

```bash
pip install -e .              # the library
pip install -e ".[models]"    # + torch, for galileo_minimal/train.py and friends
pip install -e ".[mcp]"       # + mcp, for galileo_minimal/mcp_server.py
pytest                        # the library's tests (tests/); galileo_minimal has its own
```

### Fit, rank, predict

```python
from kepler import fit, rank, predict, LAWS

# Constants with standard errors; sigma weights each point, space="log" fits log y.
fits = [fit(name, L, T, sigma=T_err) for name in ("logarithmic", "power", "exponential")]
ranking = rank(fits)                      # BIC, 6-point Occam window, eligibility reasons
best = ranking.best.fit                   # None when no law fits: that is an answer too
best.params, best.stderr                  # e.g. (27.2, 0.350), (0.98, 0.013)
T_hat, low, high = predict(best, [48, 64, 128])   # 95% band from the covariance
```

- `fit(skeleton, x, y, sigma=None, space="linear")` takes a law name from `kepler.LAWS`
  (constant, logarithmic, linear, power, exponential, exponential_area, logistic,
  shifted_power, and the probability laws below), a `Law`, or an equation whose Float literals
  are the constants (`"20.0*x**0.5"`). A zero literal is refused: SymPy drops `0.0 + x` to `x`.
  An equation, or a `Law` that comes with one start only, is followed from its own numbers, a few
  beside them, and places across the settings for a constant that is a place or a scale in x. Write
  numbers that suit the data all the same; a law asked for by name finds its own.
- `rank(fits, n, occam_window=6.0, min_r2=0.5)` is the rule `GalileoTools.discover_best` uses,
  now shared code. It refuses to compare fits of different data, weights or spaces.
- `predict(fit, x, level=0.95)` returns the curve and its confidence band. A held-out
  measurement's own error is the caller's to add. `predict_covariance(fit, x)` gives the full
  covariance of predictions at several x (correlated through the shared constants), for a joint
  test of held-out points.
- The MCP server gains `fit_skeleton`: a language model proposes an equation and gets its
  constants fitted. `verify_equation` never refits.

### Units, and constants that the data do not reach

The same measurements in metres and in nanometres get the same answer: the same law first, the same
curve, bands and p, and constants that differ by the change of unit alone (`benchmark/units.py`: ten
units, x times anything from 1e-15 to 1e15 and y from 1e-19 to 1e19). Give x and y in whatever unit they
come in. Where x is counted from is another matter: a decay's amplitude belongs to x = 0, and with
calendar years as x and a time constant of two years no computer number holds it. Such a fit fails, and
says to give x from nearer the data.

What a fit says of its own constants does not depend on the unit either (`kepler.solve`):

- `f.ill_conditioned` is set, and `rank` does not let the law win, when the fit has not converged, when
  the data cannot tell its constants apart ("constants not identifiable from these data"), or when a
  constant's error is so large that the curve's slope says nothing at that distance.
- A curve at its limit is not refused for that. A step sharper than the settings are apart fits the
  better the sharper it is, for ever, and a decay that is over before the second setting the faster.
  The curve and the other constants are settled all the same. The message says which constants the data
  only bound, and between which settings they do not say how the curve goes ("the data only bound k, x0:
  the curve is at its limit there; the data do not say how it goes between 4 and 5"). Their errors are as wide
  as the data leave them: that of a step's place up to about the distance between two settings, that of its
  steepness far larger than the steepness itself. The confidence band has no end between those settings
  (`f.gaps`), and new runs there are left out of the held-out test, which says so. This is looked for in
  laws of one variable. With several, such a fit is nearly always refused, and the message says that its
  constants cannot be told apart.
- How far such a constant may be off is found by going there. It is moved away from its value, the others
  following, for as long as the curve passes the settings as well as the best one does, and the errors and
  the band, beyond the last setting too, take in every curve on the way (`kepler.fitting.as_good_at(f, x)`
  tells them at any x). That is also done where one setting has just caught the edge of a
  step, if the curves on the way part by more than three errors between two settings or never end: there is a
  best fit then, but the slopes at it give errors that are far too small. Where the noise is a tenth of the
  step or more they often part by less. The errors are then those of the slopes at the best fit, and the step
  may be far sharper than the error of its steepness says.
- When a law that was refused fits better than the winner by more than the Occam window, `rank` says so
  in its note, and `confident` is False.

### Repeated runs: error bars from the runs themselves

An experiment run several times at each setting can hand Kepler the runs and let it make the
error bars (`kepler.runs`). The scatter of the runs about their own setting's mean is pooled
over the settings, with its degrees of freedom kept, so the tests use Student's t and F
instead of the normal and chi-square, which matters when there are few runs.

```python
import kepler

runs = kepler.summarise(x, y, space="log")   # one row per run; rows grouped by setting
f = kepler.fit_runs("power", runs)           # the law fitted to the settings' means
kepler.intervals(f)                          # 95% intervals; an amplitude's on the log scale
kepler.lack_of_fit(f, runs)                  # the law's shape against the runs' own scatter
runs.homogeneity()                           # is the scatter the same at every setting?

new = kepler.summarise(x_new, y_new, space="log")
kepler.heldout_test(f, new)                  # predictions against settings the fit never saw
```

Why it matters: a setting's own scatter from four runs is off by a factor of 1.6 either way
one time in ten, and treated as exact it makes a true law fail its held-out test far more often
than it should. The benchmark (`benchmark/`) measured it: with 3 runs per setting, 16% of the
time at the 1% level; with `kepler.runs`, 0.9% to 1.1% at every count from 1 to 20 runs
(a registered run, 2000 questions per cell).

For skewed runs, runs with a far tail, or times counted in whole steps, each setting can be
summarised by its runs' median instead (`summarise(x, y, space, summary="median")`). A median
is the same on either scale and is not pulled by a run that goes far. Its error comes from its
own runs (Maritz and Jarrett) and is pooled over the settings as the scatter of means is, since
taken alone it is noisy; the tests were honest from 10 runs a setting up in a registered run,
a little cold, and see less than means where the scatter is normal.

Pooling takes the runs to scatter alike at every setting on the fit scale. Often they do not:
constant absolute noise on a signal fitted in log space scatters more, on that scale, wherever
the signal is small; shot noise goes as the square root of the signal; a constant percentage
scatters more on the linear scale wherever the signal is large. `varying=True` lets a run's
variance be a power of its setting's mean, fitted to the settings' own variance estimates:

```python
runs.scatter_trend()                                  # the power, and a test that it is 0
f = kepler.fit_runs("exponential", runs, varying=True)
kepler.heldout_test(f, new)                           # its p by simulating the whole procedure
```

The law's constants are the same as without it; their errors, the law's BIC and the tests use
each setting's own variance. The BIC is taken at the constants that do best by those variances,
not at the reported ones, because laws are to be compared each at its best
(`f.dispersion_design["best"]`): scored at the reported ones, as until December 2026, a true straight
line with the same error everywhere was ruled out by a law with one constant more in up to 19% of
questions, and now in at most 0.4% (a registered run). The tests and the intervals were measured in
another: where the scatter grows toward the new settings, the pooled way made a true law fail its
held-out test at the 1% level 43% to 78% of the time, and where it shrinks toward them next to
never, with intervals that held the truth as little as 85% of the time; with `varying=True`, 0.6%
to 1.8% in every situation, intervals at 93% to 96%, and no cost where the runs do scatter alike.

When a run can go wild (a mis-set instrument, a crashed simulation that still printed a
number), ask for robust summaries. Each setting's value is then a Huber location (runs within
1.345 scales count fully, runs further out by less), with one scale shared by every setting and
estimated with the locations, so it depends on no law:

```python
runs = kepler.summarise(x, y, space="log", robust=True)
f = kepler.fit_runs("power", runs)
new = kepler.summarise(x_new, y_new, space="log", robust=True, scale=f.robust_scale)
kepler.heldout_test(f, new)                  # held-out runs summarised with the fit's scale
```

The held-out runs are summarised with the fit's scale, fixed before they were measured, and
`heldout_test` refuses runs summarised any other way.

The benchmark measured what it is worth (a registered run): with 5% of runs wild, plain means
make a true law fail its held-out test at the 1% level 5.5% to 11% of the time and robust
summaries 1.1% to 1.9%, with intervals 0.48 to 0.83 as wide; with clean runs both are at
the nominal rate, and robust intervals are 3% to 5% wider. Huber's scale is counted at its
efficiency, 0.66 of the degrees of freedom of a standard deviation (`Runs.error_dof`).

### Errors in x

When x is measured with error too, give both:

```python
f = kepler.fit("power", x, y, sigma=sy, sigma_x=sx, space="log", absolute_sigma=True)
kepler.effective_sigma(f, x_new, sy_new, sx_new)   # the same errors at held-out points
```

Each residual is divided by sqrt(sigma^2 + (f'(x) sigma_x)^2), the law's own slope at x carrying
the x error into y, taken at the constants being fitted. For a straight line that is the
maximum-likelihood fit with errors in both (what orthogonal distance regression solves); for a
curved law its first-order form. Leaving x errors out matters: in the benchmark, with x errors
of 6% a true power law failed its goodness of fit 99% of the time and its intervals held the
truth 34% of the time; with `sigma_x`, 1.1% and 95%. The slope it gives is centred on the truth
(median), with the long right tail such slopes have.

### Counts and successes from repeated runs

When each run gives a tally, successes out of trials (a yes/no outcome is one trial) or a count
over an exposure, hand Kepler the runs (`kepler.tallies`):

```python
t = kepler.tally(x, outcomes, "successes")              # or tally(x, counts, "counts", exposure=e)
f = kepler.fit_tally("logistic_p", t)                   # binomial (Poisson) likelihood on the totals
kepler.heldout_test(f, kepler.tally(x_new, y_new, "successes"))
kepler.lack_of_fit(f, t)
```

Runs often vary more than chance alone (seeds that each have a rate of their own, batches of
mixed quality). The dispersion is estimated from the runs against their own setting's pooled
proportion, so it depends on no law, and scales the errors; yes/no runs cannot show it, and it is
then 1. For counts it may grow with the count, D(m) = phi + psi m for a run's expected count m:
runs that each have a rate of their own give a variance with a term in the square of the mean,
which one dispersion for every setting cannot follow (`fit_tally(..., growing=False)` keeps the
one). The held-out test's p comes from simulating the procedure under the law, with its
uncertainty and the dispersion's: the chi-square fails where few events are expected, as near a
probability of 0 or 1.

The benchmark measured it (two registered runs): taken as plain values, counts made a true law
fail its held-out test at the 1% level 12% to 18% of the time and proportions never let it fail;
as tallies, 0.2% to 1.9% in every situation. Counts whose variance grows with the square of the
mean made a true law fail 7% to 11% of the time with one dispersion, and 1.1% to 1.9% with one
that grows; Poisson counts pay a little for it (0.8% to 1.7%, where one dispersion gave 0.3% to
0.9%).

### Comparing laws, and designing the experiment

- Model comparison is likelihood-based: with absolute sigmas a fit's BIC is chi-square +
  k ln n (known errors), otherwise n ln(RSS/n) + k ln n; `Fit.aicc` is the small-sample AIC.
  With `inflate`, `rank` divides every chi-square by one shared overdispersion factor (the
  best law's reduced chi-square, at least 1), so errors that are too small cannot make a
  verdict look decisive.
- `separation(truth, rival, x, relative=0.1, space="log", truth_params={...})` says before a
  run whether a design can tell two laws apart: the expected BIC difference, the factor by
  which the seeds must grow to reach a margin, and (with `simulations=N`) the chance of a
  decisive right or wrong verdict. `separation(..., likelihood="binomial", trials=20)` sizes a
  count design the same way.

### Counts, and times that are only bounds

- Counts are fitted by maximum likelihood, not least squares on fractions:
  `fit("logistic_p", rho, survived, likelihood="binomial", trials=seeds)`. Its -2 ln L is
  exact, its BIC counts every seed, `rss` is the deviance, and bands stay inside (0, 1).
  `likelihood="poisson"` takes counts over an `exposure`. `PROBABILITY_LAWS` are a constant,
  a step (`logistic_p`) and a rise then fall (`window`: too sparse to start, too dense to last).
  Perfectly separated outcomes (every row all-or-nothing) are flagged, not trusted.
- Times that are sometimes only bounds (a run that hit its cap before the event) take
  `likelihood="censored"`: one row per run, `censored` marking the bounds, each time
  log-normal about the law with a fitted spread (`Fit.nuisance["log_spread"]`). Dropping the
  bounds, or reading them as times, biases a growth law low; this uses both. The spread comes from
  the same few times, so errors and bands are those of a t with as many degrees of freedom as events
  are left over (`Fit.error_dof`).

### Several variables, and several groups

- Laws of several variables take `x` as a dict: `fit("fss_logistic", {"rho": rho, "L": L},
  survived, likelihood="binomial", trials=seeds)` fits one surface over density and size,
  rho*(L) = r + a L^-b with a step that sharpens as L^s, so r is the threshold at infinite
  size with an error bar. `FSS_LAWS` rank it against a fixed threshold (`sharpening`) and
  against no transition at all (`crossover`, the same curve at every size).
- One law across groups: `fit_groups("power", L, T, lattice, shared=("b",), sigma=err)` fits
  one exponent for every lattice and an amplitude per lattice (`a[hexagon]`), in one
  likelihood, so the shared constant's error bar uses all the data. `compare_sharing` fits every
  pattern (nothing shared, each subset, everything) and says which the data support, by BIC
  with an Occam window and by a likelihood-ratio p-value against sharing nothing: "is the
  exponent universal across lattices?" `GroupFit.fit_for("hexagon")` predicts like any fit.

### Groups, from repeated runs

`compare_sharing` takes each row's error as given and exact. With errors made from a few runs
that splits groups apart: with each setting's own error from three runs, groups that share an
exponent are said to differ a third of the time at the 1% level (`benchmark/groups.py`, a
registered run: 32% to 36%; with the errors below, 0.6% to 1.35%). `kepler.groups` makes the
errors from the runs, as `kepler.runs` does, and uses the same errors for every pattern:

```python
runs = {"square": kepler.summarise(x1, y1, "log"), "hexagon": kepler.summarise(x2, y2, "log")}
f = kepler.fit_group_runs("power", runs, shared=("b",))       # one exponent, an amplitude a group
s = kepler.compare_sharing_runs("power", runs)                # every pattern, each tie tested
kepler.sharing_verdict(s, ("a", "b")).note                    # what the tests support, no more
kepler.heldout_test(f, new_runs)                              # every group's new settings at once
kepler.intervals(f.fit_for("hexagon"))                        # one group's constants
```

`scatter="varying"` gives each group its own level of variance and lets the variance follow the
setting's mean. A tie is tested by the extra sum of squares (F on the pooled degrees of freedom,
or by simulation when the scatter varies), which does not depend on how the law is written.
`sharing_verdict` reports a rejected tie as a difference and an unrejected one as "not
distinguished": BIC's pick between two patterns with as many constants each is a coin's when
the data cannot tell them apart.

Whether two power laws share an amplitude is a question about x = 1, and that is another place in
metres than in kilometres. So `compare_sharing_runs` and `compare_sharing` count x in units of the
middle setting unless told otherwise (`anchor="unit"`; None asks at the law's own origin), and say so
in `Sharing.anchor`. An exponential's amplitude, its value at x = 0, is the same in every unit, and is
left alone.

To compare the groups' level inside the data for any law, use `anchor="centre"` (or a value of x). A
power law's amplitude is its value at x = 1, an exponential's at x = 0, usually far from anything
measured, where it trades off with the exponent. The anchor writes the law about a point inside the data,
`a*(x/16)**b` for `a*x**b`, so that its first constant is the law's value there:

```python
s = kepler.compare_sharing_runs("power", runs, scatter="varying", anchor="centre")
kepler.sharing_verdict(s, ("a", "b"), labels={"a": "the level at x = 16 (a)"}).note
```

No fit changes; the tie on that constant now asks whether the groups are level with each other
where they were measured.

### Laws over time, and distributions

- Laws over time (`TIME_LAWS`): `relaxation` c + a e^(-x/tau), `stretched_exponential`, and
  `algebraic_relaxation` c + a (1 + x/tau)^-b. For curves measured once per seed,
  `fit_replicates(law, t, Y)` (one row of Y per seed) takes the error bars from resampling whole
  seeds, since points along one run are correlated and the scatter about the mean curve
  understates them; `compare_replicates(TIME_LAWS, t, Y)` says how often each law is chosen
  across those resamples.
- Distributions of sizes and times (`kepler.distributions`): `fit_distribution(samples,
  "power_law", xmin, discrete=True)` for power law, truncated power law, exponential and
  lognormal, continuous or on the integers; `find_xmin` picks the tail by the KS distance;
  `compare_distributions` gives Vuong's test, or a likelihood-ratio test for a power law inside
  a truncated one; `goodness_of_fit` is the bootstrap p-value that can rule a family out
  (Clauset, Shalizi and Newman 2009).

### Exact laws, conserved quantities and known constants

- Exact laws for integer data (periods, counts): `find_integer_laws(n, y)` tries polynomials,
  laws per residue class, gcd/lcm forms, exponentials, linear recurrences, periodic sequences,
  and products of number-theoretic features, in exact arithmetic. The features include the odd
  part of n, its 2-adic part 2^v(n), and the multiplicative order and suborder of 2 modulo the
  odd part (ord and sord, the least j with 2^j = +-1), with 2^ord - 1 and 2^sord - 1: the
  quantities periods of linear (XOR) automata are built from. It also includes the periods of
  the 1D linear rules 60, 90 and 150 on n and on odd(n) cells, computed exactly, so that a law
  can tie a lattice rule to a 1D one. Each law says how many points
  determined it and how many more confirmed it; laws that agree on the data but part beyond it
  are reported as rivals, and `integer_laws.disagreement` names the next n that would decide.
- Conserved quantities: `find_invariants(runs, modulus=2)` finds the integer combinations of
  counts that never change in any run (exact null space, reduced by LLL to short vectors), and
  those conserved only mod a prime. `Invariants.beyond(known)` counts what the known
  bookkeeping identities do not explain.
- Is a constant a known number? `identify(0.3341, 0.0053)` lists closed forms (p/q, p/q times
  pi, e, sqrt 2, ..., square roots) and named constants (`KNOWN`: 2D percolation and Ising
  exponents, directed percolation, KPZ, coarsening, percolation thresholds, and the Gumbel law's
  shape constants for extreme values) within the error
  bar, simplest first, each with `p_chance`, the chance that a match that simple and that close
  would turn up anyway at that error bar. `identify_fit(fit)` does every constant of a fit.

`galileo_minimal/expression.py`, `normalize.py` and `refine.py` are now shims that hand back
the package modules, so the scripts and tests there run unchanged from inside that folder.

## What it has found

lattice-lab ([polylabs-research.net](https://polylabs-research.net)) uses the library as the fitting half
of a law-discovery loop over [LatticeLife](https://github.com/PolyLabs-research/gameoflife_advanced)
cellular automata. Each law's predictions are registered before the runs that test them. Each
finding below gives the tool that made it and how the law fared. Where reasoning after the fact
went beyond the tools, it says so.

| Finding | Tool | Status | Write-up |
| --- | --- | --- | --- |
| Square parity rule B1357/S1357: P(n) = 2^v(n) (2^sord(n) - 1) | `find_integer_laws` | confirmed in advance at every n up to 200; proved for odd parts up to 999 except ten | [parity.html](https://polylabs-research.net/parity.html) |
| Hexagon parity rule B135/S135 | `find_integer_laws` | its first law was refuted at 3 of 70 sizes; the corrected law, 2 P90(n), was found by reasoning, then **proved for every even n**; with rule periods added to its vocabulary, Kepler now finds it itself | [parity.html](https://polylabs-research.net/parity.html) |
| Triangle parity rules | `find_integer_laws` | confirmed at 154 sizes; the factor 2 * 2^v(n) is proved; the odd part is checked by machine for odd parts up to 999 except ten | [parity.html](https://polylabs-research.net/parity.html) |
| 42 linear rules built from neighbour shells, 38 never studied | `find_integer_laws` | blind: all 34 rules that got a law kept a registered one at 1,930 new pairs, and again at 624 harder pairs up to n = 400 | [atlas.html](https://polylabs-research.net/atlas.html) |
| Which of those laws a rule gets, from its polynomial alone | reasoning after the fact | registered and **refuted** on 116 new rules (7 of 113 predictions failed); the failures showed two more mechanisms, then predicted exactly. A refined version, registered on 344 more rules, held at 11,315 of 11,358 predictions and was **refuted**; its failures showed a third mechanism, then predicted exactly | [atlas.html](https://polylabs-research.net/atlas.html) |
| B2/S34 settling time on the hexagon grows like log L | `rank`, held-out test | replicated on tori up to 1024; a log law across eight random rules on four lattice types | [settling.html](https://polylabs-research.net/settling.html) |
| Fluctuations of settling time match Gumbel's law | `compare_sharing`; `identify` | one shape and one ratio of spread to growth, shared across lattice types and matching Gumbel's values; `identify` cannot yet name the class unaided | [settling.html](https://polylabs-research.net/settling.html) |
| Cumulative births under B1357/S1357 are always even | `find_invariants` | found in the data, then proved | in lattice-lab, private for now |

Where things stand, and what is open, is on the site,
[polylabs-research.net](https://polylabs-research.net). lattice-lab's repository is private for now.

In more detail:

- **Exact period laws** from `find_integer_laws`. For the square XOR rule B1357/S1357 it found
  P(n) = 2^v(n) (2^sord(n) - 1), and for the parity rules on the hexagonal and triangular
  lattices 2 * 2^v(n) (2^sord(n) - 1). Each was determined by one size and confirmed by the
  rest. Registered tests confirmed the square law at every n up to 200. They confirmed the
  triangles' law at 154 sizes and refuted the hexagon's at 3 of 70.
- **A conserved quantity** from `find_invariants`: under the XOR rule, cumulative births are
  always even. Found in the data, it then had a short proof.
- **A settling-time law** chosen by `rank` with a held-out test: on the hexagonal lattice, B2/S34
  soups settle in time that grows with the logarithm of the torus size, not with a power of it.
  A registered replication on tori up to 1024 confirmed it and rejected the power law. So did a
  registered test of eight random rules on four lattice types. Across those eight, the
  fluctuations share one shape and one ratio of spread to growth, both consistent with the
  Gumbel law for the largest of many light-tailed times. With more soups, B2/S34's ratio is the
  same; an apparent exception in the first replication was a low draw. The Gumbel constants were added to
  `KNOWN` for that test; at its error bars, `identify` finds them among hundreds of equally
  good matches, so it cannot yet name the class unaided.
- **A gap, then closed.** For odd parts of at least 5, the hexagon's correct period is 2 * 2^v(n)
  times rule 90's period on the odd part: two hexagon generations are three passes of the 1D
  rule 90. `find_integer_laws` had no feature for another automaton's period, so it could not
  have proposed that law; the refutation and the proof came from lattice-lab's registered test
  and reasoning added afterwards. The search now includes the periods of the 1D linear rules
  (60, 90, 150, on n and on odd(n) cells). In a registered replay it lists the corrected law,
  `2*P90(n)`, beside the formula on the discovery data, names n = 74 as the size that decides,
  and on the data up to 200 keeps the right law on every lattice. That shows capability, in
  hindsight; simplicity alone would have picked the rule-90 law on every lattice, wrongly for
  three of them.
- **A blind test.** `find_integer_laws` proposed period laws for 42 linear rules built from
  neighbour shells on three lattices, 38 of them unstudied. It worked from tori up to 60, and
  every law it listed, tied rivals included, was registered. Checked exactly at 1,930 new
  (rule, size) pairs up to n = 160:
  - every one of the 34 rules that got a law kept one;
  - its first-ranked law held for 19 rules, and a registered rival for the other 15;
  - its laws include `P150(n)` for two square rules and `2*P150(n)` for a hexagonal one.

  Ranking still prefers the shorter rule-90 law. Listing the rivals is what made the test
  decisive. A second registered round confirmed all 34 laws at 624 sizes up to n = 400, chosen
  where the rivals part.

  Which family a rule's law falls in comes from reasoning, not from Kepler. A rule whose
  polynomial factors into 1D passes gets a 1D rule's period; the others mostly reach the full
  bound. This was registered on 116 rules nobody had computed, and 7 of its 113 predictions
  failed: perfect cubes, a rule on every third cell, and four single-size accidents. A refined
  version, covering cubes and dilations, was registered on 344 more rules across the three
  lattices: 11,358 predictions, small sizes included. 43 failed (0.4%). Every cube and dilation
  prediction held. One rule turned out to be a twisted power, and an expectation written during
  the run predicted all 34 of its sizes. The rest are coincidences in small fields, plus one open
  case at m = 37. That case has since been answered: in lattice-lab's fourth pilot an AI agent
  found the mechanism, half-Frobenius confinement, and proved it in Lean
  ([atlas.html#m37](https://polylabs-research.net/atlas.html#m37)).

The write-ups, with what was known before and what was not, are in lattice-lab, which is private
for now. The site covers all of these findings but the conserved quantity:
[parity.html](https://polylabs-research.net/parity.html),
[atlas.html](https://polylabs-research.net/atlas.html),
[settling.html](https://polylabs-research.net/settling.html), and for what is proved in Lean,
[proofs.html](https://polylabs-research.net/proofs.html).

## Galileo Trainer

`galileo_minimal/` trains specialist transformers (polynomial, autoregressive, transcendental
and multivariate physics laws) that predict a formula from data, with clean-up of the predicted
coefficients, an evaluation script and an MCP server. Run it from that folder:

```bash
cd galileo_minimal
chmod +x setup.sh
./setup.sh --dev        # auto-detects CUDA (or use --cpu / --cuda)
source .venv/bin/activate
python train.py --model polynomial
python test.py --model polynomial
```

[galileo_minimal/README.md](galileo_minimal/README.md) covers the models, training and testing
options, hardware notes, troubleshooting, Windows setup and how to add a generator.

## License

MIT
