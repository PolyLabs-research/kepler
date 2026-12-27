# Kepler's benchmark

Three questions, each answered against marks written down before the run that tests them:

1. **Can Kepler's error bars be trusted when there are few runs?** (`calibration.py`) Data are
   drawn from a known law, so the law is true by construction. Its held-out test should then
   reject it at the nominal rate, and each constant's 95% interval should hold the true value
   95% of the time. Counted for six laws, 1 to 20 runs per setting and two spreads, today's way
   of making error bars beside `kepler.runs`.
2. **Does Kepler get real data right where the answer is known?** (`realdata.py`, data from
   `datasets.py`) NIST's 27 certified nonlinear problems; real measurements of laws known from
   elsewhere (Kepler's third law for the planets and Jupiter's moons, a capacitor's discharge,
   Newton's cooling, Michaelis and Menten's enzyme law); and three historical series measuring
   a physical constant whose modern value is known.
3. **Does Kepler say the same of the same data in another unit?** (`units.py`) Runs drawn from a known
   law are read in ten units of x and y: which law is first, which are refused, every curve, band and p.
   Laws that the data determine have to be accepted in all of them, and nonsense refused.

```bash
python benchmark/datasets.py fetch       # download the data, checking every file's checksum
python benchmark/realdata.py --out benchmark/results/realdata
python benchmark/calibration.py --salt 1 --replicates 1000 --out benchmark/results/calibration-look
python benchmark/robust.py --salt 11 --replicates 1000 --out benchmark/results/robust-look
python benchmark/xerrors.py --salt 21 --replicates 1000 --out benchmark/results/xerrors-look
python benchmark/tallies.py --salt 31 --replicates 1000 --out benchmark/results/tallies-look
python benchmark/scatter.py --salt 41 --replicates 1000 --out benchmark/results/scatter-look
python benchmark/groups.py --salt 51 --replicates 1000 --out benchmark/results/groups-look
python benchmark/medians.py --salt 61 --replicates 1000 --out benchmark/results/medians-look
python benchmark/scoring.py --salt 73 --replicates 200 --out benchmark/results/scoring-look2
python benchmark/units.py --salt 81 --replicates 6 --out benchmark/results/units-look
```

`realdata.py` takes a few seconds; `calibration.py` about six minutes per thousand questions
per cell on one core.

## The rules

- **Marks first.** `marks.toml` holds the pass marks. Each block is written and committed before
  the run it judges, and never edited to make a run pass: a failed mark means Kepler needs
  work. Every run is recorded in `HISTORY.md`, failures included.
- **What went in was decided before any fit**: real measurements only (NIST's generated
  problems kept and marked), an answer known independently of the data with its source, and
  data machine-read from the publisher or a public archive, never typed in. Where the answer
  holds only approximately, the expected outcome says so in advance (`datasets.py`).
- **Fresh streams for registered runs.** The calibration's random draws are seeded by a salt;
  a first look uses salt 1, a registered run a salt no run has used.
- **Every source is pinned.** `data/sources.json` records each file's URL, size, sha256 and the
  date it was fetched; fetching again stops if a source has changed.

## What it has shown so far

See `HISTORY.md` for every run. In short, on 2026-11-28 and since:

- The way lattice-lab and research-loop made error bars from a few runs (each setting's own
  scatter, by the median absolute deviation, taken as exact) makes a true law fail its
  held-out test at the 1% level 16% of the time with 3 runs per setting, and 5% with 4 or 5.
  `kepler.runs` (the scatter pooled over settings, with t and F on its degrees of freedom)
  gives 1.0% to 1.2% at every count from 1 to 20.
- The 95% interval of a power law's amplitude held the truth as little as 84% of the time when
  it was an extrapolation; on the log scale (`kepler.intervals`) 93% to 95%.
- With 5% of runs wild, plain means make a true law fail its held-out test at the 1% level
  5.5% to 11% of the time; robust summaries (`robust=True`) 1.1% to 1.9%, with intervals
  about half as wide, and at the nominal rate on clean runs (a registered run).
- With x errors of 6% left out, a true power law fails its goodness of fit 99% of the time;
  with `fit(..., sigma_x=...)` 1.1%, intervals at 95% (a registered run, which failed one
  mark: the line's slope has a mean bias of +0.57% against a mark of 0.5%, from a long tail;
  its median is unbiased).
- Counts taken as plain values make a true law fail its held-out test at the 1% level 12% to
  18% of the time, and proportions never; as tallies (`kepler.tallies`, its p by simulation)
  0.3% to 1.35% (a registered run).
- Counts whose variance grows with the square of the mean (each run with a rate of its own)
  make a true law fail 7% to 11% of the time with one dispersion for every setting; with a
  dispersion that grows with the count, 1.1% to 1.9%, and 0.2% to 1.9% over all eighteen
  situations of counts and successes (a registered run). Poisson counts pay a little for the
  second number: 0.8% to 1.7%, against 0.3% to 0.9%.
- Runs that do not scatter alike at every setting on the fit scale (absolute noise fitted in
  log space, shot noise, a constant percentage on the linear scale) make a true law fail its
  held-out test at the 1% level 43% to 78% of the time where the scatter grows toward the new
  settings, and next to never where it shrinks; with a variance that follows the setting's
  mean (`fit_runs(..., varying=True)`) 0.6% to 1.8%, intervals at 93% to 96%, and nothing lost
  where the runs do scatter alike (a registered run).
- One law fitted across three groups, with each setting's own error from a few runs taken as
  exact (`compare_sharing`): groups that share an exponent are said to differ, at the 1% level,
  32% to 36% of the time with 3 runs per setting and 11% to 13% with 5. With the errors made
  from the runs (`kepler.groups`, a variance that varies by group and with the mean) 0.6% to
  1.35%, the shared constant's interval at 94.5% to 96%, and a held-out test over every group
  at 0.7% to 1.5% (a registered run). `sharing_verdict` then claims a difference that is not
  there at most 1.5% of the time, and says "undecided" where the data cannot tell which
  constant differs.
- That "undecided" was the usual answer for a power law (88% to 95% of the time where the
  groups share an exponent and have an amplitude each), because its amplitude is its value at
  x = 1, far from the data. With the law written about the middle of the settings
  (`anchor="centre"`) the verdict names the true pattern 90% to 99% of the time there, is
  undecided at most 0.5% of the time, and claims a difference that is not there at most 1.7% of
  the time (a registered run).
- Settings summarised by their runs' medians (`summarise(..., summary="median")`): with each
  median's own error taken as known a true law failed its held-out test at the 1% level up to
  2.2% of the time, worst with many runs, since that error is noisy (22% at 100 runs). Pooled
  over the settings, 0% to 0.8% from 10 runs up, intervals 94% to 97% (a registered run).
- A law was scored at its reported constants, which are not its best where the scatter differs a lot
  between settings (`varying=True`, medians, grouped fits with a varying scatter). A true law was then
  ten BIC points behind the same law with one constant more in up to 19% of questions for a straight
  line with the same error everywhere, in log space, 13% by medians and 27% with three groups.
  Scored where each law does best: 0.3% on average over 38 situations and 1.5% at worst (a registered
  run). The price is that ten points are harder to come by: a wrong law of the same size is ruled out
  in 75% of questions and not 81%, most of the difference having been overconfidence.
- NIST's certified problems found three faults in Kepler's fitting, now fixed: tolerances too
  loose for flat valleys, residuals clipped at an absolute 10^6, and the optimiser's status
  never checked, so that fits which had not converged were reported as answers. Fixing the
  last exposed a fourth: a guess helper that threw away right but small starting values.
- The same measurements told in another unit could get another answer. Read in ten units of x and y,
  the version before put another law first in 39% of the readings, refused a law in one unit and not in
  another in 34%, and refused the true law in 34%. With one rule for every unit (`kepler.solve`) no law
  came first in another unit in 6,480 readings, no curve, band or chance moved, and the true law was
  refused in one question of 720 (a registered run, which missed one mark of eight: nonsense was
  accepted in 2 questions of 100, where 1 was allowed). The code has been changed since that run, after
  three independent reviews; `HISTORY.md` says what the same questions give now.
