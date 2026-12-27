"""
runs.py - Repeated runs at each setting: error bars from the runs themselves, and tests that
allow for how few runs there are.

An experiment is usually run several times at each setting. `kepler.fit` takes one value per
row and, optionally, its standard error; this module makes those from the runs, and keeps
track of how much the errors themselves are worth.

    runs = summarise(x, y, space="log")    one row per run; rows are grouped by setting
    f = fit_runs("power", runs)            the law fitted to the settings' means
    heldout_test(f, new_runs)              its predictions against settings it never saw
    lack_of_fit(f, runs)                   its shape against the runs' own scatter

The model. On the fit scale (log y in log space, y otherwise) each run is the law's value at
its setting plus independent normal scatter, with one standard deviation s at every setting:
constant relative scatter in log space, constant absolute scatter in linear space.

Errors. s^2 is estimated from the scatter of the runs about their own setting's mean (the
"pure error"), pooled over the settings: nu = N - K degrees of freedom for N runs at K settings.
It does not depend on any law, so every law is fitted and ranked with the same errors. A
setting's mean has standard error s / sqrt(n).

Why this matters at small samples. Four runs say little about their own scatter: the estimate
of s from them is off by a factor of 1.6 either way about one time in ten. An error bar built
from it and then treated as exact makes a true law fail its tests far more often than the
nominal rate. Pooling over K settings gives K (n - 1) degrees of freedom, and the tests here use
the t and F distributions on those degrees of freedom in place of the normal and chi-square.
That is exact for a law linear in its constants on the fit scale with normal scatter, and close
for the rest.

With one run per setting there is no pure error. The fit is then unweighted and s^2 comes from
the scatter about the law itself, RSS / (K - k) on K - k degrees of freedom, which takes the
law to be right; a held-out test asks whether new settings follow it as closely.

The held-out test. A law fitted to the fit settings predicts the means at new settings, with
the covariance C its constants give (on the fit scale). The new means differ from the
predictions by r; under the law r is normal with covariance C + s^2 D, D = diag(1 / n_new), so

    d^2 = r^T (C + s^2 D)^-1 r,    d^2 / m ~ F(m, nu)

for m new settings. Everything but the new means is fixed before they are measured: the
predictions, C, s^2 and nu all come from the fit settings. The test is then a complete
pre-registration, and the F distribution is exact in the linear case, since s^2 from the fit
settings is independent of every setting's mean. Between two settings that a law jumps between, a
step sharper than they are apart, the data do not say how it goes (Fit.gaps): new settings there are
left out of the test, and its note says so.

Lack of fit. With repeated runs a law's shape can also be tested on the fit settings:
F = [sum n_i (mean_i - law_i)^2 / (K - k)] / s^2, distributed F(K - k, nu) when the law is
right.

Outlying runs. One wild run moves its setting's mean and inflates s. With `robust=True` each
setting's value is instead a Huber M-estimate of location (runs within c = 1.345 scales of it
count fully, runs further out by c scales over their distance), with one scale shared by every
setting and estimated with the locations from the runs' deviations from their own setting's
location (Huber's "Proposal 2", on N - K degrees of freedom), so that it too depends on no law.
A setting's value then has variance v / n, where v comes from the sandwich formula with
Huber's small-sample correction K^2,

    v = K^2 s^2 [sum psi(r / s)^2 / (N - K)] / [mean psi'(r / s)]^2,
    K = 1 + (K settings / N runs) (1 - m) / m,  m = mean psi'(r / s),

which follows the deviations actually seen: about 1.05 s^2 for normal scatter (95% of the
mean's efficiency) and less than the plain variance when there are outlying runs. Huber's scale
is itself less steady than a standard deviation (for normal scatter it is worth 0.66 of the
degrees of freedom), so the tests use F and t on 0.66 (N - K) degrees of freedom. Runs at held-out settings are summarised with the
fit's own scale (`summarise(..., robust=True, scale=fit.robust_scale)`), fixed before they were
measured. With one run per setting there is nothing to be robust with, and the fit is the plain
one.

Scatter that follows the mean. One standard deviation at every setting is a statement about the
experiment, and often a wrong one: constant absolute noise on a signal fitted in log space
scatters more, on that scale, wherever the signal is small; shot noise scatters as the square
root of the signal; a constant percentage scatters more on the linear scale wherever the signal
is large. Pooling then gives the quiet settings error bars that are too long and the noisy ones
error bars that are too short, and a true law fails its held-out test at whichever end the new
settings lie (benchmark/scatter.py: 44% to 76% of the time at the 1% level where they lie at the
noisy end, next to never where they lie at the quiet one). `Runs.scatter_trend` tests for it
(and `Runs.homogeneity` for settings that differ in any way, which sees a trend less often);
`fit_runs(..., varying=True)` allows for it:

    log v_i = a + b (z_i - zbar),    z_i = the log of setting i's mean on y's scale

a run's variance v on the fit scale a power b of the setting's mean (b = 0 is one variance
everywhere; in log space b = -2 is constant absolute noise and b = -1 shot noise; in linear
space b = 2 is a constant percentage). a and b are fitted to the settings' own variance
estimates by their likelihood, and like the pooled variance they depend on no law. In linear
space with means on both sides of zero a power of the mean says nothing, and b stays 0.

The law's constants are the count-weighted fit's, the same as without `varying`: weights taken
from variances estimated on a few runs each would make the constants chase the settings whose
runs happened to agree. Their covariance is the sandwich sum_i (v_i / n_i) a_i a_i^T, with a_i
how far the constants move for an error in setting i's mean. Intervals use Student's t on the
fewest degrees of freedom that the function gives the curve at any of the fitted settings
(Satterthwaite; until December 2026 the fewest of any constant, but which constants a law has
depends on the unit of x: a power law's amplitude is its value where x is 1). What the settings only
bound, of a law at its limit (kepler.fitting), is asked again with each setting's own variance.

The law's score is another matter. BIC compares laws each at its best, so the sum of squares
behind it, sum_i n_i (mean_i - law_i)^2 / v_i, is taken at the constants that make it least. The
reported constants are not those. They are honest, but where the variances differ a lot between
settings they follow the noisy ones, and the law misses the quiet ones by more than their small
errors allow. Until December 2026 it was scored there, and a law with one constant more, which
can follow both, then ruled the true one out in about a fifth of cases, or a quarter with several
groups (benchmark/scoring.py). `Fit.rss` is the sum at its least; the constants it belongs to and
the sum at the reported ones are in the fit's `dispersion_design` ("best", "rss_reported"), and
how far the two sums lie apart says how far the reported curve is from the one that was scored. A
law that owes its score to terms that cancel, or to a fit that did not converge, is flagged
`ill_conditioned` like any other.

Its held-out test fits the function again to the fit settings' runs and the new settings' runs
together, so that the new settings' variances come from a function fitted over means like
theirs, not extended to them; the predictions stay as they were fixed. d^2 is as above with
each setting's own variance, and its p comes from simulating the whole procedure in worlds
where the law is true and the variance is the fitted function: each setting's mean and variance
estimate drawn, the function fitted again, d^2 computed again. (For one variance everywhere
that simulation gives the F distribution above.) Lack of fit is done the same way, at the
reported constants.

Medians. summary="median" makes each setting's value the median of its runs on the fit
scale, which is the same whether y or log y is fitted (the median of log y is the log of the
median) and is not pulled by a few runs that go far. Each median's own error comes from its
runs (Maritz and Jarrett's standard error: the order statistics weighted by the beta
distribution of the median's rank). Taken as known, those errors made a true law fail its
held-out test too often (benchmark/HISTORY.md): a Maritz-Jarrett error is noisy, about 21% at
100 runs and still 16% at 400 (median_error_dof). So they are pooled over the settings as a
mean's scatter is: n times each median's variance is a variance estimate of one run's worth,
worth median_error_dof(n) degrees of freedom, and the variance that follows the setting's
mean ("Scatter that follows the mean", below) is fitted to them; the constants are the
count-weighted fit's, and the held-out test and lack of fit come from simulating the
procedure. A setting needs MEDIAN_MIN_RUNS runs at least. With every setting's runs alike
there is no error to weigh by. No robust summaries or groups with medians.

What this does not handle. Scatter that changes with x in some way other than as a power of the
setting's mean (`varying` follows the mean, not x); robust summaries together with `varying`;
and settings that vary beyond their runs, such as a day-to-day effect shared by every run at
one setting: pure error cannot see it, and a true law then fails lack of fit and its held-out
test.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from kepler.fitting import (Fit, Skeleton, _errors, _influence, _least_squares, _needed, _on_link, directions, fit,
                            from_influence, information, judged_again, predict_covariance)
from kepler.refine import cancels

SPACES = ("linear", "log")
SUMMARIES = ("mean", "median")
MEDIAN_MIN_RUNS = 10  # fewer runs say too little about their median's error
ALIKE = 64  # runs within so many units in the last place of each other repeat exactly
SPELLING = 8  # and settings within so many are one


def maritz_jarrett(values: Sequence[float]) -> float:
    """The standard error of a sample's median by Maritz and Jarrett (1978): the order
    statistics weighted by the beta distribution of the median's rank, W_i = I(i/n; m-1, n-m)
    - I((i-1)/n; m-1, n-m) with m = floor(n/2 + 1/2), and SE^2 = sum W x^2 - (sum W x)^2. It
    uses every run, weighted towards the middle, and needs no density estimate."""
    xs = np.sort(np.asarray(values, dtype=np.float64))
    n = len(xs)
    if n < 2:
        return math.nan
    xs = xs - xs[n // 2]  # or the variance is the small difference of two large numbers
    m = int(math.floor(n / 2 + 0.5))
    a, b = m - 1, n - m
    if a < 1 or b < 1:
        return math.nan
    grid = np.arange(n + 1) / n
    weights = np.diff(stats.beta.cdf(grid, a, b))
    c1 = float(np.sum(weights * xs))
    c2 = float(np.sum(weights * xs * xs))
    return math.sqrt(max(c2 - c1 * c1, 0.0))


def median_error_dof(n) -> np.ndarray:
    """What a Maritz-Jarrett variance of a median of n runs is worth, as degrees of freedom of a
    variance estimate: 1 / (2 r^2) for its relative standard deviation r, which falls slowly with
    n, as r = 0.33 (n / 10)^-0.196 (measured on normal and Gumbel samples of 10 to 400 runs; at
    100 runs it is 0.21, worth 11 degrees of freedom where a mean's variance would be worth 99)."""
    n = np.asarray(n, dtype=np.float64)
    r = 0.33 * (n / 10.0) ** -0.196
    return 1.0 / (2.0 * r * r)


def _medians(ys: np.ndarray, index: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Each setting's median and its Maritz-Jarrett variance (NaN below MEDIAN_MIN_RUNS). The
    Maritz-Jarrett error runs high with few runs, by about 1 + 2.4 / n (measured on normal and
    Gumbel samples: 24% at 10 runs, 13% at 20, 5% at 100), and is divided by that."""
    medians, own = np.zeros(k), np.zeros(k)
    for j in range(k):
        values = ys[index == j]
        medians[j] = float(np.median(values))
        n = len(values)
        own[j] = (maritz_jarrett(values) / (1.0 + 2.4 / n)) ** 2 if n >= MEDIAN_MIN_RUNS else math.nan
    return medians, own


@dataclass(frozen=True)
class Runs:
    """Runs grouped by setting, as sufficient statistics on the fit scale.

    `centre` is each setting's mean on the fit scale (the mean of log y in log space, so `y`,
    its value back on y's scale, is the geometric mean there), and `within` the sum of squares
    of its runs about that mean."""

    space: str
    x: np.ndarray
    counts: np.ndarray
    centre: np.ndarray
    within: np.ndarray
    # "mean", or "huber" (robust=True): then centre holds Huber locations, `scale` the shared
    # Huber scale and `location_variance` v, so that a setting's value has variance v / n.
    method: str = "mean"
    scale: Optional[float] = None
    location_variance: Optional[float] = None
    # "median" (summary="median"): centre holds each setting's median on the fit scale and
    # `own_variance` each median's own variance, from its runs (Maritz-Jarrett).
    own_variance: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.space not in SPACES:
            raise ValueError(f"space must be one of {SPACES} (got {self.space!r})")
        lengths = {len(self.x), len(self.counts), len(self.centre), len(self.within)}
        if len(lengths) != 1:
            raise ValueError("x, counts, centre and within must have one value per setting")
        if len(self.x) == 0:
            raise ValueError("no settings")
        if np.any(self.counts < 1) or np.any(self.within < 0):
            raise ValueError("every setting needs at least one run, and sums of squares are >= 0")
        if not (np.all(np.isfinite(self.x)) and np.all(np.isfinite(self.centre))
                and np.all(np.isfinite(self.within))):
            raise ValueError("settings and their summaries must be finite")

    @classmethod
    def from_summaries(cls, x: Sequence[float], counts: Sequence[int], centre: Sequence[float],
                       within: Sequence[float], space: str = "linear") -> "Runs":
        """Runs from each setting's count, mean and sum of squares on the fit scale. A sum that
        rounding alone would leave is none: such runs repeat exactly."""
        order = np.argsort(np.asarray(x, dtype=np.float64), kind="stable")
        counts = np.asarray(counts, dtype=np.int64)[order]
        centre = np.asarray(centre, dtype=np.float64)[order]
        within = np.asarray(within, dtype=np.float64)[order]
        within = np.where(within <= counts * _rounding(np.abs(centre), space) ** 2, 0.0, within)
        return cls(space=space, x=np.asarray(x, dtype=np.float64)[order], counts=counts, centre=centre,
                   within=within)

    @property
    def settings(self) -> int:
        return len(self.x)

    @property
    def n_runs(self) -> int:
        return int(np.sum(self.counts))

    @property
    def dof(self) -> int:
        """Degrees of freedom of the pooled scatter: runs beyond the first at each setting."""
        return int(np.sum(self.counts - 1))

    @property
    def error_dof(self) -> float:
        """The degrees of freedom of the error the tests use: N - K for plain runs; for robust
        runs, N - K times the efficiency of Huber's scale (huber_scale_efficiency)."""
        if self.method == "huber":
            return float(self.dof) * huber_scale_efficiency()
        return float(self.dof)

    @property
    def variance(self) -> Optional[float]:
        """The variance of one run's worth of a setting's value on the fit scale (a setting's
        value has variance variance / n), or None without repeated runs. For plain runs it is the
        pooled variance of one run; for robust runs, v (module docstring)."""
        if self.dof == 0:
            return None
        if self.method == "huber":
            return self.location_variance
        return float(np.sum(self.within) / self.dof)

    @property
    def y(self) -> np.ndarray:
        """Each setting's mean back on y's scale (the geometric mean in log space)."""
        return np.exp(self.centre) if self.space == "log" else self.centre.copy()

    def sigma(self) -> np.ndarray:
        """Each setting's standard error in y's units, as kepler.fit takes it (in log space it
        divides by y, which turns these back into the errors of the log means)."""
        variance = self.variance
        if variance is None or variance <= 0:
            raise ValueError("no pooled scatter: the settings need repeated runs that differ")
        sd = np.sqrt(variance / self.counts)
        return sd * self.y if self.space == "log" else sd

    def homogeneity(self) -> Optional["Homogeneity"]:
        """Bartlett's test that every setting with repeated runs has the same scatter on the
        fit scale. None with fewer than two such settings or a setting whose runs are equal."""
        rows = self.counts >= 2
        if np.sum(rows) < 2:
            return None
        n = self.counts[rows].astype(np.float64)
        s2 = self.within[rows] / (n - 1)
        if np.any(s2 <= 0):
            return None
        k = len(n)
        dof = float(np.sum(n - 1))
        pooled = float(np.sum((n - 1) * s2) / dof)
        statistic = (dof * math.log(pooled) - float(np.sum((n - 1) * np.log(s2))))
        statistic /= 1.0 + (float(np.sum(1.0 / (n - 1))) - 1.0 / dof) / (3.0 * (k - 1))
        smallest, largest = float(np.min(s2)), float(np.max(s2))
        return Homogeneity(statistic=statistic, dof=k - 1, p=float(stats.chi2.sf(statistic, k - 1)),
                           ratio=math.sqrt(largest / smallest))

    def scatter_trend(self, simulations: int = 4000) -> Optional["ScatterTrend"]:
        """Does the runs' scatter follow the setting's mean? The power b of log v = a + b z
        fitted to the settings' variance estimates (module docstring, "Scatter that follows
        the mean"), and the chance of a power this far from 0 if every setting scatters alike,
        by simulating variance estimates under one variance. A directed test: it sees a trend
        more often than Bartlett's test, which asks only whether the settings differ (77%
        against 56% of the time at the 5% level, for constant absolute noise on a signal that
        falls by a factor of three over seven settings with five runs each, fitted in log
        space). None for robust summaries, with fewer than three settings that have repeated
        runs, when the means are on both sides of zero in linear space, or when no runs differ."""
        if self.method != "mean":
            return None
        z = _covariate(self.space, self.centre)
        nu = (self.counts - 1).astype(np.float64)
        if z is None or int(np.sum(nu > 0)) < 3 or not np.sum(self.within) > 0:
            return None
        s2 = np.where(nu > 0, self.within / np.maximum(nu, 1.0), 0.0)
        a, b, zbar = _variance_fit(s2, z, nu)
        szz = float(np.sum(nu * (z - zbar) ** 2))
        if szz <= 1e-12 * float(np.sum(nu)):
            return None
        rng = _seed(self.within)
        chi = np.where(nu > 0, rng.chisquare(np.maximum(nu, 1.0), (simulations, len(z))) / np.maximum(nu, 1.0), 0.0)
        _, b_s, _ = _variance_fit(chi, z, nu)
        p = float((1 + np.sum(np.abs(b_s) >= abs(float(b)) * (1 - 1e-12))) / (simulations + 1))
        return ScatterTrend(power=float(b), stderr=math.sqrt(2.0 / szz), p=p)

    def subset(self, keep: Union[Sequence[bool], np.ndarray]) -> "Runs":
        """Some of the settings. Robust runs keep the scale and v of the whole set."""
        rows = np.asarray(keep, dtype=bool)
        own = None if self.own_variance is None else np.asarray(self.own_variance)[rows]
        return Runs(self.space, self.x[rows], self.counts[rows], self.centre[rows], self.within[rows],
                    self.method, self.scale, self.location_variance, own)

    def to_dict(self) -> dict:
        return {
            "space": self.space,
            "x": self.x.tolist(),
            "counts": self.counts.tolist(),
            "centre": self.centre.tolist(),
            "within": self.within.tolist(),
            "variance": self.variance,
            "dof": self.dof,
            "method": self.method,
            "scale": self.scale,
            "own_variance": None if self.own_variance is None else np.asarray(self.own_variance).tolist(),
        }


@dataclass(frozen=True)
class Homogeneity:
    """Bartlett's test of equal scatter across settings: chi-square `statistic` on `dof`
    degrees of freedom, its p-value, and the ratio of the largest standard deviation to the
    smallest."""

    statistic: float
    dof: int
    p: float
    ratio: float


@dataclass(frozen=True)
class ScatterTrend:
    """How a run's variance follows its setting's mean: the fitted `power` (0: the settings
    scatter alike), its large-sample standard error, and `p`, the chance of a power this far
    from 0 if they do scatter alike."""

    power: float
    stderr: float
    p: float


HUBER_C = 1.345  # 95% of the mean's efficiency when the scatter is normal


def _huber_beta(c: float) -> float:
    """E[min(Z^2, c^2)] for a standard normal Z: what makes Huber's scale match s at the normal."""
    phi, tail = float(stats.norm.pdf(c)), float(stats.norm.sf(c))
    return (1.0 - 2.0 * tail) - 2.0 * c * phi + 2.0 * c * c * tail


def huber_scale_efficiency(c: float = HUBER_C) -> float:
    """The asymptotic efficiency of Huber's Proposal 2 scale relative to the standard deviation,
    for normal scatter: 0.5 / [var(psi(Z)^2) / (2 E[Z^2; |Z| <= c])^2]. 0.66 at c = 1.345.

    A variance built from that scale is as variable as a pooled variance on this share of its
    degrees of freedom, so robust runs use it as their error's degrees of freedom: treating
    Huber's scale as worth N - K made a true law fail its held-out test at the 1% level about
    1.5% of the time with 3 to 5 runs per setting (benchmark/HISTORY.md)."""
    phi, tail = float(stats.norm.pdf(c)), float(stats.norm.sf(c))
    inside = 1.0 - 2.0 * tail
    second = inside - 2.0 * c * phi                                # E[Z^2; |Z| <= c]
    fourth = 3.0 * inside - 2.0 * phi * (c ** 3 + 3.0 * c)         # E[Z^4; |Z| <= c]
    psi4 = fourth + 2.0 * tail * c ** 4                            # E[psi(Z)^4]
    beta = _huber_beta(c)
    return 0.5 / ((psi4 - beta * beta) / (2.0 * second) ** 2)


def _huber(z: np.ndarray, index: np.ndarray, counts: np.ndarray, scale: Optional[float],
           c: float = HUBER_C, tol: float = 1e-12, max_iter: int = 1000):
    """(locations, scale, v) by Huber's Proposal 2 with locations per setting (module
    docstring). With `scale` given it is used as it is and only the locations are found."""
    k = len(counts)
    n = len(z)
    dof = n - k
    m = np.array([np.median(z[index == j]) for j in range(k)])
    informing = counts[index] >= 2
    if scale is not None:
        s = float(scale)
    else:
        r = z - m[index]
        s = float(1.4826 * np.median(np.abs(r[informing]))) if np.any(informing) else 0.0
        if s <= 0 and dof > 0:
            s = float(np.sqrt(np.sum(r ** 2) / dof))
    if not s > 0:
        return m, 0.0, 0.0
    beta = _huber_beta(c)
    for _ in range(max_iter):
        r = z - m[index]
        s_new = s if scale is not None else float(np.sqrt(np.sum(np.minimum(r * r, (c * s) ** 2))
                                                         / (dof * beta)))
        w = c * s_new / np.maximum(np.abs(r), c * s_new)
        m_new = np.bincount(index, weights=w * z, minlength=k) / np.bincount(index, weights=w, minlength=k)
        done = (np.max(np.abs(m_new - m)) <= tol * s_new) and abs(s_new - s) <= tol * s
        m, s = m_new, s_new
        if done:
            break
    if dof <= 0:
        return m, s, 0.0
    u = (z - m[index]) / s
    psi = np.clip(u, -c, c)
    inside = float(np.mean(np.abs(u[informing]) <= c)) if np.any(informing) else 1.0
    inside = max(inside, 1e-12)
    # Huber's small-sample correction (Robust Statistics, 1981, sec. 7.6): the sandwich runs
    # small by K^2, K = 1 + (p / N) var(psi') / mean(psi')^2, with p = k locations and N runs.
    correction = (1.0 + (k / n) * (1.0 - inside) / inside) ** 2
    v = correction * s * s * (float(np.sum(psi * psi)) / dof) / inside ** 2
    return m, s, v


def _rounding(size: np.ndarray, space: str) -> np.ndarray:
    """How far apart the runs of a setting may be and still be one number, rounded: a part in 1e14 of
    the setting's own size, or of the settings' middle one where that is larger. Three runs of 0.1
    have a mean of 0.10000000000000002; a sum of twenty terms taken in another order differs by
    some units in the last place; and what either leaves is no scatter."""
    size = np.asarray(size, dtype=np.float64)
    return ALIKE * np.spacing(np.maximum(size, 1.0 if space == "log" else np.median(size)))


def settings_of(xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the settings, which of them each run was at, how many runs each has). Two x that differ in
    the last digits only, 0.7 and 7 * 0.1, are one setting written in two ways: told apart, they
    would become one in some units and not in others."""
    settings, index, counts = np.unique(xs, return_inverse=True, return_counts=True)
    apart = np.diff(settings) > SPELLING * np.spacing(np.maximum(np.abs(settings[1:]), np.abs(settings[:-1])))
    if np.all(apart):
        return settings, index, counts
    place = np.concatenate([[0], np.cumsum(apart)])
    index = place[index]
    return settings[np.concatenate([[True], apart])], index, np.bincount(index)


def summarise(x: Sequence[float], y: Sequence[float], space: str = "linear", *, robust: bool = False,
              scale: Optional[float] = None, summary: str = "mean") -> Runs:
    """Runs from one row per run: `x` the setting, `y` what the run measured. Rows with the
    same x are runs at one setting. In log space every y must be positive.

    robust=True makes each setting's value a Huber location with a shared scale (module
    docstring); `scale` fixes that scale instead of estimating it, as for runs at held-out
    settings, which are summarised with the fit's scale. summary="median" makes it each
    setting's median, with its own error from its runs ("Medians" in the module docstring)."""
    if summary not in SUMMARIES:
        raise ValueError(f"summary must be one of {SUMMARIES} (got {summary!r})")
    if summary == "median" and robust:
        raise ValueError("a median is robust already: summary=\"median\" without robust=True")
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES} (got {space!r})")
    xs = np.asarray(x, dtype=np.float64).ravel()
    ys = np.asarray(y, dtype=np.float64).ravel()
    if len(xs) != len(ys):
        raise ValueError(f"x has {len(xs)} values but y has {len(ys)}")
    if len(xs) == 0:
        raise ValueError("no runs")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise ValueError("x and y must be finite")
    raw = ys
    if space == "log":
        if np.any(ys <= 0):
            raise ValueError("log space needs every y above zero")
        ys = np.log(ys)
    settings, index, counts = settings_of(xs)
    low, high = np.full(len(settings), np.inf), np.full(len(settings), -np.inf)
    np.minimum.at(low, index, raw)
    np.maximum.at(high, index, raw)
    # (looked at on y itself: the log of y is the less exact the further y is from 1 in its unit)
    size = np.maximum(np.abs(low), np.abs(high))
    alike = high - low <= (ALIKE * np.spacing(size) if space == "log" else _rounding(size, "linear"))
    low = np.log(low) if space == "log" else low
    ys = np.where(alike[index], low[index], ys)
    centre = np.where(alike, low, np.bincount(index, weights=ys) / counts)
    within = np.where(alike, 0.0, np.bincount(index, weights=(ys - centre[index]) ** 2))
    if scale is not None and not robust:
        raise ValueError("a scale is for robust summaries")
    if summary == "median":
        medians, own = _medians(ys, index, len(settings))
        own = np.where(alike & np.isfinite(own), 0.0, own)
        return Runs(space=space, x=settings, counts=counts.astype(np.int64), centre=medians,
                    within=np.maximum(within, 0.0), method="median", own_variance=own)
    if robust:
        locations, s, v = _huber(ys, index, counts, scale)
        return Runs(space=space, x=settings, counts=counts.astype(np.int64), centre=locations,
                    within=np.maximum(within, 0.0), method="huber", scale=s if s > 0 else None,
                    location_variance=v if v > 0 else None)
    return Runs(space=space, x=settings, counts=counts.astype(np.int64), centre=centre,
                within=np.maximum(within, 0.0))


def fit_runs(skeleton: Skeleton, runs: Runs, *, varying: bool = False,
             p0: Optional[Sequence[float]] = None, max_nfev: int = 2000) -> Fit:
    """A law fitted to the settings' means, weighted by their counts, with the pooled scatter
    as its error (see the module docstring). The Fit carries `noise_variance` (s^2, one run's
    variance on the fit scale) and `error_dof` (the degrees of freedom behind it), which
    predict() and heldout_test() use. Without repeated runs that differ, the fit is unweighted
    and both come from the scatter about the law.

    varying=True lets the scatter follow the setting's mean ("Scatter that follows the mean" in
    the module docstring): the constants are the same, their errors come from each setting's own
    variance and so does the law's score (rss, BIC and AICc, at the constants that do best by it),
    and the Fit carries `dispersion_design`, which heldout_test() and lack_of_fit() need."""
    variance = runs.variance
    if varying and runs.method == "huber":
        raise ValueError("varying scatter is for plain means or medians: summarise without robust=True")
    if runs.method == "median":
        _usable_medians(runs)
        own = runs.own_variance * runs.counts
        scale = float(np.median(own[own > 0]))
        sd = np.sqrt(scale / runs.counts)  # count weights: the fit does not depend on the errors
        result = fit(skeleton, runs.x, runs.y, sigma=sd * runs.y if runs.space == "log" else sd,
                     space=runs.space, absolute_sigma=True, inflate=False, p0=p0, max_nfev=max_nfev)
        result = dataclasses.replace(result, noise_variance=None, error_dof=math.inf, noise_unit="median")
        return _with_varying_scatter(result, runs, max_nfev, p0 is None) if result.success else result
    if variance is not None and variance > 0:
        result = fit(skeleton, runs.x, runs.y, sigma=runs.sigma(), space=runs.space,
                     absolute_sigma=True, inflate=False, p0=p0, max_nfev=max_nfev)
        result = dataclasses.replace(result, noise_variance=variance, error_dof=runs.error_dof,
                                     noise_unit="run",
                                     robust_scale=runs.scale if runs.method == "huber" else None)
        if varying and result.success:
            return _with_varying_scatter(result, runs, max_nfev, p0 is None)
        return result
    # No run-to-run scatter to go on: either one run per setting, or repeated runs that all
    # agree (a deterministic experiment). Each setting's mean is one observation, and the
    # scatter about the law stands for its error. With repeats that agree, that scatter belongs
    # to a setting, not to a run, and a held-out test must not divide it by the new counts.
    result = fit(skeleton, runs.x, runs.y, space=runs.space, p0=p0, max_nfev=max_nfev)
    dof = result.n - result.n_constants
    noise = result.rss / dof if dof > 0 and math.isfinite(result.rss) else None
    unit = "run" if np.all(runs.counts == 1) else "setting"
    return dataclasses.replace(result, noise_variance=noise, error_dof=float(max(dof, 0)),
                               noise_unit=unit)


# =============================================================================
# Medians
# =============================================================================

def _usable_medians(runs: Runs) -> None:
    own = runs.own_variance
    if own is None or not np.all(np.isfinite(own)):
        raise ValueError(f"a median's error needs at least {MEDIAN_MIN_RUNS} runs at every setting")
    if not np.any(own > 0):
        raise ValueError("every setting's runs are all alike, so no median has an error to weigh it by")


# =============================================================================
# Scatter that follows the mean
# =============================================================================

SLOPE_LIMIT = 6.0  # the power b is kept within this of zero


def _covariate(space: str, centre: np.ndarray) -> Optional[np.ndarray]:
    """What a setting's variance may follow: the log of its mean on y's scale (the centre itself
    in log space, log |centre| in linear space). None in linear space when the means do not all
    have one sign: a variance that is a power of the mean says nothing across zero."""
    centre = np.asarray(centre, dtype=np.float64)
    if space == "log":
        return centre.copy()
    if not (np.all(centre > 0) or np.all(centre < 0)):
        return None
    return np.log(np.abs(centre))


def _variance_fit(s2, z, nu, iterations: int = 25):
    """(a, b, zbar) of log v = a + b (z - zbar), fitted to each setting's variance estimate s2 on
    nu degrees of freedom at its covariate z by the likelihood of a variance (s2 is v chi2_nu /
    nu): Fisher scoring, whose information does not depend on the estimates. Leading axes of
    s2 are separate problems (the data, or one simulation each). zbar is the nu-weighted mean
    of z, so that a is the log of the pooled variance when b = 0. b stays at 0 with fewer than
    three settings that have repeated runs, or none that differ in z."""
    s2 = np.asarray(s2, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    nu = np.asarray(nu, dtype=np.float64)
    total = float(np.sum(nu))
    zbar = float(np.sum(nu * z) / total)
    zc = z - zbar
    szz = float(np.sum(nu * zc * zc))
    pooled = np.sum(nu * s2, axis=-1) / total
    a = np.log(np.maximum(pooled, 1e-300))
    b = np.zeros_like(a)
    if int(np.sum(nu > 0)) < 3 or szz <= 1e-12 * total:
        return a, b, zbar
    # It starts at one variance everywhere, or at the slope of the logs of the estimates, with the
    # level that goes with it, where that is likelier (its level at zbar is then the lower): over
    # many decades of the mean the first is too far off to be left in so many steps.
    with np.errstate(all="ignore"):
        logs = np.log(np.maximum(s2, 1e-12 * np.max(s2, axis=-1, keepdims=True)))
        slope = np.clip(np.sum(nu * zc * logs, axis=-1) / szz, -SLOPE_LIMIT, SLOPE_LIMIT)
        level = np.log(np.sum(nu * s2 * np.exp(-slope[..., None] * zc), axis=-1) / total)
        likelier = np.isfinite(level) & (level < a)
    a, b = np.where(likelier, level, a), np.where(likelier, slope, b)
    for _ in range(iterations):
        with np.errstate(all="ignore"):
            u = s2 / np.exp(a[..., None] + b[..., None] * zc) - 1.0
        u = np.where(np.isfinite(u), u, 0.0)
        a = a + np.clip(np.sum(nu * u, axis=-1) / total, -1.0, 1.0)
        b = np.clip(b + np.clip(np.sum(nu * zc * u, axis=-1) / szz, -1.0, 1.0), -SLOPE_LIMIT, SLOPE_LIMIT)
    return a, b, zbar


def _function_dof(z, nu, zbar, weights, estimated: bool) -> float:
    """The degrees of freedom of sum_i weights_i v_i with v from the fitted function
    (Satterthwaite, by the delta method): the function's two numbers are worth sum nu at the
    centre of the settings and less away from it."""
    nu = np.asarray(nu, dtype=np.float64)
    total = float(np.sum(nu))
    zc = np.asarray(z, dtype=np.float64) - zbar
    szz = float(np.sum(nu * zc * zc))
    u0 = float(np.sum(weights))
    if not estimated or szz <= 0 or u0 <= 0:
        return total
    lean = float(np.sum(weights * zc)) / u0
    return 1.0 / (1.0 / total + lean * lean / szz)


def _with_varying_scatter(result: Fit, runs: Runs, max_nfev: int, screened: bool) -> Fit:
    """The pooled fit with errors from a variance that follows the setting's mean, scored at the
    constants that do best by those variances. `screened`: the pooled fit was looked at for terms
    that cancel (one started from given constants is not, and neither is its score then)."""
    z = _covariate(runs.space, runs.centre)
    known = z is not None
    counts = runs.counts.astype(np.float64)
    nu, s2 = _variance_estimates(runs)
    zs = z if known else np.zeros(runs.settings)
    a, b, zbar = _variance_fit(s2, zs, nu)
    a, b = float(a), float(b)
    v = np.exp(a + b * (zs - zbar))
    # The constants are the count-weighted fit's, which does not depend on the variances. To
    # first order they move by sum_i influence_i e_i for errors e_i in the settings' means, so
    # their covariance is sum_i (v_i / n_i) influence_i influence_i^T whatever the variances.
    # (Of a law at its limit the settings say nothing in some directions, and which those are, and what the
    # errors are there, is a matter of the variances.)
    per = v / counts
    result = judged_again(result, runs.x, runs.centre, per)
    _, _, g = _on_link(result, [runs.x])
    seen, lost = directions(result)
    influence = _influence(g, counts, seen)
    covariance, root = from_influence(influence, per, lost, result.loose)
    unseen = np.flatnonzero(~(np.diag(covariance) > 0) | ~np.isfinite(np.diag(covariance)))
    if len(unseen):  # a constant that no setting moves, in a fit that is refused
        covariance[unseen], covariance[:, unseen] = 0.0, 0.0
        covariance[unseen, unseen] = np.diag(result.covariance)[unseen]
    if not np.all(np.isfinite(covariance)):  # or one too large for its variance to be held
        result = dataclasses.replace(result, ill_conditioned=True)
    stderr = tuple(float(math.sqrt(c)) if c >= 0 else math.nan for c in np.diag(covariance))
    estimated = bool(b != 0.0)
    tried = _at_its_best(result, runs, per, max_nfev, screened, again=estimated)
    best, rss, sound = _least(tried)
    bic, aicc = information(rss, result.n_obs, result.n_fitted)
    dofs = [_function_dof(zs, nu, zbar, row ** 2 * per, estimated) for row in g @ influence.T]
    design = {"kind": "values", "space": runs.space, "follows_mean": known, "summary": runs.method,
              "z": zs.tolist(), "s2": s2.tolist(), "nu": nu.tolist(), "counts": counts.tolist(),
              "a": a, "b": b, "zbar": zbar, "influence": influence.tolist(),
              "best": [float(v) for v in best], "rss_reported": tried[0][1]}
    return dataclasses.replace(result, covariance=covariance, stderr=stderr, rss=rss, neg2loglik=rss,
                               spread=result.spread if root is None else root,
                               bic=bic, aicc=aicc, error_dof=float(min(dofs)) if dofs else result.error_dof,
                               ill_conditioned=bool(result.ill_conditioned or not sound),
                               message=result.message + ("" if sound or result.ill_conditioned else NOT_SOUND),
                               dispersion_design=design)


NOT_SOUND = ("; its score is best where its terms cancel, where its constants cannot be told apart, or "
             "where the fit did not converge")


def _at_its_best(result: Fit, runs: Runs, per: np.ndarray, max_nfev: int, screened: bool,
                 again: bool) -> List[Tuple[Sequence[float], float, bool]]:
    """(constants, sum of squares by the variances `per` of the settings' means, sound) at the
    reported constants and, when fitted `again` from there by those variances, at the best."""
    def squares(f):
        return float(np.sum((runs.centre - _on_link(f, [runs.x])[1]) ** 2 / per))

    tried = [(result.params, squares(result), not result.ill_conditioned)]
    with np.errstate(all="ignore"):
        weights = 1.0 / np.sqrt(per)
    if again and result.params and np.all(np.isfinite(weights)) and np.all(weights > 0):
        law = result.param_expression, result.param_symbols, result.variables, [runs.x]
        params, ill, _ = _least_squares(*law, runs.y, weights, runs.space, [result.params], max_nfev)
        f = dataclasses.replace(result, params=tuple(params))
        needed = _needed(runs.centre, weights, squares(f), len(params), True, 0.0)
        why = _errors(*law, params, runs.centre, weights, runs.space, 1.0, needed)[1]
        cancel = screened and cancels(result.param_expression, result.param_symbols, params, runs.x, runs.y)
        tried.append((f.params, squares(f), not (ill or why or cancel)))
    return tried


def _least(tried: Sequence[Tuple[Sequence[float], float, bool]]) -> Tuple[Sequence[float], float, bool]:
    """Of (constants, sum of squares, sound) the least sum, and whether the law owes it to sound
    constants: whether some are within a point of it."""
    finite = [t for t in tried if math.isfinite(t[1])]
    if not finite:
        return tried[0]
    constants, least, _ = min(finite, key=lambda t: t[1])
    return constants, least, any(sound and total <= least + 1.0 for _, total, sound in finite)


def _variance_estimates(runs: Runs) -> Tuple[np.ndarray, np.ndarray]:
    """(degrees of freedom, estimate) of each setting's variance of one run's worth: for means
    the runs' scatter on n - 1; for medians n times the median's Maritz-Jarrett variance, worth
    median_error_dof(n)."""
    counts = runs.counts.astype(np.float64)
    if runs.method == "median":
        own = np.asarray(runs.own_variance, dtype=np.float64)
        return median_error_dof(counts), own * counts
    nu = counts - 1.0
    return nu, np.where(nu > 0, runs.within / np.maximum(nu, 1.0), 0.0)


def _design_function(design: dict, new: Optional[Runs] = None):
    """(z, nu, counts, s2) of the fit settings a design records, with the new settings' after
    them when given; z is all zero (one variance everywhere) unless both follow the mean."""
    z = np.asarray(design["z"], dtype=np.float64)
    nu = np.asarray(design["nu"], dtype=np.float64)
    counts = np.asarray(design["counts"], dtype=np.float64)
    s2 = np.asarray(design["s2"], dtype=np.float64)
    if new is None:
        return z, nu, counts, s2
    z_new = _covariate(new.space, new.centre) if design.get("follows_mean", True) else None
    if z_new is None:
        z, z_new = np.zeros(len(z)), np.zeros(new.settings)
    n_new = new.counts.astype(np.float64)
    nu_new, s2_new = _variance_estimates(new)
    return (np.concatenate([z, z_new]), np.concatenate([nu, nu_new]), np.concatenate([counts, n_new]),
            np.concatenate([s2, s2_new]))


def _seed(*scatter) -> np.random.Generator:
    """A generator fixed by the data being tested, so that a test gives the same p twice; and by
    what in them has no unit (how the runs' scatter, given as one or more arrays, is shared out
    over the settings), so that it gives the same p in another."""
    shares = []
    for one in scatter:
        one = np.asarray(one, dtype=np.float64).ravel()
        whole = float(np.sum(one))
        shares.append(np.round(one / whole, 9) if whole > 0 else np.zeros(len(one)))
    data = np.concatenate([*shares, [float(len(s)) for s in shares]]) + 0.0
    return np.random.default_rng(np.frombuffer(data.tobytes(), dtype=np.uint32))


def without_the_open(parts, fitted: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What recorded `parts` (kepler.covariance_parts) say of a law at new settings, a row for each: what its
    prediction there owes to each of the `fitted` settings, the variance that the directions which the data
    only bound add to it, and whether the data say how the curve goes there at all (Fit.gaps)."""
    H = np.atleast_2d(np.asarray(parts, dtype=np.float64)).T
    if H.shape[1] not in (fitted, fitted + 1):
        raise ValueError("predictions, parts and the new settings must agree in size")
    own = H[:, fitted] ** 2 if H.shape[1] > fitted else np.zeros(len(H))
    said = np.isfinite(own)
    return H[:, :fitted], np.where(said, own, 0.0), said


def not_said(where: Sequence[str]) -> str:
    """The note of a held-out test that left settings out."""
    return f"the data do not say how the curve goes at {', '.join(where)}: not tested there"


def over_its_errors(d: np.ndarray, cov: np.ndarray, apart: bool) -> np.ndarray:
    """d^T cov^-1 d, for each of a stack of them. `apart`: with every place brought to its own error first,
    for a law at its limit. The errors of a prediction near a jump can be larger than the others by more than
    a double holds, and a direction that is lost to rounding beside them counts nothing (as in
    heldout_statistic)."""
    if not apart:
        try:
            return np.einsum("...m,...m->...", d, np.linalg.solve(cov, d[..., None])[..., 0])
        except np.linalg.LinAlgError:
            pass
    size = np.sqrt(np.maximum(np.einsum("...ii->...i", cov), 0.0))
    size = np.where(size > 0, size, 1.0)
    back = np.linalg.pinv(cov / size[..., :, None] / size[..., None, :], rcond=1e-13, hermitian=True)
    return np.einsum("...i,...ij,...j->...", d / size, back, d / size)


def varying_heldout_statistic(predicted: Sequence[float], parts, new: Runs, design: dict,
                              simulations: int = 4000) -> "HeldoutTest":
    """The held-out test of a law fitted with fit_runs(..., varying=True), from recorded
    numbers: its predictions at the new settings on the fit scale, their `parts`
    (kepler.covariance_parts: a row per fit setting and one more for a law at its limit, a column
    per new one), the new settings' runs, and the fit's `dispersion_design` ("Scatter that follows
    the mean" in the module docstring). The p comes from `simulations` draws of the whole procedure (0: from F, as if
    the variances were as well known as a pooled one)."""
    centre = np.asarray(predicted, dtype=np.float64).ravel()
    m = new.settings
    if design.get("space", new.space) != new.space:
        raise ValueError(f"the law was fitted in {design.get('space')} space and the runs are in {new.space}")
    wanted = "median" if design.get("summary") == "median" else "mean"
    if new.method != wanted:
        raise ValueError(f"the law was fitted to {wanted}s: summarise the new runs the same way")
    if wanted == "median":
        _usable_medians(new)
    k = len(design["z"])
    H, own, said = without_the_open(parts, k)                         # m x K, m, m
    z, nu, counts, s2 = _design_function(design, new)
    if len(centre) != m or H.shape[0] != m:
        raise ValueError("predictions, parts and the new settings must agree in size")
    total_dof, tested = float(np.sum(nu)), int(np.sum(said))
    reference = f"simulated ({simulations})" if simulations > 0 else f"F({tested}, {max(total_dof - 2, 1):g})"
    if not (np.all(np.isfinite(centre)) and np.all(np.isfinite(H))):
        return HeldoutTest(None, m, None, total_dof, reference,
                           note="a prediction or a measurement is not finite")
    if total_dof <= 0 or not np.sum(nu * s2) > 0:
        return HeldoutTest(None, m, None, total_dof, reference,
                           note="nothing says how uncertain one run is")
    note = "" if tested == m else not_said([f"x = {v:.10g}" for v in new.x[~said]])
    if not tested:
        return HeldoutTest(None, m, None, total_dof, reference, note=note)
    idx = np.arange(m)

    def statistic(a, b, zbar, errors_fit, errors_new):
        per = np.exp(a[..., None] + b[..., None] * (z - zbar)) / counts
        d = errors_new - np.einsum("mk,...k->...m", H, errors_fit)
        cov = np.einsum("mk,...k,jk->...mj", H, per[..., :k], H)
        cov[..., idx, idx] += per[..., k:] + own
        return over_its_errors(d[..., said], cov[..., said, :][..., said], len(parts) > k), cov

    a, b, zbar = _variance_fit(s2, z, nu)
    r = new.centre - centre
    d2, cov = statistic(a, b, zbar, np.zeros(k), r)
    d2 = float(d2)
    estimated = bool(b != 0.0)
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    points = []
    for i in range(m):
        weights = np.zeros(k + m)
        weights[k + i] = 1.0
        q = float(stats.t.ppf(0.975, max(_function_dof(z, nu, zbar, weights, estimated), 1.0)))
        points.append({"x": float(new.x[i]), "observed": float(new.centre[i]), "predicted": float(centre[i]),
                       "residual": float(r[i]), "z": float(r[i] / sd[i]) if sd[i] > 0 and said[i] else None,
                       "inside": bool(abs(r[i]) <= q * sd[i] or not said[i])})
    if simulations <= 0:
        dof = max(total_dof - (2.0 if estimated else 0.0), 1.0)
        return HeldoutTest(d2, tested, float(stats.f.sf(d2 / tested, tested, dof)), dof, reference, points, note)
    # The whole procedure again, in worlds where the law is true and a run's variance is the
    # function fitted to all the runs: each setting's mean drawn about the law, its variance
    # estimate about the function, the function fitted again and d^2 computed as it was.
    rng = _seed(design["s2"], new.within)
    v = np.exp(a + b * (z - zbar))
    errors = rng.standard_normal((simulations, k + m)) * np.sqrt(v / counts)
    chi = np.where(nu > 0, rng.chisquare(np.maximum(nu, 1.0), (simulations, k + m)) / np.maximum(nu, 1.0), 0.0)
    if np.any(own):
        errors[:, k:] += rng.standard_normal((simulations, m)) * np.sqrt(own)
    a_s, b_s, _ = _variance_fit(v * chi, z, nu)
    d2_s, _ = statistic(a_s, b_s, zbar, errors[:, :k], errors[:, k:])
    d2_s = np.where(np.isfinite(d2_s), d2_s, np.inf)
    p = float((1 + np.sum(d2_s >= d2 * (1 - 1e-12))) / (simulations + 1))
    return HeldoutTest(d2, tested, p, total_dof, reference, points, note)


def _varying_lack_of_fit(fit_result: Fit, runs: Runs, law: np.ndarray, design: dict, df1: int,
                         simulations: int = 4000) -> Optional["LackOfFit"]:
    """Lack of fit when the scatter follows the mean: each setting's departure from the law
    over its own variance, with p from simulating the procedure (the means drawn about the
    law, the variance function fitted again)."""
    z, nu, counts, s2 = _design_function(design)
    if len(z) != runs.settings:
        raise ValueError("these are not the runs the law was fitted to")
    a, b, zbar = float(design["a"]), float(design["b"]), float(design["zbar"])
    v = np.exp(a + b * (z - zbar))
    statistic = float(np.sum(counts * (runs.centre - law) ** 2 / v)) / df1
    _, _, g = _on_link(fit_result, [runs.x])
    hat = g @ np.asarray(design["influence"], dtype=np.float64).T      # fitted = hat @ means
    rng = _seed(runs.within)
    errors = rng.standard_normal((simulations, len(z))) * np.sqrt(v / counts)
    left = errors - errors @ hat.T
    chi = np.where(nu > 0, rng.chisquare(np.maximum(nu, 1.0), (simulations, len(z))) / np.maximum(nu, 1.0), 0.0)
    a_s, b_s, _ = _variance_fit(v * chi, z, nu)
    v_s = np.exp(a_s[:, None] + b_s[:, None] * (z - zbar))
    sims = np.sum(counts * left ** 2 / v_s, axis=1) / df1
    p = float((1 + np.sum(sims >= statistic * (1 - 1e-12))) / (simulations + 1))
    return LackOfFit(statistic=statistic, df1=df1, df2=float(np.sum(nu)), p=p)


@dataclass(frozen=True)
class HeldoutTest:
    """A law's predictions at new settings against what was measured there (module docstring).

    `p` is the chance of a d^2 this large or larger if the law is right; `reference` names the
    distribution it comes from. `points` gives each setting's residual, its z (residual over
    its own standard deviation) and whether it lies inside its 95% band. `m`: how many settings
    were tested; those where the data do not say how the curve goes are left out (`note`), and
    have no z."""

    d2: Optional[float]
    m: int
    p: Optional[float]
    dof: Optional[float]
    reference: str
    points: List[dict] = field(default_factory=list)
    note: str = ""

    @property
    def tested(self) -> bool:
        return self.p is not None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def heldout_statistic(predicted: Sequence[float], covariance: Sequence[Sequence[float]],
                      observed: Sequence[float], counts: Sequence[float],
                      noise_variance: Optional[float], error_dof: Optional[float],
                      x: Optional[Sequence[float]] = None,
                      variances: Optional[Sequence[float]] = None) -> HeldoutTest:
    """The held-out test from recorded numbers: predictions and their covariance on the fit
    scale, the new settings' means on that scale and their counts, and the noise variance and
    its degrees of freedom from the fit (see the module docstring). `error_dof` None or
    infinite means the noise variance is known exactly: the chi-square is then used. `variances`
    gives each new setting's own variance instead (errors reported with the measurements, or
    errors in x carried through the law: kepler.fitting.effective_sigma squared). A setting whose
    prediction alone has a variance that is not finite is one where the data do not say how the curve
    goes (predict_covariance): it is left out."""
    centre = np.asarray(predicted, dtype=np.float64).ravel()
    cov = np.atleast_2d(np.asarray(covariance, dtype=np.float64))
    means = np.asarray(observed, dtype=np.float64).ravel()
    n = np.asarray(counts, dtype=np.float64).ravel()
    m = len(means)
    known = error_dof is None or not math.isfinite(error_dof)
    if m == 0:
        return HeldoutTest(None, 0, None, error_dof, "chi2" if known else f"F({m}, {error_dof:g})",
                           note="nothing was measured")
    if len(centre) != m or cov.shape != (m, m) or len(n) != m:
        raise ValueError("predictions, covariance, means and counts must agree in size")
    each = np.eye(m, dtype=bool)
    said = np.isfinite(np.diag(cov)) | ~np.all(np.isfinite(cov) | each, axis=1)
    cov, tested = np.where(each & ~said, 0.0, cov), int(np.sum(said))
    reference = "chi2" if known else f"F({tested or m}, {error_dof:g})"
    if variances is not None:  # each new setting's own variance on the fit scale (errors given)
        own = np.asarray(variances, dtype=np.float64).ravel()
        if len(own) != m or not np.all(np.isfinite(own)) or np.any(own < 0):
            raise ValueError("variances: one finite, non-negative value per new setting")
    elif noise_variance is None or not math.isfinite(noise_variance) or noise_variance < 0:
        return HeldoutTest(None, m, None, error_dof, reference,
                           note="nothing says how uncertain one run is")
    if not known and error_dof <= 0:
        return HeldoutTest(None, m, None, error_dof, reference,
                           note="the noise was estimated with no degrees of freedom left")
    if not (np.all(np.isfinite(centre)) and np.all(np.isfinite(cov)) and np.all(np.isfinite(means))):
        return HeldoutTest(None, m, None, error_dof, reference,
                           note="a prediction or a measurement is not finite")
    where = [f"{m - tested} of the {m} settings"] if x is None else [f"x = {v:.10g}" for v in np.asarray(x)[~said]]
    note = "" if tested == m else not_said(where)
    if not tested:
        return HeldoutTest(None, m, None, error_dof, reference, note=note)
    total = cov + np.diag(own if variances is not None else noise_variance / n)
    r = means - centre
    size = np.sqrt(np.maximum(np.diag(total), 0.0))
    size = np.where(size > 0, size, 1.0)  # each point over its own error: none is dropped for being small
    scaled, apart = total / size / size[:, None], r / size
    with np.errstate(all="ignore"):  # (where a law expects nothing at all, and something was seen)
        d2 = float(apart[said] @ np.linalg.lstsq(scaled[np.ix_(said, said)], apart[said], rcond=None)[0])
    if known:
        p = float(stats.chi2.sf(d2, tested))
        q = float(stats.norm.ppf(0.975))
    else:
        p = float(stats.f.sf(d2 / tested, tested, error_dof))
        q = float(stats.t.ppf(0.975, error_dof))
    sd = np.sqrt(np.maximum(np.diag(total), 0.0))
    points = []
    for i in range(m):
        points.append({
            "x": None if x is None else float(x[i]),
            "observed": float(means[i]),
            "predicted": float(centre[i]),
            "residual": float(r[i]),
            "z": float(r[i] / sd[i]) if sd[i] > 0 and said[i] else None,
            "inside": bool(abs(r[i]) <= q * sd[i] or not said[i]),
        })
    return HeldoutTest(d2=d2, m=tested, p=p, dof=error_dof, reference=reference, points=points, note=note)


def heldout_test(fit_result: Fit, new, **options) -> HeldoutTest:
    """A law fitted by fit_runs against runs at settings it never saw; or, given Tallies, a law
    fitted by kepler.tallies.fit_tally against tallies at new settings; or, given a GroupFit
    from kepler.groups.fit_group_runs, every group's new runs at once (a mapping by group)."""
    from kepler.joint import GroupFit
    from kepler.tallies import Tallies, tally_heldout_test

    if isinstance(new, Tallies):
        return tally_heldout_test(fit_result, new, **options)
    if isinstance(fit_result, GroupFit):
        from kepler.groups import group_heldout_test

        return group_heldout_test(fit_result, new, **options)
    if fit_result.space != new.space:
        raise ValueError(f"the law was fitted in {fit_result.space} space and the runs are in {new.space}")
    if not fit_result.success:
        return HeldoutTest(None, new.settings, None, fit_result.error_dof, "-",
                           note=f"the fit failed: {fit_result.message}")
    robust = getattr(fit_result, "robust_scale", None)
    if robust is not None and (new.method != "huber" or new.scale is None
                               or not math.isclose(new.scale, robust, rel_tol=1e-9)):
        raise ValueError("the law was fitted to robust summaries: summarise the new runs with "
                         "robust=True and scale=fit.robust_scale")
    if robust is None and new.method == "huber":
        raise ValueError("the law was fitted to plain means: summarise the new runs the same way")
    if (fit_result.noise_unit == "median") != (new.method == "median"):
        raise ValueError("the law and the new runs must both be summarised by medians, or neither")
    design = getattr(fit_result, "dispersion_design", None) or {}
    if design.get("kind") == "values":
        from kepler.tallies import covariance_parts

        centre, _ = predict_covariance(fit_result, new.x)
        return varying_heldout_statistic(centre, covariance_parts(fit_result, new.x), new, design,
                                         **options)
    centre, cov = predict_covariance(fit_result, new.x)
    counts = new.counts if fit_result.noise_unit != "setting" else np.ones(new.settings)
    return heldout_statistic(centre, cov, new.centre, counts, fit_result.noise_variance,
                             fit_result.error_dof, x=new.x)


@dataclass(frozen=True)
class LackOfFit:
    """The law's shape against the runs' own scatter: `statistic` ~ F(df1, df2) if it is right."""

    statistic: float
    df1: int
    df2: float
    p: float


def lack_of_fit(fit_result: Fit, runs) -> Optional[LackOfFit]:
    """The classical lack-of-fit test of a law fitted by fit_runs to these runs (or, given
    Tallies, by fit_tally). None when it cannot be made: no repeated runs, no more settings than
    constants, or a failed fit. A direction in the constants that the data only bound (Fit.loose) takes
    up nothing of the scatter, and is none of the constants that are counted off."""
    from kepler.tallies import Tallies, tally_lack_of_fit

    if isinstance(runs, Tallies):
        return tally_lack_of_fit(fit_result, runs)
    variance = runs.variance
    df1 = runs.settings - (fit_result.n_constants - fit_result.loose)
    if variance is None or variance <= 0 or df1 <= 0 or not fit_result.success:
        return None
    if fit_result.space != runs.space:
        raise ValueError(f"the law was fitted in {fit_result.space} space and the runs are in {runs.space}")
    law, _ = predict_covariance(fit_result, runs.x)
    if not np.all(np.isfinite(law)):
        return None
    design = getattr(fit_result, "dispersion_design", None) or {}
    if design.get("kind") == "values":
        return _varying_lack_of_fit(fit_result, runs, law, design, df1)
    ss = float(np.sum(runs.counts * (runs.centre - law) ** 2))
    statistic = ss / df1 / variance
    return LackOfFit(statistic=statistic, df1=df1, df2=runs.error_dof,
                     p=float(stats.f.sf(statistic, df1, runs.error_dof)))
