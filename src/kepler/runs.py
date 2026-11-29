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
settings is independent of every setting's mean.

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

What this does not handle. Scatter that changes with x on the fit scale (`Runs.homogeneity`
tests for it), and settings that vary beyond their runs, such as a day-to-day effect shared by
every run at one setting: pure error cannot see it, and a true law then fails lack of fit and
its held-out test.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

import numpy as np
from scipy import stats

from kepler.fitting import Fit, Skeleton, fit, predict_covariance

SPACES = ("linear", "log")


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
        """Runs from each setting's count, mean and sum of squares on the fit scale."""
        order = np.argsort(np.asarray(x, dtype=np.float64), kind="stable")
        return cls(space=space, x=np.asarray(x, dtype=np.float64)[order],
                   counts=np.asarray(counts, dtype=np.int64)[order],
                   centre=np.asarray(centre, dtype=np.float64)[order],
                   within=np.asarray(within, dtype=np.float64)[order])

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

    def subset(self, keep: Union[Sequence[bool], np.ndarray]) -> "Runs":
        """Some of the settings. Robust runs keep the scale and v of the whole set."""
        rows = np.asarray(keep, dtype=bool)
        return Runs(self.space, self.x[rows], self.counts[rows], self.centre[rows], self.within[rows],
                    self.method, self.scale, self.location_variance)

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
        w = np.minimum(1.0, c * s_new / np.maximum(np.abs(r), 1e-300))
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


def summarise(x: Sequence[float], y: Sequence[float], space: str = "linear", *, robust: bool = False,
              scale: Optional[float] = None) -> Runs:
    """Runs from one row per run: `x` the setting, `y` what the run measured. Rows with the
    same x are runs at one setting. In log space every y must be positive.

    robust=True makes each setting's value a Huber location with a shared scale (module
    docstring); `scale` fixes that scale instead of estimating it, as for runs at held-out
    settings, which are summarised with the fit's scale."""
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
    if space == "log":
        if np.any(ys <= 0):
            raise ValueError("log space needs every y above zero")
        ys = np.log(ys)
    settings, index, counts = np.unique(xs, return_inverse=True, return_counts=True)
    centre = np.bincount(index, weights=ys) / counts
    within = np.bincount(index, weights=(ys - centre[index]) ** 2)
    if scale is not None and not robust:
        raise ValueError("a scale is for robust summaries")
    if robust:
        locations, s, v = _huber(ys, index, counts, scale)
        return Runs(space=space, x=settings, counts=counts.astype(np.int64), centre=locations,
                    within=np.maximum(within, 0.0), method="huber", scale=s if s > 0 else None,
                    location_variance=v if v > 0 else None)
    return Runs(space=space, x=settings, counts=counts.astype(np.int64), centre=centre,
                within=np.maximum(within, 0.0))


def fit_runs(skeleton: Skeleton, runs: Runs, *, p0: Optional[Sequence[float]] = None,
             max_nfev: int = 2000) -> Fit:
    """A law fitted to the settings' means, weighted by their counts, with the pooled scatter
    as its error (see the module docstring). The Fit carries `noise_variance` (s^2, one run's
    variance on the fit scale) and `error_dof` (the degrees of freedom behind it), which
    predict() and heldout_test() use. Without repeated runs that differ, the fit is unweighted
    and both come from the scatter about the law."""
    variance = runs.variance
    if variance is not None and variance > 0:
        result = fit(skeleton, runs.x, runs.y, sigma=runs.sigma(), space=runs.space,
                     absolute_sigma=True, inflate=False, p0=p0, max_nfev=max_nfev)
        return dataclasses.replace(result, noise_variance=variance, error_dof=runs.error_dof,
                                   noise_unit="run",
                                   robust_scale=runs.scale if runs.method == "huber" else None)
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


@dataclass(frozen=True)
class HeldoutTest:
    """A law's predictions at new settings against what was measured there (module docstring).

    `p` is the chance of a d^2 this large or larger if the law is right; `reference` names the
    distribution it comes from. `points` gives each setting's residual, its z (residual over
    its own standard deviation) and whether it lies inside its 95% band."""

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
    errors in x carried through the law: kepler.fitting.effective_sigma squared)."""
    centre = np.asarray(predicted, dtype=np.float64).ravel()
    cov = np.atleast_2d(np.asarray(covariance, dtype=np.float64))
    means = np.asarray(observed, dtype=np.float64).ravel()
    n = np.asarray(counts, dtype=np.float64).ravel()
    m = len(means)
    known = error_dof is None or not math.isfinite(error_dof)
    reference = "chi2" if known else f"F({m}, {error_dof:g})"
    if m == 0:
        return HeldoutTest(None, 0, None, error_dof, reference, note="nothing was measured")
    if len(centre) != m or cov.shape != (m, m) or len(n) != m:
        raise ValueError("predictions, covariance, means and counts must agree in size")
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
    total = cov + np.diag(own if variances is not None else noise_variance / n)
    r = means - centre
    d2 = float(r @ np.linalg.lstsq(total, r, rcond=None)[0])
    if known:
        p = float(stats.chi2.sf(d2, m))
        q = float(stats.norm.ppf(0.975))
    else:
        p = float(stats.f.sf(d2 / m, m, error_dof))
        q = float(stats.t.ppf(0.975, error_dof))
    sd = np.sqrt(np.maximum(np.diag(total), 0.0))
    points = []
    for i in range(m):
        points.append({
            "x": None if x is None else float(x[i]),
            "observed": float(means[i]),
            "predicted": float(centre[i]),
            "residual": float(r[i]),
            "z": float(r[i] / sd[i]) if sd[i] > 0 else None,
            "inside": bool(abs(r[i]) <= q * sd[i]),
        })
    return HeldoutTest(d2=d2, m=m, p=p, dof=error_dof, reference=reference, points=points)


def heldout_test(fit_result: Fit, new, **options) -> HeldoutTest:
    """A law fitted by fit_runs against runs at settings it never saw; or, given Tallies, a law
    fitted by kepler.tallies.fit_tally against tallies at new settings."""
    from kepler.tallies import Tallies, tally_heldout_test

    if isinstance(new, Tallies):
        return tally_heldout_test(fit_result, new, **options)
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
    constants, or a failed fit."""
    from kepler.tallies import Tallies, tally_lack_of_fit

    if isinstance(runs, Tallies):
        return tally_lack_of_fit(fit_result, runs)
    variance = runs.variance
    df1 = runs.settings - fit_result.n_constants
    if variance is None or variance <= 0 or df1 <= 0 or not fit_result.success:
        return None
    if fit_result.space != runs.space:
        raise ValueError(f"the law was fitted in {fit_result.space} space and the runs are in {runs.space}")
    law, _ = predict_covariance(fit_result, runs.x)
    if not np.all(np.isfinite(law)):
        return None
    ss = float(np.sum(runs.counts * (runs.centre - law) ** 2))
    statistic = ss / df1 / variance
    return LackOfFit(statistic=statistic, df1=df1, df2=runs.error_dof,
                     p=float(stats.f.sf(statistic, df1, runs.error_dof)))
