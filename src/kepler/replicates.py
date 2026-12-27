"""
replicates.py - Error bars from the spread between replicates, not from the scatter about a curve.

A replicate is one whole run (a seed): its curve over time, or its value at every setting. The
points of one replicate are correlated (a soup that starts dense stays dense for a while), so a
mean curve's scatter about a law understates the uncertainty of the law's constants, and its
chi-square overstates the evidence between laws. Resampling whole replicates keeps that
correlation (the bootstrap over seeds):

    fit_replicates(law, x, Y)       Y holds one row per replicate. The law is fitted to the mean
                                    curve; its constants' covariance, error bars and percentile
                                    intervals come from refitting resamples of the replicates.
    compare_replicates(laws, x, Y)  how often each law is chosen (lowest BIC within the Occam
                                    window) across the same resamples. A verdict the seeds
                                    support holds in nearly every resample; one that flips is
                                    not settled, whatever a single fit's BIC says.

Seeded: the same call gives the same numbers. The mean curve is fitted with each point weighted
by its standard error over replicates (floored at a tenth of the median, so that points every
replicate agrees on, such as a shared starting density, do not take infinite weight). The constants'
covariance is the one that gives the law's curve the spread of the resampled curves where it was
measured; their intervals are percentiles of the resampled constants themselves. Of a law at its limit
(kepler.fitting) both also take in the other curves that go through the mean curve's points as well.
"""
from __future__ import annotations

import dataclasses
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from kepler.fitting import Fit, _jsonable, _on_link, at_its_limit, directions, fit, fitted_again, from_influence
from kepler.fitting import intervals as _intervals
from kepler.laws import Law
from kepler.ranking import OCCAM_WINDOW, Ranking, rank
from kepler.runs import ALIKE
from kepler.solve import lengths


def _matrix(x, Y) -> Tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim != 2 or Y_arr.shape[1] != len(x_arr):
        raise ValueError(f"Y must hold one row of {len(x_arr)} values per replicate (got shape {Y_arr.shape})")
    if Y_arr.shape[0] < 2:
        raise ValueError("the spread between replicates needs at least two of them")
    if not np.all(np.isfinite(Y_arr)) or not np.all(np.isfinite(x_arr)):
        raise ValueError("x and Y must be finite")
    return x_arr, Y_arr


def _mean_and_error(Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = Y.mean(axis=0)
    sem = Y.std(axis=0, ddof=1) / math.sqrt(Y.shape[0])
    size = np.max(np.abs(Y), axis=0)
    sem = np.where(np.ptp(Y, axis=0) <= ALIKE * np.spacing(np.maximum(size, np.median(size))), 0.0, sem)
    positive = sem[sem > 0]
    floor = 0.1 * float(np.median(positive)) if len(positive) else float(np.max(np.abs(mean))) or 1.0
    return mean, np.maximum(sem, floor)


def _covariance_of_the_curve(base: Fit, x: np.ndarray, samples: np.ndarray):
    """The covariance of the constants that gives the law, about its fit, the spread that the
    resampled curves have at the settings; and its root, as kepler.fitting.from_influence gives it. The
    constants' own spread would not: a power law's amplitude is its value where x is 1, and far from there it
    is large and bent, in step with the exponent's."""
    curves = []
    for params in samples:
        _, link, _ = _on_link(dataclasses.replace(base, params=tuple(params)), [x])
        curves.append(link)
    curves = np.asarray(curves)
    curves = curves[np.all(np.isfinite(curves), axis=1)]
    _, _, g = _on_link(base, [x])
    if len(curves) < 2 or not np.all(np.isfinite(g)):
        return np.full((g.shape[1],) * 2, np.inf), None
    seen, lost = directions(base)
    seen = np.eye(g.shape[1]) if seen is None else seen
    g = g @ seen
    size = lengths(g)
    size = np.where(np.isfinite(size) & (size > 0), size, 1.0)
    back = seen @ (np.linalg.pinv(g / size) / size[:, None])
    moved = (curves - curves.mean(axis=0)) @ back.T
    return from_influence(moved, np.full(len(curves), 1.0 / (len(curves) - 1)), lost, base.loose)


@dataclass(eq=False)
class ReplicateFit:
    """The law fitted to the mean curve, with constants' errors from resampled replicates.
    `fit` carries the bootstrap covariance, so kepler.predict gives seed-to-seed bands."""

    fit: Fit
    replicates: int
    resamples: int  # resamples whose fit succeeded
    naive_stderr: Tuple[float, ...]  # the fit's own error bars, which assume independent points
    intervals: Dict[str, Tuple[float, float]]  # percentile intervals at `level`
    level: float
    samples: np.ndarray = field(repr=False)  # constants from each resample

    def value(self, name: str) -> float:
        return self.fit.value(name)

    def error(self, name: str) -> float:
        return self.fit.error(name)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable({
            "fit": self.fit.to_dict(),
            "replicates": self.replicates,
            "resamples": self.resamples,
            "naive_stderr": dict(zip(self.fit.param_names, self.naive_stderr)),
            "intervals": {k: list(v) for k, v in self.intervals.items()},
            "level": self.level,
        })


def _resample(Y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return Y[rng.integers(0, Y.shape[0], Y.shape[0])]


def fit_replicates(
    skeleton: Union[str, Law],
    x: Sequence[float],
    Y: Sequence[Sequence[float]],
    space: str = "linear",
    *,
    resamples: int = 200,
    seed: int = 0,
    level: float = 0.95,
) -> ReplicateFit:
    """Fit `skeleton` to the mean of the replicates `Y` (one row each), with the covariance of
    its constants over `resamples` bootstrap resamples of whole replicates."""
    x_arr, Y_arr = _matrix(x, Y)
    mean, err = _mean_and_error(Y_arr)
    base = fit(skeleton, x_arr, mean, sigma=err, space=space)
    if not base.success:
        return ReplicateFit(base, Y_arr.shape[0], 0, base.stderr, {}, level, np.zeros((0, base.n_constants)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        m, e = _mean_and_error(_resample(Y_arr, rng))
        try:
            f = fitted_again(base, x_arr, m, e)
        except ValueError:
            continue
        if f.success and np.all(np.isfinite(f.params)):
            draws.append(f.params)
    samples = np.asarray(draws, dtype=np.float64).reshape(-1, base.n_constants)
    k, root = base.n_constants, None
    if len(samples) >= max(10, 2 * k):
        cov, root = _covariance_of_the_curve(base, x_arr, samples)
        tail = (1.0 - level) / 2.0 * 100.0
        low, high = np.percentile(samples, [tail, 100.0 - tail], axis=0)
        intervals = {p: (float(lo), float(hi)) for p, lo, hi in zip(base.param_names, low, high)}
        message = f"{base.message}; errors from {len(samples)} resamples of {Y_arr.shape[0]} replicates"
    else:
        cov = np.full((k, k), np.inf)
        intervals = {}
        message = f"{base.message}; too few resamples could be fitted ({len(samples)}) for error bars"
    stderr = tuple(float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov))
    boot = dataclasses.replace(base, covariance=cov, stderr=stderr, message=message, error_scale=math.nan,
                               spread=base.spread if root is None else root)
    if intervals and at_its_limit(boot):
        intervals = {p: (min(lo, intervals[p][0]), max(hi, intervals[p][1]))
                     for p, (lo, hi) in _intervals(boot, level).items()}
    return ReplicateFit(boot, Y_arr.shape[0], len(samples), base.stderr, intervals, level, samples)


@dataclass
class ReplicateComparison:
    """Each law's share of the resamples in which it was chosen, and the ranking on all the data."""

    shares: Dict[str, float]  # law -> share of resamples it won (None counted as "none")
    best: Optional[str]  # the law chosen most often
    share: float  # its share
    resamples: int
    ranking: Ranking = field(repr=False)  # on the mean of every replicate

    def to_dict(self) -> Dict[str, Any]:
        return {"shares": self.shares, "best": self.best, "share": self.share, "resamples": self.resamples,
                "ranking": self.ranking.to_dict()}


def compare_replicates(
    laws: Sequence[Union[str, Law]],
    x: Sequence[float],
    Y: Sequence[Sequence[float]],
    space: str = "linear",
    *,
    resamples: int = 200,
    seed: int = 0,
    occam_window: float = OCCAM_WINDOW,
) -> ReplicateComparison:
    """How often each law is chosen across bootstrap resamples of the replicates."""
    x_arr, Y_arr = _matrix(x, Y)
    mean, err = _mean_and_error(Y_arr)
    full = [fit(law, x_arr, mean, sigma=err, space=space) for law in laws]
    ranking = rank(full, occam_window=occam_window)
    rng = np.random.default_rng(seed)
    wins: Counter = Counter()
    for _ in range(resamples):
        m, e = _mean_and_error(_resample(Y_arr, rng))
        fits: List[Fit] = []
        for law, f0 in zip(laws, full):
            try:
                fits.append(fitted_again(f0, x_arr, m, e) if f0.success else fit(law, x_arr, m, sigma=e, space=space))
            except ValueError:
                fits.append(fit(law, x_arr, m, sigma=e, space=space))
        r = rank(fits, occam_window=occam_window)
        wins[r.best.name if r.best else "none"] += 1
    shares = {f.name: wins.get(f.name, 0) / resamples for f in full}
    if wins.get("none"):
        shares["none"] = wins["none"] / resamples
    best = max(shares, key=shares.get) if shares else None
    return ReplicateComparison(shares, best, shares.get(best, 0.0) if best else 0.0, resamples, ranking)
