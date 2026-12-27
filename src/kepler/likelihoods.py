"""
likelihoods.py - What a measurement says about a law's value at each row: the negative log
likelihood of the data given the law's prediction `mu` there, and its derivatives.

    Binomial(successes, trials)         mu = a probability, 0 < mu < 1: survived out of seeds
    Poisson(counts, exposure=1)         mu = a rate per unit of exposure, mu > 0
    CensoredLogNormal(times, censored)  mu = the median time. Each time is log-normal about it,
                                        with one spread s shared by every row and fitted with
                                        the law (a nuisance constant, `log_spread`). A censored
                                        time is a lower bound: the run stopped before the event.

Each gives
    nll(mu, extra)       -ln L, up to a constant that depends on the data alone (so the same
                         for every law fitted to them)
    gradient(mu, extra)  (d nll / d mu per row, d nll / d extra)
    fisher(mu)           the expected information per row, d^2 nll / d mu^2 in expectation,
                         where it has a closed form (None otherwise: the fit then differentiates
                         the gradient)
    saturated()          -ln L of a model with one free value per row, where one exists; the
                         deviance is 2 (nll - saturated), a chi-square-like lack of fit on
                         n - k degrees of freedom
    n_obs                the number of independent observations behind the rows (for counts out
                         of trials, the trials), which a BIC penalty counts

Outside its domain (a probability below 0, a rate or median below 0) a law's -ln L is
continued by the quadratic Taylor expansion of ln at a tiny epsilon, so it stays finite and
smooth and rises steeply: an optimiser that steps outside is pushed back without a crash. The
epsilon is 1e-12 of a probability or of an expected count, which are bare numbers, and of the middle
one of the times, which are not.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import log_ndtr

_EPS = 1e-12
EDGE = 1e-6  # an expected count under this is none
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _xlog(mu: np.ndarray, eps: float = _EPS) -> Tuple[np.ndarray, np.ndarray]:
    """(ln mu, 1/mu) for mu >= eps, continued below eps by ln's second-order expansion."""
    m = np.asarray(mu, dtype=np.float64)
    inside = m >= eps
    safe = np.where(inside, m, eps)
    d = (m - eps) / eps
    value = np.where(inside, np.log(safe), math.log(eps) + d - d * d / 2.0)
    slope = np.where(inside, 1.0 / safe, (1.0 - d) / eps)
    return value, slope


def _below(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(what a value below zero costs, its slope). Where nothing was counted ln m has no weight, and
    without this a rate below zero would be the better the further below it lies. With it the best
    rate there is a hair above zero, where the law is still a rate: also where other settings, with
    ten times the runs, pull it down."""
    under = np.minimum(m - 100.0 * _EPS, 0.0) / _EPS
    return under * under * _EPS / 2.0, under


def _xlogy(k: np.ndarray, p: np.ndarray) -> np.ndarray:
    """k ln p with 0 ln 0 = 0."""
    with np.errstate(all="ignore"):
        return np.where(k > 0, k * np.log(np.where(k > 0, p, 1.0)), 0.0)


def _by_chance(expected: np.ndarray) -> np.ndarray:
    """About how much deviance chance leaves on average where so much is expected: one, or -2 m ln m of a small m."""
    m = np.clip(expected, 1e-300, 1.0)
    return np.minimum(2.0 * m * (1.0 - np.log(m)), 1.0)


def rates_apart(first: np.ndarray, mu: np.ndarray, size: np.ndarray, chance: bool) -> Tuple[np.ndarray, np.ndarray]:
    """(how far the rates `mu`, or probabilities where `chance`, are from the `first` ones, in errors, with so much
    exposure or so many trials behind each; how fast that grows with mu): the root, with the sign of mu - first, of
    twice what ln L is expected to lose if `first` is true. Close to `first` it is their difference over chance's error
    there. Further off it is not: no rate is as far from one at which things happen as that of nothing, while one of
    nothing is only as many events from another as that expects."""
    here = np.clip(first, 0.0, 1.0 if chance else np.inf)
    there = np.clip(mu, 0.0, 1.0 if chance else np.inf)
    with np.errstate(all="ignore"):
        lost = np.where(here > 0, here * np.log(here / np.maximum(there, 1e-300)), 0.0)
        if chance:
            lost = lost + np.where(here < 1, (1.0 - here) * np.log((1.0 - here) / np.maximum(1.0 - there, 1e-17)), 0.0)
            own, var = here * (1.0 - here), there * (1.0 - there)
        else:
            lost, own, var = lost + there - here, here, there
        # (outside of what a rate can be by a millionth of an event is an error off, as for ln L)
        out_of_it, was = size * (mu - there) / EDGE, size * (first - here) / EDGE
        square = 2.0 * size * np.maximum(lost, 0.0) + out_of_it ** 2 - was ** 2
        apart = np.sign(mu - first) * np.sqrt(np.maximum(square, 0.0))
        close = np.sqrt(np.where(size * own > EDGE, size / own, size ** 2))
        slope = (size * (there - here) / var + out_of_it * size / EDGE) / apart
        near = (np.abs(there - here) <= 1e-4 * own) & (out_of_it == was)  # (where the logarithms cancel)
    apart = np.where(near, (there - here) * close, np.where(mu == first, 0.0, apart))
    return apart, np.where(near | ~np.isfinite(slope), close, slope)


def _as_array(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


class Likelihood:
    """Base class: see the module docstring. `extra_names` are nuisance constants the fit
    estimates along with the law's own."""

    name = "likelihood"
    link = "identity"  # the scale on which prediction bands are built: identity, log or logit
    extra_names: Tuple[str, ...] = ()

    def __len__(self) -> int:
        raise NotImplementedError

    @property
    def n_obs(self) -> int:
        return len(self)

    def observed(self) -> np.ndarray:
        """The rows as values of mu (a fraction, a rate, a time), for starting guesses and for
        people's summaries."""
        raise NotImplementedError

    @property
    def size(self) -> Optional[np.ndarray]:
        """How many trials, or how much exposure, is behind each row; None for other data."""
        return None

    def extra_initial(self) -> List[float]:
        return []

    def nll(self, mu: np.ndarray, extra: Sequence[float] = ()) -> float:
        raise NotImplementedError

    def gradient(self, mu: np.ndarray, extra: Sequence[float] = ()) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def fisher(self, mu: np.ndarray) -> Optional[np.ndarray]:
        return None

    def told(self, mu: np.ndarray) -> Optional[np.ndarray]:
        """What each row says of its own mu, for the constants' errors: `fisher`, but at the edge of
        what mu can be (a rate of 0, a probability of 0 or 1) not without limit. A setting where
        nothing happened says that the expected count is under about one, and no more."""
        return self.fisher(mu)

    def by_chance(self, mu: np.ndarray) -> np.ndarray:
        """About how much of the deviance chance leaves in each row: one, but next to nothing where next to nothing is
        expected. Such a row is as it should be however much counts scatter, and says nothing of it."""
        return np.ones(len(self))

    def weight(self, mu: np.ndarray, extra: Sequence[float] = ()) -> np.ndarray:
        """About how much each row says of mu there: `fisher`, or a stand-in where it has no closed
        form. For the constants' natural units, not for their errors."""
        return self.fisher(mu)

    def extra_sizes(self) -> np.ndarray:
        """The natural units of the nuisance constants."""
        return np.zeros(0)

    def saturated(self) -> Optional[float]:
        return None

    def subset(self, rows: np.ndarray) -> "Likelihood":
        """The same likelihood for some of the rows (a boolean mask or indices)."""
        raise NotImplementedError

    def simulate(self, mu: np.ndarray, rng: np.random.Generator, extra: Sequence[float] = ()) -> "Likelihood":
        """Data drawn from this likelihood at mu, with the same design (trials, exposure, the
        censoring points)."""
        raise NotImplementedError

    def expected(self, mu: np.ndarray, extra: Sequence[float] = ()) -> "Likelihood":
        """The noise-free ("Asimov") data at mu, with the same design."""
        raise NotImplementedError


class Binomial(Likelihood):
    """`successes` out of `trials` at each row; mu is the probability of a success."""

    name = "binomial"
    link = "logit"

    def __init__(self, successes: Sequence[float], trials: Sequence[float]):
        k = _as_array(successes, "successes")
        n = np.broadcast_to(_as_array(trials, "trials"), k.shape).astype(np.float64)
        if len(n) != len(k):
            raise ValueError(f"successes has {len(k)} rows but trials has {len(n)}")
        if np.any(n <= 0):
            raise ValueError("every row needs at least one trial")
        if np.any(k < 0) or np.any(k > n):
            raise ValueError("successes must lie between 0 and the trials")
        self.k, self.n = k, n

    def __len__(self) -> int:
        return len(self.k)

    @property
    def n_obs(self) -> int:
        return int(round(float(np.sum(self.n))))

    def observed(self) -> np.ndarray:
        return self.k / self.n

    @property
    def size(self) -> np.ndarray:
        return self.n

    def nll(self, mu, extra=()):
        p = np.asarray(mu, dtype=np.float64)
        lp, _ = _xlog(p)
        lq, _ = _xlog(1.0 - p)
        outside = self.n * (_below(p)[0] + _below(1.0 - p)[0])
        return float(-np.sum(self.k * lp + (self.n - self.k) * lq) + np.sum(outside))

    def gradient(self, mu, extra=()):
        p = np.asarray(mu, dtype=np.float64)
        _, dp = _xlog(p)
        _, dq = _xlog(1.0 - p)
        outside = self.n * (_below(p)[1] - _below(1.0 - p)[1])
        return -(self.k * dp - (self.n - self.k) * dq) + outside, np.zeros(0)

    def fisher(self, mu):
        p = np.clip(np.asarray(mu, dtype=np.float64), 1e-9, 1.0 - 1e-9)
        return self.n / (p * (1.0 - p))

    def told(self, mu):
        p = np.clip(np.asarray(mu, dtype=np.float64), 0.0, 1.0)
        rare = self.n * p * (1.0 - p)  # expected successes, or failures, when either is rare
        return self.n ** 2 / np.where(rare > EDGE, rare, 1.0)

    def by_chance(self, mu):
        p = np.asarray(mu, dtype=np.float64)
        return _by_chance(self.n * np.minimum(p, 1.0 - p))

    def saturated(self):
        p = self.k / self.n
        return float(-np.sum(_xlogy(self.k, p) + _xlogy(self.n - self.k, 1.0 - p)))

    def subset(self, rows):
        return Binomial(self.k[rows], self.n[rows])

    def simulate(self, mu, rng, extra=()):
        p = np.clip(np.asarray(mu, dtype=np.float64), 0.0, 1.0)
        return Binomial(rng.binomial(self.n.astype(np.int64), p).astype(np.float64), self.n)

    def expected(self, mu, extra=()):
        return Binomial(self.n * np.clip(np.asarray(mu, dtype=np.float64), 0.0, 1.0), self.n)


class Poisson(Likelihood):
    """`counts` at each row over `exposure` (1 by default); mu is the rate per unit exposure."""

    name = "poisson"
    link = "log"

    def __init__(self, counts: Sequence[float], exposure: Optional[Sequence[float]] = None):
        c = _as_array(counts, "counts")
        e = np.ones_like(c) if exposure is None else np.broadcast_to(
            _as_array(exposure, "exposure"), c.shape).astype(np.float64)
        if np.any(c < 0):
            raise ValueError("counts cannot be negative")
        if np.any(e <= 0):
            raise ValueError("every exposure must be positive")
        self.c, self.e = c, e

    def __len__(self) -> int:
        return len(self.c)

    def observed(self) -> np.ndarray:
        return self.c / self.e

    @property
    def size(self) -> np.ndarray:
        return self.e

    def nll(self, mu, extra=()):
        m = np.asarray(mu, dtype=np.float64) * self.e
        lm, _ = _xlog(m)
        return float(np.sum(m - self.c * lm + _below(m)[0]))

    def gradient(self, mu, extra=()):
        m = np.asarray(mu, dtype=np.float64) * self.e
        _, dm = _xlog(m)
        return (1.0 - self.c * dm + _below(m)[1]) * self.e, np.zeros(0)

    def fisher(self, mu):
        # (by the expected count, which has no unit)
        return self.e ** 2 / np.maximum(np.asarray(mu, dtype=np.float64) * self.e, _EPS)

    def told(self, mu):
        m = np.asarray(mu, dtype=np.float64) * self.e
        return self.e ** 2 / np.where(m > EDGE, m, 1.0)

    def by_chance(self, mu):
        return _by_chance(np.asarray(mu, dtype=np.float64) * self.e)

    def saturated(self):
        return float(np.sum(self.c - _xlogy(self.c, self.c)))

    def subset(self, rows):
        return Poisson(self.c[rows], self.e[rows])

    def simulate(self, mu, rng, extra=()):
        m = np.maximum(np.asarray(mu, dtype=np.float64), 0.0) * self.e
        return Poisson(rng.poisson(m).astype(np.float64), self.e)

    def expected(self, mu, extra=()):
        return Poisson(np.maximum(np.asarray(mu, dtype=np.float64), 0.0) * self.e, self.e)


class CensoredLogNormal(Likelihood):
    """`times` at each row, log-normal about the median mu with spread s = exp(log_spread);
    where `censored` is true the time is a lower bound (the event had not happened yet)."""

    name = "censored_lognormal"
    link = "log"
    extra_names = ("log_spread",)

    def __init__(self, times: Sequence[float], censored: Optional[Sequence[bool]] = None,
                 caps: Optional[Sequence[float]] = None):
        t = _as_array(times, "times")
        if np.any(t <= 0):
            raise ValueError("every time (or bound) must be positive")
        cens = np.zeros(len(t), dtype=bool) if censored is None else np.asarray(censored, dtype=bool).ravel()
        if len(cens) != len(t):
            raise ValueError(f"times has {len(t)} rows but censored has {len(cens)}")
        self.t, self.cens = t, cens
        self.log_t = np.log(t)
        self.eps = _EPS * float(np.median(t)) if len(t) else _EPS
        # Where each run would have stopped (for simulating the same design): a censored row's
        # own bound, and no limit for an event unless `caps` says otherwise.
        self.caps = np.where(cens, t, np.inf) if caps is None else np.broadcast_to(
            np.asarray(caps, dtype=np.float64), t.shape).copy()

    def __len__(self) -> int:
        return len(self.t)

    @property
    def n_events(self) -> int:
        return int(np.sum(~self.cens))

    def observed(self) -> np.ndarray:
        return self.t

    def extra_initial(self) -> List[float]:
        events = self.log_t[~self.cens]
        spread = float(np.std(events)) if len(events) > 1 else 0.5
        return [math.log(max(spread, 0.05))]

    def extra_sizes(self) -> np.ndarray:
        return np.array([1.0 / math.sqrt(2.0 * max(self.n_events, 1))])

    def weight(self, mu, extra=(0.0,)):
        _, dlm = _xlog(mu, self.eps)
        return (dlm / np.exp(extra[0])) ** 2

    def _z(self, mu, extra):
        lm, dlm = _xlog(mu, self.eps)
        with np.errstate(all="ignore"):  # a step tried by the solver may take the spread anywhere
            s = float(np.exp(extra[0]))
            return (self.log_t - lm) / s, dlm, s

    def nll(self, mu, extra=(0.0,)):
        z, _, _ = self._z(mu, extra)
        u = ~self.cens
        events = np.sum(float(extra[0]) + 0.5 * z[u] ** 2 + self.log_t[u] + _HALF_LOG_2PI)
        bounds = -np.sum(log_ndtr(-z[self.cens]))
        return float(events + bounds)

    def gradient(self, mu, extra=(0.0,)):
        z, dlm, s = self._z(mu, extra)
        dz = np.where(self.cens, 0.0, z)
        c = self.cens
        if np.any(c):
            # d/dz of -ln Phi(-z): the hazard phi(z) / Phi(-z), computed in logs.
            dz[c] = np.exp(-0.5 * z[c] ** 2 - _HALF_LOG_2PI - log_ndtr(-z[c]))
        d_mu = dz * (-dlm / s)
        d_log_s = float(np.sum(np.where(c, 0.0, 1.0)) - np.sum(dz * z))
        return d_mu, np.array([d_log_s])

    def subset(self, rows):
        return CensoredLogNormal(self.t[rows], self.cens[rows], self.caps[rows])

    def simulate(self, mu, rng, extra=(0.0,)):
        s = math.exp(float(extra[0]))
        draw = np.asarray(mu, dtype=np.float64) * np.exp(s * rng.standard_normal(len(self.t)))
        return CensoredLogNormal(np.minimum(draw, self.caps), draw >= self.caps, self.caps)

    def expected(self, mu, extra=(0.0,)):
        raise ValueError("a censored likelihood has no noise-free data set; use simulations")


def make(likelihood: str, y, *, trials=None, exposure=None, censored=None) -> Likelihood:
    """The likelihood named `likelihood` ("binomial", "poisson", "censored") for data y."""
    if likelihood == "binomial":
        if trials is None:
            raise ValueError("a binomial fit needs trials (y is the successes)")
        return Binomial(y, trials)
    if likelihood == "poisson":
        return Poisson(y, exposure)
    if likelihood in ("censored", "censored_lognormal"):
        return CensoredLogNormal(y, censored)
    raise ValueError(f"unknown likelihood {likelihood!r}; known: gaussian, binomial, poisson, censored")
