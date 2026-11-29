"""
tallies.py - Counts and successes from repeated runs: laws for rates and probabilities, with
error bars that allow for runs varying more than chance alone, and tests that allow for how
few runs there are.

Two kinds of tally, one row per run:

    successes   k successes out of t trials (t = 1, the default: a yes/no outcome); the law
                gives the probability of a success at x (kepler.PROBABILITY_LAWS)
    counts      c events over an exposure e (1 by default: a time, an area, a volume); the law
                gives the rate at x

    tallies = tally(x, y, kind="successes", trials=None)
    f = fit_tally("logistic_p", tallies)      # binomial or Poisson maximum likelihood
    heldout_test(f, new_tallies)              # predictions against settings it never saw
    lack_of_fit(f, tallies)                   # the law against each setting's tally

The model. Given the law, a run's successes are binomial (its counts Poisson), with the variance
multiplied by a dispersion phi shared by every setting: runs that vary more than chance alone
(seeds of a simulation each with a rate of its own, batches of a material) have phi > 1, and
treating their tallies as plain binomial or Poisson makes every error bar too short.

The dispersion. phi is estimated from the runs at each setting against their own setting's
pooled proportion (rate): Pearson's chi-square on N - K degrees of freedom, the pure error of
counts, so it depends on no law. Runs of a single trial carry no information about it (a yes/no
outcome cannot vary more than chance, and independent yes/no runs add up to an exact binomial),
and nor does a setting whose runs all came out alike (all successes, all failures, all zero
counts). With no information phi is 1, the binomial or Poisson variance taken as exact, and the
tests use the chi-square; with phi estimated they use F on its degrees of freedom, as
kepler.runs does with a pooled variance.

Fitting. The law is fitted by maximum likelihood to each setting's totals (successes out of
trials, counts over exposure: sufficient for the binomial and the Poisson), with Kepler's
binomial or Poisson likelihood. With phi estimated, the constants' covariance is multiplied by
phi and the log-likelihood divided by it before BIC (quasi-likelihood), so that runs that vary
more do not make every difference between laws look more decisive.

The held-out test. At new settings the law predicts the probabilities (rates) mu, with a
covariance C on that scale (the delta method from the logit or log scale). The new settings'
proportions (k / t, or c / e) differ from the predictions by r; under the law r has covariance
C + phi diag(mu (1 - mu) / t) (phi mu / e for counts), the variances taken at the predictions,
so that a tally of zero needs no special case and everything but the new tallies is fixed
before they are measured. d^2 = r^T (C + phi D)^-1 r. Its p is found by simulation: the law's
predictions drawn with their uncertainty on the logit (log) scale, phi from its sampling
distribution when estimated, and the runs at each new setting drawn about them (binomial or
Poisson; beta-binomial or negative binomial when phi > 1). The chi-square (or F) is a poor
guide where few events are expected, as at a probability near 0 or 1: there it made a true
logistic law fail at the 1% level 9% of the time with 20 yes/no runs per setting. A law that predicts a rate below zero,
or a probability outside 0 to 1, where tallies were measured has failed: p = 0.

What this does not handle. Lack of fit uses the normal approximation (Pearson's chi-square),
which is approximate where few events are expected. The dispersion is one number for every
setting, so the variance is taken to grow in proportion to the mean (clumped events, batches of
mixed quality). Where it grows faster, as when each run has a rate of its own drawn about the
law (a negative binomial of fixed shape: variance mu + mu^2 / k), phi from settings with low
rates is too small for settings with high ones; benchmark/tallies.py measures that too.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy import stats

from kepler.fitting import Fit, Skeleton, fit, information, predict_covariance

KINDS = ("successes", "counts")


@dataclass(frozen=True)
class Tallies:
    """Runs grouped by setting: each setting's total (successes, or counts), its size (trials,
    or exposure), its number of runs, and the Pearson chi-square of its runs about its own
    pooled proportion where that tells anything about the dispersion (`informative`)."""

    kind: str
    x: np.ndarray
    runs: np.ndarray
    total: np.ndarray
    size: np.ndarray
    pearson: np.ndarray
    informative: np.ndarray

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS} (got {self.kind!r})")
        lengths = {len(self.x), len(self.runs), len(self.total), len(self.size), len(self.pearson),
                   len(self.informative)}
        if len(lengths) != 1 or len(self.x) == 0:
            raise ValueError("every field needs one value per setting, and there must be one")
        if np.any(self.size <= 0) or np.any(self.total < 0):
            raise ValueError("sizes must be positive and totals not negative")
        if self.kind == "successes" and np.any(self.total > self.size):
            raise ValueError("a setting cannot have more successes than trials")

    @classmethod
    def from_summaries(cls, kind: str, x, runs, total, size, pearson, informative) -> "Tallies":
        order = np.argsort(np.asarray(x, dtype=np.float64), kind="stable")
        pick = lambda v, t: np.asarray(v, dtype=t)[order]  # noqa: E731
        return cls(kind, pick(x, np.float64), pick(runs, np.int64), pick(total, np.float64),
                   pick(size, np.float64), pick(pearson, np.float64), pick(informative, bool))

    @property
    def settings(self) -> int:
        return len(self.x)

    @property
    def proportion(self) -> np.ndarray:
        """Each setting's pooled proportion of successes, or rate of counts."""
        return self.total / self.size

    @property
    def dof(self) -> int:
        """Degrees of freedom of the dispersion: runs beyond the first at informative settings."""
        return int(np.sum((self.runs - 1)[self.informative]))

    @property
    def dispersion(self) -> Optional[float]:
        """phi from the runs (module docstring), or None when they tell nothing about it."""
        if self.dof == 0:
            return None
        return float(np.sum(self.pearson[self.informative]) / self.dof)

    @property
    def error_dof(self) -> float:
        """The degrees of freedom of the error the tests use: the dispersion's, or infinite
        (the chi-square) when phi is fixed at 1."""
        return float(self.dof) if self.dispersion is not None else math.inf

    def to_dict(self) -> dict:
        return {"kind": self.kind, "x": self.x.tolist(), "runs": self.runs.tolist(),
                "total": self.total.tolist(), "size": self.size.tolist(),
                "dispersion": self.dispersion, "dof": self.dof}


def _pearson(kind: str, values: np.ndarray, sizes: np.ndarray):
    """(chi-square, informative) of one setting's runs about its pooled proportion (rate)."""
    if len(values) < 2:
        return 0.0, False
    p = float(np.sum(values) / np.sum(sizes))
    if kind == "successes":
        if not 0.0 < p < 1.0 or np.all(sizes == 1):
            return 0.0, False
        expected = sizes * p
        return float(np.sum((values - expected) ** 2 / (expected * (1.0 - p)))), True
    if p <= 0.0:
        return 0.0, False
    expected = sizes * p
    return float(np.sum((values - expected) ** 2 / expected)), True


def tally(x: Sequence[float], y: Sequence[float], kind: str = "successes", *,
          trials: Optional[Sequence[float]] = None,
          exposure: Optional[Sequence[float]] = None) -> Tallies:
    """Tallies from one row per run: `x` the setting, `y` the run's successes (out of `trials`,
    1 by default) or counts (over `exposure`, 1 by default). Rows with the same x are runs at
    one setting."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS} (got {kind!r})")
    xs = np.asarray(x, dtype=np.float64).ravel()
    ys = np.asarray(y, dtype=np.float64).ravel()
    if len(xs) != len(ys) or len(xs) == 0:
        raise ValueError("x and y need one value per run, and there must be one")
    other = trials if kind == "successes" else exposure
    if kind == "successes" and exposure is not None or kind == "counts" and trials is not None:
        raise ValueError("trials go with successes, exposure with counts")
    sizes = np.ones_like(ys) if other is None else np.broadcast_to(
        np.asarray(other, dtype=np.float64), ys.shape).astype(np.float64)
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(np.isfinite(sizes))):
        raise ValueError("x, y and the trials or exposure must be finite")
    if np.any(sizes <= 0) or np.any(ys < 0):
        raise ValueError("trials and exposure must be positive, and tallies not negative")
    if kind == "successes" and np.any(ys > sizes):
        raise ValueError("a run cannot have more successes than trials")
    settings, index, runs = np.unique(xs, return_inverse=True, return_counts=True)
    total = np.bincount(index, weights=ys)
    size = np.bincount(index, weights=sizes)
    pearson, informative = [], []
    for j in range(len(settings)):
        chi2, informs = _pearson(kind, ys[index == j], sizes[index == j])
        pearson.append(chi2)
        informative.append(informs)
    return Tallies(kind, settings, runs.astype(np.int64), total, size, np.array(pearson),
                   np.array(informative, dtype=bool))


def fit_tally(skeleton: Skeleton, tallies: Tallies, *, p0: Optional[Sequence[float]] = None,
              max_nfev: int = 2000) -> Fit:
    """A law for the probability (rate) fitted by maximum likelihood to each setting's totals,
    with the dispersion from the runs (module docstring). The Fit carries `noise_variance` =
    phi and `noise_unit` = "dispersion" when phi was estimated, and `error_dof` its degrees of
    freedom (infinite when phi is 1)."""
    if tallies.kind == "successes":
        result = fit(skeleton, tallies.x, tallies.total, likelihood="binomial", trials=tallies.size,
                     p0=p0, max_nfev=max_nfev)
    else:
        result = fit(skeleton, tallies.x, tallies.total, likelihood="poisson", exposure=tallies.size,
                     p0=p0, max_nfev=max_nfev)
    phi = tallies.dispersion
    if phi is None or not result.success:
        return dataclasses.replace(result, noise_variance=1.0, error_dof=math.inf,
                                   noise_unit="dispersion")
    phi = max(phi, 1e-12)
    neg2 = result.neg2loglik / phi
    bic, aicc = information(neg2, result.n_obs, result.n_fitted)
    inf = tallies.informative
    design = {"runs": tallies.runs[inf].tolist(), "each": (tallies.size[inf] / tallies.runs[inf]).tolist(),
              "proportion": tallies.proportion[inf].tolist(), "kind": tallies.kind}
    return dataclasses.replace(
        result,
        covariance=result.covariance * phi,
        stderr=tuple(float(e * math.sqrt(phi)) for e in result.stderr),
        neg2loglik=neg2, bic=bic, aicc=aicc,
        noise_variance=phi, error_dof=float(tallies.dof), noise_unit="dispersion",
        dispersion_design=design,
    )


def _response(fit_result: Fit, x) -> tuple:
    """(mu, its covariance) on the probability (rate) scale, from the link scale."""
    centre, cov = predict_covariance(fit_result, x)
    if fit_result.likelihood == "binomial":
        mu = 1.0 / (1.0 + np.exp(-centre))
        slope = mu * (1.0 - mu)
    else:
        mu = np.exp(centre)
        slope = mu
    return mu, cov * np.outer(slope, slope)


def _check(fit_result: Fit, tallies: Tallies) -> None:
    expected = {"successes": "binomial", "counts": "poisson"}[tallies.kind]
    if fit_result.likelihood != expected:
        raise ValueError(f"these tallies are {tallies.kind}, and the law was fitted with a "
                         f"{fit_result.likelihood} likelihood")


def tally_heldout_test(fit_result: Fit, new: Tallies, simulations: int = 4000):
    """The law's predicted probabilities (rates) against new settings' tallies (module
    docstring): a kepler.runs.HeldoutTest. Its p comes from `simulations` draws of the tallies
    under the law (0: from the chi-square or F, the normal approximation)."""
    from kepler.runs import HeldoutTest, heldout_statistic

    _check(fit_result, new)
    if not fit_result.success:
        return HeldoutTest(None, new.settings, None, fit_result.error_dof, "-",
                           note=f"the fit failed: {fit_result.message}")
    centre, cov_link = predict_covariance(fit_result, new.x)
    phi = fit_result.noise_variance if fit_result.noise_variance is not None else 1.0
    dof = fit_result.error_dof if fit_result.error_dof is not None else math.inf
    return tally_heldout_statistic(new.kind, centre, cov_link, new, phi, dof, simulations,
                                   design=getattr(fit_result, "dispersion_design", None))


def tally_heldout_statistic(kind: str, centre, cov_link, new: Tallies, dispersion: float,
                            error_dof: float, simulations: int = 4000, design: Optional[dict] = None):
    """The held-out test from recorded numbers (module docstring): the law's predictions on the
    logit (successes) or log (counts) scale with their covariance, the new settings' tallies,
    the dispersion and its degrees of freedom, and the fit settings' design (fit_tally's
    Fit.dispersion_design), from which the dispersion's sampling distribution is simulated."""
    from kepler.runs import HeldoutTest, heldout_statistic

    if new.kind != kind:
        raise ValueError(f"these tallies are {new.kind}, and the law is for {kind}")
    centre = np.asarray(centre, dtype=np.float64).ravel()
    cov_link = np.atleast_2d(np.asarray(cov_link, dtype=np.float64))
    if kind == "successes":
        mu = 1.0 / (1.0 + np.exp(-centre))
        slope = mu * (1.0 - mu)
    else:
        mu = np.exp(centre)
        slope = mu
    cov = cov_link * np.outer(slope, slope)
    impossible = ~np.isfinite(mu) | (mu < 0) | ((mu > 1) if new.kind == "successes" else False)
    if np.any(impossible):
        where = ", ".join(f"{v:g}" for v in new.x[impossible])
        what = "a probability outside 0 to 1" if new.kind == "successes" else "a rate below zero"
        return HeldoutTest(math.inf, new.settings, 0.0, error_dof, "impossible",
                           note=f"the law predicts {what} at x = {where}")
    phi, dof = float(dispersion), float(error_dof)
    if new.kind == "successes":
        own = phi * mu * (1.0 - mu) / new.size
    else:
        own = phi * mu / new.size
    test = heldout_statistic(mu, cov, new.proportion, np.ones(new.settings), None, dof, x=new.x,
                             variances=own)
    if not test.tested or simulations <= 0:
        return test
    p = _simulated_p(new, centre, cov_link, mu, cov + np.diag(own), test.d2, phi, dof, simulations,
                     design)
    return dataclasses.replace(test, p=p, reference=f"simulated ({simulations})")


def _dispersion_draws(kind: str, design: Optional[dict], phi: float, dof: float, simulations: int,
                      rng: np.random.Generator) -> np.ndarray:
    """Draws of the dispersion for the held-out simulation, as (the dispersion the runs are
    drawn with, the factor the predictions' covariance is scaled by). With the fit settings' design, its
    sampling distribution is simulated: runs drawn at each informative setting about its pooled
    proportion with the estimated dispersion, the dispersion estimated from them again, and the
    ratio used as a pivot (phi / (phi* / phi)). Pearson's estimate from runs that vary more than
    chance has a longer tail than a chi-square's, which made a true law fail at the 1% level up
    to 2.4% of the time with 3 runs per setting (benchmark/tallies.py). Without a design, the
    chi-square on the dispersion's degrees of freedom."""
    if not (math.isfinite(dof) and dof > 0):
        return np.ones(simulations), np.ones(simulations)
    if not design or not design.get("runs"):
        scale = dof / rng.chisquare(dof, simulations)
        return np.maximum(phi * scale, 1.0), scale
    truth = max(phi, 1.0)
    chi2 = np.zeros(simulations)
    informative_dof = np.zeros(simulations)
    for runs, each, prop in zip(design["runs"], design["each"], design["proportion"]):
        runs = int(runs)
        draws = _draw_runs(kind, np.full(simulations, prop), np.full(simulations, truth), runs, each, rng)
        sizes = np.full((simulations, runs), max(int(round(each)), 1) if kind == "successes" else each)
        pooled = draws.sum(axis=1) / sizes.sum(axis=1)
        if kind == "successes":
            ok = (pooled > 0) & (pooled < 1)
            expected = sizes * pooled[:, None]
            var = expected * (1 - pooled[:, None])
        else:
            ok = pooled > 0
            expected = sizes * pooled[:, None]
            var = expected
        with np.errstate(all="ignore"):
            x2 = np.where(ok, np.sum((draws - expected) ** 2 / np.where(var > 0, var, 1.0), axis=1), 0.0)
        chi2 += x2
        informative_dof += np.where(ok, runs - 1, 0)
    with np.errstate(all="ignore"):
        estimate = np.where(informative_dof > 0, chi2 / np.maximum(informative_dof, 1), truth)
    ratio = np.clip(estimate / truth, 1e-6, None)
    return np.maximum(phi / ratio, 1.0), 1.0 / ratio


def _draw_runs(kind, mean, phis, runs, each, rng):
    """Each run's tally at one setting, for each simulation (rows), about `mean` with
    dispersion `phis` (beta-binomial or negative binomial above 1)."""
    s = len(mean)
    if kind == "successes":
        t = max(int(round(each)), 1)
        p = np.broadcast_to(np.clip(mean, 0.0, 1.0)[:, None], (s, runs)).copy()
        extra = (phis > 1.0) & (t > 1)
        if np.any(extra):
            rho = np.clip((phis[extra] - 1.0) / (t - 1), 1e-9, 0.999)[:, None]
            m = np.clip(mean[extra], 1e-12, 1 - 1e-12)[:, None]
            a = np.broadcast_to(m * (1 - rho) / rho, (len(rho), runs))
            b = np.broadcast_to((1 - m) * (1 - rho) / rho, (len(rho), runs))
            p[extra] = rng.beta(a, b)
        return rng.binomial(t, p).astype(float)
    lam = np.broadcast_to((np.clip(mean, 0.0, None) * each)[:, None], (s, runs)).copy()
    out = rng.poisson(lam).astype(float)
    extra = phis > 1.0
    if np.any(extra):
        size = np.clip(lam[extra] / (phis[extra, None] - 1.0), 1e-9, None)
        out[extra] = rng.negative_binomial(size, size / (size + lam[extra])).astype(float)
    return out


def _simulated_p(new: Tallies, centre, cov_link, mu, total, d2, phi, dof, simulations, design) -> float:
    """The chance of a d^2 at least this large if the law is right, by simulation: the law's
    predictions drawn with their uncertainty on the logit (log) scale, phi from its sampling
    distribution when it was estimated, and each setting's runs drawn about them (binomial or
    Poisson, beta-binomial or negative binomial with phi > 1). The normal approximation fails
    where few events are expected, as at a probability near 0 or 1 (benchmark/tallies.py)."""
    seed = np.frombuffer(np.concatenate([centre, new.total, new.size]).tobytes(), dtype=np.uint32)
    rng = np.random.default_rng(seed)
    vals, vecs = np.linalg.eigh((cov_link + cov_link.T) / 2.0)
    root = vecs * np.sqrt(np.clip(vals, 0.0, None))
    phis, scale = _dispersion_draws(new.kind, design, phi, dof, simulations, rng)
    # the constants are as uncertain as the dispersion each draw supposes: their covariance was
    # estimated with phi, so it scales with phi* / phi
    eta = centre + (rng.standard_normal((simulations, len(centre))) @ root.T) * np.sqrt(scale)[:, None]
    drawn = 1.0 / (1.0 + np.exp(-eta)) if new.kind == "successes" else np.exp(eta)
    props = np.empty_like(drawn)
    for j in range(new.settings):
        runs, size = int(new.runs[j]), float(new.size[j])
        props[:, j] = _draw_runs(new.kind, drawn[:, j], phis, runs, size / runs, rng).sum(axis=1) / size
    inverse = np.linalg.pinv(total)
    r = props - mu
    d2_sim = np.einsum("si,ij,sj->s", r, inverse, r)
    return float((1 + np.sum(d2_sim >= d2 * (1 - 1e-12))) / (simulations + 1))


def _response(fit_result: Fit, x) -> tuple:
    """(mu, its covariance) on the probability (rate) scale, from the link scale."""
    centre, cov = predict_covariance(fit_result, x)
    if fit_result.likelihood == "binomial":
        mu = 1.0 / (1.0 + np.exp(-centre))
        slope = mu * (1.0 - mu)
    else:
        mu = np.exp(centre)
        slope = mu
    return mu, cov * np.outer(slope, slope)


def _check(fit_result: Fit, tallies: Tallies) -> None:
    expected = {"successes": "binomial", "counts": "poisson"}[tallies.kind]
    if fit_result.likelihood != expected:
        raise ValueError(f"these tallies are {tallies.kind}, and the law was fitted with a "
                         f"{fit_result.likelihood} likelihood")


def tally_heldout_test(fit_result: Fit, new: Tallies, simulations: int = 4000):
    """The law's predicted probabilities (rates) against new settings' tallies (module
    docstring): a kepler.runs.HeldoutTest. Its p comes from `simulations` draws of the tallies
    under the law (0: from the chi-square or F, the normal approximation)."""
    from kepler.runs import HeldoutTest, heldout_statistic

    _check(fit_result, new)
    if not fit_result.success:
        return HeldoutTest(None, new.settings, None, fit_result.error_dof, "-",
                           note=f"the fit failed: {fit_result.message}")
    centre, cov_link = predict_covariance(fit_result, new.x)
    phi = fit_result.noise_variance if fit_result.noise_variance is not None else 1.0
    dof = fit_result.error_dof if fit_result.error_dof is not None else math.inf
    return tally_heldout_statistic(new.kind, centre, cov_link, new, phi, dof, simulations,
                                   design=getattr(fit_result, "dispersion_design", None))


def tally_heldout_statistic(kind: str, centre, cov_link, new: Tallies, dispersion: float,
                            error_dof: float, simulations: int = 4000, design: Optional[dict] = None):
    """The held-out test from recorded numbers (module docstring): the law's predictions on the
    logit (successes) or log (counts) scale with their covariance, the new settings' tallies,
    the dispersion and its degrees of freedom, and the fit settings' design (fit_tally's
    Fit.dispersion_design), from which the dispersion's sampling distribution is simulated."""
    from kepler.runs import HeldoutTest, heldout_statistic

    if new.kind != kind:
        raise ValueError(f"these tallies are {new.kind}, and the law is for {kind}")
    centre = np.asarray(centre, dtype=np.float64).ravel()
    cov_link = np.atleast_2d(np.asarray(cov_link, dtype=np.float64))
    if kind == "successes":
        mu = 1.0 / (1.0 + np.exp(-centre))
        slope = mu * (1.0 - mu)
    else:
        mu = np.exp(centre)
        slope = mu
    cov = cov_link * np.outer(slope, slope)
    impossible = ~np.isfinite(mu) | (mu < 0) | ((mu > 1) if new.kind == "successes" else False)
    if np.any(impossible):
        where = ", ".join(f"{v:g}" for v in new.x[impossible])
        what = "a probability outside 0 to 1" if new.kind == "successes" else "a rate below zero"
        return HeldoutTest(math.inf, new.settings, 0.0, error_dof, "impossible",
                           note=f"the law predicts {what} at x = {where}")
    phi, dof = float(dispersion), float(error_dof)
    if new.kind == "successes":
        own = phi * mu * (1.0 - mu) / new.size
    else:
        own = phi * mu / new.size
    test = heldout_statistic(mu, cov, new.proportion, np.ones(new.settings), None, dof, x=new.x,
                             variances=own)
    if not test.tested or simulations <= 0:
        return test
    p = _simulated_p(new, centre, cov_link, mu, cov + np.diag(own), test.d2, phi, dof, simulations,
                     design)
    return dataclasses.replace(test, p=p, reference=f"simulated ({simulations})")


def _dispersion_draws(kind: str, design: Optional[dict], phi: float, dof: float, simulations: int,
                      rng: np.random.Generator) -> np.ndarray:
    """Draws of the dispersion for the held-out simulation, as (the dispersion the runs are
    drawn with, the factor the predictions' covariance is scaled by). With the fit settings' design, its
    sampling distribution is simulated: runs drawn at each informative setting about its pooled
    proportion with the estimated dispersion, the dispersion estimated from them again, and the
    ratio used as a pivot (phi / (phi* / phi)). Pearson's estimate from runs that vary more than
    chance has a longer tail than a chi-square's, which made a true law fail at the 1% level up
    to 2.4% of the time with 3 runs per setting (benchmark/tallies.py). Without a design, the
    chi-square on the dispersion's degrees of freedom."""
    if not (math.isfinite(dof) and dof > 0):
        return np.ones(simulations), np.ones(simulations)
    if not design or not design.get("runs"):
        scale = dof / rng.chisquare(dof, simulations)
        return np.maximum(phi * scale, 1.0), scale
    truth = max(phi, 1.0)
    chi2 = np.zeros(simulations)
    informative_dof = np.zeros(simulations)
    for runs, each, prop in zip(design["runs"], design["each"], design["proportion"]):
        runs = int(runs)
        draws = _draw_runs(kind, np.full(simulations, prop), np.full(simulations, truth), runs, each, rng)
        sizes = np.full((simulations, runs), max(int(round(each)), 1) if kind == "successes" else each)
        pooled = draws.sum(axis=1) / sizes.sum(axis=1)
        if kind == "successes":
            ok = (pooled > 0) & (pooled < 1)
            expected = sizes * pooled[:, None]
            var = expected * (1 - pooled[:, None])
        else:
            ok = pooled > 0
            expected = sizes * pooled[:, None]
            var = expected
        with np.errstate(all="ignore"):
            x2 = np.where(ok, np.sum((draws - expected) ** 2 / np.where(var > 0, var, 1.0), axis=1), 0.0)
        chi2 += x2
        informative_dof += np.where(ok, runs - 1, 0)
    with np.errstate(all="ignore"):
        estimate = np.where(informative_dof > 0, chi2 / np.maximum(informative_dof, 1), truth)
    ratio = np.clip(estimate / truth, 1e-6, None)
    return np.maximum(phi / ratio, 1.0), 1.0 / ratio


def _draw_runs(kind, mean, phis, runs, each, rng):
    """Each run's tally at one setting, for each simulation (rows), about `mean` with
    dispersion `phis` (beta-binomial or negative binomial above 1)."""
    s = len(mean)
    if kind == "successes":
        t = max(int(round(each)), 1)
        p = np.broadcast_to(np.clip(mean, 0.0, 1.0)[:, None], (s, runs)).copy()
        extra = (phis > 1.0) & (t > 1)
        if np.any(extra):
            rho = np.clip((phis[extra] - 1.0) / (t - 1), 1e-9, 0.999)[:, None]
            m = np.clip(mean[extra], 1e-12, 1 - 1e-12)[:, None]
            a = np.broadcast_to(m * (1 - rho) / rho, (len(rho), runs))
            b = np.broadcast_to((1 - m) * (1 - rho) / rho, (len(rho), runs))
            p[extra] = rng.beta(a, b)
        return rng.binomial(t, p).astype(float)
    lam = np.broadcast_to((np.clip(mean, 0.0, None) * each)[:, None], (s, runs)).copy()
    out = rng.poisson(lam).astype(float)
    extra = phis > 1.0
    if np.any(extra):
        size = np.clip(lam[extra] / (phis[extra, None] - 1.0), 1e-9, None)
        out[extra] = rng.negative_binomial(size, size / (size + lam[extra])).astype(float)
    return out


def _simulated_p(new: Tallies, centre, cov_link, mu, total, d2, phi, dof, simulations, design) -> float:
    """The chance of a d^2 at least this large if the law is right, by simulation: the law's
    predictions drawn with their uncertainty on the logit (log) scale, phi from its sampling
    distribution when it was estimated, and each setting's runs drawn about them (binomial or
    Poisson, beta-binomial or negative binomial with phi > 1). The normal approximation fails
    where few events are expected, as at a probability near 0 or 1 (benchmark/tallies.py)."""
    seed = np.frombuffer(np.concatenate([centre, new.total, new.size]).tobytes(), dtype=np.uint32)
    rng = np.random.default_rng(seed)
    vals, vecs = np.linalg.eigh((cov_link + cov_link.T) / 2.0)
    root = vecs * np.sqrt(np.clip(vals, 0.0, None))
    phis, scale = _dispersion_draws(new.kind, design, phi, dof, simulations, rng)
    # the constants are as uncertain as the dispersion each draw supposes: their covariance was
    # estimated with phi, so it scales with phi* / phi
    eta = centre + (rng.standard_normal((simulations, len(centre))) @ root.T) * np.sqrt(scale)[:, None]
    drawn = 1.0 / (1.0 + np.exp(-eta)) if new.kind == "successes" else np.exp(eta)
    props = np.empty_like(drawn)
    for j in range(new.settings):
        runs, size = int(new.runs[j]), float(new.size[j])
        props[:, j] = _draw_runs(new.kind, drawn[:, j], phis, runs, size / runs, rng).sum(axis=1) / size
    inverse = np.linalg.pinv(total)
    r = props - mu
    d2_sim = np.einsum("si,ij,sj->s", r, inverse, r)
    return float((1 + np.sum(d2_sim >= d2 * (1 - 1e-12))) / (simulations + 1))


def _draw_setting(kind, mean, phis, runs, each, rng):
    """One setting's total over its runs, for each simulation (rows)."""
    s = len(mean)
    if kind == "successes":
        t = max(int(round(each)), 1)
        extra = (phis > 1.0) & (t > 1)
        total = rng.binomial(t * runs, np.clip(mean, 0.0, 1.0)).astype(float)
        if np.any(extra):
            rho = np.clip((phis[extra] - 1.0) / (t - 1), 1e-9, 0.999)
            m = np.clip(mean[extra], 1e-12, 1 - 1e-12)[:, None]
            a, b = m * (1 - rho[:, None]) / rho[:, None], (1 - m) * (1 - rho[:, None]) / rho[:, None]
            p_runs = rng.beta(np.broadcast_to(a, (len(rho), runs)), np.broadcast_to(b, (len(rho), runs)))
            total[extra] = rng.binomial(t, p_runs).sum(axis=1)
        return total
    lam = np.clip(mean, 0.0, None) * each
    total = rng.poisson(lam * runs).astype(float)
    extra = phis > 1.0
    if np.any(extra):
        size = np.clip(lam[extra] / (phis[extra] - 1.0), 1e-9, None)[:, None]
        p_nb = size / (size + lam[extra][:, None])
        total[extra] = rng.negative_binomial(np.broadcast_to(size, (len(size), runs)),
                                             np.broadcast_to(p_nb, (len(size), runs))).sum(axis=1)
    return total


def tally_lack_of_fit(fit_result: Fit, tallies: Tallies):
    """Pearson's chi-square of each setting's tally against the law, over phi: a
    kepler.runs.LackOfFit (statistic per degree of freedom; df2 infinite when phi is 1)."""
    from kepler.runs import LackOfFit

    _check(fit_result, tallies)
    df1 = tallies.settings - fit_result.n_constants
    if df1 <= 0 or not fit_result.success:
        return None
    mu, _ = _response(fit_result, tallies.x)
    expected = tallies.size * mu
    var = expected * (1.0 - mu) if tallies.kind == "successes" else expected
    if np.any(var <= 0):
        return None
    chi2 = float(np.sum((tallies.total - expected) ** 2 / var))
    phi = fit_result.noise_variance if fit_result.noise_variance is not None else 1.0
    dof = fit_result.error_dof if fit_result.error_dof is not None else math.inf
    statistic = chi2 / df1 / phi
    p = float(stats.chi2.sf(chi2, df1)) if math.isinf(dof) else float(stats.f.sf(statistic, df1, dof))
    return LackOfFit(statistic=statistic, df1=df1, df2=dof, p=p)
