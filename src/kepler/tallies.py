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
more do not make every difference between laws look more decisive. What the settings only bound, of a
law at its limit (kepler.fitting), is asked again with errors that are larger by as much.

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
logistic law fail at the 1% level 9% of the time with 20 yes/no runs per setting. A law that predicts
a rate below zero, or a probability outside 0 to 1, where tallies were measured has failed: p = 0. Where
the data do not say how the curve goes (Fit.gaps, as in kepler.runs) a new setting is left out.

Counts whose dispersion grows. Runs that each have a rate of their own, drawn about the law,
give counts whose variance grows with the square of the mean (a negative binomial: variance
mu + mu^2 / k), so that their dispersion grows with the count. For counts the dispersion is
therefore a line in a run's expected count m, D(m) = phi + psi m, fitted to each setting's
Pearson estimate at its mean count per run (psi = 0 is the one dispersion above; phi = 1 the
negative binomial). The law's constants are the Poisson fit's, which does not depend on the
dispersion; their covariance is the sandwich A^-1 (sum D_i M_i g_i g_i^T) A^-1, linear in each
setting's dispersion, and laws are ranked by the Poisson log-likelihood with each setting's
part over its D (at the Poisson fit's constants, which are not quite the best for that score: it
hardly matters unless D differs a great deal between the settings; "Scatter that follows the
mean" in kepler.runs says where it does). In the held-out test the function is fitted again to the
fit settings' runs and the new settings' runs together, so that the new settings' variances come
from a function fitted over counts as large as theirs and not extended to them: with few runs
the slope is too uncertain to extend (a first version did, and a true law still failed four
times too often). The predictions stay as they were fixed; only the measurements' own error
uses the measurements' scatter. The p comes from simulating that whole procedure: in each
simulated world runs are drawn at every setting, the law is fitted to them again (one step from
the fitted constants) and the dispersion estimated again, and each world's dispersion is itself
drawn from what the runs leave open about it (_bootstrap_p says why each of these matters).

What this does not handle. Lack of fit uses the normal approximation (Pearson's chi-square),
which is approximate where few events are expected. For successes the dispersion is one number
for every setting. For counts it is a line in the expected count, which covers a variance in
proportion to the mean and one with a term in its square; a variance that follows the mean in
some other way, or follows x and not the mean, is not modelled.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy import stats

from kepler.fitting import (Fit, Skeleton, _influence, _on_link, _variable_symbols, directions, fit,
                            at_its_limit, from_influence, information, loose_errors, own_scale, predict_covariance,
                            rate_of, tallied_again)
from kepler.likelihoods import EDGE, make
from kepler.refine import gradient_fn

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

    @property
    def mean_run(self) -> np.ndarray:
        """Each setting's mean tally per run (for counts: the mean count of one run)."""
        return self.total / self.runs

    def subset(self, keep) -> "Tallies":
        """Some of the settings."""
        rows = np.asarray(keep, dtype=bool)
        return Tallies(self.kind, *(getattr(self, name)[rows] for name in (
            "x", "runs", "total", "size", "pearson", "informative")))

    def dispersion_function(self, growing: bool = True) -> Optional[tuple]:
        """(phi, psi) of the dispersion D(m) = phi + psi m, m a run's expected count, from the
        runs (module docstring); None when they tell nothing about it. psi is 0 for successes,
        with `growing` False, and with fewer than three informative settings."""
        if self.dof == 0:
            return None
        inf = self.informative
        if self.kind != "counts" or not growing or int(np.sum(inf)) < 3:
            return float(self.dispersion), 0.0
        nu = (self.runs[inf] - 1).astype(np.float64)
        phi, psi = _dispersion_fit((self.pearson[inf] / nu)[None, :], self.mean_run[inf][None, :],
                                   nu[None, :])
        return float(phi[0]), float(psi[0])

    def to_dict(self) -> dict:
        return {"kind": self.kind, "x": self.x.tolist(), "runs": self.runs.tolist(),
                "total": self.total.tolist(), "size": self.size.tolist(),
                "dispersion": self.dispersion, "dof": self.dof}


FLOOR = 0.05  # no dispersion is taken to be smaller than this


def _dispersion_fit(d: np.ndarray, m: np.ndarray, nu: np.ndarray, iterations: int = 6):
    """(phi, psi) of D(m) = phi + psi m fitted to each setting's dispersion estimate d (its
    Pearson chi-square over its degrees of freedom nu) at its mean count per run m: weighted
    least squares with weights nu / D^2, iterated (d varies as D^2 / nu), with psi >= 0 and
    phi >= 0. Rows are separate problems (the data, or one simulation each); a setting with
    nu = 0 is left out. With psi at its bound phi is the pooled estimate, sum nu d / sum nu."""
    d, m, nu = (np.asarray(v, dtype=np.float64) for v in (d, m, nu))
    total = np.maximum(nu.sum(axis=1), 1e-300)
    pooled = (nu * d).sum(axis=1) / total
    phi, psi = pooled.copy(), np.zeros_like(pooled)
    for _ in range(iterations):
        D = np.maximum(phi[:, None] + psi[:, None] * m, FLOOR)
        w = nu / D ** 2
        sw, sm, smm = w.sum(axis=1), (w * m).sum(axis=1), (w * m * m).sum(axis=1)
        sd, smd = (w * d).sum(axis=1), (w * m * d).sum(axis=1)
        det = sw * smm - sm * sm
        with np.errstate(all="ignore"):
            slope = (sw * smd - sm * sd) / det
            level = (sd - slope * sm) / sw
            origin = smd / smm  # the slope of a line through the origin, for phi at its bound
        flat = ~np.isfinite(slope) | ~np.isfinite(level) | (det <= 1e-12 * sw * smm) | (slope <= 0)
        below = ~flat & (level < 0)
        psi = np.where(flat, 0.0, np.where(below, np.where(np.isfinite(origin), origin, 0.0), slope))
        phi = np.where(flat, pooled, np.where(below, 0.0, level))
    return phi, psi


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
    from kepler.runs import settings_of

    settings, index, runs = settings_of(xs)
    total = np.bincount(index, weights=ys)
    size = np.bincount(index, weights=sizes)
    pearson, informative = [], []
    for j in range(len(settings)):
        chi2, informs = _pearson(kind, ys[index == j], sizes[index == j])
        pearson.append(chi2)
        informative.append(informs)
    return Tallies(kind, settings, runs.astype(np.int64), total, size, np.array(pearson),
                   np.array(informative, dtype=bool))


def fit_tally(skeleton: Skeleton, tallies: Tallies, *, growing: bool = True,
              p0: Optional[Sequence[float]] = None, max_nfev: int = 2000) -> Fit:
    """A law for the probability (rate) fitted by maximum likelihood to each setting's totals,
    with the dispersion from the runs (module docstring). `growing` False keeps one dispersion
    for every setting of counts. The Fit carries `noise_variance` = phi, `noise_unit` =
    "dispersion", `error_dof` (infinite when the dispersion is 1 and not estimated), and
    `dispersion_design`: phi and psi, and what the held-out test needs to simulate them."""
    likelihood, size_name = (("binomial", "trials") if tallies.kind == "successes"
                             else ("poisson", "exposure"))
    result = fit(skeleton, tallies.x, tallies.total, likelihood=likelihood,
                 **{size_name: tallies.size}, p0=p0, max_nfev=max_nfev)
    function = tallies.dispersion_function(growing)
    if function is None or not result.success:
        return dataclasses.replace(result, noise_variance=1.0, error_dof=math.inf,
                                   noise_unit="dispersion")
    phi, psi = function
    grows = bool(growing and tallies.kind == "counts" and int(np.sum(tallies.informative)) >= 3)
    design = {"kind": tallies.kind, "phi": phi, "psi": psi, "growing": grows,
              "runs": tallies.runs.tolist(), "each": (tallies.size / tallies.runs).tolist(),
              "proportion": tallies.proportion.tolist(), "pearson": tallies.pearson.tolist(),
              "informative": tallies.informative.tolist()}
    lik = make(likelihood, tallies.total, **{size_name: tallies.size})
    if not grows:  # one dispersion: the covariance times it, the log-likelihood over it
        phi = max(phi, 1e-12)
        covariance, root = result.covariance * phi, None
        again = tallied_again(result, tallies.x, lik, phi)
        if at_its_limit(result) or at_its_limit(again):
            root = again.spread * (math.sqrt(phi) if again is result else 1.0)
            covariance = root @ root.T
        result, neg2 = again, result.neg2loglik / phi
    else:
        # The estimates are the Poisson fit's, which does not depend on the dispersion. Their
        # covariance does: A^-1 (sum_i D_i j_i j_i^T / M_i) A^-1, with M_i a setting's expected
        # total, j_i its gradient in the constants and A = sum_i j_i j_i^T / M_i (the sandwich),
        # which is sum_i D_i a_i a_i^T for a_i = A^-1 j_i / sqrt(M_i): linear in each setting's
        # dispersion, so that it can be recomputed for any dispersion (covariance_parts).
        variables = _variable_symbols(result.variables)
        rate, slopes = gradient_fn(result.param_expression, result.param_symbols, variables)
        M = tallies.size * rate([tallies.x], result.params)
        J = tallies.size[:, None] * slopes([tallies.x], result.params)
        if not (np.all(np.isfinite(J)) and np.all(M >= 0)):
            why = "the law gives a rate below zero at some of the settings"
            return dataclasses.replace(result, ill_conditioned=True, message=f"{result.message}; {why}",
                                       bic=math.nan, aicc=math.nan, neg2loglik=math.nan, noise_variance=phi,
                                       error_dof=float(tallies.dof), noise_unit="dispersion")
        D = np.maximum(phi + psi * tallies.mean_run, FLOOR)
        chance = np.where(M > EDGE, M, 1.0)  # (where nothing is expected, under about one: Likelihood.told)
        result = tallied_again(result, tallies.x, lik, D)
        seen, lost = directions(result)
        influence = _influence(J, 1.0 / chance, seen) * np.sqrt(chance)[:, None]
        covariance, root = from_influence(influence, D, lost, result.loose)
        with np.errstate(all="ignore"):
            neg2 = float(np.sum(2.0 * (M - np.where(tallies.total > 0, tallies.total * np.log(M), 0.0)) / D))
        design["influence"] = influence.tolist()
        design["expected"] = M.tolist()
    stderr = tuple(float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(covariance))
    n_obs = result.n_obs
    bic, aicc = information(neg2, n_obs, result.n_fitted)
    return dataclasses.replace(
        result, covariance=covariance, stderr=stderr, neg2loglik=neg2, bic=bic, aicc=aicc, spread=root,
        noise_variance=phi, error_dof=float(tallies.dof), noise_unit="dispersion",
        dispersion_design=design,
    )


def covariance_parts(fit_result: Fit, x) -> Optional[np.ndarray]:
    """For a law whose fit records how its constants move with each setting (fit_tally for
    counts whose dispersion may grow; kepler.runs.fit_runs with varying=True): H, one row per
    fit setting and one column per x, such that the covariance of the law's predictions at x on
    the fit's scale is sum_i w_i H_i^T H_i, for any dispersions D_i = w_i at the fit settings
    (counts) or any variances of their means w_i = v_i / n_i (values). The held-out test needs
    it to recompute that covariance in each simulated world. For a law at its limit there is one row
    more: the error that the directions which the data only bound add to each prediction, alone, which is
    infinite where the data do not say how the curve goes (Fit.gaps). None for other fits."""
    design = getattr(fit_result, "dispersion_design", None) or {}
    if "influence" not in design:
        return None
    xs = np.atleast_1d(np.asarray(x, dtype=np.float64))
    _, _, g = _on_link(fit_result, [xs])
    parts = np.asarray(design["influence"], dtype=np.float64) @ g.T
    return np.vstack([parts, loose_errors(fit_result, [xs], g)]) if at_its_limit(fit_result) else parts


def _check(fit_result: Fit, tallies: Tallies) -> None:
    expected = {"successes": "binomial", "counts": "poisson"}[tallies.kind]
    if fit_result.likelihood != expected:
        raise ValueError(f"these tallies are {tallies.kind}, and the law was fitted with a "
                         f"{fit_result.likelihood} likelihood")


def tally_heldout_test(fit_result: Fit, new: Tallies, simulations: int = 4000):
    """The law's predicted probabilities (rates) against new settings' tallies (module
    docstring): a kepler.runs.HeldoutTest. Its p comes from `simulations` draws of the tallies
    under the law (0: from the chi-square or F, the normal approximation)."""
    from kepler.runs import HeldoutTest

    _check(fit_result, new)
    if not fit_result.success:
        return HeldoutTest(None, new.settings, None, fit_result.error_dof, "-",
                           note=f"the fit failed: {fit_result.message}")
    centre, cov_link = predict_covariance(fit_result, new.x)
    phi = fit_result.noise_variance if fit_result.noise_variance is not None else 1.0
    dof = fit_result.error_dof if fit_result.error_dof is not None else math.inf
    return tally_heldout_statistic(new.kind, centre, cov_link, new, phi, dof, simulations,
                                   design=getattr(fit_result, "dispersion_design", None),
                                   parts=covariance_parts(fit_result, new.x),
                                   on_own_scale=own_scale(fit_result, new.x))


def tally_heldout_statistic(kind: str, centre, cov_link, new: Tallies, dispersion: float,
                            error_dof: float, simulations: int = 4000, design: Optional[dict] = None,
                            parts=None, on_own_scale: Optional[Sequence[bool]] = None):
    """The held-out test from recorded numbers (module docstring): the law's predictions on the
    logit (successes) or log (counts) scale with their covariance, the new settings' tallies,
    the dispersion and its degrees of freedom, the fit settings' design (fit_tally's
    Fit.dispersion_design), from which the dispersion's sampling distribution is simulated, and
    for counts whose dispersion may grow the predictions' `parts` (covariance_parts). New settings
    where the data do not say how the curve goes (predict_covariance) are left out. `on_own_scale`: at which of
    them the error on the logit or log scale stands for that of the rate itself, over its slope
    (kepler.fitting.own_scale)."""
    from kepler.runs import HeldoutTest, heldout_statistic, not_said

    if new.kind != kind:
        raise ValueError(f"these tallies are {new.kind}, and the law is for {kind}")
    centre = np.asarray(centre, dtype=np.float64).ravel()
    cov_link = np.atleast_2d(np.asarray(cov_link, dtype=np.float64))
    each = np.eye(len(centre), dtype=bool)
    said = np.isfinite(np.diag(cov_link)) | ~np.all(np.isfinite(cov_link) | each, axis=1)
    if not np.all(said):
        note = not_said([f"x = {v:.10g}" for v in new.x[~said]])
        if not np.any(said):
            return HeldoutTest(None, new.settings, None, error_dof, "-", note=note)
        test = tally_heldout_statistic(kind, centre[said], cov_link[np.ix_(said, said)], new.subset(said), dispersion,
                                       error_dof, simulations, design,
                                       None if parts is None else np.asarray(parts, dtype=np.float64)[:, said],
                                       None if on_own_scale is None else np.asarray(on_own_scale)[said])
        mu, _ = rate_of(kind == "successes", centre)
        rest = iter(test.points)
        points = [next(rest, {}) if there else {
            "x": float(v), "observed": float(seen), "predicted": float(p), "residual": float(seen - p), "z": None,
            "inside": True} for there, v, seen, p in zip(said, new.x, new.proportion, mu)]
        return dataclasses.replace(test, points=points, note="; ".join(n for n in (test.note, note) if n))
    mu, slope = rate_of(kind == "successes", centre)
    cov = cov_link * np.outer(slope, slope)
    impossible = ~np.isfinite(mu) | (mu < 0) | ((mu > 1) if new.kind == "successes" else False)
    if np.any(impossible):
        where = ", ".join(f"{v:g}" for v in new.x[impossible])
        what = "a probability outside 0 to 1" if new.kind == "successes" else "a rate below zero"
        return HeldoutTest(math.inf, new.settings, 0.0, error_dof, "impossible",
                           note=f"the law predicts {what} at x = {where}")
    phi, dof = float(dispersion), float(error_dof)
    growing = (kind == "counts" and bool((design or {}).get("growing")) and parts is not None
               and math.isfinite(dof) and dof > 0)
    wide = np.zeros(len(mu), dtype=bool) if on_own_scale is None else np.asarray(on_own_scale, dtype=bool)
    # what is expected, for the new settings' own chance: where that is next to nothing, give or take
    # far more (`wide`), as much as it may be
    more = np.sqrt(np.maximum(np.diag(cov), 0.0))
    if kind == "successes":
        more = np.minimum(more, np.abs(mu - 0.5)) * np.where(mu > 0.5, -1.0, 1.0)
    expect = np.where(wide & np.isfinite(more), mu + more, mu)
    if growing:
        # The dispersion from the fit settings' runs and the new settings' runs together: a
        # function fitted over counts as large as the new ones, not extended to them.
        phi_c, psi_c = _combined_function(design, new)
        own = np.maximum(phi_c + psi_c * mu * new.size / new.runs, FLOOR) * expect / new.size
    elif new.kind == "successes":
        own = phi * np.where(expect == mu, slope, expect * (1.0 - expect)) / new.size
    else:
        own = phi * expect / new.size
    own = np.maximum(own, 1e-290)  # (one failure where there can be none has to count)
    test = heldout_statistic(mu, cov, new.proportion, np.ones(new.settings), None, dof, x=new.x,
                             variances=own)
    if not test.tested or simulations <= 0:
        return test
    if growing:
        p = _bootstrap_p(new, centre, mu, wide, expect, parts, test.d2, design, phi_c, psi_c, simulations)
    else:
        p = _simulated_p(new, centre, cov_link, mu, wide, cov + np.diag(own), test.d2, phi, dof,
                         simulations, design)
    return dataclasses.replace(test, p=p, reference=f"simulated ({simulations})")


def _design_arrays(design: dict, informative_only: bool = False):
    """(runs, trials or exposure per run, proportion, mean count per run, Pearson chi-square,
    informative) of the fit settings a design records."""
    runs = np.array(design["runs"], dtype=int)
    each = np.array(design["each"], dtype=np.float64)
    prop = np.array(design["proportion"], dtype=np.float64)
    pearson = np.array(design.get("pearson", np.zeros(len(runs))), dtype=np.float64)
    inf = np.array(design.get("informative", np.ones(len(runs), dtype=bool)), dtype=bool)
    if informative_only:
        runs, each, prop, pearson, inf = runs[inf], each[inf], prop[inf], pearson[inf], inf[inf]
    return runs, each, prop, prop * each, pearson, inf


def _combined_function(design: dict, new: Tallies):
    """(phi, psi) of the dispersion from the fit settings' runs (the design) and the new
    settings' runs together."""
    runs, _, _, means, pearson, _ = _design_arrays(design, informative_only=True)
    nu_fit = (runs - 1).astype(np.float64)
    inf = new.informative
    nu_new = (new.runs[inf] - 1).astype(np.float64)
    nu = np.concatenate([nu_fit, nu_new])
    d = np.concatenate([pearson / nu_fit, new.pearson[inf] / nu_new])
    m = np.concatenate([means, new.mean_run[inf]])
    phi, psi = _dispersion_fit(d[None, :], m[None, :], nu[None, :])
    return float(phi[0]), float(psi[0])


def _seed(new: Tallies) -> np.random.Generator:
    """A generator fixed by the new settings' counts and runs, which have no unit: a test gives the
    same p twice, and the same p for rates a second and rates a year."""
    told = np.concatenate([new.total, new.runs.astype(np.float64)])
    return np.random.default_rng(np.frombuffer(told.tobytes(), dtype=np.uint32))


def _pearson_of(draws: np.ndarray, each: float):
    """(dispersion estimate, mean count per run, degrees of freedom) of simulated counts, one
    row per simulation: a setting whose runs are all zero says nothing (0 degrees of freedom)."""
    runs = draws.shape[1]
    mean = draws.mean(axis=1)
    ok = (mean > 0) & (runs >= 2)
    with np.errstate(all="ignore"):
        x2 = np.sum((draws - mean[:, None]) ** 2, axis=1) / np.where(mean > 0, mean, 1.0)
    return np.where(ok, x2 / max(runs - 1, 1), 0.0), mean, np.where(ok, runs - 1, 0).astype(np.float64)


def _simulated_runs(rng, simulations, runs, each, rates, dispersions):
    """Runs drawn at each setting (columns) in each simulated world (rows), summarised:
    (dispersion estimates, mean counts per run, degrees of freedom, totals over exposure).
    `rates` and `dispersions` are per world and setting."""
    columns = len(runs)
    d, m, nu, props = (np.zeros((simulations, columns)) for _ in range(4))
    for i in range(columns):
        draws = _draw_runs("counts", rates[:, i], dispersions[:, i], int(runs[i]), each[i], rng,
                           under=True)
        d[:, i], m[:, i], nu[:, i] = _pearson_of(draws, each[i])
        props[:, i] = draws.sum(axis=1) / (runs[i] * each[i])
    return d, m, nu, props


MOST = 1e12  # no simulated run counts more than about this
PIVOT_LIMIT = 20.0  # a simulated world's dispersion is within this factor of the estimate


def _bootstrap_p(new: Tallies, centre, mu, wide, expect, parts, d2, design, phi_c, psi_c, simulations) -> float:
    """The chance of a d^2 at least this large if the law is right, for counts whose dispersion
    may grow, by simulating the whole procedure.

    The worlds. In each the law is true with the fitted constants. The dispersion estimated
    from all the runs, D^, is not the true one, and with few runs it is both uncertain and low
    (a setting's Pearson estimate divides by its own mean count, which is high when its runs
    scatter high). So each simulated world has a dispersion of its own, drawn from what the
    runs leave open: runs are drawn in a world with D^, the function is estimated from them as
    it was from the data, D', and the world's dispersion is D^ turned about that estimate,
    D^ (D^ / D') at every setting (if estimates come out low by a fifth, the truth behind an
    estimate is higher by a fifth).

    In each world runs are drawn at the fit settings and at the new ones, and analysed as the
    data were: the law is fitted again to the fit settings' totals (one step from the fitted
    constants, which is what `parts` gives: the predictions move by the totals' departures
    from their expected values), the dispersion is estimated from the fit runs alone (the
    predictions' covariance) and from all of them (the new settings' own variances), and d^2
    is computed. (What the data only bound, for a law at its limit, is drawn for each prediction
    alone.) Fitting the law again matters: counts that scatter far more than a Poisson's
    are skewed, and runs that happen to lie low give both low predictions and a low
    dispersion, which a prediction error drawn on its own would miss.

    Where next to nothing is expected, give or take far more (`wide`), it is the other way round:
    the prediction stays and the world's rate is drawn about it. In a world of nothing no run
    counts anything, and one count in five runs would refute a law that allows for it."""
    from kepler.runs import without_the_open

    rng = _seed(new)
    runs_f, each_f, prop_f, _, _, _ = _design_arrays(design)
    k, columns = len(runs_f), new.settings
    parts, beyond, _ = without_the_open(parts, k)
    parts = parts.T
    size_f = runs_f * each_f
    expected = np.asarray(design.get("expected", prop_f * size_f), dtype=np.float64)
    each_n = new.size / new.runs
    runs_all = np.concatenate([runs_f, new.runs])
    each_all = np.concatenate([each_f, each_n])
    rates = np.concatenate([expected / size_f, mu])           # the law, at every setting
    means_all = rates * each_all                               # a run's expected count
    rates_all = np.broadcast_to(rates, (simulations, k + columns))
    estimate = np.maximum(phi_c + psi_c * means_all, FLOOR)
    # what the estimate comes out as in a world that has it, and the worlds that leaves open
    d, m, nu, _ = _simulated_runs(rng, simulations, runs_all, each_all, rates_all,
                                  np.broadcast_to(estimate, (simulations, k + columns)))
    phi_1, psi_1 = _dispersion_fit(d, m, nu)
    seen = np.maximum(phi_1[:, None] + psi_1[:, None] * means_all, FLOOR)
    world = estimate * np.clip(estimate / seen, 1.0 / PIVOT_LIMIT, PIVOT_LIMIT)
    if np.any(wide):
        off = rng.standard_normal((simulations, columns)) * np.sqrt(world[:, :k] @ parts ** 2 + beyond)
        rates_all = np.concatenate([rates_all[:, :k], np.where(wide, _moved(new.kind, centre, off, wide), mu)], axis=1)
    # each world: runs, and the analysis again
    d, m, nu, props = _simulated_runs(rng, simulations, runs_all, each_all, rates_all, world)
    departures = (props[:, :k] * size_f - expected) / np.sqrt(np.maximum(expected, 1e-300))
    by = departures @ parts
    if np.any(beyond):
        by = by + rng.standard_normal(by.shape) * np.sqrt(beyond)
    mu_s = np.where(wide, mu, _moved(new.kind, centre, by, wide))  # each world's predictions
    phi_f, psi_f = _dispersion_fit(d[:, :k], m[:, :k], nu[:, :k])
    phi_a, psi_a = _dispersion_fit(d, m, nu)
    again_f = np.maximum(phi_f[:, None] + psi_f[:, None] * m[:, :k], FLOOR)  # at the simulated means
    total = np.einsum("sk,kj,kl->sjl", again_f, parts, parts) + np.diag(beyond)
    total = total * mu_s[:, :, None] * mu_s[:, None, :]
    own = np.maximum(phi_a[:, None] + psi_a[:, None] * mu_s * each_n, FLOOR) * np.where(wide, expect, mu_s) / new.size
    total[:, np.arange(columns), np.arange(columns)] += own
    d2_sim = _distance(props[:, k:] - mu_s, total)
    d2_sim = np.where(np.isfinite(d2_sim), d2_sim, np.inf)
    return float((1 + np.sum(d2_sim >= d2 * (1 - 1e-12))) / (simulations + 1))


def _moved(kind: str, centre: np.ndarray, by: np.ndarray, wide: np.ndarray) -> np.ndarray:
    """Rates or probabilities, given as their log or log odds, moved by an error `by` on that scale; the `wide` ones,
    so near the edge of what they can be that an error there says nothing (0 +- 1 counts is e^-20 +- e^20 of
    them), by what it is worth on their own (kepler.fitting.own_scale), within what they can be."""
    chance = kind == "successes"
    mu, slope = rate_of(chance, centre)
    with np.errstate(all="ignore"):
        return np.where(wide, np.clip(mu + slope * by, 0.0, 1.0 if chance else MOST), rate_of(chance, centre + by)[0])


def _distance(r: np.ndarray, total: np.ndarray) -> np.ndarray:
    """r^T total^-1 r for each row of r, with one matrix or one a row, each setting measured by its
    own error: beside a setting whose error is 1e8 times larger another would drop out of it."""
    size = np.sqrt(np.maximum(np.diagonal(total, axis1=-2, axis2=-1), 1e-300))
    z = r / size
    scaled = total / (size[..., :, None] * size[..., None, :])
    with np.errstate(all="ignore"):
        try:
            solved = np.linalg.solve(scaled, z[..., None])[..., 0]
        except np.linalg.LinAlgError:
            solved = np.einsum("...ij,...j->...i", np.linalg.pinv(np.nan_to_num(scaled)), z)
    return np.einsum("...i,...i->...", z, solved)


def _dispersion_draws(kind: str, design: Optional[dict], phi: float, dof: float, simulations: int,
                      rng: np.random.Generator, new_means: np.ndarray):
    """Draws of the dispersion for the held-out simulation, as (the dispersion each new
    setting's runs are drawn with, one column per new setting; the factor the predictions'
    covariance is scaled by).

    With the fit settings' design the dispersion's sampling distribution is simulated: runs
    drawn at each informative setting about its pooled proportion with the estimated
    dispersion there, phi and psi estimated from them again as from the data, and the ratio of
    the re-estimate to the estimate, at each new setting's predicted count per run, used as a
    pivot (D / (D* / D)). That carries the uncertainty of extending psi to counts larger than
    any fitted, and of Pearson's estimate itself, whose tail from runs that vary more than
    chance is longer than a chi-square's. Without a design, the chi-square on the dispersion's
    degrees of freedom."""
    columns = len(new_means)
    if not (math.isfinite(dof) and dof > 0):
        return np.ones((simulations, columns)), np.ones(simulations)
    if not design or not np.any(design.get("informative", design.get("runs"))):
        scale = dof / rng.chisquare(dof, simulations)
        return np.maximum(phi * scale, 1.0)[:, None] * np.ones(columns), scale
    psi = float(design.get("psi") or 0.0) if kind == "counts" else 0.0
    growing = bool(design.get("growing")) and kind == "counts"
    runs, each, prop, _, _, _ = _design_arrays(design, informative_only=True)
    fit_means = prop * each if kind == "counts" else prop
    at_fit = np.maximum(phi + psi * fit_means, FLOOR) if kind == "counts" else np.full(len(runs), phi)
    truth_fit = np.maximum(at_fit, 1.0)  # runs are drawn with at least chance's variation
    d = np.zeros((simulations, len(runs)))
    m = np.zeros((simulations, len(runs)))
    nu = np.zeros((simulations, len(runs)))
    for i in range(len(runs)):
        draws = _draw_runs(kind, np.full(simulations, prop[i]), np.full(simulations, truth_fit[i]),
                           int(runs[i]), each[i], rng)
        size = max(int(round(each[i])), 1) if kind == "successes" else each[i]
        pooled = draws.sum(axis=1) / (size * runs[i])
        expected = size * pooled
        if kind == "successes":
            ok = (pooled > 0) & (pooled < 1)
            var = expected * (1 - pooled)
        else:
            ok = pooled > 0
            var = expected
        with np.errstate(all="ignore"):
            x2 = np.sum((draws - expected[:, None]) ** 2, axis=1) / np.where(var > 0, var, 1.0)
        nu[:, i] = np.where(ok, runs[i] - 1, 0)
        d[:, i] = np.where(ok, x2 / max(runs[i] - 1, 1), 0.0)
        m[:, i] = draws.mean(axis=1)
    if growing:
        phi_s, psi_s = _dispersion_fit(d, m, nu)
    else:
        with np.errstate(all="ignore"):
            phi_s = np.where(nu.sum(axis=1) > 0, (nu * d).sum(axis=1) / np.maximum(nu.sum(axis=1), 1), phi)
        psi_s = np.zeros(simulations)
    new_means = np.asarray(new_means, dtype=np.float64)
    at_new = np.maximum(phi + psi * new_means, FLOOR) if kind == "counts" else np.full(columns, phi)
    again_new = np.maximum(phi_s[:, None] + psi_s[:, None] * new_means[None, :], 1e-6)
    again_fit = np.maximum(phi_s[:, None] + psi_s[:, None] * fit_means[None, :], 1e-6)
    ratio_new = again_new / np.maximum(at_new, 1.0)[None, :]
    ratio_fit = again_fit / truth_fit[None, :]
    return np.maximum(at_new[None, :] / ratio_new, 1.0), np.mean(1.0 / ratio_fit, axis=1)


def _draw_runs(kind, mean, phis, runs, each, rng, under=False):
    """Each run's tally at one setting, for each simulation (rows), about `mean` with
    dispersion `phis` (beta-binomial or negative binomial above 1). Below 1 the draws are plain
    binomial or Poisson ones unless `under` is set: counts are then binomial with n = lambda /
    (1 - phi) chances of lambda / n each, whose mean is lambda and variance phi lambda."""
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
    lam = np.broadcast_to(np.clip(mean * each, 0.0, MOST)[:, None], (s, runs)).copy()
    out = rng.poisson(lam).astype(float)
    extra = phis > 1.0
    if np.any(extra):
        size = np.clip(lam[extra] / (phis[extra, None] - 1.0), 1e-9, None)
        out[extra] = rng.negative_binomial(size, size / (size + lam[extra])).astype(float)
    less = (phis < 1.0) if under else np.zeros(s, dtype=bool)
    if np.any(less):
        chances = np.maximum(np.rint(lam[less] / (1.0 - phis[less, None])), np.maximum(np.ceil(lam[less]), 1.0))
        out[less] = rng.binomial(chances.astype(np.int64), np.clip(lam[less] / chances, 0.0, 1.0)).astype(float)
    return out


def _simulated_p(new: Tallies, centre, cov_link, mu, wide, total, d2, phi, dof, simulations, design) -> float:
    """The chance of a d^2 at least this large if the law is right, by simulation: the law's
    predictions drawn with their uncertainty on the logit (log) scale, phi from its sampling
    distribution when it was estimated, and each setting's runs drawn about them (binomial or
    Poisson, beta-binomial or negative binomial with phi > 1). The normal approximation fails
    where few events are expected, as at a probability near 0 or 1 (benchmark/tallies.py)."""
    rng = _seed(new)
    vals, vecs = np.linalg.eigh((cov_link + cov_link.T) / 2.0)
    root = vecs * np.sqrt(np.clip(vals, 0.0, None))
    phis, scale = _dispersion_draws(new.kind, design, phi, dof, simulations, rng,
                                    mu * new.size / new.runs)
    # the constants are as uncertain as the dispersion each draw supposes: their covariance was
    # estimated with phi, so it scales with phi* / phi
    by = (rng.standard_normal((simulations, len(centre))) @ root.T) * np.sqrt(scale)[:, None]
    drawn = _moved(new.kind, centre, by, wide)
    props = np.empty_like(drawn)
    for j in range(new.settings):
        runs, size = int(new.runs[j]), float(new.size[j])
        props[:, j] = _draw_runs(new.kind, drawn[:, j], phis[:, j], runs, size / runs, rng).sum(axis=1) / size
    d2_sim = _distance(props - mu, total)
    return float((1 + np.sum(d2_sim >= d2 * (1 - 1e-12))) / (simulations + 1))


def tally_lack_of_fit(fit_result: Fit, tallies: Tallies):
    """Pearson's chi-square of each setting's tally against the law, each setting's over its
    dispersion: a kepler.runs.LackOfFit (statistic per degree of freedom; df2 infinite when the
    dispersion is 1 and not estimated)."""
    from kepler.runs import LackOfFit

    _check(fit_result, tallies)
    df1 = tallies.settings - (fit_result.n_constants - fit_result.loose)  # (kepler.lack_of_fit)
    if df1 <= 0 or not fit_result.success:
        return None
    mu, slope = rate_of(tallies.kind == "successes", predict_covariance(fit_result, tallies.x)[0])
    expected, var = tallies.size * mu, np.maximum(tallies.size * slope, 1e-290)  # (as in tally_heldout_statistic)
    phi = fit_result.noise_variance if fit_result.noise_variance is not None else 1.0
    psi = float((getattr(fit_result, "dispersion_design", None) or {}).get("psi") or 0.0)
    D = np.maximum(phi + psi * tallies.mean_run, FLOOR) if tallies.kind == "counts" else phi
    chi2 = float(np.sum((tallies.total - expected) ** 2 / (var * D)))  # each over its dispersion
    dof = fit_result.error_dof if fit_result.error_dof is not None else math.inf
    statistic = chi2 / df1
    p = float(stats.chi2.sf(chi2, df1)) if math.isinf(dof) else float(stats.f.sf(statistic, df1, dof))
    return LackOfFit(statistic=statistic, df1=df1, df2=dof, p=p)
