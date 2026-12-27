"""
joint.py - One law across several groups (lattices, rules, densities), some constants shared
and the rest each group's own; and which constants the data say are shared.

    fit_groups(law, x, y, group, shared=("b",), sigma=..., likelihood=...) -> GroupFit
    compare_sharing(law, x, y, group, ...) -> Sharing

`group` labels each row. A shared constant is one number for every group ("the exponent is
universal"); any other constant is fitted per group ("each lattice has its own amplitude"),
named like "a[hexagon]". The fit is one likelihood over every row, so a shared constant's error
bar draws on every group's data, and it takes the same keyword arguments as kepler.fit (sigma,
space, absolute_sigma, inflate, likelihood, trials, exposure, censored).

Comparing sharing patterns. All patterns are fits of the same data, so their BICs compare
directly. A pattern that ties constants another leaves free is nested in it: if the tie is
true, -2 ln L rises by a chi-square on (groups - 1) x (constants tied) degrees of freedom, so
each pattern also gets a likelihood-ratio p-value against the pattern sharing nothing. With
`inflate`, every -2 ln L difference is divided by the sharing-nothing fit's reduced chi-square
(or deviance per degree of freedom) when it exceeds 1, as kepler.rank does. The chosen pattern is
the one with the fewest constants within the Occam window of the lowest BIC.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from kepler.fitting import (
    OPEN,
    UNHELD,
    Fit,
    _check_space,
    _columns,
    _in_the_gaps,
    _jsonable,
    _judged,
    _needed,
    _only_bound,
    _point_weights,
    _variable_symbols,
    _with_values,
    fit,
    information,
)
from kepler.laws import Law, get_law
from kepler.likelihoods import Binomial, make
from kepler.mle import Model, maximise
from kepler.ranking import OCCAM_WINDOW, occam_order
from kepler.refine import Inside, about_the_middle
from kepler.solve import data_size, least_sum, minimise, on_scale


@dataclass(eq=False)
class GroupFit:
    """A law fitted across groups: shared constants by name, the others as name[group]."""

    name: str
    law: Law = field(repr=False)
    groups: Tuple[str, ...]
    shared: Tuple[str, ...]
    param_names: Tuple[str, ...]
    params: Tuple[float, ...]
    stderr: Tuple[float, ...]
    covariance: np.ndarray = field(repr=False)
    n: int
    n_obs: int
    rss: float  # chi-square, residual sum of squares, or deviance, as in Fit
    neg2loglik: float
    bic: float
    aicc: float
    likelihood: str
    space: str
    weighted: bool
    absolute_sigma: bool
    error_scale: float
    ill_conditioned: bool
    success: bool
    message: str
    nuisance: Dict[str, float] = field(default_factory=dict)
    nuisance_stderr: Dict[str, float] = field(default_factory=dict)
    inflate: bool = False
    # Set by kepler.groups.fit_group_runs, whose errors come from repeated runs: one run's
    # pooled variance on the fit scale, the degrees of freedom behind the errors (fit_for hands
    # them on, so that predict and intervals use Student's t), and what its tests need.
    noise_variance: Optional[float] = None
    error_dof: Optional[float] = None
    dispersion_design: Optional[Dict[str, Any]] = field(default=None, repr=False)
    middles: Tuple[float, ...] = ()  # as in Fit: intervals() goes by it

    @property
    def n_constants(self) -> int:
        return len(self.params)

    @property
    def dof(self) -> int:
        return self.n - self.n_constants

    def _key(self, name: str, group: Optional[str]) -> str:
        if name in self.shared:
            return name
        if group is None:
            raise ValueError(f"{name} is fitted per group: say which group")
        return f"{name}[{group}]"

    def value(self, name: str, group: Optional[str] = None) -> float:
        return self.params[self.param_names.index(self._key(name, group))]

    def error(self, name: str, group: Optional[str] = None) -> float:
        return self.stderr[self.param_names.index(self._key(name, group))]

    def constants(self, group: str) -> Dict[str, float]:
        """The law's constants for one group."""
        return {p: self.value(p, group) for p in self.law.params}

    def fit_for(self, group: str) -> Fit:
        """The law with one group's constants and their covariance (shared ones included), as a
        Fit, so kepler.predict gives that group's curve and band."""
        if group not in self.groups:
            raise ValueError(f"unknown group {group!r}; groups: {', '.join(self.groups)}")
        idx = [self.param_names.index(self._key(p, group)) for p in self.law.params]
        expr, symbols = self.law.parametrized()
        values = [self.params[i] for i in idx]
        cov = self.covariance[np.ix_(idx, idx)]
        nan = float("nan")
        return Fit(
            name=f"{self.name}[{group}]", formula=self.law.formula, expression=_with_values(expr, symbols, values),
            param_names=tuple(self.law.params), params=tuple(values),
            stderr=tuple(self.stderr[i] for i in idx), covariance=cov, n=self.n, rmse=nan, r2=nan,
            rss=self.rss, r2_fit=nan, bic=self.bic, space=self.space, weighted=self.weighted,
            absolute_sigma=self.absolute_sigma, ill_conditioned=self.ill_conditioned, success=self.success,
            message=self.message, param_expression=expr, param_symbols=tuple(symbols),
            error_scale=self.error_scale, neg2loglik=self.neg2loglik, n_obs=self.n_obs, aicc=self.aicc,
            likelihood=self.likelihood, variables=self.law.variables, link=_link_of(self.likelihood),
            noise_variance=self.noise_variance, error_dof=self.error_dof,
            noise_unit="run" if self.error_dof is not None else None, middles=self.middles,
        )

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable({
            "name": self.name,
            "formula": self.law.formula,
            "groups": list(self.groups),
            "shared": list(self.shared),
            "params": dict(zip(self.param_names, self.params)),
            "stderr": dict(zip(self.param_names, self.stderr)),
            "n": self.n,
            "n_obs": self.n_obs,
            "n_constants": self.n_constants,
            "rss": self.rss,
            "neg2loglik": self.neg2loglik,
            "bic": self.bic,
            "aicc": self.aicc,
            "likelihood": self.likelihood,
            "space": self.space,
            "error_scale": self.error_scale,
            "nuisance": self.nuisance,
            "ill_conditioned": self.ill_conditioned,
            "success": self.success,
            "message": self.message,
            "noise_variance": self.noise_variance,
            "error_dof": self.error_dof,
            "dispersion_design": self.dispersion_design,
        })


def _link_of(likelihood: str) -> str:
    return {"binomial": "logit", "poisson": "log", "censored_lognormal": "log"}.get(likelihood, "identity")


def _labels(group: Sequence[Any], n: int) -> Tuple[Tuple[str, ...], np.ndarray]:
    labels = [str(g) for g in np.asarray(group, dtype=object).ravel()]
    if len(labels) != n:
        raise ValueError(f"group has {len(labels)} labels but y has {n}")
    order = list(dict.fromkeys(labels))
    if len(order) < 2:
        raise ValueError("a joint fit needs at least two groups")
    index = {g: i for i, g in enumerate(order)}
    return tuple(order), np.array([index[g] for g in labels])


class _Layout:
    """Where each group's copy of each law constant sits in the joint parameter vector."""

    def __init__(self, law: Law, groups: Sequence[str], shared: Sequence[str]):
        unknown = [p for p in shared if p not in law.params]
        if unknown:
            raise ValueError(f"{law.name} has no constant {', '.join(unknown)} (it has {', '.join(law.params)})")
        self.names: List[str] = []
        self.index = np.zeros((len(groups), len(law.params)), dtype=int)
        for j, p in enumerate(law.params):
            if p in shared:
                self.index[:, j] = len(self.names)
                self.names.append(p)
            else:
                for g, label in enumerate(groups):
                    self.index[g, j] = len(self.names)
                    self.names.append(f"{p}[{label}]")


def _sub(value, rows):
    """One group's rows of a per-row argument (a scalar applies to every row)."""
    if value is None or np.ndim(value) == 0:
        return value
    return np.asarray(value)[rows]


def fit_groups(
    skeleton: Union[str, Law],
    x: Union[Sequence[float], Mapping[str, Sequence[float]]],
    y: Sequence[float],
    group: Sequence[Any],
    shared: Sequence[str] = (),
    sigma: Optional[Union[float, Sequence[float]]] = None,
    space: str = "linear",
    *,
    likelihood: str = "gaussian",
    trials=None,
    exposure=None,
    censored=None,
    absolute_sigma: bool = False,
    inflate: bool = False,
    p0: Optional[Sequence[float]] = None,
    max_nfev: int = 2000,
) -> GroupFit:
    """Fit `skeleton` (a law name or Law) to every group at once, the `shared` constants common
    to all groups and the rest per group (see the module docstring). `p0`: starting constants in
    the order of the fit's `param_names`, instead of each group's own fit."""
    law = skeleton if isinstance(skeleton, Law) else get_law(skeleton)
    shared = tuple(p for p in law.params if p in set(shared)) + tuple(p for p in shared if p not in law.params)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(y_arr)
    cols = _columns(x, law.variables, n)
    groups, gidx = _labels(group, n)
    layout = _Layout(law, groups, shared)
    xdata = cols[0] if law.variables == ("x",) else dict(zip(law.variables, cols))
    problem = law.domain_problem(xdata)
    gaussian = likelihood == "gaussian"
    name = f"{law.name} ({'shared ' + ', '.join(shared) if shared else 'nothing shared'})"

    if p0 is not None:
        start = np.asarray(p0, dtype=np.float64).ravel()
        if len(start) != len(layout.names):
            raise ValueError(f"p0 has {len(start)} values but the fit has {len(layout.names)} constants "
                             f"({', '.join(layout.names)})")
    else:  # each group fitted on its own; a shared constant starts at their median
        kw = dict(likelihood=likelihood)
        if gaussian:
            kw.update(space=space, absolute_sigma=absolute_sigma)
        own = []
        for g in range(len(groups)):
            rows = gidx == g
            xg = cols[0][rows] if law.variables == ("x",) else {v: c[rows] for v, c in zip(law.variables, cols)}
            try:
                f = fit(law, xg, y_arr[rows], sigma=_sub(sigma, rows) if gaussian else None,
                        trials=_sub(trials, rows), exposure=_sub(exposure, rows), censored=_sub(censored, rows),
                        **kw)
                own.append(list(f.params) if f.success and np.all(np.isfinite(f.params)) else None)
            except ValueError:
                own.append(None)
        fallback = law.initial(xdata, y_arr if gaussian else make(likelihood, y_arr, trials=trials,
                                                                  exposure=exposure, censored=censored).observed())
        start = np.zeros(len(layout.names))
        for j, p in enumerate(law.params):
            values = [o[j] if o is not None else fallback[j] for o in own]
            if p in shared:
                start[layout.index[0, j]] = float(np.median(values))
            else:
                for g in range(len(groups)):
                    start[layout.index[g, j]] = values[g]

    expr, symbols = law.parametrized()
    group_rows = [np.flatnonzero(gidx == g) for g in range(len(groups))]
    # Every group's law written about one middle (kepler.refine.Inside). A constant that the groups
    # share stays as it is where the exponent beside it is each group's own: it is then the value
    # where x is 1 (or 0) that is shared, and nowhere else are the groups level.
    free = {s for p, s in zip(law.params, symbols) if p not in shared}
    _, _, amplitudes, polynomials, _ = about_the_middle(expr, tuple(symbols), _variable_symbols(law.variables))
    leave = [s for s, _, e in amplitudes if s not in free and e.free_symbols & free]
    leave += [s for constants, _ in polynomials for k, s in enumerate(constants)
              if s not in free and free & set(constants[k + 1:])]
    inside = [Inside(expr, symbols, _variable_symbols(law.variables), [c[r] for c in cols], whole=cols, leave=leave)
              for r in group_rows]

    laws = _Together(inside, group_rows, layout.index)

    common = dict(name=name, law=law, groups=groups, shared=shared, param_names=tuple(layout.names), n=n,
                  middles=Inside(expr, symbols, _variable_symbols(law.variables), cols).shifts)
    if problem:
        return _failed(common, start, problem, likelihood, space, gaussian, sigma, absolute_sigma)
    if not gaussian:
        lik = make(likelihood, y_arr, trials=trials, exposure=exposure, censored=censored)
        return _likelihood(common, laws, lik, start, inflate, max_nfev)

    group_cols = [[c[rows] for c in cols] for rows in group_rows]

    def fitted(laws):
        return _gaussian(common, laws, group_cols, start, y_arr, sigma, space, absolute_sigma, inflate, max_nfev)

    first = fitted(laws)
    if first.success and not first.ill_conditioned:
        return first
    # As for one law (kepler.fitting._least_squares): about where the amplitudes are seen, and not about one
    # middle for all groups, where a decay that is over early may be less than a double holds.
    try:
        second = fitted(laws.where_seen(start, _point_weights(sigma, y_arr, space), space))
    except ValueError:  # starting constants that are not finite there
        return first
    better = second.success and (not first.success or second.rss < first.rss * (1.0 - 1e-6)
                                 or (not second.ill_conditioned and second.rss <= first.rss * (1.0 + 1e-6)))
    return second if better else first


class _Together:
    """One law in every group, each written as kepler.refine.Inside has it, as a law of all the groups'
    constants in one vector: its value and slopes over all rows, and the constants in the solver's form
    (`inner`) and back. `rows`: each group's; `index`: where its constants stand in the vector."""

    def __init__(self, inside: Sequence[Inside], rows: Sequence[np.ndarray], index: np.ndarray):
        self.inside, self.rows, self.index = inside, rows, index
        self._size = sum(len(r) for r in rows), int(np.max(index)) + 1

    def value(self, theta) -> np.ndarray:
        out = np.empty(self._size[0])
        for law, rows, at in zip(self.inside, self.rows, self.index):
            out[rows] = law.value(theta[at])
        return out

    def slopes(self, theta) -> np.ndarray:
        out = np.zeros(self._size)
        for law, rows, at in zip(self.inside, self.rows, self.index):
            out[np.ix_(rows, at)] = law.slopes(theta[at])
        return out

    def _each(self, theta, turned) -> np.ndarray:
        out = np.asarray(theta, dtype=np.float64).copy()
        for law, at in zip(self.inside, self.index):
            out[at] = turned(law)(np.asarray(theta)[at])
        return out

    def inner(self, theta) -> np.ndarray:
        return self._each(theta, lambda law: law.inner)

    def outer(self, theta) -> np.ndarray:
        return self._each(theta, lambda law: law.outer)

    def turn(self, theta) -> np.ndarray:
        """d outer / d inner at the outer constants `theta`."""
        out = np.eye(len(theta))
        for law, at in zip(self.inside, self.index):
            out[np.ix_(at, at)] = law.turn(np.asarray(theta)[at])
        return out

    def where_seen(self, params: np.ndarray, weights: np.ndarray, space: str) -> "_Together":
        """The same laws about where each amplitude is seen at the (outer) constants `params`
        (kepler.refine.Inside.seen). A middle that carries a constant which the groups share is one
        middle for them all."""
        def lean(rows):
            return lambda law: on_scale(law.value, law.slopes, 0.0, weights[rows], space)[1]

        seen = np.array([law.seen(params[at], lean(rows)) for law, rows, at in zip(self.inside, self.rows, self.index)])
        for i, constants in self.inside[0].carried.items():
            if np.any(np.ptp(self.index[:, constants], axis=0) == 0):
                seen[:, i] = np.mean(seen[:, i])
        return _Together([law.about(shifts) for law, shifts in zip(self.inside, seen)], self.rows, self.index)

    def in_the_gaps(self, cols: Sequence[Sequence[np.ndarray]], space: str, weight: float):
        """kepler.fitting._in_the_gaps for every group's law between its own settings (`cols`), in all the
        constants; None for a law of several variables, or where a group has one setting."""
        looks = [_in_the_gaps(law, c, space, weight) for law, c in zip(self.inside, cols)]
        if any(look is None for look in looks):
            return None

        def look(fitted):
            each = [one(fitted[at]) for one, at in zip(looks, self.index)]

            def slopes(theta):
                rows = []
                for one, at in zip(each, self.index):
                    own = one(theta[at])
                    rows.append(np.zeros((len(own), len(theta))))
                    rows[-1][:, at] = own
                return np.concatenate(rows)

            return slopes

        return look


def _covariance_turned(cov: np.ndarray, turn: np.ndarray) -> Tuple[np.ndarray, bool]:
    """(the covariance of the outer constants, whether double precision holds it)."""
    if not np.all(np.isfinite(cov)):
        return cov, True
    with np.errstate(all="ignore"):
        out = turn @ cov @ turn.T
    held = bool(np.all(np.isfinite(out)) and np.all((np.diag(out) > 0) | (np.diag(cov) <= 0)))
    return (out if held else np.full_like(out, np.inf)), held


def _failed(common, start, message, likelihood, space, gaussian, sigma, absolute_sigma) -> GroupFit:
    k = len(start)
    nan = float("nan")
    return GroupFit(**common, params=tuple(float(v) for v in start), stderr=tuple([math.inf] * k),
                    covariance=np.full((k, k), np.inf), n_obs=common["n"], rss=nan, neg2loglik=nan, bic=nan,
                    aicc=nan, likelihood=likelihood if not gaussian else "gaussian", space=space,
                    weighted=sigma is not None or not gaussian, absolute_sigma=absolute_sigma or not gaussian,
                    error_scale=nan, ill_conditioned=False, success=False, message=message)


def _gaussian(common, laws: _Together, cols, start, y, sigma, space, absolute_sigma, inflate, max_nfev) -> GroupFit:
    n = common["n"]
    _check_space(space, y)
    weights = _point_weights(sigma, y, space)
    weighted = sigma is not None
    target = np.log(y) if space == "log" else y
    residuals, slopes = on_scale(laws.value, laws.slopes, target, weights, space)
    sol = minimise(residuals, laws.inner(start), slopes, size=data_size(target, weights), max_nfev=max_nfev)
    resid, theta = residuals(sol.params), laws.outer(sol.params)
    if not (np.all(np.isfinite(resid)) and np.all(np.isfinite(theta))):
        return _failed(common, theta, "the fitted law is not finite at every row", "gaussian", space, True,
                       sigma, absolute_sigma)
    rss = float(np.sum(resid ** 2))
    k = len(theta)
    dof = n - k
    known, none = weighted and absolute_sigma, least_sum(target, weights, space)
    if known:
        s2 = max(1.0, rss / dof) if inflate and dof > 0 else 1.0
    else:
        s2 = max(rss, none) / dof if dof > 0 else math.inf
    laws = laws.where_seen(theta, weights, space)  # (as for one law: kepler.fitting._errors)
    told = _judged(on_scale(laws.value, laws.slopes, target, weights, space)[1], laws.inner(theta), s2,
                   _needed(target, weights, rss, k, known, none),
                   laws.in_the_gaps(cols, space, float(np.median(weights))))
    cov = np.full((k, k), np.inf) if told is None else told[0] @ told[0].T
    cov, held = _covariance_turned(cov, laws.turn(theta))
    why = OPEN if told is None else UNHELD if not held else _only_bound(common["param_names"], told[1])
    stderr = tuple(float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov))
    neg2 = rss if known else float(n * math.log(max(rss, none) / n))
    bic, aicc = information(neg2, n, k)
    return GroupFit(**common, params=tuple(float(v) for v in theta), stderr=stderr,
                    covariance=cov, n_obs=n, rss=rss, neg2loglik=neg2, bic=bic, aicc=aicc, likelihood="gaussian",
                    space=space, weighted=weighted, absolute_sigma=absolute_sigma, error_scale=float(s2),
                    ill_conditioned=bool(told is None or not held or not sol.converged), success=True,
                    message=sol.message + (f"; {why}" if why else ""), inflate=bool(inflate and known))


def _likelihood(common, laws: _Together, lik, start, inflate, max_nfev) -> GroupFit:
    n = common["n"]
    sol = maximise(Model(laws.value, laws.slopes), lik, laws.inner(start), max_iter=max_nfev)
    k = len(start)
    if not math.isfinite(sol.nll):
        return _failed(common, start, sol.message, lik.name, "linear", False, None, True)
    saturated = lik.saturated()
    deviance = max(0.0, 2.0 * (sol.nll - saturated)) if saturated is not None else math.nan
    dof = n - k
    scale = max(1.0, deviance / dof) if inflate and math.isfinite(deviance) and dof > 0 else 1.0
    error_dof = None
    if "log_spread" in lik.extra_names:  # as for one law (kepler.fitting)
        error_dof = float(max(lik.n_events - k, 0))
        scale = lik.n_events / error_dof if error_dof > 0 else math.inf
    theta = laws.outer(sol.params)
    turn = np.eye(k + len(sol.extra))
    turn[:k, :k] = laws.turn(theta)
    cov_full, held = _covariance_turned(sol.covariance * scale, turn)
    unseen = getattr(lik, "n_events", 1) == 0
    separated = (isinstance(lik, Binomial) and bool(np.all((lik.k == 0) | (lik.k == lik.n)))
                 and deviance < 1e-4)
    notes = [sol.message]
    if separated:
        notes.append("perfect separation: the data only bound how sharp the law is")
    if sol.singular:
        notes.append(OPEN)
    if unseen:
        notes.append("every time is only a lower bound: no event was seen")
    bic, aicc = information(2.0 * sol.nll, lik.n_obs, k + len(lik.extra_names))
    extra_err = [float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov_full)[k:]]
    return GroupFit(**common, params=tuple(float(v) for v in theta),
                    stderr=tuple(float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov_full)[:k]),
                    covariance=cov_full[:k, :k], n_obs=lik.n_obs, rss=deviance, neg2loglik=2.0 * sol.nll, bic=bic,
                    aicc=aicc, likelihood=lik.name, space="linear", weighted=True, absolute_sigma=True,
                    error_scale=float(scale),
                    ill_conditioned=bool(sol.singular or separated or unseen or not held or not sol.converged),
                    success=True, message="; ".join(notes),
                    nuisance={e: float(v) for e, v in zip(lik.extra_names, sol.extra)},
                    nuisance_stderr=dict(zip(lik.extra_names, extra_err)), inflate=bool(inflate),
                    error_dof=error_dof)


# =============================================================================
# Which constants are shared?
# =============================================================================

@dataclass
class SharingEntry:
    shared: Tuple[str, ...]
    n_constants: int
    bic: Optional[float]
    delta_bic: Optional[float]
    lr_stat: Optional[float]  # -2 ln L above the sharing-nothing fit (divided by the overdispersion)
    lr_dof: int
    p_value: Optional[float]  # chance of a rise this large if the shared constants really are equal
    eligible: bool
    reason: str
    fit: GroupFit = field(repr=False, default=None)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable({
            "shared": list(self.shared), "n_constants": self.n_constants, "bic": self.bic,
            "delta_bic": self.delta_bic, "lr_stat": self.lr_stat, "lr_dof": self.lr_dof,
            "p_value": self.p_value, "eligible": self.eligible, "reason": self.reason,
        })


@dataclass
class Sharing:
    """Every sharing pattern tried, in selection order, and the one chosen."""

    law: str
    groups: Tuple[str, ...]
    entries: List[SharingEntry]
    best: Optional[SharingEntry]
    overdispersion: float
    note: str
    anchor: Optional[Dict[str, Any]] = None  # what kepler.groups.anchored_law did to the law

    def entry(self, shared: Sequence[str]) -> SharingEntry:
        wanted = set(shared)
        for e in self.entries:
            if set(e.shared) == wanted:
                return e
        raise KeyError(tuple(shared))

    def to_dict(self) -> Dict[str, Any]:
        return {"law": self.law, "groups": list(self.groups), "best": list(self.best.shared) if self.best else None,
                "overdispersion": self.overdispersion, "note": self.note, "anchor": self.anchor,
                "entries": [e.to_dict() for e in self.entries]}


def compare_sharing(
    skeleton: Union[str, Law],
    x,
    y,
    group,
    patterns: Optional[Sequence[Sequence[str]]] = None,
    *,
    occam_window: float = OCCAM_WINDOW,
    anchor: Union[None, str, float] = "unit",
    **kwargs,
) -> Sharing:
    """Fit every sharing pattern (each subset of the law's constants, unless `patterns` names
    some) and say which the data support (see the module docstring). Keyword arguments go to
    fit_groups. `anchor`, as in kepler.groups.compare_sharing_runs: x is counted in units of the
    middle of the data ("unit"), so that whether groups share a power law's amplitude is asked there
    and not where x's unit puts 1 (None); a value of x compares the level of any law there."""
    law, anchored = skeleton if isinstance(skeleton, Law) else get_law(skeleton), None
    if anchor is not None and law.variables == ("x",):
        from kepler.groups import anchored_law

        if isinstance(anchor, str) and anchor not in ("unit", "centre"):
            raise ValueError(f"anchor is None, \"unit\", \"centre\" or a value of x (got {anchor!r})")
        xs = np.asarray(x["x"] if isinstance(x, Mapping) else x, dtype=np.float64)
        if not isinstance(anchor, str):
            law, anchored = anchored_law(law, float(anchor))
        elif np.all(xs > 0):
            law, anchored = anchored_law(law, float(np.exp(np.mean(np.log(xs)))), level=anchor == "centre")
        elif anchor == "centre":
            law, anchored = anchored_law(law, float(np.mean(xs)))
    if patterns is None:
        patterns = [c for r in range(len(law.params) + 1) for c in itertools.combinations(law.params, r)]
    patterns = [tuple(p) for p in patterns]
    if () not in patterns:
        patterns = [(), *patterns]
    fits = {p: fit_groups(law, x, y, group, shared=p, **kwargs) for p in patterns}
    free = fits[()]
    groups = free.groups
    c = 1.0
    if kwargs.get("inflate") and free.success and free.dof > 0 and math.isfinite(free.rss):
        c = max(1.0, free.rss / free.dof)

    entries = []
    for p, f in fits.items():
        bic = None
        if f.success and math.isfinite(f.neg2loglik):
            k = f.n_constants + len(f.nuisance)
            bic = float(f.neg2loglik / c + k * math.log(max(f.n_obs, 2)))
        dof = (len(groups) - 1) * len(p)
        lr = p_value = None
        if bic is not None and free.success:
            lr = max(0.0, float((f.neg2loglik - free.neg2loglik) / c))
            p_value = float(stats.chi2.sf(lr, dof)) if dof > 0 else 1.0
        reason = ""
        if not f.success:
            reason = f.message or "fit failed"
        elif f.ill_conditioned:
            reason = "ill-conditioned fit (constants not identifiable)"
        entries.append(SharingEntry(p, f.n_constants, bic, None, lr, dof, p_value,
                                    f.success and not f.ill_conditioned and bic is not None, reason, f))
    scored = [e for e in entries if e.bic is not None]
    if scored:
        floor = min(e.bic for e in scored)
        for e in scored:
            e.delta_bic = e.bic - floor
    ordered = occam_order([e for e in entries if e.eligible], occam_window, lambda e: e.bic, lambda e: e.n_constants)
    rest = sorted((e for e in entries if not e.eligible), key=lambda e: e.bic if e.bic is not None else math.inf)
    best = ordered[0] if ordered else None
    if best is None:
        note = "no sharing pattern could be fitted"
    else:
        own = [q for q in law.params if q not in best.shared]
        note = (f"shared: {', '.join(best.shared) or 'nothing'}; per group: {', '.join(own) or 'nothing'}"
                f" (likelihood-ratio p = {best.p_value:.3g} against sharing nothing)")
    return Sharing(law.name, groups, ordered + rest, best, c, note, anchored)
