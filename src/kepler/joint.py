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

It is searched and judged as a single fit is (kepler.fitting.search, climb). It starts from each
group's own fit, with a shared constant at the median of the groups' values, and at the value of
one group after another: a group in which nothing happens, or whose settings are too far apart to
tell how steep its step is, has no say in it. And a constant that the data only bound (a law at its
limit, kepler.fitting) is only spoken of where the law is worth its constants in the groups that have
it, beside one value for each of them. The curves that are as good as the fitted ones are those that pass
the settings of every group as well: what one group leaves open of a shared constant another may settle.

Comparing sharing patterns. All patterns are fits of the same data, so their BICs compare
directly. A pattern that ties constants another leaves free is nested in it: if the tie is
true, -2 ln L rises by a chi-square on (groups - 1) x (constants tied) degrees of freedom, so
each pattern also gets a likelihood-ratio p-value against the pattern sharing nothing. With
`inflate`, every -2 ln L difference is divided by the sharing-nothing fit's reduced chi-square
(or deviance per degree of freedom) when it exceeds 1, as kepler.rank does. The chosen pattern is
the one with the fewest constants within the Occam window of the lowest BIC.
"""
from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from kepler.fitting import (
    OPEN,
    UNHELD,
    UNWRITTEN,
    Fit,
    Places,
    Settings,
    Told,
    _at_settings,
    _check_space,
    _columns,
    _jsonable,
    _judged,
    _null_nll,
    _only_bound,
    _point_weights,
    _squared,
    _variable_symbols,
    _with_values,
    at_its_limit,
    climb,
    directions,
    fit,
    in_columns,
    information,
    linear_in,
    overscatter,
    search,
    weigh,
    worth_it,
)
from kepler.laws import Law, get_law
from kepler.likelihoods import Binomial, make
from kepler.ranking import OCCAM_WINDOW, occam_order
from kepler.refine import Curves, Inside, about_the_middle
from kepler.solve import least_sum, lengths, on_scale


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
    middles: Tuple[Tuple[float, ...], ...] = ()  # of each group, as in Fit: intervals() goes by them
    # For a law at its limit, as in Fit: R with the covariance R R^T, how many directions in the constants the
    # data only bound, the stretches that they leave open, of each group, and other constants that are as good.
    spread: Optional[np.ndarray] = field(default=None, repr=False)
    loose: int = 0
    gaps: Tuple[Tuple[Tuple[float, float], ...], ...] = ()
    as_good: Tuple[Tuple[float, ...], ...] = field(default=(), repr=False)
    curves: Tuple[Curves, ...] = field(default=(), repr=False)  # (of each group)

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
        nan, place, cov, kept = float("nan"), self.groups.index(group), self.covariance[np.ix_(idx, idx)], {}
        if at_its_limit(self):
            seen, lost = (part[idx] for part in directions(self))
            size = lengths(seen.T)
            many = int(np.linalg.matrix_rank(seen / np.where(size > 0, size, 1.0)[:, None], tol=1e-6))
            root = np.column_stack([in_columns(seen, many), lost[:, np.any(lost, axis=0)]])
            cov = root @ root.T
            if many < len(idx) or np.any(lost) or self.gaps[place]:
                kept = dict(spread=root, loose=len(idx) - many, gaps=self.gaps[place], curves=self.curves[place],
                            as_good=tuple(dict.fromkeys(tuple(one[i] for i in idx) for one in self.as_good)))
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
            noise_unit="run" if self.error_dof is not None else None,
            middles=self.middles[place] if self.middles else (), **kept,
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
            "gaps": {group: [list(gap) for gap in gaps] for group, gaps in zip(self.groups, self.gaps)},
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
        self._shared = [j for j, p in enumerate(law.params) if p in shared]

    def starts(self, own: Sequence[Optional[Sequence[float]]], fallback: Sequence[float]) -> List[np.ndarray]:
        """Starting constants from each group's own fit (`fallback` where it has none): with a shared
        constant at the median of the groups' values; and, where one is shared, with every shared
        constant as one group has it, for each group in turn."""
        values = np.array([fallback if o is None else o for o in own], dtype=np.float64)
        out = np.zeros(len(self.names))
        out[self.index] = values
        first = out.copy()
        for j in self._shared:
            first[self.index[0, j]] = np.median(values[:, j])
        if not self._shared:
            return [first]
        starts = [first]
        for one in (values[g] for g, o in enumerate(own) if o is not None):
            starts.append(out.copy())
            starts[-1][self.index[0, self._shared]] = one[self._shared]
        return starts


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
    the order of the fit's `param_names`, instead of each group's own fit, which is tried where they
    lead nowhere."""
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

    observed = y_arr
    if not gaussian:
        lik = make(likelihood, y_arr, trials=trials, exposure=exposure, censored=censored)
        observed = lik.observed()

    def from_each() -> List[np.ndarray]:
        """Starts from each group's own fit (_Layout.starts). Where one was refused its constants may have run off to
        where there is no way back from: the second is then from the law's guess for such a group instead."""
        kw = dict(likelihood=likelihood)
        if gaussian:
            kw.update(space=space, absolute_sigma=absolute_sigma)
        fitted, guessed, fallback = [], [], law.initial(xdata, observed)
        for g in range(len(groups)):
            rows, own, sound = gidx == g, None, False
            xg = cols[0][rows] if law.variables == ("x",) else {v: c[rows] for v, c in zip(law.variables, cols)}
            try:
                f = fit(law, xg, y_arr[rows], sigma=_sub(sigma, rows) if gaussian else None,
                        trials=_sub(trials, rows), exposure=_sub(exposure, rows), censored=_sub(censored, rows),
                        **kw)
                own = list(f.params) if f.success and np.all(np.isfinite(f.params)) else None
                sound = not f.ill_conditioned
            except ValueError:
                pass
            fitted.append(own)
            guessed.append(own if own is not None and sound else law.initial(xg, observed[rows]))
        first, *others = layout.starts(fitted, fallback)
        return [first, *(layout.starts(guessed, fallback)[:1] if shared and guessed != fitted else []), *others]

    if p0 is not None:
        first = np.asarray(p0, dtype=np.float64).ravel()
        if len(first) != len(layout.names):
            raise ValueError(f"p0 has {len(first)} values but the fit has {len(layout.names)} constants "
                             f"({', '.join(layout.names)})")
        starts = [first]
    else:
        starts = from_each()

    expr, symbols = law.parametrized()
    group_rows = [np.flatnonzero(gidx == g) for g in range(len(groups))]
    laws = _Together.of(law, shared, cols, group_rows, layout.index)

    common = dict(name=name, law=law, groups=groups, shared=shared, param_names=tuple(layout.names), n=n,
                  middles=(Inside(expr, symbols, _variable_symbols(law.variables), cols).shifts,) * len(groups))
    if problem:
        return _failed(common, starts[0], problem, likelihood, space, gaussian, sigma, absolute_sigma)
    if gaussian:
        _check_space(space, y_arr)
        # (in log space every y counts by its own size, where the law itself is asked for)
        count = _point_weights(sigma, y_arr, space) / (np.abs(y_arr) if space == "log" else 1.0)
    else:
        count = weigh(lik, np.full(n, float(np.mean(observed))))
    linear = sorted({int(at[j]) for at in layout.index for j in linear_in(expr, symbols)})

    def nearest(starts):
        """The first of the starts, the second, and of the others the three that leave least; all with the
        constants that the law is linear in by least squares, since one group's rate says nothing of the
        amplitude that another had with a rate of its own. And the first as it is: where all of those are
        shared, nothing else is left of what tells the starts apart."""
        if not shared:
            return starts
        first, *others = (laws.rest_by_least_squares(p, linear, observed, count) for p in starts)
        out = [first[1]]
        for one in (starts[0], *(p for _, p in others[:1] + sorted(others[1:], key=lambda one: one[0])[:3])):
            if not any(np.allclose(one, o, rtol=1e-6, atol=0.0) for o in out):
                out.append(one)
        return out

    def beside(amiss, astray):
        return nearest(from_each()) if astray else []

    group_cols = [[c[rows] for c in cols] for rows in group_rows]
    starts = starts if p0 is not None else nearest(starts)
    others = beside if p0 is not None else None
    if not gaussian:
        return _likelihood(common, laws, group_cols, lik, starts, others, inflate, max_nfev)
    return _gaussian(common, laws, group_cols, starts, others, y_arr, sigma, space, absolute_sigma, inflate, max_nfev)


class _Together:
    """One law in every group, each written as kepler.refine.Inside has it, as a law of all the groups'
    constants in one vector: its value and slopes over all rows, and the constants in the solver's form
    (`inner`) and back. `rows`: each group's; `index`: where its constants stand in the vector."""

    def __init__(self, inside: Sequence[Inside], rows: Sequence[np.ndarray], index: np.ndarray):
        self.inside, self.rows, self.index = inside, rows, index
        self.shifts = tuple(shift for law in inside for shift in law.shifts)
        self._size = sum(len(r) for r in rows), int(np.max(index)) + 1

    @classmethod
    def of(cls, law: Law, shared: Sequence[str], cols: Sequence[np.ndarray], rows: Sequence[np.ndarray],
           index: np.ndarray) -> "_Together":
        """Every group's law written about one middle (kepler.refine.Inside). A constant that the groups
        share stays as it is where the exponent beside it is each group's own: it is then the value
        where x is 1 (or 0) that is shared, and nowhere else are the groups level."""
        (expr, symbols), variables = law.parametrized(), _variable_symbols(law.variables)
        free = {s for p, s in zip(law.params, symbols) if p not in shared}
        _, _, amplitudes, polynomials, _ = about_the_middle(expr, tuple(symbols), variables)
        leave = [s for s, _, e in amplitudes if s not in free and e.free_symbols & free]
        leave += [s for constants, _ in polynomials for k, s in enumerate(constants)
                  if s not in free and free & set(constants[k + 1:])]
        return cls([Inside(expr, symbols, variables, [c[r] for c in cols], whole=cols, leave=leave) for r in rows],
                   rows, index)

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

    def curves(self, inner: np.ndarray) -> Tuple[Curves, ...]:
        """Curves by their inner constants, a row each: of each group."""
        return tuple(law.curves(np.unique(inner[:, at], axis=0)) for law, at in zip(self.inside, self.index))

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

    def as_it_stands(self) -> "_Together":
        return _Together([law.as_it_stands() for law in self.inside], self.rows, self.index)

    def middles(self, params: np.ndarray, weights: np.ndarray, space: str) -> Tuple[Tuple[float, ...], ...]:
        """Where the amplitudes of each group are seen at the constants `params`, for kepler.intervals: of the
        whole law, with those that `leave` keeps as they are here."""
        out = []
        for law, rows, at in zip(self.inside, self.rows, self.index):
            whole = Inside(*law.written)

            def lean(one, rows=rows):
                return on_scale(one.value, one.slopes, 0.0, weights[rows], space)[1]

            out.append(tuple(whole.seen(np.asarray(params)[at], lean)))
        return tuple(out)

    def rest_by_least_squares(self, params: np.ndarray, linear: Sequence[int], y: np.ndarray,
                              count: np.ndarray) -> Tuple[float, np.ndarray]:
        """(what is left, the constants) with those at the places `linear`, in which the law is linear, by
        least squares, a row counting by `count`, and the others as they are in `params`; those as they are,
        and infinite, where that cannot be done."""
        try:
            law = self.where_seen(params, count, "linear")
        except ValueError:  # (constants that are not finite there)
            return math.inf, params
        with np.errstate(all="ignore"):
            p = law.inner(params)
            p[linear] = 0.0
            columns, rest = law.slopes(p)[:, linear] * count[:, None], (y - law.value(p)) * count
            size = lengths(columns)
            if not (np.all(np.isfinite(columns)) and np.all(np.isfinite(rest))):
                return math.inf, params
            size = np.where(size > 0, size, 1.0)
            if len(size):
                p[linear] = np.linalg.lstsq(columns / size, rest, rcond=None)[0] / size
            left, out = float(np.sum((law.value(p) - y) ** 2 * count ** 2)), law.outer(p)
        return (left, out) if math.isfinite(left) and np.all(np.isfinite(out)) else (math.inf, params)

    def worth_it(self, apart, left, none, size, known: bool) -> np.ndarray:
        """For each constant whether the law is worth its constants (kepler.fitting.worth_it) in the groups
        that have it, beside one value for each of them: from what one value leaves of each group's rows, what
        the law does, what rounding would, and how many rows there are. That something happens in one group, or
        that their levels differ, is no reason to speak of a limit in another."""
        out = np.zeros(self._size[1], dtype=bool)
        for j in range(len(out)):
            have = np.any(self.index == j, axis=1)
            a, b, c, n = (float(np.sum(np.asarray(v, dtype=np.float64)[have])) for v in (apart, left, none, size))
            out[j] = worth_it(a, b, c, n, len(np.unique(self.index[have])) - int(np.sum(have)), known)
        return out

    def at_settings(self, cols: Sequence[Sequence[np.ndarray]], space: str, weights: np.ndarray,
                    rates: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None) -> Optional[Settings]:
        """kepler.fitting._at_settings of every group's law, in all the constants: at its own settings (`cols`),
        between them, and at the other groups' that lie there, for a step which they share may be placed by
        those; between them only of the groups that have two settings. None for a law of several variables,
        where no group has, or where one has fewer settings than constants of its own: what it leaves open is no
        limit of the law's."""
        own = int(np.sum(np.ptp(self.index, axis=0) > 0))
        others = np.concatenate([c[0] for c in cols])
        each = [(g, _at_settings(law, c, space, weights[rows], own, others,
                                 None if rates is None else (rates[0][at], rates[1][rows], rates[2])), at)
                for g, (law, c, rows, at) in enumerate(zip(self.inside, cols, self.rows, self.index))]
        enough = [one for one in each if one[1] is not None and one[1].places is not None]
        if not enough or any(len(np.unique(c[0])) < own for c in cols):
            return None

        def together(parts, name):
            return lambda theta: np.concatenate([getattr(part, name)(theta[at]) for _, part, at in parts])

        def in_all(parts, name):
            def slopes(theta):
                rows = []
                for _, part, at in parts:
                    own = getattr(part, name)(theta[at])
                    rows.append(np.zeros((len(own), len(theta))))
                    rows[-1][:, at] = own
                return np.concatenate(rows)

            return slopes

        def look(fitted):
            parts = [(g, one.places(fitted[at]), at) for g, one, at in enough]
            ends = np.cumsum([0, *(len(places.sure) for _, places, _ in parts)])

            def gaps(open_):
                return np.concatenate([np.insert(places.gaps(open_[first:last]), 0, g, axis=1)
                                       for (g, places, _), first, last in zip(parts, ends, ends[1:])])

            sure = np.concatenate([places.sure for _, places, _ in parts])
            slopes = (in_all(parts, name) for name in ("lean", "between", "some"))
            return Places(together(parts, "curve"), *slopes, gaps, sure)

        return Settings(together(each, "seen"), in_all(each, "held"),
                        tuple(sorted({int(at[j]) for _, one, at in each for j in one.bent})), look, self.outer)


def _covariance_turned(cov: np.ndarray, turn: np.ndarray) -> Tuple[np.ndarray, bool]:
    """(the covariance of the outer constants, whether double precision holds it)."""
    if not np.all(np.isfinite(cov)):
        return cov, True
    with np.errstate(all="ignore"):
        out = turn @ cov @ turn.T
    held = bool(np.all(np.isfinite(out)) and np.all((np.diag(out) > 0) | (np.diag(cov) <= 0)))
    return (out if held else np.full_like(out, np.inf)), held


def _at_its_limit(told: Optional[Told], groups: Sequence[str]) -> Dict[str, Any]:
    """What a GroupFit keeps of what the data say of a law at its limit (`told`, of the constants as they are
    written); nothing of any other."""
    if told is None or told.others is None:
        return {}
    gaps = tuple(tuple((low, high) for g, low, high in told.gaps.tolist() if g == i) for i in range(len(groups)))
    return dict(spread=told.root, loose=told.loose, gaps=gaps, as_good=tuple(map(tuple, told.others.tolist())),
                curves=told.curves)


def _failed(common, start, message, likelihood, space, gaussian, sigma, absolute_sigma) -> GroupFit:
    k = len(start)
    nan = float("nan")
    return GroupFit(**common, params=tuple(float(v) for v in start), stderr=tuple([math.inf] * k),
                    covariance=np.full((k, k), np.inf), n_obs=common["n"], rss=nan, neg2loglik=nan, bic=nan,
                    aicc=nan, likelihood=likelihood if not gaussian else "gaussian", space=space,
                    weighted=sigma is not None or not gaussian, absolute_sigma=absolute_sigma or not gaussian,
                    error_scale=nan, ill_conditioned=False, success=False, message=message)


def _told_of(laws: _Together, cols, theta, target, weights, space, resid, s2: float, known: bool) -> Optional[Told]:
    """What the data say of the groups' constants `theta` (kepler.fitting._judged), as they are written; `resid`: how
    far the laws are from the values, over their errors."""
    apart = []
    for rows in laws.rows:
        w2 = weights[rows] ** 2
        apart.append(np.sum(w2 * (target[rows] - np.sum(w2 * target[rows]) / np.sum(w2)) ** 2))
    needed = laws.worth_it(apart, [np.sum(resid[r] ** 2) for r in laws.rows],
                           [least_sum(target[r], weights[r], space) for r in laws.rows],
                           [len(r) for r in laws.rows], known)
    told = _judged(on_scale(laws.value, laws.slopes, target, weights, space)[1], laws.inner(theta), s2, needed,
                   laws.at_settings(cols, space, weights))
    return None if told is None else told.written(laws, theta)


def judged_again(fit: GroupFit, x: np.ndarray, group: np.ndarray, target: np.ndarray, per: np.ndarray) -> GroupFit:
    """kepler.fitting.judged_again for groups: `x`, `target` (on the fit's scale), its variances `per` and which
    group, by its place, each is of."""
    with np.errstate(all="ignore"):
        weights = 1.0 / np.sqrt(per)
    if fit.ill_conditioned or not np.all(np.isfinite(weights)):
        return fit
    rows = [np.flatnonzero(group == g) for g in range(len(fit.groups))]
    index = np.array([[fit.param_names.index(fit._key(p, label)) for p in fit.law.params] for label in fit.groups])
    theta = np.asarray(fit.params, dtype=np.float64)
    laws = _Together.of(fit.law, fit.shared, [x], rows, index).where_seen(theta, weights, fit.space)
    with np.errstate(all="ignore"):
        resid = on_scale(laws.value, laws.slopes, target, weights, fit.space)[0](laws.inner(theta))
    told = _told_of(laws, [[x[r]] for r in rows], theta, target, weights, fit.space, resid, 1.0, True)
    if told is None or not _squared(told.root)[1]:
        return fit
    gaps = [(g, *gap) for g, group_gaps in enumerate(fit.gaps) for gap in group_gaps]
    before = Told(fit.spread, fit.loose, np.array(fit.as_good) if fit.as_good else None, np.array(gaps).reshape(-1, 3))
    was, now = (_only_bound(fit.param_names, one, fit.groups) for one in (before, told))
    message = fit.message.removesuffix(f"; {was}") if was else fit.message
    kept = _at_its_limit(told, fit.groups) or dict(spread=None, loose=0, gaps=(), as_good=(), curves=())
    return dataclasses.replace(fit, message=message + (f"; {now}" if now else ""), **kept)


def _gaussian(common, laws: _Together, cols, starts, others, y, sigma, space, absolute_sigma, inflate,
              max_nfev) -> GroupFit:
    n = common["n"]
    weights = _point_weights(sigma, y, space)
    weighted = sigma is not None
    target = np.log(y) if space == "log" else y
    found = search(laws, lambda p: laws.where_seen(p, weights, space), target, weights, space, starts, max_nfev, others)
    if found is None:
        return _failed(common, starts[0], "the law is not finite at its starting constants", "gaussian", space, True,
                       sigma, absolute_sigma)
    theta, sol, laws, written = found
    resid = on_scale(laws.value, laws.slopes, target, weights, space)[0](sol.params)
    with np.errstate(all="ignore"):
        rss = float(np.sum(resid ** 2))
    if not (math.isfinite(rss) and written):
        why = "the fitted law is not finite at every row" if written else UNWRITTEN
        return _failed(common, theta, why, "gaussian", space, True, sigma, absolute_sigma)
    k = len(theta)
    dof = n - k
    known, none = weighted and absolute_sigma, least_sum(target, weights, space)
    if known:
        s2 = max(1.0, rss / dof) if inflate and dof > 0 else 1.0
    else:
        s2 = max(rss, none) / dof if dof > 0 else math.inf
    laws = laws.where_seen(theta, weights, space)  # (as for one law: kepler.fitting._errors)
    common = dict(common, middles=laws.middles(theta, weights, space))
    told = _told_of(laws, cols, theta, target, weights, space, resid, s2, known)
    cov, held, why = np.full((k, k), np.inf), False, OPEN
    if told is not None:
        cov, held = _squared(told.root)
        why = _only_bound(common["param_names"], told, common["groups"]) if held else UNHELD
    kept = dict(covariance=cov) | (_at_its_limit(told, common["groups"]) if held else {})
    stderr = tuple(float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov))
    neg2 = rss if known else float(n * math.log(max(rss, none) / n))
    bic, aicc = information(neg2, n, k)
    return GroupFit(**common, params=tuple(float(v) for v in theta), stderr=stderr, **kept,
                    n_obs=n, rss=rss, neg2loglik=neg2, bic=bic, aicc=aicc, likelihood="gaussian",
                    space=space, weighted=weighted, absolute_sigma=absolute_sigma, error_scale=float(s2),
                    ill_conditioned=bool(not held or not sol.converged), success=True,
                    message=sol.message + (f"; {why}" if why else ""), inflate=bool(inflate and known))


def _likelihood(common, laws: _Together, cols, lik, starts, others, inflate, max_nfev) -> GroupFit:
    k, told = len(starts[0]), None

    def seen_from(start):
        return laws.where_seen(start, weigh(lik, laws.as_it_stands().value(laws.as_it_stands().inner(start))), "linear")

    laws, sol, written = climb(laws, seen_from, lik, starts, max_nfev, others)
    if not (math.isfinite(sol.nll) and written):
        why, there = (sol.message, starts[0]) if written else (UNWRITTEN, laws.outer(sol.params))
        return _failed(common, there, why, lik.name, "linear", False, None, True)
    theta, mu = laws.outer(sol.params), laws.value(sol.params)
    if not np.all(np.isfinite(theta)):
        return _failed(common, theta, UNWRITTEN, lik.name, "linear", False, None, True)
    with np.errstate(all="ignore"):
        says = lik.told(mu)
        says = np.sqrt(lik.weight(mu, sol.extra) if says is None else says)
    common = dict(common, middles=laws.middles(theta, says, "linear"))
    saturated = lik.saturated()
    deviance = max(0.0, 2.0 * (sol.nll - saturated)) if saturated is not None else math.nan
    scale, error_dof = overscatter(lik, mu, deviance, k) if inflate else 1.0, None
    if "log_spread" in lik.extra_names:  # as for one law (kepler.fitting)
        error_dof = float(max(lik.n_events - k, 0))
        scale = lik.n_events / error_dof if error_dof > 0 else math.inf
    if sol.converged and not lik.extra_names:  # (as in kepler.fitting._fit_likelihood)
        about, parts = laws.where_seen(theta, says, "linear"), [lik.subset(r) for r in laws.rows]
        apart = [(2.0 * _null_nll(part), 2.0 * part.nll(mu[r])) for part, r in zip(parts, laws.rows)]

        def judged():
            one_value, law = np.array(apart).T / scale
            needed = laws.worth_it(one_value, law, [0.0] * len(parts), [part.n_obs for part in parts], True)
            inner = about.inner(theta)
            return _judged(lambda p: says[:, None] * about.slopes(p), inner, scale, needed,
                           about.at_settings(cols, "linear", says, (inner, lik.size, isinstance(lik, Binomial))))

        told = judged()
        if inflate and told is not None and told.loose:
            scale = overscatter(lik, mu, deviance, k - told.loose)
            told = judged()
        told = told if sol.singular or (told is not None and told.others is not None) else None
    if told is not None:
        told = told.written(about, theta)
        cov_full, held = _squared(told.root)
    else:
        turn = np.eye(k + len(sol.extra))
        turn[:k, :k] = laws.turn(theta)
        cov_full, held = _covariance_turned(sol.covariance * scale, turn)
    kept, bound = dict(covariance=cov_full[:k, :k]), _only_bound(common["param_names"], told, common["groups"])
    if held:
        kept |= _at_its_limit(told, common["groups"])
    unseen = getattr(lik, "n_events", 1) == 0
    separated = (isinstance(lik, Binomial) and bool(np.all((lik.k == 0) | (lik.k == lik.n)))
                 and deviance < 1e-4)
    notes = [sol.message]
    if separated:
        notes.append("perfect separation: the data only bound how sharp the law is")
    open_ = sol.singular and told is None
    if open_:
        notes.append(OPEN)
    elif not held:
        notes.append(UNHELD)
    elif bound:
        notes.append(bound)
    if unseen:
        notes.append("every time is only a lower bound: no event was seen")
    bic, aicc = information(2.0 * sol.nll, lik.n_obs, k + len(lik.extra_names))
    extra_err = [float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov_full)[k:]]
    return GroupFit(**common, params=tuple(float(v) for v in theta),
                    stderr=tuple(float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov_full)[:k]),
                    **kept, n_obs=lik.n_obs, rss=deviance, neg2loglik=2.0 * sol.nll, bic=bic,
                    aicc=aicc, likelihood=lik.name, space="linear", weighted=True, absolute_sigma=True,
                    error_scale=float(scale),
                    ill_conditioned=bool(open_ or separated or unseen or not held or not sol.converged),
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


def tied_away(free: GroupFit, tied: GroupFit) -> int:
    """How many constants less a fit that shares some has to follow the rows with: not counted are directions
    that the data only bound (of two groups that each jump between the same two settings, where they do so is
    nothing that a tie takes away), unless there is nothing else that it does."""
    q = tied_all = free.n_constants - tied.n_constants
    q -= free.loose - tied.loose
    return q if 0 < q < tied_all else tied_all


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
        c = free.error_scale if free.likelihood != "gaussian" else max(1.0, free.rss / free.dof)

    entries = []
    for p, f in fits.items():
        bic = None
        if f.success and math.isfinite(f.neg2loglik):
            k = f.n_constants + len(f.nuisance)
            bic = float(f.neg2loglik / c + k * math.log(max(f.n_obs, 2)))
        dof = tied_away(free, f)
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
        tested = "" if best.p_value is None else f" (likelihood-ratio p = {best.p_value:.3g} against sharing nothing)"
        note = f"shared: {', '.join(best.shared) or 'nothing'}; per group: {', '.join(own) or 'nothing'}{tested}"
    return Sharing(law.name, groups, ordered + rest, best, c, note, anchored)
