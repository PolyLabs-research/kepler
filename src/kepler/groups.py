"""
groups.py - One law across several groups, from repeated runs: which constants the groups
share, with error bars from the runs themselves and tests that allow for how few there are.

    runs = {"square": summarise(x1, y1, "log"), "hexagon": summarise(x2, y2, "log")}
    f = fit_group_runs("power", runs, shared=("b",))    one exponent, an amplitude per group
    compare_sharing_runs("power", runs)                 which constants do the groups share?
    heldout_test(f, new_runs)                           its predictions at settings it never saw

`kepler.joint` fits one law across groups and compares sharing patterns, taking each row's
error as given and exact. With errors made from a few runs that is the mistake `kepler.runs`
was written to mend: each setting's own scatter from three runs, taken as exact, makes groups
that share an exponent look different a third of the time at the 1% level
(benchmark/groups.py). Here the errors come from the runs as in `kepler.runs`, and they are
shared by every sharing pattern, so the patterns are compared with the same errors.

The model. On the fit scale each run is its group's law at its setting plus independent normal
scatter. `scatter` says how the scatter is taken to vary:

    "pooled"    one variance for every setting of every group, estimated from the runs about
                their own setting's mean (N - K degrees of freedom over all the groups)
    "varying"   log v = a_g + b (z - zbar): a level for each group and one power b of the
                setting's mean (z its log), fitted to the settings' variance estimates by their
                likelihood. Groups often differ in how much their runs scatter (a lattice, a
                material, an instrument), and within a group the scatter often follows the
                signal ("Scatter that follows the mean" in kepler.runs).

Fitting. The constants are the count-weighted least-squares fit of every group at once
(kepler.fit_groups), shared constants common to the groups and the rest each group's own. They
do not depend on the variances. Their covariance is the sandwich sum_i (v_i / n_i) a_i a_i^T,
a_i how far the constants move for an error in setting i's mean, which for one pooled variance
is the usual s^2 (J^T N J)^-1. A fit's score (its rss, BIC and AICc) is taken at the constants that
do best by the variances, as in `kepler.runs` ("Scatter that follows the mean" there says why);
for one pooled variance those are the reported ones. A joint fit is not looked at for terms that
cancel, as a fit of one group is: it is flagged only when its constants cannot be told apart or
it did not converge.

Is a constant shared? The classical test of a tie, the extra sum of squares: D is how much the
count-weighted sum of squares about the law rises when the constants are tied across the
groups. If the tie is true D is a quadratic form in the settings' errors, e^T M e, whose
expected value is sum_i M_ii v_i / n_i, and the statistic is D over that expectation, with the
variances estimated. For one pooled variance that is D / (q s^2) for q constants tied away, and
it follows F(q, nu) exactly when the law is linear in its constants on the fit scale: the test
is then the textbook one. For varying scatter its p comes from simulating the procedure (each
setting's mean and variance estimate drawn, the variance function fitted again, the statistic
computed again). Unlike a test on the fitted constants themselves, it does not depend on how
the law is written (an amplitude or its logarithm). Of groups that each jump between the same two settings
(a law at its limit, kepler.fitting) a tie on where they do so takes nothing away: it is not counted in q.

Which pattern? As kepler.compare_sharing: every pattern's BIC with the variances above (the
same for every pattern), and the pattern with the fewest constants within the Occam window of
the lowest. Each pattern also carries the test of its ties against sharing nothing.

What can be said. BIC's choice between two patterns with as many constants each (one exponent
and an amplitude per group, or one amplitude and an exponent per group) is a coin's when the
data cannot tell them apart, and a tie that is not rejected is not thereby true. So
`sharing_verdict` says only what the tests support. A tie that is rejected shows a difference;
one that is not shows nothing. The patterns whose ties are not rejected, and that are not part
of a larger pattern also not rejected, are the simplest accounts the data allow. If there is
one, the groups are shown to differ in every constant outside it (tying any of them as well
was rejected) and are not distinguished in the constants inside it. If there are several, the
groups differ and the data do not say in which constant, unless BIC separates the accounts by a
margin.

The held-out test. As in kepler.runs, over every group's new settings at once: the
predictions' errors are correlated within a group, and across groups through the shared
constants. Pooled: d^2 / m ~ F(m, nu) with everything but the new means fixed beforehand.
Varying: the variance function is fitted again to the fit settings' runs and the new settings'
runs together, and the p comes from simulating the whole procedure.

Where the level is compared. A power law's amplitude a is its value at x = 1 and an
exponential's its value at x = 0, which for most data is far outside what was measured. Out
there the amplitude and the exponent trade off, and "one exponent, an amplitude for each group"
cannot be told from "one amplitude, an exponent for each": in the benchmark the verdict could
not say which of the two differed nine times in ten. `anchor` writes the law about a point
inside the data instead, a (x / x0)^b for a x^b, so that its first constant is the law's value
at x0. The fits and their predictions are the same; what changes is the question the tie on
that constant asks, from "do the groups' curves meet at x = 1?" to "are the groups level with
each other where they were measured?". `anchor="centre"` takes x0 at the middle of the
settings (anchor_point); a number takes it there. A law is anchored through whichever constant
scales it (a in a x^b) or shifts it (b in a x + b); a law with neither is left as it is. A power
of x inside it is written about x0 as well: in c + a x^b, c is then the level at x0 and a the size
of the power there.

`anchor="unit"` does the second alone: x is counted in units of the middle setting. Whether two
curves meet at x = 1 is another question in metres than in kilometres, and compare_sharing_runs
does not ask it unless told to (`anchor=None`); the constants that x's unit has no part in (the
plateau of a logistic, the value at x = 0 of an exponential) are left alone.

What this does not handle. Robust summaries; counts and successes (kepler.fit_groups takes
their likelihoods, with no dispersion from runs); groups whose runs are not independent of each
other.
"""
from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import sympy
from scipy import stats

from kepler.fitting import (_influence, _on_link, _proportional, at_its_limit, directions, from_influence, information,
                            loose_errors)
from kepler.joint import GroupFit, Sharing, SharingEntry, compare_sharing, fit_groups, judged_again, tied_away
from kepler.laws import X, Law, get_law
from kepler.ranking import OCCAM_WINDOW, occam_order
from kepler.runs import (NOT_SOUND, SLOPE_LIMIT, HeldoutTest, Runs, _covariate, _least, _seed, heldout_statistic,
                         not_said, over_its_errors, without_the_open)

SCATTER = ("pooled", "varying")


@dataclass(frozen=True)
class _Stack:
    """Every group's settings, one group after another, each group's by rising x."""

    space: str
    groups: Tuple[str, ...]
    index: np.ndarray   # each setting's group, as a position in `groups`
    x: np.ndarray
    counts: np.ndarray
    centre: np.ndarray
    s2: np.ndarray      # each setting's variance estimate on the fit scale (0 where one run)
    nu: np.ndarray      # its degrees of freedom

    @property
    def settings(self) -> int:
        return len(self.x)

    @property
    def y(self) -> np.ndarray:
        return np.exp(self.centre) if self.space == "log" else self.centre.copy()

    @property
    def labels(self) -> List[str]:
        return [self.groups[g] for g in self.index]


def _stack(runs: Mapping[str, Runs], groups: Optional[Sequence[str]] = None) -> _Stack:
    if not isinstance(runs, Mapping) or not runs:
        raise ValueError("runs: a mapping from each group's label to its Runs")
    labels = tuple(str(g) for g in runs)
    order = tuple(groups) if groups is not None else labels
    unknown = [g for g in labels if g not in order]
    if unknown:
        raise ValueError(f"unknown group {', '.join(unknown)}; groups: {', '.join(order)}")
    by_label = {str(g): r for g, r in runs.items()}
    spaces = {r.space for r in by_label.values()}
    if len(spaces) != 1:
        raise ValueError("every group's runs must be summarised in the same space")
    if any(r.method != "mean" for r in by_label.values()):
        raise ValueError("groups are fitted to plain means: summarise without robust=True")
    index, x, counts, centre, s2, nu = [], [], [], [], [], []
    for g, label in enumerate(order):
        r = by_label.get(label)
        if r is None:
            continue
        rows = np.argsort(r.x, kind="stable")
        n = r.counts[rows].astype(np.float64)
        dof = n - 1.0
        index.append(np.full(r.settings, g))
        x.append(r.x[rows])
        counts.append(n)
        centre.append(r.centre[rows])
        s2.append(np.where(dof > 0, r.within[rows] / np.maximum(dof, 1.0), 0.0))
        nu.append(dof)
    cat = np.concatenate
    return _Stack(spaces.pop(), order, cat(index), cat(x), cat(counts), cat(centre), cat(s2), cat(nu))


def stack_order(runs: Mapping[str, Runs], groups: Optional[Sequence[str]] = None) -> List[Tuple[str, float]]:
    """(group, x) of every setting in the order this module keeps them: the groups in the order
    given (the mapping's own, by default), each group's settings by rising x. Predictions and
    their `parts` for a held-out test are in this order."""
    stack = _stack(runs, groups)
    return [(stack.groups[g], float(v)) for g, v in zip(stack.index, stack.x)]


# =============================================================================
# The variance of a run, by setting
# =============================================================================

def _variance_design(scatter: str, index: np.ndarray, z: Optional[np.ndarray], nu: np.ndarray,
                     n_groups: int) -> Tuple[np.ndarray, float, List[str]]:
    """(X, zbar, names): log v = X beta. Pooled: one level. Varying: a level for each group
    (one for all when some group has no repeated runs to give it one) and, when the means all
    have one sign, a slope in the log of the setting's mean about its nu-weighted mean zbar."""
    k = len(index)
    if scatter == "pooled":
        return np.ones((k, 1)), 0.0, ["level"]
    per_group = np.array([float(np.sum(nu[index == g])) for g in range(n_groups)])
    present = [g for g in range(n_groups) if np.any(index == g)]
    if all(per_group[g] > 0 for g in present) and len(present) > 1:
        columns = [(index == g).astype(np.float64) for g in present]
        names = [f"level[{g}]" for g in present]
    else:
        columns, names = [np.ones(k)], ["level"]
    zbar = 0.0
    total = float(np.sum(nu))
    if z is not None and total > 0:
        zbar = float(np.sum(nu * z) / total)
        zc = z - zbar
        if len(columns) > 1:  # about each group's own mean, so that no level waits on the slope
            for g in present:
                rows = index == g
                zc[rows] = z[rows] - float(np.sum(nu[rows] * z[rows]) / per_group[g])
        spare = int(np.sum(nu > 0)) - len(columns)
        if spare >= 2 and float(np.sum(nu * zc * zc)) > 1e-12 * total:
            columns.append(zc)
            names.append("power")
    return np.column_stack(columns), zbar, names


def _variance_solve(s2, X: np.ndarray, nu: np.ndarray, slope: bool, iterations: int = 25) -> np.ndarray:
    """beta of log v = X beta, fitted to variance estimates s2 on nu degrees of freedom by the
    likelihood of a variance (Fisher scoring; the information does not depend on beta). Leading
    axes of s2 are separate problems. The last column is the power when `slope`."""
    s2 = np.asarray(s2, dtype=np.float64)
    levels = X[:, : X.shape[1] - 1] if slope else X
    pooled = (s2 * nu) @ levels / (nu @ levels)                       # each level's own runs
    whole = np.sum(nu * s2, axis=-1, keepdims=True) / np.sum(nu)
    beta = np.log(np.maximum(np.where(pooled > 0, pooled, 1e-11 * whole), 1e-300))
    if X.shape[1] == 1:
        return beta
    if slope:
        beta = np.concatenate([beta, np.zeros((*beta.shape[:-1], 1))], axis=-1)
    info = (X * nu[:, None]).T @ X
    step = np.linalg.pinv(info) @ (X * nu[:, None]).T                 # p x K
    for _ in range(iterations):
        with np.errstate(all="ignore"):
            u = s2 / np.exp(beta @ X.T) - 1.0
        u = np.where(np.isfinite(u), u, 0.0)
        beta = beta + np.clip(u @ step.T, -1.0, 1.0)
        if slope:
            beta[..., -1] = np.clip(beta[..., -1], -SLOPE_LIMIT, SLOPE_LIMIT)
    return beta


def _sum_dof(X: np.ndarray, nu: np.ndarray, weights: np.ndarray) -> float:
    """The degrees of freedom of a sum of the fitted variances, sum_i c_i v_i, given its terms
    `weights` = c_i v_i (Satterthwaite, by the delta method on log v = X beta)."""
    total = float(np.sum(weights))
    if total <= 0 or X.shape[1] == 1:  # one level: all of them, whatever the terms
        return float(np.sum(nu))
    info = (X * nu[:, None]).T @ X / 2.0
    lean = X.T @ weights
    spread = float(lean @ np.linalg.pinv(info) @ lean)
    return 2.0 * total * total / spread if spread > 0 else float(np.sum(nu))


# =============================================================================
# A law written about a point inside the data
# =============================================================================

def anchor_point(runs: Mapping[str, Runs]) -> float:
    """The setting at the middle of the data: the one nearest the run-weighted mean of every
    group's settings, on the log scale when every x is positive (the smaller of two as near)."""
    stack = _stack(runs)
    place = np.log(stack.x) if np.all(stack.x > 0) else stack.x
    centre = float(np.sum(stack.counts * place) / np.sum(stack.counts))
    away = np.abs(place - centre)
    # (of 8, 16, 32 and 64 two are as near but for rounding, which another unit rounds otherwise)
    return float(np.min(stack.x[away <= np.min(away) + 1e-9 * np.ptp(place)]))


def _anchor_constant(expr: sympy.Expr, symbols: Sequence[sympy.Symbol]) -> Optional[Tuple[int, str]]:
    """(which constant, "scale" or "offset"): the first the law is proportional to, or else
    the first that is added to it; None when it has neither."""
    for i, symbol in enumerate(symbols):
        if _proportional(expr, symbol):
            return i, "scale"
    for i, symbol in enumerate(symbols):
        try:
            if sympy.simplify(sympy.diff(expr, symbol) - 1) == 0:
                return i, "offset"
        except Exception:  # simplify can fail on unusual expressions: then not this constant
            continue
    return None


def _powers_about(expr: sympy.Expr, symbols: Sequence[sympy.Symbol], at: sympy.Symbol):
    """(`expr` with each a*x**b in it, b a constant, written a*(x/x0)**b, {a: b}): the same law, whose
    `a` is that term's size at x0 and not where x is 1, wherever that lies in x's unit. (Worked out
    apart, x**b and x0**b leave the range of a double where their ratio is about 1.)"""
    moved = {}
    for symbol in symbols:
        slope = sympy.diff(expr, symbol)
        if symbol in slope.free_symbols:
            continue
        for power in sympy.Mul.make_args(slope):
            beside = slope / power
            if (power.is_Pow and power.base == X and power.exp.free_symbols and X not in power.exp.free_symbols
                    and not any(p.base == X and p.exp.free_symbols for p in beside.atoms(sympy.Pow))):
                rest = expr.xreplace({symbol: sympy.Integer(0)})
                expr, moved[symbol] = rest + symbol * beside * (X / at) ** power.exp, power.exp
                break
    return expr, moved


def anchored_law(law: Union[str, Law], x0: float, level: bool = True) -> Tuple[Law, Optional[dict]]:
    """(`law` written about x0, what was done): the same law with x counted in units of x0, so that the
    a of a*x**b is that term's size at x0 and the b of a*log(x) + b the law's value there; and, with
    `level`, with the constant that scales or shifts the law replaced by its value at x0, under the
    same name. {"x": x0, "constant": the name of that constant (or of the first whose meaning
    changed), "kind": "scale", "offset" or "unit"}; (the law itself, None) when there is nothing to
    write otherwise, or it is not a law of x alone."""
    law = law if isinstance(law, Law) else get_law(law)
    if law.variables != ("x",) or law.domain_problem(np.array([float(x0)])):
        return law, None
    expr, symbols = law.parametrized()
    at = sympy.Symbol("x0__", positive=True if x0 > 0 else None)
    about, moved = _powers_about(expr, symbols, at) if x0 > 0 else (expr, {})
    logs = _log_level(about, symbols) if x0 > 0 else None
    if logs is not None:
        about = about.xreplace({sympy.log(X): sympy.log(X / at)})
    found = _anchor_constant(expr, symbols) if level else logs
    if found is None and not moved:
        return law, None
    written, i, kind = about, None, "unit"
    if found is not None:
        i, kind = found[0], found[1] if level else "unit"
        symbol = symbols[i]
        if level and found[1] == "scale":
            unit = about.subs(symbol, 1)
            written = symbol * _one_exponent(unit / unit.subs(X, at))
        elif level:
            rest = about.subs(symbol, 0)
            written = symbol + rest - rest.subs(X, at)
    if written.subs(at, sympy.Float(float(x0))).has(sympy.zoo, sympy.nan):  # the law is not there at x0
        return law, None
    value = sympy.lambdify([X, *symbols], expr, "numpy")
    exponents = {symbols.index(s): sympy.lambdify([*symbols], e, "numpy") for s, e in moved.items()}
    slope = sympy.lambdify([*symbols], sympy.expand(expr).coeff(sympy.log(X)), "numpy")

    def turned(values, i=i, value=value, at=np.float64(x0)):
        values = [float(v) for v in values]
        with np.errstate(all="ignore"):
            there = {j: float(values[j] * at ** e(*values)) for j, e in exponents.items()}
            if i is not None:
                there[i] = float(value(at, *values) if level else values[i] + slope(*values) * math.log(at))
        return [there[j] if math.isfinite(there.get(j, math.nan)) else v for j, v in enumerate(values)]

    def guess(x, y, base=law.guess):
        return turned(base(x, y))

    others = None if law.others is None else lambda x, y: [turned(values) for values in law.others(x, y)]

    name = law.params[i if i is not None else min(exponents)]
    formula = str(written).replace("x0__", f"({float(x0)!r})")
    what = "its value there" if kind != "unit" else "counted from there"
    described = f"{law.description}, written about x = {float(x0):g} ({name} is {what})"
    return (dataclasses.replace(law, formula=formula, guess=guess, others=others, description=described),
            {"x": float(x0), "constant": name, "kind": kind})


def _one_exponent(expr: sympy.Expr) -> sympy.Expr:
    """exp(b*x)*exp(-b*x0) as exp(b*(x - x0)): worked out apart, each can leave the range of a double."""
    return sympy.powsimp(expr, combine="exp").replace(sympy.exp, lambda e: sympy.exp(sympy.factor_terms(e)))


def _log_level(expr: sympy.Expr, symbols: Sequence[sympy.Symbol]) -> Optional[Tuple[int, str]]:
    """Which constant takes up a*log(x0) when log(x) is counted from x0: the one added to the law, when
    the law has log(x) in it once, times something free of x."""
    if not expr.has(sympy.log(X)):  # (log(x/x0) is counted from somewhere already)
        return None
    whole = sympy.expand(expr)
    slope = whole.coeff(sympy.log(X))
    if slope == 0 or X in slope.free_symbols or (whole - slope * sympy.log(X)).has(sympy.log(X)):
        return None
    for i, symbol in enumerate(symbols):
        if sympy.diff(whole, symbol) == 1:
            return i, "offset"
    return None


def _resolve(skeleton: Union[str, Law], runs: Mapping[str, Runs], anchor) -> Tuple[Law, Optional[dict]]:
    law = skeleton if isinstance(skeleton, Law) else get_law(skeleton)
    if anchor is None:
        return law, None
    if isinstance(anchor, str) and anchor not in ("centre", "unit"):
        raise ValueError(f"anchor is None, \"unit\", \"centre\" or a value of x (got {anchor!r})")
    x0 = anchor_point(runs) if isinstance(anchor, str) else float(anchor)
    if anchor == "unit" and x0 <= 0:  # no law with a power or a logarithm of x goes there
        return law, None
    return anchored_law(law, x0, level=anchor != "unit")


# =============================================================================
# Fitting
# =============================================================================

def _joint(fit: GroupFit, index: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(the law on the fit scale at each setting, its gradient in the joint constants there)."""
    centre = np.full(len(x), np.nan)
    jac = np.zeros((len(x), len(fit.param_names)))
    for g, label in enumerate(fit.groups):
        rows = np.flatnonzero(index == g)
        if len(rows) == 0:
            continue
        _, link, grad = _on_link(fit.fit_for(label), [x[rows]])
        centre[rows] = link
        for j, p in enumerate(fit.law.params):
            jac[rows, fit.param_names.index(fit._key(p, label))] += grad[:, j]
    return centre, jac


def fit_group_runs(skeleton: Union[str, Law], runs: Mapping[str, Runs], shared: Sequence[str] = (), *,
                   scatter: str = "pooled", anchor: Union[None, str, float] = None,
                   max_nfev: int = 2000) -> GroupFit:
    """`skeleton` fitted to every group's runs at once, the `shared` constants common to the
    groups and the rest each group's own (`name[group]`), with errors from the runs (module
    docstring). The GroupFit carries `error_dof` and `dispersion_design`, which heldout_test()
    and compare_sharing_runs() use; `fit_for(group)` gives one group's law as a Fit, for predict
    and intervals. Without repeated runs that differ the fit is kepler.fit_groups' unweighted
    one, with its errors from the scatter about the law. `anchor` ("centre", or a value of x)
    writes the law about that point, so that the constant that scales or shifts it is the
    law's value there ("Where the level is compared" in the module docstring)."""
    if scatter not in SCATTER:
        raise ValueError(f"scatter must be one of {SCATTER} (got {scatter!r})")
    skeleton, anchored = _resolve(skeleton, runs, anchor)
    stack = _stack(runs)
    if len(stack.groups) < 2:
        raise ValueError("a joint fit needs at least two groups")
    total = float(np.sum(stack.nu))
    pooled = float(np.sum(stack.nu * stack.s2) / total) if total > 0 else 0.0
    if not pooled > 0:
        return fit_groups(skeleton, stack.x, stack.y, stack.labels, shared, space=stack.space,
                          max_nfev=max_nfev)
    sd = np.sqrt(pooled / stack.counts)
    sigma = sd * stack.y if stack.space == "log" else sd
    result = fit_groups(skeleton, stack.x, stack.y, stack.labels, shared, sigma=sigma, space=stack.space,
                        absolute_sigma=True, max_nfev=max_nfev)
    if not result.success:
        return result
    centre, jac = _joint(result, stack.index, stack.x)
    if not (np.all(np.isfinite(centre)) and np.all(np.isfinite(jac))):
        return dataclasses.replace(result, success=False,
                                   message="the fitted law is not finite at every setting")
    z = _covariate(stack.space, stack.centre)
    X, zbar, names = _variance_design(scatter, stack.index, z, stack.nu, len(stack.groups))
    slope = names[-1] == "power"
    beta = _variance_solve(stack.s2, X, stack.nu, slope)
    per = np.exp(X @ beta) / stack.counts
    if scatter == "varying":
        result = judged_again(result, stack.x, stack.index, stack.centre, per)
    seen, lost = directions(result)
    influence = _influence(jac, stack.counts, seen)
    covariance, root = from_influence(influence, per, lost, result.loose)
    held = bool(np.all(np.isfinite(result.covariance)) and np.all(np.isfinite(covariance))
                and np.all(np.diag(covariance) > 0))  # or too small
    if not held:
        covariance = np.full_like(covariance, np.inf)
        result = dataclasses.replace(result, loose=0, gaps=(), as_good=(), curves=())
    stderr = tuple(float(math.sqrt(c)) if c >= 0 else math.nan for c in np.diag(covariance))
    tried = [(result.params, float(np.sum((stack.centre - centre) ** 2 / per)),
              held and not result.ill_conditioned)]
    with np.errstate(all="ignore"):
        sigma = np.sqrt(per) * (stack.y if stack.space == "log" else 1.0)
        usable = np.all(np.isfinite(1.0 / sigma)) and np.all(sigma > 0) and np.all(np.isfinite(sigma))
    if scatter == "varying" and usable:
        again = fit_groups(skeleton, stack.x, stack.y, stack.labels, shared, sigma=sigma, space=stack.space,
                           absolute_sigma=True, p0=result.params, max_nfev=max_nfev)
        if again.success:
            tried.append((again.params, again.rss, not again.ill_conditioned))
    best, rss, sound = _least(tried)
    bic, aicc = information(rss, result.n_obs, result.n_constants)
    dofs = [_sum_dof(X, stack.nu, row ** 2 * per) for row in jac @ influence.T]
    design = {
        "kind": "groups", "space": stack.space, "scatter": scatter, "groups": list(stack.groups),
        "group": stack.index.tolist(), "x": stack.x.tolist(), "counts": stack.counts.tolist(),
        "s2": stack.s2.tolist(), "nu": stack.nu.tolist(),
        "z": None if z is None else z.tolist(), "zbar": zbar, "terms": names, "beta": beta.tolist(),
        "influence": influence.tolist(), "sum_of_squares": float(np.sum(stack.counts * (stack.centre - centre) ** 2)),
        "anchor": anchored,
    }
    if scatter == "varying":
        design.update(best=[float(v) for v in best], rss_reported=tried[0][1])
    return dataclasses.replace(result, covariance=covariance, stderr=stderr, rss=rss, neg2loglik=rss,
                               spread=root, bic=bic, aicc=aicc, noise_variance=pooled,
                               ill_conditioned=bool(result.ill_conditioned or not sound),
                               message=result.message + ("" if sound or result.ill_conditioned else NOT_SOUND),
                               error_dof=float(min(dofs)) if dofs else total, dispersion_design=design)


# =============================================================================
# Which constants are shared
# =============================================================================

def _design_arrays(design: dict):
    as_array = lambda key: np.asarray(design[key], dtype=np.float64)  # noqa: E731
    z = None if design.get("z") is None else as_array("z")
    return (np.asarray(design["group"], dtype=int), as_array("x"), as_array("counts"), as_array("s2"),
            as_array("nu"), z)


def _tie_test(free: GroupFit, tied: GroupFit, q: int, simulations: int) -> Tuple[Optional[float], Optional[float], str]:
    """(statistic, p, reference) of the tie that takes `free` to `tied` (module docstring)."""
    a, b = free.dispersion_design, tied.dispersion_design
    if not (a and b and free.success and tied.success) or q <= 0:
        return None, None, "-"
    index, x, counts, s2, nu, z = _design_arrays(a)
    rise = max(0.0, float(b["sum_of_squares"]) - float(a["sum_of_squares"]))
    total = float(np.sum(nu))
    if a["scatter"] == "pooled":
        variance = float(np.sum(nu * s2) / total)
        statistic = rise / (q * variance)
        return statistic, float(stats.f.sf(statistic, q, total)), f"F({q}, {total:g})"
    # M: the rise as a quadratic form in the settings' errors, e^T M e
    _, jac_free = _joint(free, index, x)
    _, jac_tied = _joint(tied, index, x)
    weigh = lambda j, infl: np.asarray(infl, dtype=np.float64) @ (j * counts[:, None]).T  # noqa: E731
    M = weigh(jac_free, a["influence"]) - weigh(jac_tied, b["influence"])
    M = (M + M.T) / 2.0
    lever = np.diag(M) / counts
    X, _, names = _variance_design("varying", index, z, nu, len(a["groups"]))
    slope = names[-1] == "power"
    beta = _variance_solve(s2, X, nu, slope)
    v = np.exp(X @ beta)
    expected = float(np.sum(lever * v))
    settled = (free.n_constants - free.loose) - (tied.n_constants - tied.loose)
    if (free.loose or tied.loose) and (settled <= 0 or not expected > 0):
        # At a limit the tied law may follow the settings in as many directions as the free one, or in more: M
        # is then rounding, or below nothing, and the rise is held against the largest variance a setting has.
        most = np.where(np.arange(len(v)) == np.argmax(v), v, 0.0)
        statistic, dof = rise / (q * float(np.max(v))), _sum_dof(X, nu, most)
        return statistic, float(stats.f.sf(statistic, q, dof)), f"F({q}, {dof:.3g})"
    if not expected > 0:
        return None, None, "-"
    statistic = rise / expected
    if simulations <= 0:
        dof = _sum_dof(X, nu, np.maximum(lever, 0.0) * v)
        return statistic, float(stats.f.sf(statistic, q, dof)), f"F({q}, {dof:.3g})"
    rng = _seed(nu * s2)
    errors = rng.standard_normal((simulations, len(x))) * np.sqrt(v / counts)
    chi = np.where(nu > 0, rng.chisquare(np.maximum(nu, 1.0), (simulations, len(x))) / np.maximum(nu, 1.0), 0.0)
    v_s = np.exp(_variance_solve(v * chi, X, nu, slope) @ X.T)
    with np.errstate(all="ignore"):
        sims = np.einsum("sk,kl,sl->s", errors, M, errors) / np.sum(lever * v_s, axis=1)
    sims = np.where(np.isfinite(sims), sims, np.inf)
    p = float((1 + np.sum(sims >= statistic * (1 - 1e-12))) / (simulations + 1))
    return statistic, p, f"simulated ({simulations})"


def compare_sharing_runs(skeleton: Union[str, Law], runs: Mapping[str, Runs],
                         patterns: Optional[Sequence[Sequence[str]]] = None, *, scatter: str = "pooled",
                         anchor: Union[None, str, float] = "unit",
                         occam_window: float = OCCAM_WINDOW, simulations: int = 4000,
                         max_nfev: int = 2000) -> Sharing:
    """Every sharing pattern of `skeleton` across the groups (each subset of its constants,
    unless `patterns` names some), fitted to the runs with the same errors, and which the data
    support (module docstring): a kepler.Sharing. Each entry's `p_value` is the test of its
    ties against sharing nothing, `lr_stat` that test's statistic times the number of constants
    tied away (as a chi-square would read), and `fit` the GroupFit. x is counted in units of the
    middle setting (`anchor="unit"`), so that whether groups share a power law's amplitude is asked
    there; `anchor="centre"`, or a value of x, compares the level of any law there; None asks at the
    law's own origin, which for a power law is wherever x's unit puts 1. Each fit's
    `dispersion_design["anchor"]` says what was done."""
    law, anchored = _resolve(skeleton, runs, anchor)
    if patterns is None:
        patterns = [c for r in range(len(law.params) + 1) for c in itertools.combinations(law.params, r)]
    patterns = [tuple(p) for p in patterns]
    if () not in patterns:
        patterns = [(), *patterns]
    fits: Dict[Tuple[str, ...], GroupFit] = {
        p: fit_group_runs(law, runs, shared=p, scatter=scatter, max_nfev=max_nfev) for p in patterns}
    for f in fits.values():
        if f.dispersion_design is not None:
            f.dispersion_design["anchor"] = anchored
    free = fits[()]
    if free.success and free.dispersion_design is None:
        # no repeated runs that differ: nothing to make errors from, so the comparison is
        # kepler.compare_sharing's, with the error size taken from the scatter about the law
        stack = _stack(runs)
        return dataclasses.replace(compare_sharing(law, stack.x, stack.y, stack.labels, patterns,
                                                   occam_window=occam_window, anchor=None, space=stack.space,
                                                   max_nfev=max_nfev), anchor=anchored)
    groups = free.groups
    references: Dict[Tuple[str, ...], str] = {}
    entries = []
    for p, f in fits.items():
        usable = f.success and math.isfinite(f.neg2loglik)
        q = tied_away(free, f)
        statistic, p_value = None, None
        if p == ():
            statistic, p_value = 0.0, 1.0
        elif usable and free.success:
            statistic, p_value, references[p] = _tie_test(free, f, q, simulations)
        reason = ""
        if not f.success:
            reason = f.message or "fit failed"
        elif f.ill_conditioned:
            reason = "ill-conditioned fit (constants not identifiable)"
        elif f.dispersion_design is None:
            reason = "no repeated runs to make errors from"
        entries.append(SharingEntry(p, f.n_constants, f.bic if usable else None, None,
                                    None if statistic is None else statistic * max(q, 1), q, p_value,
                                    usable and not f.ill_conditioned, reason, f))
    scored = [e for e in entries if e.bic is not None]
    if scored:
        floor = min(e.bic for e in scored)
        for e in scored:
            e.delta_bic = e.bic - floor
    ordered = occam_order([e for e in entries if e.eligible], occam_window, lambda e: e.bic,
                          lambda e: e.n_constants)
    rest = sorted((e for e in entries if not e.eligible), key=lambda e: e.bic if e.bic is not None else math.inf)
    best = ordered[0] if ordered else None
    if best is None:
        note = "no sharing pattern could be fitted"
    else:
        own = [c for c in law.params if c not in best.shared]
        tested = "" if best.p_value is None or not best.shared else (
            f" (p = {best.p_value:.3g} for these ties against sharing nothing, {references.get(best.shared, '-')})")
        note = f"shared: {', '.join(best.shared) or 'nothing'}; per group: {', '.join(own) or 'nothing'}{tested}"
    return Sharing(law.name, groups, ordered + rest, best, 1.0, note, anchored)


@dataclass(frozen=True)
class SharingVerdict:
    """What the tests of a Sharing support (module docstring). `shared`: the constants the
    groups are not distinguished in, when the data single out one account (None when they do
    not); `differ`: the law's other constants, each shown to differ. `candidates`: the simplest
    accounts not rejected. `decided_by`: "tests" when there was one candidate, "bic" when BIC
    separated several by the margin, "" when undecided."""

    shared: Optional[Tuple[str, ...]]
    differ: Tuple[str, ...]
    candidates: Tuple[Tuple[str, ...], ...]
    decided_by: str
    note: str

    @property
    def decided(self) -> bool:
        return self.shared is not None

    def to_dict(self) -> dict:
        return {"shared": None if self.shared is None else list(self.shared), "differ": list(self.differ),
                "candidates": [list(c) for c in self.candidates], "decided_by": self.decided_by,
                "note": self.note}


def sharing_verdict(sharing: Sharing, constants: Optional[Sequence[str]] = None, *, alpha: float = 0.01,
                    margin: float = 10.0, labels: Optional[Mapping[str, str]] = None) -> SharingVerdict:
    """What a Sharing's tests support at level `alpha` (module docstring). `constants`: the
    law's constants, in order (taken from the patterns when left out). `margin`: how many BIC
    points must separate two accounts before BIC is let choose between them. `labels`: what
    to call a constant in the note (an anchored law's "a" is "the level at x = 16")."""
    usable = [e for e in sharing.entries if e.eligible and e.p_value is not None]
    names = tuple(constants) if constants is not None else tuple(
        dict.fromkeys(c for e in sharing.entries for c in e.shared))
    order = lambda p: tuple(c for c in names if c in p)  # noqa: E731
    if not usable:
        return SharingVerdict(None, (), (), "", "no sharing pattern could be tested")
    kept = [e for e in usable if e.p_value >= alpha]
    sets = [set(e.shared) for e in kept]
    largest = [e for e in kept if not any(set(e.shared) < other for other in sets)]
    candidates = tuple(order(e.shared) for e in largest)
    called = dict(labels or {})
    words = lambda p: ", ".join(called.get(c, c) for c in p) if p else "nothing"  # noqa: E731
    if not largest:
        return SharingVerdict(None, (), (), "", "every sharing pattern failed, sharing nothing included")
    chosen, decided_by = None, ""
    if len(largest) == 1:
        chosen, decided_by = largest[0], "tests"
    else:
        ranked = sorted(largest, key=lambda e: e.bic)
        if ranked[1].bic - ranked[0].bic >= margin:
            chosen, decided_by = ranked[0], "bic"
    untested = [e for e in sharing.entries if e.shared and e not in usable]
    untested = f"; not tested: sharing {' or '.join(words(order(e.shared)) for e in untested)}" if untested else ""
    if chosen is None:
        everything = [e for e in usable if set(e.shared) == set(names)]
        at_all = f" (p = {everything[0].p_value:.3g} for one law for all of them)" if everything else ""
        note = (f"the groups differ{at_all}, and the data do not say in which constant: they allow "
                + " or ".join(f"sharing {words(order(e.shared))} (p = {e.p_value:.3g})" for e in largest) + untested)
        return SharingVerdict(None, (), candidates, "", note)
    shared = order(chosen.shared)
    differ = tuple(c for c in names if c not in shared)
    if not shared:
        note = (f"the groups differ in {words(differ)}: every tie{' tested' if untested else ''} was rejected at the "
                f"{alpha:g} level")
    elif not differ:
        note = f"nothing distinguishes the groups (p = {chosen.p_value:.3g} for one law for all of them)"
    else:
        how = "tying any more was rejected" if decided_by == "tests" else f"BIC by {margin:g} or more"
        note = (f"the groups differ in {words(differ)} and are not distinguished in {words(shared)} "
                f"(p = {chosen.p_value:.3g} for that tie; {how})")
    return SharingVerdict(shared, differ, candidates, decided_by, note + untested)


# =============================================================================
# Held out
# =============================================================================

def group_parts(fit: GroupFit, new: Mapping[str, Runs]) -> Tuple[np.ndarray, np.ndarray]:
    """(the predictions on the fit scale, their parts) at every new setting, in stack_order: the
    parts have a row per fit setting and a column per new one, and the predictions' covariance
    is sum_i w_i H_i^T H_i for variances w_i of the fit settings' means (and, for a law at its limit,
    a row more: kepler.covariance_parts). With the fit's `dispersion_design` they are everything
    group_heldout_statistic needs but the new runs."""
    design = fit.dispersion_design
    if not design or design.get("kind") != "groups":
        raise ValueError("this fit has no errors from runs: fit it with fit_group_runs")
    stack = _stack(new, fit.groups)
    centre, jac = _joint(fit, stack.index, stack.x)
    parts = np.asarray(design["influence"], dtype=np.float64) @ jac.T
    if not at_its_limit(fit):
        return centre, parts
    beyond = np.zeros(stack.settings)
    for g, label in enumerate(fit.groups):
        rows = np.flatnonzero(stack.index == g)
        if len(rows):
            one, at = fit.fit_for(label), [stack.x[rows]]
            beyond[rows] = loose_errors(one, at, _on_link(one, at)[2])
    return centre, np.vstack([parts, beyond])


def group_heldout_statistic(predicted: Sequence[float], parts, new: Mapping[str, Runs], design: dict,
                            simulations: int = 4000) -> HeldoutTest:
    """The held-out test of a law fitted by fit_group_runs, from recorded numbers: its
    predictions at the new settings on the fit scale and their parts (group_parts), in
    stack_order of `new`; the new settings' runs by group; and the fit's `dispersion_design`."""
    stack = _stack(new, design["groups"])
    if design.get("space") != stack.space:
        raise ValueError(f"the law was fitted in {design.get('space')} space and the runs are in {stack.space}")
    centre = np.asarray(predicted, dtype=np.float64).ravel()
    index, x, counts, s2, nu, z = _design_arrays(design)
    m, k = stack.settings, len(x)
    H, own, said = without_the_open(parts, k)                         # m x K, m, m
    if len(centre) != m or len(H) != m:
        raise ValueError("predictions, parts and the new settings must agree in size")
    total, tested = float(np.sum(nu)), int(np.sum(said))
    labels = [f"{stack.groups[g]}: {v:g}" for g, v in zip(stack.index, stack.x)]
    note = "" if tested == m else not_said([label for label, there in zip(labels, said) if not there])
    if design["scatter"] == "pooled":
        variance = float(np.sum(nu * s2) / total) if total > 0 else None
        cov = (H * (variance / counts)) @ H.T if variance is not None else np.full((m, m), np.nan)
        cov = cov + np.diag(np.where(said, own, np.inf))
        test = heldout_statistic(centre, cov, stack.centre, stack.counts, variance, total, x=stack.x)
        for point, label in zip(test.points, labels):
            point["label"] = label
        return dataclasses.replace(test, note=note) if test.note and note else test
    # varying: the function fitted again to the fit settings' runs and the new settings' runs
    all_index = np.concatenate([index, stack.index])
    all_counts = np.concatenate([counts, stack.counts])
    all_s2, all_nu = np.concatenate([s2, stack.s2]), np.concatenate([nu, stack.nu])
    z_new = _covariate(stack.space, stack.centre) if z is not None else None
    all_z = None if z_new is None else np.concatenate([z, z_new])
    X, _, names = _variance_design("varying", all_index, all_z, all_nu, len(design["groups"]))
    slope = names[-1] == "power"
    reference = f"simulated ({simulations})"
    all_dof = float(np.sum(all_nu))
    if not (np.all(np.isfinite(centre)) and np.all(np.isfinite(H))):
        return HeldoutTest(None, m, None, all_dof, reference, note="a prediction or a measurement is not finite")
    if all_dof <= 0 or not np.sum(all_nu * all_s2) > 0:
        return HeldoutTest(None, m, None, all_dof, reference, note="nothing says how uncertain one run is")
    if not tested:
        return HeldoutTest(None, m, None, all_dof, reference, note=note)
    at = np.arange(m)

    def statistic(beta, errors_fit, errors_new):
        per = np.exp(beta @ X.T) / all_counts
        d = errors_new - np.einsum("mk,...k->...m", H, errors_fit)
        cov = np.einsum("mk,...k,jk->...mj", H, per[..., :k], H)
        cov[..., at, at] += per[..., k:] + own
        return over_its_errors(d[..., said], cov[..., said, :][..., said], len(parts) > k), cov

    beta = _variance_solve(all_s2, X, all_nu, slope)
    r = stack.centre - centre
    d2, cov = statistic(beta, np.zeros(k), r)
    d2 = float(d2)
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    v = np.exp(X @ beta)
    points = []
    for i in range(m):
        weights = np.zeros(k + m)
        weights[k + i] = v[k + i]
        q = float(stats.t.ppf(0.975, max(_sum_dof(X, all_nu, weights), 1.0)))
        points.append({"x": float(stack.x[i]), "label": labels[i], "observed": float(stack.centre[i]),
                       "predicted": float(centre[i]), "residual": float(r[i]),
                       "z": float(r[i] / sd[i]) if sd[i] > 0 and said[i] else None,
                       "inside": bool(abs(r[i]) <= q * sd[i] or not said[i])})
    if simulations <= 0:
        dof = max(all_dof - X.shape[1], 1.0)
        return HeldoutTest(d2, tested, float(stats.f.sf(d2 / tested, tested, dof)), dof, f"F({tested}, {dof:g})",
                           points, note)
    rng = _seed(nu * s2, stack.nu * stack.s2)
    errors = rng.standard_normal((simulations, k + m)) * np.sqrt(v / all_counts)
    chi = np.where(all_nu > 0, rng.chisquare(np.maximum(all_nu, 1.0), (simulations, k + m))
                   / np.maximum(all_nu, 1.0), 0.0)
    if np.any(own):
        errors[:, k:] += rng.standard_normal((simulations, m)) * np.sqrt(own)
    d2_s, _ = statistic(_variance_solve(v * chi, X, all_nu, slope), errors[:, :k], errors[:, k:])
    d2_s = np.where(np.isfinite(d2_s), d2_s, np.inf)
    p = float((1 + np.sum(d2_s >= d2 * (1 - 1e-12))) / (simulations + 1))
    return HeldoutTest(d2, tested, p, all_dof, reference, points, note)


def group_heldout_test(fit: GroupFit, new: Mapping[str, Runs], simulations: int = 4000) -> HeldoutTest:
    """A law fitted by fit_group_runs against runs at settings it never saw, every group's at
    once (module docstring). `new` may hold some of the groups."""
    if not fit.success or not np.all(np.isfinite(fit.covariance)):
        m = sum(r.settings for r in new.values())
        return HeldoutTest(None, m, None, fit.error_dof, "-", note=f"the fit failed: {fit.message}")
    centre, parts = group_parts(fit, new)
    return group_heldout_statistic(centre, parts, new, fit.dispersion_design, simulations)
