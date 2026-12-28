"""
laws.py - A library of named law shapes, each with its parameters and a starting guess.

A law is a formula in x with named parameters (`a*x**b`), not Float literals:
SymPy rewrites literals as it builds an expression, and a zero literal vanishes
(Float(0.0) + x becomes x), silently removing a free parameter. Named symbols
are never rewritten. `Law.skeleton()` gives the Float-literal form for tools
that take one (refine_expression, the fit_skeleton MCP tool); every starting
constant is non-zero so the skeleton keeps all of them.

Each law guesses its starting constants from the data by a linearised fit
(log-log for a power law, log-linear for an exponential, a scan over the
exponent for a shifted power law), which is what makes least squares land on
the right minimum with 10 to 20 points.

    constant          a
    logarithmic       a*log(x) + b                 x > 0
    linear            a*x + b
    power             a*x**b                       x > 0
    exponential       a*exp(b*x)                   exponential in L
    exponential_area  a*exp(b*x**2)                exponential in the area L^2
    logistic          c/(1 + exp(-k*(x - x0)))     survival against density
    shifted_power     c + a*x**b                   x > 0; finite-size scaling,
                                                   rho*(L) = rho_inf + a L^-b

Settling over time (x the generation; x >= 0):

    relaxation            c + a*exp(-x/tau)
    stretched_exponential c + a*exp(-(x/tau)**beta)
    algebraic_relaxation  c + a*(1 + x/tau)**(-b)

Probabilities, fitted with likelihood="binomial" (survived out of seeds):

    logistic_p        1/(1 + exp(-k*(x - x0)))     a step from 0 to 1 at x0
    window            logistic up at x1 times      too sparse to start, too dense
                      logistic down at x2          to last

And against density rho and torus size L at once (x is a dict of arrays):

    crossover         1/(1 + exp(-w*(rho - r)))                the same at every size
    sharpening        1/(1 + exp(-w*L**s*(rho - r)))           sharpens, fixed threshold
    fss_logistic      1/(1 + exp(-w*L**s*(rho - r - a*L**-b))) and the threshold drifts:
                                                               rho*(L) = r + a L^-b
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy

from kepler.expression import X

ArrayPair = Tuple[np.ndarray, np.ndarray]


def _line(u: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    """(slope, intercept) of a least-squares line, (0, mean) when u does not vary."""
    if len(u) < 2 or np.ptp(u) == 0:
        return 0.0, float(np.mean(v)) if len(v) else 0.0
    slope, intercept = np.polyfit(u, v, 1)
    return float(slope), float(intercept)


def _scale(y: np.ndarray) -> float:
    s = float(np.max(np.abs(y))) if len(y) else 1.0
    return s if s > 0 else 1.0


def _guess_constant(x, y):
    return [float(np.mean(y))]


def _guess_logarithmic(x, y):
    slope, intercept = _line(np.log(x), y)
    return [slope, intercept]


def _guess_linear(x, y):
    slope, intercept = _line(x, y)
    return [slope, intercept]


def _scan(design: Callable[[float], np.ndarray], shapes: Sequence[float], y: np.ndarray):
    """(constants, shape) of the least-squares fit of y to the columns design(shape) that leaves
    least over the `shapes`, or None when none of them is finite."""
    best = None
    for shape in shapes:
        columns = design(shape)
        if not np.all(np.isfinite(columns)):
            continue
        sol, _, _, _ = np.linalg.lstsq(columns, y, rcond=None)
        resid = float(np.sum((columns @ sol - y) ** 2))
        if best is None or resid < best[0]:
            best = (resid, [float(v) for v in sol], float(shape))
    return None if best is None else best[1:]


# Exponents to scan, and rates in units of one over the range of x.
_EXPONENTS = np.concatenate([-np.geomspace(0.05, 4.0, 40), np.geomspace(0.05, 4.0, 40)])
_RATES = np.concatenate([-np.geomspace(0.1, 20.0, 24), np.geomspace(0.1, 20.0, 24)])
_LARGEST = 350.0  # exp() of more has a square that overflows, and with it the constant's variance


def _guess_power(x, y):
    if np.all(y > 0):
        b, log_a = _line(np.log(x), np.log(y))
        if abs(b * float(np.mean(np.log(x)))) <= _LARGEST:
            return [math.exp(log_a), b]
    middle = float(np.exp(np.mean(np.log(x))))
    found = _scan(lambda b: (x / middle)[:, None] ** b, _EXPONENTS, y)
    if found is None:  # x at or below zero: outside the law's domain, but it still gets constants
        return [float(np.mean(y)), 0.5]
    (a,), b = found
    return [a * middle ** -b, b]


def _guess_exponential(x, y, area: bool = False):
    u = x ** 2 if area else x
    if np.all(y > 0):
        b, log_a = _line(u, np.log(y))
        if abs(b * float(np.mean(u))) <= _LARGEST:
            return [math.exp(log_a), b]
    middle, span = float(np.mean(u)), float(np.ptp(u))
    if span == 0:
        return [float(np.mean(y)), 0.0]
    rates = [r / span for r in _RATES if abs(r * middle / span) <= _LARGEST]
    (a,), b = _scan(lambda b: np.exp(b * (u - middle))[:, None], rates, y) if rates else ((float(np.mean(y)),), 0.0)
    return [a * math.exp(-b * middle), b]


def _guess_logistic(x, y):
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    c = float(np.max(ys) if np.sum(ys) >= 0 else np.min(ys))  # on the side where most of y lies
    span = float(np.ptp(xs)) or float(np.max(np.abs(xs))) or 1.0
    trend = np.sign(np.corrcoef(xs, ys)[0, 1]) if np.ptp(xs) > 0 and np.ptp(ys) > 0 else 1.0
    k = (trend or 1.0) * (1.0 if c >= 0 else -1.0) * 4.0 / span
    half = c / 2.0
    x0 = float(np.median(xs))
    for i in range(len(xs) - 1):
        a, b = ys[i] - half, ys[i + 1] - half
        if a == 0:
            x0 = float(xs[i])
            break
        if a * b < 0:
            x0 = float(xs[i] + (xs[i + 1] - xs[i]) * a / (a - b))
            break
    return [c, k, x0]


def _guess_shifted_power(x, y):
    found = _shifted_power_starts(x, y)
    return found[0] if found else [float(np.mean(y)), 1e-3 * _scale(y), -1.0]


def _crossings(x: np.ndarray, y: np.ndarray, level: float) -> List[float]:
    """Where y, sorted by x, crosses `level` (linear interpolation)."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    out = []
    for i in range(len(xs) - 1):
        a, b = ys[i] - level, ys[i + 1] - level
        if a == 0:
            out.append(float(xs[i]))
        elif a * b < 0:
            out.append(float(xs[i] + (xs[i + 1] - xs[i]) * a / (a - b)))
    return out


def _guess_logistic_p(x, y):
    span = float(np.ptp(x)) or 1.0
    trend = np.sign(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and np.ptp(y) > 0 else 1.0
    found = _crossings(x, y, 0.5)
    x0 = found[0] if found else float(np.median(x))
    return [(trend or 1.0) * 8.0 / span, x0]


def _guess_window(x, y):
    span = float(np.ptp(x)) or 1.0
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    peak = int(np.argmax(ys))
    half = max(float(ys[peak]) / 2.0, 1e-3)
    left = _crossings(xs[: peak + 1], ys[: peak + 1], half)
    right = _crossings(xs[peak:], ys[peak:], half)
    x1 = left[-1] if left else float(xs[0] + span / 4)
    x2 = right[0] if right else float(xs[-1] - span / 4)
    if x2 <= x1:
        x1, x2 = float(xs[0] + span / 4), float(xs[-1] - span / 4)
    k = 8.0 / span
    return [k, x1, k, x2]


_SHARPENING = np.geomspace(0.1, 3.0, 14)


def _guess_fss_logistic(v, y):
    """ln(p/(1-p)) = w L^s (rho - r - a/L) is a sum of three columns once s is chosen: least squares
    of the logits, each weighed by p(1-p), for each s, and the s whose curve is the likeliest."""
    rho, L = np.asarray(v["rho"], dtype=float), np.asarray(v["L"], dtype=float)
    span, centre, middle = float(np.ptp(rho)) or 1.0, float(np.mean(rho)), float(np.exp(np.mean(np.log(L))))
    x, size = (rho - centre) / span, L / middle
    p = np.clip(y, 0.01, 0.99)
    logit, weight = np.log(p / (1.0 - p)), np.sqrt(p * (1.0 - p))
    best = None
    for s in _SHARPENING:
        columns = np.column_stack([x, np.ones_like(x), 1.0 / size]) * (size ** s)[:, None]
        sol, *_ = np.linalg.lstsq(columns * weight[:, None], logit * weight, rcond=None)
        q = np.clip(1.0 / (1.0 + np.exp(np.clip(-columns @ sol, -_LARGEST, _LARGEST))), 1e-3, 1.0 - 1e-3)
        unlikely = -float(np.sum(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
        if best is None or unlikely < best[0]:
            best = (unlikely, s, sol)
    _, s, (w, level, drift) = best
    w = float(w) or 1.0
    return [centre - span * level / w, -span * drift / w * middle, 1.0, w / span * middle ** -s, s]


def _decay_guess(x, y, level: float):
    """(c, a, t) for a curve settling from y[0] towards c: c is the mean of the last fifth, a the
    initial gap, t when the gap has shrunk to `level` of it (a third of the span if never)."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    tail = max(1, len(ys) // 5)
    c = float(np.mean(ys[-tail:]))
    gap = ys - c
    a = float(gap[0]) if gap[0] != 0 else float(np.max(np.abs(gap))) or 1e-3 * _scale(ys)
    span = float(np.ptp(xs)) or float(np.max(np.abs(xs))) or 1.0
    t = span / 3.0
    shrunk = np.flatnonzero(np.abs(gap) <= level * abs(a))
    if len(shrunk) and xs[shrunk[0]] > xs[0]:
        t = float(xs[shrunk[0]] - xs[0])
    return c, a, max(t, span * 1e-3), float(xs[0])


def _guess_relaxation(x, y):
    c, a, tau, x0 = _decay_guess(x, y, math.exp(-1.0))
    return [c, a * math.exp(min(x0 / tau, _LARGEST)), tau]


def _guess_stretched(x, y):
    c, a, tau, _ = _decay_guess(x, y, math.exp(-1.0))
    return [c, a, tau, 1.0]


def _guess_algebraic(x, y):
    c, a, half, _ = _decay_guess(x, y, 0.5)
    return [c, a, half, 1.0]


def _guess_crossover(v, y):
    r, a, _, w, s = _guess_fss_logistic(v, y)
    typical = float(np.median(np.asarray(v["L"], dtype=float)))
    return [r + a / typical, w * typical ** s]


def _guess_sharpening(v, y):
    r, a, _, w, s = _guess_fss_logistic(v, y)
    typical = float(np.median(np.asarray(v["L"], dtype=float)))
    return [r + a / typical, w, s]


# --- further starts, for laws with more than one valley ----------------------------------------------
# c + a*exp(-x/tau) can settle towards c or leave it, and between the two lies a straight line, where
# c and a are infinite: a fit does not get from one side to the other, and has to start on the right
# one. For each shape of the second term c and a are straight least squares, so every shape on a
# grid is tried.

def _level_and_term(terms: np.ndarray, y: np.ndarray) -> List[Tuple[float, float, int]]:
    """(c, a, which) for the least squares of y by c + a*term that leave the least over the rows of
    `terms`: with every y counting the same and, where all are above zero, each by its own size."""
    size = _scale(y)
    v, out = y / size, []
    for w in (np.ones(len(v)), v ** -2.0) if np.all(v > 0) else (np.ones(len(v)),):
        w = w / np.sum(w)
        level = terms @ w
        apart = terms - level[:, None]
        spread, along = apart ** 2 @ w, apart @ (w * v)
        gained = along ** 2 / spread
        # (a term that was over before the first setting says nothing of how large it was)
        largest = np.max(np.abs(terms), axis=1)
        usable = np.isfinite(gained) & (largest > 1e-6) & (spread > 1e-20 * largest ** 2)
        if not np.any(usable):
            continue
        i = int(np.argmax(np.where(usable, gained, -1.0)))
        if gained[i] > 1e-12 * float((v - v @ w) ** 2 @ w):
            a = float(along[i] / spread[i])
            out.append((size * (float(v @ w) - a * float(level[i])), size * a, i))
    return out


def _term_alone(terms: np.ndarray, y: np.ndarray) -> Optional[Tuple[float, int]]:
    """(a, which) for the least squares of y by a*term that leave the least over the rows of `terms`."""
    size = _scale(y)
    along, own = terms @ (y / size), np.sum(terms ** 2, axis=1)
    gained = along ** 2 / own
    if not np.any(np.isfinite(gained)):
        return None
    i = int(np.argmax(np.where(np.isfinite(gained), gained, -1.0)))
    return size * float(along[i] / own[i]), i


def _power_starts(x, y):
    """Where y is not above zero throughout its log says nothing: the best exponent of either sign."""
    if np.all(y > 0):
        return []
    middle, out = float(np.exp(np.mean(np.log(x)))), []
    for b in (_EXPONENTS[_EXPONENTS > 0], _EXPONENTS[_EXPONENTS < 0]):
        found = _term_alone((x / middle) ** b[:, None], y)
        out += [] if found is None else [[found[0] * middle ** -b[found[1]], b[found[1]]]]
    return out


def _exponential_starts(x, y, area: bool = False):
    """The same for rates."""
    if np.all(y > 0):
        return []
    u, out = x ** 2 if area else x, []
    for sign, origin in ((1.0, float(np.max(u))), (-1.0, float(np.min(u)))):
        rate = sign * _RATES[_RATES > 0] / float(np.ptp(u))
        found = _term_alone(np.exp(rate[:, None] * (u - origin)), y)
        out += [] if found is None else [[found[0] * math.exp(-rate[found[1]] * origin), rate[found[1]]]]
    return out


def _logistic_starts(x, y):
    """The best of a grid of steps, rising and falling."""
    first, span, out = float(np.min(x)), float(np.ptp(x)), []
    x0, k = (g.ravel() for g in np.meshgrid(first + span * np.linspace(-0.2, 1.2, 15), np.array([3.0, 8.0, 25.0, 80.0]) / span))
    for sign in (1.0, -1.0):
        found = _term_alone(1.0 / (1.0 + np.exp(-sign * k[:, None] * (x - x0[:, None]))), y)
        out += [] if found is None else [[found[0], sign * k[found[1]], x0[found[1]]]]
    return out


def _some(x, y: np.ndarray, *more: np.ndarray, most: int = 2000):
    """At most so many of the points, spread evenly through them in the order of x: enough to choose
    a start by."""
    if isinstance(x, dict) or len(y) <= most:
        return (x, y, *more)
    order = np.lexsort((y, x))[np.unique(np.linspace(0, len(y) - 1, most).round().astype(int))]
    return tuple(column[order] for column in (x, y, *more))


def _times(x: np.ndarray, end: bool = False) -> np.ndarray:
    """Time constants to try: from a third of the first gap between settings (or of the last) to
    twenty times their range."""
    xs = np.unique(x)
    gap = float(xs[-1] - xs[-2] if end else xs[1] - xs[0])
    span = float(xs[-1] - xs[0])
    return np.geomspace(min(gap / 3.0, span / 20.0), 20.0 * span, 30)


def _relaxation_starts(x, y):
    settling, leaving = _times(x), _times(x, end=True)
    first, last = float(np.min(x)), float(np.max(x))
    tau = np.concatenate([settling, -leaving])
    origin = np.concatenate([np.full(len(settling), first), np.full(len(leaving), last)])
    found = _level_and_term(np.exp(-(x - origin[:, None]) / tau[:, None]), y)
    return [[c, a * math.exp(origin[i] / tau[i]), tau[i]] for c, a, i in found if origin[i] / tau[i] < _LARGEST]


def _stretched_starts(x, y):
    tau, beta = (g.ravel() for g in np.meshgrid(_times(x), [0.35, 0.5, 0.7, 1.0, 1.5, 2.5, 4.0, 7.0]))
    found = _level_and_term(np.exp(-(x / tau[:, None]) ** beta[:, None]), y)
    return [[c, a, tau[i], beta[i]] for c, a, i in found]


def _algebraic_starts(x, y):
    tau, b = (g.ravel() for g in np.meshgrid(_times(x), [0.3, 0.6, 1.0, 1.5, 2.5, 5.0]))
    found = _level_and_term((1.0 + x / tau[:, None]) ** -b[:, None], y)
    return [[c, a, tau[i], b[i]] for c, a, i in found]


def _shifted_power_starts(x, y):
    middle = float(np.exp(np.mean(np.log(x))))
    return [[c, a * middle ** -_EXPONENTS[i], _EXPONENTS[i]]
            for c, a, i in _level_and_term((x / middle) ** _EXPONENTS[:, None], y)]


def _logistic_p_starts(x, y, count=None):
    """Where the likelihood is highest, each setting counting as often as it was tried (`count`). In the
    slope and the level of the logits' straight line it has one peak, which Newton's steps climb from
    anywhere; in k and x0 a wall lies at k = 0."""
    span, centre = float(np.ptp(x)), float(np.mean(x))
    count = np.ones_like(y) if count is None else count / np.mean(count)
    columns = np.column_stack([(x - centre) / span, np.ones_like(x)])
    line, unlikely = np.zeros(2), len(y) * math.log(2.0)
    for _ in range(20):
        p = 1.0 / (1.0 + np.exp(-columns @ line))
        weight = count * np.maximum(p * (1.0 - p), 1e-6)
        step = np.linalg.solve(columns.T @ (weight[:, None] * columns), columns.T @ (count * (y - p)))
        for _ in range(10):  # half as far while it is too far
            there = columns @ (line + step)
            new = float(np.sum(count * (np.logaddexp(0.0, there) - y * there)))
            if new <= unlikely:
                break
            step /= 2.0
        else:
            break
        line, unlikely, gained = line + step, new, unlikely - new
        if gained < 1e-12 * len(y) or np.max(np.abs(line)) > 1e3:
            break
    k, level = line
    return [[k / span, centre - span * level / k]]


def _window_starts(x, y):
    """The likeliest of a grid of windows, their two sides equally steep."""
    span, first = float(np.ptp(x)), float(np.min(x))
    up, down, k = (g.ravel() for g in np.meshgrid(np.linspace(-0.1, 1.0, 12), np.linspace(0.0, 1.1, 12), [8.0, 25.0, 80.0]))
    up, down, k = (v[up < down] for v in (up, down, k))
    at = (x - first) / span
    p = 1.0 / ((1.0 + np.exp(-k[:, None] * (at - up[:, None]))) * (1.0 + np.exp(k[:, None] * (at - down[:, None]))))
    p = np.clip(p, 1e-3, 1.0 - 1e-3)
    i = int(np.argmax(np.log(p) @ y + np.log(1.0 - p) @ (1.0 - y)))
    return [[k[i] / span, first + span * up[i], k[i] / span, first + span * down[i]]]


@functools.lru_cache(maxsize=256)
def _parse_formula(formula: str, params: Tuple[str, ...], variables: Tuple[str, ...],
                   x_symbol: sympy.Symbol):
    symbols = tuple(sympy.Symbol(p) for p in params)
    local: Dict[str, sympy.Basic] = {p: s for p, s in zip(params, symbols)}
    for v in variables:
        local[v] = x_symbol if variables == ("x",) else sympy.Symbol(v)
    return sympy.sympify(formula, locals=local), symbols


@dataclass(frozen=True)
class Law:
    """A named law shape: `formula` in its `variables` (x unless named) and `params`, a
    starting guess (and for some laws more: see `starts`), and its domain."""

    name: str
    formula: str
    params: Tuple[str, ...]
    description: str
    guess: Callable[..., Sequence[float]]
    positive_x: bool = False
    variables: Tuple[str, ...] = ("x",)
    positive_vars: Tuple[str, ...] = ()
    others: Optional[Callable[..., Sequence[Sequence[float]]]] = None
    weighs: bool = False  # whether `others` also takes what each point counts for

    def parametrized(self, x_symbol: sympy.Symbol = X) -> Tuple[sympy.Expr, List[sympy.Symbol]]:
        """The formula as a SymPy expression and its parameter symbols. A one-variable law is
        written in `x_symbol`; a law of several variables in symbols named after them."""
        expr, symbols = _parse_formula(self.formula, self.params, self.variables, x_symbol)
        return expr, list(symbols)

    def variable_symbols(self, x_symbol: sympy.Symbol = X) -> Tuple[sympy.Symbol, ...]:
        if self.variables == ("x",):
            return (x_symbol,)
        return tuple(sympy.Symbol(v) for v in self.variables)

    def domain_problem(self, x) -> Optional[str]:
        """Why this law cannot be fitted at these x values (an array, or a dict of arrays for a
        law of several variables), or None."""
        if isinstance(x, dict):
            for v in self.positive_vars:
                if np.any(np.asarray(x[v]) <= 0):
                    return f"{self.name} needs every {v} > 0"
            return None
        if self.positive_x and np.any(np.asarray(x) <= 0):
            return f"{self.name} needs every x > 0"
        return None

    def initial(self, x=None, y: Optional[np.ndarray] = None) -> List[float]:
        """Starting constants guessed from the data, each finite and non-zero. Without data,
        all ones. `x` is an array, or a dict of arrays for a law of several variables."""
        if x is None or y is None:
            return [1.0] * len(self.params)
        x, y = self._data(x, y)
        try:
            with np.errstate(all="ignore"):
                values = [float(v) for v in self.guess(x, y)]
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, ZeroDivisionError, OverflowError):
            values = [1.0] * len(self.params)
        if len(values) != len(self.params):
            raise RuntimeError(f"{self.name}: guess gave {len(values)} values for {len(self.params)} parameters")
        return self._off_zero(values, x, y)

    def starts(self, x, y: np.ndarray, count: Optional[np.ndarray] = None) -> List[List[float]]:
        """`initial`, and what else is worth trying where a law has more than one valley: the fit
        begins at the one its own measure likes best. `count`: what each point counts for, where they
        differ (a law may choose by it: `weighs`)."""
        out = [self.initial(x, y)]
        if self.others is not None:
            by = (np.asarray(count, dtype=np.float64),) if self.weighs and count is not None else ()
            try:
                with np.errstate(all="ignore"):
                    more = [[float(v) for v in values] for values in self.others(*_some(*self._data(x, y), *by))]
            except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError, ZeroDivisionError, OverflowError):
                more = []  # one setting only, say
            out += [values for values in more if all(v != 0 and math.isfinite(v) for v in values)]
        return out

    def _data(self, x, y):
        if isinstance(x, dict):
            x = {k: np.asarray(v, dtype=np.float64) for k, v in x.items()}
        elif self.variables != ("x",):
            raise ValueError(f"{self.name}'s variables are {', '.join(self.variables)}: pass x as a dict")
        else:
            x = np.asarray(x, dtype=np.float64)
        return x, np.asarray(y, dtype=np.float64)

    def _off_zero(self, values: List[float], x, y: np.ndarray) -> List[float]:
        """`values` with an exact zero (SymPy drops a zero Float literal, and with it the constant),
        or one that is not finite, moved to a thousandth of the change in that constant that moves the
        law by the largest y. Nothing else is moved, however small: a power law's amplitude in
        kilometres and days is about 1e-8, and moving it to a thousandth of the largest y, as this
        once did, started the fit eight orders of magnitude away (benchmark/HISTORY.md, Jupiter's
        moons)."""
        lost = [i for i, v in enumerate(values) if v == 0 or not math.isfinite(v)]
        if not lost:
            return values
        from kepler.refine import gradient_fn

        expr, symbols = self.parametrized()
        cols = [x[v] for v in self.variables] if isinstance(x, dict) else [x]
        there = [0.0 if i in lost else v for i, v in enumerate(values)]
        with np.errstate(all="ignore"):
            slopes = np.max(np.abs(gradient_fn(expr, symbols, self.variable_symbols())[1](cols, there)), axis=0)
            sizes = _scale(y) / slopes
        return [v if i not in lost else 1e-3 * float(sizes[i]) if np.isfinite(sizes[i]) and sizes[i] > 0 else 1e-3
                for i, v in enumerate(values)]

    def skeleton(self, x: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None) -> str:
        """The law with its starting constants as Float literals, e.g. '27.0*x**0.35'."""
        from kepler.refine import parametrize

        expr, symbols = self.parametrized()
        replacements = {s: sympy.Float(v) for s, v in zip(symbols, self.initial(x, y))}
        # SymPy's own form reads best; keep it only if it still has every constant (it can
        # merge or drop literals), else write the formula exactly as given.
        text = str(expr.xreplace(replacements))
        if len(parametrize(sympy.sympify(text))[1]) == len(symbols):
            return text
        with sympy.evaluate(False):
            return str(expr.xreplace(replacements))


LAWS: Dict[str, Law] = {law.name: law for law in (
    Law("constant", "a", ("a",), "y does not depend on x", _guess_constant),
    Law("logarithmic", "a*log(x) + b", ("a", "b"), "grows like log x", _guess_logarithmic, positive_x=True),
    Law("linear", "a*x + b", ("a", "b"), "straight line", _guess_linear),
    Law("power", "a*x**b", ("a", "b"), "power law", _guess_power, positive_x=True, others=_power_starts),
    Law("exponential", "a*exp(b*x)", ("a", "b"), "exponential in x", _guess_exponential, others=_exponential_starts),
    Law("exponential_area", "a*exp(b*x**2)", ("a", "b"), "exponential in x^2 (the area of an x by x torus)",
        lambda x, y: _guess_exponential(x, y, area=True), others=lambda x, y: _exponential_starts(x, y, area=True)),
    Law("logistic", "c/(1 + exp(-k*(x - x0)))", ("c", "k", "x0"),
        "logistic step of height c at x0 (a survival curve)", _guess_logistic, others=_logistic_starts),
    Law("shifted_power", "c + a*x**b", ("c", "a", "b"),
        "power-law approach to a limit (finite-size scaling)", _guess_shifted_power, positive_x=True,
        others=lambda x, y: _shifted_power_starts(x, y)[1:]),
    # Approach to a steady state over time (density, damage): x is the generation, x >= 0.
    Law("relaxation", "c + a*exp(-x/tau)", ("c", "a", "tau"),
        "exponential approach to the level c with time constant tau", _guess_relaxation,
        others=_relaxation_starts),
    Law("stretched_exponential", "c + a*exp(-(x/tau)**beta)", ("c", "a", "tau", "beta"),
        "stretched (beta < 1) or compressed exponential approach to c", _guess_stretched,
        others=_stretched_starts),
    Law("algebraic_relaxation", "c + a*(1 + x/tau)**(-b)", ("c", "a", "tau", "b"),
        "power-law approach to c, as in coarsening", _guess_algebraic, others=_algebraic_starts),
    # Probabilities (fit with likelihood="binomial").
    Law("logistic_p", "1/(1 + exp(-k*(x - x0)))", ("k", "x0"),
        "a probability stepping from 0 to 1 (k > 0) or 1 to 0 (k < 0) at x0", _guess_logistic_p,
        others=_logistic_p_starts, weighs=True),
    Law("window", "1/((1 + exp(-k1*(x - x1)))*(1 + exp(k2*(x - x2))))", ("k1", "x1", "k2", "x2"),
        "a probability that rises at x1 and falls at x2: too sparse to start, too dense to last",
        _guess_window, others=_window_starts),
    # Two variables: survival over density rho and torus size L, one fit for every size. From
    # no transition (the same curve at every size) to a threshold that sharpens and drifts.
    Law("crossover", "1/(1 + exp(-w*(rho - r)))", ("r", "w"),
        "the same step at every size: a crossover, not a transition",
        _guess_crossover, variables=("rho", "L"), positive_vars=("L",)),
    Law("sharpening", "1/(1 + exp(-w*L**s*(rho - r)))", ("r", "w", "s"),
        "a step at a fixed threshold r that sharpens as L^s",
        _guess_sharpening, variables=("rho", "L"), positive_vars=("L",)),
    Law("fss_logistic", "1/(1 + exp(-w*L**s*(rho - r - a*L**(-b))))", ("r", "a", "b", "w", "s"),
        "finite-size scaling of a threshold: rho*(L) = r + a L^-b, sharpening as L^s",
        _guess_fss_logistic, variables=("rho", "L"), positive_vars=("L",)),
)}

# The six shapes the settling-time prototype compared (2026-10-16).
GROWTH_LAWS: Tuple[str, ...] = ("constant", "logarithmic", "linear", "power", "exponential", "exponential_area")
# Shapes for a quantity settling over time.
TIME_LAWS: Tuple[str, ...] = ("constant", "relaxation", "stretched_exponential", "algebraic_relaxation")
# Shapes for a probability against one setting.
PROBABILITY_LAWS: Tuple[str, ...] = ("constant", "logistic_p", "window")
# A probability against density rho and size L: is there a transition, and where is it at L -> oo?
FSS_LAWS: Tuple[str, ...] = ("crossover", "sharpening", "fss_logistic")


def get_law(name: str) -> Law:
    try:
        return LAWS[name]
    except KeyError:
        raise ValueError(f"unknown law {name!r}; known: {', '.join(LAWS)}") from None
