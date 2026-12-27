"""
solve.py - Least squares that gives one answer in every unit, and what the data say of the
constants it finds.

The same measurements in metres and in nanometres are one experiment, and a law fitted to them is
one fit. scipy.optimize.least_squares does not see it so. It stops when the gradient is smaller
than a bare number, and the gradient carries the unit of y; it stops when a step is small beside
all the constants together, so that an amplitude of 1e9 hides an exponent that is still moving;
and where it takes slopes by differences, its step is absolute for a constant below 1. Until
December 2026 the fits here inherited all three: a straight line in log space came back at its
starting guess from about y = 1e9 up, and was called a success (benchmark/HISTORY.md).

    minimise(residuals, start, slopes, size=...) -> Solution

works in the data's own units: residuals over `size`, how large the data are, and each constant
over the change in it that moves the law by that much. SciPy's trust region does the work with
exact slopes and no limit on the gradient; full steps then take the constants to double precision,
which a tolerance on the sum of squares cannot (in a flat valley the sum settles long before the
constants: with SciPy's defaults NIST's ENSO problem came out with its sum right to 8.5 digits and
its constants to 3.1). The units are powers of two, so that changing them rounds nothing.

What was found is judged without units as well, and the same for every fit:

    converged     `Solution.left`, the share of the residuals that the constants could still take
                  away to first order (the residuals' projection on the columns of slopes, over
                  the residuals themselves), is under CONVERGED. It is 0 at a minimum however the
                  law is written. Where the residuals are rounding there is nothing left to take.
    told apart    the columns of slopes, each brought to length 1, have a condition number under
                  TOLD_APART. Above it some of the constants can be traded for others without
                  the data noticing, and the covariance matrix no longer holds the error of the
                  curve: that takes the condition number twice over from double precision.
    in reach      a constant's error is not so large that it says nothing. An error bar is the
                  law's slope in the constant carried over that distance, and where the slope is
                  another one altogether within a millionth of it (tau = 11 +- 1e59, for a term
                  that the data never see), the data do not reach the constant.
    at its limit  a step sharper than the settings are apart fits the better the sharper it is, for
                  ever, and a decay that is over before the second setting the faster. The curve is
                  settled all the same, and so are the law's other constants. Such a constant, or a
                  direction in which some go together (with one setting on the edge of the step its
                  steepness times the distance to it is known, and neither of the two), is left out
                  of the three questions above (`limits`). How far it may be off is found by going
                  there: a constant moves away from its value, either way, for as long as the rows
                  could not tell the curve from the fitted one, and the others make up for it (`walk`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import least_squares

CONVERGED = 1e-3
TOLD_APART = 1e6
REACH = 1e6
SETTLED = 1e-2             # of a row's error: what a curve at its limit still moves by
GONE = 1e-2                # of a slope: what is left of it where it falls to nothing (out_of_reach)
HELD = 1.9                 # of one row's errors: how far apart two curves are, over all rows, that pass for one: a
                           # 95% interval, 1.96 errors either way, is to take in all that is as good
_LONGER = 8.0              # how much longer each step of a walk is than the one before
_TRIES = 64                # how many steps a walk has
_MAKE_UP = 6               # how many the other constants have to make up for each
_CLOSER = 4                # and how often one of those is taken shorter
_FREE = 100.0              # times as much between the settings as at them: what a constant does that is not held
_DECADES = 30              # how near to nothing a walk looks before a constant changes its sign
EXACT = 1e-9               # residuals below this share of the data's size are taken for rounding
LOOSE = 1e-8               # the first pass's tolerances, on the sum of squares and on the step
TOLERANCE = 1e-15          # the second's: just above double precision's epsilon
DIFFERENCED = 1e-10        # and with slopes taken by differences, which cannot meet that
_FULL_STEPS = 40           # two or three do, but where the law bends a lot they close in slowly
_CLEAN = 1e-7              # so little left that a second pass is not worth its while
_NOTHING = 1e-13           # and so little that rounding is all there is
# A residual that is not finite (a law outside its domain) is replaced by a penalty, and a finite
# one is clipped to the same limit: a thousand times the largest residual at the starting values,
# or the data's size, and never past 1e150, where a square would overflow. An absolute limit
# flattened the sum of squares wherever a law's residuals are larger than that: NIST's MGH10 has
# residuals of 1.7e7 at its first start, the optimiser saw no slope, stopped, and the fit was
# reported a success. And where they are far smaller it drowned them.
_PENALTY = 1e3
_LIMIT = 1e150

NOT_CONVERGED = "stopped at the evaluation limit before converging"
STUCK = "stopped before converging: the sum of squares could still fall"


@dataclass(frozen=True)
class Solution:
    """Where `minimise` ended: the constants, whether that is a minimum, the share of the residuals
    `left` to take away (module docstring), the slopes there with every constant and the residuals
    in their natural units, and how many evaluations it took. `at_limit`: converged, but in some of
    the constants the law looks as if it had run to its limit there, and that is no minimum."""

    params: np.ndarray
    converged: bool
    left: float
    slopes: np.ndarray
    evaluations: int
    message: str
    at_limit: bool = False


def power_of_two(values) -> np.ndarray:
    """The power of two nearest each value on the log scale; 1 where a value is zero or not finite."""
    v = np.abs(np.asarray(values, dtype=np.float64))
    usable = np.isfinite(v) & (v > 0)
    return np.exp2(np.clip(np.rint(np.log2(np.where(usable, v, 1.0))), -1020, 1020))


def lengths(columns: np.ndarray) -> np.ndarray:
    """The length of each column, without squares that overflow or vanish."""
    top = np.max(np.abs(columns), axis=0) if len(columns) else np.zeros(columns.shape[1])
    safe = np.where(np.isfinite(top) & (top > 0), top, 1.0)
    return safe * np.sqrt(np.sum((columns / safe) ** 2, axis=0))


def data_size(target: np.ndarray, weights: np.ndarray) -> float:
    """How large the weighted data are: how far they lie from their weighted mean (root mean
    square), or from zero where they are all alike. In log space `target` is log y, and the first
    does not change with y's unit."""
    with np.errstate(all="ignore"):
        w = weights / np.max(weights)
        centre = float(np.sum(w * w * target) / np.sum(w * w))
        out = weights * (target - centre)
        whole = weights * target
        spread = float(lengths(out[:, None])[0])
        total = float(lengths(whole[:, None])[0])
    size = spread if spread > 1e-12 * total else total
    return size / math.sqrt(len(target)) if math.isfinite(size) and size > 0 else 1.0


def least_sum(target: np.ndarray, weights: np.ndarray, space: str = "linear") -> float:
    """The sum of squares that rounding alone leaves of a law that holds exactly. A smaller one says
    nothing: which of two laws that both hold has the less of it is an accident of the last digit,
    and of the unit."""
    size = np.maximum(np.abs(target), 1.0) if space == "log" else np.abs(target)
    with np.errstate(all="ignore"):
        out = float(np.sum((16 * np.finfo(float).eps * size * weights) ** 2))
    return out if math.isfinite(out) and out > 1e-300 else 1e-300


def on_scale(value: Callable, slopes: Callable, target: np.ndarray, weights: np.ndarray,
             space: str = "linear") -> Tuple[Callable, Callable]:
    """(weighted residuals, their slopes) as functions of the constants, on the scale of the fit,
    from a law's own value and slopes; `target` is log y in log space. A law that is not above zero
    has no residual there."""
    column = np.asarray(weights, dtype=np.float64)[:, None]

    def residuals(p):
        with np.errstate(all="ignore"):
            f = value(p)
            if space == "log":
                f = np.where(f > 0, np.log(np.where(f > 0, f, 1.0)), np.nan)
            return (f - target) * weights

    def lean(p):
        with np.errstate(all="ignore"):
            g = slopes(p)
            return (g / value(p)[:, None] if space == "log" else g) * column

    return residuals, lean


def clip_limit(start_residuals) -> float:
    """The limit residuals are clipped to, from those at the starting values, both in units of the
    data's size."""
    r = np.abs(np.asarray(start_residuals, dtype=np.float64))
    finite = r[np.isfinite(r)]
    largest = float(np.max(finite)) if finite.size else 0.0
    return float(min(_LIMIT, _PENALTY * max(largest, 1.0)))


def bounded(residuals, limit: float) -> np.ndarray:
    """Residuals clipped to +-limit, and a residual that is not finite replaced by the limit."""
    r = np.asarray(residuals, dtype=np.float64)
    return np.where(np.isfinite(r), np.clip(r, -limit, limit), limit)


def _onto(slopes: np.ndarray, residuals: np.ndarray) -> Tuple[float, np.ndarray]:
    """(the length of the residuals' projection on the columns of slopes over their own length, the
    full step in the constants that would take it away)."""
    k = slopes.shape[1]
    r = np.asarray(residuals, dtype=np.float64)
    whole = float(lengths(r[:, None])[0])
    if not whole > 0 or k == 0:
        return 0.0, np.zeros(k)
    if not (math.isfinite(whole) and np.all(np.isfinite(slopes))):
        return math.inf, np.zeros(k)
    size = lengths(slopes)
    size = np.where(size > 0, size, 1.0)
    u, s, vt = np.linalg.svd(slopes / size, full_matrices=False)
    keep = s > np.finfo(float).eps * max(slopes.shape) * s[0]
    along = u[:, keep].T @ (r / whole)
    with np.errstate(all="ignore"):
        return float(np.linalg.norm(along)), -(vt[keep].T @ (along / s[keep])) * whole / size


def settled(slopes: Callable[[np.ndarray], np.ndarray], params: np.ndarray, here: np.ndarray,
            direction: np.ndarray, error: float) -> bool:
    """Whether a law has run to its limit along a direction in its constants (module docstring):
    before the curve had moved by a hundredth of `error`, one row's, its slope along the direction
    would be another one altogether, so that is all that it has left to go. `here`: the slopes at
    `params`."""
    some = params != 0
    with np.errstate(all="ignore"):
        relative = float(np.max(np.abs(direction[some] / params[some]), initial=0.0))
        own = here @ direction
        length = float(lengths(own[:, None])[0])
        if not (relative < math.inf and math.isfinite(length)):
            return False
        # (where all that move are 0, and have no size of their own: the longest step that the slope is
        # about the same after)
        for step in [1e-5 / relative] if relative > 0 else 10.0 ** -np.arange(13.0):
            there = np.asarray(slopes(params + step * direction), dtype=np.float64) @ direction
            change = float(lengths((there - own)[:, None])[0])
            if relative > 0 or change <= 0.1 * length:
                break
        bend = change / step
        return bool(length == 0 or (bend > 0 and length / bend <= SETTLED * error / length))


def limits(slopes: Callable[[np.ndarray], np.ndarray], params: np.ndarray, here: np.ndarray, error: float,
           far: Callable[[np.ndarray], bool] = lambda known: False) -> Tuple[np.ndarray, np.ndarray]:
    """(the directions in the constants that the rows settle, a column each, as long as one row's
    error; the directions along which the law is at its limit): constants on their own first, and
    then, of the others together, the direction that the rows tell the least of, while they cannot
    tell it apart or `far` says of the errors that they are out of reach. No known directions where
    one of those is not at a limit."""
    k = len(params)
    alone = [j for j in range(k) if settled(slopes, params, here, np.eye(k)[j], error)]
    lost, rest = [np.eye(k)[j] for j in alone], [j for j in range(k) if j not in alone]
    none = np.zeros((k, 0)), np.column_stack(lost) if lost else np.zeros((k, 0))
    size = lengths(here[:, rest])
    if not rest or len(here) < len(rest) or not np.all(size > 0) or not np.all(np.isfinite(here)):
        return none
    _, s, vt = np.linalg.svd(here[:, rest] / size, full_matrices=False)
    along = np.zeros((k, len(rest)))
    with np.errstate(all="ignore"):
        along[rest] = vt.T / size[:, None]
        for many in range(len(rest), 0, -1):
            known = along[:, :many] / s[:many] * error
            if s[0] <= TOLD_APART * s[many - 1] and not far(known):
                return known, np.column_stack(lost) if lost else np.zeros((k, 0))
            if not settled(slopes, params, here, along[:, many - 1], error):
                return none
            lost.append(along[:, many - 1])
    return none


def walk(apart: Callable[[np.ndarray], np.ndarray], lean: Callable[[np.ndarray], np.ndarray], params: np.ndarray,
         j: int, step: float, own: np.ndarray) -> List[np.ndarray]:
    """The constants on the way as the j-th leaves its value in `params`, by `step` (up or down) at first, and
    _LONGER times as far each time, while the others make up for it: for as long as the curve is within HELD
    errors of the fitted one over all settings, or until some constant has gone REACH times its own size (`own`).
    A step that has moved past the only setting to see its top is as good a law there with a top as much higher.
    `apart`: how far the curve is from the fitted one at each setting, in errors; `lean`: its slopes there, a row
    each, and then those at places between the settings: a constant that does next to nothing at the settings beside
    what it does there has nothing to make up with."""
    rest = np.arange(len(params)) != j
    hold = np.diag(1.0 / (_FREE * own))[:, rest]

    def off(there):
        with np.errstate(all="ignore"):
            out = apart(there)
            return out, float(lengths(out[:, None])[0]) if np.all(np.isfinite(out)) else math.inf

    def made_up(there, hold=hold):
        out, length = off(there)
        for _ in range(_MAKE_UP):
            if length <= HELD:
                return there
            if not length < math.inf or not np.any(rest):
                return None
            with np.errstate(all="ignore"):
                slopes = lean(there)[:, rest]
                slopes[len(out):] /= _FREE
            if not np.all(np.isfinite(slopes[: len(out)])):
                return None
            slopes = np.vstack([np.where(np.isfinite(slopes), slopes, 0.0), hold])
            size = lengths(slopes)
            back = np.linalg.lstsq(slopes / size, np.append(out, np.zeros(len(slopes) - len(out))), rcond=None)[0]
            for _ in range(_CLOSER):
                closer = there.copy()
                closer[rest] -= back / size
                then, shorter = off(closer)
                if shorter <= max(0.9 * length, HELD):
                    break
                back = back / 4.0
            else:
                return None
            there, out, length = closer, then, shorter
        return there if length <= HELD else None

    def by_way_of(here, there):
        """The constants on the way to where the j-th is nothing, if it changes its sign from the one to the other
        (none if it does not): all the way there, or until another one has run away (the scale of an exponential does
        as its rate goes to nothing, and what is left is a line: it is held by the size it has come to). None where the
        curve is not as good on the way."""
        out = []
        while here[j] * there[j] < 0 and len(out) < _DECADES:
            nearer = here.copy()
            nearer[j] /= 10.0
            here = made_up(nearer, hold / np.maximum(np.abs(here[rest]) / own[rest], 1.0))
            if here is None:
                return None
            out.append(here)
            if np.any((np.abs(here - params) > REACH * own)[rest]):
                break
        return out

    way, at, first, longer = [], params, abs(step), _LONGER
    for _ in range(_TRIES):
        there = at.copy()
        there[j] += step
        there = made_up(there)
        # (nor may it jump: a step written the other way round, its levels exchanged, is the same curve)
        if there is None or made_up((at + there) / 2.0) is None or (between := by_way_of(at, there)) is None:
            step, longer = step / 4.0, 2.0
            if abs(step) < max(0.02 * min(abs(at[j] - params[j]), abs(at[j])), 1e-3 * first):
                break
            continue
        way += [*between, there]
        at, step = there, longer * step
        if np.any(np.abs(at - params) > REACH * own):
            break
    return way


def _natural(slopes: np.ndarray, params: np.ndarray) -> np.ndarray:
    """The change in each constant that moves the law by the data's size (root mean square over the
    rows); its own size where it moves nothing."""
    with np.errstate(all="ignore"):
        steps = math.sqrt(max(len(slopes), 1)) / lengths(slopes)
    own = np.where(params != 0, np.abs(params), 1.0)
    return power_of_two(np.where(np.isfinite(steps) & (steps > 0), steps, own))


def _moving(slopes: Callable[[np.ndarray], np.ndarray], params: np.ndarray, here: np.ndarray) -> np.ndarray:
    """Which constants a step can be taken in. Not those in which the law is so far at its limit
    (`settled`) that all they can move it by is rounding, the data being about 1 in size: a slope of
    1e-30 promises that a step of 1e30 takes what is left away, it never does, and the constant ends
    wherever that throws it. All of them where there would be none."""
    faint = lengths(here) * np.abs(params) < 1e-6  # (those only, for each costs an evaluation)
    idle = [bool(faint[j]) and settled(slopes, params, here, e, EXACT) for j, e in enumerate(np.eye(len(params)))]
    return np.full(len(params), True) if all(idle) else ~np.array(idle)


def differences(residuals: Callable, sizes: Optional[Sequence[float]] = None) -> Callable:
    """Slopes by central differences, for residuals that have no exact ones. The step is a
    hundred-thousandth of the change that moves the residuals by about one, found from a first look
    with steps of a millionth of each constant (of `sizes` where it is as good as zero: a millionth
    of the 1e-17 that is left of a damping of 0 changes nothing)."""
    def at(p, steps):
        columns = []
        for j, h in enumerate(steps):
            up, down = p.copy(), p.copy()
            up[j] += h
            down[j] -= h
            with np.errstate(all="ignore"):
                columns.append((residuals(up) - residuals(down)) / (up[j] - down[j]))
        return np.column_stack(columns)

    def slopes(p):
        p = np.asarray(p, dtype=np.float64)
        if sizes is None:
            own = np.where(p != 0, np.abs(p), 1.0)
        else:
            own = np.maximum(np.abs(p), np.abs(np.asarray(sizes, dtype=np.float64)))
        first = at(p, 1e-6 * np.where(own > 0, own, 1.0))
        natural = _natural(np.where(np.isfinite(first), first, 0.0), p)
        return at(p, 1e-5 * np.maximum(natural, 1e-5 * own))

    return slopes


def minimise(residuals: Callable[[np.ndarray], np.ndarray], start: Sequence[float],
             slopes: Optional[Callable[[np.ndarray], np.ndarray]] = None, *, size: float = 1.0,
             max_nfev: int = 2000, bound: Optional[float] = None,
             sizes: Optional[Sequence[float]] = None) -> Solution:
    """The constants that make the sum of squared residuals least, from `start` (module docstring).

    `residuals` and `slopes` (a row each, a column per constant) are functions of the constants, in
    any unit, and may return values that are not finite. Without `slopes` they are taken by
    differences. `size`: how large the weighted data are (data_size). `bound` keeps every constant
    within [-bound, bound]. `sizes`: the constants' own sizes, for differences where one starts at 0.
    Raises what SciPy raises on constants that are not finite."""
    theta = np.asarray(start, dtype=np.float64).ravel().copy()
    unit = float(power_of_two(size))

    def over(p):
        with np.errstate(all="ignore"):
            return np.asarray(residuals(p), dtype=np.float64) / unit

    difference = differences(over, sizes) if slopes is None else None

    def lean(p):
        with np.errstate(all="ignore"):
            out = difference(p) if slopes is None else np.asarray(slopes(p), dtype=np.float64) / unit
        return np.where(np.isfinite(out), out, 0.0)

    def moves(p, j):
        return np.full(len(p), True) if slopes is None else _moving(lean, p, j)  # (differences cannot tell)

    limit, j = clip_limit(over(theta)), lean(theta)
    used, left, exact, moving = 0, math.inf, False, moves(theta, j)
    for tolerance in (LOOSE, DIFFERENCED if slopes is None else TOLERANCE):
        # A law that did not settle at the first tolerance is mostly one that runs away (a logistic
        # without a top, an algebraic decay that imitates an exponential): it gets twice as long again.
        most = max_nfev - used if used == 0 else min(max_nfev - used, max(100, 2 * used))
        if most <= 0:
            break
        s = _natural(j[:, moving], theta[moving])
        # SciPy's first step is as long as the constants it starts from. Starting values that are
        # small beside the data (a caller's 1.0*x + 1.0 for y of 1e9) would make it so short that the
        # sum of squares hardly falls, and the fit would end there. Each constant is counted from a
        # point at least one natural unit away.
        start_at = theta[moving] / s
        first = np.where(np.abs(start_at) >= 1.0, start_at, np.where(start_at < 0, -1.0, 1.0))
        here = theta

        def constants(u):
            p = here.copy()
            p[moving] += (u - first) * s
            return p

        kwargs = {}
        if bound is not None:
            here = np.clip(theta, -bound * (1 - 1e-9), bound * (1 - 1e-9))
            kwargs["bounds"] = tuple((edge - here[moving]) / s + first for edge in (-bound, bound))
        with np.errstate(all="ignore"):
            solution = least_squares(lambda u: bounded(over(constants(u)), limit), first,
                                     jac=lambda u: lean(constants(u))[:, moving] * s, method="trf", x_scale="jac",
                                     max_nfev=most, ftol=tolerance, xtol=tolerance, gtol=None, **kwargs)
        used += int(solution.nfev)
        theta = constants(solution.x)
        r, j = solution.fun, lean(theta)
        left, step = _onto(j * moving, r)
        exact = _rounding(r, size / unit)
        # The sum of squares is flat at its least, so a tolerance on it leaves the constants right to
        # half as many digits. Full steps give the rest, while they bring the residuals down or the
        # slopes nearer to nothing left.
        for _ in range(_FULL_STEPS):
            there = theta + step
            if not (exact or left <= CONVERGED) or left <= _NOTHING or (
                    bound is not None and np.any(np.abs(there) >= bound)):
                break
            r_there, j_there = bounded(over(there), limit), lean(there)
            left_there, step_there = _onto(j_there * moving, r_there)
            used += 1
            before, after = float(np.linalg.norm(r)), float(np.linalg.norm(r_there))
            if exact:  # a smaller change than this is rounding too
                nearer = after < 0.9 * before
            else:
                nearer = after < 0.999 * before or (left_there < 0.95 * left and after <= before * (1 + 1e-9))
            if not nearer:
                break
            theta, r, j, left, step = there, r_there, j_there, left_there, step_there
            exact = exact or _rounding(r, size / unit)
        moving = moves(theta, j)
        left = _onto(j * moving, r)[0]
        if exact or left <= _CLEAN:
            break
    converged, at_limit = exact or left <= CONVERGED, not np.all(moving)
    if not converged:
        known, lost = limits(lean, theta, j, float(np.sqrt(np.mean(r * r))))
        converged = at_limit = lost.shape[1] > 0 and known.shape[1] > 0 and _onto(j @ known, r)[0] <= CONVERGED
    message = "converged" if converged else (NOT_CONVERGED if used >= max_nfev else STUCK)
    return Solution(params=theta, converged=converged, left=left, slopes=j, evaluations=used, message=message,
                    at_limit=at_limit)


def _rounding(residuals: np.ndarray, size: float) -> bool:
    """Whether what the law leaves is no more than rounding beside the data."""
    return bool(math.sqrt(float(np.mean(np.square(residuals)))) <= EXACT * size)


# =============================================================================
# What the data say of the constants
# =============================================================================

def condition_number(slopes) -> float:
    """How nearly the constants' effects on the law are combinations of one another: the condition
    number of the columns of slopes, each brought to length 1. NaN when some are not finite."""
    slopes = np.asarray(slopes, dtype=np.float64)
    if slopes.size == 0 or not np.all(np.isfinite(slopes)):
        return math.nan
    size = lengths(slopes)
    if len(slopes) < slopes.shape[1] or np.any(size <= 0):
        return math.inf
    s = np.linalg.svd(slopes / size, compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 0 else math.inf


def spread(slopes: np.ndarray, variance: float) -> Optional[np.ndarray]:
    """R with R R^T = variance (J^T J)^-1, the constants' covariance, or None when the data cannot
    tell them apart. A curve's error worked out from R keeps the digits that the covariance loses."""
    k = slopes.shape[1]
    if k == 0:
        return np.zeros((0, 0))
    if len(slopes) < k or not np.all(np.isfinite(slopes)) or not math.isfinite(variance):
        return None
    size = lengths(slopes)
    if np.any(size <= 0):
        return None
    _, s, vt = np.linalg.svd(slopes / size, full_matrices=False)
    if s[0] > TOLD_APART * s[-1]:
        return None
    with np.errstate(all="ignore"):
        return (vt.T / s) * math.sqrt(variance) / size[:, None]


def covariance(slopes: np.ndarray, variance: float) -> Tuple[np.ndarray, bool]:
    """(variance (J^T J)^-1, whether the data cannot tell the constants apart). The matrix is
    infinite then, and where a constant is so small or so large that double precision cannot hold its
    variance."""
    k = slopes.shape[1]
    root = spread(slopes, variance)
    if root is not None:
        with np.errstate(all="ignore"):
            out = root @ root.T
        if np.all(np.isfinite(out)) and (variance <= 0 or np.all(np.diag(out) > 0)):
            return out, False
    return np.full((k, k), np.inf), True


def out_of_reach(slopes: Callable[[np.ndarray], np.ndarray], params: Sequence[float],
                 errors: Sequence[float], margin: Union[float, Sequence[float]] = 0.0) -> bool:
    """Whether some constant's error says nothing (module docstring): within a millionth of it the
    law's slope in that constant changes by more than itself, or (`margin`, for each constant) by all but
    that share of it: at a limit it falls to nothing. Asked only of a constant whose error is larger than
    it is; one that the law is linear in always passes."""
    params = np.asarray(params, dtype=np.float64)
    margin = np.broadcast_to(np.asarray(margin, dtype=np.float64), params.shape)
    here = None
    for j, error in enumerate(errors):
        if not math.isfinite(error) or error <= abs(params[j]):
            continue
        with np.errstate(all="ignore"):
            here = np.asarray(slopes(params), dtype=np.float64) if here is None else here
            own = float(lengths(here[:, j: j + 1])[0])
            for sign in (1.0, -1.0):
                there = params.copy()
                there[j] += sign * error / REACH
                column = np.asarray(slopes(there), dtype=np.float64)[:, j]
                if not np.all(np.isfinite(column)):
                    return True
                if float(lengths((column - here[:, j])[:, None])[0]) > own * (1.0 - margin[j]):
                    return True
    return False
