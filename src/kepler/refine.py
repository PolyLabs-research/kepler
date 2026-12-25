"""
refine.py - Fit the constants of a predicted equation to the observed data.

The specialists are good at structure and mediocre at digits. Refinement keeps
the predicted structure, treats every Float literal in it as a free parameter
initialised at the predicted value, and fits those parameters by least squares
against the data. Integer and rational literals (x**2, x**(1/2), the 1 in a
logistic) are structural and stay fixed.

Three entry points, one per data shape:

    refine_expression(expr, x, y)   algebraic curves  -> RefineResult
    refine_ar(y, phi)               AR(p) processes   -> dict
    refine_ode(params, t, y)        linear ODEs       -> dict

Every path reports RMSE before and after, R^2 after, and whether the fitted
constants were accepted (they are only accepted when they reduce RMSE). The
least squares and the judgement of what it found are kepler.solve's, the same
in every unit of x and y.

Degenerate fits
---------------
A template plus a free offset can imitate another family through cancelling
terms: a*x**b + c with b -> 0 and a ~ -c ~ 1e3 is a logarithm in disguise and
posts a respectable R^2. Such fits are detected by the cancellation ratio (the
largest top-level term relative to the signal) and flagged `ill_conditioned`;
refine_expression then prefers the well-conditioned variant.

Weights and log space
---------------------
refine_expression and refine_parametrized take an optional `sigma` per point
(residuals are divided by it, so a point measured with more seeds counts for
more) and `space="log"`, which fits log(f(x)) to log(y) for data spanning
decades (sigma then becomes sigma/y, the delta-method error of log y). RMSE
and R^2 are always reported unweighted in linear space; `fit_rms` is what the
optimiser minimised.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy

from kepler.expression import X
from kepler.solve import (
    TOLD_APART,
    condition_number,
    data_size,
    minimise,
    on_scale,
)

ILL_CONDITIONED_RATIO = 10.0     # top-level term rms / signal rms (legit sums stay well below)
AR_STATIONARY_MARGIN = 0.99      # max characteristic-root modulus for a stationary AR


@dataclass
class RefineResult:
    expression: sympy.Expr
    parameters: List[float] = field(default_factory=list)
    rmse_initial: float = float("nan")
    rmse: float = float("nan")
    r2: float = float("nan")
    improved: bool = False
    message: str = ""
    # Diagnostics
    n_constants: int = 0
    max_abs_parameter: float = float("nan")
    condition_number: float = float("nan")
    cancellation_ratio: float = float("nan")
    ill_conditioned: bool = False
    variant: str = "template"
    note: str = ""
    # The fitted model with named parameters: `param_expression` in x and `param_symbols`,
    # whose values are `parameters`, in the same order. kepler.fitting builds error bars and
    # prediction bands from these.
    param_expression: Optional[sympy.Expr] = None
    param_symbols: List[sympy.Symbol] = field(default_factory=list)
    # What least squares minimised: residuals in `space` ("linear" or "log"), each divided by
    # its sigma when `weighted`. `fit_rms` is the root mean square of those residuals; with
    # no sigma in linear space it equals `rmse`.
    space: str = "linear"
    weighted: bool = False
    fit_rms: float = float("nan")

    @property
    def n_parameters(self) -> int:
        return len(self.parameters)

    def fit_dict(self) -> Dict[str, object]:
        return {
            "rmse_initial": _as_float(self.rmse_initial),
            "rmse": _as_float(self.rmse),
            "r2": _as_float(self.r2),
            "n_parameters": self.n_parameters,
            "n_constants": int(self.n_constants),
            "improved": bool(self.improved),
            "ill_conditioned": bool(self.ill_conditioned),
            "cancellation_ratio": _as_float(self.cancellation_ratio),
            "condition_number": _as_float(self.condition_number),
            "max_abs_parameter": _as_float(self.max_abs_parameter),
            "variant": self.variant,
            "message": self.message,
            "note": self.note,
        }


@functools.lru_cache(maxsize=1024)
def compile_numpy(args: Tuple[sympy.Symbol, ...], expr) -> object:
    """sympy.lambdify(args, expr) for numpy, cached: compiling dominates the cost of a small
    fit, and a loop fits the same few templates thousands of times. `expr` may be a tuple of
    expressions (the function then returns a list)."""
    return sympy.lambdify(list(args), list(expr) if isinstance(expr, tuple) else expr, modules="numpy")


@functools.lru_cache(maxsize=1024)
def _derivatives(param_expr: sympy.Expr, symbols: Tuple[sympy.Symbol, ...]) -> Tuple[sympy.Expr, ...]:
    return tuple(sympy.diff(param_expr, s) for s in symbols)


def _real(values, n: int) -> np.ndarray:
    """`values` as n floats. An imaginary part that rounding left is dropped; a value with a real one
    is not finite."""
    arr = np.asarray(values)
    if np.iscomplexobj(arr):
        size = np.abs(arr[np.isfinite(arr)])
        arr = np.where(np.abs(arr.imag) <= 1e-9 * (np.max(size) if size.size else 0.0), arr.real, np.nan)
    return np.broadcast_to(arr.astype(np.float64), (n,)).copy()


def gradient_fn(param_expr: sympy.Expr, symbols: Sequence[sympy.Symbol], variables: Sequence[sympy.Symbol]):
    """f and df/dp as numpy functions of (columns, params), `columns` holding one array per
    variable, all of one length m; each returns float arrays of m rows. A slope that cannot be
    written out, or that is not finite where the law is, is taken by differences."""
    args = (*variables, *symbols)
    f = compile_numpy(args, param_expr)
    exact = None
    if symbols:
        try:
            exact = compile_numpy(args, _derivatives(param_expr, tuple(symbols)))
        except Exception:  # a derivative that NumPy has no words for
            exact = None

    def value(cols: Sequence[np.ndarray], params: Sequence[float]) -> np.ndarray:
        with np.errstate(all="ignore"):
            return _real(f(*cols, *params), len(cols[0]))

    def difference(cols, params, j: int) -> np.ndarray:
        h = 1e-6 * (abs(float(params[j])) or 1.0)
        up, down = [float(v) for v in params], [float(v) for v in params]
        up[j] += h
        down[j] -= h
        with np.errstate(all="ignore"):
            return (value(cols, up) - value(cols, down)) / (up[j] - down[j])

    def grad(cols: Sequence[np.ndarray], params: Sequence[float]) -> np.ndarray:
        m = len(cols[0])
        if not symbols:
            return np.zeros((m, 0))
        try:
            with np.errstate(all="ignore"):
                out = np.column_stack([_real(c, m) for c in exact(*cols, *params)])
        except Exception:
            return np.column_stack([difference(cols, params, j) for j in range(len(symbols))])
        bad = ~np.isfinite(out)
        if np.any(bad):
            # A derivative such as x**b * log(x) is 0 * -inf at x = 0, though its limit is finite:
            # where the law itself is finite, difference it numerically instead.
            rows = np.flatnonzero(np.any(bad, axis=1))
            sub = [c[rows] if np.ndim(c) else c for c in cols]
            if np.all(np.isfinite(value(sub, params))):
                for j in np.flatnonzero(np.any(bad, axis=0)):
                    col = out[rows, j]
                    out[rows, j] = np.where(np.isfinite(col), col, difference(sub, params, j))
        return out

    return value, grad


def _as_float(v: float) -> Optional[float]:
    v = float(v)
    return v if np.isfinite(v) else None


# =============================================================================
# Metrics and diagnostics
# =============================================================================



def rmse(pred: np.ndarray, y: np.ndarray) -> float:
    pred = _real(pred, len(y))
    if not np.all(np.isfinite(pred)):
        return float("inf")
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def r_squared(pred: np.ndarray, y: np.ndarray) -> float:
    pred = _real(pred, len(y))
    if not np.all(np.isfinite(pred)):
        return float("-inf")
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 1e-300:
        return 1.0 if ss_res <= 1e-300 else 0.0
    return 1.0 - ss_res / ss_tot


def count_constants(expr: sympy.Expr) -> int:
    """Number of Float literals in an expression (its fitted constants), each place counted: two
    that happen to be equal in one unit are two."""
    return len(parametrize(expr)[1])


def _terms(expr: sympy.Expr, x: np.ndarray, x_symbol: sympy.Symbol) -> List[Tuple[sympy.Expr, np.ndarray]]:
    """The law's top-level terms, each with the column to work it out at. Where x's zero and unit were
    put is no matter of the law's, and it must not decide whether terms cancel: a + b x over calendar
    years, or a log x + b with x in nanometres, is two large terms that leave a small one only
    because of how it is written. So a polynomial part is written about the middle of the data, and
    logarithms with x in units of its geometric mean."""
    if x_symbol not in expr.free_symbols:
        return [(expr, x)]
    if expr.has(sympy.log) and np.all(x > 0):
        middle = float(np.exp(np.mean(np.log(x))))
        inside = sympy.Dummy("u", positive=True)
        expr = sympy.expand_log(expr.xreplace({x_symbol: sympy.Float(middle) * inside}), force=True)
        expr, x, x_symbol = sympy.expand_mul(expr), x / middle, inside
    out, polynomial = [], sympy.Integer(0)
    for term in sympy.Add.make_args(expr):
        if term.is_polynomial(x_symbol):
            polynomial = polynomial + term
        else:
            out.append((term.xreplace({x_symbol: X}), x))
    if polynomial != 0:
        middle = float(np.mean(x))
        about = sympy.expand(polynomial.xreplace({x_symbol: X + sympy.Float(middle)}))
        out.extend((term, x - middle) for term in sympy.Add.make_args(about))
    return out


def cancellation_ratio(expr: sympy.Expr, x: np.ndarray, y: np.ndarray, x_symbol: sympy.Symbol = X) -> float:
    """
    Largest top-level term magnitude relative to the signal magnitude.

    Well-conditioned sums have terms comparable to the signal (ratio ~ 1).
    A ratio far above one means large terms cancel to produce the fit. The terms are taken as they
    are about the data (_terms), so the ratio is the same in every unit and from every zero of x that
    the law can be written with.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    signal = float(np.sqrt(np.mean(y ** 2)))
    if not np.isfinite(signal) or signal == 0:
        return float("nan")
    worst = 0.0
    try:
        terms = _terms(expr, x, x_symbol)
    except Exception:
        terms = [(term.xreplace({x_symbol: X}), x) for term in sympy.Add.make_args(expr)]
    for term, column in terms:
        try:
            with np.errstate(all="ignore"):
                vals = _real(compile_numpy((X,), term)(column), len(y))
        except Exception:
            return float("nan")
        if not np.all(np.isfinite(vals)):
            return float("inf")
        worst = max(worst, float(np.sqrt(np.mean(vals ** 2))))
    return worst / signal


# =============================================================================
# Algebraic expressions
# =============================================================================

def parametrize(expr: sympy.Expr) -> Tuple[sympy.Expr, List[sympy.Symbol], List[float]]:
    """
    Replace fittable numeric literals with symbols c0, c1, ...

    Returns (parametrised expression, symbols, initial values).
    """
    symbols: List[sympy.Symbol] = []
    values: List[float] = []

    def new_param(value: float) -> sympy.Symbol:
        sym = sympy.Symbol(f"c{len(symbols)}")
        symbols.append(sym)
        values.append(float(value))
        return sym

    def rebuild(e: sympy.Basic) -> sympy.Basic:
        if e.is_Number:
            # Integer and rational literals are structure: x**2, 1/(...), 1 + exp(...).
            # Every coefficient the specialists emit is parsed as a Float, so Floats
            # are the fittable constants (a power-law exponent included).
            if not e.is_Float or not np.isfinite(float(e)):
                return e
            return new_param(float(e))
        if e.is_Atom:
            return e
        return e.func(*[rebuild(a) for a in e.args], evaluate=False)

    return rebuild(expr), symbols, values


def _needs_scale(expr: sympy.Expr) -> bool:
    """True when the template has no free multiplicative constant of its own."""
    if expr.is_Float:
        return False
    if isinstance(expr, sympy.Mul):
        return not any(a.is_Float for a in expr.args)
    if isinstance(expr, sympy.Add):
        return not all(t.as_coeff_Mul()[0].is_Float for t in expr.args)
    return True


def _needs_offset(expr: sympy.Expr) -> bool:
    """True when the template has no free additive constant of its own."""
    if expr.is_Float:
        return False
    if isinstance(expr, sympy.Add):
        return not any(t.is_Float for t in expr.args)
    return True


def _substitute(param_expr: sympy.Expr, symbols: Sequence[sympy.Symbol], values: Sequence[float]) -> sympy.Expr:
    expr = param_expr.xreplace({s: sympy.Float(v) for s, v in zip(symbols, values)})
    # Re-evaluate the tree now that constants are back in place.
    return sympy.sympify(str(expr))


SPACES = ("linear", "log")


def _check_space(space: str, y: np.ndarray) -> None:
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES} (got {space!r})")
    if space == "log" and not np.all(y > 0):
        raise ValueError("a log-space fit needs every y > 0")


def _point_weights(sigma, y: np.ndarray, space: str) -> np.ndarray:
    """1/sigma per point, in the fit space (ones when sigma is None)."""
    n = len(y)
    if sigma is None:
        return np.ones(n)
    s = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (n,)).astype(np.float64)
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("sigma must be positive and finite for every point")
    if space == "log":
        s = s / y  # delta method: sd(log y) ~ sd(y) / y
    return 1.0 / s


def fitted_expression(param_expr: sympy.Expr, symbols: Sequence[sympy.Symbol], params: Sequence[float],
                      x_symbol: sympy.Symbol = X) -> sympy.Expr:
    """The law with its constants in place, a polynomial expanded."""
    fitted = _substitute(param_expr, symbols, params)
    return sympy.expand(fitted) if fitted.is_polynomial(x_symbol) else fitted


def cancels(expression: sympy.Expr, x: np.ndarray, y: np.ndarray, x_symbol: sympy.Symbol = X) -> bool:
    """Whether a fitted law owes its fit to large terms that cancel (module docstring)."""
    ratio = cancellation_ratio(expression, x, y, x_symbol)
    return not math.isnan(ratio) and ratio > ILL_CONDITIONED_RATIO


def _fit_parametrized(
    expr: sympy.Expr,
    param_expr: sympy.Expr,
    symbols: Sequence[sympy.Symbol],
    p0: Sequence[float],
    x: np.ndarray,
    y: np.ndarray,
    x_symbol: sympy.Symbol,
    max_nfev: int,
    bound: Optional[float],
    variant: str,
    sigma=None,
    space: str = "linear",
) -> RefineResult:
    """Least-squares fit of `param_expr`'s `symbols`, starting from `p0`; `expr` is the
    unfitted expression reported when the fit fails or does not improve."""
    n = len(y)
    symbols, p0 = list(symbols), [float(v) for v in p0]
    weights = _point_weights(sigma, y, space)
    with np.errstate(all="ignore"):
        target = np.log(y) if space == "log" else y
    base = dict(variant=variant, param_expression=param_expr, param_symbols=symbols,
                space=space, weighted=sigma is not None)

    try:
        value, grad = gradient_fn(param_expr, symbols, (x_symbol,))
    except Exception as exc:  # pragma: no cover - defensive
        return RefineResult(expression=expr, message=f"could not compile: {exc}", **base)

    def predict(params: Sequence[float]) -> np.ndarray:
        try:
            return value([x], params)
        except Exception:
            return np.full(n, np.nan)

    fit_residuals, slopes = on_scale(predict, lambda p: grad([x], p), target, weights, space)

    def fit_rms(params: Sequence[float]) -> float:
        res = fit_residuals(params)
        if not np.all(np.isfinite(res)):
            return float("inf")
        return float(np.sqrt(np.mean(res ** 2)))

    def finish(expression, params, rmse0, rmse1, r2, improved, message, converged=True) -> RefineResult:
        res = RefineResult(expression=expression, parameters=[float(v) for v in params],
                           rmse_initial=rmse0, rmse=rmse1, r2=r2, improved=improved,
                           message=message, **base)
        res.fit_rms = fit_rms(params)
        res.n_constants = count_constants(expression)
        res.max_abs_parameter = float(np.max(np.abs(params))) if len(params) else float("nan")
        res.condition_number = condition_number(slopes(params)) if len(params) else float("nan")
        res.cancellation_ratio = cancellation_ratio(expression, x, y, x_symbol)
        at_bound = bound is not None and len(params) and res.max_abs_parameter >= bound * (1 - 1e-6)
        res.ill_conditioned = bool(
            (not math.isnan(res.cancellation_ratio) and res.cancellation_ratio > ILL_CONDITIONED_RATIO)
            or at_bound
            or not converged
            or (not math.isnan(res.condition_number) and res.condition_number > TOLD_APART)
        )
        return res

    pred0 = predict(p0)
    rmse0 = rmse(pred0, y)
    r2_0 = r_squared(pred0, y)
    cost0 = fit_rms(p0)

    if not symbols:
        return finish(expr, p0, rmse0, rmse0, r2_0, False, "no free constants")
    if cost0 == 0.0:
        return finish(expr, p0, rmse0, rmse0, r2_0, False, "already exact")

    p_start = np.asarray(p0, dtype=np.float64)
    if bound is not None:
        p_start = np.clip(p_start, -bound * (1 - 1e-9), bound * (1 - 1e-9))
    try:
        sol = minimise(fit_residuals, p_start, slopes, size=data_size(target, weights), max_nfev=max_nfev,
                       bound=bound)
    except Exception as exc:
        return finish(expr, p0, rmse0, rmse0, r2_0, False, f"optimiser failed: {exc}")

    doubt = "" if sol.converged else f"; {sol.message}"
    cost1 = fit_rms(sol.params)
    if not np.isfinite(cost1) or cost1 >= cost0 * (1 - 1e-9):
        return finish(expr, p0, rmse0, rmse0, r2_0, False,
                      f"fit did not improve on predicted constants{doubt}", sol.converged)
    try:
        refined = fitted_expression(param_expr, symbols, sol.params, x_symbol)
    except Exception as exc:
        return finish(expr, p0, rmse0, rmse0, r2_0, False, f"could not substitute fitted constants: {exc}")
    pred1 = predict(sol.params)
    return finish(refined, sol.params, rmse0, rmse(pred1, y), r_squared(pred1, y), True,
                  f"constants refitted by least squares{doubt}", sol.converged)


def _refine_variant(
    expr: sympy.Expr,
    x: np.ndarray,
    y: np.ndarray,
    x_symbol: sympy.Symbol,
    max_nfev: int,
    wrap: bool,
    bound: Optional[float],
    sigma=None,
    space: str = "linear",
) -> Optional[RefineResult]:
    """One least-squares fit of `expr`, optionally wrapped as A*expr + B. None if the wrap adds nothing."""
    try:
        param_expr, symbols, p0 = parametrize(expr)
    except Exception as exc:  # pragma: no cover - defensive
        return RefineResult(expression=expr, message=f"could not parametrise: {exc}", variant="template")

    variant = "template"
    if wrap:
        added = False
        if _needs_scale(expr):
            scale_sym = sympy.Symbol("cA")
            param_expr = scale_sym * param_expr
            symbols, p0, added = [*symbols, scale_sym], [*p0, 1.0], True
        if _needs_offset(expr):
            offset_sym = sympy.Symbol("cB")
            param_expr = param_expr + offset_sym
            symbols, p0, added = [*symbols, offset_sym], [*p0, 0.0], True
        if not added:
            return None
        variant = "affine"

    return _fit_parametrized(expr, param_expr, symbols, p0, x, y, x_symbol, max_nfev, bound,
                             variant, sigma, space)


def refine_expression(
    expr: sympy.Expr,
    x: np.ndarray,
    y: np.ndarray,
    x_symbol: sympy.Symbol = X,
    max_nfev: int = 2000,
    affine_wrapper: bool = False,
    bound: Optional[float] = None,
    sigma=None,
    space: str = "linear",
) -> RefineResult:
    """
    Fit all Float literals of `expr` to (x, y) by least squares.

    With affine_wrapper=True a second fit of A*expr + B is run (A and B are
    only added where the template lacks its own scale or offset) and the
    better well-conditioned fit is kept; an ill-conditioned variant is
    reported in `note` and never returned while a sound alternative exists.

    `bound` limits every fitted constant to [-bound, bound]. Use it only in
    normalised coordinates, where legitimate constants are small; it is a
    guard against runaway values, not the degeneracy check (that is the
    cancellation ratio).

    `sigma` (one value, or one per point) weights the residuals; `space="log"`
    fits log(expr) to log(y). See the module docstring.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    _check_space(space, y)

    results: List[RefineResult] = []
    for wrap in ([False, True] if affine_wrapper else [False]):
        res = _refine_variant(expr, x, y, x_symbol, max_nfev, wrap, bound, sigma, space)
        if res is not None:
            results.append(res)

    sound = [r for r in results if not r.ill_conditioned]
    pool = sound or results
    best = min(pool, key=lambda r: r.fit_rms if np.isfinite(r.fit_rms) else float("inf"))
    others = [r for r in results if r is not best]
    if others:
        best.note = "; ".join(
            f"{r.variant} variant {'discarded as ill-conditioned' if r.ill_conditioned else 'not better'}"
            f" (r2={r.r2:.4f}, rmse={r.rmse:.3g})" for r in others
        )
    return best


def refine_parametrized(
    param_expr: sympy.Expr,
    symbols: Sequence[sympy.Symbol],
    p0: Sequence[float],
    x: np.ndarray,
    y: np.ndarray,
    x_symbol: sympy.Symbol = X,
    sigma=None,
    space: str = "linear",
    max_nfev: int = 2000,
    bound: Optional[float] = None,
) -> RefineResult:
    """
    Fit a model written with named parameters, `param_expr` in `x_symbol` and
    `symbols`, starting from `p0`.

    The same least squares as refine_expression, for templates whose constants
    must keep their names and their places: SymPy rewrites Float literals as it
    builds an expression (2.0*(x - 0.5) becomes 2.0*x - 1.0, and 0.0 + x
    becomes x, losing a free constant), but never a Symbol.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    _check_space(space, y)
    symbols = list(symbols)
    if len(symbols) != len(p0):
        raise ValueError(f"{len(symbols)} parameters but {len(p0)} starting values")
    start = param_expr.xreplace({s: sympy.Float(float(v)) for s, v in zip(symbols, p0)})
    return _fit_parametrized(start, param_expr, symbols, p0, x, y, x_symbol, max_nfev, bound,
                             "template", sigma, space)


# =============================================================================
# AR processes
# =============================================================================

def ar_predict(y_centered: np.ndarray, phi: Sequence[float]) -> np.ndarray:
    """One-step-ahead prediction of an AR(p) process from lagged values."""
    p = len(phi)
    n = len(y_centered)
    pred = np.zeros(n - p)
    for lag, coef in enumerate(phi, start=1):
        pred += coef * y_centered[p - lag:n - lag]
    return pred


def ar_stationarity(phi: Sequence[float], margin: float = AR_STATIONARY_MARGIN) -> Tuple[bool, float]:
    """(is_stationary, max root modulus) for y[t] = sum phi_i y[t-i]."""
    if not len(phi):
        return True, 0.0
    roots = np.roots([1.0] + [-float(c) for c in phi])
    modulus = float(np.max(np.abs(roots))) if len(roots) else 0.0
    return bool(modulus < margin), modulus


def refine_ar(y: np.ndarray, phi_initial: Sequence[float]) -> Dict[str, object]:
    """Refit AR coefficients by ordinary least squares, keeping the predicted order."""
    y = np.asarray(y, dtype=np.float64)
    p = len(phi_initial)
    mean = float(np.mean(y))
    yc = y - mean
    n = len(yc)
    stationary, modulus = ar_stationarity(phi_initial)
    out: Dict[str, object] = {
        "coefficients": [float(c) for c in phi_initial],
        "order": p,
        "mean": mean,
        "improved": False,
        "rmse_initial": None, "rmse": None, "r2": None,
        "n_parameters": p, "n_constants": p,
        "stationary": stationary, "max_root_modulus": modulus,
        "ill_conditioned": False,
        "message": "",
    }
    if n <= p + 1:
        out["message"] = "too few samples to refit"
        return out

    target = yc[p:]
    pred0 = ar_predict(yc, phi_initial)
    rmse0 = rmse(pred0, target)
    if np.max(np.abs(yc)) <= 64 * np.finfo(float).eps * np.max(np.abs(y)):
        out.update(rmse_initial=_as_float(rmse0), rmse=_as_float(rmse0), message="the series does not vary")
        return out

    lags = np.column_stack([yc[p - lag:n - lag] for lag in range(1, p + 1)])
    phi, *_ = np.linalg.lstsq(lags, target, rcond=None)
    pred1 = ar_predict(yc, phi)
    rmse1 = rmse(pred1, target)

    out["rmse_initial"] = _as_float(rmse0)
    if np.isfinite(rmse1) and rmse1 < rmse0 * (1 - 1e-9):
        stationary, modulus = ar_stationarity(phi)
        out.update(coefficients=[float(c) for c in phi], improved=True,
                   rmse=_as_float(rmse1), r2=_as_float(r_squared(pred1, target)),
                   stationary=stationary, max_root_modulus=modulus,
                   message="coefficients refitted by least squares")
    else:
        out.update(rmse=_as_float(rmse0), r2=_as_float(r_squared(pred0, target)),
                   message="fit did not improve on predicted coefficients")
    return out


# =============================================================================
# Linear ODEs
# =============================================================================

def simulate_linear_ode(params: Dict[str, float], t: np.ndarray, y0: float, v0: float = 0.0) -> np.ndarray:
    """The solution of dx/dt = a*x or x'' + C1*x' + C2*x = 0 on the time grid t, in closed form (an
    integrator's error limit would be a bare number beside x)."""
    s = np.asarray(t, dtype=np.float64)
    s = s - s[0]
    with np.errstate(all="ignore"):
        if params["order"] == 1:
            return y0 * np.exp(params["a"] * s)
        half, C2 = params["C1"] / 2.0, params["C2"]
        push = v0 + half * y0
        inside = half * half - C2
        if inside <= 0:  # it swings: exp(-half s) (y0 cos ws + push sin ws / w)
            w = math.sqrt(-inside)
            return np.exp(-half * s) * (y0 * np.cos(w * s) + push * s * np.sinc(w * s / math.pi))
        # Two exponentials, written by the slower one and the share the other has lost of it.
        w = math.sqrt(inside)
        slow = np.exp((-C2 / (half + w) if half > 0 else w - half) * s)
        lost = -np.expm1(-2.0 * w * s)
        return slow * (y0 * (1.0 - lost / 2.0) + push * lost / (2.0 * w))


def refine_ode(
    params: Dict[str, float],
    t: np.ndarray,
    y: np.ndarray,
    max_nfev: int = 400,
    bound: Optional[float] = None,
) -> Dict[str, object]:
    """Refit ODE coefficients and initial conditions to the observed trajectory."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    order = params["order"]
    # The trajectory fit spends every parameter, initial conditions included:
    # A + B*exp(-c*t) needs three constants as a closed form but four here
    # (C1, C2, y0, v0), and model comparison must count all of them.
    n_params = 2 if order == 1 else 4
    out: Dict[str, object] = {**params, "improved": False, "rmse_initial": None,
                              "rmse": None, "r2": None, "condition_number": None,
                              "ill_conditioned": False,
                              "n_parameters": n_params, "n_constants": n_params,
                              "message": ""}
    if n < 4 or np.any(np.diff(t) <= 0):
        out["message"] = "time axis must be strictly increasing with at least 4 samples"
        return out

    y0 = float(y[0])
    v0 = float(np.gradient(y, t)[0]) if order == 2 else 0.0
    if order == 1:
        p0 = np.array([params["a"], y0])
        unpack = lambda p: ({"order": 1, "a": float(p[0])}, float(p[1]), 0.0)
    else:
        p0 = np.array([params["C1"], params["C2"], y0, v0])
        unpack = lambda p: ({"order": 2, "C1": float(p[0]), "C2": float(p[1])}, float(p[2]), float(p[3]))

    def predict(p: np.ndarray) -> np.ndarray:
        prm, y_init, v_init = unpack(p)
        try:
            return _real(simulate_linear_ode(prm, t, y_init, v_init), n)
        except Exception:
            return np.full(n, np.nan)

    pred0 = predict(p0)
    rmse0 = rmse(pred0, y)
    out["rmse_initial"] = _as_float(rmse0)
    out["initial_conditions"] = {"y0": y0, "v0": v0} if order == 2 else {"y0": y0}

    p_start = p0
    if bound is not None:
        p_start = np.clip(p0, -bound * (1 - 1e-9), bound * (1 - 1e-9))
    # The constants' own sizes, for one that starts at zero: a rate is one over the time there is.
    rate, height = 1.0 / float(t[-1] - t[0]), float(np.max(np.abs(y))) or 1.0
    sizes = [rate, height] if order == 1 else [rate, rate ** 2, height, height * rate]
    try:
        sol = minimise(lambda p: predict(p) - y, p_start, size=data_size(y, np.ones(n)), max_nfev=max_nfev,
                       bound=bound, sizes=sizes)
    except Exception as exc:
        out.update(rmse=_as_float(rmse0), r2=_as_float(r_squared(pred0, y)),
                   message=f"optimiser failed: {exc}")
        return out

    pred1 = predict(sol.params)
    rmse1 = rmse(pred1, y)
    if np.isfinite(rmse1) and rmse1 < rmse0 * (1 - 1e-9):
        prm, y_init, v_init = unpack(sol.params)
        cond = condition_number(sol.slopes)
        out.update(prm, improved=True, rmse=_as_float(rmse1), r2=_as_float(r_squared(pred1, y)),
                   condition_number=_as_float(cond),
                   ill_conditioned=bool((not math.isnan(cond) and cond > TOLD_APART) or not sol.converged),
                   message="coefficients refitted against simulated trajectory"
                   + ("" if sol.converged else f"; {sol.message}"))
        out["initial_conditions"] = {"y0": y_init, "v0": v_init} if order == 2 else {"y0": y_init}
    else:
        out.update(rmse=_as_float(rmse0), r2=_as_float(r_squared(pred0, y)),
                   message="fit did not improve on predicted coefficients")
    return out
