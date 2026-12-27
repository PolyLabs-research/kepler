"""
fitting.py - The public fit and predict calls: a law's constants with error bars,
and predictions with an uncertainty band.

    fit(skeleton, x, y, sigma=None, space="linear") -> Fit
    predict(fit, x, level=0.95) -> (y, low, high)

`skeleton` is a law from the library (kepler.laws, by name or Law), or an
equation whose Float literals are the constants to fit, Kepler's usual
convention ('2.0*x**0.5 + 1.0'; integer literals such as the 2 in x**2 are
structure and stay fixed). A Float literal that is zero is refused: SymPy would
drop it (0.0 + x is x) and with it a free constant.

The fit is kepler.solve's least squares, which works in the data's own units and judges what it
found without any: `ill_conditioned` says that it is not a minimum, that the data cannot tell the
constants apart, that they do not reach one of them, or (a law of one variable, from its own start)
that large terms cancel. Standard errors come from the law's slopes at the solution, as scipy's
curve_fit computes them: cov = s^2 (J^T J)^-1 with J the Jacobian of the weighted residuals and
s^2 = RSS / (n - k), the reduced chi-square, unless absolute_sigma=True says the sigmas are absolute
(then s^2 = 1). With inflate=True as well, s^2 = max(1, RSS / (n - k)): scatter beyond the stated
errors widens the error bars (the Birge ratio), scatter within them never narrows them. That suits
sigmas that are real error estimates on few points, where the reduced chi-square itself is noisy
(with 5 degrees of freedom it falls below 0.2 one time in 30). `Fit.error_scale` is the s^2 used.

Model comparison uses -2 ln L up to a constant shared by every law fitted to the same data
(`Fit.neg2loglik`): with absolute sigmas the errors are known and it is the chi-square; otherwise
the error size is unknown and it is n ln(RSS / n). `bic` adds k ln n and `aicc` the small-sample
AIC penalty 2k + 2k(k+1)/(n-k-1). kepler.rank refuses to compare fits whose -2 ln L have
different bases.

The band from predict() is the uncertainty of the fitted curve itself, from
the constants' covariance (the delta method), with a Student-t quantile on
n - k degrees of freedom. It is not a prediction interval for one new
measurement: a caller comparing it with a held-out measurement adds that
measurement's own uncertainty.

With space="log" the fit minimises residuals of log y; its band is computed on
log f and exponentiated, so it is asymmetric and always positive.

Other likelihoods. likelihood="binomial" (y successes out of `trials`), "poisson" (y counts
over `exposure`) and "censored" (y times, log-normal about the law's median, where `censored`
marks a lower bound) fit by maximum likelihood (kepler.mle) instead of least squares. Their
-2 ln L is exact, so their BIC needs no error estimate; `rss` is the deviance (2 ln L of a
model with a free value per row, minus the law's), a chi-square-like lack of fit on n - k
degrees of freedom; a binomial BIC counts every trial. Bands are built on the logit scale for
a probability and the log scale for a rate or a time.

Several variables. `x` may be a dict of arrays, one per variable of the law ("rho" and "L" for
kepler.laws' fss_logistic), and predict() then takes a dict too. A skeleton string in several
variables names them as in the dict; its Float literals are the constants.
"""
from __future__ import annotations

import dataclasses
import functools
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import sympy
from scipy import stats
from sympy.parsing.sympy_parser import parse_expr

from kepler.expression import X, expression_to_string
from kepler.laws import LAWS, Law
from kepler.likelihoods import Binomial, Likelihood, make
from kepler.mle import Model, maximise
from kepler.refine import (
    Inside,
    cancels,
    fitted_expression,
    gradient_fn,
    parametrize,
    r_squared,
)
from kepler.solve import (REACH, TOLD_APART, condition_number, data_size, least_sum, lengths, limits, minimise,
                          on_scale, out_of_reach, settled, spread)

SECOND_TRY = 200  # evaluations that a fit which would be refused gets from each other start
WIDE = 3.0  # an error of more than this on the log (logit) scale is told on the rate's own

Skeleton = Union[str, sympy.Expr, Law]
XData = Union[Sequence[float], np.ndarray, Mapping[str, Sequence[float]]]


@dataclass(eq=False)
class Fit:
    """A fitted law: its constants with standard errors and covariance, and fit statistics.

    `rmse` and `r2` are unweighted, in linear space, for people. `rss`, `r2_fit` and `bic`
    are in the fit space (weighted residuals, linear or log): what least squares minimised
    and what ranking compares. Fits to runs whose scatter varies are the exception: their `rss` and
    `bic` are taken at other constants than `params` ("Scatter that follows the mean" in
    kepler.runs)."""

    name: str
    formula: str
    expression: sympy.Expr
    param_names: Tuple[str, ...]
    params: Tuple[float, ...]
    stderr: Tuple[float, ...]
    covariance: np.ndarray
    n: int
    rmse: float
    r2: float
    rss: float
    r2_fit: float
    bic: float
    space: str
    weighted: bool
    absolute_sigma: bool
    ill_conditioned: bool
    success: bool
    message: str
    param_expression: sympy.Expr = field(repr=False)
    param_symbols: Tuple[sympy.Symbol, ...] = field(repr=False)
    error_scale: float = float("nan")  # the s^2 the covariance was scaled by
    inflate: bool = False
    # -2 ln L up to a constant shared by every law fitted to the same data, the sample size its
    # BIC penalty counts, and the small-sample AIC.
    neg2loglik: float = float("nan")
    n_obs: int = 0
    aicc: float = float("nan")
    likelihood: str = "gaussian"
    variables: Tuple[str, ...] = ("x",)
    # The scale prediction bands are built on (identity, log or logit), and the likelihood's
    # own fitted constants (a log-normal's log spread), which BIC counts with the law's.
    link: str = "identity"
    nuisance: Dict[str, float] = field(default_factory=dict)
    nuisance_stderr: Dict[str, float] = field(default_factory=dict)
    # Set by kepler.runs.fit_runs: the variance of one run on the fit scale (or of one setting's
    # mean, when noise_unit is "setting"), and the degrees of freedom behind it. predict() uses
    # a Student-t quantile on error_dof when it is set; None keeps the rule for plain fits.
    noise_variance: Optional[float] = None
    error_dof: Optional[float] = None
    noise_unit: Optional[str] = None
    # Set by fit_runs on robust runs: the shared Huber scale held-out runs must be summarised with.
    robust_scale: Optional[float] = None
    # Set by fit_tally when it estimated a dispersion: each informative setting's runs, trials
    # (exposure) per run and pooled proportion, from which the dispersion's own sampling
    # distribution is simulated in held-out tests.
    dispersion_design: Optional[Dict[str, Any]] = None
    # Where the middle of the data was, for a law with a power, an exponential or a polynomial of x
    # in it (kepler.refine.Inside): intervals() goes by it.
    middles: Tuple[float, ...] = ()
    # R, with the covariance R R^T: a curve's error worked out from it keeps the digits that the
    # covariance loses (a straight line over an hour of Unix seconds). Used while the two agree.
    spread: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def n_constants(self) -> int:
        return len(self.params)

    @property
    def n_fitted(self) -> int:
        """Every constant the fit estimated, the likelihood's nuisance constants included."""
        return len(self.params) + len(self.nuisance)

    @property
    def dof(self) -> int:
        return self.n - self.n_constants

    @property
    def equation(self) -> str:
        """The law with its constants, in six digits, or as many as it takes for the rounding not to
        move the curve by a hundredth of its error (far from x = 1 an exponent's sixth digit does)."""
        return expression_to_string(self.expression, _digits(self.params, self.covariance))

    def value(self, name: str) -> float:
        return self.params[self.param_names.index(name)]

    def error(self, name: str) -> float:
        return self.stderr[self.param_names.index(name)]

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready summary (non-finite numbers become None)."""
        return _jsonable({
            "name": self.name,
            "formula": self.formula,
            "equation": self.equation,
            "params": dict(zip(self.param_names, self.params)),
            "stderr": dict(zip(self.param_names, self.stderr)),
            "covariance": self.covariance.tolist(),
            "n": self.n,
            "n_constants": self.n_constants,
            "rmse": self.rmse,
            "r2": self.r2,
            "rss": self.rss,
            "r2_fit": self.r2_fit,
            "bic": self.bic,
            "space": self.space,
            "weighted": self.weighted,
            "absolute_sigma": self.absolute_sigma,
            "error_scale": self.error_scale,
            "inflate": self.inflate,
            "neg2loglik": self.neg2loglik,
            "n_obs": self.n_obs,
            "aicc": self.aicc,
            "likelihood": self.likelihood,
            "variables": list(self.variables),
            "link": self.link,
            "nuisance": self.nuisance,
            "nuisance_stderr": self.nuisance_stderr,
            "noise_variance": self.noise_variance,
            "error_dof": self.error_dof,
            "noise_unit": self.noise_unit,
            "robust_scale": self.robust_scale,
            "dispersion_design": self.dispersion_design,
            "ill_conditioned": self.ill_conditioned,
            "success": self.success,
            "message": self.message,
        })


def _digits(params: Sequence[float], covariance: np.ndarray) -> int:
    """Digits enough for each constant to be off by a hundredth of what the data allow it while the
    others stay where they are: 6 to 12."""
    cov = np.asarray(covariance, dtype=np.float64)
    size = np.sqrt(np.maximum(np.diag(cov), 0.0)) if cov.size else np.zeros(0)
    if not len(size) or not np.all(np.isfinite(cov)) or not np.all(size > 0):
        return 6
    alone = size / np.sqrt(np.maximum(np.diag(np.linalg.pinv(cov / size / size[:, None])), 1.0))
    with np.errstate(all="ignore"):
        wanted = np.log10(50.0 * np.abs(np.asarray(params, dtype=np.float64)) / alone) + 1.0
    return int(np.clip(np.ceil(np.max(np.where(np.isfinite(wanted), wanted, 6.0))), 6, 12))


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


# =============================================================================
# Skeletons
# =============================================================================

def _variable_symbols(variables: Sequence[str], x_symbol: sympy.Symbol = X) -> Tuple[sympy.Symbol, ...]:
    return tuple(x_symbol if v == "x" else sympy.Symbol(v) for v in variables)


def parse_skeleton(skeleton: Union[str, sympy.Expr], x_symbol: sympy.Symbol = X,
                   variables: Sequence[str] = ("x",)) -> sympy.Expr:
    """An equation with Float-literal constants as a SymPy expression in its `variables` (x
    unless named). Raises ValueError for other free symbols and for a zero Float literal,
    which SymPy would silently drop."""
    symbols = _variable_symbols(variables, x_symbol)
    local = {v: s for v, s in zip(variables, symbols)}
    if isinstance(skeleton, sympy.Expr):
        expr = skeleton
        raw = skeleton
    else:
        text = str(skeleton)
        try:
            raw = parse_expr(text, local_dict=dict(local), evaluate=False)
            expr = sympy.sympify(text, locals=dict(local))
        except Exception as exc:
            raise ValueError(f"cannot parse skeleton {text!r}: {exc}") from None
    extra = expr.free_symbols - set(symbols)
    if extra:
        names = ", ".join(sorted(str(s) for s in extra))
        allowed = " and ".join(variables)
        raise ValueError(f"skeleton has symbols other than {allowed} ({names}); write constants as numbers, "
                         "e.g. 1.0")
    if any(float(f) == 0.0 for f in raw.atoms(sympy.Float)):
        raise ValueError("skeleton has a zero constant; SymPy drops it (0.0 + x becomes x), so start it "
                         "at a non-zero value")
    if not expr.atoms(sympy.Float):
        raise ValueError("skeleton has no Float constants to fit (integers such as the 2 in x**2 are structure)")
    return expr


def _resolve_law(skeleton: Skeleton) -> Optional[Law]:
    if isinstance(skeleton, Law):
        return skeleton
    if isinstance(skeleton, str) and skeleton in LAWS:
        return LAWS[skeleton]
    return None


# =============================================================================
# Fit
# =============================================================================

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


def _influence(g: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """How far each constant of a weighted least-squares fit moves for an error in each row (a row
    each, a column per constant): W G (G^T W G)^-1, G the law's gradient in its constants. It is
    worked out from the rows and not from G^T W G, with G's columns brought to one size: with
    constants of very different sizes, an amplitude of 1e-8 beside an exponent, that inverse
    drops the smaller direction, and the exponent's error with it."""
    root = np.sqrt(weight)[:, None]
    size = lengths(root * g)
    size = np.where(np.isfinite(size) & (size > 0), size, 1.0)
    return np.linalg.pinv(root * (g / size)).T * root / size


def information(neg2loglik: float, n: int, k: int) -> Tuple[float, float]:
    """(BIC, AICc) from -2 ln L, the sample size and the number of fitted constants."""
    bic = float(neg2loglik + k * math.log(max(n, 2)))
    aicc = float(neg2loglik + 2 * k + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else math.inf))
    return bic, aicc


def _failed(name: str, formula: str, n: int, space: str, weighted: bool, absolute_sigma: bool,
            message: str, param_expr: Optional[sympy.Expr] = None,
            symbols: Sequence[sympy.Symbol] = (), p0: Sequence[float] = (),
            likelihood: str = "gaussian", variables: Tuple[str, ...] = ("x",), link: str = "identity") -> Fit:
    k = len(symbols)
    expr = _with_values(param_expr, symbols, p0) if param_expr is not None else sympy.nan
    nan = float("nan")
    return Fit(name=name, formula=formula, expression=expr, param_names=tuple(str(s) for s in symbols),
               params=tuple(float(v) for v in p0), stderr=tuple([math.inf] * k),
               covariance=np.full((k, k), np.inf), n=n, rmse=nan, r2=nan, rss=nan, r2_fit=nan, bic=nan,
               space=space, weighted=weighted, absolute_sigma=absolute_sigma, ill_conditioned=False,
               success=False, message=message,
               param_expression=param_expr if param_expr is not None else sympy.nan,
               param_symbols=tuple(symbols), n_obs=n, likelihood=likelihood, variables=variables, link=link)


def _columns(x: XData, variables: Sequence[str], n: int) -> List[np.ndarray]:
    """One float array of n values per variable, from an array (a law in x alone) or a dict."""
    if isinstance(x, Mapping):
        missing = [v for v in variables if v not in x]
        if missing:
            raise ValueError(f"x lacks {', '.join(missing)} (the law's variables are {', '.join(variables)})")
        cols = [np.asarray(x[v], dtype=np.float64).ravel() for v in variables]
    else:
        if tuple(variables) != ("x",):
            raise ValueError(f"this law's variables are {', '.join(variables)}: pass x as a dict of arrays")
        cols = [np.asarray(x, dtype=np.float64).ravel()]
    for v, c in zip(variables, cols):
        if len(c) != n:
            label = "x" if tuple(variables) == ("x",) else f"x[{v!r}]"
            raise ValueError(f"{label} has {len(c)} values but y has {n}")
        if not np.all(np.isfinite(c)):
            raise ValueError("x and y must be finite")
    return cols


def _template(skeleton: Skeleton, law: Optional[Law], variables: Tuple[str, ...], cols: List[np.ndarray],
              y_guess: np.ndarray, p0: Optional[Sequence[float]]):
    """(name, formula, parametrised expression, its constants, the starts to choose from, domain
    problem)."""
    if law is not None:
        param_expr, symbols = law.parametrized(X)
        xdata = cols[0] if variables == ("x",) else dict(zip(variables, cols))
        starts = law.starts(xdata, y_guess) if p0 is None else [[float(v) for v in p0]]
        name, formula, problem = law.name, law.formula, law.domain_problem(xdata)
    else:
        expr = parse_skeleton(skeleton, variables=variables)
        param_expr, symbols, values = parametrize(expr)
        starts = [values if p0 is None else [float(v) for v in p0]]
        name, formula, problem = str(skeleton), str(param_expr), None
    if len(starts[0]) != len(symbols):
        raise ValueError(f"p0 has {len(starts[0])} values but {name} has {len(symbols)} constants")
    return name, formula, param_expr, list(symbols), starts, problem


def _with_values(param_expr: sympy.Expr, symbols: Sequence[sympy.Symbol], params: Sequence[float]) -> sympy.Expr:
    return param_expr.xreplace({s: sympy.Float(v) for s, v in zip(symbols, params)})


def fit(
    skeleton: Skeleton,
    x: XData,
    y: Sequence[float],
    sigma: Optional[Union[float, Sequence[float]]] = None,
    space: str = "linear",
    *,
    likelihood: str = "gaussian",
    trials: Optional[Union[float, Sequence[float]]] = None,
    exposure: Optional[Union[float, Sequence[float]]] = None,
    censored: Optional[Sequence[bool]] = None,
    sigma_x: Optional[Union[float, Sequence[float]]] = None,
    absolute_sigma: bool = False,
    inflate: bool = False,
    p0: Optional[Sequence[float]] = None,
    max_nfev: int = 2000,
) -> Fit:
    """
    Fit a law's constants to (x, y), with standard errors.

    Args:
        skeleton: a law name ('power'), a kepler.laws.Law, or an equation whose Float
            literals are the constants to fit ('27.0*x**0.35').
        x: the setting at each row, or a dict of arrays for a law of several variables.
        sigma: the uncertainty of each y (or one for all). Residuals are divided by it, so a
            point measured with more seeds counts for more. Gaussian fits only.
        space: "linear", or "log" to fit log f(x) to log y (every y must be > 0).
        likelihood: "gaussian" (least squares), "binomial" (y successes out of `trials`),
            "poisson" (y counts over `exposure`, default 1) or "censored" (y times, log-normal
            about the law; `censored` marks the rows where y is only a lower bound).
        sigma_x: the uncertainty of each x (or one for all), for a law of one variable with
            sigma given too. Each residual is then divided by sqrt(sigma^2 + (f'(x) sigma_x)^2),
            the law's own slope at x carrying the x error into y (the effective variance), with
            the slope taken at the constants being fitted, not frozen: for a straight line that
            is the maximum-likelihood fit with errors in both (what orthogonal distance
            regression solves), for a curved law its first-order form.
        absolute_sigma: treat sigma as absolute rather than relative (covariance not scaled
            by the reduced chi-square).
        inflate: with absolute_sigma, scale the covariance up by the reduced chi-square when it
            exceeds 1 (see the module docstring); for a binomial or Poisson fit, by the
            deviance per degree of freedom (a quasi-likelihood).
        p0: starting constants, instead of the law's own guess or the skeleton's literals. Where they
            lead nowhere, some others beside them are tried as well.

    A law whose domain excludes the data (log x at x <= 0) gives a Fit with success=False
    and the reason in `message`, so it can be ranked as ineligible. Malformed input (lengths
    differ, non-finite values, a zero constant in a skeleton, an unknown space) raises
    ValueError.
    """
    law = _resolve_law(skeleton)
    if law is not None:
        variables = law.variables
    elif isinstance(x, Mapping):
        variables = tuple(str(v) for v in x)
    else:
        variables = ("x",)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(y_arr)
    if n == 0:
        raise ValueError("no data to fit")
    cols = _columns(x, variables, n)
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("x and y must be finite")

    if likelihood != "gaussian":
        if sigma is not None:
            raise ValueError(f"sigma is for a Gaussian fit; a {likelihood} likelihood brings its own errors")
        if space != "linear":
            raise ValueError(f"space is for a Gaussian fit (a {likelihood} fit has its own scale)")
        lik = make(likelihood, y_arr, trials=trials, exposure=exposure, censored=censored)
        return _fit_likelihood(skeleton, law, variables, cols, lik, p0, inflate, max_nfev)
    if trials is not None or exposure is not None or censored is not None:
        raise ValueError("trials, exposure and censored need a binomial, poisson or censored likelihood")

    _check_space(space, y_arr)
    weights = _point_weights(sigma, y_arr, space)  # validates sigma
    weighted = sigma is not None
    if sigma_x is not None:
        if variables != ("x",):
            raise ValueError("sigma_x is for a law of one variable")
        if sigma is None:
            raise ValueError("sigma_x needs sigma too: the effective variance adds the two")
        first = fit(skeleton, cols[0], y_arr, sigma=sigma, space=space, absolute_sigma=absolute_sigma,
                    inflate=inflate, p0=p0, max_nfev=max_nfev)
        if not first.success:
            return first
        params, ill, message, eff = _effective_least_squares(
            first.param_expression, first.param_symbols, cols[0], y_arr, sigma, sigma_x, space,
            first.params, max_nfev)
        expression = _with_values(first.param_expression, first.param_symbols, params)
        return _gaussian_summary(first.name, first.formula, expression, first.param_expression,
                                 list(first.param_symbols), params, variables, cols, y_arr, 1.0 / eff,
                                 space, True, absolute_sigma, inflate, ill or first.ill_conditioned,
                                 message)
    name, formula, param_expr, symbols, starts, problem = _template(skeleton, law, variables, cols, y_arr, p0)
    if problem:
        return _failed(name, formula, n, space, weighted, absolute_sigma, problem, param_expr, symbols, starts[0],
                       variables=variables)

    params, ill, message = _least_squares(param_expr, symbols, variables, cols, y_arr, weights, space, starts,
                                          max_nfev, given=law is None or p0 is not None)
    expression = _with_values(param_expr, symbols, params)
    if variables == ("x",) and p0 is None:
        # A law of one variable, from its own start: written for people, and looked at for large
        # terms that cancel (kepler.refine).
        try:
            expression = fitted_expression(param_expr, symbols, params)
        except Exception:  # constants SymPy cannot put in place: the law as it stands
            pass
        ill = ill or cancels(param_expr, symbols, params, cols[0], y_arr)

    return _gaussian_summary(name, formula, expression, param_expr, symbols, params, variables, cols, y_arr,
                             weights, space, weighted, absolute_sigma, inflate, ill, message)


def _effective_parts(law: Inside, x, y, sigma_y, sigma_x, space):
    """(the law on the fit scale, the effective error on the fit scale) as functions of the inner
    constants: sqrt(sigma_y^2 + (f'(x) sigma_x)^2), relative in log space."""
    sy = np.broadcast_to(np.asarray(sigma_y, dtype=np.float64), x.shape).astype(np.float64)
    sx = np.broadcast_to(np.asarray(sigma_x, dtype=np.float64), x.shape).astype(np.float64)
    if not (np.all(np.isfinite(sx)) and np.all(sx >= 0)):
        raise ValueError("sigma_x must be finite and not negative for every point")

    def parts(p):
        with np.errstate(all="ignore"):
            f = law.value_at([x], p)
            across = np.where(sx > 0, law.along([x], p) * sx, 0.0)
            if space == "log":
                return np.log(f), np.hypot(sy / y, across / f)
            return f, np.hypot(sy, across)

    return parts


def _effective_least_squares(param_expr, symbols, x, y, sigma_y, sigma_x, space, start, max_nfev):
    """The effective-variance fit (fit's sigma_x): (constants, not converged, message, effective
    errors on the fit scale at the solution). The errors change with the constants, so the slopes of
    the residuals are taken by differences."""
    law = Inside(param_expr, symbols, _variable_symbols(("x",)), [x])
    parts = _effective_parts(law, x, y, sigma_y, sigma_x, space)
    target = np.log(y) if space == "log" else y
    _, e0 = parts(law.inner(start))

    def residuals(p):
        m, e = parts(p)
        return (m - target) / e

    note = "effective variance with errors in x"
    try:
        sol = minimise(residuals, law.inner(start), size=data_size(target, 1.0 / e0), max_nfev=max_nfev)
    except Exception as exc:
        return [float(v) for v in start], True, f"{note}; optimiser failed: {exc}", e0
    return ([float(v) for v in law.outer(sol.params)], not sol.converged, f"{note}; {sol.message}",
            parts(sol.params)[1])


def effective_sigma(fit_result: "Fit", x, sigma, sigma_x) -> np.ndarray:
    """Each point's error on the fit scale with errors in x carried through the fitted law:
    sqrt(sigma^2 + (f'(x) sigma_x)^2), relative in log space. For held-out points: their
    variances (this squared) go to kepler.heldout_statistic."""
    if tuple(fit_result.variables) != ("x",):
        raise ValueError("effective_sigma is for a law of one variable")
    xs = np.atleast_1d(np.asarray(x, dtype=np.float64))
    law = Inside(fit_result.param_expression, fit_result.param_symbols, _variable_symbols(("x",)), [xs])
    inner = law.inner(fit_result.params)
    parts = _effective_parts(law, xs, law.value(inner), sigma, sigma_x, fit_result.space)
    return parts(inner)[1]


def _other_literals(param_expr, symbols, variables, cols, y, weights, space, start, amiss) -> List[List[float]]:
    """Further starts for an equation whose own literals led nowhere (`amiss`: the measure the fit goes
    by): the one or two constants that it is not linear in at those literals, times a factor of
    either sign, and the rest by least squares. The three best."""
    linear: List[sympy.Symbol] = []
    for s in symbols:
        if not sympy.diff(param_expr, s).free_symbols & {s, *linear}:
            linear.append(s)
    at, bent = [[i for i, s in enumerate(symbols) if (s in linear) == kind] for kind in (True, False)]
    if not at or not 1 <= len(bent) <= 2:
        return []
    value, grad = gradient_fn(param_expr, symbols, _variable_symbols(variables))
    # (in log space every y counts by its own size)
    count = weights / np.abs(y) if space == "log" else weights
    found = []
    for factors in itertools.product([f * sign for f in _FACTORS for sign in (1.0, -1.0)], repeat=len(bent)):
        p = np.array(start, dtype=np.float64)
        p[bent] *= factors
        p[at] = 0.0
        with np.errstate(all="ignore"):
            columns = grad(cols, p)[:, at] * count[:, None]
            rest = (y - value(cols, p)) * count
            size = lengths(columns)
            if not (np.all(np.isfinite(columns)) and np.all(np.isfinite(rest)) and np.all(size > 0)):
                continue
            p[at] = np.linalg.lstsq(columns / size, rest, rcond=None)[0] / size
            found.append((float(amiss(p)), len(found), p.tolist()))
    return [p for total, _, p in sorted(found)[:3] if math.isfinite(total)]


_FACTORS = (1.0, 0.1, 10.0, 0.01, 100.0, 0.3, 3.0, 0.03, 30.0)


def _off_the_plateau(residuals, params: np.ndarray, size: float) -> Optional[np.ndarray]:
    """The constants with one of them taken up or down, by a factor of three as often as it takes, to
    where the sum of squares is least, or None where it is less nowhere. A step a thousand times too
    sharp for the data moves nothing when it is made a little less sharp, and is taken for a law at its
    limit; from a true limit no way back leads down."""
    def amiss(p):
        with np.errstate(all="ignore"):
            total = float(np.sum((residuals(p) / size) ** 2))
        return total if math.isfinite(total) else math.inf

    least, best = amiss(params) * (1.0 - 1e-6), None
    for j in range(len(params)):
        for factor in _LADDER:
            there = params.copy()
            there[j] *= factor
            total = amiss(there)
            if total < least:
                least, best = total, there
    return best


_LADDER = tuple(3.0 ** n for n in range(-30, 31) if n)


def _least_squares(param_expr, symbols, variables, cols, y, weights, space, starts, max_nfev, given=False):
    """Weighted least squares for any number of variables: (constants, not converged, message). Every
    one of `starts` is followed for a while (SECOND_TRY evaluations; most fits are done long before)
    and the best taken to its end: how near a start lies does not say what it leads to. Where that
    would be refused, or is a law at its limit, the law is also tried written about the plain middle of
    the data, and as the caller wrote it; from where one constant alone, taken up or down, does better;
    and where the start was not the law's own guess but `given`, by an equation's numbers or by the
    caller, from others beside it. Two decays that end with one rate, and a relaxation that ran off to
    a straight line, are mostly found so."""
    plain = Inside(param_expr, symbols, _variable_symbols(variables), cols)
    target = np.log(y) if space == "log" else y
    size = data_size(target, weights)

    def scaled(law):
        return on_scale(law.value, law.slopes, target, weights, space)

    def amiss(p):
        return np.sum((scaled(plain)[0](plain.inner(p)) / size) ** 2)

    def attempt(law, start, most):
        """(what is left; 2 where it settled and its constants are told apart, 1 where the law is at its
        limit, which may be a plateau that a poor start led to, and 0 otherwise; constants, Solution, law)"""
        residuals, slopes = scaled(law)
        sol = minimise(residuals, law.inner(start), slopes, size=size, max_nfev=most)
        total = float(np.sum((residuals(sol.params) / size) ** 2))
        apart = sol.converged and condition_number(sol.slopes) <= TOLD_APART
        grade = 0 if not apart else 1 if sol.at_limit else 2
        return total if math.isfinite(total) else math.inf, grade, law.outer(sol.params), sol, law

    def follow(ways, best=None):
        for law, start in ways:
            law = law or plain.where_seen(start, lambda law: scaled(law)[1])
            try:
                one = attempt(law, start, min(max_nfev, SECOND_TRY))
            except Exception:  # scipy raises on a start that is not finite
                continue
            if best is None or one[0] < best[0] * (1.0 - 1e-6) or (
                    one[1] > best[1] and one[0] <= best[0] * (1.0 + 1e-6)):
                best = one
        return best

    def to_its_end(best):
        # A law that was cut off may look as if it were at its limit and be on its way still: two decays
        # whose rates have met, before they part again.
        on_its_way = best[3].at_limit or not best[3].converged
        if not on_its_way or best[3].evaluations < SECOND_TRY or max_nfev <= SECOND_TRY:
            return best
        one = attempt(best[4], best[2], max_nfev - SECOND_TRY)
        return one if one[0] <= best[0] else best

    best = follow((None, p) for p in starts)
    if best is None:
        return [float(v) for v in starts[0]], True, "the law is not finite at its starting constants"
    if best[1] < 2 and plain.shifts:
        best = follow([(way, p) for p in starts for way in (plain, plain.as_it_stands())], best)
    best = to_its_end(best)
    for _ in symbols:  # (each may be out of sight)
        back = _off_the_plateau(scaled(best[4])[0], best[3].params, size) if best[1] < 2 else None
        if back is None:
            break
        best = to_its_end(follow([(best[4], best[4].outer(back))], best))
    if best[1] < 2 and given:
        others = _other_literals(param_expr, symbols, variables, cols, y, weights, space, starts[0], amiss)
        further = follow([(None, p) for p in others], best)
        best = best if further is best else to_its_end(further)
    return [float(v) for v in best[2]], not best[3].converged, best[3].message


OPEN = "constants not identifiable from these data"
UNHELD = ("a constant is too large or too small to be held with its error where x is counted from: give x in "
          "another unit, or from nearer the data")


def _needed(target: np.ndarray, weights: np.ndarray, rss: float, k: int, known: bool, none: float) -> bool:
    """Whether a law of k constants is worth its constants beside one value for all rows, by six BIC
    points. A constant at its limit is only spoken of then: at the end of every law there is one that
    does not vary."""
    w2 = weights ** 2
    apart = float(np.sum(w2 * (target - np.sum(w2 * target) / np.sum(w2)) ** 2))
    n = len(target)
    gain = apart - rss if known else n * math.log(max(apart, none) / max(rss, none))
    return gain > (k - 1) * math.log(max(n, 2)) + 6.0


def _shapeless(slopes, inner: np.ndarray, errors: np.ndarray) -> bool:
    """Whether some constant is only there through a term that may as well be nothing: with every
    constant that is within its error of 0 put at 0, the law no longer moves with it."""
    there = np.where(np.abs(inner) <= 3.0 * errors, 0.0, inner)
    with np.errstate(all="ignore"):
        here, then = lengths(slopes(inner)), lengths(slopes(there))
    return bool(np.any(np.isfinite(then) & (then <= 1e-9 * here) & (here > 0)))


_ON_THE_WAY = (0.1, 0.25, 0.5, 0.75, 0.9)


def _between(x: np.ndarray, curve: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Places between the settings: across each gap; closer and closer to both its ends, for a decay
    may be over a millionth of the way to the second setting; and where `curve` is a tenth, a quarter,
    a half of the way from what it is at one setting to what it is at the next, for a step may be
    sharper than any grid is fine."""
    xs = np.unique(x)
    near, gap = 10.0 ** -np.arange(1.0, 10.0), np.diff(xs)[:, None]
    grid = [(xs[:-1, None] + gap * np.concatenate([near, np.linspace(0.2, 0.8, 7)])).ravel(),
            (xs[1:, None] - gap * near).ravel()]
    low, high = (np.repeat(ends, len(_ON_THE_WAY)) for ends in (xs[:-1], xs[1:]))
    with np.errstate(all="ignore"):
        first = curve(low)
        aim = first + (curve(high) - first) * np.tile(_ON_THE_WAY, len(xs) - 1)
        for _ in range(60):
            middle = low + (high - low) / 2
            before = (curve(middle) - aim) * (first - aim) > 0
            low, high = np.where(before, middle, low), np.where(before, high, middle)
    return np.concatenate([*grid, low, high])


def _in_the_gaps(law: Inside, cols: Sequence[np.ndarray], space: str, weight: float):
    """What `_judged` looks between the settings with: from the fitted (inner) constants to the law's
    slopes there as a function of the constants, on the scale of the fit, each place weighing `weight`.
    None for a law of several variables, or with a single setting."""
    if len(cols) != 1 or len(np.unique(cols[0])) < 2:
        return None

    def at(places, weight):
        return on_scale(lambda p: law.value_at([places], p), lambda p: law.slopes_at([places], p), 0.0,
                        np.full(len(places), weight), space)

    def look(inner):
        slopes = at(_between(cols[0], lambda places: at(places, 1.0)[0](inner)), weight)[1]

        def finite(p):  # (a place where the slope is not a number says nothing)
            out = slopes(p)
            return np.where(np.isfinite(out), out, 0.0)

        return finite

    return look


def _judged(slopes, inner, s2: float, needed: bool, between=None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """What the data say of a law's constants `inner`, from its slopes there (a function of the
    constants, in units of one row's error over the root of s2): (R, with their covariance R R^T;
    which of them the data only bound, the law being at its limit in them: kepler.solve), or None
    where they cannot be told apart. A limit is spoken of where the law is `needed`, and where it
    does something `between` the settings (`_in_the_gaps`): a step has to lie somewhere, but the fall
    of a window that has not begun by the last setting is no part of what was seen."""
    k, here, error = len(inner), slopes(inner), math.sqrt(s2)
    root = spread(here, s2)
    if root is not None and not out_of_reach(slopes, inner, lengths(root.T)):
        return root, np.zeros(k, dtype=bool)
    if not needed or between is None or not np.all(np.isfinite(here)):
        return None

    def far(known):
        errors = lengths(known.T)
        return out_of_reach(slopes, inner, np.where(errors > 0, errors, np.inf))

    known, lost = limits(slopes, inner, here, error, far)
    if not known.shape[1] or not lost.shape[1]:
        return None
    look = between(inner)
    there = look(inner)
    if any(settled(look, inner, there, d, error) for d in lost.T):
        return None
    with np.errstate(all="ignore"):
        wide = np.minimum(error / lengths(here @ lost), REACH / np.max(np.abs(lost) / np.abs(inner)[:, None], axis=0))
        root = np.column_stack([known, lost * wide])
        return root, lengths((lost * wide).T) > np.abs(inner)


def _only_bound(symbols, limit) -> str:
    names = [str(s) for s, at_limit in zip(symbols, limit) if at_limit]
    return f"the data only bound {', '.join(names)}: the curve is at its limit there" if names else ""


def _errors(param_expr, symbols, variables, cols, params, target, weights, space, s2, needed=False, flat=False):
    """(the constants' covariance for a variance s2 of the weighted residuals; "" or why it cannot be
    given (OPEN, UNHELD); the middles it was worked out about; R, with the covariance R R^T; a word on
    constants that the data only bound): judged (_judged) and worked out with the law written about
    where its amplitudes are seen (kepler.refine.Inside), so that neither hangs on the unit of x, and
    turned back. `flat`: the data do not vary, and what they say of the shape of a term is nothing."""
    law, k = Inside(param_expr, symbols, _variable_symbols(variables), cols), len(symbols)
    law = law.where_seen(params, lambda law: on_scale(law.value, law.slopes, target, weights, space)[1])
    slopes, inner = on_scale(law.value, law.slopes, target, weights, space)[1], law.inner(params)
    told = _judged(slopes, inner, s2, needed, _in_the_gaps(law, cols, space, float(np.median(weights))))
    if told is None or (flat and _shapeless(slopes, inner, lengths(told[0].T))):
        return np.full((k, k), np.inf), OPEN, law.shifts, None, ""
    with np.errstate(all="ignore"):
        root = law.turn(params) @ told[0]
        out = root @ root.T
    if not np.all(np.isfinite(out)) or (s2 > 0 and np.any(np.diag(out) <= 0)):
        return np.full((k, k), np.inf), UNHELD, law.shifts, None, ""
    return out, "", law.shifts, root, _only_bound(symbols, told[1])


def _gaussian_summary(name, formula, expression, param_expr, symbols, params, variables, cols, y, weights,
                      space, weighted, absolute_sigma, inflate, ill, message) -> Fit:
    n = len(y)
    f = gradient_fn(param_expr, symbols, _variable_symbols(variables))[0](cols, params)
    target = np.log(y) if space == "log" else y
    with np.errstate(all="ignore"):
        f_space = np.where(f > 0, np.log(np.where(f > 0, f, 1.0)), np.nan) if space == "log" else f
    resid = (f_space - target) * weights
    if not np.all(np.isfinite(resid)):
        what = "x" if variables == ("x",) else "row"
        positive = "" if space == "linear" else " (or not positive)"
        why = f"the fitted law is not finite at every {what}{positive}"
        if not np.all(np.isfinite(params)):
            why = "its constants are too large to be written in this unit of x: give x in a larger one"
        return _failed(name, formula, n, space, weighted, absolute_sigma, why, param_expr, symbols, params,
                       variables=variables)
    rss = float(np.sum(resid ** 2))
    w2 = weights ** 2
    centre = float(np.sum(w2 * target) / np.sum(w2))
    ss_tot = float(np.sum(w2 * (target - centre) ** 2))
    none = least_sum(target, weights, space)  # what rounding alone leaves
    r2_fit = 1.0 - rss / ss_tot if ss_tot > none else (1.0 if rss <= none else 0.0)

    k = len(params)
    dof = n - k
    # Known errors: -2 ln L is the chi-square. Unknown error size, profiled out: n ln(RSS / n).
    known = weighted and absolute_sigma
    if known:
        s2 = max(1.0, rss / dof) if inflate and dof > 0 else 1.0
    else:  # (and never less than what rounding leaves: 0.25 is not known better than y is written)
        s2 = max(rss, none) / dof if dof > 0 else math.inf
    needed = _needed(target, weights, rss, k, known, none)
    cov, why, middles, root, bound = _errors(param_expr, symbols, variables, cols, params, target, weights, space,
                                             s2, needed, flat=ss_tot <= none)
    stderr = tuple(float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov))
    message += f"; {bound}" if bound else ""
    neg2 = rss if known else float(n * math.log(max(rss, none) / n))
    bic, aicc = information(neg2, n, k)

    return Fit(
        name=name, formula=formula, expression=expression,
        param_names=tuple(str(s) for s in symbols), params=tuple(params), stderr=stderr,
        covariance=cov, n=n, rmse=float(np.sqrt(np.mean((f - y) ** 2))), r2=float(r_squared(f, y)), rss=rss,
        r2_fit=float(r2_fit), bic=bic, space=space, weighted=weighted, absolute_sigma=absolute_sigma,
        ill_conditioned=bool(ill or why), success=True, message=message + (f"; {why}" if why else ""),
        middles=middles, spread=root,
        param_expression=param_expr, param_symbols=tuple(symbols), error_scale=float(s2),
        inflate=bool(inflate and known), neg2loglik=neg2, n_obs=n, aicc=aicc, variables=tuple(variables),
    )


# =============================================================================
# Fit by maximum likelihood
# =============================================================================

def _null_nll(lik: Likelihood) -> float:
    """-ln L of the best constant mu (and the best nuisance constants)."""
    m = len(lik)
    if lik.name == "binomial":
        return lik.nll(np.full(m, float(np.sum(lik.k) / np.sum(lik.n))))
    if lik.name == "poisson":
        return lik.nll(np.full(m, max(float(np.sum(lik.c) / np.sum(lik.e)), 1e-300)))
    model = Model(lambda p: np.full(m, p[0]), lambda p: np.ones((m, 1)))
    return maximise(model, lik, [float(np.median(lik.observed()))]).nll


def _fit_likelihood(skeleton, law, variables, cols, lik: Likelihood, p0, inflate, max_nfev) -> Fit:
    n = len(lik)
    name, formula, param_expr, symbols, starts, problem = _template(skeleton, law, variables, cols,
                                                                    lik.observed(), p0)
    if problem:
        return _failed(name, formula, n, "linear", True, True, problem, param_expr, symbols, starts[0],
                       likelihood=lik.name, variables=variables, link=lik.link)
    plain = Inside(param_expr, symbols, _variable_symbols(variables), cols)

    def weighed(law):
        return lambda p: np.sqrt(lik.weight(law.value(p), lik.extra_initial()))[:, None] * law.slopes(p)

    def attempt(law, start, most, again=False):
        return maximise(Model(law.value, law.slopes), lik, law.inner(start), max_iter=most, again=again)

    def follow(ways, best=None):
        nearer = 1e-6 * max(lik.n_obs, 1)
        for law, start in ways:
            law = law or plain.where_seen(start, weighed)
            sol = attempt(law, start, min(max_nfev, SECOND_TRY))
            fine = sol.converged and not sol.singular
            if best is None or sol.nll < best[1].nll - nearer or (fine and not best[2] and sol.nll < best[1].nll + nearer):
                best = law, sol, fine
        return best

    # (as in _least_squares)
    best = follow((None, p) for p in starts)
    if not best[2] and plain.shifts:
        best = follow([(way, p) for p in starts for way in (plain, plain.as_it_stands())], best)
    law_inside, sol, _ = best
    if not sol.converged:
        one = attempt(law_inside, law_inside.outer(sol.params) if math.isfinite(sol.nll) else starts[0], max_nfev, True)
        sol = one if one.nll <= sol.nll else sol
    if not math.isfinite(sol.nll):
        return _failed(name, formula, n, "linear", True, True, sol.message, param_expr, symbols, starts[0],
                       likelihood=lik.name, variables=variables, link=lik.link)
    model = Model(law_inside.value, law_inside.slopes)

    k = len(symbols)
    null, bound = _null_nll(lik), ""
    if sol.singular and sol.converged and not lik.extra_names:
        with np.errstate(all="ignore"):
            says = np.sqrt(lik.told(model.value(sol.params)))[:, None]
        needed = 2.0 * (null - sol.nll) > (k - 1) * math.log(max(lik.n_obs, 2)) + 6.0
        told = _judged(lambda p: says * model.jacobian(p), sol.params, 1.0, needed,
                       _in_the_gaps(law_inside, cols, "linear", float(np.median(says))))
        if told is not None:
            sol = dataclasses.replace(sol, covariance=told[0] @ told[0].T, singular=False)
            bound = _only_bound(symbols, told[1])
    params = [float(v) for v in law_inside.outer(sol.params)]
    turn = np.eye(k + len(sol.extra))
    turn[:k, :k] = law_inside.turn(params)
    mu = model.value(sol.params)
    nll = sol.nll
    saturated = lik.saturated()
    if saturated is not None:
        deviance = max(0.0, 2.0 * (nll - saturated))
        null_deviance = max(0.0, 2.0 * (null - saturated))
        if null_deviance > 1e-12:
            r2_fit = 1.0 - deviance / null_deviance
        else:
            r2_fit = 1.0 if deviance <= 1e-12 else 0.0
    else:
        # No saturated model (times with a fitted spread): Cox and Snell's R^2 against the best
        # constant, which is the ordinary R^2 for Gaussian data.
        deviance = math.nan
        r2_fit = 1.0 - math.exp(min(700.0, 2.0 * (nll - null) / max(lik.n_obs, 1)))
    dof = n - k
    scale = max(1.0, deviance / dof) if inflate and math.isfinite(deviance) and dof > 0 else 1.0
    error_dof = None
    if "log_spread" in lik.extra_names:
        # The spread was found from the same times, and is too small by what the law took up of it: as
        # for a least-squares fit, with a t of as many degrees of freedom as events are left.
        error_dof = float(max(lik.n_events - k, 0))
        scale = lik.n_events / error_dof if error_dof > 0 else math.inf
    with np.errstate(all="ignore"):
        cov_full = sol.covariance * scale if math.isfinite(scale) else np.full_like(sol.covariance, np.inf)
        cov_full = turn @ cov_full @ turn.T if np.all(np.isfinite(cov_full)) else cov_full
    cov = cov_full[:k, :k]
    stderr = tuple(float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov))
    extra_err = [float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov_full)[k:]]
    nuisance = {e: float(v) for e, v in zip(lik.extra_names, sol.extra)}
    nuisance_stderr = dict(zip(lik.extra_names, extra_err))

    notes = [sol.message]
    separated = (isinstance(lik, Binomial) and bool(np.all((lik.k == 0) | (lik.k == lik.n)))
                 and deviance < 1e-4 and k > 0)
    if separated:
        notes.append("every row is all successes or all failures and the law reproduces them: the data "
                     "only bound how sharp it is (perfect separation)")
    if sol.singular:
        notes.append(OPEN)
    if bound:
        notes.append(bound)
    unseen = getattr(lik, "n_events", 1) == 0  # the later the better, and no law is the best
    if unseen:
        notes.append("every time is only a lower bound: no event was seen")
    ill = bool(sol.singular or separated or unseen or not sol.converged or not np.all(np.isfinite(cov_full)))

    bic, aicc = information(2.0 * nll, lik.n_obs, k + len(nuisance))
    observed = lik.observed()
    rows = ~lik.cens if hasattr(lik, "cens") else np.ones(n, dtype=bool)
    rmse = float(np.sqrt(np.mean((mu[rows] - observed[rows]) ** 2))) if np.any(rows) else math.nan
    r2 = float(r_squared(mu[rows], observed[rows])) if np.sum(rows) > 1 else math.nan

    return Fit(
        name=name, formula=formula, expression=_with_values(param_expr, symbols, params),
        param_names=tuple(str(s) for s in symbols), params=tuple(params), stderr=stderr, covariance=cov,
        n=n, rmse=rmse, r2=r2, rss=deviance, r2_fit=float(r2_fit), bic=bic, space="linear", weighted=True,
        absolute_sigma=True, ill_conditioned=ill, success=True, message="; ".join(notes),
        param_expression=param_expr, param_symbols=tuple(symbols), error_scale=float(scale),
        inflate=bool(inflate), neg2loglik=2.0 * nll, n_obs=lik.n_obs, aicc=aicc, likelihood=lik.name,
        variables=tuple(variables), link=lik.link, nuisance=nuisance, nuisance_stderr=nuisance_stderr,
        middles=law_inside.shifts, error_dof=error_dof,
    )


# =============================================================================
# Predict
# =============================================================================

def _prediction_columns(fit_result: Fit, x) -> Tuple[List[np.ndarray], bool]:
    if isinstance(x, Mapping):
        missing = [v for v in fit_result.variables if v not in x]
        if missing:
            raise ValueError(f"x lacks {', '.join(missing)} (the law's variables are "
                             f"{', '.join(fit_result.variables)})")
        arrays = [np.asarray(x[v], dtype=np.float64) for v in fit_result.variables]
        scalar = all(a.ndim == 0 for a in arrays)
        cols = [np.array(c, dtype=np.float64) for c in np.broadcast_arrays(*[np.atleast_1d(a).ravel()
                                                                              for a in arrays])]
        return cols, scalar
    if tuple(fit_result.variables) != ("x",):
        raise ValueError(f"this law's variables are {', '.join(fit_result.variables)}: pass x as a dict")
    return [np.atleast_1d(np.asarray(x, dtype=np.float64)).ravel()], np.ndim(x) == 0


def _link(fit_result: Fit) -> str:
    return "log" if fit_result.space == "log" else getattr(fit_result, "link", "identity")


def _on_link(fit_result: Fit, cols: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(f, the law on its link scale, its gradient in the constants on that scale)."""
    value, grad = gradient_fn(fit_result.param_expression, fit_result.param_symbols,
                               _variable_symbols(fit_result.variables))
    params = list(fit_result.params)
    f = value(cols, params)
    g = grad(cols, params)
    link = _link(fit_result)
    with np.errstate(all="ignore"):
        if link == "log":
            return f, np.log(f), g / f[:, None]
        if link == "logit":
            return f, np.log(f / (1.0 - f)), g / (f * (1.0 - f))[:, None]
    return f, f, g


def predict_covariance(fit_result: Fit, x: XData) -> Tuple[np.ndarray, np.ndarray]:
    """
    The fitted law at `x` on its link scale (log f for a log-space fit, a rate or a time; the
    log odds for a probability; f otherwise) and the covariance matrix of those values from
    the constants' covariance, G C G^T (the delta method). Predictions at several x share the
    constants, so their errors are correlated; a joint test of held-out measurements needs the
    whole matrix, not only the bands.
    """
    cols, _ = _prediction_columns(fit_result, x)
    m = len(cols[0])
    if not fit_result.success:
        return np.full(m, np.nan), np.full((m, m), np.nan)
    _, centre, g = _on_link(fit_result, cols)
    with np.errstate(all="ignore"):
        if _held(fit_result):
            root = g @ fit_result.spread
            return centre, root @ root.T
        cov = g @ fit_result.covariance @ g.T if fit_result.covariance.size else np.zeros((m, m))
    return centre, cov


def _held(fit_result: Fit) -> bool:
    """Whether the fit's covariance is still the one that its `spread` is the root of: a covariance
    worked out from the runs (kepler.runs) takes its place."""
    root = fit_result.spread
    return root is not None and root.size > 0 and np.array_equal(root @ root.T, fit_result.covariance)


def _quantile(fit_result: Fit, level: float) -> float:
    """The two-sided `level` quantile a band or interval of this fit uses: Student's t on the
    error's degrees of freedom (kepler.runs) or on the residual degrees of freedom when the
    error size was estimated from the scatter, the normal when the errors are known."""
    error_dof = getattr(fit_result, "error_dof", None)
    if error_dof is not None:
        if math.isfinite(error_dof) and error_dof > 0:
            return float(stats.t.ppf(0.5 + level / 2.0, error_dof))
        return math.inf if math.isfinite(error_dof) else float(stats.norm.ppf(0.5 + level / 2.0))
    if fit_result.dof > 0 and not (fit_result.weighted and fit_result.absolute_sigma):
        return float(stats.t.ppf(0.5 + level / 2.0, fit_result.dof))
    return float(stats.norm.ppf(0.5 + level / 2.0))


@functools.lru_cache(maxsize=1024)
def _proportional(param_expr: sympy.Expr, symbol: sympy.Symbol) -> bool:
    """Whether the law is proportional to this constant: f = c g(x, the others)."""
    try:
        return sympy.simplify(sympy.diff(param_expr, symbol) * symbol - param_expr) == 0
    except Exception:  # simplify can fail on unusual expressions; then the plain interval
        return False


def intervals(fit_result: Fit, level: float = 0.95) -> Dict[str, Tuple[float, float]]:
    """Each constant's `level` confidence interval, as (low, high).

    Usually value +- q stderr, with the quantile predict() uses. There are two exceptions, and both
    are the a of a*x**b or a*exp(b*x). In a fit on the log scale of a law that is proportional to it,
    the data inform log a, not a, so its interval is a exp(+-q stderr / a), which is not symmetric
    about a and never crosses zero. In any other fit the data inform the term's size in the middle
    of the data and its exponent, and a, its value where x is 1 (or 0), is the one carried there by
    the other: the interval is all that a can be while those two are within q standard errors
    (jointly) of their values. Where the data lie about x = 1 that is value +- q stderr; far from it
    the symmetric interval missed the true value in up to 3 of 10 cases, by the unit of x."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be between 0 and 1 (got {level})")
    q = _quantile(fit_result, level)
    log_scale = _link(fit_result) == "log"
    out: Dict[str, Tuple[float, float]] = {}
    carried = _carried(fit_result, q)
    for name, symbol, value, error in zip(fit_result.param_names, fit_result.param_symbols,
                                          fit_result.params, fit_result.stderr):
        if not (math.isfinite(value) and math.isfinite(error)):
            out[name] = (-math.inf, math.inf)
        elif log_scale and value > 0 and _proportional(fit_result.param_expression, symbol):
            apart = q * error / value
            # An amplitude the data barely pin down has an error many times its value, and
            # exp() cannot return the top of its interval: it has none.
            high = value * math.exp(apart) if apart < 700.0 else math.inf
            out[name] = (value * math.exp(-apart), high)
        else:
            out[name] = carried.get(name, (value - q * error, value + q * error))
    return out


def _carried(fit_result: Fit, q: float) -> Dict[str, Tuple[float, float]]:
    """The interval of each constant that stands for a term's size far from the data (intervals)."""
    if not fit_result.middles or not np.all(np.isfinite(fit_result.covariance)) or not math.isfinite(q):
        return {}
    law = Inside(fit_result.param_expression, fit_result.param_symbols, _variable_symbols(fit_result.variables),
                 [np.ones(1)] * len(fit_result.variables), shifts=fit_result.middles)
    params = np.array(fit_result.params)
    inner, back = law.inner(params), np.linalg.inv(law.turn(params))
    if not (np.all(np.isfinite(inner)) and np.all(np.isfinite(back))):
        return {}
    cov = back @ fit_result.covariance @ back.T
    size = np.sqrt(np.diag(cov))
    out = {}
    if not np.all(size > 0):
        return out
    values, vectors = np.linalg.eigh(cov / size / size[:, None])
    root = (vectors * np.sqrt(np.maximum(values, 0.0))) * size[:, None]
    for j in sorted({j for j, _, _, _ in law.moved}):
        # a = a' exp(-shift . rate), rates about linear in the other constants: over the ellipsoid of
        # radius q its ends lie in the plane of a' and of that exponent.
        lean = -sum(shift * np.array([float(s) for s in slopes(*inner)]) for i, shift, _, slopes in law.moved if i == j)
        own, other = root[j], lean @ root
        across = other - own * float(own @ other) / float(own @ own)
        length, along = float(np.linalg.norm(across)), float(np.linalg.norm(own))
        turn = np.linspace(0.0, 2.0 * math.pi, 721)
        first, second = q * np.cos(turn), q * np.sin(turn)
        with np.errstate(all="ignore"):
            ends = (1.0 + first * along / inner[j]) * np.exp(first * float(own @ other) / along + second * length)
        ends = fit_result.params[j] * ends[np.isfinite(ends)]
        if len(ends):
            out[fit_result.param_names[j]] = (float(np.min(ends)), float(np.max(ends)))
    return out


def predict(fit_result: Fit, x: Union[float, XData], level: float = 0.95):
    """
    The fitted law at `x` with a `level` confidence band from the constants' covariance:
    returns (y, low, high), arrays for an array x and floats for a scalar x. A band is built
    on the law's link scale and mapped back, so a probability's stays between 0 and 1 and a
    positive quantity's stays positive.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be between 0 and 1 (got {level})")
    cols, scalar = _prediction_columns(fit_result, x)
    m = len(cols[0])
    if not fit_result.success:
        nan = np.full(m, np.nan)
        return (float(nan[0]), float(nan[0]), float(nan[0])) if scalar else (nan, nan.copy(), nan.copy())

    f, centre, g = _on_link(fit_result, cols)
    cov = fit_result.covariance
    with np.errstate(all="ignore"):
        if _held(fit_result):
            sd = lengths((g @ fit_result.spread).T)
        else:
            var = np.einsum("ij,jk,ik->i", g, cov, g) if cov.size else np.zeros(m)
            sd = np.sqrt(np.maximum(var, 0.0))
    q = _quantile(fit_result, level)
    link, chance = _link(fit_result), fit_result.likelihood == "binomial"
    with np.errstate(all="ignore"):
        low, high = centre - q * sd, centre + q * sd
        if link == "log":
            low, high = np.exp(low), np.exp(high)
        elif link == "logit":
            low, high = 1.0 / (1.0 + np.exp(-low)), 1.0 / (1.0 + np.exp(-high))
        if chance or fit_result.likelihood == "poisson":
            # Next to nothing expected, give or take far more: the error of its log says nothing
            # there, and the band is built on the rate's own scale (kepler.tallies).
            own = q * sd * (f * (1.0 - f) if chance else f)
            low = np.where(sd > WIDE, np.maximum(f - own, 0.0), low)
            high = np.where(sd > WIDE, np.minimum(f + own, 1.0) if chance else f + own, high)
    if scalar:
        return float(f[0]), float(low[0]), float(high[0])
    return f, low, high
