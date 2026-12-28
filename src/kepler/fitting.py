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

A law at its limit. The slopes say nothing of a step sharper than the settings are apart, and little of
one of which a single setting has just caught the edge. For a law of one variable that is worth its
constants the errors are then those of all the curves that are as good: each constant that the curve bends
with is moved away from its value, the others following, for as long as the curve is within HELD errors of
the fitted one over all settings (kepler.solve.walk), and the errors of the constants and of
predictions take in every curve on the way. Where those part by more than CHANGES errors between two
settings, the data do not say how the curve goes (`Fit.gaps`, and `message`), and a band has no end there; if
they nowhere do and no constant goes on without end, the errors are those that the slopes give. (Where the
noise is a tenth of a step or more that is often so, and the step may be far sharper than its error says.)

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
a probability and the log scale for a rate or a time. With inflate=True the errors of successes and
counts are widened by the deviance over what chance leaves of it: about n - k, and less where next to
nothing is expected in a row, which then says as little of the scatter.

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
from kepler.likelihoods import Binomial, Likelihood, make, rates_apart
from kepler.mle import Model, maximise, next_to_nothing
from kepler.refine import (
    Curves,
    Inside,
    cancels,
    fitted_expression,
    gradient_fn,
    parametrize,
    r_squared,
)
from kepler.solve import (GONE, HELD, REACH, TOLD_APART, condition_number, data_size, least_sum, lengths, limits,
                          minimise, on_scale, out_of_reach, settled, spread, walk)

SECOND_TRY = 200  # evaluations that a fit which would be refused gets from each other start
CHANGES = 3.0  # of a setting's errors: how far apart curves that are as good are where the data leave open how it goes
_CROOKED = 1.4  # times as far as its slopes say: where a law goes that they do not describe
_MOST = 1e150  # the largest error that is given: a double holds its square
WIDE = 3.0  # an error of more than this on the log (logit) scale is told on the rate's own
_NEXT_TO_NOTHING = 1e-100  # a rate's log is not told from this one's: a double holds the square of a whole one over it
_CERTAIN = 27.6  # log odds of a chance that is 0 or 1 to the twelfth digit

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
    # For a law at its limit (kepler.solve): how many directions in the constants the data only bound (the
    # first n_constants - loose columns of `spread` are what they settle, and the others what each constant's
    # error is larger by); the stretches between two settings over which, for that, they do not say how the
    # curve goes, for a step between 4 and 5 may be anywhere there; and the constants of other curves
    # that go through the settings as well as this one (those that can be written: all are in `curves`, as
    # the solver has them).
    loose: int = 0
    gaps: Tuple[Tuple[float, float], ...] = ()
    as_good: Tuple[Tuple[float, ...], ...] = field(default=(), repr=False)
    curves: Curves = field(default=Curves(), repr=False)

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
            "gaps": [list(gap) for gap in self.gaps],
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


def _influence(g: np.ndarray, weight: np.ndarray, seen: Optional[np.ndarray] = None) -> np.ndarray:
    """How far each constant of a weighted least-squares fit moves for an error in each row (a row
    each, a column per constant): W G (G^T W G)^-1, G the law's gradient in its constants. It is
    worked out from the rows and not from G^T W G, with G's columns brought to one size: with
    constants of very different sizes, an amplitude of 1e-8 beside an exponent, that inverse
    drops the smaller direction, and the exponent's error with it. `seen`: the directions in the
    constants that the data settle, where the law is at its limit in others (`directions`)."""
    if seen is not None:
        return _influence(g @ seen, weight) @ seen.T
    root = np.sqrt(weight)[:, None]
    size = lengths(root * g)
    size = np.where(np.isfinite(size) & (size > 0), size, 1.0)
    return np.linalg.pinv(root * (g / size)).T * root / size


def directions(fit_result) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(the directions in a law's constants that the data settle; what their errors are larger by than those
    make them, since the data only bound the others: a column each) of a Fit or GroupFit at its limit,
    and (None, None) of any other."""
    settle = fit_result.n_constants - fit_result.loose
    return (fit_result.spread[:, :settle], fit_result.spread[:, settle:]) if at_its_limit(fit_result) else (None, None)


def at_its_limit(fit_result) -> bool:
    """Whether the data leave open how a Fit or GroupFit goes between two settings, or whether some of its constants
    have any end: its errors are then those of other curves that are as good (Fit.as_good)."""
    return bool(fit_result.loose or fit_result.as_good)


def in_columns(root: np.ndarray, many: int) -> np.ndarray:
    """R with the same R R^T in `many` columns, as many as that takes."""
    size = lengths(root.T)
    size = np.where(size > 0, size, 1.0)
    u, s, _ = np.linalg.svd(root / size[:, None], full_matrices=False)
    return size[:, None] * (u * s)[:, :many]


def from_influence(influence: np.ndarray, per: np.ndarray, lost: Optional[np.ndarray] = None, loose: int = 0):
    """(the covariance of constants that move by `influence` for an error in each row, of variance `per`;
    its root). Of a law at its limit what the data only bound adds to the errors (`directions`: `lost`, `loose`
    directions) is added, and the root is the fit's new `spread`; of any other it is None."""
    with np.errstate(all="ignore"):
        if lost is None:
            return (influence * per[:, None]).T @ influence, None
        root = np.column_stack([in_columns(influence.T * np.sqrt(per), influence.shape[1] - loose), lost])
        return root @ root.T, root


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
              y_guess: np.ndarray, p0: Optional[Sequence[float]], count: Optional[np.ndarray] = None):
    """(name, formula, parametrised expression, its constants, the starts to choose from, domain
    problem)."""
    if law is not None:
        param_expr, symbols = law.parametrized(X)
        xdata = cols[0] if variables == ("x",) else dict(zip(variables, cols))
        starts = law.starts(xdata, y_guess, count) if p0 is None else [[float(v) for v in p0]]
        name, formula, problem = law.name, law.formula, law.domain_problem(xdata)
    else:
        expr = parse_skeleton(skeleton, variables=variables)
        param_expr, symbols, values = parametrize(expr)
        starts = [values if p0 is None else [float(v) for v in p0]]
        # (SymPy makes one number of the exp(0.5*2010) in exp(-0.5*(x - 2010.0)), which no double holds)
        held = all(math.isfinite(float(v)) for v in expr.atoms(sympy.Float))
        name, formula, problem = str(skeleton), str(param_expr), None if held else UNWRITTEN
    if len(starts[0]) != len(symbols):
        raise ValueError(f"p0 has {len(starts[0])} values but {name} has {len(symbols)} constants")
    return name, formula, param_expr, list(symbols), starts, problem


def _given(law: Optional[Law], p0) -> str:
    """Whose the start is where it is not a law's own, found in the data: the caller's ("p0"), or an equation's own
    numbers ("text"), as good as which is the one start of a law that comes with no others."""
    return "p0" if p0 is not None else "text" if law is None or law.others is None else ""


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
            literals are the constants to fit ('27.0*x**0.35'). An equation is followed from its own
            numbers, and from a few others beside them, and so is a Law that comes with one start only;
            Kepler's own laws look for theirs in the data.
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
            deviance over what chance leaves of it (a quasi-likelihood). Intervals take that scale
            as known, however few rows tell it: for runs, use kepler.runs and kepler.tallies.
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
                                          max_nfev, given=_given(law, p0))
    if message == UNWRITTEN:
        return _failed(name, formula, n, space, weighted, absolute_sigma, message, param_expr, symbols, params,
                       variables=variables)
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


def fitted_again(base: Fit, x: np.ndarray, y: np.ndarray, sigma: np.ndarray) -> Fit:
    """The law of a weighted least-squares fit fitted to other values at its settings, from where `base` ended: fit()
    given those constants as p0, without the looks beside them that it takes each time they are at a limit."""
    _check_space(base.space, y)
    law, start = (base.param_expression, list(base.param_symbols)), [float(v) for v in base.params]
    data = base.variables, [x], y, _point_weights(sigma, y, base.space), base.space
    params, ill, message = _least_squares(*law, *data, [start], 2000)
    if message == UNWRITTEN:
        return _failed(base.name, base.formula, len(y), base.space, True, False, message, *law, params)
    return _gaussian_summary(base.name, base.formula, _with_values(*law, params), *law, params, *data, weighted=True,
                             absolute_sigma=False, inflate=False, ill=ill, message=message)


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


def linear_in(param_expr: sympy.Expr, symbols: Sequence[sympy.Symbol]) -> List[int]:
    """The places of constants that a law is linear in, all of them together."""
    return list(_linear_in(param_expr, tuple(symbols)))


@functools.lru_cache(maxsize=1024)
def _linear_in(param_expr: sympy.Expr, symbols: Tuple[sympy.Symbol, ...]) -> Tuple[int, ...]:
    linear: List[sympy.Symbol] = []
    for s in symbols:
        if not sympy.diff(param_expr, s).free_symbols & {s, *linear}:
            linear.append(s)
    return tuple(i for i, s in enumerate(symbols) if s in linear)


def _other_literals(law: Inside, start, y, weights, space, amiss, astray: bool) -> List[List[float]]:
    """Further starts for an equation beside its own literals (`amiss`: the measure the fit goes by): the one or
    two constants that it is not linear in at those literals, times one of a few factors, and the rest by least
    squares. The three best. Of more factors, and of either sign, where the literals led `astray`. `law` is the
    equation about where it is seen at its literals: a step's rate is changed there, and its place is not. Where that
    is a constant of its own (_across) it goes across the data, and the three best places are taken."""
    at = linear_in(*law.written[:2])
    bent = [i for i in range(len(start)) if i not in at]
    if not at or not 1 <= len(bent) <= 2:
        return []
    # (in log space every y counts by its own size)
    count = weights / np.abs(y) if space == "log" else weights
    found = {}
    tried = [f * sign for f in _FACTORS for sign in (1.0, -1.0)] if astray else _FACTORS[:5]
    first = law.inner(start)
    places = {i: across for i in bent if (across := _across(law, start, i, at, tried)) is not None}
    for many, values in enumerate(itertools.product(*(places.get(i, [first[i] * f for f in tried]) for i in bent))):
        p = first.copy()
        p[bent] = values
        p[at] = 0.0
        with np.errstate(all="ignore"):
            columns = law.slopes(p)[:, at] * count[:, None]
            rest = (y - law.value(p)) * count
            size = lengths(columns)
            if not (np.all(np.isfinite(columns)) and np.all(np.isfinite(rest)) and np.all(size > 0)):
                continue
            p[at] = np.linalg.lstsq(columns / size, rest, rcond=None)[0] / size
            p = law.outer(p)
        # (nine figures: a step up is one down with both signs changed, and the sign that was given comes first)
        one, which = (float(f"{amiss(p):.9g}"), many, p.tolist()), tuple(p[i] for i in places) or many
        found[which] = min(one, found.get(which, one))
    return [p for total, _, p in sorted(found.values())[:3] if math.isfinite(total)]


_FACTORS = (1.0, 0.3, 3.0, 0.1, 10.0, 0.01, 100.0, 0.03, 30.0)


def _across(law: Inside, start, i: int, linear: Sequence[int], tried: Sequence[float]) -> Optional[List[float]]:
    """Where a constant of a law of one variable is a place in x: that of its start, and those of the settings, twenty
    at most (a narrow peak is seen at one or two of them); as the solver has it. It is one where x and it can move
    together and the law stays the same, but for what the constants that it is `linear` in make up for (one of them may
    be its value at some x). Or where the two can be multiplied by one number: a scale, of which the start times each of
    the `tried` factors is looked at as well."""
    x = law.written[3][0]
    if len(law.written[2]) != 1 or not np.ptp(x) > 0:
        return None

    def put(value):
        there = np.asarray(start, dtype=float).copy()
        there[i] = value
        return law.inner(there)

    def stays(settings, value):
        there = put(value)
        with np.errstate(all="ignore"):
            now, off = law.value(first), law.value_at([settings], there) - law.value(first)
            columns = law.slopes_at([settings], there)[:, list(linear)]
            columns = columns / np.where((size := lengths(columns)) > 0, size, 1.0)
            if not (np.all(np.isfinite(off)) and np.all(np.isfinite(columns))):
                return False
            off = off - columns @ np.linalg.lstsq(columns, off, rcond=None)[0]
        return not np.any(np.abs(off) > 1e-9 * np.max(np.abs(now)))

    def at(settings):
        some = np.unique(np.linspace(0, len(settings) - 1, min(len(settings), 20)).round().astype(int))
        return [float(put(v)[i]) for v in settings[some]]

    first, far, own, settings = put(start[i]), float(np.ptp(x)), float(start[i]), np.unique(x)
    if stays(x + far, own + far):
        return [float(first[i]), *at(settings)]
    if own and stays(2.0 * x, 2.0 * own):
        return [*(float(first[i] * f) for f in tried), *at(settings[settings * own > 0])]
    return None


def _off_the_plateau(amiss: Callable[[np.ndarray], float], params: np.ndarray, nearer: float) -> Optional[np.ndarray]:
    """The constants with one of them taken up or down, by a factor of three as often as it takes, to
    where `amiss` (the sum of squares, or -ln L) is least, or None where it is less by `nearer` nowhere.
    A step a thousand times too sharp for the data moves nothing when it is made a little less sharp,
    and is taken for a law at its limit; from a true limit no way back leads down."""
    least, best = amiss(params) - nearer, None
    for j in range(len(params)):
        for factor in _LADDER:
            there = params.copy()
            with np.errstate(over="ignore"):
                there[j] *= factor
            total = amiss(there)
            if total < least:
                least, best = total, there
    return best


_LADDER = tuple(3.0 ** n for n in range(-30, 31) if n)


def search(plain, seen_from, target, weights, space, starts, max_nfev, others=None):
    """Weighted least squares for a law as the solver sees it (`plain`: a kepler.refine.Inside, or one law in
    several groups, kepler.joint): (constants, Solution, the law as it was written there, whether these constants
    can be written out where x is counted from), or None where the law is finite at none of `starts`. Every
    one of them is followed for a while (SECOND_TRY evaluations; most fits are
    done long before), with the law written about where its amplitudes are seen there (`seen_from`: from
    constants to that law), and the best is taken to its end: how near a start lies does not say what it leads
    to. Where that would be refused, or is a law at its limit, the law is also tried written about the plain
    middle of the data, and as the caller wrote it; and from where one constant alone, taken up or down, does
    better. Two decays that end with one rate, and a relaxation that ran off to a straight line, are mostly
    found so. `others`: further starts, from the measure the fit goes by and whether that end is astray: refused,
    at a limit, or worse than one constant value. An end that is not is left for a better one that is not refused
    either, and whose constants can be written with room for their errors; and for any that does better by the six
    BIC points of `worth_it`, whatever is known of the constants there."""
    size, rounding, lost = data_size(target, weights), 1e-18 * len(target), []

    def left_by(law):
        """What the law leaves as a function of its inner constants, infinite where it is not finite."""
        residuals, _ = on_scale(law.value, law.slopes, target, weights, space)

        def amiss(p):
            with np.errstate(all="ignore"):
                total = float(np.sum((residuals(p) / size) ** 2))
            return total if math.isfinite(total) else math.inf

        return amiss

    def as_good(left):
        return left * (1.0 + CLEARLY) + rounding

    def attempt(law, start, most):
        """(what is left; 2 where it settled and its constants are told apart, 1 where the law is at its
        limit, which may be a plateau that a poor start led to, and 0 otherwise; constants, Solution, law).
        Constants that cannot be written out are put aside (`lost`), unless that is so only for how far along its
        limit the law ran (_nearer)."""
        residuals, slopes = on_scale(law.value, law.slopes, target, weights, space)
        sol = minimise(residuals, law.inner(start), slopes, size=size, max_nfev=most)
        out, left = law.outer(sol.params), left_by(law)(sol.params)
        if sol.converged and not _writable(law, sol.params):
            params = sol.params
            if np.all(np.isfinite(out) & (out != 0)):
                law = seen_from(out)
                params, (residuals, slopes) = law.inner(out), on_scale(law.value, law.slopes, target, weights, space)
            params = _nearer(law, params, residuals, slopes, size, most, left_by(law), as_good(left))
            sol = dataclasses.replace(sol, params=params, slopes=slopes(params))
            out, left = law.outer(params), left_by(law)(params)
        if not (np.all(np.isfinite(out)) and abs(left_by(law)(law.inner(out)) - left) <= 1e-6 * left + rounding):
            lost.append((left, 0, out, sol, law))
            return math.inf, 0, out, sol, law
        apart = sol.converged and condition_number(sol.slopes) <= TOLD_APART
        return left, 0 if not apart else 1 if sol.at_limit else 2, out, sol, law

    def ends(ways):
        for law, start in ways:
            try:
                yield attempt(law or seen_from(start), start, min(max_nfev, SECOND_TRY))
            except Exception:  # scipy raises on a start that is not finite
                continue

    def pick(some, best=None):
        for one in some:
            if best is None or one[0] < best[0] * (1.0 - 1e-6) or (one[0] <= best[0] * (1.0 + 1e-6) and (
                    one[1] > best[1] or one[3].converged > best[3].converged)):
                best = one
        return best

    def follow(ways, best=None):
        return pick(ends(ways), best)

    def to_its_end(best):
        # A law that was cut off may look as if it were at its limit and be on its way still: two decays
        # whose rates have met, before they part again.
        on_its_way = best[3].at_limit or not best[3].converged
        ended = best[3].converged and best[3].evaluations < SECOND_TRY
        if not on_its_way or ended or max_nfev <= SECOND_TRY:
            return best
        try:
            one = attempt(seen_from(best[2]), best[2], max_nfev - SECOND_TRY)
        except Exception:  # (as in follow)
            return best
        return one if one[0] <= (as_good(best[0]) if one[3].converged else best[0]) else best

    best = follow((None, p) for p in starts)
    if best is None:
        return None
    if best[1] < 2 and plain.shifts:
        best = follow([(way, p) for p in starts for way in (plain, plain.as_it_stands())], best)
    best = to_its_end(best)
    for _ in starts[0]:  # (each constant may be out of sight)
        back = _off_the_plateau(left_by(best[4]), best[3].params, 1e-6 * best[0]) if best[1] < 2 else None
        if back is None:
            break
        best = to_its_end(follow([(best[4], best[4].outer(back))], best))
    if others is not None:
        astray = best[1] < 2 or best[0] > len(target)  # (one value for all leaves 1 a row)
        first = list(lost)
        some = list(ends((None, p) for p in others(lambda p: left_by(plain)(plain.inner(p)), astray)))
        further = pick([one for one in some if astray or (one[1] > 0 and _writable(one[4], one[3].params))], best)
        # (a step on a slope, between two settings: it says nothing of its steepness, and the slope alone is told)
        free = max(len(target) - len(starts[0]), 1)
        further = pick([one for one in some if worth_it(further[0], one[0], rounding, free, 0, False)], further)
        if further is not best:
            best = to_its_end(further)
        lost = lost if astray else first
    aside = min(lost, key=lambda one: one[0], default=best)
    if aside[0] < best[0] * (1.0 - CLEARLY) - rounding:
        return *aside[2:], False
    if best[1] < 2:
        # The way out along a limit has no end, and gains nothing: where a start is as good, it stands.
        least = left_by(best[4])(best[3].params) * (1.0 + 1e-6)
        for start in (p for p in starts if np.all(np.isfinite(p))):
            for law in (best[4], seen_from(start)):
                if left_by(law)(law.inner(start)) <= least:
                    return np.asarray(start), dataclasses.replace(best[3], params=law.inner(start)), law, True
    return *best[2:], True


CLEARLY = 1e-3  # so much of what is left has another end to take away to be more than as good


def _unwritten(law, params: np.ndarray) -> int:
    """How many constants of a law double precision does not hold as they are written, with room for their errors."""
    size = np.abs(law.outer(params))
    return int(np.sum(~((size < _MOST) & ((size > 1.0 / _MOST) | (params == 0)))))


def _writable(law, params: np.ndarray) -> bool:
    return _unwritten(law, params) == 0


def _nearer(law, params: np.ndarray, residuals, slopes, size: float, most: int, amiss, enough: float) -> np.ndarray:
    """The constants of a law that ended where some cannot be written, with room for their errors, with one after
    another taken back towards nothing until they can, as far as the law is as good so (`amiss` at most `enough`):
    the others as they are, or following. A step at x = 400 as steep as 2 holds an exp(800) in one way of writing it,
    and half as steep it may fit as well."""

    def ways(params, many):
        for j in range(len(params)):
            there, rest = params.copy(), np.arange(len(params)) != j
            for _ in range(100):
                there[j] *= 0.8
                if _unwritten(law, there) < many:
                    break
            else:
                continue
            yield there

            def put(some, there=there, rest=rest):
                out = there.copy()
                out[rest] = some
                return out

            if np.any(rest):
                yield put(minimise(lambda p: residuals(put(p)), there[rest], lambda p: slopes(put(p))[:, rest],
                                   size=size, max_nfev=most).params)

    many = _unwritten(law, params)
    while many:
        there = next((p for p in ways(params, many) if _unwritten(law, p) < many and amiss(p) <= enough), None)
        if there is None:
            break
        params, many = there, _unwritten(law, there)
    return params


def _least_squares(param_expr, symbols, variables, cols, y, weights, space, starts, max_nfev, given=""):
    """Weighted least squares for any number of variables (`search`): (constants, not converged, message).
    `given`: the start is not the law's own guess, but the caller's ("p0") or an equation's own numbers ("text"), and
    some others beside it are tried: where it led astray (to an end that is refused or at a limit, or does worse
    than one value for all), and those of an equation also where it settled."""
    plain = Inside(param_expr, symbols, _variable_symbols(variables), cols)
    target = np.log(y) if space == "log" else y

    def seen_from(start):
        return plain.where_seen(start, lambda law: on_scale(law.value, law.slopes, target, weights, space)[1])

    def beside(amiss, astray):
        if not astray and given == "p0":
            return []
        return _other_literals(seen_from(starts[0]), starts[0], y, weights, space, amiss, astray)

    best = search(plain, seen_from, target, weights, space, starts, max_nfev, beside if given else None)
    if best is None:
        return [float(v) for v in starts[0]], True, "the law is not finite at its starting constants"
    constants, sol, _, written = best
    return [float(v) for v in constants], not (sol.converged and written), sol.message if written else UNWRITTEN


OPEN = "constants not identifiable from these data"
UNHELD = ("a constant is too large or too small to be held with its error where x is counted from: give x in "
          "another unit, or from nearer the data")
UNWRITTEN = UNHELD.replace("held with its error", "written")


def worth_it(apart: float, left: float, none: float, n: float, more: int, known: bool) -> bool:
    """Whether a law is worth the `more` constants that it has beside one value (for each group), by six
    BIC points: `apart` is the sum of squares that the one value leaves of n rows, `left` what the law
    does, `none` what rounding would, and `known` says that the rows' errors are."""
    # (the logs apart: a sum of squares that is more than a double holds is infinite)
    gain = apart - left if known else n * (math.log(max(apart, none)) - math.log(max(left, none)))
    return gain > more * math.log(max(n, 2)) + 6.0


def _needed(target: np.ndarray, weights: np.ndarray, rss: float, k: int, known: bool, none: float) -> bool:
    """Whether a law of k constants is worth them beside one value for all rows. A constant at its
    limit is only spoken of then: at the end of every law there is one that does not vary."""
    w2 = weights ** 2
    apart = float(np.sum(w2 * (target - np.sum(w2 * target) / np.sum(w2)) ** 2))
    return worth_it(apart, rss, none, len(target), k - 1, known)


def _shapeless(slopes, inner: np.ndarray, errors: np.ndarray) -> bool:
    """Whether some constant is only there through a term that may as well be nothing: with every
    constant that is within its error of 0 put at 0, the law no longer moves with it."""
    there = np.where(np.abs(inner) <= 3.0 * errors, 0.0, inner)
    with np.errstate(all="ignore"):
        here, then = lengths(slopes(inner)), lengths(slopes(there))
    return bool(np.any(np.isfinite(then) & (then <= 1e-9 * here) & (here > 0)))


_ON_THE_WAY = (0.1, 0.25, 0.5, 0.75, 0.9)


def _between(xs: np.ndarray, curve: Callable[[np.ndarray], np.ndarray]) -> Tuple[np.ndarray, int]:
    """(places between the settings `xs`, how many of them, the first, are enough for a rough look): across each
    gap; where `curve` is a tenth, a quarter, a half of the way from what it is at one setting to what it is at the
    next, for a step may be sharper than any grid is fine; and closer and closer to both ends, for a decay may
    be over a millionth of the way to the second setting."""
    near, gap = 10.0 ** -np.arange(1.0, 10.0), np.diff(xs)[:, None]
    low, high = (np.repeat(ends, len(_ON_THE_WAY)) for ends in (xs[:-1], xs[1:]))
    with np.errstate(all="ignore"):
        first = curve(low)
        aim = first + (curve(high) - first) * np.tile(_ON_THE_WAY, len(xs) - 1)
        for _ in range(60):
            middle = low + (high - low) / 2
            before = (curve(middle) - aim) * (first - aim) > 0
            low, high = np.where(before, middle, low), np.where(before, high, middle)
    rough = np.concatenate([(xs[:-1, None] + gap * np.linspace(0.2, 0.8, 7)).ravel(), low, high])
    ends = (xs[:-1, None] + gap * near).ravel(), (xs[1:, None] - gap * near).ravel()
    return np.concatenate([rough, *ends]), len(rough)


@dataclass(frozen=True)
class Settings:
    """A law of one variable as `_judged` looks at it, on the scale of the fit and as functions of its inner constants:
    its curve at the settings (`seen`), in errors of each (of counts and successes how far that is from the fitted
    one: rates_apart), and its slopes there (`held`); the constants that it is
    not linear in (`bent`); from the fitted constants, the Places where it is looked at (`places`; None where the
    different settings are fewer than the constants that they alone must tell, or than two: what is left open there
    is no limit of the law's); and the constants as they are written (`outer`)."""

    seen: Callable[[np.ndarray], np.ndarray]
    held: Callable[[np.ndarray], np.ndarray]
    bent: Tuple[int, ...]
    places: Optional[Callable[[np.ndarray], "Places"]]
    outer: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Places:
    """Where a law of one variable is looked at to see what it does between the settings: at the settings, at those
    of other groups that lie among them, and between. Its `curve` at all of them and its slopes (`lean`); the slopes at
    all places between (`between`) and at some of those (`some`), over the error of the less known of the
    two settings beside each. The errors are in those of a row that weighs 1; `sure`: a setting's own, and for the
    other places that of the better known setting beside each. `gaps`: from which of the places are open to
    the stretches between two settings that are (in groups, each after the group's place)."""

    curve: Callable[[np.ndarray], np.ndarray]
    lean: Callable[[np.ndarray], np.ndarray]
    between: Callable[[np.ndarray], np.ndarray]
    some: Callable[[np.ndarray], np.ndarray]
    gaps: Callable[[np.ndarray], np.ndarray]
    sure: np.ndarray


def _at_settings(law: Inside, cols: Sequence[np.ndarray], space: str, weights: np.ndarray, own: int,
                 others: Sequence[float] = (), rates: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None,
                 ) -> Optional[Settings]:
    """The Settings of a law of which `own` constants are told by these rows alone; `others`: the settings of the
    groups beside it. For counts and successes `rates`, the fitted constants, how much exposure or how many trials
    are behind each row, and whether they are successes: how far a curve is from the fitted one is then what the
    likelihood says (kepler.likelihoods.rates_apart), and no setting is known better than to one event. None for a law
    of several variables."""
    if len(cols) != 1:
        return None

    xs, place = np.unique(cols[0], return_inverse=True)
    weights = np.ravel(weights)
    with np.errstate(all="ignore"):
        top = np.max(weights)
        errors = 1.0 / np.sqrt(np.bincount(place, (weights / top) ** 2)) / top
    if rates is not None:
        fitted, size, chance = law.value_at([xs], rates[0]), np.bincount(place, np.ravel(rates[1])), rates[2]
        by_chance = size * fitted * (1.0 - fitted if chance else 1.0)
        errors = np.sqrt(np.maximum(by_chance, 1.0)) / size
    beside = np.setdiff1d(others, xs)
    beside = beside[(beside > xs[0]) & (beside < xs[-1])]
    linear = linear_in(*law.written[:2])

    def at(places, errors=1.0):
        return on_scale(lambda p: law.value_at([places], p), lambda p: law.slopes_at([places], p), 0.0,
                        np.ones(len(places)) / errors, space)

    def look(inner):
        between, some = _between(xs, lambda places: at(places)[0](inner))
        places, edge = np.concatenate([xs, beside, between]), len(xs) + len(beside)
        after = np.clip(np.searchsorted(xs, places), 1, len(xs) - 1)
        best, least = np.minimum(errors[after - 1], errors[after]), np.maximum(errors[after - 1], errors[after])
        best[: len(xs)] = errors

        def gaps(open_):
            closed = np.union1d(places[:edge][~open_[:edge]], xs[[0, -1]])
            there = np.setdiff1d(places[open_], closed)
            after = np.searchsorted(closed, there)
            return np.unique(np.column_stack([closed[after - 1], closed[after]]), axis=0)

        return Places(*at(places), at(between, least[edge:])[1], at(between[:some], least[edge:][:some])[1], gaps, best)

    seen, held = at(xs, errors)
    if rates is not None:
        def told(p):
            return rates_apart(fitted, law.value_at([xs], p), size, chance)

        def seen(p):
            return told(p)[0]

        def held(p):
            return told(p)[1][:, None] * law.slopes_at([xs], p)

    bent = tuple(j for j in range(len(law.written[1])) if j not in linear)
    return Settings(seen, held, bent, look if len(xs) >= max(own, 2) else None, law.outer)


@dataclass(frozen=True)
class Told:
    """What the data say of a law's constants (`_judged`): `root`, R with their covariance R R^T. Where they leave
    open how the curve goes that is of what they settle, and there are also: how many directions in the
    constants they say nothing of to first order (`loose`); the constants, a row each, of `others` that go
    through the settings as well as it does; and the `gaps` between two settings over which the data do not say how
    the curve goes, a row each (in groups, each after the group's place). `curves`: those others as the solver has
    them (in groups, of each)."""

    root: np.ndarray
    loose: int = 0
    others: Optional[np.ndarray] = None
    gaps: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    curves: Any = Curves()

    def beyond(self, params: np.ndarray) -> np.ndarray:
        """What the others, HELD errors away, add to the error of each constant; never more than leaves its
        square within what a double holds."""
        known = lengths(self.root.T)
        if self.others is None or not len(self.others):
            return np.zeros(len(params))
        with np.errstate(all="ignore"):
            far = np.max(np.abs(self.others - params), axis=0) / HELD
            far = np.where(far < _MOST, far, _MOST)
            return np.where(far > known, far * np.sqrt(1.0 - (known / far) ** 2), 0.0)

    def written(self, law, params) -> "Told":
        """The same of the constants as they are written (`params`), the law being as the solver saw it (`law`, an
        Inside); R has a column more for each constant that the others leave less known than the rest of R does."""
        with np.errstate(all="ignore"):
            told = dataclasses.replace(self, root=law.turn(params) @ self.root)
            if self.others is None:
                return told
            others = np.array([law.outer(one) for one in self.others]).reshape(-1, len(params))
            beyond = dataclasses.replace(told, others=others).beyond(np.asarray(params))
        return dataclasses.replace(told, root=np.column_stack([told.root, np.diag(beyond)[:, beyond > 0]]),
                                   others=others[np.all(np.isfinite(others), axis=1)], curves=law.curves(self.others))


def _judged(slopes, inner, s2: float, needed: Union[bool, np.ndarray], at: Optional[Settings] = None) -> Optional[Told]:
    """What the data say of a law's constants `inner`, from its slopes at the rows (a function of the constants,
    in units of one row's error over the root of s2), or None where they cannot be told
    apart. Where the law is `needed` (in groups: for each constant) it is looked at between its settings
    (`at`) as well: where the slopes there cannot say what the constants' errors are, the curves that go through the
    settings as well as it does say it, if they leave open how it goes between two of them; and where a constant
    runs away, that may be the law's limit (kepler.solve), if it does something there. A step has to
    lie somewhere, but the fall of a window that has not begun by the last setting is no part of what was
    seen."""
    k, here, error = len(inner), slopes(inner), math.sqrt(s2)
    root, needed = spread(here, s2), np.broadcast_to(needed, k) & (at is not None and at.places is not None)
    look = bool(np.any(needed)) and bool(np.all(np.isfinite(here)))
    # (where a limit can be told, a slope that is gone altogether is one; where it cannot, nothing is told by it)
    if root is not None and not out_of_reach(slopes, inner, lengths(root.T), GONE * (needed | (at is None))):
        places = _doubtful(at, inner, root, error, needed) if look and error < math.inf else None
        if places is None:
            return Told(root)
        others, open_ = _as_good(inner, root, np.zeros((k, 0)), needed, at, places, error)
        gaps = places.gaps(open_)
        if not len(gaps) and not np.any(_endless(others, inner, root) & needed):
            return Told(root)
        return None if np.any(_endless(others, inner, root) & ~needed) else Told(root, 0, others, gaps)
    if not look:
        return None

    def far(known):
        errors = lengths(known.T)
        return out_of_reach(slopes, inner, np.where(errors > 0, errors, np.inf))

    known, lost = limits(slopes, inner, here, error, far)
    if not known.shape[1] or not lost.shape[1]:
        return None
    places = at.places(inner)
    there = places.between(inner)
    there = np.where(np.isfinite(there), there, 0.0)  # (a place where a slope is not a number says nothing)
    if any(settled(places.between, inner, there, d, error) for d in lost.T):
        return None
    with np.errstate(all="ignore"):  # as far as the rows say to first order, or as is another curve altogether
        wide = lost * np.minimum(error / lengths(here @ lost), REACH * error / np.max(np.abs(there @ lost), axis=0))
    if np.any((lengths(wide.T) > lengths(known.T)) & ~needed):
        return None
    # (of several groups one may be at its limit, and in another the errors by the slopes not hold)
    doubt = _crooked(at, inner, known, error, needed)
    if np.any(doubt):
        with np.errstate(all="ignore"):
            lean = places.lean(inner)
            doubt &= np.any(lean[_unsure(lean, known, error, places)] != 0, axis=0)
    others, open_ = _as_good(inner, known, lost, needed, at, places, error, doubt)
    if np.any(_endless(others, inner, known) & ~needed):  # (it may be anything, and nothing shows it to be needed)
        return None
    return Told(known, lost.shape[1], others, places.gaps(open_))


def _endless(others: np.ndarray, inner, known: np.ndarray) -> np.ndarray:
    """For each constant whether it may be anything on one side, going by the other as-good curves: a hundred times its
    error by what the rows say of it (`known`) away."""
    if not len(others):
        return np.zeros(len(inner), dtype=bool)
    return np.max(np.abs(others - inner), axis=0) > 100.0 * HELD * lengths(known.T)


def _doubtful(at: Settings, inner, root, error: float, needed: np.ndarray) -> Optional[Places]:
    """The Places to look at a law whose errors by its slopes (`root`) do not hold (_crooked), and may hide that it is
    open how the curve goes between two settings (_unsure); or None."""
    if not np.any(_crooked(at, inner, root, error, needed)):
        return None
    with np.errstate(all="ignore"):
        places = at.places(inner)
        return places if np.any(_unsure(places.lean(inner), root, error, places)) else None


def _crooked(at: Settings, inner, root, error: float, needed: np.ndarray) -> np.ndarray:
    """For each constant whether the curve bends with it and its error by the slopes (`root`) does not hold: with it
    HELD errors off, and the others where they follow to first order, the law is not about HELD errors from the
    fitted curve at the settings."""
    fitted, sizes, out = at.seen(inner), lengths(root.T), np.zeros(len(inner), dtype=bool)
    with np.errstate(all="ignore"):
        for j in at.bent:
            if needed[j] and sizes[j] > 0:
                way = HELD * (root @ root[j]) / sizes[j]
                off = [float(lengths(((at.seen(there) - fitted) / error)[:, None])[0])
                       for there in (inner + way, inner - way)]
                out[j] = not all(HELD / _CROOKED < one < HELD * _CROOKED for one in off)
    return out


def _unsure(lean: np.ndarray, root, error: float, places: Places) -> np.ndarray:
    """At which places the curve is less well known than at the settings, going by its slopes there (`lean`): by half of
    CHANGES (at a setting its error is never more than the setting's own)."""
    return ~(lengths((lean @ root).T) <= CHANGES / 2.0 * error * places.sure)


def _as_good(inner, known, lost, needed, at: Settings, places: Places, error: float,
             doubt: Union[bool, np.ndarray] = True) -> Tuple[np.ndarray, np.ndarray]:
    """(other constants, a row each, with which a law goes through the settings as well as with those
    it was fitted with; at which of the `places` they leave open how the curve goes, by
    CHANGES errors), found by moving each constant that the curve bends with, and that has to do with what the data
    only bound (`lost`), is in `doubt`, or is far less known at one of the curves so found, away from its value
    (kepler.solve.walk), and from everywhere on the way those that the law is linear in as far as they go
    (_furthest). Of all those that differ the most from the fitted one: at some place, in some constant (also as it
    is written, where that is a number), or as the end of a way."""
    fitted, there = at.seen(inner), places.between(inner)
    there = np.where(np.isfinite(there), there, 0.0)
    with np.errstate(all="ignore"):
        most, at_settings = (np.max(np.abs(v), axis=0) / error for v in (there, at.held(inner)))
        share = most[:, None] * np.abs(lost)
        moving = np.any(share >= 1e-3 * np.max(share, axis=0), axis=1) | (most > 10.0 * at_settings)
        size = np.maximum(np.abs(inner), lengths(known.T))
        step = np.where((most > 0) & (most < np.inf), 1.0 / most, 1e-3 * size)
        own = np.maximum(size, step)
        step = np.maximum(step, own / REACH)
    moving = needed & (moving | doubt if lost.shape[1] else True)

    def apart(p):
        return (at.seen(p) - fitted) / error

    def lean(p):
        return np.vstack([at.held(p), places.some(p)]) / error

    found, ends = [], []

    def go(constants):
        for j, sign in itertools.product(constants, (1.0, -1.0)):
            found.extend(walk(apart, lean, inner, j, sign * step[j], own))
            ends.append(len(found) - 1)

    go([j for j in at.bent if moving[j]])
    # (where a step may be as sharp as can be, its place may seem known to a hundredth of what a smoother one leaves)
    roots = [spread(at.held(found[i]), error ** 2) for i in set(ends) if i >= 0]
    there = [lengths(root.T) > _CROOKED * lengths(known.T) for root in roots if root is not None]
    go([j for j in at.bent if there and needed[j] and not moving[j] and np.any(there, axis=0)[j]])
    if not found:
        return np.zeros((0, len(inner))), np.zeros(len(places.sure), dtype=bool)
    level = [i for i in range(len(inner)) if i not in at.bent]
    found += _furthest(found, apart, lambda p: at.held(p)[:, level] * own[level] / error, level, own)
    found, first = np.array(found), places.curve(inner)
    with np.errstate(all="ignore"):
        off = np.array([np.abs(places.curve(one) - first) for one in found])
        off = np.where(np.isnan(off), 0.0, off)
        sure = np.fmax(error * places.sure, lengths((places.lean(inner) @ known).T))
        open_ = np.max(off, axis=0) > CHANGES * sure
        written = np.array([at.outer(one) for one in found])
    finite = np.flatnonzero(np.all(np.isfinite(written), axis=1))
    keep = [*(i for i in ends if i >= 0), *np.argmax(off[:, ~open_], axis=0), *np.argmax(found, axis=0),
            *np.argmin(found, axis=0)]
    if len(finite):
        keep += [*finite[np.argmax(written[finite], axis=0)], *finite[np.argmin(written[finite], axis=0)]]
    return found[np.unique(keep).astype(int)], open_


def _furthest(found, apart, slopes, level: List[int], own: np.ndarray) -> List[np.ndarray]:
    """For each of the constants that a law is linear in (`level`) the constants, as good as the fitted ones, that take
    it furthest up and furthest down, all the others of its kind making up for it and the rest being those of one of
    `found`: how high a step is may hang on which side of a setting it lies. `apart`: how far a curve is from the
    fitted one at each setting, in errors; `slopes`: by how much more for `own` of each such constant."""
    best: Dict[Tuple[int, float], Tuple[float, np.ndarray, np.ndarray]] = {}
    for p in found if level else ():
        with np.errstate(all="ignore"):
            off, lean = apart(p), slopes(p)
        if not (np.all(np.isfinite(off)) and np.all(np.isfinite(lean))):
            continue
        none = max(0, len(level) - len(off))  # (fewer settings than such constants)
        size = lengths(lean)  # (beside a slope 1e24 times theirs nothing but rounding would be left of the others)
        size = np.where(size > 1e-100, size, 1.0)
        u, s, turned = np.linalg.svd(np.vstack([lean / size, np.zeros((none, len(level)))]), full_matrices=False)
        ways = turned.T / size[:, None] / np.maximum(s, 1e-100)  # (moving the curve by one error each)
        long = np.max(np.abs(ways), axis=0)
        ways = ways / np.maximum(long / REACH, 1.0)
        along = np.where(long < REACH, u.T @ np.append(off, np.zeros(none)), 0.0)
        left = HELD ** 2 - (off @ off - along @ along)  # what the curve may still move by
        if left <= 0:
            continue
        far, middle = lengths(ways.T), -ways @ along
        for (i, one), sign in itertools.product(enumerate(level), (1.0, -1.0)):
            to = sign * (p[one] + own[one] * (middle[i] + sign * math.sqrt(left) * far[i]))
            if (one, sign) not in best or to > best[one, sign][0]:
                there = p.copy()
                there[level] += own[level] * (middle + sign * math.sqrt(left) * (ways @ ways[i]) / far[i])
                best[one, sign] = to, p, there
    out = []
    for _, p, there in best.values():
        for part in (1.0, 0.75, 0.5, 0.25):  # (the likelihood of counts is not that of a straight line)
            with np.errstate(all="ignore"):
                one = p + part * (there - p)
                if lengths(apart(one)[:, None])[0] < 1.01 * HELD:
                    out.append(one)
                    break
    return out


def _only_bound(symbols, told: Optional[Told], groups: Sequence[str] = ()) -> str:
    """What to say of a law at its limit, from what the data say of the constants as they are written; nothing of
    any other."""
    if told is None or told.others is None:
        return ""
    known, beyond = told.root[:, : len(symbols) - told.loose], told.root[:, len(symbols) - told.loose:]
    # (a step's level is one of the constants that are told, though the others take it half as far again as its error
    # by the slopes; and where to first order all are told, only those are named that it says nothing of)
    more = 3.0 if told.loose else 10.0
    names = [str(s) for s, one in zip(symbols, lengths(beyond.T) > more * lengths(known.T)) if one]
    words = [f"the data only bound {', '.join(names)}: the curve is at its limit there"] if names else []
    where: Dict[str, List[str]] = {}
    for *of, low, high in sorted(told.gaps.tolist(), key=lambda gap: gap[-2:]):
        where.setdefault(f"between {low:.10g} and {high:.10g}", []).extend(groups[int(g)] for g in of)
    told_of = [gap + (f" in {', '.join(of)}" if len(of) < len(groups) else "") for gap, of in where.items()]
    return "; ".join([*words, *([f"the data do not say how it goes {' or '.join(told_of)}"] if where else [])])


def _squared(root: np.ndarray) -> Tuple[np.ndarray, bool]:
    """(the covariance R R^T, whether double precision holds it)."""
    with np.errstate(all="ignore"):
        out = root @ root.T
    held = bool(np.all(np.isfinite(out)) and np.all((np.diag(out) > 0) | ~np.any(root, axis=1)))
    return (out if held else np.full_like(out, np.inf)), held


def _errors(param_expr, symbols, variables, cols, params, target, weights, space, s2, needed=False, flat=False):
    """(the constants' covariance for a variance s2 of the weighted residuals; "" or why it cannot be
    given (OPEN, UNHELD); the middles it was worked out about; what the data say of the constants, or
    None): judged (_judged) and worked out with the law written about where its amplitudes are seen
    (kepler.refine.Inside), so that neither hangs on the unit of x, and turned back. `flat`: the data
    do not vary, and what they say of the shape of a term is nothing."""
    law, k = Inside(param_expr, symbols, _variable_symbols(variables), cols), len(symbols)
    law = law.where_seen(params, lambda law: on_scale(law.value, law.slopes, target, weights, space)[1])
    slopes, inner = on_scale(law.value, law.slopes, target, weights, space)[1], law.inner(params)
    told = _judged(slopes, inner, s2, needed, _at_settings(law, cols, space, weights, k))
    if told is None or (flat and _shapeless(slopes, inner, np.hypot(lengths(told.root.T), told.beyond(inner)))):
        return np.full((k, k), np.inf), OPEN, law.shifts, None
    told = told.written(law, params)
    cov, held = _squared(told.root)
    return cov, "" if held else UNHELD, law.shifts, told if held else None


def _kept(told: Optional[Told]) -> Dict[str, Any]:
    """What a Fit keeps of it."""
    if told is None:
        return {}
    return dict(spread=told.root, loose=told.loose, gaps=tuple((low, high) for low, high in told.gaps.tolist()),
                as_good=() if told.others is None else tuple(map(tuple, told.others.tolist())), curves=told.curves)


def _told_again(fit_result: Fit, told: Optional[Told]) -> Fit:
    """A law whose rows have other errors than those it was judged by, with what they say of its constants by their
    own (`told`; None, where they could not be told apart by those, leaves it as it is)."""
    if told is None or not _squared(told.root)[1]:
        return fit_result
    before = Told(fit_result.spread, fit_result.loose, np.array(fit_result.as_good) if fit_result.as_good else None,
                  np.array(fit_result.gaps).reshape(-1, 2))
    was, now = (_only_bound(fit_result.param_symbols, one) for one in (before, told))
    message = fit_result.message.removesuffix(f"; {was}") if was else fit_result.message
    return dataclasses.replace(fit_result, message=message + (f"; {now}" if now else ""), **_kept(told))


def judged_again(fit_result: Fit, x: np.ndarray, target: np.ndarray, per: np.ndarray) -> Fit:
    """A sound least-squares fit whose values (`target`, on the fit's scale) turn out to have the variances `per`: the
    constants stay, and what the data say of them is asked again."""
    law = fit_result.param_expression, list(fit_result.param_symbols), fit_result.variables, [x]
    with np.errstate(all="ignore"):
        weights = 1.0 / np.sqrt(per)
        left = float(np.sum((weights * (_on_link(fit_result, [x])[1] - target)) ** 2))
    if fit_result.ill_conditioned or not (np.all(np.isfinite(weights)) and math.isfinite(left)):
        return fit_result
    needed = _needed(target, weights, left, len(law[1]), True, 0.0)
    return _told_again(fit_result, _errors(*law, fit_result.params, target, weights, fit_result.space, 1.0, needed)[3])


def tallied_again(fit_result: Fit, x: np.ndarray, lik: Likelihood, per: Union[float, np.ndarray]) -> Fit:
    """A sound fit to counts or successes whose rows turn out to scatter `per` times as much as chance makes them (one
    number, or one for each), as `judged_again`."""
    if fit_result.ill_conditioned:
        return fit_result
    plain = Inside(fit_result.param_expression, fit_result.param_symbols, _variable_symbols(fit_result.variables), [x])
    gained = (2.0 * _null_nll(lik) - fit_result.neg2loglik) / float(np.mean(per))
    return _told_again(fit_result, _judged_counts(plain, lik, [x], fit_result.params, per, gained)[1])


def _judged_counts(plain: Inside, lik: Likelihood, cols, params, per, gained: float) -> Tuple[Inside, Optional[Told]]:
    """(a law of counts or successes written about where it is seen; what they say of its constants as they are
    written). `per`: how many times as much a row scatters as chance makes it; `gained`: by how much the law's
    -2 ln L is below that of one value, in those terms. Runs that are more alike than that (`per` under one) say
    no more of a rate at which next to nothing happens: none seen is none seen, and one would have been one."""
    k = len(params)
    about = plain.where_seen(params, lambda law: lambda p: weigh(lik, law.value(p))[:, None] * law.slopes(p))
    inner = about.inner(params)
    with np.errstate(all="ignore"):
        mu = about.value(inner)
        per = np.maximum(per, np.minimum(1.0, per + 1.0 - lik.by_chance(mu)))
        says = np.sqrt(lik.told(mu) / per)[:, None]
    needed = gained > (k - 1) * math.log(max(lik.n_obs, 2)) + 6.0
    at = _at_settings(about, cols, "linear", says, k, rates=(inner, lik.size / per, isinstance(lik, Binomial)))
    told = _judged(lambda p: says * about.slopes(p), inner, 1.0, needed, at)
    return about, None if told is None else told.written(about, params)


def _gaussian_summary(name, formula, expression, param_expr, symbols, params, variables, cols, y, weights,
                      space, weighted, absolute_sigma, inflate, ill, message) -> Fit:
    n = len(y)
    f = gradient_fn(param_expr, symbols, _variable_symbols(variables))[0](cols, params)
    target = np.log(y) if space == "log" else y
    with np.errstate(all="ignore"):
        f_space = np.where(f > 0, np.log(np.where(f > 0, f, 1.0)), np.nan) if space == "log" else f
        resid = (f_space - target) * weights
        rss = float(np.sum(resid ** 2))
    if not math.isfinite(rss):  # (a sum of squares past what a double holds is no fit either)
        what = "x" if variables == ("x",) else "row"
        positive = "" if space == "linear" else " (or not positive)"
        why = f"the fitted law is not finite at every {what}{positive}"
        if not np.all(np.isfinite(params)) or 0.0 in params:
            why = UNWRITTEN
        return _failed(name, formula, n, space, weighted, absolute_sigma, why, param_expr, symbols, params,
                       variables=variables)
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
    cov, why, middles, told = _errors(param_expr, symbols, variables, cols, params, target, weights, space, s2,
                                      needed, flat=ss_tot <= none)
    stderr = tuple(float(math.sqrt(v)) if v >= 0 else math.nan for v in np.diag(cov))
    bound = _only_bound(symbols, told)
    message += f"; {bound}" if bound else ""
    neg2 = rss if known else float(n * math.log(max(rss, none) / n))
    bic, aicc = information(neg2, n, k)

    return Fit(
        name=name, formula=formula, expression=expression,
        param_names=tuple(str(s) for s in symbols), params=tuple(params), stderr=stderr,
        covariance=cov, n=n, rmse=float(np.sqrt(np.mean((f - y) ** 2))), r2=float(r_squared(f, y)), rss=rss,
        r2_fit=float(r2_fit), bic=bic, space=space, weighted=weighted, absolute_sigma=absolute_sigma,
        ill_conditioned=bool(ill or why), success=True, message=message + (f"; {why}" if why else ""),
        middles=middles, **_kept(told),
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


def weigh(lik: Likelihood, mu: np.ndarray) -> np.ndarray:
    """What a unit of the law counts for in each row, were `mu` the truth: one over the row's error."""
    with np.errstate(all="ignore"):
        out = np.sqrt(lik.weight(mu, lik.extra_initial()))
    return np.where(np.isfinite(out), out, 0.0)


def overscatter(lik: Likelihood, mu: np.ndarray, deviance: float, settled: int) -> float:
    """How many times as much as chance makes them counts or successes scatter about a law (and never less than once):
    the deviance, over what chance would leave of it in the rows less one for each constant that the data settle (as
    many as `settled`). Where that is no more than a row's, it is taken for one."""
    by_chance = float(np.sum(lik.by_chance(mu))) - settled
    return max(1.0, deviance / max(by_chance, 1.0)) if math.isfinite(deviance) else 1.0


def _settled(sol) -> int:
    """How well a kepler.mle.Solution ended: 2 at a peak, 1 where it converged and some constant is not told,
    as at a limit, 0 where it stopped on the way."""
    return int(sol.converged) + int(sol.converged and not sol.singular)


def _no_further(amiss: Callable[[np.ndarray], float], params: np.ndarray, most: float) -> np.ndarray:
    """The constants of a law that has run along its limit, each in turn taken back towards nothing as far as it is as
    good there (`amiss` at `most`): a decay that is over before the second setting is so at any rate that is high
    enough, and one 180 powers of ten too high moves the curve nowhere. A constant that may as well be nothing is
    at no limit of that kind and stays."""
    params = params.copy()
    for j in np.flatnonzero(params):
        near, far, own = 0, 1000, params[j]
        while near < far:  # (how many times it can be halved)
            middle = (near + far + 1) // 2
            params[j] = own * 0.5 ** middle
            near, far = (middle, far) if amiss(params) <= most else (near, middle - 1)
        params[j] = own * 0.5 ** (near if near < 1000 else 0)
    return params


def climb(plain, seen_from, lik: Likelihood, starts, max_nfev, others=None):
    """`search` for the largest likelihood: (the law as it was written there, kepler.mle.Solution, whether its
    constants can be written out)."""
    lost: List[tuple] = []

    def attempt(law, start, most, again=False):
        sol = maximise(Model(law.value, law.slopes), lik, law.inner(start), max_iter=most, again=again)
        if not (sol.converged and sol.singular):
            return sol
        amiss = unlikely(law, sol.extra)
        there = _no_further(amiss, sol.params, sol.nll + 1e-3 * next_to_nothing(lik, sol.nll))
        return dataclasses.replace(sol, params=there, nll=amiss(there))

    def unlikely(law, extra):
        def amiss(p):
            with np.errstate(all="ignore"):
                mu = law.value(p)
                return lik.nll(mu, extra) if np.all(np.isfinite(mu)) else math.inf

        return amiss

    def written(law, sol):
        out = law.outer(sol.params)
        again = unlikely(law, sol.extra)(law.inner(out)) if np.all(np.isfinite(out)) else math.inf
        if math.isfinite(sol.nll) and not abs(again - sol.nll) <= next_to_nothing(lik, sol.nll):
            lost.append((law, sol))
            return False
        return True

    def pick(some, best=None):
        for law, sol in some:
            nearer = 0.0 if best is None else next_to_nothing(lik, best[1].nll)
            if best is None or sol.nll < best[1].nll - nearer or (
                    _settled(sol) > _settled(best[1]) and sol.nll < best[1].nll + nearer):
                best = law, sol
        return best

    def follow(ways, best=None):
        laws = ((law or seen_from(start), start) for law, start in ways)
        some = ((law, attempt(law, start, min(max_nfev, SECOND_TRY))) for law, start in laws)
        return pick((one for one in some if written(*one)), best)

    best = follow((None, p) for p in starts)
    if (best is None or _settled(best[1]) < 2) and plain.shifts:
        best = follow([(way, p) for p in starts for way in (plain, plain.as_it_stands())], best)
    if best is None:
        return *min(lost, key=lambda one: one[1].nll), False
    law, sol = best
    if not sol.converged:
        start = law.outer(sol.params) if math.isfinite(sol.nll) else starts[0]
        about = seen_from(start)  # (as in search: where the law is seen by then)
        one = attempt(about, start, max_nfev, True)
        law, sol = (about, one) if one.nll <= sol.nll and written(about, one) else (law, sol)
    for _ in starts[0]:
        if not math.isfinite(sol.nll) or _settled(sol) == 2:
            break
        back = _off_the_plateau(unlikely(law, sol.extra), sol.params, next_to_nothing(lik, sol.nll))
        one = sol if back is None else attempt(law, law.outer(back), max_nfev)
        if not (one.nll < sol.nll and written(law, one)):
            break
        sol = one
    if others is not None:
        astray = _settled(sol) < 2 or sol.nll > _null_nll(lik)
        ways = others(lambda p: unlikely(plain, sol.extra)(plain.inner(p)), astray)
        some = [one for p in ways if (one := follow([(None, p)])) is not None]
        law, sol = pick([one for one in some if astray or _settled(one[1]) == 2], (law, sol))
        most = 2.0 * sol.nll
        law, sol = pick([one for one in some if worth_it(most, 2.0 * one[1].nll, 0.0, len(lik), 0, True)],
                        (law, sol))  # (as in search)
    aside = min(lost, key=lambda one: one[1].nll, default=(law, sol))
    if aside[1].nll < sol.nll - CLEARLY * len(lik) - next_to_nothing(lik, sol.nll):
        return *aside, False
    if sol.converged and sol.singular:
        # The way out along a limit has no end, and gains nothing: where a start is as good, it stands.
        for one, start in ((one, p) for p in starts for one in (law, seen_from(p))):
            if unlikely(one, sol.extra)(one.inner(start)) <= sol.nll + next_to_nothing(lik, sol.nll):
                return one, dataclasses.replace(sol, params=one.inner(start)), True
    return law, sol, True


def _fit_likelihood(skeleton, law, variables, cols, lik: Likelihood, p0, inflate, max_nfev) -> Fit:
    n, observed = len(lik), lik.observed()
    name, formula, param_expr, symbols, starts, problem = _template(
        skeleton, law, variables, cols, observed, p0, count=lik.n if isinstance(lik, Binomial) else None)
    if problem:
        return _failed(name, formula, n, "linear", True, True, problem, param_expr, symbols, starts[0],
                       likelihood=lik.name, variables=variables, link=lik.link)
    plain = Inside(param_expr, symbols, _variable_symbols(variables), cols)

    def seen_from(start):
        return plain.where_seen(start, lambda law: lambda p: weigh(lik, law.value(p))[:, None] * law.slopes(p))

    null, told, given = _null_nll(lik), None, _given(law, p0)
    nowhere: List[List[float]] = []

    def beside(amiss, astray):
        count = weigh(lik, np.full(n, float(np.mean(observed))))
        if given == "text" or (given == "p0" and astray):  # (as in _least_squares)
            more = _other_literals(seen_from(starts[0]), starts[0], observed, count, "linear", amiss, astray)
            if more or law is None or given == "p0":
                return more
        if not astray or p0 is not None or min(map(amiss, starts)) < null:
            return []
        # (where x is counted from far away the guesses have no amplitude to go by; least squares needs none)
        there, _, why = _least_squares(param_expr, symbols, variables, cols, observed, count, "linear", starts,
                                       max_nfev)
        nowhere.extend([there] if why == UNWRITTEN else [])
        return [] if nowhere else [there]

    law_inside, sol, written = climb(plain, seen_from, lik, starts, max_nfev, beside)
    there = law_inside.outer(sol.params).tolist()
    if nowhere and not sol.converged:
        written, there = False, nowhere[0]
    if not (math.isfinite(sol.nll) and written):
        why, there = (sol.message, starts[0]) if written else (UNWRITTEN, there)
        return _failed(name, formula, n, "linear", True, True, why, param_expr, symbols, there,
                       likelihood=lik.name, variables=variables, link=lik.link)
    k, params = len(symbols), [float(v) for v in law_inside.outer(sol.params)]
    if not np.all(np.isfinite(params)):
        return _failed(name, formula, n, "linear", True, True, UNWRITTEN, param_expr, symbols, params,
                       likelihood=lik.name, variables=variables, link=lik.link)
    mu = law_inside.value(sol.params)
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
    scale, error_dof = overscatter(lik, mu, deviance, k) if inflate else 1.0, None
    if "log_spread" in lik.extra_names:
        # The spread was found from the same times, and is too small by what the law took up of it: as
        # for a least-squares fit, with a t of as many degrees of freedom as events are left.
        error_dof = float(max(lik.n_events - k, 0))
        scale = lik.n_events / error_dof if error_dof > 0 else math.inf
    if sol.converged and not lik.extra_names:
        about, told = _judged_counts(plain, lik, cols, params, scale, 2.0 * (null - nll) / scale)
        if inflate and told is not None and told.loose:
            scale = overscatter(lik, mu, deviance, k - told.loose)
            about, told = _judged_counts(plain, lik, cols, params, scale, 2.0 * (null - nll) / scale)
        told = told if sol.singular or (told is not None and told.others is not None) else None
    if told is not None:
        law_inside = about
        cov_full, _ = _squared(told.root)
    else:
        turn = np.eye(k + len(sol.extra))
        turn[:k, :k] = law_inside.turn(params)
        with np.errstate(all="ignore"):
            cov_full = sol.covariance * scale if math.isfinite(scale) else np.full_like(sol.covariance, np.inf)
            cov_full = turn @ cov_full @ turn.T if np.all(np.isfinite(cov_full)) else cov_full
    cov, bound = cov_full[:k, :k], _only_bound(symbols, told)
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
    open_ = sol.singular and told is None
    if open_:
        notes.append(OPEN)
    elif not np.all(np.isfinite(cov_full)) and math.isfinite(scale):
        notes.append(UNHELD)
    elif bound:
        notes.append(bound)
    unseen = getattr(lik, "n_events", 1) == 0  # the later the better, and no law is the best
    if unseen:
        notes.append("every time is only a lower bound: no event was seen")
    ill = bool(open_ or separated or unseen or not sol.converged or not np.all(np.isfinite(cov_full)))

    bic, aicc = information(2.0 * nll, lik.n_obs, k + len(nuisance))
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
        middles=law_inside.shifts, error_dof=error_dof, **_kept(told if np.all(np.isfinite(cov)) else None),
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


def _linked(fit_result: Fit, f: np.ndarray) -> np.ndarray:
    """Values of the law on its link scale."""
    link = _link(fit_result)
    with np.errstate(all="ignore"):
        # (A rate of nothing, as that of a step is long before it, and a probability of 0, or of 1 to the last
        # digit, are held to be next to nothing, or as near to 1 as a double holds.)
        some = f if fit_result.space == "log" else np.where(np.abs(f) < _NEXT_TO_NOTHING, _NEXT_TO_NOTHING, f)
        if link == "log":
            return np.log(some)
        if link == "logit":
            return np.log(some / np.where(f == 1, np.finfo(float).epsneg, 1.0 - f))
    return f


@functools.lru_cache(maxsize=256)
def _odds(param_expr: sympy.Expr, symbols: Tuple[sympy.Symbol, ...], variables: Tuple[sympy.Symbol, ...]):
    """gradient_fn of a chance's log odds, as a formula of their own; None where there is none."""
    try:
        top, below = sympy.fraction(sympy.together(param_expr))
        rest = sympy.expand(below - top)
        log, rest = (sympy.expand_log(sympy.log(part), force=True) for part in (top, rest))
        return gradient_fn(log - rest, symbols, variables)
    except Exception:  # (one that is no fraction, or that NumPy has no words for)
        return None


def _on_link(fit_result: Fit, cols: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(f, the law on its link scale, its gradient in the constants on that scale). Where a chance is 1 to nearly the
    last digit, 1 - f has none left to tell log odds of 60 +- 30 from certainty: there, and where it is next to nothing,
    their own formula does (_by_odds; of a law at its limit the other curves say it: loose_errors)."""
    value, grad = gradient_fn(fit_result.param_expression, fit_result.param_symbols,
                               _variable_symbols(fit_result.variables))
    params = list(fit_result.params)
    f = value(cols, params)
    g = grad(cols, params)
    link = _link(fit_result)
    with np.errstate(all="ignore"):
        some = f if fit_result.space == "log" else np.where(np.abs(f) < _NEXT_TO_NOTHING, _NEXT_TO_NOTHING, f)
        if link == "log":
            g = g / some[:, None]
        if link == "logit":
            g = g / (some * np.where(f == 1, np.finfo(float).epsneg, 1.0 - f))[:, None]
        centre = _linked(fit_result, f)
        blunt = np.flatnonzero((np.abs(1.0 - f) < math.exp(-_CERTAIN)) | (np.abs(f) < _NEXT_TO_NOTHING))
    if link == "logit" and len(blunt) and not at_its_limit(fit_result):
        open_, there, slopes = _by_odds(fit_result, [c[blunt] for c in cols])
        centre[blunt[open_]], g[blunt[open_]] = there[open_], slopes[open_]
    return f, centre, g


def _by_odds(fit_result: Fit, cols: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(whether a chance that is 0 or 1 to the last digit is not certain, its log odds, their slopes) at each place, by
    the formula of the odds. It is certain where it stays so with the constants up to six errors off, the way that takes
    the odds the most towards nothing: 2000 +- 1100 are, where they grow with a power of x that is not well known."""
    odds = _odds(fit_result.param_expression, tuple(fit_result.param_symbols), _variable_symbols(fit_result.variables))
    params, many = np.asarray(fit_result.params, dtype=np.float64), len(cols[0])
    if odds is None:
        return np.zeros(many, dtype=bool), np.zeros(many), np.zeros((many, len(params)))
    there, slopes = (part(cols, params) for part in odds)
    with np.errstate(all="ignore"):
        way = slopes @ fit_result.covariance
        way = way / np.sqrt(np.sum(way * slopes, axis=1))[:, None] * np.sign(there)[:, None]
        moved = np.array([odds[0](cols, (params - by * way).T) for by in np.arange(7.0)])
        certain = np.all(moved * np.sign(there) > _CERTAIN, axis=0)
    return np.isfinite(there) & np.all(np.isfinite(slopes), axis=1) & ~certain, there, slopes


def rate_of(chance: bool, centre: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(a probability, given its log odds, or a rate, given its log; how fast it goes with those: p (1 - p), with all
    its digits where p is 1 to the last one)."""
    with np.errstate(all="ignore"):
        if chance:
            return 1.0 / (1.0 + np.exp(-centre)), 1.0 / (1.0 + np.exp(-centre)) / (1.0 + np.exp(centre))
        return np.exp(centre), np.exp(centre)


def predict_covariance(fit_result: Fit, x: XData) -> Tuple[np.ndarray, np.ndarray]:
    """
    The fitted law at `x` on its link scale (log f for a log-space fit, a rate or a time; the
    log odds for a probability; f otherwise) and the covariance matrix of those values from
    the constants' covariance, G C G^T (the delta method). Predictions at several x share the
    constants, so their errors are correlated; a joint test of held-out measurements needs the
    whole matrix, not only the bands.

    Of a law at its limit, what the constants that the data only bound may move a prediction by (loose_errors) is
    on the diagonal alone, since a step that moves on does not take two places with it in
    proportion; and it is infinite where the data do not say how the curve goes (Fit.gaps).
    """
    cols, _ = _prediction_columns(fit_result, x)
    m = len(cols[0])
    if not fit_result.success:
        return np.full(m, np.nan), np.full((m, m), np.nan)
    _, centre, g = _on_link(fit_result, cols)
    with np.errstate(all="ignore"):
        seen, _ = directions(fit_result)
        if seen is not None or _held(fit_result):
            root = g @ (fit_result.spread if seen is None else seen)
            cov = root @ root.T
        else:
            cov = g @ fit_result.covariance @ g.T if fit_result.covariance.size else np.zeros((m, m))
        if seen is not None:
            cov = cov + np.diag(loose_errors(fit_result, cols, g) ** 2)
    return centre, cov


def own_scale(fit_result: Fit, x: XData) -> np.ndarray:
    """At which places the error that predict_covariance gives of a rate's log (of a chance's log odds) stands for that
    of the rate itself, over its slope there: where next to nothing is expected, give or take far more (more than
    WIDE), and a log says nothing. That is so of a law at its limit (loose_errors), and where the constants that the
    law is linear in leave it open by themselves, the others held: a line through counts may be at nothing where it
    begins, give or take one. Elsewhere it is the log that goes in proportion to the constants: a chance a long way
    beyond the data may be anything."""
    cols, _ = _prediction_columns(fit_result, x)
    if not fit_result.success:
        return np.zeros(len(cols[0]), dtype=bool)
    _, cov = predict_covariance(fit_result, x)
    return _of_itself(fit_result, _on_link(fit_result, cols)[2], np.sqrt(np.diag(cov)))


def _of_itself(fit_result: Fit, g: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """own_scale, for a law with the gradient `g` and the error `sd` at each place, on its link scale."""
    wide = np.isfinite(sd) & (sd > WIDE) & (fit_result.likelihood in ("binomial", "poisson"))
    if at_its_limit(fit_result) or not np.any(wide):
        return wide
    linear = linear_in(fit_result.param_expression, fit_result.param_symbols)
    bent = [i for i in range(fit_result.n_constants) if i not in linear]
    with np.errstate(all="ignore"):
        size = np.sqrt(np.diag(fit_result.covariance))
        cov, way = fit_result.covariance / size / size[:, None], (g * size)[:, linear]
        if not np.all(np.isfinite(cov)):
            return np.zeros(len(sd), dtype=bool)
        follow = np.linalg.pinv(cov[np.ix_(bent, bent)]) @ cov[np.ix_(bent, linear)]
        held = cov[np.ix_(linear, linear)] - cov[np.ix_(linear, bent)] @ follow
        return wide & (np.einsum("ij,jk,ik->i", way, held, way) > WIDE ** 2)


def as_good_at(fit_result: Fit, x: XData) -> np.ndarray:
    """The curves that go through the settings as well as a law at its limit does (Fit.curves), at `x` on its link
    scale, a row each; none for any other law."""
    cols, _ = _prediction_columns(fit_result, x)
    with np.errstate(all="ignore"):
        out = [_linked(fit_result, there) for there in _others(fit_result, cols)]
    return np.array(out).reshape(-1, len(cols[0]))


def _others(fit_result: Fit, cols: Sequence[np.ndarray]) -> List[np.ndarray]:
    """What each of those curves is at the settings `cols`."""
    return fit_result.curves.at(fit_result.param_expression, fit_result.param_symbols,
                                _variable_symbols(fit_result.variables), cols)


def loose_errors(fit_result: Fit, cols: Sequence[np.ndarray], g: np.ndarray) -> np.ndarray:
    """How much larger the error of a law at its limit is at each place, on its link scale, than the directions in
    its constants that the data settle make it (`g` being its gradient there): as large as the curves that go through
    the settings as well as it does (Fit.curves) are apart there, and infinite between two settings over which
    the data do not say how the curve goes (Fit.gaps). None of that can be told from the slopes: a step a hundred
    times too sharp has none on either side of where it happens to stand. For a rate that is next to nothing by one
    of the curves and not by the other it is more than WIDE, and so many times the rate that it comes to how far they
    are apart when it is told on the rate's own scale (predict, kepler.tallies)."""
    seen, _ = directions(fit_result)
    out = np.zeros(len(g))
    if seen is None:
        return out
    value, _ = gradient_fn(fit_result.param_expression, fit_result.param_symbols,
                           _variable_symbols(fit_result.variables))
    with np.errstate(all="ignore"):
        here = value(cols, list(fit_result.params))
        centre = _linked(fit_result, here)
        tallied = fit_result.likelihood in ("binomial", "poisson")
        slope = rate_of(fit_result.likelihood == "binomial", centre)[1] if tallied else None
        for there in _others(fit_result, cols):
            apart = np.abs(_linked(fit_result, there) - centre) / HELD
            if slope is not None:
                apart = np.where(apart > WIDE, np.fmax(np.abs(there - here) / slope / HELD, 1.01 * WIDE), apart)
            out = np.fmax(out, apart)
        known = lengths((g @ seen).T)
        out = np.where(out > known, out * np.sqrt(1.0 - np.where(out < np.inf, known / out, 0.0) ** 2), 0.0)
    for low, high in fit_result.gaps:
        near = 1e-9 * (high - low)
        out = np.where((cols[0] > low + near) & (cols[0] < high - near), np.inf, out)
    return out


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
    """Whether the law is proportional to this constant, f = c g(x, the others): linear in it, and 0 where it is 0."""
    return symbol not in sympy.diff(param_expr, symbol).free_symbols and param_expr.subs(symbol, 0) == 0


def intervals(fit_result: Fit, level: float = 0.95) -> Dict[str, Tuple[float, float]]:
    """Each constant's `level` confidence interval, as (low, high).

    Usually value +- q stderr, with the quantile predict() uses. There are two exceptions, and both
    are the a of a*x**b or a*exp(b*x). In a fit on the log scale of a law that is proportional to it,
    the data inform log a, not a, so its interval is a exp(+-q stderr / a), which is not symmetric
    about a and never crosses zero. In any other fit the data inform the term's size in the middle
    of the data and its exponent, and a, its value where x is 1 (or 0), is the one carried there by
    the other: the interval is all that a can be while those two are within q standard errors
    (jointly) of their values. Where the data lie about x = 1 that is value +- q stderr; far from it
    the symmetric interval missed the true value in up to 3 of 10 cases, by the unit of x. In a law with
    more to it than that term, a level for one, which makes up for much of what the two do, it is no
    narrower than value +- q stderr on either side."""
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
            low, high = value - q * error, value + q * error
            if name in carried:
                alone = _proportional(fit_result.param_expression, symbol)
                low, high = carried[name] if alone else (min(low, carried[name][0]), max(high, carried[name][1]))
            out[name] = low, high
    return out


def _carried(fit_result: Fit, q: float) -> Dict[str, Tuple[float, float]]:
    """The interval of each constant that stands for a term's size far from the data (intervals); none for a
    law at its limit, whose errors say how far each constant goes by itself."""
    if not fit_result.middles or not np.all(np.isfinite(fit_result.covariance)) or not math.isfinite(q) or (
            at_its_limit(fit_result)):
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
            ends = fit_result.params[j] * ends
        ends = ends[~np.isnan(ends)]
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
        if at_its_limit(fit_result):
            sd = np.hypot(lengths((g @ directions(fit_result)[0]).T), loose_errors(fit_result, cols, g))
        elif _held(fit_result):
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
            own, wide = q * sd * rate_of(chance, centre)[1], _of_itself(fit_result, g, sd)
            low = np.where(wide, np.maximum(f - own, 0.0), low)
            high = np.where(wide, np.minimum(f + own, 1.0) if chance else f + own, high)
        low, high = np.minimum(low, f), np.maximum(high, f)  # (a chance of 1 to the last digit has no log odds)
    if scalar:
        return float(f[0]), float(low[0]), float(high[0])
    return f, low, high
