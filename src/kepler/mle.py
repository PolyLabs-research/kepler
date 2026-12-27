"""
mle.py - Maximum likelihood for a law: its constants, their covariance, and -ln L.

A `Model` is a law evaluated over bound data: mu(params) at every row and the Jacobian
d mu / d params. `maximise` minimises a likelihood's -ln L (kepler.likelihoods) over the law's
constants and the likelihood's nuisance constants (a log-normal's spread). Every constant is
worked with in its natural unit, the change in it that the data would just notice (one over the
root of its information), so that a slope of 30 and a threshold of 0.3 move alike and nothing
depends on the unit of x, of a time or of an exposure:

1. BFGS (scipy) from the starting constants, with the analytic gradient J^T (d nll / d mu);
2. damped Newton steps (Levenberg-Marquardt) on the information matrix to finish: Fisher's
   expected information J^T W J where the likelihood has one, otherwise the derivative of the
   analytic gradient by central differences;
3. the covariance is the inverse information at the solution. What the data say of the constants is
   judged as kepler.solve judges a least-squares fit: where the information is singular (its
   smallest eigenvalue, after scaling to unit diagonal, below 1e-12 of its largest, the square of
   solve.TOLD_APART), or a constant's error says nothing (solve.out_of_reach), some constant is not
   identifiable from these data, or the law is at its limit in it (kepler.fitting asks which), and
   `singular` says so; the covariance is infinite in the first case.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from kepler.likelihoods import Likelihood
from kepler.solve import GONE, TOLD_APART, lengths, out_of_reach

SINGULAR = 1.0 / TOLD_APART ** 2
_STEP = 1e-4  # of a constant's natural unit, for the information by differences


@dataclass
class Model:
    """mu at every row and d mu / d params (rows x constants), as functions of the constants."""

    value: Callable[[np.ndarray], np.ndarray]
    jacobian: Callable[[np.ndarray], np.ndarray]


@dataclass
class Solution:
    params: np.ndarray
    extra: np.ndarray
    nll: float
    covariance: np.ndarray  # over the law's constants, then the nuisance constants
    singular: bool
    converged: bool
    message: str


def next_to_nothing(lik: Likelihood, nll: float) -> float:
    """By how much two values of -ln L may differ and be the same: a millionth of one for each row (and not
    for each of the million trials that may lie behind it), and what rounding does to the sum."""
    return 1e-6 * max(len(lik), 1) + (_ROUNDING * abs(nll) if math.isfinite(nll) else 0.0)


_ROUNDING = 1e-15


class _Objective:
    """-ln L and its gradient over (law constants, nuisance constants), each in its natural unit
    `sizes`: u = theta / sizes."""

    def __init__(self, model: Model, lik: Likelihood, k: int):
        self.model, self.lik, self.k = model, lik, k
        self.rows = max(float(len(lik)), 1.0)
        self.sizes = np.ones(k + len(lik.extra_names))

    def rescale(self, theta: np.ndarray) -> np.ndarray:
        """Take the natural units at `theta`; returns it in them."""
        params, extra = theta[: self.k], theta[self.k:]
        with np.errstate(all="ignore"):
            weight = np.sqrt(self.lik.weight(self.model.value(params), extra))
            size = 1.0 / lengths(weight[:, None] * self.model.jacobian(params))
        own = np.where(params != 0, np.abs(params), 1.0)
        self.sizes = np.concatenate([np.where(np.isfinite(size) & (size > 0), size, own), self.lik.extra_sizes()])
        return theta / self.sizes

    def slopes(self, params: np.ndarray, at: np.ndarray, extra: np.ndarray) -> np.ndarray:
        """The law's slopes at `params`, each row weighed by what it says at the constants `at`."""
        with np.errstate(all="ignore"):
            mu = self.model.value(at)
            weight = self.lik.told(mu)
            weight = self.lik.weight(mu, extra) if weight is None else weight
            return np.sqrt(weight)[:, None] * self.model.jacobian(params)

    def __call__(self, u: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        theta = u * self.sizes
        params, extra = theta[: self.k], theta[self.k:]
        with np.errstate(all="ignore"):
            mu = self.model.value(params)
            if not np.all(np.isfinite(mu)):
                return math.inf, None
            value = self.lik.nll(mu, extra)
            if not math.isfinite(value):
                return math.inf, None
            d_mu, d_extra = self.lik.gradient(mu, extra)
            jac = self.model.jacobian(params)
            grad = np.concatenate([jac.T @ d_mu, np.asarray(d_extra, dtype=np.float64)]) * self.sizes
        if not np.all(np.isfinite(grad)):
            return math.inf, None
        return float(value), grad

    def information(self, u: np.ndarray, for_errors: bool = False) -> Optional[np.ndarray]:
        """The information matrix at u: as the solver's steps need it, or for the constants' errors
        (Likelihood.told)."""
        theta = u * self.sizes
        with np.errstate(all="ignore"):
            if len(theta) == self.k:
                w = (self.lik.told if for_errors else self.lik.fisher)(self.model.value(theta))
                if w is not None:
                    jac = self.model.jacobian(theta) * self.sizes
                    info = jac.T @ (w[:, None] * jac)
                    return info if np.all(np.isfinite(info)) else None
            m = len(u)
            info = np.zeros((m, m))
            for j in range(m):
                h = max(_STEP, 1e-12 * abs(u[j]))
                up, down = u.copy(), u.copy()
                up[j] += h
                down[j] -= h
                _, g_up = self(up)
                _, g_down = self(down)
                if g_up is None or g_down is None:
                    return None
                info[:, j] = (g_up - g_down) / (up[j] - down[j])
            info = 0.5 * (info + info.T)
        return info if np.all(np.isfinite(info)) else None


def _bfgs(obj: _Objective, u0: np.ndarray, max_iter: int) -> np.ndarray:
    def finite(u):
        value, grad = obj(u)
        return (1e300, np.zeros_like(u)) if grad is None else (value, grad)

    with np.errstate(all="ignore"):
        res = minimize(finite, u0, jac=True, method="BFGS", options={"maxiter": max_iter, "gtol": 1e-9})
    value, _ = obj(res.x)
    start, _ = obj(u0)
    return res.x if value <= start else u0


def _newton(obj: _Objective, u: np.ndarray, iterations: int = 200) -> Tuple[np.ndarray, bool]:
    """Damped Newton steps from u: (where they end, whether that is a peak: whether a whole step from there
    has next to nothing to gain)."""
    value, grad = obj(u)
    if grad is None:
        return u, False

    def step_from(u, grad, damping):
        info = obj.information(u)
        if info is None:
            return None
        diag = np.maximum(np.abs(np.diag(info)), 1e-300)
        try:
            return np.linalg.solve(info + damping * np.diag(diag), -grad)
        except np.linalg.LinAlgError:
            return np.full(len(u), np.nan)

    damping, idle = 1e-6, 0
    for _ in range(iterations):
        step = step_from(u, grad, damping)
        if step is None:
            return u, False
        noise = _ROUNDING * abs(value)
        if 0 <= float(-grad @ step) < 1e-14 * obj.rows + (noise if damping <= 1e-6 else 0.0):
            return u, True
        new = u + step
        new_value, new_grad = obj(new)
        idle = 0 if new_grad is not None and new_value < value - noise else idle + 1
        if new_grad is not None and new_value <= value + noise:
            done = value - new_value <= 1e-13 * obj.rows + noise
            u, value, grad = new, new_value, new_grad
            damping = max(damping / 10.0, 1e-12)
            if done and np.all(np.abs(step) <= 1e-6):
                return u, True
        else:
            damping *= 10.0
        if damping > 1e12 or idle >= _IDLE:
            break
    step = step_from(u, grad, 1e-6)
    # (much less than would matter: along a valley without an end many such steps add up)
    return u, step is not None and bool(
        0 <= float(-grad @ step) < 1e-10 * obj.rows + 100.0 * _ROUNDING * abs(value))


_IDLE = 20  # steps that gain nothing: so many it takes from the least damping to the most


def _invert(info: Optional[np.ndarray], m: int) -> Tuple[np.ndarray, bool]:
    if m == 0:
        return np.zeros((0, 0)), False
    if info is None or not np.all(np.isfinite(info)):
        return np.full((m, m), np.inf), True
    d = np.sqrt(np.maximum(np.abs(np.diag(info)), 1e-300))
    scaled = info / np.outer(d, d)
    vals, vecs = np.linalg.eigh(scaled)
    if vals[0] <= SINGULAR * max(vals[-1], 1e-300):
        return np.full((m, m), np.inf), True
    inv = (vecs / vals) @ vecs.T
    return inv / np.outer(d, d), False


def maximise(model: Model, lik: Likelihood, p0: Sequence[float],
             extra0: Optional[Sequence[float]] = None, max_iter: int = 2000, again: bool = True) -> Solution:
    """The constants (and nuisance constants) that maximise the likelihood, from p0. `again`: a second
    start is tried where the first does not end at a peak."""
    k = len(p0)
    extra0 = list(lik.extra_initial() if extra0 is None else extra0)
    theta0 = np.array([*p0, *extra0], dtype=np.float64)
    obj = _Objective(model, lik, k)
    start, _ = obj(theta0)
    if not math.isfinite(start):
        return Solution(theta0[:k], theta0[k:], math.inf, np.full((len(theta0),) * 2, np.inf), False, False,
                        "the law is not finite at the starting constants")

    def finish(theta):
        """BFGS from here, then Newton's steps, each in the natural units of where it starts."""
        theta = _bfgs(obj, obj.rescale(theta), max_iter) * obj.sizes
        u, converged = _newton(obj, obj.rescale(theta))
        return u * obj.sizes, converged

    theta, converged = finish(theta0)
    if not converged and again:
        # A second start: Nelder-Mead is slow but ignores a misleading gradient.
        u0 = obj.rescale(theta0)
        simplex = np.vstack([u0, u0 + np.diag(np.maximum(0.05 * np.abs(u0), 1.0))])
        with np.errstate(all="ignore"):
            res = minimize(lambda u: obj(u)[0], u0, method="Nelder-Mead",
                           options={"maxiter": 200 * len(theta0), "xatol": 1e-10, "fatol": 1e-12,
                                    "initial_simplex": simplex})
        other, other_ok = finish(res.x * obj.sizes)
        obj.sizes = np.ones(len(theta0))
        here, there = obj(theta)[0], obj(other)[0]
        tol = 1e-3 * next_to_nothing(lik, here)
        if there < here - tol or (other_ok and there <= here + tol):
            theta, converged = other, other_ok
    u = obj.rescale(theta)
    value, _ = obj(u)
    cov, singular = _invert(obj.information(u, for_errors=True), len(theta))
    with np.errstate(all="ignore"):
        cov = cov * obj.sizes[:, None] * obj.sizes
        errors = np.sqrt(np.diag(cov))[:k]
    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0):
        cov, singular = np.full_like(cov, np.inf), True
    elif k:
        singular = singular or out_of_reach(lambda p: obj.slopes(p, theta[:k], theta[k:]), theta[:k], errors,
                                            0.0 if len(theta) > k else GONE)
    message = "converged" if converged else "stopped before converging"
    return Solution(theta[:k], theta[k:], float(value), cov, singular, converged, message)
