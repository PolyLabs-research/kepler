"""fit() and predict() against synthetic data whose true law is known."""
import math

import numpy as np
import pytest
from scipy.optimize import curve_fit

from kepler import fit, predict, predict_covariance

L = np.array([6, 8, 10, 12, 16, 20, 24, 32, 40], dtype=float)


def power_data(seed=1, noise=0.03):
    rng = np.random.default_rng(seed)
    y = 27.0 * L ** 0.35 * (1 + noise * rng.standard_normal(len(L)))
    return y, noise * y


def test_power_law_constants_and_errors_match_curve_fit():
    y, sigma = power_data()
    result = fit("power", L, y, sigma=sigma)
    assert result.success and not result.ill_conditioned
    popt, pcov = curve_fit(lambda x, a, b: a * x ** b, L, y, p0=[20, 0.4], sigma=sigma)
    assert result.params == pytest.approx(tuple(popt), rel=1e-6)
    assert result.stderr == pytest.approx(tuple(np.sqrt(np.diag(pcov))), rel=1e-4)
    assert result.param_names == ("a", "b")
    assert result.value("b") == pytest.approx(0.35, abs=3 * result.error("b"))
    assert result.n == len(L) and result.dof == len(L) - 2


def test_absolute_sigma_matches_curve_fit():
    y, sigma = power_data(seed=2)
    result = fit("power", L, y, sigma=sigma, absolute_sigma=True)
    _, pcov = curve_fit(lambda x, a, b: a * x ** b, L, y, p0=[20, 0.4], sigma=sigma, absolute_sigma=True)
    assert result.stderr == pytest.approx(tuple(np.sqrt(np.diag(pcov))), rel=1e-4)


def test_unweighted_fit_matches_curve_fit():
    y, _ = power_data(seed=3)
    result = fit("power", L, y)
    popt, pcov = curve_fit(lambda x, a, b: a * x ** b, L, y, p0=[20, 0.4])
    assert result.params == pytest.approx(tuple(popt), rel=1e-6)
    assert result.stderr == pytest.approx(tuple(np.sqrt(np.diag(pcov))), rel=1e-4)
    assert not result.weighted and result.rss == pytest.approx(result.rmse ** 2 * len(L))
    assert result.r2_fit == pytest.approx(result.r2)


def test_weights_pull_the_fit_toward_precise_points():
    x = np.arange(1.0, 11.0)
    y = 2.0 * x + 1.0
    y[-1] += 8.0  # one bad point
    loose = np.ones_like(x)
    loose[-1] = 100.0
    plain = fit("linear", x, y)
    weighted = fit("linear", x, y, sigma=loose)
    assert abs(weighted.value("a") - 2.0) < abs(plain.value("a") - 2.0) / 10
    assert weighted.weighted


def test_log_space_fit_of_multiplicative_noise():
    rng = np.random.default_rng(4)
    x = np.geomspace(4, 512, 12)
    y = 3.0 * x ** 1.5 * np.exp(0.05 * rng.standard_normal(len(x)))
    result = fit("power", x, y, space="log")
    assert result.space == "log"
    assert result.value("b") == pytest.approx(1.5, abs=4 * result.error("b"))
    _, low, high = predict(result, x)
    assert np.all(low > 0) and np.all(high > low)


def test_custom_skeleton_fits_float_literals():
    y, _ = power_data(seed=5, noise=0.0)
    result = fit("20.0*x**0.5", L, y)
    assert result.success and result.r2 == pytest.approx(1.0)
    assert result.param_names == ("c0", "c1")
    assert sorted(result.params) == pytest.approx([0.35, 27.0], rel=1e-6)
    assert "x**0.35" in result.equation


def test_zero_constant_in_skeleton_is_refused():
    with pytest.raises(ValueError, match="zero constant"):
        fit("0.0 + 1.0*x", L, L)
    with pytest.raises(ValueError, match="other than x"):
        fit("a*x", L, L)
    with pytest.raises(ValueError, match="no Float constants"):
        fit("x**2", L, L)


@pytest.mark.parametrize("kwargs, message", [
    ({"x": [1.0, 2.0], "y": [1.0]}, "values but y has"),
    ({"x": [1.0, np.nan], "y": [1.0, 2.0]}, "finite"),
    ({"x": [1.0, 2.0], "y": [1.0, 2.0], "sigma": [1.0, 0.0]}, "sigma"),
    ({"x": [1.0, 2.0], "y": [1.0, -2.0], "space": "log"}, "y > 0"),
    ({"x": [1.0, 2.0], "y": [1.0, 2.0], "space": "loglog"}, "space"),
])
def test_malformed_input_raises(kwargs, message):
    with pytest.raises(ValueError, match=message):
        fit("linear", **kwargs)


def test_law_outside_its_domain_is_a_failed_fit_not_an_error():
    result = fit("logarithmic", [0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    assert not result.success and "x > 0" in result.message
    assert math.isnan(result.bic)


def test_too_few_points_gives_infinite_errors():
    result = fit("linear", [1.0, 2.0], [3.0, 5.0])
    assert result.success and result.dof == 0
    assert all(math.isinf(e) for e in result.stderr)


def test_unidentifiable_constants_are_flagged():
    # Every x the same: slope and intercept cannot be told apart.
    result = fit("linear", [3.0, 3.0, 3.0, 3.0], [1.0, 1.1, 0.9, 1.0])
    assert result.ill_conditioned
    assert "not identifiable" in result.message


def test_predict_band_covers_the_true_curve_at_the_stated_rate():
    rng = np.random.default_rng(6)
    x_new = np.array([48.0, 64.0, 96.0])
    truth = 27.0 * x_new ** 0.35
    trials, hits = 400, 0
    for _ in range(trials):
        y = 27.0 * L ** 0.35 + 1.5 * rng.standard_normal(len(L))
        result = fit("power", L, y)
        _, low, high = predict(result, x_new, level=0.95)
        hits += int(np.all((low <= truth) & (truth <= high)))
    # Joint coverage of three correlated points is a little under 95% each.
    assert 0.85 <= hits / trials <= 0.99


def test_predict_scalar_and_level():
    y, sigma = power_data(seed=7)
    result = fit("power", L, y, sigma=sigma)
    centre, low, high = predict(result, 64.0)
    assert isinstance(centre, float) and low < centre < high
    _, low99, high99 = predict(result, 64.0, level=0.99)
    assert low99 < low and high99 > high
    with pytest.raises(ValueError):
        predict(result, 64.0, level=1.5)


def test_to_dict_is_json_ready():
    import json

    y, sigma = power_data(seed=8)
    data = fit("power", L, y, sigma=sigma).to_dict()
    json.dumps(data)
    assert set(data["params"]) == {"a", "b"} and data["formula"] == "a*x**b"
    failed = fit("logarithmic", [0.0, 1.0], [1.0, 2.0]).to_dict()
    json.dumps(failed)
    assert failed["bic"] is None and failed["success"] is False


@pytest.mark.parametrize("space", ["linear", "log"])
def test_predict_covariance_matches_the_band(space):
    from scipy import stats

    y, sigma = power_data(seed=9)
    result = fit("power", L, y, sigma=sigma, space=space)
    x_new = np.array([48.0, 64.0, 128.0])
    centre, cov = predict_covariance(result, x_new)
    assert cov.shape == (3, 3) and np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > -1e-12)
    f, low, high = predict(result, x_new)
    q = stats.t.ppf(0.975, result.dof)
    if space == "log":
        assert np.allclose(centre, np.log(f))
        assert np.allclose(np.log(high) - centre, q * np.sqrt(np.diag(cov)))
    else:
        assert np.allclose(centre, f)
        assert np.allclose(high - f, q * np.sqrt(np.diag(cov)))
    # Neighbouring predictions share the constants: strongly correlated.
    corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    assert corr > 0.9


def test_inflate_never_narrows_the_stated_errors():
    y, sigma = power_data(seed=10, noise=0.0)  # exact data: the reduced chi-square is ~0
    scaled = fit("power", L, y, sigma=0.03 * y)
    absolute = fit("power", L, y, sigma=0.03 * y, absolute_sigma=True)
    inflated = fit("power", L, y, sigma=0.03 * y, absolute_sigma=True, inflate=True)
    assert scaled.error("b") < 1e-6 * absolute.error("b")
    assert inflated.error("b") == pytest.approx(absolute.error("b"))
    assert inflated.error_scale == 1.0

    rng = np.random.default_rng(12)
    noisy = 27.0 * L ** 0.35 * (1 + 0.09 * rng.standard_normal(len(L)))  # 3x the stated error
    absolute = fit("power", L, noisy, sigma=0.03 * noisy, absolute_sigma=True)
    inflated = fit("power", L, noisy, sigma=0.03 * noisy, absolute_sigma=True, inflate=True)
    assert inflated.error_scale > 1.0
    assert inflated.error("b") == pytest.approx(absolute.error("b") * np.sqrt(inflated.error_scale))


def test_a_law_whose_residuals_start_large_still_converges():
    """NIST's MGH10 model from its first start, on data made from its certified constants: the
    residuals at the start are about 1e7, which an absolute clip at 1e6 flattened into a fit that
    stopped where it began and called itself a success."""
    from kepler import Law

    x = np.arange(50.0, 130.0, 5.0)
    truth = (5.6096364710e-03, 6.1813463463e03, 3.4522363462e02)
    y = truth[0] * np.exp(truth[1] / (x + truth[2]))
    law = Law("mgh10", "b1*exp(b2/(x+b3))", ("b1", "b2", "b3"), "", lambda x=None, y=None: [2, 4e5, 2.5e4])
    result = fit(law, x, y, p0=[2.0, 4.0e5, 2.5e4])
    assert result.success and not result.ill_conditioned
    assert result.params == pytest.approx(truth, rel=1e-6)


def test_a_fit_that_runs_out_of_evaluations_says_so():
    x = np.linspace(1.0, 10.0, 12)
    y = 2.0 * x ** 1.5
    for kwargs in ({"p0": [1.0, 1.0]}, {}):
        result = fit("power", x, y + 0.01 * np.sin(x), max_nfev=1, **kwargs)
        assert result.ill_conditioned and "evaluation limit" in result.message


def _line_with_errors_in_x(rng, n=15, sx=0.4, sy=0.3):
    x_true = np.linspace(0.0, 10.0, n)
    x = x_true + sx * rng.standard_normal(n)
    y = 1.0 + 0.8 * x_true + sy * rng.standard_normal(n)
    return x, y, sx, sy


def test_errors_in_x_give_the_straight_line_maximum_likelihood():
    """For a line with errors in both, the maximum-likelihood fit minimises
    sum (y - a x - b)^2 / (sy^2 + a^2 sx^2), found here by another route (Nelder-Mead)."""
    from scipy.optimize import minimize

    x, y, sx, sy = _line_with_errors_in_x(np.random.default_rng(2))
    result = fit("linear", x, y, sigma=sy, sigma_x=sx, absolute_sigma=True)

    def objective(p):
        return float(np.sum((y - p[0] * x - p[1]) ** 2 / (sy ** 2 + p[0] ** 2 * sx ** 2)))

    best = minimize(objective, [0.8, 1.0], method="Nelder-Mead",
                    options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000}).x
    assert result.params == pytest.approx(tuple(best), rel=1e-6)
    assert result.rss == pytest.approx(objective(best), rel=1e-8)
    ignoring = fit("linear", x, y, sigma=sy, absolute_sigma=True)
    assert abs(ignoring.value("a") - best[0]) > 1e-3  # leaving the x errors out changes the answer


def test_with_errors_in_x_a_true_line_passes_its_goodness_of_fit_as_often_as_it_should():
    from scipy import stats

    rng = np.random.default_rng(9)
    with_x = without = 0
    trials = 300
    for _ in range(trials):
        x, y, sx, sy = _line_with_errors_in_x(rng)
        a = fit("linear", x, y, sigma=sy, sigma_x=sx, absolute_sigma=True)
        b = fit("linear", x, y, sigma=sy, absolute_sigma=True)
        with_x += stats.chi2.sf(a.rss, a.dof) < 0.05
        without += stats.chi2.sf(b.rss, b.dof) < 0.05
    assert 0.02 <= with_x / trials <= 0.09
    assert without / trials > 0.5  # x errors left out: the line looks wrong most of the time


def test_errors_in_x_on_the_log_scale_and_at_held_out_points():
    from kepler import effective_sigma, heldout_statistic

    rng = np.random.default_rng(4)
    x_true = np.array([2.0, 3.0, 5.0, 8.0, 13.0, 21.0])
    sx = 0.05 * x_true
    x = x_true + sx * rng.standard_normal(len(x_true))
    y = 3.0 * x_true ** 1.5 * (1 + 0.02 * rng.standard_normal(len(x_true)))
    result = fit("power", x, y, sigma=0.02 * y, sigma_x=sx, space="log", absolute_sigma=True)
    assert result.success and abs(result.value("b") - 1.5) < 0.1
    new_x = np.array([30.0, 40.0])
    sigma_new = 0.02 * 3.0 * new_x ** 1.5
    eff = effective_sigma(result, new_x, sigma_new, 0.05 * new_x)
    # on the log scale: sqrt((sigma / f)^2 + (b * 0.05)^2), f the fitted law, b its exponent
    fitted = result.value("a") * new_x ** result.value("b")
    assert eff == pytest.approx(np.hypot(sigma_new / fitted, result.value("b") * 0.05), rel=1e-4)
    centre, cov = predict_covariance(result, new_x)
    test = heldout_statistic(centre, cov, centre, [1, 1], None, None, variances=eff ** 2)
    assert test.p == pytest.approx(1.0) and test.reference == "chi2"
    with pytest.raises(ValueError, match="needs sigma"):
        fit("power", x, y, sigma_x=sx)


# --- the right valley -----------------------------------------------------------------------------

def test_a_curve_that_leaves_its_level_is_a_relaxation_too():
    """c + a exp(-x/tau) with tau below zero. Between it and one that settles lies a straight line,
    where c and a are infinite, and a fit that starts on the wrong side ends there."""
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 10.0, 12)
    for c, a, tau in ((2.0, 0.05, -2.5), (2.0, -0.05, -2.5), (30.0, 5.0, -8.0), (2.0, 4.0, 2.5), (2.0, -1.5, 0.4)):
        y = c + a * np.exp(-x / tau)
        f = fit("relaxation", x, y + 0.01 * np.ptp(y) * rng.standard_normal(len(x)))
        assert not f.ill_conditioned and f.r2 > 0.99
        assert f.params == pytest.approx((c, a, tau), rel=0.5)


def test_a_step_far_from_the_data_s_middle_is_found():
    """The logits are a straight line, but written with k and x0 there is a wall at k = 0."""
    x = np.arange(1.0, 13.0)
    lives = np.random.default_rng(3).binomial(30, 1.0 / (1.0 + np.exp(-0.12 * (x + 14.0))))
    f = fit("logistic_p", x, lives, likelihood="binomial", trials=30)
    level, slope = np.linalg.lstsq(np.column_stack([np.ones(12), x]), np.zeros(12), rcond=None)[0]
    for _ in range(50):  # the highest likelihood, by Newton's steps on the logits' line
        p = 1.0 / (1.0 + np.exp(-(level + slope * x)))
        A = np.column_stack([np.ones(12), x])
        level, slope = np.array([level, slope]) + np.linalg.solve(A.T @ ((30 * p * (1 - p))[:, None] * A), A.T @ (lives - 30 * p))
    assert f.value("k") == pytest.approx(slope, rel=1e-5) and f.value("x0") == pytest.approx(-level / slope, rel=1e-5)


def test_a_narrow_window_is_found():
    x = np.linspace(0.0, 1.0, 19)
    p = 1.0 / ((1.0 + np.exp(-60.0 * (x - 0.15))) * (1.0 + np.exp(60.0 * (x - 0.9))))
    lives = np.random.default_rng(4).binomial(5, p)
    f = fit("window", x, lives, likelihood="binomial", trials=5)
    assert f.neg2loglik < fit("logistic_p", x, lives, likelihood="binomial", trials=5).neg2loglik - 10
    assert (f.value("x1"), f.value("x2")) == pytest.approx((0.15, 0.9), abs=0.08)


def test_a_tried_step_may_take_the_spread_anywhere():
    """Newton's steps on capped times once raised an OverflowError from exp()."""
    rng = np.random.default_rng(5)
    for q in range(20):
        x = np.repeat(np.linspace(0.5, 9.0, 6), 5)
        times = 3.0 * np.exp(rng.uniform(0.3, 1.0) * rng.standard_normal(len(x)))
        cap = np.quantile(times, 0.8)
        for law in ("logarithmic", "linear", "shifted_power"):
            fit(law, x, np.minimum(times, cap), likelihood="censored", censored=times > cap)
