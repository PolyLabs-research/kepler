"""kepler.runs: errors from repeated runs, and tests that allow for how few there are."""
import math

import numpy as np
import pytest
from scipy import stats

from kepler import (
    Runs,
    fit_runs,
    heldout_statistic,
    heldout_test,
    lack_of_fit,
    predict,
    summarise,
)


def test_runs_are_grouped_by_setting_with_pooled_scatter():
    x = [2, 1, 2, 1, 3, 2]
    y = [5.0, 1.0, 7.0, 3.0, 4.0, 6.0]
    runs = summarise(x, y)
    assert runs.x.tolist() == [1, 2, 3]
    assert runs.counts.tolist() == [2, 3, 1]
    assert runs.centre.tolist() == [2.0, 6.0, 4.0]
    assert runs.within.tolist() == pytest.approx([2.0, 2.0, 0.0])
    assert runs.dof == 3 and runs.variance == pytest.approx(4.0 / 3.0)
    again = Runs.from_summaries([3, 1, 2], [1, 2, 3], [4.0, 2.0, 6.0], [0.0, 2.0, 2.0])
    assert again.x.tolist() == runs.x.tolist() and again.variance == pytest.approx(runs.variance)


def test_log_space_summarises_log_y_and_gives_geometric_means():
    runs = summarise([1, 1, 2, 2], [1.0, 4.0, 2.0, 8.0], space="log")
    assert runs.y.tolist() == pytest.approx([2.0, 4.0])
    # each pair is ln 2 either side of its mean: 2 (ln 2)^2 per pair, one degree of freedom each
    assert runs.variance == pytest.approx(2 * np.log(2.0) ** 2)
    with pytest.raises(ValueError, match="above zero"):
        summarise([1, 2], [1.0, -1.0], space="log")


def test_a_linear_law_gets_the_textbook_weighted_least_squares_answer():
    rng = np.random.default_rng(1)
    x = np.repeat([1.0, 2.0, 4.0, 5.0, 8.0], [2, 4, 3, 5, 2])
    y = 3.0 + 0.5 * x + rng.normal(0, 0.2, len(x))
    runs = summarise(x, y)
    f = fit_runs("linear", runs)
    # By hand: the means, weighted by their counts, with the pooled variance as the error.
    X = np.column_stack([runs.x, np.ones(runs.settings)])
    W = np.diag(runs.counts / runs.variance)
    cov = np.linalg.inv(X.T @ W @ X)
    beta = cov @ X.T @ W @ runs.centre
    assert f.params == pytest.approx(tuple(beta), rel=1e-6)
    assert f.covariance == pytest.approx(cov, rel=1e-5)
    assert f.error_dof == runs.dof == len(x) - 5 and f.noise_unit == "run"
    assert f.noise_variance == pytest.approx(runs.variance)
    # predict() uses Student's t on the error's degrees of freedom.
    centre, low, high = predict(f, 3.0)
    half = stats.t.ppf(0.975, runs.dof) * math.sqrt(np.array([3.0, 1.0]) @ cov @ np.array([3.0, 1.0]))
    assert high - centre == pytest.approx(half, rel=1e-5)


def test_the_heldout_statistic_is_the_joint_quadratic_form():
    test = heldout_statistic([1.0, 2.0], [[0.04, 0.01], [0.01, 0.09]], [1.3, 1.6], [4, 2],
                             noise_variance=0.16, error_dof=12)
    total = np.array([[0.04 + 0.04, 0.01], [0.01, 0.09 + 0.08]])
    r = np.array([0.3, -0.4])
    d2 = float(r @ np.linalg.solve(total, r))
    assert test.d2 == pytest.approx(d2)
    assert test.p == pytest.approx(stats.f.sf(d2 / 2, 2, 12))
    assert test.reference == "F(2, 12)"
    known = heldout_statistic([1.0, 2.0], [[0.04, 0.01], [0.01, 0.09]], [1.3, 1.6], [4, 2], 0.16, None)
    assert known.p == pytest.approx(stats.chi2.sf(d2, 2)) and known.reference == "chi2"
    assert heldout_statistic([1.0], [[0.1]], [1.0], [3], None, 5).p is None


def _simulate(rng, law, xs, n, sd):
    x = np.repeat(xs, n)
    return x, law(x) * np.exp(rng.normal(0.0, sd, len(x)))


def test_a_true_law_fails_its_heldout_test_at_the_nominal_rate_with_few_runs():
    """Three runs at five settings: with the pooled scatter treated as exact (the chi-square),
    a true power law fails at the 5% level far more often than 5%; with the F distribution on
    the scatter's own degrees of freedom it fails at 5%, as it should."""
    rng = np.random.default_rng(7)
    law = lambda x: 2.0 * x ** 0.7  # noqa: E731
    fit_at, new_at = np.array([2.0, 3.0, 5.0, 8.0, 13.0]), np.array([20.0, 40.0])
    f_rejects = chi2_rejects = 0
    trials = 400
    for _ in range(trials):
        f = fit_runs("power", summarise(*_simulate(rng, law, fit_at, 3, 0.3), space="log"))
        new = summarise(*_simulate(rng, law, new_at, 3, 0.3), space="log")
        test = heldout_test(f, new)
        f_rejects += test.p < 0.05
        chi2_rejects += stats.chi2.sf(test.d2, test.m) < 0.05
    assert 0.025 <= f_rejects / trials <= 0.085
    assert chi2_rejects / trials > f_rejects / trials + 0.03


def test_without_repeated_runs_the_scatter_about_the_law_stands_in():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 12.0])
    f = fit_runs("linear", summarise(x, y))
    assert f.error_dof == 4 and f.noise_unit == "run"
    assert f.noise_variance == pytest.approx(f.rss / 4)
    test = heldout_test(f, summarise([7.0, 7.0], [14.1, 13.8]))
    assert test.tested and test.reference == "F(1, 4)"


def test_repeats_that_all_agree_count_as_one_observation_per_setting():
    x = np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], 3)
    y = 2.0 * x + np.repeat([0.1, -0.1, 0.05, -0.05, 0.0], 3)  # deterministic, slightly off
    runs = summarise(x, y)
    assert runs.variance == 0.0
    f = fit_runs("linear", runs)
    assert f.noise_unit == "setting" and f.error_dof == 3
    # A new setting's three identical runs are one observation, not three.
    test = heldout_test(f, summarise([6.0] * 3, [12.08] * 3))
    one = heldout_test(f, summarise([6.0], [12.08]))
    assert test.d2 == pytest.approx(one.d2)


def test_lack_of_fit_tells_a_wrong_shape_from_the_right_one():
    rng = np.random.default_rng(3)
    x = np.repeat([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 4)
    y = 1.0 + 0.3 * x ** 2 + rng.normal(0, 0.1, len(x))
    runs = summarise(x, y)
    wrong = lack_of_fit(fit_runs("linear", runs), runs)
    right = lack_of_fit(fit_runs("1.0 + 0.3*x**2", runs), runs)
    assert wrong.p < 1e-6 and right.p > 0.01
    assert (wrong.df1, wrong.df2) == (4, 18)
    assert lack_of_fit(fit_runs("linear", summarise(x[::4], y[::4])), summarise(x[::4], y[::4])) is None


def test_homogeneity_notices_scatter_that_grows_with_x():
    rng = np.random.default_rng(5)
    x = np.repeat([1.0, 2.0, 4.0, 8.0, 16.0], 8)
    level = summarise(x, 10.0 + rng.normal(0, 1.0, len(x)))
    growing = summarise(x, 10.0 + rng.normal(0, 1.0, len(x)) * x)
    assert level.homogeneity().p > 0.01
    assert growing.homogeneity().p < 1e-6 and growing.homogeneity().ratio > 5


def test_spaces_must_agree_and_bad_input_is_refused():
    f = fit_runs("linear", summarise([1, 1, 2, 2, 3, 3], [1.0, 1.2, 2.0, 2.1, 3.1, 2.9]))
    with pytest.raises(ValueError, match="space"):
        heldout_test(f, summarise([4, 4], [4.0, 4.1], space="log"))
    with pytest.raises(ValueError):
        summarise([1, 2], [1.0])
    with pytest.raises(ValueError):
        Runs.from_summaries([1.0], [0], [1.0], [0.0])


def test_an_amplitude_on_the_log_scale_gets_an_interval_that_holds_the_truth():
    """A power law fitted from x = 8 to 32: its amplitude a is the value at x = 1, far outside
    the data, and its error is large and skewed. The symmetric interval misses the true a far
    more often than 5%; the interval on the log scale does not."""
    from kepler import intervals

    rng = np.random.default_rng(11)
    xs = np.array([8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0])
    symmetric = log_scale = 0
    trials = 400
    for _ in range(trials):
        x, y = _simulate(rng, lambda v: 27.0 * v ** 0.35, xs, 3, 0.6)
        f = fit_runs("power", summarise(x, y, space="log"))
        low, high = intervals(f)["a"]
        log_scale += low <= 27.0 <= high
        q = stats.t.ppf(0.975, f.error_dof)
        symmetric += abs(f.value("a") - 27.0) <= q * f.error("a")
        assert intervals(f)["b"] == pytest.approx((f.value("b") - q * f.error("b"),
                                                   f.value("b") + q * f.error("b")))
    assert symmetric / trials < 0.92
    assert 0.92 <= log_scale / trials <= 0.98


def test_an_amplitude_the_data_do_not_pin_down_has_an_interval_without_a_top():
    """A law with a degenerate amplitude (a logistic fitted to data that never level off) has
    an error many times its value. Its interval on the log scale runs from zero upward without
    limit; asking for it used to raise OverflowError from exp()."""
    from dataclasses import replace

    from kepler import intervals

    rng = np.random.default_rng(3)
    x, y = _simulate(rng, lambda v: 27.0 * v ** 0.35, np.array([8.0, 12.0, 16.0, 24.0, 32.0]), 3, 0.1)
    f = fit_runs("power", summarise(x, y, space="log"))
    position = f.param_names.index("a")
    for factor in (1e3, 1e6):  # exp(700) is the last that fits in a float
        errors = list(f.stderr)
        errors[position] = factor * f.value("a")
        low, high = intervals(replace(f, stderr=tuple(errors)))["a"]
        assert low == 0.0 and high == math.inf
    errors[position] = 100.0 * f.value("a")  # large, but its top can still be written down
    low, high = intervals(replace(f, stderr=tuple(errors)))["a"]
    assert 0.0 < low < f.value("a") < high < math.inf


def test_robust_summaries_agree_with_plain_ones_on_clean_runs():
    rng = np.random.default_rng(5)
    x = np.repeat(np.arange(1.0, 6.0), 1000)
    plain = summarise(x, rng.normal(0, 0.1, len(x)))
    robust = summarise(plain.x.repeat(1000), rng.normal(0, 0.1, len(x)), robust=True)
    assert robust.method == "huber" and robust.scale == pytest.approx(0.1, rel=0.03)
    # Huber at c = 1.345 keeps 95% of the mean's efficiency: v is about 1.053 s^2.
    assert robust.variance / robust.scale ** 2 == pytest.approx(1.053, rel=0.02)
    two = summarise([1.0, 1.0, 2.0, 2.0], [1.0, 3.0, 2.0, 2.5], robust=True)
    assert two.centre.tolist() == pytest.approx([2.0, 2.25])  # two runs: the mean


def test_a_wild_run_moves_the_plain_fit_but_not_the_robust_one():
    rng = np.random.default_rng(3)
    x = np.repeat([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 5)
    y = 2.0 + 0.5 * x + rng.normal(0, 0.1, len(x))
    y[7] += 5.0  # one wild run at x = 2
    plain = fit_runs("linear", summarise(x, y))
    robust = fit_runs("linear", summarise(x, y, robust=True))
    truth = {"a": 0.5, "b": 2.0}  # the slope and the intercept

    def off(f):
        return max(abs(f.value(k) - v) / v for k, v in truth.items())

    assert off(robust) < 0.5 * off(plain)
    assert robust.error("a") < 0.3 * plain.error("a")  # the wild run does not inflate the errors
    assert robust.robust_scale is not None and plain.robust_scale is None


def test_heldout_runs_must_be_summarised_like_the_fit():
    rng = np.random.default_rng(4)
    x = np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], 4)
    y = 1.0 + x + rng.normal(0, 0.1, len(x))
    robust = fit_runs("linear", summarise(x, y, robust=True))
    new_x, new_y = [6.0] * 4, 7.0 + rng.normal(0, 0.1, 4)
    test = heldout_test(robust, summarise(new_x, new_y, robust=True, scale=robust.robust_scale))
    assert test.tested
    with pytest.raises(ValueError, match="robust"):
        heldout_test(robust, summarise(new_x, new_y))
    with pytest.raises(ValueError, match="robust"):
        heldout_test(robust, summarise(new_x, new_y, robust=True))  # its own scale, not the fit's
    with pytest.raises(ValueError, match="plain"):
        heldout_test(fit_runs("linear", summarise(x, y)), summarise(new_x, new_y, robust=True))


def test_robust_runs_count_huber_scale_at_its_efficiency():
    from kepler.runs import huber_scale_efficiency

    assert huber_scale_efficiency() == pytest.approx(0.6576, abs=1e-3)
    assert huber_scale_efficiency(50.0) == pytest.approx(1.0, abs=1e-6)  # no clipping: an SD
    rng = np.random.default_rng(8)
    x = np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], 4)
    y = 1.0 + x + rng.normal(0, 0.1, len(x))
    plain, robust = summarise(x, y), summarise(x, y, robust=True)
    assert plain.error_dof == 15 and robust.error_dof == pytest.approx(15 * huber_scale_efficiency())
    assert fit_runs("linear", robust).error_dof == pytest.approx(robust.error_dof)
