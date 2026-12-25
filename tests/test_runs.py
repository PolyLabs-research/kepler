"""kepler.runs: errors from repeated runs, and tests that allow for how few there are."""
import math

import numpy as np
import pytest
from scipy import stats

from kepler import (
    Law,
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


@pytest.mark.parametrize("space", ["linear", "log"])
def test_runs_that_repeat_exactly_have_no_scatter(space):
    """Three runs of 0.1 have a mean of 0.10000000000000002: taken for scatter, that made an exactly
    right law fail its lack of fit and its held-out test at 1e-9."""
    x, new_x = np.repeat([1.0, 2, 3, 5, 8, 13], 3), np.repeat([20.0, 30], 3)
    runs = summarise(x, 0.1 * x ** 0.7, space=space)
    assert runs.within.tolist() == [0.0] * 6 and runs.variance == 0.0
    for varying in (False, True):
        f = fit_runs("power", runs, varying=varying)
        assert f.noise_unit == "setting" and lack_of_fit(f, runs) is None
        assert heldout_test(f, summarise(new_x, 0.1 * new_x ** 0.7, space=space)).p > 0.01
    # the same from ready-made means and sums of squares, and with robust summaries
    ready = Runs.from_summaries(runs.x, runs.counts, runs.centre + 1e-17, np.full(6, 1e-34), space=space)
    assert ready.variance == 0.0
    nearly = 0.1 * x ** 0.7
    nearly[4] = np.nextafter(nearly[4], 1.0)
    assert not summarise(x, nearly, space=space, robust=True).variance
    # some settings alike and others not: the alike ones say so, and the rest is as it was
    y = np.where(x < 4, 0.1 * x, 0.1 * x + np.tile([-0.01, 0.0, 0.01], 6))
    some = summarise(x, y)
    assert some.within[:3].tolist() == [0.0] * 3 and np.all(some.within[3:] > 1e-5)
    assert some.centre.tolist() == pytest.approx((0.1 * np.array([1.0, 2, 3, 5, 8, 13])).tolist())
    with pytest.raises(ValueError, match="all alike"):
        fit_runs("power", summarise(np.repeat([1.0, 2, 3], 12), np.repeat([0.1, 0.2, 0.3], 12), summary="median"))


def test_a_sum_taken_in_another_order_is_the_same_number():
    """Runs of a computation whose terms are added in any order differ in their last digits, also
    where the result is 0: no scatter to judge an exactly right law by."""
    rng = np.random.default_rng(45)
    terms = rng.standard_normal(21)
    terms -= terms.sum() / 21
    x = np.repeat(np.arange(-3.0, 5.0), 5)
    y = np.array([v + 1.0 * sum(rng.permutation(terms)) for v in 0.7 * x])
    assert len(set(y[:5])) > 1  # they do differ
    runs = summarise(x, y)
    assert runs.variance == 0.0 and runs.within.tolist() == [0.0] * 8
    assert lack_of_fit(fit_runs("linear", runs), runs) is None


def test_a_scatter_of_a_part_in_1e13_is_a_scatter():
    """A frequency of 10 MHz read to a few microhertz: more than rounding, and no exact repeat."""
    rng = np.random.default_rng(41)
    x = np.repeat([1.0, 2, 3, 4, 5, 6, 7], 5)
    failed = 0
    for _ in range(20):
        runs = summarise(x, 1e7 + 0.5 * x + 3e-6 * rng.standard_normal(len(x)))
        assert np.all(runs.within > 0)
        failed += lack_of_fit(fit_runs("linear", runs), runs).p < 0.01
    assert failed <= 2


def test_medians_accept_a_setting_that_repeats_exactly():
    rng = np.random.default_rng(42)
    x = np.repeat([1.0, 2, 3, 5, 8, 13], 12)
    y = 4.0 * x ** 0.7 * np.exp(0.05 * rng.standard_normal(len(x)))
    y[x == 3.0] = 4.0 * 3.0 ** 0.7
    f = fit_runs("power", summarise(x, y, space="log", summary="median"))
    assert f.success and f.value("b") == pytest.approx(0.7, abs=0.05) and f.error("b") > 0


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


# --- scatter that follows the mean (fit_runs(..., varying=True)) ---------------------------

def _floor(rng, x, noise=1.2):
    """A decaying signal with constant absolute noise: on the log scale it scatters more as it sinks."""
    return 100.0 * np.exp(-0.05 * x) + noise * rng.standard_normal(len(x))


def test_varying_scatter_keeps_the_constants_and_finds_the_power():
    rng = np.random.default_rng(31)
    x = np.repeat([8.0, 10, 12, 16, 20, 24, 32, 40, 48], 200)
    runs = summarise(x, _floor(rng, x), space="log")
    pooled, varying = fit_runs("exponential", runs), fit_runs("exponential", runs, varying=True)
    assert varying.params == pytest.approx(pooled.params)
    design = varying.dispersion_design
    assert design["kind"] == "values" and design["follows_mean"]
    assert design["b"] == pytest.approx(-2.0, abs=0.15)  # constant absolute noise, in log space
    assert varying.error("b") > pooled.error("b")  # the far settings are the noisy ones
    assert varying.error_dof < pooled.error_dof and varying.bic != pooled.bic
    # runs that scatter alike everywhere give b near 0 and the pooled errors back
    alike = summarise(x, 27.0 * x ** 0.35 * np.exp(0.2 * rng.standard_normal(len(x))), space="log")
    one, two = fit_runs("power", alike), fit_runs("power", alike, varying=True)
    assert abs(two.dispersion_design["b"]) < 0.3
    assert two.stderr == pytest.approx(one.stderr, rel=0.05)


def test_varying_scatter_makes_the_heldout_test_honest_where_the_scatter_grows():
    """New settings where the signal has sunk toward the noise: with one variance for every
    setting a true law fails at the 5% level most of the time; with a variance that follows
    the mean, about 5% of the time."""
    rng = np.random.default_rng(32)
    fit_at, new_at = np.repeat([8.0, 10, 12, 16, 20, 24, 32], 4), np.repeat([40.0, 48, 56], 4)
    pooled = varying = 0
    trials = 200
    for _ in range(trials):
        runs = summarise(fit_at, _floor(rng, fit_at), space="log")
        new = summarise(new_at, _floor(rng, new_at), space="log")
        pooled += heldout_test(fit_runs("exponential", runs), new).p < 0.05
        varying += heldout_test(fit_runs("exponential", runs, varying=True), new, simulations=1000).p < 0.05
    assert pooled / trials > 0.5
    assert 0.01 <= varying / trials <= 0.10


def test_the_varying_test_from_recorded_numbers_is_the_same_test():
    from kepler import covariance_parts, predict_covariance, varying_heldout_statistic

    rng = np.random.default_rng(33)
    fit_at, new_at = np.repeat([8.0, 10, 12, 16, 20, 24, 32], 5), np.repeat([40.0, 48, 56], 5)
    runs = summarise(fit_at, _floor(rng, fit_at), space="log")
    new = summarise(new_at, _floor(rng, new_at), space="log")
    f = fit_runs("exponential", runs, varying=True)
    direct = heldout_test(f, new)
    assert direct.reference.startswith("simulated") and 0 < direct.p <= 1
    assert heldout_test(f, new).p == direct.p  # the simulation is seeded by the numbers tested
    centre, _ = predict_covariance(f, new.x)
    parts = covariance_parts(f, new.x)
    assert parts.shape == (7, 3)
    again = varying_heldout_statistic(centre, parts, new, f.dispersion_design)
    assert again.d2 == pytest.approx(direct.d2) and again.p == direct.p
    two = new.subset([True, False, True])  # two of the three predicted settings came back
    some = varying_heldout_statistic(centre[[0, 2]], parts[:, [0, 2]], two, f.dispersion_design)
    assert some.p == heldout_test(f, two).p and some.m == 2
    assert 0 < heldout_test(f, new, simulations=0).p <= 1  # the F approximation, for a quick look
    fitted = lack_of_fit(f, runs)
    assert 0 < fitted.p <= 1 and fitted.df1 == 5 and lack_of_fit(f, runs).p == fitted.p


def test_varying_scatter_falls_back_to_one_variance_where_it_must():
    rng = np.random.default_rng(34)
    x = np.repeat([1.0, 2, 3, 4, 5], 4)
    across = summarise(x, (x - 3.0) + 0.3 * rng.standard_normal(len(x)))  # means on both sides of 0
    f = fit_runs("linear", across, varying=True)
    assert not f.dispersion_design["follows_mean"] and f.dispersion_design["b"] == 0.0
    new = summarise(np.repeat([6.0, 7], 4), np.repeat([3.0, 4], 4) + 0.3 * rng.standard_normal(8))
    assert 0 < heldout_test(f, new).p <= 1
    with pytest.raises(ValueError, match="plain means"):
        fit_runs("linear", summarise(x, x + rng.standard_normal(len(x)), robust=True), varying=True)
    single = summarise([1.0, 2, 3, 4], [2.0, 4.1, 5.9, 8.2])  # no repeated runs: nothing to follow
    assert fit_runs("linear", single, varying=True).dispersion_design is None


def _scored_at(f, runs, params):
    """The sum of squares a fit's score is made of, at some constants."""
    design = f.dispersion_design
    v = np.exp(design["a"] + design["b"] * (np.array(design["z"]) - design["zbar"]))
    law = f.param_expression.subs(dict(zip(f.param_symbols, params)))
    at = np.array([float(law.subs(next(iter(law.free_symbols)), x)) if law.free_symbols else float(law)
                   for x in runs.x])
    return float(np.sum(np.array(design["counts"]) * (runs.centre - (np.log(at) if runs.space == "log" else at)) ** 2 / v))


def test_only_the_score_is_taken_where_the_law_does_best():
    """A straight line with the same error everywhere, fitted in log space, where that error is 10%
    at one end and half a per cent at the other: the constants and their errors are the pooled
    way's, and the score is no worse than at them and no better than at its own."""
    rng = np.random.default_rng(36)
    x = np.repeat([2.0, 3, 4, 6, 9, 13, 18, 26, 37, 50], 5)
    runs = summarise(x, 3.0 * x + 2.0 + 0.8 * rng.standard_normal(len(x)), space="log")
    f = fit_runs("linear", runs, varying=True)
    assert f.params == fit_runs("linear", runs).params
    best = f.dispersion_design["best"]
    assert f.rss == pytest.approx(_scored_at(f, runs, best), rel=1e-9)
    assert f.bic == pytest.approx(f.rss + 2 * math.log(10))
    assert f.dispersion_design["rss_reported"] == pytest.approx(_scored_at(f, runs, f.params), rel=1e-9)
    assert f.rss < f.dispersion_design["rss_reported"]
    for i in range(2):  # the least there is: any step away from it is worse
        for step in (0.99, 1.01):
            assert _scored_at(f, runs, [v * step if j == i else v for j, v in enumerate(best)]) > f.rss
    # lack of fit is still about the reported constants
    assert lack_of_fit(f, runs).statistic == pytest.approx(_scored_at(f, runs, f.params) / 8)


def test_a_true_law_is_not_ruled_out_by_one_that_contains_it():
    """The same line against c + a x^b, which is the line when b = 1. Scored at the reported
    constants the line was 10 BIC points behind in 9 of these 60; at its best in none."""
    rng = np.random.default_rng(37)
    x = np.repeat([2.0, 3, 4, 6, 9, 13, 18, 26, 37, 50], 5)
    was = now = 0
    for _ in range(60):
        runs = summarise(x, 3.0 * x + 2.0 + 0.8 * rng.standard_normal(len(x)), space="log")
        line, richer = (fit_runs(law, runs, varying=True) for law in ("linear", "shifted_power"))
        assert richer.rss < line.rss + 1e-6 or richer.ill_conditioned
        now += line.bic - richer.bic >= 10
        reported = [_scored_at(f, runs, f.params) + len(f.params) * math.log(10) for f in (line, richer)]
        was += reported[0] - reported[1] >= 10
    assert now <= 1 and was >= 5


def test_a_law_that_owes_its_score_to_cancelling_terms_is_flagged():
    """25 ln x + 20 against c + a x^b, which comes near it as b goes to 0, with c and a many times
    the signal and opposite in sign. A score got that way does not make the law eligible, unless
    its reported constants are sound and score as well to within a point."""
    rng = np.random.default_rng(38)
    x = np.repeat([2.0, 3, 4, 6, 9, 13, 18, 26, 37, 50], 5)
    flagged = kept = 0
    for _ in range(30):
        runs = summarise(x, 25.0 * np.log(x) + 20.0 + 3.0 * rng.standard_normal(len(x)), space="log")
        f = fit_runs("shifted_power", runs, varying=True)
        size = lambda p: abs(p[0]) / np.sqrt(np.mean(runs.y ** 2))  # noqa: E731,B023
        if size(f.dispersion_design["best"]) > 12:
            near = size(f.params) < 9 and _scored_at(f, runs, f.params) < f.rss + 1
            assert f.ill_conditioned != near
            flagged, kept = flagged + (not near), kept + near
    assert flagged >= 5


def test_a_law_started_from_given_constants_is_not_refused_by_chance():
    """A line over calendar years is 2 terms of 1987 that leave 10: refused when Kepler starts it,
    accepted when the caller does, and never the one or the other by the luck of the draw."""
    rng = np.random.default_rng(43)
    x = np.repeat(np.arange(1990.0, 2021.0, 5.0), 5)
    given = set()
    for _ in range(12):
        runs = summarise(x, 3.0 + (x - 1990.0) + 0.3 * rng.standard_normal(len(x)), space="log")
        given.add(fit_runs("linear", runs, varying=True, p0=[1.0, -1987.0]).ill_conditioned)
    assert given == {False}


def test_the_score_s_constants_are_always_there():
    rng = np.random.default_rng(44)
    x = np.repeat([1.0, 2, 3, 4, 5], 4)
    across = fit_runs("linear", summarise(x, (x - 3.0) + 0.3 * rng.standard_normal(20)), varying=True)
    design = across.dispersion_design
    assert design["b"] == 0.0 and design["best"] == list(across.params) and design["rss_reported"] == across.rss


def test_the_score_needs_no_starting_guess_and_takes_equations():
    rng = np.random.default_rng(39)
    x = np.repeat([1.0, 2, 3, 5, 8, 12, 18, 25], 6)
    y = 3.0 * x ** 0.8 + 2.0 + 0.2 * rng.standard_normal(len(x))
    runs = summarise(x, y, space="log")
    law = Law("mine", "a*x**b + c", ("a", "b", "c"), description="a law without a guess", guess=None)
    given = fit_runs(law, runs, varying=True, p0=[3.0, 0.8, 2.0])
    asked = fit_runs("3.0*x**0.8 + 2.0", runs, varying=True)
    assert given.success and asked.success
    assert given.rss == pytest.approx(asked.rss, rel=1e-6)
    decay = 2.0 * np.exp(-0.2 * x) + 5.0 * np.exp(-1.5 * x) + 0.01 * rng.standard_normal(len(x))
    f = fit_runs("5.0*exp(-1.5*x) + 2.0*exp(-0.2*x)", summarise(x, decay), varying=True)
    assert f.success and len(f.dispersion_design["best"]) == len(f.params) == 4


@pytest.mark.parametrize("law,space", [("power", "log"), ("power", "linear"), ("linear", "linear"),
                                       ("shifted_power", "log")])
def test_the_errors_are_the_same_in_every_unit_of_y(law, space):
    """An amplitude of 1e-9 or 1e9 beside an exponent: the exponent's error used to come out as
    1e-20 or a tenth of itself, and a true law was then rejected."""
    rng = np.random.default_rng(40)
    x = np.repeat([2.0, 3, 4, 6, 9, 13, 18, 26, 37, 50], 5)
    y = 2.5 * x ** 0.8 + 3.0 + 0.4 * rng.standard_normal(len(x))
    new_x = np.repeat([80.0, 120], 5)
    new_y = 2.5 * new_x ** 0.8 + 3.0 + 0.4 * rng.standard_normal(len(new_x))
    one = fit_runs(law, summarise(x, y, space=space), varying=True)
    p = heldout_test(one, summarise(new_x, new_y, space=space)).p
    for unit in (1e-6, 1e6, 1e9):
        other = fit_runs(law, summarise(x, y * unit, space=space), varying=True)
        assert np.array(other.stderr) / np.abs(other.params) == pytest.approx(
            np.array(one.stderr) / np.abs(one.params), rel=0.01)
        assert other.rss == pytest.approx(one.rss, rel=1e-6)
        assert heldout_test(other, summarise(new_x, new_y * unit, space=space)).p == pytest.approx(p, abs=0.02)


def test_the_scatter_trend_sees_a_trend_more_often_than_bartlett():
    """Five runs at seven settings of a sinking signal: the directed test for a variance that
    follows the mean rejects "alike" more often than Bartlett's does (about 77% against 56% of
    the time at the 5% level), and where the settings do scatter alike it rejects at about its
    level."""
    rng = np.random.default_rng(35)
    x = np.repeat([8.0, 10, 12, 16, 20, 24, 32], 5)
    trend = bartlett = alike = 0
    trials = 200
    for _ in range(trials):
        sinking = summarise(x, _floor(rng, x), space="log")
        trend += sinking.scatter_trend(simulations=1000).p < 0.05
        bartlett += sinking.homogeneity().p < 0.05
        same = summarise(x, 27.0 * x ** 0.35 * np.exp(0.2 * rng.standard_normal(len(x))), space="log")
        alike += same.scatter_trend(simulations=1000).p < 0.05
    assert trend / trials > 0.6 and trend / trials > bartlett / trials + 0.1
    assert alike / trials <= 0.10
    found = summarise(np.repeat(x, 40), _floor(rng, np.repeat(x, 40)), space="log").scatter_trend()
    assert found.power == pytest.approx(-2.0, abs=4 * found.stderr) and found.p < 0.001
    assert summarise([1.0, 2, 3], [1.0, 2, 3]).scatter_trend() is None  # no repeated runs



# --- medians (summary="median") ----------------------------------------------------------

def test_the_maritz_jarrett_error_matches_the_median_s_spread():
    from kepler import maritz_jarrett

    rng = np.random.default_rng(41)
    medians, errors = [], []
    for _ in range(2000):
        sample = rng.gumbel(0.0, 1.0, 40)
        medians.append(np.median(sample))
        errors.append(maritz_jarrett(sample))
    assert np.mean(errors) == pytest.approx(np.std(medians), rel=0.08)
    assert math.isnan(maritz_jarrett([1.0])) and math.isnan(maritz_jarrett([1.0, 2.0]))


def test_medians_are_the_same_on_either_scale_and_carry_their_own_errors():
    rng = np.random.default_rng(42)
    x = np.repeat([8.0, 16.0, 32.0], 41)
    y = 25.0 * np.log(x) - 20.0 + 6.0 * rng.gumbel(0.0, 1.0, len(x))
    linear = summarise(x, y, summary="median")
    log = summarise(x, y, space="log", summary="median")
    assert linear.method == "median" and np.allclose(np.exp(log.centre), linear.centre)  # odd n
    assert np.all(linear.own_variance > 0) and linear.subset([True, False, True]).own_variance.shape == (2,)
    few = summarise(np.repeat([1.0, 2.0], 5), rng.normal(size=10), summary="median")
    assert np.all(np.isnan(few.own_variance))
    with pytest.raises(ValueError, match="at least 10 runs"):
        fit_runs("linear", few)
    with pytest.raises(ValueError, match="summary must be"):
        summarise(x, y, summary="mode")
    with pytest.raises(ValueError, match="robust already"):
        summarise(x, y, robust=True, summary="median")


def test_a_true_law_passes_on_medians_about_as_often_as_it_should():
    """Skewed scatter (a Gumbel, like a settling time): the true law's held-out test on medians
    rejects at the 5% level about 5% of the time; a run that goes far does not move them."""
    rng = np.random.default_rng(43)
    fit_at, new_at = np.repeat([8.0, 10, 12, 16, 20, 24, 32], 40), np.repeat([40.0, 64, 128], 40)
    law = lambda v: 25.0 * np.log(v) - 20.0  # noqa: E731
    rejected = 0
    trials = 200
    for _ in range(trials):
        f = fit_runs("logarithmic", summarise(fit_at, law(fit_at) + 6 * rng.gumbel(size=len(fit_at)),
                                              summary="median"))
        new = summarise(new_at, law(new_at) + 6 * rng.gumbel(size=len(new_at)), summary="median")
        rejected += heldout_test(f, new).p < 0.05
    assert 0.01 <= rejected / trials <= 0.10
    assert f.noise_unit == "median" and f.dispersion_design["summary"] == "median"
    assert 5 < f.error_dof < 200  # the pooled medians' errors, worth some tens of degrees of freedom
    assert 0 < lack_of_fit(f, summarise(fit_at, law(fit_at) + 6 * rng.gumbel(size=len(fit_at)),
                                        summary="median")).p <= 1
    y = law(fit_at) + rng.normal(size=len(fit_at))
    wild = y.copy()
    wild[::40] += 500.0  # one run in forty, far off
    calm, far = summarise(fit_at, y, summary="median"), summarise(fit_at, wild, summary="median")
    assert np.max(np.abs(far.centre - calm.centre)) < 0.2
    with pytest.raises(ValueError, match="both be summarised by medians"):
        heldout_test(f, summarise(new_at, law(new_at)))
    from kepler.runs import median_error_dof

    assert median_error_dof(100) == pytest.approx(11, abs=1) and median_error_dof(10) < median_error_dof(400)
