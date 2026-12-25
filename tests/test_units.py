"""The same measurements in other units of x and y are one experiment: every fit, flag, test and
choice has to come out the same (kepler.solve)."""
import itertools
from fractions import Fraction

import numpy as np
import pytest
import sympy

from kepler import (LAWS, compare_replicates, compare_sharing, compare_sharing_runs, effective_sigma,
                    find_integer_laws, fit, fit_distribution, fit_group_runs, fit_groups, fit_replicates, fit_runs,
                    fit_tally, heldout_test, identify, intervals, lack_of_fit, predict, rank, separation,
                    sharing_verdict, summarise, tally)
from kepler.fitting import _variable_symbols
from kepler.refine import (cancellation_ratio, count_constants, gradient_fn, refine_ar, refine_expression, refine_ode,
                           simulate_linear_ode)

X = sympy.Symbol("x")
SETTINGS = np.array([2.0, 3, 4, 6, 9, 13, 18, 26, 37, 50])
TRUTHS = {
    "constant": [5.0], "logarithmic": [2.0, 3.0], "linear": [1.5, 3.0], "power": [5.0, 0.6],
    "exponential": [2.0, 0.06], "exponential_area": [2.0, 0.001], "logistic": [6.0, 0.3, 20.0],
    "shifted_power": [2.0, 3.0, -0.7], "relaxation": [1.0, 4.0, 12.0],
    "stretched_exponential": [1.0, 4.0, 12.0, 0.6], "algebraic_relaxation": [1.0, 4.0, 6.0, 1.2],
}
# (x in another unit, y in another unit): lengths in nanometres and light years, times in
# femtoseconds, charges in coulombs, sums in cents
UNITS = [(1.0, 1e-19), (1.0, 1e-9), (1.0, 1e6), (1.0, 1e19), (1e-15, 1.0), (1e-3, 1.0), (1e9, 1.0), (1e15, 1.0),
         (1e-9, 1e12), (1e9, 1e-12)]


def value(law, params, x):
    expr, symbols = LAWS[law].parametrized()
    return gradient_fn(expr, symbols, _variable_symbols(("x",)))[0]([np.asarray(x, dtype=float)], params)


def same_curve(one, other, x, l, u, tight=1e-6):
    """`other`, fitted to x*l and y*u, says of y what `one` does: the curve to `tight` of its own
    standard error, and its band as wide."""
    y, low, high = predict(one, x)
    y2, low2, high2 = (v / u for v in predict(other, x * l))
    on = np.log if one.space == "log" or one.link == "log" else (
        (lambda v: np.log(v / (1 - v))) if one.link == "logit" else (lambda v: v))
    wide = np.abs(on(high) - on(low)) / 4
    assert np.max(np.abs(on(y2) - on(y)) / wide) < tight
    assert (on(high2) - on(low2)) / (on(high) - on(low)) == pytest.approx(1.0, abs=max(tight, 1e-6))


@pytest.mark.parametrize("space", ["linear", "log"])
@pytest.mark.parametrize("law", list(TRUTHS))
def test_every_law_in_every_unit(law, space):
    rng = np.random.default_rng([1, len(law)])
    y = value(law, TRUTHS[law], SETTINGS) * np.exp(0.02 * rng.standard_normal(len(SETTINGS)))
    one = fit(law, SETTINGS, y, space=space)
    assert one.success and not one.ill_conditioned, one.message
    for l, u in UNITS:
        other = fit(law, SETTINGS * l, y * u, space=space)
        assert other.success and not other.ill_conditioned, (l, u, other.message)
        same_curve(one, other, SETTINGS, l, u)
        assert other.r2_fit == pytest.approx(one.r2_fit, abs=1e-9)


def test_powers_of_two_change_nothing_at_all():
    """Every number the solver works with is then the same to the last bit."""
    rng = np.random.default_rng(2)
    y = value("shifted_power", TRUTHS["shifted_power"], SETTINGS) + 0.05 * rng.standard_normal(len(SETTINGS))
    start = [2.5, 2.0, -1.0]
    one = fit("shifted_power", SETTINGS, y, p0=start)
    for u in (2.0 ** -60, 2.0 ** 40):
        other = fit("shifted_power", SETTINGS, y * u, p0=[start[0] * u, start[1] * u, start[2]])
        assert other.params == (one.params[0] * u, one.params[1] * u, one.params[2])
        assert other.stderr == (one.stderr[0] * u, one.stderr[1] * u, one.stderr[2])


@pytest.mark.parametrize("space", ["linear", "log"])
def test_the_same_law_is_chosen_in_every_unit(space):
    rng = np.random.default_rng(3)
    for true in ("logarithmic", "linear", "power", "exponential", "relaxation"):
        y = value(true, TRUTHS[true], SETTINGS) * np.exp(0.01 * rng.standard_normal(len(SETTINGS)))
        laws = ("constant", "logarithmic", "linear", "power", "exponential", "relaxation", "shifted_power")
        one = rank([fit(law, SETTINGS, y, space=space) for law in laws])
        assert one.best is not None
        behind = {e.name: e.delta_bic for e in one.entries}
        for l, u in UNITS[::2]:
            other = rank([fit(law, SETTINGS * l, y * u, space=space) for law in laws])
            assert (other.best.name, other.confident) == (one.best.name, one.confident)
            for e in other.entries:
                assert e.delta_bic == pytest.approx(behind[e.name], abs=1e-4) or not e.eligible


def test_weights_and_errors_in_x_in_every_unit():
    rng = np.random.default_rng(4)
    s, sx = 0.3 * np.ones(len(SETTINGS)), 0.02 * SETTINGS
    y = value("power", [5.0, 0.6], SETTINGS) + s * rng.standard_normal(len(SETTINGS))
    for kw in ({}, {"absolute_sigma": True}, {"absolute_sigma": True, "inflate": True}):
        one = fit("power", SETTINGS, y, sigma=s, **kw)
        both = fit("power", SETTINGS, y, sigma=s, sigma_x=sx, **kw)
        for l, u in UNITS:
            same_curve(one, fit("power", SETTINGS * l, y * u, sigma=s * u, **kw), SETTINGS, l, u)
            other = fit("power", SETTINGS * l, y * u, sigma=s * u, sigma_x=sx * l, **kw)
            same_curve(both, other, SETTINGS, l, u, tight=1e-4)
            assert effective_sigma(other, [70.0 * l], 0.3 * u, 1.4 * l) / u == pytest.approx(
                effective_sigma(both, [70.0], 0.3, 1.4), rel=1e-5)


def test_a_caller_s_stock_numbers_will_do_as_a_start():
    """1.0*x + 1.0 for sums in dollars as for sums in millions: the constants that the law is linear
    in may start as far off as they like."""
    rng = np.random.default_rng(5)
    y = 3.0 * SETTINGS + 5.0 + 0.1 * rng.standard_normal(len(SETTINGS))
    for u in (1e-19, 1e-9, 1.0, 1e9, 1e19):
        f = fit("1.0*x + 1.0", SETTINGS, y * u)
        assert not f.ill_conditioned and f.r2 > 0.999
        assert sorted(v / u for v in f.params) == pytest.approx([3.0, 5.0], rel=0.05)
        r = refine_expression(sympy.sympify("x**2"), SETTINGS, (3.0 * SETTINGS ** 2 + 1.0) * u, affine_wrapper=True)
        assert r.r2 > 0.999999 and not r.ill_conditioned


def test_likelihoods_in_every_unit():
    rng = np.random.default_rng(6)
    x = np.array([1.0, 2, 3, 5, 8, 12, 20, 30, 45, 60])
    wins = rng.binomial(40, value("logistic_p", [0.15, 15.0], x))
    counts = rng.poisson(value("shifted_power", [3.0, 40.0, -1.0], x))
    rows = np.repeat(x, 3)
    times = value("power", [30.0, 0.7], rows) * np.exp(0.3 * rng.standard_normal(len(rows)))
    cap = np.quantile(times, 0.85)
    censored, times = times > cap, np.minimum(times, cap)
    one = {"binomial": fit("logistic_p", x, wins, likelihood="binomial", trials=40),
           "poisson": fit("shifted_power", x, counts, likelihood="poisson"),
           "censored": fit("power", rows, times, likelihood="censored", censored=censored)}
    assert not any(f.ill_conditioned for f in one.values())
    for l, u in UNITS:
        same_curve(one["binomial"], fit("logistic_p", x * l, wins, likelihood="binomial", trials=40), x, l, 1.0)
        rate = fit("shifted_power", x * l, counts, likelihood="poisson", exposure=1.0 / u)
        same_curve(one["poisson"], rate, x, l, u)
        assert rate.rss == pytest.approx(one["poisson"].rss, rel=1e-6)
        late = fit("power", rows * l, times * u, likelihood="censored", censored=censored)
        assert not late.ill_conditioned, late.message
        same_curve(one["censored"], late, x, l, u)
        assert late.nuisance["log_spread"] == pytest.approx(one["censored"].nuisance["log_spread"], abs=1e-6)


@pytest.mark.parametrize("how", ["pooled", "varying", "huber", "median"])
@pytest.mark.parametrize("space", ["linear", "log"])
def test_repeated_runs_in_every_unit(space, how):
    rng = np.random.default_rng([7, len(how)])
    n = 12 if how == "median" else 5
    x, new_x = np.repeat(SETTINGS, n), np.repeat([80.0, 120.0], n)

    def runs(at, y):
        return summarise(at, y, space, robust=how == "huber", summary="median" if how == "median" else "mean")

    def fitted(law, r):
        return fit_runs(law, r, varying=how == "varying")

    truth = lambda at: 2.5 * at ** 0.8 + 3.0  # noqa: E731
    y, new_y = (truth(v) * np.exp(0.08 * rng.standard_normal(len(v))) for v in (x, new_x))
    r = runs(x, y)
    for law in ("linear", "power", "shifted_power"):
        one = fitted(law, r)
        lack = lack_of_fit(one, r)
        for l, u in UNITS[::3]:
            r2 = runs(x * l, y * u)
            other = fitted(law, r2)
            assert (other.success, other.ill_conditioned) == (one.success, one.ill_conditioned), (law, l, u)
            assert other.rss == pytest.approx(one.rss, rel=1e-6, abs=1e-6)
            if one.ill_conditioned:
                continue
            same_curve(one, other, SETTINGS, l, u, tight=1e-5)
            assert other.error_dof == pytest.approx(one.error_dof, rel=1e-6)
            assert lack_of_fit(other, r2).statistic == pytest.approx(lack.statistic, rel=1e-6)
            if how != "huber":  # (held-out robust runs are summarised with the fit's own scale)
                new, new2 = runs(new_x, new_y), runs(new_x * l, new_y * u)
                assert heldout_test(other, new2).d2 == pytest.approx(heldout_test(one, new).d2, rel=1e-5)


def test_groups_in_every_unit():
    """Three groups with one exponent and amplitudes a million times apart."""
    rng = np.random.default_rng(8)
    sizes = {"a": 1.0, "b": 30.0, "c": 1e6}
    x = np.repeat(SETTINGS, 4)
    y = {g: s * 2.0 * x ** 0.7 * np.exp(0.05 * rng.standard_normal(len(x))) for g, s in sizes.items()}
    group = np.repeat(list(sizes), len(x))

    def shared(l, u, scatter):
        runs = {g: summarise(x * l, v * u, "log") for g, v in y.items()}
        found = compare_sharing_runs("power", runs, scatter=scatter, simulations=400)
        return fit_group_runs("power", runs, shared=("b",), scatter=scatter), found

    for scatter in ("pooled", "varying"):
        one, found = shared(1.0, 1.0, scatter)
        assert not one.ill_conditioned and sharing_verdict(found).shared == ("b",)
        for l, u in ((1.0, 1e-12), (1.0, 1e12), (1e-9, 1.0), (1e9, 1e-19)):
            other, again = shared(l, u, scatter)
            assert not other.ill_conditioned and sharing_verdict(again).shared == ("b",)
            assert (other.value("b"), other.error("b")) == pytest.approx((one.value("b"), one.error("b")), rel=1e-6)
            for e in found.entries:
                assert again.entry(e.shared).eligible == e.eligible
                assert again.entry(e.shared).delta_bic == pytest.approx(e.delta_bic, abs=1e-5)
    plain = compare_sharing("power", np.tile(x, 3), np.concatenate(list(y.values())), group, space="log")
    small = compare_sharing("power", np.tile(x, 3) * 1e9, np.concatenate(list(y.values())) * 1e-15, group, space="log")
    assert [e.shared for e in plain.entries] == [e.shared for e in small.entries]
    linear = fit_groups("power", np.tile(x, 3), np.concatenate(list(y.values())), group, shared=("b",))
    tiny = fit_groups("power", np.tile(x, 3), np.concatenate(list(y.values())) * 1e-12, group, shared=("b",))
    assert tiny.value("b") == pytest.approx(linear.value("b"), rel=1e-9) and not tiny.ill_conditioned


def test_replicates_and_plans_in_every_unit():
    rng = np.random.default_rng(9)
    curves = 4.0 * SETTINGS ** 0.5 * np.exp(0.1 * rng.standard_normal((6, len(SETTINGS))))
    one = fit_replicates("power", SETTINGS, curves, resamples=40)
    chosen = compare_replicates(("power", "logarithmic", "linear"), SETTINGS, curves, resamples=20)
    plan = separation("logarithmic", "power", SETTINGS, relative=0.02, truth_params={"a": 2.0, "b": 3.0})
    for l, u in ((1.0, 1e-15), (1e9, 1e12)):
        other = fit_replicates("power", SETTINGS * l, curves * u, resamples=40)
        assert (other.value("b"), other.error("b")) == pytest.approx((one.value("b"), one.error("b")), rel=1e-6)
        assert compare_replicates(("power", "logarithmic", "linear"), SETTINGS * l, curves * u,
                                  resamples=20).shares == chosen.shares
        there = {"a": 2.0 * u, "b": (3.0 - 2.0 * np.log(l)) * u}
        again = separation("logarithmic", "power", SETTINGS * l, relative=0.02, truth_params=there)
        assert again.expected_delta_bic == pytest.approx(plan.expected_delta_bic, rel=1e-6)


def test_tallies_in_every_unit_of_x():
    rng = np.random.default_rng(10)
    x = np.repeat(SETTINGS, 6)
    counts = rng.poisson(20.0 * x ** 0.5 * rng.gamma(20.0, 1 / 20.0, len(x)))
    one = fit_tally("power", tally(x, counts, "counts"))
    for l in (1e-15, 1e-6, 1e9):
        other = fit_tally("power", tally(x * l, counts, "counts"))
        assert (other.value("b"), other.error("b")) == pytest.approx((one.value("b"), one.error("b")), rel=1e-5)
        assert other.ill_conditioned == one.ill_conditioned and other.bic == pytest.approx(one.bic, abs=1e-5)


def test_simulated_chances_are_the_same_number_in_every_unit():
    rng = np.random.default_rng(17)
    x, new_x = np.repeat(SETTINGS, 5), np.repeat([80.0, 120.0], 5)
    y, new_y = (3.0 * v ** 0.7 * np.exp(0.1 * rng.standard_normal(len(v))) for v in (x, new_x))
    for space in ("linear", "log"):
        def told(l, u):
            r, new = summarise(x * l, y * u, space), summarise(new_x * l, new_y * u, space)
            f = fit_runs("power", r, varying=True)
            return r.scatter_trend().p, lack_of_fit(f, r).p, heldout_test(f, new).p

        for l, u in UNITS:
            assert told(l, u) == pytest.approx(told(1.0, 1.0), abs=1e-3)


def test_simulated_chances_of_counts_are_the_same_number_in_every_unit_of_time():
    rng = np.random.default_rng(23)
    x, new_x = np.repeat(SETTINGS, 5), np.repeat([80.0, 120.0], 5)
    counts, new_counts = (rng.poisson(0.4 * v ** 0.7 * rng.gamma(4.0, 1 / 4.0, len(v))) for v in (x, new_x))
    told = set()
    for year in (1.0, 365.25, 3.156e7, 1e-9):
        f = fit_tally("power", tally(x, counts, "counts", exposure=year))
        told.add(heldout_test(f, tally(new_x, new_counts, "counts", exposure=year)).p)
    assert max(told) - min(told) < 1e-3, told  # drawn from the same worlds


def test_the_middle_of_a_grid_is_one_setting():
    """8, 16, 32, 64: two of them are as near the middle but for rounding, which metres and
    millimetres round otherwise; the groups' levels differ at the one and not at the other."""
    from kepler import anchor_point

    rng = np.random.default_rng(18)
    for grid in ([8, 16, 32, 64], [1, 10, 100, 1000], [1, 2, 5, 10], [0.1, 0.2, 0.4, 0.8], [4, 8, 16, 32, 64, 128]):
        x = np.repeat(np.array(grid, dtype=float), 3)
        y = x ** 0.5 * np.exp(0.1 * rng.standard_normal(len(x)))
        points = {round(anchor_point({"a": summarise(x * l, y), "b": summarise(x * l, y)}) / l, 9)
                  for l in (1.0, 1e3, 1e-3, 39.37, 0.3048, 1e9, 1e-15, 7.0)}
        assert len(points) == 1


def test_ties_ask_the_same_question_in_every_unit():
    """Two curves c + a x^b with one a at x = 1 and another at the middle of the data."""
    rng = np.random.default_rng(19)
    x = np.repeat([8.0, 11, 16, 23, 32], 5)
    noise = 0.3 * rng.standard_normal((2, len(x)))
    y = {"a": 3.0 + 2.5 * x ** 0.8 + noise[0], "b": 6.0 + 2.5 * x ** 1.0 + noise[1]}
    steep = {g: s * (x / 70) ** -40.0 * np.exp(0.08 * rng.standard_normal(len(x))) for g, s in (("a", 1e3), ("b", 2e3))}

    def chances(law, values, space, l):
        found = compare_sharing_runs(law, {g: summarise(x * l, v, space) for g, v in values.items()}, simulations=0)
        return {e.shared: e.p_value for e in found.entries}, sharing_verdict(found).shared

    for law, values, space in (("shifted_power", y, "linear"), ("power", steep, "log")):
        one, verdict = chances(law, values, space, 1.0)
        for l in (1e-3, 10.0, 1e6, 1e12):
            other, again = chances(law, values, space, l)
            assert again == verdict
            assert all(other[k] == pytest.approx(v, abs=1e-6) for k, v in one.items())


def test_groups_of_very_different_size_keep_their_own_scatter():
    rng = np.random.default_rng(20)
    x = np.repeat([4.0, 8, 16, 32, 64], 5)
    a, b = (2.0 * x ** 0.7 * np.exp(0.05 * rng.standard_normal(len(x))) for _ in range(2))

    def error(space, r):
        return fit_group_runs("power", {"a": summarise(x, a, space), "b": summarise(x, b * r, space)},
                              shared=("b",), scatter="varying").error("b")

    for r in (1e-6, 1e4, 1e9):
        assert error("log", r) == pytest.approx(error("log", 1.0), rel=1e-6)
    # on the linear scale a far larger group decides the shared exponent by itself
    alone = fit_runs("power", summarise(x, b, "linear"), varying=True).error("b")
    assert error("linear", 1e4) == pytest.approx(alone, rel=0.2)
    for r in (1e6, 1e9):
        assert error("linear", r) == pytest.approx(error("linear", 1e4), rel=1e-3)


def test_the_band_between_replicates_in_every_unit():
    """A power law's amplitude is its value where x is 1: in nanometres its spread between
    replicates is large and bent, and the band drawn from it was 5 to 66 times too wide."""
    rng = np.random.default_rng(21)
    at = np.array([10.0, 16, 24, 33, 52, 75, 112])
    curves = 2.5 * (at / 33) ** (0.7 + 0.05 * rng.standard_normal((10, 1))) * np.exp(0.05 * rng.standard_normal((10, 1)))
    one = predict(fit_replicates("power", at, curves, resamples=100).fit, at)
    for l in (1e3, 1e9, 1e-9):
        other = predict(fit_replicates("power", at * l, curves, resamples=100).fit, at * l)
        assert other[2] - other[1] == pytest.approx(one[2] - one[1], rel=1e-3)
    same = np.repeat((3.0 + 2.5 * at ** 0.7)[None], 3, axis=0)  # replicates that agree to rounding
    b = {round(fit_replicates("power", at, same * u, resamples=12).value("b"), 9) for u in (1.0, 1e3, 1e-3, 60.0, 1e-12)}
    assert len(b) == 1


def test_one_setting_written_in_two_ways_is_one():
    rng = np.random.default_rng(22)
    k = np.arange(5.0, 16.0)
    x = np.concatenate([k / 10, 0.1 * k])
    y = 2.0 * x + 0.01 * rng.standard_normal(len(x))
    assert len(np.unique(x)) > 11
    for l in (1.0, 100.0, 1e3, 1e-9, 0.3048):
        assert summarise(x * l, y).settings == 11 and summarise(x * l, y).dof == 11
        assert tally(x * l, np.arange(len(x)), "counts").settings == 11


def test_a_small_held_out_point_counts_beside_a_large_one():
    from kepler import heldout_statistic

    for r in (1.0, 1e7, 1e12):  # the first point is ten errors off, and both have 5% errors
        t = heldout_statistic([1.0, r], np.diag([1e-6, 1e-6 * r * r]), [1.5, r], [1, 1], None, None,
                              variances=[0.05 ** 2, (0.05 * r) ** 2])
        assert t.d2 == pytest.approx(0.25 / (1e-6 + 0.0025), rel=1e-6) and t.p < 1e-10


def test_the_error_of_a_median_of_precise_runs():
    """In log space another unit of y adds up to 44 to every value: beside that a scatter of a
    millionth drowned."""
    from kepler import maritz_jarrett

    values = 1e-6 * np.random.default_rng(23).standard_normal(25)
    assert maritz_jarrett(values + 43.7) == pytest.approx(maritz_jarrett(values), rel=1e-6)


def test_a_step_at_nothing_in_every_unit():
    """A threshold at x = 0 starts from no size of its own."""
    x = np.linspace(-3.0, 3.0, 7)
    survivors = [0, 1, 3, 5, 8, 9, 10]
    one = fit("logistic_p", x, survivors, likelihood="binomial", trials=10)
    assert abs(one.value("x0")) < one.error("x0")
    for l in (1e-19, 1e-6, 1e-3, 1e6, 1e19):
        other = fit("logistic_p", x * l, survivors, likelihood="binomial", trials=10)
        assert (other.value("k") * l, other.value("x0") / l) == pytest.approx((one.value("k"), one.value("x0")), rel=1e-5)
        assert other.error("x0") / l == pytest.approx(one.error("x0"), rel=1e-5)


def test_a_sharp_step_keeps_its_error_in_every_unit():
    """Far from the step a slope is 0 written as inf / inf, and is then taken by differences."""
    x = np.array([0.0, 0.25, 0.4, 0.499, 0.4995, 0.5, 0.5005, 0.501, 0.6, 0.75, 1.0])
    survivors = [0, 0, 0, 5, 5, 17, 24, 35, 40, 40, 40]
    one = fit("logistic_p", x, survivors, likelihood="binomial", trials=40)
    for l in (3e-9, 1e-9, 1e-10, 1e-15, 1e9):
        other = fit("logistic_p", x * l, survivors, likelihood="binomial", trials=40)
        assert other.error("x0") / l == pytest.approx(one.error("x0"), rel=1e-4)


@pytest.mark.parametrize("r", [0.36, 0.27])  # one size crosses one half on this grid, or all three do
def test_a_transition_in_every_unit_of_size_and_density(r):
    rng = np.random.default_rng(20)
    rho, L = (g.ravel() for g in np.meshgrid(np.linspace(0.20, 0.34, 8), [16.0, 32.0, 128.0]))
    p = 1 / (1 + np.exp(-3.0 * L ** 0.6 * (rho - r + 5.0 / L * (r > 0.3))))
    lives = rng.binomial(50, p)
    laws = ("crossover", "sharpening", "fss_logistic")
    one = [fit(law, {"rho": rho, "L": L}, lives, likelihood="binomial", trials=50) for law in laws]
    for l, d in ((1e-3, 1.0), (1e15, 1.0), (1e-19, 1.0), (1.0, 1e-6), (1.0, 1e9), (5e-3, 1e3)):
        other = [fit(law, {"rho": rho * d, "L": L * l}, lives, likelihood="binomial", trials=50) for law in laws]
        assert [f.rss for f in other] == pytest.approx([f.rss for f in one], abs=1e-3)
        assert other[1].value("r") / d == pytest.approx(one[1].value("r"), rel=1e-5)


def test_an_empty_count_rewards_no_rate_below_zero():
    """Counts 0 0 1 2 2: with nothing counted the likelihood of a rate is e^-rate, which would grow
    without end below zero."""
    x = np.array([1.0, 2, 4, 8, 16])
    names = ("constant", "logarithmic", "linear", "power")
    for counts in ([0, 0, 1, 2, 2], [0, 0, 1, 5, 20], [0, 0, 0, 0, 3]):
        best = set()
        for exposure in (1.0, 365.25, 3.156e7, 1e-12):
            fits = [fit(law, x, counts, likelihood="poisson", exposure=exposure) for law in names]
            expected = np.array([predict(f, x)[0] * exposure for f in fits])
            assert np.all(expected > -1e-3), expected.min()
            best.add(rank(fits).best.name)
        assert len(best) == 1, best


def test_a_line_through_empty_settings_is_worked_out():
    """Its rate is nothing at the lowest settings: they say that the count there is under about one."""
    x, runs = np.repeat([1.0, 2, 4, 8, 16, 32], 4), [0] * 12 + [0, 1, 0, 1, 1, 2, 0, 3, 4, 2, 6, 3]
    line = fit_tally("linear", tally(x, runs, kind="counts"))
    assert not line.ill_conditioned and line.value("a") == pytest.approx(0.11, abs=0.02)
    assert line.error("b") > 0.05 and np.all(predict(line, x)[0] >= 0)


def test_counts_that_rise_from_nothing_are_a_line():
    """The setting at 0 has no counts, and fewer runs than the others: the line is right, its errors hold
    the truth, and it passes the test at a new setting where nothing is expected."""
    named = held = passed = 0
    x, new_x = np.repeat(np.arange(11.0), [1] + [3] * 10), np.repeat([0.0, 12.0], 3)
    for key in range(20):
        rng = np.random.default_rng([25, key])
        counts = tally(x, rng.poisson(2.0 * x), "counts")
        fits = [fit_tally(law, counts) for law in ("constant", "linear", "exponential", "power")]
        line = fits[1]
        named += rank(fits[:3]).best.name == "linear"
        low, high = intervals(line)["b"]
        held += low <= 0.0 <= high
        passed += heldout_test(line, tally(new_x, rng.poisson(2.0 * new_x), "counts")).p > 0.01
    assert named >= 19 and held >= 18 and passed >= 18


def test_a_constant_too_large_to_be_held_says_so():
    """Lives against stress, falling as its 17.5th power: in pascals the constant is 1e155, and the
    square of its error is beyond a double."""
    rng = np.random.default_rng(21)
    stress = np.linspace(200.0, 420.0, 12)
    lives = 1e6 * (stress / 300.0) ** -17.5 * np.exp(0.1 * rng.standard_normal(12))
    one = fit("power", stress, lives, space="log")
    assert not one.ill_conditioned and one.value("b") == pytest.approx(-17.5, abs=0.5)
    pascal = fit("power", stress * 1e6, lives, space="log")
    assert pascal.ill_conditioned and "give x in" in pascal.message


@pytest.mark.parametrize("family", ["power_law", "exponential", "lognormal", "truncated_power_law"])
def test_tails_in_every_unit(family):
    draws = 2.0 + np.random.default_rng(22).exponential(3.0, 300)
    one = fit_distribution(draws, family, xmin=2.0)
    assert all(np.isfinite(e) for e in one.stderr.values())
    for u in (1e-19, 1e-6, 1e5, 1e6, 1e19):
        other = fit_distribution(draws * u, family, xmin=2.0 * u)
        for name, value_, scale in ((n, v, 1.0 / u if n == "lambda" else 1.0) for n, v in one.params.items()):
            shift = np.log(u) if name == "mu" else 0.0
            assert other.params[name] == pytest.approx(value_ * scale + shift, rel=1e-4)
            assert other.stderr[name] == pytest.approx(one.stderr[name] * scale, rel=1e-3)


def test_an_exact_law_in_every_unit():
    """An odd part, 1 1 3 1 5 3 7 1, in thousandths or sixtieths; and data that are not whole."""
    n, y = list(range(1, 9)), [1, 1, 3, 1, 5, 3, 7, 1]
    one = find_integer_laws(n, y)
    for unit in (Fraction(1000), Fraction(1, 60), Fraction(3, 7)):
        other = find_integer_laws(n, [v * unit for v in y])
        assert len(other) == len(one) and other[0].expression.endswith("odd(n)")
        assert all(b(m) == a(m) * unit for a, b in zip(one, other) for m in range(9, 40))
    decimal = find_integer_laws(range(1, 11), [(m * m - m + 41) / 1000 for m in range(1, 11)])[0]
    assert decimal(20) == Fraction(421, 1000)
    with pytest.raises(ValueError, match="whole"):
        find_integer_laws([1.5, 2.5, 3.5, 4.5], [37, 57, 77, 97])


# --- what the data do not say is refused in every unit ------------------------------------------

def test_a_constant_the_data_never_see_is_refused_in_every_unit():
    """Flat data and a decay that was over long before the first measurement: tau = 11 +- 1e59."""
    x = 2000.0 + np.arange(15.0)
    y = 4.0 * (1 + 0.01 * np.random.default_rng(11).standard_normal(15))
    for l, u in itertools.product((1e-9, 1.0, 1e9), (1e-12, 1.0, 1e12)):
        f = fit("relaxation", x * l, y * u, p0=[4.0 * u, 1.0 * u, 11.0 * l])
        assert f.ill_conditioned, (l, u, f.params, f.stderr)
        assert rank([f, fit("constant", x * l, y * u)]).best.name == "constant"


def test_one_law_that_imitates_another_is_refused_in_every_unit():
    """An algebraic decay runs off to an exponential one, with tau and b going to infinity together."""
    rng = np.random.default_rng(12)
    x = np.linspace(0.0, 40.0, 15)
    y = 2.0 + 5.0 * np.exp(-x / 9.0) + 0.05 * rng.standard_normal(15)
    for l, u in ((1.0, 1.0), (1e-12, 1.0), (1.0, 1e9), (1e6, 1e-9)):
        fits = [fit(law, x * l, y * u) for law in ("relaxation", "algebraic_relaxation")]
        assert not fits[0].ill_conditioned and fits[1].ill_conditioned
        assert rank(fits).best.name == "relaxation"


def test_terms_that_cancel_only_because_of_how_the_law_is_written():
    """a log x + b with x in nanometres, and a x + b over calendar years, are two large terms that
    leave a small one, and sound laws. c + a x^b that imitates a logarithm is not one."""
    rng = np.random.default_rng(13)
    x = np.linspace(1.0, 20.0, 20)
    y = 4.5 * np.log(x) - 8.0 + 0.05 * rng.standard_normal(20)
    for l in (1e-15, 1e-9, 1e-3, 1.0, 1e3, 1e9, 1e15):
        fits = [fit(law, x * l, y) for law in ("linear", "power", "logarithmic", "exponential")]
        assert rank(fits).best.name == "logarithmic"
        assert cancellation_ratio(fits[2].expression, x * l, y) < 2
    years = np.arange(1990.0, 2021.0)
    line = fit("linear", years, 3.0 + (years - 1990.0) + 0.3 * rng.standard_normal(31))
    assert not line.ill_conditioned and cancellation_ratio(line.expression, years, line.params[0] * years) < 200
    disguised = sympy.sympify("5000.0*x**0.001 - 5000.0")
    assert cancellation_ratio(disguised, x, np.log(x)) > 100


def test_two_laws_that_hold_exactly_tie_in_every_unit():
    """y = 2x is a line and a power law. Which leaves less is rounding, and says nothing."""
    for u in (1.0, 100.0, 1000.0, 1e-9, 0.3048):
        fits = [fit(law, SETTINGS, 2.0 * SETTINGS * u) for law in ("power", "linear")]
        assert abs(fits[0].bic - fits[1].bic) < 1e-6
        better = rank([*fits, fit("shifted_power", SETTINGS, 2.0 * SETTINGS * u)])
        assert better.best.n_constants == 2


# --- the smaller tools --------------------------------------------------------------------------

def test_linear_equations_are_solved_exactly():
    t = np.linspace(0.0, 25.0, 60)
    for c1, c2 in ((0.6, 4.0), (5.0, 1.0), (2.0, 1.0), (-0.2, 1.0), (3.0, 0.0), (0.0, 0.0), (0.0, -0.04), (4.0, 1e-9)):
        y = simulate_linear_ode({"order": 2, "C1": c1, "C2": c2}, t, 1.5, -0.2)
        roots = np.roots([1.0, c1, c2]).astype(complex)
        if abs(roots[0] - roots[1]) > 1e-3:
            a = np.linalg.solve(np.array([[1, 1], roots]), np.array([1.5, -0.2], dtype=complex))
            assert y == pytest.approx((a[0] * np.exp(roots[0] * t) + a[1] * np.exp(roots[1] * t)).real, rel=1e-6, abs=1e-9)
        assert y[0] == 1.5
        for l, u in ((1e-12, 1.0), (1e9, 1e-9), (1.0, 1e12)):
            other = simulate_linear_ode({"order": 2, "C1": c1 / l, "C2": c2 / l ** 2}, t * l, 1.5 * u, -0.2 * u / l)
            assert other / u == pytest.approx(y, rel=1e-9, abs=1e-12)


def test_a_differential_equation_is_refitted_in_every_unit():
    rng = np.random.default_rng(14)
    t = np.linspace(0.0, 20.0, 80)
    clean = simulate_linear_ode({"order": 2, "C1": 0.6, "C2": 4.0}, t, 1.5, -0.2)
    y = clean + 0.005 * rng.standard_normal(len(t))
    one = refine_ode({"order": 2, "C1": 0.5, "C2": 3.5}, t, y)
    assert not one["ill_conditioned"] and one["C1"] == pytest.approx(0.6, abs=0.01)
    for l, u in ((1e-12, 1.0), (1e6, 1e-9), (1.0, 1e9), (60.0, 1.0)):
        other = refine_ode({"order": 2, "C1": 0.5 / l, "C2": 3.5 / l ** 2}, t * l, y * u)
        assert (other["C1"] * l, other["C2"] * l ** 2) == pytest.approx((one["C1"], one["C2"]), rel=1e-6)
        assert (other["ill_conditioned"], other["improved"]) == (False, True)
        assert other["r2"] == pytest.approx(one["r2"], abs=1e-9)


def test_an_exact_swing_is_not_refused_for_what_is_nothing():
    """Undamped, or let go at rest: the solver brings the damping, or the first speed, down to 1e-17,
    and a millionth of that is no step to take a slope with."""
    t = np.linspace(0.0, 10.0, 100)
    for c1, v0 in ((0.0, 0.0), (0.0, 1.3), (0.4, 0.0)):
        y = simulate_linear_ode({"order": 2, "C1": c1, "C2": 4.0}, t, 1.0, v0)
        for by_x, by_y in ((1.0, 1.0), (1e-9, 1e6), (3600.0, 1e-9)):
            out = refine_ode({"order": 2, "C1": (c1 + 0.02) / by_x, "C2": 4.1 / by_x ** 2}, t * by_x, y * by_y)
            assert not out["ill_conditioned"] and out["r2"] > 1 - 1e-12
            assert (out["C1"] * by_x, out["C2"] * by_x ** 2) == pytest.approx((c1, 4.0), abs=1e-9)


def test_a_series_that_never_varies():
    for u in (1.0, 1e-6, 0.3048, 1e9):
        out = refine_ar(np.full(50, 3.0) * u, [0.5])
        assert out["coefficients"] == [0.5] and out["stationary"] and not out["improved"]


def test_constants_are_counted_where_they_stand():
    assert count_constants(sympy.sympify("2.0*x + 2.0")) == 2


def test_a_small_constant_is_not_zero():
    assert not any(m.expression == "0" for m in identify(1e-20, 1e-22))
    assert identify(1e-25, 1e-22)[0].expression == "0"


def test_slopes_that_cannot_be_written_out_are_taken_by_differences():
    a, b = sympy.symbols("a b")
    f, g = gradient_fn(a * sympy.Abs(X - b), [a, b], [X])
    at = np.array([1.0, 2.0, 5.0])
    assert f([at], [2.0, 3.0]) == pytest.approx([4.0, 2.0, 4.0])
    assert g([at], [2.0, 3.0]) == pytest.approx(np.array([[2.0, 2.0], [1.0, 2.0], [2.0, -2.0]]), rel=1e-5)


@pytest.mark.parametrize("law", list(TRUTHS))
def test_starting_guesses_go_with_the_unit(law):
    """Judged by the curve they give; flat, falling and negative data as well."""
    rng = np.random.default_rng(15)
    shapes = (value(law, TRUTHS[law], SETTINGS), 9.0 * np.exp(-SETTINGS / 6), SETTINGS - 15.0, -4.0 - 0.3 * SETTINGS,
              np.full(len(SETTINGS), 5.0))
    for y in shapes:
        y = y if np.ptp(y) == 0 else y + 0.01 * rng.standard_normal(len(SETTINGS))
        base = value(law, LAWS[law].initial(SETTINGS, y), SETTINGS)
        for l, u in UNITS:
            there = value(law, LAWS[law].initial(SETTINGS * l, y * u), SETTINGS * l) / u
            assert there == pytest.approx(base, abs=1e-6 * np.max(np.abs(y)))


@pytest.mark.parametrize("law", [name for name in LAWS if LAWS[name].others is not None])
def test_further_starts_go_with_the_unit(law):
    rng = np.random.default_rng(24)
    chance = law in ("logistic_p", "window")
    shapes = [value("window", [0.9, 8.0, 0.6, 30.0], SETTINGS), value("logistic_p", [-0.2, 15.0], SETTINGS)] if chance else [
        value(law, TRUTHS[law], SETTINGS), 7.0 - 0.02 * SETTINGS ** 1.6, 0.3 * SETTINGS - 5.0]
    for y in shapes:
        y = rng.binomial(200, y) / 200 if chance else y + 0.01 * rng.standard_normal(len(SETTINGS))
        base = np.array([value(law, p, SETTINGS) for p in LAWS[law].starts(SETTINGS, y)])
        assert len(base) > 1 or (law == "shifted_power") == bool(np.any(y <= 0))
        for l, u in UNITS:
            u = 1.0 if chance else u
            there = np.array([value(law, p, SETTINGS * l) / u for p in LAWS[law].starts(SETTINGS * l, y * u)])
            assert there == pytest.approx(base, abs=1e-6 * np.max(np.abs(y)))


def test_intervals_in_every_unit():
    rng = np.random.default_rng(16)
    y = 5.0 * SETTINGS ** 0.6 * np.exp(0.05 * rng.standard_normal(len(SETTINGS)))
    one = intervals(fit("power", SETTINGS, y, space="log"))
    for l, u in UNITS:
        other = intervals(fit("power", SETTINGS * l, y * u, space="log"))
        assert other["b"] == pytest.approx(one["b"], rel=1e-6)
