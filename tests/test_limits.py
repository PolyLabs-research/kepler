"""Fits that used to be refused, or that ended in the wrong place, and what is said of a law that has
run to its limit (kepler.solve): a step sharper than the settings are apart, a decay over before the
second of them. Most of it was found by an independent review (benchmark/HISTORY.md, December 2026)."""
import numpy as np
import pytest

from kepler import (fit, fit_groups, fit_runs, fit_tally, heldout_test, identify_fit, intervals, predict, rank,
                    summarise, tally)


def law_of(name, params, x, rng, noise, **kw):
    curves = {"step": lambda c, k, x0: c / (1 + np.exp(-k * (x - x0))), "decay": lambda a, t: a * np.exp(-x / t),
              "relaxation": lambda c, a, t: c + a * np.exp(-x / t)}
    clean = curves[name](*params)
    return clean + noise * np.max(np.abs(clean)) * rng.standard_normal(len(x))


# --- a law at its limit ---------------------------------------------------------------------------

def test_a_step_sharper_than_the_settings_are_apart_is_a_step():
    """Its height is known and its steepness only bounded, whether a setting lies on the edge or not."""
    x, named = np.linspace(1.0, 10.0, 12), 0
    for key in range(20):
        rng = np.random.default_rng([1, key])
        middle, k = rng.uniform(4.0, 7.0), rng.choice([6.0, 12.0, 40.0])
        fits = [fit(law, x, law_of("step", (5.0, k, middle), x, np.random.default_rng([2, key]), 0.03))
                for law in ("constant", "linear", "logistic")]
        best = rank(fits)
        named += best.best.name == "logistic" and best.confident
        step = fits[2]
        if "only bound" in step.message:
            assert step.error("k") > step.value("k") and step.error("c") < 0.1
            assert step.value("c") == pytest.approx(5.0, abs=5 * step.error("c"))
            y, low, high = predict(step, x)
            assert np.max(high - low) < 2.0  # known at the settings, and hardly at all within the jump
            inside = np.linspace(x[np.argmax(np.diff(y))], x[np.argmax(np.diff(y)) + 1], 12)[1:-1]
            assert np.max(predict(step, inside)[2] - predict(step, inside)[1]) > 100
    assert named >= 18


@pytest.mark.parametrize("name, params", [("decay", (4.0, 0.2)), ("relaxation", (1.0, 3.0, 0.2))])
def test_a_decay_that_is_over_before_the_second_setting_is_a_decay(name, params):
    x, sound = np.linspace(0.0, 10.0, 11), 0
    for key in range(20):
        y = law_of(name, params, x, np.random.default_rng([3, key]), 0.03)
        f = fit("exponential" if name == "decay" else name, x, y)
        sound += not f.ill_conditioned and f.r2 > 0.9
    assert sound >= 19


def test_what_plays_no_part_in_the_data_is_still_refused():
    """The fall of a window that has not begun by the last setting; the shape of a term that is nothing."""
    x = np.linspace(0.0, 1.0, 19)
    lives = np.random.default_rng(4).binomial(40, 1 / (1 + np.exp(-20 * (x - 0.4))))
    assert fit("window", x, lives, likelihood="binomial", trials=40).ill_conditioned
    for level in (0.0, 5.0, 0.1):
        flat = np.full(8, level)
        for law in ("relaxation", "shifted_power", "stretched_exponential", "algebraic_relaxation"):
            assert fit(law, np.arange(1.0, 9.0), flat).ill_conditioned, (law, level)
        assert not fit("linear", np.arange(1.0, 9.0), flat).ill_conditioned


def test_no_confidence_while_a_refused_law_does_far_better():
    """The rise of a step whose top was never seen: nobody can say where it lies, but it is not a line."""
    x = np.linspace(0.0, 5.0, 12)
    y = 1e3 / (1 + np.exp(-1.2 * (x - 9.0))) * np.exp(0.02 * np.random.default_rng(5).standard_normal(12))
    best = rank([fit(law, x, y) for law in ("constant", "linear", "logistic")])
    logistic = next(e for e in best.entries if e.name == "logistic")
    if not logistic.eligible:
        assert not best.confident and "logistic does better by" in best.note


# --- the right valley -----------------------------------------------------------------------------

def test_an_equation_with_two_decays_is_not_left_with_one():
    x, found = np.linspace(0.5, 10.0, 24), 0
    for a, b, t1, t2 in ((2, 3, 1, 8), (1, 5, 0.5, 12), (5, 1, 0.5, 8), (3, 3, 0.5, 6)):
        clean = a * np.exp(-x / t1) + b * np.exp(-x / t2)
        y = clean + 0.005 * np.random.default_rng([6, a]).standard_normal(24)
        f = fit("1.0*exp(-x/2.0) + 1.0*exp(-x/10.0)", x, y)
        found += not f.ill_conditioned and f.rss <= 1.001 * np.sum((y - clean) ** 2)
    assert found == 4


def test_an_equation_s_own_numbers_need_not_be_near():
    x, right = np.linspace(0.0, 1.0, 11), 0
    for a in (0.5, 2.0):
        for b in (-1.0, -3.0, -6.0, 2.0):
            for c in (-2.0, 0.5, 5.0):
                for text in ("1.0*exp(-0.1*x) + 1.0", "1.0*exp(1.0*x) + 1.0"):
                    f = fit(text, x, c + a * np.exp(b * x))
                    right += not f.ill_conditioned and f.r2 > 0.99999
    assert right == 48


def test_unequal_errors_do_not_choose_the_wrong_side():
    x = np.array([.5, 1.364, 2.227, 3.091, 3.955, 4.818, 5.682, 6.545, 7.409, 8.273, 9.136, 10])
    y = np.array([6.545, 7.097, 6.966, 6.267, 5.989, 5.578, 5.383, 5.047, 4.767, 4.622, 4.512, 3.996])
    s = np.array([.6603, .08704, .4637, .04095, .07408, .1669, .02787, .07685, .1897, .04897, .04346, .2203])
    f = fit("relaxation", x, y, sigma=s)
    assert f.rss == pytest.approx(8.29, abs=0.01) and not f.ill_conditioned and f.value("tau") > 0


def test_one_wild_value_does_not_turn_a_step_over():
    x, sound = np.linspace(1.0, 10.0, 40), 0
    for key in range(10):
        rng = np.random.default_rng([7, key])
        y = law_of("step", (5.0, 1.5, 5.0), x, rng, 0.03)
        y[rng.integers(0, 40)] = -6.0
        f = fit("logistic", x, y)
        sound += not f.ill_conditioned and f.value("c") > 0
    assert sound >= 8


# --- where the data lie ---------------------------------------------------------------------------

@pytest.mark.parametrize("tau", [3.0, 40.0, 3000.0])
def test_settings_that_double_each_time(tau):
    """1 to 65,536: the plain middle of x lies where a decay from the first settings is long dead."""
    x, rng = 2.0 ** np.arange(17), np.random.default_rng(8)
    clean = 1 + 4 * np.exp(-x / tau)
    one = fit("relaxation", x, clean + 0.02 * rng.standard_normal(17))
    assert not one.ill_conditioned and one.value("tau") == pytest.approx(tau, abs=5 * one.error("tau"))
    many = np.repeat(x, 4)
    y = 1 + 4 * np.exp(-many / tau) + 0.02 * rng.standard_normal(68)
    assert not fit_runs("relaxation", summarise(many, y)).ill_conditioned
    group = np.repeat(["a", "b"], 17)
    both = fit_groups("relaxation", np.tile(x, 2), np.concatenate([clean, 2 * clean]) + 0.02 * rng.standard_normal(34),
                      group, shared=("tau",))
    assert both.success and not both.ill_conditioned
    assert both.value("tau") == pytest.approx(tau, abs=5 * both.error("tau"))
    assert not fit("relaxation", x, clean + 0.02 * rng.standard_normal(17), sigma=0.02, sigma_x=0.001 * x).ill_conditioned


def test_a_line_over_day_numbers_and_seconds():
    """The slope over a tenth of a day at day 59,000, and over a minute at 1.7 billion seconds."""
    for start, span in ((59000.0, 0.1), (2460000.0, 0.1), (1.7e9, 60.0)):
        x = start + span * np.linspace(0.0, 1.0, 25)
        y = 5.0 + 4.0 * (x - x.mean()) / span + 0.1 * np.random.default_rng(9).standard_normal(25)
        near = fit("linear", x - start, y)
        for f in (fit("linear", x, y), fit("1.0*x + 1.0", x, y), fit("linear", x, y, p0=[1.0, 1.0])):
            assert not f.ill_conditioned
            slope = f.param_names.index("a") if "a" in f.param_names else int(np.argmin(np.abs(f.params)))
            assert f.params[slope] == pytest.approx(near.value("a"), rel=1e-6)
            assert f.stderr[slope] == pytest.approx(near.error("a"), rel=1e-6)
            here, there = predict(near, x - start), predict(f, x)
            assert there[2] - there[1] == pytest.approx(here[2] - here[1], rel=1e-4)


def test_a_law_in_one_over_x_at_x_of_nothing():
    x = np.arange(10.0)
    y = np.where(x > 0, 3.0 * np.exp(-2.0 / np.where(x > 0, x, 1.0)), 0.0) + 0.01 * np.random.default_rng(10).standard_normal(10)
    f = fit("1.0*exp(-1.0/x)", x, y)
    assert not f.ill_conditioned and sorted(f.params) == pytest.approx([-2.0, 3.0], abs=0.05)


def test_exact_data_are_known_as_well_as_they_are_written():
    x = np.arange(1.0, 11.0)
    f = fit("relaxation", x, 5.0 - 0.1 * np.exp(-4.0 * x))
    assert 0 < f.error("tau") < 1e-6
    named = identify_fit(f)
    assert named["a"][0].expression == "-1/10" and named["tau"][0].expression == "1/4"
    assert identify_fit(fit("linear", x, 0.1 * x))["b"][0].expression == "0"


# --- counts and times at the edge of what they can be ---------------------------------------------

def test_an_error_at_the_edge_holds_the_truth():
    """0.3 counts expected at x = 0, and none seen: the line's level is not known to a millionth."""
    x, held = np.arange(11.0), 0
    for key in range(60):
        counts = np.random.default_rng([11, key]).poisson(2.0 * x + 0.3)
        low, high = intervals(fit("linear", x, counts, likelihood="poisson"))["b"]
        held += low <= 0.3 <= high
    assert held >= 54
    wide = fit("linear", x, 2.0 * x, likelihood="poisson")
    y, low, high = predict(wide, 0.0)
    assert 0 <= low <= y < 1e-6 < high < 3


def test_a_few_capped_times_know_that_their_spread_was_found_from_them():
    x, held = np.geomspace(1.0, 100.0, 6), 0
    for key in range(100):
        times = 3 * x ** 0.7 * np.exp(0.3 * np.random.default_rng([12, key]).standard_normal(6))
        f = fit("power", x, times, likelihood="censored")
        low, high = intervals(f)["b"]
        held += low <= 0.7 <= high
        assert f.error_dof == 4
    assert held >= 88  # 95 expected; with the normal's quantile and the spread as found, 83


def test_counts_of_rare_events_and_a_law_that_is_nothing_at_zero():
    x, new = np.repeat(np.arange(1.0, 7.0), 3), np.repeat([7.0, 8.0], 3)
    for key in range(10):
        rng = np.random.default_rng([13, key])
        f = fit_tally("constant", tally(x, rng.poisson(0.1, 18), "counts"))
        assert 0 <= heldout_test(f, tally(new, rng.poisson(0.1, 6), "counts")).p <= 1
    x = np.repeat(np.arange(6.0), 3)
    f = fit_tally("2.0*x", tally(x, np.random.default_rng(14).poisson(4.0 * x), "counts"))
    assert not f.ill_conditioned and f.params[0] == pytest.approx(4.0, abs=4 * f.stderr[0])
