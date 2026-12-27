"""Fits that used to be refused, or that ended in the wrong place, and what is said of a law that has
run to its limit (kepler.solve): a step sharper than the settings are apart, a decay over before the
second of them. Most of it was found by an independent review (benchmark/HISTORY.md, December 2026)."""
import numpy as np
import pytest

from kepler import (Law, compare_replicates, fit, fit_groups, fit_runs, fit_tally, heldout_test, identify_fit, intervals,
                    predict, rank, summarise, tally)
from kepler.solve import minimise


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


def test_two_decays_whose_rates_meet_on_the_way_are_not_at_their_limit():
    """NIST's MGH17 from its far start. On the way the two rates come together and both amplitudes grow:
    neither is told apart there, the curve hardly moves, and it looks like a limit. It is not one, and a
    fit that is cut off there has to go on."""
    law = Law("two_decays", "b1 + b2*exp(-x*b4) + b3*exp(-x*b5)", ("b1", "b2", "b3", "b4", "b5"), "NIST StRD",
              lambda x=None, y=None: [0.5, 1.5, -1.0, 0.01, 0.02])
    true = np.array([0.37541, 1.93585, -1.46469, 0.0128675, 0.0221227])
    x = 10.0 * np.arange(33)
    y = true[0] + true[1] * np.exp(-x * true[3]) + true[2] * np.exp(-x * true[4])
    y = y + 1.3e-3 * np.random.default_rng(17).standard_normal(33)
    near, far = fit(law, x, y), fit(law, x, y, p0=[50.0, 150.0, -100.0, 1.0, 2.0])
    assert not near.ill_conditioned and not far.ill_conditioned
    assert far.params == pytest.approx(near.params, rel=1e-6)  # each constant in its own place, too
    assert np.all(np.abs(np.array(far.params) - true) < 5 * np.array(far.stderr))


def test_a_plateau_that_a_poor_start_led_to_is_not_the_end():
    """With one of two rates a hundred times too fast its term is over before the second setting: the sum
    is flat there, and hundreds of times what it could be."""
    law = Law("rise_and_fall", "a*(exp(-k*x) - exp(-m*x))", ("a", "k", "m"), "test", lambda x=None, y=None: [1.0, 0.03, 0.3])
    x, found = np.linspace(0.0, 200.0, 24), 0
    for key in range(12):
        rng = np.random.default_rng([170, key])
        k, m = 10 ** rng.uniform(-1.8, -1.2), 10 ** rng.uniform(-0.9, -0.5)
        y = 2.0 * (np.exp(-k * x) - np.exp(-m * x)) + 2e-3 * rng.standard_normal(24)
        near, far = fit(law, x, y, p0=[2.0, k, m]), fit(law, x, y, p0=[2.0, k, 100 * m])
        found += far.rss <= near.rss * (1 + 1e-6) and not far.ill_conditioned
    assert found >= 11


@pytest.mark.parametrize("sharp", [40.0, 400.0, 4000.0, 4e6])
def test_a_step_is_seen_however_sharp_it_is(sharp):
    """What a step does between two settings was looked for on a grid, which the sharpest slip through."""
    x = np.linspace(1.0, 10.0, 12)
    y = np.where(x > 5.3, 5.0, 0.0) + 0.05 * np.random.default_rng(171).standard_normal(12)
    f = fit("logistic", x, y, p0=[5.0, sharp, 5.3])
    assert not f.ill_conditioned and "only bound" in f.message and f.value("c") == pytest.approx(5.0, abs=0.2)
    group = np.repeat(["a", "b"], 12)
    both = fit_groups("logistic", np.tile(x, 2), np.concatenate([y, 2 * y]), group, shared=("k", "x0"),
                      p0=[5.0, 10.0, sharp, 5.3])
    assert both.success and not both.ill_conditioned


def test_resamples_of_a_law_at_its_limit_are_fitted_too():
    """A decay that is over before the second setting, in eight replicates: it is chosen in every resample."""
    x = np.linspace(0.0, 10.0, 11)
    Y = 1 + 3 * np.exp(-x / 0.1) + 0.1 * np.random.default_rng(5).standard_normal((8, 11))
    assert compare_replicates(["linear", "relaxation"], x, Y, resamples=25).shares["relaxation"] >= 0.95


@pytest.mark.parametrize("shared", [(), ("tau",)])
def test_groups_of_decays_over_before_the_second_setting(shared):
    """About one middle for all groups such a decay is less than a double holds, and its amplitude more. With
    nothing shared the groups' fit is each group's own."""
    x = np.linspace(0.0, 10.0, 11)
    for key in range(12):
        rng = np.random.default_rng([172, key])
        tau = 10 ** rng.uniform(-2.0, -0.7)
        ya, yb = (1 + c * np.exp(-x / tau) + 0.1 * rng.standard_normal(11) for c in (5.0, 9.0))
        both = fit_groups("relaxation", np.tile(x, 2), np.concatenate([ya, yb]), np.repeat(["a", "b"], 11), shared=shared)
        own = [fit("relaxation", x, y) for y in (ya, yb)]
        assert both.success and not both.ill_conditioned
        assert both.value("a", "b") == pytest.approx(9.0, abs=5 * both.error("a", "b"))
        assert both.rss >= sum(f.rss for f in own) * (1 - 1e-6)
        if not shared:
            assert both.rss == pytest.approx(sum(f.rss for f in own), rel=1e-6)


def test_runs_of_a_decay_over_before_the_second_setting_with_varying_scatter():
    """No setting moves its tau, or as good as none, and the variance of that is more than a double holds."""
    x = np.tile(np.linspace(0.0, 10.0, 11), 4)
    for key in range(12):
        rng = np.random.default_rng([173, key])
        y = 1 + 5 * np.exp(-x / 10 ** rng.uniform(-2.0, -0.7)) + 0.1 * rng.standard_normal(44)
        f = fit_runs("relaxation", summarise(x, y), varying=True)
        assert f.success and not f.ill_conditioned and f.value("a") == pytest.approx(5.0, abs=5 * f.error("a"))


def test_a_constant_that_moves_nothing_stays_where_it_is():
    """The slope of a step's steepness is some 1e-15 here: a promise that a step of 1e15 takes away what is
    left. It used to be taken."""
    x = np.linspace(1.0, 10.0, 12)
    y = np.where(x > 5.3, 5.0, 0.0) + 0.05 * np.random.default_rng(171).standard_normal(12)

    def law(p):
        return p[0] / (1 + np.exp(-p[1] * (x - p[2])))

    def slopes(p):
        up, edge = 1 / (1 + np.exp(-p[1] * (x - p[2]))), np.exp(-p[1] * np.abs(x - p[2]))
        bend = p[0] * edge / (1 + edge) ** 2  # (up * (1 - up), and not lost in the last digit of 1)
        return np.column_stack([up, bend * (x - p[2]), -bend * p[1]])

    sol = minimise(lambda p: law(p) - y, [4.0, 90.0, 5.55], slopes, size=2.5)
    assert sol.converged and sol.at_limit and sol.params[0] == pytest.approx(np.mean(y[x > 5.3]), rel=1e-9)
    assert sol.params[1] == 90.0 and sol.params[2] == 5.55
    free = minimise(lambda p: law(p) - y, [4.0, 3.0, 5.0], slopes, size=2.5)  # (and moves where it can)
    assert free.params[1] != 3.0 and np.sum((law(free.params) - y) ** 2) < 1.01 * np.sum((law(sol.params) - y) ** 2)


@pytest.mark.parametrize("law, true, which", [("logistic", (5.0, 1.5, 4.0), 1), ("logistic", (5.0, 1.5, 4.0), 2),
                                              ("exponential", (5.0, -0.4), 1), ("relaxation", (1.0, 5.0, 2.0), 2)])
def test_a_plateau_is_not_a_limit(law, true, which):
    """A start with one constant far out of sight (a step a million times too sharp, a middle in another
    town) lies where nothing moves the curve, which is what a law at its limit looks like. Going back
    from a true limit leads nowhere; from here it leads down."""
    x = np.linspace(0.0, 10.0, 21)
    curve = {"logistic": lambda c, k, x0: c / (1 + np.exp(-k * (x - x0))), "exponential": lambda a, b: a * np.exp(b * x),
             "relaxation": lambda c, a, t: c + a * np.exp(-x / t)}[law]
    y = curve(*true) + 0.05 * np.random.default_rng(174).standard_normal(21)
    best = fit(law, x, y)
    for factor in (1e-6, 1e-4, 1e4, 1e6):
        start = np.array(true)
        start[which] *= factor
        f = fit(law, x, y, p0=start)
        assert not f.ill_conditioned and f.params == pytest.approx(best.params, rel=1e-6), factor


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
