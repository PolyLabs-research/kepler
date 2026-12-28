"""Fits that used to be refused, or that ended in the wrong place, and what is said of a law that has
run to its limit (kepler.solve): a step sharper than the settings are apart, a decay over before the
second of them. Most of it was found by an independent review (benchmark/HISTORY.md, December 2026)."""
import numpy as np
import pytest

from kepler import (Law, compare_replicates, compare_sharing, compare_sharing_runs, fit, fit_group_runs, fit_groups,
                    fit_runs, fit_tally, get_law, heldout_statistic, heldout_test, identify_fit, intervals, lack_of_fit,
                    predict, predict_covariance, rank, summarise, tally)
from kepler.likelihoods import Binomial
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
            assert step.error("k") > step.value("k") and step.error("c") < 0.15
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
    assert both.success and not both.ill_conditioned and "only bound" in both.message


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
    for key in (23, 24, 44, 50):  # (four of sixty that it was refused in)
        rng = np.random.default_rng([77, key, 10])
        tau, _ = 10 ** rng.uniform(-2.0, -0.7), rng.standard_normal(22)
        f = fit_runs("relaxation", summarise(x, 1 + 5 * np.exp(-x / tau) + 0.1 * rng.standard_normal(44)), varying=True)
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


@pytest.mark.parametrize("start", [(5.0, 1.5e4, 400.0), (5.0, 1.5, 0.004), (5.0, 1500.0, 4.0)])
def test_more_than_one_constant_may_be_out_of_sight(start):
    """Each is found in turn: how steep the step is only shows once its middle is among the data."""
    x = np.linspace(0.0, 10.0, 21)
    y = 5.0 / (1 + np.exp(-1.5 * (x - 4.0))) + 0.05 * np.random.default_rng(174).standard_normal(21)
    near, far = fit("logistic", x, y), fit("logistic", x, y, p0=start)
    assert not far.ill_conditioned and far.rss == pytest.approx(near.rss, rel=1e-6)


def test_a_given_start_that_leads_nowhere_has_others_beside_it():
    """The middle at 0.015, for data from 10 to 20: no single constant leads down from there."""
    x = np.linspace(10.0, 20.0, 21)
    y = 5.0 / (1 + np.exp(-1.5 * (x - 15.0))) + 0.05 * np.random.default_rng(174).standard_normal(21)
    near, far = fit("logistic", x, y), fit("logistic", x, y, p0=[5.0, 1.5, 0.015])
    assert not far.ill_conditioned and far.rss == pytest.approx(near.rss, rel=1e-6)


@pytest.mark.parametrize("text, curve", [("1.0*x/(1.0 + x)", lambda x: 50 * x / (200 + x)), ("1.0/(1.0 + x)", lambda x: 900 / (30 + x))])
def test_an_equation_written_with_ones_does_not_end_beyond_a_pole(text, curve):
    """A curve with a pole among the data is a minimum too, and leaves more than one constant value does."""
    x = np.linspace(40.0, 800.0, 14)
    for key in range(6):
        y = curve(x) + 0.01 * np.ptp(curve(x)) * np.random.default_rng([175, key]).standard_normal(14)
        f = fit(text, x, y)
        assert not f.ill_conditioned and f.r2 > 0.99


@pytest.mark.parametrize("factor", [1e-6, 1e-4, 1e2, 1e4])
def test_counts_from_a_start_out_of_sight(factor):
    x = np.linspace(0.0, 10.0, 21)
    y = np.random.default_rng(176).poisson(40.0 + 160.0 * np.exp(-x / 2.0))
    near, far = (fit("relaxation", x, y, p0=[40.0, 160.0, 2.0 * k], likelihood="poisson") for k in (1.0, factor))
    assert not far.ill_conditioned and far.neg2loglik == pytest.approx(near.neg2loglik, abs=1e-3)


def test_the_likeliest_curve_where_a_million_were_tried_at_each_setting():
    """How much of -ln L is nothing goes by the settings: by the trials behind them a start that is ten times
    less likely than the best was as good, and stayed."""
    x, sound = np.arange(10.0), 0
    for key in range(8):
        for law, start, true, first in (("logistic", (0.6, 60.0, 4.5), 0.6 * (x > 4.5), 5),
                                        ("relaxation", (0.2, 0.3, 0.03), 0.2 + 0.3 * (x < 0.5), 1)):
            trials = 10 ** 6 if key % 2 else 10 ** 7
            y = np.random.default_rng([141, key]).binomial(trials, true).astype(float)
            seen, levels = Binomial(y, trials), np.repeat([np.mean(y[:first]), np.mean(y[first:])], [first, 10 - first])
            for p0 in (None, start):
                f = fit(law, x, y, likelihood="binomial", trials=trials, p0=p0)
                sound += not f.ill_conditioned
                here = 2.0 * seen.nll(predict(f, x)[0])
                assert here < 2.0 * seen.nll(levels / trials) + 1e-3 and here == pytest.approx(f.neg2loglik, abs=1e-3)
    assert sound >= 28


def test_the_end_that_settled_is_taken_where_two_are_as_good():
    """A decay over before the second setting: one way of writing it stopped short of the limit that another reached."""
    x = 4.10864 * np.arange(1, 19)
    y = [-7.96844, -2.84607, -3.25193, -2.56893, -2.85927, -3.2924, -3.01185, -3.14225, -3.23058, -3.07396, -2.69466, -2.34417,
         -1.8459, -2.97223, -2.64617, -3.32921, -3.24336, -2.0679]
    for unit in (1.0, 1e-9, 1e9):
        f = fit("relaxation", x * unit, y)
        assert not f.ill_conditioned and "only bound a, tau" in f.message  # (a at x = 0, before the first setting)
        assert f.rss == pytest.approx(np.var(y[1:]) * 17, rel=1e-9) and f.value("c") == pytest.approx(np.mean(y[1:]), rel=1e-9)


def test_fewer_settings_than_constants_are_no_limit():
    """Two settings with four readings each say nothing of a step's three constants, however far apart they lie."""
    x, rng = np.repeat([1.0, 4.0], 4), np.random.default_rng(177)
    y = np.repeat([2.0, 5.0], 4) + 0.1 * rng.standard_normal(8)
    for law in ("logistic", "relaxation", "stretched_exponential"):
        assert fit(law, x, y).ill_conditioned
    # beside another group, whose settings tell the constants that they share, two are enough
    many = np.arange(1.0, 9.0)
    step = 5.0 * (many > 4.5) + 0.05 * rng.standard_normal(8)
    both = fit_groups("logistic", np.concatenate([many, [2.0, 2.0, 7.0, 7.0]]),
                      np.concatenate([step, [0.02, -0.03, 8.01, 7.96]]), ["a"] * 8 + ["b"] * 4, shared=("k", "x0"))
    assert both.success and not both.ill_conditioned and both.value("c", "b") == pytest.approx(8.0, abs=0.2)


def test_what_cannot_be_written_is_said_to_be_so():
    """An amplitude at x = 0 of a decay that is over a unit after x = 30, and a step's exp(k*x0) over calendar
    years, are more than a double holds; the advice is one that helps."""
    x, rng = 30.0 + 2.0 * np.arange(14), np.random.default_rng(178)
    for key in range(6):
        fast = rng.uniform(1.5, 4.5)
        y = 3.0 * np.exp(-(x - 30) / 16.0) + 2.0 * np.exp(-fast * (x - 30)) + 0.05 * rng.standard_normal(14)
        k = fast * rng.uniform(0.7, 1.5)
        far = fit(f"{float(3 * np.exp(2.0))!r}*exp(-x/15.0) + {float(2 * np.exp(30 * k))!r}*exp(-{k!r}*x)", x, y)
        near = fit(f"3.0*exp(-x/15.0) + 2.0*exp(-{k!r}*x)", x - 30, y)
        assert not near.ill_conditioned and far.success and far.rss < 1.5 * near.rss
        assert not far.ill_conditioned or "from nearer the data" in far.message
    years = np.arange(2000.0, 2021.0)
    y = 5.0 / (1 + np.exp(-0.5 * (years - 2010))) + 0.02 * rng.standard_normal(21)
    lost = fit("5.0/(1 + exp(-0.5*(x - 2010.0)))", years, y)
    assert not lost.success and "from nearer the data" in lost.message
    assert not fit("logistic", years, y).ill_conditioned and not fit("5.0/(1 + exp(-0.5*(x - 10.0)))", years - 2000, y).ill_conditioned


def over_the_years(tau, first, rng, n=20):
    """Values, counts and successes that settle within `tau` years of the first, and what each is fitted with."""
    since = np.arange(float(n))
    level = 1.0 - 0.6 * np.exp(-since / tau)
    return first + since, since, [(50 * level + 0.5 * rng.standard_normal(n), {}),
                                  (rng.poisson(50 * level).astype(float), dict(likelihood="poisson")),
                                  (rng.binomial(400, 0.5 * level).astype(float), dict(likelihood="binomial", trials=400))]


@pytest.mark.parametrize("tau", [1.7, 2.3])
def test_a_relaxation_over_calendar_years_that_cannot_be_written(tau):
    """Its amplitude in the year 0 is more than a double holds: that is the reason given, not that of some
    worse fit whose constants can be written."""
    for first in (1951.0, 1990.0):
        years, since, seen = over_the_years(tau, first, np.random.default_rng([180, int(first)]))
        for y, how in seen:
            far, near = fit("relaxation", years, y, **how), fit("relaxation", since, y, **how)
            assert not near.ill_conditioned and abs(near.value("tau") - tau) < 5 * near.error("tau")
            assert "from nearer the data" in far.message and not (far.success and not far.ill_conditioned)
            assert far.value("tau") == pytest.approx(near.value("tau"), abs=near.error("tau"))
        both = fit_groups("relaxation", np.tile(years, 2), np.concatenate([seen[0][0], 2.0 * seen[0][0]]),
                          np.repeat(["a", "b"], 20), shared=("tau",))
        assert not both.success and "from nearer the data" in both.message


def test_counts_that_settle_over_calendar_years():
    """The law's own guess of the amplitude in the year 0 is too small by far to be seen: least squares finds it."""
    found = 0
    for key in range(12):
        rng = np.random.default_rng([181, key])
        years, since, seen = over_the_years(rng.uniform(5.0, 12.0), 1900.0 + 10 * key, rng, 30)
        for y, how in seen[1:]:
            far, near = fit("relaxation", years, y, **how), fit("relaxation", since, y, **how)
            assert far.success and far.neg2loglik == pytest.approx(near.neg2loglik, abs=1e-3)
            assert not far.ill_conditioned or "from nearer the data" in far.message
            found += not far.ill_conditioned
    assert found >= 18


# --- several groups --------------------------------------------------------------------------------

def step(x, c, k, x0):
    return c / (1 + np.exp(np.clip(-k * (x - x0), -700, 700)))


@pytest.mark.parametrize("coarse", [1, 2])
def test_a_group_that_only_bounds_a_shared_constant_has_no_say_in_it(coarse):
    """The change lies between two settings of some groups, and is seen in full in the last: with the shared
    constants begun at the groups' median the fit stayed at a limit, thousands of times above the least sum,
    and called it sound."""
    for key in range(5):
        rng = np.random.default_rng([179, key, coarse])
        xs = [np.arange(0.0, 11.0)] * coarse + [np.linspace(4.5, 6.3, 19)]
        ys = [step(x, c, 18.0, 5.42) + 0.1 * rng.standard_normal(len(x)) for x, c in zip(xs, [4.0, 6.0, 10.0][-coarse - 1:])]
        group = np.repeat([f"g{i}" for i in range(coarse + 1)], [len(x) for x in xs])
        f = fit_groups("logistic", np.concatenate(xs), np.concatenate(ys), group, shared=("k", "x0"))
        assert not f.ill_conditioned and f.rss < 2.0 and f.value("k") == pytest.approx(18.0, abs=5 * f.error("k"))
        xs = [np.arange(0.0, 101.0, 10.0)] * coarse + [np.arange(0.0, 12.0, 0.6)]
        ys = [1.0 + a * np.exp(-x / 1.7) + 0.1 * rng.standard_normal(len(x)) for x, a in zip(xs, [5.0, 7.0, 9.0][-coarse - 1:])]
        group = np.repeat([f"g{i}" for i in range(coarse + 1)], [len(x) for x in xs])
        f = fit_groups("relaxation", np.concatenate(xs), np.concatenate(ys), group, shared=("tau",))
        assert not f.ill_conditioned and f.rss < 2.0 and f.value("tau") == pytest.approx(1.7, abs=5 * f.error("tau"))


@pytest.mark.parametrize("key", [10, 13, 19, 27, 29])
def test_controls_in_which_nothing_happens(key):
    """Two of them beside a group that rises as in examples/hello.py: their own time constants are noise, and
    so is the median of all three."""
    x, rng = np.linspace(1.0, 30.0, 12), np.random.default_rng([77001, key, 3])
    y = np.concatenate([60.0 - s * 40.0 * np.exp(-x / 7.0) + 0.5 * rng.standard_normal(12) for s in (0, 0, 1)])
    group = np.repeat(["a", "b", "c"], 12)
    f = fit_groups("relaxation", np.tile(x, 3), y, group, shared=("tau",))
    assert not f.ill_conditioned and f.value("tau") == pytest.approx(7.0, abs=5 * f.error("tau")) and f.error("tau") < 2.0
    best = compare_sharing("relaxation", np.tile(x, 3), y, group)
    assert best.best.shared == ("c", "tau") and best.entry(()).fit.success


@pytest.mark.parametrize("factor", [1e-4, 1e-2, 30.0, 1e2, 1e4])
def test_groups_from_a_start_out_of_sight(factor):
    x, rng = np.linspace(1.0, 30.0, 16), np.random.default_rng(180)
    group = np.repeat(["a", "b"], 16)
    y = np.concatenate([step(x, 10.0, 0.8, 12.0), step(x, 15.0, 0.8, 15.6)]) + 0.1 * rng.standard_normal(32)
    near, far = (fit_groups("logistic", np.tile(x, 2), y, group, shared=("k",), p0=[10.0, 15.0, 0.8 * k, 12.0, 15.6])
                 for k in (1.0, factor))
    assert not far.ill_conditioned and far.rss == pytest.approx(near.rss, rel=1e-6)
    y = np.concatenate([60 - 40 * np.exp(-x / 7), 60 - 60 * np.exp(-x / 7)]) + 0.5 * rng.standard_normal(32)
    near, far = (fit_groups("relaxation", np.tile(x, 2), y, group, shared=("tau",), p0=[60.0, 60.0, -40.0, -60.0, 7.0 * k])
                 for k in (1.0, factor))
    assert not far.ill_conditioned and far.rss == pytest.approx(near.rss, rel=1e-6)


def test_something_happens_in_one_group_and_nothing_in_the_other():
    """That one group has a step, or that their levels differ, is no reason to speak of a step in the other."""
    x, spoken = np.arange(15.0), 0
    for key in range(12):
        rng = np.random.default_rng([181, key])
        for first, second in ((np.where(x > 7.5, 4.0, 0.0), 5.0), (5.0, 50.0)):
            ya, yb = first + 0.1 * rng.standard_normal(15), second + 0.1 * rng.standard_normal(15)
            both = fit_groups("logistic", np.tile(x, 2), np.concatenate([ya, yb]), np.repeat(["a", "b"], 15))
            alone = [not fit("logistic", x, y).ill_conditioned for y in (ya, yb)]
            spoken += not both.ill_conditioned and not all(alone)
    assert spoken == 0


def test_the_interval_of_an_amplitude_in_a_group():
    """What a decay is at x = 0 is known from the settings there, in a group as well as alone. Told about the
    middle of the settings, where it is long over, it ran from -1e200 to its value."""
    x = np.linspace(0.0, 12.0, 13)
    for key, tau in enumerate((2.0, 0.5, 0.12)):
        rng = np.random.default_rng([182, key])
        ya, yb = (1 + a * np.exp(-x / tau) + 0.1 * rng.standard_normal(13) for a in (5.0, 9.0))
        both = fit_groups("relaxation", np.tile(x, 2), np.concatenate([ya, yb]), np.repeat(["a", "b"], 13), shared=("tau",))
        low, high = intervals(both.fit_for("b"))["a"]
        assert 8.4 < low < both.value("a", "b") < high < 9.6


@pytest.mark.parametrize("shared", [(), ("k", "x0")])
def test_counts_in_groups_at_their_limit(shared):
    x = np.arange(12.0)
    for key in range(6):
        rng = np.random.default_rng([183, key])
        k, x0 = 10 ** rng.uniform(1.0, 2.0), rng.uniform(3.2, 7.8)
        y = np.concatenate([rng.binomial(50, step(x, 0.5, k, x0)), rng.binomial(50, step(x, 0.7, k, x0))])
        both = fit_groups("logistic", np.tile(x, 2), y, np.repeat(["a", "b"], 12), shared=shared, likelihood="binomial", trials=50)
        assert not both.ill_conditioned and both.value("c", "b") == pytest.approx(0.7, abs=5 * both.error("c", "b"))
        tau = 10 ** rng.uniform(-1.5, -0.8)
        y = np.concatenate([rng.poisson(10 + a * np.exp(-x / tau)) for a in (40, 70)])
        both = fit_groups("relaxation", np.tile(x, 2), y, np.repeat(["a", "b"], 12), shared=("tau",) if shared else (),
                          likelihood="poisson")
        assert not both.ill_conditioned and both.value("a", "b") == pytest.approx(70, abs=5 * both.error("a", "b"))


@pytest.mark.parametrize("size", [1.0, 1e4])
def test_groups_of_very_different_size_and_of_one_setting(size):
    """What a group's curve does between its settings counts by that group's own errors, and a group that
    was measured at one setting has nothing to say of it."""
    x, xb = np.arange(11.0), np.linspace(0.0, 10.0, 14)
    for key in range(6):
        rng = np.random.default_rng([184, key])
        k, x0 = 10 ** rng.uniform(1.3, 2.5), rng.uniform(3.2, 7.8)
        ya, yb = step(x, 5.0, k, x0) + 0.1 * rng.standard_normal(11), size * (step(xb, 5.0, k, x0) + 0.1 * rng.standard_normal(14))
        sigma = np.repeat([0.1, 0.1 * size], [11, 14])
        both = fit_groups("logistic", np.concatenate([x, xb]), np.concatenate([ya, yb]), ["a"] * 11 + ["b"] * 14,
                          sigma=sigma, absolute_sigma=True)
        assert not both.ill_conditioned
        yb = 8.0 + 0.1 * rng.standard_normal(3)
        both = fit_groups("logistic", np.concatenate([x, [9.0] * 3]), np.concatenate([ya, yb]), ["a"] * 11 + ["b"] * 3, shared=("k", "x0"))
        assert not both.ill_conditioned and both.value("c", "b") == pytest.approx(8.0, abs=0.4)


@pytest.mark.parametrize("scatter", ["pooled", "varying"])
def test_new_runs_inside_a_jump_are_left_out(scatter):
    """Where the jump lies between two settings the data do not say, nor how steep it is: the errors worked
    out from the runs once left both out ("k = 53 +- 3.6"), and a true law then failed with p = 1e-91 on new
    runs taken within the jump. They say nothing for or against it, and the other new settings do."""
    x, new, named = np.arange(10.0), np.array([0.5, 4.4, 4.6, 6.5, 8.5]), 0
    options = {} if scatter == "pooled" else {"simulations": 400}
    for key in range(4):
        rng = np.random.default_rng([185, key])
        k, x0 = 10 ** rng.uniform(1.8, 2.5), rng.uniform(4.3, 4.7)

        def runs(at, c):
            return summarise(np.tile(at, 4), step(np.tile(at, 4), c, k, x0) + 0.05 * rng.standard_normal(4 * len(at)))

        old, later = ({g: runs(at, c) for g, c in (("a", 3.0), ("b", 7.0))} for at in (x, new))
        one = fit_runs("logistic", old["a"], varying=scatter == "varying")
        both = fit_group_runs("logistic", old, shared=("k", "x0"), scatter=scatter)
        assert not one.ill_conditioned and not both.ill_conditioned
        for f, held, inside in ((one, later["a"], runs(np.array([4.4, 4.6]), 3.0)),
                                (both, later, {g: runs(np.array([4.4, 4.6]), c) for g, c in (("a", 3.0), ("b", 7.0))})):
            if not f.loose:  # (noise put a setting off its plateau, and k has an ordinary error)
                continue
            named += 1
            assert f.error("k") > f.value("k") and 0.1 < f.error("x0") < 1.0
            test = heldout_test(f, held, **options)
            many = 1 if f is one else 2
            assert test.m == 3 * many and 1e-3 < test.p <= 1
            assert "x = 4.4, x = 4.6: not tested" in test.note if many == 1 else "a: 4.4, a: 4.6, b: 4.4" in test.note
            assert [p["z"] is None for p in test.points] == [False, True, True, False, False] * many
            assert all(p["inside"] for p in test.points if p["z"] is None)
            nothing = heldout_test(f, inside, **options)
            assert nothing.p is None and "do not say how the curve goes" in nothing.note
    assert named >= 5


def test_where_a_curve_is_not_known_its_band_has_no_end():
    x = np.arange(10.0)
    f = fit("logistic", x, step(x, 5.0, 90.0, 4.4) + 0.05 * np.random.default_rng(190).standard_normal(10))
    assert f.gaps == ((4.0, 5.0),) and f.loose and "do not say how it goes between 4 and 5" in f.message
    places = np.array([3.5, 4.0, 4.2, 4.8, 5.0, 5.5])
    y, low, high = predict(f, places)
    assert list(np.isinf(high - low)) == [False, False, True, True, False, False]
    _, cov = predict_covariance(f, places)
    assert list(np.isinf(np.diag(cov))) == [False, False, True, True, False, False]
    assert np.all(np.isfinite(cov[~np.eye(6, dtype=bool)]))
    known = heldout_statistic(y, cov, y + 0.01, np.ones(6), 0.0025, None, x=places)
    assert known.m == 4 and known.p > 0.5 and "x = 4.2, x = 4.8" in known.note
    read = np.where(np.isfinite(cov), cov, np.nan)  # (a ledger in JSON holds no infinity)
    again = heldout_statistic(y, read, y + 0.01, np.ones(6), 0.0025, None, x=places)
    assert again.p == known.p and again.note == known.note
    # a setting halfway up the step is known, and the way there from either side is not
    edge = fit("logistic", x, step(x, 5.0, 30.0, 4.02) + 0.05 * np.random.default_rng(190).standard_normal(10))
    assert not edge.ill_conditioned and edge.gaps == ((3.0, 4.0), (4.0, 5.0))


def test_no_gap_where_the_curve_hardly_changes():
    """A setting that noise put a little off its plateau does not leave the way to the next one open."""
    x = np.arange(10.0)
    for key in range(30):
        y = step(x, 5.0, 60.0, 4.5) + 0.05 * np.random.default_rng([191, key]).standard_normal(10)
        f = fit("logistic", x, y)
        assert f.gaps in ((), ((4.0, 5.0),))


def test_lack_of_fit_counts_the_constants_that_the_data_settle():
    """A step between two settings takes its height from them, and where it lies and how steep it is take up
    nothing of their scatter, or one number of the two where noise has put one of them off its plateau."""
    x = np.tile(np.arange(10.0), 4)
    for key, loose in ((193, 0), (195, 1), (196, 2)):
        runs = summarise(x, step(x, 5.0, 90.0, 4.5) + 0.1 * np.random.default_rng(key).standard_normal(40))
        f = fit_runs("logistic", runs)
        assert f.loose == loose and lack_of_fit(f, runs).df1 == 7 + loose and lack_of_fit(f, runs).p > 0.01
        level = fit_runs("constant", runs)
        assert lack_of_fit(level, runs).df1 == 9 and lack_of_fit(level, runs).p < 1e-9


def test_what_a_tie_takes_away():
    """Two groups that jump between the same two settings, with a trace of the step at the fourth: how steep it
    is and where it lies are one number in each of them, and sharing both takes one away, not two."""
    x, group = np.tile(np.arange(10.0), 2), np.repeat(["a", "b"], 10)
    y = np.concatenate([step(x[:10], 5.0, 90.0, 4.5), step(x[:10], 7.0, 90.0, 4.5)])
    y = y + 0.1 * np.random.default_rng(193).standard_normal(20)
    s = compare_sharing("logistic", x, y, group)
    assert s.entry(()).fit.loose == 2 and s.entry(("k", "x0")).fit.loose == 1
    assert s.entry(("k", "x0")).lr_dof == 1 and s.entry(("c", "k", "x0")).lr_dof == 2
    assert s.best.shared == ("k", "x0") and s.entry(("c", "k", "x0")).p_value < 1e-9
    runs = {g: summarise(np.tile(x[:10], 4), step(np.tile(x[:10], 4), c, 90.0, 4.5)
                         + 0.1 * np.random.default_rng([194, int(c)]).standard_normal(40)) for g, c in (("a", 5.0), ("b", 7.0))}
    told = compare_sharing_runs("logistic", runs)
    assert told.entry(("k", "x0")).lr_dof == 1 and told.entry(("c", "k", "x0")).lr_dof == 2
    assert told.best.shared == ("k", "x0") and told.entry(("k", "x0")).p_value > 0.01


@pytest.mark.parametrize("growing", [False, True])
def test_tallies_of_a_law_with_a_jump(growing):
    """Counts whose rate falls before the second setting, or rises between two of them: such a fit was called
    sound with an error of 1e75 and no word, or was refused, and its held-out test ended in an error."""
    x, new, named = np.repeat(np.arange(10.0), 6), np.repeat([0.5, 4.4, 4.6, 6.5, 8.5], 6), {"relaxation": 0, "logistic": 0}
    for key in range(8):
        rng = np.random.default_rng([195, key])
        for law, rate in (("relaxation", lambda at: 20 + 60 * np.exp(-at / 0.03)),
                          ("logistic", lambda at: step(at, 80.0, 90.0, 4.5))):
            f = fit_tally(law, tally(x, rng.poisson(rate(x)), kind="counts"), growing=growing)
            later = tally(new, rng.poisson(rate(new)), kind="counts")
            assert not f.ill_conditioned
            test = heldout_test(f, later, simulations=300)
            assert test.p > 1e-3
            if not f.loose:
                continue
            named[law] += 1
            assert f.gaps == (((0.0, 1.0),) if law == "relaxation" else ((4.0, 5.0),))
            assert f.error("tau") < 1.0 if law == "relaxation" else f.error("k") > 100
            assert [p["z"] is None for p in test.points] == [law == "relaxation", *[law == "logistic"] * 2, False, False]
            assert test.m == (4 if law == "relaxation" else 3) and "not tested there" in test.note
            wrong = heldout_test(f, tally(new, rng.poisson(rate(new) + 25), kind="counts"), simulations=300)
            assert wrong.p < 0.01
    assert named["logistic"] >= 7 and named["relaxation"] >= 2


def test_a_probability_of_one_and_a_rate_of_nothing_can_be_tested():
    """A steep curve is 1 to the last digit a little way up, and its odds are infinite; a rate can be nothing,
    and has no logarithm. New runs there could not be held against the law."""
    x, rng = np.repeat(np.linspace(0.0, 10.0, 11), 5), np.random.default_rng(196)
    f = fit_tally("logistic_p", tally(x, rng.binomial(20, step(x, 1.0, 5.0, 4.4)), kind="successes", trials=20))
    new = np.repeat([1.0, 9.0, 14.0], 5)
    assert heldout_test(f, tally(new, np.repeat([0, 20, 20], 5), kind="successes", trials=20)).p > 0.3
    assert heldout_test(f, tally(new, np.repeat([0, 20, 18], 5), kind="successes", trials=20)).p < 1e-3
    assert predict(f, 14.0) == pytest.approx((1.0, 1.0, 1.0))
    f = fit_tally("logistic", tally(x, rng.poisson(step(x, 80.0, 5.0, 4.4)), kind="counts"))
    far = np.repeat([-200.0, 9.0], 5)
    assert heldout_test(f, tally(far, np.repeat([0, 80], 5), kind="counts")).p > 0.3
    assert heldout_test(f, tally(far, np.repeat([2, 80], 5), kind="counts")).p < 1e-3


@pytest.mark.parametrize("law, curve", [("power", lambda x: 3 * x ** 0.5), ("linear", lambda x: 2 * x + 7),
                                        ("exponential", lambda x: 9 * np.exp(-0.03 * x)),
                                        ("relaxation", lambda x: 1 + 9 * np.exp(-x / 9))])
def test_groups_that_share_every_constant_are_one_data_set(law, curve):
    """Each group's settings lie elsewhere, and the amplitude they share is one number: written about each
    group's own middle its error came out up to sixty times too large."""
    x = np.concatenate([np.linspace(1.0, 4.0, 8), np.linspace(20.0, 60.0, 8)])
    y = curve(x) + 0.05 * np.random.default_rng(186).standard_normal(16)
    one, both = fit(law, x, y), fit_groups(law, x, y, np.repeat(["a", "b"], 8), shared=get_law(law).params)
    assert both.params == pytest.approx(one.params, rel=1e-6) and both.stderr == pytest.approx(one.stderr, rel=1e-6)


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


def test_the_interval_of_an_amplitude_beside_a_level():
    """A relaxation that is far from over: the slower it is the larger its amplitude, without end, and the level makes up
    for it. The interval is no narrower than value +- q stderr; that of a law which is the term alone is as before."""
    from kepler import fit, intervals
    x = np.linspace(0.0, 10.0, 12)
    rng = np.random.default_rng(218)
    y = 6.0 - 5.0 * np.exp(-x / 9.0) + 0.15 * rng.standard_normal(len(x))
    f = fit("relaxation", x, y, sigma=0.15, absolute_sigma=True)
    low, high = intervals(f)["a"]
    assert not f.ill_conditioned
    assert low <= f.value("a") - 1.959 * f.error("a") and high >= f.value("a") + 1.959 * f.error("a")
    x = np.linspace(20.0, 200.0, 12)
    f = fit("power", x, 3.0 * x ** 0.7 * (1 + 0.03 * rng.standard_normal(len(x))), space="linear")
    low, high = intervals(f)["a"]
    assert 0 < low < f.value("a") < high and high - f.value("a") > f.value("a") - low
