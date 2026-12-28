"""What is said of a law when other curves pass the settings as well as the fitted one ("A law at its limit" in
kepler.fitting), and the ways that lead to such a law: equations written with other numbers, counts of which some
rows cannot tell the scatter, groups that jump. Most of it was found by independent reviews (benchmark/HISTORY.md,
December 2026)."""
import time

import numpy as np
import pytest

from kepler import (Law, anchored_law, compare_sharing_runs, fit, fit_group_runs, fit_groups, fit_replicates,
                    fit_runs, fit_tally, heldout_test, intervals, lack_of_fit, predict, predict_covariance, summarise,
                    tally)
from kepler.likelihoods import Binomial, Poisson, rates_apart


def step(x, c, k, x0):
    return c / (1 + np.exp(np.clip(-k * (x - x0), -700, 700)))


def noisy(clean, size, *key):
    return clean + size * np.random.default_rng(key).standard_normal(len(clean))


def stacked(*rows):
    """The x, y and group of several groups' rows."""
    x, y = (np.concatenate([np.array(one[i], dtype=float) for one in rows]) for i in (0, 1))
    return x, y, np.repeat([f"g{i}" for i in range(len(rows))], [len(one[0]) for one in rows])


# --- how far a constant may be off ----------------------------------------------------------------

def test_a_line_and_a_decay_that_is_over_before_the_second_setting():
    """Far along the way of the decay's rate its amplitude is worth 1e24 times as much as the line's constants, and what
    was left of those was rounding: a curve 1e6 errors off counted as as good, and the line was not known."""
    x = np.array([0.79, 1.47, 2.37, 3.38, 4.7, 6.03, 6.99, 8.08, 8.78, 9.54, 10.39])
    y = np.array([35.514, 25.241, 23.144, 21.976, 21.922, 20.524, 19.646, 18.934, 18.228, 17.582, 16.792])
    f = fit("20.0 + 0.5*x + 10.0*exp(-x/1.0)", x, y, sigma=0.561, absolute_sigma=True)
    slope, level = (f.stderr[int(np.argmin(np.abs(np.array(f.params) - v)))] for v in (-0.773, 25.03))
    assert not f.ill_conditioned and slope < 0.12 and level < 0.8
    assert len(f.gaps) == 1 and f.gaps[0] == pytest.approx((0.79, 1.47))
    _, low, high = predict(f, x)
    assert np.all(high - low < 3.0)


def test_the_band_holds_the_curve_within_the_jump():
    """Whether the step lies clear of the settings or has just caught one of them: a best fit exists then, and errors
    worked out from its slopes left the true curve out nearly every other time."""
    x, places, held = np.arange(10.0), np.linspace(4.1, 4.9, 9), []
    for key in range(30):
        rng = np.random.default_rng([200, key])
        true = 5.0, 10 ** rng.uniform(1.0, 2.5), rng.uniform(4.05, 4.95)
        f = fit("logistic", x, noisy(step(x, *true), 0.05, 201, key), sigma=0.05, absolute_sigma=True)
        assert not f.ill_conditioned
        _, low, high = predict(f, places)
        held.append(np.all((low <= step(places, *true)) & (step(places, *true) <= high)))
    assert np.sum(held) >= 27


STEEP = np.array([1, 1.17, 1.36, 1.58, 1.84, 2.16, 2.51, 3.16, 3.98, 5.75, 6.31, 8.91])


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_a_steep_power_has_no_end_beyond_the_last_setting(unit):
    """All of its rise lies between the last two settings, and as far as they say it may be steeper without end. The
    curves that say so have an amplitude at x = 1 that no double holds: they were left out, and at 10 a true law was up
    to a hundred errors off. A step has a top, and is known beyond it."""
    x, at = unit * STEEP, unit * np.array([1.36, 8.91, 10.0])
    y = noisy(np.log(2.0 + 3.0 * (x / x[-1]) ** 40), 0.015, 214)
    f = fit("shifted_power", x, np.exp(y), sigma=0.015 * np.exp(y), space="log", absolute_sigma=True)
    errors = np.sqrt(np.diag(predict_covariance(f, at)[1]))
    assert not f.ill_conditioned and f.gaps and np.all(errors[:2] < 0.03) and errors[2] == np.inf
    assert predict(f, at[2])[2] == np.inf
    f = fit("logistic", x, noisy(step(x / unit, 5.0, 40.0, 5.0), 0.05, 206), sigma=0.05, absolute_sigma=True)
    assert not f.ill_conditioned and f.gaps and np.sqrt(predict_covariance(f, at[2])[1][0, 0]) < 0.1


@pytest.mark.parametrize("shared", [(), ("b",), ("a", "b"), ("c",)])
def test_a_steep_power_in_groups_has_none_either(shared):
    rows = [(STEEP, noisy(2.0 + 3.0 * (STEEP / STEEP[-1]) ** 40, 0.05, 209, group)) for group in (0, 1)]
    f = fit_groups("shifted_power", *stacked(*rows), shared=shared, sigma=0.05, absolute_sigma=True)
    assert not f.ill_conditioned
    for group in f.groups:
        errors = np.sqrt(np.diag(predict_covariance(f.fit_for(group), [1.36, 8.91, 10.0])[1]))
        assert np.all(errors[:2] < 0.1) and errors[2] == np.inf


def test_readings_and_their_means_tell_the_same():
    x = np.arange(10.0)
    for key in range(10):
        y = noisy(step(np.tile(x, 4), 5.0, 12.0, 4.3), 0.1, 202, key)
        every = fit("logistic", np.tile(x, 4), y, sigma=0.1, absolute_sigma=True)
        means = fit("logistic", x, y.reshape(4, 10).mean(axis=0), sigma=0.05, absolute_sigma=True)
        assert every.gaps == means.gaps and every.loose == means.loose
        assert every.error("c") == pytest.approx(means.error("c"), rel=0.1)


def test_a_height_seen_at_one_setting():
    """Only the last setting lies past the step, and maybe half way up it: the height is that of the last or anything
    more, and is not given as known."""
    x, sound = np.arange(10.0), 0
    for key in range(20):
        f = fit("logistic", x, noisy(step(x, 8.0, 6.0, 8.9), 0.06, 203, key), sigma=0.06, absolute_sigma=True)
        if not f.ill_conditioned:
            sound += 1
            assert abs(f.value("c") - 8.0) <= 4 * f.error("c")
    assert sound >= 8


@pytest.mark.parametrize("n, k", [(4.0, 20.0), (8.0, 128.0), (24.0, 20.0), (100.0, 24.0)])
def test_a_hill_law_however_it_is_written(n, k):
    """c x^n / (k^n + x^n) divides two numbers that a double does not hold, and is a curve like any other."""
    dose = 2.0 ** np.arange(9)
    y = noisy(8.0 / (1 + (k / dose) ** n), 0.06, 204, int(n), 1)

    def guess(x, y):
        return [np.max(y), 2.0, np.exp(np.mean(np.log(x)))]

    fits = [fit(Law("hill", formula, ("c", "n", "k"), "a dose", guess), dose * unit, y, sigma=0.06, absolute_sigma=True)
            for formula in ("c*x**n/(k**n + x**n)", "c/(1 + (k/x)**n)", "c/(1 + (x/k)**(-n))")
            for unit in (1.0, 1e-9, 1e9)]
    assert not any(f.ill_conditioned for f in fits)
    assert [f.rss for f in fits] == pytest.approx([fits[0].rss] * 9, rel=1e-6)
    assert [f.error("c") for f in fits] == pytest.approx([fits[0].error("c")] * 9, rel=0.1)
    assert abs(fits[0].value("c") - 8.0) <= 4 * fits[0].error("c")


def test_a_decay_that_is_over_by_the_second_setting_is_known_where_it_began():
    x, held = 3.0 + np.arange(10.0), 0
    for key in range(20):
        true = 1.0 + 8.0 * np.exp(-(x - 3.0) / 0.1)
        f = fit("relaxation", x, noisy(true, 0.06, 205, key), sigma=0.06, absolute_sigma=True)
        assert not f.ill_conditioned and f.gaps == ((3.0, 4.0),)
        _, low, high = predict(f, 3.0)
        held += low <= 9.0 <= high
    assert held >= 17


def test_the_order_of_the_rows_changes_nothing():
    for key in range(8):
        x = np.repeat(np.arange(1.0, 10.0), 3)
        y = noisy(step(x, 5.0, 30.0, 4.5), 0.1, 206, key)
        order = np.random.default_rng([207, key]).permutation(27)
        one, other = fit("logistic", x, y), fit("logistic", x[order], y[order])
        assert one.message == other.message and one.gaps == other.gaps
        assert one.rss == pytest.approx(other.rss, rel=1e-9)
        assert one.error("c") == pytest.approx(other.error("c"), rel=0.1)


def test_a_law_at_its_limit_takes_no_longer_for_more_rows():
    x = np.repeat(np.arange(10.0), 4000)
    began = time.process_time()
    f = fit("logistic", x, noisy(step(x, 5.0, 60.0, 4.5), 0.1, 208))
    assert not f.ill_conditioned and f.gaps == ((4.0, 5.0),) and time.process_time() - began < 5.0


def test_runs_that_scatter_with_the_mean_are_judged_by_their_own_errors():
    """The noise is 0.03 on the lower level and one on the upper: by one error for both the reading at 4, a hundredth
    of the way up the step, says nothing of how it goes, and by its own it does."""
    x = np.tile(np.arange(10.0), 6)
    clean = 0.5 + step(x, 20.0, 5.0, 4.9)
    runs = summarise(x, clean + 0.05 * clean * np.random.default_rng(209).standard_normal(60))
    law = "0.5 + 20.0/(1 + exp(-5.0*(x - 4.9)))"
    pooled, varying = fit_runs(law, runs), fit_runs(law, runs, varying=True)
    assert not pooled.ill_conditioned and not varying.ill_conditioned
    assert (4.0, 5.0) in pooled.gaps and not varying.gaps and "only bound" not in varying.message


# --- equations written with other numbers ----------------------------------------------------------

@pytest.mark.parametrize("place", [4.4, 4.5])
def test_a_line_and_a_step_written_out(place):
    """SymPy makes one constant of exp(30*4.4), and a step that runs to its limit takes it past what a double holds."""
    x = np.arange(1.0, 13.0)
    for key in range(20):
        f = fit(f"1.0*x + 5.0/(1 + exp(-30.0*(x - {place})))", x, noisy(x + step(x, 5.0, 40.0, place), 0.05, 31, key))
        assert not f.ill_conditioned and (4.0, 5.0) in f.gaps and f.rss < 0.1


@pytest.mark.parametrize("key", [3, 9, 12, 37])
def test_an_equation_that_runs_off_where_its_numbers_cannot_be_written(key):
    """Two steps at once, or a curve with a pole between two settings: they are taken back to where they can be."""
    x, rng = np.arange(1.0, 13.0), np.random.default_rng([81, key])
    a = rng.uniform(5.2, 7.8)
    y = 5.0 * step(x, 1.0, 10.0, a - 3) * step(-x, 1.0, 10.0, -a - 2) + 0.1 * rng.standard_normal(12)
    for k, rise, fall in ((10.0, a - 3, a + 2), (40.0, round(a) - 2.5, round(a) + 2.5)):
        f = fit(f"5.0/((1 + exp(-{k!r}*(x - {float(rise)!r})))*(1 + exp({k!r}*(x - {float(fall)!r}))))", x, y)
        assert not f.ill_conditioned and f.rss <= np.sum((y - np.mean(y)) ** 2) / 100 and len(f.gaps) >= 2
    y = step(x, 5.0, 40.0, 5.5) + np.random.default_rng([201, key]).normal(0.0, 0.1, 12)
    f = fit("5.0/(1 + exp(-40.0*(x - 5.5)))", x, y)
    assert not f.ill_conditioned and f.gaps[0] == (5.0, 6.0) and f.rss < 0.2


@pytest.mark.parametrize("unit", [1e-9, 1e-3, 1.0, 1e3])
def test_a_power_of_one_over_x(unit):
    """SymPy writes (k/x)**n as k**n (1/x)**n, whose size hangs on the unit of x."""
    x = 2.0 ** np.arange(8.0)
    y = noisy(0.4 + 5.0 * (1.5 / x) ** 1.6, 0.05, 215)
    f = fit(f"0.5 + 5.6*({1.3 * unit!r}/x)**2.0", unit * x, y, sigma=0.05, absolute_sigma=True)
    named = fit("shifted_power", x, y, sigma=0.05, absolute_sigma=True)
    n = int(np.argmin(np.abs(np.array(f.params) - 1.6)))
    assert not f.ill_conditioned and f.rss == pytest.approx(named.rss, rel=1e-9)
    assert f.params[n] == pytest.approx(-named.value("b"), rel=1e-6)
    assert f.stderr[n] == pytest.approx(named.error("b"), rel=1e-3)


@pytest.mark.parametrize("key", [16, 78, 104, 117, 125, 138, 233, 288])
def test_a_step_that_is_seen_elsewhere_than_where_it_was_written(key):
    """Its edge is caught by the setting after the jump and it was written near the one before: about that one its
    steepness and its place trade off along a bent valley, and 2,000 evaluations did not see the end of it."""
    x, rng = np.tile(np.arange(10.0), 4), np.random.default_rng([9001, key])
    k, place = 10 ** rng.uniform(1.4, 3.0), rng.uniform(3.2, 5.8)
    y = 1.0 + step(x, 5.0, k, place)
    f = fit_runs("1.1 + 4.5/(1 + exp(-9.0*(x - 4.4)))", summarise(x, y + (0.03 + 0.03 * y) * rng.standard_normal(40)))
    assert not f.ill_conditioned and f.gaps == ((np.floor(place), np.ceil(place)),)


@pytest.mark.parametrize("typed", [40.0, 10.0, 1.5])
def test_a_gentle_step_on_a_slope_written_too_steep(typed):
    x = np.arange(1.0, 13.0)
    for key in range(6):
        y = noisy(0.5 * x + step(x, 5.0, 1.5, 5.5), 0.1, 210, key)
        f, best = (fit(f"{a!r}*x + 5.0/(1 + exp(-{k!r}*(x - 5.5)))", x, y) for a, k in ((1.0, typed), (0.5, 1.5)))
        assert not f.ill_conditioned and f.rss == pytest.approx(best.rss, rel=1e-6) and not f.gaps


def test_an_equation_that_settled_in_another_valley_is_looked_at_from_beside():
    """A stretched exponential whose own numbers lead to a minimum three times as high, told apart and converged."""
    right = 0
    for key in range(12):
        rng = np.random.default_rng([211, key])
        x = np.geomspace(0.1, 10.0, 24)
        y = noisy(1.5 + 3.0 * np.exp(-((x / 2.5) ** 1.4)), 0.02, 212, key)
        c, a, tau, beta = (np.array([1.5, 3.0, 2.5, 1.4]) * np.exp(rng.uniform(np.log(0.3), np.log(3.0), 4))).tolist()
        f = fit(f"{c!r} + ({a!r})*exp(-(x/{tau!r})**{beta!r})", x, y)
        right += not f.ill_conditioned and f.rss <= fit("stretched_exponential", x, y).rss * (1 + 1e-6)
    assert right == 12


# --- counts and successes -------------------------------------------------------------------------

@pytest.mark.parametrize("inside", [3, 17, 40])
def test_successes_with_one_setting_inside_the_jump(inside):
    x, m = np.arange(0.0, 11.0, 2.0), np.full(6, 50.0)
    for falling in (False, True):
        y = np.array([0, 0, 0, inside, 50, 50], dtype=float)
        f = fit("logistic_p", x, m - y if falling else y, likelihood="binomial", trials=m)
        assert not f.ill_conditioned and "the data only bound k, x0" in f.message
        assert f.gaps[-1] == (6.0, 8.0) and f.error("k") > 100 * abs(f.value("k"))
    both = fit_groups("logistic_p", np.tile(x, 2), np.concatenate([y, 50 - y]), ["a"] * 6 + ["b"] * 6,
                      likelihood="binomial", trials=np.full(12, 50.0))
    assert both.loose == 2 and all(both.gaps)
    # (and of two runs at each setting, the same to the last one: that does not make less than one success seen)
    seeds = tally(np.repeat(x, 2), np.repeat(y / 2, 2).round(), kind="successes", trials=25)
    new = tally(np.repeat([7.0, 9.0], 2), [21, 22, 25, 25], kind="successes", trials=25)
    test = heldout_test(fit_tally("logistic_p", seeds), new, simulations=200)
    assert [p["z"] is None for p in test.points] == [True, False]


@pytest.mark.parametrize("x, m, y, k, x0", [
    (range(11), [28, 6, 160, 250, 37, 32, 152, 185, 6, 32, 98], [26, 5, 147, 234, 35, 31, 137, 165, 6, 28, 88],
     -0.0631, 42.79),
    ([1.0, 1.122, 1.259, 1.413, 1.585, 1.778, 1.995, 2.239, 2.512, 2.818, 3.162, 3.548, 3.981, 4.467, 5.012, 5.623,
      6.31, 7.079, 7.943, 8.913, 10.0],
     [29, 10, 17, 8, 42, 36, 22, 144, 233, 26, 8, 157, 15, 21, 28, 39, 62, 19, 45, 250, 7],
     [2, 1, 2, 1, 3, 1, 1, 9, 14, 2, 1, 8, 3, 1, 0, 5, 8, 2, 3, 35, 0], 0.1203, 24.81)])
def test_a_weak_slope_with_unequal_trials(x, m, y, k, x0):
    """The first guess of the slope went by each setting alike, those of six trials and of 250."""
    f = fit("logistic_p", list(x), y, likelihood="binomial", trials=m)
    assert not f.ill_conditioned and f.params == pytest.approx((k, x0), rel=1e-3)


OWN_STEP = Law("own_step", "c + a/(1 + exp(-k*(x - m)))", ("c", "a", "k", "m"), "a test",
               lambda x=None, y=None: [1.0, 1.0, 1.0, 5.0])
OWN_PEAK = Law("own_peak", "c + a*exp(-((x - m)/s)**2)", ("c", "a", "m", "s"), "a test",
               lambda x=None, y=None: [1.0, 1.0, 5.0, 1.0])


@pytest.mark.parametrize("space", ["linear", "log"])
@pytest.mark.parametrize("law, true", [
    *((OWN_STEP, (2.0, 3.0, k, m)) for k, m in ((3.0, 9.1), (1.5, 8.3), (6.0, 1.9), (-4.0, 2.4), (-2.0, 7.7), (40.0, 6.3))),
    *((OWN_PEAK, (2.0, 3.0, m, s)) for m, s in ((2.2, 0.4), (8.6, 0.5), (3.4, -1.1), (9.2, 1.5))),
], ids=lambda v: v.name if isinstance(v, Law) else str(v[2:]))
def test_a_law_that_comes_with_one_start_is_looked_for_across_the_data(law, true, space):
    """Whoever gives a law of their own says where it starts, and has not seen where in x the data have it."""
    x = np.linspace(1.0, 10.0, 16)
    clean = np.asarray(eval(law.formula, {"exp": np.exp, "x": x, **dict(zip(law.params, true))}))  # noqa: S307
    y = clean * np.exp(noisy(np.zeros(len(x)), 0.01, 215))
    f, best = fit(law, x, y, space=space), fit(law, x, y, space=space, p0=true)
    assert not f.ill_conditioned and not best.ill_conditioned
    assert f.rss <= best.rss * (1 + 1e-6)
    if law is OWN_STEP:  # a step up is one down with both signs changed: written with the sign that was given
        assert f.value("k") > 0


OWN_SLOPE = Law("own_slope", "c + b*x + a/(1 + exp(-k*(x - m)))", ("c", "b", "a", "k", "m"), "a test",
                lambda x=None, y=None: [1.0, 1.0, 1.0, 5.0, 5.0])
OWN_GATE = Law("own_gate", "c + a/(1 + (m/x)**k)", ("c", "a", "k", "m"), "a test",
               lambda x=None, y=None: [1.0, 1.0, 5.0, 5.0], positive_x=True)


@pytest.mark.parametrize("law", [OWN_STEP, OWN_SLOPE, OWN_GATE], ids=lambda law: law.name)
def test_a_jump_is_found_wherever_it_lies_and_is_not_one_the_other_way_round(law):
    """Beside a slope, and with its place as a scale, it was looked for near the start alone, and one end in four was a
    gentle step elsewhere that left a thousand times as much; or the better end was put aside, since it says nothing of
    the steepness. And the curves as good as the fitted one held the same step with its levels exchanged and a
    steepness below nothing, as if the data did not tell the levels."""
    x, seen = np.arange(1.0, 11.0), 0
    for key in range(24):
        rng = np.random.default_rng([218, key])
        at, height, slope = rng.uniform(2.05, 8.95), rng.choice([-2.0, 2.0]), rng.uniform(0.2, 1.5)
        y = 5.0 + height * (x > at) + (slope * x if law is OWN_SLOPE else 0.0) + 0.03 * rng.standard_normal(10)
        f = fit(law, x, y, sigma=0.03, absolute_sigma=True)
        assert f.rss < 40
        if f.ill_conditioned:
            continue
        seen += 1
        k, a = f.param_names.index("k"), f.param_names.index("a")
        assert not any(one[k] * f.params[k] < 0 and one[a] * f.params[a] < 0 for one in f.as_good)
        named = f.message.partition("the data only bound ")[2].partition(":")[0].split(", ")
        assert at < 3 or at > 8 or not {"c", "a", "b"} & set(named)
        assert any(low <= at <= high for low, high in f.gaps)
    assert seen >= 20


@pytest.mark.parametrize("law", [OWN_SLOPE, OWN_GATE], ids=lambda law: law.name)
def test_a_jump_of_counts_is_found_wherever_it_lies(law):
    x = np.arange(1.0, 11.0)
    for key in range(12):
        rng = np.random.default_rng([219, key])
        at, height, slope = rng.uniform(2.05, 8.95), rng.choice([-200.0, 200.0]), rng.uniform(12.0, 90.0)
        level = 400.0 + height * (x > at) + (slope * x if law is OWN_SLOPE else 0.0)
        true = [400.0, *([slope] if law is OWN_SLOPE else []), height, 80.0, np.floor(at) + 0.5]
        counts = rng.poisson(level)
        f, best = (fit(law, x, counts, likelihood="poisson", p0=p0) for p0 in (None, true))
        assert f.neg2loglik < best.neg2loglik + 6.0


def test_a_law_of_ones_own_written_about_a_setting_is_looked_for_as_well():
    """That is how groups are compared by their level there. One group's fit used to run off, and every tie of the
    groups' constants then passed beside it."""
    x, about = np.repeat(np.arange(1.0, 10.0), 8), anchored_law(OWN_STEP, 4.0)[0]
    true = {"a": (2.0, 3.0, 60.0, 4.4), "b": (3.4, 5.1, 60.0, 6.4)}
    for space in ("log", "linear"):
        runs = {}
        for g, (c, a, k, m) in true.items():
            clean = c + step(x, a, k, m)
            y = clean * np.exp(noisy(np.zeros(len(x)), 0.03, 217, ord(g)))
            runs[g] = summarise(x, y, space=space)
        told = compare_sharing_runs(about, runs, scatter="varying")
        free = told.entry(()).fit
        for g, (c, a, k, m) in true.items():
            assert free.value("c", g) == pytest.approx(c, rel=0.05) and free.value("a", g) == pytest.approx(a, rel=0.05)
            assert free.value("k", g) > 0
        assert told.entry(("k",)).p_value > 0.01  # neither is known to be the sharper
        assert max(told.entry(tie).p_value for tie in (("c",), ("a",), ("m",), ("a", "k"), ("c", "k"))) < 0.01


def test_the_intervals_of_a_law_written_about_a_setting_are_quick():
    """Whether a constant is an amplitude was asked of sympy.simplify, which took half a minute for this law."""
    law = anchored_law(OWN_STEP, 4.0)[0]
    x = np.linspace(1.0, 10.0, 12)
    f = fit(law, x, noisy(2.0 + 3.0 / (1 + np.exp(-1.5 * (x - 5.0))), 0.02, 214))
    start = time.perf_counter()
    ends = intervals(f)
    assert time.perf_counter() - start < 2.0
    assert not f.ill_conditioned and all(low < high for low, high in ends.values())


def test_counts_of_a_law_that_comes_with_one_start():
    x = np.linspace(1.0, 10.0, 16)
    counts = np.random.default_rng(216).poisson(20 + 60 / (1 + np.exp(-3.0 * (x - 8.6))))
    f = fit(OWN_STEP, x, counts, likelihood="poisson")
    best = fit(OWN_STEP, x, counts, likelihood="poisson", p0=(20.0, 60.0, 3.0, 8.6))
    assert not f.ill_conditioned and f.neg2loglik <= best.neg2loglik + 1e-6


def test_an_equation_of_counts_has_others_beside_it():
    x = [1.461, 3.215, 5.453, 7.042, 8.503, 8.848, 8.899, 10.655, 11.824, 12.02, 14.847, 15.82, 16.188, 17.013, 17.19,
         18.216, 18.338, 19.282, 19.533]
    y = [5, 24, 12, 2, 4, 15, 29, 7, 11, 4, 16, 4, 2, 0, 14, 20, 1, 5, 21]
    over = [3.0, 16.2, 11.1, 3.0, 3.3, 8.8, 17.9, 3.5, 7.4, 2.8, 10.9, 1.8, 3.4, 1.8, 8.8, 16.8, 1.6, 4.6, 17.6]
    typed, named = (fit(law, x, y, likelihood="poisson", exposure=over)
                    for law in ("0.785586521827368 + (0.6252345982376158)*x**(-0.6671857946895066)", "shifted_power"))
    assert not typed.ill_conditioned and typed.neg2loglik == pytest.approx(named.neg2loglik, abs=1e-6)


def test_counts_that_fall_before_the_second_setting_with_unequal_exposures():
    """From 100 a unit to 0.02: the climb ran on to a time constant of 1e-182, where nothing sees the fall."""
    x, over = np.arange(10.0), np.where(np.arange(10) % 2 == 0, 1.0, 1000.0)
    for key in range(12):
        for tau in (0.05, 0.1):
            y = np.random.default_rng([221, key]).poisson(over * (0.02 + 100.0 * np.exp(-x / tau)))
            f = fit("relaxation", x, y, likelihood="poisson", exposure=over)
            assert not f.ill_conditioned and f.value("tau") > 1e-6


def test_an_amplitude_of_counts_that_has_no_end():
    """The rate falls from 17 to 12 between 6 and 15, and may have been anything at x = 0."""
    x, new = np.repeat([6.0, 15.0, 17.0, 20.0, 22.0, 25.0], 5), np.repeat([13.0, 19.0, 21.0], 5)
    for key in range(6):
        rng = np.random.default_rng([902, key])
        f = fit_tally("relaxation", tally(x, rng.poisson(12.0 + 5.0 * (x == 6.0)), "counts"))
        assert np.all(np.isfinite(f.params))
        test = heldout_test(f, tally(new, rng.poisson(12.0, 15), "counts"), simulations=200)
        assert test.p is None or 0 < test.p <= 1
        x_far = np.repeat(12.0 + np.arange(8.0), 5)
        f = fit_tally("relaxation", tally(x_far, rng.poisson(12.0 + 6.0 * (x_far == 12.0)), "counts"), growing=True)
        test = heldout_test(f, tally(new + 0.5, rng.poisson(12.0, 15), "counts"), simulations=200)
        assert test.p is None or 0 <= test.p <= 1


def test_the_band_of_successes_beside_a_jump_takes_in_the_other_curves():
    """0 of 30 at the last setting before the jump: the fitted step expects 1e-10 there, others as good 6%, and what
    their logs are apart times 1e-10 is nothing."""
    x, seen = np.arange(8.0), np.array([0, 0, 0, 0, 26, 30, 30, 30])
    f = fit("logistic_p", x, seen, likelihood="binomial", trials=30)
    assert not f.ill_conditioned
    _, low, high = predict(f, x)
    assert 0.03 < high[3] < 0.15 and low[3] < 1e-3 and 0.99 < low[5] < 0.999
    # and a success or two there does not refute the law
    runs = tally(np.repeat(x, 3), np.repeat(seen // 3, 3), kind="successes", trials=10)
    more = tally(np.repeat(3.0, 2), [1, 1], kind="successes", trials=20)
    assert heldout_test(fit_tally("logistic_p", runs), more).p > 0.01


def test_two_settings_within_a_step_of_successes_tell_its_steepness():
    """Measured in errors of the fitted chance alone, a curve that has none where one of ten was seen lay an error off:
    the steepness was 1.2 +- 720,000."""
    x, seen = np.arange(0.0, 12.0, 2.0), np.array([0, 1, 5, 9, 10, 10])
    runs = tally(np.repeat(x, 2), np.stack([seen // 2, seen - seen // 2], axis=1).ravel(), kind="successes", trials=5)
    f, of_runs = fit("logistic_p", x, seen, likelihood="binomial", trials=10), fit_tally("logistic_p", runs)
    assert f.error("k") == pytest.approx(0.335, rel=0.01) and 0.2 < of_runs.error("k") < 0.4
    assert not f.as_good and not of_runs.as_good
    _, low, high = predict(f, [3.0])
    assert (low[0], high[0]) == pytest.approx((0.086, 0.491), abs=0.005)


def test_one_setting_within_a_step_of_successes_does_not():
    """Half of ten at the one setting inside: any steepness from two on is as good, and nowhere three errors off. The
    steepest lies at that setting to a twentieth, and the smoothest half a unit to either side (by the profile
    likelihood 5.47 to 6.53)."""
    f = fit("logistic_p", np.arange(0.0, 12.0, 2.0), [0, 0, 0, 5, 10, 10], likelihood="binomial", trials=10)
    assert not f.ill_conditioned and "only bound k" in f.message and f.gaps == ((4.0, 6.0), (6.0, 8.0))
    assert intervals(f)["x0"] == pytest.approx((5.47, 6.53), abs=0.1)
    _, low, high = predict(f, [3.0, 4.0, 5.0, 8.0])
    assert high[0] < 0.1 and high[1] < 0.2 and high[2] > 0.9 and low[3] > 0.8


@pytest.mark.parametrize("chance, first, mu", [
    (False, 30.0, 31.0), (False, 30.0, 3.0), (False, 0.0, 2.0), (False, 1e-200, 0.3), (True, 0.5, 0.9),
    (True, 1e-12, 0.1), (True, 1.0, 0.7), (True, 0.3, 1e-9)])
def test_rates_are_as_far_apart_as_the_likelihood_says(chance, first, mu):
    first, mu, size = np.array([first]), np.array([mu]), np.array([20.0])
    lik = Binomial(first * size, size) if chance else Poisson(first * size, size)
    apart, slope = rates_apart(first, mu, size, chance)
    assert apart[0] == pytest.approx(np.sign(mu - first)[0] * np.sqrt(2.0 * (lik.nll(mu) - lik.nll(first))), rel=1e-6)
    ends = [rates_apart(first, mu * (1.0 + by), size, chance)[0][0] for by in (1e-5, -1e-5)]
    assert slope[0] == pytest.approx((ends[0] - ends[1]) / (2e-5 * mu[0]), rel=1e-4)
    assert rates_apart(first, first, size, chance)[0][0] == 0.0


def surface(rng, r, a, b, k, s, rho, sizes, trials):
    """Successes about a threshold that moves with the system's size, and the true chance."""
    rho, size = (v.ravel() for v in np.meshgrid(rho, sizes))
    chance = step(rho, 1.0, k * size ** s, r + a * size ** -b)
    return {"rho": rho, "L": size}, rng.binomial(trials, chance).astype(float)


def test_a_chance_beyond_the_data_is_as_open_as_its_odds():
    """At the threshold of systems sixteen times and far larger than any that was seen: the chance is 0 or 1 to the last
    digit there, by log odds that may as well be nothing. Well above it, it is certain."""
    rng = np.random.default_rng([127, 18])
    r, a, b, k, s = (rng.uniform(*ends) for ends in ((0.25, 0.4), (0.4, 0.8), (0.5, 1.0), (2, 6), (0.5, 0.9)))
    x, seen = surface(rng, r, a, b, k, s, np.linspace(0.15, 0.6, 10), np.array([8.0, 16, 32, 64]), 100)
    f = fit("fss_logistic", x, seen, likelihood="binomial", trials=100)
    size = np.array([1024.0, 1e4, 1e5, 1e6])
    at = {"rho": r + a * size ** -b, "L": size}
    chance, low, high = predict(f, at)
    assert not f.ill_conditioned and np.all(low < 0.5) and np.all(high > 0.5)
    assert np.any((chance == 0.0) | (chance == 1.0))
    r, a, b, k, s = (f.value(name) for name in ("r", "a", "b", "w", "s"))
    odds, cov = predict_covariance(f, at)
    assert odds == pytest.approx(k * size ** s * (at["rho"] - r - a * size ** -b), rel=1e-9)
    assert np.all(np.abs(odds) < 3.0 * np.sqrt(np.diag(cov)))
    assert np.array(predict(f, {"rho": np.array([0.9]), "L": np.array([1e4])})) == pytest.approx(np.ones((3, 1)))


def test_a_chance_that_is_certain_whatever_its_formula():
    """The log odds of an equation as it is typed: of one minus a decay they have no simple form, and far along none."""
    x = np.arange(1.0, 9.0)
    seen = np.round(200 * (1 - np.exp(-(x / 3.0) ** 1.5)))
    f = fit("1 - exp(-(x/2.5)**1.2)", x, seen, likelihood="binomial", trials=200)
    chance, low, high = predict(f, [2.0, 40.0, 4000.0])
    assert not f.ill_conditioned and low[0] < chance[0] < high[0] < 0.6
    assert np.all(low[1:] > 1 - 1e-9) and np.all(high[1:] == 1.0)


def test_one_failure_where_there_can_be_none():
    """Far along a smooth step every trial must succeed, to the last digit of its chance: that all did is no lack of
    fit, that one did not is the end of the law, and the band there holds the chance itself."""
    x = np.append(np.arange(9.0), 400.0)
    seen = np.random.default_rng(130).binomial(50, step(np.repeat(x, 3), 1.0, 1.1, 4.0))
    runs = tally(np.repeat(x, 3), seen, kind="successes", trials=50)
    f = fit_tally("logistic_p", runs)
    chance, low, high = predict(f, x)
    assert chance[-1] == 1.0 and np.all(low <= chance) and np.all(chance <= high)
    assert 0.05 < lack_of_fit(f, runs).p < 0.95
    for lost, p in ((0, 1.0), (1, 0.0)):
        new = tally([300.0, 300.0], [50, 50 - lost], kind="successes", trials=50)
        assert heldout_test(f, new, simulations=1000).p == pytest.approx(p, abs=0.002)


def test_one_count_beside_a_jump_is_rare_and_five_a_run_are_the_end():
    """From nothing to eight a run between 4 and 5: at 3.5 next to nothing is expected, give or take 0.02 a run, or 0.2
    where the runs scatter more. The test for a scatter that may grow drew its worlds with nothing at all there, and
    one count in five runs came in none of 4,000."""
    x = np.repeat(np.arange(1.0, 9.0), 5)
    for top, least in (([7, 9, 8, 10, 6], 0.002), ([2, 14, 8, 13, 3], 0.04)):
        seen = np.concatenate([[0] * 5 if v < 4.5 else top for v in np.arange(1.0, 9.0)])
        for growing in (True, False):
            f = fit_tally("logistic", tally(x, seen, "counts"), growing=growing)
            none, one, many = (heldout_test(f, tally([3.5] * 5, new, "counts")).p
                               for new in ([0] * 5, [0, 1, 0, 0, 0], [4, 5, 6, 4, 5]))
            assert none > 0.5 and one > least and many < 0.002, (top, growing, none, one, many)


def test_a_law_of_two_variables_that_ran_off_is_refused():
    """Its threshold moves with the size by 5e37 L^-44: nothing at any size that was measured."""
    rng = np.random.default_rng([109, 13])
    sizes, rho = np.array([8.0, 16, 32, 64])[:rng.integers(3, 5)], np.linspace(0.1, 0.6, rng.integers(6, 11))
    true = [rng.uniform(*ends) for ends in ((0.25, 0.4), (0.2, 0.8), (0.6, 1.4), (2, 6), (0.3, 0.9))]
    trials = int(rng.choice([20, 50]))
    x, seen = surface(rng, *true, rho, sizes, trials)
    assert fit("fss_logistic", x, seen, likelihood="binomial", trials=trials).ill_conditioned


def test_replicates_that_jump():
    """Each run has a height of its own: the plateau is known as well as the runs agree, not as well as a curve's points
    would tell it if each stood for itself; and nothing bounds the steepness, wherever the resampled fits stopped."""
    x = np.arange(12.0)
    for key in range(3):
        rng = np.random.default_rng([211, key])
        y = step(x, 5.0, 40.0, 4.5) * (1.0 + 0.05 * rng.normal(size=(8, 1))) + 0.1 * rng.normal(size=(8, 12))
        r = fit_replicates("logistic", x, y, resamples=50)
        _, low, high = predict(r.fit, [10.5])
        heights = y[:, 5:].mean(axis=1)
        assert high[0] - low[0] == pytest.approx(3.92 * heights.std(ddof=1) / 8 ** 0.5, rel=0.4)
        assert "only bound" in r.fit.message and r.error("k") > 100.0 * r.value("k")
        assert r.intervals["k"][1] > 100.0 * r.value("k") and r.intervals["c"][0] < 5.0 < r.intervals["c"][1]


def test_rates_that_no_double_holds_beside_a_jump():
    """However steep a step the search ends with, what other curves say of the setting before it is not lost."""
    x, seen = np.arange(12.0), np.array([0, 0, 0, 0, 0, 0, 40, 38, 45, 41, 36, 44])
    for steep in (5.0, 80.0, 700.0):
        f = fit("logistic", x, seen, likelihood="poisson", p0=(40.0, steep, 5.4))
        _, _, high = predict(f, x)
        assert not f.ill_conditioned and 0.5 < high[5] < 5.0, (steep, high[5])


@pytest.mark.parametrize("zeros, top", [(6, 6), (12, 4)])
def test_a_plateau_of_nothing_does_not_say_how_much_counts_scatter(zeros, top):
    """Counts that vary eleven times as much as chance makes them, about a step from zero: the zeros cannot vary, and
    counted as so many rows without scatter they made the error of the height too small."""
    x, held = np.arange(1.0, zeros + top + 1.0), 0
    for key in range(40):
        mean = np.where(x > zeros + 0.5, 200.0, 1e-12)
        y = np.random.default_rng([181, zeros, key]).negative_binomial(20.0, 20.0 / (20.0 + mean))
        f = fit("logistic", x, y, likelihood="poisson", inflate=True)
        low, high = intervals(f)["c"]
        held += low <= 200.0 <= high
    assert held >= 32


@pytest.mark.parametrize("trials, level", [(1, 0.05), (1, 0.5), (None, 0.1), (None, 0.3), (None, 30.0)])
def test_rows_of_which_little_is_expected_tell_little_of_the_scatter(trials, level):
    """Rows that scatter by chance alone have a scale of about one however little is expected in each."""
    x = np.linspace(1.0, 10.0, 300)
    for key in range(5):
        rng = np.random.default_rng([191, key])
        if trials:
            y, how = rng.binomial(trials, level * (0.5 + x / 11.0)), dict(likelihood="binomial", trials=trials)
        else:
            y, how = rng.poisson(level * (0.5 + 0.1 * x)), dict(likelihood="poisson")
        assert 1.0 <= fit("linear", x, y, inflate=True, **how).error_scale < 1.5


# --- several groups -------------------------------------------------------------------------------

def test_a_shared_amplitude_goes_with_the_rates_it_stands_beside():
    """Two constants that a law is linear in are shared, and one group's own fit has run off: beside the others' rates
    its amplitude turned the curve over, and the fit called the end of that way sound."""
    x, y, g = stacked(
        ([0.5, 2.4, 4.3, 6.2, 8.1, 10.0], [3.6587, 3.1474, 2.9445, 2.7412, 2.6195, 2.5082]),
        ([0.5, 1.364, 2.227, 3.091, 3.955, 4.818, 5.682, 6.545, 7.409, 8.273, 9.136, 10.0],
         [3.3244, 2.8986, 2.7402, 2.6287, 2.5103, 2.4619, 2.3988, 2.3741, 2.3186, 2.2918, 2.2492, 2.2732]),
        ([0.5, 0.824, 1.357, 2.236, 3.684, 6.07, 10.0], [3.1129, 2.8305, 2.5159, 2.2458, 2.0457, 1.9074, 1.8595]))
    f = fit_groups("algebraic_relaxation", x, y, g, shared=("c", "a"))
    assert not f.ill_conditioned and f.rss < 0.0057
    x, y, g = stacked(
        ([0.5, 0.657, 0.862, 1.132, 1.486, 1.951, 2.562, 3.364, 4.417, 5.8, 7.616, 10.0],
         [4.0822, 3.9646, 3.8802, 3.7746, 3.6363, 3.4582, 3.3755, 3.202, 3.0004, 2.8474, 2.6912, 2.4953]),
        ([0.5, 0.727, 1.057, 1.538, 2.236, 3.252, 4.729, 6.877, 10.0],
         [4.0723, 3.9498, 3.8143, 3.7223, 3.5249, 3.3099, 3.0662, 2.8618, 2.6583]),
        ([0.5, 0.824, 1.357, 2.236, 3.684, 6.07, 10.0], [3.8411, 3.5946, 3.2395, 2.8666, 2.5798, 2.3392, 2.0963]),
        ([0.5, 0.675, 0.91, 1.228, 1.657, 2.236, 3.017, 4.071, 5.493, 7.411, 10.0],
         [3.5926, 3.4181, 3.1703, 2.9073, 2.7387, 2.455, 2.2523, 2.1001, 1.9327, 1.8766, 1.7791]),
        ([0.5, 1.364, 2.227, 3.091, 3.955, 4.818, 5.682, 6.545, 7.409, 8.273, 9.136, 10.0],
         [3.5906, 2.8658, 2.558, 2.312, 2.1759, 2.1036, 2.0134, 1.9311, 1.9009, 1.9118, 1.8953, 1.8682]))
    f = fit_groups("algebraic_relaxation", x, y, g, shared=("c", "a"))
    assert not f.ill_conditioned and f.rss < 0.026
    x, y, g = stacked(
        ([0.5, 1.6875, 2.875, 4.0625, 5.25, 6.4375, 7.625, 8.8125, 10.0],
         [2.9042, 2.6438, 2.4454, 2.3815, 2.2767, 2.2028, 2.1321, 2.0927, 2.1143]),
        ([0.5, 0.91028, 1.6572, 3.0171, 5.4928, 10.0], [2.3394, 2.094, 1.7516, 1.5212, 1.5413, 1.4044]),
        ([0.5, 0.82377, 1.3572, 2.2361, 3.684, 6.0696, 10.0], [2.4449, 2.1829, 1.8729, 1.6706, 1.4417, 1.4518, 1.3929]),
        ([0.5, 1.6875, 2.875, 4.0625, 5.25, 6.4375, 7.625, 8.8125, 10.0],
         [2.8458, 2.5508, 2.4561, 2.2778, 2.1466, 2.1454, 1.9427, 1.9973, 1.9699]))
    f = fit_groups("algebraic_relaxation", x, y, g, shared=("c", "a"))
    assert not f.ill_conditioned and f.rss == pytest.approx(0.036525, abs=1e-6)


def test_what_a_group_was_measured_at_within_the_jump_of_another():
    """Group b has settings at 2, 4.5 and 7 only, and a jumps between 4 and 5: b's height is known from the last, and
    where the step lies is a matter of what b shows at 4.5. With that setting alone nothing is known of b's height."""
    x = np.arange(10.0)
    for key in range(8):
        rng = np.random.default_rng([213, key])
        k, x0 = 10 ** rng.uniform(1.7, 2.3), rng.uniform(4.1, 4.4)

        def four_each(at, c):
            at = np.repeat(at, 4)
            return summarise(at, step(at, c, k, x0) + 0.1 * rng.standard_normal(len(at)))

        for at in ([2.0, 4.5, 7.0], [4.5]):
            f = fit_group_runs("logistic", {"a": four_each(x, 5.0), "b": four_each(at, 8.0)}, shared=("k", "x0"))
            assert f.ill_conditioned or abs(f.value("c", "b") - 8.0) <= 4 * f.error("c", "b")
            if len(at) == 3:
                assert not f.ill_conditioned and (0, 4.0, 5.0) not in [tuple(gap) for gap in f.gaps]  # (b's 4.5)
                later = {"b": summarise(np.repeat([8.0], 4), 8.0 + 0.1 * rng.standard_normal(4))}
                assert heldout_test(f, later).p > 1e-3


@pytest.mark.parametrize("y", ([12.09, 12.256, 10.26, 10.1], [12.09, 12.256, 10.242, 10.26],
                               [10.1, 10.26, 12.256, 12.09]))
def test_two_pairs_of_settings_do_not_say_how_a_decay_bends(y):
    """It may be over at once, a straight line, or bent the other way, and its rate and scale anything between. By the
    two ends alone the time constant was -0.12 +- 0.2, and by one side of the line y at 2.5 was known to 0.5."""
    x = np.array([4.0, 4.01, 8.0, 8.01])
    f = fit("relaxation", x, y, sigma=0.1, absolute_sigma=True)
    assert not f.ill_conditioned and f.gaps == ((4.01, 8.0),)
    assert all(f.error(name) > 1e4 * abs(f.value(name)) for name in ("c", "tau"))
    there = np.array([2.5, 6.0, 10.5])
    centre, cov = predict_covariance(f, there)
    for tau in (-10.0, -1.0, 1.0, 2.5, 30.0):
        columns = np.column_stack([np.ones(4), np.exp(-(x - 4.0) / tau)])
        level, height = np.linalg.lstsq(columns, np.array(y), rcond=None)[0]
        assert np.sum((columns @ [level, height] - y) ** 2) / 0.1 ** 2 < f.rss + 1.9 ** 2
        curve = level + height * np.exp(-(there - 4.0) / tau)
        assert np.all(np.abs(curve - centre) <= 1.96 * np.sqrt(np.diag(cov)))


def test_a_small_group_that_may_bend_either_way_is_not_rejected():
    """Three settings, two of them nearly one: the steepest curve that passes them is level before the first, the true
    decay is not, and both are as good."""
    x, sd = np.arange(1.0, 13.0), 0.2
    true = {"a": (9.6, 10.0, 3.0), "b": (9.8, 12.0, 2.5)}
    low = []
    for key in range(6):
        def runs(at, g, *more):
            c, a, tau = true[g]
            return summarise(np.repeat(at, 4), noisy(np.repeat(c + a * np.exp(-at / tau), 4), sd, 218, key, *more))

        f = fit_group_runs("relaxation", {"a": runs(x, "a", 0), "b": runs(np.array([4.0, 4.01, 8.0]), "b", 1)})
        if not f.ill_conditioned:
            low.append(heldout_test(f, {"b": runs(np.array([2.5, 10.5]), "b", 2)}).p or 1.0)
            assert abs(f.value("tau", "b") - 2.5) < 5.0 * f.error("tau", "b")
    assert len(low) >= 4 and min(low) > 1e-3


def test_a_group_at_its_limit_does_not_hide_that_another_leaves_its_jump_open():
    """The first group's step can be as sharp as it likes; the second one's has just caught two settings, and the
    errors by its slopes, a seventh of its rate, do not hold: pooled as well as alone."""
    x = np.arange(10.0)
    sharp, caught = step(x, 5.0, 40.0, 4.5), step(x, 5.0, 8.0, 4.45)
    alone = fit("logistic", x, caught, sigma=0.05, absolute_sigma=True)
    assert alone.gaps == ((4.0, 5.0),) and not alone.loose
    for rows in ([sharp, caught], [caught, sharp], [caught, caught]):
        both = fit_groups("logistic", *stacked(*((x, y) for y in rows)), sigma=0.05, absolute_sigma=True)
        for place, y in enumerate(rows):
            one = both.fit_for(f"g{place}")
            assert one.gaps == ((4.0, 5.0),)
            if y is caught:
                assert one.error("k") == pytest.approx(alone.error("k"), rel=0.3) and one.error("k") > 30


def test_the_lack_of_fit_of_one_group_of_several():
    """A smooth group beside one that jumps is held to its own three constants."""
    x, rng = np.tile(np.arange(10.0), 4), np.random.default_rng(214)
    runs = {g: summarise(x, step(x, 5.0, k, 4.5) + 0.1 * rng.standard_normal(40)) for g, k in (("a", 90.0), ("b", 1.2))}
    both = fit_group_runs("logistic", runs, shared=())
    assert both.loose and lack_of_fit(both.fit_for("b"), runs["b"]).df1 == 7
    assert lack_of_fit(both.fit_for("a"), runs["a"]).df1 > 7 and not both.fit_for("b").gaps


def test_groups_that_have_settled_know_their_levels():
    """Three decays that are over by the second setting: each level is known as in a fit of that group alone, in
    whatever order the groups come."""
    x = np.arange(1.0, 10.0)
    for key in range(6):
        ys = [level + 9.0 * np.exp(-(x - 1.0) / 0.5) for level in (18.0, 20.0, 22.0)]
        runs = {g: summarise(np.repeat(x, 4), noisy(np.repeat(y, 4), 0.8, 216, key, i))
                for i, (g, y) in enumerate(zip("abc", ys))}
        for order in ("abc", "cab"):
            f = fit_group_runs("relaxation", {g: runs[g] for g in order})
            assert not f.ill_conditioned
            for g in order:
                assert f.error("c", g) < 3.0 * fit_runs("relaxation", runs[g]).error("c")


def test_a_group_of_two_settings_does_not_tell_three_constants():
    """Alone it is refused, and with others that share nothing with it as well: rounding gave it small errors."""
    x, few = np.arange(1.0, 10.0), np.array([3.0, 5.0])
    for law, curve in (("logistic", lambda v: step(v, 10.0, 1.1, 4.6)),
                       ("relaxation", lambda v: 10.0 + 9.0 * np.exp(-v / 2.5))):
        runs = {g: summarise(np.repeat(at, 4), noisy(np.repeat(curve(at), 4), 0.3, 217, i))
                for i, (g, at) in enumerate((("a", x), ("b", few), ("c", x)))}
        assert fit_runs(law, runs["b"]).ill_conditioned and fit_group_runs(law, runs).ill_conditioned
        assert not fit_group_runs(law, {g: runs[g] for g in "ac"}).ill_conditioned
        for scatter in ("pooled", "varying"):
            refused = fit_group_runs(law, runs, scatter=scatter)
            assert refused.ill_conditioned and not np.any(np.isfinite(refused.stderr)) and not refused.gaps
            told = heldout_test(refused, {"b": summarise([4.0, 4.0], [5.0, 5.4])})
            assert told.p is None and "constants not identifiable" in told.note
        shared = compare_sharing_runs(law, runs, anchor=None, simulations=0).best
        assert shared is not None and shared.shared


def test_ties_of_groups_that_jump_with_scatter_that_follows_the_mean():
    """Where the step lies is one number in two groups that both show a trace of it, and the noisiest settings, on the
    upper level, have no say in whether it is."""
    x = np.tile(np.arange(10.0), 4)
    runs = {}
    for g, c in (("a", 5.0), ("b", 7.0)):
        clean = 1.0 + step(x, c, 90.0, 4.5)
        runs[g] = summarise(x, clean + 0.03 * clean * np.random.default_rng([215, int(c)]).standard_normal(40))
    law = Law("raised_step", "1 + c/(1 + exp(-k*(x - x0)))", ("c", "k", "x0"), "a test",
              lambda x, y: [np.ptp(y), 8.0, 4.4])
    told = compare_sharing_runs(law, runs, scatter="varying", simulations=500)
    assert told.entry(("k", "x0")).p_value > 0.01 and told.entry(("c", "k", "x0")).p_value < 0.005
    assert told.best.shared == ("k", "x0")
