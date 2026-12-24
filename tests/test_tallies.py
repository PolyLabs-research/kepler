"""kepler.tallies: counts and successes from repeated runs, with their dispersion."""
import math

import numpy as np
import pytest

from kepler import Tallies, fit, fit_tally, heldout_test, lack_of_fit, tally


def test_runs_are_tallied_by_setting():
    t = tally([2, 1, 2, 1, 2], [3, 1, 5, 2, 4], "successes", trials=[10, 5, 10, 5, 10])
    assert t.x.tolist() == [1, 2] and t.runs.tolist() == [2, 3]
    assert t.total.tolist() == [3, 12] and t.size.tolist() == [10, 30]
    assert t.proportion.tolist() == pytest.approx([0.3, 0.4])
    # Pearson by hand at x = 1: p = 0.3, expected 1.5 each, variance 1.5 * 0.7
    assert t.pearson[0] == pytest.approx(((1 - 1.5) ** 2 + (2 - 1.5) ** 2) / (1.5 * 0.7))
    assert t.informative.tolist() == [True, True] and t.dof == 3


def test_yes_no_runs_and_settings_all_alike_say_nothing_about_dispersion():
    rng = np.random.default_rng(0)
    yes_no = tally(np.repeat([1.0, 2.0, 3.0], 20), rng.integers(0, 2, 60), "successes")
    assert yes_no.dispersion is None and math.isinf(yes_no.error_dof)
    alike = tally([1, 1, 2, 2], [0, 0, 5, 7], "counts")  # x = 1: all zero
    assert alike.informative.tolist() == [False, True] and alike.dof == 1
    with pytest.raises(ValueError, match="more successes"):
        tally([1, 1], [3, 1], "successes", trials=2)
    with pytest.raises(ValueError, match="trials go with successes"):
        tally([1, 1], [3, 1], "counts", trials=4)


def test_with_no_dispersion_information_the_fit_is_kepler_s_binomial_fit():
    rng = np.random.default_rng(1)
    x = np.repeat([2.0, 4.0, 6.0, 8.0, 10.0, 12.0], 40)
    y = rng.random(len(x)) < 1 / (1 + np.exp(-0.6 * (x - 7)))
    t = tally(x, y.astype(float), "successes")
    f = fit_tally("logistic_p", t)
    direct = fit("logistic_p", t.x, t.total, likelihood="binomial", trials=t.size)
    assert f.params == pytest.approx(direct.params) and f.bic == pytest.approx(direct.bic)
    assert f.noise_variance == 1.0 and math.isinf(f.error_dof)


def test_an_estimated_dispersion_widens_the_errors_and_tempers_bic():
    rng = np.random.default_rng(2)
    x = np.repeat([1.0, 2.0, 3.0, 4.0, 6.0, 8.0], 6)
    rate = 3.0 * x ** 1.1
    counts = rng.poisson(rng.gamma(2.0, rate / 2.0))  # gamma-Poisson: phi about 1 + rate / 2
    t = tally(x, counts, "counts")
    f = fit_tally("power", t, growing=False)  # one dispersion for every setting
    plain = fit("power", t.x, t.total, likelihood="poisson", exposure=t.size)
    phi = t.dispersion
    assert phi > 2 and f.noise_variance == pytest.approx(phi) and f.error_dof == t.dof == 30
    assert f.params == pytest.approx(plain.params, rel=1e-5)
    assert f.error("b") == pytest.approx(plain.error("b") * math.sqrt(phi), rel=1e-4)
    assert f.neg2loglik == pytest.approx(plain.neg2loglik / phi, rel=1e-6)


def test_heldout_tallies_judge_a_law_and_a_zero_needs_no_special_case():
    rng = np.random.default_rng(3)
    x = np.repeat([2.0, 3.0, 5.0, 8.0], 5)
    t = tally(x, rng.poisson(0.5 * x), "counts")
    f = fit_tally("power", t)
    new = tally([0.5, 0.5, 0.5], [0, 0, 0], "counts")
    test = heldout_test(f, new)
    assert test.tested and test.reference.startswith("simulated") and test.p > 0.01
    assert lack_of_fit(f, t) is not None
    # a straight line for the rate goes below zero before x = 0: there it has failed
    line = fit_tally("linear", tally(x, 0.5 * x - 0.8 + 0.0 * rng.random(len(x)), "counts"))
    gone = heldout_test(line, tally([0.1, 0.1], [1, 0], "counts"))
    assert gone.p == 0.0 and "below zero" in gone.note
    with pytest.raises(ValueError, match="binomial"):
        heldout_test(fit_tally("constant", tally([1, 2], [1, 0], "successes")), new)


def test_ignoring_extra_variation_rejects_a_true_law_too_often():
    """Counts that vary between runs three times as much as a Poisson's (a negative binomial
    with variance 3 mu): with phi estimated a true law fails its held-out test at about the
    nominal 5%; forced to phi = 1, far more often."""
    rng = np.random.default_rng(4)
    fit_at, new_at = np.repeat([1.0, 2.0, 3.0, 4.0, 6.0], 5), np.repeat([9.0, 12.0], 5)
    law = lambda v: 4.0 * v ** 0.8  # noqa: E731
    estimated = forced = 0
    trials = 300

    def draw(v):
        size = law(v) / 2.0  # variance mu + mu^2 / size = 3 mu
        return rng.negative_binomial(size, size / (size + law(v)))

    for _ in range(trials):
        t, new = tally(fit_at, draw(fit_at), "counts"), tally(new_at, draw(new_at), "counts")
        estimated += heldout_test(fit_tally("power", t), new).p < 0.05
        blind = Tallies(t.kind, t.x, t.runs, t.total, t.size, t.pearson, np.zeros(t.settings, bool))
        forced += heldout_test(fit_tally("power", blind), new).p < 0.05
    assert 0.02 <= estimated / trials <= 0.09
    assert forced / trials > 0.25


def test_the_simulated_reference_holds_where_few_events_are_expected():
    """Twenty yes/no runs at settings where the probability is near 0 or 1: by the chi-square a
    true law fails at the 5% level far more often than 5%; by simulation about 5% of the time."""
    rng = np.random.default_rng(12)
    fit_at, new_at = np.repeat([4.0, 6, 8, 10, 12, 14, 16], 20), np.repeat([3.0, 17, 19], 20)
    p = lambda v: 1 / (1 + np.exp(-0.5 * (v - 10)))  # noqa: E731
    simulated = normal = 0
    trials = 300
    for _ in range(trials):
        t = tally(fit_at, (rng.random(len(fit_at)) < p(fit_at)).astype(float), "successes")
        new = tally(new_at, (rng.random(len(new_at)) < p(new_at)).astype(float), "successes")
        f = fit_tally("logistic_p", t)
        simulated += heldout_test(f, new, simulations=2000).p < 0.05
        normal += heldout_test(f, new, simulations=0).p < 0.05
    assert simulated / trials <= 0.09
    assert normal / trials > simulated / trials + 0.03


def test_a_dispersion_that_grows_with_the_count_is_found_from_the_runs():
    """Counts whose variance is mu + mu^2 / 3: the dispersion is 1 + mu / 3, and with many runs
    the estimate comes out near phi = 1 and psi = 1/3; Poisson counts give a flat one near 1."""
    rng = np.random.default_rng(21)
    x = np.repeat([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0], 400)
    mu = 4.0 * x ** 0.8
    growing = tally(x, rng.negative_binomial(3.0, 3.0 / (3.0 + mu)), "counts")
    phi, psi = growing.dispersion_function()
    assert phi == pytest.approx(1.0, abs=0.5) and psi == pytest.approx(1 / 3, abs=0.07)
    assert growing.dispersion_function(growing=False) == (pytest.approx(growing.dispersion), 0.0)
    flat = tally(x, rng.poisson(mu), "counts")
    phi, psi = flat.dispersion_function()
    assert phi + psi * 15 == pytest.approx(1.0, abs=0.15) and psi < 0.02
    f = fit_tally("power", growing)
    assert f.dispersion_design["psi"] == pytest.approx(psi := growing.dispersion_function()[1])
    assert abs(f.value("b") - 0.8) < 0.05 and lack_of_fit(f, growing).p > 0.001
    batches = tally(np.repeat([1.0, 2.0, 3.0], 5), rng.binomial(20, 0.3, 15), "successes", trials=20)
    assert batches.dispersion_function()[1] == 0.0  # successes keep one dispersion


def test_an_exponent_s_error_does_not_depend_on_the_unit_of_x():
    """Counts that go as x^1.5 with x in other units: the amplitude goes from 3 to 1e-10."""
    rng = np.random.default_rng(22)
    x = np.repeat([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0], 8)
    counts = rng.negative_binomial(3.0, 3.0 / (3.0 + 3.0 * x ** 1.5))
    f, other = (fit_tally("power", tally(x * unit, counts, "counts")) for unit in (1.0, 1e7))
    assert f.dispersion_design["psi"] > 0  # the errors come from the sandwich
    assert other.value("b") == pytest.approx(f.value("b"), rel=1e-4)
    assert other.error("b") == pytest.approx(f.error("b"), rel=0.01)


def test_the_dispersion_fit_keeps_its_bounds():
    from kepler.tallies import _dispersion_fit

    m = np.array([[2.0, 4.0, 8.0, 16.0]])
    nu = np.full((1, 4), 5.0)
    phi, psi = _dispersion_fit(1.0 + 0.5 * m, m, nu)           # exactly on a line
    assert phi[0] == pytest.approx(1.0, abs=1e-6) and psi[0] == pytest.approx(0.5, abs=1e-6)
    phi, psi = _dispersion_fit(3.0 - 0.1 * m, m, nu)           # falling: psi stays at 0
    assert psi[0] == 0.0 and phi[0] == pytest.approx(float(np.mean(3.0 - 0.1 * m)))
    phi, psi = _dispersion_fit(0.4 * m - 0.5, m, nu)           # a negative level: phi stays at 0
    # through the origin with weights 1 / D^2: the mean of d / m
    assert phi[0] == 0.0 and psi[0] == pytest.approx(float(np.mean((0.4 * m - 0.5) / m)), abs=1e-6)
