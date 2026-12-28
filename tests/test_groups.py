"""kepler.groups: one law across groups from repeated runs, and which constants they share."""
import math

import numpy as np
import pytest
from scipy import stats

from kepler import (
    GROWTH_LAWS,
    LAWS,
    anchor_point,
    anchored_law,
    compare_sharing,
    compare_sharing_runs,
    fit,
    fit_group_runs,
    fit_groups,
    fit_runs,
    group_heldout_statistic,
    group_parts,
    heldout_test,
    intervals,
    predict,
    sharing_verdict,
    stack_order,
    summarise,
)
from kepler.joint import Sharing, SharingEntry
from kepler.laws import Law

FIT_AT = np.array([8.0, 10, 12, 16, 20, 24, 32])
NEW_AT = np.array([40.0, 64, 128])
AMPS = {"one": 27.0, "two": 20.0, "three": 35.0}


def _power(rng, at, runs, spread=0.2, exponents=None, amps=AMPS):
    out = {}
    for i, (g, a) in enumerate(amps.items()):
        b = 0.35 if exponents is None else exponents[i]
        x = np.repeat(at, runs)
        out[g] = summarise(x, a * x ** b * np.exp(spread * rng.standard_normal(len(x))), space="log")
    return out


def test_the_joint_fit_has_the_runs_errors_and_one_groups_law_is_a_fit():
    rng = np.random.default_rng(1)
    runs = _power(rng, FIT_AT, 5)
    f = fit_group_runs("power", runs, shared=("b",))
    assert f.groups == ("one", "two", "three") and f.shared == ("b",)
    assert f.param_names == ("a[one]", "a[two]", "a[three]", "b")
    dof = sum(r.dof for r in runs.values())
    pooled = sum(float(np.sum(r.within)) for r in runs.values()) / dof
    assert f.error_dof == dof == 84 and f.noise_variance == pytest.approx(pooled)
    # the constants and their errors are fit_groups' with the pooled error on every row
    x = np.concatenate([r.x for r in runs.values()])
    y = np.concatenate([r.y for r in runs.values()])
    labels = [g for g, r in runs.items() for _ in range(r.settings)]
    sigma = np.concatenate([np.sqrt(pooled / r.counts) * r.y for r in runs.values()])
    plain = fit_groups("power", x, y, labels, shared=("b",), sigma=sigma, space="log", absolute_sigma=True)
    assert f.params == pytest.approx(plain.params) and f.stderr == pytest.approx(plain.stderr, rel=1e-6)
    assert f.bic == pytest.approx(plain.bic)
    # a shared exponent draws on every group's runs
    alone = fit_runs("power", runs["two"])
    assert f.error("b") < 0.75 * alone.error("b") and abs(f.value("b") - 0.35) < 4 * f.error("b")
    two = f.fit_for("two")
    assert two.error_dof == dof and two.params == pytest.approx((f.value("a", "two"), f.value("b")))
    low, high = intervals(two)["b"]
    q = stats.t.ppf(0.975, dof)
    assert (low, high) == pytest.approx((f.value("b") - q * f.error("b"), f.value("b") + q * f.error("b")))
    value, lo, hi = predict(two, 64.0)
    assert lo < value < hi


def test_the_pooled_tie_test_is_the_textbook_extra_sum_of_squares():
    """Two groups, a straight line each, on the linear scale: tying the slopes is a linear
    hypothesis, and its F is the rise in the residual sum of squares over the pure error."""
    rng = np.random.default_rng(2)
    x = np.repeat([1.0, 2, 3, 4, 5, 6], 4)
    runs = {"p": summarise(x, 2.0 * x + 1.0 + 0.5 * rng.standard_normal(len(x))),
            "q": summarise(x, 2.3 * x + 4.0 + 0.5 * rng.standard_normal(len(x)))}
    result = compare_sharing_runs("linear", runs)
    entry = result.entry(("a",))
    # by hand, on the settings' means with their counts as weights
    means = {g: r.centre for g, r in runs.items()}
    design_free = np.zeros((12, 4))
    design_free[:6, 0], design_free[:6, 1] = runs["p"].x, 1.0
    design_free[6:, 2], design_free[6:, 3] = runs["q"].x, 1.0
    design_tied = np.column_stack([np.concatenate([runs["p"].x, runs["q"].x]), design_free[:, 1], design_free[:, 3]])
    target = np.concatenate([means["p"], means["q"]])
    rss = lambda d: 4.0 * float(np.sum((target - d @ np.linalg.lstsq(d, target, rcond=None)[0]) ** 2))  # noqa: E731
    pure = sum(float(np.sum(r.within)) for r in runs.values()) / 36.0
    f_stat = (rss(design_tied) - rss(design_free)) / pure
    assert entry.lr_stat == pytest.approx(f_stat, rel=1e-6) and entry.lr_dof == 1
    assert entry.p_value == pytest.approx(float(stats.f.sf(f_stat, 1, 36)), rel=1e-6)
    assert result.entry(()).p_value == 1.0


def test_few_runs_taken_as_exact_split_groups_that_share_an_exponent():
    """Three runs per setting, an exponent the groups share: with each setting's own error
    taken as exact the tie is rejected at the 5% level far too often; from the runs, about 5%
    of the time."""
    rng = np.random.default_rng(3)
    exact = pooled = 0
    trials = 150
    for _ in range(trials):
        runs = _power(rng, FIT_AT, 3, spread=0.35)
        pooled += compare_sharing_runs("power", runs, patterns=[("b",)]).entry(("b",)).p_value < 0.05
        x = np.concatenate([r.x for r in runs.values()])
        y = np.concatenate([r.y for r in runs.values()])
        labels = [g for g, r in runs.items() for _ in range(r.settings)]
        own = np.concatenate([np.sqrt(r.within / (r.counts - 1) / r.counts) * r.y for r in runs.values()])
        exact += compare_sharing("power", x, y, labels, patterns=[("b",)], sigma=own, space="log",
                                 absolute_sigma=True).entry(("b",)).p_value < 0.05
    assert exact / trials > 0.3
    assert pooled / trials <= 0.11


def test_varying_scatter_keeps_the_tests_honest_where_one_variance_does_not():
    """A sinking signal read with constant absolute noise, the groups sinking to different
    depths: the held-out test with one pooled variance fails a true law nearly always, and
    with a variance that follows the mean about as often as it should."""
    rng = np.random.default_rng(4)
    amps = {"one": 100.0, "two": 70.0, "three": 140.0}

    def draw(at, runs):
        out = {}
        for g, a in amps.items():
            x = np.repeat(at, runs)
            out[g] = summarise(x, a * np.exp(-0.05 * x) + 1.2 * rng.standard_normal(len(x)), space="log")
        return out

    pooled = varying = tie = 0
    trials = 80
    for _ in range(trials):
        runs, new = draw(FIT_AT, 4), draw(np.array([40.0, 48, 56]), 4)
        pooled += heldout_test(fit_group_runs("exponential", runs, shared=("b",)), new).p < 0.05
        f = fit_group_runs("exponential", runs, shared=("b",), scatter="varying")
        varying += heldout_test(f, new, simulations=1000).p < 0.05
        tie += compare_sharing_runs("exponential", runs, patterns=[("b",)], scatter="varying",
                                    simulations=1000).entry(("b",)).p_value < 0.05
    assert pooled / trials > 0.8
    assert varying / trials <= 0.15 and tie / trials <= 0.15
    design = f.dispersion_design
    assert design["scatter"] == "varying" and design["terms"][-1] == "power"
    assert design["terms"][:3] == ["level[0]", "level[1]", "level[2]"]
    assert design["beta"][-1] == pytest.approx(-2.0, abs=1.0)  # absolute noise, in log space


def test_a_true_law_of_every_group_is_not_ruled_out_by_one_that_contains_it():
    """Three straight lines with the same error everywhere, in log space. Scored at the reported
    constants, weighted by the numbers of runs, the line was 10 BIC points behind c + a x^b in a
    third of such cases (benchmark/scoring.py). The reported constants and the tests of ties stay."""
    rng = np.random.default_rng(9)
    x = np.repeat([2.0, 3, 4, 6, 9, 13, 18, 26, 37, 50], [60, 60] + [5] * 8)
    was = now = 0
    for _ in range(25):
        runs = {g: summarise(x, f * (3.0 * x + 2.0) + 0.8 * rng.standard_normal(len(x)), space="log")
                for g, f in (("one", 1.0), ("two", 1.5), ("three", 2.0))}
        line, richer = (fit_group_runs(law, runs, scatter="varying") for law in ("linear", "shifted_power"))
        now += line.bic - richer.bic >= 10
        reported = []
        for f in (line, richer):
            assert f.params == fit_group_runs(f.law, runs).params
            d = f.dispersion_design
            beta, z = np.array(d["beta"]), np.array(d["z"]) - d["zbar"]
            v = np.exp(beta[:-1][np.array(d["group"])] + beta[-1] * z)
            away = np.concatenate([r.centre - np.log(predict(f.fit_for(g), r.x)[0]) for g, r in runs.items()])
            total = float(np.sum(np.array(d["counts"]) * away ** 2 / v))
            assert f.rss <= total * (1 + 1e-9) and len(d["best"]) == len(f.params)
            reported.append(total + len(f.params) * math.log(30))
        was += reported[0] - reported[1] >= 10
    assert now == 0 and was >= 4


def test_the_errors_are_the_same_in_every_unit_of_y():
    rng = np.random.default_rng(10)
    runs, x = {}, np.repeat(FIT_AT, 5)
    ys = {g: a * x ** 0.35 * np.exp(0.1 * rng.standard_normal(len(x))) for g, a in AMPS.items()}
    for scatter in ("pooled", "varying"):
        relative = []
        for unit in (1.0, 1e-9, 1e9):
            runs = {g: summarise(x, y * unit, space="log") for g, y in ys.items()}
            f = fit_group_runs("power", runs, shared=("b",), scatter=scatter)
            relative.append(np.array(f.stderr) / np.abs(f.params))
        assert relative[1] == pytest.approx(relative[0], rel=0.01)
        assert relative[2] == pytest.approx(relative[0], rel=0.01)


def test_the_heldout_test_from_recorded_numbers_is_the_same_test():
    rng = np.random.default_rng(5)
    runs, new = _power(rng, FIT_AT, 5), _power(rng, NEW_AT, 5)
    for scatter in ("pooled", "varying"):
        f = fit_group_runs("power", runs, shared=("b",), scatter=scatter)
        direct = heldout_test(f, new)
        assert direct.m == 9 and 0 < direct.p <= 1
        assert direct.reference == ("F(9, 84)" if scatter == "pooled" else "simulated (4000)")
        centre, parts = group_parts(f, new)
        assert parts.shape == (21, 9)
        again = group_heldout_statistic(centre, parts, new, f.dispersion_design)
        assert again.d2 == pytest.approx(direct.d2) and again.p == pytest.approx(direct.p)
        # two of the groups came back, one of them with two of its settings
        some = {"three": new["three"], "one": new["one"].subset([True, False, True])}
        order = stack_order(new)
        keep = [order.index(item) for item in stack_order(some, f.groups)]
        assert [order[i][0] for i in keep] == ["one", "one", "three", "three", "three"]
        part = group_heldout_statistic(centre[keep], parts[:, keep], some, f.dispersion_design)
        assert part.m == 5 and part.p == pytest.approx(heldout_test(f, some).p)
        assert part.points[0]["label"] == "one: 40"
    # one value per setting: nothing to make errors from, and the fit is fit_groups' plain one
    single = fit_group_runs("linear", {g: summarise(r.x, r.y) for g, r in runs.items()})
    assert single.success and single.dispersion_design is None and single.error_dof is None


def test_the_verdict_says_only_what_the_tests_support():
    def sharing(rows):
        entries = [SharingEntry(tuple(shared), 6 - 2 * len(shared), bic, None, 0.0, 2 * len(shared), p, True, "")
                   for shared, p, bic in rows]
        return Sharing("power", ("one", "two", "three"), entries, entries[0], 1.0, "")

    names = ("a", "b")
    one = sharing_verdict(sharing([((), 1.0, 30.0), (("a",), 0.0001, 60.0), (("b",), 0.4, 22.0),
                                   (("a", "b"), 0.0, 200.0)]), names)
    assert one.shared == ("b",) and one.differ == ("a",) and one.decided_by == "tests"
    assert "differ in a" in one.note and "not distinguished in b" in one.note
    either = sharing_verdict(sharing([((), 1.0, 30.0), (("a",), 0.2, 24.0), (("b",), 0.4, 22.0),
                                      (("a", "b"), 0.0, 200.0)]), names)
    assert either.shared is None and not either.decided and set(either.candidates) == {("a",), ("b",)}
    assert "do not say in which constant" in either.note
    assert "sharing a (p = 0.2) or sharing b (p = 0.4)" in either.note
    assert "(p = 0 for one law for all of them)" in either.note
    by_bic = sharing_verdict(sharing([((), 1.0, 30.0), (("a",), 0.02, 35.0), (("b",), 0.4, 22.0),
                                      (("a", "b"), 0.0, 200.0)]), names)
    assert by_bic.shared == ("b",) and by_bic.decided_by == "bic"
    alike = sharing_verdict(sharing([((), 1.0, 30.0), (("a",), 0.5, 24.0), (("b",), 0.4, 22.0),
                                     (("a", "b"), 0.3, 16.0)]), names)
    assert alike.shared == ("a", "b") and alike.differ == () and "nothing distinguishes" in alike.note
    apart = sharing_verdict(sharing([((), 1.0, 30.0), (("a",), 0.001, 60.0), (("b",), 0.002, 50.0),
                                     (("a", "b"), 0.0, 200.0)]), names)
    assert apart.shared == () and apart.differ == ("a", "b")
    assert sharing_verdict(sharing([((), 1.0, 30.0), (("b",), 0.03, 22.0)]), names, alpha=0.05).shared == ()


def test_groups_that_do_differ_are_told_apart_and_end_to_end_the_verdict_is_right():
    rng = np.random.default_rng(6)
    runs = _power(rng, FIT_AT, 12, spread=0.1, exponents=(0.2, 0.35, 0.5))
    result = compare_sharing_runs("power", runs)
    assert result.entry(("b",)).p_value < 0.001 and result.entry(("a", "b")).p_value < 0.001
    assert "b" not in (sharing_verdict(result, ("a", "b")).shared or ())
    same = _power(rng, FIT_AT, 12, spread=0.1, amps={"one": 27.0, "two": 27.0, "three": 27.0})
    verdict = sharing_verdict(compare_sharing_runs("power", same), ("a", "b"))
    assert verdict.shared == ("a", "b")


def test_what_it_will_not_take():
    rng = np.random.default_rng(7)
    runs = _power(rng, FIT_AT, 4)
    with pytest.raises(ValueError, match="at least two groups"):
        fit_group_runs("power", {"one": runs["one"]})
    with pytest.raises(ValueError, match="same space"):
        fit_group_runs("power", {"one": runs["one"], "two": summarise(FIT_AT, FIT_AT)})
    x = np.repeat(FIT_AT, 4)
    robust = summarise(x, 20 * x ** 0.35 * np.exp(0.2 * rng.standard_normal(len(x))), space="log", robust=True)
    with pytest.raises(ValueError, match="plain means"):
        fit_group_runs("power", {"one": runs["one"], "two": robust})
    with pytest.raises(ValueError, match="scatter must be"):
        fit_group_runs("power", runs, scatter="wild")
    with pytest.raises(ValueError, match="unknown group"):
        heldout_test(fit_group_runs("power", runs), {"four": runs["one"]})
    # one value per setting: the comparison is kepler.compare_sharing's
    single = {g: summarise(r.x, r.y, space="log") for g, r in runs.items()}
    plain = compare_sharing_runs("power", single)
    assert plain.best is not None and math.isfinite(plain.best.bic)


# --- the level compared inside the data (anchor) ---------------------------------------------

def test_an_anchored_law_is_the_same_law_with_its_level_at_the_anchor():
    import sympy

    x = sympy.Symbol("x")
    for name, law in LAWS.items():
        about, how = anchored_law(name, 16.0)
        if how is None:  # several variables, or no constant that scales or shifts the law
            assert about is law and name not in GROWTH_LAWS
            continue
        assert law.variables == ("x",) and how["x"] == 16.0 and how["constant"] in law.params, name
        expr, symbols = about.parametrized()
        values = {s: 0.3 + 0.17 * i for i, s in enumerate(symbols)}
        anchor = symbols[law.params.index(how["constant"])]
        # at the anchor the law's value is the anchored constant, whatever the others are
        assert float(expr.subs(values).subs(x, 16.0)) == pytest.approx(values[anchor]), name
        assert about.name == law.name and about.params == law.params
    power, how = anchored_law("power", 16.0)
    assert how == {"x": 16.0, "constant": "a", "kind": "scale"}
    line, how = anchored_law("linear", 10.0)
    assert how == {"x": 10.0, "constant": "b", "kind": "offset"}
    start = power.initial(np.array([8.0, 16, 32]), 27.0 * np.array([8.0, 16, 32]) ** 0.35)
    assert start[0] == pytest.approx(27.0 * 16 ** 0.35, rel=0.05)  # the guess is moved to the anchor too


def test_anchoring_changes_no_fit_and_makes_the_level_well_known():
    rng = np.random.default_rng(8)
    runs, new = _power(rng, FIT_AT, 5, spread=0.35), _power(rng, NEW_AT, 5, spread=0.35)
    assert anchor_point(runs) == 16.0  # the setting nearest the middle, on the log scale
    plain = fit_group_runs("power", runs, shared=("b",), scatter="varying")
    about = fit_group_runs("power", runs, shared=("b",), scatter="varying", anchor="centre")
    assert about.dispersion_design["anchor"] == {"x": 16.0, "constant": "a", "kind": "scale"}
    assert plain.dispersion_design["anchor"] is None
    assert about.value("b") == pytest.approx(plain.value("b"), rel=1e-6)
    assert about.bic == pytest.approx(plain.bic, rel=1e-6)
    for g in runs:  # the constant is the law's value at 16, and far better known than at x = 1
        assert about.value("a", g) == pytest.approx(plain.value("a", g) * 16.0 ** plain.value("b"), rel=1e-5)
        assert about.error("a", g) / about.value("a", g) < 0.5 * plain.error("a", g) / plain.value("a", g)
    centre_plain, _ = group_parts(plain, new)
    centre_about, _ = group_parts(about, new)
    assert centre_about == pytest.approx(centre_plain, rel=1e-6)
    assert heldout_test(about, new).d2 == pytest.approx(heldout_test(plain, new).d2, rel=1e-4)
    assert fit_group_runs("power", runs, anchor=12.0).dispersion_design["anchor"]["x"] == 12.0
    with pytest.raises(ValueError, match="anchor is None"):
        fit_group_runs("power", runs, anchor="middle")


def test_anchored_the_verdict_can_say_which_constant_differs():
    """One exponent, an amplitude for each group: at x = 1 the data cannot tell that from one
    amplitude and an exponent for each, and the verdict names neither; at the middle of the
    data the groups' levels plainly differ, and it says so."""
    rng = np.random.default_rng(9)
    runs = _power(rng, FIT_AT, 10, spread=0.35)
    names = ("a", "b")
    at_one = compare_sharing_runs("power", runs, scatter="varying", anchor=None)
    assert sharing_verdict(at_one, names).shared is None
    at_middle = compare_sharing_runs("power", runs, scatter="varying")
    assert at_middle.best.fit.dispersion_design["anchor"] == {"x": 16.0, "constant": "a", "kind": "unit"}
    verdict = sharing_verdict(at_middle, names, labels={"a": "the level at x = 16 (a)"})
    assert verdict.shared == ("b",) and verdict.differ == ("a",) and verdict.decided_by == "tests"
    assert "differ in the level at x = 16 (a) and are not distinguished in b" in verdict.note
    # the tie on the exponent is the same question either way
    assert at_middle.entry(("b",)).lr_stat == pytest.approx(at_one.entry(("b",)).lr_stat, rel=1e-4)
    assert at_middle.entry(("a",)).p_value < 0.001 < at_one.entry(("a",)).p_value



def _two(curve, x, runs, noise, key, space="log"):
    rng, xs = np.random.default_rng(key), np.repeat(np.asarray(x, dtype=float), runs)
    return {g: summarise(xs, curve(g, xs) * np.exp(noise * rng.standard_normal(len(xs))) if space == "log" else
                         curve(g, xs) + noise * rng.standard_normal(len(xs)), space) for g in ("A", "B")}


def test_anchoring_a_law_that_is_anchored_changes_nothing():
    """research-loop writes the law about the middle and then compares: a logarithm was counted from
    there a second time, and two groups level at 32 were said to differ at 32."""
    for name in LAWS:
        about, how = anchored_law(name, 16.0)
        if how is None or how["kind"] == "unit":
            continue
        again, _ = anchored_law(about, 16.0, level=False)
        x, symbols = np.array([8.0, 16.0, 64.0]), about.parametrized()[1]
        values = [0.3 + 0.17 * i for i in range(len(symbols))]
        one, two = (law.initial(x, 3.0 + 0.1 * x) for law in (about, again))
        assert two == pytest.approx(one, rel=1e-9), name
        f, g = (fit(law, x, 3.0 + 0.1 * x, p0=values).formula for law in (about, again))
        assert f == g, name
    level = 0
    for key in range(12):
        runs = _two(lambda g, x: 20 + (3 if g == "A" else 4) * np.log(x / 32), 2.0 ** np.arange(3, 8), 4, 0.3,
                    [21, key], "linear")
        about, _ = anchored_law("logarithmic", 32.0)
        level += sharing_verdict(compare_sharing_runs(about, runs), ("a", "b")).shared == ("b",)
    assert level >= 10


@pytest.mark.parametrize("rate", [0.05, 0.3, -0.4])
def test_exponentials_over_calendar_years_are_compared(rate):
    """a*exp(b*x)*exp(-2005*b) leaves the range of a double from |b| of about 0.18."""
    runs = _two(lambda g, x: (50 if g == "A" else 80) * np.exp(rate * (x - 2005)), np.arange(1990, 2021, 5), 4, 0.03, 22)
    about, how = anchored_law("exponential", 2005.0)
    assert how["x"] == 2005.0
    verdict = sharing_verdict(compare_sharing_runs(about, runs), ("a", "b"))
    assert verdict.differ == ("a",) and verdict.shared == ("b",)
    one = fit(about, runs["A"].x, runs["A"].y, space="log")
    assert one.value("a") == pytest.approx(50, abs=5 * one.error("a")) and one.error("a") < 5


def test_one_run_a_setting_is_asked_what_was_asked():
    x = np.geomspace(8.0, 135.0, 8)
    rng = np.random.default_rng(23)
    runs = {g: summarise(x, 2.0 * x ** b * np.exp(0.02 * rng.standard_normal(8)), "log") for g, b in (("A", 0.5), ("B", 0.8))}
    at_one = compare_sharing_runs("power", runs, anchor=None)
    assert at_one.anchor is None and at_one.entry(("a",)).p_value > 0.01  # both are 2 where x is 1
    inside = compare_sharing_runs("power", runs)
    assert inside.entry(("a",)).p_value < 1e-6 and inside.anchor["constant"] == "a"
    assert inside.to_dict()["anchor"] == inside.anchor and "x/(" in inside.best.fit.to_dict()["formula"]


def test_a_law_of_ones_own_is_written_about_the_middle_and_not_changed():
    own = Law("own", "x**b*(a + x)", ("a", "b"), "", lambda x, y: [5.0, 0.4])
    runs = _two(lambda g, x: x ** 0.5 * ((3 if g == "A" else 9) + x), [1, 2, 4, 8, 16, 32], 4, 0.01, 24)
    best = compare_sharing_runs(own, runs).best
    assert best.shared == ("b",) and best.fit.value("b") == pytest.approx(0.5, abs=0.01)


def test_an_anchored_law_has_all_the_starts_turned():
    """A curve that leaves its level, compared at the middle of the data."""
    sound = 0
    for key in range(6):
        runs = _two(lambda g, x: 10 + (20 if g == "A" else 30) * np.exp((x - 100) / 30), np.linspace(0, 100, 12), 3,
                    0.02, [25, key])
        sound += not compare_sharing_runs("relaxation", runs, anchor="centre").entry(()).fit.ill_conditioned
    assert sound == 6


def test_an_amplitude_too_small_to_be_held_is_not_known_exactly():
    runs = _two(lambda g, x: 50 * np.exp(0.3 * (x - 2005)), np.arange(1990, 2021, 5), 4, 0.03, 26)
    f = fit_group_runs("exponential", runs, shared=("b",))
    assert f.ill_conditioned and f.error("a", "A") == math.inf


def test_a_group_s_amplitude_is_known_as_well_in_every_unit():
    held = {1.0: 0, 1e9: 0}
    for key in range(120):
        rng, x = np.random.default_rng([27, key]), np.repeat([8.0, 12, 18, 27, 40], 4)
        y = {g: 3.0 * x ** 0.6 + 1.6 * rng.standard_normal(20) for g in "AB"}
        for unit in held:
            f = fit_group_runs("power", {g: summarise(x * unit, v) for g, v in y.items()}, shared=("b",))
            low, high = intervals(f.fit_for("A"))["a"]
            held[unit] += low <= 3.0 * unit ** -0.6 <= high
    assert min(held.values()) >= 108
