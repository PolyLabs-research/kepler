"""
When the runs do not scatter alike: is a true law ruled out by one that contains it?

    python benchmark/scoring.py --salt 71 --replicates 200 --out benchmark/results/scoring-look

With varying scatter (kepler.runs, varying=True; kepler.groups, scatter="varying"; every fit to
medians) a law's score is the sum of squares about it by each setting's own variance. Two places
to take it, for the same fits:

    reported    at the constants that are reported, weighted by the numbers of runs, as it was
                until December 2026
    best        at the constants that make it least, as it is now

The true law is fitted, and beside it one with a constant more (with groups, one more for each) that
contains it. At its best the richer law comes out ahead only by what a spare constant buys, about
chi-square on one degree of freedom, so it should hardly ever be 10 BIC points ahead, which is what
research-loop takes for a decision. Nor should a wrong law with as many constants: if the variances
were known, ten points would be a likelihood 150 times as large. And that wrong law should itself be
ten points behind as often as the runs can show it. The constants reported, their errors, the
held-out test and lack of fit are the same either way (benchmark/scatter.py and medians.py are
about those).

The situations, at 7 settings from 8 to 32 or 10 from 2 to 50. The scatter a power of the mean:

    line, absolute      3 x + 2 with normal noise of 0.8, fitted in log space, 2 to 50: a share of
                        the signal nineteen times as large at one end as at the other
    exponential, absolute    100 e^(-0.05 x) with noise of 1.2, in log space
    power, shot         2 x^1.5 with variance equal to the mean (counting), in log space
    line, 15%           2.5 x + 10 with 15% scatter, on the linear scale, 2 to 50
    line, 30%           the same with 30%
    constant            20 with 20% scatter, in log space, 8 to 32, against a straight line
    whole numbers       1.5 x + 3 with noise of 0.6, rounded, in log space, 2 to 50: some
                        settings' runs are all alike
    power, relative     27 x^0.35 with 35% scatter, in log space: the control, all alike

and not a power of the mean, which the fitted power then misdescribes:

    one loud setting    the power law with 5% scatter, and 50% at x = 12
    loud, linear        2 x + 5 with noise of 0.8, and of 8 at x = 13, on the linear scale, 2 to 50
    least in the middle    5 x^0.8, 2 to 50, with 5% scatter at 10 and 45% at the ends

Each with its runs shared out in four ways: 3 at every setting, 5 at every setting, and 5 with 60
at the two noisiest settings or at the two quietest (where the scatter is no power of the mean, at
the two ends or at the two in the middle; where all settings are alike, at the two lowest or the two
highest). Then, in three ways each:

    medians             "line, absolute" summarised by medians: 12 runs a setting, or 12 with 60
                        at the two noisiest or the two quietest
    groups              three lines of their own, 3 x + 2, 4.5 x + 3 and 6 x + 4, fitted at once
                        with the noise of "line, absolute", nothing shared

What the change costs, where the law with the constant more is the true one, and is to be found ten
points ahead of the straight line:

    bent, 15%           10 + 6 x^0.6 with 15% scatter, on the linear scale, 2 to 50
    bent, 30%           the same with 30%

And a true law that is refused now and again, before as well as after, because its terms cancel (a
law is refused when a term is ten times the signal, as in any imitation of a logarithm by a power):

    near a logarithm    200 - 100 x^0.15 with 15% scatter, on the linear scale, 2 to 50

Draws are seeded by (salt, situation, plan, replicate).
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from kepler import fit_group_runs, fit_runs, summarise
from kepler.fitting import information, predict_covariance
from kepler.runs import NOT_SOUND

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calibration import _commit  # noqa: E402

NARROW = np.array([8, 10, 12, 16, 20, 24, 32], dtype=float)
WIDE = np.array([2, 3, 4, 6, 9, 13, 18, 26, 37, 50], dtype=float)
WAYS = ("reported", "best")
PLANS = ("3 each", "5 each", "60 at the noisy end", "60 at the quiet end")
MARGIN = 10.0  # BIC points that research-loop takes for a decision


def _normal(sd):
    return lambda m, x, rng: m + sd(m, x) * rng.standard_normal(len(m))


def _spread(sd):
    return lambda m, x, rng: m * np.exp(sd(m, x) * rng.standard_normal(len(m)))


LINE = {"law": "linear", "richer": "shifted_power", "wrong": "power"}
POWER = {"law": "power", "richer": "shifted_power", "wrong": "linear"}
SITUATIONS = {
    "line, absolute": {**LINE, "space": "log", "x": WIDE, "mean": lambda x: 3.0 * x + 2.0, "noisy": "low",
                       "draw": _normal(lambda m, x: 0.8)},
    "exponential, absolute": {
        "law": "exponential", "richer": "relaxation", "wrong": "linear", "space": "log", "x": NARROW,
        "mean": lambda x: 100.0 * np.exp(-0.05 * x), "noisy": "high", "draw": _normal(lambda m, x: 1.2)},
    "power, shot": {**POWER, "space": "log", "x": NARROW, "mean": lambda x: 2.0 * x ** 1.5, "noisy": "low",
                    "draw": _normal(lambda m, x: np.sqrt(m))},
    "line, 15%": {**LINE, "space": "linear", "x": WIDE, "mean": lambda x: 2.5 * x + 10.0, "noisy": "high",
                  "draw": _normal(lambda m, x: 0.15 * m)},
    "line, 30%": {**LINE, "space": "linear", "x": WIDE, "mean": lambda x: 2.5 * x + 10.0, "noisy": "high",
                  "draw": _normal(lambda m, x: 0.3 * m)},
    "constant": {"law": "constant", "richer": "linear", "wrong": None, "space": "log", "x": NARROW,
                 "mean": lambda x: np.full(len(x), 20.0), "noisy": "low", "draw": _spread(lambda m, x: 0.2)},
    "whole numbers": {**LINE, "space": "log", "x": WIDE, "mean": lambda x: 1.5 * x + 3.0, "noisy": "low",
                      "draw": lambda m, x, rng: np.maximum(np.round(m + 0.6 * rng.standard_normal(len(m))), 1.0)},
    "power, relative": {**POWER, "space": "log", "x": NARROW, "mean": lambda x: 27.0 * x ** 0.35, "noisy": "low",
                        "draw": _spread(lambda m, x: 0.35)},
    "one loud setting": {**POWER, "space": "log", "x": NARROW, "mean": lambda x: 27.0 * x ** 0.35, "noisy": "ends",
                         "draw": _spread(lambda m, x: np.where(x == 12.0, 0.5, 0.05))},
    "loud, linear": {**LINE, "space": "linear", "x": WIDE, "mean": lambda x: 2.0 * x + 5.0, "noisy": "ends",
                     "draw": _normal(lambda m, x: np.where(x == 13.0, 8.0, 0.8))},
    "least in the middle": {
        **POWER, "space": "log", "x": WIDE, "mean": lambda x: 5.0 * x ** 0.8, "noisy": "ends",
        "draw": _spread(lambda m, x: 0.05 + 0.4 * (np.log(x / 10.0) / math.log(5.0)) ** 2)},
    "medians": {**LINE, "space": "log", "x": WIDE, "mean": lambda x: 3.0 * x + 2.0, "noisy": "low",
                "draw": _normal(lambda m, x: 0.8), "summary": "median"},
    "groups": {**LINE, "space": "log", "x": WIDE, "mean": lambda x: 3.0 * x + 2.0, "noisy": "low",
               "draw": _normal(lambda m, x: 0.8), "groups": {"first": 1.0, "second": 1.5, "third": 2.0}},
    "bent, 15%": {**LINE, "wrong": None, "space": "linear", "x": WIDE, "mean": lambda x: 10.0 + 6.0 * x ** 0.6,
                  "noisy": "high", "draw": _normal(lambda m, x: 0.15 * m), "asks": "richer"},
    "bent, 30%": {**LINE, "wrong": None, "space": "linear", "x": WIDE, "mean": lambda x: 10.0 + 6.0 * x ** 0.6,
                  "noisy": "high", "draw": _normal(lambda m, x: 0.3 * m), "asks": "richer"},
    "near a logarithm": {"law": "shifted_power", "richer": None, "wrong": None, "space": "linear", "x": WIDE,
                         "mean": lambda x: 200.0 - 100.0 * x ** 0.15, "noisy": "low",
                         "draw": _normal(lambda m, x: 0.15 * m), "asks": "refused"},
}


def plans(s: dict) -> tuple:
    return PLANS[1:] if s.get("summary") or s.get("groups") else PLANS


def shares(plan: str, s: dict) -> np.ndarray:
    """Runs at each setting."""
    n = len(s["x"])
    out = np.full(n, 3 if plan == "3 each" else 12 if s.get("summary") else 5)
    if plan.startswith("60"):
        noisy = plan == "60 at the noisy end"
        if s["noisy"] == "ends":
            at = [0, n - 1] if noisy else [n // 2 - 1, n // 2]
        else:
            at = [0, 1] if (s["noisy"] == "low") == noisy else [n - 2, n - 1]
        out[at] = 60
    return out


def as_reported(fit, runs) -> tuple:
    """(BIC, flagged) of a fit scored at its reported constants, as until December 2026."""
    design = fit.dispersion_design
    if design["kind"] == "groups":
        beta, z, index = np.array(design["beta"]), np.array(design["z"] or 0.0), np.array(design["group"])
        power = beta[-1] if design["terms"][-1] == "power" else 0.0
        levels = beta[:-1] if design["terms"][-1] == "power" else beta
        v = np.exp((levels[index] if len(levels) > 1 else levels[0]) + power * (z - design["zbar"]))
        law = np.concatenate([predict_covariance(fit.fit_for(g), r.x)[0] for g, r in runs.items()])
        centre = np.concatenate([r.centre for r in runs.values()])
        k = fit.n_constants
    else:
        v = np.exp(design["a"] + design["b"] * (np.array(design["z"]) - design["zbar"]))
        law, centre, k = predict_covariance(fit, runs.x)[0], runs.centre, fit.n_fitted
    rss = float(np.sum(np.array(design["counts"]) * (centre - law) ** 2 / v))
    return information(rss, fit.n_obs, k)[0], fit.ill_conditioned and NOT_SOUND not in fit.message


def cell(name: str, plan: str, replicates: int, salt: int) -> dict:
    s = SITUATIONS[name]
    x = np.repeat(s["x"], shares(plan, s))
    told = {w: {"n": 0, "ruled_out": 0, "by_wrong": 0, "wrong_out": 0} for w in WAYS}
    refused = newly = skipped = 0
    for replicate in range(replicates):
        rng = np.random.default_rng([salt, list(SITUATIONS).index(name), PLANS.index(plan), replicate])
        mean = s["mean"](x)
        y = {g: s["draw"](f * mean, x, rng) for g, f in (s.get("groups") or {"": 1.0}).items()}
        if s["space"] == "log" and any(np.any(v <= 0) for v in y.values()):
            skipped += 1  # the log scale would not have been chosen
            continue
        runs = {g: summarise(x, v, space=s["space"], summary=s.get("summary", "mean")) for g, v in y.items()}
        if s.get("groups"):
            fits = {k: fit_group_runs(s[k], runs, scatter="varying") for k in ("law", "richer", "wrong") if s[k]}
        else:
            runs = runs[""]
            fits = {k: fit_runs(s[k], runs, varying=True) for k in ("law", "richer", "wrong") if s[k]}
        fits = {k: f for k, f in fits.items() if f.success and f.dispersion_design}
        if "law" not in fits:
            continue
        scores = {"reported": {k: as_reported(f, runs) for k, f in fits.items()},
                  "best": {k: (f.bic, f.ill_conditioned) for k, f in fits.items()}}
        refused += bool(scores["reported"]["law"][1])
        newly += bool(scores["best"]["law"][1] and not scores["reported"]["law"][1])
        for way, score in scores.items():
            ahead = {k: score["law"][0] - bic for k, (bic, ill) in score.items() if math.isfinite(bic) and not ill}
            c = told[way]
            c["n"] += 1
            c["ruled_out"] += ahead.get("richer", -math.inf) >= MARGIN
            c["by_wrong"] += ahead.get("wrong", -math.inf) >= MARGIN
            c["wrong_out"] += ahead.get("wrong", math.inf) <= -MARGIN
    n = max(told["best"]["n"], 1)
    share = lambda c, k, asked: c[k] / n if asked else None  # noqa: E731
    return {"situation": name, "plan": plan, "follows": s["noisy"] != "ends", "asks": s.get("asks", "law"),
            "skipped": skipped, "questions": told["best"]["n"], "refused": refused / n, "newly_refused": newly / n,
            **{way: {"ruled_out": share(c, "ruled_out", s["richer"]), "by_wrong": share(c, "by_wrong", s["wrong"]),
                     "wrong_out": share(c, "wrong_out", s["wrong"])} for way, c in told.items()}}


def judge(result: dict, marks: dict) -> dict:
    asked = [c for c in result["cells"] if c["asks"] == "law"]
    cells, others = [c for c in asked if c["follows"]], [c for c in asked if not c["follows"]]
    best = lambda key: [c["best"][key] for c in cells if c["best"][key] is not None]  # noqa: E731
    fault = lambda name: float(np.mean([c["reported"]["ruled_out"] for c in cells if c["situation"] == name  # noqa: E731
                                        and c["plan"] != "60 at the quiet end"]))
    one = lambda name, plan, key: next(c["best"][key] for c in result["cells"]  # noqa: E731
                                       if (c["situation"], c["plan"]) == (name, plan))
    checks = {
        "ruled_out_cell_max": (max(best("ruled_out")), "<="),
        "ruled_out_mean": (float(np.mean(best("ruled_out"))), "<="),
        "by_wrong_cell_max": (max(best("by_wrong")), "<="),
        "by_wrong_mean": (float(np.mean(best("by_wrong"))), "<="),
        "wrong_out_mean": (float(np.mean(best("wrong_out"))), ">="),
        "wrong_out_line_15": (one("line, 15%", "5 each", "wrong_out"), ">="),
        "bent_15_found": (one("bent, 15%", "5 each", "ruled_out"), ">="),
        "reported_line_min": (fault("line, absolute"), ">="),
        "reported_medians_min": (fault("medians"), ">="),
        "reported_groups_min": (fault("groups"), ">="),
        "others_ruled_out_more": (max(c["best"]["ruled_out"] - c["reported"]["ruled_out"] for c in others), "<="),
        "newly_refused_max": (max(c["newly_refused"] for c in asked), "<="),
    }
    out = {}
    for name, (value, op) in checks.items():
        mark = marks[name]
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(value <= mark if op == "<=" else value >= mark)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


def render(result: dict) -> str:
    lines = [f"# Where a law is scored: salt {result['salt']}, {result['replicates']} questions per cell", ""]
    if result.get("judged"):
        j = result["judged"]
        lines += [f"**{'PASSED' if j['passed'] else 'FAILED'}** against benchmark/marks.toml [scoring].", "",
                  "| Check | Value | Mark | |", "| --- | --- | --- | --- |"]
        for name, c in j["checks"].items():
            lines.append(f"| {name} | {c['value']:.4f} | {c['op']} {c['mark']} | {'pass' if c['passed'] else 'FAIL'} |")
        lines.append("")
    lines += [
        "Scored at the reported constants / at its best: how often the true law is ruled out by one that contains it "
        f"({MARGIN:g} BIC points ahead), how often by a wrong law with as many constants, and how often it rules "
        "that wrong law out. Last, how often the true law is refused as ill-conditioned now and was not before.", "",
        "| Situation | Runs | True law ruled out by one that contains it | by a wrong one | Wrong law ruled out | "
        "Newly refused |", "| --- | --- | --- | --- | --- | --- |"]
    show = lambda v: "-" if v is None else f"{v:.1%}"  # noqa: E731
    for c in [c for c in result["cells"] if c["asks"] == "law"]:
        plan = c["plan"].replace("5 each", "12 each") if c["situation"] == "medians" else c["plan"]
        if not c["follows"]:
            plan = plan.replace("the noisy end", "the two ends").replace("the quiet end", "the middle")
        lines.append(f"| {c['situation']}{'' if c['follows'] else ' (no power of the mean)'} | {plan} | " + " | ".join(
            f"{show(c['reported'][k])} / {show(c['best'][k])}" for k in ("ruled_out", "by_wrong", "wrong_out"))
            + f" | {show(c['newly_refused'])} |")
    bent = [c for c in result["cells"] if c["asks"] == "richer"]
    if bent:
        lines += ["", "Where the law with a constant more is the true one: how often it is found, ten points ahead of the "
                  "straight line.", "", "| Situation | Runs | Found |", "| --- | --- | --- |"]
        lines += [f"| {c['situation']} | {c['plan']} | {show(c['reported']['ruled_out'])} / {show(c['best']['ruled_out'])} |"
                  for c in bent]
    near = [c for c in result["cells"] if c["asks"] == "refused"]
    if near:
        lines += ["", "A true law whose terms nearly cancel: how often it was refused as ill-conditioned already, and how "
                  "often it is now and was not.", "", "| Situation | Runs | Refused before | Newly refused |",
                  "| --- | --- | --- | --- |"]
        lines += [f"| {c['situation']} | {c['plan']} | {show(c['refused'])} | {show(c['newly_refused'])} |" for c in near]
    lines += ["", f"Kepler {result['code']['commit']} (uncommitted changes: {result['code']['dirty']}), "
              f"Python {result['python']}, {result['seconds']:.0f} s.", ""]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--salt", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None, help="some situations, for a try")
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args(argv)
    marks = tomllib.loads((HERE / "marks.toml").read_text())["scoring"] if args.judge else None
    began, cells = time.time(), []
    for name in args.only or SITUATIONS:
        for plan in plans(SITUATIONS[name]):
            cells.append(cell(name, plan, args.replicates, args.salt))
            c = cells[-1]
            print(f"{name}, {plan}: ruled out {c['reported']['ruled_out']} / {c['best']['ruled_out']} "
                  f"({time.time() - began:.0f} s)", file=sys.stderr, flush=True)
    result = {"salt": args.salt, "replicates": args.replicates, "cells": cells, "code": _commit(),
              "python": platform.python_version(), "seconds": time.time() - began}
    if args.judge:
        result["judged"] = judge(result, marks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    args.out.with_suffix(".md").write_text(render(result))
    print(render(result))


if __name__ == "__main__":
    main()
