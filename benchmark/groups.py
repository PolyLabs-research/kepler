"""
Groups: when one law is fitted across several groups from a few runs each, are the tests of
which constants the groups share honest?

    python benchmark/groups.py --salt 51 --replicates 1000 --out benchmark/results/groups-look

Three groups, runs at x = 8 to 32 in each, a known law in every group with constants that are
known to be shared or not. Three ways are scored:

    today     kepler.compare_sharing with each setting's own standard error (the scatter of its
              runs over the root of their number), taken as exact: the likelihood-ratio test
              against the chi-square
    pooled    kepler.compare_sharing_runs: one variance pooled over every setting of every group,
              the tie tested by F on its degrees of freedom
    varying   compare_sharing_runs(..., scatter="varying"): a level of variance for each group
              and a power of the setting's mean, the tie's p by simulation
    anchored  varying, with anchor="centre": the law written about the middle of the settings,
              so that the first constant is the law's value there and not at x = 1 (x = 0).
              The fits are the same; the tie on that constant, and so the verdict, is not.

For each: how often the test of a tie that is true rejects it (it should be the level), which
sharing pattern is chosen, how often the shared constant's 95% interval holds the truth, and,
for the two new ways, the held-out test of the true pattern's fit at new settings in every
group at once. One situation has a tie that is false, for power.

The situations, each at 3, 5 and 10 runs per setting:

    shared exponent     a x^0.35 with a = 27, 20, 35 by group; log-normal scatter of 0.35 in
                        every group; held out at 40, 64, 128. The exponent is shared.
    all shared          the same law, 27 x^0.35, in every group. Both constants are shared.
    groups scatter      the shared exponent, with log-normal scatter of 0.15, 0.35 and 0.6 by
    differently         group.
    scatter follows     a e^(-0.05 x) with a = 100, 70, 140, plus normal noise of 1.2, fitted in
    the mean            log space: the scatter grows as the signal sinks, and the groups sink to
                        different depths; held out at 40, 48, 56. The rate is shared.
    exponent differs    a x^b with b = 0.2, 0.35, 0.5 by group, scatter 0.2. Nothing is shared:
                        the tie on the exponent is false.

The verdict (kepler.sharing_verdict, at the 1% level with a BIC margin of 10) is scored as:

    right        it names the true pattern
    undecided    it says the groups differ and not in which constant, or names nothing
    hidden       it names a pattern that ties a constant which in truth differs (and none that
                 is in truth shared is said to differ): a difference the runs were too few to show
    false        it says the groups differ in a constant they in truth share

Draws are seeded by (salt, situation, runs, replicate).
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

from kepler import (
    compare_sharing,
    compare_sharing_runs,
    heldout_test,
    intervals,
    sharing_verdict,
    summarise,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calibration import _commit  # noqa: E402

FIT_AT = np.array([8, 10, 12, 16, 20, 24, 32], dtype=float)
FAR = np.array([40, 64, 128], dtype=float)
GROUPS = ("one", "two", "three")


def _lognormal(spreads):
    return lambda g, m, rng: m * np.exp(spreads[g] * rng.standard_normal(len(m)))


SITUATIONS = {
    "shared exponent": {
        "law": "power", "a": (27.0, 20.0, 35.0), "b": (0.35, 0.35, 0.35), "truth": ("b",), "held": FAR,
        "mean": lambda x, a, b: a * x ** b, "draw": _lognormal((0.35, 0.35, 0.35))},
    "all shared": {
        "law": "power", "a": (27.0, 27.0, 27.0), "b": (0.35, 0.35, 0.35), "truth": ("a", "b"), "held": FAR,
        "mean": lambda x, a, b: a * x ** b, "draw": _lognormal((0.35, 0.35, 0.35))},
    "groups scatter differently": {
        "law": "power", "a": (27.0, 20.0, 35.0), "b": (0.35, 0.35, 0.35), "truth": ("b",), "held": FAR,
        "mean": lambda x, a, b: a * x ** b, "draw": _lognormal((0.15, 0.35, 0.6))},
    "scatter follows the mean": {
        "law": "exponential", "a": (100.0, 70.0, 140.0), "b": (-0.05, -0.05, -0.05), "truth": ("b",),
        "held": np.array([40.0, 48.0, 56.0]),
        "mean": lambda x, a, b: a * np.exp(b * x),
        "draw": lambda g, m, rng: m + 1.2 * rng.standard_normal(len(m))},
    "exponent differs": {
        "law": "power", "a": (27.0, 20.0, 35.0), "b": (0.2, 0.35, 0.5), "truth": (), "held": FAR,
        "mean": lambda x, a, b: a * x ** b, "draw": _lognormal((0.2, 0.2, 0.2))},
}
RUNS = (3, 5, 10)
METHODS = ("today", "pooled", "varying", "anchored")
TIE = ("b",)  # the tie every situation scores


def _empty() -> dict:
    return {"tested": 0, "reject_1": 0, "reject_5": 0, "chosen": {}, "fitted": 0, "cover": 0,
            "held": 0, "held_reject_1": 0, "held_reject_5": 0, "all_tested": 0, "all_reject_1": 0,
            "verdict": {"right": 0, "undecided": 0, "hidden": 0, "false": 0}}


def grade(verdict, truth: tuple) -> str:
    """One verdict against the constants that are in truth shared."""
    if verdict.shared is None:
        return "undecided"
    if set(verdict.shared) == set(truth):
        return "right"
    return "false" if set(truth) - set(verdict.shared) else "hidden"


def cell(name: str, runs: int, replicates: int, salt: int, methods=METHODS) -> dict:
    situation = SITUATIONS[name]
    counts = {m: _empty() for m in methods}
    skipped = 0
    truth = tuple(situation["truth"])
    for replicate in range(replicates):
        rng = np.random.default_rng([salt, list(SITUATIONS).index(name), runs, replicate])
        seen, new, positive = {}, {}, True
        for g, label in enumerate(GROUPS):
            a, b = situation["a"][g], situation["b"][g]
            x, x_new = np.repeat(FIT_AT, runs), np.repeat(situation["held"], runs)
            y = situation["draw"](g, situation["mean"](x, a, b), rng)
            y_new = situation["draw"](g, situation["mean"](x_new, a, b), rng)
            if np.any(y <= 0) or np.any(y_new <= 0):
                positive = False
                break
            seen[label], new[label] = summarise(x, y, space="log"), summarise(x_new, y_new, space="log")
        if not positive:
            skipped += 1  # a value at or below zero: the log scale would not have been chosen
            continue
        for method in methods:
            c = counts[method]
            try:
                if method == "today":
                    xs = np.concatenate([seen[g].x for g in GROUPS])
                    ys = np.concatenate([seen[g].y for g in GROUPS])
                    labels = [g for g in GROUPS for _ in range(seen[g].settings)]
                    own = np.concatenate([np.sqrt(seen[g].within / (seen[g].counts - 1) / seen[g].counts)
                                          * seen[g].y for g in GROUPS])
                    if np.any(own <= 0):
                        continue
                    sharing = compare_sharing(situation["law"], xs, ys, labels, sigma=own, space="log",
                                              absolute_sigma=True)
                elif method == "anchored":
                    sharing = compare_sharing_runs(situation["law"], seen, scatter="varying", anchor="centre")
                else:
                    sharing = compare_sharing_runs(situation["law"], seen, scatter=method, anchor=None)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            tie = sharing.entry(TIE)
            if tie.p_value is not None and math.isfinite(tie.p_value):
                c["tested"] += 1
                c["reject_1"] += tie.p_value < 0.01
                c["reject_5"] += tie.p_value < 0.05
            both = sharing.entry(("a", "b"))
            if both.p_value is not None and math.isfinite(both.p_value):
                c["all_tested"] += 1
                c["all_reject_1"] += both.p_value < 0.01
            if sharing.best is not None:
                key = "+".join(sharing.best.shared) or "nothing"
                c["chosen"][key] = c["chosen"].get(key, 0) + 1
            c["verdict"][grade(sharing_verdict(sharing, ("a", "b")), truth)] += 1
            if "b" not in truth:
                continue
            fitted = sharing.entry(truth).fit if truth else None
            if fitted is None or not fitted.success:
                continue
            first = fitted.fit_for(GROUPS[0])
            if all(math.isfinite(e) for e in first.stderr):
                low, high = intervals(first)["b"]
                c["fitted"] += 1
                c["cover"] += low <= situation["b"][0] <= high
            if method != "today":
                try:
                    test = heldout_test(fitted, new)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    continue
                if test.p is not None and math.isfinite(test.p):
                    c["held"] += 1
                    c["held_reject_1"] += test.p < 0.01
                    c["held_reject_5"] += test.p < 0.05
    out = {"situation": name, "runs": runs, "replicates": replicates, "skipped": skipped,
           "truth": "+".join(truth) or "nothing"}
    for method, c in counts.items():
        share = lambda k, n: c[k] / c[n] if c[n] else None  # noqa: E731
        asked = sum(c["chosen"].values())
        out[method] = {
            "tie_reject_1": share("reject_1", "tested"), "tie_reject_5": share("reject_5", "tested"),
            "all_reject_1": share("all_reject_1", "all_tested"),
            "chosen": {k: v / asked for k, v in sorted(c["chosen"].items())} if asked else {},
            "verdict": {k: v / max(sum(c["verdict"].values()), 1) for k, v in c["verdict"].items()},
            "coverage": share("cover", "fitted"),
            "held_reject_1": share("held_reject_1", "held"), "held_reject_5": share("held_reject_5", "held"),
            "tested": c["tested"], "held": c["held"]}
    return out


def _f(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render(result: dict) -> str:
    methods = [m for m in METHODS if m in result["cells"][0]]
    held = [m for m in methods if m != "today"]
    lines = [f"# Groups: salt {result['salt']}, {result['replicates']} questions per cell", ""]
    if result.get("judged"):
        j = result["judged"]
        lines += [f"**{'PASSED' if j['passed'] else 'FAILED'}** against benchmark/marks.toml "
                  f"[{result.get('marks', 'groups')}].", "",
                  "| Check | Value | Mark | |", "| --- | --- | --- | --- |"]
        for name, c in j["checks"].items():
            mark = f"{c['mark'][0]} to {c['mark'][1]}" if c["op"] == "in" else f"{c['op']} {c['mark']}"
            lines.append(f"| {name} | {c['value']:.4f} | {mark} | {'pass' if c['passed'] else 'FAIL'} |")
        lines.append("")
    each = " / ".join(methods)
    lines += ["The test that the groups share the exponent (rate), at the 1% level: where they do it "
              "should reject 1% of the time; in \"exponent differs\" they do not, and the more the "
              "better. Then how often the shared constant's 95% interval holds the truth, and the "
              "held-out test of the true pattern's fit over every group's new settings at the 1% "
              f"level. Each cell: {each}" + (f" (held out: {' / '.join(held)})." if held else "."), "",
              "| Situation | Runs | Tie rejected at 1% | Coverage | Held out rejected at 1% |",
              "| --- | --- | --- | --- | --- |"]
    for c in result["cells"]:
        lines.append(
            f"| {c['situation']} | {c['runs']} | " + " / ".join(_f(c[m]["tie_reject_1"]) for m in methods)
            + " | " + " / ".join(_f(c[m]["coverage"]) for m in methods)
            + " | " + (" / ".join(_f(c[m]["held_reject_1"]) for m in held) or "-") + " |")
    lines += ["", "The verdict (right / undecided / hidden / false, as shares of the questions; `false` is "
              "the one that claims a difference which is not there):", "",
              "| Situation | Runs | " + " | ".join(methods) + " |", "| --- | --- |" + " --- |" * len(methods)]
    for c in result["cells"]:
        cells = [" / ".join(f"{c[m]['verdict'][k]:.2f}" for k in ("right", "undecided", "hidden", "false"))
                 for m in methods]
        lines.append(f"| {c['situation']} | {c['runs']} | " + " | ".join(cells) + " |")
    lines += ["", f"Kepler {result['code']['commit']} (uncommitted changes: {result['code']['dirty']}), "
              f"Python {result['python']}, {result['seconds']:.0f} s.", ""]
    return "\n".join(lines)


def judge(result: dict, marks: dict) -> dict:
    """The registered run against benchmark/marks.toml [groups]."""
    cells = result["cells"]
    shared = [c for c in cells if c["situation"] != "exponent differs"]
    plain = [c for c in shared if c["situation"] in ("shared exponent", "all shared")]
    sinking = [c for c in shared if c["situation"] == "scatter follows the mean"]
    differs = [c for c in cells if c["situation"] == "exponent differs"]
    col = lambda rows, method, key: [c[method][key] for c in rows]  # noqa: E731
    mean = lambda values: float(np.mean(values))  # noqa: E731
    power = {c["runs"]: (c["pooled"]["tie_reject_1"], c["varying"]["tie_reject_1"]) for c in differs}
    checks = {
        "varying_tie_reject_1_cell_max": (max(col(shared, "varying", "tie_reject_1")), "<=",
                                          marks["varying_tie_reject_1_cell_max"]),
        "varying_tie_reject_1_mean": (mean(col(shared, "varying", "tie_reject_1")), "in",
                                      [marks["varying_tie_reject_1_mean_low"],
                                       marks["varying_tie_reject_1_mean_high"]]),
        "varying_tie_reject_5_cell_max": (max(col(shared, "varying", "tie_reject_5")), "<=",
                                          marks["varying_tie_reject_5_cell_max"]),
        "varying_coverage_min": (min(col(shared, "varying", "coverage")), ">=", marks["varying_coverage_min"]),
        "varying_held_reject_1_cell_max": (max(col(shared, "varying", "held_reject_1")), "<=",
                                           marks["varying_held_reject_1_cell_max"]),
        "varying_held_reject_1_mean": (mean(col(shared, "varying", "held_reject_1")), "in",
                                       [marks["varying_held_reject_1_mean_low"],
                                        marks["varying_held_reject_1_mean_high"]]),
        "varying_false_verdict_cell_max": (max(c["varying"]["verdict"]["false"] for c in shared), "<=",
                                           marks["varying_false_verdict_cell_max"]),
        "pooled_plain_tie_reject_1_cell_max": (max(col(plain, "pooled", "tie_reject_1")), "<=",
                                               marks["pooled_plain_tie_reject_1_cell_max"]),
        "pooled_plain_held_reject_1_cell_max": (max(col(plain, "pooled", "held_reject_1")), "<=",
                                                marks["pooled_plain_held_reject_1_cell_max"]),
        "today_tie_reject_1_at_3_runs": (mean([c["today"]["tie_reject_1"] for c in shared if c["runs"] == 3]),
                                         ">=", marks["today_tie_reject_1_at_3_runs_min"]),
        "pooled_follows_mean_held_reject_1": (mean(col(sinking, "pooled", "held_reject_1")), ">=",
                                              marks["pooled_follows_mean_held_reject_1_min"]),
        "pooled_follows_mean_tie_reject_1": (mean(col(sinking, "pooled", "tie_reject_1")), ">=",
                                             marks["pooled_follows_mean_tie_reject_1_min"]),
        "varying_power_at_10_runs": (power[10][1], ">=", marks["varying_power_at_10_runs_min"]),
        "varying_power_below_pooled": (max(p - v for p, v in power.values()), "<=",
                                       marks["varying_power_below_pooled_max"]),
    }
    out = {}
    for name, (value, op, mark) in checks.items():
        ok = value <= mark if op == "<=" else value >= mark if op == ">=" else mark[0] <= value <= mark[1]
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(ok)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


def judge_anchored(result: dict, marks: dict) -> dict:
    """The registered run of the anchored comparison against marks.toml [groups_anchored]."""
    cells = result["cells"]
    shared = [c for c in cells if c["situation"] != "exponent differs"]
    each = [c for c in shared if c["situation"] in ("shared exponent", "groups scatter differently")]
    told = lambda c, method, key: c[method]["verdict"][key]  # noqa: E731
    mean = lambda values: float(np.mean(values))  # noqa: E731
    ten = next(c for c in cells if c["situation"] == "exponent differs" and c["runs"] == 10)
    checks = {
        "false_verdict_cell_max": (max(told(c, "anchored", "false") for c in shared), "<=",
                                   marks["false_verdict_cell_max"]),
        "undecided_cell_max": (max(told(c, "anchored", "undecided") for c in cells), "<=",
                               marks["undecided_cell_max"]),
        "right_mean": (mean([told(c, "anchored", "right") for c in shared]), ">=", marks["right_mean_min"]),
        "right_with_5_or_more_runs_min": (
            min(told(c, "anchored", "right") for c in each if c["runs"] >= 5), ">=",
            marks["right_with_5_or_more_runs_min"]),
        "gain_over_unanchored": (mean([told(c, "anchored", "right") - told(c, "varying", "right") for c in each]),
                                 ">=", marks["gain_over_unanchored_min"]),
        "tie_reject_1_cell_max": (max(c["anchored"]["tie_reject_1"] for c in shared), "<=",
                                  marks["tie_reject_1_cell_max"]),
        "all_ties_reject_1_max": (max(c["anchored"]["all_reject_1"] for c in cells
                                      if c["situation"] == "all shared"), "<=", marks["all_ties_reject_1_max"]),
        "right_where_exponents_differ_at_10_runs": (told(ten, "anchored", "right"), ">=",
                                                    marks["right_where_exponents_differ_at_10_runs_min"]),
    }
    out = {}
    for name, (value, op, mark) in checks.items():
        ok = value <= mark if op == "<=" else value >= mark
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(ok)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


JUDGES = {"groups": judge, "groups_anchored": judge_anchored}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--salt", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--situations", default=None, help="some of them, separated by ';'")
    parser.add_argument("--methods", default=",".join(METHODS), help="some of them, separated by ','")
    parser.add_argument("--marks", default="groups", choices=sorted(JUDGES))
    args = parser.parse_args(argv)
    methods = tuple(m for m in METHODS if m in args.methods.split(","))
    began = time.time()
    cells = []
    names = args.situations.split(";") if args.situations else list(SITUATIONS)
    for name in names:
        for runs in RUNS:
            cells.append(cell(name, runs, args.replicates, args.salt, methods))
            c = cells[-1]
            print(f"{name} runs={runs}: " + "; ".join(
                f"{m} tie {_f(c[m]['tie_reject_1'])} right {_f(c[m]['verdict']['right'], 2)} "
                f"false {_f(c[m]['verdict']['false'], 2)}" for m in methods), file=sys.stderr, flush=True)
    result = {"salt": args.salt, "replicates": args.replicates, "cells": cells, "code": _commit(),
              "python": platform.python_version(), "seconds": time.time() - began}
    if args.judge:
        result["judged"] = JUDGES[args.marks](result, tomllib.loads((HERE / "marks.toml").read_text())[args.marks])
        result["marks"] = args.marks
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    args.out.with_suffix(".md").write_text(render(result))
    print(render(result))


if __name__ == "__main__":
    main()
