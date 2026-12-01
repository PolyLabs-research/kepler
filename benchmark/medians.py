"""
Medians: are a law's tests honest when each setting is summarised by the median of its runs?

    python benchmark/medians.py --salt 61 --replicates 1000 --out benchmark/results/medians-look

summarise(..., summary="median") makes each setting's value its runs' median, with its own
error from its runs (Maritz-Jarrett), pooled over the settings by a variance that follows the
setting's value (kepler.runs, "Medians"). This measures whether the tests are honest from 10
runs a setting up, and what the median costs or buys against the mean. Data are drawn from a known law;
the true law's held-out test should reject it at the nominal rate and each constant's 95%
interval hold the truth 95% of the time. A wrong law beside it shows what each way can see.
Two ways are scored:

    mean      kepler.runs as research-loop uses it: the means, with a variance that follows the
              setting's mean (fit_runs(..., varying=True))
    median    the medians, each with its own error (summary="median")

The situations, at 10, 20, 40 and 100 runs per setting, fitted at x = 8 to 32 and held out at
40, 64 and 128:

    normal       27 x^0.35 with log-normal scatter of 0.35, fitted on the log scale
    skewed       25 ln x - 20 plus 6 times a Gumbel variable, on the linear scale: the shape of
                 a settling time, the largest of many
    far runs     27 x^0.35 with log-normal scatter of 0.2, and one run in twenty three times as
                 large, on the log scale
    discrete     the skewed law, rounded to whole numbers (settling times are counts of
                 generations), so that runs tie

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
from scipy import stats

from kepler import fit_runs, heldout_test, intervals, summarise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calibration import _commit  # noqa: E402

FIT_AT = np.array([8, 10, 12, 16, 20, 24, 32], dtype=float)
HELD = np.array([40, 64, 128], dtype=float)


def _skewed(x, rng):
    return 25.0 * np.log(x) - 20.0 + 6.0 * rng.gumbel(0.0, 1.0, len(x))


def _far(x, rng):
    y = 27.0 * x ** 0.35 * np.exp(0.2 * rng.standard_normal(len(x)))
    return np.where(rng.random(len(x)) < 0.05, 3.0 * y, y)


SITUATIONS = {
    # the truth is the law each summary estimates: a median and a mean differ by a constant
    # where the scatter's shape is the same at every setting, and only the median is free of it
    "normal": {"law": "power", "space": "log", "rival": "logarithmic",
               "draw": lambda x, rng: 27.0 * x ** 0.35 * np.exp(0.35 * rng.standard_normal(len(x))),
               "true": {"median": {"a": 27.0, "b": 0.35}, "mean": {"a": 27.0, "b": 0.35}}},
    "skewed": {"law": "logarithmic", "space": "linear", "rival": "power", "draw": _skewed,
               "true": {"median": {"a": 25.0, "b": -20.0 - 6.0 * math.log(math.log(2.0))},
                        "mean": {"a": 25.0, "b": -20.0 + 6.0 * 0.5772156649}}},
    "far runs": {"law": "power", "space": "log", "rival": "logarithmic", "draw": _far,
                 # the runs that go far all lie above the median, which so moves to the clean
                 # runs' quantile 0.5 / 0.95
                 "true": {"median": {"a": 27.0 * math.exp(0.2 * float(stats.norm.ppf(0.5 / 0.95))),
                                     "b": 0.35}, "mean": None}},
    "discrete": {"law": "logarithmic", "space": "linear", "rival": "power",
                 "draw": lambda x, rng: np.round(_skewed(x, rng)),
                 "true": {"median": None, "mean": None}},
}
RUNS = (10, 20, 40, 100)
METHODS = ("mean", "median")


def one(method: str, law: str, space: str, x, y, x_new, y_new):
    if method == "median":
        f = fit_runs(law, summarise(x, y, space=space, summary="median"))
        new = summarise(x_new, y_new, space=space, summary="median")
    else:
        f = fit_runs(law, summarise(x, y, space=space), varying=True)
        new = summarise(x_new, y_new, space=space)
    test = heldout_test(f, new)
    found = intervals(f) if f.success and all(math.isfinite(e) for e in f.stderr) else None
    return test.p, found


def cell(name: str, runs: int, replicates: int, salt: int) -> dict:
    situation = SITUATIONS[name]
    x, x_new = np.repeat(FIT_AT, runs), np.repeat(HELD, runs)
    counts = {m: {"tested": 0, "reject_1": 0, "reject_5": 0, "fitted": 0, "cover": 0, "covered_by": 0,
                  "rival_tested": 0, "rival_reject_1": 0, "failed": 0} for m in METHODS}  # fmt: skip
    for replicate in range(replicates):
        rng = np.random.default_rng([salt, list(SITUATIONS).index(name), runs, replicate])
        y, y_new = situation["draw"](x, rng), situation["draw"](x_new, rng)
        for method in METHODS:
            c = counts[method]
            try:
                p, found = one(method, situation["law"], situation["space"], x, y, x_new, y_new)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                c["failed"] += 1
                continue
            if p is not None and math.isfinite(p):
                c["tested"] += 1
                c["reject_1"] += p < 0.01
                c["reject_5"] += p < 0.05
            truth = situation["true"][method]
            if found is not None and truth:
                c["fitted"] += 1
                c["cover"] += all(found[k][0] <= v <= found[k][1] for k, v in truth.items())
            try:
                p_rival, _ = one(method, situation["rival"], situation["space"], x, y, x_new, y_new)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                p_rival = None
            if p_rival is not None and math.isfinite(p_rival):
                c["rival_tested"] += 1
                c["rival_reject_1"] += p_rival < 0.01
    out = {"situation": name, "runs": runs, "replicates": replicates}
    for method, c in counts.items():
        share = lambda k, n: c[k] / c[n] if c[n] else None  # noqa: E731
        out[method] = {"reject_1": share("reject_1", "tested"), "reject_5": share("reject_5", "tested"),
                       "coverage": share("cover", "fitted"), "rival_reject_1": share("rival_reject_1", "rival_tested"),
                       "tested": c["tested"], "failed": c["failed"]}  # fmt: skip
    return out


def _f(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def judge(result: dict, marks: dict) -> dict:
    """The registered run against benchmark/marks.toml [medians]."""
    cells = result["cells"]
    med = lambda key: [c["median"][key] for c in cells if c["median"][key] is not None]  # noqa: E731
    far100 = next(c for c in cells if c["situation"] == "far runs" and c["runs"] == 100)
    checks = {
        "median_reject_1_cell_max": (max(med("reject_1")), "<=", marks["median_reject_1_cell_max"]),
        "median_reject_1_mean": (float(np.mean(med("reject_1"))), "in", [marks["median_reject_1_mean_low"],
                                                                         marks["median_reject_1_mean_high"]]),
        "median_reject_5_cell_max": (max(med("reject_5")), "<=", marks["median_reject_5_cell_max"]),
        "median_coverage_min": (min(med("coverage")), ">=", marks["median_coverage_min"]),
        "median_far_runs_power_at_100": (far100["median"]["rival_reject_1"], ">=",
                                         marks["median_far_runs_power_at_100_min"]),
    }
    out = {}
    for name, (value, op, mark) in checks.items():
        ok = value <= mark if op == "<=" else value >= mark if op == ">=" else mark[0] <= value <= mark[1]
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(ok)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


def render(result: dict) -> str:
    lines = [f"# Medians: salt {result['salt']}, {result['replicates']} questions per cell", ""]
    if result.get("judged"):
        j = result["judged"]
        lines += [f"**{'PASSED' if j['passed'] else 'FAILED'}** against benchmark/marks.toml [medians].", "",
                  "| Check | Value | Mark | |", "| --- | --- | --- | --- |"]
        for name, c in j["checks"].items():
            mark = f"{c['mark'][0]} to {c['mark'][1]}" if c["op"] == "in" else f"{c['op']} {c['mark']}"
            lines.append(f"| {name} | {c['value']:.4f} | {mark} | {'pass' if c['passed'] else 'FAIL'} |")
        lines.append("")
    lines += ["How often the true law failed its held-out test at the 1% and 5% levels (it should be "
              "1% and 5%), how often all its constants' 95% intervals held the truth together (no "
              "truth where the summary's target has no closed form), and how often a wrong law "
              "failed at the 1% level. Each cell: mean / median.", "",
              "| Situation | Runs | True law rejected at 1% | at 5% | Coverage | Wrong law rejected at 1% |",
              "| --- | --- | --- | --- | --- | --- |"]
    for c in result["cells"]:
        m, d = c["mean"], c["median"]
        lines.append(
            f"| {c['situation']} | {c['runs']} | {_f(m['reject_1'])} / {_f(d['reject_1'])} | "
            f"{_f(m['reject_5'])} / {_f(d['reject_5'])} | {_f(m['coverage'])} / {_f(d['coverage'])} | "
            f"{_f(m['rival_reject_1'])} / {_f(d['rival_reject_1'])} |")
    lines += ["", f"Kepler {result['code']['commit']} (uncommitted changes: {result['code']['dirty']}), "
              f"Python {result['python']}, {result['seconds']:.0f} s.", ""]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--salt", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args(argv)
    began = time.time()
    cells = []
    for name in SITUATIONS:
        for runs in RUNS:
            cells.append(cell(name, runs, args.replicates, args.salt))
            c = cells[-1]
            print(f"{name} runs={runs}: true law rejected at 1% mean {_f(c['mean']['reject_1'])} "
                  f"median {_f(c['median']['reject_1'])}", file=sys.stderr, flush=True)
    result = {"salt": args.salt, "replicates": args.replicates, "cells": cells, "code": _commit(),
              "python": platform.python_version(), "seconds": time.time() - began}
    if args.judge:
        result["judged"] = judge(result, tomllib.loads((HERE / "marks.toml").read_text())["medians"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    args.out.with_suffix(".md").write_text(render(result))
    print(render(result))


if __name__ == "__main__":
    main()
