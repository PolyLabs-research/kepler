"""
Errors in x: are a law's tests and intervals honest when x is measured with error too?

    python benchmark/xerrors.py --salt 21 --replicates 1000 --out benchmark/results/xerrors-look

Each question: one measurement at each of 8 settings, x and y each with a known error, the law
fitted with those errors as exact (absolute), then three new settings measured the same way.
Two ways are scored:

    ignore      the x errors left out: the law fitted with sigma (y) alone, the held-out test
                with the y errors alone
    effective   kepler.fit(..., sigma_x=...): each residual over sqrt(sigma^2 + (f'(x) sigma_x)^2),
                and the held-out test with the same effective errors at the new settings
                (kepler.effective_sigma)

by: how often the true law fails its goodness of fit (the chi-square of the fit on n - k degrees
of freedom) and its held-out test at the 1% and 5% levels, how often each constant's 95% interval
holds the true value, and the mean relative error of the law's second constant (the slope, the
exponent), which shows the bias of leaving the x errors out.

    line    y = 1 + 0.8 x on the linear scale, x at 0 to 10 (8 settings), new settings 12, 14,
            16; sigma_y = 0.3; sigma_x = 0.1, 0.3 or 0.6
    power   y = 3 x^1.5 on the log scale, x at 2 to 55 (8 settings), new settings 80, 120, 180;
            sigma_y = 2% of y; sigma_x = 1%, 3% or 6% of x

Draws are seeded by (salt, law, size of the x errors, replicate).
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

from kepler import effective_sigma, fit, heldout_statistic, intervals, predict_covariance

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calibration import _commit  # noqa: E402

CASES = {
    "line": {"law": "linear", "space": "linear", "true": {"a": 0.8, "b": 1.0},
             "x": np.linspace(0.0, 10.0, 8), "new": np.array([12.0, 14.0, 16.0]),
             "sy": lambda y: np.full_like(y, 0.3), "sx": [0.1, 0.3, 0.6], "relative_x": False,
             "slope": "a"},
    "power": {"law": "power", "space": "log", "true": {"a": 3.0, "b": 1.5},
              "x": np.array([2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0]),
              "new": np.array([80.0, 120.0, 180.0]),
              "sy": lambda y: 0.02 * y, "sx": [0.01, 0.03, 0.06], "relative_x": True, "slope": "b"},
}
METHODS = ("ignore", "effective")


def curve(case, x):
    t = case["true"]
    return t["a"] * x + t["b"] if case["law"] == "linear" else t["a"] * x ** t["b"]


def draw(case, size, rng, x_true):
    sx = size * x_true if case["relative_x"] else np.full_like(x_true, size)
    y_true = curve(case, x_true)
    if case["space"] == "log":
        y = y_true * np.exp(0.02 * rng.standard_normal(len(x_true)))
    else:
        y = y_true + 0.3 * rng.standard_normal(len(x_true))
    x = x_true + sx * rng.standard_normal(len(x_true))
    return x, y, case["sy"](y), sx


def one(case, method, x, y, sy, sx, x_new, y_new, sy_new, sx_new):
    kwargs = {"sigma_x": sx} if method == "effective" else {}
    f = fit(case["law"], x, y, sigma=sy, space=case["space"], absolute_sigma=True, **kwargs)
    if not f.success:
        return None
    gof = float(stats.chi2.sf(f.rss, f.dof))
    centre, cov = predict_covariance(f, x_new)
    if method == "effective":
        own = effective_sigma(f, x_new, sy_new, sx_new) ** 2
    else:
        own = (sy_new / y_new) ** 2 if case["space"] == "log" else sy_new ** 2
    observed = np.log(y_new) if case["space"] == "log" else y_new
    test = heldout_statistic(centre, cov, observed, np.ones(len(x_new)), None, None, variances=own)
    return {"gof": gof, "heldout": test.p, "intervals": intervals(f),
            "slope": f.value(case["slope"])}


def cell(name: str, size_index: int, replicates: int, salt: int) -> dict:
    case = CASES[name]
    size = case["sx"][size_index]
    true = case["true"]
    tally = {m: {"n": 0, "gof_1": 0, "gof_5": 0, "held_1": 0, "held_5": 0,
                 "cover": {k: 0 for k in true}, "slope_error": []} for m in METHODS}
    for replicate in range(replicates):
        rng = np.random.default_rng([salt, list(CASES).index(name), size_index, replicate])
        x, y, sy, sx = draw(case, size, rng, case["x"])
        x_new, y_new, sy_new, sx_new = draw(case, size, rng, case["new"])
        for method in METHODS:
            r = one(case, method, x, y, sy, sx, x_new, y_new, sy_new, sx_new)
            if r is None or r["heldout"] is None:
                continue
            t = tally[method]
            t["n"] += 1
            t["gof_1"] += r["gof"] < 0.01
            t["gof_5"] += r["gof"] < 0.05
            t["held_1"] += r["heldout"] < 0.01
            t["held_5"] += r["heldout"] < 0.05
            for k, (low, high) in r["intervals"].items():
                t["cover"][k] += low <= true[k] <= high
            t["slope_error"].append(r["slope"] / true[case["slope"]] - 1.0)
    out = {"case": name, "sx": size, "replicates": replicates}
    for method, t in tally.items():
        n = max(t["n"], 1)
        out[method] = {"gof_1": t["gof_1"] / n, "gof_5": t["gof_5"] / n,
                       "held_1": t["held_1"] / n, "held_5": t["held_5"] / n,
                       "coverage": {k: v / n for k, v in t["cover"].items()},
                       "slope_bias": float(np.mean(t["slope_error"])) if t["slope_error"] else None,
                       "fitted": t["n"]}
    return out


def judge(result: dict, marks: dict) -> dict:
    eff = [c["effective"] for c in result["cells"]]
    checks = {
        "effective_held_1_max": (max(c["held_1"] for c in eff), "<=", marks["effective_held_1_max"]),
        "effective_gof_1_max": (max(c["gof_1"] for c in eff), "<=", marks["effective_gof_1_max"]),
        "effective_coverage_min": (min(v for c in eff for v in c["coverage"].values()), ">=",
                                   marks["effective_coverage_min"]),
        "effective_bias_max": (max(abs(c["slope_bias"]) for c in eff), "<=", marks["effective_bias_max"]),
        "ignore_large_gof_1_min": (min(c["ignore"]["gof_1"] for c in result["cells"]
                                       if c["sx"] == CASES[c["case"]]["sx"][-1]), ">=",
                                   marks["ignore_large_gof_1_min"]),
    }
    out = {}
    for name, (value, op, mark) in checks.items():
        ok = value <= mark if op == "<=" else value >= mark
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(ok)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


def render(result: dict) -> str:
    lines = [f"# Errors in x: salt {result['salt']}, {result['replicates']} questions per cell", ""]
    if result.get("judged"):
        j = result["judged"]
        lines += [f"**{'PASSED' if j['passed'] else 'FAILED'}** against benchmark/marks.toml [xerrors].", "",
                  "| Check | Value | Mark | |", "| --- | --- | --- | --- |"]
        for name, c in j["checks"].items():
            lines.append(f"| {name} | {c['value']:.4f} | {c['op']} {c['mark']} | {'pass' if c['passed'] else 'FAIL'} |")
        lines.append("")
    lines += ["| Case | sigma_x | Fit fails at 1%: ignore | effective | Held-out fails at 1%: ignore | effective "
              "| Coverage: ignore | effective | Bias of slope: ignore | effective |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in result["cells"]:
        i, e = c["ignore"], c["effective"]
        lines.append(f"| {c['case']} | {c['sx']} | {i['gof_1']:.3f} | {e['gof_1']:.3f} | {i['held_1']:.3f} | "
                     f"{e['held_1']:.3f} | {min(i['coverage'].values()):.3f} | {min(e['coverage'].values()):.3f} | "
                     f"{i['slope_bias']:+.4f} | {e['slope_bias']:+.4f} |")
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
    cells = [cell(name, k, args.replicates, args.salt) for name in CASES for k in range(3)]
    result = {"salt": args.salt, "replicates": args.replicates, "cells": cells, "code": _commit(),
              "python": platform.python_version(), "seconds": time.time() - began}
    if args.judge:
        result["judged"] = judge(result, tomllib.loads((HERE / "marks.toml").read_text())["xerrors"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    args.out.with_suffix(".md").write_text(render(result))
    print(render(result))


if __name__ == "__main__":
    main()
