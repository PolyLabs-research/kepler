"""
Scatter that changes with x: are a law's tests honest when the runs do not scatter alike at
every setting on the scale the law is fitted on?

    python benchmark/scatter.py --salt 41 --replicates 1000 --out benchmark/results/scatter-look

kepler.runs pools the scatter of the runs over the settings, which takes it to be the same at
every setting on the fit scale (the log of y when every y is positive, as research-loop
chooses; y otherwise). Data are drawn from a known law with scatter that is not, and the true
law's held-out test and its constants' intervals are scored, with a wrong law beside it for
power, for two ways:

    pooled    kepler.runs as it is: one scatter for every setting
    varying   fit_runs(..., varying=True): the scatter a power of the setting's mean, fitted to
              the runs of the fit settings and of the new settings together

The situations, each at 3, 5 and 10 runs per setting, fitted at x = 8 to 32:

    relative            the control: a power law with log-normal scatter (the same at every
                        setting on the log scale), held out at 40, 64, 128
    absolute, rising    20 e^(0.05 x) plus normal noise of 6: on the log scale the scatter
                        shrinks as y rises; held out at 40, 64, 128
    absolute, falling   100 e^(-0.05 x) plus normal noise of 1.2: a signal sinking toward a noise
                        floor, so that on the log scale the scatter grows; held out at 40, 48, 56
    shot noise          2 x^1.5 with variance four times the mean (a detector counting in
                        fours); on the log scale the scatter shrinks; held out at 40, 64, 128
    relative, linear    2.5 x + 10 with 15% scatter, fitted on the linear scale (as when some
                        values are not positive): the scatter grows with y; held out at 40, 64, 128

Draws are seeded by (salt, situation, runs, replicate).
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import platform
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from kepler import fit_runs, heldout_test, intervals, summarise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calibration import _commit  # noqa: E402

FIT_AT = np.array([8, 10, 12, 16, 20, 24, 32], dtype=float)
FAR = np.array([40, 64, 128], dtype=float)
SITUATIONS = {
    "relative": {
        "law": "power", "true": {"a": 27.0, "b": 0.35}, "space": "log", "held": FAR, "rival": "logarithmic",
        "mean": lambda x: 27.0 * x ** 0.35,
        "draw": lambda m, rng: m * np.exp(0.35 * rng.standard_normal(len(m)))},
    "absolute, rising": {
        "law": "exponential", "true": {"a": 20.0, "b": 0.05}, "space": "log", "held": FAR, "rival": "power",
        "mean": lambda x: 20.0 * np.exp(0.05 * x),
        "draw": lambda m, rng: m + 6.0 * rng.standard_normal(len(m))},
    "absolute, falling": {
        "law": "exponential", "true": {"a": 100.0, "b": -0.05}, "space": "log",
        "held": np.array([40.0, 48.0, 56.0]), "rival": "power",
        "mean": lambda x: 100.0 * np.exp(-0.05 * x),
        "draw": lambda m, rng: m + 1.2 * rng.standard_normal(len(m))},
    "shot noise": {
        "law": "power", "true": {"a": 2.0, "b": 1.5}, "space": "log", "held": FAR, "rival": "exponential",
        "mean": lambda x: 2.0 * x ** 1.5,
        "draw": lambda m, rng: m + np.sqrt(4.0 * m) * rng.standard_normal(len(m))},
    "relative, linear": {
        "law": "linear", "true": {"a": 2.5, "b": 10.0}, "space": "linear", "held": FAR, "rival": "power",
        "mean": lambda x: 2.5 * x + 10.0,
        "draw": lambda m, rng: m * (1.0 + 0.15 * rng.standard_normal(len(m)))},
}
RUNS = (3, 5, 10)
VARYING = "varying" in inspect.signature(fit_runs).parameters
METHODS = ("pooled", "varying") if VARYING else ("pooled",)


def one(method: str, law: str, space: str, x, y, x_new, y_new):
    options = {"varying": True} if method == "varying" else {}
    f = fit_runs(law, summarise(x, y, space=space), **options)
    test = heldout_test(f, summarise(x_new, y_new, space=space))
    found = intervals(f) if f.success and all(math.isfinite(e) for e in f.stderr) else None
    return test.p, found


def cell(name: str, runs: int, replicates: int, salt: int) -> dict:
    situation = SITUATIONS[name]
    true = situation["true"]
    x, x_new = np.repeat(FIT_AT, runs), np.repeat(situation["held"], runs)
    tallies = {m: {"tested": 0, "reject_1": 0, "reject_5": 0, "fitted": 0, "cover": {k: 0 for k in true},
                   "rival_tested": 0, "rival_reject_1": 0} for m in METHODS}
    skipped = 0
    for replicate in range(replicates):
        rng = np.random.default_rng([salt, list(SITUATIONS).index(name), runs, replicate])
        y = situation["draw"](situation["mean"](x), rng)
        y_new = situation["draw"](situation["mean"](x_new), rng)
        if situation["space"] == "log" and (np.any(y <= 0) or np.any(y_new <= 0)):
            skipped += 1  # a value at or below zero: the log scale would not have been chosen
            continue
        for method in METHODS:
            c = tallies[method]
            try:
                p, found = one(method, situation["law"], situation["space"], x, y, x_new, y_new)
            except (ValueError, FloatingPointError):
                p, found = None, None
            if p is not None and math.isfinite(p):
                c["tested"] += 1
                c["reject_1"] += p < 0.01
                c["reject_5"] += p < 0.05
            if found is not None:
                c["fitted"] += 1
                for k in true:
                    c["cover"][k] += found[k][0] <= true[k] <= found[k][1]
            try:
                p_rival, _ = one(method, situation["rival"], situation["space"], x, y, x_new, y_new)
            except (ValueError, FloatingPointError):
                p_rival = None
            if p_rival is not None and math.isfinite(p_rival):
                c["rival_tested"] += 1
                c["rival_reject_1"] += p_rival < 0.01
    out = {"situation": name, "runs": runs, "replicates": replicates, "skipped": skipped}
    for method, c in tallies.items():
        out[method] = {
            "reject_1": c["reject_1"] / max(c["tested"], 1), "reject_5": c["reject_5"] / max(c["tested"], 1),
            "coverage": {k: v / max(c["fitted"], 1) for k, v in c["cover"].items()},
            "rival_reject_1": c["rival_reject_1"] / max(c["rival_tested"], 1),
            "tested": c["tested"], "fitted": c["fitted"]}
    return out


def judge(result: dict, marks: dict) -> dict:
    cells = result["cells"]
    v1 = [c["varying"]["reject_1"] for c in cells]
    v5 = [c["varying"]["reject_5"] for c in cells]
    cover = [v for c in cells for v in c["varying"]["coverage"].values()]
    falling = [c["pooled"]["reject_1"] for c in cells if c["situation"] in ("absolute, falling", "relative, linear")]
    shrinking = [c["pooled"]["reject_1"] for c in cells if c["situation"] in ("absolute, rising", "shot noise")]
    checks = {
        "varying_reject_1_cell_max": (max(v1), "<=", marks["varying_reject_1_cell_max"]),
        "varying_reject_1_mean": (float(np.mean(v1)), "in", [marks["varying_reject_1_mean_low"],
                                                             marks["varying_reject_1_mean_high"]]),
        "varying_reject_5_cell_max": (max(v5), "<=", marks["varying_reject_5_cell_max"]),
        "varying_coverage_min": (min(cover), ">=", marks["varying_coverage_min"]),
        "pooled_growing_reject_1_min": (float(np.mean(falling)), ">=", marks["pooled_growing_reject_1_min"]),
        "pooled_shrinking_reject_1_max": (float(np.mean(shrinking)), "<=", marks["pooled_shrinking_reject_1_max"]),
    }
    out = {}
    for name, (value, op, mark) in checks.items():
        ok = value <= mark if op == "<=" else value >= mark if op == ">=" else mark[0] <= value <= mark[1]
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(ok)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


def render(result: dict) -> str:
    lines = [f"# Scatter that changes with x: salt {result['salt']}, {result['replicates']} questions per cell", ""]
    if result.get("judged"):
        j = result["judged"]
        lines += [f"**{'PASSED' if j['passed'] else 'FAILED'}** against benchmark/marks.toml [scatter].", "",
                  "| Check | Value | Mark | |", "| --- | --- | --- | --- |"]
        for name, c in j["checks"].items():
            mark = f"{c['mark'][0]} to {c['mark'][1]}" if c["op"] == "in" else f"{c['op']} {c['mark']}"
            lines.append(f"| {name} | {c['value']:.4f} | {mark} | {'pass' if c['passed'] else 'FAIL'} |")
        lines.append("")
    both = "varying" in result["cells"][0]
    lines += ["How often the true law failed its held-out test at the 1% level (it should be 1%), the "
              "worst share of 95% intervals holding the true value, and how often a wrong law failed at "
              "the 1% level (the more the better).", ""]
    head = "| Situation | Runs | True law rejected at 1%: pooled |"
    rule = "| --- | --- | --- |"
    if both:
        head += " varying | at 5%: varying |"
        rule += " --- | --- |"
    head += " Coverage: pooled |" + (" varying |" if both else "") + " Wrong law rejected: pooled |" + (" varying |" if both else "")
    rule += " --- |" + (" --- |" if both else "") + " --- |" + (" --- |" if both else "")
    lines += [head, rule]
    for c in result["cells"]:
        p = c["pooled"]
        row = f"| {c['situation']} | {c['runs']} | {p['reject_1']:.3f} |"
        if both:
            v = c["varying"]
            row += f" {v['reject_1']:.3f} | {v['reject_5']:.3f} |"
        row += f" {min(p['coverage'].values()):.3f} |"
        if both:
            row += f" {min(v['coverage'].values()):.3f} |"
        row += f" {p['rival_reject_1']:.3f} |"
        if both:
            row += f" {v['rival_reject_1']:.3f} |"
        lines.append(row)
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
            line = f"{name} runs={runs}: pooled {c['pooled']['reject_1']:.3f}"
            if "varying" in c:
                line += f" varying {c['varying']['reject_1']:.3f}"
            print(line, file=sys.stderr, flush=True)
    result = {"salt": args.salt, "replicates": args.replicates, "cells": cells, "code": _commit(),
              "python": platform.python_version(), "seconds": time.time() - began}
    if args.judge:
        result["judged"] = judge(result, tomllib.loads((HERE / "marks.toml").read_text())["scatter"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    args.out.with_suffix(".md").write_text(render(result))
    print(render(result))


if __name__ == "__main__":
    main()
