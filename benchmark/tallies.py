"""
Counts and successes: are a law's tests and intervals honest when each run gives a tally?

    python benchmark/tallies.py --salt 31 --replicates 1000 --out benchmark/results/tallies-look

Data are drawn from a known law, so the law is true by construction: its held-out test should
reject it at the nominal rate and each constant's 95% interval hold the true value 95% of the
time. Two ways are scored:

    values    what research-loop does today: each run's outcome taken as a value (its
              proportion of successes, or its count), summarised by kepler.runs (the pooled
              scatter of the runs about their setting's mean, on the linear scale)
    constant  kepler.tallies with one dispersion for every setting (fit_tally's growing=False):
              the method of the first registered run (salt 34)
    tallies   kepler.tallies as it is now: for counts the dispersion may grow with the expected
              count, D(m) = phi + psi m, estimated from the runs; for successes it is `constant`

For counts a wrong law is scored too: a straight line fitted to the same runs, whose held-out
predictions are off by about a tenth at the furthest setting. How often each way rejects it at
the 1% level says what its honesty costs.

The situations, each at three numbers of runs per setting:

    yes-no            one trial per run (a yes/no outcome); the probability 1 / (1 + e^(-0.5 (x - 10)))
                      at x = 4 to 16, held out at 3, 17 and 19; 20, 50 or 200 runs per setting
    batch, binomial   20 trials per run, the same law; 3, 5 or 10 runs per setting
    batch, extra      the same, each run's probability drawn about the law (a beta of correlation
                      0.1, so the variance is 2.9 times the binomial's at every setting)
    counts, Poisson   counts with rate 4 x^0.8 at x = 1 to 11, held out at 14, 18, 24; 3, 5 or
                      10 runs per setting
    counts, extra     the same with variance three times the mean (a negative binomial of size
                      mu / 2): the dispersion kepler.tallies assumes, one number everywhere
    counts, growing   the same with variance mu + mu^2 / 3 (a negative binomial of fixed size 3):
                      extra variation that grows with the rate, which one dispersion does not model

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

from kepler import fit_runs, fit_tally, heldout_test, intervals, summarise, tally

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calibration import _commit  # noqa: E402

LOGISTIC = {"k": 0.5, "x0": 10.0}
POWER = {"a": 4.0, "b": 0.8}
SITUATIONS = {
    "yes-no": {"kind": "successes", "law": "logistic_p", "true": LOGISTIC, "trials": 1, "extra": None,
               "runs": (20, 50, 200)},
    "batch, binomial": {"kind": "successes", "law": "logistic_p", "true": LOGISTIC, "trials": 20,
                        "extra": None, "runs": (3, 5, 10)},
    "batch, extra": {"kind": "successes", "law": "logistic_p", "true": LOGISTIC, "trials": 20,
                     "extra": "beta", "runs": (3, 5, 10)},
    "counts, Poisson": {"kind": "counts", "law": "power", "true": POWER, "extra": None, "runs": (3, 5, 10)},
    "counts, extra": {"kind": "counts", "law": "power", "true": POWER, "extra": "proportional",
                      "runs": (3, 5, 10)},
    "counts, growing": {"kind": "counts", "law": "power", "true": POWER, "extra": "quadratic",
                        "runs": (3, 5, 10)},
}
FIT_AT = {"successes": np.array([4.0, 6, 8, 10, 12, 14, 16]), "counts": np.array([1.0, 2, 3, 4, 6, 8, 11])}
HELD_AT = {"successes": np.array([3.0, 17, 19]), "counts": np.array([14.0, 18, 24])}
METHODS = ("values", "constant", "tallies")
RIVAL = {"counts": "linear"}  # a wrong law, for power


def mean_of(situation: dict, x: np.ndarray) -> np.ndarray:
    t = situation["true"]
    if situation["kind"] == "successes":
        return 1.0 / (1.0 + np.exp(-t["k"] * (x - t["x0"])))
    return t["a"] * x ** t["b"]


def draw(situation: dict, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mu = mean_of(situation, x)
    extra = situation["extra"]
    if situation["kind"] == "successes":
        n = situation["trials"]
        if extra == "beta":
            rho = 0.1
            p = rng.beta(mu * (1 - rho) / rho, (1 - mu) * (1 - rho) / rho)
            return rng.binomial(n, p).astype(float)
        return rng.binomial(n, mu).astype(float)
    if extra == "proportional":
        size = mu / 2.0
        return rng.negative_binomial(size, size / (size + mu)).astype(float)
    if extra == "quadratic":
        return rng.negative_binomial(3.0, 3.0 / (3.0 + mu)).astype(float)
    return rng.poisson(mu).astype(float)


def one(method: str, situation: dict, x, y, x_new, y_new, law=None):
    kind, law = situation["kind"], law or situation["law"]
    if method in ("tallies", "constant"):
        sizes = {"trials": situation["trials"]} if kind == "successes" else {}
        f = fit_tally(law, tally(x, y, kind, **sizes), growing=method == "tallies")
        test = heldout_test(f, tally(x_new, y_new, kind, **sizes))
    else:
        scale = situation["trials"] if kind == "successes" else 1.0
        f = fit_runs(law, summarise(x, y / scale))
        test = heldout_test(f, summarise(x_new, y_new / scale))
    found = intervals(f) if f.success and all(math.isfinite(e) for e in f.stderr) else None
    return test.p, found


def cell(name: str, runs: int, replicates: int, salt: int) -> dict:
    situation = SITUATIONS[name]
    true = situation["true"]
    x = np.repeat(FIT_AT[situation["kind"]], runs)
    x_new = np.repeat(HELD_AT[situation["kind"]], runs)
    tally_counts = {m: {"tested": 0, "reject_1": 0, "reject_5": 0, "fitted": 0, "cover": {k: 0 for k in true},
                        "rival_tested": 0, "rival_reject_1": 0} for m in METHODS}
    rival = RIVAL.get(situation["kind"])
    for replicate in range(replicates):
        rng = np.random.default_rng([salt, list(SITUATIONS).index(name), runs, replicate])
        y, y_new = draw(situation, x, rng), draw(situation, x_new, rng)
        results = {}
        for method in METHODS:
            if method == "constant" and situation["kind"] == "successes":
                results[method] = results_tallies = None  # the same computation as "tallies"
                continue
            try:
                results[method] = one(method, situation, x, y, x_new, y_new)
            except (ValueError, FloatingPointError):
                results[method] = (None, None)
            if rival:
                try:
                    p_rival, _ = one(method, situation, x, y, x_new, y_new, law=rival)
                except (ValueError, FloatingPointError):
                    p_rival = None
                if p_rival is not None and math.isfinite(p_rival):
                    tally_counts[method]["rival_tested"] += 1
                    tally_counts[method]["rival_reject_1"] += p_rival < 0.01
        if results.get("constant", 0) is None:
            results["constant"] = results["tallies"]
        for method in METHODS:
            p, found = results[method]
            c = tally_counts[method]
            if p is not None and math.isfinite(p):
                c["tested"] += 1
                c["reject_1"] += p < 0.01
                c["reject_5"] += p < 0.05
            if found is not None:
                c["fitted"] += 1
                for k in true:
                    c["cover"][k] += found[k][0] <= true[k] <= found[k][1]
    out = {"situation": name, "runs": runs, "replicates": replicates}
    for method, c in tally_counts.items():
        out[method] = {"reject_1": c["reject_1"] / max(c["tested"], 1),
                       "reject_5": c["reject_5"] / max(c["tested"], 1),
                       "coverage": {k: v / max(c["fitted"], 1) for k, v in c["cover"].items()},
                       "tested": c["tested"], "fitted": c["fitted"],
                       "rival_reject_1": (c["rival_reject_1"] / c["rival_tested"]) if c["rival_tested"] else None}
    return out


def judge(result: dict, marks: dict) -> dict:
    inside = [c for c in result["cells"] if c["situation"] != "counts, growing"]
    t1 = [c["tallies"]["reject_1"] for c in inside]
    t5 = [c["tallies"]["reject_5"] for c in inside]
    cover = [v for c in inside for v in c["tallies"]["coverage"].values()]
    values_counts = [c["values"]["reject_1"] for c in result["cells"]
                     if c["situation"] in ("counts, Poisson", "counts, extra")]
    checks = {
        "tallies_reject_1_cell_max": (max(t1), "<=", marks["tallies_reject_1_cell_max"]),
        "tallies_reject_1_mean": (float(np.mean(t1)), "in", [marks["tallies_reject_1_mean_low"],
                                                             marks["tallies_reject_1_mean_high"]]),
        "tallies_reject_5_cell_max": (max(t5), "<=", marks["tallies_reject_5_cell_max"]),
        "tallies_coverage_min": (min(cover), ">=", marks["tallies_coverage_min"]),
        "values_counts_reject_1_min": (float(np.mean(values_counts)), ">=",
                                       marks["values_counts_reject_1_min"]),
    }
    out = {}
    for name, (value, op, mark) in checks.items():
        ok = value <= mark if op == "<=" else value >= mark if op == ">=" else mark[0] <= value <= mark[1]
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(ok)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


def judge_growing(result: dict, marks: dict) -> dict:
    """Against marks.toml [tallies_growing]: every cell, the growing situation included."""
    cells = result["cells"]
    t1 = [c["tallies"]["reject_1"] for c in cells]
    t5 = [c["tallies"]["reject_5"] for c in cells]
    cover = [v for c in cells for v in c["tallies"]["coverage"].values()]
    growing = [c for c in cells if c["situation"] == "counts, growing"]
    g_tallies = float(np.mean([c["tallies"]["reject_1"] for c in growing]))
    g_constant = float(np.mean([c["constant"]["reject_1"] for c in growing]))
    one = [c["tallies"]["reject_1"] for c in cells if c["situation"] in ("counts, Poisson", "counts, extra")]
    checks = {
        "reject_1_cell_max": (max(t1), "<=", marks["reject_1_cell_max"]),
        "reject_1_mean": (float(np.mean(t1)), "in", [marks["reject_1_mean_low"], marks["reject_1_mean_high"]]),
        "growing_reject_1_mean": (g_tallies, "<=", marks["growing_reject_1_mean_max"]),
        "growing_constant_over_tallies": (g_constant / max(g_tallies, 1e-12), ">=",
                                          marks["growing_constant_over_tallies_min"]),
        "one_dispersion_reject_1_mean": (float(np.mean(one)), "<=", marks["one_dispersion_reject_1_mean_max"]),
        "reject_5_cell_max": (max(t5), "<=", marks["reject_5_cell_max"]),
        "coverage_min": (min(cover), ">=", marks["coverage_min"]),
    }
    out = {}
    for name, (value, op, mark) in checks.items():
        ok = value <= mark if op == "<=" else value >= mark if op == ">=" else mark[0] <= value <= mark[1]
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(ok)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


JUDGES = {"tallies": judge, "tallies_growing": judge_growing}


def render(result: dict) -> str:
    lines = [f"# Counts and successes: salt {result['salt']}, {result['replicates']} questions per cell", ""]
    if result.get("judged"):
        j = result["judged"]
        block = result.get("marks", "tallies")
        left_out = (" (the marks leave out \"counts, growing\", which the method registered there "
                    "did not model)" if block == "tallies" else "")
        lines += [f"**{'PASSED' if j['passed'] else 'FAILED'}** against benchmark/marks.toml "
                  f"[{block}]{left_out}.", "",
                  "| Check | Value | Mark | |", "| --- | --- | --- | --- |"]
        for name, c in j["checks"].items():
            if c["op"] == "report":
                lines.append(f"| {name} | {c['value']:.4f} | (reported) | |")
                continue
            mark = f"{c['mark'][0]} to {c['mark'][1]}" if c["op"] == "in" else f"{c['op']} {c['mark']}"
            lines.append(f"| {name} | {c['value']:.4f} | {mark} | {'pass' if c['passed'] else 'FAIL'} |")
        lines.append("")
    lines += ["How often the true law failed its held-out test at the 1% level (it should be 1%), the "
              "worst share of 95% intervals holding the true value, and for counts how often a wrong "
              "law (a straight line) failed at the 1% level (the more the better).", "",
              "| Situation | Runs | True law rejected at 1%: values | constant | tallies | at 5%: tallies "
              "| Coverage: constant | tallies | Wrong law rejected: constant | tallies |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in result["cells"]:
        v, k, t = c["values"], c["constant"], c["tallies"]
        ck = min(k["coverage"].values()) if k["fitted"] else float("nan")
        ct = min(t["coverage"].values()) if t["fitted"] else float("nan")
        rk = "-" if k.get("rival_reject_1") is None else f"{k['rival_reject_1']:.3f}"
        rt = "-" if t.get("rival_reject_1") is None else f"{t['rival_reject_1']:.3f}"
        lines.append(f"| {c['situation']} | {c['runs']} | {v['reject_1']:.3f} | {k['reject_1']:.3f} | "
                     f"{t['reject_1']:.3f} | {t['reject_5']:.3f} | {ck:.3f} | {ct:.3f} | {rk} | {rt} |")
    lines += ["", f"Kepler {result['code']['commit']} (uncommitted changes: {result['code']['dirty']}), "
              f"Python {result['python']}, {result['seconds']:.0f} s.", ""]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--salt", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--marks", default="tallies", choices=sorted(JUDGES))
    args = parser.parse_args(argv)
    began = time.time()
    cells = []
    for name, situation in SITUATIONS.items():
        for runs in situation["runs"]:
            cells.append(cell(name, runs, args.replicates, args.salt))
            c = cells[-1]
            print(f"{name} runs={runs}: values {c['values']['reject_1']:.3f} constant "
                  f"{c['constant']['reject_1']:.3f} tallies {c['tallies']['reject_1']:.3f}",
                  file=sys.stderr, flush=True)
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
