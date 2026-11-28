"""
Outlying runs: does the robust fit keep its tests honest when some runs are wild, and what does
it cost when none are?

    python benchmark/robust.py --salt 11 --replicates 1000 --out benchmark/results/robust-look

For three laws (power, exponential, logarithmic: the first two linear in their constants on the
log scale, the third not), 3, 4, 5, 8 and 20 runs per setting, and three kinds of scatter on the
log scale, all with spread 0.35:

    normal   normal
    wild     normal, except that each run has a 5% chance of ten times the scatter (gross errors)
    t3       Student's t on 3 degrees of freedom, scaled to the same standard deviation (heavy
             tails throughout)

two ways of summarising runs are scored, plain (kepler.runs) and robust (robust=True, Huber
locations with a shared scale): how often the true law fails its held-out test at the 1% and
5% levels, how often each constant's 95% interval (kepler.intervals) holds the true value, and
the median width of the exponent's interval (the b of each law), which says what each costs or
saves. The laws, constants and settings are calibration.py's. Draws are seeded by (salt, law,
runs, kind of scatter, replicate).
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

from kepler import fit_runs, heldout_test, intervals, summarise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calibration import FIT_AT, HELDOUT_AT, TRUE_LAWS, _commit, truth  # noqa: E402

LAWS = ("power", "exponential", "logarithmic")
RUNS = (3, 4, 5, 8, 20)
SCATTER = ("normal", "wild", "t3")
METHODS = ("plain", "robust")
SPREAD = 0.35
WILD_SHARE, WILD_FACTOR = 0.05, 10.0


def noise(kind: str, rng: np.random.Generator, size: int) -> np.ndarray:
    if kind == "normal":
        return SPREAD * rng.standard_normal(size)
    if kind == "wild":
        scale = np.where(rng.random(size) < WILD_SHARE, WILD_FACTOR * SPREAD, SPREAD)
        return scale * rng.standard_normal(size)
    return SPREAD * rng.standard_t(3, size) / math.sqrt(3.0)


def one(method: str, law: str, x_fit, y_fit, x_new, y_new):
    robust = method == "robust"
    f = fit_runs(law, summarise(x_fit, y_fit, space="log", robust=robust))
    new = summarise(x_new, y_new, space="log", robust=robust,
                    scale=f.robust_scale if robust else None)
    test = heldout_test(f, new)
    found = intervals(f) if f.success and all(math.isfinite(e) for e in f.stderr) else None
    return test.p, found


def cell(law: str, n: int, kind: str, replicates: int, salt: int) -> dict:
    curve = truth(law)
    true = TRUE_LAWS[law]
    x_fit, x_new = np.repeat(FIT_AT, n), np.repeat(HELDOUT_AT, n)
    out = {m: {"tested": 0, "reject_1": 0, "reject_5": 0, "fitted": 0,
               "cover": {k: 0 for k in true}, "widths": []} for m in METHODS}
    for replicate in range(replicates):
        rng = np.random.default_rng([salt, LAWS.index(law), n, SCATTER.index(kind), replicate])
        y_fit = curve(x_fit) * np.exp(noise(kind, rng, len(x_fit)))
        y_new = curve(x_new) * np.exp(noise(kind, rng, len(x_new)))
        for method in METHODS:
            p, found = one(method, law, x_fit, y_fit, x_new, y_new)
            o = out[method]
            if p is not None and math.isfinite(p):
                o["tested"] += 1
                o["reject_1"] += p < 0.01
                o["reject_5"] += p < 0.05
            if found is not None:
                o["fitted"] += 1
                for k in true:
                    o["cover"][k] += found[k][0] <= true[k] <= found[k][1]
                o["widths"].append(found["b"][1] - found["b"][0])
    result = {"law": law, "runs": n, "scatter": kind, "replicates": replicates}
    for method, o in out.items():
        result[method] = {
            "reject_1": o["reject_1"] / max(o["tested"], 1),
            "reject_5": o["reject_5"] / max(o["tested"], 1),
            "coverage": {k: v / max(o["fitted"], 1) for k, v in o["cover"].items()},
            "width_b": float(np.median(o["widths"])) if o["widths"] else None,
            "tested": o["tested"],
        }
    return result


def judge(result: dict, marks: dict) -> dict:
    cells = result["cells"]
    robust = [c["robust"] for c in cells]
    r1 = [c["reject_1"] for c in robust]
    cover = [v for c in robust for v in c["coverage"].values()]
    clean = [c for c in cells if c["scatter"] == "normal"]
    cost = [c["robust"]["width_b"] / c["plain"]["width_b"] for c in clean]
    wild = [c for c in cells if c["scatter"] != "normal" and c["runs"] >= marks["gain_runs_min"]]
    gain = [c["robust"]["width_b"] / c["plain"]["width_b"] for c in wild]
    normal_r1 = [c["robust"]["reject_1"] for c in cells if c["scatter"] == "normal"]
    plain_wild = [c["plain"]["reject_1"] for c in cells if c["scatter"] == "wild"]
    checks = {
        "robust_reject_1_normal_max": (max(normal_r1), "<=", marks["robust_reject_1_normal_max"]),
        "robust_reject_1_cell_max": (max(r1), "<=", marks["robust_reject_1_cell_max"]),
        "robust_reject_1_mean": (float(np.mean(r1)), "in",
                                 [marks["robust_reject_1_mean_low"], marks["robust_reject_1_mean_high"]]),
        "robust_coverage_cell_min": (min(cover), ">=", marks["robust_coverage_cell_min"]),
        "cost_on_normal_max": (max(cost), "<=", marks["cost_on_normal_max"]),
        "gain_on_heavy_tails_mean": (float(np.mean(gain)), "<=", marks["gain_on_heavy_tails_mean"]),
        "plain_wild_reject_1_min": (float(np.mean(plain_wild)), ">=", marks["plain_wild_reject_1_min"]),
    }
    out = {}
    for name, (value, op, mark) in checks.items():
        if op == "<=":
            ok = value <= mark
        elif op == ">=":
            ok = value >= mark
        else:
            ok = mark[0] <= value <= mark[1]
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(ok)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


def render(result: dict) -> str:
    lines = [f"# Outlying runs: salt {result['salt']}, {result['replicates']} questions per cell", ""]
    if result.get("judged"):
        j = result["judged"]
        lines += [f"**{'PASSED' if j['passed'] else 'FAILED'}** against benchmark/marks.toml "
                  f"[{result.get('marks', 'robust')}].", "",
                  "| Check | Value | Mark | |", "| --- | --- | --- | --- |"]
        for name, c in j["checks"].items():
            mark = f"{c['mark'][0]} to {c['mark'][1]}" if c["op"] == "in" else f"{c['op']} {c['mark']}"
            lines.append(f"| {name} | {c['value']:.4f} | {mark} | {'pass' if c['passed'] else 'FAIL'} |")
        lines.append("")
    lines += ["How often the true law failed its held-out test at the 1% level, the worst share of 95% "
              "intervals holding the true value, and the median width of the exponent's interval "
              "(robust over plain).", ""]
    for kind in SCATTER:
        lines += [f"## Scatter: {kind}", "",
                  "| Law | Runs | Rejected at 1%: plain | robust | Coverage: plain | robust | Width of b: robust / plain |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for c in result["cells"]:
            if c["scatter"] != kind:
                continue
            p, r = c["plain"], c["robust"]
            ratio = r["width_b"] / p["width_b"] if p["width_b"] and r["width_b"] else float("nan")
            lines.append(f"| {c['law']} | {c['runs']} | {p['reject_1']:.3f} | {r['reject_1']:.3f} | "
                         f"{min(p['coverage'].values()):.3f} | {min(r['coverage'].values()):.3f} | {ratio:.3f} |")
        lines.append("")
    lines += [f"Kepler {result['code']['commit']} (uncommitted changes: {result['code']['dirty']}), "
              f"Python {result['python']}, {result['seconds']:.0f} s.", ""]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--salt", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", action="store_true", help="judge against marks.toml")
    parser.add_argument("--marks", default="robust", help="the block of marks.toml to judge against")
    args = parser.parse_args(argv)
    began = time.time()
    cells = []
    for law in LAWS:
        for n in RUNS:
            for kind in SCATTER:
                cells.append(cell(law, n, kind, args.replicates, args.salt))
                c = cells[-1]
                print(f"{law} runs={n} {kind}: reject 1% plain {c['plain']['reject_1']:.3f} "
                      f"robust {c['robust']['reject_1']:.3f}", file=sys.stderr, flush=True)
    result = {"salt": args.salt, "replicates": args.replicates, "cells": cells, "code": _commit(),
              "python": platform.python_version(), "seconds": time.time() - began}
    if args.judge:
        marks = tomllib.loads((HERE / "marks.toml").read_text())
        result["judged"] = judge(result, marks[args.marks])
        result["marks"] = args.marks
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    args.out.with_suffix(".md").write_text(render(result))
    print(render(result))


if __name__ == "__main__":
    main()
