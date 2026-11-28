"""
How far can error bars and held-out tests be trusted, by the number of runs at each setting?

    python benchmark/calibration.py --salt 1 --replicates 1000 --out benchmark/results/calibration-look

Data are drawn from a known law, so the law is true by construction. Its held-out test should
then reject it at the nominal rate (1% of the time at the 1% level), and the 95% interval of
each of its constants should hold the true value 95% of the time. Both are counted here for
each law, each number of runs per setting and each spread, for two ways of turning runs into
error bars:

    condensed   what lattice-lab and research-loop do today (research_loop/analysis.py, itself
                lattice-lab's analysis.py with the same constants): each setting's median; the
                scatter of its runs by the median absolute deviation of log y, the larger of
                its own and the median over settings; the median's error 1.2533 s / sqrt(n),
                at least 1%; the law fitted with those errors as absolute and widened by the
                reduced chi-square when it exceeds 1; the held-out test against a chi-square,
                the errors taken as exact. With one run per setting, research-loop's path:
                an unweighted fit, and the held-out test against the residual scatter with F.
    runs        kepler.runs: each setting's mean of log y; the scatter of runs about their own
                setting's mean, pooled over settings, on N - K degrees of freedom; the law
                fitted with it, unwidened; the held-out test against F(m, N - K); the
                constants' intervals from kepler.intervals (Student's t on the same degrees
                of freedom, and an amplitude's on the log scale).

and one diagnostic, `runs-chi2`: the runs fit judged against a chi-square, as if the pooled
scatter were exact, to show how much of the difference the F distribution makes.

The laws, constants and settings are those of lattice-lab's self-check (power and logarithm
are its hardest pair). Scatter is log-normal: normal on the log scale the fits use.

Every draw comes from numpy's generator seeded by (salt, law, runs, spread, replicate), so a
salt is a fresh stream. The first look uses salt 1; a registered run uses a salt never used.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import sympy
from scipy import stats

import kepler
from kepler import LAWS, fit, fit_runs, heldout_test, intervals, predict_covariance, summarise

TRUE_LAWS = {
    "constant": {"a": 60.0},
    "logarithmic": {"a": 25.0, "b": -20.0},
    "linear": {"a": 2.5, "b": 10.0},
    "power": {"a": 27.0, "b": 0.35},
    "exponential": {"a": 20.0, "b": 0.05},
    "exponential_area": {"a": 30.0, "b": 0.0004},
}
FIT_AT = np.array([8, 10, 12, 16, 20, 24, 32], dtype=float)
HELDOUT_AT = np.array([40, 64, 128], dtype=float)
RUNS = (1, 2, 3, 4, 5, 8, 20)
SPREADS = (0.35, 0.6)
METHODS = ("condensed", "runs", "runs-chi2")
ALPHAS = (0.01, 0.05)

# research_loop/analysis.py (and lattice-lab's), as they stand today
MEDIAN_EFFICIENCY = 1.2533
MAD_SCALE = 1.4826
ERROR_FLOOR = 0.01


def truth(law: str):
    expr, symbols = LAWS[law].parametrized()
    f = sympy.lambdify([sympy.Symbol("x"), *symbols], expr, "numpy")
    args = [TRUE_LAWS[law][p] for p in LAWS[law].params]
    return lambda x: np.broadcast_to(f(np.asarray(x, dtype=float), *args), np.shape(x)).astype(float)


# -- the condensed method


def _settings(x, y):
    """Per setting: (x, median, robust spread of log y or None, n)."""
    rows = []
    for setting in np.unique(x):
        values = y[x == setting]
        logs = np.log(values)
        spread = None
        if len(values) >= 2:
            spread = float(MAD_SCALE * np.median(np.abs(logs - np.median(logs))))
        rows.append((float(setting), float(np.median(values)), spread, len(values)))
    return rows


def _pooled(rows):
    spreads = [s for _, _, s, n in rows if s is not None and n >= 2]
    return float(np.median(spreads)) if spreads else None


def _log_se(row, pooled):
    _, _, spread, n = row
    candidates = [v for v in (spread, pooled) if v is not None]
    return max(MEDIAN_EFFICIENCY * max(candidates) / math.sqrt(n), ERROR_FLOOR)


def condensed(law, x_fit, y_fit, x_new, y_new):
    """(p of the held-out test, the fit) by today's method."""
    fit_rows, new_rows = _settings(x_fit, y_fit), _settings(x_new, y_new)
    xs = np.array([r[0] for r in fit_rows])
    med = np.array([r[1] for r in fit_rows])
    if fit_rows[0][3] == 1:  # one run per setting: unweighted, judged by the residual scatter
        f = fit(law, xs, med, space="log")
        dof = f.n - f.n_constants
        centre, cov = predict_covariance(f, [r[0] for r in new_rows])
        r = np.log([row[1] for row in new_rows]) - centre
        total = cov + np.eye(len(r)) * (f.rss / dof)
        d2 = float(r @ np.linalg.solve(total, r))
        return float(stats.f.sf(d2 / len(r), len(r), dof)), f, stats.t.ppf(0.975, dof)
    pooled = _pooled(fit_rows)
    se = np.array([_log_se(row, pooled) for row in fit_rows])
    f = fit(law, xs, med, sigma=se * med, space="log", absolute_sigma=True, inflate=True)
    pooled_all = _pooled(fit_rows + new_rows)
    centre, cov = predict_covariance(f, [r[0] for r in new_rows])
    se_new = np.array([_log_se(row, pooled_all) for row in new_rows])
    r = np.log([row[1] for row in new_rows]) - centre
    total = cov + np.diag(se_new ** 2)
    d2 = float(r @ np.linalg.solve(total, r))
    return float(stats.chi2.sf(d2, len(r))), f, stats.norm.ppf(0.975)


# -- the runs method


def by_runs(law, x_fit, y_fit, x_new, y_new):
    f = fit_runs(law, summarise(x_fit, y_fit, space="log"))
    test = heldout_test(f, summarise(x_new, y_new, space="log"))
    q = stats.t.ppf(0.975, f.error_dof) if f.error_dof and f.error_dof > 0 else math.inf
    chi2_p = float(stats.chi2.sf(test.d2, test.m)) if test.d2 is not None else None
    return test.p, chi2_p, f, q


def covers(f, law, q) -> list[bool]:
    """Today: each constant +- q stderr."""
    true = TRUE_LAWS[law]
    return [abs(v - true[name]) <= q * e for name, v, e in zip(f.param_names, f.params, f.stderr)]


def covers_new(f, law) -> list[bool]:
    """kepler.intervals: amplitudes on the log scale, the rest +- t stderr."""
    true, found = TRUE_LAWS[law], intervals(f)
    return [found[name][0] <= true[name] <= found[name][1] for name in f.param_names]


def cell(law: str, n: int, spread_index: int, replicates: int, salt: int) -> dict:
    curve = truth(law)
    spread = SPREADS[spread_index]
    law_index = list(TRUE_LAWS).index(law)
    rejects = {m: {a: 0 for a in ALPHAS} for m in METHODS}
    tested = {m: 0 for m in METHODS}
    coverage = {m: np.zeros(len(LAWS[law].params)) for m in ("condensed", "runs")}
    fitted = {m: 0 for m in ("condensed", "runs")}
    x_fit, x_new = np.repeat(FIT_AT, n), np.repeat(HELDOUT_AT, n)
    for replicate in range(replicates):
        rng = np.random.default_rng([salt, law_index, n, spread_index, replicate])
        y_fit = curve(x_fit) * np.exp(spread * rng.standard_normal(len(x_fit)))
        y_new = curve(x_new) * np.exp(spread * rng.standard_normal(len(x_new)))
        p, f, q = condensed(law, x_fit, y_fit, x_new, y_new)
        p_runs, p_chi2, f_runs, q_runs = by_runs(law, x_fit, y_fit, x_new, y_new)
        for method, value in (("condensed", p), ("runs", p_runs), ("runs-chi2", p_chi2)):
            if value is not None and math.isfinite(value):
                tested[method] += 1
                for a in ALPHAS:
                    rejects[method][a] += value < a
        for method, fitted_law, quantile in (("condensed", f, q), ("runs", f_runs, q_runs)):
            if fitted_law.success and all(math.isfinite(e) for e in fitted_law.stderr):
                fitted[method] += 1
                if method == "condensed":
                    coverage[method] += covers(fitted_law, law, quantile)
                else:
                    coverage[method] += covers_new(fitted_law, law)
    return {
        "law": law,
        "runs": n,
        "spread": spread,
        "replicates": replicates,
        "tested": tested,
        "reject": {m: {str(a): rejects[m][a] / max(tested[m], 1) for a in ALPHAS} for m in METHODS},
        "coverage": {
            m: dict(zip(LAWS[law].params, (coverage[m] / max(fitted[m], 1)).tolist()))
            for m in coverage
        },
    }


def _commit() -> dict:
    here = Path(__file__).resolve().parent
    head = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True)
    return {"commit": head.stdout.strip() or None, "dirty": bool(dirty.stdout.strip())}


def judge(result: dict, marks: dict) -> dict:
    """The registered run against benchmark/marks.toml [calibration]."""
    cells = result["cells"]
    r1 = [c["reject"]["runs"]["0.01"] for c in cells]
    r5 = [c["reject"]["runs"]["0.05"] for c in cells]
    cover = [v for c in cells for v in c["coverage"]["runs"].values()]
    today3 = [c["reject"]["condensed"]["0.01"] for c in cells if c["runs"] == 3]
    mean = lambda v: float(np.mean(v))  # noqa: E731
    checks = {
        "reject_1_cell_max": (max(r1), "<=", marks["reject_1_cell_max"]),
        "reject_1_mean": (mean(r1), "in", [marks["reject_1_mean_low"], marks["reject_1_mean_high"]]),
        "reject_5_cell_max": (max(r5), "<=", marks["reject_5_cell_max"]),
        "reject_5_mean": (mean(r5), "in", [marks["reject_5_mean_low"], marks["reject_5_mean_high"]]),
        "coverage_cell_min": (min(cover), ">=", marks["coverage_cell_min"]),
        "coverage_mean_min": (mean(cover), ">=", marks["coverage_mean_min"]),
        "today_3_runs_reject_1_min": (mean(today3), ">=", marks["today_3_runs_reject_1_min"]),
    }
    out = {}
    for name, (value, op, mark) in checks.items():
        passed = {"<=": lambda: value <= mark, ">=": lambda: value >= mark,
                  "in": lambda: mark[0] <= value <= mark[1]}[op]()
        out[name] = {"value": value, "op": op, "mark": mark, "passed": bool(passed)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


def render(result: dict) -> str:
    lines = [f"# Calibration: salt {result['salt']}, {result['replicates']} questions per cell", ""]
    if result.get("judged"):
        j = result["judged"]
        lines += [f"**{'PASSED' if j['passed'] else 'FAILED'}** against benchmark/marks.toml [calibration].", "",
                  "| Check | Value | Mark | |", "| --- | --- | --- | --- |"]
        for name, c in j["checks"].items():
            mark = f"{c['mark'][0]} to {c['mark'][1]}" if c["op"] == "in" else f"{c['op']} {c['mark']}"
            lines.append(f"| {name} | {c['value']:.4f} | {mark} | {'pass' if c['passed'] else 'FAIL'} |")
        lines.append("")
    lines += [
        "The share of questions in which a TRUE law failed its held-out test (it should be the "
        "level itself), and the worst share of 95% intervals of its constants that held the "
        "true value (it should be 0.95).",
        "",
    ]
    for spread in SPREADS:
        lines += [f"## Spread {spread} (log-normal)", ""]
        lines += [
            "| Law | Runs | Rejected at 1%: today | new | new, chi-square | Rejected at 5%: today "
            "| new | Coverage: today | new |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for c in result["cells"]:
            if c["spread"] != spread:
                continue
            r1, r5 = c["reject"], c["reject"]
            cover = {m: min(c["coverage"][m].values()) for m in c["coverage"]}
            lines.append(
                f"| {c['law']} | {c['runs']} | {r1['condensed']['0.01']:.3f} | "
                f"{r1['runs']['0.01']:.3f} | {r1['runs-chi2']['0.01']:.3f} | "
                f"{r5['condensed']['0.05']:.3f} | {r5['runs']['0.05']:.3f} | "
                f"{cover['condensed']:.3f} | {cover['runs']:.3f} |"
            )
        lines.append("")
    lines += ["## By number of runs, averaged over the laws and both spreads", ""]
    lines += ["| Runs | Rejected at 1%: today | new | new, chi-square | Rejected at 5%: today | new |",
              "| --- | --- | --- | --- | --- | --- |"]
    for n in RUNS:
        cells = [c for c in result["cells"] if c["runs"] == n]

        def mean(method, alpha):
            return float(np.mean([c["reject"][method][alpha] for c in cells]))

        lines.append(f"| {n} | {mean('condensed', '0.01'):.4f} | {mean('runs', '0.01'):.4f} | "
                     f"{mean('runs-chi2', '0.01'):.4f} | {mean('condensed', '0.05'):.4f} | "
                     f"{mean('runs', '0.05'):.4f} |")
    lines += ["", f"Kepler {result['code']['commit']} (uncommitted changes: {result['code']['dirty']}), "
              f"Python {result['python']}, {result['seconds']:.0f} s.", ""]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--salt", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True, help="path without extension")
    parser.add_argument("--laws", nargs="*", default=list(TRUE_LAWS))
    parser.add_argument("--judge", action="store_true", help="judge against marks.toml [calibration]")
    args = parser.parse_args(argv)
    start = time.time()
    cells = []
    for law in args.laws:
        for n in RUNS:
            for s in range(len(SPREADS)):
                cells.append(cell(law, n, s, args.replicates, args.salt))
                print(f"{law} runs={n} spread={SPREADS[s]}: "
                      f"{cells[-1]['reject']['condensed']['0.01']:.3f} -> {cells[-1]['reject']['runs']['0.01']:.3f}",
                      file=sys.stderr, flush=True)
    result = {
        "salt": args.salt,
        "replicates": args.replicates,
        "fit_at": FIT_AT.tolist(),
        "heldout_at": HELDOUT_AT.tolist(),
        "true_laws": TRUE_LAWS,
        "cells": cells,
        "code": _commit(),
        "kepler_version": kepler.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seconds": time.time() - start,
    }
    if args.judge:
        marks = tomllib.loads((Path(__file__).resolve().parent / "marks.toml").read_text())
        result["judged"] = judge(result, marks["calibration"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    args.out.with_suffix(".md").write_text(render(result))
    print(render(result))


if __name__ == "__main__":
    main()
