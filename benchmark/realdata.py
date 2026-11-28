"""
Kepler on real data with known answers (benchmark/datasets.py says what and why).

    python benchmark/realdata.py --out benchmark/results/realdata

    certified   each NIST problem fitted from both of NIST's starting values; scored by the
                log relative error (LRE: the number of correct significant digits, at most 11)
                of every constant and every standard error against NIST's certified values,
                and whether a fit that misses says so
    law         every candidate law fitted to each set and ranked by BIC with Kepler's Occam
                window, in log space (every value is positive); scored by whether the known law
                comes first and whether its known constants lie in their 95% intervals
    constant    each series of measurements fitted as a constant (kepler.runs: mean, pooled
                scatter, Student's t); scored by whether the 95% interval holds the true value.
                Where the runs come in groups (Michelson's five experiments), the groups are
                also tested against one another (lack of fit) and for equal scatter

The candidates for the law part are the same for every set: Kepler's growth laws, three more
from its library (logistic, shifted power, relaxation) and Michaelis and Menten's law, which
the library lacks and which is offered here as one more shape.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

import kepler
from kepler import GROWTH_LAWS, LAWS, Law, fit, fit_runs, intervals, lack_of_fit, rank, summarise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import datasets  # noqa: E402

DIGITS = 11.0  # NIST certifies 11 significant digits


def lre(value: float, certified: float) -> float:
    """Correct significant digits of `value` against `certified`, from 0 to 11."""
    if not math.isfinite(value):
        return 0.0
    if value == certified:
        return DIGITS
    error = abs(value - certified) / abs(certified) if certified != 0 else abs(value)
    return float(min(DIGITS, max(0.0, -math.log10(error))))


# -- NIST problems


def parse_nist(text: str) -> dict:
    lines = text.splitlines()
    out = {"observed": "Observed Data" in text, "generated": "Generated Data" in text}
    level = re.search(r"(Lower|Average|Higher) Level of Difficulty", text)
    out["difficulty"] = level.group(1).lower() if level else None
    # the model: from "y =" or "y  =" after "Model:" to the first blank line
    start = next(i for i, line in enumerate(lines) if line.startswith("Model:"))
    model, collecting = [], False
    for line in lines[start:]:
        body = line.strip()
        if re.match(r"^(y|log\[y\])\s*=", body):
            collecting = True
            out["log_response"] = body.startswith("log[y]")
            body = body.split("=", 1)[1]
        if collecting:
            if not body:
                break
            model.append(body)
    formula = " ".join(model)
    formula = re.sub(r"\+\s*e\s*$", "", formula.strip()).strip()
    formula = formula.replace("[", "(").replace("]", ")").replace("arctan", "atan")
    out["formula"] = formula
    params, start1, start2, certified, sd = [], [], [], [], []
    for line in lines:
        m = re.match(r"^\s*(b\d+)\s*=\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", line)
        if m:
            params.append(m.group(1))
            start1.append(float(m.group(2)))
            start2.append(float(m.group(3)))
            certified.append(float(m.group(4)))
            sd.append(float(m.group(5)))
    out.update(params=params, start1=start1, start2=start2, certified=certified, sd=sd)
    rss = re.search(r"Residual Sum of Squares:\s+(\S+)", text)
    out["rss"] = float(rss.group(1)) if rss else None
    # the data: rows after the line that begins with "Data:" and names y and x
    begin = max(i for i, line in enumerate(lines) if re.match(r"^Data:\s+y\s+x", line))
    out["variables"] = lines[begin].split()[2:]  # x, or x1 and x2
    rows = [line.split() for line in lines[begin + 1:] if line.strip()]
    out["y"] = [float(r[0]) for r in rows]
    columns = {v: [float(r[i + 1]) for r in rows] for i, v in enumerate(out["variables"])}
    out["x"] = columns["x"] if out["variables"] == ["x"] else columns
    if out.get("log_response"):  # log y = g: the law for y is exp(g), fitted in log space
        out["formula"] = f"exp({out['formula']})"
    return out


def certified_part() -> list[dict]:
    results = []
    for name in datasets.NIST_NAMES:
        problem = parse_nist(datasets.nist_file(name))
        start_values = {1: problem["start1"], 2: problem["start2"]}
        entry = {"name": name, "difficulty": problem["difficulty"],
                 "observed": problem["observed"], "formula": problem["formula"],
                 "n": len(problem["y"]), "constants": len(problem["params"]), "starts": {}}
        for which, start in start_values.items():
            law = Law(name, problem["formula"], tuple(problem["params"]), "NIST StRD",
                      lambda x=None, y=None, s=start: list(s),
                      variables=tuple(problem["variables"]))
            space = "log" if problem.get("log_response") else "linear"
            began = time.time()
            try:
                result = fit(law, problem["x"], problem["y"], space=space, p0=start)
            except Exception as exc:  # a crash is a failure to report, not to hide
                entry["starts"][which] = {"error": f"{type(exc).__name__}: {exc}", "flagged": True,
                                          "constants_lre": 0.0, "stderr_lre": 0.0, "silent": False}
                continue
            c_lre = [lre(v, c) for v, c in zip(result.params, problem["certified"])]
            s_lre = [lre(v, c) for v, c in zip(result.stderr, problem["sd"])]
            flagged = (not result.success) or result.ill_conditioned
            entry["starts"][which] = {
                "constants_lre": min(c_lre),
                "stderr_lre": min(s_lre),
                "rss_lre": lre(result.rss, problem["rss"]) if problem["rss"] else None,
                "flagged": bool(flagged),
                "silent": bool(min(c_lre) < 4.0 and not flagged),
                "message": result.message[:160],
                "seconds": time.time() - began,
            }
        results.append(entry)
    return results


# -- laws with known answers


def _michaelis_menten_guess(x=None, y=None):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    top = float(np.max(y))
    half = float(x[np.argmin(np.abs(y - top / 2))]) if len(x) else 1.0
    return [top, half if half > 0 else float(np.median(x)) or 1.0]


MICHAELIS_MENTEN = Law("michaelis_menten", "a*x/(b + x)", ("a", "b"),
                       "Michaelis and Menten's saturation law", _michaelis_menten_guess)
CANDIDATES = (*GROWTH_LAWS, "logistic", "shifted_power", "relaxation", "michaelis_menten")


def _candidate(name):
    return MICHAELIS_MENTEN if name == "michaelis_menten" else name


def law_part() -> list[dict]:
    results = []
    for name, spec in datasets.LAW_SETS.items():
        rows = datasets.table(name)
        x = np.array([r["x"] for r in rows])
        y = np.array([r["y"] for r in rows])
        space = "log" if np.all(y > 0) else "linear"
        fits = [fit(_candidate(c), x, y, space=space) for c in CANDIDATES]
        ranking = rank(fits)
        known = spec["known"]
        order = [e.name for e in ranking.entries]
        known_fit = next(f for f in fits if f.name == known["law"])
        found = intervals(known_fit) if known_fit.success else {}
        checks = {}
        for constant, value in known["constants"].items():
            low, high = found.get(constant, (math.nan, math.nan))
            checks[constant] = {"known": value, "fitted": known_fit.value(constant),
                                "stderr": known_fit.error(constant), "low": low, "high": high,
                                "inside": bool(low <= value <= high)}
        results.append({
            "name": name, "title": spec["title"], "n": len(rows), "space": space,
            "known_law": known["law"], "expected": spec["expected"],
            "first": ranking.best.name if ranking.best else None,
            "known_first": bool(ranking.best and ranking.best.name == known["law"]),
            "known_position": order.index(known["law"]) + 1 if known["law"] in order else None,
            "ranking": [{"law": e.name, "delta_bic": e.delta_bic, "eligible": e.eligible,
                         "reason": e.reason} for e in ranking.entries],
            "known_fit": {"params": dict(zip(known_fit.param_names, known_fit.params)),
                          "stderr": dict(zip(known_fit.param_names, known_fit.stderr)),
                          "intervals": found, "residual_sd": math.sqrt(known_fit.rss / known_fit.dof)
                          if known_fit.success and known_fit.dof > 0 else None},
            "constants": checks,
        })
    return results


# -- constants measured again and again


def constant_part() -> list[dict]:
    results = []
    for name, spec in datasets.CONSTANT_SETS.items():
        rows = datasets.table(name)
        y = np.array([r["y"] for r in rows])
        together = fit_runs("constant", summarise(np.zeros(len(y)), y))
        low, high = intervals(together)["a"]
        entry = {
            "name": name, "title": spec["title"], "n": len(y), "true": spec["true"],
            "expected": spec["expected"], "mean": together.value("a"),
            "stderr": together.error("a"), "low": low, "high": high,
            "inside": bool(low <= spec["true"] <= high), "median": float(np.median(y)),
            "misses_by": (spec["true"] - together.value("a")) / together.error("a"),
        }
        robust = fit_runs("constant", summarise(np.zeros(len(y)), y, robust=True))
        r_low, r_high = intervals(robust)["a"]
        entry["robust"] = {
            "value": robust.value("a"), "stderr": robust.error("a"), "low": r_low, "high": r_high,
            "inside": bool(r_low <= spec["true"] <= r_high), "scale": robust.robust_scale,
            "misses_by": (spec["true"] - robust.value("a")) / robust.error("a"),
        }
        groups = np.array([r["group"] for r in rows])
        if len(set(groups)) > 1:
            runs = summarise(groups, y)
            by_group = fit_runs("constant", runs)
            lof = lack_of_fit(by_group, runs)
            same = runs.homogeneity()
            entry["groups"] = {
                "count": runs.settings,
                "means": runs.centre.tolist(),
                "lack_of_fit": None if lof is None else {"F": lof.statistic, "df1": lof.df1,
                                                         "df2": lof.df2, "p": lof.p},
                "equal_scatter": None if same is None else {"chi2": same.statistic, "p": same.p,
                                                            "ratio": same.ratio},
            }
        results.append(entry)
    return results


def judge_certified(results: list[dict], marks: dict) -> dict:
    worst_c = min(r["starts"][2]["constants_lre"] for r in results)
    worst_s = min(r["starts"][2]["stderr_lre"] for r in results)
    silent = sum(s["silent"] for r in results for s in r["starts"].values())
    checks = {
        "constants_lre": {"value": worst_c, "mark": marks["constants_lre"], "passed": worst_c >= marks["constants_lre"]},
        "stderr_lre": {"value": worst_s, "mark": marks["stderr_lre"], "passed": worst_s >= marks["stderr_lre"]},
        "silent_failures": {"value": silent, "mark": marks["silent_failures"],
                            "passed": silent <= marks["silent_failures"]},
    }
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def _code() -> dict:
    head = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True)
    return {"commit": head.stdout.strip() or None, "dirty": bool(dirty.stdout.strip())}


def render(result: dict) -> str:
    j = result["certified_judged"]
    lines = ["# Kepler on real data with known answers", "",
             f"Kepler {result['code']['commit']}" + (" (with uncommitted changes)" if result["code"]["dirty"] else "")
             + f", Python {result['python']}, {result['seconds']:.0f} s.", "",
             "## Certified fits (NIST StRD, nonlinear regression)", "",
             f"**{'PASSED' if j['passed'] else 'FAILED'}** against benchmark/marks.toml [certified].", "",
             "| Check | Value | Mark | |", "| --- | --- | --- | --- |"]
    for name, c in j["checks"].items():
        op = "<=" if name == "silent_failures" else ">="
        lines.append(f"| {name} | {c['value']:.2f} | {op} {c['mark']} | {'pass' if c['passed'] else 'FAIL'} |"
                     if isinstance(c["value"], float) else
                     f"| {name} | {c['value']} | {op} {c['mark']} | {'pass' if c['passed'] else 'FAIL'} |")
    lines += ["", "Digits right (LRE, at most 11) of the worst constant and the worst standard error; "
              "*flagged* means the fit said it had failed.", "",
              "| Problem | Difficulty | Data | Start 1: constants | errors | flagged | Start 2: constants | errors | flagged |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in result["certified"]:
        s1, s2 = r["starts"][1], r["starts"][2]
        def cell(s):
            mark = " **silent**" if s.get("silent") else ""
            return f"{s['constants_lre']:.1f}{mark} | {s['stderr_lre']:.1f} | {'yes' if s['flagged'] else ''}"
        data = "observed" if r["observed"] else "generated"
        lines.append(f"| {r['name']} | {r['difficulty']} | {data} | {cell(s1)} | {cell(s2)} |")
    lines += ["", "## Laws with known answers", "",
              "| Set | n | Known law | First by BIC | Known law's place | Known constants in their 95% interval |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in result["law"]:
        consts = "; ".join(f"{k} = {v['known']}: fitted {v['fitted']:.5g} [{v['low']:.5g}, {v['high']:.5g}] "
                           f"{'yes' if v['inside'] else 'NO'}" for k, v in r["constants"].items()) or "-"
        lines.append(f"| {r['name']} | {r['n']} | {r['known_law']} | {r['first']} | {r['known_position']} | {consts} |")
    lines += ["", "What was expected, written before the run (benchmark/datasets.py):", ""]
    for r in result["law"]:
        lines.append(f"- **{r['name']}**: {r['expected']}")
    lines += ["", "## Constants measured again and again", "",
              "| Series | n | True | Mean and 95% interval | Holds it | Misses by (s.e.) | Robust (Huber) and 95% interval | Holds it | Misses by (s.e.) | Median |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in result["constant"]:
        rb = r.get("robust") or {}
        robust = (f"{rb['value']:.4g} [{rb['low']:.4g}, {rb['high']:.4g}] | {'yes' if rb['inside'] else 'NO'} | "
                  f"{rb['misses_by']:+.1f}") if rb else "- | - | -"
        lines.append(f"| {r['name']} | {r['n']} | {r['true']} | {r['mean']:.4g} [{r['low']:.4g}, {r['high']:.4g}] | "
                     f"{'yes' if r['inside'] else 'NO'} | {r['misses_by']:+.1f} | {robust} | {r['median']:.4g} |")
    for r in result["constant"]:
        g = r.get("groups")
        if g:
            lof, same = g["lack_of_fit"], g["equal_scatter"]
            lines += ["", f"{r['name']}: {g['count']} groups with means "
                      f"{', '.join(f'{m:.1f}' for m in g['means'])}; the groups differ beyond their runs' "
                      f"scatter with F = {lof['F']:.2f} on ({lof['df1']}, {lof['df2']}), p = {lof['p']:.2g}; "
                      f"equal scatter: p = {same['p']:.2g} (largest over smallest standard deviation "
                      f"{same['ratio']:.2f})."]
    lines += ["", "What was expected, written before the run:", ""]
    for r in result["constant"]:
        lines.append(f"- **{r['name']}**: {r['expected']}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    marks = tomllib.loads((HERE / "marks.toml").read_text())
    began = time.time()
    result = {"certified": certified_part(), "law": law_part(), "constant": constant_part()}
    result["certified_judged"] = judge_certified(result["certified"], marks["certified"])
    result.update(code=_code(), kepler_version=kepler.__version__, python=platform.python_version(),
                  numpy=np.__version__, seconds=time.time() - began)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1, default=float))
    args.out.with_suffix(".md").write_text(render(result))
    print(render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
