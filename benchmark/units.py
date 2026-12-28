"""
Units: does Kepler say the same of the same measurements in another unit, and does it still accept
what it should and refuse what it should?

    python benchmark/units.py --salt 81 --replicates 40 --out benchmark/results/units-look

Three questions, each on data drawn from a known law (kepler.solve says why there was a doubt).

1. **The same answer.** A question is a true law, a design, a scale and a noise; the runs are drawn
   once and read in ten units of x and y (UNITS), and what is said of them is compared with what is
   said in the first: which law is ranked first and which are refused, each law's curve and band at
   the settings (in its own standard errors), BIC differences, the chance of the held-out test, the
   chance of lack of fit. By fit_runs with varying scatter, and by kepler.fit without errors.
2. **True laws accepted.** How often a true law that the design determines is refused, in any unit.
3. **Nonsense refused.** Fits with a constant that the data do not reach, or that imitate another law:
   how often one is accepted, in any unit.

The same script runs on an earlier version of Kepler (PYTHONPATH), for what this was like before; the
report names the version that ran.

Draws are seeded by (salt, part, cell, replicate).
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

import kepler
from kepler import LAWS, fit, fit_runs, heldout_test, lack_of_fit, predict, rank, summarise

HERE = Path(__file__).resolve().parent

# x and y times these: the first is the data as drawn
UNITS = ((1.0, 1.0), (1.0, 1e-19), (1.0, 1e-9), (1.0, 1e6), (1.0, 1e19), (1e-15, 1.0), (1e-3, 1.0), (1e9, 1.0),
         (1e-9, 1e12), (1e15, 1e-12))
LISTED = ("constant", "logarithmic", "linear", "power", "exponential", "exponential_area", "shifted_power",
          "relaxation", "logistic")
WIDE = np.array([2.0, 3, 4, 6, 9, 13, 18, 26, 37, 50])
NARROW = np.array([8.0, 10, 12, 16, 20, 24, 32])
TRUTHS = {
    "constant": lambda x: np.full(len(x), 20.0),
    "logarithmic": lambda x: 25 * np.log(x) + 20,
    "linear": lambda x: 2.5 * x + 10,
    "power": lambda x: 27 * x ** 0.35,
    "exponential": lambda x: 100 * np.exp(-0.05 * x),
    "exponential_area": lambda x: 30 * np.exp(0.0004 * x ** 2),
    "shifted_power": lambda x: 12 + 40 / x,
    "relaxation": lambda x: 60 - 55 * np.exp(-x / 15),
    "logistic": lambda x: 80 / (1 + np.exp(-(x - 15) / 6)),
}
SCATTER = {"share of y": lambda m, s, rng: m * np.exp(s * rng.standard_normal(len(m))),
           "the same everywhere": lambda m, s, rng: m + s * np.median(m) * rng.standard_normal(len(m))}
YEARS = 2000.0 + np.arange(21.0)


def read(x, y, new_x, new_y, space: str, how: str) -> dict:
    """What Kepler says of these runs: a row a law, and the law it ranks first."""
    rows, fits = {}, []
    runs, new = summarise(x, y, space), summarise(new_x, new_y, space)
    for law in LISTED:
        try:
            f = (fit_runs(law, runs, varying=True) if how == "runs" else fit(law, runs.x, runs.y, space=space))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            rows[law] = {"raised": type(exc).__name__}
            continue
        fits.append(f)
        rows[law] = {"sound": bool(f.success and not f.ill_conditioned), "bic": f.bic}
        if not rows[law]["sound"]:
            continue
        centre, low, high = predict(f, runs.x)
        rows[law].update(centre=centre, low=low, high=high)
        if how == "runs":
            try:
                p = heldout_test(f, new).p
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                p = math.nan  # a crash where another unit gives a number is a difference
            lack = lack_of_fit(f, runs)
            rows[law].update(heldout=p, lack=None if lack is None else lack.p)
    best = rank(fits).best if fits else None
    return {"laws": rows, "best": best.name if best else None}


def compare(one: dict, other: dict, u: float, space: str) -> dict:
    """How far two readings of the same runs differ; `other` in a unit of y `u` times smaller."""
    on = np.log if space == "log" else (lambda v: v)
    out = {"laws": 0, "refused_otherwise": 0, "curve": 0.0, "band": 0.0, "chance": 0.0,
           "best": one["best"] != other["best"]}
    for law, a in one["laws"].items():
        b = other["laws"][law]
        out["laws"] += 1
        if a.get("sound") != b.get("sound"):
            out["refused_otherwise"] += 1
            continue
        if not a.get("sound"):
            continue
        with np.errstate(all="ignore"):
            half = np.abs(on(a["high"]) - on(a["low"])) / 4
            curve = float(np.max(np.abs(on(b["centre"] / u) - on(a["centre"])) / half))
            band = float(np.max(np.abs((on(b["high"] / u) - on(b["low"] / u)) / (4 * half) - 1)))
        out["curve"] = max(out["curve"], curve if math.isfinite(curve) else math.inf)
        out["band"] = max(out["band"], band if math.isfinite(band) else math.inf)
        for key in ("heldout", "lack"):
            if a.get(key) is not None:
                off = abs(a[key] - b[key]) if b.get(key) is not None else math.inf
                out["chance"] = max(out["chance"], off if math.isfinite(off) else math.inf)
    return out


def same_answer(salt: int, replicates: int) -> list[dict]:
    cells = []
    for i, (law, noise, how) in enumerate((law, noise, how) for law in TRUTHS for noise in SCATTER
                                          for how in ("runs", "values")):
        told = {"law": law, "scatter": noise, "how": how, "questions": 0, "readings": 0, "laws": 0,
                "best_otherwise": 0, "refused_otherwise": 0, "curve_off": 0, "band_off": 0, "chance_off": 0,
                "true_refused": 0, "curve_most": 0.0, "band_most": 0.0, "chance_most": 0.0}
        for replicate in range(replicates):
            rng = np.random.default_rng([salt, 1, i, replicate])
            grid = WIDE if replicate % 2 else NARROW
            n, spread = int(rng.integers(3, 9)), float(rng.choice([0.03, 0.1, 0.2]))
            x, new_x = np.repeat(grid, n), np.repeat([70.0, 110.0], n)
            y, new_y = (SCATTER[noise](TRUTHS[law](v), spread, rng) for v in (x, new_x))
            positive = np.all(y > 0) and np.all(new_y > 0)
            space = "log" if positive and rng.random() < 0.5 else "linear"
            told["questions"] += 1
            first = None
            for l, u in UNITS:
                seen = read(x * l, y * u, new_x * l, new_y * u, space, how)
                told["true_refused"] += not seen["laws"][law].get("sound", False)
                if first is None:
                    first = seen
                    continue
                d = compare(first, seen, u, space)
                told["readings"] += 1
                told["laws"] += d["laws"]
                told["best_otherwise"] += d["best"]
                told["refused_otherwise"] += d["refused_otherwise"]
                told["curve_off"] += d["curve"] > 1e-3
                told["band_off"] += d["band"] > 1e-3
                told["chance_off"] += d["chance"] > 1e-3
                for key in ("curve", "band", "chance"):
                    told[f"{key}_most"] = max(told[f"{key}_most"], d[key])
        cells.append(told)
    return cells


def _nonsense(name: str, rng):
    """(law, x, y, starting constants or None) of a fit that nobody should be told is sound."""
    if name == "a decay over before the first measurement":
        return "relaxation", YEARS, 4 * (1 + 0.01 * rng.standard_normal(21)), [4.0, 1.0, 11.0]
    if name == "an algebraic decay that imitates an exponential one":
        x = np.linspace(0.0, 40.0, 15)
        return "algebraic_relaxation", x, 2 + 5 * np.exp(-x / 9) + 0.05 * rng.standard_normal(15), None
    if name == "a logistic without a top":
        return "logistic", WIDE, 3 * np.exp(0.02 * WIDE) * np.exp(0.02 * rng.standard_normal(10)), None
    if name == "a shifted power that imitates a logarithm":
        return "shifted_power", WIDE, 25 * np.log(WIDE) + 60 + 0.05 * rng.standard_normal(10), None
    if name == "a relaxation of data that never vary":
        return "relaxation", WIDE, np.full(10, 7.0), None
    raise KeyError(name)


NONSENSE = ("a decay over before the first measurement", "an algebraic decay that imitates an exponential one",
            "a logistic without a top", "a shifted power that imitates a logarithm",
            "a relaxation of data that never vary")
# constants that go with y's unit, and with x's
OF_Y = {"relaxation": (0, 1)}
OF_X = {"relaxation": (2,)}


def nonsense(salt: int, replicates: int) -> list[dict]:
    """Accepted: called sound at all of data that never vary, and of the others with a constant whose
    error is more than a hundred times its own size."""
    cells = []
    for i, name in enumerate(NONSENSE):
        told = {"what": name, "fits": 0, "accepted": 0, "otherwise": 0}
        for replicate in range(replicates):
            law, x, y, start = _nonsense(name, np.random.default_rng([salt, 3, i, replicate]))
            first = None
            for l, u in UNITS:
                p0 = None
                if start is not None:
                    p0 = [v * (u if k in OF_Y[law] else l if k in OF_X[law] else 1.0) for k, v in enumerate(start)]
                f = fit(law, x * l, y * u, p0=p0)
                sound = f.success and not f.ill_conditioned
                wild = any(not math.isfinite(e) or e > 100 * abs(v) for v, e in zip(f.params, f.stderr))
                told["fits"] += 1
                told["accepted"] += bool(sound and (wild or np.ptp(y) == 0))
                first = sound if first is None else first
                told["otherwise"] += sound != first
        cells.append(told)
    return cells


def summary(result: dict) -> dict:
    same, odd = result["same"], result["nonsense"]
    total = lambda key, rows=same: sum(c[key] for c in rows)  # noqa: E731
    readings, laws = max(total("readings"), 1), max(total("laws"), 1)
    return {
        "best_otherwise": total("best_otherwise") / readings,
        "refused_otherwise": total("refused_otherwise") / laws,
        "curve_off": total("curve_off") / readings,
        "band_off": total("band_off") / readings,
        "chance_off": total("chance_off") / readings,
        "true_refused": total("true_refused") / max(total("questions") * len(UNITS), 1),
        "nonsense_accepted": total("accepted", odd) / max(total("fits", odd), 1),
        "nonsense_otherwise": total("otherwise", odd) / max(total("fits", odd), 1),
    }


def judge(result: dict, marks: dict) -> dict:
    s = result["summary"]
    checks = {k: {"value": s[k], "mark": marks[f"{k}_max"], "passed": bool(s[k] <= marks[f"{k}_max"])} for k in s}
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def _version() -> str:
    """The commit of the Kepler that runs, which need not be this script's."""
    tree = Path(kepler.__file__).resolve().parents[2]
    git = lambda *args: subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True)  # noqa: E731
    changed = git("status", "--porcelain", "--untracked-files=no", "--", "src").stdout.strip()
    return (git("rev-parse", "HEAD").stdout.strip() or "unknown") + (" with changes" if changed else "")


def render(result: dict) -> str:
    share = lambda v: f"{v:.2%}"  # noqa: E731
    words = {
        "best_otherwise": "another law ranked first", "refused_otherwise": "a law refused in one unit only",
        "curve_off": "a law's curve off by over a thousandth of its standard error",
        "band_off": "a band wider or narrower by over a thousandth",
        "chance_off": "a chance (held out, lack of fit) off by over 0.001",
        "true_refused": "the true law refused", "nonsense_accepted": "nonsense accepted",
        "nonsense_otherwise": "nonsense judged otherwise than in the first unit",
    }
    lines = ["# The same measurements in ten units", "",
             f"Kepler {result['commit']}, Python {result['python']}, salt {result['salt']}, "
             f"{result['replicates']} questions a cell, {result['seconds']:.0f} s.", "",
             "| | Share |", "| --- | --- |",
             *(f"| {words[k]} | {share(v)} |" for k, v in result["summary"].items()), ""]
    if "judged" in result:
        verdict = "PASSED" if result["judged"]["passed"] else "FAILED"
        lines += [f"**{verdict}** against benchmark/marks.toml [units].", "", "| Check | Value | Mark | |",
                  "| --- | --- | --- | --- |",
                  *(f"| {k} | {c['value']:.4f} | <= {c['mark']} | {'pass' if c['passed'] else 'FAIL'} |"
                    for k, c in result["judged"]["checks"].items()), ""]
    lines += ["## The same answer", "",
              "Each question read in ten units; differences from the first reading.", "",
              "| True law | Scatter | Read by | Questions | Best otherwise | Refused otherwise | Curve, most (s.e.) | "
              "Band, most | Chance, most | True law refused |", "| --- " * 10 + "|"]
    for c in result["same"]:
        lines.append(
            f"| {c['law']} | {c['scatter']} | {'fit_runs' if c['how'] == 'runs' else 'fit'} | {c['questions']} | "
            f"{c['best_otherwise']} of {c['readings']} | {c['refused_otherwise']} of {c['laws']} | "
            f"{c['curve_most']:.1e} | {c['band_most']:.1e} | {c['chance_most']:.1e} | "
            f"{c['true_refused']} of {c['questions'] * len(UNITS)} |")
    lines += ["", "## Nonsense", "", "| What | Accepted | Judged otherwise in another unit |", "| --- | --- | --- |"]
    for c in result["nonsense"]:
        lines.append(f"| {c['what']} | {c['accepted']} of {c['fits']} | {c['otherwise']} of {c['fits']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--salt", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=40)
    parser.add_argument("--judge", action="store_true", help="against marks.toml [units]")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    unknown = [law for law in LISTED if law not in LAWS]
    if unknown:
        parser.error(f"no such law: {unknown}")
    marks = tomllib.loads((HERE / "marks.toml").read_text())["units"] if args.judge else None
    began = time.time()
    result = {"commit": _version(), "python": platform.python_version(), "salt": args.salt,
              "replicates": args.replicates, "units": UNITS,
              "same": same_answer(args.salt, args.replicates), "nonsense": nonsense(args.salt, args.replicates)}
    result["summary"] = summary(result)
    result["seconds"] = time.time() - began
    if args.judge:
        result["judged"] = judge(result, marks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    finite = json.loads(json.dumps(result, default=float), parse_constant=lambda _: None)
    args.out.with_suffix(".json").write_text(json.dumps(finite, indent=1) + "\n")
    args.out.with_suffix(".md").write_text(render(result))
    print(render(result))
    return 0 if not args.judge or result["judged"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
