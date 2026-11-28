"""
The benchmark's real data: where each set comes from, what is known about it independently of
the data, and how it is read.

    python benchmark/datasets.py fetch     download every source, record its checksum (first
                                           time) or check it (after), and write the tables
    python benchmark/datasets.py list      what is in the benchmark

Three parts.

    certified   NIST's Statistical Reference Datasets for nonlinear regression (27 problems,
                most of them real measurements, some generated). The known answer is NIST's
                certified constants and standard errors, computed to 11 digits.
    law         real measurements of something whose law is known from outside these data:
                Kepler's third law for the planets and for Jupiter's moons, a capacitor's
                exponential discharge, Newton's law of cooling (which its collector chose to
                show is only an approximation), and Michaelis and Menten's law for an enzyme.
    constant    repeated measurements of a physical constant whose modern value is known: the
                three historical series Stigler (1977) used to ask whether robust estimators
                work on real data, with the "true" values he and the datasets' documentation
                give.

What went in was decided before any fit was run, by these rules: real measurements only (NIST's
generated problems are kept, as NIST's own test of the arithmetic, and marked); an answer
known independently of the data, with its source; machine-readable data from the publisher or
a public archive, never typed in. Where the answer holds only approximately, the expected
outcome says so in advance.

Sources are public: NIST's files and NASA's and JPL's tables are works of the US government;
the R datasets are copied from the Rdatasets archive (Arel-Bundock), which mirrors the CRAN
packages named, with their citations.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import html
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = DATA / "raw"
SOURCES = DATA / "sources.json"

NIST = "https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/{}.dat"
NIST_NAMES = (
    "Misra1a", "Chwirut2", "Chwirut1", "Lanczos3", "Gauss1", "Gauss2", "DanWood", "Misra1b",
    "Kirby2", "Hahn1", "Nelson", "MGH17", "Lanczos1", "Lanczos2", "Gauss3", "Misra1c", "Misra1d",
    "Roszman1", "ENSO",
    "MGH09", "Thurber", "BoxBOD", "Rat42", "MGH10", "Eckerle4", "Rat43", "Bennett5",
)
RDATA = "https://vincentarelbundock.github.io/Rdatasets/csv/{}.csv"
FACT = "https://nssdc.gsfc.nasa.gov/planetary/factsheet/{}fact.html"
PLANETS = ("mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto")
JPL_SATS = "https://ssd.jpl.nasa.gov/sats/elem/"

# The law and constant parts: what is measured, what is known, and from where.
LAW_SETS = {
    "planets": {
        "title": "The planets: sidereal orbital period against semi-major axis",
        "x": "semi-major axis (10^6 km)", "y": "sidereal orbital period (days)",
        "known": {"law": "power", "constants": {"b": 1.5}},
        "why_known": "Kepler's third law (1619): the square of the period goes as the cube of "
                     "the semi-major axis. Newton's form adds the planet's mass to the Sun's, "
                     "which changes Jupiter's period by 0.05% and Saturn's by 0.01%.",
        "expected": "power law first; exponent within 0.001 of 1.5. Whether 1.5 lies inside its "
                    "95% interval is not expected either way: the data have 4 to 7 figures, "
                    "enough to see the planets' masses.",
        "source": "NASA NSSDCA planetary fact sheets (Williams), one page per planet; the "
                  "sidereal period, not the tropical period of the summary table",
        "licence": "US government work",
    },
    "jupiter_regular": {
        "title": "Jupiter's regular moons: orbital period against semi-major axis",
        "x": "semi-major axis (km)", "y": "orbital period (days)",
        "known": {"law": "power", "constants": {"b": 1.5}},
        "why_known": "Kepler's third law about Jupiter. The moons JPL gives in the Laplace frame "
                     "(its regular, inner satellites) are the ones Jupiter dominates; its "
                     "flattening speeds the innermost by up to about 0.3%.",
        "expected": "power law first; exponent within 0.005 of 1.5.",
        "source": "JPL Solar System Dynamics, planetary satellite mean elements; rows for "
                  "Jupiter in the Laplace frame",
        "licence": "US government work",
    },
    "jupiter_irregular": {
        "title": "Jupiter's irregular moons: orbital period against semi-major axis",
        "x": "semi-major axis (km)", "y": "orbital period (days)",
        "known": {"law": "power", "constants": {"b": 1.5}},
        "why_known": "Kepler's third law about Jupiter, disturbed by the Sun: these moons are "
                     "distant, and JPL gives their mean elements in the ecliptic frame.",
        "expected": "power law first; exponent near 1.5, but the Sun's pull may move it outside "
                    "its interval.",
        "source": "JPL Solar System Dynamics, planetary satellite mean elements; rows for "
                  "Jupiter in the ecliptic frame",
        "licence": "US government work",
    },
    "capacitor": {
        "title": "A capacitor discharging: voltage against time",
        "x": "time after charging (s)", "y": "voltage (V)",
        "known": {"law": "exponential", "constants": {}},
        "why_known": "A capacitor discharging through a resistance loses voltage exponentially "
                     "toward zero, V = V0 exp(-t/RC). It was charged from a 9 V battery.",
        "expected": "exponential first (or relaxation with its asymptote near zero).",
        "source": "Rdatasets copy of Stat2Data::Volts (Cannon et al., Stat2); measurements by "
                  "one of the authors, every 0.02 s",
        "licence": "Stat2Data is GPL; the measurements are its authors'",
        "rdata": "Stat2Data/Volts", "columns": ("Time", "Voltage"),
    },
    "cooling": {
        "title": "A mug of water cooling: temperature against time",
        "x": "time (minutes)", "y": "temperature (Celsius)",
        "known": {"law": "relaxation", "constants": {}},
        "why_known": "Newton's law of cooling, T = T_room + (T0 - T_room) exp(-t/tau). Stan "
                     "Wagon collected these data to show that the law is only an "
                     "approximation (evaporation and radiation cool hot water faster).",
        "expected": "relaxation first among the library's laws, with clear misfit: the known "
                    "answer is that the simple law is not exact.",
        "source": "Rdatasets copy of mosaicData::CoolingWater (collected by Stan Wagon)",
        "licence": "mosaicData is GPL",
        "rdata": "mosaicData/CoolingWater", "columns": ("time", "temp"),
    },
    "puromycin_treated": {
        "title": "An enzyme's reaction rate against substrate concentration (Puromycin-treated)",
        "x": "substrate concentration (ppm)", "y": "initial rate (counts/min/min)",
        "known": {"law": "michaelis_menten", "constants": {}},
        "why_known": "Michaelis and Menten's law of enzyme kinetics, v = Vmax c / (K + c), the "
                     "model Bates and Watts (1988) fit to these data.",
        "expected": "Michaelis-Menten first (it is not in Kepler's library and is offered here "
                    "as one more candidate, the same for every set).",
        "source": "Rdatasets copy of datasets::Puromycin (Treloar 1974; Bates and Watts 1988)",
        "licence": "R's datasets package (GPL)",
        "rdata": "datasets/Puromycin", "columns": ("conc", "rate"), "filter": ("state", "treated"),
    },
    "puromycin_untreated": {
        "title": "An enzyme's reaction rate against substrate concentration (untreated)",
        "x": "substrate concentration (ppm)", "y": "initial rate (counts/min/min)",
        "known": {"law": "michaelis_menten", "constants": {}},
        "why_known": "As for the treated enzyme.",
        "expected": "Michaelis-Menten first.",
        "source": "Rdatasets copy of datasets::Puromycin",
        "licence": "R's datasets package (GPL)",
        "rdata": "datasets/Puromycin", "columns": ("conc", "rate"), "filter": ("state", "untreated"),
    },
}

CONSTANT_SETS = {
    "newcomb": {
        "title": "Newcomb's passage times of light, 1882 (third series)",
        "y": "(passage time in microseconds - 24.8) x 1000",
        "true": 33.02,
        "why_known": "The modern speed of light over Newcomb's path; 33.02 is the value the "
                     "dataset's documentation and Stigler (1977) give.",
        "expected": "two wild runs (-44 and -2) pull the mean down; Stigler found most "
                    "estimators miss the true value for this series.",
        "source": "Rdatasets copy of MASS::newcomb (Stigler 1973, 1977)",
        "licence": "MASS is GPL",
        "rdata": "MASS/newcomb", "column": "dat",
    },
    "michelson": {
        "title": "Michelson's speed of light in air, 1879 (five experiments of twenty runs)",
        "y": "speed (km/s) - 299,000",
        "true": 734.5,
        "group": "Expt",
        "why_known": "The vacuum speed of light, 299,792.5 km/s, adjusted for the speed in air: "
                     "734.5 on this scale, as HistData's documentation of the same 100 "
                     "measurements gives it, after Stigler (1977).",
        "expected": "a famous systematic error: the measurements sit well above the true "
                    "value, and the experiments differ from one another.",
        "source": "Rdatasets copy of datasets::morley (Michelson 1882, Table 24; Stigler 1977)",
        "licence": "R's datasets package (GPL)",
        "rdata": "datasets/morley", "column": "Speed",
    },
    "cavendish": {
        "title": "Cavendish's density of the earth, 1798 (29 determinations, as he analysed them)",
        "y": "density relative to water",
        "true": 5.517,
        "why_known": "The modern mean density of the earth; 5.517 is the value the dataset's "
                     "documentation gives, after Stigler (1977).",
        "expected": "close to the true value; Cavendish's own mean was 5.48 (with one value he "
                    "misread as 5.88, kept here as he analysed it).",
        "source": "Rdatasets copy of HistData::Cavendish (Stigler 1977)",
        "licence": "HistData is GPL",
        "rdata": "HistData/Cavendish", "column": "density",
    },
}


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "kepler-benchmark/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _cells(row: str) -> list[str]:
    return [html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
            for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S | re.I)]


def _number(text: str) -> float:
    return float(text.replace(",", "").rstrip("*").strip())


def _planets(raws: dict[str, bytes]) -> list[dict]:
    rows = []
    for planet in PLANETS:
        page = raws[planet].decode("utf-8", "replace")
        found = {}
        for row in re.findall(r"<tr.*?</tr>", page, flags=re.S | re.I):
            c = _cells(row)
            if c and c[0].startswith("Semimajor axis (10") and "a" not in found:
                found["a"] = _number(c[1])
            if c and c[0].startswith("Sidereal orbit period (days)") and "p" not in found:
                found["p"] = _number(c[1])
        if len(found) < 2:  # Earth's page is preformatted text, not a table
            text = re.sub(r"[ \t]+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))
            found.setdefault("a", _number(re.search(r"Semimajor axis \(10 ?6 km\) ([\d,.]+)", text).group(1)))
            found.setdefault("p", _number(re.search(r"Sidereal orbit period \(days\) ([\d,.]+)", text).group(1)))
        rows.append({"name": planet, "x": found["a"], "y": found["p"]})
    return rows


def _jupiter(raw: bytes, frame: str) -> list[dict]:
    page = raw.decode("utf-8", "replace")
    rows = [_cells(r) for r in re.findall(r"<tr.*?</tr>", page, flags=re.S)]
    head = next(c for c in rows if "a(km)" in c)
    ia, ip, iframe = head.index("a(km)"), head.index("P(days)"), head.index("Frame")
    out = []
    for c in rows:
        if len(c) > ip and c[1] == "Jupiter" and c[iframe] == frame:
            out.append({"name": c[2], "x": _number(c[ia]), "y": _number(c[ip])})
    return out


def _rdata(raw: bytes, columns, keep=None) -> list[dict]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    out = []
    for row in reader:
        if keep and row[keep[0]] != keep[1]:
            continue
        out.append({"x": float(row[columns[0]]), "y": float(row[columns[1]])})
    return out


def _download(name: str, url: str, record: dict) -> bytes:
    """The file at `url`, kept under data/raw; its checksum recorded the first time and
    checked every time after."""
    path = RAW / name / url.rstrip("/").rsplit("/", 1)[-1]
    if not path.name or "." not in path.name:
        path = path.with_name((path.name or "index") + ".html")
    data = _get(url)
    digest = hashlib.sha256(data).hexdigest()
    known = record.get(url)
    if known and known["sha256"] != digest:
        raise SystemExit(f"{url} has changed since {known['retrieved']}: the benchmark's copy is "
                         f"{known['sha256'][:12]}, the source now {digest[:12]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if not known:
        record[url] = {"sha256": digest, "bytes": len(data),
                       "retrieved": _dt.date.today().isoformat(), "file": str(path.relative_to(HERE))}
    return data


def _write(name: str, rows: list[dict], fields: list[str]) -> None:
    path = DATA / f"{name}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fetch() -> None:
    record = json.loads(SOURCES.read_text()) if SOURCES.exists() else {}
    for name in NIST_NAMES:
        _download("nist", NIST.format(name), record)
    raws = {p: _download("planets", FACT.format(p), record) for p in PLANETS}
    _write("planets", _planets(raws), ["name", "x", "y"])
    sats = _download("jupiter", JPL_SATS, record)
    _write("jupiter_regular", _jupiter(sats, "Laplace"), ["name", "x", "y"])
    _write("jupiter_irregular", _jupiter(sats, "ecliptic"), ["name", "x", "y"])
    for name, spec in LAW_SETS.items():
        if "rdata" in spec:
            raw = _download("rdatasets", RDATA.format(spec["rdata"]), record)
            _write(name, _rdata(raw, spec["columns"], spec.get("filter")), ["x", "y"])
    for name, spec in CONSTANT_SETS.items():
        raw = _download("rdatasets", RDATA.format(spec["rdata"]), record)
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
        rows = [{"group": row.get(spec.get("group", ""), 1) if spec.get("group") else 1,
                 "y": float(row[spec["column"]])} for row in reader if row[spec["column"]] not in ("", "NA")]
        _write(name, rows, ["group", "y"])
    SOURCES.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"{len(record)} sources; tables in {DATA}")


def table(name: str) -> list[dict]:
    with (DATA / f"{name}.csv").open() as f:
        return [{k: (v if k == "name" else float(v)) for k, v in row.items()} for row in csv.DictReader(f)]


def nist_file(name: str) -> str:
    return (RAW / "nist" / f"{name}.dat").read_text()


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    elif sys.argv[1:] == ["list"]:
        for name in NIST_NAMES:
            print(f"certified  {name}")
        for name, spec in LAW_SETS.items():
            print(f"law        {name:<20} {spec['title']}")
        for name, spec in CONSTANT_SETS.items():
            print(f"constant   {name:<20} {spec['title']}")
    else:
        raise SystemExit("usage: datasets.py fetch | list")
