"""Compare modifications, and wind directions, over the calibrated samples."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import model as m
from .kart import load

FREED = dict(foot_raise=0.31, boom_max=50.0)

# Each takes the current setup and returns the modified one.
MODS = {
    "current": lambda s: s,
    "sail shortened 31 cm, boom still limited": lambda s: s.but(foot_raise=0.31),
    "boom freed, sail shortened 31 cm": lambda s: s.but(**FREED),
    "same, but boom only opens to 35°": lambda s: s.but(foot_raise=0.31, boom_max=35.0),
    "boom freed, wider sail of the current area": lambda s: s.but(
        **FREED, chord_scale=s.sail_area / s.but(**FREED).sail_area
    ),
    "boom freed, 25% more sail": lambda s: s.but(
        **FREED, chord_scale=1.25 * s.sail_area / s.but(**FREED).sail_area
    ),
    "25% more sail, boom still limited": lambda s: s.but(chord_scale=1.25),
    "50% more sail, boom still limited": lambda s: s.but(chord_scale=1.5),
    "kart 5 kg lighter": lambda s: s.but(kart_mass=s.kart_mass - 5),
    "rolling drag down 25%": lambda s: s.but(c_roll=s.c_roll * 0.75, c_roll_v=s.c_roll_v * 0.75),
    "track 20 cm wider": lambda s: s.but(track=s.track + 0.2),
}

SW = 225.0
WINDS = {"S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5, "W": 270.0, "WNW": 292.5}


def headings():
    there = load()["site"]["beach_bearing"]
    return there, there + 180


def overpowered_wind(s, twas):
    """Least wind (knots) at which every trim lifts a wheel at the settled speed."""
    for w in np.arange(8, 30.1, 1.0):
        if any(m.steady_speed(s, w, t)[1] for t in twas):
            return float(w)
    return 31.0


def score(s):
    """What matters for long legs along the beach, there and back in a SW wind."""
    twas = [m.off_wind(h, SW) for h in headings()]
    return {
        "keep going, kn": max(m.min_wind(s, t, 8) for t in twas),
        "15 km/h, kn": max(m.min_wind(s, t, 15) for t in twas),
        "start unaided, kn": m.breakout_wind(s),
        "km/h at 10 kn": min(m.steady_speed(s, 10, t)[0] for t in twas),
        "km/h at 15 kn": min(m.steady_speed(s, 15, t)[0] for t in twas),
        "wheel lifts, kn": overpowered_wind(s, twas),
    }


def _score_all(setup):
    return {name: score(mod(setup)) for name, mod in MODS.items()}


def _directions(setup):
    out = {}
    for label, mod in (("now", MODS["current"]), ("freed", MODS["boom freed, sail shortened 31 cm"])):
        s = mod(setup)
        for wind, bearing in WINDS.items():
            for leg, heading in zip(("SE", "NW"), headings()):
                t = m.off_wind(heading, bearing)
                out[label, wind, leg] = (m.min_wind(s, t, 8), m.steady_speed(s, 15, t)[0])
    return out


def _map(fn, setups, jobs):
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(fn, setups, chunksize=4))


def spread(values):
    """Median and the 10th-90th percentile range, without interpolating infinities."""
    return tuple(np.percentile(values, p, method="nearest") for p in (50, 10, 90))


def cell(values, digits=1, top=None):
    def one(v):
        if np.isinf(v):
            return "never"
        if top is not None and v >= top:
            return f"over {top - 1:.0f}"
        return f"{v:.{digits}f}"

    mid, low, high = (one(v) for v in spread(values))
    return mid if low == high else f"{mid} ({low}–{high})"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def mods_report(setups, jobs=4):
    results = _map(_score_all, setups, jobs)
    metrics = list(results[0]["current"])
    rows = [
        [name]
        + [
            cell([r[name][k] for r in results], 0 if "km/h at" in k else 1, 31 if "lifts" in k else None)
            for k in metrics
        ]
        for name in MODS
    ]
    gains = []
    for name in list(MODS)[1:]:
        g = [r["current"]["15 km/h, kn"] - r[name]["15 km/h, kn"] for r in results]
        better = np.mean(np.array(g) > 0)
        gains.append([name, cell(g), f"{100 * better:.0f}%"])
    return (
        table(["Setup", *metrics], rows)
        + "\n\n"
        + table(["Change", "Knots less to reach 15 km/h", "Cases where it helps"], gains)
    )


def directions_report(setups, jobs=4):
    results = _map(_directions, setups, jobs)
    rows = []
    for wind in WINDS:
        for leg, place in (("SE", "to Glinks"), ("NW", "to Baylys")):
            row = [wind, place]
            for i, digits in ((0, 1), (1, 0)):
                for label in ("now", "freed"):
                    row.append(cell([r[label, wind, leg][i] for r in results], digits))
            rows.append(row)
    return table(
        ["Wind", "Leg", "min kn, now", "min kn, boom freed", "km/h at 15 kn, now", "km/h at 15 kn, boom freed"],
        rows,
    )
