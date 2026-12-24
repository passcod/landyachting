"""Find the combinations of unknowns that agree with what the owners have seen.

Each unknown is drawn from a plausible range. Draws that contradict an
observation are thrown away. What survives is used for every prediction, so
results come out as ranges.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import model as m
from .kart import load, weigh

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "calibrated.json"


@dataclass(frozen=True)
class Observation:
    name: str
    low: float
    high: float
    unit: str


OBSERVATIONS = {
    o.name: o
    for o in (
        # Pushed at 5-7 km/h with no wind, 45-60 degrees off straight down the beach:
        # "stop generally about 20 to 30 metres".
        Observation("coast", 15, 40, "m"),
        # "15 knots ... reaching 30 km/h"
        Observation("speed_15kn", 25, 36, "km/h"),
        # "if there's 15 knots, we can sit in the cart and start from there"
        Observation("breakout_laden", 12.5, 17, "kn"),
        # "8-9 knots is ... to take off from a stationary position" (empty)
        Observation("breakout_empty", 7, 10.5, "kn"),
        # "5 knots might be all that's needed to keep the cart rolling when it's empty"
        Observation("rolling_empty", 3, 7, "kn"),
        # Two videos with measured speeds, on days with archived weather (docs/videos.md).
        # Each is the wind at which the model does that speed.
        # 26 January 2026: 44 km/h; archive 17-19 knots, gusts 25.
        Observation("video_fast", 16, 26, "kn"),
        # 8 March 2025: 19 km/h; archive 8-10 knots, gusts 14.
        Observation("video_slow", 8, 14.5, "kn"),
    )
}


def draw(kart, rng):
    """One plausible kart, pilot, beach and push."""
    g, sail = kart["geometry"], kart["sail"]

    def n(entry):
        return float(rng.normal(entry["value"], entry["sd"]))

    mass, mass_sd, x, _ = weigh(kart)
    setup = m.Setup(
        sail_heights=tuple(sail["heights"]),
        sail_chords=tuple(sail["chords"]),
        foot_z=sail["foot_z"],
        head_z=sail["head_z"],
        area=n(sail["area"]),
        cl_max=rng.uniform(0.85, 1.25),
        depth_lift=rng.uniform(2.0, 6.0),
        depth_max=rng.uniform(0.12, 0.16),
        cd_0=rng.uniform(0.04, 0.10),
        boom_max=n(kart["boom"]["max_angle"]),
        twist_max=rng.uniform(35, 52),  # measured: about 45, docs/videos.md
        kart_mass=float(rng.normal(mass, mass_sd)),
        kart_x=x,
        pilot_mass=n(kart["pilot"]["mass"]),
        pilot_x=kart["pilot"]["x"],
        wheelbase=n(g["wheelbase"]),
        track=n(g["track"]),
        cda=rng.uniform(0.4, 1.0),
        c_roll=rng.uniform(0.005, 0.026),
        c_roll_v=rng.uniform(0.0, 0.015),
        c_break=rng.uniform(0.04, 0.18),
        z0=float(np.exp(rng.uniform(np.log(0.0002), np.log(0.003)))),
    )
    site = {
        "slope": rng.uniform(0.005, 0.03),
        "push": rng.uniform(5, 7) / 3.6,
        "push_angle": rng.uniform(45, 60),
    }
    return setup, site


def observe(setup, site):
    """Yield (name, value) for each observation, cheapest first."""
    down = -site["slope"] * np.cos(np.radians(site["push_angle"]))
    yield "coast", m.coast_distance(setup, site["push"], down)
    yield "speed_15kn", max(m.steady_speed(setup, 15, t)[0] for t in (80, 100))
    yield "breakout_laden", m.breakout_wind(setup)
    empty = setup.but(pilot_mass=0.0, cda=setup.cda * 0.5)
    yield "breakout_empty", m.breakout_wind(empty)
    yield "rolling_empty", m.min_wind(empty, 90, target_kmh=4, v0=4 / 3.6)
    yield "video_slow", wind_for(setup, 19, 90, np.arange(6, 16, 0.5))
    yield "video_fast", wind_for(setup, 44, 118, np.arange(12, 31))


def wind_for(setup, speed, twa, winds):
    """Least wind (knots) that gives `speed` km/h, or inf."""
    for w in winds:
        if m.steady_speed(setup, w, twa)[0] >= speed:
            return float(w)
    return float("inf")


def agrees(setup, site):
    return all(
        OBSERVATIONS[k].low <= value <= OBSERVATIONS[k].high for k, value in observe(setup, site)
    )


def _worker(args):
    seed, tries = args
    rng = np.random.default_rng(seed)
    kart = load()
    return [d for d in (draw(kart, rng) for _ in range(tries)) if agrees(*d)]


def run(tries=36000, jobs=4, seed=1):
    from concurrent.futures import ProcessPoolExecutor

    chunks = 16
    with ProcessPoolExecutor(jobs) as pool:
        kept = pool.map(_worker, [((seed, i), tries // chunks) for i in range(chunks)])
        return [d for part in kept for d in part]


def save(kept, tries, path=SAMPLES):
    rows = [{"setup": asdict(s), "site": site} for s, site in kept]
    text = ",\n".join(json.dumps(r) for r in rows)
    path.write_text(f'{{"tries": {tries}, "samples": [\n{text}\n]}}\n')


def read(path=SAMPLES):
    data = json.loads(path.read_text())
    return [(m.Setup(**{k: tuple(v) if isinstance(v, list) else v for k, v in r["setup"].items()}), r["site"]) for r in data["samples"]]
