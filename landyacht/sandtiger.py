"""The Sand Tiger: a much bigger, wooden yacht with a catamaran's rig.

It has its own dimensions, and borrows the sand and sail behaviour that the
Windthrill calibration found, since both sail the same beach.
"""

import csv

import numpy as np

from . import calibrate, compare, polars
from . import model as m
from .kart import DATA, load, part_mass, weigh

FILE = DATA.with_name("sand-tiger.toml")
GRID = np.arange(0.0, 27.0, 0.3)  # m/s
WINDS = (6, 8, 10, 15, 20)
TOP = 70  # km/h, edge of the diagrams

OPTIONS = {
    "current": lambda s: s,
    "2.5 m² jib on the front stay": lambda s: s.but(jib_area=2.5, jib_foot_z=0.8, jib_head_z=4.4),
    "6 m² code zero on the nose": lambda s: s.but(kite_area=6.0, kite_foot_z=0.8, kite_head_z=6.5, kite_depth=0.12, kite_sheet=20.0),
}


def draw(kart, ground, rng):
    """One plausible yacht and pilot, on the sand of one calibrated Windthrill sample."""
    g, sail = kart["geometry"], kart["sail"]

    def n(entry):
        return float(rng.normal(entry["value"], entry["sd"]))

    mass, sd, x, _ = weigh(kart)
    # Wider tyres under more load: whether that rolls easier or harder isn't known.
    roll, stuck = rng.uniform(0.7, 1.3, 2)
    return ground.but(
        sail_heights=tuple(sail["heights"]),
        sail_chords=tuple(sail["chords"]),
        foot_z=sail["foot_z"],
        head_z=sail["head_z"],
        area=n(sail["area"]),
        boom_max=n(kart["boom"]["max_angle"]),
        twist_max=float(rng.uniform(5, 30)),  # about 5 in a photo under way; easing the boom tackle allows more
        kart_mass=float(rng.normal(mass, sd)),
        kart_x=x,
        pilot_mass=n(kart["pilot"]["mass"]),
        pilot_x=kart["pilot"]["x"],
        wheelbase=n(g["wheelbase"]),
        track=n(g["track"]),
        cda=float(rng.uniform(0.6, 1.4)),
        c_roll=ground.c_roll * roll,
        c_roll_v=ground.c_roll_v * roll,
        c_break=ground.c_break * stuck,
    )


def agrees(s):
    """The owner's loose memory, 40-50 km/h in 20+ knots, and the video (docs/sand-tiger.md)."""
    return 35 <= polars.speed(s, 22, 90, GRID) <= 60 and polars.speed(s, 15, 90, GRID) >= 25


def samples(count=40, seed=1):
    """(Sand Tiger, Windthrill) pairs on the same sand, and how many draws it took."""
    rng = np.random.default_rng(seed)
    kart, grounds = load(FILE), [s for s, _ in calibrate.read()]
    kept, tries = [], 0
    while len(kept) < count:
        tries += 1
        ground = grounds[rng.integers(len(grounds))]
        s = draw(kart, ground, rng)
        if agrees(s):
            kept.append((s, ground))
    return kept, tries


def _speeds(pair):
    big, small = pair
    setups = [mod(big) for mod in OPTIONS.values()] + [small]
    return [[[polars.speed(s, w, a, GRID) for a in polars.ANGLES] for w in WINDS] for s in setups]


def _facts(pair):
    out = {}
    twas = [m.off_wind(h, compare.SW) for h in compare.headings()]
    for name, s in zip(("Sand Tiger", "Windthrill"), pair):
        out[name] = {
            "keep going at 8 km/h, kn": max(m.min_wind(s, t, 8) for t in twas),
            "15 km/h, kn": max(m.min_wind(s, t, 15) for t in twas),
            "start unaided, kn": m.breakout_wind(s),
            "wheel can lift, kn": compare.tipping_wind(s, twas),
        } | {f"km/h at {w} kn": min(polars.speed(s, w, t, GRID) for t in twas) for w in (8, 10, 15, 20)}
        for wind, bearing in compare.WINDS.items():
            for leg, heading in zip(("SE", "NW"), compare.headings()):
                out[name][wind, leg] = polars.speed(s, 12, m.off_wind(heading, bearing), GRID)
    return out


def _pictures(mid):
    import matplotlib

    matplotlib.use("svg")
    matplotlib.rcParams.update({"svg.hashsalt": "landyacht", "font.family": "sans-serif", "svg.fonttype": "none"})
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.savefig(polars.DOCS / f"sand-tiger-{name}.svg", metadata={"Date": None})
        plt.close(fig)

    note = "Speed in km/h by angle to the wind, which blows from the top."
    fig = plt.figure(figsize=(6.4, 8.2))
    ((box, _, _),) = polars._panels(fig, 1, 1, 0.75)
    ax = fig.add_axes(box, projection="polar")
    polars._axes(ax, TOP)
    for v, w, colour in zip(mid["current"], WINDS, polars.WIND_COLOURS):
        polars._line(ax, v, colour, f"{w} knots")
    fig.legend(*ax.get_legend_handles_labels(), loc="center right", bbox_to_anchor=(0.98, 0.8), frameon=False, labelcolor=polars.INK)
    polars._text(fig, 0.2, "The Sand Tiger", note)
    save(fig, "polar")

    for file, title, names, colours in (
        ("against-windthrill", "Sand Tiger and Windthrill", {"current": "Sand Tiger", "Windthrill": "Windthrill"}, polars.SETUP_COLOURS),
        ("sails", "More sail on the Sand Tiger", {n: n for n in OPTIONS}, ("#8a8a8a", *polars.SETUP_COLOURS)),
    ):
        fig = plt.figure(figsize=(9.6, 9.6))
        spots = polars._panels(fig, 2, 3, 0.85)
        for (box, x, y), k in zip(spots, range(len(WINDS))):
            ax = fig.add_axes(box, projection="polar")
            polars._axes(ax, TOP)
            for (name, label), colour in zip(names.items(), colours):
                polars._line(ax, mid[name][k], colour, polars._capital(label))
            fig.text(x + 0.03, y, f"{WINDS[k]} knots", fontsize=11, fontweight="bold", color=polars.INK)
        _, x, y = spots[5]
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(x - 0.02, y - 0.08), frameon=False, labelcolor=polars.INK, fontsize=9.5, labelspacing=1.0)
        polars._text(fig, 0.2, title, note)
        save(fig, file)


def write(jobs=4):
    pairs, tries = samples()
    mid = dict(zip([*OPTIONS, "Windthrill"], np.median(compare._map(_speeds, pairs, jobs), axis=0)))
    with open(polars.DOCS / "sand-tiger.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["option", "wind_kn", *(f"{a}deg" for a in polars.ANGLES)])
        for name, rows in mid.items():
            out.writerows([name, w, *(f"{v:.1f}" for v in row)] for w, row in zip(WINDS, rows))
    _pictures(mid)

    facts = compare._map(_facts, pairs, jobs)
    both = ("Sand Tiger", "Windthrill")

    def row(key, digits=1):
        top = 31 if key == "wheel can lift, kn" else None
        return [compare.cell([f[n][key] for f in facts], digits, top) for n in both]

    keys = [k for k in facts[0]["Sand Tiger"] if isinstance(k, str)]
    main = compare.table(["In a SW wind", *both], [[k, *row(k, 0 if k.startswith("km/h") else 1)] for k in keys])
    where = {"SE": "to Glinks", "NW": "to Baylys"}
    winds = compare.table(
        ["Wind from", "Leg", *both], [[w, name, *row((w, leg), 0)] for w in compare.WINDS for leg, name in where.items()]
    )
    angles = compare.table(
        ["Angle to wind", *(f"{w} kn" for w in WINDS)],
        [[f"{a}°", *(f"{mid['current'][k][i]:.0f}" for k in range(len(WINDS)))] for i, a in enumerate(polars.ANGLES) if a % 15 == 0],
    )
    kart = load(FILE)
    mass, sd, _, _ = weigh(kart)
    parts = compare.table(["Part", "kg"], [[p["name"], f"{part_mass(p, kart['materials']):.0f}"] for p in kart["part"]])
    text = (polars.DOCS / "sand-tiger.md").read_text()
    start, end = "<!-- generated -->\n", "<!-- end -->"
    head, rest = text.split(start)
    text = f"""{head}{start}
## Against the Windthrill

Medians, with 10th–90th percentile ranges, from {len(pairs)} plausible yachts ({tries} drawn).
Each figure is for the worse of the two directions along the beach.

{main}

![Sand Tiger and Windthrill](sand-tiger-against-windthrill.svg)

## Polar diagram

![The Sand Tiger](sand-tiger-polar.svg)

{angles}

## Wind directions, km/h in 12 knots

{winds}

## More sail

![More sail on the Sand Tiger](sand-tiger-sails.svg)

## Weight

About {mass:.0f} kg, give or take {sd:.0f}, without the pilot.

{parts}

{end}{rest.split(end)[1]}"""
    (polars.DOCS / "sand-tiger.md").write_text(text)
