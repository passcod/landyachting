"""Compare new sail shapes on the existing mast, and a jib ahead of it."""

from pathlib import Path

import numpy as np

from . import calibrate, compare
from . import model as m
from .kart import load, weigh

DOCS = Path(__file__).resolve().parent.parent / "docs"
_K = load()
H = np.array(_K["sail"]["heights"])
NOW = np.array(_K["sail"]["chords"])
FOOT, HEAD = _K["sail"]["foot_z"], _K["sail"]["head_z"]
Z = np.linspace(FOOT, HEAD, 200)
TAPER = 1 - (H - FOOT).clip(0) / (HEAD - FOOT)  # 1 at the foot, 0 at the head
FULLER = np.array([1.25, 1.25, 1.22, 1.12, 0.98, 0.85])
SQUARE = np.array([1.25, 1.30, 1.30, 1.25, 1.15, 1.05])

# Chords at the heights H, then jib area in m2.
SHAPES = {
    "current": (NOW, 0),
    "foot 10 cm longer": (NOW + 0.10 * TAPER, 0),
    "foot 20 cm longer": (NOW + 0.20 * TAPER, 0),
    "10 cm wider all the way up": (NOW + 0.10, 0),
    "fuller top, same foot": (FULLER, 0),
    "square top, same foot": (SQUARE, 0),
    "fuller top, foot 10 cm longer": (FULLER + 0.10 * TAPER, 0),
    "fuller top, foot 20 cm longer": (FULLER + 0.20 * TAPER, 0),
    "square top, foot 20 cm longer": (SQUARE + 0.20 * TAPER, 0),
    "small jib, 0.75 m²": (NOW, 0.75),
    "fuller top, foot 10 cm longer, small jib": (FULLER + 0.10 * TAPER, 0.75),
}
JIB = ((1.70, 0.5), (1.02, 3.0), (1.10, 0.5))  # tack, head, clew: x forward, z up


def total(chords, weight=1.0):
    y = np.interp(Z, H, chords) * weight
    return ((y[1:] + y[:-1]) / 2 * np.diff(Z)).sum()


def reshape(s, chords, jib=0):
    return s.but(sail_chords=tuple(chords), area=s.area * total(chords) / total(NOW), jib_area=jib)


def mast_x(z):
    g = _K["geometry"]
    return g["mast_x"]["value"] - (np.asarray(z) - g["frame_z"]["value"]) * np.tan(np.radians(g["mast_rake"]["value"]))


def balance(chords, jib):
    """Share of the sails' side force taken by the front wheel, seen from the side."""
    c = np.interp(Z, H, chords)
    main, x_main = total(chords), total(chords, mast_x(Z) - c / 2) / total(chords)
    x_jib = np.mean([p[0] for p in JIB])
    return (main * x_main + jib * x_jib) / (main + jib) / _K["geometry"]["wheelbase"]["value"]


def _score(setup):
    out = {}
    for name, shape in SHAPES.items():
        s = reshape(setup, *shape)
        out[name] = compare.score(s) | {a: m.min_wind(s, a, 15) for a in (60, 120)}
    return out


def draw():
    import matplotlib

    matplotlib.use("svg")
    matplotlib.rcParams.update({"svg.hashsalt": "landyacht", "font.family": "sans-serif", "svg.fonttype": "none"})
    import matplotlib.pyplot as plt

    ink, muted, blue = "#191919", "#666666", "#257de0"
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 6.0), sharey=True)
    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.03, top=0.80, wspace=0.02)
    names = ("foot 20 cm longer", "fuller top, same foot", "square top, foot 20 cm longer", "small jib, 0.75 m²")
    for ax, name in zip(axes, names):
        chords, jib = SHAPES[name]
        for c, colour, width in ((chords, blue, 2), (NOW, muted, 1)):
            z = np.concatenate([[FOOT], H[1:], [HEAD]])
            leech = mast_x(z) - np.interp(z, H, c)
            x, y = np.concatenate([[mast_x(FOOT)], leech, [mast_x(HEAD)]]), np.concatenate([[FOOT], z, [HEAD]])
            if c is NOW:
                ax.fill(x, y, color="#ececec", linewidth=0, zorder=1)
            elif not jib:
                ax.fill(x, y, facecolor="none", edgecolor=colour, linewidth=width, joinstyle="round", zorder=3)
        if jib:
            ax.fill(*zip(*JIB), facecolor="#257de01a", edgecolor=blue, linewidth=2, joinstyle="round", zorder=3)
        ax.plot(mast_x([0.3, 4.9]), [0.3, 4.9], color=ink, linewidth=2)
        ax.plot([-0.05, 1.63], [0.3, 0.3], color=ink, linewidth=2)
        for wheel in (0, 2.0):
            ax.add_patch(plt.Circle((wheel, 0.2), 0.2, facecolor="white", edgecolor=ink, linewidth=1.5, zorder=4))
        ax.plot([1.63, 2.0], [0.3, 0.2], color=ink, linewidth=2)
        ax.set_aspect("equal")
        ax.set_xlim(-0.75, 2.3)
        ax.set_ylim(-0.05, 5.0)
        ax.axis("off")
        first, _, rest = name.partition(", ")
        ax.set_title(first[0].upper() + first[1:] + (f",\n{rest}" if rest else "\n"), fontsize=10, color=ink)
    fig.text(0.03, 0.965, "Ways to add sail on the existing mast", fontsize=13, fontweight="bold", color=ink, va="top")
    fig.text(0.03, 0.918, "Side view, front to the right. Gray is the current sail, blue the new one.", fontsize=9, color=muted, va="top")
    fig.savefig(DOCS / "sails.svg", metadata={"Date": None})


def write(jobs=4, count=40):
    results = compare._map(_score, [s for s, _ in calibrate.read()][:count], jobs)
    _, _, kart_x, _ = weigh(_K)
    kg, pilot = weigh(_K)[0], _K["pilot"]["mass"]["value"]
    front = (kg * kart_x + pilot * _K["pilot"]["x"]) / (kg + pilot) / _K["geometry"]["wheelbase"]["value"]
    rows, angles = [], []
    for name, (chords, jib) in SHAPES.items():
        got = [r[name] for r in results]
        gain = lambda key: compare.cell([r["current"][key] - r[name][key] for r in results], 2)
        area = _K["sail"]["area"]["value"] * total(chords) / total(NOW) + jib
        load_ratio = total(chords, Z) / total(NOW, Z)
        rows.append([
            name, f"{area:.1f}", f"{100 * (area / _K['sail']['area']['value'] - 1):+.0f}%", gain("15 km/h, kn"),
            compare.cell([g["km/h at 10 kn"] for g in got], 0), compare.cell([g["km/h at 15 kn"] for g in got], 0),
            compare.cell([g["wheel can lift, kn"] for g in got], 0, 31), f"{100 * (load_ratio - 1):+.0f}%",
            f"{100 * balance(chords, jib):.0f}%",
        ])
        angles.append([name, gain(60), gain("15 km/h, kn"), gain(120)])
    draw()
    (DOCS / "sails.md").write_text(f"""# New sail shapes

Generated by `python -m landyacht sails` from {len(results)} calibrated samples. Don't edit by hand.

All keep the current mast, foot height and boom angle limit.

![Shapes](sails.svg)

{compare.table(["Sail", "m²", "Area", "Knots less for 15 km/h", "km/h at 10 kn", "km/h at 15 kn", "Wheel can lift, kn", "Load on the mast", "Side force on front wheel"], rows)}

The first speeds are for a SW wind along the beach, the worse direction of the two.
"Load on the mast" is the change in mainsail bending load at its foot in the same
wind. The front wheel carries {100 * front:.0f}% of the weight at rest. Under way, the sails'
forward pull presses it down further, so on a straight it should hold even with
the jib (see [spinnaker.md](spinnaker.md)). It is most likely to skid in turns.

## Knots less wind to reach 15 km/h, by direction

{compare.table(["Sail", "60° off the wind", "along the beach, SW", "120° off the wind"], angles)}

The jib figures are a best case. They ignore the mainsail disturbing it, which
matters most at 120°, and assume a tight front edge, which needs a strong stay.
""")
