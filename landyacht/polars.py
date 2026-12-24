"""Draw polar diagrams: speed against the angle between heading and wind."""

import csv
import textwrap
from pathlib import Path

import numpy as np

from . import calibrate, compare, sails, spinnaker
from . import model as m

DOCS = Path(__file__).resolve().parent.parent / "docs"
ANGLES = np.arange(30, 181, 5)
WINDS = (8, 10, 12, 15, 20)
GRID = np.arange(0.0, 18.0, 0.3)  # m/s, coarser than the model's own, for speed


def _with(front):
    """The rectangular mainsail plus a front sail."""
    return lambda s: spinnaker.SETUPS[f"{front} with the mainsail"](sails.reshape(s, sails.RECTANGLE))


OPTIONS = (
    compare.MODS
    | {n: lambda s, v=v: sails.reshape(s, *v) for n, v in sails.SHAPES.items() if n != "current"}
    | {n: f for n, f in spinnaker.SETUPS.items() if "spinnaker" in n or "code zero" in n}
    | {f"rectangular mainsail and {n}": _with(n) for n in ("3 m² spinnaker", "3 m² code zero")}
)
# File, title and the options compared with the current kart: at most three each.
FAMILIES = (
    ("boom", "Raising the boom", ("sail shortened 31 cm, boom still limited", "boom freed, sail shortened 31 cm", "boom freed to 35° only, sail shortened 31 cm")),
    ("area", "More sail of the current shape", ("25% more sail, boom still limited", "50% more sail, boom still limited", "boom freed, 25% more sail")),
    ("width", "A wider sail", ("foot 10 cm longer", "foot 20 cm longer", "10 cm wider all the way up")),
    ("top", "A fuller top", ("fuller top, same foot", "square top, same foot", "square top, foot 20 cm longer")),
    ("both", "A fuller top and a longer foot", ("fuller top, foot 10 cm longer", "fuller top, foot 20 cm longer", "fuller top, foot 10 cm longer, jib to 3 m")),
    ("jib", "Adding a jib", ("jib to 3 m, 0.75 m²", "jib to the masthead, 0.75 m²", "jib to the masthead, 1.3 m²")),
    ("spinnaker", "A 3 m² spinnaker", ("3 m² spinnaker with the mainsail", "3 m² spinnaker alone")),
    ("spinnaker-large", "A 5 m² spinnaker", ("5 m² spinnaker with the mainsail", "5 m² spinnaker alone")),
    ("code-zero", "A 3 m² code zero", ("3 m² code zero with the mainsail", "3 m² code zero alone")),
    ("rectangular", "Just for fun: a rectangular mainsail and a front sail", ("rectangular, today's width", "rectangular mainsail and 3 m² spinnaker", "rectangular mainsail and 3 m² code zero")),
    ("kart", "Changing the kart", ("kart 5 kg lighter", "rolling drag down 25%", "track 20 cm wider")),
    ("same-area", "Boom freed, same sail area as now", ("boom freed, wider sail of the current area",)),
)

INK, MUTED, GRIDLINE = "#191919", "#666666", "#e7e7e7"
WIND_COLOURS = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")  # light to dark
SETUP_COLOURS = ("#257de0", "#f47230", "#00b894")


def speed(s, wind, angle, grid=GRID):
    """Steady speed after a push (km/h), interpolated on a coarse grid."""
    net, _ = m.net_force(s, wind, angle, grid)
    i = int(round(m.PUSH / 0.3))
    if net[i] > 0:
        stops = np.nonzero(net[i:] <= 0)[0]
        if not len(stops):
            return grid[-1] * 3.6
        lo = i + stops[0] - 1
    else:
        goes = np.nonzero(net[: i + 1] > 0)[0]
        if not len(goes):
            return 0.0
        lo = goes[-1]
    return (grid[lo] + 0.3 * net[lo] / (net[lo] - net[lo + 1])) * 3.6


def _speeds(setup):
    return [[[speed(mod(setup), w, a) for a in ANGLES] for w in WINDS] for mod in OPTIONS.values()]


def _axes(ax, top=60, small=False):
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamin(0)
    ax.set_thetamax(180)
    ax.set_ylim(0, top)
    step = 90 if small else 30
    ax.set_xticks(np.radians(range(0, 181, 30)), [f"{a}°" if a % step == 0 else "" for a in range(0, 181, 30)])
    ticks = range(20, top + 1, 20)
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_rlabel_position(0)
    ax.tick_params(colors=MUTED, labelsize=8, pad=1)
    ax.grid(color=GRIDLINE, linewidth=0.8)
    ax.spines[:].set_color("#c2c2c2")
    ax.set_axisbelow(True)


def _line(ax, speeds, colour, label):
    ax.plot(np.radians(ANGLES), speeds, color=colour, linewidth=2, label=label, solid_capstyle="round", solid_joinstyle="round")


def _text(fig, y, title, note):
    """Title and note, `y` inches from the top."""
    h = fig.get_figheight()
    fig.text(0.03, 1 - y / h, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 1 - (y + 0.33) / h, note, fontsize=9, color=MUTED, va="top", linespacing=1.5)


def _panels(fig, rows, cols, top):
    """Half-circle axes in a grid, below `top` inches of heading."""
    h, w = fig.get_figheight(), fig.get_figwidth()
    cell_w, cell_h = w / cols, (h - top) / rows
    size = min(cell_h - 0.95, 2 * (cell_w - 0.75))
    out = []
    for i in range(rows * cols):
        left = cell_w * (i % cols) + 0.4
        bottom = h - top - cell_h * (i // cols + 1) + 0.32
        # matplotlib centres the half circle in a square box
        box = ((left - size / 4) / w, bottom / h, size / w, size / h)
        out.append((box, left / w, (bottom + size + 0.27) / h))
    return out


def _capital(name):
    return name[0].upper() + name[1:]


def _family(plt, mid, file, title, names):
    fig = plt.figure(figsize=(9.6, 9.6))
    spots = _panels(fig, 2, 3, 0.85)
    for (box, x, y), k in zip(spots, range(len(WINDS))):
        ax = fig.add_axes(box, projection="polar")
        _axes(ax)
        for name, colour in zip(("current", *names), ("#8a8a8a", *SETUP_COLOURS)):
            _line(ax, mid[name][k], colour, _capital(name))
        fig.text(x + 0.03, y, f"{WINDS[k]} knots", fontsize=11, fontweight="bold", color=INK)
    handles, labels = ax.get_legend_handles_labels()
    labels = [textwrap.fill(n, 30) for n in labels]
    _, x, y = spots[5]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(x - 0.02, y - 0.08), frameon=False, labelcolor=INK, fontsize=9.5, labelspacing=1.0)
    _text(fig, 0.2, title, "Speed in km/h by angle to the wind, which blows from the top.")
    fig.savefig(DOCS / f"polar-{file}.svg", metadata={"Date": None})
    plt.close(fig)


def _overview(plt, mid):
    cols = 5
    rows = -(-len(OPTIONS) // cols)
    fig = plt.figure(figsize=(12, 1.3 + 3.75 * rows))
    for (name, speeds), (box, x, y) in zip(mid.items(), _panels(fig, rows, cols, 1.3)):
        ax = fig.add_axes(box, projection="polar")
        _axes(ax, small=True)
        for v, w, colour in zip(speeds, WINDS, WIND_COLOURS):
            _line(ax, v, colour, f"{w} knots")
            fig.text(x - 0.01, y, textwrap.fill(_capital(name), 27), fontsize=9, fontweight="bold", color=INK, va="bottom")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 1 - 0.15 / fig.get_figheight()), ncols=5, frameon=False, labelcolor=INK, fontsize=9)
    _text(fig, 0.2, "Every option at every wind", "Speed in km/h by angle to the wind, which blows from the top. Same scale throughout.")
    fig.savefig(DOCS / "polar-all.svg", metadata={"Date": None})
    plt.close(fig)


def draw(jobs=4, count=20):
    setups = [s for s, _ in calibrate.read()][:count]
    mid = dict(zip(OPTIONS, np.median(compare._map(_speeds, setups, jobs), axis=0)))
    with open(DOCS / "polars.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["option", "wind_kn", *(f"{a}deg" for a in ANGLES)])
        for name, table in mid.items():
            for w, row in zip(WINDS, table):
                out.writerow([name, w, *(f"{v:.1f}" for v in row)])
    redraw()


def redraw():
    """Draw the pictures from the saved speeds."""
    import matplotlib

    matplotlib.use("svg")
    matplotlib.rcParams.update({"svg.hashsalt": "landyacht", "font.family": "sans-serif", "svg.fonttype": "none"})
    import matplotlib.pyplot as plt

    mid = {}
    with open(DOCS / "polars.csv", newline="") as f:
        for name, _, *row in list(csv.reader(f))[1:]:
            mid.setdefault(name, []).append([float(v) for v in row])
    _overview(plt, mid)
    for file, title, names in FAMILIES:
        _family(plt, mid, file, title, names)

    now = compare.table(
        ["Angle to wind", *(f"{w} kn" for w in WINDS)],
        [[f"{a}°", *(f"{mid['current'][k][i]:.0f}" for k in range(len(WINDS)))] for i, a in enumerate(ANGLES) if a % 15 == 0],
    )
    pictures = "\n\n".join(f"## {title}\n\n![{title}](polar-{file}.svg)" for file, title, _ in FAMILIES)
    (DOCS / "polars.md").write_text(f"""# Polar diagrams

Generated by `python -m landyacht polars`. Don't edit by hand. The numbers behind every curve are in
[polars.csv](polars.csv).

Each curve is the median of the calibrated samples. 0° is straight into the wind,
90° has it square on the side, and 180° has it directly behind. Winds are at 10 m
height, as in forecasts.

Along the beach in a SW wind, the angle is 81° going to Glinks Gully and 99° to Baylys Beach.

The sharp corners, where speed drops as the kart turns away from the wind, are
where the sail stalls. The model's stall is abrupt, so expect a steep but smoother
change in practice, and at an angle that shifts by 10° or so with conditions.

Jibs, spinnakers and code zeros with a mainsail ignore the two sails
disturbing each other, so they are a best case. "Alone" means no mainsail.

![All options](polar-all.svg)

## Current kart, km/h

{now}

{pictures}
""")
