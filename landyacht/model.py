"""Speed prediction: balance sail drive against drag at each wind speed and course.

Everything works on numpy arrays of kart speed, so finding a steady speed is a
lookup on a speed grid rather than a time simulation.
"""

from dataclasses import dataclass, replace

import numpy as np

G = 9.81
RHO = 1.22
KNOT = 0.5144
V_GRID = np.arange(0.0, 25.0, 0.1)  # m/s
PUSH = 1.9  # m/s, about 7 km/h: a push from someone on foot
N_STRIPS = 8


@dataclass(frozen=True)
class Setup:
    """A kart, its pilot and the sand. Defaults are the current kart."""

    # sail
    sail_heights: tuple
    sail_chords: tuple
    foot_z: float
    head_z: float
    area: float = 3.79  # of the full, unshortened sail
    foot_raise: float = 0.0  # sail taken out at the foot, metres
    chord_scale: float = 1.0  # a wider sail on the same mast
    cl_max: float = 1.1  # of a flat sail; depth adds to it
    depth_lift: float = 4.0  # extra maximum lift per unit of depth/chord
    depth_min: float = 0.04  # flattest foot: 5 cm deep, as a fraction of chord
    depth_max: float = 0.14  # fullest foot: 15-20 cm
    cd_0: float = 0.06
    boom_max: float = 20.0  # degrees each side
    twist_max: float = 45.0  # how far the head can open beyond the boom, degrees
    # small sail ahead of the mast, a triangle; none on the real kart
    jib_area: float = 0.0
    jib_foot_z: float = 0.5
    jib_head_z: float = 3.0
    # asymmetric spinnaker on a pole ahead of the front wheel; none on the real kart
    kite_area: float = 0.0
    kite_foot_z: float = 0.6
    kite_head_z: float = 4.7
    kite_depth: float = 0.18
    kite_sheet: float = 35.0  # tightest angle, degrees: a spinnaker collapses closer to the wind
    main_up: bool = True
    # kart and pilot
    kart_mass: float = 21.0
    kart_x: float = 0.7
    pilot_mass: float = 80.0
    pilot_x: float = 0.20
    wheelbase: float = 2.0
    track: float = 1.72
    cda: float = 0.7  # drag area of pilot, frame and mast, m2
    # ground
    c_roll: float = 0.016  # rolling drag / weight
    c_roll_v: float = 0.008  # its growth per m/s
    c_break: float = 0.09  # drag / weight to leave a freshly settled stop
    # wind
    z0: float = 0.0007  # roughness length of flat wet sand, m
    wind_z: float = 10.0  # height that wind speeds refer to, m: as in forecasts

    @property
    def mass(self):
        return self.kart_mass + self.pilot_mass

    @property
    def cg_x(self):
        return (self.kart_mass * self.kart_x + self.pilot_mass * self.pilot_x) / self.mass

    @property
    def righting_moment(self):
        """Moment needed to lift the windward rear wheel, N m."""
        return self.mass * G * self.track / 2 * (1 - self.cg_x / self.wheelbase)

    def but(self, **changes):
        return replace(self, **changes)

    def strips(self):
        """Heights, areas and relative twist of horizontal sail strips."""

        def cut(foot):
            edges = np.linspace(foot, self.head_z, N_STRIPS + 1)
            z = (edges[1:] + edges[:-1]) / 2
            return z, np.interp(z, self.sail_heights, self.sail_chords) * np.diff(edges)

        full = cut(self.foot_z)[1].sum()
        z, a = cut(self.foot_z + self.foot_raise)
        a = a * self.area / full * self.chord_scale
        rise = (z - z[0]) / (self.head_z - self.foot_z)
        return z, a, np.minimum(rise * 1.5, 1.0)

    @property
    def sail_area(self):
        return self.strips()[1].sum()


def coefficients(alpha, aspect, cl_max, cd_0, depth=0.0, depth_lift=4.0):
    """Lift and drag of a thin sail from luffing, through stall, to square-on.

    `alpha` is in degrees. Below zero the sail just flaps. `depth` is the sail's
    curve as a fraction of its chord. A deeper sail lifts more at a given angle and
    stalls at a higher lift, but drags more and starts to flap sooner.
    """
    alpha = np.maximum(alpha, 0.0)
    r = np.radians(alpha)
    slope = 0.11 / (1 + 2 / aspect)
    top = cl_max + depth_lift * depth
    offset = 115 * depth  # degrees; thin circular arc
    fills = np.clip(alpha / (50 * depth + 1e-6), 0, 1)
    cl_a = np.minimum(slope * (alpha + offset), top) * fills
    cd_a = cd_0 + 2.5 * depth**2 + cl_a**2 / (np.pi * aspect * 0.8)
    normal = 1.2 * (1 + depth) * np.sin(r)
    cl_s = 1.35 * normal * np.cos(r)
    cd_s = cd_0 + normal * np.sin(r)
    stall = cl_max / slope + 7  # much the same angle at any depth
    w = 1 / (1 + np.exp(-(alpha - stall) / 3))
    return cl_a * (1 - w) + cl_s * w, cd_a * (1 - w) + cd_s * w


def _apparent(s, wind_kn, twa, v, height):
    """Dynamic pressure and apparent wind angle, by speed and height."""
    t = np.radians(twa)
    w = wind_kn * KNOT * np.log(height / s.z0) / np.log(s.wind_z / s.z0)
    along = w * np.cos(t) + v[:, None]
    across = np.broadcast_to(w * np.sin(t), along.shape)
    return 0.5 * RHO * (along**2 + across**2), np.arctan2(across, along)


def _sail(s, wind, z, area, aspect, angles, depth):
    """(drive, side force, heeling moment) of one sail, each by speed and trim."""
    q, beta = wind(z)
    alpha = np.degrees(beta)[:, None] - angles[None]
    cl, cd = coefficients(alpha, aspect, s.cl_max, s.cd_0, depth, s.depth_lift)
    sb, cb = np.sin(beta)[:, None], np.cos(beta)[:, None]
    qa = (q * area)[:, None]
    side = qa * (cl * cb + cd * sb)
    return np.array([(qa * (cl * sb - cd * cb)).sum(-1), side.sum(-1), (side * z).sum(-1)])


def _main(s, wind):
    z, area, twist = s.strips()
    boom = np.linspace(0, s.boom_max, 9)
    tw = np.linspace(0, s.twist_max, 5)
    foot_depth = np.linspace(s.depth_min, s.depth_max, 1 if s.depth_min == s.depth_max else 3)
    boom, tw, foot_depth = (a.reshape(-1, 1) for a in np.meshgrid(boom, tw, foot_depth))
    depth = foot_depth * (1 - 0.6 * twist)  # the battens hold the upper sail flatter
    aspect = (s.head_z - s.foot_z - s.foot_raise) ** 2 / area.sum()
    return _sail(s, wind, z, area, aspect, boom + tw * twist, depth[None])


def _headsail(s, wind, foot, head, area, taper, sheets, depth):
    """A sail ahead of the mast. The struts don't stop its sheet.

    It ignores the mainsail, so it is optimistic: in reality the two disturb each
    other, and the mainsail shelters it downwind.
    """
    edges = np.linspace(foot, head, 6)
    z = (edges[1:] + edges[:-1]) / 2
    up = (z - foot) / (head - foot)
    width = 1 - up if taper else np.sin(np.pi * (0.15 + 0.8 * up))  # triangle, or full in the middle
    angles = np.asarray(sheets, float)[:, None] + 10 * up
    return _sail(s, wind, z, area * width / width.sum(), min((head - foot) ** 2 / area, 4.0), angles, depth)


def sail_forces(s, wind_kn, twa, v):
    """Forces at the trim giving most drive without lifting a wheel.

    Returns an array by sail (main, headsail), force (drive, side, heeling moment)
    and speed, and whether tipping limits it.
    """
    v = np.atleast_1d(np.asarray(v, float))

    def wind(z):
        return _apparent(s, wind_kn, twa, v, z)

    main = _main(s, wind) if s.main_up else np.zeros((3, len(v), 1))
    if s.jib_area:
        head = _headsail(s, wind, s.jib_foot_z, s.jib_head_z, s.jib_area, True, np.linspace(10, 60, 11), 0.08)
    elif s.kite_area:
        head = _headsail(s, wind, s.kite_foot_z, s.kite_head_z, s.kite_area, False, np.linspace(s.kite_sheet, 110, 13), s.kite_depth)
    else:
        head = np.zeros((3, len(v), 1))
    n = head.shape[2]
    drive, _, heel = (main[:, :, :, None] + head[:, :, None, :]).reshape(3, len(v), -1)

    ok = np.abs(heel) <= s.righting_moment
    rows = np.arange(len(v))
    limited = ~ok[rows, drive.argmax(axis=1)]
    best = np.where(ok, drive, -np.inf).argmax(axis=1)
    best = np.where(ok.any(axis=1), best, np.abs(heel).argmin(axis=1))
    return np.array([main[:, rows, best // n], head[:, rows, best % n]]), limited


def aero(s, wind_kn, twa, v):
    """Best forward force (N) at each speed `v`, and whether tipping limits it.

    `twa` is the angle between the heading and where the wind comes from.
    Returns (force, limited), where force includes air drag on pilot and frame.
    `limited` is set where the most powerful trim would lift a wheel, so the pilot has
    to ease. If every trim would lift one, the least-tipping trim is used.
    """
    v = np.atleast_1d(np.asarray(v, float))
    sails, limited = sail_forces(s, wind_kn, twa, v)
    q_b, beta_b = _apparent(s, wind_kn, twa, v, np.array([0.7]))
    return sails[:, 0].sum(0) - (q_b * s.cda * np.cos(beta_b))[:, 0], limited


def net_force(s, wind_kn, twa, v, slope=0.0):
    """Force left over for acceleration, N. `slope` is positive uphill."""
    v = np.atleast_1d(np.asarray(v, float))
    force, limited = aero(s, wind_kn, twa, v)
    return force - s.mass * G * (s.c_roll + s.c_roll_v * v + slope), limited


def steady_speed(s, wind_kn, twa, slope=0.0, v0=PUSH):
    """Speed (km/h) the kart settles at after a push, and whether tipping limits it."""
    net, limited = net_force(s, wind_kn, twa, V_GRID, slope)
    i = int(round(v0 / 0.1))
    if net[i] > 0:
        stops = np.nonzero(net[i:] <= 0)[0]
        i = i + stops[0] if len(stops) else len(V_GRID) - 1
    else:
        goes = np.nonzero(net[: i + 1] > 0)[0]
        i = goes[-1] if len(goes) else 0
    return V_GRID[i] * 3.6, bool(limited[i])


WINDS = np.arange(2.0, 25.01, 0.25)


def first_wind(works):
    """Least wind in WINDS where `works(wind)`, or inf."""
    for w in WINDS:
        if works(w):
            return float(w)
    return float("inf")


def min_wind(s, twa, target_kmh=8.0, slope=0.0, v0=PUSH):
    """Least wind (knots) that takes the kart from a push to `target_kmh`, or inf."""
    top = target_kmh / 3.6
    v = np.linspace(min(v0, top), max(v0, top), 5)
    if v0 > top:
        v = v[:1]  # only has to hold the target speed
    return first_wind(lambda w: (net_force(s, w, twa, v, slope)[0] > 0).all())


def drag_limit(s, wind_kn, twa, target_kmh=8.0):
    """Most ground drag, as a fraction of weight, the kart can hold `target_kmh` through."""
    v = target_kmh / 3.6
    return max(aero(s, wind_kn, twa, v)[0][0] / (s.mass * G), 0.0)


def breakout_wind(s, slope=0.0):
    """Least wind (knots) that starts the kart from a fresh stop, unaided."""
    needed = s.mass * G * (s.c_break + slope)
    return first_wind(lambda w: any(aero(s, w, t, 0.0)[0][0] > needed for t in (75, 90, 105)))


def coast_distance(s, v0, slope=0.0):
    """How far (m) a push carries the kart with no wind, or inf if it doesn't stop."""
    x, v, dt = 0.0, v0, 0.05
    for _ in range(int(120 / dt)):
        if v <= 0:
            return x
        drag = 0.5 * RHO * s.cda * v * v + s.mass * G * (s.c_roll + s.c_roll_v * v + slope)
        v -= drag / s.mass * dt
        x += max(v, 0) * dt
    return float("inf")


def off_wind(heading, wind_from):
    """Angle between a heading and the wind's source, 0-180."""
    return abs((heading - wind_from + 180) % 360 - 180)
