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
    cl_max: float = 1.25
    cd_0: float = 0.06
    boom_max: float = 20.0  # degrees each side
    twist_max: float = 45.0  # how far the head can open beyond the boom, degrees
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


def coefficients(alpha, aspect, cl_max, cd_0):
    """Lift and drag of a thin sail from luffing, through stall, to square-on.

    `alpha` is in degrees. Below zero the sail just flaps.
    """
    alpha = np.maximum(alpha, 0.0)
    r = np.radians(alpha)
    slope = 0.11 / (1 + 2 / aspect)
    cl_a = np.minimum(slope * alpha, cl_max)
    cd_a = cd_0 + cl_a**2 / (np.pi * aspect * 0.8)
    normal = 1.2 * np.sin(r)
    cl_s = 1.35 * normal * np.cos(r)
    cd_s = cd_0 + normal * np.sin(r)
    stall = cl_max / slope + 7
    w = 1 / (1 + np.exp(-(alpha - stall) / 3))
    return cl_a * (1 - w) + cl_s * w, cd_a * (1 - w) + cd_s * w


def aero(s, wind_kn, twa, v):
    """Best forward force (N) at each speed `v`, and whether tipping limits it.

    `twa` is the angle between the heading and where the wind comes from.
    Returns (force, limited), where force includes air drag on pilot and frame.
    `limited` is set where the most powerful trim would lift a wheel, so the pilot has
    to ease. If every trim would lift one, the least-tipping trim is used.
    """
    v = np.atleast_1d(np.asarray(v, float))
    z, area, twist = s.strips()
    t = np.radians(twa)

    def apparent(height):
        w = wind_kn * KNOT * np.log(height / s.z0) / np.log(s.wind_z / s.z0)
        along = w * np.cos(t) + v[:, None]
        across = np.broadcast_to(w * np.sin(t), along.shape)
        return 0.5 * RHO * (along**2 + across**2), np.arctan2(across, along)

    q, beta = apparent(z)  # speed x strip
    boom = np.linspace(0, s.boom_max, 13)
    tw = np.linspace(0, s.twist_max, 6)
    trim = (boom[:, None, None] + tw[None, :, None] * twist).reshape(-1, len(z))
    alpha = np.degrees(beta)[:, None, :] - trim[None]
    aspect = (s.head_z - s.foot_z - s.foot_raise) ** 2 / area.sum()
    cl, cd = coefficients(alpha, aspect, s.cl_max, s.cd_0)
    sb, cb = np.sin(beta)[:, None], np.cos(beta)[:, None]
    qa = (q * area)[:, None]
    drive = (qa * (cl * sb - cd * cb)).sum(-1)
    heel = (qa * (cl * cb + cd * sb) * z).sum(-1)

    ok = heel <= s.righting_moment
    rows = np.arange(len(v))
    limited = ~ok[rows, drive.argmax(axis=1)]
    best = np.where(ok, drive, -np.inf).argmax(axis=1)
    best = np.where(ok.any(axis=1), best, heel.argmin(axis=1))
    drive = drive[rows, best]

    q_b, beta_b = apparent(np.array([0.7]))
    return drive - (q_b * s.cda * np.cos(beta_b))[:, 0], limited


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


def breakout_wind(s, slope=0.0):
    """Least wind (knots) that starts the kart from a fresh stop, unaided."""
    needed = s.mass * G * (s.c_break + slope)
    return first_wind(lambda w: any(aero(s, w, t, 0.0)[0][0] > needed for t in (75, 90, 105)))


def coast_distance(s, v0, slope=0.0):
    """How far (m) a push carries the kart with no wind."""
    x, v, dt = 0.0, v0, 0.05
    while v > 0 and x < 500:
        drag = 0.5 * RHO * s.cda * v * v + s.mass * G * (s.c_roll + s.c_roll_v * v + slope)
        v -= drag / s.mass * dt
        x += max(v, 0) * dt
    return x


def off_wind(heading, wind_from):
    """Angle between a heading and the wind's source, 0-180."""
    return abs((heading - wind_from + 180) % 360 - 180)
