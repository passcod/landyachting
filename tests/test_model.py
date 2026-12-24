import numpy as np
import pytest

from landyacht import calibrate, compare, motor, polars, sails, sandtiger, turns, wheels
from landyacht import model as m
from landyacht.kart import load, part_mass, weigh


@pytest.fixture(scope="module")
def samples():
    return calibrate.read()


@pytest.fixture(scope="module")
def setup(samples):
    return samples[0][0]


def test_tube_mass_matches_hand_calculation():
    tube = dict(shape="tube", od=0.02, wall=0.001, length=1.0, material="steel")
    assert part_mass(tube, {"steel": 7900}) == pytest.approx(0.4715, abs=1e-3)


def test_weight_and_balance_are_plausible():
    mass, sd, x, z = weigh(load())
    assert 15 < mass < 30 and 0 < sd < 5
    assert 0 < x < load()["geometry"]["wheelbase"]["value"]


def test_sail_area_and_cut(setup):
    s = setup.but(area=3.79, chord_scale=1.0)
    assert s.sail_area == pytest.approx(3.79)
    assert s.but(foot_raise=0.31).sail_area == pytest.approx(3.79 * 0.90, rel=0.01)


def test_coefficients_limits():
    cl, cd = m.coefficients(np.array([-10.0, 0.0, 12.0, 90.0]), 4.0, 1.25, 0.06)
    assert cl[0] == pytest.approx(0, abs=0.02) and cl[1] == pytest.approx(0, abs=0.02)
    assert cl[2] > 0.8  # attached
    assert cl[3] == pytest.approx(0, abs=0.01) and cd[3] == pytest.approx(1.26, abs=0.02)


def test_deeper_sail_lifts_more_and_drags_more():
    cl, cd = zip(*(m.coefficients(np.array([10.0]), 4.0, 1.1, 0.06, d) for d in (0.0, 0.04, 0.14)))
    assert cl[0] < cl[1] < cl[2] and cd[0] < cd[1] < cd[2]


def test_coasting_ends_even_when_slope_cancels_drag(setup):
    assert m.coast_distance(setup, 1.5, -(setup.c_roll + 0.001)) == float("inf")


def test_no_wind_means_no_drive(setup):
    assert m.steady_speed(setup, 0.01, 90)[0] == 0
    assert m.min_wind(setup, 0) == float("inf")  # can't sail straight into it


def test_off_wind():
    assert m.off_wind(144.4, 225) == pytest.approx(80.6)
    assert m.off_wind(324.4, 225) == pytest.approx(99.4)
    assert m.off_wind(350, 10) == pytest.approx(20)


def test_uphill_and_heavier_need_more_wind(setup):
    base = m.min_wind(setup, 100)
    assert m.min_wind(setup, 100, slope=0.02) > base
    assert m.min_wind(setup.but(pilot_mass=setup.pilot_mass + 40), 100) > base


def test_more_boom_never_reduces_standing_drive(setup):
    force = [m.aero(setup.but(boom_max=b), 10, 100, 0.0)[0][0] for b in (18, 36, 72)]
    assert force == sorted(force)


def test_saved_samples_agree_with_observations(samples):
    assert len(samples) >= 50
    assert all(calibrate.agrees(s, site) for s, site in samples)


def test_fun_threshold_not_used_in_calibration(samples):
    """Owners: with a pilot it 'starts being fun' at 11-12 knots. Not fitted to."""
    winds = [compare.score(s)["15 km/h, kn"] for s, _ in samples[:30]]
    assert 10.5 <= np.median(winds) <= 12.5


def test_wheel_lift_not_used_in_calibration(samples):
    """Owners: a wheel often lifts at speed, and 15-20 knots is when it gets very fast."""
    assert 12 <= np.median([compare.score(s)["wheel can lift, kn"] for s, _ in samples[:15]]) <= 18


def test_best_angle_moves_away_from_the_wind_as_it_strengthens(samples):
    s, angles = samples[0][0], range(60, 141, 10)
    best = [max(angles, key=lambda a: m.steady_speed(s, w, a)[0]) for w in (10, 15, 20)]
    assert best == sorted(best)


def test_gybing_keeps_more_speed_than_tacking(samples):
    _, tack, gybe, *_ = turns._score(samples[0][0])[12, 2.5, 0.6]
    assert gybe > tack > 0


def test_less_grip_means_a_wider_turn():
    nets = [np.zeros_like(m.V_GRID)] * len(turns.ANGLES)
    widths = [turns.turn(nets, 100, 8.0, 2.5, False, grip)[3] for grip in (0.4, 0.6, 5.0)]
    assert widths[0] > widths[1] > widths[2] == pytest.approx(5.0, abs=0.1)


def test_new_sail_shapes_add_the_drawn_area(setup):
    longer = sails.reshape(setup, sails.SHAPES["foot 10 cm longer"][0])
    assert longer.sail_area / setup.sail_area == pytest.approx(1.05, abs=0.01)


def test_jib_adds_drive(setup):
    assert m.aero(setup.but(jib_area=0.75), 10, 80, 3.0)[0][0] > m.aero(setup, 10, 80, 3.0)[0][0]


def test_spinnaker_helps_downwind_but_collapses_upwind(setup):
    kite = setup.but(kite_area=3.0)
    assert m.steady_speed(kite, 12, 144)[0] > m.steady_speed(setup, 12, 144)[0] + 2
    assert m.sail_forces(kite, 12, 40, 3.0)[0][1, 0, 0] <= 0


def test_polar_speed_matches_the_fine_grid(setup):
    for angle in (45, 80, 120, 150):
        assert polars.speed(setup, 12, angle) == pytest.approx(m.steady_speed(setup, 12, angle)[0], abs=0.8)


def test_every_option_is_drawn_once():
    names = [n for _, _, names in polars.FAMILIES for n in names]
    assert sorted(names) == sorted(set(polars.OPTIONS) - {"current"})


def test_motor_must_beat_the_drag_of_settled_wheels(setup):
    assert motor.kick(setup, 150, 250, 0.20) is None
    seconds, metres, wh = motor.kick(setup, 300, 500, 0.20)
    assert seconds < 5 and wh < 1


def test_bigger_wider_or_shared_wheels_sink_less():
    assert wheels.sinkage() == 1
    assert wheels.sinkage(0.55) < 1 and wheels.sinkage(width=0.2) < 1 and 2 * wheels.sinkage(load=0.5) < 1


def test_sand_tiger_is_faster_and_sails_in_less_wind():
    pairs, tries = sandtiger.samples(5)
    assert tries < 15  # measured sizes alone nearly match what was seen
    for big, small in pairs:
        assert big.sail_area == pytest.approx(9.3, abs=1)
        assert m.min_wind(big, 90) < m.min_wind(small, 90)
        assert m.steady_speed(big, 15, 90)[0] > m.steady_speed(small, 15, 90)[0]
