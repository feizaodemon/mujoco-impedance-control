import numpy as np
import pytest

from mujoco_impedance.trajectories import Circle, FigureEight, make_trajectory, phase

START = np.array([0.55, 0.0, 0.62])


@pytest.mark.parametrize("cls", [Circle, FigureEight])
def test_starts_at_rest_on_start_point(cls):
    p, v, a = cls(start=START).sample(0.0)
    np.testing.assert_allclose(p, START, atol=1e-12)
    np.testing.assert_allclose(v, 0.0, atol=1e-12)
    np.testing.assert_allclose(a, 0.0, atol=1e-12)


@pytest.mark.parametrize("cls", [Circle, FigureEight])
@pytest.mark.parametrize("plane", ["xy", "yz", "xz"])
def test_derivatives_match_finite_differences(cls, plane):
    traj = cls(start=START, plane=plane, period=3.0, ramp=1.2)
    h = 1e-5
    for t in np.linspace(0.05, 6.0, 37):
        p_m, v_m, _ = traj.sample(t - h)
        p_p, v_p, _ = traj.sample(t + h)
        _, v, a = traj.sample(t)
        np.testing.assert_allclose((p_p - p_m) / (2 * h), v, atol=1e-6)
        np.testing.assert_allclose((v_p - v_m) / (2 * h), a, atol=1e-4)


def test_phase_is_continuous_at_ramp_end():
    omega, ramp = 2.0, 1.5
    before = np.array(phase(ramp - 1e-9, omega, ramp))
    after = np.array(phase(ramp + 1e-9, omega, ramp))
    np.testing.assert_allclose(before, after, atol=1e-6)
    assert after[1] == pytest.approx(omega)


def test_circle_radius_and_eight_extent():
    circle = Circle(start=START, radius=0.1, plane="yz", ramp=0.0)
    pts = np.array([circle.sample(t)[0] for t in np.linspace(0, circle.period, 200)])
    centre = START + np.array([0.0, -0.1, 0.0])
    np.testing.assert_allclose(np.linalg.norm(pts - centre, axis=1), 0.1, atol=1e-12)

    eight = FigureEight(start=START, size=0.12, plane="yz", ramp=0.0)
    pts = np.array([eight.sample(t)[0] for t in np.linspace(0, eight.period, 400)])
    assert np.ptp(pts[:, 1]) == pytest.approx(0.24, abs=1e-4)
    assert np.ptp(pts[:, 2]) == pytest.approx(0.12, abs=1e-4)
    np.testing.assert_allclose(pts[:, 0], START[0])


def test_make_trajectory_rejects_unknown_name():
    with pytest.raises(ValueError):
        make_trajectory("square", START)
