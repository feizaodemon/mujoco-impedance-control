import mujoco
import numpy as np
import pytest

from mujoco_impedance.kinematics import dls_solve, orientation_error


def _quat_from_rotvec(rotvec):
    q = np.empty(4)
    mujoco.mju_axisAngle2Quat(q, rotvec / np.linalg.norm(rotvec), np.linalg.norm(rotvec))
    return q


def test_orientation_error_zero_for_identical_quaternions():
    q = _quat_from_rotvec(np.array([0.3, -0.2, 0.5]))
    np.testing.assert_allclose(orientation_error(q, q), 0.0, atol=1e-12)


@pytest.mark.parametrize("rotvec", [[0.1, 0.0, 0.0], [0.0, -0.4, 0.2], [1.0, 1.0, -0.5]])
def test_orientation_error_recovers_world_frame_rotation(rotvec):
    rotvec = np.array(rotvec)
    q_cur = _quat_from_rotvec(np.array([0.2, 0.7, -0.1]))
    q_rel = _quat_from_rotvec(rotvec)
    q_des = np.empty(4)
    mujoco.mju_mulQuat(q_des, q_rel, q_cur)  # rotate q_cur by rotvec in the world frame
    np.testing.assert_allclose(orientation_error(q_des, q_cur), rotvec, atol=1e-9)


def test_orientation_error_takes_shortest_path():
    q = _quat_from_rotvec(np.array([0.0, 0.0, 0.3]))
    np.testing.assert_allclose(orientation_error(q, -q), 0.0, atol=1e-12)


def test_dls_equals_pseudo_inverse_without_damping():
    rng = np.random.default_rng(0)
    jac = rng.normal(size=(6, 7))
    twist = rng.normal(size=6)
    np.testing.assert_allclose(dls_solve(jac, twist, 0.0), np.linalg.pinv(jac) @ twist, atol=1e-10)


def test_dls_bounds_joint_speed_near_singularity():
    jac = np.diag([1.0, 1.0, 1e-6])  # nearly lost one direction
    twist = np.array([0.0, 0.0, 1.0])
    undamped = dls_solve(jac, twist, 0.0)
    damped = dls_solve(jac, twist, 0.05)
    assert np.linalg.norm(undamped) > 1e5
    assert np.linalg.norm(damped) < 1.0 / (2 * 0.05) + 1e-9  # max of s / (s^2 + l^2)
