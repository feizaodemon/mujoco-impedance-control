"""Two torque-level Cartesian controllers for a 7-DOF arm.

Both controllers output joint torques and receive the same reference
``(p_d, v_d, a_d)`` for the end-effector position; the orientation is held at its initial
value. They differ in *how stiff* the robot is with respect to the outside world:

* :class:`CartesianImpedanceController` makes the end effector behave like a spring-damper
  around the reference. An external force ``F`` produces a steady deflection of ``F / K``.
* :class:`DlsIkController` first turns the Cartesian reference into a joint reference with
  damped-least-squares inverse kinematics, then tracks it with a stiff computed-torque joint
  controller. It tracks more tightly but yields much less when pushed.

Both use MuJoCo's own model for gravity/Coriolis compensation (``qfrc_bias``) and the
mass matrix, i.e. they assume a perfect dynamic model. Joint friction in the menagerie FR3
model is *not* compensated.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .kinematics import dls_solve, orientation_error, site_jacobian, site_pose
from .model import Arm


def _mass_matrix(model: mujoco.MjModel, data: mujoco.MjData, dofs: np.ndarray) -> np.ndarray:
    full = np.zeros((model.nv, model.nv))
    if hasattr(data, "qM"):  # MuJoCo 3.x signature
        mujoco.mj_fullM(model, full, data.qM)
    else:  # MuJoCo >= 4: mj_fullM(m, d, dst)
        mujoco.mj_fullM(model, data, full)
    return full[np.ix_(dofs, dofs)]


FRICTION_SMOOTHING = 0.01  # rad/s, width of the tanh used as a smooth sign()


def _jacobian_dot(model, data, site: int, dofs: np.ndarray) -> np.ndarray:
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    point = data.site_xpos[site].reshape(3, 1)
    mujoco.mj_jacDot(model, data, jacp, jacr, point, model.site_bodyid[site])
    return np.vstack([jacp, jacr])[:, dofs]


@dataclass
class ImpedanceGains:
    stiffness_pos: float = 800.0  # N/m, translational stiffness K_p
    stiffness_rot: float = 60.0  # Nm/rad, rotational stiffness K_r
    damping_ratio: float = 1.0  # zeta, applied per axis using the task-space inertia
    nullspace_stiffness: float = 10.0  # Nm/rad, pulls the elbow towards the start posture
    # Fraction of the model's Coulomb joint friction fed forward (0 = off, 1 = exact model
    # value, i.e. a best case with perfectly identified friction).
    friction_compensation: float = 1.0
    feedforward: bool = True  # add Lambda (a_d - Jdot qdot): reference acceleration not "felt"


class CartesianImpedanceController:
    r"""Cartesian impedance control with a dynamically consistent nullspace task.

    .. math::

        \tau = J^T\big(\Lambda(\ddot x_d - \dot J \dot q) + K e + D \dot e\big) + c(q,\dot q)
               + (I - J^T \bar J^T)\big(K_n (q_0 - q) - D_n \dot q\big)

    with ``Lambda = (J M^-1 J^T)^-1``, ``J_bar = M^-1 J^T Lambda`` and per-axis damping
    ``D_i = 2 zeta sqrt(K_i Lambda_ii)``.
    """

    def __init__(self, arm: Arm, gains: ImpedanceGains | None = None) -> None:
        self.arm = arm
        self.gains = gains or ImpedanceGains()
        g = self.gains
        self.K = np.diag([g.stiffness_pos] * 3 + [g.stiffness_rot] * 3)
        self.q_null: np.ndarray | None = None
        self.quat_d: np.ndarray | None = None

    def reset(self, data: mujoco.MjData) -> None:
        self.q_null = data.qpos[self.arm.qpos_ids].copy()
        self.quat_d = site_pose(data, self.arm.ee_site)[1]

    def __call__(self, data, p_d, v_d, a_d) -> np.ndarray:
        arm, model, g = self.arm, self.arm.model, self.gains
        if self.q_null is None:
            self.reset(data)
        dofs = arm.dofs
        q = data.qpos[arm.qpos_ids]
        dq = data.qvel[dofs]

        J = site_jacobian(model, data, arm.ee_site, dofs)
        M = _mass_matrix(model, data, dofs)
        M_inv = np.linalg.inv(M)
        Lambda = np.linalg.pinv(J @ M_inv @ J.T, rcond=1e-4)

        p, quat = site_pose(data, arm.ee_site)
        err = np.concatenate([p_d - p, orientation_error(self.quat_d, quat)])
        derr = np.concatenate([v_d, np.zeros(3)]) - J @ dq
        D = np.diag(2.0 * g.damping_ratio * np.sqrt(np.diag(self.K) * np.diag(Lambda)))

        wrench = self.K @ err + D @ derr
        if g.feedforward:
            # Desired task acceleration minus the velocity-product term J_dot q_dot.
            jdot_qdot = _jacobian_dot(model, data, arm.ee_site, dofs) @ dq
            wrench += Lambda @ (np.concatenate([a_d, np.zeros(3)]) - jdot_qdot)
        tau = J.T @ wrench

        # Nullspace posture task, projected so it does not disturb the end effector.
        kn = g.nullspace_stiffness
        tau_null = kn * (self.q_null - q) - 2.0 * np.sqrt(kn) * dq
        J_bar = M_inv @ J.T @ Lambda
        tau += (np.eye(len(dofs)) - J.T @ J_bar.T) @ tau_null

        if g.friction_compensation:
            # Coulomb friction feedforward along the *desired* joint velocity (smoothed sign).
            dq_d = J_bar @ np.concatenate([v_d, np.zeros(3)])
            f_c = g.friction_compensation * model.dof_frictionloss[dofs]
            tau += f_c * np.tanh(dq_d / FRICTION_SMOOTHING)

        tau += data.qfrc_bias[dofs]  # gravity + Coriolis/centrifugal
        return tau


@dataclass
class DlsIkGains:
    damping: float = 0.05  # lambda in the DLS solve
    ik_gain: float = 20.0  # 1/s, closes the loop on the IK reference pose
    joint_kp: float = 400.0  # 1/s^2, computed-torque proportional gain (omega_n = 20 rad/s)
    joint_kd: float = 40.0  # 1/s, critically damped for joint_kp = 400
    nullspace_gain: float = 1.0  # 1/s, joint-velocity pull towards the start posture


class DlsIkController:
    r"""Damped-least-squares IK followed by computed-torque joint tracking.

    The IK integrates a joint reference ``q_r`` on its own copy of the kinematics:

    .. math::

        \dot q_r = J^T(JJ^T + \lambda^2 I)^{-1}\big(v_d + k\,e(q_r)\big)
                   + (I - J^\dagger J)\,k_n (q_0 - q_r)

    and the robot tracks it with
    ``tau = M (qdd_r + Kp (q_r - q) + Kd (qd_r - qd)) + c(q, qd)``.
    """

    def __init__(self, arm: Arm, gains: DlsIkGains | None = None) -> None:
        self.arm = arm
        self.gains = gains or DlsIkGains()
        self.ik_data = mujoco.MjData(arm.model)
        self.q_ref: np.ndarray | None = None
        self.dq_ref = np.zeros(len(arm.dofs))
        self.ddq_ref = np.zeros(len(arm.dofs))

    def reset(self, data: mujoco.MjData) -> None:
        self.q_ref = data.qpos[self.arm.qpos_ids].copy()
        self.q_null = self.q_ref.copy()
        self.ik_data.qpos[:] = data.qpos
        mujoco.mj_kinematics(self.arm.model, self.ik_data)
        self.quat_d = site_pose(self.ik_data, self.arm.ee_site)[1]
        self.dq_ref[:] = 0.0
        self.ddq_ref[:] = 0.0

    def _ik_step(self, p_d, v_d, dt: float) -> None:
        arm, model, g = self.arm, self.arm.model, self.gains
        self.ik_data.qpos[arm.qpos_ids] = self.q_ref
        mujoco.mj_kinematics(model, self.ik_data)
        mujoco.mj_comPos(model, self.ik_data)
        J = site_jacobian(model, self.ik_data, arm.ee_site, arm.dofs)
        p, quat = site_pose(self.ik_data, arm.ee_site)
        err = np.concatenate([p_d - p, orientation_error(self.quat_d, quat)])
        twist = np.concatenate([v_d, np.zeros(3)]) + g.ik_gain * err

        dq = dls_solve(J, twist, g.damping)
        null = np.eye(len(arm.dofs)) - np.linalg.pinv(J) @ J
        dq += null @ (g.nullspace_gain * (self.q_null - self.q_ref))

        self.ddq_ref = (dq - self.dq_ref) / dt
        self.dq_ref = dq
        self.q_ref = self.q_ref + dq * dt

    def __call__(self, data, p_d, v_d, a_d) -> np.ndarray:
        arm, model, g = self.arm, self.arm.model, self.gains
        if self.q_ref is None:
            self.reset(data)
        self._ik_step(p_d, v_d, model.opt.timestep)
        dofs = arm.dofs
        q = data.qpos[arm.qpos_ids]
        dq = data.qvel[dofs]
        acc = self.ddq_ref + g.joint_kp * (self.q_ref - q) + g.joint_kd * (self.dq_ref - dq)
        return _mass_matrix(model, data, dofs) @ acc + data.qfrc_bias[dofs]


CONTROLLERS = {
    "impedance": CartesianImpedanceController,
    "dls-ik": DlsIkController,
}
