"""Small kinematics helpers shared by the controllers."""

from __future__ import annotations

import mujoco
import numpy as np


def site_pose(data: mujoco.MjData, site: int) -> tuple[np.ndarray, np.ndarray]:
    """World position and unit quaternion (w, x, y, z) of a site."""
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    return data.site_xpos[site].copy(), quat


def site_jacobian(model: mujoco.MjModel, data: mujoco.MjData, site: int, dofs) -> np.ndarray:
    """6 x n geometric Jacobian ``[J_pos; J_rot]`` of a site, restricted to ``dofs``."""
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site)
    return np.vstack([jacp, jacr])[:, dofs]


def orientation_error(q_desired: np.ndarray, q_current: np.ndarray) -> np.ndarray:
    """Rotation vector (world frame) that rotates ``q_current`` onto ``q_desired``.

    Uses the shortest path, so the result has norm <= pi.
    """
    q_err = np.empty(4)
    q_inv = np.empty(4)
    mujoco.mju_negQuat(q_inv, q_current)
    mujoco.mju_mulQuat(q_err, q_desired, q_inv)
    if q_err[0] < 0.0:
        q_err = -q_err
    rotvec = np.empty(3)
    mujoco.mju_quat2Vel(rotvec, q_err, 1.0)
    return rotvec


def dls_solve(jac: np.ndarray, twist: np.ndarray, damping: float) -> np.ndarray:
    """Damped least squares: ``J^T (J J^T + lambda^2 I)^-1 v``.

    With ``damping = 0`` and a full-row-rank ``J`` this equals the pseudo-inverse solution.
    Near a singularity the damping trades a small tracking error for bounded joint speeds.
    """
    m = jac.shape[0]
    return jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(m), twist)
