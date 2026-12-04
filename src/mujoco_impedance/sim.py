"""Closed-loop simulation runner and tracking metrics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .controllers import CONTROLLERS
from .kinematics import orientation_error, site_pose
from .model import Arm
from .trajectories import Trajectory, make_trajectory


@dataclass
class Push:
    """Constant external force on the hand (link 7) during ``[start, start + duration)``."""

    force: np.ndarray = field(default_factory=lambda: np.array([-15.0, 0.0, 0.0]))
    start: float = 5.0
    duration: float = 1.5

    def active(self, t: float) -> bool:
        return self.start <= t < self.start + self.duration


@dataclass
class Log:
    t: np.ndarray
    p: np.ndarray  # measured end-effector position
    p_d: np.ndarray  # reference position
    rot_err: np.ndarray  # orientation error norm [rad]
    tau: np.ndarray  # commanded torque (after saturation)
    q: np.ndarray
    push: np.ndarray  # bool, external force active
    qpos_frames: np.ndarray  # full qpos at render rate, for the GIF

    @property
    def pos_err(self) -> np.ndarray:
        return np.linalg.norm(self.p_d - self.p, axis=1)


@dataclass
class Metrics:
    rms_pos_err_mm: float
    max_pos_err_mm: float
    rms_rot_err_deg: float
    max_abs_tau: np.ndarray
    saturated_fraction: float
    push_deflection_mm: float | None = None

    def as_dict(self) -> dict:
        d = {
            "rms_pos_err_mm": round(self.rms_pos_err_mm, 2),
            "max_pos_err_mm": round(self.max_pos_err_mm, 2),
            "rms_rot_err_deg": round(self.rms_rot_err_deg, 3),
            "max_abs_tau_Nm": [round(float(x), 1) for x in self.max_abs_tau],
            "saturated_fraction": round(self.saturated_fraction, 4),
        }
        if self.push_deflection_mm is not None:
            d["push_deflection_mm"] = round(self.push_deflection_mm, 2)
        return d


def simulate(
    arm: Arm,
    controller_name: str = "impedance",
    trajectory: str | Trajectory = "eight",
    duration: float = 9.0,
    push: Push | None = None,
    frame_rate: float = 25.0,
    controller_kwargs: dict | None = None,
    trajectory_kwargs: dict | None = None,
    on_step: Callable[[mujoco.MjData], None] | None = None,
) -> tuple[Log, Trajectory]:
    """Run one closed-loop episode at the model's timestep (1 kHz by default)."""
    model = arm.model
    data = mujoco.MjData(model)
    arm.reset(data)
    p0 = data.site_xpos[arm.ee_site].copy()
    traj = (
        trajectory
        if isinstance(trajectory, Trajectory)
        else make_trajectory(trajectory, p0, **(trajectory_kwargs or {}))
    )
    ctrl = CONTROLLERS[controller_name](arm, **(controller_kwargs or {}))
    ctrl.reset(data)
    quat0 = site_pose(data, arm.ee_site)[1]

    dt = model.opt.timestep
    n = int(round(duration / dt))
    frame_every = max(1, int(round(1.0 / (frame_rate * dt))))
    rows = {k: [] for k in ("t", "p", "p_d", "rot_err", "tau", "q", "push")}
    frames = []
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]

    for i in range(n):
        t = i * dt
        # mj_step1 updates kinematics/dynamics for the current state; the controller reads
        # them, then mj_step2 applies the torque and integrates.
        mujoco.mj_step1(model, data)
        p_d, v_d, a_d = traj.sample(t)
        tau = np.clip(ctrl(data, p_d, v_d, a_d), lo, hi)
        data.ctrl[:] = tau
        pushing = push is not None and push.active(t)
        data.xfrc_applied[arm.hand_body, :3] = push.force if pushing else 0.0

        p, quat = site_pose(data, arm.ee_site)
        rows["t"].append(t)
        rows["p"].append(p)
        rows["p_d"].append(p_d)
        rows["rot_err"].append(np.linalg.norm(orientation_error(quat0, quat)))
        rows["tau"].append(tau)
        rows["q"].append(data.qpos[arm.qpos_ids].copy())
        rows["push"].append(pushing)
        if i % frame_every == 0:
            frames.append(data.qpos.copy())

        mujoco.mj_step2(model, data)
        if on_step is not None:
            on_step(data)

    log = Log(**{k: np.asarray(v) for k, v in rows.items()}, qpos_frames=np.asarray(frames))
    return log, traj


def compute_metrics(log: Log, arm: Arm, skip: float = 1.0, push: Push | None = None) -> Metrics:
    """Tracking metrics after the ramp-in (``skip`` seconds), excluding the push window.

    ``push_deflection_mm`` is the mean displacement of the end effector *along the push
    direction* (relative to the reference) over the last 0.5 s of the push, when the arm has
    settled against the external force.
    """
    mask = log.t >= skip
    if push is not None:
        mask &= ~((log.t >= push.start) & (log.t < push.start + push.duration + 1.0))
    err = log.pos_err
    limits = arm.torque_limits
    saturated = np.any(np.abs(log.tau) >= limits - 1e-9, axis=1)
    if not np.any(mask):
        raise ValueError("no samples left after removing the ramp-in and push window")
    deflection = None
    if push is not None:
        end = push.start + push.duration
        win = (log.t >= end - 0.5) & (log.t < end)
        direction = push.force / np.linalg.norm(push.force)
        deflection = float(np.mean((log.p - log.p_d)[win] @ direction) * 1e3)
    return Metrics(
        rms_pos_err_mm=float(np.sqrt(np.mean(err[mask] ** 2)) * 1e3),
        max_pos_err_mm=float(np.max(err[mask]) * 1e3),
        rms_rot_err_deg=float(np.degrees(np.sqrt(np.mean(log.rot_err[mask] ** 2)))),
        max_abs_tau=np.max(np.abs(log.tau), axis=0),
        saturated_fraction=float(np.mean(saturated)),
        push_deflection_mm=deflection,
    )
