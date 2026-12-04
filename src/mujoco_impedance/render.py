"""Offscreen GIF rendering and matplotlib result plots."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .model import Arm
from .sim import Log, Push
from .trajectories import Trajectory

REF_RGBA = np.array([0.20, 0.80, 0.35, 0.9], dtype=np.float32)
TRAIL_RGBA = np.array([1.00, 0.55, 0.10, 1.0], dtype=np.float32)
PUSH_RGBA = np.array([0.90, 0.15, 0.15, 1.0], dtype=np.float32)


def _add_sphere(scene: mujoco.MjvScene, pos, radius: float, rgba) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0]),
        np.asarray(pos, dtype=float),
        np.eye(3).ravel(),
        rgba,
    )
    scene.ngeom += 1


def _add_arrow(scene: mujoco.MjvScene, start, end, width: float, rgba) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba
    )
    mujoco.mjv_connector(
        geom, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(start, float), np.asarray(end, float)
    )
    scene.ngeom += 1


def default_camera(lookat: np.ndarray) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat * np.array([0.7, 1.0, 0.85])  # between the base and the hand
    cam.distance = 1.0
    cam.azimuth = 150.0
    cam.elevation = -14.0
    return cam


def render_gif(
    arm: Arm,
    log: Log,
    traj: Trajectory,
    path: str | Path,
    push: Push | None = None,
    size: tuple[int, int] = (480, 360),
    fps: float = 15.0,
    speed: float = 1.0,
) -> Path:
    """Render the logged episode with the reference path (green) and actual trail (orange)."""
    import imageio.v3 as iio

    model = arm.model
    data = mujoco.MjData(model)
    width, height = size
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = default_camera(traj.start)

    steps_per_frame = int(round(len(log.t) / len(log.qpos_frames)))
    ref_pts = np.array([traj.sample(t)[0] for t in np.linspace(traj.ramp, log.t[-1], 160)])
    frames = []
    stride = max(1, int(round(speed)))
    for k in range(0, len(log.qpos_frames), stride):
        data.qpos[:] = log.qpos_frames[k]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        scene = renderer.scene
        for p in ref_pts:
            _add_sphere(scene, p, 0.0025, REF_RGBA)
        i = k * steps_per_frame
        for p in log.p[: i + 1 : 25][-160:]:
            _add_sphere(scene, p, 0.0045, TRAIL_RGBA)
        if push is not None and log.push[min(i, len(log.push) - 1)]:
            hand = data.xpos[arm.hand_body]
            direction = push.force / np.linalg.norm(push.force)
            _add_arrow(scene, hand - 0.22 * direction, hand - 0.03 * direction, 0.012, PUSH_RGBA)
        frames.append(renderer.render().copy())
    renderer.close()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Frames were logged at `fps`; showing every `stride`-th one plays back `stride` x faster.
    iio.imwrite(path, np.stack(frames), duration=1000.0 / fps, loop=0)
    return path


def plot_comparison(
    runs: dict[str, Log],
    traj: Trajectory,
    path: str | Path,
    push: Push | None = None,
    stiffness: float | None = None,
) -> Path:
    """Three-panel figure: path in the trajectory plane, error norm, push-direction offset."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#e8710a", "#1a73e8", "#9334e6", "#188038"]
    u, v = traj._u, traj._v
    axes_names = "xyz"
    u_name = axes_names[int(np.argmax(u))]
    v_name = axes_names[int(np.argmax(v))]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1.5, 1.5]})
    ax = axes[0]
    first = next(iter(runs.values()))
    ref = first.p_d
    ax.plot(ref @ u * 1e3, ref @ v * 1e3, color="#5f6368", lw=2.5, ls="--", label="reference")
    for (name, log), c in zip(runs.items(), colors, strict=False):
        ax.plot(log.p @ u * 1e3, log.p @ v * 1e3, color=c, lw=1.2, label=name)
    ax.set_xlabel(f"{u_name} [mm]")
    ax.set_ylabel(f"{v_name} [mm]")
    ax.set_title("End-effector path")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=8, loc="best")

    for ax in axes[1:]:
        if push is not None:
            ax.axvspan(push.start, push.start + push.duration, color="#d93025", alpha=0.10)
        ax.grid(alpha=0.3)
        ax.set_xlabel("time [s]")

    for (name, log), c in zip(runs.items(), colors, strict=False):
        axes[1].plot(log.t, log.pos_err * 1e3, color=c, lw=1.2, label=name)
    axes[1].set_ylabel("|p_d - p| [mm]")
    axes[1].set_title("Position tracking error")
    axes[1].legend(fontsize=8)

    if push is not None:
        direction = push.force / np.linalg.norm(push.force)
        for (name, log), c in zip(runs.items(), colors, strict=False):
            axes[2].plot(log.t, (log.p - log.p_d) @ direction * 1e3, color=c, lw=1.2, label=name)
        if stiffness:
            expected = np.linalg.norm(push.force) / stiffness * 1e3
            label = f"|F|/K = {expected:.1f}"
            axes[2].axhline(expected, color="#5f6368", ls=":", lw=1.2, label=label)
        axes[2].set_ylabel("displacement along push [mm]")
        axes[2].set_title(f"Response to a {np.linalg.norm(push.force):.0f} N push (shaded)")
        axes[2].legend(fontsize=8)
    else:
        axes[2].set_visible(False)

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
