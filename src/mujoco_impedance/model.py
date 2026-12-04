"""Load the Franka FR3 model from MuJoCo Menagerie and turn it into a torque-controlled arm.

The FR3 description (meshes + MJCF) is not vendored in this repository. On first use it is
downloaded from a pinned commit of https://github.com/google-deepmind/mujoco_menagerie
(Apache-2.0) into a local cache directory.

Menagerie ships the arm with *position* actuators. Impedance control needs direct joint
torques, so :func:`load_fr3` replaces them with plain motors whose control range equals the
FR3 joint torque limits.
"""

from __future__ import annotations

import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE_COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
_RAW_URL = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/"
    f"{MENAGERIE_COMMIT}/franka_fr3/"
)

#: FR3 joint torque limits [Nm] (same values as the menagerie actuator ``forcerange``).
FR3_TORQUE_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
#: Menagerie "home" posture [rad].
FR3_HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
#: Flange site defined by menagerie (end of link 7, where a tool would be attached).
EE_SITE = "attachment_site"


def cache_dir() -> Path:
    """Directory the FR3 files are cached in (override with ``MJIC_MODEL_DIR``)."""
    env = os.environ.get("MJIC_MODEL_DIR")
    if env:
        return Path(env)
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "mujoco-impedance-control" / f"franka_fr3-{MENAGERIE_COMMIT[:7]}"


def _download(rel: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(_RAW_URL + rel, timeout=60) as resp, open(tmp, "wb") as f:
        f.write(resp.read())
    tmp.replace(dest)


def ensure_fr3_files(verbose: bool = True) -> Path:
    """Return the directory holding ``scene.xml``, downloading the model if needed."""
    root = cache_dir()
    marker = root / ".complete"
    if marker.exists():
        return root
    if verbose:
        print(f"Downloading FR3 model from mujoco_menagerie@{MENAGERIE_COMMIT[:7]} -> {root}")
    for rel in ("fr3.xml", "scene.xml", "LICENSE"):
        _download(rel, root / rel)
    meshes = re.findall(r'file="([^"]+)"', (root / "fr3.xml").read_text())
    for name in sorted(set(meshes)):
        _download(f"assets/{name}", root / "assets" / name)
    marker.write_text(MENAGERIE_COMMIT + "\n")
    return root


@dataclass(frozen=True)
class Arm:
    """Compiled model plus the indices a controller needs."""

    model: mujoco.MjModel
    ee_site: int
    dofs: np.ndarray  # indices into qvel / qfrc for the 7 arm joints
    qpos_ids: np.ndarray  # indices into qpos for the 7 arm joints
    hand_body: int  # body the disturbance force is applied to
    torque_limits: np.ndarray

    def reset(self, data: mujoco.MjData, q: np.ndarray | None = None) -> None:
        mujoco.mj_resetData(self.model, data)
        data.qpos[self.qpos_ids] = FR3_HOME if q is None else q
        mujoco.mj_forward(self.model, data)


def load_fr3(timestep: float = 0.001) -> Arm:
    """Build the torque-controlled FR3 scene."""
    root = ensure_fr3_files()
    spec = mujoco.MjSpec.from_file(str(root / "scene.xml"))
    for act in list(spec.actuators):
        spec.delete(act)
    for i, limit in enumerate(FR3_TORQUE_LIMITS, start=1):
        act = spec.add_actuator(
            name=f"fr3_motor{i}", target=f"fr3_joint{i}", trntype=mujoco.mjtTrn.mjTRN_JOINT
        )
        act.set_to_motor()
        act.ctrlrange = [-limit, limit]
        act.ctrllimited = True
    for key in spec.keys:
        key.ctrl = np.zeros(len(FR3_TORQUE_LIMITS))
    spec.option.timestep = timestep
    model = spec.compile()

    joint_ids = [model.joint(f"fr3_joint{i}").id for i in range(1, 8)]
    return Arm(
        model=model,
        ee_site=model.site(EE_SITE).id,
        dofs=np.array([model.jnt_dofadr[j] for j in joint_ids]),
        qpos_ids=np.array([model.jnt_qposadr[j] for j in joint_ids]),
        hand_body=model.body("fr3_link7").id,
        torque_limits=FR3_TORQUE_LIMITS.copy(),
    )
