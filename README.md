# MuJoCo Impedance Control: Franka FR3

[![CI](https://github.com/feizaodemon/mujoco-impedance-control/actions/workflows/ci.yml/badge.svg)](https://github.com/feizaodemon/mujoco-impedance-control/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.13-blue)
![No ROS](https://img.shields.io/badge/ROS-not%20required-lightgrey)

**Torque-level Cartesian impedance control and damped-least-squares IK for a simulated
7-DOF Franka FR3, written from scratch in NumPy + MuJoCo (no ROS).**
In simulation the impedance controller tracks a 24 × 12 cm figure-eight with **1.0 mm RMS
error**, and when the hand is pushed with 15 N it yields **18.5 mm, 98 % of the commanded
compliance F/K = 18.75 mm**. A stiff DLS-IK + computed-torque baseline tracks just as well
but gives way only 1.5 mm, so it is about 12× stiffer against the same push.

> All numbers on this page come from MuJoCo simulation of the
> [MuJoCo Menagerie FR3 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3)
> at 1 kHz ([`docs/media/results.json`](docs/media/results.json)). Nothing here was run on a
> real robot.

| Cartesian impedance (K = 800 N/m) | DLS-IK + computed torque |
|:---:|:---:|
| ![impedance](docs/media/impedance_eight.gif) | ![dls-ik](docs/media/dls_ik_eight.gif) |

Green: reference path. Orange: measured end-effector trail. Red arrow: 15 N push on the hand
between t = 5.0 s and 6.5 s.

![comparison](docs/media/compare_eight.png)

## Quick start

```bash
git clone https://github.com/feizaodemon/mujoco-impedance-control.git
cd mujoco-impedance-control
pip install -e .
mujoco-impedance-demo --gif          # writes out/impedance_eight.{png,gif} and prints metrics
```

The FR3 model (about 55 MB of meshes) is downloaded from a pinned Menagerie commit on the
first run and cached in `~/.cache/mujoco-impedance-control/`.

Useful options:

```bash
mujoco-impedance-demo --controller dls-ik --trajectory circle
mujoco-impedance-demo --stiffness 300 --push 20     # softer spring, harder push
mujoco-impedance-demo --friction-comp 0             # turn friction feedforward off
mujoco-impedance-demo --viewer                      # replay in the interactive MuJoCo viewer
mujoco-impedance-demo --readme-assets --out docs/media   # regenerate everything on this page
```

Headless machines render with EGL (`MUJOCO_GL=egl`, set automatically).

## Results

Figure-eight, 4 s per lap, 11 s episode, 15 N push along −x from 5.0 to 6.5 s. Tracking
metrics leave out the 1 s ramp-in and the push window plus 1 s of recovery.

| Controller | RMS error | Max error | RMS orientation error | Deflection under 15 N |
|---|---:|---:|---:|---:|
| Impedance, K = 800 N/m | **1.02 mm** | 1.51 mm | 0.21° | **18.47 mm** (F/K = 18.75) |
| Impedance, 50 % friction feedforward | 6.30 mm | 9.04 mm | 0.95° | 15.04 mm |
| Impedance, no friction feedforward | 10.41 mm | 15.73 mm | 1.54° | 10.88 mm |
| DLS-IK + computed torque | 1.21 mm | 1.63 mm | 0.79° | 1.53 mm |

The circle (r = 10 cm) gives the same picture: 1.09 mm vs 1.17 mm RMS, with 17.9 mm vs
2.7 mm deflection ([plot](docs/media/compare_circle.png)). No run hit a torque limit; the
largest torque is about 32 Nm on joint 2 (gravity).

**What the table shows**

- **Impedance means compliance, by design.** The deflection under a steady push matches
  F/K within 2 %, which is the property you want for contact tasks and safe human contact.
  The DLS-IK baseline holds position ~12× more stiffly, which suits free-space accuracy
  but would push hard into anything it touches.
- **Joint friction is the main error source.** The Menagerie model has Coulomb joint
  friction (`frictionloss`, 0.25 to 1.14 Nm). Without friction feedforward, the 800 N/m
  spring cannot overcome it and the error grows tenfold (10.4 mm). The 1.0 mm result uses the
  model's exact friction values, so it is a best case. On a real arm the friction must be
  identified, and the 50 % row shows what an under-estimate costs. Friction also resists the
  push, which is why deflection is below F/K without feedforward.
- **The stiff baseline hides friction behind gain.** Its joint loop (ω = 20 rad/s) simply
  overpowers friction, at the price of stiffness.

## How it works

Both controllers run at 1 kHz on the same reference (position, velocity and acceleration of
the flange); the orientation is held constant. Each step uses `mj_step1`, computes the torque
from the fresh kinematics, clips it to the FR3 limits (87 / 12 Nm), then `mj_step2`.

**Cartesian impedance** ([`controllers.py`](src/mujoco_impedance/controllers.py))

```
τ = Jᵀ [ Λ(ẍ_d − J̇q̇) + K e + D ė ] + c(q, q̇) + τ_friction
    + (I − Jᵀ J̄ᵀ) ( K_n (q₀ − q) − D_n q̇ )
```

- `e` is the 6-D pose error (position, and quaternion error as a rotation vector).
  `K = diag(800 N/m ×3, 60 Nm/rad ×3)`.
- `Λ = (J M⁻¹ Jᵀ)⁻¹` is the task-space inertia. Damping is set per axis to
  `D_i = 2ζ√(K_i Λ_ii)` with ζ = 1, so it scales with the inertia felt at the hand.
- `Λ(ẍ_d − J̇q̇)` is the acceleration feedforward, so the spring is not stretched just by
  following the path. `c(q, q̇)` (gravity + Coriolis) comes from MuJoCo's `qfrc_bias`.
- `τ_friction = f_c · tanh(q̇_d / 0.01)` feeds forward Coulomb friction along the desired
  joint velocity `q̇_d = J̄ ẋ_d`.
- The 7th degree of freedom is used by a posture task in the dynamically consistent
  nullspace (`J̄ = M⁻¹ Jᵀ Λ`), so it does not disturb the hand.

**DLS-IK + computed torque**

```
q̇_r = Jᵀ (J Jᵀ + λ² I)⁻¹ (v_d + k e(q_r)) + (I − J⁺J) k_n (q₀ − q_r)     λ = 0.05
τ   = M (q̈_r + K_p (q_r − q) + K_d (q̇_r − q̇)) + c(q, q̇)                 K_p = 400, K_d = 40
```

The IK integrates its own joint reference `q_r` on a separate `MjData`. The damping λ keeps
joint speeds bounded near singularities (a unit test checks the `1 / 2λ` bound).

**Trajectories** ([`trajectories.py`](src/mujoco_impedance/trajectories.py)) are analytic
circles and Gerono lemniscates. The path speed ramps up with a quintic smoothstep, so every
trajectory starts at the current pose with zero velocity and acceleration.

## Tests and CI

```bash
pip install -e ".[dev]"
pytest -q          # 27 tests, about 20 s
ruff check . && ruff format --check .
```

- Unit tests: trajectory derivatives against finite differences, the quaternion error,
  and the DLS solve (equals the pseudo-inverse at λ = 0, bounded near a singularity).
- Closed-loop tests on the FR3: both controllers track both paths with no torque
  saturation; a steady push gives deflection F/K within 10 % for K = 500 and 1000 N/m; the
  DLS baseline is at least 5× stiffer; friction feedforward reduces the error at least 3×.
- GitHub Actions runs ruff and the tests on Python 3.10 (oldest supported MuJoCo, 3.3.4),
  3.12 and 3.13.

## Limitations

- **Simulation only.** The controllers use MuJoCo's own mass matrix, bias forces and friction
  values, i.e. a perfect model. A real FR3 adds model error, sensor noise, latency and joint
  elasticity, and the Franka controller already compensates gravity itself.
- Orientation is held constant; the paths are planar and stay away from joint limits and
  singularities.
- No contact with the environment: the "push" is an external force on the hand.

## Layout

```
src/mujoco_impedance/
  model.py         download the Menagerie FR3, swap position actuators for torque motors
  trajectories.py  circle / figure-eight with analytic derivatives
  kinematics.py    Jacobian, quaternion error, damped least squares
  controllers.py   CartesianImpedanceController, DlsIkController
  sim.py           1 kHz closed loop, external push, metrics
  render.py        offscreen GIF and matplotlib figures
  cli.py           mujoco-impedance-demo
tests/             unit + closed-loop tests
docs/media/        figures, GIFs and results.json shown above
```

## 中文简介

在 MuJoCo 里仿真 Franka FR3 七轴机械臂，从零用 NumPy 实现力矩级笛卡尔阻抗控制（含任务空间惯量、
加速度前馈、零空间姿态和库仑摩擦前馈）和 DLS 逆运动学 + 计算力矩控制，跟踪圆和八字轨迹。
仿真结果：阻抗控制八字轨迹 RMS 误差 1.02 mm，15 N 推力下末端让开 18.47 mm，与设定柔顺度
F/K = 18.75 mm 相差 2 % 以内；DLS 基线跟踪误差相近（1.21 mm），但同样推力只让开 1.53 mm。
关掉摩擦前馈后误差升到 10.4 mm，说明关节摩擦是主要误差来源。以上全部是仿真数据，未在真机上运行。

## Credits

- Robot model: [MuJoCo Menagerie `franka_fr3`](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_fr3),
  Apache-2.0, derived from Franka Robotics' `franka_description`. It is downloaded at run
  time, not redistributed here; see [NOTICE](NOTICE).
- Simulator: [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0).

Code in this repository: [MIT](LICENSE).
