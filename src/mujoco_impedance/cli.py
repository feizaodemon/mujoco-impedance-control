"""Command-line entry point: ``mujoco-impedance-demo``."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

FRAME_RATE = 15.0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mujoco-impedance-demo",
        description="Track a circle / figure-eight with a simulated Franka FR3 in MuJoCo.",
    )
    p.add_argument("--controller", choices=["impedance", "dls-ik"], default="impedance")
    p.add_argument("--trajectory", choices=["eight", "circle"], default="eight")
    p.add_argument("--duration", type=float, default=11.0, help="seconds (default: 11)")
    p.add_argument("--period", type=float, default=4.0, help="seconds per lap (default: 4)")
    p.add_argument("--push", type=float, default=15.0, help="push force [N], 0 disables")
    p.add_argument("--push-start", type=float, default=5.0)
    p.add_argument("--push-duration", type=float, default=1.5)
    p.add_argument("--stiffness", type=float, default=800.0, help="impedance K_p [N/m]")
    p.add_argument(
        "--friction-comp",
        type=float,
        default=1.0,
        help="impedance: fraction of the model's joint friction fed forward (0 = off)",
    )
    p.add_argument("--out", type=Path, default=Path("out"), help="output directory")
    p.add_argument("--gif", action="store_true", help="also render an animated GIF")
    p.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer")
    p.add_argument(
        "--readme-assets",
        action="store_true",
        help="regenerate every figure and number used in README.md into --out",
    )
    return p


def _controller_kwargs(name: str, args) -> dict:
    if name != "impedance":
        return {}
    from .controllers import ImpedanceGains

    return {
        "gains": ImpedanceGains(
            stiffness_pos=args.stiffness, friction_compensation=args.friction_comp
        )
    }


def _push(args):
    from .sim import Push

    if args.push <= 0:
        return None
    return Push(np.array([-args.push, 0.0, 0.0]), args.push_start, args.push_duration)


def run_single(args) -> dict:
    from .model import load_fr3
    from .render import plot_comparison, render_gif
    from .sim import compute_metrics, simulate

    arm = load_fr3()
    push = _push(args)
    log, traj = simulate(
        arm,
        args.controller,
        args.trajectory,
        duration=args.duration,
        push=push,
        frame_rate=FRAME_RATE,
        controller_kwargs=_controller_kwargs(args.controller, args),
        trajectory_kwargs={"period": args.period},
    )
    metrics = compute_metrics(log, arm, push=push).as_dict()
    print(json.dumps({args.controller: metrics}, indent=2))

    out = args.out
    stem = f"{args.controller}_{args.trajectory}"
    k = args.stiffness if args.controller == "impedance" else None
    plot = plot_comparison({args.controller: log}, traj, out / f"{stem}.png", push, k)
    print(f"plot  -> {plot}")
    if args.gif:
        print(f"gif   -> {render_gif(arm, log, traj, out / f'{stem}.gif', push, fps=FRAME_RATE)}")
    if args.viewer:
        _replay_in_viewer(arm, log)
    return metrics


def _replay_in_viewer(arm, log) -> None:
    import time

    import mujoco
    import mujoco.viewer

    data = mujoco.MjData(arm.model)
    with mujoco.viewer.launch_passive(arm.model, data) as viewer:
        while viewer.is_running():
            for qpos in log.qpos_frames:
                if not viewer.is_running():
                    break
                data.qpos[:] = qpos
                mujoco.mj_forward(arm.model, data)
                viewer.sync()
                time.sleep(1.0 / FRAME_RATE)


def readme_assets(args) -> dict:
    """Everything shown in README.md: comparison figure, hero GIF, ablation table."""
    from .controllers import ImpedanceGains
    from .model import load_fr3
    from .render import plot_comparison, render_gif
    from .sim import compute_metrics, simulate

    arm = load_fr3()
    push = _push(args)
    out = args.out
    results: dict = {
        "note": "MuJoCo simulation of the menagerie FR3 model, 1 kHz, not real-robot data.",
        "settings": {
            "duration_s": args.duration,
            "period_s": args.period,
            "push_N": args.push,
            "push_window_s": [args.push_start, args.push_start + args.push_duration],
            "impedance_stiffness_N_per_m": args.stiffness,
            "metrics_exclude": "first 1 s (ramp-in) and push window + 1 s",
        },
        "runs": {},
    }
    variants = {
        "impedance": ("impedance", {"gains": ImpedanceGains(stiffness_pos=args.stiffness)}),
        "impedance (no friction comp.)": (
            "impedance",
            {"gains": ImpedanceGains(stiffness_pos=args.stiffness, friction_compensation=0.0)},
        ),
        "impedance (50% friction comp.)": (
            "impedance",
            {"gains": ImpedanceGains(stiffness_pos=args.stiffness, friction_compensation=0.5)},
        ),
        "DLS-IK + computed torque": ("dls-ik", {}),
    }
    for traj_name in ("eight", "circle"):
        logs = {}
        for label, (ctrl, kw) in variants.items():
            log, traj = simulate(
                arm,
                ctrl,
                traj_name,
                duration=args.duration,
                push=push,
                frame_rate=FRAME_RATE,
                controller_kwargs=kw,
                trajectory_kwargs={"period": args.period},
            )
            logs[label] = (log, traj)
            metrics = compute_metrics(log, arm, push=push).as_dict()
            results["runs"][f"{traj_name} / {label}"] = metrics
            print(f"{traj_name:6s} {label:32s} {metrics}")
        main = {k: logs[k][0] for k in ("impedance", "DLS-IK + computed torque")}
        plot_comparison(
            main, logs["impedance"][1], out / f"compare_{traj_name}.png", push, args.stiffness
        )
        if traj_name == "eight":
            log, traj = logs["impedance"]
            render_gif(arm, log, traj, out / "impedance_eight.gif", push, fps=FRAME_RATE)
            log, traj = logs["DLS-IK + computed torque"]
            render_gif(arm, log, traj, out / "dls_ik_eight.gif", push, fps=FRAME_RATE)

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"assets -> {out}")
    return results


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")
    if args.readme_assets:
        readme_assets(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
