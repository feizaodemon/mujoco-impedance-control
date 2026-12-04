"""Closed-loop checks on the FR3 model (downloaded from mujoco_menagerie on first use).

The bounds are deliberately loose: they guard against regressions such as a sign error or a
broken feedforward term, not against small numerical changes between MuJoCo versions.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.fr3


@pytest.fixture(scope="module")
def arm():
    from mujoco_impedance.model import load_fr3

    return load_fr3()


def _run(arm, controller, traj="eight", push=None, duration=9.0, **kw):
    from mujoco_impedance.sim import compute_metrics, simulate

    log, _ = simulate(arm, controller, traj, duration=duration, push=push, controller_kwargs=kw)
    return log, compute_metrics(log, arm, push=push)


def test_model_is_torque_controlled(arm):
    m = arm.model
    assert m.nu == 7 and m.opt.timestep == pytest.approx(0.001)
    np.testing.assert_allclose(m.actuator_gainprm[:, 0], 1.0)
    np.testing.assert_allclose(m.actuator_biasprm, 0.0)
    np.testing.assert_allclose(m.actuator_ctrlrange[:, 1], arm.torque_limits)


@pytest.mark.parametrize("controller", ["impedance", "dls-ik"])
@pytest.mark.parametrize("traj", ["circle", "eight"])
def test_tracks_reference(arm, controller, traj):
    log, m = _run(arm, controller, traj)
    assert m.rms_pos_err_mm < 3.0
    assert m.rms_rot_err_deg < 2.0
    assert m.saturated_fraction == 0.0
    assert np.all(np.isfinite(log.tau))


def test_impedance_deflection_matches_stiffness(arm):
    """A static push F should displace the hand by about F / K."""
    from mujoco_impedance.controllers import ImpedanceGains
    from mujoco_impedance.sim import Push

    push = Push(np.array([-15.0, 0.0, 0.0]), start=5.0, duration=1.5)
    for k in (500.0, 1000.0):
        _, m = _run(arm, "impedance", push=push, gains=ImpedanceGains(stiffness_pos=k))
        assert m.push_deflection_mm == pytest.approx(15.0 / k * 1e3, rel=0.1)


def test_dls_ik_is_much_stiffer_than_impedance(arm):
    from mujoco_impedance.sim import Push

    push = Push()
    _, imp = _run(arm, "impedance", push=push)
    _, ik = _run(arm, "dls-ik", push=push)
    assert ik.push_deflection_mm * 5 < imp.push_deflection_mm


def test_friction_compensation_reduces_error(arm):
    from mujoco_impedance.controllers import ImpedanceGains

    _, off = _run(arm, "impedance", gains=ImpedanceGains(friction_compensation=0.0))
    _, on = _run(arm, "impedance")
    assert on.rms_pos_err_mm * 3 < off.rms_pos_err_mm


def test_cli_smoke(tmp_path):
    from mujoco_impedance.cli import main

    main(["--duration", "3", "--push", "0", "--out", str(tmp_path)])
    assert (tmp_path / "impedance_eight.png").stat().st_size > 10_000
