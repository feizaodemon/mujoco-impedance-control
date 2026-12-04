"""Analytic Cartesian reference trajectories (position, velocity, acceleration).

Every trajectory starts exactly at ``start`` with zero velocity and acceleration: the path
parameter ``phi`` is driven by a speed profile that ramps from 0 to the nominal angular rate
with a quintic smoothstep, so the reference is C2-continuous from rest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_PLANES = {
    "xy": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    "yz": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "xz": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
}


def phase(t: float, omega: float, ramp: float) -> tuple[float, float, float]:
    """Path parameter ``phi`` and its first two time derivatives.

    ``phi_dot`` rises from 0 to ``omega`` over ``ramp`` seconds following the quintic
    smoothstep ``s(u) = 6u^5 - 15u^4 + 10u^3`` and stays at ``omega`` afterwards.
    """
    if t <= 0.0:
        return 0.0, 0.0, 0.0
    if ramp <= 0.0 or t >= ramp:
        phi0 = 0.5 * omega * ramp if ramp > 0.0 else 0.0
        return phi0 + omega * (t - max(ramp, 0.0)), omega, 0.0
    u = t / ramp
    s = 6 * u**5 - 15 * u**4 + 10 * u**3
    s_int = u**6 - 3 * u**5 + 2.5 * u**4  # integral of s over [0, u]
    ds = 30 * u**4 - 60 * u**3 + 30 * u**2
    return omega * ramp * s_int, omega * s, omega * ds / ramp


@dataclass
class Trajectory:
    """Base class: subclasses define the path ``p(phi)`` and its derivatives in ``phi``."""

    start: np.ndarray
    period: float = 4.0
    ramp: float = 1.0
    plane: str = "yz"
    _u: np.ndarray = field(init=False, repr=False)
    _v: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.start = np.asarray(self.start, dtype=float)
        self._u, self._v = _PLANES[self.plane]

    @property
    def omega(self) -> float:
        return 2.0 * np.pi / self.period

    def shape(self, phi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(p - start, dp/dphi, d2p/dphi2)``."""
        raise NotImplementedError

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position, velocity and acceleration at time ``t``."""
        phi, dphi, ddphi = phase(t, self.omega, self.ramp)
        dp, p1, p2 = self.shape(phi)
        return self.start + dp, p1 * dphi, p2 * dphi**2 + p1 * ddphi


@dataclass
class Circle(Trajectory):
    """Circle of ``radius`` whose leftmost point (along the plane's first axis) is ``start``."""

    radius: float = 0.1

    def shape(self, phi):
        c, s = np.cos(phi), np.sin(phi)
        u, v, r = self._u, self._v, self.radius
        return (
            r * ((c - 1.0) * u + s * v),
            r * (-s * u + c * v),
            r * (-c * u - s * v),
        )


@dataclass
class FigureEight(Trajectory):
    """Lemniscate of Gerono centred on ``start``: ``(a sin phi, a/2 sin 2phi)``."""

    size: float = 0.12

    def shape(self, phi):
        a, u, v = self.size, self._u, self._v
        return (
            a * np.sin(phi) * u + 0.5 * a * np.sin(2 * phi) * v,
            a * np.cos(phi) * u + a * np.cos(2 * phi) * v,
            -a * np.sin(phi) * u - 2 * a * np.sin(2 * phi) * v,
        )


def make_trajectory(name: str, start: np.ndarray, **kwargs) -> Trajectory:
    if name == "circle":
        return Circle(start=start, **kwargs)
    if name in ("eight", "figure-eight"):
        return FigureEight(start=start, **kwargs)
    raise ValueError(f"unknown trajectory {name!r} (use 'circle' or 'eight')")
