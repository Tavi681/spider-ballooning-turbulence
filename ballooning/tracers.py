# Copyright (c) 2026 PoliPhysics Junior Lab, CAMPUS Research Institute, NUST POLITEHNICA Bucharest
# Licensed under the MIT License (see LICENSE file in the repository root).

"""Massless point tracers paired with a bundle run (tracers.py).

A paired tracer is advected by the *same* Kinematic Simulation field as its
bundle run (same ``(sigma, ell, U_h, N_k, seed, lambda)``, hence the same
modes), with the bundle's quasi-steady vertical drift imposed on top:

    dx/dt = u(x, t) + U0(z) z_hat.

Time origin and start point match phase 2 of
``integrator._simulate_clamped_release``: ``t`` is reset to 0 at release, the
flow is switched on at release, and the spider sits at ``(0, 0, z0)`` there
(phase 1 pins its three position DOFs, so it never leaves the release point).

The integrator is the RK4 scheme of ``scripts/stage_b_checks.py::_tracer_drift_one``,
generalized from a constant ``U0`` to a height-dependent ``U0(z)``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def paired_tracer(ks, U0_of_z: Callable[[float], float], z0: float, h: float,
                  t_end: float, dt: float = 1e-3) -> dict:
    """Advect one massless tracer in ``ks`` until it exits or times out.

    Args:
        ks: ``KinematicSimulation`` -- must be the bundle run's field.
        U0_of_z: imposed vertical drift [m/s] as a function of the tracer height.
        z0: release height [m] (start point is ``(0, 0, z0)`` at ``t = 0``).
        h: "rise" threshold [m]; ``z <= 0`` is "fall".
        t_end: timeout [s].
        dt: fixed RK4 step [s].

    Returns:
        ``{"outcome": "rise" | "fall" | "timeout", "exit_time": float}``.
    """
    dt = float(dt)
    h = float(h)
    t_end = float(t_end)

    def rhs(xx: np.ndarray, tt: float) -> np.ndarray:
        uu = ks.u(xx, tt)
        return np.array([uu[0], uu[1], uu[2] + float(U0_of_z(float(xx[2])))])

    x = np.array([0.0, 0.0, float(z0)])
    t = 0.0
    while t < t_end - 0.5 * dt:
        k1 = rhs(x, t)
        k2 = rhs(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = rhs(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = rhs(x + dt * k3, t + dt)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt
        if x[2] >= h:
            return {"outcome": "rise", "exit_time": t}
        if x[2] <= 0.0:
            return {"outcome": "fall", "exit_time": t}
    return {"outcome": "timeout", "exit_time": t}
