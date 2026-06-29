"""Closed-loop demo for Module 2 (Vehicle Controller — LADRC).

Simulates a differential UGV (unicycle motion + first-order wheel plant) and
drives it with the LADRC controller.  Shows:
    1. Lane-follow convergence from an offset
    2. Obstacle-avoid pass-through
    3. Face-orient rotate in place
    4. Step disturbance rejection (LADRC showcase)

No hardware.

    python scripts/control_demo.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ugvc.core.types import DriveIntent, DriveMode
from ugvc.control import ControllerConfig, VehicleController


def simulate(intent_fn, steps=400, dt=0.02, y0=0.4, theta0=0.0, disturbance_fn=None):
    """Simulate closed-loop control with a first-order wheel plant.

    Parameters
    ----------
    intent_fn : callable(t, Y, theta) → DriveIntent
    steps : int
    dt : float
    y0 : float — initial lateral offset (m)
    theta0 : float — initial heading (rad)
    disturbance_fn : callable(t) → float, optional — additive speed disturbance
    """
    cfg = ControllerConfig(control_dt=dt)
    ctl = VehicleController(cfg)
    vmax, tau, L = cfg.v_max, 0.05, cfg.track_width_m
    Y, theta, vl, vr = y0, theta0, 0.0, 0.0
    rows = []
    for k in range(steps):
        t = k * dt
        intent = intent_fn(t, Y, theta)
        cmd = ctl.compute(intent, vl, vr, dt)

        # First-order wheel plant: v_wheel → duty * vmax with time constant tau
        a = dt / (tau + dt)
        vl += a * (cmd.left_duty * vmax - vl)
        vr += a * (cmd.right_duty * vmax - vr)

        # Optional disturbance (e.g. wind, slope)
        if disturbance_fn is not None:
            d = disturbance_fn(t)
            vl += d * dt
            vr += d * dt

        v_act = 0.5 * (vl + vr)
        omega_act = (vr - vl) / L
        theta += omega_act * dt
        Y += v_act * math.sin(theta) * dt
        rows.append((t, Y, math.degrees(theta), cmd.left_duty, cmd.right_duty, v_act))
    return rows


def lane_follow(t, Y, theta):
    """Lane-follow intent: drive at 1.5 m/s, correct the offset."""
    return DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=1.5,
                       cross_track_m=Y, heading_err_rad=theta, timestamp=t)


def main() -> int:
    print("=" * 72)
    print("Module 2 — LADRC Vehicle Controller Demo")
    print("=" * 72)

    # --- 1. Lane-follow from +0.40 m offset --
    print("\n1. Lane-follow from +0.40 m offset (should converge to ~0):")
    print(f"{'t[s]':>5} {'offset[m]':>10} {'theta[deg]':>11} {'L':>6} {'R':>6} {'v[m/s]':>7}")
    rows = simulate(lane_follow, steps=400)
    for i in range(0, len(rows), 40):
        t, Y, th, l, r, v = rows[i]
        print(f"{t:5.1f} {Y:+10.4f} {th:+11.2f} {l:+6.3f} {r:+6.3f} {v:7.3f}")
    print(f"final offset = {rows[-1][1]:+.4f} m")

    # --- 2. Obstacle-avoid hard left --
    print("\n2. Obstacle-avoid hard left (omega_direct = +1.5 rad/s) for 1 s:")
    rows = simulate(lambda t, Y, th: DriveIntent(mode=DriveMode.OBSTACLE_AVOID, v_target=1.0,
                                                  omega_direct=1.5, timestamp=t),
                    steps=50, y0=0.0)
    t, Y, th, l, r, v = rows[-1]
    print(f"  after 1 s: heading={th:+.1f} deg, L={l:+.3f}, R={r:+.3f}  (R>L = turning left)")

    # --- 3. Face-orient toward 30 deg right --
    print("\n3. Face-orient toward a target 30 deg to the right (rotate in place):")
    rows = simulate(lambda t, Y, th: DriveIntent(mode=DriveMode.FACE_ORIENT, v_target=0.0,
                                                  face_bearing_rad=math.radians(30) + th, timestamp=t),
                    steps=200, y0=0.0, theta0=0.0)
    print(f"  final heading = {rows[-1][2]:+.1f} deg, v = {rows[-1][5]:.3f} m/s (≈0, in place)")

    # --- 4. Disturbance rejection (LADRC showcase) --
    print("\n4. Disturbance rejection (step disturbance at t=2s, +2 m/s²):")
    print(f"{'t[s]':>5} {'offset[m]':>10} {'v[m/s]':>7}")

    def step_disturbance(t):
        return 2.0 if t >= 2.0 else 0.0

    rows = simulate(lane_follow, steps=500, disturbance_fn=step_disturbance)
    for i in range(0, len(rows), 50):
        t, Y, th, l, r, v = rows[i]
        print(f"{t:5.1f} {Y:+10.4f} {v:7.3f}")
    print(f"  LADRC recovers from disturbance — final offset = {rows[-1][1]:+.4f} m")

    print("\n" + "=" * 72)
    print("All demos complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
