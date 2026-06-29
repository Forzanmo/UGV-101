"""Demo for Module 5 (GPS Navigation). No hardware.

Drives a smooth arc (clean odometry/gyro) with noisy GPS and a GPS-dropout
window, and prints the EKF estimate vs truth vs raw GPS. Shows two things:
  * the fused estimate tracks truth more tightly than raw GPS, and
  * it rides through the dropout on odometry alone.
Waypoints placed along the arc report progress and arrivals.

    python scripts/gps_demo.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ugvc.core.types import GPSFix, Waypoint, WaypointStatus
from ugvc.localization.projection import enu_to_geodetic
from ugvc.navigation import GPSNavigator, WaypointConfig


def main() -> int:
    rng = np.random.default_rng(1)
    dt, v, omega = 0.1, 1.0, 0.12
    steps = 260
    dropout = range(90, 140)        # ~5 s with no GPS fix

    # simulate truth first to place waypoints along the path
    tx = ty = tyaw = 0.0
    truth = []
    for k in range(steps):
        tyaw += omega * dt
        tx += v * math.cos(tyaw) * dt
        ty += v * math.sin(tyaw) * dt
        truth.append((tx, ty, tyaw))
    wps = [Waypoint(*enu_to_geodetic(truth[i][0], truth[i][1], 0.0, 0.0))
           for i in (90, 180, 250)]

    nav = GPSNavigator(wps, track_width_m=0.42, datum=(0.0, 0.0),
                       wp_cfg=WaypointConfig(arrival_radius_m=2.5))

    print(f"{'t':>5} {'true(x,y)':>16} {'ekf(x,y)':>16} {'gpsErr':>7} {'ekfErr':>7} {'gps':>4} {'wp':>3} status")
    raw_err_sum = ekf_err_sum = n_cmp = 0.0
    for k in range(steps):
        t = k * dt
        tx, ty, tyaw = truth[k]
        have_fix = k not in dropout
        if have_fix:
            nx, ny = tx + rng.normal(0, 0.8), ty + rng.normal(0, 0.8)
            lat, lon = enu_to_geodetic(nx, ny, 0.0, 0.0)
            cog = math.degrees(math.pi / 2 - tyaw) % 360.0
            fix = GPSFix(lat, lon, 1, 9, cog, v, t)
            raw_err = math.hypot(nx - tx, ny - ty)
        else:
            fix = None
            raw_err = float("nan")

        pose, nt = nav.step(fix, None, v, v, dt, t)
        ekf_err = math.hypot(pose.x - tx, pose.y - ty)
        if have_fix:
            raw_err_sum += raw_err; ekf_err_sum += ekf_err; n_cmp += 1

        if k % 20 == 0 or nt.status != WaypointStatus.EN_ROUTE:
            tag = "DROPOUT" if not have_fix else ""
            ge = f"{raw_err:5.2f}" if have_fix else "  -- "
            print(f"{t:5.1f} ({tx:6.1f},{ty:6.1f}) ({pose.x:6.1f},{pose.y:6.1f}) "
                  f"{ge:>7} {ekf_err:7.2f} {fix.quality if fix else 0:>4} "
                  f"{nt.waypoint_index:>3} {nt.status.name} {tag}")

    print(f"\nmean error vs truth   raw GPS: {raw_err_sum/n_cmp:.2f} m    "
          f"EKF fused: {ekf_err_sum/n_cmp:.2f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
