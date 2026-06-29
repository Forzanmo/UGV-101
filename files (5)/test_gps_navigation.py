"""Unit tests for Module 5 (GPS Navigation). No hardware.

Run:  python -m pytest tests/unit/test_gps_navigation.py -v
  or: python tests/unit/test_gps_navigation.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from ugvc.core.types import GPSFix, Pose, Waypoint, WaypointStatus
from ugvc.localization import EKF
from ugvc.localization.projection import enu_to_geodetic, geodetic_to_enu
from ugvc.navigation import GPSNavigator, WaypointConfig, WaypointManager


def _pose(x, y, yaw, t=0.0, pos_var=1.0):
    return Pose(x, y, yaw, 0.0, pos_var, 0.1, 1, t)


def _wp_at(ex, ey):
    lat, lon = enu_to_geodetic(ex, ey, 0.0, 0.0)
    return Waypoint(lat, lon)


# ---------------------------------------------------------------------------
# projection
# ---------------------------------------------------------------------------
def test_projection_scale_and_roundtrip():
    lat0, lon0 = 30.0, 31.0
    x, y = geodetic_to_enu(30.001, 31.0, lat0, lon0)
    assert abs(y - 111.3) < 2.0           # ~0.001 deg latitude ~ 111 m north
    assert abs(x) < 1e-6
    lat, lon = enu_to_geodetic(x, y, lat0, lon0)
    assert abs(lat - 30.001) < 1e-7 and abs(lon - 31.0) < 1e-7


# ---------------------------------------------------------------------------
# EKF
# ---------------------------------------------------------------------------
def test_ekf_dead_reckoning_straight_and_turning():
    ekf = EKF(); ekf.set_state(0, 0, 0)
    for _ in range(10):
        ekf.predict(1.0, 0.0, 0.1)         # 1 m/s east for 1 s
    assert abs(ekf.x[0] - 1.0) < 1e-6 and abs(ekf.x[1]) < 1e-6 and abs(ekf.x[2]) < 1e-6

    ekf2 = EKF(); ekf2.set_state(0, 0, 0)
    for _ in range(10):
        ekf2.predict(1.0, 0.5, 0.1)        # turning left
    assert ekf2.x[2] > 0.4                  # yaw grew toward ~0.5 rad


def test_ekf_gps_pulls_toward_measurement():
    ekf = EKF(); ekf.set_state(0, 0, 0)
    for _ in range(10):
        ekf.predict(1.2, 0.0, 0.1)         # over-estimate speed -> drift to x~1.2
    before = ekf.x[0]
    ekf.update_gps(1.0, 0.0)               # truth is 1.0
    after = ekf.x[0]
    assert before > 1.0
    assert abs(after - 1.0) < abs(before - 1.0)


# ---------------------------------------------------------------------------
# waypoint manager
# ---------------------------------------------------------------------------
def test_waypoint_desired_heading_sign():
    pose = _pose(0, 0, 0.0)                 # at origin, facing East (yaw 0)

    north = WaypointManager([_wp_at(0, 10)], WaypointConfig()); north.set_datum(0, 0)
    assert north.update(pose).desired_heading < 0   # North is left -> steer left (negative)

    south = WaypointManager([_wp_at(0, -10)], WaypointConfig()); south.set_datum(0, 0)
    assert south.update(pose).desired_heading > 0   # South is right -> steer right (positive)

    east = WaypointManager([_wp_at(10, 0)], WaypointConfig()); east.set_datum(0, 0)
    assert abs(east.update(pose).desired_heading) < 0.01


def test_waypoint_arrival_and_sequencing():
    wm = WaypointManager([_wp_at(5, 0), _wp_at(10, 0)], WaypointConfig(arrival_radius_m=2.0))
    wm.set_datum(0, 0)

    nt = wm.update(_pose(0, 0, 0))
    assert nt.status == WaypointStatus.EN_ROUTE and nt.waypoint_index == 0

    nt = wm.update(_pose(4, 0, 0))          # within 2 m of wp0
    assert nt.status == WaypointStatus.REACHED and nt.waypoint_index == 0

    nt = wm.update(_pose(4, 0, 0))          # now targeting wp1
    assert nt.status == WaypointStatus.EN_ROUTE and nt.waypoint_index == 1

    nt = wm.update(_pose(9, 0, 0))          # within 2 m of wp1 (last)
    assert nt.status == WaypointStatus.COMPLETE


def test_poor_fix_widens_arrival_radius():
    wm = WaypointManager([_wp_at(5, 0)], WaypointConfig(arrival_radius_m=2.0,
                                                        poor_fix_radius_scale=1.5,
                                                        poor_fix_var_threshold=16.0))
    wm.set_datum(0, 0)
    # 2.5 m away: outside the 2 m radius with a good fix...
    assert wm.update(_pose(2.5, 0, 0, pos_var=1.0)).status == WaypointStatus.EN_ROUTE
    # ...but inside the widened 3 m radius when the fix is poor
    wm.reset()
    assert wm.update(_pose(2.5, 0, 0, pos_var=25.0)).status == WaypointStatus.COMPLETE


# ---------------------------------------------------------------------------
# full navigator: drive to a waypoint with noisy GPS + clean odometry
# ---------------------------------------------------------------------------
def test_navigator_reaches_waypoint_tracking_truth():
    rng = np.random.default_rng(0)
    wp = _wp_at(30.0, 0.0)
    nav = GPSNavigator([wp], track_width_m=0.42, datum=(0.0, 0.0),
                       wp_cfg=WaypointConfig(arrival_radius_m=2.0))
    true_x, dt, v = 0.0, 0.1, 1.0
    reached = False
    pose = None
    for step in range(400):
        t = step * dt
        true_x += v * dt
        nx = true_x + rng.normal(0, 0.7)         # ~0.7 m GPS noise (ENU)
        ny = rng.normal(0, 0.7)
        lat, lon = enu_to_geodetic(nx, ny, 0.0, 0.0)
        fix = GPSFix(lat, lon, quality=1, n_sats=9, cog_deg=90.0, speed_mps=v, stamp=t)
        pose, nt = nav.step(fix, None, v, v, dt, t)   # straight: equal wheel speeds
        if nt.status in (WaypointStatus.REACHED, WaypointStatus.COMPLETE):
            reached = True
            break
    assert reached, "navigator never reached the waypoint"
    assert abs(pose.x - true_x) < 2.0, f"EKF lost truth: est={pose.x:.2f}, true={true_x:.2f}"
    assert abs(pose.heading) < 0.2, "heading should stay near East"


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    return passed == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
