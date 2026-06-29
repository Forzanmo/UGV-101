"""Capstone demo for Module 7 (Mission Manager). No hardware.

Feeds a scripted timeline of module outputs to the Mission Manager and prints
the resulting state timeline + drive commands, exercising the whole arbitration:
lane following, an obstacle that preempts into avoidance, a GPS fallback when the
lane drops out, arriving at a waypoint and running the face search/confirm
sub-FSM, resuming, and finishing at the final waypoint. This is what the Phase-5
main loop will do with *real* module outputs instead of a script.

    python scripts/mission_demo.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ugvc.core.types import (AvoidCommand, AvoidSubState, DriveMode, LaneResult,
                             NavTarget, Pose, TargetResult, WaypointStatus)
from ugvc.mission import MissionConfig, MissionManager


def lane(conf, detected, t):
    return LaneResult(0.05, 0.03, conf, detected, t)


def avoid(sub, v, omega, t):
    return AvoidCommand(v, omega, sub, feasible=(sub != AvoidSubState.BLOCKED), score=1.0, timestamp=t)


def nav(status, idx, t, dh=0.1):
    return NavTarget(dh, 5.0, 0.0, idx, status, t)


def target(found, t, bearing=0.03):
    return TargetResult(found, "alice" if found else None, 0.9 if found else 0.0,
                        (0, 0, 0, 0), bearing, 1.0 if found else 0.0, 1, t)


def scene(t):
    lane_lost = 2.2 <= t < 2.8
    obstacle = 1.0 <= t < 1.8
    ln = lane(0.1 if lane_lost else 0.9, not lane_lost, t)
    av = avoid(AvoidSubState.MANEUVER if obstacle else AvoidSubState.CLEAR,
               0.4 if obstacle else 0.8, 0.5 if obstacle else 0.0, t)
    if abs(t - 3.0) < 0.05:
        nv = nav(WaypointStatus.REACHED, 0, t)
    elif abs(t - 6.0) < 0.05:
        nv = nav(WaypointStatus.COMPLETE, 1, t)
    else:
        nv = nav(WaypointStatus.EN_ROUTE, 0 if t < 3.0 else 1, t)
    visible = (3.9 <= t < 4.6) or (6.9 <= t < 7.6)
    return ln, av, Pose(0, 0, 0, 0.8, 1.0, 0.1, 1, t), nv, target(visible, t)


def cmd_brief(di):
    if di.mode == DriveMode.LANE_FOLLOW:
        return f"v={di.v_target:.2f} off={di.cross_track_m:+.2f} head={di.heading_err_rad:+.2f}"
    if di.mode == DriveMode.GPS_NAV:
        return f"v={di.v_target:.2f} head={di.heading_err_rad:+.2f}"
    if di.mode == DriveMode.OBSTACLE_AVOID:
        return f"v={di.v_target:.2f} omega={di.omega_direct:+.2f}"
    if di.mode == DriveMode.FACE_ORIENT:
        return f"bearing={math.degrees(di.face_bearing_rad):+.0f}deg"
    return "brake" if di.brake else ""


def main() -> int:
    mm = MissionManager(MissionConfig(require_face_at_waypoints=True, waypoint_settle_s=0.5,
                                      face_center_hold_s=0.5))
    print("Mission timeline (state changes shown):\n")
    print(f"{'t':>5}  {'mission state':<18} {'drive mode':<16} detail")
    prev = None
    t = 0.0
    while t <= 8.0:
        ln, av, po, nv, tg = scene(t)
        di = mm.update(lane=ln, avoid=av, pose=po, nav=nv, target=tg, e_stop=False, timestamp=t)
        if mm.state != prev:
            print(f"{t:5.1f}  {mm.state.name:<18} {di.mode.name:<16} {cmd_brief(di)}")
            prev = mm.state
        t = round(t + 0.1, 2)

    print("\nRecorded waypoint outcomes:")
    for o in mm.outcomes:
        who = o.target_id if o.target_found else "(none)"
        print(f"  waypoint {o.waypoint_index}: target_found={o.target_found}  id={who}  @t={o.timestamp:.1f}")
    print(f"\nfinal state: {mm.state.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
