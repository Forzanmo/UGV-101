"""Unit tests for Module 7 (Mission Manager). No hardware.

Feeds synthetic module outputs and checks the arbitrated DriveIntent, the
reported MissionState, the face sub-FSM, sequencing, and the failsafe paths.

Run:  python -m pytest tests/unit/test_mission_manager.py -v
  or: python tests/unit/test_mission_manager.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from ugvc.core.types import (AvoidCommand, AvoidSubState, DriveMode, LaneResult,
                             MissionState, NavTarget, Pose, TargetResult, WaypointStatus)
from ugvc.mission import MissionConfig, MissionManager


# -- input builders ---------------------------------------------------------
def lane(conf=0.9, detected=True, off=0.1, head=0.05, t=0.0):
    return LaneResult(off, head, conf, detected, t)


def avoid(sub=AvoidSubState.CLEAR, v=0.8, omega=0.0, t=0.0):
    return AvoidCommand(v, omega, sub, feasible=(sub != AvoidSubState.BLOCKED), score=1.0, timestamp=t)


def pose(t=0.0):
    return Pose(0.0, 0.0, 0.0, 0.8, 1.0, 0.1, 1, t)


def nav(status=WaypointStatus.EN_ROUTE, dh=0.0, idx=0, dist=10.0, t=0.0):
    return NavTarget(dh, dist, 0.0, idx, status, t)


def target(found=False, bearing=0.0, t=0.0):
    return TargetResult(found, "alice" if found else None, 0.9 if found else 0.0,
                        (0, 0, 0, 0), bearing, 1.0 if found else 0.0, 1, t)


# ---------------------------------------------------------------------------
def test_lane_follow_default():
    mm = MissionManager()
    di = mm.update(lane=lane(conf=0.9, off=0.2, head=0.1), avoid=avoid(), pose=pose(),
                   nav=nav(), target=None, e_stop=False, timestamp=0.0)
    assert mm.state == MissionState.LANE_FOLLOW
    assert di.mode == DriveMode.LANE_FOLLOW
    assert di.cross_track_m == 0.2 and di.heading_err_rad == 0.1
    assert di.v_target == mm.cfg.cruise_speed_mps


def test_gps_fallback_when_lane_lost():
    mm = MissionManager()
    di = mm.update(lane=lane(conf=0.1, detected=False), avoid=avoid(),
                   pose=pose(), nav=nav(dh=0.3), target=None, e_stop=False, timestamp=0.0)
    assert mm.state == MissionState.GPS_NAVIGATION
    assert di.mode == DriveMode.GPS_NAV
    assert di.heading_err_rad == 0.3


def test_obstacle_preempts_lane():
    mm = MissionManager()
    di = mm.update(lane=lane(conf=0.95), avoid=avoid(AvoidSubState.MANEUVER, v=0.5, omega=0.4),
                   pose=pose(), nav=nav(), target=None, e_stop=False, timestamp=0.0)
    assert mm.state == MissionState.OBSTACLE_AVOID
    assert di.mode == DriveMode.OBSTACLE_AVOID
    assert di.v_target == 0.5 and di.omega_direct == 0.4


def test_estop_failsafe_is_latched():
    mm = MissionManager()
    di = mm.update(lane=lane(), avoid=avoid(), pose=pose(), nav=nav(),
                   target=None, e_stop=True, timestamp=0.0)
    assert mm.state == MissionState.FAILSAFE and di.mode == DriveMode.STOP and di.brake
    # latched: even with e_stop released it stays in failsafe
    di = mm.update(lane=lane(), avoid=avoid(), pose=pose(), nav=nav(),
                   target=None, e_stop=False, timestamp=1.0)
    assert mm.state == MissionState.FAILSAFE
    mm.reset()
    di = mm.update(lane=lane(conf=0.9, t=2.0), avoid=avoid(t=2.0), pose=pose(2.0), nav=nav(t=2.0),
                   target=None, e_stop=False, timestamp=2.0)
    assert mm.state == MissionState.LANE_FOLLOW


def test_failsafe_priority_over_obstacle():
    mm = MissionManager()
    di = mm.update(lane=lane(), avoid=avoid(AvoidSubState.MANEUVER, v=0.5, omega=0.4),
                   pose=pose(), nav=nav(), target=None, e_stop=True, timestamp=0.0)
    assert mm.state == MissionState.FAILSAFE     # e-stop wins over obstacle avoidance


def test_blocked_timeout_triggers_failsafe():
    mm = MissionManager(MissionConfig(blocked_timeout_s=5.0))
    # BLOCKED but within timeout -> still avoiding, not failsafe
    mm.update(lane=lane(), avoid=avoid(AvoidSubState.BLOCKED, v=0.0, t=0.0), pose=pose(0.0),
              nav=nav(t=0.0), target=None, e_stop=False, timestamp=0.0)
    assert mm.state == MissionState.OBSTACLE_AVOID
    mm.update(lane=lane(), avoid=avoid(AvoidSubState.BLOCKED, v=0.0, t=3.0), pose=pose(3.0),
              nav=nav(t=3.0), target=None, e_stop=False, timestamp=3.0)
    assert mm.state == MissionState.OBSTACLE_AVOID
    # past the timeout -> failsafe
    mm.update(lane=lane(), avoid=avoid(AvoidSubState.BLOCKED, v=0.0, t=6.0), pose=pose(6.0),
              nav=nav(t=6.0), target=None, e_stop=False, timestamp=6.0)
    assert mm.state == MissionState.FAILSAFE


def test_arrival_enters_waypoint_then_search():
    cfg = MissionConfig(require_face_at_waypoints=True, waypoint_settle_s=0.5)
    mm = MissionManager(cfg)
    # arrival
    di = mm.update(lane=lane(t=0.0), avoid=avoid(t=0.0), pose=pose(0.0), nav=nav(WaypointStatus.REACHED, idx=0, t=0.0),
                   target=None, e_stop=False, timestamp=0.0)
    assert mm.state == MissionState.WAYPOINT_REACHED
    assert di.mode == DriveMode.STOP and di.brake
    # after the settle time, begin scanning (face recogniser now run by the loop)
    di = mm.update(lane=None, avoid=None, pose=pose(t=0.6), nav=None,
                   target=target(found=False), e_stop=False, timestamp=0.6)
    assert mm.state == MissionState.FACE_SEARCH
    assert di.mode == DriveMode.FACE_ORIENT and di.v_target == 0.0


def test_face_found_confirms_centers_and_records():
    cfg = MissionConfig(require_face_at_waypoints=True, waypoint_settle_s=0.5,
                        face_center_tol_rad=0.08, face_center_hold_s=0.5)
    mm = MissionManager(cfg)
    mm.update(lane=lane(t=0.0), avoid=avoid(t=0.0), pose=pose(0.0), nav=nav(WaypointStatus.REACHED, idx=2, t=0.0),
              target=None, e_stop=False, timestamp=0.0)                 # arrive (wp 2)
    mm.update(lane=None, avoid=None, pose=None, nav=None,
              target=target(False), e_stop=False, timestamp=0.6)        # -> SEARCH
    # target found, off-centre -> CONFIRM, orient toward its bearing
    di = mm.update(lane=None, avoid=None, pose=None, nav=None,
                   target=target(True, bearing=0.5), e_stop=False, timestamp=0.7)
    assert mm.state == MissionState.FACE_CONFIRM
    assert di.mode == DriveMode.FACE_ORIENT and abs(di.face_bearing_rad - 0.5) < 1e-9
    # now centred; start the hold timer
    mm.update(lane=None, avoid=None, pose=None, nav=None,
              target=target(True, bearing=0.02), e_stop=False, timestamp=0.8)
    # centred long enough -> outcome recorded, phase resumes driving
    mm.update(lane=None, avoid=None, pose=None, nav=None,
              target=target(True, bearing=0.02), e_stop=False, timestamp=1.4)
    assert len(mm.outcomes) == 1
    assert mm.outcomes[0].waypoint_index == 2
    assert mm.outcomes[0].target_found is True
    assert mm.outcomes[0].target_id == "alice"
    # resumes driving on the next cycle
    di = mm.update(lane=lane(conf=0.9, t=1.5), avoid=avoid(t=1.5), pose=pose(t=1.5), nav=nav(dh=0.0, idx=3, t=1.5),
                   target=None, e_stop=False, timestamp=1.5)
    assert mm.state == MissionState.LANE_FOLLOW


def test_sequence_no_face_completes_on_final():
    cfg = MissionConfig(require_face_at_waypoints=False, waypoint_settle_s=0.3)
    mm = MissionManager(cfg)
    # reach an intermediate waypoint -> brief stop -> resume
    mm.update(lane=lane(t=0.0), avoid=avoid(t=0.0), pose=pose(0.0), nav=nav(WaypointStatus.REACHED, idx=0, t=0.0),
              target=None, e_stop=False, timestamp=0.0)
    assert mm.state == MissionState.WAYPOINT_REACHED
    mm.update(lane=lane(conf=0.9, t=0.4), avoid=avoid(t=0.4), pose=pose(t=0.4), nav=nav(idx=1, t=0.4),
              target=None, e_stop=False, timestamp=0.4)
    assert mm.state == MissionState.LANE_FOLLOW          # resumed driving
    # reach the FINAL waypoint (COMPLETE) -> settle -> MISSION_COMPLETE, latched
    mm.update(lane=lane(t=5.0), avoid=avoid(t=5.0), pose=pose(t=5.0), nav=nav(WaypointStatus.COMPLETE, idx=1, t=5.0),
              target=None, e_stop=False, timestamp=5.0)
    di = mm.update(lane=lane(), avoid=avoid(), pose=pose(t=5.4), nav=None,
                   target=None, e_stop=False, timestamp=5.4)
    assert mm.state == MissionState.MISSION_COMPLETE
    assert di.mode == DriveMode.STOP and di.brake
    # stays complete
    mm.update(lane=lane(conf=0.9, t=6.0), avoid=avoid(t=6.0), pose=pose(t=6.0), nav=nav(idx=2, t=6.0),
              target=None, e_stop=False, timestamp=6.0)
    assert mm.state == MissionState.MISSION_COMPLETE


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
