"""Module 7 — Mission Manager.

The top-level arbiter. Every cycle it takes the latest output of each module and
produces one already-arbitrated DriveIntent for the Vehicle Controller, while
running the mission state machine.

Preemption priority (highest first):
    FAILSAFE  >  OBSTACLE_AVOID  >  face (SEARCH/CONFIRM)  >  GPS_NAV  >  LANE_FOLLOW

Mission flow:
    DRIVING  -- toward the current waypoint, using LANE_FOLLOW when the lane is
                confident else GPS navigation; OBSTACLE_AVOID preempts when the
                planner is not CLEAR.
    on arrival (NavTarget REACHED/COMPLETE) -> AT-WAYPOINT face sub-FSM:
        WAYPOINT_REACHED (settle, stopped) -> FACE_SEARCH (scan) ->
        FACE_CONFIRM (orient onto the target) -> record outcome ->
        resume DRIVING, or MISSION_COMPLETE if that was the final waypoint.

Health: an e-stop, a stale critical input, or the planner stuck BLOCKED too long
latches FAILSAFE (a controlled stop) until reset() is called.

The manager is a pure arbiter: it does not run the other modules, it consumes
their latest results. The main loop (Phase 5) runs modules as the state allows
(e.g. the face recogniser only while in a FACE state) and feeds them back here.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import List, Optional

from ugvc.core.types import (AvoidCommand, AvoidSubState, DriveIntent, DriveMode,
                             LaneResult, MissionState, NavTarget, Pose, TargetResult,
                             WaypointStatus)
from ugvc.mission.config import MissionConfig


class _Phase(enum.Enum):
    DRIVING = enum.auto()
    AT_WAYPOINT = enum.auto()
    COMPLETE = enum.auto()
    FAILSAFE = enum.auto()


class _FaceSub(enum.Enum):
    REACHED = enum.auto()
    SEARCH = enum.auto()
    CONFIRM = enum.auto()


@dataclass
class WaypointOutcome:
    waypoint_index: int
    target_found: bool
    target_id: Optional[str]
    timestamp: float


class MissionManager:
    def __init__(self, cfg: Optional[MissionConfig] = None) -> None:
        self.cfg = cfg or MissionConfig()
        self.state = MissionState.LANE_FOLLOW
        self.outcomes: List[WaypointOutcome] = []
        self.failsafe_reason: Optional[str] = None

        self._phase = _Phase.DRIVING
        self._face_sub = _FaceSub.REACHED
        self._phase_t = 0.0
        self._center_since: Optional[float] = None
        self._blocked_since: Optional[float] = None
        self._reached_idx = 0
        self._final_waypoint = False

    # ======================================================================
    def reset(self) -> None:
        """Clear a latched failsafe and resume driving (explicit operator action)."""
        self.state = MissionState.LANE_FOLLOW
        self.failsafe_reason = None
        self._phase = _Phase.DRIVING
        self._blocked_since = None

    def update(self, *, lane: Optional[LaneResult], avoid: Optional[AvoidCommand],
               pose: Optional[Pose], nav: Optional[NavTarget],
               target: Optional[TargetResult], e_stop: bool, timestamp: float) -> DriveIntent:
        now = timestamp

        # ---- 1. FAILSAFE (highest priority, latching) --------------------
        if self._phase == _Phase.FAILSAFE:
            return self._stop_intent(now)
        fault = self._check_faults(avoid, pose, nav, e_stop, now)
        if fault is not None:
            self._enter_failsafe(fault)
            return self._stop_intent(now)

        # ---- 2. COMPLETE -------------------------------------------------
        if self._phase == _Phase.COMPLETE:
            self.state = MissionState.MISSION_COMPLETE
            return self._stop_intent(now)

        # ---- 3. AT-WAYPOINT face sub-FSM ---------------------------------
        if self._phase == _Phase.AT_WAYPOINT:
            intent = self._update_face_phase(target, now)
            if intent is not None:
                return intent
            # the face phase just finished; phase is now DRIVING or COMPLETE.
            if self._phase == _Phase.COMPLETE:
                self.state = MissionState.MISSION_COMPLETE
                return self._stop_intent(now)
            # else fall through to the driving logic this same cycle

        # ---- 4. DRIVING --------------------------------------------------
        # arrival check first: if we've reached the waypoint, stop for the face
        # task rather than executing any further driving/avoidance.
        if nav is not None and nav.status in (WaypointStatus.REACHED, WaypointStatus.COMPLETE):
            self._reached_idx = nav.waypoint_index
            self._final_waypoint = nav.status == WaypointStatus.COMPLETE
            self._enter_face_phase(now)
            intent = self._update_face_phase(target, now)
            return intent if intent is not None else self._stop_intent(now)

        # obstacle preemption
        if avoid is not None and avoid.sub_state != AvoidSubState.CLEAR:
            self.state = MissionState.OBSTACLE_AVOID
            return DriveIntent(mode=DriveMode.OBSTACLE_AVOID, v_target=avoid.v,
                               omega_direct=avoid.omega, brake=(avoid.v == 0.0),
                               timestamp=now)

        # lane following when confident, else GPS navigation
        if lane is not None and lane.detected and lane.confidence >= self.cfg.lane_confidence_threshold:
            self.state = MissionState.LANE_FOLLOW
            return DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=self.cfg.cruise_speed_mps,
                               cross_track_m=lane.offset_m, heading_err_rad=lane.heading_rad,
                               timestamp=now)
        if nav is not None:
            self.state = MissionState.GPS_NAVIGATION
            return DriveIntent(mode=DriveMode.GPS_NAV, v_target=self.cfg.cruise_speed_mps,
                               heading_err_rad=nav.desired_heading, timestamp=now)

        # nothing to follow this cycle: hold position (not a fault)
        return self._stop_intent(now)

    # ======================================================================
    # faults
    # ======================================================================
    def _check_faults(self, avoid, pose, nav, e_stop, now) -> Optional[str]:
        if e_stop:
            return "e-stop asserted"
        # planner stuck with no feasible move for too long
        if avoid is not None and avoid.sub_state == AvoidSubState.BLOCKED:
            if self._blocked_since is None:
                self._blocked_since = now
            if now - self._blocked_since > self.cfg.blocked_timeout_s:
                return "planner BLOCKED beyond timeout"
        else:
            self._blocked_since = None
        # critical-input staleness only matters while we're driving
        if self._phase == _Phase.DRIVING:
            if self._stale(avoid, now):
                return "obstacle data missing/stale"
            if nav is not None and self._stale(pose, now):
                return "pose missing/stale"
        return None

    def _stale(self, x, now) -> bool:
        if x is None:
            return True
        return (now - x.timestamp) > self.cfg.sensor_timeout_s

    def _enter_failsafe(self, reason: str) -> None:
        self._phase = _Phase.FAILSAFE
        self.state = MissionState.FAILSAFE
        self.failsafe_reason = reason

    # ======================================================================
    # at-waypoint face sub-FSM
    # ======================================================================
    def _enter_face_phase(self, now) -> None:
        self._phase = _Phase.AT_WAYPOINT
        self._face_sub = _FaceSub.REACHED
        self._phase_t = now
        self._center_since = None

    def _update_face_phase(self, target: Optional[TargetResult], now):
        """Returns a DriveIntent while the face task runs, or None once it has
        finished (the caller then falls through to driving/complete)."""
        cfg = self.cfg

        # face task disabled: just settle, then finish
        if not cfg.require_face_at_waypoints:
            if now - self._phase_t < cfg.waypoint_settle_s:
                self.state = MissionState.WAYPOINT_REACHED
                return self._stop_intent(now)
            self._finish_face_phase(found=False, target=None, now=now)
            return None

        # REACHED: brief settle, then cascade into SEARCH
        if self._face_sub == _FaceSub.REACHED:
            if now - self._phase_t < cfg.waypoint_settle_s:
                self.state = MissionState.WAYPOINT_REACHED
                return self._stop_intent(now)
            self._face_sub = _FaceSub.SEARCH
            self._phase_t = now

        # SEARCH: scan in place; cascade into CONFIRM on a confirmed target
        if self._face_sub == _FaceSub.SEARCH:
            self.state = MissionState.FACE_SEARCH
            if target is not None and target.found:
                self._face_sub = _FaceSub.CONFIRM
                self._center_since = None
            elif now - self._phase_t >= cfg.face_search_timeout_s:
                self._finish_face_phase(found=False, target=None, now=now)
                return None
            else:
                return self._orient_intent(cfg.face_search_scan_bearing_rad, now)

        # CONFIRM: orient onto the target until centred for the hold time
        self.state = MissionState.FACE_CONFIRM
        if target is None or not target.found:
            self._face_sub = _FaceSub.SEARCH               # lost it; resume scanning
            self._center_since = None
            return self._orient_intent(cfg.face_search_scan_bearing_rad, now)
        if abs(target.bearing_rad) <= cfg.face_center_tol_rad:
            if self._center_since is None:
                self._center_since = now
            elif now - self._center_since >= cfg.face_center_hold_s:
                self._finish_face_phase(found=True, target=target, now=now)
                return None
        else:
            self._center_since = None
        return self._orient_intent(target.bearing_rad, now)

    def _finish_face_phase(self, found: bool, target: Optional[TargetResult], now) -> None:
        self.outcomes.append(WaypointOutcome(
            waypoint_index=self._reached_idx, target_found=found,
            target_id=(target.target_id if (found and target is not None) else None),
            timestamp=now))
        self._phase = _Phase.COMPLETE if self._final_waypoint else _Phase.DRIVING

    # ======================================================================
    # intent helpers
    # ======================================================================
    def _stop_intent(self, now) -> DriveIntent:
        return DriveIntent(mode=DriveMode.STOP, v_target=0.0, brake=True, timestamp=now)

    def _orient_intent(self, bearing_rad: float, now) -> DriveIntent:
        return DriveIntent(mode=DriveMode.FACE_ORIENT, v_target=0.0,
                           face_bearing_rad=bearing_rad, timestamp=now)
