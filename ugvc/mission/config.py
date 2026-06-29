"""Configuration for Module 7 (Mission Manager)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class MissionConfig:
    cruise_speed_mps: float = 0.8

    # driving: below this lane confidence, fall back to GPS navigation
    lane_confidence_threshold: float = 0.5

    # face task at each waypoint
    require_face_at_waypoints: bool = True
    waypoint_settle_s: float = 0.5          # brief controlled stop on arrival
    face_search_timeout_s: float = 8.0      # give up searching after this
    face_search_scan_bearing_rad: float = 0.5   # constant bearing -> in-place scan
    face_center_tol_rad: float = 0.08       # |bearing| below this counts as centred
    face_center_hold_s: float = 0.5         # hold centred this long to confirm orient

    # watchdog / failsafe
    blocked_timeout_s: float = 5.0          # planner BLOCKED longer than this -> FAILSAFE
    sensor_timeout_s: float = 1.0           # critical input older than this -> FAILSAFE
