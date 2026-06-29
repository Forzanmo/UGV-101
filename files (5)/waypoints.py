"""Waypoint manager for Module 5 (the global navigation half).

Holds the ordered waypoint list, projects them to ENU once the datum is known,
and each cycle computes the navigation target relative to the current pose:
desired heading (global +-=-right convention), distance, signed cross-track to
the previous->current segment, and arrival/sequencing. Arrival radius widens
when the EKF reports a poor fix.
"""

from __future__ import annotations

import math
from typing import List, Optional

from ugvc.core.types import NavTarget, Pose, Waypoint, WaypointStatus
from ugvc.localization.projection import geodetic_to_enu
from ugvc.navigation.config import WaypointConfig


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class WaypointManager:
    def __init__(self, waypoints: List[Waypoint], cfg: Optional[WaypointConfig] = None) -> None:
        self.waypoints = waypoints
        self.cfg = cfg or WaypointConfig()
        self.index = 0
        self._datum: Optional[tuple] = None

    def set_datum(self, lat0: float, lon0: float) -> None:
        self._datum = (lat0, lon0)
        for wp in self.waypoints:
            wp.enu_x, wp.enu_y = geodetic_to_enu(wp.lat, wp.lon, lat0, lon0)

    def reset(self) -> None:
        self.index = 0

    def update(self, pose: Pose) -> NavTarget:
        n = len(self.waypoints)
        if self.index >= n:
            return NavTarget(0.0, 0.0, 0.0, max(0, n - 1), WaypointStatus.COMPLETE, pose.timestamp)

        wp = self.waypoints[self.index]
        dx = wp.enu_x - pose.x
        dy = wp.enu_y - pose.y
        distance = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx)                       # ENU, CCW from East
        # + heading error = waypoint to the RIGHT of current heading
        desired_heading = -_wrap(bearing - pose.heading)
        cross_track = self._cross_track(pose)

        radius = wp.arrival_radius or self.cfg.arrival_radius_m
        if pose.pos_var > self.cfg.poor_fix_var_threshold:
            radius *= self.cfg.poor_fix_radius_scale

        if distance <= radius:
            reached_index = self.index
            self.index += 1
            status = WaypointStatus.COMPLETE if self.index >= n else WaypointStatus.REACHED
            return NavTarget(desired_heading, distance, cross_track, reached_index,
                             status, pose.timestamp)

        return NavTarget(desired_heading, distance, cross_track, self.index,
                         WaypointStatus.EN_ROUTE, pose.timestamp)

    # ----------------------------------------------------------------------
    def _cross_track(self, pose: Pose) -> float:
        """Signed lateral offset from the previous->current segment.
        + = the path is to the right of the vehicle (matches lane offset sign)."""
        if self.index == 0:
            return 0.0
        prev = self.waypoints[self.index - 1]
        cur = self.waypoints[self.index]
        dx, dy = cur.enu_x - prev.enu_x, cur.enu_y - prev.enu_y
        seg = math.hypot(dx, dy)
        if seg < 1e-6:
            return 0.0
        ux, uy = dx / seg, dy / seg                        # unit path direction
        wx, wy = pose.x - prev.enu_x, pose.y - prev.enu_y
        # cross product z = how far left of the path the vehicle is;
        # if the vehicle is left of the path, the path is to its right -> +.
        return ux * wy - uy * wx
