"""Differential-drive kinematics for Module 2.

Convention: omega > 0 = turn left (CCW), so the right wheel runs faster.
"""

from __future__ import annotations

from typing import Tuple


def to_wheel_speeds(v: float, omega: float, track_width_m: float) -> Tuple[float, float]:
    """(linear body speed v [m/s], yaw rate omega [rad/s]) -> (v_left, v_right) [m/s]."""
    half = 0.5 * track_width_m
    v_left = v - omega * half
    v_right = v + omega * half
    return v_left, v_right
