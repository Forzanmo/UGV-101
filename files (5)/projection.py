"""Geodetic <-> local ENU conversion for Module 5.

Equirectangular (local-tangent-plane) projection about a datum. Accurate to
well under 0.1% over competition-scale distances (hundreds of metres to a few
km), which is far below GPS noise. x = East, y = North.
"""

from __future__ import annotations

import math
from typing import Tuple

R_EARTH = 6378137.0  # WGS-84 equatorial radius, metres


def geodetic_to_enu(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    dlat = math.radians(lat - lat0)
    dlon = math.radians(lon - lon0)
    x_east = R_EARTH * dlon * math.cos(math.radians(lat0))
    y_north = R_EARTH * dlat
    return x_east, y_north


def enu_to_geodetic(x: float, y: float, lat0: float, lon0: float) -> Tuple[float, float]:
    dlat = y / R_EARTH
    dlon = x / (R_EARTH * math.cos(math.radians(lat0)))
    return lat0 + math.degrees(dlat), lon0 + math.degrees(dlon)


def cog_to_enu_yaw(cog_deg: float) -> float:
    """Course over ground (deg CW from North) -> ENU yaw (rad CCW from East)."""
    return _wrap(math.pi / 2.0 - math.radians(cog_deg))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
