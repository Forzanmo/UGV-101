"""Module 5 — GPS Navigation (facade).

Combines the EKF state estimator (localization) with the waypoint manager
(navigation). One synchronous step() per control cycle, fed whatever sensor
data is current (the GPS fix may be None when no new fix has arrived):

    v_odo  = mean wheel speed                (encoders)
    omega  = gyro yaw rate, else wheel-derived
    EKF.predict(v_odo, omega, dt)
    if new GPS fix: EKF.update_gps(...) and a heading correction (COG/mag)
    -> Pose, then WaypointManager.update(pose) -> NavTarget

On the first valid fix it sets the ENU datum, seeds the EKF position at the
origin, and seeds heading from COG if the vehicle is moving.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from ugvc.core.types import GPSFix, IMUSample, NavTarget, Pose, Waypoint
from ugvc.localization.config import EKFConfig
from ugvc.localization.ekf import EKF
from ugvc.localization.projection import cog_to_enu_yaw, geodetic_to_enu
from ugvc.navigation.config import WaypointConfig
from ugvc.navigation.waypoints import WaypointManager


class GPSNavigator:
    def __init__(self, waypoints: List[Waypoint], track_width_m: float,
                 ekf_cfg: Optional[EKFConfig] = None,
                 wp_cfg: Optional[WaypointConfig] = None,
                 datum: Optional[Tuple[float, float]] = None) -> None:
        self.ekf = EKF(ekf_cfg)
        self.cfg = self.ekf.cfg
        self.wp = WaypointManager(waypoints, wp_cfg)
        self.track_width = track_width_m
        self._datum = datum
        if datum is not None:
            self.wp.set_datum(*datum)

    def step(self, gps_fix: Optional[GPSFix], imu: Optional[IMUSample],
             wheel_speed_left: float, wheel_speed_right: float,
             dt: float, t: float) -> Tuple[Pose, NavTarget]:
        cfg = self.cfg
        v_odo = 0.5 * (wheel_speed_left + wheel_speed_right)
        omega = imu.gz if imu is not None else (wheel_speed_right - wheel_speed_left) / self.track_width

        fix_ok = gps_fix is not None and gps_fix.quality > 0
        enu = None
        if fix_ok:
            if self._datum is None:
                self._datum = (gps_fix.lat, gps_fix.lon)
                self.wp.set_datum(*self._datum)
                yaw0 = cog_to_enu_yaw(gps_fix.cog_deg) if (
                    not math.isnan(gps_fix.cog_deg) and gps_fix.speed_mps > cfg.moving_threshold_mps) else 0.0
                self.ekf.set_state(0.0, 0.0, yaw0)
            enu = geodetic_to_enu(gps_fix.lat, gps_fix.lon, *self._datum)

        # predict with the fast sensors
        self.ekf.predict(v_odo, omega, dt)

        # corrections from the slow sensor
        if fix_ok and enu is not None:
            self.ekf.update_gps(enu[0], enu[1])
            if not math.isnan(gps_fix.cog_deg) and v_odo > cfg.moving_threshold_mps:
                self.ekf.update_heading(cog_to_enu_yaw(gps_fix.cog_deg), cfg.cog_yaw_var)
            elif cfg.use_magnetometer and imu is not None:
                mag_yaw = math.atan2(imu.my, imu.mx)
                self.ekf.update_heading(mag_yaw, cfg.mag_yaw_var)

        x, y, yaw = self.ekf.x
        quality = gps_fix.quality if fix_ok else 0
        pose = Pose(float(x), float(y), float(yaw), v_odo,
                    self.ekf.pos_var, self.ekf.heading_var, quality, t)
        nav = self.wp.update(pose)
        return pose, nav
