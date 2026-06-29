"""Extended Kalman Filter for Module 5 (state estimation).

State: [x, y, yaw] in local ENU. Prediction uses the measured forward speed
(wheel odometry) and yaw rate (gyro) as control inputs -- i.e. dead-reckoning
with bounded process noise. Corrections:
  * GPS position  (x, y)         -> bounds translational drift
  * heading       (COG or mag)   -> bounds yaw drift  (angle-wrapped innovation)

Loosely coupled, low-dimensional (3x3), microseconds per step. The principled
way to ride through GPS noise and brief dropouts using the fast sensors.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ugvc.localization.config import EKFConfig


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class EKF:
    def __init__(self, cfg: Optional[EKFConfig] = None) -> None:
        self.cfg = cfg or EKFConfig()
        self.x = np.zeros(3, dtype=np.float64)          # [x, y, yaw]
        self.P = np.diag([self.cfg.init_pos_var,
                          self.cfg.init_pos_var,
                          self.cfg.init_yaw_var]).astype(np.float64)
        self._Q_rate = np.diag([self.cfg.q_pos, self.cfg.q_pos, self.cfg.q_yaw])
        self._R_gps = np.diag([self.cfg.gps_var, self.cfg.gps_var])
        self.initialized = False

    def set_state(self, x: float, y: float, yaw: float) -> None:
        self.x = np.array([x, y, _wrap(yaw)], dtype=np.float64)
        self.initialized = True

    # ----------------------------------------------------------------------
    def predict(self, v: float, omega: float, dt: float) -> None:
        if dt <= 0.0:
            return
        x, y, yaw = self.x
        c, s = math.cos(yaw), math.sin(yaw)
        self.x = np.array([x + v * c * dt, y + v * s * dt, _wrap(yaw + omega * dt)])
        F = np.array([
            [1.0, 0.0, -v * s * dt],
            [0.0, 1.0,  v * c * dt],
            [0.0, 0.0,  1.0],
        ])
        self.P = F @ self.P @ F.T + self._Q_rate * dt

    def update_gps(self, x_meas: float, y_meas: float) -> None:
        H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        z = np.array([x_meas, y_meas])
        innov = z - H @ self.x
        S = H @ self.P @ H.T + self._R_gps
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.x[2] = _wrap(self.x[2])
        self.P = (np.eye(3) - K @ H) @ self.P

    def update_heading(self, yaw_meas: float, var: float) -> None:
        H = np.array([[0.0, 0.0, 1.0]])
        innov = _wrap(yaw_meas - self.x[2])
        S = float((H @ self.P @ H.T)[0, 0]) + var
        K = (self.P @ H.T / S).reshape(3)
        self.x = self.x + K * innov
        self.x[2] = _wrap(self.x[2])
        self.P = (np.eye(3) - np.outer(K, H[0])) @ self.P

    # ----------------------------------------------------------------------
    @property
    def pos_var(self) -> float:
        return 0.5 * (self.P[0, 0] + self.P[1, 1])

    @property
    def heading_var(self) -> float:
        return float(self.P[2, 2])
