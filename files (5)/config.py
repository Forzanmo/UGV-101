"""Configuration for the Module 5 EKF state estimator.

Noise values are starting points; tune against the real GPS/IMU/encoder noise.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EKFConfig:
    # initial covariance (before the first GPS fix)
    init_pos_var: float = 9.0       # m^2
    init_yaw_var: float = 1.0       # rad^2

    # process noise (per second; scaled by dt in predict)
    q_pos: float = 0.05             # m^2/s, odometry translation noise
    q_yaw: float = 0.02             # rad^2/s, gyro integration noise

    # measurement noise
    gps_var: float = 4.0            # m^2 (~2 m std) per axis
    cog_yaw_var: float = 0.20       # rad^2, GPS course-over-ground heading
    mag_yaw_var: float = 0.80       # rad^2, magnetometer heading (noisier near motors)

    # fusion gates
    moving_threshold_mps: float = 0.20   # below this, COG heading is unreliable
    use_magnetometer: bool = False       # off by default (motor interference)
