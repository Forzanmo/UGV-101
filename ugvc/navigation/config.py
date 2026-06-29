"""Configuration for Module 4 (Obstacle Avoidance — MPPI + CBF).

MPPI + CBF replaces the legacy DWA planner.  The CBFConfig is also defined
here so the avoidance module is self-contained.  Velocity/accel limits should
be consistent with the Vehicle Controller's ControllerConfig.

UGVC-9 Competition Limits:
    Speed:  2–10 km/h  (0.56–2.78 m/s)
    Reverse: strictly banned
    Path width: 3–6 m
    Obstacles: 60 cm diameter simulated potholes
    Minimum passage: 1.5 m
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class MPPIConfig:
    """Tunable parameters for the MPPI planner.

    Defaults target the Raspberry Pi 4 (single core) at >50 Hz:
        K=512 samples × T=20 steps × dt=0.05 s  →  1.0 s horizon
    """

    # --- sampling -----------------------------------------------------------
    K: int = 512                      # number of trajectory samples
    T: int = 20                       # horizon steps
    dt_sim: float = 0.05              # rollout time step (s)
    sigma_v: float = 0.3              # noise std dev for forward speed (m/s)
    sigma_omega: float = 0.8          # noise std dev for yaw rate (rad/s)
    lambda_weight: float = 0.1        # information-theoretic temperature

    # --- velocity / yaw limits (consistent with controller) -----------------
    v_min: float = 0.0                # m/s (0 = allow stop; CBF enforces ≥0.56 while moving)
    v_max: float = 2.78               # m/s (10 km/h)
    omega_max: float = 3.0            # rad/s

    # --- cost weights -------------------------------------------------------
    w_obstacle: float = 50.0          # penalty per lethal/inflated cell hit
    w_heading: float = 5.0            # deviation from desired heading
    w_speed: float = 2.0              # deviation from cruise speed
    w_smooth: float = 0.5             # control effort penalty

    # --- collision penalties ------------------------------------------------
    lethal_cost: float = 1e4          # huge cost for hitting a lethal cell
    inflated_cost: float = 20.0       # moderate cost for inflated zone

    # --- thresholds (same semantics as old DWA) -----------------------------
    caution_clearance_m: float = 0.6  # nominal-path clearance above this → CLEAR
    hard_stop_dist_m: float = 0.30    # lethal closer than this dead ahead → v = 0
    maneuver_omega_thresh: float = 0.30  # |ω − desired| above this → MANEUVER

    # --- nominal steering ---------------------------------------------------
    k_heading: float = 1.5            # P gain: desired_omega = k_heading · heading_error

    # --- noise shaping ------------------------------------------------------
    noise_decay: float = 0.95         # decay factor for noise along the horizon


@dataclass
class CBFConfig:
    """Configuration for the Control Barrier Function safety filter."""

    alpha: float = 1.0                # class-K function gain (exponential CBF)
    robot_radius: float = 0.25        # m
    safety_margin: float = 0.20       # m, clearance beyond robot+obstacle radii
    v_min: float = 0.0                # m/s, minimum speed through CBF
    v_max: float = 2.78               # m/s, maximum speed
    omega_max: float = 3.0            # rad/s
    min_obstacle_range: float = 0.15  # ignore obstacles closer than this (sensor noise)
    max_obstacle_range: float = 5.0   # ignore obstacles farther than this


# Legacy AvoidanceConfig kept for backward compatibility with any code that
# imports it.  New code should use MPPIConfig + CBFConfig.
@dataclass
class AvoidanceConfig:
    """Legacy DWA config — retained for backward compatibility."""

    v_min: float = 0.0
    v_max: float = 2.78
    omega_max: float = 3.0
    accel_v: float = 1.5
    accel_omega: float = 3.0
    cmd_period_s: float = 0.15
    horizon_s: float = 1.5
    dt_sim: float = 0.1
    n_samples_v: int = 5
    n_samples_omega: int = 11
    k_heading: float = 1.5
    caution_clearance_m: float = 0.6
    hard_stop_dist_m: float = 0.30
    maneuver_omega_thresh: float = 0.30
    clearance_cap_m: float = 1.5
    w_clearance: float = 0.50
    w_heading: float = 0.30
    w_speed: float = 0.10
    w_smooth: float = 0.10


@dataclass
class WaypointConfig:
    arrival_radius_m: float = 2.0
    poor_fix_radius_scale: float = 1.5
    poor_fix_var_threshold: float = 16.0
