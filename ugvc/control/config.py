"""Configuration for Module 2 (Vehicle Controller — LADRC).

Replaces the legacy PID-based configuration with LADRC bandwidth parameterisation.
Gains and geometry default to the UGVC-9 competition values.  In integration these
come from ``config/control.yaml`` + ``config/vehicle.yaml`` via ``core.config``.

LADRC tuning methodology (Gao's bandwidth method):
    ω_c  = controller bandwidth  →  sets the desired closed-loop speed
    ω_o  = observer bandwidth    →  sets how fast the LESO tracks disturbances
    b₀   = plant gain estimate   →  approximate input-to-acceleration gain

    Rule of thumb:  ω_o ≈ 3–5 × ω_c  (fast observer, slower controller).
    b₀ for the wheel loop ≈ v_max / τ_motor (one-pole motor model).
    b₀ for the steering loop ≈ omega_max / τ_steer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LADRCGains:
    """Bandwidth-parameterised gains for a single LADRC channel.

    Parameters
    ----------
    omega_o : float
        Observer bandwidth (rad/s).
    omega_c : float
        Controller bandwidth (rad/s).
    b0 : float
        Estimated plant input gain.
    out_min : float
        Lower output clamp.
    out_max : float
        Upper output clamp.
    """
    omega_o: float
    omega_c: float
    b0: float
    out_min: float
    out_max: float


@dataclass
class ControllerConfig:
    # --- vehicle geometry ---------------------------------------------------
    track_width_m: float = 0.42       # wheel-to-wheel distance (differential)
    wheel_radius_m: float = 0.085

    # --- UGVC-9 competition speed limits ------------------------------------
    # 2–10 km/h  →  0.56–2.78 m/s.  Reverse is strictly banned.
    v_max: float = 2.78               # m/s  (10 km/h)
    v_min: float = 0.0                # m/s  (0 when stopped; CBF enforces ≥0.56 while moving)
    omega_max: float = 3.0            # rad/s

    # --- outer steering loop (output = omega, rad/s) -----------------------
    # ω_c = 6 → ~0.5 s settling,  ω_o = 24 → 4× faster observer,
    # b0 = omega_max (~3 rad/s² per unit omega_direct)
    steer: LADRCGains = field(default_factory=lambda: LADRCGains(
        omega_o=24.0, omega_c=6.0, b0=3.0, out_min=-3.0, out_max=3.0))
    cross_track_weight: float = 1.0   # weight on offset (m) in the steering error
    heading_weight: float = 0.6       # weight on heading (rad) in the steering error

    # --- inner per-wheel speed loops (output = duty, [0,1]) -----------------
    # ω_c = 15 → ~0.2 s settling (fast inner loop),  ω_o = 60 → 4× observer,
    # b0 ≈ v_max / τ_motor ≈ 2.78 / 0.05 = 55.6
    wheel_left: LADRCGains = field(default_factory=lambda: LADRCGains(
        omega_o=60.0, omega_c=15.0, b0=55.0, out_min=0.0, out_max=1.0))
    wheel_right: LADRCGains = field(default_factory=lambda: LADRCGains(
        omega_o=60.0, omega_c=15.0, b0=55.0, out_min=0.0, out_max=1.0))

    # --- throttle shaping ---------------------------------------------------
    turn_slowdown: float = 0.5        # >0 reduces speed as |omega| grows

    # --- actuation safety ---------------------------------------------------
    duty_slew_per_s: float = 4.0      # max |Δduty| per second (current-spike guard)

    # --- control loop timing ------------------------------------------------
    control_dt: float = 0.02          # 50 Hz control loop (20 ms period)

    # --- hardware PWM -------------------------------------------------------
    pwm_frequency_hz: int = 20_000    # BTS7960 H-bridge PWM frequency
    duty_deadband: float = 0.03       # duty below this → motor doesn't move

    # GPIO pin map (BCM numbering) for BTS7960 dual H-bridge
    rpwm_left: int = 12
    lpwm_left: int = 13
    rpwm_right: int = 18
    lpwm_right: int = 19
    en_left: int = 5
    en_right: int = 6

    # GPIO pin map (BCM numbering) for E6B2-CWZ6C Quadrature Encoders
    encoder_left_a: int = 20
    encoder_left_b: int = 21
    encoder_right_a: int = 22
    encoder_right_b: int = 23


# Keep the old PIDGains around — other modules may still reference it.
@dataclass
class PIDGains:
    kp: float
    ki: float
    kd: float
    out_min: float
    out_max: float
