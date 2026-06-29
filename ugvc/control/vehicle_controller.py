"""Module 2 — Vehicle Controller (LADRC).

Discrete-Time Current-Form LADRC for a differential-drive UGV:

    DriveIntent (mode + targets)
        → steering: pick error by mode → outer LADRC → omega  (+ curvature FF)
        → throttle: scale v down in turns
        → mixer:    (v, omega) → (v_left, v_right) targets
        → inner:    per-wheel speed LADRC → duty
        → safety:   slew-limit + clamp + no-reverse guard
    → MotorCommand (left_duty, right_duty)

Compared to the legacy cascaded PID:
    * The LESO continuously estimates and cancels the total disturbance
      (friction, load, battery sag, slope) without manual integral tuning.
    * Only two bandwidth knobs per channel (ω_c, ω_o) instead of three PID gains.
    * The inner loop feedforward is embedded in b₀ rather than a separate term.

One outer-loop structure serves every DriveMode by swapping the error source.
The inner wheel loops use the encoders to regulate speed. Slew limiting protects
the 24 V drivetrain.  All duties are clamped to [0, 1] (reverse is banned).
"""

from __future__ import annotations

from typing import Optional

from ugvc.core.types import DriveIntent, DriveMode, MotorCommand
from ugvc.control.config import ControllerConfig
from ugvc.control.mixer import to_wheel_speeds
from ugvc.control.ladrc import LADRC


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class VehicleController:
    def __init__(self, cfg: Optional[ControllerConfig] = None) -> None:
        self.cfg = cfg or ControllerConfig()
        dt = self.cfg.control_dt

        # Outer steering LADRC — 2nd-order plant (angle → rate → accel)
        self.steer_ladrc = LADRC(
            omega_o=self.cfg.steer.omega_o,
            omega_c=self.cfg.steer.omega_c,
            b0=self.cfg.steer.b0,
            dt=dt,
            order=2,
            out_min=self.cfg.steer.out_min,
            out_max=self.cfg.steer.out_max,
        )

        # Inner per-wheel speed LADRCs — 1st-order plant (duty → speed)
        self.left_ladrc = LADRC(
            omega_o=self.cfg.wheel_left.omega_o,
            omega_c=self.cfg.wheel_left.omega_c,
            b0=self.cfg.wheel_left.b0,
            dt=dt,
            order=1,
            out_min=self.cfg.wheel_left.out_min,
            out_max=self.cfg.wheel_left.out_max,
        )
        self.right_ladrc = LADRC(
            omega_o=self.cfg.wheel_right.omega_o,
            omega_c=self.cfg.wheel_right.omega_c,
            b0=self.cfg.wheel_right.b0,
            dt=dt,
            order=1,
            out_min=self.cfg.wheel_right.out_min,
            out_max=self.cfg.wheel_right.out_max,
        )

        self._prev_left_duty = 0.0
        self._prev_right_duty = 0.0

    def reset(self) -> None:
        self.steer_ladrc.reset()
        self.left_ladrc.reset()
        self.right_ladrc.reset()
        self._prev_left_duty = 0.0
        self._prev_right_duty = 0.0

    # ======================================================================
    def compute(
        self,
        intent: DriveIntent,
        wheel_speed_left: float,
        wheel_speed_right: float,
        dt: float,
    ) -> MotorCommand:
        """Run one control cycle.  wheel speeds are measured m/s from encoders."""
        cfg = self.cfg

        # --- 1. steering + throttle → (v_cmd, omega_cmd) ------------------
        if intent.brake or intent.mode == DriveMode.STOP:
            v_cmd = 0.0
            omega_cmd = 0.0
            # Reset the steering LADRC observer so it doesn't accumulate
            # stale disturbance estimates while stopped
            self.steer_ladrc.reset()
            # Also reset the wheel LADRCs' observer states to zero
            # so braking settles to zero cleanly
            self.left_ladrc.reset()
            self.right_ladrc.reset()
        else:
            omega_cmd = self._steering(intent, dt)
            v_cmd = self._throttle(intent, omega_cmd)

        # --- 2. differential mixer ----------------------------------------
        vl_target, vr_target = to_wheel_speeds(v_cmd, omega_cmd, cfg.track_width_m)

        # --- 3. No-reverse guard: clamp wheel speed targets ≥ 0 -----------
        # Reverse is strictly banned.  If the mixer produces a negative speed
        # for a wheel (tight turn), we clamp it to zero and let the LADRC
        # handle the resulting tracking error gracefully.
        vl_target = max(0.0, vl_target)
        vr_target = max(0.0, vr_target)

        # --- 4. inner per-wheel speed loops → duty ------------------------
        if intent.brake or intent.mode == DriveMode.STOP:
            # When stopped, output zero duty directly (LADRC is reset above)
            duty_l = 0.0
            duty_r = 0.0
        else:
            duty_l = self.left_ladrc.update(vl_target, wheel_speed_left)
            duty_r = self.right_ladrc.update(vr_target, wheel_speed_right)

        # --- 5. actuation safety: no-reverse + slew-rate limit + clamp ----
        # Clamp to [0, 1] — forward only
        duty_l = _clamp(duty_l, 0.0, 1.0)
        duty_r = _clamp(duty_r, 0.0, 1.0)

        # Slew rate limiting
        duty_l = self._slew_limit(duty_l, self._prev_left_duty, dt)
        duty_r = self._slew_limit(duty_r, self._prev_right_duty, dt)
        self._prev_left_duty = duty_l
        self._prev_right_duty = duty_r

        return MotorCommand(duty_l, duty_r, intent.timestamp)

    def emergency_stop(self, timestamp: float = 0.0) -> MotorCommand:
        """Immediate zero output (no slew).  The hardware kill chain is the real
        safety; this is the software side.  Resets controller state."""
        self.reset()
        return MotorCommand(0.0, 0.0, timestamp)

    # ======================================================================
    # internals
    # ======================================================================
    def _steering(self, intent: DriveIntent, dt: float) -> float:
        cfg = self.cfg
        if intent.mode == DriveMode.OBSTACLE_AVOID:
            # Local planner already produced a yaw rate; track it directly.
            # The LADRC steering loop is bypassed — the planner's omega is
            # the final command (it was already CBF-filtered).
            omega_fb = intent.omega_direct
        elif intent.mode == DriveMode.GPS_NAV:
            # Measurement = heading error (weighted), setpoint = 0
            measurement = cfg.heading_weight * intent.heading_err_rad
            omega_fb = self.steer_ladrc.update(0.0, measurement)
        elif intent.mode == DriveMode.FACE_ORIENT:
            measurement = cfg.heading_weight * intent.face_bearing_rad
            omega_fb = self.steer_ladrc.update(0.0, measurement)
        else:  # LANE_FOLLOW
            measurement = (cfg.cross_track_weight * intent.cross_track_m
                           + cfg.heading_weight * intent.heading_err_rad)
            omega_fb = self.steer_ladrc.update(0.0, measurement)

        # Curvature feedforward (same as the PID version)
        omega_ff = intent.v_target * intent.curvature
        return _clamp(omega_fb + omega_ff, -cfg.omega_max, cfg.omega_max)

    def _throttle(self, intent: DriveIntent, omega_cmd: float) -> float:
        cfg = self.cfg
        if intent.mode == DriveMode.FACE_ORIENT:
            return 0.0  # rotate in place
        turn_factor = 1.0 / (1.0 + cfg.turn_slowdown * abs(omega_cmd))
        return _clamp(intent.v_target * turn_factor, cfg.v_min, cfg.v_max)

    def _slew_limit(self, target_duty: float, prev_duty: float, dt: float) -> float:
        if dt <= 0.0:
            return _clamp(target_duty, 0.0, 1.0)
        max_delta = self.cfg.duty_slew_per_s * dt
        step = _clamp(target_duty - prev_duty, -max_delta, max_delta)
        return _clamp(prev_duty + step, 0.0, 1.0)
