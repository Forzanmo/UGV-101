"""A small, robust PID used by both control loops in Module 2.

Features that matter for a real drivetrain:
  * derivative-on-measurement  -> no derivative kick when the setpoint jumps
  * conditional integration     -> anti-windup; the integrator stops growing
                                   while the output is saturated (unless the
                                   error is already pushing back into range)
  * hard output clamping        -> the command never leaves [out_min, out_max]
  * dt guard                    -> safe on the first call and on zero dt
"""

from __future__ import annotations


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class PID:
    def __init__(self, gains) -> None:
        self.kp = gains.kp
        self.ki = gains.ki
        self.kd = gains.kd
        self.out_min = gains.out_min
        self.out_max = gains.out_max
        self.integrator = 0.0
        self.prev_measurement = None  # type: ignore[assignment]

    def reset(self) -> None:
        self.integrator = 0.0
        self.prev_measurement = None

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        error = setpoint - measurement

        if dt <= 0.0:
            # no time has passed: proportional + held integrator, no state change
            return clamp(self.kp * error + self.integrator, self.out_min, self.out_max)

        p = self.kp * error

        # derivative on measurement (negative sign), zero on the first sample
        if self.prev_measurement is None:
            d = 0.0
        else:
            d = -self.kd * (measurement - self.prev_measurement) / dt
        self.prev_measurement = measurement

        # tentative integrator step
        candidate_integ = self.integrator + self.ki * error * dt
        out_unclamped = p + candidate_integ + d
        out = clamp(out_unclamped, self.out_min, self.out_max)

        # conditional integration: only grow the integrator if we are not driving
        # further into saturation
        saturated_high = out_unclamped > self.out_max and error > 0
        saturated_low = out_unclamped < self.out_min and error < 0
        if not (saturated_high or saturated_low):
            self.integrator = clamp(candidate_integ, self.out_min, self.out_max)

        return out
