"""Test runner for Module 2 (LADRC Vehicle Controller).

Sets up the correct Python path and runs all tests.
"""
import sys
import os

# Add project root to path FIRST (before any other path manipulation)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import math
import numpy as np

from ugvc.core.types import DriveIntent, DriveMode
from ugvc.control import ControllerConfig, VehicleController
from ugvc.control.config import LADRCGains
from ugvc.control.ladrc import LADRC


# ---------------------------------------------------------------------------
# LADRC unit tests (1st-order plant — wheel speed loop model)
# ---------------------------------------------------------------------------
def test_ladrc_tracks_constant_setpoint():
    """The 1st-order LADRC should converge to a constant setpoint."""
    # 1st-order plant: y' = b0_true * u + disturbance
    ladrc = LADRC(omega_o=30.0, omega_c=10.0, b0=50.0, dt=0.02,
                  order=1, out_min=-1.0, out_max=1.0)
    y = 0.0
    b0_true = 55.0  # slightly different from b0 to test robustness
    setpoint = 0.7
    for _ in range(500):
        u = ladrc.update(setpoint, y)
        y += u * b0_true * 0.02
    assert abs(y - setpoint) < 0.05, f"LADRC did not converge: y={y:.4f}, sp={setpoint}"


def test_ladrc_rejects_step_disturbance():
    """After a step disturbance, the 1st-order LADRC should recover."""
    ladrc = LADRC(omega_o=40.0, omega_c=12.0, b0=50.0, dt=0.02, order=1)
    y = 0.0
    setpoint = 0.5
    disturbance = 0.0
    for k in range(800):
        u = ladrc.update(setpoint, y)
        if k == 200:
            disturbance = 3.0
        y += (u * 50.0 + disturbance) * 0.02
    assert abs(y - setpoint) < 0.15, f"LADRC did not recover from disturbance: y={y:.4f}"


def test_ladrc_observer_convergence():
    """The 1st-order LESO should converge to the true plant state."""
    ladrc = LADRC(omega_o=50.0, omega_c=10.0, b0=50.0, dt=0.02, order=1)
    y = 1.0  # start away from zero
    ladrc.set_observer_state(0.0)  # deliberately wrong initial estimate
    for _ in range(200):
        u = ladrc.update(1.0, y)
        y += u * 50.0 * 0.02
    z1 = ladrc.observer_state[0]
    assert abs(z1 - y) < 0.2, f"Observer z1={z1:.3f} far from y={y:.3f}"


def test_ladrc_output_clamped():
    """Output must never exceed [out_min, out_max]."""
    ladrc = LADRC(omega_o=30.0, omega_c=10.0, b0=50.0, dt=0.02,
                  order=1, out_min=0.0, out_max=1.0)
    for _ in range(100):
        u = ladrc.update(100.0, 0.0)
        assert 0.0 <= u <= 1.0, f"LADRC output {u} out of bounds"


def test_ladrc_reset_clears_state():
    """After reset, observer state should be zeroed."""
    ladrc = LADRC(omega_o=30.0, omega_c=10.0, b0=50.0, dt=0.02, order=1)
    ladrc.update(5.0, 1.0)
    ladrc.reset()
    obs = ladrc.observer_state
    assert all(z == 0.0 for z in obs), f"state not zeroed: {obs}"


def test_ladrc_2nd_order_steering():
    """2nd-order LADRC for the steering loop should also converge."""
    ladrc = LADRC(omega_o=15.0, omega_c=4.0, b0=3.0, dt=0.02,
                  order=2, out_min=-3.0, out_max=3.0)
    # 2nd-order plant: x'' = b0_true * u
    x = 0.5   # initial angle offset
    xd = 0.0  # initial angular rate
    setpoint = 0.0
    b0_true = 3.5
    for _ in range(500):
        u = ladrc.update(setpoint, x)
        xdd = b0_true * u
        xd += xdd * 0.02
        x += xd * 0.02
    assert abs(x - setpoint) < 0.1, f"2nd-order LADRC did not converge: x={x:.4f}"


# ---------------------------------------------------------------------------
# Steering direction
# ---------------------------------------------------------------------------
def test_steering_offset_right_turns_right():
    cfg = ControllerConfig(duty_slew_per_s=1000.0)
    ctl = VehicleController(cfg)
    intent = DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=1.5, cross_track_m=0.3)
    cmd = None
    for _ in range(10):
        cmd = ctl.compute(intent, 0.5, 0.5, 0.02)
    assert cmd.left_duty > cmd.right_duty, \
        f"Expected L>R for right offset, got L={cmd.left_duty:.3f} R={cmd.right_duty:.3f}"

    ctl.reset()
    intent = DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=1.5, cross_track_m=-0.3)
    for _ in range(10):
        cmd = ctl.compute(intent, 0.5, 0.5, 0.02)
    assert cmd.left_duty < cmd.right_duty, \
        f"Expected L<R for left offset, got L={cmd.left_duty:.3f} R={cmd.right_duty:.3f}"


def test_obstacle_avoid_uses_direct_omega():
    cfg = ControllerConfig(duty_slew_per_s=1000.0)
    ctl = VehicleController(cfg)
    # positive omega = turn left → right wheel faster
    intent = DriveIntent(mode=DriveMode.OBSTACLE_AVOID, v_target=1.0, omega_direct=1.5)
    cmd = None
    for _ in range(15):
        cmd = ctl.compute(intent, 0.3, 0.3, 0.02)
    assert cmd.right_duty > cmd.left_duty, \
        f"Expected R>L for positive omega, got L={cmd.left_duty:.3f} R={cmd.right_duty:.3f}"


# ---------------------------------------------------------------------------
# No-reverse guard
# ---------------------------------------------------------------------------
def test_no_reverse_duties():
    cfg = ControllerConfig()
    ctl = VehicleController(cfg)
    intent = DriveIntent(mode=DriveMode.OBSTACLE_AVOID, v_target=0.5, omega_direct=2.5)
    for _ in range(50):
        cmd = ctl.compute(intent, 0.0, 0.0, 0.02)
        assert cmd.left_duty >= 0.0, f"left_duty negative: {cmd.left_duty}"
        assert cmd.right_duty >= 0.0, f"right_duty negative: {cmd.right_duty}"
        assert cmd.left_duty <= 1.0, f"left_duty > 1: {cmd.left_duty}"
        assert cmd.right_duty <= 1.0, f"right_duty > 1: {cmd.right_duty}"


# ---------------------------------------------------------------------------
# Inner wheel-speed loop (closed loop against a toy first-order plant)
# ---------------------------------------------------------------------------
def test_wheel_speed_converges_straight():
    cfg = ControllerConfig()
    ctl = VehicleController(cfg)
    vmax = cfg.v_max
    target_v = 1.5
    vl = vr = 0.0
    tau, dt = 0.05, 0.02
    for _ in range(500):
        intent = DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=target_v,
                             cross_track_m=0.0, heading_err_rad=0.0)
        cmd = ctl.compute(intent, vl, vr, dt)
        a = dt / (tau + dt)
        vl += a * (cmd.left_duty * vmax - vl)
        vr += a * (cmd.right_duty * vmax - vr)
    assert abs(vl - target_v) < 0.2, f"left did not converge: {vl:.3f}"
    assert abs(vr - target_v) < 0.2, f"right did not converge: {vr:.3f}"
    assert abs(vl - vr) < 0.08, f"straight drive not symmetric: L={vl:.3f} R={vr:.3f}"


# ---------------------------------------------------------------------------
# Actuation safety
# ---------------------------------------------------------------------------
def test_slew_rate_limited():
    cfg = ControllerConfig(duty_slew_per_s=2.0)
    ctl = VehicleController(cfg)
    dt = 0.05
    intent = DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=cfg.v_max)
    cmd = ctl.compute(intent, 0.0, 0.0, dt)
    assert cmd.left_duty <= cfg.duty_slew_per_s * dt + 1e-9, \
        f"left duty {cmd.left_duty} exceeds slew limit"
    assert cmd.right_duty <= cfg.duty_slew_per_s * dt + 1e-9, \
        f"right duty {cmd.right_duty} exceeds slew limit"


def test_brake_and_emergency_stop():
    ctl = VehicleController()
    for _ in range(20):
        ctl.compute(DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=1.5), 0.5, 0.5, 0.02)
    cmd = ctl.emergency_stop(timestamp=9.0)
    assert cmd.left_duty == 0.0 and cmd.right_duty == 0.0 and cmd.timestamp == 9.0
    ctl2 = VehicleController()
    for _ in range(10):
        ctl2.compute(DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=1.5), 0.8, 0.8, 0.02)
    last = 1.0
    for _ in range(50):
        cmd = ctl2.compute(DriveIntent(mode=DriveMode.STOP, v_target=0.0, brake=True), 0.0, 0.0, 0.02)
        last = max(abs(cmd.left_duty), abs(cmd.right_duty))
    assert last < 1e-6, f"brake did not reach zero: {last}"


# ---------------------------------------------------------------------------
# Full closed loop: unicycle + wheel plant
# ---------------------------------------------------------------------------
def test_lane_follow_closed_loop_converges():
    cfg = ControllerConfig()
    ctl = VehicleController(cfg)
    vmax = cfg.v_max
    Y = 0.4
    theta = 0.0
    v_nom = 1.5
    vl = vr = 0.0
    tau, dt = 0.05, 0.02
    L = cfg.track_width_m
    ys = []
    for _ in range(800):
        offset = Y
        heading_err = theta
        intent = DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=v_nom,
                             cross_track_m=offset, heading_err_rad=heading_err)
        cmd = ctl.compute(intent, vl, vr, dt)
        a = dt / (tau + dt)
        vl += a * (cmd.left_duty * vmax - vl)
        vr += a * (cmd.right_duty * vmax - vr)
        v_act = 0.5 * (vl + vr)
        omega_act = (vr - vl) / L
        theta += omega_act * dt
        Y += v_act * math.sin(theta) * dt
        ys.append(abs(Y))

    assert not any(math.isnan(y) for y in ys), "state diverged to NaN"
    assert max(ys) < 2.0, f"offset blew up: max={max(ys):.3f}"
    assert abs(Y) < 0.2, f"offset did not converge: {Y:.4f} m"
    assert sum(ys[-80:]) / 80 < sum(ys[:80]) / 80, "not converging"


# ---------------------------------------------------------------------------
# LADRC disturbance rejection in closed loop
# ---------------------------------------------------------------------------
def test_disturbance_rejection_closed_loop():
    cfg = ControllerConfig()
    ctl = VehicleController(cfg)
    vmax = cfg.v_max
    Y = 0.0
    theta = 0.0
    v_nom = 1.5
    vl = vr = 0.0
    tau, dt = 0.05, 0.02
    L = cfg.track_width_m
    ys = []
    for k in range(600):
        offset = Y
        heading_err = theta
        intent = DriveIntent(mode=DriveMode.LANE_FOLLOW, v_target=v_nom,
                             cross_track_m=offset, heading_err_rad=heading_err)
        cmd = ctl.compute(intent, vl, vr, dt)
        a = dt / (tau + dt)
        vl += a * (cmd.left_duty * vmax - vl)
        vr += a * (cmd.right_duty * vmax - vr)
        if k >= 200:
            vl += 0.3 * dt
            vr -= 0.3 * dt
        v_act = 0.5 * (vl + vr)
        omega_act = (vr - vl) / L
        theta += omega_act * dt
        Y += v_act * math.sin(theta) * dt
        ys.append(abs(Y))

    peak_after_disturbance = max(ys[200:400])
    final_avg = sum(ys[-100:]) / 100
    # Even if peak is small, the LADRC should keep things small
    assert max(ys) < 1.0, f"offset blew up under disturbance: max={max(ys):.3f}"
    assert not any(math.isnan(y) for y in ys), "state diverged to NaN"


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    return passed == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
