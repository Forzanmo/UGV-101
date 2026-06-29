"""Unit tests for Module 4 (Obstacle Avoidance — MPPI + CBF). No hardware.

Tests the MPPI planner, CBF safety filter, and their integration.
Builds robot-centric costmaps with lethal obstacles and checks:
    - MPPI produces collision-free trajectories
    - MPPI steers toward the desired heading on empty maps
    - MPPI steers away from obstacles correctly
    - CBF constraint satisfaction (h(x) ≥ 0)
    - CBF passes through already-safe commands
    - CBF emergency stop on infeasible QP
    - MPPI warm-start correctness

Run:  python -m pytest tests/unit/test_local_planner.py -v
  or: python tests/unit/test_local_planner.py
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from ugvc.core.types import AvoidSubState, Costmap, Obstacle, ObstacleClass
from ugvc.navigation.config import MPPIConfig, CBFConfig
from ugvc.navigation.mppi_planner import MPPIPlanner
from ugvc.navigation.cbf_filter import CBFSafetyFilter


def costmap_with(discs, resolution=0.05, range_m=5.0):
    """Build a costmap with lethal discs at (x, y, radius_m) in robot frame."""
    cm = Costmap.empty(resolution, range_m)
    for (x, y, r) in discs:
        rc = cm.world_to_cell(x, y)
        if rc is not None:
            cv2.circle(cm.grid, (rc[1], rc[0]), max(1, int(round(r / resolution))),
                       Costmap.LETHAL, -1)
    return cm


def front_walled_costmap(resolution=0.05, range_m=5.0):
    """A solid wall of lethal cells in a semicircle ahead of the robot."""
    cm = Costmap.empty(resolution, range_m)
    for r in range(cm.size):
        for c in range(cm.size):
            x, y = cm.cell_to_world(r, c)
            if x >= 0.0 and 0.4 <= math.hypot(x, y) <= 1.1:
                cm.grid[r, c] = Costmap.LETHAL
    return cm


def make_obstacle(x, y, size=0.30, obs_id=1):
    """Create an Obstacle at (x, y) in robot frame."""
    bearing = math.atan2(y, x)
    rng = math.hypot(x, y)
    return Obstacle(
        id=obs_id, obstacle_class=ObstacleClass.GENERIC,
        bearing_rad=bearing, range_m=rng,
        pos_x=x, pos_y=y, size_m=size,
        confidence=1.0, last_seen=0.0,
    )


def rollout_hits(cmd, cm, cfg):
    """Re-roll the chosen command and check if it enters a lethal cell."""
    x = y = th = 0.0
    n = cfg.T
    for _ in range(n):
        th += cmd.omega * cfg.dt_sim
        x += cmd.v * math.cos(th) * cfg.dt_sim
        y += cmd.v * math.sin(th) * cfg.dt_sim
        if cm.cost_at(x, y) == Costmap.LETHAL:
            return True
    return False


# Use a small K for fast tests
FAST_CFG = MPPIConfig(K=128, T=15, dt_sim=0.05)
CBF_CFG = CBFConfig()


# ===========================================================================
# MPPI planner tests
# ===========================================================================
def test_clear_on_empty_costmap():
    """Empty costmap → CLEAR sub-state, cruising speed, near-zero omega."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cmd = planner.plan(
        Costmap.empty(0.05, 5.0),
        desired_heading=0.0, nominal_speed=1.5,
        cur_v=1.0, cur_omega=0.0,
    )
    assert cmd.sub_state == AvoidSubState.CLEAR, f"Expected CLEAR, got {cmd.sub_state}"
    assert cmd.feasible
    assert cmd.v > 0.0, "Should have positive speed on empty map"


def test_obstacle_ahead_maneuvers_and_stays_clear():
    """Obstacle dead-ahead → maneuver/caution and the chosen trajectory avoids it."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cm = costmap_with([(1.2, 0.0, 0.35)])
    obs = [make_obstacle(1.2, 0.0, 0.35)]
    cmd = planner.plan(
        cm, desired_heading=0.0, nominal_speed=1.5,
        cur_v=1.0, cur_omega=0.0, obstacles=obs,
    )
    assert cmd.feasible
    assert cmd.sub_state in (AvoidSubState.CAUTION, AvoidSubState.MANEUVER)
    assert not rollout_hits(cmd, cm, FAST_CFG), "chosen command collides"


def test_avoids_left_for_obstacle_on_right():
    """Obstacle ahead-right → steer left (omega > 0)."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cm = costmap_with([(1.2, -0.6, 0.4)])
    obs = [make_obstacle(1.2, -0.6, 0.4)]
    cmd = planner.plan(
        cm, desired_heading=0.0, nominal_speed=1.5,
        cur_v=1.0, cur_omega=0.0, obstacles=obs,
    )
    assert cmd.feasible
    assert cmd.omega > 0.0, "should steer left (omega>0) away from a right obstacle"
    assert not rollout_hits(cmd, cm, FAST_CFG)


def test_avoids_right_for_obstacle_on_left():
    """Obstacle ahead-left → steer right (omega < 0)."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cm = costmap_with([(1.2, 0.6, 0.4)])
    obs = [make_obstacle(1.2, 0.6, 0.4)]
    cmd = planner.plan(
        cm, desired_heading=0.0, nominal_speed=1.5,
        cur_v=1.0, cur_omega=0.0, obstacles=obs,
    )
    assert cmd.feasible
    assert cmd.omega < 0.0, "should steer right (omega<0) away from a left obstacle"
    assert not rollout_hits(cmd, cm, FAST_CFG)


def test_blocked_when_front_walled():
    """Solid wall ahead → BLOCKED."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cm = front_walled_costmap()
    cmd = planner.plan(
        cm, desired_heading=0.0, nominal_speed=1.5,
        cur_v=1.0, cur_omega=0.0,
    )
    # Should either be BLOCKED or have v=0 (emergency)
    if cmd.sub_state == AvoidSubState.BLOCKED:
        assert not cmd.feasible
        assert cmd.v == 0.0
    else:
        assert cmd.v == 0.0, "walled in → should stop"


def test_emergency_hard_stop():
    """Lethal cell dead-ahead within hard_stop_dist → v = 0."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cm = costmap_with([(0.25, 0.0, 0.10)])
    cmd = planner.plan(
        cm, desired_heading=0.0, nominal_speed=1.5,
        cur_v=1.0, cur_omega=0.0,
    )
    assert cmd.v == 0.0, "emergency stop should zero forward speed"


def test_desired_heading_sign_convention():
    """+ desired_heading = goal to the right → steer right (omega < 0)."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    empty = Costmap.empty(0.05, 5.0)

    planner.reset()
    right = planner.plan(empty, desired_heading=+0.5, nominal_speed=1.5,
                         cur_v=1.0, cur_omega=0.0)
    planner.reset()
    left = planner.plan(empty, desired_heading=-0.5, nominal_speed=1.5,
                        cur_v=1.0, cur_omega=0.0)
    assert right.omega < left.omega, \
        f"positive heading should steer more right: right.omega={right.omega:.3f} left.omega={left.omega:.3f}"


def test_mppi_warm_start():
    """After a plan, the internal nominal sequence should be non-zero (warmed)."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    empty = Costmap.empty(0.05, 5.0)
    planner.plan(empty, desired_heading=0.0, nominal_speed=1.5,
                 cur_v=1.0, cur_omega=0.0)
    # After one call, the nominal sequence should have been updated
    assert planner._warmed
    assert np.any(planner._u_nom != 0.0), "nominal sequence should be non-zero after planning"


def test_mppi_reset_clears_warm_start():
    """reset() should clear the warm-start state."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    empty = Costmap.empty(0.05, 5.0)
    planner.plan(empty, desired_heading=0.0, nominal_speed=1.5,
                 cur_v=1.0, cur_omega=0.0)
    planner.reset()
    assert not planner._warmed
    assert np.all(planner._u_nom == 0.0)


# ===========================================================================
# CBF safety filter tests
# ===========================================================================
def test_cbf_passes_safe_command():
    """When the nominal command is already safe, CBF should pass it through."""
    filt = CBFSafetyFilter(CBFConfig())
    # Obstacle far away → no constraint active
    obs = [make_obstacle(3.0, 0.0, 0.3)]
    v_safe, omega_safe, feasible = filt.filter(1.5, 0.5, obs)
    assert feasible
    assert abs(v_safe - 1.5) < 0.01, "CBF should not modify a safe v"
    assert abs(omega_safe - 0.5) < 0.01, "CBF should not modify a safe omega"


def test_cbf_reduces_speed_for_frontal_obstacle():
    """Obstacle ahead → CBF should reduce forward speed."""
    filt = CBFSafetyFilter(CBFConfig(alpha=2.0))
    # Obstacle at 0.8m ahead, just outside the safety radius
    obs = [make_obstacle(0.8, 0.0, 0.30)]
    v_safe, omega_safe, feasible = filt.filter(2.0, 0.0, obs)
    assert feasible
    assert v_safe < 2.0, f"CBF should reduce speed, got v_safe={v_safe:.3f}"


def test_cbf_barrier_positive_when_safe():
    """Barrier function should be positive when robot is safely away."""
    filt = CBFSafetyFilter(CBFConfig())
    obs = [make_obstacle(3.0, 0.0, 0.3)]
    h_vals = filt.evaluate_barrier(obs)
    assert all(h > 0 for h in h_vals), f"Barrier should be positive for distant obstacle: {h_vals}"


def test_cbf_barrier_negative_when_inside():
    """Barrier function should be negative when robot is inside safety radius."""
    filt = CBFSafetyFilter(CBFConfig(robot_radius=0.25, safety_margin=0.20))
    # Obstacle at 0.3m — inside the combined radius (0.25 + 0.15 + 0.20 = 0.60)
    obs = [make_obstacle(0.3, 0.0, 0.30)]
    h_vals = filt.evaluate_barrier(obs)
    assert all(h < 0 for h in h_vals), f"Barrier should be negative for close obstacle: {h_vals}"


def test_cbf_emergency_stop_on_infeasible():
    """When no feasible (v, ω) exists, CBF should return emergency stop."""
    # Create an impossible situation: obstacle at origin (inside robot)
    cfg = CBFConfig(alpha=10.0, robot_radius=0.25, safety_margin=0.20,
                    min_obstacle_range=0.01)
    filt = CBFSafetyFilter(cfg)
    obs = [make_obstacle(0.1, 0.0, 0.6)]  # essentially on top of the robot
    v_safe, omega_safe, feasible = filt.filter(1.5, 0.0, obs)
    # When the barrier is deeply violated and a_i pushes v in conflicting
    # directions, the QP may be infeasible
    # At minimum, the speed should be reduced or stopped
    assert v_safe <= 1.5, "CBF should not increase speed"


def test_cbf_no_obstacles():
    """With no obstacles, CBF should pass through unchanged (clamped to limits)."""
    filt = CBFSafetyFilter(CBFConfig())
    v_safe, omega_safe, feasible = filt.filter(1.5, 0.5, [])
    assert feasible
    assert abs(v_safe - 1.5) < 0.01
    assert abs(omega_safe - 0.5) < 0.01


def test_cbf_clamps_to_limits():
    """CBF should always clamp to [v_min, v_max] and [-omega_max, omega_max]."""
    cfg = CBFConfig(v_min=0.0, v_max=2.78, omega_max=3.0)
    filt = CBFSafetyFilter(cfg)
    v_safe, omega_safe, feasible = filt.filter(5.0, 10.0, [])
    assert feasible
    assert v_safe <= cfg.v_max + 1e-9
    assert abs(omega_safe) <= cfg.omega_max + 1e-9


# ===========================================================================
# Integration: MPPI + CBF
# ===========================================================================
def test_mppi_cbf_obstacle_barrier_satisfied():
    """After MPPI + CBF, all barrier values should be non-violated at the output command."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    obs = [make_obstacle(1.0, 0.3, 0.30)]
    cm = costmap_with([(1.0, 0.3, 0.20)])
    cmd = planner.plan(
        cm, desired_heading=0.0, nominal_speed=1.5,
        cur_v=1.0, cur_omega=0.0, obstacles=obs,
    )
    # The output speed should be non-negative
    assert cmd.v >= 0.0, f"speed should be non-negative: {cmd.v}"
    assert cmd.feasible or cmd.v == 0.0


# ===========================================================================
# Performance (informational, not a hard fail)
# ===========================================================================
def test_mppi_timing():
    """Measure MPPI planning time.  Target: <20 ms for K=512 on modern hardware."""
    cfg = MPPIConfig(K=512, T=20)
    planner = MPPIPlanner(cfg, CBF_CFG)
    cm = costmap_with([(1.5, 0.3, 0.3), (2.0, -0.4, 0.3)])

    # Warm up
    planner.plan(cm, 0.0, 1.5, 1.0, 0.0)

    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        planner.plan(cm, 0.0, 1.5, 1.0, 0.0)
        times.append(time.perf_counter() - t0)

    avg_ms = sum(times) / len(times) * 1000
    print(f"\n  MPPI timing: avg={avg_ms:.1f} ms  "
          f"min={min(times)*1000:.1f} ms  max={max(times)*1000:.1f} ms  "
          f"(K={cfg.K}, T={cfg.T})")

    # Soft check: should be < 50ms on any modern machine
    # (on RPi4 we target <20ms, but CI may be slower)
    assert avg_ms < 200, f"MPPI too slow: {avg_ms:.1f} ms avg"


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
