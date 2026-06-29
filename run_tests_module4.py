"""Test runner for Module 4 (MPPI + CBF Obstacle Avoidance).

Sets up the correct Python path and runs all tests.
"""
import sys
import os
import math
import time
import io

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import cv2

from ugvc.core.types import AvoidSubState, Costmap, Obstacle, ObstacleClass
from ugvc.navigation.config import MPPIConfig, CBFConfig
from ugvc.navigation.mppi_planner import MPPIPlanner
from ugvc.navigation.cbf_filter import CBFSafetyFilter


def costmap_with(discs, resolution=0.05, range_m=5.0):
    cm = Costmap.empty(resolution, range_m)
    for (x, y, r) in discs:
        rc = cm.world_to_cell(x, y)
        if rc is not None:
            cv2.circle(cm.grid, (rc[1], rc[0]), max(1, int(round(r / resolution))),
                       Costmap.LETHAL, -1)
    return cm


def costmap_with_inflation(discs, resolution=0.05, range_m=5.0, inflate_m=0.3):
    """Build costmap with lethal core + inflated halo."""
    cm = Costmap.empty(resolution, range_m)
    for (x, y, r) in discs:
        rc = cm.world_to_cell(x, y)
        if rc is not None:
            inflate_px = max(1, int(round((r + inflate_m) / resolution)))
            cv2.circle(cm.grid, (rc[1], rc[0]), inflate_px, Costmap.INFLATED, -1)
            core_px = max(1, int(round(r / resolution)))
            cv2.circle(cm.grid, (rc[1], rc[0]), core_px, Costmap.LETHAL, -1)
    return cm


def front_walled_costmap(resolution=0.05, range_m=5.0, start_dist=0.15):
    """A solid wall of lethal cells starting very close to the robot."""
    cm = Costmap.empty(resolution, range_m)
    for r in range(cm.size):
        for c in range(cm.size):
            x, y = cm.cell_to_world(r, c)
            if x >= 0.0 and start_dist <= math.hypot(x, y) <= 1.1:
                cm.grid[r, c] = Costmap.LETHAL
    return cm


def make_obstacle(x, y, size=0.30, obs_id=1):
    bearing = math.atan2(y, x)
    rng = math.hypot(x, y)
    return Obstacle(
        id=obs_id, obstacle_class=ObstacleClass.GENERIC,
        bearing_rad=bearing, range_m=rng,
        pos_x=x, pos_y=y, size_m=size,
        confidence=1.0, last_seen=0.0,
    )


def rollout_hits(cmd, cm, cfg):
    x = y = th = 0.0
    for _ in range(cfg.T):
        th += cmd.omega * cfg.dt_sim
        x += cmd.v * math.cos(th) * cfg.dt_sim
        y += cmd.v * math.sin(th) * cfg.dt_sim
        if cm.cost_at(x, y) == Costmap.LETHAL:
            return True
    return False


FAST_CFG = MPPIConfig(K=256, T=15, dt_sim=0.05)
CBF_CFG = CBFConfig()


# ===========================================================================
# MPPI planner tests
# ===========================================================================
def test_clear_on_empty_costmap():
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cmd = planner.plan(Costmap.empty(0.05, 5.0), desired_heading=0.0,
                       nominal_speed=1.5, cur_v=1.0, cur_omega=0.0)
    assert cmd.sub_state == AvoidSubState.CLEAR, f"Expected CLEAR, got {cmd.sub_state}"
    assert cmd.feasible
    assert cmd.v > 0.0


def test_obstacle_ahead_maneuvers_and_stays_clear():
    """Obstacle dead-ahead with inflation -> MPPI must maneuver around it."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cm = costmap_with_inflation([(1.2, 0.0, 0.35)], inflate_m=0.4)
    obs = [make_obstacle(1.2, 0.0, 0.35)]
    cmd = planner.plan(cm, desired_heading=0.0, nominal_speed=1.5,
                       cur_v=1.0, cur_omega=0.0, obstacles=obs)
    assert cmd.feasible
    assert cmd.sub_state in (AvoidSubState.CAUTION, AvoidSubState.MANEUVER)
    assert not rollout_hits(cmd, cm, FAST_CFG), "chosen command collides"


def test_obstacle_on_right_does_not_steer_into_it():
    """Obstacle ahead-right -> MPPI should NOT steer hard right into it."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cm = costmap_with_inflation([(1.0, -0.3, 0.4)], inflate_m=0.5)
    obs = [make_obstacle(1.0, -0.3, 0.4)]
    cmd = planner.plan(cm, desired_heading=0.0, nominal_speed=1.5,
                       cur_v=1.0, cur_omega=0.0, obstacles=obs)
    assert cmd.feasible
    # Should not steer hard right (negative omega) INTO the obstacle
    assert cmd.omega > -0.5, f"steering into obstacle: omega={cmd.omega:.3f}"
    assert not rollout_hits(cmd, cm, FAST_CFG)


def test_obstacle_on_left_does_not_steer_into_it():
    """Obstacle ahead-left -> MPPI should NOT steer hard left into it."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cm = costmap_with_inflation([(1.0, 0.3, 0.4)], inflate_m=0.5)
    obs = [make_obstacle(1.0, 0.3, 0.4)]
    cmd = planner.plan(cm, desired_heading=0.0, nominal_speed=1.5,
                       cur_v=1.0, cur_omega=0.0, obstacles=obs)
    assert cmd.feasible
    # Should not steer hard left (positive omega) INTO the obstacle
    assert cmd.omega < 0.5, f"steering into obstacle: omega={cmd.omega:.3f}"
    assert not rollout_hits(cmd, cm, FAST_CFG)


def test_blocked_when_front_walled():
    """Solid wall very close to robot (within hard_stop_dist) -> v=0."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    # Wall starts at 0.15m, which is within hard_stop_dist (0.30m)
    cm = front_walled_costmap(start_dist=0.15)
    cmd = planner.plan(cm, desired_heading=0.0, nominal_speed=1.5,
                       cur_v=1.0, cur_omega=0.0)
    assert cmd.v == 0.0, f"walled in close -> should stop, got v={cmd.v:.3f}"


def test_emergency_hard_stop():
    """Lethal cell dead-ahead within hard_stop_dist -> v = 0."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    cm = costmap_with([(0.25, 0.0, 0.10)])
    cmd = planner.plan(cm, desired_heading=0.0, nominal_speed=1.5,
                       cur_v=1.0, cur_omega=0.0)
    assert cmd.v == 0.0, "emergency stop should zero forward speed"


def test_desired_heading_sign_convention():
    """+ desired_heading = goal to the right -> steer right (omega < 0)."""
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    empty = Costmap.empty(0.05, 5.0)
    planner.reset()
    right = planner.plan(empty, desired_heading=+0.5, nominal_speed=1.5,
                         cur_v=1.0, cur_omega=0.0)
    planner.reset()
    left = planner.plan(empty, desired_heading=-0.5, nominal_speed=1.5,
                        cur_v=1.0, cur_omega=0.0)
    assert right.omega < left.omega, \
        f"positive heading should steer more right: R.omega={right.omega:.3f} L.omega={left.omega:.3f}"


def test_mppi_warm_start():
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    empty = Costmap.empty(0.05, 5.0)
    planner.plan(empty, desired_heading=0.0, nominal_speed=1.5, cur_v=1.0, cur_omega=0.0)
    assert planner._warmed
    assert np.any(planner._u_nom != 0.0)


def test_mppi_reset_clears_warm_start():
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    empty = Costmap.empty(0.05, 5.0)
    planner.plan(empty, desired_heading=0.0, nominal_speed=1.5, cur_v=1.0, cur_omega=0.0)
    planner.reset()
    assert not planner._warmed
    assert np.all(planner._u_nom == 0.0)


# ===========================================================================
# CBF safety filter tests
# ===========================================================================
def test_cbf_passes_safe_command():
    """When the obstacle is far away, CBF should barely modify the command."""
    filt = CBFSafetyFilter(CBFConfig())
    # Place obstacle at 5m (well outside the effective CBF range for alpha=1)
    obs = [make_obstacle(5.0, 0.0, 0.3)]
    v_safe, omega_safe, feasible = filt.filter(1.5, 0.5, obs)
    assert feasible
    assert abs(v_safe - 1.5) < 0.05, f"CBF modified v too much: {v_safe:.3f}"
    assert abs(omega_safe - 0.5) < 0.01


def test_cbf_reduces_speed_for_frontal_obstacle():
    filt = CBFSafetyFilter(CBFConfig(alpha=2.0))
    obs = [make_obstacle(0.8, 0.0, 0.30)]
    v_safe, omega_safe, feasible = filt.filter(2.0, 0.0, obs)
    assert feasible
    assert v_safe < 2.0, f"CBF should reduce speed, got v_safe={v_safe:.3f}"


def test_cbf_barrier_positive_when_safe():
    filt = CBFSafetyFilter(CBFConfig())
    obs = [make_obstacle(3.0, 0.0, 0.3)]
    h_vals = filt.evaluate_barrier(obs)
    assert all(h > 0 for h in h_vals)


def test_cbf_barrier_negative_when_inside():
    filt = CBFSafetyFilter(CBFConfig(robot_radius=0.25, safety_margin=0.20))
    obs = [make_obstacle(0.3, 0.0, 0.30)]
    h_vals = filt.evaluate_barrier(obs)
    assert all(h < 0 for h in h_vals)


def test_cbf_no_obstacles():
    filt = CBFSafetyFilter(CBFConfig())
    v_safe, omega_safe, feasible = filt.filter(1.5, 0.5, [])
    assert feasible
    assert abs(v_safe - 1.5) < 0.01
    assert abs(omega_safe - 0.5) < 0.01


def test_cbf_clamps_to_limits():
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
    planner = MPPIPlanner(FAST_CFG, CBF_CFG)
    obs = [make_obstacle(1.0, 0.3, 0.30)]
    cm = costmap_with([(1.0, 0.3, 0.20)])
    cmd = planner.plan(cm, desired_heading=0.0, nominal_speed=1.5,
                       cur_v=1.0, cur_omega=0.0, obstacles=obs)
    assert cmd.v >= 0.0
    assert cmd.feasible or cmd.v == 0.0


# ===========================================================================
# Performance
# ===========================================================================
def test_mppi_timing():
    cfg = MPPIConfig(K=512, T=20)
    planner = MPPIPlanner(cfg, CBF_CFG)
    cm = costmap_with([(1.5, 0.3, 0.3), (2.0, -0.4, 0.3)])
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
        except Exception as e:
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    return passed == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
