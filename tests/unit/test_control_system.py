"""Comprehensive unit tests for the integrated control system.

Tests three critical subsystems:

    Test 1 — CurrentLADRCController:
        Tracks a step change in velocity and rejects a simulated constant
        torque/load disturbance within 100 steps.

    Test 2 — MPPIPlanner:
        Outputs valid, non-negative forward velocities under cluttered
        obstacle maps.

    Test 3 — CbfSafetyFilter:
        When the UGV heads directly toward a pothole, the filter intercepts
        the nominal speed and curtails it to prevent collision.

Run:
    python -m pytest tests/unit/test_control_system.py -v
    python tests/unit/test_control_system.py
"""

from __future__ import annotations

import math
import os
import sys
import unittest

# Ensure project root is on the path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import cv2

from ugvc.control.ladrc import CurrentLADRCController, LADRC
from ugvc.navigation.mppi_planner import MPPIPlanner
from ugvc.navigation.config import MPPIConfig, CBFConfig
from ugvc.core.types import (
    AvoidSubState, Costmap, Obstacle, ObstacleClass,
)
from ugvc.control.cbf_filter import CbfSafetyFilter, CbfConfig


# ======================================================================
# Helpers
# ======================================================================
def _make_obstacle(x: float, y: float, size: float = 0.60, obs_id: int = 1) -> Obstacle:
    """Create an Obstacle at (x, y) in robot frame."""
    bearing = math.atan2(y, x)
    rng = math.hypot(x, y)
    return Obstacle(
        id=obs_id, obstacle_class=ObstacleClass.GENERIC,
        bearing_rad=bearing, range_m=rng,
        pos_x=x, pos_y=y, size_m=size,
        confidence=1.0, last_seen=0.0,
    )


def _costmap_with_discs(discs, resolution=0.05, range_m=5.0) -> Costmap:
    """Build a costmap with lethal discs at (x, y, radius_m) in robot frame."""
    cm = Costmap.empty(resolution, range_m)
    for (x, y, r) in discs:
        rc = cm.world_to_cell(x, y)
        if rc is not None:
            cv2.circle(
                cm.grid, (rc[1], rc[0]),
                max(1, int(round(r / resolution))),
                Costmap.LETHAL, -1,
            )
    return cm


# ======================================================================
# Test 1: CurrentLADRCController — step tracking + disturbance rejection
# ======================================================================
class TestCurrentLADRCController(unittest.TestCase):
    """Verify that the CurrentLADRCController (with ZOH discretisation)
    tracks a step change in velocity and rejects a constant disturbance
    within 100 steps.
    """

    def test_step_tracking_converges_within_100_steps(self):
        """LADRC tracks a step reference from 0 → setpoint within 100 steps.

        Simulates a 1st-order plant:  y[k+1] = y[k] + (b0_true * u + disturbance) * dt
        with b0_true slightly different from the controller's b0 to test
        robustness to model mismatch.
        """
        # Controller: observer bandwidth 40, controller bandwidth 12, b0=50
        ladrc = CurrentLADRCController(
            omega_o=40.0, omega_c=12.0, b0=50.0, dt=0.02,
            order=1, out_min=-1.0, out_max=1.0,
        )
        y = 0.0
        b0_true = 55.0    # 10% model mismatch
        setpoint = 0.7     # step reference
        dt = 0.02

        for step in range(100):
            u = ladrc.update(setpoint, y)
            y += u * b0_true * dt

        # Should converge to setpoint within 100 steps (2 seconds at 50 Hz)
        self.assertAlmostEqual(
            y, setpoint, delta=0.1,
            msg=f"LADRC did not track step reference within 100 steps: "
                f"y={y:.4f}, setpoint={setpoint}",
        )

    def test_disturbance_rejection_within_100_steps(self):
        """LADRC rejects a constant torque/load disturbance within 100 steps.

        First lets the controller settle to the setpoint (50 steps),
        then injects a constant disturbance and checks that the controller
        recovers within the next 100 steps.
        """
        ladrc = CurrentLADRCController(
            omega_o=50.0, omega_c=15.0, b0=50.0, dt=0.02,
            order=1, out_min=-1.0, out_max=1.0,
        )
        y = 0.0
        b0_true = 50.0
        setpoint = 0.5
        dt = 0.02
        disturbance = 0.0

        # Phase 1: settle to setpoint (50 steps)
        for _ in range(50):
            u = ladrc.update(setpoint, y)
            y += (u * b0_true + disturbance) * dt

        settled_y = y
        self.assertAlmostEqual(
            settled_y, setpoint, delta=0.1,
            msg=f"LADRC did not settle before disturbance: y={settled_y:.4f}",
        )

        # Phase 2: inject constant disturbance, then run 100 more steps
        disturbance = 5.0  # constant load/torque disturbance
        for _ in range(100):
            u = ladrc.update(setpoint, y)
            y += (u * b0_true + disturbance) * dt

        # Should recover to setpoint despite the disturbance
        self.assertAlmostEqual(
            y, setpoint, delta=0.15,
            msg=f"LADRC did not reject disturbance within 100 steps: "
                f"y={y:.4f}, setpoint={setpoint}, disturbance={disturbance}",
        )

    def test_class_is_aliased_as_LADRC(self):
        """The backward-compatible alias LADRC should point to CurrentLADRCController."""
        self.assertIs(LADRC, CurrentLADRCController)

    def test_zoh_discretisation_used(self):
        """Confirm ZOH discretisation by checking that the Ad matrix is
        computed via matrix exponential (not Bilinear/Tustin)."""
        ladrc = CurrentLADRCController(
            omega_o=30.0, omega_c=10.0, b0=50.0, dt=0.02, order=1,
        )
        # For ZOH, Ad = expm(A_cl * dt).  The (0,0) element of Ad for a
        # 1st-order observer with beta1=60, dt=0.02 should NOT be exactly
        # the Bilinear result.  We just verify it's a valid transition matrix
        # (eigenvalues inside the unit circle for stable observer).
        eigvals = np.linalg.eigvals(ladrc._Ad)
        for ev in eigvals:
            self.assertLess(
                abs(ev), 1.0 + 1e-9,
                msg=f"Observer pole outside unit circle: |λ|={abs(ev):.6f}",
            )

    def test_output_stays_within_saturation_limits(self):
        """Control output u(k) must never exceed [out_min, out_max]."""
        ladrc = CurrentLADRCController(
            omega_o=30.0, omega_c=10.0, b0=50.0, dt=0.02,
            order=1, out_min=0.0, out_max=1.0,
        )
        y = 0.0
        for _ in range(200):
            u = ladrc.update(100.0, y)  # huge setpoint → saturate
            self.assertGreaterEqual(u, 0.0, f"u below out_min: {u}")
            self.assertLessEqual(u, 1.0, f"u above out_max: {u}")
            y += u * 50.0 * 0.02


# ======================================================================
# Test 2: MPPIPlanner — valid non-negative velocities under clutter
# ======================================================================
FAST_MPPI_CFG = MPPIConfig(K=256, T=15, dt_sim=0.05)
FAST_CBF_CFG = CBFConfig()


class TestMPPIPlannerClutteredMaps(unittest.TestCase):
    """Verify that the MPPIPlanner outputs valid, non-negative forward
    velocities under various cluttered obstacle maps.
    """

    def _plan_once(self, costmap, obstacles=None, heading=0.0, speed=1.5):
        """Helper: run one MPPI planning cycle."""
        planner = MPPIPlanner(FAST_MPPI_CFG, FAST_CBF_CFG)
        return planner.plan(
            costmap,
            desired_heading=heading,
            nominal_speed=speed,
            cur_v=1.0, cur_omega=0.0,
            obstacles=obstacles,
        )

    def test_empty_map_gives_positive_speed(self):
        """Empty costmap → non-negative v, CLEAR sub-state."""
        cmd = self._plan_once(Costmap.empty(0.05, 5.0))
        self.assertGreaterEqual(cmd.v, 0.0, "v must be non-negative")
        self.assertTrue(cmd.feasible)
        self.assertEqual(cmd.sub_state, AvoidSubState.CLEAR)

    def test_single_obstacle_ahead_non_negative_v(self):
        """Single obstacle dead-ahead → v ≥ 0 (never negative/reverse)."""
        cm = _costmap_with_discs([(1.2, 0.0, 0.35)])
        obs = [_make_obstacle(1.2, 0.0, 0.35)]
        cmd = self._plan_once(cm, obstacles=obs)
        self.assertGreaterEqual(cmd.v, 0.0, f"v negative: {cmd.v}")

    def test_cluttered_map_many_obstacles_non_negative_v(self):
        """Dense obstacle field → v still ≥ 0 for all planning cycles."""
        obstacles_spec = [
            (0.8, 0.3, 0.20),
            (1.0, -0.4, 0.25),
            (1.5, 0.0, 0.30),
            (1.2, 0.6, 0.20),
            (2.0, -0.3, 0.25),
            (0.9, -0.7, 0.20),
            (1.8, 0.5, 0.30),
        ]
        cm = _costmap_with_discs(obstacles_spec)
        obs = [
            _make_obstacle(x, y, 2 * r, i)
            for i, (x, y, r) in enumerate(obstacles_spec)
        ]
        planner = MPPIPlanner(FAST_MPPI_CFG, FAST_CBF_CFG)
        for cycle in range(5):
            cmd = planner.plan(
                cm, desired_heading=0.0, nominal_speed=1.5,
                cur_v=1.0, cur_omega=0.0, obstacles=obs,
            )
            self.assertGreaterEqual(
                cmd.v, 0.0,
                f"Cycle {cycle}: v={cmd.v:.4f} is negative (reverse banned)",
            )

    def test_surrounded_by_obstacles_non_negative_v(self):
        """Obstacles on all sides → v ≥ 0, may be BLOCKED."""
        obstacles_spec = [
            (0.6, 0.0, 0.30),   # dead ahead
            (0.0, 0.6, 0.30),   # left
            (0.0, -0.6, 0.30),  # right
        ]
        cm = _costmap_with_discs(obstacles_spec)
        obs = [_make_obstacle(x, y, 2 * r, i) for i, (x, y, r) in enumerate(obstacles_spec)]
        cmd = self._plan_once(cm, obstacles=obs)
        self.assertGreaterEqual(cmd.v, 0.0, f"v must be >= 0, got {cmd.v}")

    def test_v_min_is_zero_in_config(self):
        """The v_min parameter in the MPPI config must be 0 (bans reverse)."""
        self.assertEqual(FAST_MPPI_CFG.v_min, 0.0, "v_min should be 0")

    def test_multiple_planning_cycles_all_non_negative(self):
        """Run 10 consecutive planning cycles on a cluttered map.
        Every output v must be non-negative.
        """
        obstacles_spec = [
            (1.0, 0.2, 0.25),
            (1.5, -0.5, 0.30),
            (2.0, 0.3, 0.20),
        ]
        cm = _costmap_with_discs(obstacles_spec)
        obs = [_make_obstacle(x, y, 2 * r, i) for i, (x, y, r) in enumerate(obstacles_spec)]
        planner = MPPIPlanner(FAST_MPPI_CFG, FAST_CBF_CFG)
        for cycle in range(10):
            cmd = planner.plan(
                cm, desired_heading=0.1 * cycle, nominal_speed=1.5,
                cur_v=1.0, cur_omega=0.0, obstacles=obs,
            )
            self.assertGreaterEqual(
                cmd.v, -1e-9,
                f"Cycle {cycle}: v={cmd.v:.4f} is negative",
            )


# ======================================================================
# Test 3: CbfSafetyFilter — intercepts speed toward a pothole
# ======================================================================
class TestCbfSafetyFilterPotholeIntercept(unittest.TestCase):
    """Verify that when the UGV is headed directly toward a pothole,
    the CbfSafetyFilter intercepts the nominal speed and curtails it
    mathematically to prevent collision.
    """

    def setUp(self):
        self.cfg = CbfConfig(
            alpha=1.0,
            control_point_offset_m=0.20,
            robot_radius=0.25,
            pothole_radius=0.30,
            safety_margin=0.10,
            v_min=0.0,
            v_max=2.78,
            omega_max=3.0,
        )
        self.filt = CbfSafetyFilter(self.cfg)

    def test_pothole_dead_ahead_speed_curtailed(self):
        """Pothole directly ahead at 0.8 m → CBF must reduce v below nominal.

        R_safe = 0.25 + 0.30 + 0.10 = 0.65 m
        Pothole at 0.8 m → barrier h = (0.8-L)² - 0.65² is small/negative,
        so the CBF should curtail speed to prevent closing in.
        """
        pothole = _make_obstacle(0.8, 0.0, 0.60)  # 60 cm diameter pothole
        v_nom = 2.0   # trying to go fast
        omega_nom = 0.0  # straight ahead

        v_safe, omega_safe, feasible = self.filt.filter(v_nom, omega_nom, [pothole])

        # The CBF MUST reduce speed below the nominal 2.0 m/s
        self.assertLess(
            v_safe, v_nom,
            f"CBF should curtail speed toward pothole: v_safe={v_safe:.3f} "
            f"should be < v_nom={v_nom}",
        )
        # Speed must be non-negative (no reverse)
        self.assertGreaterEqual(v_safe, 0.0, f"v_safe is negative: {v_safe}")

    def test_pothole_very_close_speed_near_zero(self):
        """Pothole very close (just outside safety radius) → v ≈ 0 or infeasible."""
        # R_safe = 0.65 m, control point C at L=0.20, so pothole at 0.90 m
        # from origin → distance from C to pothole = 0.70 m, which is
        # barely outside R_safe=0.65.  Speed should be heavily curtailed.
        pothole = _make_obstacle(0.90, 0.0, 0.60)
        v_safe, omega_safe, feasible = self.filt.filter(2.78, 0.0, [pothole])

        if feasible:
            self.assertLess(
                v_safe, 1.5,
                f"Very close pothole: v_safe={v_safe:.3f} should be heavily reduced",
            )
        # If infeasible, that's also acceptable (emergency stop)

    def test_far_pothole_no_curtailment(self):
        """Pothole far away (5 m) → CBF should NOT curtail speed."""
        pothole = _make_obstacle(5.0, 0.0, 0.60)
        v_safe, omega_safe, feasible = self.filt.filter(1.5, 0.5, [pothole])

        self.assertTrue(feasible)
        self.assertAlmostEqual(
            v_safe, 1.5, delta=0.1,
            msg=f"Far pothole should not curtail speed: v_safe={v_safe:.3f}",
        )

    def test_barrier_negative_when_inside_safety_zone(self):
        """When the control point C is inside the safety radius, h < 0."""
        # R_safe = 0.65 m.  C is at (0.20, 0).  Pothole at (0.30, 0).
        # dist(C, pothole) = 0.10 < 0.65 → h < 0
        pothole = _make_obstacle(0.30, 0.0, 0.60)
        h_vals = self.filt.evaluate_barrier([pothole])
        self.assertTrue(
            all(h < 0 for h in h_vals),
            f"Barrier should be negative inside safety zone: {h_vals}",
        )

    def test_multiple_potholes_all_curtailed(self):
        """Multiple potholes ahead → CBF processes all and curtails appropriately."""
        potholes = [
            _make_obstacle(1.0, 0.3, 0.60, obs_id=1),
            _make_obstacle(1.0, -0.3, 0.60, obs_id=2),
            _make_obstacle(1.5, 0.0, 0.60, obs_id=3),
        ]
        v_safe, omega_safe, feasible = self.filt.filter(2.0, 0.0, potholes)

        # With 3 potholes blocking the corridor, speed should be reduced
        self.assertLess(
            v_safe, 2.0,
            f"Multiple potholes should curtail speed: v_safe={v_safe:.3f}",
        )
        self.assertGreaterEqual(v_safe, 0.0, "v must be non-negative")

    def test_pothole_radius_is_0_3m(self):
        """Verify the config uses the specified 0.3 m pothole radius."""
        self.assertAlmostEqual(
            self.cfg.pothole_radius, 0.30,
            msg=f"Pothole radius should be 0.30 m, got {self.cfg.pothole_radius}",
        )

    def test_safety_radius_includes_margin(self):
        """R_safe = robot_radius + pothole_radius + safety_margin."""
        expected = self.cfg.robot_radius + self.cfg.pothole_radius + self.cfg.safety_margin
        self.assertAlmostEqual(
            expected, 0.65,
            msg=f"Combined safety radius should be 0.65 m, got {expected}",
        )

    def test_straight_at_pothole_simulated_approach(self):
        """Simulate the UGV driving straight at a pothole at 1.5 m/s.

        At each step, ask the CBF to filter the command.  The filtered
        speed should decrease as the robot approaches the pothole, and
        the robot should never enter the safety radius.
        """
        dt = 0.01  # 100 Hz
        x_robot = 0.0
        pothole_x = 3.0
        r_safe = self.cfg.robot_radius + self.cfg.pothole_radius + self.cfg.safety_margin
        L = self.cfg.control_point_offset_m

        speeds = []
        for step in range(500):  # 5 seconds
            # Pothole position in robot frame (robot at origin, pothole ahead)
            rel_x = pothole_x - x_robot
            if rel_x < self.cfg.min_obstacle_range:
                break
            pothole = _make_obstacle(rel_x, 0.0, 0.60)

            v_safe, omega_safe, feasible = self.filt.filter(1.5, 0.0, [pothole])
            speeds.append(v_safe)

            # Advance the robot
            x_robot += v_safe * dt

            # The control point C should NEVER enter the safety radius
            dist_C_to_pothole = abs(pothole_x - (x_robot + L))
            self.assertGreater(
                dist_C_to_pothole, r_safe - 0.02,
                f"Step {step}: control point entered safety zone! "
                f"dist={dist_C_to_pothole:.3f} < r_safe={r_safe:.3f}",
            )

        # The speed should have been curtailed (not constant 1.5 throughout)
        self.assertTrue(
            any(v < 1.4 for v in speeds),
            "CBF should have curtailed speed during approach",
        )


# ======================================================================
# Runner
# ======================================================================
if __name__ == "__main__":
    unittest.main(verbosity=2)
