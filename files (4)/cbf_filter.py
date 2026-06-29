"""Control Barrier Function (CBF) safety filter for Module 4.

Intercepts the MPPI planner's velocity command (v, ω) and solves a pointwise
Quadratic Program (QP) to guarantee that the UGV maintains a safe distance
from every detected obstacle.

Barrier function per obstacle i:
    h_i(x) = ‖p − p_obs_i‖² − (r_robot + r_obs_i + margin)²

Safety constraint (exponential CBF with linear class-K function):
    dh_i/dt(x, u) + α · h_i(x) ≥ 0

For a unicycle model at state (px, py, θ) with control (v, ω):
    dp/dt = [v·cos(θ), v·sin(θ)]
    dh_i/dt = 2·(p − p_obs_i)ᵀ · dp/dt
            = 2·[(px−ox)·cos(θ) + (py−oy)·sin(θ)] · v

This gives a LINEAR constraint in (v, ω):
    a_i · v + 0 · ω  ≥  −α · h_i(x)

where a_i = 2·[(px−ox)·cos(θ) + (py−oy)·sin(θ)]

(ω drops out because the barrier is position-based, not angle-based.
 However, the QP also includes hard input-bound constraints on both v and ω.)

The QP is:
    min   ½ ‖u − u_nom‖²₂
    s.t.  a_i · v ≥ −α · h_i    for each obstacle i
          v_min ≤ v ≤ v_max
          −ω_max ≤ ω ≤ ω_max

This is a TRIVIALLY structured 2-variable QP with only linear inequality
constraints.  We solve it analytically: since ω is decoupled from the
position-based barrier constraints, the problem decomposes into:
    (1) ω_safe = clamp(ω_nom, -ω_max, ω_max)
    (2) v_safe = project v_nom onto the intersection of all half-spaces a_i·v ≥ b_i
        intersected with [v_min, v_max].

This runs in O(N_obstacles) with zero allocation.

If the resulting interval is empty (infeasible), the filter returns
(v=0, ω=0) as an emergency stop.

The obstacles are given in the ROBOT frame (x = forward, y = left), so the
robot position is at the origin and θ = 0 for the CBF evaluation.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from ugvc.core.types import Obstacle
from ugvc.navigation.config import CBFConfig


class CBFSafetyFilter:
    """Pointwise CBF-QP safety filter for the unicycle model.

    Usage:
        filt = CBFSafetyFilter(CBFConfig())
        v_safe, omega_safe, feasible = filt.filter(v_nom, omega_nom, obstacles)
    """

    def __init__(self, cfg: Optional[CBFConfig] = None) -> None:
        self.cfg = cfg or CBFConfig()

    def filter(
        self,
        v_nom: float,
        omega_nom: float,
        obstacles: List[Obstacle],
    ) -> Tuple[float, float, bool]:
        """Filter the nominal command (v_nom, ω_nom) through the CBF-QP.

        Parameters
        ----------
        v_nom : float
            Nominal forward speed from the MPPI planner (m/s).
        omega_nom : float
            Nominal yaw rate from the MPPI planner (rad/s).
        obstacles : list of Obstacle
            Detected obstacles in the ROBOT frame.

        Returns
        -------
        v_safe : float
            Safe forward speed (m/s).
        omega_safe : float
            Safe yaw rate (rad/s).
        feasible : bool
            True if the QP was feasible; False → emergency stop (v=0, ω=0).
        """
        cfg = self.cfg

        # --- Build CBF constraints ------------------------------------------
        # Each obstacle i contributes one linear constraint:
        #   a_i · v  ≥  b_i
        # where a_i and b_i are computed from the barrier function.
        #
        # In robot frame: robot is at origin, heading = 0 → cos(0)=1, sin(0)=0
        #   a_i = 2·[(0 − ox)·cos(0) + (0 − oy)·sin(0)] = −2·ox
        #   b_i = −α · h_i  where h_i = ox² + oy² − R_i²
        #   R_i = robot_radius + obs_size/2 + margin

        cbf_a: List[float] = []   # constraint coefficients on v
        cbf_b: List[float] = []   # constraint lower bounds

        for obs in obstacles:
            # Skip invalid obstacles
            if math.isnan(obs.pos_x) or math.isnan(obs.pos_y):
                continue
            dist_sq = obs.pos_x * obs.pos_x + obs.pos_y * obs.pos_y
            dist = math.sqrt(dist_sq)
            if dist < cfg.min_obstacle_range or dist > cfg.max_obstacle_range:
                continue

            # Combined safety radius
            r_safe = cfg.robot_radius + obs.size_m * 0.5 + cfg.safety_margin
            r_safe_sq = r_safe * r_safe

            # Barrier value
            h_i = dist_sq - r_safe_sq

            # Lie derivative coefficient (robot frame: θ=0)
            # a_i = 2·[(0 - obs.pos_x)·1 + (0 - obs.pos_y)·0] = -2·obs.pos_x
            a_i = -2.0 * obs.pos_x

            # Constraint: a_i · v  ≥  -α · h_i   ⟺   a_i · v  ≥  b_i
            b_i = -cfg.alpha * h_i

            cbf_a.append(a_i)
            cbf_b.append(b_i)

        # --- If no active constraints, just clamp and return ----------------
        if not cbf_a:
            v_safe = _clamp(v_nom, cfg.v_min, cfg.v_max)
            omega_safe = _clamp(omega_nom, -cfg.omega_max, cfg.omega_max)
            return v_safe, omega_safe, True

        # --- Solve the decomposed QP ---------------------------------------
        # ω is decoupled from the CBF constraints (position-based barrier):
        omega_safe = _clamp(omega_nom, -cfg.omega_max, cfg.omega_max)

        # v sub-problem: 1D constrained projection
        #   For each constraint a_i·v ≥ b_i:
        #     if a_i > 0: v ≥ b_i/a_i   → tightens the lower bound
        #     if a_i < 0: v ≤ b_i/a_i   → tightens the upper bound
        #     if a_i ≈ 0: feasibility check  0 ≥ b_i
        v_lo = cfg.v_min
        v_hi = cfg.v_max

        for a_i, b_i in zip(cbf_a, cbf_b):
            if abs(a_i) < 1e-12:
                # Constraint is 0·v ≥ b_i → only feasible if b_i ≤ 0
                if b_i > 1e-9:
                    # Infeasible: obstacle is already inside the safety radius
                    # and moving doesn't help.  Emergency stop.
                    return 0.0, 0.0, False
            elif a_i > 0:
                # v ≥ b_i / a_i
                v_lo = max(v_lo, b_i / a_i)
            else:
                # v ≤ b_i / a_i
                v_hi = min(v_hi, b_i / a_i)

        # Check feasibility
        if v_lo > v_hi + 1e-9:
            # No feasible v exists.  Emergency stop.
            return 0.0, 0.0, False

        # Project v_nom onto [v_lo, v_hi]
        v_safe = _clamp(v_nom, v_lo, v_hi)

        return v_safe, omega_safe, True

    def evaluate_barrier(
        self,
        obstacles: List[Obstacle],
    ) -> List[float]:
        """Compute the barrier function h_i for each obstacle (diagnostic).

        Returns a list of h_i values.  h_i > 0 means the robot is safely outside
        the combined safety radius; h_i ≤ 0 means a constraint is violated.
        """
        cfg = self.cfg
        values: List[float] = []
        for obs in obstacles:
            if math.isnan(obs.pos_x) or math.isnan(obs.pos_y):
                continue
            dist_sq = obs.pos_x * obs.pos_x + obs.pos_y * obs.pos_y
            r_safe = cfg.robot_radius + obs.size_m * 0.5 + cfg.safety_margin
            values.append(dist_sq - r_safe * r_safe)
        return values


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x
