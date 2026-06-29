"""Module 4 — Obstacle Avoidance (Vectorized MPPI + CBF Safety Filter).

Model Predictive Path Integral (MPPI) local planner, implemented as a fully
vectorized NumPy computation to run at >50 Hz on a single RPi4 core.

Pipeline each cycle:
    1. Sample K perturbations of the control sequence   → (K, T, 2)
    2. Roll out all K trajectories simultaneously        → (K, T+1, 3)
    3. Evaluate cost for each trajectory (vectorized)    → (K,)
    4. Information-theoretic weighting (softmin)          → (K,) weights
    5. Weighted average of perturbations → update u*     → (T, 2)
    6. CBF safety filter on the first time-step          → (v_safe, ω_safe)
    7. Warm-start: shift u* by one step for next cycle

The unicycle model is:
    x[k+1] = x[k] + v[k]·cos(θ[k])·dt
    y[k+1] = y[k] + v[k]·sin(θ[k])·dt
    θ[k+1] = θ[k] + ω[k]·dt

Cost terms (all vectorized over K trajectories):
    - Obstacle proximity:  sum of penalties when trajectory points enter lethal/inflated cells
    - Heading alignment:   squared deviation of terminal heading from the desired heading
    - Speed:               squared deviation from cruise speed
    - Smoothness:          penalise total control effort (Σ v² + ω²)

References:
    [1] G. Williams et al., "Information Theoretic MPC for Model-Based
        Reinforcement Learning", ICRA 2017.
    [2] G. Williams et al., "Aggressive Driving with Model Predictive Path
        Integral Control", ICRA 2016.
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from ugvc.core.types import AvoidCommand, AvoidSubState, Costmap, Obstacle
from ugvc.navigation.config import CBFConfig, MPPIConfig
from ugvc.navigation.cbf_filter import CBFSafetyFilter


class MPPIPlanner:
    """Vectorized MPPI planner with CBF safety filtering.

    All K trajectory rollouts and cost evaluations are performed simultaneously
    using NumPy broadcasting.  No Python-level loop over K.

    Pre-allocated arrays avoid per-cycle garbage collection pressure.
    """

    def __init__(
        self,
        cfg: Optional[MPPIConfig] = None,
        cbf_cfg: Optional[CBFConfig] = None,
    ) -> None:
        self.cfg = cfg or MPPIConfig()
        c = self.cfg

        # CBF safety filter
        self._cbf = CBFSafetyFilter(cbf_cfg)

        # --- Pre-allocate arrays -------------------------------------------
        # Nominal control sequence: (T, 2) where [:, 0]=v, [:, 1]=omega
        self._u_nom = np.zeros((c.T, 2), dtype=np.float64)

        # Noise samples: (K, T, 2)
        self._noise = np.empty((c.K, c.T, 2), dtype=np.float64)

        # Perturbed controls: (K, T, 2)
        self._u_samples = np.empty((c.K, c.T, 2), dtype=np.float64)

        # Trajectories: (K, T+1, 3) — [x, y, theta]
        self._traj = np.empty((c.K, c.T + 1, 3), dtype=np.float64)

        # Costs: (K,)
        self._costs = np.empty(c.K, dtype=np.float64)

        # Weights: (K,)
        self._weights = np.empty(c.K, dtype=np.float64)

        # Pre-compute noise decay vector: (T,)
        self._decay = np.power(c.noise_decay, np.arange(c.T, dtype=np.float64))

        # Random number generator
        self._rng = np.random.default_rng()

        # Warm-start flag
        self._warmed = False

    # ------------------------------------------------------------------
    def plan(
        self,
        costmap: Costmap,
        desired_heading: float,
        nominal_speed: float,
        cur_v: float,
        cur_omega: float,
        obstacles: Optional[List[Obstacle]] = None,
        timestamp: float = 0.0,
    ) -> AvoidCommand:
        """Run one MPPI planning cycle.

        Parameters
        ----------
        costmap : Costmap
            Robot-centric occupancy grid from Module 3.
        desired_heading : float
            Heading error to the goal (+ = goal to the right, rad).
        nominal_speed : float
            Desired cruise speed (m/s).
        cur_v : float
            Current forward speed (m/s).
        cur_omega : float
            Current yaw rate (rad/s).
        obstacles : list of Obstacle, optional
            For the CBF filter.
        timestamp : float
            Monotonic timestamp for the output.

        Returns
        -------
        AvoidCommand
            The (v, omega) command with sub-state classification.
        """
        c = self.cfg
        obs_list = obstacles or []

        # Desired omega from heading (same convention as DWA)
        # Convention: + heading error = goal to the RIGHT → steer right (omega < 0)
        desired_omega = _clamp(-c.k_heading * desired_heading, -c.omega_max, c.omega_max)

        # --- 1. Initialise / warm-start the nominal sequence ---------------
        if not self._warmed:
            # Cold start: fill with (nominal_speed, desired_omega)
            self._u_nom[:, 0] = _clamp(nominal_speed, c.v_min, c.v_max)
            self._u_nom[:, 1] = desired_omega
            self._warmed = True
        else:
            # Warm start: shift by one step, append last step
            self._u_nom[:-1] = self._u_nom[1:]
            self._u_nom[-1, 0] = _clamp(nominal_speed, c.v_min, c.v_max)
            self._u_nom[-1, 1] = desired_omega

        # --- 2. Sample perturbations (K, T, 2) ----------------------------
        self._rng.standard_normal(out=self._noise)
        self._noise[:, :, 0] *= c.sigma_v
        self._noise[:, :, 1] *= c.sigma_omega

        # Apply noise decay along the horizon (less noise further out)
        self._noise *= self._decay[np.newaxis, :, np.newaxis]

        # Perturbed controls = nominal + noise, clamped to input bounds
        np.add(self._u_nom[np.newaxis, :, :], self._noise, out=self._u_samples)
        np.clip(self._u_samples[:, :, 0], c.v_min, c.v_max, out=self._u_samples[:, :, 0])
        np.clip(self._u_samples[:, :, 1], -c.omega_max, c.omega_max, out=self._u_samples[:, :, 1])

        # --- 3. Vectorized trajectory rollout (K, T+1, 3) ------------------
        # Initial state: robot at origin, heading 0 (robot frame)
        self._traj[:, 0, :] = 0.0

        for t in range(c.T):
            v_t = self._u_samples[:, t, 0]       # (K,)
            w_t = self._u_samples[:, t, 1]       # (K,)
            theta_t = self._traj[:, t, 2]         # (K,)

            self._traj[:, t + 1, 2] = theta_t + w_t * c.dt_sim
            self._traj[:, t + 1, 0] = self._traj[:, t, 0] + v_t * np.cos(theta_t) * c.dt_sim
            self._traj[:, t + 1, 1] = self._traj[:, t, 1] + v_t * np.sin(theta_t) * c.dt_sim

        # --- 4. Vectorized cost evaluation ---------------------------------
        self._costs[:] = 0.0

        # 4a. Obstacle cost: query costmap at all trajectory points
        centre = costmap.size // 2
        res = costmap.resolution_m

        # All trajectory points except the initial: (K, T)
        xs = self._traj[:, 1:, 0]   # forward
        ys = self._traj[:, 1:, 1]   # left

        rows = np.rint(centre - xs / res).astype(np.int32)
        cols = np.rint(centre - ys / res).astype(np.int32)

        # Clip to grid bounds (points outside the map are treated as free)
        np.clip(rows, 0, costmap.size - 1, out=rows)
        np.clip(cols, 0, costmap.size - 1, out=cols)

        # Look up grid values: (K, T)
        grid_vals = costmap.grid[rows, cols].astype(np.float64)

        # Lethal cells get a huge penalty; inflated cells get a moderate one
        lethal_mask = grid_vals >= Costmap.LETHAL
        inflated_mask = (grid_vals >= Costmap.INFLATED) & (~lethal_mask)

        obstacle_cost = np.where(lethal_mask, c.lethal_cost,
                                 np.where(inflated_mask, c.inflated_cost, 0.0))
        self._costs += c.w_obstacle * obstacle_cost.sum(axis=1)   # (K,)

        # 4b. Heading cost: squared deviation of terminal heading from desired
        # Convention: desired_heading > 0 → goal to the right
        # In the rollout (math frame), the desired direction is -desired_heading
        theta_final = self._traj[:, -1, 2]   # (K,)
        head_err = _wrap_array(theta_final + desired_heading)
        self._costs += c.w_heading * (head_err * head_err)   # (K,)

        # 4c. Speed cost: penalise deviation from cruise speed
        v_mean = self._u_samples[:, :, 0].mean(axis=1)   # (K,)
        speed_err = v_mean - nominal_speed
        self._costs += c.w_speed * (speed_err * speed_err)   # (K,)

        # 4d. Smoothness cost: total control effort
        effort = (self._u_samples[:, :, 0] ** 2 + self._u_samples[:, :, 1] ** 2).sum(axis=1)
        self._costs += c.w_smooth * effort   # (K,)

        # --- 5. Information-theoretic weighting ----------------------------
        # w_k = exp(-1/λ · S_k) / Σ exp(-1/λ · S_k)
        # Subtract min cost for numerical stability
        cost_min = self._costs.min()
        shifted = -(self._costs - cost_min) / c.lambda_weight
        # Clamp to prevent overflow in exp (exp(-500)≈0, harmless)
        np.clip(shifted, -500.0, 0.0, out=shifted)
        np.exp(shifted, out=self._weights)
        w_sum = self._weights.sum()
        if w_sum < 1e-30:
            # All trajectories equally bad → uniform weights
            self._weights[:] = 1.0 / c.K
        else:
            self._weights /= w_sum

        # --- 6. Weighted average → update nominal sequence -----------------
        # u_new = Σ_k w_k · u_samples[k]
        # einsum: (K,) × (K, T, 2) → (T, 2)
        self._u_nom[:] = np.einsum("k,ktc->tc", self._weights, self._u_samples)

        # Clamp the updated nominal sequence
        np.clip(self._u_nom[:, 0], c.v_min, c.v_max, out=self._u_nom[:, 0])
        np.clip(self._u_nom[:, 1], -c.omega_max, c.omega_max, out=self._u_nom[:, 1])

        # --- 7. Extract the first time-step command -------------------------
        v_cmd = float(self._u_nom[0, 0])
        omega_cmd = float(self._u_nom[0, 1])

        # --- 8. CBF safety filter -------------------------------------------
        v_safe, omega_safe, cbf_feasible = self._cbf.filter(v_cmd, omega_cmd, obs_list)

        # --- 9. Emergency check: lethal dead-ahead -------------------------
        emergency = self._lethal_ahead(costmap)
        if emergency:
            v_safe = 0.0

        # --- 10. Feasibility and sub-state classification -------------------
        if not cbf_feasible:
            return AvoidCommand(
                v=0.0, omega=0.0,
                sub_state=AvoidSubState.BLOCKED,
                feasible=False, score=0.0, timestamp=timestamp,
            )

        # Diagnostic score: inverse of the best cost (higher = better)
        best_cost = float(cost_min)
        best_score = 1.0 / (1.0 + best_cost) if best_cost >= 0 else 1.0

        # Check if the nominal path (no avoidance needed) is clear
        if not emergency:
            nominal_clear = self._check_nominal_clear(costmap, nominal_speed, desired_omega)
            if nominal_clear:
                return AvoidCommand(
                    v=_clamp(nominal_speed, c.v_min, c.v_max),
                    omega=desired_omega,
                    sub_state=AvoidSubState.CLEAR,
                    feasible=True, score=best_score, timestamp=timestamp,
                )

        # CAUTION vs MANEUVER based on how much the chosen omega deviates
        if abs(omega_safe - desired_omega) <= c.maneuver_omega_thresh:
            sub = AvoidSubState.CAUTION
        else:
            sub = AvoidSubState.MANEUVER

        return AvoidCommand(
            v=v_safe, omega=omega_safe,
            sub_state=sub, feasible=True,
            score=best_score, timestamp=timestamp,
        )

    # ------------------------------------------------------------------
    def _lethal_ahead(self, costmap: Costmap) -> bool:
        """Check if lethal cells are dead-ahead within hard_stop_dist."""
        step = costmap.resolution_m
        d = step
        while d <= self.cfg.hard_stop_dist_m:
            rc = costmap.world_to_cell(d, 0.0)
            if rc is not None and costmap.grid[rc[0], rc[1]] >= Costmap.LETHAL:
                return True
            d += step
        return False

    def _check_nominal_clear(
        self, costmap: Costmap, v: float, omega: float
    ) -> bool:
        """Roll out the nominal command and check if the path is clear."""
        c = self.cfg
        x = y = theta = 0.0
        for _ in range(c.T):
            theta += omega * c.dt_sim
            x += v * math.cos(theta) * c.dt_sim
            y += v * math.sin(theta) * c.dt_sim
            rc = costmap.world_to_cell(x, y)
            if rc is not None:
                if costmap.grid[rc[0], rc[1]] >= Costmap.LETHAL:
                    return False
        return True

    def reset(self) -> None:
        """Reset the warm-start state (e.g. after a mode switch)."""
        self._u_nom[:] = 0.0
        self._warmed = False


# ======================================================================
# Utility functions
# ======================================================================
def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _wrap_array(a: np.ndarray) -> np.ndarray:
    """Wrap angles to [-π, π] (vectorized)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi
