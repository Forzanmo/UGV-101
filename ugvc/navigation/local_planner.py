"""Module 4 — Obstacle Avoidance (DWA local planner).

Plans in the robot frame on the robot-centric costmap (robot at origin, heading
0). Each cycle:

    1. clearance field   distance transform of the lethal layer (metres)
    2. threat assessment roll out the nominal command; if it stays clear -> CLEAR
    3. DWA               sample reachable (v, omega), roll out, discard any that
                         hit lethal, score the rest (clearance + heading + speed
                         + smoothness), pick the best
    4. emergency         lethal very close dead-ahead -> force v = 0
    5. sub-state          CLEAR / CAUTION / MANEUVER / BLOCKED

Output: AvoidCommand (v, omega, sub_state, feasible). The Mission Manager treats
sub_state != CLEAR as "avoidance is taking over".
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np

from ugvc.core.types import AvoidCommand, AvoidSubState, Costmap
from ugvc.navigation.config import AvoidanceConfig

LARGE_CLEARANCE = 1e3


class DWAPlanner:
    def __init__(self, cfg: Optional[AvoidanceConfig] = None) -> None:
        self.cfg = cfg or AvoidanceConfig()
        self._n_steps = max(1, int(round(self.cfg.horizon_s / self.cfg.dt_sim)))

    # ======================================================================
    def plan(self, costmap: Costmap, desired_heading: float, nominal_speed: float,
             cur_v: float, cur_omega: float, timestamp: float = 0.0) -> AvoidCommand:
        cfg = self.cfg
        clearance = self._clearance_field(costmap)

        # convention: + heading error = goal to the RIGHT -> steer right (omega < 0)
        desired_omega = _clamp(-cfg.k_heading * desired_heading, -cfg.omega_max, cfg.omega_max)

        # dynamic window (reachable set this control period)
        dv = cfg.accel_v * cfg.cmd_period_s
        dw = cfg.accel_omega * cfg.cmd_period_s
        v_lo, v_hi = max(cfg.v_min, cur_v - dv), min(cfg.v_max, cur_v + dv)
        w_lo, w_hi = max(-cfg.omega_max, cur_omega - dw), min(cfg.omega_max, cur_omega + dw)

        emergency = self._lethal_ahead(costmap, clearance)

        # --- threat assessment: is the nominal path clear? ----------------
        if not emergency:
            v_nom = _clamp(nominal_speed, v_lo, v_hi)
            min_clear, hit = self._evaluate(costmap, clearance, v_nom, desired_omega)
            if not hit and min_clear >= cfg.caution_clearance_m:
                return AvoidCommand(v_nom, desired_omega, AvoidSubState.CLEAR,
                                    feasible=True, score=1.0, timestamp=timestamp)

        # --- DWA search ----------------------------------------------------
        best_v, best_w, best_score, best_clear = 0.0, 0.0, -1.0, 0.0
        for v_c in np.linspace(v_lo, v_hi, cfg.n_samples_v):
            for w_c in np.linspace(w_lo, w_hi, cfg.n_samples_omega):
                min_clear, hit = self._evaluate(costmap, clearance, float(v_c), float(w_c))
                if hit:
                    continue
                score = self._score(float(v_c), float(w_c), min_clear,
                                    desired_omega, desired_heading, cur_v, cur_omega)
                if score > best_score:
                    best_v, best_w, best_score, best_clear = float(v_c), float(w_c), score, min_clear

        if best_score < 0.0:
            # nothing feasible: stop and tell the Mission Manager
            return AvoidCommand(0.0, 0.0, AvoidSubState.BLOCKED,
                                feasible=False, score=0.0, timestamp=timestamp)

        # emergency: lethal dead-ahead -> kill forward speed, keep the chosen turn
        if emergency:
            best_v = 0.0

        # sub-state from how far the chosen turn departs from the nominal one
        if abs(best_w - desired_omega) <= cfg.maneuver_omega_thresh:
            sub = AvoidSubState.CAUTION
        else:
            sub = AvoidSubState.MANEUVER
        return AvoidCommand(best_v, best_w, sub, feasible=True,
                            score=best_score, timestamp=timestamp)

    # ======================================================================
    # internals
    # ======================================================================
    def _clearance_field(self, costmap: Costmap) -> Optional[np.ndarray]:
        lethal = (costmap.grid == Costmap.LETHAL)
        if not lethal.any():
            return None  # nothing lethal -> clearance is effectively infinite
        binary = np.where(lethal, 0, 255).astype(np.uint8)
        dist_cells = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
        return dist_cells * costmap.resolution_m

    def _clearance_at(self, costmap: Costmap, clearance: Optional[np.ndarray],
                      x: float, y: float) -> Tuple[float, bool]:
        rc = costmap.world_to_cell(x, y)
        if rc is None:
            return LARGE_CLEARANCE, False           # beyond the map -> assume clear
        if clearance is None:
            return LARGE_CLEARANCE, False
        val = float(clearance[rc[0], rc[1]])
        return val, (val <= 1e-6)                    # zero distance == lethal cell

    def _evaluate(self, costmap, clearance, v: float, omega: float) -> Tuple[float, bool]:
        """Roll out (v, omega) from the origin; return (min clearance, hit_lethal)."""
        x = y = theta = 0.0
        dt = self.cfg.dt_sim
        min_clear = LARGE_CLEARANCE
        for _ in range(self._n_steps):
            theta += omega * dt
            x += v * math.cos(theta) * dt
            y += v * math.sin(theta) * dt
            c, hit = self._clearance_at(costmap, clearance, x, y)
            if hit:
                return 0.0, True
            min_clear = min(min_clear, c)
        return min_clear, False

    def _lethal_ahead(self, costmap, clearance) -> bool:
        """True if a lethal cell sits within hard_stop_dist on the forward axis."""
        if clearance is None:
            return False
        step = costmap.resolution_m
        d = step
        while d <= self.cfg.hard_stop_dist_m:
            _, hit = self._clearance_at(costmap, clearance, d, 0.0)
            if hit:
                return True
            d += step
        return False

    def _score(self, v, omega, min_clear, desired_omega, desired_heading, cur_v, cur_omega) -> float:
        cfg = self.cfg
        clear_s = min(min_clear, cfg.clearance_cap_m) / cfg.clearance_cap_m
        # heading: rolled-out final heading (CCW math frame) vs the desired
        # direction, which under the "+ = right" convention is -desired_heading
        theta_end = omega * cfg.horizon_s
        head_err = abs(_wrap(theta_end + desired_heading))
        head_s = 1.0 - head_err / math.pi
        # speed: prefer progress
        speed_s = (v - cfg.v_min) / (cfg.v_max - cfg.v_min) if cfg.v_max > cfg.v_min else 0.0
        # smoothness: penalise change from the current command
        v_range = max(1e-6, cfg.v_max - cfg.v_min)
        w_range = max(1e-6, 2 * cfg.omega_max)
        smooth_s = 1.0 - 0.5 * (abs(v - cur_v) / v_range + abs(omega - cur_omega) / w_range)
        return (cfg.w_clearance * clear_s + cfg.w_heading * head_s
                + cfg.w_speed * speed_s + cfg.w_smooth * smooth_s)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
