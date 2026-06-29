"""Safety Layer — Control Barrier Function (CBF) filter for the control pipeline.

Implements a mathematical safety filter `CbfSafetyFilter` that sits between the
MPPI planner output and the vehicle controller.  It solves a pointwise Quadratic
Program (QP) to guarantee that the UGV maintains a safe distance from every
detected pothole.

Key design choice — **Virtual Control Point C**:

    The standard unicycle model (dp/dt = v·[cos θ, sin θ]) has relative degree 2
    in the position output with respect to ω, which makes the CBF constraint
    independent of ω — the barrier can only modulate v, not steer.

    By evaluating the barrier at a virtual point C offset a distance L ahead of
    the wheel centre along the heading direction:

        p_C = p + L · [cos θ, sin θ]

    the Lie derivative ḣ becomes a function of BOTH v and ω:

        ḣ_i = aᵢ · v + bᵢ · ω

    where:
        aᵢ = 2 · [(Cx − ox)·cos θ + (Cy − oy)·sin θ]
        bᵢ = 2 · L · [(Cx − ox)·(−sin θ) + (Cy − oy)·cos θ]

    This ensures relative degree 1 and allows the QP to adjust BOTH speed and
    steering simultaneously, preserving the robot's ability to steer around
    obstacles rather than just slowing down.

QP formulation (solved at every control step):

    min_{u}  ½ ‖u − u_nom‖²
    s.t.     A_cbf · u  ≥  b_cbf       (N_obs constraints)
             u_min  ≤  u  ≤  u_max     (input box bounds)

    where u = [v, ω]ᵀ, u_nom = [v_nom, ω_nom]ᵀ

Solver:  A division-free primal active-set method in pure NumPy for ultra-fast,
dependency-free execution inside the 100 Hz control callback.  The 2-variable
structure is exploited: the QP never exceeds 2 active inequality constraints at
optimality (at most one per variable dimension), so the working set is tiny.

Obstacles:  Each pothole has radius 0.3 m.  The combined safety radius is
    R_safe = r_robot + r_pothole + safety_margin

References:
    [1] A. D. Ames et al., "Control Barrier Functions: Theory and Applications",
        ECC 2019.
    [2] P. Glotfelter et al., "Nonsmooth Barrier Functions with Applications to
        Multi-Robot Systems", IEEE CSL 2017.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from ugvc.core.types import Obstacle


# ======================================================================
# Configuration
# ======================================================================
@dataclass
class CbfConfig:
    """Configuration for the CbfSafetyFilter.

    Parameters
    ----------
    alpha : float
        Class-K function gain for the exponential CBF.  Larger → more
        aggressive (allows operating closer to the boundary).
    control_point_offset_m : float
        Distance L from wheel centre to virtual control point C (metres).
        Must be > 0 for relative-degree-1 barrier.  Typically ~ half the
        robot length (bumper to wheel axis).
    robot_radius : float
        Circular footprint radius of the robot (metres).
    pothole_radius : float
        Standard pothole radius (metres).  UGVC-9: 0.30 m.
    safety_margin : float
        Extra clearance beyond robot + pothole radii (metres).
    v_min, v_max : float
        Forward speed bounds (m/s).  v_min = 0 bans reverse.
    omega_max : float
        Maximum yaw rate magnitude (rad/s).
    min_obstacle_range : float
        Obstacles closer than this are ignored (sensor noise zone).
    max_obstacle_range : float
        Obstacles farther than this are ignored (too far to matter).
    """

    alpha: float = 1.0
    control_point_offset_m: float = 0.20   # L — bumper-to-axle on the UGVC
    robot_radius: float = 0.25
    pothole_radius: float = 0.30           # UGVC-9 competition: 60 cm diameter
    safety_margin: float = 0.10
    v_min: float = 0.0
    v_max: float = 2.78
    omega_max: float = 3.0
    min_obstacle_range: float = 0.15
    max_obstacle_range: float = 5.0


# ======================================================================
# CBF Safety Filter
# ======================================================================
class CbfSafetyFilter:
    """Mathematical safety filter using Control Barrier Functions.

    Evaluates states at a virtual control point C offset from the wheel
    centre by distance L along the heading direction.  This ensures
    relative degree 1, making the CBF constraint a function of both v and ω,
    and preserves the robot's steering capability.

    The QP is solved by a custom 2-variable active-set method implemented
    entirely in NumPy — no external solver dependency, suitable for the
    100 Hz control loop on a Raspberry Pi 4.

    Usage
    -----
    >>> filt = CbfSafetyFilter(CbfConfig())
    >>> v_safe, omega_safe, feasible = filt.filter(v_nom, omega_nom, obstacles)
    """

    def __init__(self, cfg: Optional[CbfConfig] = None) -> None:
        self.cfg = cfg or CbfConfig()

    # ------------------------------------------------------------------
    def filter(
        self,
        v_nom: float,
        omega_nom: float,
        obstacles: List[Obstacle],
    ) -> Tuple[float, float, bool]:
        """Filter the nominal command through the CBF-QP.

        The robot is at the origin in its own frame with heading θ = 0.
        Obstacle positions are given in the robot frame (x = forward,
        y = left).

        Parameters
        ----------
        v_nom : float
            Nominal forward speed from the planner (m/s).
        omega_nom : float
            Nominal yaw rate from the planner (rad/s).
        obstacles : list of Obstacle
            Detected obstacles in the ROBOT frame.

        Returns
        -------
        v_safe : float
            Safe forward speed (m/s).
        omega_safe : float
            Safe yaw rate (rad/s).
        feasible : bool
            True if the QP was feasible; False → emergency stop (0, 0).
        """
        cfg = self.cfg
        L = cfg.control_point_offset_m

        # --- Virtual control point C (robot frame: θ = 0) -------------------
        # p_C = origin + L · [cos(0), sin(0)] = (L, 0)
        Cx = L
        Cy = 0.0

        # cos(0)=1, sin(0)=0 — cached for the Lie derivative
        cos_th = 1.0
        sin_th = 0.0

        # --- Build CBF inequality constraints: A_cbf · u >= b_cbf -----------
        A_rows: List[Tuple[float, float]] = []   # each row: (a_v, a_omega)
        b_vals: List[float] = []                  # right-hand side

        for obs in obstacles:
            # Skip invalid / out-of-range obstacles
            if math.isnan(obs.pos_x) or math.isnan(obs.pos_y):
                continue
            dist_sq = obs.pos_x * obs.pos_x + obs.pos_y * obs.pos_y
            dist = math.sqrt(dist_sq)
            if dist < cfg.min_obstacle_range or dist > cfg.max_obstacle_range:
                continue

            ox, oy = obs.pos_x, obs.pos_y

            # Combined safety radius (pothole_radius used for the obstacle
            # half-size; obs.size_m may differ, so we take the maximum)
            r_obs = max(obs.size_m * 0.5, cfg.pothole_radius)
            r_safe = cfg.robot_radius + r_obs + cfg.safety_margin
            r_safe_sq = r_safe * r_safe

            # Barrier value at C:  h_i = ‖p_C − p_obs‖² − R_safe²
            dx = Cx - ox
            dy = Cy - oy
            dist_C_sq = dx * dx + dy * dy
            h_i = dist_C_sq - r_safe_sq

            # Lie derivative coefficients (relative to control point C):
            #   dp_C/dt = v · [cosθ, sinθ] + ω · L · [−sinθ, cosθ]
            #
            #   ḣ_i = 2·(p_C − p_obs)ᵀ · dp_C/dt
            #        = 2·[dx, dy] · [v·cosθ + ω·L·(−sinθ),
            #                        v·sinθ + ω·L·cosθ     ]
            #        = 2·(dx·cosθ + dy·sinθ)·v + 2·L·(−dx·sinθ + dy·cosθ)·ω
            a_v = 2.0 * (dx * cos_th + dy * sin_th)
            a_w = 2.0 * L * (-dx * sin_th + dy * cos_th)

            # CBF constraint: ḣ_i + α·h_i ≥ 0
            #   a_v·v + a_w·ω ≥ −α·h_i
            A_rows.append((a_v, a_w))
            b_vals.append(-cfg.alpha * h_i)

        # --- No active constraints → just clamp ----------------------------
        if not A_rows:
            v_safe = _clamp(v_nom, cfg.v_min, cfg.v_max)
            omega_safe = _clamp(omega_nom, -cfg.omega_max, cfg.omega_max)
            return v_safe, omega_safe, True

        # --- Solve the 2-variable QP ----------------------------------------
        #   min  ½‖u − u_nom‖²
        #   s.t. A_cbf · u ≥ b_cbf
        #        u_min ≤ u ≤ u_max
        n_ineq = len(A_rows)
        A_cbf = np.array(A_rows, dtype=np.float64)      # (m, 2)
        b_cbf = np.array(b_vals, dtype=np.float64)       # (m,)
        u_nom = np.array([v_nom, omega_nom], dtype=np.float64)
        u_min = np.array([cfg.v_min, -cfg.omega_max], dtype=np.float64)
        u_max = np.array([cfg.v_max, cfg.omega_max], dtype=np.float64)

        u_opt, feasible = _solve_qp_2d(A_cbf, b_cbf, u_nom, u_min, u_max)

        if not feasible:
            return 0.0, 0.0, False

        v_safe = float(u_opt[0])
        omega_safe = float(u_opt[1])
        return v_safe, omega_safe, True

    # ------------------------------------------------------------------
    def evaluate_barrier(
        self,
        obstacles: List[Obstacle],
    ) -> List[float]:
        """Compute the barrier function h_i for each obstacle (diagnostic).

        Evaluates at the virtual control point C.  h_i > 0 means safe;
        h_i ≤ 0 means the constraint is violated.
        """
        cfg = self.cfg
        L = cfg.control_point_offset_m
        Cx, Cy = L, 0.0
        values: List[float] = []
        for obs in obstacles:
            if math.isnan(obs.pos_x) or math.isnan(obs.pos_y):
                continue
            r_obs = max(obs.size_m * 0.5, cfg.pothole_radius)
            r_safe = cfg.robot_radius + r_obs + cfg.safety_margin
            dx = Cx - obs.pos_x
            dy = Cy - obs.pos_y
            values.append(dx * dx + dy * dy - r_safe * r_safe)
        return values


# ======================================================================
# Pure NumPy 2-variable QP solver (active-set method)
# ======================================================================
def _solve_qp_2d(
    A: np.ndarray,         # (m, 2) inequality constraint matrix
    b: np.ndarray,         # (m,)   right-hand side: A·u ≥ b
    u_nom: np.ndarray,     # (2,)   nominal control (unconstrained optimum)
    u_min: np.ndarray,     # (2,)   lower bounds
    u_max: np.ndarray,     # (2,)   upper bounds
    max_iter: int = 50,
) -> Tuple[np.ndarray, bool]:
    """Solve a 2-variable box-constrained QP with linear inequality constraints.

    Problem:
        min  ½ ‖u − u_nom‖²
        s.t. A · u ≥ b            (m inequality constraints)
             u_min ≤ u ≤ u_max    (box bounds)

    This is a primal active-set method specialised for n = 2 variables.
    The Hessian is the identity matrix (H = I₂), so all linear algebra
    reduces to 2×2 operations that are done inline without LAPACK.

    The box constraints are converted to inequality form (adding 4 rows to A)
    and handled uniformly.  At most 2 constraints can be active at the
    optimum (one per dimension), keeping the working set tiny.

    Returns
    -------
    u_opt : ndarray (2,)
        Optimal control vector.
    feasible : bool
        True if the QP is feasible.
    """
    m = A.shape[0]

    # --- Convert box constraints to A_box · u ≥ b_box ----------------------
    #   u >= u_min  →  +I · u >= u_min       (rows 0..1)
    #   u <= u_max  →  -I · u >= -u_max      (rows 2..3)
    n_total = m + 4
    A_all = np.empty((n_total, 2), dtype=np.float64)
    b_all = np.empty(n_total, dtype=np.float64)

    A_all[:m] = A
    b_all[:m] = b

    # u >= u_min
    A_all[m]     = [1.0, 0.0]
    b_all[m]     = u_min[0]
    A_all[m + 1] = [0.0, 1.0]
    b_all[m + 1] = u_min[1]

    # u <= u_max  ⟺  -u >= -u_max
    A_all[m + 2] = [-1.0, 0.0]
    b_all[m + 2] = -u_max[0]
    A_all[m + 3] = [0.0, -1.0]
    b_all[m + 3] = -u_max[1]

    # --- Start at box-clamped nominal (always box-feasible) ----------------
    u = np.clip(u_nom, u_min, u_max)

    # Identify initially violated inequality constraints
    active_set: List[int] = []
    slack = A_all @ u - b_all    # (n_total,)

    # If clamped nominal is fully feasible, we may be done or nearly done
    for i in range(n_total):
        if slack[i] < -1e-12:
            active_set.append(i)

    # If no constraint is violated and u == u_nom (projected), return
    if not active_set and np.allclose(u, u_nom, atol=1e-12):
        return u, True

    # --- Active-set iterations ---------------------------------------------
    for _ in range(max_iter):
        # Check feasibility of current point
        slack = A_all @ u - b_all

        # Find the most violated constraint (if any)
        most_violated_idx = -1
        most_violated_val = -1e-12
        for i in range(n_total):
            if i not in active_set and slack[i] < most_violated_val:
                most_violated_val = slack[i]
                most_violated_idx = i

        if most_violated_idx >= 0:
            active_set.append(most_violated_idx)

        # Build the KKT system for the current working set
        # With H = I, the constrained optimum satisfies:
        #   u* = u_nom + Aₐᵀ · λ
        #   Aₐ · u* = bₐ         (active constraints are equalities)
        # ⟹ Aₐ · (u_nom + Aₐᵀ · λ) = bₐ
        # ⟹ (Aₐ · Aₐᵀ) · λ = bₐ − Aₐ · u_nom
        # ⟹ λ = (Aₐ · Aₐᵀ)⁻¹ · (bₐ − Aₐ · u_nom)

        k = len(active_set)

        if k == 0:
            # No active constraints → unconstrained optimum (clamped to box)
            u_candidate = np.clip(u_nom, u_min, u_max)
            # Check all original constraints
            if np.all(A_all @ u_candidate >= b_all - 1e-12):
                return u_candidate, True
            u = u_candidate
            continue

        A_a = A_all[active_set]   # (k, 2)
        b_a = b_all[active_set]   # (k,)

        if k == 1:
            # 1 active constraint: Aₐ is (1, 2)
            a_row = A_a[0]
            ata = a_row @ a_row  # scalar
            if abs(ata) < 1e-15:
                # Degenerate constraint row — skip
                active_set.pop()
                continue
            lam = (b_a[0] - a_row @ u_nom) / ata
            u_star = u_nom + a_row * lam

            # Check multiplier sign: for A·u ≥ b, dual should be ≥ 0
            if lam < -1e-12:
                # Constraint should not be active → remove it
                active_set.pop()
                u = np.clip(u_nom, u_min, u_max)
                continue

            u = np.clip(u_star, u_min - 1e-9, u_max + 1e-9)

        elif k == 2:
            # 2 active constraints: Aₐ is (2, 2) — solve directly
            # G = Aₐ · Aₐᵀ  (2×2 symmetric)
            G = A_a @ A_a.T
            rhs = b_a - A_a @ u_nom

            det = G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0]
            if abs(det) < 1e-15:
                # Singular (parallel constraints) — drop the second one
                active_set.pop()
                continue

            # Cramer's rule for 2×2
            lam0 = (G[1, 1] * rhs[0] - G[0, 1] * rhs[1]) / det
            lam1 = (G[0, 0] * rhs[1] - G[1, 0] * rhs[0]) / det

            # Check multiplier signs
            if lam0 < -1e-12 and lam1 < -1e-12:
                # Both should be dropped — go unconstrained
                active_set.clear()
                u = np.clip(u_nom, u_min, u_max)
                continue
            elif lam0 < -1e-12:
                # Drop constraint 0
                active_set.pop(0)
                continue
            elif lam1 < -1e-12:
                # Drop constraint 1
                active_set.pop()
                continue

            lam = np.array([lam0, lam1])
            u_star = u_nom + A_a.T @ lam
            u = np.clip(u_star, u_min - 1e-9, u_max + 1e-9)

        else:
            # k > 2 in 2D: over-determined → use least-norm solution
            # Solve the least-squares problem: min ‖u − u_nom‖ s.t. Aₐ·u = bₐ
            # Using the pseudo-inverse
            try:
                u_star, _, _, _ = np.linalg.lstsq(A_a, b_a, rcond=None)
            except np.linalg.LinAlgError:
                return np.array([0.0, 0.0]), False

            # Check feasibility: the lstsq solution may not satisfy all eqs
            residual = A_a @ u_star - b_a
            if np.any(np.abs(residual) > 0.01):
                # Infeasible — too many conflicting constraints
                return np.array([0.0, 0.0]), False
            u = np.clip(u_star, u_min - 1e-9, u_max + 1e-9)

            # Drop the constraint with the most negative multiplier
            # Approximate multipliers via the normal equations
            try:
                G = A_a @ A_a.T
                rhs = b_a - A_a @ u_nom
                lam = np.linalg.solve(G, rhs)
            except np.linalg.LinAlgError:
                active_set.pop()
                continue
            worst = int(np.argmin(lam))
            if lam[worst] < -1e-12:
                active_set.pop(worst)
                continue

        # Check if current u is feasible for ALL constraints
        slack = A_all @ u - b_all
        if np.all(slack >= -1e-9):
            # All constraints satisfied → check if any active constraint
            # with negative multiplier should be dropped (already handled above)
            return u, True

    # If we exhausted iterations, check feasibility one more time
    slack = A_all @ u - b_all
    if np.all(slack >= -1e-6):
        return u, True

    # Infeasible
    return np.array([0.0, 0.0]), False


# ======================================================================
# Utility
# ======================================================================
def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x
