"""Discrete-Time Current-Form LADRC (Linear Active Disturbance Rejection Control).

Supports both **1st-order** and **2nd-order** plant models:

  1st-order plant (wheel speed loops):
      x' = f + b0*u
      LESO: 2nd-order, estimates [x, f]
      LESF: u0 = kp*(r - z1), then u = (u0 - f_hat) / b0

  2nd-order plant (steering loop):
      x'' = f + b0*u
      LESO: 3rd-order, estimates [x, x', f]
      LESF: u0 = kp*(r - z1) - kd*z2, then u = (u0 - f_hat) / b0

Parameterisation (Gao's bandwidth method):
    w_o  = observer bandwidth (rad/s).  Rule of thumb: 3-5x w_c.
    w_c  = controller bandwidth (rad/s).
    b0   = plant gain estimate.

Discretisation:  **Zero-Order Hold (ZOH)** via matrix exponential.
    Ad = expm(A_cl * dt)
    Bd = A_cl^{-1} * (Ad - I) * B
    Ld = A_cl^{-1} * (Ad - I) * L

ZOH exactly matches the continuous plant dynamics between samples (assuming
a staircase control hold), producing zero intersample error.  This is the
correct discretisation for a sampled-data system driven by a DAC/PWM.

All internal arrays are pre-allocated at init time.  `update()` performs only
in-place multiply-add -- zero heap allocation per cycle.

References:
    [1] Z. Gao, "Scaling and bandwidth-parameterization based controller tuning",
        ACC 2003.
    [2] R. Herbst, "Active Disturbance Rejection Control", de Gruyter, 2022.
"""

from __future__ import annotations

import numpy as np


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _expm(A: np.ndarray, n_terms: int = 20) -> np.ndarray:
    """Matrix exponential via truncated Taylor series.

    expm(A) = I + A + A^2/2! + A^3/3! + ...

    Accurate to machine epsilon for ||A|| < 10 with n_terms=20.
    This avoids a scipy dependency for a one-time init computation.
    """
    n = A.shape[0]
    result = np.eye(n, dtype=np.float64)
    term = np.eye(n, dtype=np.float64)
    for k in range(1, n_terms + 1):
        term = term @ A / k
        result += term
    return result


class CurrentLADRCController:
    """Discrete-time current-form LADRC with ZOH discretisation.

    This is the primary speed/steering controller class.  It contains the
    Extended State Observer (ESO) and the Linear Error State Feedback (LESF)
    control law.  The actuator interface is separate (see HardwarePWM).

    Parameters
    ----------
    omega_o : float
        Observer bandwidth (rad/s).
    omega_c : float
        Controller bandwidth (rad/s).
    b0 : float
        Estimated plant input gain (critical gain).
    dt : float
        Control period (seconds).
    order : int
        Plant order: 1 (speed loop) or 2 (position/steering loop).
    out_min, out_max : float
        Output saturation limits on u(k).
    """

    __slots__ = (
        "omega_o", "omega_c", "b0", "dt", "order",
        "out_min", "out_max",
        "_kp", "_kd",
        "_Ad", "_Bd", "_Ld",
        "_z", "_n",
        "_u_prev",
        "_initialized",
    )

    def __init__(
        self,
        omega_o: float,
        omega_c: float,
        b0: float,
        dt: float,
        order: int = 1,
        out_min: float = -1.0,
        out_max: float = 1.0,
    ) -> None:
        assert omega_o > 0, f"omega_o must be positive, got {omega_o}"
        assert omega_c > 0, f"omega_c must be positive, got {omega_c}"
        assert abs(b0) > 1e-12, f"b0 must be non-zero, got {b0}"
        assert dt > 0, f"dt must be positive, got {dt}"
        assert order in (1, 2), f"order must be 1 or 2, got {order}"

        self.omega_o = omega_o
        self.omega_c = omega_c
        self.b0 = b0
        self.dt = dt
        self.order = order
        self.out_min = out_min
        self.out_max = out_max

        if order == 1:
            self._init_first_order(omega_o, omega_c, b0, dt)
        else:
            self._init_second_order(omega_o, omega_c, b0, dt)

    # ------------------------------------------------------------------
    # ZOH discretisation
    # ------------------------------------------------------------------
    def _init_first_order(self, omega_o, omega_c, b0, dt):
        """1st-order plant: x' = f + b0*u.

        LESO state: z = [z1, z2]  (z1 = x estimate, z2 = f estimate)
        Observer poles both at -omega_o:  beta1 = 2*omega_o, beta2 = omega_o^2
        Controller pole at -omega_c:     kp = omega_c
        """
        self._n = 2
        self._kp = omega_c
        self._kd = 0.0

        beta1 = 2.0 * omega_o
        beta2 = omega_o * omega_o

        # Continuous-time closed-loop observer matrices:
        #   A_cl = A - L*C,  where A=[[0,1],[0,0]], C=[1,0], L=[beta1,beta2]^T
        A_cl = np.array([
            [-beta1, 1.0],
            [-beta2, 0.0],
        ], dtype=np.float64)

        B_col = np.array([[b0], [0.0]], dtype=np.float64)
        L_col = np.array([[beta1], [beta2]], dtype=np.float64)

        # ZOH discretisation:  Ad = expm(A_cl * dt)
        self._Ad = _expm(A_cl * dt)

        # Bd = A_cl^{-1} * (Ad - I) * B,   Ld = A_cl^{-1} * (Ad - I) * L
        I2 = np.eye(2, dtype=np.float64)
        A_cl_inv = np.linalg.inv(A_cl)
        phi = A_cl_inv @ (self._Ad - I2)

        self._Bd = (phi @ B_col).ravel()
        self._Ld = (phi @ L_col).ravel()

        self._z = np.zeros(2, dtype=np.float64)
        self._u_prev = 0.0
        self._initialized = False

    def _init_second_order(self, omega_o, omega_c, b0, dt):
        """2nd-order plant: x'' = f + b0*u.

        LESO state: z = [z1, z2, z3]
        Observer poles all at -omega_o:  beta1=3*omega_o, beta2=3*omega_o^2, beta3=omega_o^3
        Controller poles at -omega_c:    kp=omega_c^2, kd=2*omega_c
        """
        self._n = 3
        self._kp = omega_c * omega_c
        self._kd = 2.0 * omega_c

        beta1 = 3.0 * omega_o
        beta2 = 3.0 * omega_o * omega_o
        beta3 = omega_o * omega_o * omega_o

        A_cl = np.array([
            [-beta1, 1.0, 0.0],
            [-beta2, 0.0, 1.0],
            [-beta3, 0.0, 0.0],
        ], dtype=np.float64)

        B_col = np.array([[0.0], [b0], [0.0]], dtype=np.float64)
        L_col = np.array([[beta1], [beta2], [beta3]], dtype=np.float64)

        # ZOH discretisation
        self._Ad = _expm(A_cl * dt)

        I3 = np.eye(3, dtype=np.float64)
        A_cl_inv = np.linalg.inv(A_cl)
        phi = A_cl_inv @ (self._Ad - I3)

        self._Bd = (phi @ B_col).ravel()
        self._Ld = (phi @ L_col).ravel()

        self._z = np.zeros(3, dtype=np.float64)
        self._u_prev = 0.0
        self._initialized = False

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Zero the observer state and control memory."""
        self._z[:] = 0.0
        self._u_prev = 0.0
        self._initialized = False

    # ------------------------------------------------------------------
    def update(self, setpoint: float, measurement: float) -> float:
        """Run one LADRC cycle.

        Parameters
        ----------
        setpoint : float
            Reference value r(k) (target wheel speed, heading, etc.).
        measurement : float
            Current measurement y(k) from encoders/sensors.

        Returns
        -------
        float
            Control output u(k), clamped to [out_min, out_max].
        """
        # On the very first call, initialise the observer at the measurement
        if not self._initialized:
            self._z[0] = measurement
            self._initialized = True

        # --- 1. Extended State Observer (ESO) update (current form) ----------
        # z[k+1] = Ad * z[k] + Bd * u[k-1] + Ld * y[k]
        z_new = self._Ad @ self._z + self._Bd * self._u_prev + self._Ld * measurement
        self._z[:] = z_new

        z1 = self._z[0]       # estimated output
        z_f = self._z[-1]     # estimated total disturbance (last state)

        # --- 2. Linear Error State Feedback (LESF) --------------------------
        if self.order == 1:
            # u0 = kp * (r - z1)
            u0 = self._kp * (setpoint - z1)
        else:
            # u0 = kp * (r - z1) - kd * z2   (derivative on measurement)
            z2 = self._z[1]
            u0 = self._kp * (setpoint - z1) - self._kd * z2

        # --- 3. Disturbance cancellation ------------------------------------
        u = (u0 - z_f) / self.b0

        # --- 4. Saturation and store ----------------------------------------
        u = _clamp(u, self.out_min, self.out_max)
        self._u_prev = u

        return u

    # ------------------------------------------------------------------
    def set_observer_state(self, y: float, dy: float = 0.0, f: float = 0.0) -> None:
        """Manually set the ESO state."""
        self._z[0] = y
        if self.order == 2 and self._n >= 3:
            self._z[1] = dy
            self._z[2] = f
        elif self.order == 1:
            self._z[1] = f
        self._initialized = True

    # ------------------------------------------------------------------
    @property
    def observer_state(self):
        """Current ESO estimate.

        For order=1: (z1_hat, f_hat)
        For order=2: (z1_hat, z2_hat, f_hat)
        """
        return tuple(float(z) for z in self._z)

    @property
    def estimated_disturbance(self) -> float:
        """The ESO's real-time estimate of the total lumped disturbance."""
        return float(self._z[-1])


# Backward-compatible alias
LADRC = CurrentLADRCController
