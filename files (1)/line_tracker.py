"""Per-line temporal tracker for Module 1.

One instance tracks one lane boundary (left or right). It:
  * rejects implausible fits (base jumps, impossibly tight curvature),
  * smooths accepted fits with an EMA on the polynomial coefficients,
  * counts consecutive misses and drops the line after `max_miss`,
  * exposes `detected`/`best_fit` so the detector can search around the prior
    fit (fast path) instead of running full sliding windows every frame.

This is the piece that turns a per-frame detector into a stable signal that
rides through brief dropouts (dashed lines, glare, occlusion).
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


class LineTracker:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.best_fit: Optional[np.ndarray] = None   # smoothed [a, b, c]
        self.base_x: Optional[float] = None          # x at the bottom row
        self.detected: bool = False
        self.miss_count: int = 0
        self.recent_fits: deque = deque(maxlen=10)

    def reset(self) -> None:
        self.best_fit = None
        self.base_x = None
        self.detected = False
        self.miss_count = 0
        self.recent_fits.clear()

    # -- internal checks ----------------------------------------------------
    def _plausible(self, fit: np.ndarray, base_x: float) -> bool:
        cfg = self.cfg
        # 1) base must not teleport between frames
        if self.base_x is not None and abs(base_x - self.base_x) > cfg.max_base_jump_px:
            return False
        # 2) curvature must be physically plausible (reject noise that fits a hairpin)
        a, b = float(fit[0]), float(fit[1])
        if abs(a) < 1e-6:
            return True  # essentially straight
        y = cfg.proc_height - 1
        radius_px = ((1.0 + (2.0 * a * y + b) ** 2) ** 1.5) / abs(2.0 * a)
        radius_m = radius_px * cfg.ym_per_pix
        return radius_m >= cfg.min_curv_radius_m

    # -- public API ---------------------------------------------------------
    def update(self, fit: np.ndarray, base_x: float) -> bool:
        """Try to accept a freshly computed fit. Returns True if accepted."""
        if not self._plausible(fit, base_x):
            self.mark_miss()
            return False
        if self.best_fit is None:
            self.best_fit = fit.astype(np.float64).copy()
        else:
            a = self.cfg.ema_alpha
            self.best_fit = a * fit + (1.0 - a) * self.best_fit
        self.base_x = float(base_x)
        self.detected = True
        self.miss_count = 0
        self.recent_fits.append(fit)
        return True

    def mark_miss(self) -> None:
        """Record a frame where no usable fit was found."""
        self.miss_count += 1
        if self.miss_count > self.cfg.max_miss:
            self.reset()
