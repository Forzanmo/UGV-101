"""Module 1 — Lane Detection.

Seven-stage deterministic classic-CV pipeline (see Phase-2 design):

    1. intake & preprocess   downscale, optional undistort
    2. white segmentation    HLS adaptive lightness + low saturation
    3. noise filtering        morphological open then close
    4. perspective warp       front view -> bird's-eye (precomputed homography)
    5. lane-pixel extraction  histogram base -> sliding windows, OR
                              search around the previous fit when tracking
    6. temporal tracking      per-line EMA smoothing + outlier rejection
    7. geometry               offset (m), heading (rad), confidence [0,1]

Tuned for the Raspberry Pi 4 at reduced resolution. No learned models, no
per-frame allocation beyond what OpenCV/NumPy require. All transforms that can
be precomputed (undistort maps, homography) are built once in __init__.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from ugvc.core.types import CalibrationData, LaneResult
from ugvc.perception.lane.config import LaneConfig
from ugvc.perception.lane.line_tracker import LineTracker


class LaneDetector:
    def __init__(
        self,
        cfg: Optional[LaneConfig] = None,
        calibration: Optional[CalibrationData] = None,
    ) -> None:
        self.cfg = cfg or LaneConfig()
        self.calib = calibration
        self.left = LineTracker(self.cfg)
        self.right = LineTracker(self.cfg)

        # Precompute the perspective transforms once (stage 4).
        w, h = self.cfg.proc_width, self.cfg.proc_height
        src = np.float32([(fx * w, fy * h) for fx, fy in self.cfg.persp_src_frac])
        dst = np.float32([(fx * w, fy * h) for fx, fy in self.cfg.persp_dst_frac])
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, src)

        # Precompute undistortion maps once, only if a calibration was provided.
        self._undistort_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if calibration is not None and calibration.camera_matrix is not None:
            map_x, map_y = cv2.initUndistortRectifyMap(
                calibration.camera_matrix,
                calibration.dist_coeffs,
                None,
                calibration.camera_matrix,
                (w, h),
                cv2.CV_32FC1,
            )
            self._undistort_maps = (map_x, map_y)

        # Last intermediate for debugging / visualisation (not part of the contract).
        self.debug_warped: Optional[np.ndarray] = None
        self.debug_mask: Optional[np.ndarray] = None

    # ======================================================================
    # Public entry point
    # ======================================================================
    def process(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> LaneResult:
        ts = time.monotonic() if timestamp is None else timestamp
        cfg = self.cfg

        # 1. intake & preprocess
        img = cv2.resize(frame_bgr, (cfg.proc_width, cfg.proc_height), interpolation=cv2.INTER_AREA)
        if self._undistort_maps is not None:
            img = cv2.remap(img, self._undistort_maps[0], self._undistort_maps[1], cv2.INTER_LINEAR)

        # 2. white segmentation
        mask = self._white_mask(img)
        roi_y = int(cfg.roi_top_frac * cfg.proc_height)
        mask[:roi_y, :] = 0

        # 3. noise filtering
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_kernel, cfg.morph_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        self.debug_mask = mask

        # 4. perspective warp to bird's-eye
        warped = cv2.warpPerspective(
            mask, self.M, (cfg.proc_width, cfg.proc_height), flags=cv2.INTER_NEAREST
        )
        self.debug_warped = warped

        # 5 + 6. extract + track each boundary
        nz_y, nz_x = warped.nonzero()
        nz_y = nz_y.astype(np.int32)
        nz_x = nz_x.astype(np.int32)
        left = self._fit_line(warped, nz_x, nz_y, self.left, side="left")
        right = self._fit_line(warped, nz_x, nz_y, self.right, side="right")

        # 7. geometry
        return self._geometry(left, right, ts)

    # ======================================================================
    # Stage 2 — white mask
    # ======================================================================
    def _white_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        hls = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HLS)
        L = hls[:, :, 1]
        S = hls[:, :, 2]
        if cfg.use_adaptive_l:
            roi_y = int(cfg.roi_top_frac * cfg.proc_height)
            l_roi = L[roi_y:, :]
            # brightest pixels in the road region are the painted lines; floor at l_thresh
            l_thr = max(cfg.l_thresh, int(np.percentile(l_roi, cfg.adaptive_l_percentile)))
        else:
            l_thr = cfg.l_thresh
        mask = ((L >= l_thr) & (S <= cfg.s_max)).astype(np.uint8) * 255
        return mask

    # ======================================================================
    # Stage 5/6 — per-line pixel extraction + tracking
    # ======================================================================
    def _fit_line(self, warped, nz_x, nz_y, tracker: LineTracker, side: str):
        """Return (fit, n_pixels, base_x, residual). `fit` may be the smoothed
        tracker fit, or None if the line is currently unavailable."""
        cfg = self.cfg
        h, w = warped.shape

        if tracker.detected and tracker.best_fit is not None:
            # fast path: search around the previous polynomial
            fitx = np.polyval(tracker.best_fit, nz_y)
            idx = np.where((nz_x > fitx - cfg.search_margin) & (nz_x < fitx + cfg.search_margin))[0]
        else:
            # cold path: histogram peak gives the lane base, then sliding windows
            histogram = warped[h // 2:, :].sum(axis=0)
            mid = w // 2
            if side == "left":
                base = int(np.argmax(histogram[:mid])) if histogram[:mid].max() > 0 else None
            else:
                base = int(np.argmax(histogram[mid:]) + mid) if histogram[mid:].max() > 0 else None
            if base is None:
                tracker.mark_miss()
                return (tracker.best_fit, 0, tracker.base_x, None)
            idx = self._sliding_window_idx(warped, nz_x, nz_y, base)

        lx = nz_x[idx]
        ly = nz_y[idx]
        if len(lx) < cfg.minpix:
            tracker.mark_miss()
            return (tracker.best_fit, int(len(lx)), tracker.base_x, None)

        fit = np.polyfit(ly, lx, 2)
        base_x = float(np.polyval(fit, h - 1))
        residual = float(np.sqrt(np.mean((lx - np.polyval(fit, ly)) ** 2)))
        accepted = tracker.update(fit, base_x)

        # Prefer the smoothed tracker fit; fall back to the raw fit if the
        # tracker rejected it but we have nothing better yet.
        if tracker.best_fit is not None:
            out_fit = tracker.best_fit
        else:
            out_fit = fit if accepted else None
        return (out_fit, int(len(lx)), base_x, residual)

    def _sliding_window_idx(self, warped, nz_x, nz_y, base: int) -> np.ndarray:
        cfg = self.cfg
        h = warped.shape[0]
        win_h = h // cfg.n_windows
        current = base
        collected = []
        for win in range(cfg.n_windows):
            y_lo = h - (win + 1) * win_h
            y_hi = h - win * win_h
            x_lo = current - cfg.window_margin
            x_hi = current + cfg.window_margin
            good = np.where(
                (nz_y >= y_lo) & (nz_y < y_hi) & (nz_x >= x_lo) & (nz_x < x_hi)
            )[0]
            collected.append(good)
            if len(good) > cfg.minpix:
                current = int(np.mean(nz_x[good]))
        if collected:
            return np.concatenate(collected)
        return np.empty(0, dtype=np.int64)

    # ======================================================================
    # Stage 7 — geometry: offset, heading, confidence
    # ======================================================================
    def _geometry(self, left, right, ts: float) -> LaneResult:
        cfg = self.cfg
        h, w = cfg.proc_height, cfg.proc_width
        y_eval = h - 1
        vehicle_x = cfg.vehicle_center_frac * w
        lane_w_px = cfg.lane_width_m / cfg.xm_per_pix

        left_fit, left_px, _, left_res = left
        right_fit, right_px, _, right_res = right
        have_left = left_fit is not None
        have_right = right_fit is not None

        if have_left and have_right:
            lx = np.polyval(left_fit, y_eval)
            rx = np.polyval(right_fit, y_eval)
            center_x = 0.5 * (lx + rx)
            dxdy = 0.5 * ((2 * left_fit[0] * y_eval + left_fit[1])
                          + (2 * right_fit[0] * y_eval + right_fit[1]))
        elif have_left:
            center_x = np.polyval(left_fit, y_eval) + 0.5 * lane_w_px
            dxdy = 2 * left_fit[0] * y_eval + left_fit[1]
        elif have_right:
            center_x = np.polyval(right_fit, y_eval) - 0.5 * lane_w_px
            dxdy = 2 * right_fit[0] * y_eval + right_fit[1]
        else:
            return LaneResult(0.0, 0.0, 0.0, False, ts)

        offset_m = float((center_x - vehicle_x) * cfg.xm_per_pix)
        # forward = up the image (-y); lateral shift per forward step is -dx/dy.
        heading_rad = float(np.arctan2(-dxdy * cfg.xm_per_pix, cfg.ym_per_pix))
        confidence = self._confidence(
            have_left, have_right, left_px, right_px, left_res, right_res
        )
        return LaneResult(offset_m, heading_rad, confidence, True, ts)

    def _confidence(self, have_left, have_right, left_px, right_px, left_res, right_res) -> float:
        cfg = self.cfg
        # structure: both boundaries is stronger evidence than one
        structure = (0.5 if have_left else 0.0) + (0.5 if have_right else 0.0)
        # pixel support
        total_px = (left_px or 0) + (right_px or 0)
        pixel_score = min(1.0, total_px / cfg.min_pixels_full)
        # fit tightness (lower residual is better), normalised by the search margin
        residuals = [r for r in (left_res, right_res) if r is not None]
        if residuals:
            res_score = max(0.0, 1.0 - (sum(residuals) / len(residuals)) / cfg.window_margin)
        else:
            res_score = 0.0
        conf = (cfg.w_pixels * pixel_score
                + cfg.w_residual * res_score
                + cfg.w_structure * structure)
        return float(np.clip(conf, 0.0, 1.0))
