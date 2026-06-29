"""HSV colour-blob detection for Module 3.

For each target colour, threshold in HSV (red gets two ranges), clean up with
morphology, find contours, and emit blobs above a minimum area. Each blob gets
a class, bounding box, a bearing from the horizontal FOV, and -- only if the
ground-plane option is enabled -- a coarse range. Distance is normally left to
the LiDAR; the camera's job here is the *colour class*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from ugvc.core.types import ObstacleClass
from ugvc.perception.obstacle.config import DetectionConfig


@dataclass
class ColorBlob:
    obstacle_class: ObstacleClass
    cx: float           # image centroid x (px)
    cy: float           # image centroid y (px)
    w: int
    h: int
    area: float
    bearing_rad: float  # + = left of forward
    range_est: float    # metres, or nan if not estimated


def _ground_plane_range(cfg: DetectionConfig, y_bottom: float) -> float:
    """Very coarse pinhole ground-plane range from a blob's bottom row.
    Only meaningful if the obstacle touches the ground and the camera geometry
    is calibrated. Returns nan when disabled or geometrically invalid."""
    if not cfg.use_ground_plane:
        return math.nan
    # angle below the optical axis for the bottom pixel
    frac = (y_bottom / cfg.proc_height) - 0.5      # 0 = centre row, +0.5 = bottom
    depression = -cfg.camera_pitch_rad + frac * cfg.v_fov_rad
    if depression <= 1e-3:
        return math.nan
    return float(cfg.camera_height_m / math.tan(depression))


def detect_colors(frame_bgr: np.ndarray, cfg: DetectionConfig) -> List[ColorBlob]:
    img = cv2.resize(frame_bgr, (cfg.proc_width, cfg.proc_height), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_kernel, cfg.morph_kernel))

    blobs: List[ColorBlob] = []
    for obstacle_class, ranges in cfg.color_ranges.items():
        mask = np.zeros((cfg.proc_height, cfg.proc_width), dtype=np.uint8)
        for rng in ranges:
            lo = np.array([rng.h_lo, rng.s_lo, rng.v_lo], dtype=np.uint8)
            hi = np.array([rng.h_hi, rng.s_hi, rng.v_hi], dtype=np.uint8)
            mask |= cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < cfg.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cx, cy = x + w / 2.0, y + h / 2.0
            # bearing: image-right is the robot's right (negative/CW); centre = 0
            bearing = -((cx / cfg.proc_width) - 0.5) * cfg.h_fov_rad + cfg.camera_yaw_offset_rad
            blobs.append(ColorBlob(
                obstacle_class=obstacle_class,
                cx=cx, cy=cy, w=int(w), h=int(h), area=float(area),
                bearing_rad=float(bearing),
                range_est=_ground_plane_range(cfg, y + h),
            ))
    return blobs
