"""LiDAR scan clustering for Module 3.

Converts a 2D scan to robot-frame points, drops invalid returns, and segments
the (angle-ordered) points into clusters by Euclidean gap. Each cluster is a
candidate obstacle with a centroid, range, bearing, and width. O(n) over the
scan. This is what gives obstacles a *reliable* distance (vs. the camera).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from ugvc.core.types import LaserScan


@dataclass
class LidarCluster:
    cx: float          # centroid, robot frame (forward)
    cy: float          # centroid, robot frame (left)
    range_m: float
    bearing_rad: float
    width_m: float
    n_points: int
    points: np.ndarray  # (k, 2) member points, for the costmap raster


def scan_to_points(scan: LaserScan) -> np.ndarray:
    """Return valid scan points as an (n, 2) array of (x, y), angle-ordered."""
    r = np.asarray(scan.ranges, dtype=np.float64)
    n = r.shape[0]
    angles = scan.angle_min + np.arange(n) * scan.angle_increment
    valid = np.isfinite(r) & (r > scan.range_min) & (r < scan.range_max)
    r = r[valid]
    a = angles[valid]
    x = r * np.cos(a)
    y = r * np.sin(a)
    return np.stack([x, y], axis=1)


def cluster_scan(scan: LaserScan, eps_m: float, min_points: int) -> List[LidarCluster]:
    pts = scan_to_points(scan)
    if pts.shape[0] == 0:
        return []

    # split where the gap between consecutive (angle-ordered) points exceeds eps
    deltas = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    split_idx = np.where(deltas > eps_m)[0] + 1
    groups = np.split(np.arange(pts.shape[0]), split_idx)

    clusters: List[LidarCluster] = []
    for g in groups:
        if g.shape[0] < min_points:
            continue
        member = pts[g]
        cx, cy = float(member[:, 0].mean()), float(member[:, 1].mean())
        rng = float(np.hypot(cx, cy))
        bearing = float(np.arctan2(cy, cx))
        # width = max extent across the member points
        span = member.max(axis=0) - member.min(axis=0)
        width = float(np.hypot(span[0], span[1]))
        clusters.append(LidarCluster(cx, cy, rng, bearing, width, int(g.shape[0]), member))
    return clusters
