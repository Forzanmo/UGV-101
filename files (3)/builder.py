"""Costmap builder for Modules 3/4.

Rasterises LiDAR points and obstacle discs into a robot-centric grid as LETHAL
cells, then inflates them by (robot_radius + safety_margin) to form the
INFLATED buffer. Everything else is FREE. The planner (Module 4) reads this:
it must never enter LETHAL and should avoid INFLATED.

Inflation is a single morphological dilation of the lethal mask -- cheap and
deterministic. Lethal takes precedence over inflated where they overlap.
"""

from __future__ import annotations

import cv2
import numpy as np

from ugvc.core.types import Costmap


class CostmapBuilder:
    def __init__(self, resolution_m: float, range_m: float,
                 obstacle_radius_m: float, inflation_radius_m: float) -> None:
        self.resolution_m = resolution_m
        self.range_m = range_m
        self.obstacle_radius_cells = max(1, int(round(obstacle_radius_m / resolution_m)))
        infl_cells = max(1, int(round(inflation_radius_m / resolution_m)))
        k = 2 * infl_cells + 1
        self._inflate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def build(self, lidar_points: np.ndarray, obstacles, stamp: float) -> Costmap:
        cm = Costmap.empty(self.resolution_m, self.range_m, stamp)
        lethal = np.zeros_like(cm.grid)

        # 1) raster raw LiDAR points (captures walls/borders, not just centroids)
        if lidar_points is not None and len(lidar_points) > 0:
            for x, y in lidar_points:
                rc = cm.world_to_cell(float(x), float(y))
                if rc is not None:
                    cv2.circle(lethal, (rc[1], rc[0]), self.obstacle_radius_cells, 255, -1)

        # 2) raster obstacle discs (captures vision-only obstacles that have a range)
        for ob in obstacles:
            if not np.isfinite(ob.range_m):
                continue  # no usable position -> reported in the list but not mapped
            rc = cm.world_to_cell(ob.pos_x, ob.pos_y)
            if rc is not None:
                radius = max(self.obstacle_radius_cells,
                             int(round(0.5 * ob.size_m / self.resolution_m)))
                cv2.circle(lethal, (rc[1], rc[0]), radius, 255, -1)

        # 3) inflate, then compose layers (lethal wins over inflated)
        inflated = cv2.dilate(lethal, self._inflate_kernel)
        cm.grid[inflated > 0] = Costmap.INFLATED
        cm.grid[lethal > 0] = Costmap.LETHAL
        return cm
