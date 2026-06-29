"""Configuration for Module 3 (Obstacle Detection).

HSV ranges use OpenCV conventions: H in [0,179], S/V in [0,255]. Red wraps the
hue circle so it gets two ranges. All ranges and thresholds are venue-tunable;
defaults are reasonable starting points for saturated competition markers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

from ugvc.core.types import ObstacleClass


@dataclass
class HSVRange:
    h_lo: int
    h_hi: int
    s_lo: int
    s_hi: int
    v_lo: int
    v_hi: int


def _default_color_ranges() -> Dict[ObstacleClass, List[HSVRange]]:
    return {
        ObstacleClass.RED: [HSVRange(0, 10, 100, 255, 80, 255),
                            HSVRange(170, 179, 100, 255, 80, 255)],
        ObstacleClass.ORANGE: [HSVRange(11, 20, 120, 255, 90, 255)],
        ObstacleClass.YELLOW: [HSVRange(21, 35, 90, 255, 90, 255)],
        ObstacleClass.GREEN: [HSVRange(40, 85, 70, 255, 60, 255)],
        ObstacleClass.BLUE: [HSVRange(95, 130, 80, 255, 60, 255)],
    }


@dataclass
class DetectionConfig:
    # --- camera processing --------------------------------------------------
    proc_width: int = 320
    proc_height: int = 240
    min_area: int = 150                       # px; reject smaller colour blobs
    morph_kernel: int = 5
    color_ranges: Dict[ObstacleClass, List[HSVRange]] = field(default_factory=_default_color_ranges)

    # --- camera geometry (CALIBRATE) ---------------------------------------
    h_fov_rad: float = math.radians(62.0)     # horizontal field of view
    v_fov_rad: float = math.radians(48.0)
    camera_yaw_offset_rad: float = 0.0        # camera mount yaw vs robot forward
    # optional ground-plane distance (disabled by default; LiDAR provides range)
    use_ground_plane: bool = False
    camera_height_m: float = 0.20
    camera_pitch_rad: float = math.radians(-8.0)

    # --- LiDAR clustering ---------------------------------------------------
    cluster_eps_m: float = 0.15               # gap that splits two clusters
    min_cluster_points: int = 3

    # --- fusion -------------------------------------------------------------
    bearing_tol_rad: float = math.radians(8.0)  # colour blob <-> LiDAR cluster match window

    # --- tracking -----------------------------------------------------------
    assoc_dist_m: float = 0.5                  # nearest-neighbour gate
    max_age_s: float = 0.5                     # drop tracks unseen this long
    ema_pos_alpha: float = 0.5                 # position smoothing

    # --- costmap ------------------------------------------------------------
    costmap_resolution_m: float = 0.05
    costmap_range_m: float = 5.0               # half-extent (square map side = 2*range)
    obstacle_radius_m: float = 0.10            # lethal disc radius per obstacle/point
    robot_radius_m: float = 0.25
    safety_margin_m: float = 0.15              # extra inflation beyond robot radius
