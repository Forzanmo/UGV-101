"""Unit tests for Module 3 (Obstacle Detection). No hardware.

Synthesises 2D LiDAR scans and colour images with known geometry and checks
clustering, colour classification, fusion, the costmap layers, and tracking.

Run:  python -m pytest tests/unit/test_obstacle_detection.py -v
  or: python tests/unit/test_obstacle_detection.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from ugvc.core.types import Costmap, LaserScan, ObstacleClass
from ugvc.perception.obstacle import DetectionConfig, ObstacleDetector
from ugvc.perception.obstacle.color_detector import detect_colors
from ugvc.perception.obstacle.lidar_cluster import cluster_scan


N = 360
INC = 2 * math.pi / N


def make_scan(objs, stamp=0.0):
    """objs: list of (bearing_rad, dist_m, half_width_deg)."""
    ranges = np.full(N, np.inf)
    for bearing, dist, half_deg in objs:
        for j in range(N):
            ang = -math.pi + j * INC
            if abs((ang - bearing + math.pi) % (2 * math.pi) - math.pi) <= math.radians(half_deg):
                ranges[j] = dist
    return LaserScan(angle_min=-math.pi, angle_increment=INC, ranges=ranges,
                     range_min=0.05, range_max=12.0, stamp=stamp)


def make_image(blobs, w=320, h=240):
    """blobs: list of (color_bgr, center_x_frac, width_frac)."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for bgr, xf, wf in blobs:
        cx = int(xf * w)
        half = int(0.5 * wf * w)
        cv2.rectangle(img, (cx - half, 90), (cx + half, 150), bgr, -1)
    return img


RED = (0, 0, 255)
BLUE = (255, 0, 0)


def test_lidar_clustering_two_obstacles():
    scan = make_scan([(0.0, 2.0, 4.0), (0.5, 1.5, 4.0)])
    clusters = cluster_scan(scan, eps_m=0.15, min_points=3)
    assert len(clusters) == 2
    clusters.sort(key=lambda c: c.bearing_rad)
    assert abs(clusters[0].bearing_rad - 0.0) < 0.05
    assert abs(clusters[0].range_m - 2.0) < 0.05
    assert abs(clusters[1].bearing_rad - 0.5) < 0.05
    assert abs(clusters[1].range_m - 1.5) < 0.05


def test_color_detection_class_and_bearing():
    cfg = DetectionConfig()
    img = make_image([(RED, 0.25, 0.12), (BLUE, 0.75, 0.12)])
    blobs = detect_colors(img, cfg)
    classes = {b.obstacle_class for b in blobs}
    assert ObstacleClass.RED in classes and ObstacleClass.BLUE in classes
    red = next(b for b in blobs if b.obstacle_class == ObstacleClass.RED)
    blue = next(b for b in blobs if b.obstacle_class == ObstacleClass.BLUE)
    assert red.bearing_rad > 0   # image-left  -> robot-left  -> +bearing
    assert blue.bearing_rad < 0  # image-right -> robot-right -> -bearing


def test_fusion_color_plus_lidar_and_generic():
    cfg = DetectionConfig()
    det = ObstacleDetector(cfg)
    scan = make_scan([(0.0, 2.0, 4.0), (0.5, 1.5, 4.0)])   # two LiDAR clusters
    img = make_image([(RED, 0.5, 0.12)])                    # one red blob at centre (bearing ~0)
    res = det.process(scan, img, timestamp=0.0)

    by_class = {o.obstacle_class for o in res.obstacles}
    assert ObstacleClass.RED in by_class      # blob fused with the bearing-0 cluster
    assert ObstacleClass.GENERIC in by_class  # the bearing-0.5 cluster, no colour

    red = next(o for o in res.obstacles if o.obstacle_class == ObstacleClass.RED)
    assert abs(red.range_m - 2.0) < 0.1       # range comes from LiDAR, not the camera
    assert math.isfinite(red.pos_x)


def test_costmap_layers():
    cfg = DetectionConfig()
    det = ObstacleDetector(cfg)
    scan = make_scan([(0.0, 2.0, 4.0)])       # single obstacle straight ahead at 2 m
    res = det.process(scan, np.zeros((240, 320, 3), np.uint8), timestamp=0.0)
    cm = res.costmap
    assert cm.cost_at(2.0, 0.0) == Costmap.LETHAL          # on the obstacle
    assert cm.cost_at(2.0, 0.3) == Costmap.INFLATED        # within the safety buffer
    assert cm.cost_at(4.0, 3.0) == Costmap.FREE            # far away


def test_costmap_transforms_roundtrip():
    cm = Costmap.empty(0.05, 5.0)
    for (x, y) in [(0.0, 0.0), (1.0, 0.5), (-0.75, 2.0)]:
        rc = cm.world_to_cell(x, y)
        assert rc is not None
        xr, yr = cm.cell_to_world(*rc)
        assert abs(xr - x) <= cm.resolution_m and abs(yr - y) <= cm.resolution_m


def test_tracking_velocity_and_id():
    cfg = DetectionConfig()
    det = ObstacleDetector(cfg)
    black = np.zeros((240, 320, 3), np.uint8)
    r1 = det.process(make_scan([(0.0, 2.0, 4.0)]), black, timestamp=0.0)
    r2 = det.process(make_scan([(0.0, 1.8, 4.0)]), black, timestamp=0.1)  # moved closer
    o1 = r1.obstacles[0]
    o2 = r2.obstacles[0]
    assert o1.id == o2.id                 # same track persists
    assert o2.vel_x < -0.5                # approaching -> negative x velocity


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    return passed == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
