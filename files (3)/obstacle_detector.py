"""Module 3 — Obstacle Detection (main).

Pipeline (Phase-2 design):
    LiDAR scan  -> cluster -> candidate obstacles (reliable range/bearing)
    camera      -> HSV blobs -> colour class + bearing
    fuse by bearing: blob + cluster -> classified obstacle (LiDAR range)
                     lone cluster   -> GENERIC obstacle
                     lone blob       -> vision-only obstacle (range if available)
    track       -> stable IDs + velocity + ageing
    costmap     -> raster LiDAR points + obstacle discs, then inflate

Returns an ObstacleResult (obstacle list + costmap) for the Mission Manager
and the local planner.
"""

from __future__ import annotations

import math
import time
from typing import List, Optional

import numpy as np

from ugvc.core.types import Obstacle, ObstacleClass, ObstacleResult
from ugvc.perception.costmap import CostmapBuilder
from ugvc.perception.obstacle.color_detector import ColorBlob, detect_colors
from ugvc.perception.obstacle.config import DetectionConfig
from ugvc.perception.obstacle.lidar_cluster import LidarCluster, cluster_scan, scan_to_points


class _Track:
    __slots__ = ("id", "pos", "vel", "cls", "size", "bearing", "range", "last_seen")

    def __init__(self, tid, pos, cls, size, bearing, rng, t):
        self.id = tid
        self.pos = pos          # np.array([x, y])
        self.vel = np.zeros(2)
        self.cls = cls
        self.size = size
        self.bearing = bearing
        self.range = rng
        self.last_seen = t


class _Detection:
    """A fused, pre-tracking detection."""
    __slots__ = ("cls", "bearing", "range", "pos", "size")

    def __init__(self, cls, bearing, rng, pos, size):
        self.cls = cls
        self.bearing = bearing
        self.range = rng
        self.pos = pos          # np.array([x, y]) or None
        self.size = size


class ObstacleDetector:
    def __init__(self, cfg: Optional[DetectionConfig] = None) -> None:
        self.cfg = cfg or DetectionConfig()
        self._builder = CostmapBuilder(
            resolution_m=self.cfg.costmap_resolution_m,
            range_m=self.cfg.costmap_range_m,
            obstacle_radius_m=self.cfg.obstacle_radius_m,
            inflation_radius_m=self.cfg.robot_radius_m + self.cfg.safety_margin_m,
        )
        self._tracks: List[_Track] = []
        self._next_id = 0
        self._last_t: Optional[float] = None

    # ======================================================================
    def process(self, scan, frame_bgr, timestamp: Optional[float] = None) -> ObstacleResult:
        ts = time.monotonic() if timestamp is None else timestamp
        cfg = self.cfg

        clusters = cluster_scan(scan, cfg.cluster_eps_m, cfg.min_cluster_points)
        blobs = detect_colors(frame_bgr, cfg)
        detections = self._fuse(clusters, blobs)
        obstacles = self._track(detections, ts)

        lidar_points = scan_to_points(scan)
        costmap = self._builder.build(lidar_points, obstacles, ts)
        return ObstacleResult(obstacles=obstacles, costmap=costmap, timestamp=ts)

    # ======================================================================
    # fusion
    # ======================================================================
    def _fuse(self, clusters: List[LidarCluster], blobs: List[ColorBlob]) -> List[_Detection]:
        cfg = self.cfg
        used = [False] * len(clusters)
        detections: List[_Detection] = []

        # colour blobs first: try to attach each to the nearest-in-bearing cluster
        for blob in blobs:
            best, best_d = -1, cfg.bearing_tol_rad
            for i, cl in enumerate(clusters):
                if used[i]:
                    continue
                d = abs(_wrap(cl.bearing_rad - blob.bearing_rad))
                if d < best_d:
                    best, best_d = i, d
            if best >= 0:
                cl = clusters[best]
                used[best] = True
                detections.append(_Detection(
                    cls=blob.obstacle_class, bearing=cl.bearing_rad, rng=cl.range_m,
                    pos=np.array([cl.cx, cl.cy]), size=max(cl.width_m, cfg.obstacle_radius_m)))
            else:
                # vision-only: place it if we have a range estimate
                if np.isfinite(blob.range_est):
                    px = blob.range_est * math.cos(blob.bearing_rad)
                    py = blob.range_est * math.sin(blob.bearing_rad)
                    ang_w = (blob.w / cfg.proc_width) * cfg.h_fov_rad
                    size = max(cfg.obstacle_radius_m, ang_w * blob.range_est)
                    detections.append(_Detection(blob.obstacle_class, blob.bearing_rad,
                                                 blob.range_est, np.array([px, py]), size))
                else:
                    detections.append(_Detection(blob.obstacle_class, blob.bearing_rad,
                                                 math.nan, None, cfg.obstacle_radius_m))

        # leftover clusters -> generic obstacles
        for i, cl in enumerate(clusters):
            if used[i]:
                continue
            detections.append(_Detection(ObstacleClass.GENERIC, cl.bearing_rad, cl.range_m,
                                         np.array([cl.cx, cl.cy]),
                                         max(cl.width_m, cfg.obstacle_radius_m)))
        return detections

    # ======================================================================
    # tracking (nearest-neighbour by position, EMA, velocity, ageing)
    # ======================================================================
    def _track(self, detections: List[_Detection], t: float) -> List[Obstacle]:
        cfg = self.cfg
        dt = None if self._last_t is None else max(1e-3, t - self._last_t)
        self._last_t = t

        unmatched_tracks = set(range(len(self._tracks)))
        out: List[Obstacle] = []

        for det in detections:
            if det.pos is None:
                # cannot associate without a position; emit as a transient obstacle
                out.append(Obstacle(
                    id=self._new_id(), obstacle_class=det.cls, bearing_rad=det.bearing,
                    range_m=det.range, pos_x=math.nan, pos_y=math.nan, size_m=det.size,
                    confidence=0.5, last_seen=t))
                continue

            # match to nearest existing track within the gate
            best, best_d = -1, cfg.assoc_dist_m
            for i in unmatched_tracks:
                d = float(np.linalg.norm(self._tracks[i].pos - det.pos))
                if d < best_d:
                    best, best_d = i, d

            if best >= 0:
                tr = self._tracks[best]
                unmatched_tracks.discard(best)
                if dt is not None:
                    tr.vel = (det.pos - tr.pos) / dt
                a = cfg.ema_pos_alpha
                tr.pos = a * det.pos + (1 - a) * tr.pos
                tr.cls = det.cls if det.cls != ObstacleClass.GENERIC else tr.cls
                tr.size, tr.bearing, tr.range, tr.last_seen = det.size, det.bearing, det.range, t
            else:
                tr = _Track(self._new_id(), det.pos.copy(), det.cls, det.size,
                            det.bearing, det.range, t)
                self._tracks.append(tr)

            out.append(Obstacle(
                id=tr.id, obstacle_class=tr.cls, bearing_rad=tr.bearing, range_m=tr.range,
                pos_x=float(tr.pos[0]), pos_y=float(tr.pos[1]), size_m=tr.size,
                vel_x=float(tr.vel[0]), vel_y=float(tr.vel[1]), confidence=1.0, last_seen=t))

        # age out stale tracks
        self._tracks = [tr for tr in self._tracks if (t - tr.last_seen) <= cfg.max_age_s]
        return out

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id


def _wrap(a: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi
