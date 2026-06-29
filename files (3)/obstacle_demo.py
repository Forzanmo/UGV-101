"""Demo for Module 3 (Obstacle Detection).

Builds a synthetic scene (a 2D LiDAR scan + a colour image with matching
markers), runs the detector, prints the fused obstacle list, and draws the
costmap as ASCII so you can see the free / inflated / lethal layers. No hardware.

    python scripts/obstacle_demo.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ugvc.core.types import Costmap, LaserScan
from ugvc.perception.obstacle import DetectionConfig, ObstacleDetector

N = 360
INC = 2 * math.pi / N


def make_scan(objs):
    ranges = np.full(N, np.inf)
    for bearing, dist, half_deg in objs:
        for j in range(N):
            ang = -math.pi + j * INC
            if abs((ang - bearing + math.pi) % (2 * math.pi) - math.pi) <= math.radians(half_deg):
                ranges[j] = dist
    return LaserScan(-math.pi, INC, ranges, 0.05, 12.0, 0.0)


def render(cm: Costmap, ds: int = 5) -> str:
    glyph = {Costmap.FREE: ".", Costmap.INFLATED: "+", Costmap.LETHAL: "#"}
    rows = []
    for r in range(0, cm.size, ds):
        line = []
        for c in range(0, cm.size, ds):
            block = cm.grid[r:r + ds, c:c + ds]
            val = Costmap.LETHAL if (block == Costmap.LETHAL).any() else (
                Costmap.INFLATED if (block == Costmap.INFLATED).any() else Costmap.FREE)
            line.append(glyph[val])
        rows.append("".join(line))
    # mark robot at centre
    cr = (cm.size // 2) // ds
    rows[cr] = rows[cr][:cr] + "R" + rows[cr][cr + 1:]
    return "\n".join(rows)


def main() -> int:
    cfg = DetectionConfig()
    det = ObstacleDetector(cfg)

    # three obstacles: red ahead-left @2m, generic ahead @3m, blue right @1.5m
    scan = make_scan([(0.30, 2.0, 4.0), (0.0, 3.0, 4.0), (-0.6, 1.5, 4.0)])
    img = np.zeros((240, 320, 3), np.uint8)
    cv2.rectangle(img, (90, 90), (130, 150), (0, 0, 255), -1)     # red, left-of-centre
    cv2.rectangle(img, (235, 95), (275, 150), (255, 0, 0), -1)    # blue, right-of-centre

    res = det.process(scan, img, timestamp=0.0)

    print("Fused obstacles:")
    for o in sorted(res.obstacles, key=lambda x: x.range_m):
        print(f"  id={o.id:<2} {o.obstacle_class.name:<7} "
              f"range={o.range_m:4.2f}m  bearing={math.degrees(o.bearing_rad):+6.1f}deg  "
              f"pos=({o.pos_x:+.2f},{o.pos_y:+.2f})  size={o.size_m:.2f}m")

    print("\nCostmap (R=robot, #=lethal, +=inflated, .=free; up=forward, left=robot-left):")
    print(render(res.costmap))
    print(f"\ngrid: {res.costmap.size}x{res.costmap.size} cells @ {res.costmap.resolution_m} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
