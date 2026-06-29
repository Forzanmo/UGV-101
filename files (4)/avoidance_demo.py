"""Demo for Module 4 (Obstacle Avoidance — MPPI + CBF).

Builds synthetic LiDAR scenes, runs the obstacle detector to produce a costmap
and obstacle list, then asks the MPPI planner (with CBF safety filter) for a
command and overlays the chosen trajectory on an ASCII render. No hardware.

    python scripts/avoidance_demo.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ugvc.core.types import Costmap, LaserScan, Obstacle, ObstacleClass
from ugvc.perception.obstacle import DetectionConfig, ObstacleDetector
from ugvc.navigation.config import MPPIConfig, CBFConfig
from ugvc.navigation.mppi_planner import MPPIPlanner

N = 360
INC = 2 * math.pi / N
BLACK = np.zeros((240, 320, 3), np.uint8)


def make_scan(objs):
    """Create a synthetic LiDAR scan with objects at (bearing, distance, half_deg_width)."""
    ranges = np.full(N, np.inf)
    for bearing, dist, half_deg in objs:
        for j in range(N):
            ang = -math.pi + j * INC
            if abs((ang - bearing + math.pi) % (2 * math.pi) - math.pi) <= math.radians(half_deg):
                ranges[j] = dist
    return LaserScan(-math.pi, INC, ranges, 0.05, 12.0, 0.0)


def trajectory_cells(cm, cmd, cfg):
    """Roll out the chosen command and collect grid cells visited."""
    cells = set()
    x = y = th = 0.0
    n_steps = cfg.T
    for _ in range(n_steps):
        th += cmd.omega * cfg.dt_sim
        x += cmd.v * math.cos(th) * cfg.dt_sim
        y += cmd.v * math.sin(th) * cfg.dt_sim
        rc = cm.world_to_cell(x, y)
        if rc:
            cells.add(rc)
    return cells


def render(cm, traj, ds=5):
    """ASCII render of the costmap with the planned trajectory overlaid."""
    glyph = {Costmap.FREE: ".", Costmap.INFLATED: "+", Costmap.LETHAL: "#"}
    out = []
    for r in range(0, cm.size, ds):
        line = []
        for c in range(0, cm.size, ds):
            block = cm.grid[r:r + ds, c:c + ds]
            val = Costmap.LETHAL if (block == Costmap.LETHAL).any() else (
                Costmap.INFLATED if (block == Costmap.INFLATED).any() else Costmap.FREE)
            ch = glyph[val]
            if any((r <= tr < r + ds and c <= tc < c + ds) for (tr, tc) in traj) and val != Costmap.LETHAL:
                ch = "*"
            line.append(ch)
        out.append("".join(line))
    cr = (cm.size // 2) // ds
    out[cr] = out[cr][:cr] + "R" + out[cr][cr + 1:]
    return "\n".join(out)


def scenario(name, scan, planner, detector, cfg, desired_heading=0.0):
    """Run one demo scenario and print results."""
    result = detector.process(scan, BLACK, 0.0)
    cmd = planner.plan(
        result.costmap,
        desired_heading=desired_heading,
        nominal_speed=1.5,
        cur_v=1.0,
        cur_omega=0.0,
        obstacles=result.obstacles,
    )
    print(f"\n### {name}")
    print(f"  -> {cmd.sub_state.name}: v={cmd.v:.2f} m/s  omega={cmd.omega:+.2f} rad/s  "
          f"feasible={cmd.feasible}  score={cmd.score:.2f}")
    print(render(result.costmap, trajectory_cells(result.costmap, cmd, cfg)))


def main() -> int:
    print("=" * 72)
    print("Module 4 — MPPI + CBF Obstacle Avoidance Demo")
    print("=" * 72)
    print("R=robot  #=lethal  +=inflated  *=chosen path  .=free  (up=forward, left=robot-left)")

    mppi_cfg = MPPIConfig(K=256, T=15)  # smaller K for fast demo
    cbf_cfg = CBFConfig()
    planner = MPPIPlanner(mppi_cfg, cbf_cfg)
    detector = ObstacleDetector(DetectionConfig())

    scenario("Clear road ahead", make_scan([]), planner, detector, mppi_cfg)

    # Reset planner between scenarios for clean warm-start
    planner.reset()
    scenario("Obstacle ahead-right → steer left", make_scan([(-0.35, 1.6, 5.0)]),
             planner, detector, mppi_cfg)

    planner.reset()
    scenario("Obstacle dead-ahead → maneuver", make_scan([(0.0, 1.4, 6.0)]),
             planner, detector, mppi_cfg)

    planner.reset()
    scenario("Walled in → BLOCKED", make_scan([(b, 1.0, 6.0)
                                                for b in np.linspace(-0.9, 0.9, 9)]),
             planner, detector, mppi_cfg)

    print("\n" + "=" * 72)
    print("Demo complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
