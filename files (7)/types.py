"""Shared data contracts (the Phase-2 module interfaces).

This file is the single home for the messages modules exchange over the bus.
It grows one block at a time as each module is implemented. Right now it holds
only what Module 1 (Lane Detection) produces and consumes.

Design rules:
  * Plain dataclasses, no behaviour. They are wire-format only.
  * Units are explicit in field comments. SI throughout (metres, radians, seconds).
  * `slots=True` keeps them small and fast (fine on the Pi's Python 3.11+).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import ClassVar, List, Optional

import numpy as np


@dataclass(slots=True)
class LaneResult:
    """Output of Module 1 (Lane Detection) -> Mission Manager.

    Sign conventions (vehicle-forward = 0):
      * offset_m  > 0  : lane centre is to the RIGHT of the vehicle centreline.
      * heading_rad > 0: lane bends/points to the RIGHT ahead of the vehicle.
    """

    offset_m: float        # signed lateral error to lane centre, metres
    heading_rad: float     # signed heading error vs lane direction, radians
    confidence: float      # [0, 1]; gates the GPS-navigation fallback
    detected: bool         # at least one lane boundary was found this cycle
    timestamp: float       # monotonic seconds, for staleness checks


@dataclass(slots=True)
class CalibrationData:
    """Optional camera calibration for the lane pipeline.

    Everything is optional so the module runs before a real calibration exists:
      * If `camera_matrix`/`dist_coeffs` are None, undistortion is skipped.
      * The perspective transform and px<->m scales are taken from LaneConfig,
        not from here, until a field calibration is produced.
    """

    camera_matrix: Optional[np.ndarray] = None   # 3x3 intrinsics
    dist_coeffs: Optional[np.ndarray] = None     # distortion coefficients


# ---------------------------------------------------------------------------
# Module 2 (Vehicle Controller) contracts
# ---------------------------------------------------------------------------
class DriveMode(Enum):
    """Which control objective the Vehicle Controller should track this cycle.
    Set by the Mission Manager's arbitration; selects the steering error source.
    """

    STOP = auto()           # hold still (controlled stop)
    LANE_FOLLOW = auto()    # track lane offset + heading
    GPS_NAV = auto()        # track heading-to-waypoint
    OBSTACLE_AVOID = auto() # use planner-provided yaw rate directly
    FACE_ORIENT = auto()    # rotate in place toward a target bearing


@dataclass(slots=True)
class DriveIntent:
    """Mission Manager -> Vehicle Controller. A single, already-arbitrated command.

    Only the fields relevant to `mode` need to be meaningful; the rest default
    to zero. Angular convention: omega > 0 = turn left (CCW).
    """

    mode: DriveMode
    v_target: float                 # m/s, desired forward speed
    cross_track_m: float = 0.0      # lane offset, + = lane centre right of vehicle
    heading_err_rad: float = 0.0    # heading error vs lane/waypoint, + = bends right
    omega_direct: float = 0.0       # rad/s, planner yaw rate (OBSTACLE_AVOID)
    face_bearing_rad: float = 0.0   # target bearing (FACE_ORIENT), + = right
    curvature: float = 0.0          # 1/m, lane curvature for feedforward
    brake: bool = False             # request a controlled stop
    timestamp: float = 0.0          # monotonic seconds


@dataclass(slots=True)
class MotorCommand:
    """Vehicle Controller -> Motor driver. Normalised duty per side."""

    left_duty: float    # [-1, 1]
    right_duty: float   # [-1, 1]
    timestamp: float


# ---------------------------------------------------------------------------
# Module 3 (Obstacle Detection) contracts
# ---------------------------------------------------------------------------
# Robot frame throughout: x = forward, y = left, theta = CCW from +x (rad).

@dataclass(slots=True)
class LaserScan:
    """A single 2D LiDAR revolution. angles[i] = angle_min + i*angle_increment."""

    angle_min: float
    angle_increment: float
    ranges: np.ndarray        # metres; inf/0/out-of-[min,max] are treated as invalid
    range_min: float
    range_max: float
    stamp: float


class ObstacleClass(Enum):
    RED = auto()
    BLUE = auto()
    GREEN = auto()
    YELLOW = auto()
    ORANGE = auto()
    GENERIC = auto()          # detected by LiDAR but no colour match (wall, border, post)


@dataclass(slots=True)
class Obstacle:
    id: int
    obstacle_class: ObstacleClass
    bearing_rad: float        # + = left of forward
    range_m: float            # straight-line distance; nan if unknown (vision-only, no range)
    pos_x: float              # robot frame, forward
    pos_y: float              # robot frame, left
    size_m: float             # approximate width
    vel_x: float = 0.0        # estimated, robot frame
    vel_y: float = 0.0
    confidence: float = 1.0
    last_seen: float = 0.0


@dataclass(slots=True)
class Costmap:
    """Robot-centric occupancy grid. Square, robot at the centre cell.

    Coordinate helpers depend only on numpy and the grid's own fields, so this
    stays free of any internal package dependency. Cell values are one of the
    three class constants below.
    """

    resolution_m: float       # metres per cell
    size: int                 # cells per side (square)
    grid: np.ndarray          # uint8 [size, size]
    stamp: float

    FREE: ClassVar[int] = 0
    INFLATED: ClassVar[int] = 128
    LETHAL: ClassVar[int] = 255

    @staticmethod
    def empty(resolution_m: float, range_m: float, stamp: float = 0.0) -> "Costmap":
        n = int(round(2.0 * range_m / resolution_m))
        return Costmap(resolution_m, n, np.zeros((n, n), dtype=np.uint8), stamp)

    def world_to_cell(self, x: float, y: float):
        """(x forward, y left) -> (row, col) or None if outside the map."""
        c = self.size // 2
        row = int(round(c - x / self.resolution_m))   # +x (forward) -> up (smaller row)
        col = int(round(c - y / self.resolution_m))   # +y (left)    -> left (smaller col)
        if 0 <= row < self.size and 0 <= col < self.size:
            return row, col
        return None

    def cell_to_world(self, row: int, col: int):
        c = self.size // 2
        return (c - row) * self.resolution_m, (c - col) * self.resolution_m

    def cost_at(self, x: float, y: float) -> int:
        rc = self.world_to_cell(x, y)
        return Costmap.FREE if rc is None else int(self.grid[rc[0], rc[1]])


@dataclass(slots=True)
class ObstacleResult:
    """Module 3 -> Mission Manager + local planner (Module 4)."""

    obstacles: List[Obstacle]
    costmap: Costmap
    timestamp: float


# ---------------------------------------------------------------------------
# Module 4 (Obstacle Avoidance) contracts
# ---------------------------------------------------------------------------
class AvoidSubState(Enum):
    CLEAR = auto()      # nothing in the corridor; pass nominal command through
    CAUTION = auto()    # obstacle near, minor adjustment, slowed
    MANEUVER = auto()   # active avoidance, significant steering
    BLOCKED = auto()    # no feasible command; stop and signal the Mission Manager


@dataclass(slots=True)
class AvoidCommand:
    """Module 4 -> Mission Manager (which arbitrates) -> Vehicle Controller."""

    v: float                    # m/s, chosen forward speed
    omega: float                # rad/s, chosen yaw rate (+ = left)
    sub_state: AvoidSubState
    feasible: bool              # False only when BLOCKED
    score: float                # best candidate score (diagnostic)
    timestamp: float


# ---------------------------------------------------------------------------
# Module 5 (GPS Navigation) contracts
# ---------------------------------------------------------------------------
# World frame is local ENU: x = East, y = North. yaw = CCW from East (rad).

@dataclass(slots=True)
class GPSFix:
    lat: float
    lon: float
    quality: int            # 0 = no fix
    n_sats: int
    cog_deg: float          # course over ground, deg CW from North; nan if unknown
    speed_mps: float
    stamp: float


@dataclass(slots=True)
class IMUSample:
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float               # yaw rate about the vertical axis (rad/s)
    mx: float
    my: float
    mz: float
    stamp: float


@dataclass(slots=True)
class Pose:
    x: float                # ENU east, metres
    y: float                # ENU north, metres
    heading: float          # yaw, CCW from East, rad
    v: float                # forward speed, m/s
    pos_var: float          # position variance proxy (m^2)
    heading_var: float      # heading variance (rad^2)
    fix_quality: int
    timestamp: float


class WaypointStatus(Enum):
    EN_ROUTE = auto()
    REACHED = auto()        # reached the current waypoint this cycle
    COMPLETE = auto()       # all waypoints visited


@dataclass(slots=True)
class Waypoint:
    lat: float
    lon: float
    enu_x: float = 0.0       # filled once the datum is set
    enu_y: float = 0.0
    arrival_radius: float = 0.0  # 0 -> use the config default


@dataclass(slots=True)
class NavTarget:
    """Module 5 -> Mission Manager. desired_heading uses the global convention:
    + = the waypoint is to the RIGHT of current heading -> steer right."""

    desired_heading: float   # heading error, robot-relative, rad
    distance_to_wp: float    # metres
    cross_track: float       # signed lateral offset from the prev->current segment
    waypoint_index: int
    status: WaypointStatus
    timestamp: float


# ---------------------------------------------------------------------------
# Module 6 (Face Recognition) contracts
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class TargetResult:
    """Module 6 -> Mission Manager. `found` is the M-of-K-confirmed flag that
    gates FACE_CONFIRM. bearing_rad uses the steering convention:
    + = target is to the RIGHT -> steer right (matches NavTarget.desired_heading)."""

    found: bool
    target_id: Optional[str]
    similarity: float
    bbox: tuple              # (x, y, w, h) of the matched face, or (0,0,0,0)
    bearing_rad: float
    confidence: float        # fraction of the recent window that matched
    n_faces: int
    timestamp: float


# ---------------------------------------------------------------------------
# Module 7 (Mission Manager) contracts
# ---------------------------------------------------------------------------
class MissionState(Enum):
    """The top-level mission FSM states, reported for telemetry/logging.
    Distinct from DriveMode (the control objective): several states map to the
    same DriveMode (e.g. WAYPOINT_REACHED / MISSION_COMPLETE / FAILSAFE all
    drive STOP)."""

    LANE_FOLLOW = auto()
    OBSTACLE_AVOID = auto()
    GPS_NAVIGATION = auto()
    WAYPOINT_REACHED = auto()
    FACE_SEARCH = auto()
    FACE_CONFIRM = auto()
    MISSION_COMPLETE = auto()
    FAILSAFE = auto()
