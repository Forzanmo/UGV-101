"""LiDAR perception pipeline bridging the physical Okdo LiDAR HAT to the UGV control loop.

This module reads raw serial data from the 2D LiDAR, decodes the distances,
clusters them into distinct physical obstacles, and generates the local Costmap.
"""

from __future__ import annotations

import logging
import math
import struct
import threading
import time
from typing import List, Optional

import numpy as np
import cv2

# A try-except for pyserial since it's a hardware dependency
try:
    import serial
except ImportError:
    serial = None

from ugvc.core.types import Costmap, LaserScan, Obstacle, ObstacleClass, ObstacleResult
from ugvc.perception.lidar_cluster import cluster_scan, LidarCluster

logger = logging.getLogger(__name__)


class OkdoLidarPipeline:
    """Hardware interface for the Okdo LiDAR HAT (typically LD06/LD19 protocol).
    
    Operates a background thread to continuously read the high-speed 230400 bps
    serial stream, assembling 360-degree sweeps into `LaserScan` objects.
    """

    def __init__(self, port: str = "/dev/serial0", baudrate: int = 230400) -> None:
        self.port = port
        self.baudrate = baudrate
        self.is_running = False
        
        # Latest completed 360-degree scan data
        self.latest_ranges = np.full(360, np.inf)
        self.scan_lock = threading.Lock()
        
        # Start hardware thread
        self.serial_conn = None
        if serial is not None:
            try:
                self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=1.0)
                logger.info(f"Okdo LiDAR connected on {self.port} at {self.baudrate} bps.")
                self.is_running = True
                self.thread = threading.Thread(target=self._read_loop, daemon=True)
                self.thread.start()
            except Exception as e:
                logger.error(f"Failed to open LiDAR serial port {self.port}: {e}")
        else:
            logger.warning("pyserial not installed. LiDAR hardware interface is disabled.")

    def _read_loop(self) -> None:
        """Background thread continuously parsing LiDAR UART packets.
        
        (This is a generic LD06/LD19 protocol parser placeholder. If your Okdo 
        HAT uses a different protocol, swap the byte-parsing logic here).
        """
        temp_ranges = np.full(360, np.inf)
        
        while self.is_running and self.serial_conn is not None:
            try:
                # Wait for packet header 0x54 (typical for LD06/Okdo dToF)
                b = self.serial_conn.read(1)
                if not b or b[0] != 0x54:
                    continue
                    
                # A full packet is usually 47 bytes
                packet = self.serial_conn.read(46)
                if len(packet) < 46:
                    continue
                    
                # Extract angles and distances
                # Byte 2-3: start angle, Byte 42-43: end angle
                start_angle = struct.unpack_from('<H', packet, 2)[0] / 100.0
                end_angle = struct.unpack_from('<H', packet, 42)[0] / 100.0
                
                # 12 data points per packet
                step = (end_angle - start_angle) / 11.0 if end_angle >= start_angle else ((end_angle + 360.0) - start_angle) / 11.0
                
                for i in range(12):
                    dist = struct.unpack_from('<H', packet, 4 + i*3)[0] / 1000.0 # meters
                    angle_deg = (start_angle + i * step) % 360.0
                    idx = int(angle_deg) % 360
                    
                    if 0.05 < dist < 12.0:  # Valid range filter
                        temp_ranges[idx] = dist
                        
                # If we wrap around 360 degrees, a full sweep is complete
                if end_angle < start_angle:
                    with self.scan_lock:
                        np.copyto(self.latest_ranges, temp_ranges)
                    temp_ranges.fill(np.inf)
                    
            except Exception as e:
                logger.warning(f"LiDAR read error: {e}")
                time.sleep(0.1)

    def _get_latest_scan(self, timestamp: float) -> LaserScan:
        """Fetch the most recent complete sweep and format it as a LaserScan."""
        with self.scan_lock:
            ranges = self.latest_ranges.copy()
            
        return LaserScan(
            angle_min=0.0,
            angle_increment=math.radians(1.0),
            ranges=ranges,
            range_min=0.05,
            range_max=12.0,
            stamp=timestamp
        )

    def process(self, timestamp: float) -> ObstacleResult:
        """Main pipeline: Read -> Cluster -> Costmap -> Output.
        
        Returns an ObstacleResult containing both the discrete obstacles
        for the safety filter, and the rasterized Costmap for the MPPI planner.
        """
        # 1. Fetch raw hardware scan
        scan = self._get_latest_scan(timestamp)
        
        # 2. Cluster points into distinct physical objects (0.4m gap threshold)
        clusters: List[LidarCluster] = cluster_scan(scan, eps_m=0.4, min_points=3)
        
        # 3. Convert clusters to Obstacle dataclasses
        obstacles = []
        for i, c in enumerate(clusters):
            obs = Obstacle(
                id=i + 1,
                obstacle_class=ObstacleClass.GENERIC,
                bearing_rad=c.bearing_rad,
                range_m=c.range_m,
                pos_x=c.cx,
                pos_y=c.cy,
                size_m=c.width_m,
                confidence=1.0,
                last_seen=timestamp
            )
            obstacles.append(obs)
            
        # 4. Rasterize the costmap (0.05m resolution, 5.0m range)
        costmap = Costmap.empty(resolution_m=0.05, range_m=5.0, stamp=timestamp)
        
        # Draw all clustered points onto the costmap as lethal cells
        for c in clusters:
            for pt in c.points:
                rc = costmap.world_to_cell(pt[0], pt[1])
                if rc is not None:
                    costmap.grid[rc[0], rc[1]] = Costmap.LETHAL
                    
        # Inflate the lethal cells by (robot_radius + safety_margin)
        # Assuming UGVC robot radius ~0.25m, inflation radius = 0.35m
        inflation_cells = int(0.35 / 0.05)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inflation_cells*2+1, inflation_cells*2+1))
        
        # Create inflation mask
        lethal_mask = (costmap.grid == Costmap.LETHAL).astype(np.uint8)
        inflated_mask = cv2.dilate(lethal_mask, kernel)
        
        # Apply masks
        costmap.grid[inflated_mask > 0] = Costmap.INFLATED
        costmap.grid[lethal_mask > 0] = Costmap.LETHAL
        
        return ObstacleResult(obstacles=obstacles, costmap=costmap, timestamp=timestamp)

    def close(self) -> None:
        """Cleanly shutdown the serial port."""
        self.is_running = False
        if self.serial_conn is not None:
            self.serial_conn.close()
