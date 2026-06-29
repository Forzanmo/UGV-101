"""Main application entry point for UGV-101 (ROS-free architecture).

This module demonstrates the clean, ROS-free main loop structure. It
integrates the three core upgraded modules:
  1. MPPIPlanner (Module 4)
  2. CbfSafetyFilter (Safety Layer)
  3. VehicleController (Module 2, encompassing CurrentLADRCController)

The loop targets a consistent 50 Hz execution rate, using the dataclasses
defined in `ugvc/core/types.py` for strictly typed inter-module communication.
"""

from __future__ import annotations

import logging
import math
import time
from typing import List

import numpy as np

# Inter-module data contracts
from ugvc.core.types import (
    AvoidCommand,
    AvoidSubState,
    Costmap,
    DriveIntent,
    DriveMode,
    MotorCommand,
    Obstacle,
    ObstacleClass,
    ObstacleResult,
)

# Upgraded Control & Navigation Modules
from ugvc.control import CbfConfig, CbfSafetyFilter, ControllerConfig, VehicleController
from ugvc.control.hardware_pwm import HardwarePWM
from ugvc.control.encoder import QuadratureEncoder
from ugvc.navigation import CBFConfig, MPPIConfig, MPPIPlanner
from ugvc.perception.lidar_pipeline import OkdoLidarPipeline
from ugvc.mission.config import MissionConfig
from ugvc.mission.manager import MissionManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class UGVApp:
    """The main application state and run loop."""

    def __init__(self) -> None:
        logger.info("Initializing UGVApp...")

        # --- 1. Module Initialization ---

        # Perception: Okdo LiDAR HAT Interface
        self.lidar_pipeline = OkdoLidarPipeline(port="/dev/serial0", baudrate=230400)

        # Module 4: MPPI Planner
        self.mppi_cfg = MPPIConfig(K=512, T=20, dt_sim=0.05)
        # We pass a simple CBFConfig to MPPI planner (it uses the basic analytical CBF)
        self.mppi_planner = MPPIPlanner(self.mppi_cfg, CBFConfig())
        
        # Module 7: Mission Manager (Arbitration FSM)
        self.mission_manager = MissionManager(MissionConfig())

        # Safety Layer: Advanced CBF Filter
        self.cbf_cfg = CbfConfig(pothole_radius=0.30, safety_margin=0.10)
        self.cbf_filter = CbfSafetyFilter(self.cbf_cfg)

        # Module 2: Vehicle Controller (LADRC & Hardware PWM)
        self.ctrl_cfg = ControllerConfig(control_dt=0.02)
        
        self.controller = VehicleController(self.ctrl_cfg)
        
        # Hardware PWM Driver (BCM 12, 13, 18, 19)
        try:
            # We connect to pigpio (requires pigpiod running on the Pi)
            self.pwm_driver = HardwarePWM(
                rpwm_left=self.ctrl_cfg.rpwm_left,
                lpwm_left=self.ctrl_cfg.lpwm_left,
                rpwm_right=self.ctrl_cfg.rpwm_right,
                lpwm_right=self.ctrl_cfg.lpwm_right,
                en_left=self.ctrl_cfg.en_left,
                en_right=self.ctrl_cfg.en_right,
            )
            self.hardware_active = True
            logger.info("Hardware PWM initialized. Connected to pigpio.")
            
            # Hardware Encoders
            self.left_enc = QuadratureEncoder(
                pi=self.pwm_driver._pi, 
                gpio_a=self.ctrl_cfg.encoder_left_a, 
                gpio_b=self.ctrl_cfg.encoder_left_b,
                cpr=4000
            )
            self.right_enc = QuadratureEncoder(
                pi=self.pwm_driver._pi, 
                gpio_a=self.ctrl_cfg.encoder_right_a, 
                gpio_b=self.ctrl_cfg.encoder_right_b,
                cpr=4000
            )
            logger.info("Quadrature encoders initialized.")
            
        except RuntimeError as e:
            logger.warning(f"Hardware initialization failed: {e}")
            logger.warning("Running with Mock Controller hardware interface. (pigpiod not found)")
            self.hardware_active = False

        # --- 2. State Variables ---
        self.loop_rate_hz = 50
        self.loop_dt = 1.0 / self.loop_rate_hz
        self.is_running = False

        # Robot state estimates
        self.current_v = 0.0
        self.current_omega = 0.0
        self.vl_est = 0.0
        self.vr_est = 0.0

    def run(self) -> None:
        """The main 50 Hz control loop."""
        self.is_running = True
        logger.info(f"Starting Main Loop at {self.loop_rate_hz} Hz")

        try:
            while self.is_running:
                loop_start_time = time.perf_counter()
                timestamp = time.time()

                # -----------------------------------------------------------
                # Phase 1: Sense & Perceive (Okdo LiDAR HAT)
                # -----------------------------------------------------------
                # Reads the latest 360 sweep, clusters it, and renders the costmap
                obs_result = self.lidar_pipeline.process(timestamp)

                # -----------------------------------------------------------
                # Phase 2: Plan (MPPIPlanner)
                # -----------------------------------------------------------
                # The local planner computes the best reachable nominal trajectory.
                avoid_cmd: AvoidCommand = self.mppi_planner.plan(
                    costmap=obs_result.costmap,
                    desired_heading=0.0,
                    nominal_speed=1.5,
                    cur_v=self.current_v,
                    cur_omega=self.current_omega,
                    timestamp=timestamp,
                    obstacles=obs_result.obstacles,
                )

                # -----------------------------------------------------------
                # Phase 3: Arbitrate (MissionManager FSM)
                # -----------------------------------------------------------
                # The Mission Manager is the ultimate authority. It prioritizes:
                # FAILSAFE > OBSTACLE_AVOID > GPS_NAV > LANE_FOLLOW.
                # Since GPS and Vision are not integrated yet, we pass None.
                # If avoid_cmd is CLEAR and everything else is None, it outputs a safe STOP intent.
                intent = self.mission_manager.update(
                    lane=None,
                    avoid=avoid_cmd,
                    pose=None,
                    nav=None,
                    target=None,
                    e_stop=False,
                    timestamp=timestamp
                )

                # -----------------------------------------------------------
                # Phase 4: Filter (CbfSafetyFilter)
                # -----------------------------------------------------------
                # The safety layer intercepts the intent. It mathematically guarantees
                # that we won't hit any detected potholes, adjusting v and omega if needed.
                v_safe, omega_safe, feasible = self.cbf_filter.filter(
                    v_nom=intent.v_target,
                    omega_nom=intent.omega_direct,
                    obstacles=obs_result.obstacles,
                )

                if not feasible:
                    # Emergency stop if QP fails or obstacle is fundamentally unavoidable
                    v_safe, omega_safe = 0.0, 0.0
                    intent.brake = True

                # Overwrite the intent with the mathematically safe control values
                intent.v_target = v_safe
                intent.omega_direct = omega_safe

                # -----------------------------------------------------------
                # Phase 5: Control (VehicleController & HardwarePWM)
                # -----------------------------------------------------------
                # Read true physical speed from the hardware quadrature encoders
                if self.hardware_active:
                    self.vl_est = self.left_enc.get_speed(self.loop_dt, self.ctrl_cfg.wheel_radius_m)
                    self.vr_est = self.right_enc.get_speed(self.loop_dt, self.ctrl_cfg.wheel_radius_m)
                
                # The LADRC loops calculate the precise duty cycle needed to achieve v_safe & omega_safe.
                motor_cmd: MotorCommand = self.controller.compute(
                    intent=intent,
                    wheel_speed_left=self.vl_est,
                    wheel_speed_right=self.vr_est,
                    dt=self.loop_dt,
                )
                
                # Command the physical hardware via pigpio true hardware PWM
                if self.hardware_active:
                    self.pwm_driver.write(motor_cmd)
                    
                    # Real velocities are already read at the top of Phase 5.
                    self.current_v = (self.vl_est + self.vr_est) / 2.0
                    self.current_omega = (self.vr_est - self.vl_est) / self.ctrl_cfg.track_width_m
                else:
                    # Simulated mock hardware state update for the next loop (assuming perfect tracking for now)
                    self.vl_est = motor_cmd.left_duty * self.ctrl_cfg.v_max
                    self.vr_est = motor_cmd.right_duty * self.ctrl_cfg.v_max
                    self.current_v = (self.vl_est + self.vr_est) / 2.0
                    self.current_omega = (self.vr_est - self.vl_est) / self.ctrl_cfg.track_width_m

                # -----------------------------------------------------------
                # Phase 6: Sleep
                # -----------------------------------------------------------
                elapsed = time.perf_counter() - loop_start_time
                sleep_time = self.loop_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    logger.warning(f"Loop missed deadline by {-sleep_time * 1000.0:.1f} ms")

                # Just run one cycle for the demonstration script to exit cleanly
                break

        except KeyboardInterrupt:
            logger.info("Main loop interrupted by user.")
        finally:
            self.stop()

    def stop(self) -> None:
        """Gracefully shut down the application."""
        self.is_running = False
        self.lidar_pipeline.close()
        if self.hardware_active:
            self.pwm_driver.emergency_stop()
            self.left_enc.close()
            self.right_enc.close()
            self.pwm_driver.close()
            logger.info("Hardware PWM stopped and connection closed.")
        logger.info("UGVApp shutdown complete.")


if __name__ == "__main__":
    app = UGVApp()
    app.run()
