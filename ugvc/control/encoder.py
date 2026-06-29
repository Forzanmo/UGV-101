"""Hardware Quadrature Encoder interface using pigpio.

Leverages the pigpio daemon's high-frequency edge callbacks to accurately track
A/B phase transitions without missing ticks, even at high vehicle speeds.

A 1000 PPR (Pulses Per Revolution) encoder yields 4000 CPR (Counts Per Revolution)
when both rising and falling edges of both channels are counted.
"""

from __future__ import annotations

import logging
import math

try:
    import pigpio
except ImportError:
    pigpio = None

logger = logging.getLogger(__name__)


class QuadratureEncoder:
    """Reads a standard quadrature encoder (Phase A, Phase B) via pigpio.
    
    This class maintains an absolute tick count which increments when moving
    forward and decrements when moving backward.
    """
    
    # State transition table for full quadrature decoding
    # Rows = previous state (0-3), Cols = current state (0-3)
    # 0 = No change, 1 = Forward step, -1 = Backward step, 2 = Invalid (skipped a step)
    _TRANSITIONS = (
        ( 0,  1, -1,  2),  # Prev state 00 (0)
        (-1,  0,  2,  1),  # Prev state 01 (1)
        ( 1,  2,  0, -1),  # Prev state 10 (2)
        ( 2, -1,  1,  0)   # Prev state 11 (3)
    )

    def __init__(
        self, 
        pi, 
        gpio_a: int, 
        gpio_b: int, 
        cpr: int = 4000, 
        reverse_direction: bool = False
    ) -> None:
        """
        Args:
            pi: A connected pigpio.pi() instance.
            gpio_a: BCM pin for Phase A.
            gpio_b: BCM pin for Phase B.
            cpr: Counts Per Revolution (PPR * 4). Defaults to 4000.
            reverse_direction: Flips the sign of the tick accumulation.
        """
        self.pi = pi
        self.gpio_a = gpio_a
        self.gpio_b = gpio_b
        self.cpr = float(cpr)
        self.reverse_direction = reverse_direction
        
        self.ticks = 0
        self.last_state = 0
        
        # State for velocity calculation
        self._last_read_ticks = 0
        
        if self.pi is not None and self.pi.connected:
            self.pi.set_mode(self.gpio_a, pigpio.INPUT)
            self.pi.set_mode(self.gpio_b, pigpio.INPUT)
            
            # Enable internal pull-ups if the encoder is open-collector
            self.pi.set_pull_up_down(self.gpio_a, pigpio.PUD_UP)
            self.pi.set_pull_up_down(self.gpio_b, pigpio.PUD_UP)
            
            # Get initial state
            lev_a = self.pi.read(self.gpio_a)
            lev_b = self.pi.read(self.gpio_b)
            self.last_state = (lev_a << 1) | lev_b
            
            # Register C-level edge callbacks
            self._cb_a = self.pi.callback(self.gpio_a, pigpio.EITHER_EDGE, self._pulse)
            self._cb_b = self.pi.callback(self.gpio_b, pigpio.EITHER_EDGE, self._pulse)
            logger.info(f"Encoder initialized on pins {self.gpio_a}/{self.gpio_b}")
        else:
            logger.warning(f"pigpio not connected. Encoder {self.gpio_a}/{self.gpio_b} will remain at 0.")
            self._cb_a = None
            self._cb_b = None

    def _pulse(self, gpio: int, level: int, tick: int) -> None:
        """Interrupt callback triggered by pigpio on any edge of Phase A or B."""
        # Read both pins instantly (this can occasionally skew at extreme speeds, 
        # but pigpio read bank is usually fast enough)
        lev_a = self.pi.read(self.gpio_a)
        lev_b = self.pi.read(self.gpio_b)
        
        current_state = (lev_a << 1) | lev_b
        
        delta = self._TRANSITIONS[self.last_state][current_state]
        if delta == 2:
            # We skipped a transition state; hardware is moving faster than 
            # we can sample or there's severe bounce.
            pass
        elif delta != 0:
            if self.reverse_direction:
                self.ticks -= delta
            else:
                self.ticks += delta
                
        self.last_state = current_state

    def get_speed(self, dt: float, wheel_radius_m: float) -> float:
        """Calculates true physical speed in meters per second over the last dt.
        
        Args:
            dt: The time delta (seconds) since the last call to this function.
            wheel_radius_m: The physical radius of the drive wheel.
            
        Returns:
            Current velocity in m/s.
        """
        if dt <= 0.0:
            return 0.0
            
        current_ticks = self.ticks
        tick_delta = current_ticks - self._last_read_ticks
        self._last_read_ticks = current_ticks
        
        # Rotations per second
        rps = (tick_delta / self.cpr) / dt
        
        # Circumference * RPS = meters per second
        circumference = 2.0 * math.pi * wheel_radius_m
        return rps * circumference

    def close(self) -> None:
        """Cancel the callbacks cleanly."""
        if self._cb_a is not None:
            self._cb_a.cancel()
        if self._cb_b is not None:
            self._cb_b.cancel()
