"""Configuration for Module 1 (Lane Detection).

Every tunable lives here with a sane default. In integration these values are
populated from `config/lane.yaml` via `core.config`; for now the defaults make
the detector runnable out of the box. Anything marked CALIBRATE should be
re-derived per camera mounting + venue.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LaneConfig:
    # --- processing resolution (downscale target) --------------------------
    proc_width: int = 480
    proc_height: int = 270
    roi_top_frac: float = 0.45        # ignore everything above this fraction (sky/horizon)

    # --- white segmentation (HLS) ------------------------------------------
    l_thresh: int = 200               # floor for the lightness threshold
    s_max: int = 80                   # max saturation that still counts as "white"
    use_adaptive_l: bool = True       # raise L threshold to a brightness percentile
    adaptive_l_percentile: float = 92.0

    # --- noise filtering ----------------------------------------------------
    morph_kernel: int = 5             # elliptical open+close kernel size (px)

    # --- perspective transform (CALIBRATE) ---------------------------------
    # Source = trapezoid on the road in the (downscaled) front image.
    # Destination = rectangle in the bird's-eye view. Points are fractions of
    # (width, height). Defaults assume a roughly centred, slightly down-tilted cam.
    persp_src_frac: tuple = ((0.15, 1.00), (0.45, 0.62), (0.55, 0.62), (0.85, 1.00))
    persp_dst_frac: tuple = ((0.20, 1.00), (0.20, 0.00), (0.80, 0.00), (0.80, 1.00))

    # --- metric scaling in the bird's-eye view (CALIBRATE) -----------------
    xm_per_pix: float = 0.005         # metres per pixel, lateral
    ym_per_pix: float = 0.010         # metres per pixel, forward

    # --- lane-pixel extraction ---------------------------------------------
    n_windows: int = 9                # sliding windows stacked up the image
    window_margin: int = 40           # half-width of each sliding window (px)
    minpix: int = 40                  # min pixels to recentre a window / accept a fit
    search_margin: int = 50           # half-width when searching around a prior fit (px)

    # --- lane geometry ------------------------------------------------------
    lane_width_m: float = 0.60        # expected lane width (single-line fallback)
    vehicle_center_frac: float = 0.50 # camera lateral mount position (0=left, 1=right)

    # --- temporal tracking / smoothing -------------------------------------
    ema_alpha: float = 0.30           # smoothing on polynomial coefficients
    max_base_jump_px: int = 80        # reject a fit whose base jumps more than this
    max_miss: int = 8                 # consecutive misses before a line is dropped
    min_curv_radius_m: float = 1.0    # reject implausibly tight curves (noise)

    # --- confidence model ---------------------------------------------------
    w_pixels: float = 0.40
    w_residual: float = 0.30
    w_structure: float = 0.30         # both lines present > one line present
    min_pixels_full: int = 1200       # pixel count at which the pixel sub-score saturates
