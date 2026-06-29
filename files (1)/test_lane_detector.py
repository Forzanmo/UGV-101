"""Deterministic unit tests for Module 1 (Lane Detection).

These run with no hardware. They synthesise front-camera scenes whose white
lines lie along the detector's calibrated perspective trapezoid, so after the
bird's-eye warp the lanes are vertical and the expected geometry is known.

Run:  python -m pytest tests/unit/test_lane_detector.py -v
  or: python tests/unit/test_lane_detector.py   (falls back to a plain runner)
"""

from __future__ import annotations

import os
import sys

import numpy as np
import cv2

# allow running both as a module and as a bare script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from ugvc.perception.lane import LaneConfig, LaneDetector


def _f2p(frac, w, h):
    return (frac[0] * w, frac[1] * h)


def make_scene(cfg: LaneConfig, shift_frac: float = 0.0, thickness: int = 12) -> np.ndarray:
    """White lanes drawn along the source trapezoid edges, optionally shifted
    laterally by `shift_frac` of the width (positive = shift right)."""
    w, h = cfg.proc_width, cfg.proc_height
    img = np.zeros((h, w, 3), dtype=np.uint8)
    s = cfg.persp_src_frac
    dx = shift_frac * w
    # left edge: src[0] (bottom-left) -> src[1] (top-left)
    p0 = _f2p(s[0], w, h); p1 = _f2p(s[1], w, h)
    # right edge: src[3] (bottom-right) -> src[2] (top-right)
    p3 = _f2p(s[3], w, h); p2 = _f2p(s[2], w, h)
    cv2.line(img, (int(p0[0] + dx), int(p0[1])), (int(p1[0] + dx), int(p1[1])), (255, 255, 255), thickness)
    cv2.line(img, (int(p3[0] + dx), int(p3[1])), (int(p2[0] + dx), int(p2[1])), (255, 255, 255), thickness)
    return img


def test_centered_lane_is_detected_and_near_zero():
    cfg = LaneConfig()
    det = LaneDetector(cfg)
    res = det.process(make_scene(cfg, shift_frac=0.0))
    assert res.detected, "centered lane should be detected"
    assert res.confidence > 0.3, f"confidence too low: {res.confidence}"
    assert abs(res.offset_m) < 0.05, f"offset should be ~0, got {res.offset_m:.4f} m"
    assert abs(res.heading_rad) < 0.15, f"heading should be ~0, got {res.heading_rad:.4f} rad"


def test_shifted_lane_has_correct_offset_sign():
    cfg = LaneConfig()
    centered = LaneDetector(cfg).process(make_scene(cfg, shift_frac=0.0))
    shifted = LaneDetector(cfg).process(make_scene(cfg, shift_frac=0.06))
    assert shifted.detected
    # lane shifted right -> lane centre right of vehicle -> positive offset, larger than centered
    assert shifted.offset_m > centered.offset_m + 0.02, (
        f"expected right shift to raise offset: centered={centered.offset_m:.4f}, "
        f"shifted={shifted.offset_m:.4f}"
    )


def test_blank_frame_not_detected():
    cfg = LaneConfig()
    res = LaneDetector(cfg).process(np.zeros((cfg.proc_height, cfg.proc_width, 3), dtype=np.uint8))
    assert not res.detected
    assert res.confidence == 0.0


def test_output_types_and_timestamp():
    cfg = LaneConfig()
    res = LaneDetector(cfg).process(make_scene(cfg), timestamp=123.0)
    assert isinstance(res.offset_m, float)
    assert isinstance(res.heading_rad, float)
    assert isinstance(res.confidence, float)
    assert isinstance(res.detected, bool)
    assert res.timestamp == 123.0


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
