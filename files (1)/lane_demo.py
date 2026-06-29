"""Run Module 1 (Lane Detection) on an image, a video, or a synthetic scene.

Examples:
    python scripts/lane_demo.py --image road.jpg --save out.png
    python scripts/lane_demo.py --video drive.mp4
    python scripts/lane_demo.py                 # synthetic demo, no input needed

This is an operational tool (lives in scripts/, not in the package). It prints
the LaneResult per frame and can save a debug visualisation (mask + bird's-eye
+ the offset/heading overlay).
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ugvc.perception.lane import LaneConfig, LaneDetector


def overlay(frame_bgr, det: LaneDetector, res) -> np.ndarray:
    cfg = det.cfg
    vis = cv2.resize(frame_bgr, (cfg.proc_width, cfg.proc_height))
    mask3 = cv2.cvtColor(det.debug_mask, cv2.COLOR_GRAY2BGR) if det.debug_mask is not None else vis
    warp3 = cv2.cvtColor(det.debug_warped, cv2.COLOR_GRAY2BGR) if det.debug_warped is not None else vis
    txt = f"offset={res.offset_m:+.3f}m  heading={np.degrees(res.heading_rad):+.1f}deg  conf={res.confidence:.2f}  det={res.detected}"
    cv2.putText(vis, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)
    return np.hstack([vis, mask3, warp3])


def make_synthetic(cfg: LaneConfig, t: float) -> np.ndarray:
    w, h = cfg.proc_width, cfg.proc_height
    img = np.zeros((h, w, 3), dtype=np.uint8)
    s = cfg.persp_src_frac
    dx = 0.05 * w * np.sin(t)  # gently weave to exercise tracking
    pts = [(s[0], s[1]), (s[3], s[2])]
    for a, b in pts:
        cv2.line(img,
                 (int(a[0] * w + dx), int(a[1] * h)),
                 (int(b[0] * w + dx), int(b[1] * h)),
                 (255, 255, 255), 12)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--video")
    ap.add_argument("--save")
    args = ap.parse_args()

    cfg = LaneConfig()
    det = LaneDetector(cfg)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"could not read {args.image}")
            return 1
        res = det.process(frame)
        print(res)
        if args.save:
            cv2.imwrite(args.save, overlay(frame, det, res))
            print(f"saved {args.save}")
        return 0

    if args.video:
        cap = cv2.VideoCapture(args.video)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = det.process(frame)
            print(res)
        cap.release()
        return 0

    # synthetic
    print("No --image/--video given; running synthetic demo (20 frames).")
    for i in range(20):
        frame = make_synthetic(cfg, t=i * 0.3)
        res = det.process(frame)
        print(f"frame {i:2d}: offset={res.offset_m:+.3f}m  "
              f"heading={np.degrees(res.heading_rad):+5.1f}deg  conf={res.confidence:.2f}")
    if args.save:
        cv2.imwrite(args.save, overlay(make_synthetic(cfg, 1.0), det, res))
        print(f"saved {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
