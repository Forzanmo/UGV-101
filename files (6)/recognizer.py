"""Module 6 — Face Recognition (orchestration).

Backend-agnostic. Each frame:

    faces = backend.analyze(frame)                  # model does detect+embed
    keep faces passing detector-score / size gates
    match each against the target DB (cosine)
    pick the best face whose identity == target and similarity >= threshold
    push matched/not-matched into an M-of-K window
    found  = at least M of the last K frames matched
    bearing = horizontal angle to the matched face (+ = right)

Runs only while the vehicle is stationary (the Mission Manager's FACE states),
so even a few FPS over a short dwell yields plenty of frames for M-of-K.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from ugvc.core.types import TargetResult
from ugvc.perception.face.config import FaceConfig
from ugvc.perception.face.database import TargetDB
from ugvc.perception.face.interfaces import FaceBackend


class FaceRecognizer:
    def __init__(self, backend: FaceBackend, db: TargetDB,
                 cfg: Optional[FaceConfig] = None) -> None:
        self.backend = backend
        self.db = db
        self.cfg = cfg or FaceConfig()
        self._window: deque = deque(maxlen=self.cfg.k)
        self._last_bearing = 0.0

    def reset(self) -> None:
        self._window.clear()
        self._last_bearing = 0.0

    def process(self, frame_bgr: np.ndarray, timestamp: float = 0.0) -> TargetResult:
        cfg = self.cfg
        frame_w = frame_bgr.shape[1]
        faces = self.backend.analyze(frame_bgr)
        n_faces = len(faces)

        best_face, best_sim = None, -1.0
        for f in faces:
            if f.det_score < cfg.min_det_score:
                continue
            if f.bbox[2] < cfg.min_face_px:
                continue
            name, sim = self.db.match(f.embedding)
            if name == cfg.target_name and sim >= cfg.match_threshold and sim > best_sim:
                best_sim, best_face = sim, f

        matched = best_face is not None
        self._window.append(1 if matched else 0)
        confirmed = sum(self._window) >= cfg.m

        if matched:
            cx = best_face.bbox[0] + best_face.bbox[2] / 2.0
            bearing = ((cx / frame_w) - 0.5) * cfg.h_fov_rad   # + = right of centre
            self._last_bearing = bearing
            sim_out, bbox_out = best_sim, best_face.bbox
        else:
            bearing = self._last_bearing
            sim_out, bbox_out = 0.0, (0, 0, 0, 0)

        confidence = (sum(self._window) / len(self._window)) if self._window else 0.0
        return TargetResult(
            found=confirmed,
            target_id=cfg.target_name if confirmed else None,
            similarity=sim_out,
            bbox=bbox_out,
            bearing_rad=bearing,
            confidence=confidence,
            n_faces=n_faces,
            timestamp=timestamp,
        )
