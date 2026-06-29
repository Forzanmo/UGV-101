"""InsightFace backend for Module 6 (the buffalo_s lightweight pack).

Uses insightface's FaceAnalysis with the buffalo_s model pack (SCRFD-500M
detector + MobileFaceNet recogniser) on CPU via onnxruntime -- the Phase-2
recommendation for the Pi 4. buffalo_l (ResNet100) is intentionally NOT used:
too slow for live inference on a Pi (fine for enrollment).

    pip install insightface onnxruntime
    backend = InsightFaceBackend(model_name="buffalo_s")   # downloads on first use

Note: InsightFace pretrained models are non-commercial research-licensed
(carry this through to the competition; see R8). The OpenCV YuNet+SFace backend
is the open-licensed alternative.
"""

from __future__ import annotations

from typing import List

import numpy as np

from ugvc.perception.face.interfaces import DetectedFace, FaceBackend


class InsightFaceBackend(FaceBackend):
    def __init__(self, model_name: str = "buffalo_s", det_size=(320, 320)) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as e:
            raise RuntimeError("insightface not installed: pip install insightface onnxruntime") from e
        self.app = FaceAnalysis(name=model_name, providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=det_size)  # ctx_id=-1 -> CPU

    def analyze(self, frame_bgr: np.ndarray) -> List[DetectedFace]:
        out: List[DetectedFace] = []
        for f in self.app.get(frame_bgr):
            x1, y1, x2, y2 = f.bbox.astype(float)
            out.append(DetectedFace(
                bbox=(x1, y1, x2 - x1, y2 - y1),
                embedding=np.asarray(f.normed_embedding, dtype=np.float64),
                det_score=float(f.det_score),
                landmarks=getattr(f, "kps", None),
            ))
        return out
