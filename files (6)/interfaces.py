"""The model boundary for Module 6.

Everything model-specific (detector + aligner + embedder) hides behind a single
`FaceBackend.analyze(frame) -> [DetectedFace]`. The recognizer above this line
is pure logic (matching, M-of-K confirmation, bearing) and is fully testable
without any model, by swapping in a scripted backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class DetectedFace:
    bbox: Tuple[float, float, float, float]   # (x, y, w, h) in the frame
    embedding: np.ndarray                      # recognition embedding (any dim)
    det_score: float                           # detector confidence
    landmarks: Optional[np.ndarray] = None     # 5x2, optional


class FaceBackend(ABC):
    @abstractmethod
    def analyze(self, frame_bgr: np.ndarray) -> List[DetectedFace]:
        """Detect faces and return each with a recognition embedding."""
        raise NotImplementedError
