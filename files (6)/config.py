"""Configuration for Module 6 (Face Recognition)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class FaceConfig:
    target_name: str = "target"     # the enrolled identity to look for

    # matching (cosine on L2-normalised embeddings; threshold depends on model)
    match_threshold: float = 0.40

    # temporal confirmation: target is "found" when M of the last K frames matched
    m: int = 3
    k: int = 5

    # detection gates
    min_det_score: float = 0.5
    min_face_px: int = 24

    # geometry for the output bearing (CALIBRATE to the camera)
    h_fov_rad: float = math.radians(62.0)
