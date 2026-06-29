"""5-point face alignment for Module 6.

Similarity-transform a detected face onto the canonical 112x112 reference
landmarks used by ArcFace-family recognisers. Used by backends that expect a
pre-aligned crop (e.g. an external MobileFaceNet). Pure geometry -- no model.
"""

from __future__ import annotations

import cv2
import numpy as np

# canonical 5-point reference (left eye, right eye, nose, left mouth, right mouth)
REF_LANDMARKS_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def estimate_alignment(landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    ref = REF_LANDMARKS_112 * (size / 112.0)
    M, _ = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), ref, method=cv2.LMEDS)
    if M is None:
        M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    return M


def align_face(frame_bgr: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    M = estimate_alignment(landmarks, size)
    return cv2.warpAffine(frame_bgr, M, (size, size), flags=cv2.INTER_LINEAR)
