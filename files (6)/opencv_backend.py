"""OpenCV YuNet + SFace backend for Module 6.

Uses cv2.FaceDetectorYN (YuNet, ~face_detection_yunet_2023mar.onnx) and
cv2.FaceRecognizerSF (SFace, ~face_recognition_sface_2021dec.onnx). Both classes
ship with OpenCV; you only need the two ONNX files (small, from the OpenCV Zoo:
https://github.com/opencv/opencv_zoo). This is the easiest backend to run on a
Pi 4 -- no extra Python deps beyond OpenCV.

    backend = OpenCVFaceBackend("yunet.onnx", "sface.onnx")
"""

from __future__ import annotations

from typing import List

import numpy as np

from ugvc.perception.face.interfaces import DetectedFace, FaceBackend


class OpenCVFaceBackend(FaceBackend):
    def __init__(self, detector_onnx: str, recognizer_onnx: str,
                 input_size=(320, 320), score_threshold: float = 0.6,
                 nms_threshold: float = 0.3, top_k: int = 50) -> None:
        import cv2
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("This OpenCV build lacks FaceDetectorYN/FaceRecognizerSF.")
        self._cv2 = cv2
        self.detector = cv2.FaceDetectorYN.create(
            detector_onnx, "", input_size, score_threshold, nms_threshold, top_k)
        self.recognizer = cv2.FaceRecognizerSF.create(recognizer_onnx, "")

    def analyze(self, frame_bgr: np.ndarray) -> List[DetectedFace]:
        h, w = frame_bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame_bgr)
        out: List[DetectedFace] = []
        if faces is None:
            return out
        for f in faces:
            x, y, bw, bh = f[0:4]
            landmarks = f[4:14].reshape(5, 2)
            score = float(f[14])
            aligned = self.recognizer.alignCrop(frame_bgr, f)
            feature = self.recognizer.feature(aligned).flatten()
            out.append(DetectedFace(bbox=(float(x), float(y), float(bw), float(bh)),
                                    embedding=np.asarray(feature, dtype=np.float64),
                                    det_score=score, landmarks=landmarks))
        return out
