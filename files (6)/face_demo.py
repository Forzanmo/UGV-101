"""Demo for Module 6 (Face Recognition). No model required.

Uses the scripted backend to show the recognition logic end to end: enroll a
target, then feed frames where the target appears among distractors (the M-of-K
confirmation builds and a bearing is reported) and then leaves (confirmation
decays). Swap ScriptedBackend for OpenCVFaceBackend / InsightFaceBackend to run
on real images -- the recognizer code is identical.

    python scripts/face_demo.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ugvc.perception.face import DetectedFace, FaceConfig, FaceRecognizer, TargetDB
from ugvc.perception.face.backends.scripted import ScriptedBackend

W, H = 320, 240
BLACK = np.zeros((H, W, 3), np.uint8)


def emb(i, dim=512):
    v = np.zeros(dim); v[i] = 1.0
    return v


def face(cx, embedding, score=0.92, size=64):
    return DetectedFace(bbox=(cx - size / 2, H / 2 - size / 2, size, size),
                        embedding=embedding, det_score=score)


def main() -> int:
    # enroll the target ("alice") from a couple of reference embeddings
    db = TargetDB()
    db.enroll("alice", [emb(0), emb(0)])   # in reality: several enrolment photos
    cfg = FaceConfig(target_name="alice", m=3, k=5, match_threshold=0.40,
                     h_fov_rad=math.radians(62))
    rec = FaceRecognizer(ScriptedBackend([]), db, cfg)

    # scene script: alice on the right among two distractors for 6 frames,
    # then alice leaves (distractors only) for 5 frames
    alice_right = [face(0.78 * W, emb(0)), face(0.25 * W, emb(1)), face(0.5 * W, emb(2))]
    no_alice = [face(0.3 * W, emb(1)), face(0.7 * W, emb(3))]
    rec.backend = ScriptedBackend([alice_right] * 6 + [no_alice] * 5)

    print(f"Target = 'alice'.  M-of-K = {cfg.m}/{cfg.k}.  (camera {W}px wide)\n")
    print(f"{'frame':>5} {'faces':>5} {'matched':>7} {'window':>8} {'found':>5} {'sim':>5} {'bearing':>8}")
    for t in range(11):
        r = rec.process(BLACK, t)
        window = "".join("#" if b else "." for b in rec._window)
        phase = "  <- alice leaves" if t == 6 else ""
        print(f"{t:>5} {r.n_faces:>5} {str(r.similarity > 0.5):>7} {window:>8} "
              f"{str(r.found):>5} {r.similarity:>5.2f} {math.degrees(r.bearing_rad):>7.1f}d{phase}")

    print("\nWhen found, the Mission Manager orients the vehicle toward bearing "
          "(+ = right) in FACE_CONFIRM, then resumes the mission.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
