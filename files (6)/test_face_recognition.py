"""Unit tests for Module 6 (Face Recognition). No models, no hardware.

The recognizer logic is exercised with a scripted backend that returns
DetectedFace lists with controlled embeddings and bounding boxes.

Run:  python -m pytest tests/unit/test_face_recognition.py -v
  or: python tests/unit/test_face_recognition.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from ugvc.perception.face import DetectedFace, FaceConfig, FaceRecognizer, TargetDB
from ugvc.perception.face.alignment import REF_LANDMARKS_112, align_face, estimate_alignment
from ugvc.perception.face.backends.scripted import ScriptedBackend

W, H = 320, 240
BLACK = np.zeros((H, W, 3), np.uint8)


def emb(i, dim=512):
    v = np.zeros(dim); v[i] = 1.0
    return v


def emb_cos(c, dim=512):
    v = np.zeros(dim); v[0] = c; v[1] = math.sqrt(max(0.0, 1 - c * c))
    return v


def face(bbox, embedding, score=0.9):
    return DetectedFace(bbox=bbox, embedding=embedding, det_score=score)


def centered(): return (W / 2 - 30, H / 2 - 30, 60, 60)
def on_right(): return (0.8 * W - 30, H / 2 - 30, 60, 60)
def on_left():  return (0.2 * W - 30, H / 2 - 30, 60, 60)


def make_recognizer(sequence, cfg=None):
    db = TargetDB(); db.enroll("target", [emb(0)])
    return FaceRecognizer(ScriptedBackend(sequence), db, cfg or FaceConfig())


# ---------------------------------------------------------------------------
def test_db_cosine_match():
    db = TargetDB(); db.enroll("target", [emb(0)])
    name, sim = db.match(emb(0))
    assert name == "target" and sim > 0.99
    name, sim = db.match(emb(1))
    assert sim < 0.01                       # orthogonal


def test_alignment_identity_and_shape():
    M = estimate_alignment(REF_LANDMARKS_112)
    assert np.allclose(M, np.array([[1, 0, 0], [0, 1, 0]]), atol=1e-3)
    out = align_face(np.random.randint(0, 255, (H, W, 3), np.uint8), REF_LANDMARKS_112)
    assert out.shape == (112, 112, 3)


def test_m_of_k_confirmation():
    T = [face(centered(), emb(0))]
    D = [face(centered(), emb(1))]
    rec = make_recognizer([T, T, D, T, D], FaceConfig(m=3, k=5))
    found = [rec.process(BLACK, t).found for t in range(5)]
    assert found == [False, False, False, True, True]


def test_below_threshold_not_matched():
    weak = [face(centered(), emb_cos(0.30))]   # cosine 0.30 < 0.40 threshold
    rec = make_recognizer([weak] * 6, FaceConfig(m=3, k=5, match_threshold=0.40))
    assert not any(rec.process(BLACK, t).found for t in range(6))


def test_distractor_only_not_found():
    D = [face(centered(), emb(1))]
    rec = make_recognizer([D] * 6)
    results = [rec.process(BLACK, t) for t in range(6)]
    assert not any(r.found for r in results)
    assert all(r.n_faces == 1 for r in results)


def test_picks_target_among_multiple_and_bearing_right():
    scene = [face(on_right(), emb(0)),        # the target, on the right
             face(on_left(), emb(1)),
             face(centered(), emb(2))]
    rec = make_recognizer([scene] * 4, FaceConfig(m=3, k=5))
    r = None
    for t in range(4):
        r = rec.process(BLACK, t)
    assert r.found and r.target_id == "target"
    assert r.n_faces == 3
    assert r.bearing_rad > 0                  # target on the right -> steer right


def test_bearing_left_is_negative():
    scene = [face(on_left(), emb(0))]
    rec = make_recognizer([scene] * 4, FaceConfig(m=3, k=5))
    r = None
    for t in range(4):
        r = rec.process(BLACK, t)
    assert r.found and r.bearing_rad < 0


def test_detection_gates_filter_low_score_and_small():
    good = face(centered(), emb(0))
    low = face(centered(), emb(0), score=0.2)            # below min_det_score
    small = face((W / 2 - 5, H / 2 - 5, 10, 10), emb(0))  # below min_face_px
    rec = make_recognizer([[low], [small], [good]],
                          FaceConfig(m=2, k=3, min_det_score=0.5, min_face_px=24))
    flags = [rec.process(BLACK, t).found for t in range(3)]
    assert flags == [False, False, False]                # only 1 valid hit, need 2 of 3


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
