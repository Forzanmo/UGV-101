"""Target embedding database for Module 6.

A small in-RAM map of identity -> list of L2-normalised embeddings (the enrolled
target, plus optionally distractors to calibrate the threshold). Matching is
cosine similarity, which for L2-normalised vectors is just a dot product.
Persisted as a single .npz -- no DB server, KB-scale.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


class TargetDB:
    def __init__(self) -> None:
        self._db: Dict[str, List[np.ndarray]] = {}

    def enroll(self, name: str, embeddings) -> None:
        arr = embeddings if isinstance(embeddings, (list, tuple)) else [embeddings]
        self._db.setdefault(name, []).extend(l2_normalize(e) for e in arr)

    def identities(self) -> List[str]:
        return list(self._db.keys())

    def match(self, embedding: np.ndarray) -> Tuple[Optional[str], float]:
        """Return (best identity, best cosine similarity) across all enrolled embeddings."""
        e = l2_normalize(embedding)
        best_name, best_sim = None, -1.0
        for name, refs in self._db.items():
            for ref in refs:
                sim = float(np.dot(e, ref))
                if sim > best_sim:
                    best_sim, best_name = sim, name
        return best_name, best_sim

    # -- persistence --------------------------------------------------------
    def save(self, path: str) -> None:
        flat, names = [], []
        for name, refs in self._db.items():
            for ref in refs:
                flat.append(ref)
                names.append(name)
        np.savez(path, embeddings=np.array(flat), names=np.array(names))

    @staticmethod
    def load(path: str) -> "TargetDB":
        data = np.load(path, allow_pickle=True)
        db = TargetDB()
        for name, emb in zip(data["names"], data["embeddings"]):
            db.enroll(str(name), [emb])
        return db
