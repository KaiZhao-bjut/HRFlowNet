"""Cluster representatives; medoid reports the actual member it represents."""
import numpy as np


def representative(data, method):
    if not len(data):
        raise ValueError("空簇没有代表向量")
    if method == "mean":
        return data.mean(axis=0).astype(np.float32), None
    if method != "medoid":
        raise ValueError("未知簇代表方法")
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    normalized = data / np.where(norms == 0, 1e-8, norms)
    scores = np.empty(len(data), dtype=np.float32)
    for start in range(0, len(data), 128):
        # Same cosine mean-distance criterion and float32 reduction as the original.
        distances = 1 - normalized[start:start + 128] @ normalized.T
        scores[start:start + 128] = distances.mean(axis=1)
    position = int(scores.argmin())
    return data[position], position
