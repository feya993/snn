from __future__ import annotations

import numpy as np


def ttfs_encode(values: np.ndarray, timesteps: int, threshold: float = 0.0) -> np.ndarray:
    """Encode normalized values into one-spike TTFS trains.

    Larger input values spike earlier. Values at or below ``threshold`` do not
    emit a spike, matching sparse image encodings used by edge SNN work.
    """

    if timesteps <= 0:
        raise ValueError("timesteps must be positive")

    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    clipped = np.clip(flat, 0.0, 1.0)
    spikes = np.zeros((timesteps, clipped.size), dtype=np.uint8)
    active = clipped > threshold
    if np.any(active):
        spike_times = np.rint((1.0 - clipped[active]) * (timesteps - 1)).astype(np.int64)
        spikes[spike_times, np.flatnonzero(active)] = 1
    return spikes


def ttfs_encode_batch(values: np.ndarray, timesteps: int, threshold: float = 0.0) -> np.ndarray:
    batch = np.asarray(values, dtype=np.float32)
    if batch.ndim < 2:
        raise ValueError("batch input must have shape (n, ...)")
    encoded = [ttfs_encode(sample, timesteps, threshold) for sample in batch]
    return np.stack(encoded, axis=0)

