"""Live microphone level, shared in-process between the audio code and the CRT."""

import time
from typing import Tuple

import numpy as np

WINDOW_S = 0.04

_latest: Tuple[np.ndarray, float] = (np.zeros(1), float('-inf'))


def publish(samples: np.ndarray, sample_rate: int):
    """Record a chunk of int16 mono audio that has just arrived."""
    global _latest
    window = max(1, int(sample_rate * WINDOW_S))
    count = max(1, len(samples) // window)
    blocks = samples[:count * window].astype(np.float32).reshape(count, -1) / 32768.0
    rms = np.sqrt((blocks ** 2).mean(axis=1))
    _latest = (np.minimum(1.0, (rms * 6) ** 0.7), time.monotonic())


def level() -> float:
    """0-1 level now. Long chunks play back over their own duration, so the
    display moves smoothly even when audio arrives in half-second blocks."""
    levels, at = _latest
    index = int((time.monotonic() - at) / WINDOW_S)
    return float(levels[index]) if index < len(levels) else 0.0


def age() -> float:
    """Seconds since live audio last arrived."""
    return time.monotonic() - _latest[1]
