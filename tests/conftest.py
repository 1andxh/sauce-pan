import numpy as np
import pytest

SR = 44100


def sine(freq: float, seconds: float = 5.0, amp: float = 0.5, phase: float = 0.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t + phase)


def stereo(left: np.ndarray, right: np.ndarray | None = None) -> np.ndarray:
    return np.stack([left, left if right is None else right], axis=1)


@pytest.fixture
def sr() -> int:
    return SR
