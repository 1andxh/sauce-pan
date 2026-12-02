"""Look-ahead true-peak limiter.

A limiter's job: let nothing go above the ceiling, while being heard as
little as possible. Three ideas make that work:

1. Look ahead. The gain starts dropping a few ms *before* a peak arrives, so
   the peak is turned down smoothly instead of chopped off (chopping =
   clipping = distortion).
2. Release slowly. After the peak, gain recovers over tens of ms. Recovering
   instantly would make the gain wobble with every cycle of the bass wave,
   which is heard as distortion on the 808.
3. Measure true peak. Peaks are measured on a 4x oversampled copy, i.e. the
   waveform a speaker actually reproduces, not just the stored samples.

Everything is vectorised (no per-sample Python loop), so a 3-minute song
takes about a second.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage
import scipy.signal

from ..dsp.loudness import true_peak_db


@dataclass
class LimiterStats:
    max_reduction_db: float   # deepest gain reduction anywhere
    avg_reduction_db: float   # average over the track: how hard it's working


def _true_peak_envelope(audio: np.ndarray, oversample: int = 4) -> np.ndarray:
    """Per-sample true peak, linked across channels (both sides duck together,
    so the stereo image doesn't shift when only one side peaks)."""
    up = np.abs(scipy.signal.resample_poly(audio, oversample, 1, axis=0)).max(axis=1)
    n = audio.shape[0]
    return up[: n * oversample].reshape(n, oversample).max(axis=1)


def limit(
    audio: np.ndarray,
    sr: int,
    ceiling_db: float = -1.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 80.0,
) -> tuple[np.ndarray, LimiterStats]:
    # Aim a hair under the ceiling: applying gain at the original sample rate
    # can leave tiny inter-sample overshoots. A final check corrects the rest.
    ceiling = 10 ** ((ceiling_db - 0.1) / 20)
    peak = _true_peak_envelope(audio)
    with np.errstate(divide="ignore"):
        need = np.minimum(1.0, ceiling / np.maximum(peak, 1e-12))   # gain each sample needs

    # Attack: forward-looking minimum over L samples, then an L-sample moving
    # average. Each output sample averages minima that all cover it, so the
    # result is never above what that sample needs, and it slopes down
    # smoothly over the look-ahead time instead of jumping.
    L = max(1, int(lookahead_ms * sr / 1000))
    ahead = scipy.ndimage.minimum_filter1d(need, L, origin=-(L // 2))
    attack = scipy.ndimage.uniform_filter1d(ahead, L, origin=(L - 1) // 2, mode="nearest")

    # Release: hold the lowest gain for the release time, then glide back up
    # with a one-pole smoother. min() with the attack curve keeps the hard
    # guarantee (never above what's needed).
    R = max(1, int(release_ms * sr / 1000))
    held = scipy.ndimage.minimum_filter1d(need, R, origin=(R - 1) // 2)
    a = np.exp(-1.0 / R)
    released = scipy.signal.lfilter([1 - a], [1, -a], held, zi=[held[0] * a])[0]
    gain = np.minimum(attack, released)

    out = audio * gain[:, None]
    over = true_peak_db(out) - ceiling_db
    if over > 0:   # rare leftover inter-sample overshoot: trim it
        out *= 10 ** (-over / 20)
        gain *= 10 ** (-over / 20)

    gr = -20 * np.log10(np.maximum(gain, 1e-12))
    return out, LimiterStats(float(gr.max()), float(gr.mean()))
