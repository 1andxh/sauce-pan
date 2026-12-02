"""Loudness and peak measurement (ITU-R BS.1770 / EBU R128 concepts).

Audio arrays throughout beatmaster are float, shape (samples, channels),
values in [-1, 1] = digital full scale.

Why LUFS and not "peak level" or RMS: ears don't hear all frequencies as
equally loud. LUFS first runs audio through a "K-weighting" filter that
roughly mimics hearing (less weight to deep bass, a bit more to 2 kHz+), then
averages the power. Spotify, Apple, YouTube all normalise playback to LUFS,
which is why "loud" is measured this way.
"""

from __future__ import annotations

import numpy as np
import pyloudnorm
import scipy.signal

SILENCE_DB = -120.0


def _db(power_or_amp: float, power: bool) -> float:
    if power_or_amp <= 0:
        return SILENCE_DB
    return float((10 if power else 20) * np.log10(power_or_amp))


def integrated_lufs(audio: np.ndarray, sr: int) -> float:
    """Whole-track loudness, with BS.1770 gating (ignores silent passages)."""
    if audio.shape[0] < int(0.4 * sr) or not np.any(audio):
        return SILENCE_DB
    value = pyloudnorm.Meter(sr).integrated_loudness(audio)
    return float(value) if np.isfinite(value) else SILENCE_DB


def k_weight(audio: np.ndarray, sr: int) -> np.ndarray:
    """Apply the same K-weighting pyloudnorm uses, along the time axis."""
    out = audio
    for flt in (
        pyloudnorm.IIRfilter(4.0, 1 / np.sqrt(2), 1500.0, sr, "high_shelf"),
        pyloudnorm.IIRfilter(0.0, 0.5, 38.0, sr, "high_pass"),
    ):
        out = flt.passband_gain * scipy.signal.lfilter(flt.b, flt.a, out, axis=0)
    return out


def short_term_lufs(
    audio: np.ndarray, sr: int, window_s: float = 3.0, hop_s: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Loudness over time (EBU 'short-term' = 3 s window), ungated.

    Returns (times_s, lufs). Used to see loudness *movement*: a beat whose
    hook is 6 LU louder than its verse behaves very differently under a
    limiter than one that's flat all the way through.
    """
    weighted = k_weight(audio, sr)
    win, hop = int(window_s * sr), int(hop_s * sr)
    if weighted.shape[0] < win:
        win = weighted.shape[0]
    starts = np.arange(0, weighted.shape[0] - win + 1, hop)
    # Sum of per-channel mean square (BS.1770 channel weights are 1.0 for L/R).
    sq = np.cumsum(np.concatenate([np.zeros((1, weighted.shape[1])), weighted**2]), axis=0)
    ms = (sq[starts + win] - sq[starts]) / win
    power = ms.sum(axis=1)
    with np.errstate(divide="ignore"):
        lufs = np.where(power > 0, -0.691 + 10 * np.log10(power), SILENCE_DB)
    return (starts + win / 2) / sr, lufs


def sample_peak_db(audio: np.ndarray) -> float:
    return _db(float(np.max(np.abs(audio))) if audio.size else 0.0, power=False)


def true_peak_db(audio: np.ndarray, oversample: int = 4) -> float:
    """Peak of the *reconstructed* waveform, not just the stored samples.

    A DAC (and an MP3/AAC encoder) rebuilds a smooth wave between samples.
    That wave can swing higher than any individual sample: a master whose
    samples top out at -0.1 dBFS can really peak above 0 and distort on
    playback or after Spotify's encoding. Oversampling 4x approximates the
    reconstructed wave; that's what "dBTP" meters do.
    """
    if not audio.size:
        return SILENCE_DB
    up = scipy.signal.resample_poly(audio, oversample, 1, axis=0)
    return _db(float(np.max(np.abs(up))), power=False)
