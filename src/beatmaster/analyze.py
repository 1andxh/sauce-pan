"""Turn audio into numbers: loudness, peaks, punch, tonal balance, stereo.

These numbers are the vocabulary of the whole tool. A genre preset is a set
of target values for them; a reference track is measured into them; the
report compares your beat against them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.signal

from .dsp.loudness import (
    SILENCE_DB,
    integrated_lufs,
    sample_peak_db,
    short_term_lufs,
    true_peak_db,
)

# ISO 1/3-octave centre frequencies. 1/3 octave is about the resolution at
# which ears judge tonal balance; finer than that is noise for this purpose.
THIRD_OCTAVE_HZ = np.array([
    25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000,
])

# Human-sized regions for the report. Each has a typical mix role/problem.
REGIONS: dict[str, tuple[float, float]] = {
    "sub": (20, 60),            # felt more than heard; phones can't play it
    "bass": (60, 250),          # 808 body, kick thump
    "low_mids": (250, 500),     # "mud" lives here when too many stems overlap
    "mids": (500, 2000),        # body of melodies and vocals
    "upper_mids": (2000, 6000),  # presence, clarity, also harshness
    "air": (6000, 20000),       # hats, sparkle, breath
}

MONO_BELOW_HZ = 120.0


@dataclass
class Analysis:
    lufs: float
    true_peak: float
    sample_peak: float
    plr: float                     # peak-to-loudness ratio = punch headroom
    correlation: float             # +1 mono, 0 wide/unrelated, <0 phase trouble
    bands_db: np.ndarray           # tonal shape per 1/3 octave, relative to total
    regions_db: dict[str, float]   # same, grouped into REGIONS
    width_db: dict[str, float]     # side vs mid energy per region (more = wider)
    low_side_db: float             # side vs mid below MONO_BELOW_HZ
    low_share: float               # fraction of energy below 100 Hz
    activity: float                # fraction of time the signal is audible
    st_times: np.ndarray = field(repr=False)
    st_lufs: np.ndarray = field(repr=False)
    silent: bool = False


def _psd(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    # Welch = average many FFTs over the track -> a stable long-term spectrum.
    # 16384-point frames give ~3 Hz resolution, enough to separate 25/31.5 Hz.
    nper = min(16384, x.shape[0])
    return scipy.signal.welch(x, sr, nperseg=nper, axis=0)


def _band_power(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs < hi)
    return float(psd[mask].sum())


def _to_db(p: float, ref: float) -> float:
    return float(10 * np.log10(p / ref)) if p > 0 and ref > 0 else SILENCE_DB


def _activity(audio: np.ndarray, sr: int, floor_db: float = -60.0) -> float:
    block = max(1, int(0.1 * sr))
    n = audio.shape[0] // block
    if n == 0:
        return 0.0
    rms = np.sqrt(np.mean(audio[: n * block].reshape(n, block, -1) ** 2, axis=(1, 2)))
    return float(np.mean(rms > 10 ** (floor_db / 20)))


def analyze(audio: np.ndarray, sr: int) -> Analysis:
    left, right = audio[:, 0], audio[:, 1]
    mid, side = (left + right) / 2, (left - right) / 2

    lufs = integrated_lufs(audio, sr)
    tp = true_peak_db(audio)
    times, st = short_term_lufs(audio, sr)
    silent = lufs <= SILENCE_DB

    f, p_mid = _psd(mid, sr)
    _, p_side = _psd(side, sr)
    total = p_mid.sum()

    edges = [(fc * 2 ** (-1 / 6), fc * 2 ** (1 / 6)) for fc in THIRD_OCTAVE_HZ]
    bands = np.array([_to_db(_band_power(f, p_mid, lo, hi), total) for lo, hi in edges])
    regions = {k: _to_db(_band_power(f, p_mid, lo, hi), total) for k, (lo, hi) in REGIONS.items()}
    width = {
        k: _to_db(_band_power(f, p_side, lo, hi), _band_power(f, p_mid, lo, hi))
        for k, (lo, hi) in REGIONS.items()
    }
    low_side = _to_db(_band_power(f, p_side, 0, MONO_BELOW_HZ), _band_power(f, p_mid, 0, MONO_BELOW_HZ))

    denom = np.sqrt(np.sum(left**2) * np.sum(right**2))
    corr = float(np.sum(left * right) / denom) if denom > 0 else 1.0

    return Analysis(
        lufs=lufs,
        true_peak=tp,
        sample_peak=sample_peak_db(audio),
        plr=(tp - lufs) if not silent else 0.0,
        correlation=corr,
        bands_db=bands,
        regions_db=regions,
        width_db=width,
        low_side_db=low_side,
        low_share=_band_power(f, p_mid, 0, 100) / total if total > 0 else 0.0,
        activity=_activity(audio, sr),
        st_times=times,
        st_lufs=st,
        silent=silent,
    )
