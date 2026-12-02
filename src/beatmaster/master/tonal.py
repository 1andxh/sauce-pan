"""Tonal EQ: nudge the mix's spectrum toward a profile's shape.

Why only *part* of the way (strength < 1): the profile is an average of many
songs. Forcing every beat onto it exactly would sand off its character, and
a big correction usually means a mix problem better fixed on the stems
(phase 5). So: smooth the difference, apply a fraction, cap cuts and boosts.

Why linear phase: an ordinary (analog-style) EQ delays some frequencies
relative to others, smearing transients slightly where it boosts or cuts.
A linear-phase FIR filter delays *every* frequency by the same amount; we
remove that delay afterwards, so the kick's attack and its low end stay
lined up. The trade-off is "pre-ringing" (a faint smear just before sharp
hits) which stays inaudible with gentle, broad curves like these.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.signal

from ..analyze import REGIONS, THIRD_OCTAVE_HZ, Analysis
from ..profiles import Profile, normalise, span_db

MAX_BOOST_DB = 3.0    # boosting costs limiter headroom, so boost less than cut
MAX_CUT_DB = 6.0
NO_CONTENT_DB = 15.0  # if a band is this far under target, there's nothing to boost
HIGHPASS_HZ = 20.0    # below this is inaudible and only eats headroom
LOW_END_HZ = 120.0    # below this, match total low-end level only (see design())


@dataclass
class TonalEq:
    band_gains_db: np.ndarray        # per 1/3 octave
    region_gains_db: dict[str, float]  # real gain per region (see region_gains), for the report


def design(mix: Analysis, profile: Profile, strength: float = 0.6) -> TonalEq:
    yours = normalise(mix.bands_db)
    diff = profile.bands_db - yours                       # + means "needs more"
    # Below ~120 Hz, *where* the energy sits is mostly the song's key: an 808
    # in F sits near 44 Hz, in C# near 69 Hz. A genre average can't know that,
    # so matching band by band would boost under your 808's root note (rumble)
    # and cut the root itself. Instead, give every low band the same gain,
    # matching only the total amount of low end.
    low = THIRD_OCTAVE_HZ < LOW_END_HZ
    target_shape = diff.copy()
    target_shape[low] = span_db(profile.bands_db, 0, LOW_END_HZ) - span_db(yours, 0, LOW_END_HZ)
    # Smooth across neighbouring bands: EQ broad tilts, not single-band spikes.
    padded = np.pad(target_shape, 1, mode="edge")
    smooth = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    gains = np.clip(strength * smooth, -MAX_CUT_DB, MAX_BOOST_DB)
    gains = np.where((diff > NO_CONTENT_DB) & (gains > 0), 0.0, gains)
    return TonalEq(gains, region_gains(yours, gains))


def region_gains(bands_db: np.ndarray, gains_db: np.ndarray) -> dict[str, float]:
    """The EQ's real effect per region: energy after / energy before, in dB.

    Deliberately *not* via normalised shapes: cutting the region that holds
    most of the energy makes every other region's *share* rise, so they'd
    report a "boost" the EQ never applied.
    """
    power = 10 ** (bands_db / 10)
    out = {}
    for name, (lo, hi) in REGIONS.items():
        m = (THIRD_OCTAVE_HZ >= lo) & (THIRD_OCTAVE_HZ < hi)
        out[name] = float(10 * np.log10(np.sum(power[m] * 10 ** (gains_db[m] / 10)) / np.sum(power[m])))
    return out


def apply(audio: np.ndarray, sr: int, eq: TonalEq, numtaps: int = 8191) -> np.ndarray:
    """Apply the band gains with a linear-phase FIR, delay removed.

    8191 taps at 44.1 kHz is ~0.19 s long: long enough to shape the 25 Hz
    band (one cycle there is 40 ms) accurately.
    """
    nyq = sr / 2
    f = THIRD_OCTAVE_HZ[THIRD_OCTAVE_HZ < nyq * 0.95]
    g = eq.band_gains_db[: len(f)]
    freq = np.concatenate([[0.0, HIGHPASS_HZ * 0.5, HIGHPASS_HZ], f, [nyq]])
    gain_db = np.concatenate([[-60.0, -24.0, g[0] - 3.0], g, [g[-1]]])
    h = scipy.signal.firwin2(numtaps, freq, 10 ** (gain_db / 20), fs=sr)
    delay = (numtaps - 1) // 2
    out = scipy.signal.oaconvolve(audio, h[:, None], mode="full", axes=0)
    return out[delay: delay + audio.shape[0]]
