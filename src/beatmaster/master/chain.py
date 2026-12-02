"""The mastering chain: tonal EQ -> gain -> true-peak limiter, rendered twice.

Why two versions:
- loud: the profile's loudness (e.g. -7 LUFS for trap). What you send to
  artists, play off a phone at a session, or play on a system. Next to other
  loud beats it doesn't sound smaller.
- streaming: -14 LUFS. Spotify/YouTube turn louder songs *down* to about
  this level. A loud master gets turned down, but keeps its flattened peaks,
  so it can sound smaller than a dynamic master at the same level. This
  version needs little or no limiting and keeps its punch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..analyze import Analysis, analyze
from ..dsp.loudness import integrated_lufs, true_peak_db
from ..profiles import CEILING_DBTP, STREAMING_LUFS, Profile
from . import tonal
from .limiter import LimiterStats, limit

CRUSH_REDUCTION_DB = 10.0   # limiter working this hard on peaks is usually audible
MAX_REDUCTION_DB = 12.0     # hard stop: never let the limiter cut peaks deeper than this


@dataclass
class Version:
    name: str
    target_lufs: float
    audio: np.ndarray
    gain_db: float            # gain added in front of the limiter
    limiter: LimiterStats
    analysis: Analysis


@dataclass
class MasterResult:
    eq: tonal.TonalEq
    versions: list[Version]
    notes: list[str]


def hit_loudness(audio: np.ndarray, sr: int, target_lufs: float, ceiling_db: float = CEILING_DBTP,
                 max_reduction_db: float = MAX_REDUCTION_DB, tolerance: float = 0.1,
                 max_iter: int = 12) -> tuple[np.ndarray, float, LimiterStats]:
    """Find the input gain whose *limited* output measures target_lufs.

    Adding 1 dB of gain gives less than 1 dB more loudness once the limiter
    is catching peaks, and the shortfall depends on the music. So: guess,
    measure, correct (secant method: the last two attempts estimate how much
    loudness each dB of gain really buys).

    Guardrail: the limiter's deepest cut is simply (input peak + gain -
    ceiling), so the most gain we allow is ceiling - peak + max_reduction.
    Without it, a mix that can't get that loud makes the slope fall to ~0 and
    the correction step explodes (it once reached +115 dB on a test mix).
    """
    gain_cap = ceiling_db - true_peak_db(audio) + max_reduction_db
    gain = min(target_lufs - integrated_lufs(audio, sr), gain_cap)
    tried: list[tuple[float, float]] = []
    for _ in range(max_iter):
        out, stats = limit(audio * 10 ** (gain / 20), sr, ceiling_db)
        measured = integrated_lufs(out, sr)
        err = target_lufs - measured
        if abs(err) <= tolerance or (err > 0 and gain >= gain_cap):
            break   # on target, or as loud as the guardrail allows
        tried.append((gain, measured))
        step = err
        if len(tried) >= 2 and tried[-1][0] != tried[-2][0]:
            slope = (tried[-1][1] - tried[-2][1]) / (tried[-1][0] - tried[-2][0])
            if slope > 0.05:
                step = err / slope
        gain = min(gain + float(np.clip(step, -12, 12)), gain_cap)
    return out, gain, stats


def master(audio: np.ndarray, sr: int, profile: Profile, strength: float = 0.6) -> MasterResult:
    eq = tonal.design(analyze(audio, sr), profile, strength)
    shaped = tonal.apply(audio, sr, eq)

    versions, notes = [], []
    for name, target in (("loud", profile.loud_lufs), ("streaming", STREAMING_LUFS)):
        out, gain, stats = hit_loudness(shaped, sr, target)
        a = analyze(out, sr)
        versions.append(Version(name, target, out, gain, stats, a))
        if abs(a.lufs - target) > 0.5:
            notes.append(f"{name}: reached {a.lufs:.1f} LUFS, not {target:.1f}. Getting louder would mean cutting "
                         f"peaks by more than {MAX_REDUCTION_DB:.0f} dB, which flattens the drums. Usually the low end "
                         "is too dominant: sub-bass uses up the peak headroom but adds little measured loudness.")
        if stats.max_reduction_db > CRUSH_REDUCTION_DB:
            notes.append(
                f"{name}: limiter cut peaks by up to {stats.max_reduction_db:.1f} dB to get this loud. Past ~10 dB, "
                "kicks and snares lose their snap. Usually one element (often the 808 or kick) is far louder than "
                "the rest; balancing it in FL, or the clipper coming in phase 6, lets the master get loud cleaner."
            )
    if versions[0].analysis.plr < profile.plr - 2:
        notes.append(f"loud: punch (PLR {versions[0].analysis.plr:.1f} dB) is well under {profile.name}'s typical "
                     f"{profile.plr:.0f} dB, so this master is more squashed than usual for the genre.")
    return MasterResult(eq, versions, notes)
