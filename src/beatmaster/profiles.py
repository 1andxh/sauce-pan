"""Targets to compare a mix against: genre presets or a reference track.

A Profile is the same set of numbers analyze.py produces (tonal balance per
1/3 octave, loudness, punch, width), so a preset, a reference song and later
a "learned" genre average are interchangeable targets.

Tonal balance is compared as a *shape*: each band's energy relative to the
whole spectrum. That makes it independent of volume, so an unmastered mix at
-16 LUFS can be compared with a master at -7 LUFS.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np

from .analyze import REGIONS, THIRD_OCTAVE_HZ, Analysis, analyze
from .io import read_audio

STREAMING_LUFS = -14.0   # Spotify / YouTube / Tidal normalise to about this
CEILING_DBTP = -1.0      # headroom so lossy encoding doesn't push peaks over 0


@dataclass
class Profile:
    name: str
    source: str                 # "preset" | "reference"
    description: str
    loud_lufs: float            # target for the loud master
    plr: float                  # typical peak-to-loudness of a finished master
    bands_db: np.ndarray        # tonal shape, normalised so bands sum to 0 dB
    tolerance_db: float         # how far a region may stray before it's flagged
    width_db: dict[str, float] = field(default_factory=dict)  # side vs mid per region


def normalise(bands_db: np.ndarray) -> np.ndarray:
    """Shift a band curve so its total energy is 0 dB: only the shape remains."""
    return bands_db - 10 * np.log10(np.sum(10 ** (bands_db / 10)))


def span_db(bands_db: np.ndarray, lo: float, hi: float) -> float:
    """Share of total energy in bands centred in [lo, hi), in dB."""
    power = 10 ** (normalise(bands_db) / 10)
    mask = (THIRD_OCTAVE_HZ >= lo) & (THIRD_OCTAVE_HZ < hi)
    return float(10 * np.log10(power[mask].sum()))


def regions_from_bands(bands_db: np.ndarray) -> dict[str, float]:
    """Total energy per human-sized region, from a (normalised) band curve."""
    return {name: span_db(bands_db, lo, hi) for name, (lo, hi) in REGIONS.items()}


def shape_to_bands(shape: dict) -> np.ndarray:
    """Build a band curve from a readable recipe (see presets/*.toml).

    - slope: real music has more energy low than high. In 1/3-octave bands,
      pink noise is flat (0 dB/oct); mixes typically fall ~3-4 dB per octave.
    - highpass/lowpass: almost nothing useful lives below ~30 Hz or above
      ~14 kHz, so energy rolls off there.
    - bumps: genre character, e.g. trap's sub weight, a scooped low-mid.
    """
    f = THIRD_OCTAVE_HZ.astype(float)
    octaves = np.log2(f / 1000.0)
    curve = shape["slope_db_per_oct"] * octaves
    hp, lp = shape["highpass_hz"], shape["lowpass_hz"]
    curve += np.where(f < hp, 12.0 * np.log2(f / hp), 0.0)
    curve += np.where(f > lp, 10.0 * np.log2(lp / f), 0.0)
    for bump in shape.get("bumps", []):
        distance = np.log2(f / bump["center_hz"]) / bump["width_oct"]
        curve += bump["gain_db"] * np.exp(-0.5 * distance**2)
    return normalise(curve)


def _from_toml(data: dict, source: str) -> Profile:
    return Profile(
        name=data["name"],
        source=source,
        description=data.get("description", ""),
        loud_lufs=float(data["loud_lufs"]),
        plr=float(data["plr"]),
        bands_db=shape_to_bands(data["shape"]),
        tolerance_db=float(data.get("tolerance_db", 3.0)),
        width_db={k: float(v) for k, v in data.get("width", {}).items()},
    )


def available_presets() -> list[str]:
    folder = resources.files("beatmaster") / "presets"
    return sorted(p.name.removesuffix(".toml") for p in folder.iterdir() if p.name.endswith(".toml"))


def load_preset(name: str) -> Profile:
    path = resources.files("beatmaster") / "presets" / f"{name}.toml"
    if not path.is_file():
        raise KeyError(f"No preset '{name}'. Available: {', '.join(available_presets())}")
    return _from_toml(tomllib.loads(path.read_text(encoding="utf-8")), "preset")


def from_analysis(a: Analysis, name: str, tolerance_db: float = 2.5) -> Profile:
    """Turn a measured song into a target. Its loudness becomes the loud target."""
    return Profile(
        name=name,
        source="reference",
        description=f"Measured from {name}",
        loud_lufs=a.lufs,
        plr=a.plr,
        bands_db=normalise(a.bands_db),
        tolerance_db=tolerance_db,
        width_db=dict(a.width_db),
    )


def load_reference(path: str | Path) -> Profile:
    path = Path(path)
    audio, sr = read_audio(path)
    return from_analysis(analyze(audio, sr), path.stem)


@dataclass
class ToneComparison:
    profile: Profile
    regions: dict[str, tuple[float, float, float]]  # region -> (yours, target, yours - target)
    band_diff_db: np.ndarray                        # per 1/3 octave, yours - target
    score: float                                    # RMS of band differences in tolerances; < 1 is "on target"
    low_end_diff_db: float                          # low end (20-250 Hz) vs everything above, yours - target


def compare(mix: Analysis, profile: Profile) -> ToneComparison:
    yours = normalise(mix.bands_db)
    diff = yours - profile.bands_db
    r_yours, r_target = regions_from_bands(yours), regions_from_bands(profile.bands_db)
    regions = {k: (r_yours[k], r_target[k], r_yours[k] - r_target[k]) for k in REGIONS}
    score = float(np.sqrt(np.mean((diff / profile.tolerance_db) ** 2)))
    # Low end measured against the rest, not against the total: in a beat the
    # low end *is* most of the total, so its share of it can barely move
    # (4x more bass takes it from ~80% to ~95%, about +1 dB). Low vs rest
    # moves dB for dB.
    def low_vs_rest(b: np.ndarray) -> float:
        return span_db(b, 20, 250) - span_db(b, 250, 20000)
    low_end = low_vs_rest(yours) - low_vs_rest(profile.bands_db)
    return ToneComparison(profile, regions, diff, score, low_end)
