"""Rules that turn measurements into advice you can act on in FL.

Every Finding carries a `why`: the report should teach the cause, not just
name the symptom. Phase 1 has only genre-independent rules; comparisons
against a genre profile arrive with profiles.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analyze import MONO_BELOW_HZ, Analysis, analyze
from .classify import LOW_END_ROLES, Role, classify_all
from .io import StemSet


@dataclass
class Finding:
    level: str   # "fix" (audible problem) | "check" (likely problem) | "info"
    where: str   # stem name or "mix"
    what: str
    why: str


@dataclass
class StemReport:
    name: str
    role: Role
    analysis: Analysis


@dataclass
class SessionReport:
    sr: int
    source: str
    stems: list[StemReport]
    mix: Analysis
    findings: list[Finding]


# Thresholds, named so they can be tuned (and argued with) in one place.
LOW_SIDE_MAX_DB = -15.0      # side vs mid below 120 Hz; above this = audibly stereo bass
RUMBLE_SHARE = 0.20          # non-bass stem with >20% of its energy under 100 Hz
CLIPPED_PEAK_DB = -0.1       # stem sample peak this close to 0 dBFS = likely clipped export
MIX_CORR_MIN = 0.2           # whole-mix L/R correlation below this = mono-collapse risk
INVERTED_CORR = -0.2         # stem correlation below this = sides partly inverted, not just unrelated


def sum_stems(stemset: StemSet, roles: list[Role]) -> np.ndarray:
    """Rebuild the mix: plain sum of every stem except FL's master render."""
    keep = [s.audio for s, r in zip(stemset.stems, roles) if r is not Role.MASTER]
    return np.sum(keep, axis=0)


def build_report(stemset: StemSet) -> SessionReport:
    roles = classify_all([s.name for s in stemset.stems])
    stems = [StemReport(s.name, r, analyze(s.audio, stemset.sr)) for s, r in zip(stemset.stems, roles)]
    mix = analyze(sum_stems(stemset, roles), stemset.sr)

    out = [Finding("info", "input", w, "Stems should all be the same length from FL's split export.")
           for w in stemset.warnings]

    for st in stems:
        a, name = st.analysis, st.name
        if st.role is Role.MASTER:
            out.append(Finding("info", name, "Treated as FL's master render and left out of the mix sum.",
                               "Adding it would double every sound. Rename it if it's actually a stem."))
            if a.sample_peak >= CLIPPED_PEAK_DB:
                out.append(Finding("fix", name, f"FL's master output is clipping (true peak {a.true_peak:+.1f} dBTP).",
                                   "What you hear in FL is already distorted at the master bus. beat-master works from the "
                                   "unclipped stems, but turn the master (or every insert) down until FL's master meter "
                                   "stays under 0 so your own bounces stop clipping."))
            continue
        if a.silent:
            out.append(Finding("info", name, "Stem is silent.", "Probably an unused mixer insert; safe to skip in export."))
            continue
        if st.role is Role.UNKNOWN:
            out.append(Finding("check", name, "Couldn't tell what this stem is from its name; treated generically.",
                               "Name the FL mixer insert (e.g. 'Keys', '808', 'Vox') so later stages treat it correctly."))
        if a.sample_peak >= CLIPPED_PEAK_DB:
            out.append(Finding("fix", name, f"Peaks at {a.sample_peak:+.1f} dBFS — the export is probably clipped.",
                               "A stem file can't store anything above 0 dBFS, so louder parts were flattened "
                               "(distorted) during export. Pull this insert's fader down a few dB, or export 32-bit float."))
        if a.correlation < INVERTED_CORR:
            # Near 0 just means "wide" (sides unrelated, e.g. a delay widener) and
            # survives mono fine. Clearly negative means one side is partly an
            # upside-down copy of the other, and those parts cancel in mono.
            out.append(Finding("fix", name, f"Left and right are out of phase (correlation {a.correlation:+.2f}).",
                               "When the two sides are inverted copies, summing to mono (phones, clubs, Bluetooth "
                               "speakers) makes this sound cancel and vanish. Check stereo wideners / phase-invert switches."))
        if st.role in LOW_END_ROLES and a.low_share > 0.05 and a.low_side_db > LOW_SIDE_MAX_DB:
            out.append(Finding("fix", name, f"Low end below {MONO_BELOW_HZ:.0f} Hz is stereo "
                               f"(side is {a.low_side_db:.0f} dB vs mid).",
                               "Club systems and phones play bass in mono. Stereo bass partly cancels when summed, "
                               "so the 808/kick loses weight exactly where it matters. Keep it mono below ~120 Hz."))
        if st.role not in LOW_END_ROLES and st.role is not Role.FX and a.low_share > RUMBLE_SHARE:
            out.append(Finding("check", name, f"{a.low_share:.0%} of its energy is below 100 Hz.",
                               "Below 100 Hz belongs to the kick and 808. Low energy in other stems stacks up as "
                               "mud and steals limiter headroom, making the master quieter. A high-pass filter "
                               "(~100–150 Hz) on this insert usually cleans it up without being heard."))

    if mix.correlation < MIX_CORR_MIN:
        out.append(Finding("fix", "mix", f"Whole mix is very wide (correlation {mix.correlation:+.2f}).",
                           "On a phone speaker or mono system, wide content partly cancels. Expect the beat to "
                           "sound thinner and quieter there than on your monitors."))
    if mix.low_side_db > LOW_SIDE_MAX_DB:
        out.append(Finding("fix", "mix", f"Mix low end is stereo (side {mix.low_side_db:.0f} dB vs mid below "
                           f"{MONO_BELOW_HZ:.0f} Hz).", "See the stem notes above: bass should be mono."))
    out.append(Finding("info", "mix", f"Stems summed: {mix.lufs:.1f} LUFS, true peak {mix.true_peak:+.1f} dBTP, "
                       f"peak-to-loudness {mix.plr:.1f} dB.",
                       "This is your mix before mastering. Mastering will raise loudness toward the target; "
                       "the higher the peak-to-loudness number, the more punch there is to work with."))

    order = {"fix": 0, "check": 1, "info": 2}
    out.sort(key=lambda f: order[f.level])
    return SessionReport(stemset.sr, str(stemset.source), stems, mix, out)
