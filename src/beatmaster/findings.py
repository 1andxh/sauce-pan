"""Rules that turn measurements into advice you can act on in FL.

Every Finding carries a `why`: the report should teach the cause, not just
name the symptom. Stem and mix rules hold for any genre; tone rules compare
the mix against a Profile (genre preset or reference track).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analyze import MONO_BELOW_HZ, Analysis, analyze
from .classify import LOW_END_ROLES, Role, classify_all
from .io import StemSet
from .profiles import Profile, ToneComparison, compare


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
    tone: ToneComparison | None = None


# Thresholds, named so they can be tuned (and argued with) in one place.
LOW_SIDE_MAX_DB = -15.0      # side vs mid below 120 Hz; above this = audibly stereo bass
RUMBLE_SHARE = 0.20          # non-bass stem with >20% of its energy under 100 Hz
CLIPPED_PEAK_DB = -0.1       # stem sample peak this close to 0 dBFS = likely clipped export
MIX_CORR_MIN = 0.2           # whole-mix L/R correlation below this = mono-collapse risk
INVERTED_CORR = -0.2         # stem correlation below this = sides partly inverted, not just unrelated
LIKELY_LOW_END_SHARE = 0.6   # unnamed stem with this much energy under 100 Hz: probably kick/808


DUPLICATE_CORR = 0.99        # a stem this correlated with the master render...
DUPLICATE_LEVEL_DB = 1.0     # ...and this close in level is a copy of the full mix


def _rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x**2) + 1e-30))


def find_mix_copies(stemset: StemSet, roles: list[Role]) -> list[int]:
    """Indexes of stems that are really the whole mix under another name.

    Name rules catch "Master" and "Current", but a bounce can be called
    anything. Summing a full-mix copy with the stems doubles every sound, so
    compare each stem with the master render: same shape (correlation ~1)
    and same level means it's a copy. The level check matters: in a
    bass-heavy beat the 808 stem alone can correlate strongly with the
    master, but it's several dB quieter.
    """
    masters = [s.audio for s, r in zip(stemset.stems, roles) if r is Role.MASTER]
    if not masters:
        return []
    ref = masters[0]
    copies = []
    for i, (s, r) in enumerate(zip(stemset.stems, roles)):
        if r is Role.MASTER or not np.any(s.audio):
            continue
        corr = float(np.sum(s.audio * ref) / np.sqrt(np.sum(s.audio**2) * np.sum(ref**2)))
        if corr > DUPLICATE_CORR and abs(_rms_db(s.audio) - _rms_db(ref)) < DUPLICATE_LEVEL_DB:
            copies.append(i)
    return copies


def sum_stems(stemset: StemSet, roles: list[Role]) -> np.ndarray:
    """Rebuild the mix: plain sum of every stem except FL's master render."""
    keep = [s.audio for s, r in zip(stemset.stems, roles) if r is not Role.MASTER]
    return np.sum(keep, axis=0)


def _stem_findings(stems: list[StemReport]) -> list[Finding]:
    out: list[Finding] = []
    for st in stems:
        a, name = st.analysis, st.name
        if st.role is Role.MASTER:
            out.append(Finding("info", name, "A copy of the full mix (FL's Master/Current track, or identical to it); "
                               "left out of the mix sum.",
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
        # An unnamed stem that's mostly sub is almost certainly a kick or 808.
        # Treat it as low end: check it for stereo bass, and never advise
        # high-passing it (that would gut the beat's low end).
        likely_low = st.role is Role.UNKNOWN and a.low_share > LIKELY_LOW_END_SHARE
        is_low_end = st.role in LOW_END_ROLES or likely_low
        if likely_low:
            out.append(Finding("check", name, f"Unnamed, but {a.low_share:.0%} of its energy is below 100 Hz, so it's "
                               "probably a kick or 808. Treated as low end.",
                               "Name the FL mixer insert ('Kick' or '808') so the tool doesn't have to guess."))
        elif st.role is Role.UNKNOWN:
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
        if is_low_end and a.low_share > 0.05 and a.low_side_db > LOW_SIDE_MAX_DB:
            out.append(Finding("fix", name, f"Low end below {MONO_BELOW_HZ:.0f} Hz is stereo "
                               f"(side is {a.low_side_db:.0f} dB vs mid).",
                               "Club systems and phones play bass in mono. Stereo bass partly cancels when summed, "
                               "so the 808/kick loses weight exactly where it matters. Keep it mono below ~120 Hz."))
        # Only advise a high-pass when we know the stem isn't meant to carry bass.
        # For an unnamed stem we don't know that, so the naming advice above is enough.
        if (not is_low_end and st.role not in (Role.FX, Role.UNKNOWN)
                and a.low_share > RUMBLE_SHARE):
            out.append(Finding("check", name, f"{a.low_share:.0%} of its energy is below 100 Hz.",
                               "Below 100 Hz belongs to the kick and 808. Low energy in other stems stacks up as "
                               "mud and steals limiter headroom, making the master quieter. A high-pass filter "
                               "(~100–150 Hz) on this insert usually cleans it up without being heard."))

    return out


def _mix_findings(mix: Analysis) -> list[Finding]:
    out: list[Finding] = []
    if mix.correlation < MIX_CORR_MIN:
        out.append(Finding("fix", "mix", f"Whole mix is very wide (correlation {mix.correlation:+.2f}).",
                           "On a phone speaker or mono system, wide content partly cancels. Expect the beat to "
                           "sound thinner and quieter there than on your monitors."))
    if mix.low_side_db > LOW_SIDE_MAX_DB:
        out.append(Finding("fix", "mix", f"Mix low end is stereo (side {mix.low_side_db:.0f} dB vs mid below "
                           f"{MONO_BELOW_HZ:.0f} Hz).", "See the stem notes above: bass should be mono."))
    return out


# What it means when a region is above / below the profile, and what to try.
_REGION_ADVICE = {
    "sub": ("Sub-heavy: booms on big systems, and the limiter spends its headroom on sub, so the master "
            "ends up quieter. Check the 808/kick level and long 808 tails.",
            "Light on sub: it'll feel thin on systems and in cars. Check the 808 level, or that the 808 "
            "isn't high-passed too high."),
    "bass": ("Too much upper bass (60–250 Hz): sounds boomy or boxy, and blurs the kick and 808 together.",
             "Not much body (60–250 Hz): the kick and 808 may lack punch and warmth."),
    "low_mids": ("Muddy (250–500 Hz): usually many melodic stems, pads and 808 harmonics stacking up. "
                 "Cutting a few dB here on keys/pads is the classic fix.",
                 "Scooped low-mids: can sound hollow or thin. Usually fine for trap; check the vocals/melody have body."),
    "mids": ("Mid-heavy (500 Hz–2 kHz): can sound honky or boxy.",
             "Scooped mids: melodies and vocals may lack body and get lost on small speakers."),
    "upper_mids": ("Harsh (2–6 kHz): tiring to listen to, especially on phones, whose speakers are loudest in this range.",
                   "Lacks presence (2–6 kHz): this is where phones play best, so a dull upper-mid range "
                   "disappears on them. Snare crack, vocal clarity and melody attack live here."),
    "air": ("Very bright (6 kHz+): hats or cymbals may sound brittle or hissy.",
            "Dull top (6 kHz+): the beat may sound closed-in next to commercial tracks. Hats and air live here."),
}


def _tone_findings(tone: ToneComparison) -> list[Finding]:
    out = []
    p = tone.profile
    label = f"{p.name} ({p.source})"
    skip = set()
    sub, bass = tone.regions["sub"][2], tone.regions["bass"][2]
    if sub * bass < 0 and max(abs(sub), abs(bass)) > p.tolerance_db:
        # Opposite directions: the low end is *placed* differently, which is
        # mostly the key of the 808, not a mixing choice. Judge the total.
        skip = {"sub", "bass"}
        total = tone.low_end_diff_db
        where = "higher" if bass > 0 else "lower"
        out.append(Finding("info", "mix", f"Low end sits {where} than {label}'s average (sub {sub:+.1f} dB, "
                           f"bass {bass:+.1f} dB) but the total low end is {total:+.1f} dB.",
                           "Where the 808's energy lands depends on the key: its root note is ~41 Hz in E, ~69 Hz "
                           "in C#. That's a songwriting choice, not a mix problem, so only the total is judged."))
        if abs(total) > p.tolerance_db:
            msg = ("Low end is heavier overall than the genre: it uses up limiter headroom, so the master ends up "
                   "quieter. Try the 808/kick a little lower.") if total > 0 else (
                   "Low end is lighter overall than the genre: it'll feel thin on systems. Try the 808/kick louder.")
            out.append(Finding("check", "mix", f"Total low end is {total:+.1f} dB vs {label}.", msg))
    for region, (_, _, diff) in tone.regions.items():
        if region not in skip and abs(diff) > p.tolerance_db:
            high, low = _REGION_ADVICE[region]
            out.append(Finding("check", "mix", f"{region} is {diff:+.1f} dB vs {label}.", high if diff > 0 else low))
    return out


def build_report(stemset: StemSet, profile: Profile | None = None) -> SessionReport:
    out = [Finding("info", "input", w, "Stems should all be the same length from FL's split export.")
           for w in stemset.warnings]

    if stemset.single_track:
        # A finished song: there are no stems to judge, only the whole track.
        stems: list[StemReport] = []
        mix = analyze(stemset.stems[0].audio, stemset.sr)
        summary = "Track"
    else:
        roles = classify_all([s.name for s in stemset.stems])
        for i in find_mix_copies(stemset, roles):
            roles[i] = Role.MASTER
        stems = [StemReport(s.name, r, analyze(s.audio, stemset.sr)) for s, r in zip(stemset.stems, roles)]
        mix = analyze(sum_stems(stemset, roles), stemset.sr)
        out += _stem_findings(stems)
        summary = "Stems summed"

    out += _mix_findings(mix)
    out.append(Finding("info", "mix", f"{summary}: {mix.lufs:.1f} LUFS, true peak {mix.true_peak:+.1f} dBTP, "
                       f"peak-to-loudness {mix.plr:.1f} dB.",
                       "Before mastering, a higher peak-to-loudness number means more punch to work with. "
                       "A finished loud master usually lands around 7-10 dB."))

    tone = compare(mix, profile) if profile else None
    if tone:
        out += _tone_findings(tone)

    order = {"fix": 0, "check": 1, "info": 2}
    out.sort(key=lambda f: order[f.level])
    return SessionReport(stemset.sr, str(stemset.source), stems, mix, out, tone)
