"""Work out what each stem *is* from its filename.

Name your FL mixer inserts ("Kick", "808", "Keys", "Vox") and the exported
files carry those names. The role decides how a stem is treated later: bass
stays mono, a melody gets its sub rumble cut, and when two stems fight for
the same frequencies the lower-priority one makes room.
"""

from __future__ import annotations

import re
from enum import Enum


class Role(str, Enum):
    MASTER = "master"   # a full-mix copy (FL's Master or Current track): excluded from the sum
    VOCAL = "vocal"
    KICK = "kick"
    BASS = "bass"       # 808s, sub, bass lines, log drums
    SNARE = "snare"
    HATS = "hats"
    PERC = "perc"
    MELODY = "melody"
    FX = "fx"
    UNKNOWN = "unknown"


# Who wins when two stems compete for the same frequencies (lower = wins).
# Vocal first because listeners follow the voice; kick before 808 because the
# kick's short click defines the groove and the 808 can duck for 30 ms unheard.
PRIORITY = {
    Role.VOCAL: 0, Role.KICK: 1, Role.BASS: 2, Role.SNARE: 3, Role.MELODY: 4,
    Role.HATS: 5, Role.PERC: 6, Role.FX: 7, Role.UNKNOWN: 8,
}

LOW_END_ROLES = {Role.KICK, Role.BASS}

# Checked in order; first match wins. Order matters: "808 kick" counts as bass,
# "log drum" (amapiano) is bass not percussion.
_RULES: list[tuple[Role, tuple[str, ...]]] = [
    # FL's "Current" mixer track exports as a copy of the whole mix, like Master.
    (Role.MASTER, ("master", "mixdown", "full mix", "current")),
    (Role.VOCAL, ("vox", "vocal", "voc", "adlib", "acapella", "acappella", "lead vox")),
    (Role.BASS, ("808", "bass", "bassline", "sub", "log drum", "logdrum", "reese")),
    (Role.KICK, ("kick", "kik", "bd")),
    (Role.SNARE, ("snare", "snr", "clap", "rim", "rimshot")),
    (Role.HATS, ("hat", "hihat", "hi hat", "hh", "oh", "ch", "cymbal", "ride", "crash", "open hat")),
    (Role.PERC, ("perc", "percussion", "shaker", "tom", "conga", "bongo", "tamb", "tambourine", "cowbell", "drums")),
    (Role.FX, ("fx", "sfx", "riser", "impact", "sweep", "transition", "downlifter", "uplifter", "noise")),
    (Role.MELODY, (
        "melody", "keys", "key", "piano", "pad", "synth", "lead", "pluck", "guitar", "gtr", "bell",
        "strings", "string", "chord", "chords", "arp", "flute", "brass", "horn", "organ", "rhodes",
        "sample", "choir", "marimba", "sax", "violin", "harp",
    )),
]


def _pattern(keyword: str) -> re.Pattern[str]:
    # Match whole words only, so "sub" doesn't fire on "subtle" and "oh"
    # doesn't fire on "john". Digits may touch ("kick2", "808s" still match).
    words = r"[\s_\-\.]*".join(re.escape(w) for w in keyword.split())
    return re.compile(rf"(?<![a-z]){words}s?(?![a-z])")


_COMPILED = [(role, [_pattern(k) for k in kws]) for role, kws in _RULES]


def classify(name: str) -> Role:
    """Map a stem filename (without extension) to a Role."""
    text = name.lower()
    for role, patterns in _COMPILED:
        if any(p.search(text) for p in patterns):
            return role
    return Role.UNKNOWN


def strip_common_prefix(names: list[str]) -> list[str]:
    """Drop the project-name prefix FL puts on every stem.

    "Sub Zero_Kick", "Sub Zero_Keys" -> "Kick", "Keys". Without this, a
    project called "Sub Zero" would make every stem look like bass.
    Only cuts at a separator, so "Kick1"/"Kick2" keep their names.
    """
    if len(names) < 2:
        return names
    prefix = names[0]
    for n in names[1:]:
        while not n.startswith(prefix):
            prefix = prefix[:-1]
    cut = max(prefix.rfind(sep) for sep in "_- ")
    if cut < 0:
        return names
    return [n[cut + 1:] or n for n in names]


def classify_all(names: list[str]) -> list[Role]:
    # Fallback to the full name covers stems that share a real word, e.g. a
    # folder of only "Kick 1", "Kick 2": stripping leaves "1", "2".
    out = []
    for full, short in zip(names, strip_common_prefix(names)):
        role = classify(short)
        out.append(role if role is not Role.UNKNOWN else classify(full))
    return out
