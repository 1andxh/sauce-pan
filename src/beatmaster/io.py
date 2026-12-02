"""Load a folder (or zip) of stems exported from FL Studio.

FL's "Split mixer tracks" render writes one WAV per mixer insert, all starting
at the song's first bar, plus usually a "Master" file. Because every stem
starts at the same instant, we can line them up sample-for-sample and sum them
back into the full mix — that's what lets the tool treat stems individually
and still produce one beat.
"""

from __future__ import annotations

import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

AUDIO_EXTS = {".wav", ".flac", ".aif", ".aiff"}


class StemError(Exception):
    """Input can't be used as-is; message says what to fix in the export."""


@dataclass
class Stem:
    name: str          # filename without extension
    path: Path
    audio: np.ndarray  # (samples, 2) float64


@dataclass
class StemSet:
    sr: int
    stems: list[Stem]
    source: Path
    warnings: list[str] = field(default_factory=list)
    single_track: bool = False  # one finished song (e.g. a reference), not stems

    @property
    def length(self) -> int:
        return self.stems[0].audio.shape[0] if self.stems else 0


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read any supported file as (samples, 2) float64. Mono is duplicated."""
    audio, sr = sf.read(path, dtype="float64", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] != 2:
        raise StemError(f"{path.name}: {audio.shape[1]} channels; only mono/stereo supported")
    return audio, sr


def _audio_files(folder: Path) -> list[Path]:
    return sorted(
        p
        for p in folder.rglob("*")
        if p.suffix.lower() in AUDIO_EXTS
        and not p.name.startswith("._")        # macOS resource-fork junk
        and "__MACOSX" not in p.parts
    )


def load_stems(path: str | Path) -> StemSet:
    """Load a folder or .zip of stems as one aligned StemSet, or a single song file."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        # The temp dir must outlive this call only until audio is in memory.
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(path) as zf:
                zf.extractall(tmp)  # extractall strips absolute paths and ".."
            stemset = _load_folder(Path(tmp))
        stemset.source = path
        for stem in stemset.stems:
            stem.path = path / stem.path.name
        return stemset
    if path.is_dir():
        return _load_folder(path)
    if path.is_file() and path.suffix.lower() in AUDIO_EXTS:
        audio, sr = read_audio(path)
        return StemSet(sr=sr, stems=[Stem(path.stem, path, audio)], source=path, single_track=True)
    raise StemError(f"{path} is not a folder, .zip or audio file")


def _load_folder(folder: Path) -> StemSet:
    files = _audio_files(folder)
    if not files:
        raise StemError(f"No audio files ({', '.join(sorted(AUDIO_EXTS))}) in {folder}")

    stems, rates = [], {}
    for f in files:
        audio, sr = read_audio(f)
        rates[f.name] = sr
        stems.append(Stem(f.stem, f, audio))

    if len(set(rates.values())) > 1:
        detail = ", ".join(f"{n}={r}" for n, r in rates.items())
        raise StemError(
            "Stems have different sample rates, so they can't be summed sample-for-sample. "
            f"Re-export all at one rate. ({detail})"
        )

    warnings = []
    longest = max(s.audio.shape[0] for s in stems)
    sr = next(iter(rates.values()))
    for s in stems:
        short = longest - s.audio.shape[0]
        if short:
            # FL starts every stem at the same point, so a shorter file is just
            # a stem whose tail was cut. Padding the end with silence is safe;
            # a *start* offset would not be, and we can't detect that here.
            warnings.append(f"{s.name}: {short / sr:.2f}s shorter than longest stem, padded with silence")
            s.audio = np.pad(s.audio, ((0, short), (0, 0)))
    return StemSet(sr=sr, stems=stems, source=folder, warnings=warnings)


def write_audio(path: Path, audio: np.ndarray, sr: int) -> None:
    """24-bit WAV: what distributors and streaming services expect.

    No dither: at 24 bits the rounding error sits ~144 dB down, far below
    anything audible, so dither would add nothing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_24")


def song_name(source: Path) -> str:
    """'Night Drive_stems' / 'Night Drive stems.zip' / 'Night Drive.wav' -> 'Night Drive'."""
    name = source.stem if source.suffix else source.name
    for suffix in ("_stems", " stems", "-stems", "_Stems", " Stems", "-Stems"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name
