import numpy as np
import pytest
import soundfile as sf

from beatmaster.analyze import THIRD_OCTAVE_HZ, analyze
from beatmaster.cli import main
from beatmaster.findings import build_report
from beatmaster.io import load_stems
from beatmaster.profiles import (
    available_presets, compare, load_preset, load_reference, normalise, regions_from_bands,
)

from conftest import SR


def shaped_noise(bands_db: np.ndarray, seconds: float = 10.0, seed: int = 0) -> np.ndarray:
    """Stereo noise whose 1/3-octave band energies follow `bands_db`.

    Starts from pink noise (equal energy per 1/3 octave) and multiplies the
    spectrum by the target curve, interpolated across frequency.
    """
    n = int(seconds * SR)
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    pink = 1 / np.sqrt(f)
    curve_db = np.interp(np.log2(f), np.log2(THIRD_OCTAVE_HZ), bands_db)
    x = np.fft.irfft(spec * pink * 10 ** (curve_db / 20), n)
    x *= 0.1 / np.sqrt(np.mean(x**2))
    return np.stack([x, x], axis=1)


def test_pink_noise_reads_flat():
    # Pink noise has equal energy in every 1/3 octave by definition. If the
    # analyser doesn't see it as flat, every tonal comparison is wrong.
    a = analyze(shaped_noise(np.zeros(len(THIRD_OCTAVE_HZ))), SR)
    inner = a.bands_db[2:-2]   # ignore the extreme bands at the edges
    assert np.ptp(inner) < 1.5


@pytest.mark.parametrize("name", available_presets())
def test_every_preset_loads_and_is_a_shape(name):
    p = load_preset(name)
    assert len(p.bands_db) == len(THIRD_OCTAVE_HZ)
    assert abs(10 * np.log10(np.sum(10 ** (p.bands_db / 10)))) < 1e-9   # normalised
    assert -12 < p.loud_lufs < -5 and p.tolerance_db > 0


def test_presets_differ_where_the_genres_differ():
    trap, rnb = (regions_from_bands(load_preset(n).bands_db) for n in ("trap", "rnb"))
    assert trap["sub"] > rnb["sub"]
    assert rnb["air"] > trap["air"]


def test_mix_shaped_like_target_scores_on_target():
    p = load_preset("trap")
    tone = compare(analyze(shaped_noise(p.bands_db), SR), p)
    assert tone.score < 1.0
    assert all(abs(d) < p.tolerance_db for _, _, d in tone.regions.values())


def test_muddy_mix_is_flagged_in_low_mids_only():
    p = load_preset("trap")
    muddy = p.bands_db + np.where((THIRD_OCTAVE_HZ >= 250) & (THIRD_OCTAVE_HZ < 500), 8.0, 0.0)
    tone = compare(analyze(shaped_noise(muddy), SR), p)
    assert tone.regions["low_mids"][2] > p.tolerance_db
    flagged = [r for r, (_, _, d) in tone.regions.items() if abs(d) > p.tolerance_db]
    assert flagged == ["low_mids"]


def test_reference_compared_with_itself_is_on_target(tmp_path):
    song = tmp_path / "ref.wav"
    sf.write(song, shaped_noise(load_preset("rnb").bands_db, seed=3), SR, subtype="FLOAT")
    ref = load_reference(song)
    tone = compare(analyze(sf.read(song, always_2d=True)[0], SR), ref)
    assert tone.score < 0.05
    assert ref.source == "reference" and abs(ref.loud_lufs - analyze(sf.read(song)[0], SR).lufs) < 1e-6


def test_single_song_file_skips_stem_rules(tmp_path):
    song = tmp_path / "Commercial Song.wav"
    sf.write(song, shaped_noise(load_preset("trap").bands_db), SR, subtype="FLOAT")
    report = build_report(load_stems(song), load_preset("trap"))
    assert report.stems == []
    # Whole songs are full of sub; the "rumble in a non-bass stem" rule must not fire.
    assert not any("below 100 Hz" in f.what for f in report.findings)
    assert report.tone is not None


def test_cli_genre_and_ref(tmp_path, capsys):
    song = tmp_path / "ref.wav"
    sf.write(song, shaped_noise(normalise(np.zeros(len(THIRD_OCTAVE_HZ)))), SR, subtype="FLOAT")
    assert main(["analyze", str(song), "--genre", "drill"]) == 0
    assert "vs drill (preset)" in capsys.readouterr().out
    assert main(["analyze", str(song), "--ref", str(song)]) == 0
    assert "vs ref (reference)" in capsys.readouterr().out
