import zipfile

import numpy as np
import pytest
import soundfile as sf

from beatmaster.findings import build_report
from beatmaster.io import StemError, load_stems

from conftest import SR, sine, stereo


def write(folder, name, audio, sr=SR):
    sf.write(folder / f"{name}.wav", audio, sr, subtype="FLOAT")


def make_session(folder):
    write(folder, "Beat_Kick", stereo(sine(55, amp=0.4)))
    write(folder, "Beat_808", stereo(sine(45, amp=0.4), sine(45, amp=0.4, phase=np.pi / 2)))  # stereo bass
    write(folder, "Beat_Keys", stereo(sine(60, amp=0.3) + sine(440, amp=0.1)))                # rumble in keys
    write(folder, "Beat_Master", stereo(sine(440, amp=0.5)))
    return folder


def test_mono_stem_becomes_stereo_and_short_stem_is_padded(tmp_path):
    write(tmp_path, "Kick", sine(55, seconds=4))          # mono file
    write(tmp_path, "Keys", stereo(sine(440, seconds=3)))
    s = load_stems(tmp_path)
    assert all(st.audio.shape == (4 * SR, 2) for st in s.stems)
    assert any("Keys" in w for w in s.warnings)


def test_mixed_sample_rates_rejected(tmp_path):
    write(tmp_path, "Kick", stereo(sine(55)))
    write(tmp_path, "Keys", stereo(sine(440, sr=48000)), sr=48000)
    with pytest.raises(StemError, match="sample rates"):
        load_stems(tmp_path)


def test_zip_input_matches_folder_input(tmp_path):
    (tmp_path / "stems").mkdir()
    folder = make_session(tmp_path / "stems")
    zpath = tmp_path / "stems.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in folder.iterdir():
            zf.write(f, f"Beat stems/{f.name}")
        zf.writestr("__MACOSX/._Beat_Kick.wav", b"junk")
    a, b = load_stems(folder), load_stems(zpath)
    assert [s.name for s in a.stems] == [s.name for s in b.stems]
    assert np.array_equal(a.stems[0].audio, b.stems[0].audio)


@pytest.fixture
def session(tmp_path):
    (tmp_path / "s").mkdir()
    return build_report(load_stems(make_session(tmp_path / "s")))


def test_findings_flag_stereo_bass_rumble_and_master(session):
    by_stem = {(f.where, f.level): f.what for f in session.findings}
    assert ("Beat_808", "fix") in by_stem and "stereo" in by_stem[("Beat_808", "fix")]
    assert ("Beat_Keys", "check") in by_stem and "below 100 Hz" in by_stem[("Beat_Keys", "check")]
    assert ("Beat_Master", "info") in by_stem
    # Kick is mono: no stereo-bass complaint about it.
    assert not any(f.where == "Beat_Kick" and f.level == "fix" for f in session.findings)


def test_master_excluded_from_mix_sum(session):
    # The master file is a loud 440 Hz tone; the real stems are mostly sub.
    # 440 Hz sits in low_mids (250-500 Hz). Summing the master in would make
    # that region dominate; without it, low_mids stays well below the sub.
    assert session.mix.regions_db["low_mids"] < -10


def test_folder_paths_must_exist(tmp_path):
    with pytest.raises(StemError):
        load_stems(tmp_path / "nope")


def _findings_for(tmp_path, name, audio):
    write(tmp_path, name, audio)
    return [f for f in build_report(load_stems(tmp_path)).findings if f.where == name]


def test_wide_but_unrelated_sides_are_not_called_out_of_phase(tmp_path):
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((SR * 3, 2)) * 0.1   # independent L/R: correlation ~0
    assert not any("out of phase" in f.what for f in _findings_for(tmp_path, "Pad", noise))


def test_inverted_side_is_called_out_of_phase(tmp_path):
    tone = sine(440, amp=0.3)
    found = _findings_for(tmp_path, "Pad", stereo(tone, -tone))
    assert any("out of phase" in f.what for f in found)


def test_clipping_fl_master_is_reported(tmp_path):
    write(tmp_path, "Kick", stereo(sine(55, amp=0.5)))
    found = _findings_for(tmp_path, "Master", stereo(np.clip(sine(55, amp=2.0), -1, 1)))
    assert any(f.level == "fix" and "clipping" in f.what for f in found)


def test_fl_current_track_is_treated_as_a_mix_copy():
    from beatmaster.classify import Role, classify_all
    assert classify_all(["snooze_Current", "snooze_Master", "snooze_Sub bass"]) == [Role.MASTER, Role.MASTER, Role.BASS]


def test_unnamed_copy_of_master_is_excluded_but_a_loud_808_is_not(tmp_path):
    # The 808 makes up almost the whole beat, and FL's master bus adds ~5 dB
    # of gain (like the real 'snooze' export). Shape alone can't tell the 808
    # from a copy of the mix; the level difference can.
    bass, hats = stereo(sine(45, amp=0.5)), stereo(sine(8000, amp=0.03))
    master_bus = (bass + hats) * 10 ** (5 / 20)
    write(tmp_path, "Song_808", bass)
    write(tmp_path, "Song_Hats", hats)
    write(tmp_path, "Song_Master", master_bus)
    write(tmp_path, "Song_Bounce v2", master_bus)    # same as master under another name
    ss = load_stems(tmp_path)
    corr = np.sum(ss.stems[0].audio * master_bus) / np.sqrt(np.sum(ss.stems[0].audio ** 2) * np.sum(master_bus ** 2))
    assert corr > 0.99                               # proves the level check is what saves the 808
    report = build_report(ss)
    roles = {s.name: s.role.value for s in report.stems}
    assert roles["Song_Bounce v2"] == "master"
    assert roles["Song_808"] == "bass"
    # Mix = 808 + hats only, i.e. the master minus its 5 dB bus gain.
    master = next(s for s in report.stems if s.name == "Song_Master").analysis
    assert abs((master.lufs - report.mix.lufs) - 5.0) < 0.1


def test_unnamed_808_is_never_told_to_high_pass(tmp_path):
    # Like 'snooze_Insert 4': unnamed, 87% sub. Advising a high-pass here
    # would gut the low end. It should be treated as a likely kick/808.
    wide_808 = stereo(sine(50, amp=0.4), sine(50, amp=0.4, phase=np.pi / 2))
    found = _findings_for(tmp_path, "snooze_Insert 4", wide_808)
    assert not any("high-pass" in f.why for f in found)
    assert any("probably a kick or 808" in f.what for f in found)
    assert any("stereo" in f.what and f.level == "fix" for f in found)   # low-end checks apply


def test_named_melody_with_rumble_still_gets_high_pass_advice(tmp_path):
    keys = stereo(sine(60, amp=0.3) + sine(440, amp=0.1))
    found = _findings_for(tmp_path, "Keys", keys)
    assert any("high-pass" in f.why for f in found)
