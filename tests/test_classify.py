import pytest

from beatmaster.classify import Role, classify, classify_all, strip_common_prefix


@pytest.mark.parametrize("name, role", [
    ("Kick", Role.KICK),
    ("kick2", Role.KICK),
    ("808", Role.BASS),
    ("808s", Role.BASS),
    ("808 Kick", Role.BASS),        # bass rule checked first on purpose
    ("Log Drum", Role.BASS),
    ("Sub Bass", Role.BASS),
    ("Open Hat", Role.HATS),
    ("HiHat", Role.HATS),
    ("Clap", Role.SNARE),
    ("Lead Vox", Role.VOCAL),
    ("Keys", Role.MELODY),
    ("Riser FX", Role.FX),
    ("Master", Role.MASTER),
    ("Insert 7", Role.UNKNOWN),
    ("Subtle Pad", Role.MELODY),    # "sub" must not fire inside "subtle"
])
def test_classify(name, role):
    assert classify(name) is role


def test_strip_project_prefix():
    names = ["Sub Zero_Kick", "Sub Zero_Keys", "Sub Zero_Master"]
    assert strip_common_prefix(names) == ["Kick", "Keys", "Master"]
    assert classify_all(names) == [Role.KICK, Role.MELODY, Role.MASTER]


def test_shared_real_word_falls_back_to_full_name():
    assert classify_all(["Kick 1", "Kick 2"]) == [Role.KICK, Role.KICK]
