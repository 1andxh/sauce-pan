import numpy as np
import pytest
import soundfile as sf

from beatmaster.cli import main
from beatmaster.dsp.loudness import integrated_lufs, true_peak_db
from beatmaster.master.chain import MAX_REDUCTION_DB, hit_loudness, master
from beatmaster.profiles import load_preset

from conftest import SR, stereo
from test_limiter import drum_loop
from test_profiles import shaped_noise


def beat(seconds=8.0):
    """Shaped noise (a 'mix' with trap's tonal balance) plus drum transients."""
    x = shaped_noise(load_preset("trap").bands_db, seconds=seconds) * 0.5
    return x + drum_loop(seconds=seconds, level=0.6) * 0.5


# Loud targets aren't in this list on purpose: with a limiter alone, this
# sub-heavy test beat tops out around -8.7 LUFS at the 12 dB guardrail.
# Getting trap-loud cleanly needs the clipper (phase 6).
@pytest.mark.parametrize("target", [-14.0, -12.0, -10.0])
def test_hits_loudness_target_under_ceiling(target):
    out, gain, stats = hit_loudness(beat(), SR, target)
    assert abs(integrated_lufs(out, SR) - target) <= 0.15
    assert true_peak_db(out) <= -1.0 + 1e-6


def test_unreachable_target_stops_at_guardrail_instead_of_crushing():
    # Pure sub tone: LUFS barely counts 40 Hz, so -5 LUFS is out of reach.
    sub = stereo(np.sin(2 * np.pi * 40 * np.arange(SR * 4) / SR) * 0.5)
    out, gain, stats = hit_loudness(sub, SR, -5.0)
    assert stats.max_reduction_db <= MAX_REDUCTION_DB + 0.5
    assert integrated_lufs(out, SR) < -5.0


def test_master_produces_both_versions_on_target():
    result = master(beat(), SR, load_preset("default"))   # loud target -8
    loud, streaming = result.versions
    assert abs(loud.analysis.lufs - (-8.0)) <= 0.15
    assert abs(streaming.analysis.lufs - (-14.0)) <= 0.15
    assert loud.limiter.avg_reduction_db > streaming.limiter.avg_reduction_db


def test_run_command_writes_files(tmp_path, capsys):
    stems = tmp_path / "Night Drive_stems"
    stems.mkdir()
    b = beat()
    sf.write(stems / "Night Drive_Keys.wav", b * 0.5, SR, subtype="FLOAT")
    sf.write(stems / "Night Drive_Drums.wav", b * 0.5, SR, subtype="FLOAT")
    assert main(["run", str(stems), "--genre", "default"]) == 0
    out_dir = tmp_path / "Night Drive master"
    for name in ("Night Drive (loud).wav", "Night Drive (streaming).wav", "report.txt"):
        assert (out_dir / name).exists()
    loud, sr = sf.read(out_dir / "Night Drive (loud).wav")
    assert sr == SR and abs(integrated_lufs(loud, sr) - (-8.0)) <= 0.2   # survives 24-bit write
    assert true_peak_db(loud) <= -1.0 + 0.01
    assert sf.info(out_dir / "Night Drive (loud).wav").subtype == "PCM_24"
