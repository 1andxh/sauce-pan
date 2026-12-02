import numpy as np

from beatmaster.dsp.loudness import integrated_lufs, sample_peak_db, short_term_lufs, true_peak_db

from conftest import SR, sine, stereo


def test_full_scale_1k_sine_both_channels_is_about_0_lufs():
    # BS.1770 calibration: a 0 dBFS ~1 kHz sine reads -3.01 LUFS in one
    # channel, so in both channels (double the power) it reads ~0 LUFS.
    audio = stereo(sine(997, amp=1.0))
    assert abs(integrated_lufs(audio, SR) - 0.0) < 0.1


def test_lufs_tracks_gain():
    a = stereo(sine(997, amp=0.5))
    assert abs((integrated_lufs(a, SR) - integrated_lufs(a * 0.5, SR)) - 6.02) < 0.05


def test_short_term_matches_integrated_on_steady_signal():
    # Our own K-weighted window must agree with pyloudnorm on a steady tone,
    # otherwise the loudness-over-time graph would be lying.
    audio = stereo(sine(440, seconds=8, amp=0.3))
    _, st = short_term_lufs(audio, SR)
    assert np.allclose(st[1:-1], integrated_lufs(audio, SR), atol=0.1)


def test_true_peak_catches_intersample_overs():
    # A sine at sr/4 sampled 45 degrees off its crest: every stored sample is
    # ±0.707 (-3 dBFS) while the real wave reaches 1.0 (0 dBFS).
    audio = stereo(sine(SR / 4, amp=1.0, phase=np.pi / 4))
    assert abs(sample_peak_db(audio) - (-3.01)) < 0.05
    assert true_peak_db(audio) > -0.2


def test_silence():
    audio = np.zeros((SR * 2, 2))
    assert integrated_lufs(audio, SR) == -120.0
    assert true_peak_db(audio) == -120.0
