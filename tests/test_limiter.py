import numpy as np

from beatmaster.dsp.loudness import true_peak_db
from beatmaster.master.limiter import limit

from conftest import SR, sine, stereo


def drum_loop(seconds=6.0, level=3.0):
    """Hard transients well over 0 dBFS on top of a steady bass tone."""
    n = int(seconds * SR)
    x = sine(50, seconds=seconds, amp=0.4)
    hit = np.exp(-np.arange(int(0.08 * SR)) / SR * 60) * np.sin(2 * np.pi * 180 * np.arange(int(0.08 * SR)) / SR)
    for start in range(0, n - len(hit), SR // 2):
        x[start:start + len(hit)] += level * hit
    return stereo(x)


def test_output_never_exceeds_ceiling_in_true_peak():
    out, stats = limit(drum_loop(), SR, ceiling_db=-1.0)
    assert true_peak_db(out) <= -1.0 + 1e-6
    assert stats.max_reduction_db > 6   # it really had to work


def test_quiet_signal_passes_untouched():
    quiet = stereo(sine(440, amp=0.2))
    out, stats = limit(quiet, SR, ceiling_db=-1.0)
    assert np.allclose(out, quiet)
    assert stats.max_reduction_db == 0


def test_gain_ramps_down_before_the_peak():
    # Silence-level tone, then one loud spike at 1.0 s. A look-ahead limiter
    # must already be reducing gain *before* the spike arrives.
    x = sine(100, seconds=2, amp=0.5)
    x[SR:SR + 50] *= 4
    out, _ = limit(stereo(x), SR, ceiling_db=-1.0, lookahead_ms=5)
    before = slice(SR - int(0.002 * SR), SR)              # 2 ms before the spike
    assert np.max(np.abs(out[before, 0])) < np.max(np.abs(x[before])) * 0.999
    far_before = slice(SR - int(0.05 * SR), SR - int(0.04 * SR))
    assert np.allclose(out[far_before, 0], x[far_before])  # untouched 40 ms earlier


def test_stereo_link_keeps_image():
    # Peak only in the left channel: right must duck by the same amount.
    left = sine(100, amp=0.5)
    left[SR:SR + 100] *= 4
    x = stereo(left, sine(100, amp=0.5))
    out, _ = limit(x, SR)
    ratio = out[SR:SR + 100, 1] / x[SR:SR + 100, 1]
    gain_l = out[SR:SR + 100, 0] / x[SR:SR + 100, 0]
    assert np.allclose(ratio, gain_l, atol=1e-9)
