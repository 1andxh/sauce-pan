import numpy as np

from beatmaster.analyze import THIRD_OCTAVE_HZ, analyze
from beatmaster.master import tonal
from beatmaster.profiles import compare, load_preset

from conftest import SR, sine, stereo
from test_profiles import shaped_noise


def flat_eq(gain_db=0.0):
    g = np.full(len(THIRD_OCTAVE_HZ), gain_db)
    return tonal.TonalEq(g, {})


def test_zero_eq_leaves_audio_unchanged_and_in_time():
    # Proves the FIR's delay is removed exactly: output lines up sample-for-sample.
    x = stereo(sine(440, seconds=2, amp=0.5))
    y = tonal.apply(x, SR, flat_eq(0.0))
    mid = slice(SR // 2, SR + SR // 2)   # away from edges
    assert np.max(np.abs(y[mid] - x[mid])) < 0.01


def test_single_band_boost_lands_where_asked():
    g = np.zeros(len(THIRD_OCTAVE_HZ))
    g[THIRD_OCTAVE_HZ == 1000] = 6.0
    noise = shaped_noise(np.zeros(len(THIRD_OCTAVE_HZ)))
    before, after = analyze(noise, SR), analyze(tonal.apply(noise, SR, tonal.TonalEq(g, {})), SR)
    i = int(np.where(THIRD_OCTAVE_HZ == 1000)[0][0])
    # Compare absolute band energies (not normalised shapes).
    gain_at_1k = (after.bands_db[i] - before.bands_db[i]) - (after.bands_db[2] - before.bands_db[2])
    assert 4.5 < gain_at_1k < 6.5


def test_design_moves_muddy_mix_toward_target_and_respects_caps():
    p = load_preset("trap")
    muddy = p.bands_db + np.where((THIRD_OCTAVE_HZ >= 250) & (THIRD_OCTAVE_HZ < 500), 8.0, 0.0)
    noise = shaped_noise(muddy)
    mix = analyze(noise, SR)
    eq = tonal.design(mix, p)
    assert eq.region_gains_db["low_mids"] < -2          # it cuts the mud
    assert eq.band_gains_db.max() <= tonal.MAX_BOOST_DB
    assert eq.band_gains_db.min() >= -tonal.MAX_CUT_DB
    after = analyze(tonal.apply(noise, SR, eq), SR)
    assert compare(after, p).score < compare(mix, p).score


def test_no_boost_where_there_is_no_content():
    p = load_preset("trap")
    no_sub = p.bands_db.copy()
    no_sub[THIRD_OCTAVE_HZ < 60] -= 30                   # sub practically absent
    eq = tonal.design(analyze(shaped_noise(no_sub), SR), p)
    assert np.all(eq.band_gains_db[THIRD_OCTAVE_HZ < 50] <= 0)
