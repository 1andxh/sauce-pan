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


def _shift_low_end_up(bands, extra_db=0.0):
    """Move energy from the sub bands (<60 Hz) to 60-120 Hz, keeping the low-end
    total the same (plus `extra_db`): what an 808 in a higher key does."""
    from beatmaster.profiles import span_db
    shifted = bands.copy()
    sub, upper = THIRD_OCTAVE_HZ < 60, (THIRD_OCTAVE_HZ >= 60) & (THIRD_OCTAVE_HZ < 120)
    shifted[sub] -= 8
    total_before = 10 ** (span_db(bands, 0, 120) / 10)
    # raise the 60-120 bands until the low-end total matches again (+extra)
    for gain in np.arange(0, 20, 0.05):
        trial = shifted.copy()
        trial[upper] += gain
        lin = lambda b: np.sum(10 ** (b[THIRD_OCTAVE_HZ < 120] / 10))
        if lin(trial) >= lin(bands) * 10 ** (extra_db / 10):
            return trial
    raise AssertionError("could not rebalance")


def test_808_in_a_higher_key_is_not_eqd_band_by_band():
    p = load_preset("trap")
    mix = analyze(shaped_noise(_shift_low_end_up(p.bands_db)), SR)
    eq = tonal.design(mix, p)
    low = THIRD_OCTAVE_HZ < 80
    # Same gain across the low bands: no boost under the root, no cut of the root.
    assert np.ptp(eq.band_gains_db[low]) < 0.5


def test_higher_808_is_reported_as_placement_not_two_problems():
    from beatmaster.findings import _tone_findings
    p = load_preset("trap")
    tone = compare(analyze(shaped_noise(_shift_low_end_up(p.bands_db)), SR), p)
    assert tone.regions["sub"][2] < -p.tolerance_db and tone.regions["bass"][2] > p.tolerance_db
    found = _tone_findings(tone)
    assert not any(f.what.startswith(("sub is", "bass is")) for f in found)
    assert any(f.level == "info" and "sits higher" in f.what for f in found)
    assert not any("Total low end" in f.what for f in found)      # total is on target


def test_too_much_low_end_overall_is_still_flagged():
    from beatmaster.findings import _tone_findings
    p = load_preset("trap")
    tone = compare(analyze(shaped_noise(_shift_low_end_up(p.bands_db, extra_db=6)), SR), p)
    assert any(f.level == "check" and "Total low end" in f.what for f in _tone_findings(tone))


def test_region_report_shows_real_gains_not_shares():
    # Cut only the bass region of a bass-dominated mix. Old reporting (share of
    # total) showed the other regions "boosted"; they must read ~0.
    p = load_preset("trap")
    gains = np.where((THIRD_OCTAVE_HZ >= 60) & (THIRD_OCTAVE_HZ < 250), -3.0, 0.0)
    r = tonal.region_gains(p.bands_db, gains)
    assert abs(r["bass"] - (-3.0)) < 1e-9
    assert all(abs(r[k]) < 1e-9 for k in ("low_mids", "mids", "upper_mids", "air"))
