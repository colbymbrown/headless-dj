"""Mastering-chain checks (no GPU).  python test_audio_chain.py  or pytest.

Covers the chain in fx.master(): resonance tamer, LUFS gain, lookahead
true-peak limiter, and the audio_metrics acceptance criteria.
"""
import numpy as np

import audio_metrics as am
import fx

SR = 44100


def _bed(seconds=6.0, seed=0, tone_hz=None, tone_amp=0.0):
    """Band-limited noise bed, optionally with a stationary tone on top."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = rng.normal(0, 1, n).astype(np.float32)
    x = sosfilt(butter(2, [60 / (SR / 2), 12000 / (SR / 2)], btype="band",
                       output="sos"), x).astype(np.float32)
    x *= 0.2 / max(np.sqrt((x ** 2).mean()), 1e-9)
    if tone_hz:
        t = np.arange(n) / SR
        x = x + (tone_amp * np.sin(2 * np.pi * tone_hz * t)).astype(np.float32)
    return np.stack([x, x], axis=1).astype(np.float32)


# ---- metrics ---------------------------------------------------------------

def test_lufs_scale_is_absolute():
    """-6 dB of gain must move integrated loudness by exactly -6 LU."""
    y = _bed(4.0)
    a = am.integrated_lufs(y, SR)
    b = am.integrated_lufs(y * 0.5, SR)
    assert abs((a - b) - 6.02) < 0.1, (a, b)


def test_true_peak_finds_intersample_peaks():
    """A 1/4-fs sine at 0.9 amplitude reads higher than its sample peak."""
    t = np.arange(SR) / SR
    y = (0.9 * np.sin(2 * np.pi * SR / 4 * t + np.pi / 4)).astype(np.float32)
    tp = am.true_peak(y[:, None], SR)
    assert tp > 20 * np.log10(0.9) - 0.2, tp


# ---- limiter ---------------------------------------------------------------

def test_limiter_enforces_ceiling_on_impulses():
    y = np.zeros((SR * 2, 2), np.float32)
    y[::SR // 4] = 1.0                       # full-scale impulses
    out, rep = fx.true_peak_limiter(y, SR, ceiling_db=-1.5)
    assert am.true_peak(out, SR) <= -1.45, am.true_peak(out, SR)
    assert rep["min_gain_db"] < -1.0


def test_limiter_leaves_quiet_material_alone():
    y = _bed(2.0)
    y *= 0.02
    out, rep = fx.true_peak_limiter(y, SR, ceiling_db=-1.5)
    assert rep["n_limited"] == 0
    assert np.array_equal(out, y)


# ---- resonance tamer -------------------------------------------------------

def test_tamer_cuts_a_persistent_narrow_peak():
    y = _bed(8.0, tone_hz=2000.0, tone_amp=0.12)
    tamed, rep = fx.resonance_tame(y, SR)
    assert rep["max_cut_db"] >= 1.5, rep
    from scipy.signal import welch
    f, p0 = welch(y[:, 0], SR, nperseg=1 << 14)
    _, p1 = welch(tamed[:, 0], SR, nperseg=1 << 14)
    j = int(np.argmin(np.abs(f - 2000.0)))
    drop = 10 * np.log10(p1[j] / p0[j])
    assert drop < -1.5, drop


def test_tamer_ignores_broadband_material():
    y = _bed(8.0)
    _, rep = fx.resonance_tame(y, SR)
    assert rep["max_cut_db"] == 0.0, rep


# ---- master ----------------------------------------------------------------

def test_master_hits_lufs_and_ceiling():
    y = _bed(20.0, tone_hz=1500.0, tone_amp=0.05)
    out = fx.master(y, SR, log=None)
    m = am.analyze(out, SR)
    assert abs(m["integrated_lufs"] - am.TARGETS["lufs_target"]) <= 0.5, m
    assert m["true_peak"] <= am.TARGETS["true_peak_max"], m


def test_master_is_not_dulling_the_top_octave():
    """The old static EQ killed 8-16 kHz (-45 dB rel total on real mixes)."""
    y = _bed(6.0)
    out = fx.master(y, SR, log=None)
    ob = am.octave_balance(out, SR)
    assert ob["rel_db"]["air"] >= am.TARGETS["air_min_rel"], ob["rel_db"]


def test_master_handles_mono_and_short_input():
    y = _bed(1.0)[:, 0]
    out = fx.master(y, SR, log=None)
    assert out.ndim == 2 and out.shape[1] == 1


# ---- shimmer tame / warmth -----------------------------------------------

def _hiss_bed(seconds=8.0, seed=0):
    """Band-limited noise with a 4-6 s burst of 6-12 kHz shimmer."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = sosfilt(butter(2, [60 / (SR / 2), 4000 / (SR / 2)], btype="band",
                       output="sos").astype(float), rng.normal(0, 1, n))
    hiss = sosfilt(butter(2, [6000 / (SR / 2), 12000 / (SR / 2)], btype="band",
                           output="sos"), rng.normal(0, 1, n))
    x = x / np.sqrt((x ** 2).mean()) * 0.15
    b = int(4.0 * SR)
    x[b:b + int(2.0 * SR)] += hiss[b:b + int(2.0 * SR)] / \
        np.sqrt((hiss ** 2).mean()) * 0.15
    return np.stack([x, x], 1).astype(np.float32)


def _band_db(y, lo, hi):
    from scipy.signal import welch
    f, p = welch(y.mean(axis=1), SR, nperseg=1 << 14)
    return 10 * np.log10(p[(f >= lo) & (f <= hi)].sum() + 1e-20)


def test_shimmer_tame_ducks_only_the_hiss_burst():
    y = _hiss_bed()
    out, rep = fx.shimmer_tame(y, SR, amount=1.0)
    assert rep["max_cut_db"] > 1.0, rep
    # the burst (2 s at 5 s) gets quieter in 6-12 kHz ...
    b0 = _band_db(y[4 * SR:6 * SR], 6000, 12000) - _band_db(y[4 * SR:6 * SR], 200, 2000)
    b1 = _band_db(out[4 * SR:6 * SR], 6000, 12000) - _band_db(out[4 * SR:6 * SR], 200, 2000)
    assert b1 < b0 - 1.0, (b0, b1)
    # ... and the clean part is left (almost) alone
    c0 = _band_db(y[:2 * SR], 6000, 12000) - _band_db(y[:2 * SR], 200, 2000)
    c1 = _band_db(out[:2 * SR], 6000, 12000) - _band_db(out[:2 * SR], 200, 2000)
    assert abs(c1 - c0) < 1.0, (c0, c1)


def test_shimmer_tame_is_idle_on_a_stationary_spectrum():
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(5)
    n = int(6.0 * SR)
    body = sosfilt(butter(2, [60 / (SR / 2), 4000 / (SR / 2)], btype="band",
                          output="sos"), rng.normal(0, 1, n))
    hiss = sosfilt(butter(2, [6000 / (SR / 2), 12000 / (SR / 2)], btype="band",
                          output="sos"), rng.normal(0, 1, n))
    x = body / np.sqrt((body ** 2).mean()) * 0.15 + \
        hiss / np.sqrt((hiss ** 2).mean()) * 0.05
    y = np.stack([x, x], 1).astype(np.float32)
    out, rep = fx.shimmer_tame(y, SR, amount=1.0)
    # the hiss burst is present the whole time -> the median ratio IS the burst,
    # so there is no excess over it
    assert rep["max_cut_db"] < 2.0, rep


def test_warmth_is_a_noop_at_zero():
    y = _hiss_bed(seconds=2.0)
    assert np.array_equal(fx.warmth(y, SR, amount=0.0), y)


def test_warmth_adds_harmonics():
    t = np.arange(int(2 * SR)) / SR
    sine = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    y = np.stack([sine, sine], 1)
    out = fx.warmth(y, SR, amount=1.0)

    def tone_db(sig, hz):
        sp = np.abs(np.fft.rfft(sig.mean(axis=1))) / len(sig)
        f = np.fft.rfftfreq(len(sig), 1.0 / SR)
        return 20 * np.log10(sp[np.argmin(np.abs(f - hz))] + 1e-12)
    assert tone_db(out, 600) > tone_db(y, 600) + 20, "no 3rd harmonic"
    assert tone_db(out, 400) > tone_db(y, 400) + 20, "no 2nd harmonic"


def test_warmth_darkens_the_top():
    y = _hiss_bed(seconds=4.0)
    out = fx.warmth(y, SR, amount=1.0)
    before = _band_db(y, 8000, 16000) - _band_db(y, 200, 2000)
    after = _band_db(out, 8000, 16000) - _band_db(out, 200, 2000)
    assert after < before, (before, after)


def test_master_with_shimmer_and_warmth_still_hits_the_targets():
    y = _hiss_bed(seconds=12.0)
    out = fx.master(y, SR, cfg={"shimmer_tame": 1.0, "warmth": 1.0}, log=None)
    m = am.analyze(out, SR, with_resonance=False)
    assert abs(m["integrated_lufs"] - am.TARGETS["lufs_target"]) <= 0.5, m
    assert m["true_peak"] <= am.TARGETS["true_peak_max"], m


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"{len(fns)} audio-chain checks passed")
