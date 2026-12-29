"""High-contrast transitions: contrast detection + reverse-reverb swell.

No GPU.  python test_contrast.py  or  pytest test_contrast.py
"""
import numpy as np
from scipy.signal import butter, sosfilt

import mix

SR = 44100
BPM = 120.0
BARS = 8


def _loop(bright=False, seed=0):
    """A dark (low-passed) or bright (high-passed) noise loop."""
    rng = np.random.default_rng(seed)
    n = mix.bars_to_samples(BARS, BPM) * 2
    x = rng.normal(0, 1, n).astype(np.float32)
    sos = butter(4, (6000.0 if bright else 400.0) / (SR / 2),
                 btype="high" if bright else "low", output="sos")
    x = sosfilt(sos, x).astype(np.float32)
    x *= 0.1 / max(float(np.sqrt((x ** 2).mean())), 1e-9)
    return np.stack([x, x], 1)


def test_contrast_gate_uses_the_audio_to_audio_noise_level():
    """The gate is the init noise the generation actually used (1 - strength):
    low strength / high noise = a big departure from the parent."""
    import types
    import dj

    def slots(*pairs):   # (strength, noise_level)
        return [types.SimpleNamespace(index=i, strength=st, noise_level=nl)
                for i, (st, nl) in enumerate(pairs)]

    # absolute threshold: recorded noise wins over the planned strength
    assert dj.contrast_from_noise(slots((0.45, None), (0.45, 0.7)), 0.55) == [True]
    assert dj.contrast_from_noise(slots((0.45, None), (0.4, 0.15)), 0.55) == [False]
    # planned-only fallback (no noise_level recorded) and parentless slot
    assert dj.contrast_from_noise(slots((0.45, None), (0.75, None)), 0.55) == [False]
    assert dj.contrast_from_noise(slots((0.75, None), (None, None)), 0.55) == [True]
    # default (threshold None) is relative: top 10% of this mix's levels
    many = slots(*[(0.75, round(0.1 + 0.01 * i, 2)) for i in range(20)])
    flags = dj.contrast_from_noise(many)
    assert len(flags) == 19, flags          # one per transition (levels[1:])
    assert sum(flags) == 2, flags          # round(19 * 0.10)
    assert flags == [False] * 17 + [True, True]   # the two noisiest


def test_swell_peaks_near_its_end_and_has_the_asked_shape():
    b = _loop(True, 2)
    n = int(2.0 * SR)
    sw = mix.reverse_reverb_swell(b, SR, n, rng=np.random.default_rng(0))
    assert sw.shape == (n, 2)
    # rises into the cut: the last half is louder than the first half
    half = n // 2
    assert (sw[half:] ** 2).mean() > (sw[:half] ** 2).mean() * 2.0
    # last 5 ms faded to (near) zero so there is no click into the downbeat
    assert np.abs(sw[-64:]).max() < np.abs(sw[-int(0.05 * SR):]).max() * 0.5


def test_contrast_transition_keeps_timing_and_hard_starts_the_loop():
    a, b = _loop(False, 1), _loop(True, 2)
    plain = mix.assemble([a, b], [BPM, BPM], xfade_bars=4)
    cut = len(a) - mix.bars_to_samples(4, BPM)
    ct = mix.assemble([a, b], [BPM, BPM], xfade_bars=4, contrast=[True],
                      seed=1, swell_beats=4.0)
    assert plain.shape == ct.shape
    # hard cut: the incoming loop starts at full level, sample-exact
    assert np.allclose(ct[cut:cut + 4000], b[:4000], atol=1e-6)
    # the swell is present only in the window before the cut: compare against
    # the same hard-cut transition with the swell silenced
    no_swell = mix.assemble([a, b], [BPM, BPM], xfade_bars=4, contrast=[True],
                            seed=1, swell_rel_db=-200.0, swell_beats=4.0)
    w = int(60.0 / BPM * SR * 0.5)
    assert (ct[cut - w:cut] ** 2).mean() > (no_swell[cut - w:cut] ** 2).mean() * 1.01
    assert np.allclose(ct[cut:], no_swell[cut:])
    assert np.allclose(ct[:cut - int(4.1 * 60.0 / BPM * SR)], no_swell[:cut - int(4.1 * 60.0 / BPM * SR)])


def test_contrast_off_is_identical_to_the_old_path():
    a, b = _loop(False, 1), _loop(True, 2)
    p1 = mix.assemble([a, b], [BPM, BPM], xfade_bars=4)
    p2 = mix.assemble([a, b], [BPM, BPM], xfade_bars=4, contrast=None)
    p3 = mix.assemble([a, b], [BPM, BPM], xfade_bars=4, contrast=[False])
    assert np.array_equal(p1, p2) and np.array_equal(p1, p3)


def test_contrast_flags_length_must_match():
    a = _loop(False, 1)
    try:
        mix.assemble([a, a], [BPM, BPM], xfade_bars=4, contrast=[True, False])
    except ValueError:
        return
    raise AssertionError("expected ValueError on a bad contrast list")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("\nall contrast checks passed")
