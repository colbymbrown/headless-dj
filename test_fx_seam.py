"""Seam-wash checks (no GPU).   python test_fx_seam.py   or   pytest test_fx_seam.py

The wash must fire on a hard level drop at a tile join and stay silent on a
steady join -- that drop gate is the whole safety mechanism.
"""
import types

import numpy as np

import fx
import mix

BPM = 128.0
BARS = 16
PLAYS = 2


def _slot(loop_bars=BARS, tiled_bars=None, camelot="8A"):
    return types.SimpleNamespace(loop_bars=loop_bars, tiled_bars=tiled_bars,
                                 camelot=camelot)


def test_seams_land_on_tile_boundaries():
    """plays=2 -> one interior join per loop, at the loop_bars boundary."""
    L = mix.bars_to_samples(BARS, BPM)
    taper = mix.bars_to_samples(4, BPM)
    loops = [np.zeros((PLAYS * L, 2), np.float32) for _ in range(2)]
    m = fx.compute_markers(loops, [BPM, BPM], [_slot(), _slot()], xfade_bars=4)
    # loop 0's join at L; loop 1's at its own offset+L. The final join (== the
    # mix end) is excluded, and the crossfade-covered transition is not a seam.
    assert m["seams"] == [L, 2 * L - taper + L], m["seams"]


def test_tiled_bars_shorten_the_seam_period():
    """Silence fallback (tiled_bars=8) -> joins every 8 bars, not every 16."""
    L8 = mix.bars_to_samples(8, BPM)
    loops = [np.zeros((PLAYS * 2 * L8, 2), np.float32)]
    m = fx.compute_markers(loops, [BPM], [_slot(tiled_bars=8)], xfade_bars=4)
    assert m["seams"] == [L8, 2 * L8, 3 * L8], m["seams"]


def test_seam_drop_db_signs():
    y = np.ones((10000, 2), np.float32)
    s = 5000
    assert abs(fx.seam_drop_db(y, s)) < 0.01          # flat -> no change
    y[s:] *= 0.1                                      # 20 dB down after the join
    assert abs(fx.seam_drop_db(y, s) - 20.0) < 0.5
    y[:s] *= 10                                       # 40 dB down after the join
    assert fx.seam_drop_db(y, s) > 39.0


def _mix_with_join(drop_db):
    """Two 2x-loops; loop 0 drops by drop_db at its interior join (sample L)."""
    L = mix.bars_to_samples(BARS, BPM)
    rng = np.random.default_rng(0)
    loops = [rng.normal(0, 0.2, (PLAYS * L, 2)).astype(np.float32)
             for _ in range(2)]
    if drop_db:
        loops[0][L:] *= 10.0 ** (-drop_db / 20.0)
    y = mix.assemble(loops, [BPM, BPM], xfade_bars=4)
    return y, loops, [_slot(), _slot()]


def _run(y, loops, slots):
    cfg = dict(fx.DEFAULTS, p_echo=0.0, p_reverb=0.0, phaser_prob=0.0,
               reverb_before_key_change=False)
    logged = []
    fx.fx(y, loops, [BPM, BPM], slots, 4, cfg=cfg, log=logged.append)
    return [msg for msg in logged if "seam" in msg]


def test_wash_fires_on_a_drop():
    y, loops, slots = _mix_with_join(drop_db=24.0)
    assert _run(y, loops, slots), "expected a seam wash at the 24 dB join"


def test_no_wash_on_a_steady_join():
    y, loops, slots = _mix_with_join(drop_db=0.0)
    assert not _run(y, loops, slots), "a steady join must not be washed"


def test_wash_lifts_the_quiet_side():
    y, loops, slots = _mix_with_join(drop_db=24.0)
    s = mix.bars_to_samples(BARS, BPM)
    cfg = dict(fx.DEFAULTS, p_echo=0.0, p_reverb=0.0, phaser_prob=0.0)
    out = fx.fx(y, loops, [BPM, BPM], slots, 4, cfg=cfg, log=lambda *a: None)
    w = int(0.3 * mix.SR)
    rms = lambda z: np.sqrt((z[s:s + w] ** 2).mean())
    assert rms(out) > rms(y), (rms(y), rms(out))


def _mix_with_dip(gap_s):
    """One 2x-loop whose interior dips to near-silence for gap_s, mid-loop,
    far from any join."""
    L = mix.bars_to_samples(BARS, BPM)
    rng = np.random.default_rng(1)
    loops = [rng.normal(0, 0.2, (PLAYS * L, 2)).astype(np.float32)]
    s = int(1.5 * L)  # inside play 2, away from the tile join at L
    loops[0][s:s + int(gap_s * mix.SR)] *= 1e-4
    return y_mix(loops), loops


def y_mix(loops):
    return mix.assemble(loops, [BPM], xfade_bars=4)


def test_dip_start_found_midloop():
    y, loops = _mix_with_dip(gap_s=0.4)
    bar = fx._bar_samples(BPM)
    starts = fx._dip_starts(y, fx.DEFAULTS, bar, y.shape[0])
    assert len(starts) == 1, starts
    expected = int(1.5 * L_bar())
    assert abs(starts[0] - expected) < bar // 2, (starts[0], expected)


def L_bar():
    return mix.bars_to_samples(BARS, BPM)


def test_dip_fill_raises_the_gap_floor():
    y, loops = _mix_with_dip(gap_s=0.4)
    s = int(1.5 * L_bar())
    cfg = dict(fx.DEFAULTS, p_echo=0.0, p_reverb=0.0, phaser_prob=0.0)
    out = fx.fx(y, loops, [BPM], [_slot()], 4, cfg=cfg, log=lambda *a: None)
    w = int(0.3 * mix.SR)
    rms = lambda z: np.sqrt((z[s:s + w] ** 2).mean())
    assert rms(out) > 10 * rms(y), (rms(y), rms(out))


def test_no_dip_fill_on_steady_groove():
    rng = np.random.default_rng(2)
    loops = [rng.normal(0, 0.2, (PLAYS * L_bar(), 2)).astype(np.float32)]
    y = y_mix(loops)
    cfg = dict(fx.DEFAULTS, p_echo=0.0, p_reverb=0.0, phaser_prob=0.0)
    logged = []
    fx.fx(y, loops, [BPM], [_slot()], 4, cfg=cfg, log=logged.append)
    assert not [m for m in logged if "dip" in m], logged


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all seam checks passed")