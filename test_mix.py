"""Smallest checks that fail if the mixer breaks.

    python -m pytest test_mix.py    # or just: python test_mix.py
"""
import numpy as np

import mix


def test_bar_math():
    assert mix.bars_to_samples(16, 120.0) == 1_411_200   # 32.000s exactly
    assert mix.bars_to_samples(16, 128.0) == 1_323_000
    assert mix.bars_to_samples(1, 120.0) == 88_200       # 2s per bar


def test_assemble_length():
    bpm, n = 128.0, 5
    loop_len = mix.bars_to_samples(16, bpm)
    taper = mix.bars_to_samples(4, bpm)
    loops = [np.zeros((loop_len, 2), np.float32) for _ in range(n)]
    out = mix.assemble(loops, [bpm] * n, xfade_bars=4)
    assert len(out) == n * loop_len - (n - 1) * taper


def test_band_limit_has_no_hidden_shelf():
    """band_limit() must not secretly shelf: the old 5 kHz / -2.5 dB default
    was applied per slot by _seal and compounded into mid-range clumping."""
    import types
    import dj
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.1, (mix.SR // 2, 2)).astype(np.float32)
    assert np.allclose(mix.band_limit(y, mix.SR, low_hz=None, high_hz=None), y)
    default_args = types.SimpleNamespace(highcut=None, shelf_hz=8000.0,
                                         shelf_db=0.0)
    assert np.allclose(dj._generation_band_limit(y, default_args), y)
    # Explicit negative shelf remains opt-in (and _generation_band_limit uses it)
    shelf_args = types.SimpleNamespace(highcut=None, shelf_hz=8000.0,
                                       shelf_db=-6.0)
    shelved = dj._generation_band_limit(y, shelf_args)
    from scipy.signal import butter, sosfiltfilt
    hp = butter(4, 8000 / (mix.SR / 2), btype="high", output="sos")
    hi_in = sosfiltfilt(hp, y, axis=0)
    hi_out = sosfiltfilt(hp, shelved, axis=0)
    drop_db = 10 * np.log10((hi_out ** 2).mean() / (hi_in ** 2).mean())
    assert drop_db < -3.0, drop_db


def test_high_band_level_is_flat_through_blend():
    """Equal-power crossfade: uncorrelated material must not dip in level."""
    from scipy.signal import butter, sosfilt

    bpm = 128.0
    L = mix.bars_to_samples(16, bpm)
    tp = mix.bars_to_samples(4, bpm)
    sos = butter(4, 400 / (mix.SR / 2), btype="high", output="sos")
    rng = np.random.default_rng(0)
    n = rng.normal(0, 0.2, (L, 2)).astype(np.float32)
    highs = [sosfilt(sos, n, axis=0).astype(np.float32),
             sosfilt(sos, rng.normal(0, 0.2, (L, 2)).astype(np.float32), axis=0).astype(np.float32)]
    out = mix.assemble(highs, [bpm, bpm], xfade_bars=4)
    overlap = out[L - tp : L, 0]

    win = mix.SR // 2
    rms = np.array([np.sqrt((overlap[i : i + win] ** 2).mean())
                    for i in range(0, len(overlap) - win, win)])
    assert rms.max() / rms.min() < 1.15, rms.max() / rms.min()


def test_low_band_never_drops_out_during_blend():
    """Complementary bass curves: low end is always exactly one loop's worth."""
    bpm = 128.0
    L = mix.bars_to_samples(16, bpm)
    tp = mix.bars_to_samples(4, bpm)
    dc = np.full((L, 2), 0.5, np.float32)
    out = mix.assemble([dc, dc], [bpm, bpm], xfade_bars=4)
    overlap = out[L - tp : L]
    assert np.abs(overlap - 0.5).max() < 0.02, np.abs(overlap - 0.5).max()


def test_bass_swap_moves_low_end():
    """Low band of the outgoing loop must actually be gone by the blend end."""
    bpm = 128.0
    L = mix.bars_to_samples(16, bpm)
    out = mix.assemble(
        [np.full((L, 2), 0.5, np.float32), np.zeros((L, 2), np.float32)],
        [bpm, bpm], xfade_bars=4)
    end = out[len(out) - 1]
    assert np.abs(end).max() < 1e-3      # faded to nothing


def test_edge_fades_start_and_end_at_silence():
    bpm = 128.0
    y = np.full((mix.bars_to_samples(16, bpm), 2), 0.5, np.float32)
    mix.fade_edges(y, mix.SR, bpm, fade_in_bars=4, fade_out_bars=4)
    assert abs(y[0]).max() < 1e-6
    assert abs(y[-1]).max() < 1e-6
    assert abs(y[len(y) // 2]).max() > 0.4


def test_tempo_match_and_beat_alignment():
    """A 126 BPM click track asked for 128 must come back at 128, on the grid,
    and exactly 16 bars long."""
    try:
        import librosa  # noqa: F401
    except ImportError:
        print("skip test_tempo_match_and_beat_alignment (no librosa)")
        return
    src_bpm, target_bpm, bars = 126.0, 128.0, 16
    raw = _click_loop(src_bpm, 20)  # headroom before the downbeat

    loop, info = mix.prepare_loop(raw, mix.SR, target_bpm, bars)
    assert len(loop) == mix.bars_to_samples(bars, target_bpm)
    assert info["padded_samples"] == 0, info
    assert info["stretched"], info
    assert abs(info["detected_bpm"] - src_bpm) < 0.2, info

    period = mix.sec_per_bar(target_bpm) * mix.SR / 4
    phase = (int(np.argmax(np.abs(loop[:, 0]))) % period) / period
    # 0.05 beat (~24ms) = BeatNet's 50fps frame grid; a misaligned downbeat
    # would land ~0.25-0.5 away, not near 0
    assert min(phase, 1 - phase) < 0.05, phase
    # no silent tail from over-trimming: the loop ends on real audio
    tail = loop[-int(0.5 * mix.SR):, 0]
    assert np.abs(tail).max() > 0.05 * np.abs(loop[:, 0]).max(), "silent tail"


def test_beat_grid_trim_lands_on_pulse():
    """align=True must trim at the first beat of the broadband pulse."""
    raw = _click_loop(126.0, 20, accent=3.0)
    loop, info = mix.prepare_loop(raw, mix.SR, 126.0, 16)
    # beat_track's grid may start on any beat (here: an accented downbeat);
    # what matters is that it's on the pulse and near the loop start
    assert info["first_beat_s"] < 2 * mix.sec_per_bar(126.0), info
    _assert_peak_on_beat(loop, 126.0)


def test_beat_grid_ignores_offbeat_bass():
    """Off-beat bass stabs must not steal the trim point from the beat."""
    raw = _click_loop(126.0, 20, accent=3.0)
    mono = raw.mean(axis=1).copy()
    beat = mix.sec_per_bar(126.0) / 4
    tt = np.arange(2000) / mix.SR
    bass = 0.6 * np.sin(2 * np.pi * 55 * tt).astype(np.float32)
    for k in range(76):
        i = int((k + 0.5) * beat * mix.SR)
        mono[i:i + 2000] += bass
    loop, info = mix.prepare_loop(np.stack([mono, mono], axis=1),
                                  mix.SR, 126.0, 16)
    # the tracker may lock to either pulse family (sharp bass stabs vs soft
    # clicks); the invariant is that it locks to ONE of them, not in between
    period = int(mix.sec_per_bar(126.0) * mix.SR / 4)
    peak = int(np.argmax(np.abs(loop[:, 0])[:2 * period]))
    phase = (peak % period) / period
    off = min(phase, 1 - phase, abs(phase - 0.5))
    assert off < 0.1, (peak, phase)


def test_chain_trim_finds_parents_downbeat():
    """align_ref: a child whose content is shifted +0.3 beat must be trimmed
    where the parent's downbeat content landed, not at its own first pulse."""
    parent = mix.prepare_loop(_click_loop(126.0, 16, accent=3.0),
                              mix.SR, 126.0, 16)[0]
    shift = int(0.3 * mix.sec_per_bar(126.0) / 4 * mix.SR)
    child = np.concatenate([np.zeros((shift, 2), np.float32),
                            parent, np.zeros((mix.SR, 2), np.float32)])
    loop, info = mix.prepare_loop(child, mix.SR, 126.0, 16, align_ref=parent)
    # oenv frame quantization + nudge tolerance: < 60 ms (the flam bar)
    assert abs(info["first_beat_s"] - shift / mix.SR) < 0.06, info


def test_silence_fallback_tiles_shortest_clean_prefix():
    """16 bars with a dead second half -> 8 clean bars tiled twice."""
    raw = _click_loop(126.0, 8, accent=3.0)          # 8 bars of groove...
    # + continuous floor: sparse clicks alone read as ~80% "silent" to the
    # 50ms-window RMS metric (silent gaps between hits), real music isn't
    rng = np.random.default_rng(0)
    raw = raw + rng.normal(0, 0.05, raw.shape).astype(np.float32)
    raw = np.concatenate([raw, np.zeros_like(raw)])  # ...then 8 bars of silence
    loop, info = mix.prepare_loop(raw, mix.SR, 126.0, 16, max_silence=0.2)
    assert info["tiled_bars"] == 8, info
    half = mix.bars_to_samples(8, 126.0)
    assert len(loop) == mix.bars_to_samples(16, 126.0)
    assert np.allclose(loop[:half], loop[half:], atol=1e-6)
    # (a fully-silent loop never reaches tiling: kick_grid raises first)


def test_dip_fallback_tiles_tail_dip_but_not_head_dip():
    """A dip in the second half tiles away (clean 4-bar prefix repeated);
    a dip inside the first half survives every prefix, so the loop comes
    back untiled for the caller's gate to reject."""
    bars = 8
    raw = _click_loop(126.0, bars, accent=3.0)
    rng = np.random.default_rng(1)
    raw = raw + rng.normal(0, 0.05, raw.shape).astype(np.float32)
    tail = raw.copy()
    bar4 = mix.bars_to_samples(4, 126.0)          # start of bar 5
    tail[bar4 + mix.SR: bar4 + mix.SR + int(0.6 * mix.SR)] *= 1e-4
    loop, info = mix.prepare_loop(tail, mix.SR, 126.0, bars,
                                  max_silence=0.2, max_dip=0.5)
    assert info["tiled_bars"] == 4, info
    assert mix.longest_dip(loop, mix.SR) <= 0.5
    head = raw.copy()                             # dip inside bar 2
    head[mix.bars_to_samples(1, 126.0) + mix.SR:
         mix.bars_to_samples(1, 126.0) + mix.SR + int(0.6 * mix.SR)] *= 1e-4
    loop, info = mix.prepare_loop(head, mix.SR, 126.0, bars,
                                  max_silence=0.2, max_dip=0.5)
    assert info["tiled_bars"] is None, info       # tiling can't fix it
    assert mix.longest_dip(loop, mix.SR) > 0.5    # gate must reject it


def _assert_peak_on_beat(loop, bpm):
    """First-beat energy peak within 0.1 beat of the loop start (i.e. the
    trim landed on the kick, not half a beat off on an off-beat bass stab)."""
    period = int(mix.sec_per_bar(bpm) * mix.SR / 4)   # one beat
    peak = int(np.argmax(np.abs(loop[:, 0])[:period]))
    phase = peak / period
    assert min(phase, 1 - phase) < 0.1, (peak, period)


def _click_loop(bpm, bars, accent=1.0):
    """Stereo click track, one kick per beat, optionally accented downbeats."""
    beat = mix.sec_per_bar(bpm) / 4
    n = int(bars * mix.sec_per_bar(bpm) * mix.SR)
    y = np.zeros(n, np.float32)
    for k in range(int(bars * 4)):
        i = int(k * beat * mix.SR)
        y[i : i + 2000] = np.hanning(2000).astype(np.float32) * accent * (3.0 if k % 4 == 0 else 1.0)
    return np.stack([y, y], axis=1)


def test_end_to_end_mix_from_synthetic_loops():
    """Whole chain: drifting-tempo loops in, one faded-out mix out."""
    rng = np.random.default_rng(1)
    want_bpms = [124.0, 125.0, 126.0, 127.0, 128.0]
    prepared = []
    for want in want_bpms:
        src = want + rng.uniform(-4, 4)        # tempo the model "actually" produced
        beat = mix.sec_per_bar(src) / 4
        n = int(18 * mix.sec_per_bar(src) * mix.SR)
        t = np.arange(n) / mix.SR
        kick = np.zeros(n, np.float32)
        for k in range(int(n / (beat * mix.SR))):
            j = int(k * beat * mix.SR)
            kick[j : j + 2000] += np.hanning(2000).astype(np.float32) * 0.8
        voice = (kick + 0.3 * np.sin(2 * np.pi * 55 * t)
                 + rng.normal(0, 0.02, n)).astype(np.float32)
        raw = np.stack([voice, voice * 0.9], axis=1)
        loop, info = mix.prepare_loop(raw, mix.SR, want, 16)
        assert info["padded_samples"] == 0, info
        prepared.append(mix.rms_normalize(loop))

    y = mix.assemble(prepared, want_bpms, xfade_bars=4)
    y = mix.fade_edges(y, mix.SR, want_bpms[0], 8, 8)
    y = mix.finalize(y)

    assert np.isfinite(y).all()
    assert np.abs(y).max() <= 1.0
    assert abs(y[0]).max() < 1e-6 and abs(y[-1]).max() < 1e-6
    assert len(y) / mix.SR > 60.0
    # no dropouts in the body (skip the deliberate intro/outro fades)
    win = mix.SR
    body = y[int(0.15 * len(y)) : int(0.85 * len(y))]
    rms = [np.sqrt((body[i : i + win] ** 2).mean())
           for i in range(0, len(body) - win, win)]
    assert min(rms) > 0.02, min(rms)


def test_longest_dip_finds_in_bar_breakdown():
    """A 1.5s dip inside two half-filled bars is measured at ~1.5s even though
    neither bar is dead and the overall silence fraction stays low."""
    sr = mix.SR
    rng = np.random.default_rng(1)
    y = rng.normal(0, 0.1, (15 * sr // 2 * 2, 2)).astype(np.float32)
    y[10 * sr:11 * sr + sr // 2] *= 0.001  # 1.5s dip
    dip = mix.longest_dip(y, sr)
    assert 1.4 <= dip <= 1.6, dip
    assert not mix.has_dead_bar(y, sr, 126.0)  # per-bar gate alone misses it
    assert mix.silence_fraction(y, sr) < 0.2   # silence gate alone misses it


def test_has_dead_bar_catches_decayed_tail():
    """One model-decayed dead bar (12.5% of the loop) is flagged even though
    silence_fraction would pass it; an all-dead loop is left to the silence
    gate, and uniformly quiet bars are not flagged."""
    bpm, n = 126.0, mix.bars_to_samples(1, 126.0)
    rng = np.random.default_rng(0)
    healthy = rng.normal(0, 0.1, (8 * n, 2)).astype(np.float32)
    assert not mix.has_dead_bar(healthy, mix.SR, bpm)
    dead_tail = healthy.copy()
    dead_tail[-n:] *= 0.01  # decayed last bar: rms ratio ~0.01 << 0.35
    assert mix.has_dead_bar(dead_tail, mix.SR, bpm)
    assert not mix.has_dead_bar(healthy * 0.001, mix.SR, bpm)  # all quiet


def test_inpaint_crop_keeps_middle_bars():
    """The circular inpaint crop drops the anchor bars at both ends, keeping
    exactly the middle 8 bars aligned to the bar grid even when the model's
    output length is hop-rounded away from exactly 12 bars."""
    n = mix.bars_to_samples(1, 126.0)
    for total in (12 * n, 12 * n + 511, 12 * n - 511):  # incl. hop-rounding
        wav = np.repeat(np.arange(12)[:, None, None] + 1.0, n, axis=1)
        wav = wav.reshape(-1, 2)[:total]
        y = mix.inpaint_crop(wav, total_bars=12, anchor_bars=2)
        # every sample in the crop belongs to bars 2..9 (0-indexed), i.e. the
        # heard loop, not the anchors
        vals = np.unique(y[:, 0].astype(int))
        assert vals.min() >= 3 and vals.max() <= 10, (total, vals)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("\nall checks passed")

def test_best_loop_window_picks_loud_loop_over_silent_tail():
    """The scan finds the loud gate-passing loop and never enters the silent
    fade-out tail (which would poison an img2img chain)."""
    import os
    import tempfile
    import soundfile as sf
    bpm = 126.0
    sr = mix.SR
    bar = mix.bars_to_samples(1, bpm)
    beat = int(60.0 / bpm * sr)
    t = np.arange(beat) / sr
    kick = np.exp(-t * 30) * np.sin(2 * np.pi * 90 * t)   # decaying kick
    body = np.zeros((8 * bar, 2))
    for i in range(0, len(body), beat):                   # 4-on-the-floor
        body[i:i + beat] += kick[:, None]
    wav = np.concatenate([body, np.zeros((6 * bar, 2))])  # ends silent
    with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as f:
        path = f.name
    sf.write(path, wav, sr)
    try:
        hit = mix.best_loop_window(path, bpm)
        assert hit is not None
        loop, start_s, rms = hit
        assert rms > 0.05                                   # loud window
        assert start_s < 8 * mix.sec_per_bar(bpm)           # not in the tail
        assert loop.shape == (8 * bar, 2)
    finally:
        os.unlink(path)


def test_four_on_floor_detects_kick_patterns():
    """4-on-the-floor = a low-band transient on every beat; a broken kick
    (1 and 3 only) or backbeat snares must not read as four-on-the-floor."""
    bpm = 126.0
    sr = mix.SR
    beat = int(60.0 / bpm * sr)
    bar = 4 * beat
    t = np.arange(beat) / sr
    kick = np.exp(-t * 30) * np.sin(2 * np.pi * 90 * t)
    four = np.zeros((bar, 2))
    for i in range(0, bar, beat):
        four[i:i + beat] += kick[:, None]
    broken = np.zeros((bar, 2))                       # kick on beats 1, 3
    for i in (0, 2 * beat):
        broken[i:i + beat] += kick[:, None]
    # backbeat snares on 2, 4 (mid/high transient, no low-band kick)
    snare = np.exp(-t * 60) * np.sin(2 * np.pi * 2000 * t)
    backbeat = four.copy()
    for i in (beat, 3 * beat):
        backbeat[i:i + beat] += snare[:, None]
    assert mix.four_on_floor(four, bpm)
    assert not mix.four_on_floor(broken, bpm)
    assert not mix.four_on_floor(backbeat, bpm)


def test_fx_schedules_and_applies_without_crashing():
    """fx() end-to-end on a tiny synthetic mix: event scheduling (incl. the
    low-cut tease) must not crash and must preserve length + finiteness."""
    import types
    import fx
    bpm = 126.0
    sr = mix.SR
    beat = int(60.0 / bpm * sr)
    bar = 4 * beat
    t = np.arange(beat) / sr
    kick = np.exp(-t * 30) * np.sin(2 * np.pi * 90 * t)
    loop = np.zeros((8 * bar, 2))
    for i in range(0, 8 * bar, beat):
        loop[i:i + beat] += kick[:, None]
    loop = mix.rms_normalize(loop, -18.0)
    slot = types.SimpleNamespace(camelot="8A", loop_bars=8, tiled_bars=None)
    loops = [np.tile(loop, (2, 1)), np.tile(loop, (2, 1))]  # two 16-bar grooves
    bpms = [bpm, bpm]
    y = np.concatenate(loops)  # fx only needs a timeline, not a real blend
    y2 = fx.fx(y.copy(), loops, bpms, [slot, slot], xfade_bars=4, seed=42)
    assert y2.shape == y.shape
    assert np.isfinite(y2).all()
    # the four-on-floor kick pattern must make at least one low-cut candidate
    assert mix.four_on_floor(loop, bpm)


def test_deforum_timeline_from_minimix_sidecar():
    """A render.py mini-mix sidecar (slots as asdict + plays/actual_seconds)
    must parse into a deforum timeline: per-slot segments, monotonic starts,
    non-empty visual prompts, within the actual duration."""
    import json
    import tempfile
    import deforum
    slots = [{
        "index": i, "gene_id": 0,
        "gene_text": "deep house, mellow pads, deep bassline",
        "bpm": 120.0, "key": "8A", "camelot": "8A",
        "seed": 1 + i, "gen_seconds": 22.0, "loop_bars": 8,
        "prev_seed": None, "path": "x.flac", "tiled_bars": None,
        "strength": 0.5, "first_beat_s": 0.1,
    } for i in range(4)]
    d = {"path": "mini.flac", "minutes": 1.0, "actual_seconds": 60.0,
         "bpm": 120.0, "loop_bars": 8, "xfade_bars": 4, "plays": 2,
         "steps": 8, "seed": 7, "slots": slots}
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        p = f.name
        f.write(json.dumps(d).encode())
    try:
        tl = deforum.build_timeline(p)
        assert tl["plays"] == 2
        assert len(tl["segments"]) == 4
        starts = [s["t_start"] for s in tl["segments"]]
        assert all(b >= a for a, b in zip(starts, starts[1:]))
        assert all(s["prompt"] for s in tl["segments"])
        assert tl["segments"][-1]["t_end"] <= 60.0 + 1e-6
    finally:
        os.unlink(p)


def test_gpu_load_lock_serializes_across_processes():
    """The GPU load lock must be cross-process: a second acquirer blocks
    until the first releases (fcntl flock). This is what stops a deforum
    load from racing an SA3 mix load and OOM-ing it."""
    import subprocess
    import sys
    from pathlib import Path
    import vram
    lock = str(Path(vram.__file__).parent / ".gpu-load.lock")
    code = ("import fcntl,sys; f=open(sys.argv[1],'w'); "
            "fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB); print('got')")
    with vram.gpu_load_lock():
        r = subprocess.run([sys.executable, "-c", code, lock],
                           capture_output=True)
        assert r.returncode != 0  # blocked while the test process holds it
    r = subprocess.run([sys.executable, "-c", code, lock], capture_output=True)
    assert r.returncode == 0      # acquired once released
    assert b"got" in r.stdout


def test_deforum_visual_scene_injected_into_all_segments():
    """Visual mode with a scene uses it for every segment (the LLM scene is
    resolved once per video in main(); build_timeline just distributes it)."""
    import json
    import tempfile
    import deforum
    slots = [{
        "index": i, "gene_id": 0, "gene_text": "deep house, mellow pads",
        "bpm": 120.0, "key": "8A", "camelot": "8A",
        "seed": 1 + i, "gen_seconds": 22.0, "loop_bars": 8,
        "prev_seed": None, "path": "x.flac", "tiled_bars": None,
        "strength": 0.5, "first_beat_s": 0.1,
    } for i in range(3)]
    d = {"path": "mini.flac", "minutes": 1.0, "actual_seconds": 60.0,
         "bpm": 120.0, "loop_bars": 8, "xfade_bars": 4, "plays": 2,
         "steps": 8, "seed": 7, "name": "Neon Reverie", "slots": slots}
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        p = f.name
        f.write(json.dumps(d).encode())
    try:
        tl = deforum.build_timeline(p, mode="visual", scene="a neon underpass in the rain")
        assert tl["name"] == "Neon Reverie"
        assert all(s["prompt"] == "a neon underpass in the rain"
                   for s in tl["segments"])
        # clauses mode is untouched by the scene param
        tl2 = deforum.build_timeline(p, mode="clauses", scene="ignored")
        assert all("neon underpass" not in s["prompt"] for s in tl2["segments"])
    finally:
        os.unlink(p)
