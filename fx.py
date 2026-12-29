"""Post-render DJ effects + loudness pass.

Runs after the plain mix is compiled (assemble -> fade_edges -> finalize), inside
build_mix. Two stages, in order:
  1. fx()        - sparse, phrase-locked DJ effects via pedalboard, all high-passed.
  2. master()    - low cut -> dynamic resonance tame -> BS.1770 gain ->
                   lookahead true-peak limiter (ceiling LAST).

Design rules (from DJ-practice research):
  - Sparse + phrase-locked: effects land on bar boundaries, never sustained.
  - Rate-based (probability per phrase boundary), NOT "N per mix".
  - No clumping: never on consecutive transitions.
  - Skip gracefully: a marker that can't host an effect is left plain + logged.
  - Bass-protected: every FX goes through a 180 Hz high-pass send.
"""
from __future__ import annotations

import random

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import istft, resample_poly, stft

import mix
from pedalboard import (Pedalboard, HighpassFilter, Delay, Phaser,
                        PeakFilter, HighShelfFilter, LowShelfFilter)

SR = mix.SR
CROSSOVER_HZ = mix.CROSSOVER_HZ
BEATS_PER_BAR = mix.BEATS_PER_BAR

# Corrective EQ for AI-generated harshness. Stable Audio Open (and AI music
# models generally) over-generate in the ear's most fatiguing resonance region
# (2-8 kHz): metallic sheen around 5-8 kHz, harsh upper-mids around 2.5-3 kHz
# (the ear canal resonates at ~3 kHz -- the tinnitus frequency). These surgical
# cuts + a broad high-shelf tame it. See artefactfx.com AI-artifact guide.
EQ_DEFAULTS = {
    # DISABLED -- all gains 0 dB.  The master chain stopped using static
    # corrective EQ: 2.5/5/8 kHz cuts dulled the top octave and left the mids
    # bunched without lowering crest factor.  See resonance_tame() instead.
    "shelf_hz": 0.0,
    "shelf_db": 0.0,
    "harsh_hz": 2500.0,
    "harsh_db": 0.0,
    "harsh_q": 1.5,
    "sibil_hz": 5000.0,
    "sibil_db": 0.0,
    "sibil_q": 1.5,
    "metal_hz": 8000.0,
    "metal_db": 0.0,
    "metal_q": 2.0,
}

DEFAULTS = {
    "p_echo": 0.25,
    "p_ring": 0.01,            # rare transition ring (delay taps, no reverb)
    "ring_before_key_change": False,
    "phaser_prob": 0.02,
    "p_lowcut": 0.10,          # DJ low-cut tease: thin the kick for one bar
    "p_lowcut_floor": 0.05,    # ... on the 4th/8th bar of an 8-bar loop; the
    "lowcut_hz": 150.0,        #     floor applies when not four-on-the-floor
    "echo_out_bars": 1.0,
    "rhythm_pool": {1.0: 3, 0.75: 2, 3.0: 1, 1.5: 2},
    "echo_wet": 0.55,
    "echo_feedback": 0.5,
    "ring_wet": 0.18,          # delay-ring return on transitions
    "ring_input_bars": 2.0,
    # seam wash: fires only where the level drops hard across a tile join
    "seam_drop_db": 6.0,
    "seam_send_bars": 1.0,
    "seam_wet": 0.25,          # delay-tap wash across level drops (no reverb)
    # surprise-dip fill: in-loop breakdowns the loop gates let through
    # (< --max-dip but still audible dead air). Repairs, not effects:
    # deterministic, no probability, one fill per detected dip.
    "dip_win_s": 0.02,          # 20 ms: 50 ms windows made a 0.2 s dip depend
                                # on window alignment (caught 2 of 11 times)
    "dip_rel_db": -22.0,        # silence = this far below the mix's median
    "dip_thresh_db": -38.0,     # kept for reference; no longer used
    "dip_min_s": 0.16,
    "dip_echo_wet": 0.5,
    "phaser_wet": 0.30,
    "phaser_rate": 0.4,
}


def _bar_samples(bpm):
    return int(mix.sec_per_bar(bpm) * SR)


def compute_markers(loops, bpms, slots, xfade_bars):
    """Phrase-locked markers on the compiled timeline."""
    n = len(loops)
    if isinstance(xfade_bars, (list, tuple)):
        taper = [mix.bars_to_samples(xfade_bars[i], bpms[i + 1])
                 for i in range(n - 1)]
    else:
        taper = [mix.bars_to_samples(xfade_bars, bpms[i + 1])
                 for i in range(n - 1)]
    offsets = [0]
    for i in range(n - 1):
        offsets.append(offsets[-1] + len(loops[i]) - taper[i])
    transitions = [offsets[i + 1] - taper[i] for i in range(n - 1)]
    key_changes = [offsets[i] for i in range(1, n)
                   if i < len(slots) and slots[i].camelot != slots[i - 1].camelot]
    # Tile joins: a groove repeats every sub-loop period -- `loop_bars`, or the
    # shorter `tiled_bars` period when prepare_loop's silence fallback tiled a
    # prefix. Only joins inside the loop's exclusive (non-crossfaded) span, so a
    # join is never mistaken for the transition the crossfade already covers.
    seams = []
    for i in range(n):
        if i >= len(slots):
            continue
        period_bars = getattr(slots[i], "tiled_bars", None) or slots[i].loop_bars
        period = mix.bars_to_samples(period_bars, bpms[i])
        if period <= 0:
            continue
        exclusive_end = offsets[i] + len(loops[i]) - (taper[i] if i < n - 1 else 0)
        seams.extend(range(offsets[i] + period, exclusive_end, period))
    return {
        "offsets": offsets, "taper": taper, "transitions": transitions,
        "key_changes": key_changes, "seams": seams,
    }


def _highpass_seg(seg):
    return np.asarray(
        Pedalboard([HighpassFilter(cutoff_frequency_hz=CROSSOVER_HZ)])(seg, SR),
        dtype=np.float32)


def seam_drop_db(y, s, win_s=0.15):
    """Level change across a join, in dB: RMS just before s vs just after.
    Positive = the audio drops at the seam (the loud side rings into the quiet)."""
    w = int(win_s * SR)
    before = y[max(0, s - w):s].astype(np.float64)
    after = y[s:s + w].astype(np.float64)
    if len(before) < w // 2 or len(after) < w // 2:
        return 0.0
    rb = np.sqrt(np.mean(before ** 2))
    ra = np.sqrt(np.mean(after ** 2))
    return float(20.0 * np.log10((rb + 1e-9) / (ra + 1e-9)))


def _jitter(base, rng, frac, lo, hi):
    """Vary `base` by +/-frac (uniform), clamped to [lo, hi]."""
    return float(np.clip(base * (1.0 + rng.uniform(-frac, frac)), lo, hi))


def _ring_tail(effect, send, sr=SR, block=22050, noise_floor=1e-4):
    """Send library-style: feed `send` into `effect` with reset=False (state
    preserved), then keep flushing the effect with silence so its internal
    feedback/decay keeps ringing out until it falls below the noise floor.
    Returns the full wet output (dry-pass + tail)."""
    wet = []
    # feed the dry send in place (preserving effect state)
    n = send.shape[0]
    for j in range(0, n, block):
        chunk = np.ascontiguousarray(send[j:j + block])
        wet.append(effect.process(chunk, sr, reset=False))
    # flush the ringing tail with silence
    silence = np.zeros((block, send.shape[1]), dtype=np.float32)
    for _ in range(64):
        c = effect.process(silence, sr, reset=False)
        wet.append(c)
        if float(np.abs(c).max()) < noise_floor:
            break
    return np.concatenate(wet, axis=0)


def fx(y, loops, bpms, slots, xfade_bars, cfg=None, seed=None, log=print):
    """Apply the FX program to the compiled mix y (samples, 2). Returns y_fx.

    Args:
      y          : compiled mix (after assemble+fade).
      loops      : the prepared loop arrays used by assemble (for markers).
      bpms       : per-loop bpm, same order as loops.
      slots      : Slot objects (for camelot key-change markers).
      xfade_bars : blend width in bars.
    """
    cfg = cfg if cfg is not None else DEFAULTS
    rng = random.Random(seed) if seed is not None else random.Random()
    # Tempo is fixed across the mix; bar length in samples at that tempo.
    mix_bpm = bpms[0] if bpms else 120.0
    bar = _bar_samples(mix_bpm)
    m = compute_markers(loops, bpms, slots, xfade_bars)
    total = y.shape[0]
    events = _schedule_events(m, cfg, rng, total, bar, y, loops, bpms, slots)
    out = y.copy()
    for kind, s in events:
        res = _apply(out, kind, s, cfg, rng, bar, mix_bpm)
        if res is not None:
            out = res
            log(f"fx: {kind} @ {s / SR:.1f}s")
    return out


def _dip_starts(y, cfg, bar, total):
    """Starts of near-silence runs away from the edge fades: in-loop
    breakdowns that survive the loop gates (shorter than --max-dip, so they
    were accepted, but still cut to dead air mid-groove). Includes dips at
    tile joins that the seam wash skipped (no hard drop across the join
    sample). Spacing against already-scheduled events happens in
    _schedule_events.

    RMS is measured over a `dip_win_s` window on a 1/4-window hop: with
    window-aligned 50 ms blocks a 0.2 s dip registered in only 2 of 11
    alignments, so real holes went uncovered.  "Silence" is relative to the
    mix's own median window level (the assembled mix is peak-normalised
    before this runs, so an absolute dBFS threshold landed differently in
    every mix).
    """
    win = max(4, int(cfg["dip_win_s"] * SR))
    hop = max(1, win // 4)
    p = (y.astype(np.float64) ** 2).mean(axis=1)
    if len(p) <= win:
        return []
    c = np.concatenate([[0.0], np.cumsum(p)])
    n = (len(p) - win) // hop + 1
    idx = np.arange(n) * hop
    rms = np.sqrt((c[idx + win] - c[idx]) / win)
    thresh = float(np.median(rms)) * 10.0 ** (cfg.get("dip_rel_db", -24.0) / 20.0)
    below = rms < thresh
    edge = bar // hop
    below[:min(n, edge)] = False
    below[max(0, n - edge):] = False
    min_run = max(1, int(round(cfg["dip_min_s"] * SR / hop)))
    starts, i = [], 0
    while i < n:
        if below[i]:
            j = i
            while j < n and below[j]:
                j += 1
            if j - i >= min_run:
                starts.append(int(i * hop))
            i = j
        else:
            i += 1
    return starts


def _schedule_events(m, cfg, rng, total, bar, y, loops, bpms, slots):
    events = []
    last = -10 ** 9

    def far(s):
        return abs(s - last) > bar

    # echo-out at a fraction of transitions (sparser)
    for s in m["transitions"]:
        if far(s) and rng.random() < cfg["p_echo"]:
            events.append(("echo", s)); last = s
    # delay ring before key change (if enabled) + rare on transitions
    for s in m["key_changes"]:
        if cfg.get("ring_before_key_change", False) and far(s):
            events.append(("ring", s)); last = s
    for s in m["transitions"]:
        if far(s) and rng.random() < cfg["p_ring"]:
            events.append(("ring", s)); last = s
    # phaser, rare
    for s in m["offsets"]:
        if far(s) and rng.random() < cfg["phaser_prob"]:
            events.append(("phaser", s)); last = s
    # DJ low-cut tease: high-pass the 4th and/or 8th bar of each 8-bar loop
    # so the kick body vanishes for a bar, then the next downbeat slams the
    # bass back in -- the momentum pump. Each candidate rolls independently
    # ("and/or"), boosted on four-to-the-floor patterns where the cut reads
    # clearest. Shared `last` spacing keeps it off an already-decorated bar.
    n_loops = len(loops)
    for i in range(n_loops):
        if i >= len(slots):
            continue
        period_bars = getattr(slots[i], "tiled_bars", None) or slots[i].loop_bars
        if period_bars < 8 or period_bars != slots[i].loop_bars:
            continue  # silence-fallback tiling broke the 8-bar grid
        p = cfg["p_lowcut"] if mix.four_on_floor(loops[i], bpms[i]) \
            else cfg["p_lowcut_floor"]
        period = mix.bars_to_samples(period_bars, bpms[i])
        n_tiles = max(1, len(loops[i]) // period)
        for k in range(n_tiles):
            base = m["offsets"][i] + k * period
            for off_bars in (3, 7):  # 4th and 8th bar of the 8-bar loop
                s = base + mix.bars_to_samples(off_bars, bpms[i])
                if far(s) and rng.random() < p:
                    events.append(("lowcut", s)); last = s
    # seam wash: only where the level drops hard across a tile join. The drop
    # gate is what makes this safe to leave on -- a steady repeated groove shows
    # no drop, so it never fires; only joins that actually fall away get washed.
    last_seam = -10 ** 9
    for s in m.get("seams", []):
        if s - last_seam > bar and seam_drop_db(y, s) > cfg["seam_drop_db"]:
            events.append(("seam", s)); last_seam = s
    # surprise-dip fill: deterministic, always fires (repair, not effect);
    # uses the shared `last` spacing so a dip within a bar of an already
    # scheduled echo/ring/seam event is left to it instead of double-filled
    for s in _dip_starts(y, cfg, bar, total):
        if far(s):
            events.append(("dip", s)); last = s
    events.sort(key=lambda e: e[1])
    return [e for e in events if 0 <= e[1] < total]


def _apply(y, kind, s, cfg, rng, bar, bpm):
    if kind == "echo": return _echo(y, s, cfg, rng, bpm)
    if kind == "ring": return _ring(y, s, cfg, rng, bar)
    if kind == "seam": return _seam_wash(y, s, cfg, bar)
    if kind == "dip": return _dip_fill(y, s, cfg, bpm)
    if kind == "phaser": return _phaser(y, s, cfg)
    if kind == "lowcut": return _lowcut(y, s, cfg, bar)
    return None


def _dip_fill(y, s, cfg, bpm):
    """Fill an in-loop dip: 1-beat echo taps from the bar before it land
    inside the gap (a wet-only delay tail is too quiet to lift a -45 dB
    floor), plus the seam wash as a smoothing bed. Deterministic repair:
    no rng, no probability."""
    bar = _bar_samples(bpm)
    out = _seam_wash(y, s, cfg, bar)
    if out is None:
        out = y
    send_n = int(cfg.get("seam_send_bars", 1.0) * bar)
    start = max(0, s - send_n)
    send = _highpass_seg(out[start:s])
    if send.shape[0] < SR * 0.05:
        return out
    effect = Delay(delay_seconds=max(0.02, min(60.0 / bpm, 2.0)),
                   feedback=0.45, mix=1.0)
    wet = _ring_tail(effect, send)
    out = out.copy()
    end = min(out.shape[0], start + wet.shape[0])
    out[start:end] += cfg["dip_echo_wet"] * wet[:end - start]
    return out


def _echo(y, s, cfg, rng, bpm):
    bar = _bar_samples(bpm)
    start = max(0, s - int(cfg["echo_out_bars"] * bar))
    seg = y[start:s]
    if seg.shape[0] < SR * 0.1:
        return None
    beat = 60.0 / bpm
    mults = [m for m, _ in cfg["rhythm_pool"].items()]
    wts = [w for _, w in cfg["rhythm_pool"].items()]
    mult = rng.choices(mults, weights=wts, k=1)[0]
    delay_sec = max(0.02, min(mult * beat, 2.0))
    hp = _highpass_seg(seg)  # bass-protected send
    effect = Delay(delay_seconds=delay_sec, feedback=cfg["echo_feedback"], mix=1.0)
    wet = _ring_tail(effect, hp)  # send + flush -> decaying taps
    out = y.copy()
    nseg = seg.shape[0]
    # cap wet to what remains in the mix after start
    wet = wet[: y.shape[0] - start]
    # dry window: blend wet echo over the first nseg samples
    m = min(nseg, wet.shape[0])
    out[start:start + m] += cfg["echo_wet"] * wet[:m]
    # trailing echo taps (feedback ring) extend past the dry window
    if wet.shape[0] > nseg:
        n_tail = min(wet.shape[0] - nseg, y.shape[0] - (start + nseg))
        out[start + nseg:start + nseg + n_tail] += \
            cfg["echo_wet"] * wet[nseg:nseg + n_tail]
    return out


def _ring(y, s, cfg, rng, bar):
    # Delay-ring send/return (replaces the old algorithmic reverb; the chain
    # stays dry). Send the material in the window right before s into a short
    # feedback delay (reset=False so state persists), then flush with silence
    # so the taps ring out. The wet signal fades in over the first bar to
    # smooth the onset and returns at ring_wet.
    in_bars = max(0.5, cfg.get("ring_input_bars", 2.0))
    seg = y[max(0, s - int(in_bars * bar)):s]
    if seg.shape[0] < SR * 0.1:
        return None
    hp = _highpass_seg(seg)
    beat_s = bar / (4.0 * SR)
    effect = Delay(delay_seconds=max(0.02, min(0.75 * beat_s, 2.0)),
                   feedback=cfg["echo_feedback"], mix=1.0)
    wet = _ring_tail(effect, hp)  # send + flush -> decaying taps
    wet = wet[: y.shape[0] - s]
    if wet.shape[0] == 0:
        return None
    # fade the wet in over the first bar to avoid an abrupt slam
    fade_n = min(int(1.0 * bar), wet.shape[0])
    if fade_n > 0:
        wet[:fade_n] *= np.linspace(0.0, 1.0, fade_n)[:, None]
    out = y.copy()
    end = min(y.shape[0], s + wet.shape[0])
    out[s:end] += cfg["ring_wet"] * wet[: end - s]
    return out


def _seam_wash(y, s, cfg, bar):
    """Delay-tap wash across a join where the level drops hard (replaces the
    old reverb wash). The pre-seam send is run through a short feedback delay
    and its taps laid back across the join, so the loud side keeps ringing
    into the quiet side instead of cutting dead. Laid in from
    `seam_send_bars` before the join (not from the join itself, as _ring
    does) and without _ring's one-bar fade-in -- a drop should be filled from
    the seam, not ramped into. High-passed, so the downbeat kick stays dry."""
    n = int(cfg.get("seam_send_bars", 1.0) * bar)
    send = _highpass_seg(y[max(0, s - n):s])
    if send.shape[0] < SR * 0.05:
        return None
    beat_s = bar / (4.0 * SR)
    effect = Delay(delay_seconds=max(0.02, min(0.5 * beat_s, 1.5)),
                   feedback=cfg["echo_feedback"], mix=1.0)
    wet = _ring_tail(effect, send)
    out = y.copy()
    start = max(0, s - n)
    end = min(y.shape[0], start + wet.shape[0])
    out[start:end] += cfg.get("seam_wet", 0.35) * wet[: end - start]
    return out


def _phaser(y, s, cfg):
    seg = y[s:]
    if seg.shape[0] < SR * 0.5:
        return None
    hp = _highpass_seg(seg)
    board = Pedalboard([Phaser(rate_hz=cfg["phaser_rate"], depth=0.6)])
    wet = np.asarray(board(hp, SR), dtype=np.float32)
    wet = wet[:seg.shape[0]]
    out = y.copy()
    out[s:] = seg + cfg["phaser_wet"] * wet
    return out


def _lowcut(y, s, cfg, bar):
    """One-bar DJ low cut: high-pass the bar so the kick body vanishes
    (groove stays), then the next downbeat slams the bass back in. Snaps
    in/out on the bar boundaries with a 3 ms edge fade against clicks."""
    seg = y[s:s + bar]
    if seg.shape[0] < SR * 0.1:
        return None
    hp = np.asarray(Pedalboard([
        HighpassFilter(cutoff_frequency_hz=cfg["lowcut_hz"])])(seg, SR),
        dtype=np.float32)
    n = min(int(0.003 * SR), hp.shape[0] // 2)
    if n > 0:
        hp[:n] *= np.linspace(0.0, 1.0, n)[:, None]
        hp[-n:] *= np.linspace(1.0, 0.0, n)[:, None]
    out = y.copy()
    out[s:s + hp.shape[0]] = hp
    return out


# -------------------------------------------------------------- mastering ---
# Order matters: the true-peak ceiling must be the LAST thing that touches
# sample values.  See garden-audio-safety-chain.md for the measurements that
# drove this design (the old chain's limiter threshold sat at +0.28 dBFS, so
# pedalboard's Limiter normalised *up* to it and nothing enforced the ceiling).
#
#   1. sub-bass low cut (zero phase)      -- before anything measures level
#   2. dynamic resonance tame             -- constant-Q notch only where a
#                                            narrow peak sticks out; replaces
#                                            the static 2.5/5/8 kHz cuts
#   3. gain to target integrated loudness -- BS.1770-4, via audio_metrics
#   4. lookahead true-peak limiter        -- 4x oversampled detection,
#                                            ceiling -1.5 dBTP
#   5. guard                              -- logged, headroom only

MASTER_DEFAULTS = {
    "target_lufs": -16.0,     # ordinary streaming-ish level, not -14 hot
    "true_peak_db": -1.5,     # dBTP ceiling (4x oversampled)
    "lookahead_ms": 5.0,
    "release_ms": 80.0,
    "lowcut_hz": 40.0,
    "tame": True,
    "shimmer_tame": 0.0,      # 0..1 dynamic 4-14 kHz rider (codec shimmer)
    "warmth": 0.0,            # 0..1 tape-ish rolloff + saturation + body
    "tamer": {
        "n_fft": 2048,
        "hop": 512,
        "block_s": 20.0,
        "overlap_s": 0.25,
        "f_lo": 300.0,
        "f_hi": 12000.0,
        "excess_db": 12.0,     # peak above the baseline before it is cut;
                               # 9 dB / Q4 / 1/2-oct dulled real tracks
                               # (centroid 486 -> 383 Hz on g28_darkcore)
        "max_cut_db": 4.0,
        "q": 8.0,              # notch width in Q (8 keeps the notch narrow)
        "release_ms": 120.0,
        "time_smooth_s": 0.5,  # magnitude is averaged this long before the
                               # excess test: a resonance persists, a noisy
                               # frame's Rayleigh spike does not
        "smooth_oct": 0.25,    # baseline smoothing width: narrower = the
                               # baseline follows broad spectral shape, so
                               # only narrow peaks register as excess
        "baseline_excerpts": 24,
    },
}


def corrective_eq(y, sr, cfg=None):
    """Legacy static EQ -- DISABLED (EQ_DEFAULTS is all 0 dB, master() never
    calls this).

    Kept only because older experiments referenced it.  Static cuts at 2.5 /
    5 / 8 kHz were what made the mixes lo-fi and mid-bunched without lowering
    crest factor, which is the thing that actually irritates.  Use the
    dynamic resonance tamer instead.
    """
    cfg = cfg if cfg is not None else EQ_DEFAULTS
    filters = []
    if cfg.get("shelf_hz", 0.0) > 0:  # 0.0 disables the shelf
        filters.append(HighShelfFilter(cutoff_frequency_hz=cfg["shelf_hz"],
                                       gain_db=cfg["shelf_db"]))
    filters += [
        PeakFilter(cutoff_frequency_hz=cfg["harsh_hz"],
                   gain_db=cfg["harsh_db"], q=cfg["harsh_q"]),
        PeakFilter(cutoff_frequency_hz=cfg["sibil_hz"],
                   gain_db=cfg["sibil_db"], q=cfg["sibil_q"]),
        PeakFilter(cutoff_frequency_hz=cfg["metal_hz"],
                   gain_db=cfg["metal_db"], q=cfg["metal_q"]),
    ]
    return np.asarray(Pedalboard(filters)(y, sr), dtype=np.float32)


# ---- frequency grid: FFT bins <-> constant-Q log axis ----------------------

def _log_grid(sr, n_fft, f_lo, f_hi, res_per_oct=96):
    """Maps between linear FFT bins and a constant-Q log grid."""
    df = sr / float(n_fft)
    n_bins = n_fft // 2 + 1
    n_log = int(np.ceil(np.log2(f_hi / f_lo) * res_per_oct)) + 1
    lg = f_lo * 2.0 ** (np.arange(n_log) / float(res_per_oct))
    bin_of_log = np.clip(np.round(lg / df).astype(int), 0, n_bins - 1)
    f_bins = np.arange(n_bins) * df
    log_of_bin = np.clip(np.searchsorted(lg, f_bins), 0, n_log - 1)
    in_range = (f_bins >= f_lo) & (f_bins <= f_hi)
    return lg, bin_of_log, log_of_bin, in_range, res_per_oct


def _long_term_log_spectrum(y, sr, tcfg):
    """Median log10 magnitude per log-frequency point, smoothed over
    `smooth_oct` -- the baseline the tamer measures excursions against."""
    n_fft, hop = tcfg["n_fft"], tcfg["hop"]
    _, bin_of_log, _, _, rpo = _log_grid(sr, n_fft, tcfg["f_lo"], tcfg["f_hi"])
    mono = y.mean(axis=1) if y.ndim > 1 else y
    n = len(mono)
    if n < n_fft * 2:
        return None
    win = np.hanning(n_fft).astype(np.float32)
    n_ex = max(1, int(tcfg.get("baseline_excerpts", 24)))
    seg_len = int(min(n, max(n_fft * 8, n / n_ex)))
    n_starts = max(1, int(np.ceil((n - seg_len) / max(seg_len, 1))) + 1)
    starts = np.linspace(0, max(0, n - seg_len), num=min(n_ex, n_starts)).astype(int)
    frames = []
    for s in starts:
        seg = mono[s:s + seg_len]
        if len(seg) < n_fft:
            continue
        k = 1 + (len(seg) - n_fft) // hop
        if k < 1:
            continue
        idx = np.arange(n_fft)[None, :] + hop * np.arange(k)[:, None]
        mag = np.abs(np.fft.rfft(seg[idx] * win, axis=1)) / float(win.sum())
        tf = max(1, int(round(tcfg.get("time_smooth_s", 0.5) * sr / hop)))
        if k > tf:
            mag = uniform_filter1d(mag, size=tf, axis=0, mode="nearest")
        frames.append(np.median(np.log10(np.maximum(mag, 1e-9)), axis=0)[bin_of_log])
    if not frames:
        return None
    log_spec = np.median(np.stack(frames), axis=0)
    k = max(3, int(round(tcfg["smooth_oct"] * rpo)) | 1)
    ker = np.hanning(k).astype(np.float64)
    ker /= ker.sum()
    return np.convolve(log_spec, ker, mode="same")


def resonance_tame(y, sr=SR, cfg=None, log=None):
    """Constant-Q dynamic notch on narrowband peaks, blockwise STFT.

    A peak is only cut where it stands `excess_db` above a 1/2-octave smoothed
    long-term baseline; the cut is widened to Q and held for the release time,
    so it behaves like a notch filter that only exists while the resonance is
    sounding.  Returns (audio, report).
    """
    tcfg = dict(MASTER_DEFAULTS["tamer"], **(cfg or {}))
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    base = _long_term_log_spectrum(y, sr, tcfg)
    if base is None:
        return y, {"max_cut_db": 0.0, "cells": 0}
    n_fft, hop = tcfg["n_fft"], tcfg["hop"]
    _, bin_of_log, log_of_bin, in_range, rpo = _log_grid(sr, n_fft,
                                                         tcfg["f_lo"], tcfg["f_hi"])
    win = np.hanning(n_fft).astype(np.float32)
    n = y.shape[0]
    block = max(int(tcfg["block_s"] * sr), n_fft * 4)
    ov = min(int(tcfg["overlap_s"] * sr), block // 2)
    step = block - ov
    w = np.ones(block, dtype=np.float32)
    if ov > 0:
        ramp = np.linspace(0.0, 1.0, ov, endpoint=False, dtype=np.float32)
        w[:ov] = ramp
        w[-ov:] = ramp[::-1]
    q_bins = max(2, int(round(rpo / float(tcfg["q"]))) | 1)
    rel_frames = max(1, int(round(tcfg["release_ms"] / 1000.0 * sr / hop)))
    thresh, max_cut = tcfg["excess_db"], tcfg["max_cut_db"]
    out = np.zeros_like(y)
    wsum = np.zeros(n, dtype=np.float32)
    worst = 0.0
    cells = 0
    n_ch = y.shape[1]
    for start in range(0, n, step):
        seg = y[start:start + block]
        L = seg.shape[0]
        if L >= n_fft * 2:
            for ch in range(n_ch):
                _, _, Z = stft(seg[:, ch], fs=sr, window=win, nperseg=n_fft,
                               noverlap=n_fft - hop)
                mag = np.abs(Z)
                tf = max(1, int(round(tcfg.get("time_smooth_s", 0.5) * sr / hop)))
                mlog = mag[bin_of_log, :]
                if mlog.shape[1] > tf:
                    mlog = uniform_filter1d(mlog, size=tf, axis=1, mode="nearest")
                lm = np.log10(np.maximum(mlog, 1e-9))
                ex = 20.0 * (lm - base[:, None])
                cut = np.clip(ex - thresh, 0.0, max_cut)
                # widen to Q: dilate to the notch width, then soften its
                # edges (a plain average here would dilute the cut by 1/q_bins)
                if cut.max() > 0.0:
                    cut = maximum_filter1d(cut, size=q_bins, axis=0, mode="nearest")
                    cut = uniform_filter1d(cut, size=max(2, q_bins // 2), axis=0,
                                           mode="nearest")
                # hold for the release time, then soften the edges
                cut = maximum_filter1d(cut, size=rel_frames, axis=1, mode="nearest")
                cut = uniform_filter1d(cut, size=3, axis=1, mode="nearest")
                if cut.size and cut.max() > 0.0:
                    worst = max(worst, float(cut.max()))
                    cells += int((cut > 0.05).sum())
                g = 10.0 ** (-cut / 20.0)
                gb = g[log_of_bin, :]
                gb[~in_range, :] = 1.0
                _, rec = istft(Z * gb, fs=sr, window=win, nperseg=n_fft,
                               noverlap=n_fft - hop)
                rec = rec[:L].astype(np.float32)
                if len(rec) < L:
                    rec = np.concatenate([rec, np.zeros(L - len(rec), np.float32)])
                out[start:start + L, ch] += rec * w[:L]
        else:
            out[start:start + L] += seg * w[:L, None]
        wsum[start:start + L] += w[:L]
        if start + block >= n:
            break
    out /= np.maximum(wsum, 1e-6)[:, None]
    rep = {"max_cut_db": round(worst, 2), "cells": cells}
    if log and worst > 0:
        log(f"master: resonance tame max cut {rep['max_cut_db']} dB "
            f"({cells} cells)")
    return out, rep


# ---- true-peak limiter ----------------------------------------------------

def true_peak_envelope(y, sr, oversample=4, block_s=5.0):
    """Per-sample peak envelope from a 4x oversampled signal (blockwise)."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    n = y.shape[0]
    env = np.zeros(n, dtype=np.float32)
    blk = int(block_s * sr)
    pad = int(0.05 * sr)
    for start in range(0, n, blk):
        a = max(0, start - pad)
        b = min(n, start + blk + pad)
        seg = y[a:b].astype(np.float64)
        up = resample_poly(seg, oversample, 1, axis=0)
        e4 = np.abs(up).max(axis=1)
        lmax = maximum_filter1d(e4, size=2 * oversample + 1, mode="nearest")
        base = lmax[0::oversample][:b - a].astype(np.float32)
        env[a:b] = np.maximum(env[a:b], base)
    return env


def true_peak_limiter(y, sr=SR, ceiling_db=-1.5, lookahead_ms=5.0,
                      release_ms=80.0):
    """Lookahead peak limiter with 4x-oversampled detection.

    Reduction is min-pooled over the release window (holds the reduction) then
    smoothed over the lookahead window, so the gain is already down when the
    peak arrives and comes back up smoothly.  Vectorised -- no Python sample
    loop, so a 30 min mix stays in RAM and finishes in seconds.
    """
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    ceil = 10.0 ** (ceiling_db / 20.0)
    env = true_peak_envelope(y, sr)
    need = np.minimum(1.0, ceil / np.maximum(env, 1e-9))
    d = 1.0 - need
    la = max(1, int(round(lookahead_ms / 1000.0 * sr)))
    rel = max(1, int(round(release_ms / 1000.0 * sr)) | 1)
    d = maximum_filter1d(d, size=rel, mode="nearest")
    d = uniform_filter1d(d, size=2 * la + 1, mode="nearest")
    g = np.clip(1.0 - d, 0.0, 1.0).astype(np.float32)
    rep = {"min_gain_db": float(20.0 * np.log10(max(float(g.min()), 1e-6))),
           "n_limited": int((g < 0.999).sum())}
    return (y * g[:, None]).astype(np.float32), rep


# ---- shimmer / warmth ------------------------------------------------------

SHIMMER_DEFAULTS = {
    "n_fft": 2048,
    "hop": 512,
    "block_s": 20.0,
    "overlap_s": 0.25,
    "hi_band": (4000.0, 14000.0),   # codec shimmer / fizzy hiss lives here
    "mid_band": (200.0, 2000.0),    # the reference it is judged against
    "margin_db": 2.0,               # allowed excess over the median ratio
    "max_cut_db": 5.0,
    "release_ms": 120.0,
    "time_smooth_s": 0.25,
}


def _band_edges(f, band):
    lo, hi = band
    return (f >= lo) & (f <= hi)


def shimmer_tame(y, sr=SR, amount=1.0, cfg=None, log=None):
    """Dynamic high-band rider for neural-codec shimmer / fizzy hiss.

    Per frame it measures the 4-14 kHz energy relative to the 200-2000 Hz mid
    band, compares it with the mix's OWN median ratio, and ducks the high band
    (broadband, not a notch) only while the excess clears `margin_db`.  That
    removes the metallic sheen without the static shelf that dulled the top
    octave before.  `amount` scales the cut (0 = off).
    """
    tcfg = dict(SHIMMER_DEFAULTS, **(cfg or {}))
    amount = float(amount or 0.0)
    y = np.asarray(y, dtype=np.float32)
    if amount <= 0.0 or y.shape[0] < tcfg["n_fft"] * 4:
        return y, {"max_cut_db": 0.0, "frames_cut": 0}
    if y.ndim == 1:
        y = y[:, None]
    n_fft, hop = tcfg["n_fft"], tcfg["hop"]
    win = np.hanning(n_fft).astype(np.float32)
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    hi_sel = _band_edges(f, tcfg["hi_band"])
    mid_sel = _band_edges(f, tcfg["mid_band"])
    n = y.shape[0]
    block = max(int(tcfg["block_s"] * sr), n_fft * 4)
    ov = min(int(tcfg["overlap_s"] * sr), block // 2)
    step = block - ov

    # pass 1: the mix's own median high/mid ratio (dB)
    ratios = []
    for start in range(0, n, step):
        seg = y[start:start + block]
        if seg.shape[0] < n_fft * 2:
            break
        _, _, Z = stft(seg.mean(axis=1), fs=sr, window=win, nperseg=n_fft,
                       noverlap=n_fft - hop)
        mag2 = np.abs(Z) ** 2
        hi = mag2[hi_sel].sum(axis=0) + 1e-20
        mid = mag2[mid_sel].sum(axis=0) + 1e-20
        ratios.append(10.0 * np.log10(hi / mid))
    if not ratios:
        return y, {"max_cut_db": 0.0, "frames_cut": 0}
    base = float(np.median(np.concatenate(ratios)))

    # smooth frequency weighting: 0 below 2 kHz, 1 across the hi band, 0 above
    lo, hi = tcfg["hi_band"]
    w = np.zeros_like(f, dtype=np.float32)
    w += np.clip((f - lo / 2.0) / (lo / 2.0), 0.0, 1.0)
    w *= np.clip((hi * 1.15 - f) / (hi * 0.15), 0.0, 1.0)
    w = np.clip(w, 0.0, 1.0).astype(np.float32)

    out = np.zeros_like(y)
    wsum = np.zeros(n, dtype=np.float32)
    wgt = np.ones(block, dtype=np.float32)
    if ov > 0:
        ramp = np.linspace(0.0, 1.0, ov, endpoint=False, dtype=np.float32)
        wgt[:ov] = ramp
        wgt[-ov:] = ramp[::-1]
    rel_frames = max(1, int(round(tcfg["release_ms"] / 1000.0 * sr / hop)))
    sm_frames = max(1, int(round(tcfg["time_smooth_s"] * sr / hop)))
    margin, max_cut = tcfg["margin_db"], tcfg["max_cut_db"]
    worst = 0.0
    frames_cut = 0
    for start in range(0, n, step):
        seg = y[start:start + block]
        L = seg.shape[0]
        if L >= n_fft * 2:
            for ch in range(seg.shape[1]):
                _, _, Z = stft(seg[:, ch], fs=sr, window=win, nperseg=n_fft,
                               noverlap=n_fft - hop)
                mag2 = np.abs(Z) ** 2
                hi_e = mag2[hi_sel].sum(axis=0) + 1e-20
                mid_e = mag2[mid_sel].sum(axis=0) + 1e-20
                r = 10.0 * np.log10(hi_e / mid_e)
                cut = np.clip((r - base - margin) * amount, 0.0, max_cut)
                cut = uniform_filter1d(cut, size=sm_frames, mode="nearest")
                cut = maximum_filter1d(cut, size=rel_frames, mode="nearest")
                cut = uniform_filter1d(cut, size=3, mode="nearest")
                if cut.size and cut.max() > 0.0:
                    worst = max(worst, float(cut.max()))
                    frames_cut += int((cut > 0.05).sum())
                gb = 10.0 ** (-(cut[None, :] * w[:, None]) / 20.0)
                _, rec = istft(Z * gb, fs=sr, window=win, nperseg=n_fft,
                               noverlap=n_fft - hop)
                rec = rec[:L].astype(np.float32)
                if len(rec) < L:
                    rec = np.concatenate([rec, np.zeros(L - len(rec), np.float32)])
                out[start:start + L, ch] += rec * wgt[:L]
        else:
            out[start:start + L] += seg * wgt[:L, None]
        wsum[start:start + L] += wgt[:L]
        if start + block >= n:
            break
    out /= np.maximum(wsum, 1e-6)[:, None]
    rep = {"max_cut_db": round(worst, 2), "frames_cut": frames_cut}
    if log and worst > 0:
        log(f"master: shimmer tame max cut {rep['max_cut_db']} dB")
    return out, rep


WARMTH_DEFAULTS = {
    "low_shelf_hz": 250.0, "low_shelf_db": 1.5,      # body
    "high_shelf_hz": 9000.0, "high_shelf_db": -3.0,  # tape-ish rolloff
    "drive_db": 2.0,                                 # into tanh
    "asym": 0.08,                                    # bias -> even harmonics
    "oversample": 4,
}


def warmth(y, sr=SR, amount=1.0, cfg=None):
    """Tape-ish "vintage" colour: low-mid shelf, high-shelf rolloff, then a
    gentle asymmetric tanh saturation (4x oversampled) so the top gets
    harmonics instead of hiss.  `amount` 0..1 scales every stage; at 0 it is a
    no-op.  Harmonics, not EQ, is the point -- but the shelf is what makes it
    read as "warmer" rather than just louder.
    """
    amount = float(amount or 0.0)
    y = np.asarray(y, dtype=np.float32)
    if amount <= 0.0:
        return y
    if y.ndim == 1:
        y = y[:, None]
    w = dict(WARMTH_DEFAULTS, **(cfg or {}))
    board = Pedalboard([
        LowShelfFilter(cutoff_frequency_hz=w["low_shelf_hz"],
                       gain_db=w["low_shelf_db"] * amount, q=0.7),
        HighShelfFilter(cutoff_frequency_hz=w["high_shelf_hz"],
                        gain_db=w["high_shelf_db"] * amount, q=0.7),
    ])
    y = np.asarray(board(y, sr), dtype=np.float32)
    drive = 10.0 ** (w["drive_db"] * amount / 20.0)
    bias = float(w["asym"]) * amount
    overs = int(w["oversample"])
    # the 4x oversampled tanh runs in blocks: upsampling a 30 minute mix in one
    # go peaks at ~14 GB RSS (it OOM-killed the web server on a 30 min mix).
    # 20 s blocks with 50 ms padding, edges cropped back.
    n = y.shape[0]
    block = int(20.0 * sr)
    pad = int(0.05 * sr)
    out = np.empty_like(y)
    for start in range(0, n, block):
        a = max(0, start - pad)
        b = min(n, start + block + pad)
        seg = y[a:b]
        up = resample_poly(seg, overs, 1, axis=0)
        up = np.tanh(up * drive + bias) - np.tanh(bias)
        rec = resample_poly((up / drive).astype(np.float32), 1, overs, axis=0)
        off = start - a
        take = min(block, n - start)
        rec = rec[off:off + take]
        if len(rec) < take:
            rec = np.pad(rec, ((0, take - len(rec)), (0, 0)))
        out[start:start + take] = rec[:take]
    return out


# ---- master ---------------------------------------------------------------

def master(y, sr=SR, cfg=None, log=print):
    """Full master bus.  Returns float32; ceiling enforced last."""
    import audio_metrics  # local import: keeps fx importable in odd contexts

    m = dict(MASTER_DEFAULTS, **(cfg or {}))
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]

    if m["lowcut_hz"]:
        y = mix.band_limit(y, sr, m["lowcut_hz"], None, shelf_hz=0)

    if m.get("warmth", 0.0):
        y = warmth(y, sr, m["warmth"])

    if m.get("shimmer_tame", 0.0):
        y, _ = shimmer_tame(y, sr, m["shimmer_tame"], log=log)

    if m.get("tame", True):
        y, _ = resonance_tame(y, sr, m["tamer"], log=log)

    lufs = audio_metrics.integrated_lufs(y, sr)
    if np.isfinite(lufs):
        y = (y * (10.0 ** ((m["target_lufs"] - lufs) / 20.0))).astype(np.float32)

    y, lrep = true_peak_limiter(y, sr, m["true_peak_db"], m["lookahead_ms"],
                                m["release_ms"])
    if log and lrep["n_limited"]:
        log(f"master: limiter engaged, max reduction "
            f"{-lrep['min_gain_db']:.2f} dB on {lrep['n_limited']} samples")

    tp = audio_metrics.true_peak(y, sr)
    if tp > m["true_peak_db"]:
        over = tp - m["true_peak_db"]
        y = (y * (10.0 ** (-over / 20.0))).astype(np.float32)
        if log and over > 0.01:   # sub-0.01 dB is measurement dust, stay quiet
            log(f"master: guard scaled {over:.3f} dB (limiter left it over)")

    return np.asarray(y, dtype=np.float32)


def loudness(y, cfg=None):
    """Deprecated alias for master() -- kept so older call sites still work."""
    return master(y, SR, cfg)
