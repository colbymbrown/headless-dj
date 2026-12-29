"""Pure DSP for the DJ mixer. No torch here on purpose, so blends can be
re-rendered from cached loops in seconds without touching the GPU."""
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve, lfilter

from pedalboard import Compressor

SR = 44100
BEATS_PER_BAR = 4
CROSSOVER_HZ = 180.0  # bass-swap crossover
BASS_SWAP_BEATS = 2.0  # how fast the low end hands over, once, mid-blend

# ponytail: one 180Hz 4th-order crossover. Upgrade: 3-band EQ (bass/low-mid/high)
# if blends still feel muddy, or a mid-band duck to stop two basslines fighting.
_SOS = butter(4, CROSSOVER_HZ / (SR / 2), btype="low", output="sos")

# Max stretch factor: beyond this we suspect a beat-tracker error and fall
# back to simple resampling (pitch shifts are acceptable there since it's a last resort).
# ±8% is the sane band: the model is asked for the target BPM and usually
# lands within a few percent; anything beyond that is a tracker octave-near
# miss (e.g. 110 detected for 137 actual) that would sound sped up/slowed down.
_MAX_STRETCH = 1.08
_MIN_STRETCH = 1.0 / _MAX_STRETCH


def sec_per_bar(bpm):
    return BEATS_PER_BAR * 60.0 / bpm


def bars_to_samples(bars, bpm, sr=SR):
    return int(round(bars * sec_per_bar(bpm) * sr))


# ---------------------------------------------------------------- analysis ---

def refine_tempo(oenv, sr, hop, tempo0, beats, span=0.03, steps=241):
    """Recover sub-bin tempo accuracy.

    The tempogram only resolves tempo to 60*fps/integer_lag, which near 126 BPM
    is a ~3 BPM quantization step. Two loops that far apart end a 4-bar blend
    with the kicks visibly (and audibly) flammed. So instead fit the tempo whose
    beat grid stays on the onsets for the whole loop.

    ponytail: brute-force scan around the coarse estimate; a few ms on a 35s
    loop, and tightening `span` only risks missing truly wild model output.
    """
    if len(oenv) == 0:
        return tempo0
    fps = sr / hop
    first = float(beats[0]) if len(beats) else 0.0
    remaining = len(oenv) - first
    if remaining <= 0:
        return tempo0
    frames = np.arange(len(oenv))

    def score(tempo):
        period = 60.0 / tempo * fps
        grid = first + np.arange(0.0, remaining / period) * period
        return np.interp(grid, frames, oenv).mean() if len(grid) else -np.inf

    return max(tempo0 * (1.0 + np.linspace(-span, span, steps)), key=score)


def analyze_timing(mono, sr, target_bpm, hop=512):
    """(tempo, beat_frames, onset_envelope, hop). The tempo prior is seeded with
    the requested BPM, which is the biggest robustness win: the model was asked
    for that tempo, so half/double errors become unlikely. tempo=None means
    nothing plausible was found and the caller should trust the prompt."""
    import librosa

    oenv = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(
        onset_envelope=oenv, sr=sr, hop_length=hop, units="frames",
        start_bpm=float(target_bpm),
    )
    tempo = float(np.atleast_1d(tempo)[0])
    if not np.isfinite(tempo) or tempo <= 0:
        return None, np.array([]), oenv, hop
    while tempo < target_bpm / 1.5:
        tempo *= 2.0
    while tempo > target_bpm * 1.5:
        tempo /= 2.0
    beats = np.asarray(beats, dtype=float)
    return refine_tempo(oenv, sr, hop, tempo, beats), beats, oenv, hop


def first_onset_time(oenv, hop, sr, thresh_frac=0.1, max_search_s=2.0):
    """Sample offset of the first strong onset near t=0.

    Diagnostic finding: Stable Audio starts its beat ~0.1s after t=0 and the
    img2img chain preserves that offset — but a few generations start early.
    Cutting every loop at ITS first onset (low threshold, so a soft filtered
    kick still counts) normalizes phase across the chain.
    """
    n = min(len(oenv), int(max_search_s * sr / hop))
    if n < 3:
        return 0
    seg = oenv[:n]
    mx = seg.max()
    if mx <= 0:
        return 0
    peaks = [i for i in range(n) if (
        (i == 0 or seg[i] >= seg[i - 1]) and (i == n - 1 or seg[i] > seg[i + 1]))]
    for i in peaks:
        if seg[i] >= thresh_frac * mx:
            return int(i * hop)
    return 0


def refine_beats(beats, oenv, hop):
    """Snap each beat frame to the nearest onset-envelope peak.

    beat_track returns frames on the hop grid (11.6 ms at hop 512), which is
    visible as anchor jitter when warping. Parabolic peak on the envelope
    removes the grid quantization.
    """
    out = []
    n = len(oenv)
    for b in beats:
        i = int(round(b))
        lo, hi = max(0, i - 4), min(n, i + 5)
        w = oenv[lo:hi]
        if len(w) < 3:
            out.append(b)
            continue
        k = lo + int(np.argmax(w))
        if 1 <= k - lo < len(w) - 1:  # parabolic sub-frame peak
            a, c0, c1 = w[k - lo - 1], w[k - lo], w[k - lo + 1]
            denom = a - 2 * c0 + c1
            if denom != 0:
                k += 0.5 * (a - c1) / denom
        out.append(k)
    return np.asarray(out, dtype=float)


def _mono(x):
    return x.mean(axis=1) if x.ndim > 1 else x


def _backbeat_phase(loop, bpm, sr=SR, n_beats=16):
    """Which beat (0-3) is bar beat 1?  Backbeat test: mid-band (1.5-8 kHz)
    transients (snare/clap) should be stronger on beats 2 & 4 than 1 & 3.
    Returns (phase, margin); margin is the difference between the best and
    second-best phase score, relative to the mean beat energy."""
    beat = 60.0 / bpm
    bs = int(round(beat * sr))
    x = _mono(np.asarray(loop, dtype=np.float32))
    nb = min(int(n_beats), len(x) // bs)
    if nb < 4:
        return 0, 0.0
    sos = butter(4, [1500 / (sr / 2), 8000 / (sr / 2)], btype="band",
                 output="sos")
    mid = np.abs(sosfilt(sos, x))
    e = np.array([float(mid[i * bs:(i + 1) * bs].max()) for i in range(nb)])
    scale = float(e.mean()) + 1e-9
    scores = []
    for p in range(4):
        on = [e[i] for i in range(nb) if (i - p) % 4 in (1, 3)]
        off = [e[i] for i in range(nb) if (i - p) % 4 in (0, 2)]
        scores.append((float(np.mean(on)) - float(np.mean(off))) / scale)
    order = sorted(range(4), key=lambda i: -scores[i])
    best = order[0]
    # margin is the gain over leaving the phase as it is (p=0): the backbeat
    # test can only say which PAIR of beats is the backbeat (2&4 vs 1&3), so
    # it is used to fix an odd-beat shift, not to resolve a half-bar tie
    return best, scores[best] - scores[0]


def _pulse(x, sr):
    """Broadband onset pulse (300-8000 Hz envelope, 20 ms smoothing)."""
    w = np.hanning(int(0.02 * sr))
    w /= w.sum()
    sos = butter(4, [300 / (sr / 2), 8000 / (sr / 2)], btype="band", output="sos")
    d = np.convolve(np.maximum(np.diff(np.abs(sosfilt(sos, x[:, 0]))), 0), w,
                    "same")
    return d - d.mean()


def _blend_lag(parent, cand, sr, bpm):
    """Phase offset (seconds, +-half a beat) between parent's last 4 bars
    and the candidate's first 4 bars."""
    beat = 60.0 / bpm
    a, b = _pulse(parent, sr), _pulse(cand, sr)
    m = int(4 * beat * sr)
    aa, bb = a[len(a) - m:], b[:m]
    maxlag = int(0.75 * beat * sr)
    cc = fftconvolve(aa, bb[::-1], mode="full")[m - 1 - maxlag:m - 1 + maxlag]
    lag = (int(np.argmax(cc)) - maxlag) / sr
    return ((lag / beat + 0.5) % 1 - 0.5) * beat


def _chain_start(parent, child, sr, bpm, loop_bars):
    """Trim sample offset for a chain child: where the parent's downbeat
    landed in this generation.

    Each img2img transform shifts the whole groove by its own constant offset
    (measured 0..0.7 beat, constant over the loop), so the only reliable
    anchor is the parent itself: correlate its prepared downbeat against the
    child's onset envelope, then nudge until the blend window (parent's last
    4 bars vs child's first 4) is aligned -- a beatmatch-and-nudge, accepted
    only when it lands within 60 ms of perfect.

    ponytail: 2-beat reference / 3-beat search; revisit if intro-heavy
    generations grow beyond that.
    """
    import librosa
    hop = 512
    fps = sr / hop
    ce = librosa.onset.onset_strength(y=_mono(child), sr=sr, hop_length=hop)
    if parent is None:
        _, beats = librosa.beat.beat_track(onset_envelope=ce, sr=sr,
                                           hop_length=hop, units="frames",
                                           start_bpm=bpm)
        beats = np.atleast_1d(beats)
        return (int(beats[0]) * hop if len(beats) else 0), None
    pe = librosa.onset.onset_strength(y=_mono(parent), sr=sr, hop_length=hop)
    k = min(len(pe), int(2 * 60 / bpm * fps))
    seg = ce[:min(len(ce), int(3 * 60 / bpm * fps))].astype(np.float64)
    re = pe[:k].astype(np.float64)
    re -= re.mean()
    if len(seg) <= k:
        return 0, None
    c = fftconvolve(seg, re[::-1], mode="full")[k - 1:][:len(seg) - k + 1]
    csum = np.convolve(seg * seg, np.ones(k), "valid")[:len(c)]
    start = int(np.argmax(c / np.sqrt(np.maximum(csum, 1e-9) * (re * re).sum()))) * hop

    # blend-window nudge: parent's last 4 bars vs candidate child's first 4
    w = np.hanning(int(0.02 * sr))
    w /= w.sum()
    sos = butter(4, [300 / (sr / 2), 8000 / (sr / 2)], btype="band", output="sos")
    def pulse(x):
        d = np.convolve(np.maximum(np.diff(np.abs(sosfilt(sos, x[:, 0]))), 0), w, "same")
        return d - d.mean()
    def blend_lag(cand):
        beat = 60.0 / bpm
        a, b = pulse(parent), pulse(cand)
        m = int(4 * beat * sr)
        aa, bb = a[len(a) - m:], b[:m]
        maxlag = int(0.75 * beat * sr)
        cc = fftconvolve(aa, bb[::-1], mode="full")[m - 1 - maxlag:m - 1 + maxlag]
        lag = (int(np.argmax(cc)) - maxlag) / sr
        return ((lag / beat + 0.5) % 1 - 0.5) * beat
    def trim(st):
        want = bars_to_samples(loop_bars, bpm, sr)
        body = child[st:st + want]
        if len(body) < want:
            body = np.pad(body, ((0, want - len(body)), (0, 0)))
        return body.astype(np.float32)
    cand = trim(start)
    lag = blend_lag(cand)
    for _ in range(2):
        if abs(lag) <= 0.06:
            break
        st2 = max(0, start - int(lag * sr))
        cand2 = trim(st2)
        lag2 = blend_lag(cand2)
        if abs(lag2) < abs(lag) and abs(lag2) <= 0.06:
            start, cand, lag = st2, cand2, lag2
        else:
            break
    # the residual (seconds, +-half a beat) is how far the downbeat is off:
    # with a hard cut there is no crossfade to hide it, so callers gate on it
    return start, float(lag)


def resample_time(y, rate):
    """Constant-rate tempo change via linear resampling (varispeed: pitch
    moves with tempo, vinyl-style). Used for per-loop stretch and as a
    fallback when beat tracking finds nothing."""
    if abs(rate - 1.0) < 0.005:
        return y
    n = int(len(y) / rate)
    t = np.arange(n, dtype=np.float64) / rate
    x = np.arange(len(y))
    return np.column_stack(
        [np.interp(t, x, y[:, c]) for c in range(y.shape[1])]
    ).astype(np.float32)


def varispeed(y, sr, r0, r1):
    """Time-varying varispeed: playhead rate ramps linearly from r0 to r1
    over the input. Pitch + tempo move together (vinyl deck feel).
    Applied post-fx so constant-tempo beatmatching is never disturbed."""
    if abs(r0 - 1.0) < 1e-4 and abs(r1 - 1.0) < 1e-4:
        return y
    n_in = y.shape[0]
    # input position at output sample o: r0*o + (r1-r0)*o^2/(2*L_out)
    # with L_in = L_out*(r0+r1)/2  =>  L_out = 2*L_in/(r0+r1)
    n_out = int(2 * n_in / (r0 + r1))
    o = np.arange(n_out, dtype=np.float64)
    in_pos = r0 * o + (r1 - r0) * o * o / (2.0 * n_out)
    x = np.arange(n_in, dtype=np.float64)
    return np.column_stack(
        [np.interp(in_pos, x, y[:, c]) for c in range(y.shape[1])]
    ).astype(np.float32)


def prepare_loop(raw, sr, target_bpm, loop_bars, stretch=True, align=True,
                 max_silence=None, align_ref=None, max_dip=None):
    """Raw generation -> exactly `loop_bars` of beat-locked audio.

    align: True = trim at the first beat of the broadband pulse, "onset" =
    first strong onset, False = t=0.

    align_ref: the parent loop's PREPARED audio. Each img2img transform shifts
    the whole groove by its own constant offset (0..0.7 beat), so for chain
    children the trim is found by locating the parent's downbeat in this
    generation (see _chain_start) -- per-loop beat grids cannot do it, and
    low-band kick grids don't even exist on some genres (melodic techno).

    Silence fallback (max_silence): if the trimmed loop is more than this
    fraction silent, tile the longest silence-free power-of-2 prefix instead
    (16 -> 8 -> 4 -> 2 -> 1 bars, repeated to full length); info["tiled_bars"]
    records what was used. If even 1 bar is silent the loop is returned as-is
    and the caller's gate rejects it.

    A single global tempo is fit to the whole loop, then the audio is stretched
    at that one constant rate via RubberBand (pitch-preserving, transient-aware)
    to the mix tempo. Unlike the old per-beat varispeed warp this preserves pitch
    throughout and avoids erratic beat-anchor jumps; unlike naive resampling it
    does not shift pitch.

    Trim is by actual audio length: the loop is cut exactly at `loop_bars`, so
    no silent tail can appear. If stretch is absurd (beat-tracker error) or
    RubberBand fails, we fall back to cheap linear resampling and zero-pad only
    the shortfall.
    """
    import pyrubberband as prb

    mono = raw.mean(axis=1)
    desired_len = bars_to_samples(loop_bars, target_bpm, sr)
    if not align:
        # Chain-trust mode: no downbeat detection, no tempo correction. The
        # raw generation starts on its parent's downbeat by construction, so
        # trim at t=0 and cut to length; phase comes entirely from the chain.
        out = raw[:desired_len]
        padded = max(0, desired_len - len(out))
        if padded:
            out = np.pad(out, ((0, padded), (0, 0)))
        return out.astype(np.float32), {
            "detected_bpm": None, "stretch_rate": 1.0, "stretched": False,
            "stretched": False, "padded_samples": padded,
            "padded_seconds": round(padded / sr, 3),
            "first_beat_s": 0.0,
        }
    det_bpm, beats, oenv, hop = analyze_timing(mono, sr, target_bpm)
    rate = target_bpm / det_bpm if (det_bpm and stretch) else 1.0
    padded = 0
    used_stretch = False

    # Trim at the first beat of the broadband pulse. The broadband onset
    # envelope has a strong 1-beat periodicity on all corpus genres, while
    # the LOW band alone does not (melodic techno's rolling bass has no kick
    # grid to find -- measured: low-band autocorrelation ~ 0). beat_track's
    # global phase optimization is therefore the reliable anchor; the trim
    # must land on the pulse, anything else flams.
    align_err = None
    if align == "onset":
        start = first_onset_time(oenv, hop, sr)
    elif align_ref is not None:
        start, align_err = _chain_start(align_ref, raw, sr, target_bpm,
                                        loop_bars)
    else:
        if not len(beats):
            raise SystemExit("no pulse found in loop; cannot beat-align "
                             "(rerun with a bumped seed)")
        beats = refine_beats(beats, oenv, hop)
        start = int(beats[0] * hop)
    body = raw[start:]  # source audio from the downbeat on

    # If the detected tempo is outside the sane stretch band, treat it as a
    # beat-tracker octave error and trust the prompt tempo (no stretch).
    # Otherwise a 2x-detected tempo yields rate=0.5, the rubberband guard
    # skips it, but the resample fallback below still applies it -> half-speed.
    if stretch and not (_MIN_STRETCH <= rate <= _MAX_STRETCH):
        rate = 1.0

    # Constant-tempo stretch, only when the rate is sane (else it's a tracker error)
    # and the clip is long enough that stretching won't run past its end.
    full = None
    if (det_bpm is not None and len(beats) >= 8 and stretch
            and _MIN_STRETCH <= rate <= _MAX_STRETCH
            and len(body) >= int(desired_len / _MAX_STRETCH)):
        try:
            # pyrubberband takes (n, channels) directly — no transpose needed.
            full = prb.time_stretch(body, sr, rate)
        except Exception:
            full = None
        if full is not None and len(full) >= desired_len:
            out = full[:desired_len].astype(np.float32)
            used_stretch = True
        else:
            full = None

    if full is None:  # fallback: cheap resample, trim, zero-pad shortfall
        full = resample_time(body, rate)
        out = full[:desired_len]
    padded = max(0, desired_len - len(out))
    if padded:
        out = np.pad(out, ((0, padded), (0, 0)))

    # Silence/dead-tail/dip fallback: if the prepared loop is more than this
    # fraction silent, has a dead (model-decayed) bar, or contains a dip
    # longer than max_dip, tile the longest clean power-of-2 prefix
    # (16 -> 8 -> 4 -> 2 -> 1 bars, repeated to full length) rather than ship
    # a loop with a dead stretch; info["tiled_bars"] records what was used.
    # A dip in the second half tiles away (the prefix drops it); a dip in the
    # first half survives every prefix, so the loop is returned as-is and the
    # caller's gate rejects it. If even 1 bar is bad, same.
    tiled = None
    frac_bad = max_silence is not None and silence_fraction(out, sr) > max_silence
    dead_bad = has_dead_bar(out, sr, target_bpm)
    dip_bad = max_dip is not None and longest_dip(out, sr) > max_dip
    if max_silence is not None and (frac_bad or dead_bad or dip_bad):
        bars = loop_bars
        while bars > 1:
            bars //= 2
            n = bars_to_samples(bars, target_bpm, sr)
            seg = full[:n]
            if (len(seg) != n
                    or silence_fraction(seg, sr) > max_silence
                    or has_dead_bar(seg, sr, target_bpm)
                    or (max_dip is not None and longest_dip(seg, sr) > max_dip)):
                continue
            # dip-only trigger: a tile shorter than half the loop repeats one
            # bar/2-bar cells -- worse than the dip; leave those to the
            # caller's reject-and-regenerate path instead
            if (dip_bad and not frac_bad and not dead_bad
                    and bars < loop_bars // 2):
                continue
            out = np.tile(seg, (loop_bars // bars, 1)).astype(np.float32)
            padded = 0
            tiled = bars
            break

    # downbeat fix: the img2img output's groove can sit up to half a beat off
    # the parent's grid and a crop cannot fix a negative offset -- rotate the
    # (periodic) loop instead so the downbeat lands on sample 0.
    align_shift = 0.0
    if align_err is not None and abs(align_err) > 0.002 and align_ref is not None:
        # try the rotation both ways and keep the one with the smaller
        # residual: the onset cross-correlation is multi-modal and the sign
        # convention of the lag is not reliable at every candidate position
        base = float(align_err)
        best_abs, best_out, best_shift, best_err = abs(base), out, 0.0, base
        for sign in (1, -1):
            sh = int(round(base * sr)) * sign
            if sh == 0:
                continue
            cand = np.roll(out, sh, axis=0).astype(np.float32)
            try:
                e = float(_blend_lag(align_ref, cand, sr, target_bpm))
            except Exception:  # noqa: BLE001
                continue
            if abs(e) < best_abs:
                best_abs, best_out, best_shift, best_err = abs(e), cand, sh / sr, e
        out, align_shift, align_err = best_out, round(best_shift, 4), best_err

    # bar phase: beat-level alignment cannot tell which beat of four is beat 1
    # (a four-on-the-floor kick looks identical on every beat).  Use the
    # backbeat (mid-band snare/clap on 2 & 4) when it is unambiguous, and
    # rotate the loop so that beat 1 lands on sample 0.
    bar_phase, bar_margin, bar_shift = 0, 0.0, 0.0
    if align is True:
        try:
            bar_phase, bar_margin = _backbeat_phase(out, target_bpm, sr)
        except Exception:  # noqa: BLE001
            bar_phase, bar_margin = 0, 0.0
        if bar_phase and bar_margin >= 0.15:
            bs = int(round(60.0 / target_bpm * sr))
            bar_shift = round(bar_phase * bs / sr, 4)
            out = np.roll(out, -bar_phase * bs, axis=0).astype(np.float32)

    return out.astype(np.float32), {
        "detected_bpm": det_bpm,
        "align_error_s": (None if align_err is None else round(align_err, 4)),
        "align_shift_s": round(align_shift, 4),
        "bar_phase": int(bar_phase),
        "bar_margin": round(float(bar_margin), 3),
        "bar_shift_s": bar_shift,
        "stretch_rate": rate,
        "stretched": used_stretch,
        "first_beat_s": round(start / sr, 3),
        "tiled_bars": tiled,
        "padded_samples": padded,
        "padded_seconds": round(padded / sr, 3),
    }


def silence_fraction(loop, sr, thresh_dbfs=-45.0, win_s=0.05):
    """Fraction of short windows of the prepared (actually-heard) loop whose
    RMS sits below thresh_dbfs. Loops with long dead stretches sound broken
    when beat-locked into a mix, so dj.py rejects them."""
    win = max(1, int(win_s * sr))
    n = len(loop) // win * win
    if n == 0:
        return 1.0
    frames = loop[:n].reshape(-1, win, loop.shape[1])
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=(1, 2)))
    return float((rms < 10 ** (thresh_dbfs / 20.0)).mean())


def has_dead_bar(loop, sr, bpm, floor=0.35):
    """True if any single bar's RMS falls below `floor` x the median bar RMS.
    Catches the model-decayed tail bar -- one dead bar is 12.5%% of an 8-bar
    loop, which slips under --max-silence, and groove_balance barely notices
    a one-bar dip. All-bars-dead returns False (silence_fraction's job)."""
    n = bars_to_samples(1, bpm, sr)
    nbars = len(loop) // n
    if nbars < 2:
        return False
    rms = np.sqrt((loop[:nbars * n].reshape(nbars, n, -1).astype(np.float64) ** 2)
                  .mean(axis=(1, 2)))
    return bool((rms < floor * float(np.median(rms))).any())


def longest_dip(loop, sr, thresh_db=-35.0, win_s=0.05):
    """Duration (s) of the longest run of windows below thresh_db. Catches
    in-bar breakdowns that a per-bar RMS gate and the overall silence fraction
    both miss (a 1.5s dip living inside two half-filled bars)."""
    win = max(1, int(win_s * sr))
    m = len(loop) // win
    if m == 0:
        return float(len(loop) / sr)
    rms = np.sqrt((loop[:m * win].reshape(m, win, -1).astype(np.float64) ** 2)
                  .mean(axis=(1, 2)))
    below = rms < 10 ** (thresh_db / 20.0)
    best = run = 0
    for b in below:
        run = run + 1 if b else 0
        best = max(best, run)
    return best * win_s


def groove_balance(loop, sr, bpm, bars=16):
    """Ratio of per-bar onset energy in the first half of the loop to the
    second half. A sustained groove sits near 1.0; a kickless intro ~0.5;
    a groove that drops out into a breakdown/pad after 8 bars -> infinity.
    Detects the "beat for only half" failure that silence_fraction misses
    (a pad at -30 dBFS slips past RMS but has no transient energy)."""
    import librosa
    hop = 512
    mono = _mono(loop)
    oenv = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    bar_frames = max(1, int(sec_per_bar(bpm) * sr / hop))
    nbars = len(oenv) // bar_frames
    if nbars < bars:
        return 1.0  # too short to judge; leave to other gates
    pe = oenv[:nbars * bar_frames].reshape(nbars, bar_frames).sum(1)
    h = nbars // 2
    a = float(pe[:h].mean())
    b = float(pe[h:].mean())
    if b <= 1e-9:
        return float("inf") if a > 1e-9 else 1.0
    return a / b


def four_on_floor(loop, bpm, thresh=0.3):
    """True if every beat of the loop's first bar carries a low-band
    transient: the four-to-the-floor kick pattern. Measured on the
    CROSSOVER_HZ low-passed signal so backbeat snares and hats (mid/high
    transients) can't read as kicks, and a sustained bassline contributes
    no per-beat impulse peak."""
    beat = int(sec_per_bar(bpm) * SR / 4)
    seg = np.asarray(loop[:4 * beat], dtype=np.float64)
    if seg.shape[0] < 4 * beat:
        return False
    low = np.abs(sosfiltfilt(_SOS, seg, axis=0))
    e = [float(low[i * beat:(i + 1) * beat].max()) for i in range(4)]
    peak = max(e)
    return peak > 0 and min(e) >= thresh * peak


def best_loop_window(path, bpm, loop_bars=8, max_silence=0.2, max_intro=6.0,
                     groove_min=0.5, groove_max=2.0, max_dip=0.5,
                     skip_tail_bars=4):
    """Loudest gate-passing loop window inside a track file, or None.
    Scans at a 1-bar stride, keeps the highest-RMS window that passes the
    generation gate (silence fraction, kickless intro, groove balance, dead
    bar, long dip), and never enters the last skip_tail_bars bars: tracks
    end themselves with silence/fade, and a decaying parent poisons every
    img2img descendant. Returns (loop, start_s, rms) as (T, 2) float32."""
    raw, sr = sf.read(str(path), dtype="float32", always_2d=True)
    n = int(loop_bars * sec_per_bar(bpm) * sr)
    if len(raw) < n:
        return None
    step = int(sec_per_bar(bpm) * sr)                # 1-bar stride
    last = len(raw) - n - int(skip_tail_bars * sec_per_bar(bpm) * sr)
    best = None  # (rms, loop, start_s)
    for start in range(0, max(1, last), step):
        loop, info = prepare_loop(raw[start:start + n], sr, bpm, loop_bars,
                                  stretch=False)
        intro = info.get("first_beat_s") or 0.0
        bal = groove_balance(loop, sr, bpm, loop_bars)
        if (silence_fraction(loop, sr) <= max_silence and intro <= max_intro
                and groove_min <= bal <= groove_max
                and not has_dead_bar(loop, sr, bpm)
                and longest_dip(loop, sr) <= max_dip):
            rms = float(np.sqrt(np.mean(loop ** 2)))
            if best is None or rms > best[0]:
                best = (rms, loop, start / sr)
    return (best[1], best[2], best[0]) if best else None


# ------------------------------------------------------------------ mixing ---

def rms_normalize(y, target_dbfs=-18.0, peak_ceiling=0.95):
    """Match loop loudness so the mix does not jump level at each blend."""
    y = y * (10 ** (target_dbfs / 20.0) / (np.sqrt(np.mean(y**2)) + 1e-9))
    peak = np.abs(y).max()
    if peak > peak_ceiling:
        y *= peak_ceiling / peak
    return y


def _bass_curve(t, swap):
    """Outgoing low-band gain over an overlap of `t` samples: full bass until the
    middle, then hand over across `swap` samples. Complement is 1 - this, so the
    low end is always exactly one loop's bass instead of both or neither."""
    swap = max(1.0, float(swap))
    j = np.arange(t, dtype=np.float32)
    return np.clip((t / 2 + swap / 2 - j) / swap, 0.0, 1.0)


def _place(out, seg, offset, fade_in_len, fade_out_len, swap_len):
    """Overlap-add one loop, split into two bands.

    The high band crossfades equal-power (sin/cos) so uncorrelated material
    sums to constant power with no level dip. The low band hands over in a
    short window mid-blend so two kicks/basslines never fight.
    """
    L = len(seg)
    low = sosfiltfilt(_SOS, seg, axis=0)
    high = seg - low
    gl = np.ones(L, dtype=np.float32)
    gh = np.ones(L, dtype=np.float32)

    if fade_in_len:
        t = np.linspace(0, np.pi / 2, fade_in_len, endpoint=False, dtype=np.float32)
        gh[:fade_in_len] = np.sin(t)
        gl[:fade_in_len] = 1.0 - _bass_curve(fade_in_len, swap_len)
    if fade_out_len:
        t = np.linspace(0, np.pi / 2, fade_out_len, endpoint=False, dtype=np.float32)
        gh[L - fade_out_len:] = np.cos(t)
        gl[L - fade_out_len:] = _bass_curve(fade_out_len, swap_len)

    out[offset : offset + L] += low * gl[:, None] + high * gh[:, None]


def assemble(loops, bpms, xfade_bars, sr=SR, swap_beats=BASS_SWAP_BEATS,
             contrast=None, swell_beats=8.0, swell_decay_s=None,
             swell_rel_db=-2.0, seed=None):
    """Chain loops with bar-length crossfades. Returns (samples, 2).

    contrast: optional list of bools, one per transition. A flagged (high
    contrast) transition is a hard cut instead of a crossfade: the outgoing
    loop ends at the cut (30 ms fade), a reverse-reverb swell built from the
    incoming loop's first hit rises over the last `swell_beats` beats, and the
    incoming loop starts at full level. Timing/offsets are unchanged.
    """
    n = len(loops)
    if n == 1:
        return loops[0].copy()
    # Overlap between i and i+1 is measured at the incoming tempo.
    # xfade_bars may be a scalar or one value per transition (n-1).
    if isinstance(xfade_bars, (list, tuple)):
        if len(xfade_bars) != n - 1:
            raise ValueError(f"xfade_bars list needs {n - 1} values, "
                             f"got {len(xfade_bars)}")
        taper = [bars_to_samples(xfade_bars[i], bpms[i + 1], sr)
                 for i in range(n - 1)]
    else:
        taper = [bars_to_samples(xfade_bars, bpms[i + 1], sr)
                 for i in range(n - 1)]
    swap = [int(swap_beats * 60.0 / bpms[i + 1] * sr) for i in range(n - 1)]
    if contrast is None:
        contrast = [False] * (n - 1)
    contrast = [bool(c) for c in contrast]
    if len(contrast) != n - 1:
        raise ValueError(f"contrast needs {n - 1} flags, got {len(contrast)}")
    for i, (t, seg) in enumerate(zip(taper, loops)):
        if t >= len(seg):
            raise ValueError(f"crossfade {t} samples >= loop {i} length {len(seg)}; "
                             f"lower --xfade-bars or raise --loop-bars")

    offsets = [0]
    for i in range(n - 1):
        offsets.append(offsets[-1] + len(loops[i]) - taper[i])

    out = np.zeros((offsets[-1] + len(loops[-1]), 2), dtype=np.float32)
    hard_fade = int(0.03 * sr)
    cut_fade = int(0.02 * sr)   # 20 ms ramp on a zero-length (hard) splice
    for i, seg in enumerate(loops):
        fin = taper[i - 1] if i > 0 else 0
        fout = taper[i] if i < n - 1 else 0
        if i > 0 and contrast[i - 1]:
            fin = 0                          # hard start on the new downbeat
        elif i > 0 and fin == 0:
            fin = cut_fade                   # zero taper: anti-click ramp only
        if i < n - 1 and contrast[i]:
            seg = seg[:len(seg) - taper[i]]  # end exactly at the cut
            fout = min(hard_fade, len(seg))
        elif i < n - 1 and fout == 0:
            fout = cut_fade
        _place(
            out,
            seg,
            offsets[i],
            fade_in_len=fin,
            fade_out_len=fout,
            swap_len=swap[i - 1] if i > 0 else swap[0],
        )

    # reverse-reverb swell into every high-contrast cut
    rng = np.random.default_rng(seed)
    for i in range(n - 1):
        if not contrast[i]:
            continue
        cut = offsets[i + 1]
        n_sw = int(swell_beats * 60.0 / bpms[i + 1] * sr)
        n_sw = min(n_sw, cut, len(loops[i + 1]))
        if n_sw <= 0:
            continue
        swell = reverse_reverb_swell(loops[i + 1], sr, n_sw, rng=rng,
                                     decay_s=swell_decay_s,
                                     swell_rel_db=swell_rel_db)
        out[cut - n_sw:cut] += swell
    return out


# ---- reverse-reverb swell for high-contrast transitions ---------------

def reverse_reverb_swell(loop_in, sr, n, rng=None, decay_s=None,
                         swell_rel_db=-2.0, hit_s=0.15, rise_db=-12.0):
    """Reverse-reverb swell built from the incoming loop's first hit.

    Convolve the first `hit_s` of the loop with a decaying-noise IR, reverse
    the tail, and keep the piece that ends at the cut.  The reversed tail gets
    a dB-linear rise (`rise_db` at the window start -> 0 dB at the cut) so the
    build is audible across the whole window instead of living in the last
    300 ms, and the last quarter is normalised to `swell_rel_db` below the
    loop's RMS.  The dry hit is left out (the loop plays it).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    loop_in = np.asarray(loop_in, dtype=np.float32)
    if loop_in.ndim == 1:
        loop_in = loop_in[:, None]
    n_ch = loop_in.shape[1]
    n = int(n)
    if decay_s is None:
        decay_s = max(0.25, n / float(sr))    # fill the whole window
    hit_len = max(1, min(int(hit_s * sr), len(loop_in)))
    hit = loop_in[:hit_len].astype(np.float32).copy()
    fin = min(hit_len, int(0.002 * sr))
    if fin:
        hit[:fin] *= np.linspace(0.0, 1.0, fin, dtype=np.float32)[:, None]

    ir_len = max(1, int(decay_s * sr))
    t = np.arange(ir_len, dtype=np.float32) / sr
    env = (10.0 ** (-3.0 * t / decay_s)).astype(np.float32)   # -60 dB at decay_s
    ir = rng.standard_normal((ir_len, n_ch)).astype(np.float32) * env[:, None]

    wet = np.stack([fftconvolve(hit[:, ch], ir[:, ch])[:hit_len + ir_len]
                    for ch in range(n_ch)], axis=1).astype(np.float32)
    rev = wet[::-1]
    body = rev[:max(1, len(rev) - hit_len)]     # drop the dry hit at the end
    if len(body) >= n:
        swell = body[-n:].copy()
    else:
        swell = np.zeros((n, n_ch), np.float32)
        swell[-len(body):] = body

    # dB-linear rise across the window: the reversed decay alone puts ~all the
    # energy in the last few hundred ms, which is inaudible under the outgoing
    # loop (measured: -27 dB rel. loop 1.4 s before the cut)
    tt = np.linspace(0.0, 1.0, n, dtype=np.float32)
    swell *= (10.0 ** (rise_db * (1.0 - tt) / 20.0))[:, None]

    fout = min(n, max(1, int(0.005 * sr)))      # no click into the cut
    swell[-fout:] *= np.cos(np.linspace(0.0, np.pi / 2, fout,
                                       dtype=np.float32))[:, None]

    rms = float(np.sqrt((loop_in ** 2).mean()))
    tail = swell[int(n * 0.75):]
    tail_rms = float(np.sqrt((tail ** 2).mean())) if len(tail) else 0.0
    if tail_rms > 1e-9:
        swell *= (rms * 10.0 ** (swell_rel_db / 20.0)) / tail_rms
    return swell


def fade_edges(y, sr, bpm, fade_in_bars, fade_out_bars):
    """Raised-sine fade in from silence and out to silence (exactly 0 at both ends)."""
    n_in = min(bars_to_samples(fade_in_bars, bpm, sr), len(y))
    n_out = min(bars_to_samples(fade_out_bars, bpm, sr), len(y))
    if n_in:
        t = np.linspace(0, np.pi / 2, n_in, dtype=np.float32)
        y[:n_in] *= np.sin(t)[:, None]
    if n_out:
        t = np.linspace(0, np.pi / 2, n_out, dtype=np.float32)
        y[-n_out:] *= np.cos(t)[:, None]
    return y


def inpaint_crop(wav, total_bars, anchor_bars):
    """Middle of a circular inpaint pass: drop the anchor bars at both ends
    (loop tail before the restart, loop head after it). Proportional to
    len(wav) so SA3 hop rounding of the output length can't slide the crop
    off the bar grid."""
    return wav[anchor_bars * len(wav) // total_bars:
               (total_bars - anchor_bars) * len(wav) // total_bars]


def multiband_compress(y, sr, cfg=None):
    """3-band compressor: tame per-band dynamics so no single frequency
    range jumps out unnaturally. Split at 200 Hz / 3 kHz (Linkwitz-Riley
    crossovers, zero-phase), compress each band, sum. Applied per-loop before
    normalization so hot bass or harsh highs are controlled before mixing."""
    if cfg is None:
        cfg = _MBC_DEFAULTS
    ny = sr / 2
    lo_lp = butter(4, cfg["xover_lo"] / ny, btype="low", output="sos")
    mid_hp = butter(4, cfg["xover_lo"] / ny, btype="high", output="sos")
    mid_lp = butter(4, cfg["xover_hi"] / ny, btype="low", output="sos")
    hi_hp = butter(4, cfg["xover_hi"] / ny, btype="high", output="sos")
    lo = sosfiltfilt(lo_lp, y, axis=0)
    mid = sosfiltfilt(mid_lp, sosfiltfilt(mid_hp, y, axis=0), axis=0)
    hi = sosfiltfilt(hi_hp, y, axis=0)
    lo = np.asarray(Compressor(**cfg["lo"])(lo, sr), dtype=np.float32)
    mid = np.asarray(Compressor(**cfg["mid"])(mid, sr), dtype=np.float32)
    hi = np.asarray(Compressor(**cfg["hi"])(hi, sr), dtype=np.float32)
    return (lo + mid + hi).astype(np.float32)


_MBC_DEFAULTS = {
    "xover_lo": 200.0,
    "xover_hi": 5000.0,
    "lo":  {"threshold_db": -18.0, "ratio": 3.0, "attack_ms": 10.0, "release_ms": 150.0},
    "mid": {"threshold_db": -20.0, "ratio": 2.0, "attack_ms": 8.0,  "release_ms": 120.0},
    "hi":  {"threshold_db": -22.0, "ratio": 2.5, "attack_ms": 5.0,  "release_ms": 80.0},
}


def _shelf(y, sr, shelf_hz, gain_db):
    """High-shelf filter: gain_db < 0 cuts above shelf_hz.
    Uses a 2nd-order biquad shelving EQ (audio-standard design).
    Zero-phase via forward-backward lfilter."""
    w0 = 2 * np.pi * shelf_hz / sr
    alpha = np.sin(w0) / 2  # Q ≈ 0.707 (critically damped, no resonance)
    A = 10 ** (gain_db / 40)  # shelf gain (sqrt for biquad formula)

    arg = np.cos(w0)
    b0 = A * ((A + 1) + (A - 1) * arg + 2 * np.sqrt(A) * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * arg)
    b2 = A * ((A + 1) + (A - 1) * arg - 2 * np.sqrt(A) * alpha)
    a0 = (A + 1) - (A - 1) * arg + 2 * np.sqrt(A) * alpha
    a1 = 2 * ((A - 1) - (A + 1) * arg)
    a2 = (A + 1) - (A - 1) * arg - 2 * np.sqrt(A) * alpha

    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1/a0, a2/a0])

    # Zero-phase: forward then backward (same pattern as sosfiltfilt)
    y = lfilter(b, a, y, axis=0)
    y = lfilter(b, a, y[::-1], axis=0)[::-1]
    return np.ascontiguousarray(y).astype(np.float32)


def band_limit(y, sr, low_hz=32.0, high_hz=16000.0, shelf_hz=0.0, shelf_db=0.0):
    """High-pass the boomy, non-musical sub and low-pass harsh sibilance /
    distortion artifacts. 4th-order Butterworth, zero-phase (sosfiltfilt).
    The optional high-shelf is OFF by default: callers that omitted it used
    to get a hidden 5 kHz / -2.5 dB cut. Set low_hz/high_hz to 0 (or None)
    to skip that edge; shelf_db < 0 enables the shelf."""
    ny = sr / 2
    if low_hz and low_hz > 0:
        y = sosfiltfilt(butter(4, low_hz / ny, btype="high", output="sos"),
                        y, axis=0).astype(np.float32)
    # New shelf cut in the vulnerable/artifact band (4-8 kHz)
    if shelf_db < 0 and shelf_hz > 0:
        y = _shelf(y, sr, shelf_hz, shelf_db)
    if high_hz and high_hz > 0 and high_hz < ny:
        y = sosfiltfilt(butter(4, high_hz / ny, btype="low", output="sos"),
                        y, axis=0).astype(np.float32)
    return y


def finalize(y, peak=0.89):
    """Peak-normalize the finished mix to about -1 dBFS."""
    p = np.abs(y).max()
    return y * (peak / p) if p > 0 else y

def roll_sealed_to_parent(parent, raw, sr, bpm, loop_bars, align_tol=0.06):
    """Rotate a sealed (circular) loop onto its parent's downbeat.

    The seal is an SA3 re-render at init_noise_level 0.4: it comes back off
    the parent's downbeat, and build_mix used to trust sealed loops as-is
    (align=False, t=0 cut), so a chain's grooves drifted apart (measured on
    g10-01: -128 ms at slot 3, -569 ms at slot 6).  A sealed loop is
    circular, so np.roll keeps the seam seamless -- unlike a crop, which
    would chop real audio off the head.

    The onset correlation (_chain_start) is ambiguous at the eighth-note
    level (the onset pulse repeats every 0.25 s at 120 BPM), so the beat
    parity is then checked with the backbeat test and an odd-beat slip is
    rolled out; a half-bar tie cannot be resolved and is left alone.
    Returns (rolled_array, info) with info["sealed_roll_ms"] and
    info["sealed_roll_err_ms"] (the _chain_start residual, ms).
    """
    rot, rerr = _chain_start(parent, raw, sr, bpm, loop_bars)
    rolled = np.roll(raw, -int(rot), axis=0) if rot else raw
    info = {"sealed_roll_ms": round(rot * 1000.0 / sr, 1)}
    if rerr is not None:
        info["sealed_roll_err_ms"] = round(float(rerr) * 1000.0, 1)
    try:
        pc, _ = _backbeat_phase(rolled, bpm, sr)
        pp, _ = _backbeat_phase(parent, bpm, sr)
        off = (pc - pp) % 4
        if off in (1, 3):
            beat = int(round(60.0 / bpm * sr))
            rolled = np.roll(rolled, -off * beat, axis=0)
            info["parity_fix_beats"] = off
            info["sealed_roll_ms"] = round(
                info["sealed_roll_ms"] + off * beat * 1000.0 / sr, 1)
    except Exception:  # noqa: BLE001
        pass
    return rolled.astype(np.float32, copy=False), info
