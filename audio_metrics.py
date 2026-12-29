"""Loudness / exposure metrics for the garden mixes (no GPU, no new deps).

Single source of truth for "does this file behave like ordinary commercial
music at the same playback volume".  Pure numpy/scipy/soundfile.

    python audio_metrics.py <files...>        # table + non-zero exit on failure
    python audio_metrics.py --json <files...>

Metric definitions
------------------
integrated_lufs   ITU-R BS.1770-4 K-weighted, 400 ms blocks / 75 % overlap,
                  -70 LUFS absolute and -10 LU relative gating.
short_term_max    loudest 3 s window (1 s hop), ungated.
true_peak         4x oversampled peak, dBTP.
plr               true_peak - integrated_lufs (peak-to-loudness ratio).
kurtosis          1 s non-overlapping windows, m4/m2^2 on the mono sum
                  (Gaussian = 3; impulsive material runs much higher).
octave_balance    band RMS (dBFS) from Welch PSD, scaling='spectrum'.
resonance         per 5 s segment: peak of the PSD against a 1/3-octave
                  smoothed version of itself, in dB.  A narrow resonance that
                  persists shows up as a large excess; broadband material
                  cannot, which is the point.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, resample_poly, sosfilt, sosfiltfilt, welch

# ---- acceptance thresholds (see plan: garden-audio-safety-chain.md) --------
# Calibrated 2026-12-16 against the 54-file baseline (music-garden/
# audio_baseline.txt): the first-pass numbers rejected every single file, i.e.
# they measured "is there a tone" rather than "is this a defect".
TARGETS = {
    "lufs_target": -16.0,
    "lufs_tol": 0.5,
    "short_term_rel_max": 5.0,     # loudest 3 s window vs integrated loudness
                                   # (baseline: median 2.7 LU, max 6.7 LU)
    "true_peak_max": -1.5,         # dBTP
    "plr_min": 8.0,                # baseline 8.9 - 19.5 LU
    "kurt_p95_max": 12.0,          # baseline p90 12.2, median 6.7
    "kurt_max": 40.0,              # baseline median 17, p90 52, max 121
                                   # (121 == clicks/glitches in a smooth window)
    "loud_band_excess_max": 1.0,   # 2-6 kHz RMS vs 200-2000 Hz RMS
    "air_min_rel": -30.0,          # 8-16 kHz relative to total RMS
    "resonance_max_db": 25.0,      # persistent narrowband excess; baseline
                                   # p90 29.8, max 35.4, 11/54 files over 25
}

BANDS = [(20.0, 200.0), (200.0, 2000.0), (2000.0, 6000.0),
         (6000.0, 8000.0), (8000.0, 16000.0), (16000.0, 20000.0)]
BAND_NAMES = ["lo", "mid", "loud", "hi6", "air", "top"]


# ------------------------------------------------------------------ helpers --
def as_stereo(y):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    return y


def _kweight_coeffs(sr):
    """Two biquads: +4 dB high shelf @1681 Hz, then high pass @38 Hz."""
    G, Q, fc = 3.999843853973347, 0.7071752369554196, 1681.974450955533
    K = np.tan(np.pi * fc / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = [(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0,
          (Vh - Vb * K / Q + K * K) / a0]
    a1 = [1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0]
    Q2, fc2 = 0.5003270373238773, 38.13547087602444
    K = np.tan(np.pi * fc2 / sr)
    a0 = 1.0 + K / Q2 + K * K
    b2 = [1.0 / a0, -2.0 / a0, 1.0 / a0]
    a2 = [1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q2 + K * K) / a0]
    return (b1, a1), (b2, a2)


def _block_meansq(y, sr, block_s=0.1, chunk_s=60.0):
    """Mean square per 100 ms block per channel, K-weighted, streamed."""
    y = as_stereo(y)
    n = y.shape[0]
    blk = int(round(block_s * sr))
    nblk = n // blk
    if nblk == 0:
        return np.zeros((0, y.shape[1]))
    out = np.zeros((nblk, y.shape[1]), dtype=np.float64)
    (b1, a1), (b2, a2) = _kweight_coeffs(sr)
    zi1 = np.zeros((max(len(a1), len(b1)) - 1, y.shape[1]))
    zi2 = np.zeros((max(len(a2), len(b2)) - 1, y.shape[1]))
    chunk = int(chunk_s * sr)
    done = 0
    while done < nblk:
        nblk_here = min(nblk - done, chunk // blk)
        seg = y[done * blk:(done + nblk_here) * blk].astype(np.float64)
        seg, zi1 = lfilter(b1, a1, seg, axis=0, zi=zi1)
        seg, zi2 = lfilter(b2, a2, seg, axis=0, zi=zi2)
        ms = (seg ** 2).reshape(nblk_here, blk, y.shape[1]).mean(axis=1)
        out[done:done + nblk_here] = ms
        done += nblk_here
    return out


# ------------------------------------------------------------------ metrics --
def integrated_lufs(y, sr):
    ms = _block_meansq(y, sr, 0.1)
    if len(ms) < 4:
        return float("-inf")
    # 400 ms blocks, 75 % overlap -> 4 x 100 ms blocks, hop 100 ms
    win = np.lib.stride_tricks.sliding_window_view(ms, 4, axis=0).mean(axis=2)
    power = win.sum(axis=1)                       # L+R weights are 1.0
    with np.errstate(divide="ignore"):
        loud = -0.691 + 10.0 * np.log10(np.maximum(power, 1e-30))
    keep = loud > -70.0
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10.0 * np.log10(power[keep].mean()) - 10.0
    keep &= loud > rel
    if not keep.any():
        return float("-inf")
    return float(-0.691 + 10.0 * np.log10(power[keep].mean()))


def short_term_max(y, sr, window_s=3.0, hop_s=1.0):
    ms = _block_meansq(y, sr, 0.1)
    n = int(round(window_s / 0.1))
    hop = max(1, int(round(hop_s / 0.1)))
    if len(ms) < n:
        return float("nan")
    best = -np.inf
    for i in range(0, len(ms) - n + 1, hop):
        p = ms[i:i + n].mean(axis=0).sum()
        best = max(best, -0.691 + 10.0 * np.log10(max(p, 1e-30)))
    return float(best)


def true_peak(y, sr, oversample=4, block_s=10.0, pad_s=0.05):
    """4x oversampled peak in dBTP, blockwise (long files stay in RAM)."""
    y = as_stereo(y)
    n = y.shape[0]
    blk = int(block_s * sr)
    pad = int(pad_s * sr)
    if blk <= 2 * pad:
        blk = n
    peak = 0.0
    for start in range(0, n, blk):
        a = max(0, start - pad)
        b = min(n, start + blk + pad)
        seg = y[a:b].astype(np.float64)
        up = resample_poly(seg, oversample, 1, axis=0)
        peak = max(peak, float(np.abs(up).max()))
    return float(20.0 * np.log10(max(peak, 1e-12)))


def kurtosis_stats(y, sr, window_s=1.0, chunk_s=30.0, active_db=20.0):
    """(p95, max) of 1 s window kurtosis over ACTIVE windows only.

    A silent window with one transient in it has a huge kurtosis (measured
    p95 30-46 on sparse mixes) and says nothing about harshness, so windows
    more than `active_db` below the median window RMS are skipped.

    Chunked so a 30 min mix does not need a float64 copy of itself.
    """
    y = as_stereo(y)
    win = int(window_s * sr)
    n = y.shape[0] // win
    if n == 0:
        return float("nan"), float("nan")
    per_win = np.full(n, np.nan, dtype=np.float64)
    rms_win = np.zeros(n, dtype=np.float64)
    per_chunk = max(1, int(chunk_s * sr) // win)
    for c0 in range(0, n, per_chunk):
        c1 = min(n, c0 + per_chunk)
        seg = y[c0 * win:c1 * win].astype(np.float64).reshape(c1 - c0, win, y.shape[1])
        m2 = (seg ** 2).mean(axis=1)
        m4 = (seg ** 4).mean(axis=1)
        rms_win[c0:c1] = np.sqrt(m2).max(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = m4 / np.maximum(m2 ** 2, 1e-30)
        k = np.where(m2 > 1e-12, k, np.nan)
        per_win[c0:c1] = np.nanmax(k, axis=1)
    good = np.isfinite(per_win)
    if good.any():
        floor = float(np.median(rms_win[good])) * 10.0 ** (-active_db / 20.0)
        active = good & (rms_win >= max(floor, 1e-6))
        if active.any():
            per_win = per_win[active]
        else:
            per_win = per_win[good]
    else:
        return float("nan"), float("nan")
    return float(np.percentile(per_win, 95)), float(per_win.max())


def avg_psd(x, sr, nperseg=1 << 15, chunk_s=60.0):
    """Average periodogram, chunked: welch() on a 30 min signal costs GBs."""
    nperseg = int(min(nperseg, len(x)))
    chunk = max(nperseg, int(chunk_s * sr))
    acc = None
    n = 0
    for start in range(0, len(x), chunk):
        seg = x[start:start + chunk]
        if len(seg) < nperseg:
            continue
        f, p = welch(seg, sr, nperseg=nperseg, scaling="spectrum")
        acc = p if acc is None else acc + p
        n += 1
    if acc is None:
        return np.array([0.0]), np.array([0.0])
    return f, acc / max(n, 1)


def octave_balance(y, sr):
    """Band RMS in dBFS + band levels relative to total RMS in dB."""
    y = as_stereo(y)
    mono = y.mean(axis=1).astype(np.float64)
    f, p = avg_psd(mono, sr)
    ny = sr / 2.0
    bands = {}
    for name, (lo, hi) in zip(BAND_NAMES, BANDS):
        if lo >= ny:
            bands[name] = float("-inf")
            continue
        sel = (f >= lo) & (f < min(hi, ny))
        bands[name] = float(10.0 * np.log10(max(p[sel].sum(), 1e-30)))
    total = float(10.0 * np.log10(max(sum(10 ** (v / 10.0) for v in bands.values()
                                           if np.isfinite(v)), 1e-30)))
    rel = {k: (v - total if np.isfinite(v) else float("-inf"))
           for k, v in bands.items()}
    return {"bands_dbfs": bands, "rel_db": rel, "total_dbfs": total}


def spectral_tilt(y, sr, lo=100.0, hi=10000.0):
    """Least-squares slope of the long-term PSD, dB per octave (power).

    Higher (less negative) = brighter.  A "warmer" master moves it down; it is
    reported, not gated, because the right value depends on the genre.
    """
    y = as_stereo(y)
    mono = y.mean(axis=1).astype(np.float64)
    f, p = avg_psd(mono, sr, nperseg=1 << 15)
    sel = (f >= lo) & (f <= hi) & (p > 1e-20)
    if sel.sum() < 8:
        return float("nan")
    x = np.log2(f[sel])
    ydb = 10.0 * np.log10(p[sel])
    slope = np.polyfit(x, ydb, 1)[0]
    return float(slope)


def _log_smooth_psd(f, p, lo=40.0, hi=None, res_per_oct=48, smooth_oct=1.0 / 3.0):
    """Smooth a PSD over ~1/3 octave in log-frequency; returns on f's grid."""
    ny = f[-1]
    hi = hi if hi is not None else min(16000.0, ny)
    if hi <= lo:
        return p
    grid = lo * 2.0 ** (np.arange(0, np.log2(hi / lo) * res_per_oct + 1) / res_per_oct)
    idx = np.clip(np.searchsorted(f, grid), 1, len(f) - 1)
    pg = p[idx]
    k = max(1, int(round(smooth_oct * res_per_oct)))
    ker = np.ones(k) / k
    pg_s = np.convolve(pg, ker, mode="same")
    # back onto f's grid in log-frequency
    return np.interp(np.log2(np.maximum(f, lo)), np.log2(grid), pg_s)


def resonance_report(y, sr, segment_s=5.0, f_lo=200.0, f_hi=12000.0,
                     thresh_db=TARGETS["resonance_max_db"]):
    """Narrowband excess over a 1/3-octave baseline, per 5 s segment.

    Returns both the loudest single-segment excess and the *persistent* one:
    a tonal note smears out over 5 s and looks like a peak, but a real
    resonance sits at the same frequency for segment after segment.  Only the
    persistent figure is gated on (>= 3 consecutive segments, same frequency
    within 3 %).
    """
    y = as_stereo(y)
    mono = y.mean(axis=1).astype(np.float64)
    seg_n = int(segment_s * sr)
    nseg = max(1, len(mono) // seg_n)
    nperseg = 1 << 14
    worst = float("-inf")
    worst_hz = 0.0
    worst_t = 0.0
    seg_peak = []          # (freq, excess) per segment
    for i in range(nseg):
        seg = mono[i * seg_n:(i + 1) * seg_n]
        if len(seg) < nperseg:
            continue
        f, p = welch(seg, sr, nperseg=nperseg, scaling="spectrum")
        base = _log_smooth_psd(f, p)
        sel = (f >= f_lo) & (f <= min(f_hi, sr / 2))
        with np.errstate(divide="ignore"):
            ex = 10.0 * np.log10(np.maximum(p[sel], 1e-30)
                                 / np.maximum(base[sel], 1e-30))
        if ex.size == 0:
            seg_peak.append((0.0, float("-inf")))
            continue
        j = int(np.argmax(ex))
        f_pk, e_pk = float(f[sel][j]), float(ex[j])
        seg_peak.append((f_pk, e_pk))
        if e_pk > worst:
            worst, worst_hz, worst_t = e_pk, f_pk, i * segment_s

    # persistence: consecutive segments flagging the same frequency
    best_run = 0
    best_run_hz = 0.0
    best_run_ex = float("-inf")
    run = 0
    run_hz = 0.0
    run_ex = float("-inf")
    for f_pk, e_pk in seg_peak:
        hit = e_pk > thresh_db
        same = hit and run > 0 and abs(f_pk - run_hz) / max(run_hz, 1e-9) < 0.03
        if hit and (run == 0 or same):
            run += 1
            run_hz = f_pk if same else f_pk
            run_ex = max(run_ex, e_pk)
        elif hit:
            run, run_hz, run_ex = 1, f_pk, e_pk
        else:
            run, run_hz, run_ex = 0, 0.0, float("-inf")
        if run > best_run:
            best_run, best_run_hz, best_run_ex = run, run_hz, run_ex
    persistent_s = best_run * segment_s
    return {"max_excess_db": worst, "worst_hz": worst_hz, "worst_t": worst_t,
            "persistent_s": persistent_s, "persistent_hz": best_run_hz,
            "persistent_max_excess_db": best_run_ex,
            "n_segments": nseg,
            "n_segments_over": sum(1 for _, e in seg_peak if e > thresh_db)}


# ------------------------------------------------------------------ driver ---
def analyze(y, sr, with_resonance=True):
    y = as_stereo(y)
    lufs = integrated_lufs(y, sr)
    tp = true_peak(y, sr)
    k95, kmax = kurtosis_stats(y, sr)
    ob = octave_balance(y, sr)
    m = {
        "sr": int(sr),
        "dur_s": round(len(y) / sr, 2),
        "integrated_lufs": round(lufs, 2),
        "short_term_max": round(short_term_max(y, sr), 2),
        "true_peak": round(tp, 2),
        "plr": round(tp - lufs, 2),
        "kurtosis_p95": round(k95, 2),
        "kurtosis_max": round(kmax, 2),
        "band_dbfs": {k: round(v, 2) for k, v in ob["bands_dbfs"].items()},
        "band_rel_db": {k: round(v, 2) for k, v in ob["rel_db"].items()},
        "loud_band_excess": round(ob["bands_dbfs"]["loud"] - ob["bands_dbfs"]["mid"], 2),
        "air_rel_db": round(ob["rel_db"]["air"], 2),
        "spectral_tilt_db_oct": round(spectral_tilt(y, sr), 2),
    }
    if with_resonance:
        m["resonance"] = resonance_report(y, sr)
    return m


def check(m, targets=None, safety_only=False):
    """Return a list of human-readable failures (empty == inside spec).

    safety_only: skip the 8-16 kHz 'air' criterion -- it is tonal taste, not
    an ear-safety limit, and a short/partial mix trips it harmlessly."""
    t = dict(TARGETS, **(targets or {}))
    bad = []
    if abs(m["integrated_lufs"] - t["lufs_target"]) > t["lufs_tol"]:
        bad.append(f"lufs {m['integrated_lufs']} not {t['lufs_target']} +/- {t['lufs_tol']}")
    st_rel = m["short_term_max"] - m["integrated_lufs"]
    if st_rel > t["short_term_rel_max"]:
        bad.append(f"short-term max {m['short_term_max']} is +{st_rel:.1f} LU over "
                   f"integrated (> {t['short_term_rel_max']})")
    if m["true_peak"] > t["true_peak_max"]:
        bad.append(f"true peak {m['true_peak']} > {t['true_peak_max']}")
    if m["plr"] < t["plr_min"]:
        bad.append(f"PLR {m['plr']} < {t['plr_min']} LU")
    if m["kurtosis_p95"] > t["kurt_p95_max"]:
        bad.append(f"kurtosis p95 {m['kurtosis_p95']} > {t['kurt_p95_max']}")
    if m["kurtosis_max"] > t["kurt_max"]:
        bad.append(f"kurtosis max {m['kurtosis_max']} > {t['kurt_max']}")
    if m["loud_band_excess"] > t["loud_band_excess_max"]:
        bad.append(f"2-6 kHz band +{m['loud_band_excess']} dB over mids "
                   f"(> {t['loud_band_excess_max']})")
    if not safety_only and m["air_rel_db"] < t["air_min_rel"]:
        bad.append(f"8-16 kHz {m['air_rel_db']} dB rel total (< {t['air_min_rel']})")
    res = m.get("resonance")
    if res and res["persistent_s"] > 0 and \
            res["persistent_max_excess_db"] > t["resonance_max_db"]:
        bad.append(f"persistent resonance +{res['persistent_max_excess_db']:.1f} dB "
                   f"@ {res['persistent_hz']:.0f} Hz for {res['persistent_s']:.0f}s "
                   f"(> {t['resonance_max_db']})")
    return bad


def safety_check(m, targets=None):
    """check() limited to the loudness / ear-safety criteria: level, true
    peak, short-term max, PLR, kurtosis, the 2-6 kHz band excess and a
    persistent resonance.  A mix that fails this is not written."""
    return check(m, targets=targets, safety_only=True)


def analyze_file(path, with_resonance=True):
    y, sr = sf.read(path, always_2d=True, dtype="float32")
    return analyze(y, sr, with_resonance=with_resonance)


def _fmt_row(name, m, bad):
    res = m.get("resonance") or {}
    return (f"{name:<26} {m['dur_s']:>7.0f}s  {m['integrated_lufs']:>7.2f} LUFS  "
            f"stmax {m['short_term_max']:>6.1f}  TP {m['true_peak']:>5.2f}  "
            f"PLR {m['plr']:>5.1f}  k95 {m['kurtosis_p95']:>4.1f}  "
            f"loud {m['loud_band_excess']:>+5.1f}  air {m['air_rel_db']:>6.1f}  "
            f"tilt {m['spectral_tilt_db_oct']:>6.2f}  "
            f"res {res.get('persistent_max_excess_db', float('nan')):>5.1f}"
            f"@{res.get('persistent_hz', 0):>5.0f}Hz/{res.get('persistent_s', 0):>3.0f}s  "
            f"{'FAIL: ' + '; '.join(bad) if bad else 'ok'}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in argv
    if as_json:
        argv.remove("--json")
    if not argv:
        print(__doc__)
        return 2
    rc = 0
    out = {}
    for path in argv:
        m = analyze_file(path)
        out[path] = m
        if not as_json:
            bad = check(m)
            rc = rc or (1 if bad else 0)
            print(_fmt_row(path.split("/")[-1], m, bad))
    if as_json:
        print(json.dumps(out, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
