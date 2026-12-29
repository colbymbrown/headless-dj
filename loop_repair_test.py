#!/usr/bin/env python3
"""A/B test: does a circular-context img2img pass on SA3 fix a silent tail?

Repro of the LoopGen (2504.04466) idea for SA3's latent diffusion:
init_audio = [loop's last 2 bars][loop's 8 bars][loop's first 2 bars], so the
model SEES the tail wrap into the head while generating. duration == that whole
circular preview; we then extract the MIDDLE 8 bars as the repaired loop.

  ./loop_repair_test.py --prepare   # CPU: pick worst-tail slot, stage init_audio (no GPU)
  ./loop_repair_test.py --gen       # GPU: run SA3, A/B the tail, save flacs

--prepare writes artifacts/loop_repair/*.json + init_audio.flac + original.flac.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

import mix
import dj

SR = mix.SR
OUT = Path("artifacts/loop_repair")
OUT.mkdir(parents=True, exist_ok=True)


def prepared_loops():
    """Reconstruct each slot's PREPARED (beat-locked) loop, chained."""
    data = json.load(open("mixes/mix_2026-09-27_213413_30min.json"))
    prev = None
    for r in data["slots"]:
        raw, sr = sf.read(r["path"], dtype="float32", always_2d=True)
        loop, _ = mix.prepare_loop(raw, sr, r["bpm"], r["loop_bars"],
                                   stretch=True, align=True, align_ref=prev,
                                   max_silence=0.2)
        prev = loop
        yield r, loop


def tail_db(loop, bpm):
    n = mix.bars_to_samples(1, bpm, SR)
    bars = [np.sqrt((loop[k * n:(k + 1) * n] ** 2).mean()) for k in range(8)]
    last = 20 * np.log10(bars[7] + 1e-12)
    med = 20 * np.log10(np.median(bars[:7]) + 1e-12)
    return last - med


def build_slot_prompt(r):
    """Reconstruct the original slot prompt so the repair stays on-character."""
    sl = dj.Slot(index=r["index"], gene_id=r["gene_id"], gene_text=r["gene_text"],
                 bpm=r["bpm"], key=r["key"], camelot=r["camelot"], seed=r["seed"],
                 gen_seconds=r["gen_seconds"], loop_bars=r["loop_bars"],
                 prev_seed=r["prev_seed"], strength=r["strength"])
    return sl.prompt


def prepare():
    slots = list(prepared_loops())
    worst = min(slots, key=lambda rl: tail_db(rl[1], rl[0]["bpm"]))  # quietest last bar
    r, loop = worst
    bpm = r["bpm"]
    n = mix.bars_to_samples(1, bpm, SR)
    circ = np.concatenate([loop[-2 * n:], loop, loop[:2 * n]], axis=0)  # 12 bars
    sf.write(OUT / "original.flac", loop, SR)
    sf.write(OUT / "init_audio.flac", mix.rms_normalize(circ), SR)
    json.dump({"path": r["path"], "bpm": bpm, "index": r["index"],
               "prompt": build_slot_prompt(r),
               "gen_seconds": round(len(circ) / SR, 2),
               "original_tail_db": float(tail_db(loop, bpm))},
              open(OUT / "state.json", "w"), indent=2)
    print(f"staged slot {r['index']} {r['path']}")
    print(f"  original tail drop: {tail_db(loop, bpm):+.1f} dB (last bar vs median)")
    print(f"  circular init_audio: {len(circ)/SR:.1f}s (tail2+8+head2 bars)")
    print(f"  prompt: {build_slot_prompt(r)}")


def measure_tail(y, bpm):
    n = mix.bars_to_samples(1, bpm, SR)
    # y is the extracted middle 8 bars -> measure its last bar
    y8 = y[:8 * n]
    bars = [np.sqrt((y8[k * n:(k + 1) * n] ** 2).mean()) for k in range(8)]
    last = 20 * np.log10(bars[7] + 1e-12)
    med = 20 * np.log10(np.median(bars[:7]) + 1e-12)
    return last - med, bars


def crossfaded(loop, bpm):
    """Seal the loop in DSP: last bar crossfades into bar 1, so the tail
    connects to the head by construction. The model then just re-renders it."""
    n = mix.bars_to_samples(1, bpm, SR)
    t = np.linspace(0, np.pi / 2, n, dtype=np.float32)[:, None]
    out = loop.copy()
    out[-n:] = loop[-n:] * np.cos(t) + loop[:n] * np.sin(t)
    return out


def gen():
    st = json.load(open(OUT / "state.json"))
    model = dj.load_model()
    circ, sr = sf.read(OUT / "init_audio.flac", dtype="float32", always_2d=True)
    loop, _ = sf.read(OUT / "original.flac", dtype="float32", always_2d=True)
    n = mix.bars_to_samples(1, st["bpm"], SR)
    # DSP-only baseline: no model, just the sealed crossfade
    sealed = crossfaded(loop, st["bpm"])
    sf.write(OUT / "sealed_dsp.flac", sealed, SR)
    drop, _ = measure_tail(sealed, st["bpm"])
    print(f"  DSP-only crossfade:  last-bar drop {drop:+.1f} dB")
    base = dict(prompt=st["prompt"], negative_prompt=dj.NEGATIVE,
                duration=st["gen_seconds"], steps=8, cfg_scale=1.5)
    variants = [
        ("circ_n0.75", circ, 0.75),
        ("sealed_n0.4", mix.rms_normalize(
            np.concatenate([sealed[-2 * n:], sealed, sealed[:2 * n]])), 0.4),
    ]
    for name, init, noise in variants:
        kw = dict(base, seed=st["index"] * 1000 + 9,
                  init_audio=(SR, np.ascontiguousarray(init, np.float32)),
                  init_noise_level=noise)
        wav = model.generate(**kw).cpu().numpy()[0].T
        mid = len(wav) // 2
        y = wav[mid - 4 * n:mid + 4 * n]
        if len(y) < 8 * n:
            y = np.pad(y, ((0, 8 * n - len(y)), (0, 0)))
        drop, _ = measure_tail(y, st["bpm"])
        sf.write(OUT / f"{name}.flac", y, SR)
        print(f"  {name}: last-bar drop {drop:+.1f} dB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--gen", action="store_true")
    a = ap.parse_args()
    if a.prepare:
        prepare()
    if a.gen:
        gen()
    if not a.prepare and not a.gen:
        ap.print_help()


if __name__ == "__main__":
    main()