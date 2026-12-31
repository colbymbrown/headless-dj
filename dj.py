#!/usr/bin/env python3
"""headless-dj: a daily Stable Audio 3 DJ mix bot.

Picks a style, tempo and key; generates 16-bar loops; matches each loop's tempo
to the mix tempo, beat-aligns it, and blends it into the running mix with a
bar-length bass-swap crossfade. Fades in from and out to silence.

  ./dj.py --plan-only                 # print the plan, no GPU needed
  ./dj.py --minutes 15                # generate + blend + write mixes/*.flac
  ./dj.py --minutes 15 --mix-only     # re-render from cached loops, no GPU
"""
import argparse
import datetime as dt
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import soundfile as sf

import mix
import genes
import vram

SR = mix.SR
NEGATIVE = ("vocals, singing, speech, voice, acapella, low quality, muffled, "
            "noisy, distorted, silence, intro, outro, drone, breakdown")

# style -> (bpm range, prompt variants). Seed population for the gene pool
# (genes.py): used only to create gene_pool.json on first run. After that the
# pool evolves on its own via web.py votes; one mix = one gene trial.
STYLES = {
    "deep house": ((118, 125), [
        "warm analog bassline, lush pads, shuffling hi-hats, Rhodes chords",
        "deep sub bass, filtered disco strings, groovy bassline, soft claps",
        "dubby chords, swung percussion, organic house groove, congas",
    ]),
    "tech house": ((122, 128), [
        "rolling tech house bassline, crisp hats, vocal chops, tight kick",
        "punchy kick, tribal percussion, filtered stab, jacking groove",
        "acid bassline, dry claps, tight shaker, warehouse groove",
    ]),
    "melodic techno": ((122, 128), [
        "arpeggiated analog synth, deep rolling bass, atmospheric pads",
        "driving bassline, emotive minor chords, wide reverb, hypnotic arp",
        "modulated saw lead, tom groove, dark pad, rolling sub bass",
    ]),
    "techno": ((128, 138), [
        "relentless four on the floor, industrial percussion, hypnotic loop",
        "hard kick, offbeat open hat, metallic stab, tunnel groove",
        "driving kick, distorted bass, rave stab, relentless groove",
    ]),
    "minimal": ((122, 128), [
        "sparse percussion, deep sub bass, subtle clicks, dubby chords",
        "tight minimal groove, rimshots, warm sub, micro-house textures",
    ]),
    "progressive house": ((122, 128), [
        "chugging bassline, layered pads, plucked synth, wide stereo field",
        "rolling bass, gated pad, dreamy lead, hypnotic groove",
    ]),
    "disco house": ((118, 124), [
        "live disco bassline, string stabs, wah guitar, congas, tight kit",
        "filtered disco loop, funky guitar, lush strings, punchy drums",
    ]),
    "afro house": ((118, 126), [
        "organic afro percussion, deep bass, marimba melody, warm pads",
        "tribal drums, rolling bassline, kalimba lead, hypnotic chant-free groove",
    ]),
    "trance": ((132, 140), [
        "rolling bassline, supersaw chords, uplifting arpeggio, gated pads",
        "driving kick, plucked arp, euphoric pad, offbeat bass",
    ]),
    "uk garage": ((128, 136), [
        "swung 2-step garage drums, sub bass, chopped vocal-free chords",
        "shuffled garage beat, deep sub, organ stab, skippy percussion",
    ]),
    "drum and bass": ((172, 176), [
        "rolling breakbeat, reese bass, atmospheric pad, amen chops",
        "liquid dnb drums, deep sub bass, soulful chords, tight breaks",
    ]),
    "electro": ((126, 134), [
        "electro breakbeat, 808 bass, robotic vocoder-free synth, drum machine",
        "808 drums, syncopated bass, detuned lead, electro groove",
    ]),
}

# Camelot wheel -> key name for the prompt. Neighbours mix cleanly, which is
# the only reason to bother: the model does not reliably honour the key.
CAMELOT = {
    ("A", 1): "Ab minor", ("A", 2): "Eb minor", ("A", 3): "Bb minor",
    ("A", 4): "F minor",  ("A", 5): "C minor",  ("A", 6): "G minor",
    ("A", 7): "D minor",  ("A", 8): "A minor",  ("A", 9): "E minor",
    ("A", 10): "B minor", ("A", 11): "F# minor", ("A", 12): "C# minor",
    ("B", 1): "B major",  ("B", 2): "F# major", ("B", 3): "C# major",
    ("B", 4): "Ab major", ("B", 5): "Eb major", ("B", 6): "Bb major",
    ("B", 7): "F major",  ("B", 8): "C major",  ("B", 9): "G major",
    ("B", 10): "D major", ("B", 11): "A major", ("B", 12): "E major",
}


class UnsafeMix(RuntimeError):
    """The mastered mix failed the loudness / ear-safety spec and was not
    written (the caller keeps the previous mix)."""


@dataclass
class Slot:
    index: int
    gene_id: int
    gene_text: str
    bpm: float
    key: str
    camelot: str
    seed: int
    gen_seconds: float
    loop_bars: int
    prev_seed: int | None = None
    strength: float | None = None
    noise_level: float | None = None   # init_noise_level actually used (set by generate_slot)
    path: str = ""
    tiled_bars: int | None = None   # set by build_mix: silence fallback's sub-loop

    @property
    def prompt(self):
        clauses = self.gene_text.split(", ")
        # Rotate clause order per slot so the transformer's positional bias
        # (earlier tokens weighted more) cycles through all parts of the
        # prompt. Prevents the img2img chain from fixating on one element
        # (e.g. hi-hats) while ignoring bass/chords/melody.
        if len(clauses) > 1:
            r = self.index % len(clauses)
            clauses = clauses[r:] + clauses[:r]
        gene = ", ".join(clauses)
        # Key is back in the prompt: recent mixes drifted into chaotic progressions.
        # The model honours it loosely at best, but it costs nothing and hints the
        # harmony. Camelot bookkeeping still does the real clean-blend work.
        key = f" in {self.key}" if self.key else ""
        bpm = int(round(self.bpm))
        return (f"{bpm} BPM loop{key}, {gene}, "
                f"stereo club mix, instrumental, steady {bpm} BPM pulse")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def make_plan(args):
    """This mix is a trial of a randomly picked gene. Tempo drifts slowly
    across the mix within the gene's bpm range; keys move every few loops."""
    rng = random.Random(args.seed)
    pool = genes.load()
    trial = genes.pick_trial(pool["genes"], rng, contains=args.style)
    bpm_lo, bpm_hi = trial["bpm_lo"], trial["bpm_hi"]

    # Fixed tempo for the whole mix, drawn at random from the gene's range.
    # A single constant BPM (rather than progressive drift) is what produces
    # the cleanest blends.
    bpm = rng.uniform(bpm_lo, bpm_hi) if args.bpm is None else args.bpm
    keys = _key_iter(rng, args.loops_per_key)

    target_s = args.minutes * 60.0
    preroll = 6.0  # headroom to find the downbeat and still get a full loop
    slots, total = [], 0.0
    i = 0
    while total < target_s:
        letter, num = next(keys)
        bar_s = mix.sec_per_bar(bpm)
        want = args.loop_bars * bar_s + preroll
        slots.append(Slot(
            index=i,
            gene_id=trial["id"],
            gene_text=trial["text"],
            bpm=bpm,
            key=CAMELOT[(letter, num)],
            camelot=f"{num}{letter}",
            seed=args.seed + i,
            gen_seconds=round(want, 2),
            loop_bars=args.loop_bars,
        ))
        # each groove plays `plays` times before the next blends in, so a
        # phrase establishes instead of vanishing after one pass.
        total += (args.plays * args.loop_bars - args.xfade_bars) * bar_s
        i += 1
    # Slow LFO on the img2img transform strength: a sine with a 12-loop period
    # and +-0.05 depth around --transform-strength. High points stay close to the
    # previous loop (coherent), low points wander (fresh material), so the mix
    # breathes instead of degenerating into one looping cell.
    if args.transform_strength > 0:
        period, depth = 12, 0.05
        for sl in slots:
            sl.strength = round(min(0.85, max(0.25, args.transform_strength +
                depth * math.sin(2 * math.pi * sl.index / period))), 3)
    for i in range(1, len(slots)):
        slots[i].prev_seed = slots[i - 1].seed
    return slots, bpm, pool, trial


def _key_iter(rng, loops_per_key):
    """Walk the Camelot wheel: same / +-1 number, or relative major-minor."""
    num, letter = rng.randint(1, 12), rng.choice("AB")
    while True:
        for _ in range(loops_per_key):
            yield letter, num
        if rng.random() < 0.25:
            letter = "B" if letter == "A" else "A"
        else:
            num = (num - 1 + rng.choice([1, -1])) % 12 + 1


# ------------------------------------------------------------- generation ---

def load_model():
    from stable_audio_3 import StableAudioModel

    # Wait for GPU if another process is using it. The wait + allocation are
    # inside the cross-process load lock so two jobs can't both pass their
    # free-VRAM snapshot and OOM each other mid-load.
    with vram.gpu_load_lock():
        vram.wait_for_vram(target_gb=11.0, poll_s=5)

        print("loading stable-audio-3-medium (first run downloads ~5GB)...",
              flush=True)
        model = StableAudioModel.from_pretrained("medium")
    sr = int(model.model.sample_rate)
    if sr != SR:
        raise SystemExit(f"model sampling rate {sr} != mixer's {SR}; update mix.SR")
    return model


def loop_path(slot, loops_dir, args):
    """Cache name for a slot's raw (unstretched) generation.

    Includes the gene id (gene text is immutable per id) plus --steps,
    --guidance and the transform strength + previous loop's seed: they all
    change the audio, so they are part of the cache key. a<N> = prompt/trim
    logic version (a6: per-slot high-shelf disabled by default -- it was
    applied to every generation, every img2img condition and every seal (the
    seal silently used band_limit's 5 kHz / -2.5 dB default), so the tilt
    compounded down the chain and made the mids clump; the low-pass guard
    remains. a5: generation output band-limited at source -- SA3's decoder
    emits near-Nyquist hash that iterated img2img conditioning ratchets up
    ~13 dB over an 80-slot chain, then the mastering limiter intermodulates
    into audible grit; a4: SA3 generator with native init_audio; a3: key
    added to the prompt; a2: img2img conds depend on how the parent was
    trimmed).
    """
    ts = slot.strength if slot.strength is not None else args.transform_strength
    xf = (f"_x{ts:g}"
          + (f"p{slot.prev_seed}" if slot.prev_seed is not None else "")
          if args.transform_strength > 0 else "")
    return Path(loops_dir) / (
        f"gene{slot.gene_id}_{slug(slot.gene_text.split(',')[0])}_{int(round(slot.bpm))}"
        f"_{slot.seed}_s{args.steps}_g{args.guidance:g}{xf}_a6.flac")


def sealed_path(slot, loops_dir, args):
    """Cache name for the inpaint-sealed re-render: derived from the raw loop
    path, so a regenerated raw loop gets a fresh sealed file. n0.4 = the
    validated init_noise_level for the circular inpaint pass; 12 = the
    2-anchor-bars-each-side layout (10 bars was tried: SA3's end-of-generation
    decay bled into the last heard bar and left tail dips)."""
    p = Path(loop_path(slot, loops_dir, args))
    return p.with_name(p.stem + "_inpaint12_n0.4.flac")


def is_sealed(path):
    """True if `path` is an inpaint-sealed render (trusted as-is: already an
    8-bar loop starting on the downbeat)."""
    return "_inpaint" in Path(path).stem


def _generation_band_limit(y, args):
    """Per-slot generation filter: low-pass only by default.

    The 16 kHz low-pass is the near-Nyquist hash guard SA3 needs.  A static
    shelf must not run on every slot/condition/seal by default: each slot is
    an img2img transform of the previous one, so the same shelf compounds
    down the chain and progressively clumps the mids.  Tonal control belongs
    to fx.master()'s dynamic resonance tamer.  shelf_db < 0 remains an
    explicit opt-in (used consistently by _seal too, never band_limit's old
    hidden 5 kHz default).
    """
    return mix.band_limit(
        y, SR, None, args.highcut or None,
        shelf_hz=getattr(args, "shelf_hz", 0.0),
        shelf_db=getattr(args, "shelf_db", 0.0))


def _seam_bad(loop, bpm, thresh=0.2):
    """Prepared loop whose tail dies into silence: tiling it drops to dead
    air at every wrap-around seam (the exact artifact the seal fixes). The
    generation gate never checks the seam, so an unsealed loop that slips
    through puts a persistent rhythmic dropout in the mix."""
    sr = SR
    w = int(0.2 * sr)
    env = np.abs(np.asarray(loop).mean(axis=1))
    if len(env) < 4 * w:
        return True
    nw = len(env) // w
    body = np.median([env[i * w:(i + 1) * w].mean() for i in range(nw - 1)])
    return float(env[-w:].mean()) < thresh * body


def _seal(model, loop, slot, args, loops_dir):
    """Final stage: inpaint the loop's wrap-around seam via SA3 (replaces the
    old DSP tail-morph, which copied bar 1's material into the end and made the
    tonic/dominant return a bar early).

    The init audio is one circular pass of the prepared loop: the two bars
    before the crop are the loop's own bars 7-8 (what leads INTO the restart),
    bars 1-8 are the loop, the two after are bars 1-2 (what leads OUT). The
    model redraws it with init_noise_level mixed in, so the join is drawn
    naturally instead of cut. The anchors are never heard: the crop keeps only
    the middle 8 bars, so the tonic returns exactly at the loop restart.
    (Minimum viable padding is 2 bars per side: with 1 bar, SA3's
    end-of-generation decay bled into the last heard bar -- measured 0.3-2.6s
    tail dips on the 10-bar layout.) Quality gates (silence, groove balance)
    run on the cropped result; on failure the unsealed loop is kept. Writes
    the cache file and repoints slot.path at it."""
    spath = sealed_path(slot, loops_dir, args)
    if spath.exists() and not args.no_cache:
        slot.path = str(spath)
        return True
    n = mix.bars_to_samples(1, slot.bpm, SR)
    circ = mix.rms_normalize(np.concatenate(
        [loop[-2 * n:], loop, loop[:2 * n]], axis=0))
    kw = dict(prompt=slot.prompt, negative_prompt=NEGATIVE,
              duration=round(12 * n / SR, 2), steps=args.steps,
              cfg_scale=args.guidance, seed=slot.seed + 99991)
    kw["init_audio"] = (SR, np.ascontiguousarray(circ, dtype=np.float32))
    kw["init_noise_level"] = 0.4
    # The inpaint re-renders are stochastic: a healthy init tail usually stays
    # healthy, but a given pass can still drop a bar (SA3's arrangement prior
    # reads a quiet stretch as an intentional pre-downbeat breakdown). Retry
    # with a bumped seed before falling back to the unsealed loop (which
    # already passed generate_slot's gate, dead bars included).
    for attempt in range(3):
        kw["seed"] = slot.seed + 99991 + attempt * 100000
        wav = _generation_band_limit(
            model.generate(**kw).cpu().numpy()[0].T, args)
        y = mix.inpaint_crop(wav, total_bars=12, anchor_bars=2)
        if len(y) < 8 * n:  # SA3 hop rounding can shorten; pad, don't crash
            y = np.pad(y, ((0, 8 * n - len(y)), (0, 0)))
        bal = mix.groove_balance(y, SR, slot.bpm, args.loop_bars)
        frac = mix.silence_fraction(y, SR)
        # the seal is an inpaint re-render: it can come back at a different
        # tempo than the loop it was built from (measured: one sealed loop at
        # 109.5 BPM from a 137 BPM input), and the generation gate already ran
        # on the pre-seal loop -- so re-check tempo here
        det = mix.analyze_timing(y.mean(axis=1), SR, slot.bpm)[0]
        tempo_ok = (det is not None
                    and abs(float(det) - slot.bpm)
                    <= getattr(args, "tempo_tol", 0.05) * slot.bpm)
        if (frac <= args.max_silence and args.groove_min <= bal <= args.groove_max
                and not mix.has_dead_bar(y, SR, slot.bpm)
                and mix.longest_dip(y, SR) <= args.max_dip
                and tempo_ok):
            # the seal is a second diffusion pass: it can come back off the
            # prepared loop's beat (measured: sealed-vs-prepared shifts of
            # 0..-325 ms on the g10-01 slots).  This is where the loop audio
            # is final, so put it back on the parent's pulse -- one folded-
            # phase measurement, one roll, skipped when the pulse is unclear.
            y, sh, cc, cr = mix.align_loop_to_reference(y, loop, SR, slot.bpm)
            if sh:
                print(f"  [{slot.index}] seal rolled {sh * 1000:+.0f} ms onto "
                      f"the parent's beat (conf {cc:.1f}/{cr:.1f})", flush=True)
            elif cc < 3.0 or cr < 3.0:
                print(f"  ! [{slot.index}] seal pulse unclear (conf "
                      f"{cc:.1f}/{cr:.1f}); phase left as is", flush=True)
            sf.write(spath, y, SR)
            slot.path = str(spath)
            return True
    print(f"  ! [{slot.index}] inpaint seal rejected after 3 attempts "
          f"(last: silence {frac:.0%}, groove balance {bal:.2f}, "
          f"tempo {det if det is None else round(float(det), 1)} vs "
          f"{slot.bpm:.1f}); keeping unsealed loop", flush=True)
    return False


def generate_slot(model, slot, args, loops_dir, prev_prepared=None):
    """Generate (or reuse) a slot's raw loop. -> (path, reused, prepared).

    prev_prepared: the previous slot's prepared loop -- both the img2img
    condition and the child's trim anchor (see mix._chain_start).

    With --transform-strength and a previous slot, the loop is a whole-loop
    transform of the previous prepared loop via SA3's native init_audio
    (init_noise_level = 1 - strength; 0 = keep source, 1 = full regen --
    inverted vs the old SAO strength) instead of a fresh text-to-audio
    generation.

    Quality gate: a loop is rejected + regenerated (bumped seed, up to
    --silence-attempts tries) when ANY of:
      - more than --max-silence of the prepared loop is below -45 dBFS,
      - the groove starts later than --max-intro (kickless intro),
      - the per-bar onset energy is lopsided across the two halves
        (groove_balance outside [--groove-min, --groove-max]) -- catches
        "beat for only half" that silence_fraction misses (a pad at
        -30 dBFS has no transient energy to flag it).

    Every retry stays audio-to-audio, shedding parent strength (0.5x per
    attempt, floored at 0.3) so a decaying parent can't re-poison each seed.
    If all attempts fail the mix ends at this slot: returns (None, False,
    None) and the caller truncates the slot chain and blends.
    """
    for attempt in range(max(1, args.silence_attempts)):
        path = loop_path(slot, loops_dir, args)
        slot.path = str(path)
        fresh = not (path.exists() and not args.no_cache)
        noise_used = None
        if fresh:
            kw = dict(prompt=slot.prompt, negative_prompt=NEGATIVE,
                      duration=slot.gen_seconds, steps=args.steps,
                      cfg_scale=args.guidance, seed=slot.seed)
            # Stay audio-to-audio on every retry: a pure text regen drops the
            # parent condition entirely and jars the mix (the old final-attempt
            # fallback). A decaying parent poisons every seed at the same
            # strength -- its breakdown sits in the init audio and each
            # transform inherits + amplifies it -- so shed parent weight
            # instead: lower strength (more init noise) lets the model re-draw
            # from the prompt while the parent still anchors tempo/structure.
            # Measured: one 0.6s dip grew to 2.2s over 11 chain slots while
            # all 3 seed retries failed identically.
            if args.transform_strength > 0 and prev_prepared is not None:
                ts = slot.strength if slot.strength is not None else args.transform_strength
                ts = max(ts * 0.5 ** attempt, 0.3)  # shed parent per retry
                # low-pass the conditioning: the model imitates its init's
                # ultrasonic content, and iterated img2img turns it into the
                # audible ratchet (see loop_path a5 note). No per-slot shelf:
                # it would stack on every transform (a6 note).
                kw["init_audio"] = (SR, np.ascontiguousarray(
                    mix.rms_normalize(_generation_band_limit(
                        prev_prepared.copy(), args)),
                    dtype=np.float32))
                kw["init_noise_level"] = round(1.0 - ts, 3)
                noise_used = kw["init_noise_level"]
            else:
                noise_used = 1.0        # text-to-audio: no parent at all
            wav = _generation_band_limit(
                model.generate(**kw).cpu().numpy()[0].T, args)
            sf.write(path, wav, SR)
        raw, sr = sf.read(path, dtype="float32", always_2d=True)
        # An inpaint-sealed render is already an 8-bar loop starting on the
        # downbeat (crop of the circular pass): re-aligning it chops real audio
        # off the head and zero-pads the tail, which becomes dead air at every
        # tile join when the loop is tiled for --plays.
        sealed = is_sealed(path)
        loop, info = mix.prepare_loop(raw, sr, slot.bpm, args.loop_bars,
                                      stretch=not args.no_stretch and not sealed,
                                      max_silence=args.max_silence,
                                      max_dip=args.max_dip,
                                      align=False if sealed else True,
                                      align_ref=None if sealed else prev_prepared)
        # Beat alignment: the old gate read _chain_start's _blend_lag
        # residual, which is ambiguous an eighth note apart and pinned at
        # +-half a beat -- it killed e01-g12-02 (5/5 attempts "downbeat off
        # 189-193 ms", exactly half a beat at 155.1 BPM, with no real error to
        # report).  Now: measure the beat phase with the folded estimator (one
        # unambiguous phase, the same one the seal uses) and roll the loop
        # onto the parent's pulse; when the pulse is unclear, leave it alone
        # rather than reject.
        if not sealed and prev_prepared is not None:
            loop, br, cc, cr = mix.align_loop_to_reference(
                loop, prev_prepared, SR, slot.bpm)
            if br:
                info["beat_roll_s"] = round(br, 4)
                print(f"  [{slot.index}] rolled {br * 1000:+.0f} ms onto the "
                      f"parent's beat (conf {cc:.1f}/{cr:.1f})", flush=True)
            elif cc < 3.0 or cr < 3.0:
                print(f"  [{slot.index}] beat pulse unclear (conf "
                      f"{cc:.1f}/{cr:.1f}); leaving the phase as is",
                      flush=True)
        frac = mix.silence_fraction(loop, SR)
        intro = info.get("first_beat_s") or 0.0
        bal = mix.groove_balance(loop, SR, slot.bpm, args.loop_bars)
        bal_bad = (bal < args.groove_min or bal > args.groove_max)
        dead = mix.has_dead_bar(loop, SR, slot.bpm)
        dip = mix.longest_dip(loop, SR)
        dip_bad = dip > args.max_dip
        # tempo gate: prepare_loop leaves a loop un-stretched when the
        # detected tempo is outside the +-8% stretch band (it assumes a
        # tracker octave error), so an off-tempo generation would otherwise
        # enter the mix at its own tempo, cut to 8 bars of the plan tempo.
        det = info.get("detected_bpm")
        tempo_tol = getattr(args, "tempo_tol", 0.05)
        tempo_bad = (not sealed and det is not None
                     and abs(float(det) - slot.bpm) > tempo_tol * slot.bpm)
        if frac <= args.max_silence and intro <= args.max_intro \
                and not bal_bad and not dead and not dip_bad \
                and not tempo_bad:
            if fresh and noise_used is not None:
                slot.noise_level = noise_used
            if not args.no_seal:
                if not _seal(model, loop, slot, args, loops_dir) \
                        and _seam_bad(loop, slot.bpm):
                    slot.seed += 100000
                    print(f"  ! [{slot.index}] unsealed loop has a dead "
                          f"seam; regenerating (seed {slot.seed})",
                          flush=True)
                    continue  # next attempt: lower-strength transform, same gate
            return path, not fresh, loop
        reasons = []
        if tempo_bad:
            reasons.append(f"tempo {float(det):.1f} vs {slot.bpm:.1f}")
        if intro > args.max_intro:
            reasons.append(f"{intro:.1f}s kickless intro")
        if frac > args.max_silence:
            reasons.append(f"{frac:.0%} silent")
        if bal_bad:
            reasons.append(f"groove balance {bal:.2f}")
        if dead:
            reasons.append("dead bar")
        if dip_bad:
            reasons.append(f"{dip:.1f}s dip")
        if attempt < max(1, args.silence_attempts) - 1:
            print(f"  ! [{slot.index}] rejected: {', '.join(reasons)}, "
                  f"retrying with seed {slot.seed + 100000}", flush=True)
        slot.seed += 100000
    # exhausted attempts: end the mix here rather than ship a quality-rejected
    # loop (the old least-bad fallback put a jarring loop in the chain)
    print(f"  ! [{slot.index}] all {args.silence_attempts} attempts rejected; "
          f"ending mix", flush=True)
    return None, False, None


# ------------------------------------------------------------------- mixin ---

# ------------------------------------------------------------------ control ---

def _encode_loop(model, loop, sr=SR):
    """Prepared loop -> flattened SA3 latent (for similarity)."""
    lat, _ = model._encode_audio_input(
        (sr, np.ascontiguousarray(loop, dtype=np.float32)), len(loop), None)
    return lat.reshape(-1).float()


def latent_cosine(za, zb):
    """Cosine similarity of two already-encoded latents (0..1). Loops from
    different generations can differ by a frame or two (hop rounding), so
    compare on the common prefix."""
    n = min(za.numel(), zb.numel())
    za, zb = za[:n], zb[:n]
    return float((za @ zb) / (za.norm() * zb.norm() + 1e-8))


def latent_similarity(model, a, b, sr=SR):
    """Cosine similarity of two prepared loops in SA3 latent space: captures
    arrangement / timbre / harmony. One encode per loop. Prefer encoding once
    and reusing the parent latent across a chain (see web._do_mix)."""
    return latent_cosine(_encode_loop(model, a, sr), _encode_loop(model, b, sr))


class StrengthController:
    """Proportional img2img strength feedback, replacing the open-loop LFO.

    A transform keeps `strength` of its parent in the init audio, so a sim
    (latent cosine parent->child) above `target` means the chain is
    converging: strength moves DOWN; below target it moves UP.  The step is
    proportional -- gain * (target - sim), clamped to +-max_step -- so the
    strength changes on every slot and cannot sit still (there is no dead
    band: an earlier threshold pair 0.45/0.66 was 0.21 wide and on the
    2026-12-28 mix 50 of 86 sims fell inside it; slots 30-41 all read
    0.47-0.64 so strength stayed frozen at the 0.70 ceiling, noise 0.30, for
    four minutes and the chain degraded into high-resonance chirps).
    target 0.52 with gain 0.5: replayed on that sim trace it gives mean
    strength 0.508 with 16% of slots at the 0.70 clamp and 13% at the 0.30
    floor, longest stay at either clamp 5 slots (vs 0.605 / 41% at the
    ceiling for the old controller, frozen there for 12 slots straight).
    The 0.62 threshold used to equilibrate around strength 0.42-0.47, i.e.
    init noise ~0.5, which is where the mixes sounded right.
    Clamped to [lo, hi].""" 

    def __init__(self, base, target=0.52, gain=0.5, max_step=0.05,
                 min_step=0.01, lo=0.3, hi=0.70):
        self.strength = float(base)
        self.target, self.gain = target, gain
        self.max_step, self.min_step = max_step, min_step
        self.lo, self.hi = lo, hi
        self.sims = []
        self._dir = 0.0

    def update(self, sim):
        self.sims.append(sim)
        err = self.target - sim
        step = self.gain * err
        if step:
            d = 1.0 if step > 0 else -1.0
            step = d * max(abs(step), self.min_step)   # never a no-op
            self._dir = d
        else:
            step = self._dir * self.min_step           # exact tie: keep going
        step = max(-self.max_step, min(self.max_step, step))
        self.strength = min(self.hi, max(self.lo, self.strength + step))
        return round(self.strength, 3)


CONTRAST_NOISE_THRESHOLD = None   # None = top CONTRAST_TOP_FRACTION of this mix
CONTRAST_TOP_FRACTION = 0.10
CONTRAST_SIM_THRESHOLD = 0.25     # latent cosine parent->child below this =
                                  # a hard contrast whatever the noise level


def contrast_noise_levels(slots):
    """The audio-to-audio init noise level actually used per slot.

    slot.noise_level is what generate_slot really passed (incl. the per-retry
    strength shedding); fall back to 1 - planned strength, and 1.0 for a slot
    with no parent at all (pure text-to-audio).
    """
    levels = []
    for s in slots[1:]:
        nl = getattr(s, "noise_level", None)
        if nl is None:
            st = getattr(s, "strength", None)
            nl = 1.0 if st is None else round(1.0 - float(st), 3)
        levels.append(float(nl))
    return levels


def contrast_from_noise(slots, threshold=CONTRAST_NOISE_THRESHOLD,
                        top_fraction=CONTRAST_TOP_FRACTION):
    """One bool per transition: was the incoming loop drawn with enough
    audio-to-audio init noise to count as a very different sound?

    With `threshold` None (the default) the gate is relative to the mix's own
    noise levels: the top `top_fraction` of transitions.  An absolute number
    does not survive the StrengthController's drift -- on a real mix the
    strength stayed at 0.75-0.85 for 105 of 108 slots, i.e. noise 0.15-0.25,
    so a fixed 0.55 threshold never fired once.
    """
    levels = contrast_noise_levels(slots)
    if not levels:
        return []
    if threshold is not None and float(threshold) >= 0.0:
        flags = [bool(nl >= float(threshold)) for nl in levels]
    else:
        # top-k by noise level, deterministic tie-break on position, so the
        # gate always fires on about `top_fraction` of the transitions
        k = max(1, int(round(len(levels) * float(top_fraction))))
        order = sorted(range(len(levels)), key=lambda i: (-levels[i], i))
        chosen = set(order[:k])
        flags = [i in chosen for i in range(len(levels))]
    # also flag a transition whose incoming loop came out a long way from its
    # parent (slot.sim = latent cosine, stored by the slot loops): a plainly
    # different groove deserves the swell even when its noise was not extreme
    for i, s in enumerate(slots[1:]):
        sim = getattr(s, "sim", None)
        if sim is not None and float(sim) < CONTRAST_SIM_THRESHOLD:
            flags[i] = True
    return flags


def build_mix(slots, args, out_path):
    loops, bpms, report = [], [], []
    prev_prepared = None
    for s in slots:
        raw, sr = sf.read(s.path, dtype="float32", always_2d=True)
        info = {}
        if sr != SR:
            raise SystemExit(f"{s.path}: expected {SR}Hz, got {sr}Hz")
        if args.onset_trim or args.no_align:
            align = "onset" if args.onset_trim else False
        else:
            align = True
        # Sealed renders are cut at t=0 (the seal owns the seam); their beat
        # phase was corrected once, at seal time, against the prepared loop
        # the chain aligned (mix.align_loop_to_reference).
        roll = {}
        if is_sealed(s.path):
            align = False
        loop, info = mix.prepare_loop(raw, sr, s.bpm, args.loop_bars,
                                      stretch=not args.no_stretch and align is not False,
                                      align=align,
                                      align_ref=prev_prepared if align is True else None,
                                      max_silence=args.max_silence,
                                      max_dip=args.max_dip)
        info.update(roll)
        prev_prepared = loop  # single-copy: chain-alignment reference for the next loop
        s.tiled_bars = info.get("tiled_bars")  # drives fx seam markers
        loop = np.tile(loop, (args.plays, 1))  # play each groove `plays` times before the blend
        loop = mix.multiband_compress(loop, sr)
        loops.append(mix.rms_normalize(loop, args.loop_dbfs))
        bpms.append(s.bpm)
        report.append({**asdict(s), **{k: (None if v is None else round(float(v), 4))
                                       for k, v in info.items()}})
        det = info["detected_bpm"]
        roll_txt = ""
        if roll:
            roll_txt = f"  rolled {roll['sealed_roll_ms']:+.0f} ms"
            if "sealed_roll_err_ms" in roll:
                roll_txt += f" (err {roll['sealed_roll_err_ms']:+.0f} ms)"
        print(f"  [{s.index:3d}] {s.camelot:>3} {s.bpm:6.2f} BPM  "
              f"detected {round(det, 2) if det else 'n/a':>6}  "
              f"rate {info['stretch_rate']:.4f}{roll_txt}", flush=True)

    contrast = None
    ct_mode = getattr(args, "contrast_transitions", "reverb")
    if ct_mode != "off" and len(loops) > 1:
        contrast = contrast_from_noise(
            slots, threshold=getattr(args, "contrast_threshold",
                                     CONTRAST_NOISE_THRESHOLD))
        hits = [i for i, c in enumerate(contrast) if c]
        levels = contrast_noise_levels(slots)
        rng_txt = (f"noise {min(levels):.2f}-{max(levels):.2f}, "
                   f"top {CONTRAST_TOP_FRACTION:.0%}") if levels else ""
        if hits:
            print(f"contrast transitions (reverse-reverb swell, {rng_txt}): "
                  f"{', '.join(f'{i}->{i + 1}' for i in hits)}", flush=True)
        else:
            print(f"contrast transitions: none ({rng_txt})", flush=True)
    y = mix.assemble(loops, bpms, args.xfade_bars, contrast=contrast,
                     seed=getattr(args, "seed", None))
    y = mix.finalize(y)
    if not getattr(args, "no_fx", False):
        import fx
        y = fx.fx(y, loops, bpms, slots, args.xfade_bars)
    # planned tempo drift: varispeed the finished mix (vinyl-style).
    # Applied after fx so constant-tempo beatmatching is never disturbed,
    # before loudness so the master chain sees the final length.
    if args.drift_pct > 0:
        import random as _r
        rng = _r.Random(args.seed ^ 0x9E3779B1)
        d = args.drift_pct / 100.0
        r0 = 1.0 + rng.uniform(-d, d)
        r1 = 1.0 + rng.uniform(-d, d)
        y = mix.varispeed(y, SR, r0, r1)
        print(f"drift: {r0:.4f} -> {r1:.4f} ({(r0-1)*100:+.2f}% -> "
              f"{(r1-1)*100:+.2f}%)", flush=True)
    # The high cut already ran on every loop at generation time, so it is
    # not re-applied to the assembled mix.  The sub-bass low cut runs exactly
    # once, inside the master chain (before LUFS gain and the true-peak
    # limiter, because anything after the limiter can push peaks back over
    # the ceiling).  With --no-fx, apply it here instead.
    if args.lowcut > 0:
        print(f"band limiting: low cut {args.lowcut or 'off'} Hz", flush=True)
    if not getattr(args, "no_fx", False):
        import fx
        mcfg = {"lowcut_hz": args.lowcut}
        if getattr(args, "shimmer_tame", 0.0):
            mcfg["shimmer_tame"] = float(args.shimmer_tame)
        if getattr(args, "warmth", 0.0):
            mcfg["warmth"] = float(args.warmth)
        y = fx.master(y, SR, cfg=mcfg)
    elif args.lowcut > 0:
        y = mix.band_limit(y, SR, args.lowcut or None, None, shelf_hz=0)
    # Fades go on last: the master measures loudness and sets the ceiling on
    # the full-length programme, and the pre-fade copy is what a crossover
    # seed needs -- _beat_window cuts a parent at its first downbeat, which
    # is inside the 8-bar fade-in on the finished track (g10-01's seed was
    # cut at 0.6 s of one parent and 10.9 s of the other for that reason).
    y_pre = y
    y = mix.fade_edges(y, SR, bpms[0], args.fade_bars, args.fade_bars)
    # Ear-safety gate: the slot gates (silence, intro, groove balance, dead
    # bar, dip, tempo, downbeat) can be violated and the surviving slots are
    # still assembled so the failure can be heard -- but not when the mix
    # itself breaks the loudness/safety spec: that one is never written.
    # Checked on the faded audio, i.e. exactly what would be saved.
    if not getattr(args, "no_safety", False):
        import audio_metrics as am
        m = am.analyze(y, SR)
        bad = am.safety_check(m)
        if bad:
            raise UnsafeMix("mix failed the loudness/safety spec: "
                            + "; ".join(bad))
    if getattr(args, "prefade", False):
        pf = Path(out_path).with_name(Path(out_path).stem + ".nofade.flac")
        sf.write(str(pf), y_pre, SR)
    sf.write(out_path, y, SR)
    return y, report


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--style", default=None,
                    help="only try genes whose prompt contains this substring")
    ap.add_argument("--bpm", type=float, default=None, help="fixed tempo (no drift)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--loop-bars", type=int, default=8,
                    help="bars per loop (8 was tuned for SAO's 8-bar-then-"
                         "dead-8 dropout; SA3 has no such limit, 16 is an A/B)")
    ap.add_argument("--plays", type=int, default=2,
                    help="how many times each groove plays before the next "
                         "loop blends in (EDM two-loop rule; 1 = old one-pass)")
    ap.add_argument("--xfade-bars", type=int, default=4)
    ap.add_argument("--fade-bars", type=int, default=8)
    ap.add_argument("--loops-per-key", type=int, default=4)
    ap.add_argument("--steps", type=int, default=8,
                    help="SA3 diffusion steps (8 = model default; more is slower/better)")
    ap.add_argument("--guidance", type=float, default=1.0,
                    help="SA3 cfg_scale (1.0 = model default, looser; higher = "
                         "tighter prompt adherence. 7.0 was tried and sounded "
                         "bad; 1.5 let the negative prompt ('silence', "
                         "'breakdown') be ignored; 2.0 is the current trial)")
    ap.add_argument("--loop-dbfs", type=float, default=-18.0)
    ap.add_argument("--lowcut", type=float, default=40.0,
                    help="high-pass the mix at this Hz to remove boomy sub "
                         "bass pressure (0 disables; 40 Hz tames the physical "
                         "fatigue without cutting the bass fundamental)")
    ap.add_argument("--highcut", type=float, default=16000.0,
                    help="low-pass generated loops at this Hz to remove "
                         "metallic AI artifacts above this range (0 disables; "
                         "applied at generation, not re-applied to the final "
                         "mix). 12 kHz was removing the whole top octave: "
                         "measured -45 dB rel total in 8-16 kHz on real mixes")
    ap.add_argument("--shelf-hz", type=float, default=8000.0,
                    help="high-shelf corner for the optional per-slot shelf; "
                         "only used when --shelf-db < 0 (disabled by default)")
    ap.add_argument("--shelf-db", type=float, default=0.0,
                    help="high-shelf gain (dB) for the per-slot low-pass; 0 "
                         "disables it (default). A negative shelf compounds "
                         "across the img2img chain and bunches the mids; "
                         "leave 0 and let fx.master's resonance tamer handle "
                         "harshness")
    ap.add_argument("--out", default=None)
    ap.add_argument("--loops-dir", default="loops")
    ap.add_argument("--mix-only", action="store_true", help="reuse cached loops, no GPU")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--max-silence", type=float, default=0.2,
                    help="reject + regenerate a loop when more than this "
                         "fraction of the heard loop is silent (0.2 = 20%%)")
    ap.add_argument("--max-intro", type=float, default=6.0,
                    help="reject + regenerate a loop whose groove starts "
                         "later than this many seconds in (kickless intro; "
                         "0 disables)")
    ap.add_argument("--max-dip", type=float, default=0.5,
                    help="reject + regenerate a loop containing a stretch "
                         "longer than this many seconds below -35 dBFS "
                         "(in-bar breakdown that the silence fraction misses; "
                         "shorter survivors get an fx echo/reverb wash)")
    ap.add_argument("--silence-attempts", type=int, default=5)
    ap.add_argument("--align-tol", type=float, default=0.06,
                    help="reject a generated loop whose downbeat alignment "
                         "residual (after the rotation fix) is worse than "
                         "this many seconds; 60 ms is the level the old "
                         "_chain_start accepted as perfect")
    ap.add_argument("--tempo-tol", type=float, default=0.05,
                    help="reject a generated loop whose detected tempo is more "
                         "than this fraction from the slot's bpm")
    ap.add_argument("--groove-min", type=float, default=0.5,
                    help="reject loops whose first-half / second-half per-bar "
                         "onset energy ratio falls below this (kickless intro) "
                         "or above --groove-max (beat drops out into a "
                         "breakdown/pad after 8 bars)")
    ap.add_argument("--groove-max", type=float, default=2.0)
    ap.add_argument("--transform-strength", type=float, default=0.6,
                    help="0..1: each loop is a whole-loop transform of the previous "
                         "one instead of a fresh generation (0 = off). ~0.5-0.7 is a "
                         "good starting point.")
    ap.add_argument("--no-stretch", action="store_true",
                    help="trust the model's tempo instead of matching it (for A/B)")
    ap.add_argument("--onset-trim", action="store_true",
                    help="trim each loop at its first strong onset instead of "
                         "the voted downbeat (normalizes Stable Audio's ~0.1s "
                         "start offset across the chain)")
    ap.add_argument("--no-align", action="store_true",
                    help="disable downbeat detection: trim at t=0 and trust the "
                         "transform chain for phase (for A/B; implies raw cuts)")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--no-seal", action="store_true",
                    help="disable the sealed-preview re-render (DSP tail morph "
                         "+ SA3 circular pass, validated init_noise_level 0.4)")
    ap.add_argument("--shimmer-tame", type=float, default=0.0,
                    help="0..1 dynamic 4-14 kHz rider for codec shimmer/hiss; "
                         "0 = off (fx.shimmer_tame)")
    ap.add_argument("--warmth", type=float, default=0.0,
                    help="0..1 tape-ish colour: low-mid shelf, high-shelf "
                         "rolloff + gentle tanh saturation (fx.warmth)")
    ap.add_argument("--contrast-transitions", choices=["off", "reverb"],
                    default="reverb",
                    help="high-contrast transitions become a hard cut into a "
                         "reverse-reverb swell instead of a crossfade "
                         "(off = always crossfade)")
    ap.add_argument("--contrast-threshold", type=float, default=None,
                    help="absolute audio-to-audio init noise level (0..1) at "
                         "or above which the incoming loop counts as a "
                         "high-contrast transition; unset = the top 10% of "
                         "this mix's own noise levels (see "
                         "contrast_from_noise -- the StrengthController drifts "
                         "too far for a fixed number)")
    ap.add_argument("--no-safety", action="store_true",
                    help="write the mix even if it fails the loudness/safety "
                         "spec (the ear-safety gate in build_mix)")
    ap.add_argument("--no-fx", action="store_true",
                    help="disable the post-render DJ effects + master pass "
                         "(fx is ON by default; see fx.py)")
    ap.add_argument("--drift-pct", type=float, default=2.0,
                    help="planned varispeed drift over the mix length: the "
                         "playhead rate ramps from a random start to a random "
                         "end within +/- this percent (0 disables; vinyl-style "
                         "tempo+pitch drift, applied post-fx so beatmatching "
                         "is never disturbed)")
    args = ap.parse_args()

    if args.seed is None:
        # No fixed seed: stamp the run with the current wallclock time so every
        # generation differs (variety over reproducibility). Pass --seed to
        # override and reproduce a specific mix.
        args.seed = int(dt.datetime.now().timestamp() * 1_000_000)
    if args.style and args.style not in STYLES:
        raise SystemExit(f"unknown style {args.style!r}; try: {', '.join(sorted(STYLES))}")
    if args.xfade_bars >= args.loop_bars:
        raise SystemExit("--xfade-bars must be smaller than --loop-bars")

    slots, bpm, pool, trial = make_plan(args)
    print(f"plan: {len(slots)} loops, gene #{trial['id']} (score {genes.score(trial):+d}, "
          f"{trial['plays']} plays): {trial['text']}")
    print(f"{bpm:.1f} BPM fixed, {args.loop_bars}-bar loops, "
          f"{args.xfade_bars}-bar blends")

    if args.plan_only:
        for s in slots:
            print(f"  [{s.index:3d}] {s.camelot:>3} {s.bpm:6.2f} BPM {s.gen_seconds:5.1f}s  {s.prompt}")
        # ponytail: 0.5 s/step is a rough SA3-medium-on-3060 guess (SAO was
        # 0.28); recalibrate once real runs exist.
        print(f"\n-> plan only, nothing generated. {len(slots)} generations "
              f"~{len(slots) * 0.5 * args.steps / 60:.0f} min on an RTX 3060.")
        return
    else:
        for s in slots:
            print(f"  gene #{s.gene_id}: {s.prompt}")

    loops_dir = Path(args.loops_dir)
    loops_dir.mkdir(exist_ok=True)
    out_dir = Path("mixes")
    out_dir.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_path = Path(args.out) if args.out else out_dir / f"mix_{stamp}_{args.minutes:g}min.flac"

    t0 = time.time()
    if not args.mix_only:
        # Estimate VRAM needed for the longest generation and wait if GPU is busy.
        max_gen_s = max(s.gen_seconds for s in slots)
        need_gb = vram.estimate_stable_audio_vram(max_gen_s) / 1e9
        print(f"VRAM estimate: ~{need_gb:.0f} GB for {max_gen_s:.0f}s generation", flush=True)
        model = load_model()
        prev_prepared = None
        for i, s in enumerate(slots):
            _, reused, prep = generate_slot(model, s, args, loops_dir,
                                            prev_prepared)
            if prep is None:  # quality attempts exhausted: end the mix here
                print(f"  ! [{s.index}] quality attempts exhausted; ending "
                      f"mix at {i}/{len(slots)} slots", flush=True)
                slots = slots[:i]
                break
            print(f"  [{s.index:3d}] {'reused' if reused else 'generated'} {s.path} "
                  f"({time.time() - t0:.0f}s elapsed)", flush=True)
            prev_prepared = prep
        trial["plays"] += 1  # a real render counts as a trial
        genes.save(pool)
    else:
        for s in slots:
            s.path = str(loop_path(s, loops_dir, args))
            if not args.no_seal:
                sp = sealed_path(s, loops_dir, args)
                if sp.exists():
                    s.path = str(sp)
            if not Path(s.path).exists():
                raise SystemExit(f"--mix-only but {s.path} is missing; run without it first")

    if not slots:
        print("no usable slots; nothing to blend", flush=True)
        return
    print("blending...")
    try:
        y, report = build_mix(slots, args, out_path)
    except UnsafeMix as e:
        raise SystemExit(f"{e} (not written; pass --no-safety to override)")
    dur = len(y) / SR
    sidecar = out_path.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "path": str(out_path),
        "minutes": args.minutes,
        "actual_seconds": round(dur, 2),
        "gene": trial,
        "bpm": bpm,
        "loop_bars": args.loop_bars,
        "xfade_bars": args.xfade_bars,
        "steps": args.steps,
        "seed": args.seed,
        "slots": report,
    }, indent=2))
    print(f"wrote {out_path} ({dur / 60:.2f} min, {out_path.stat().st_size / 1e6:.0f} MB) "
          f"+ {sidecar.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
