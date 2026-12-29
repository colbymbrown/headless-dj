# headless-dj

A bot that builds a DJ-style dance mix with Stable Audio 3. It picks a style,
a tempo and a key, generates 16-bar loops, matches each loop's tempo to the mix
tempo, and blends loop into loop with bar-length crossfades that swap the bass
once, mid-blend. The mix fades in from and out to silence.

Loops are cached on disk, so re-rendering a mix with different blend settings
takes seconds and needs no GPU.

## Setup

Stable Audio 3 is fetched from a public HF repo on first run (no license gate,
no auth):

Then:

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python test_mix.py          # 8 checks, no GPU or network needed
```

First real run downloads ~5 GB of weights.

## Use

```bash
# See the plan (style, tempo drift, key walk, prompts) without touching the GPU.
.venv/bin/python dj.py --plan-only --minutes 15

# Render a 10 minute mix. Writes mixes/mix_<date>_10min.flac + a .json plan.
.venv/bin/python dj.py --minutes 15

# Re-blend from cached loops: no model, ~seconds.
.venv/bin/python dj.py --minutes 15 --mix-only

# Ready for the hour once you trust it.
.venv/bin/python dj.py --minutes 60
```

Useful knobs: `--style`, `--bpm` (fixes tempo, no drift), `--seed`,
`--steps` (8 default; more is slower/better), `--guidance` (SA3 cfg_scale,
1.0 = model default, 1.5 default here), `--xfade-bars`, `--fade-bars`,
`--loop-bars`, `--no-stretch` (trust the model's tempo, for A/B).

`--transform-strength 0..1` chains loops as *transforms*: each loop is
re-imagined from the previous one's audio instead of generated fresh, so
consecutive loops share timbre and structure (measured: adjacent-loop
MFCC distance ~37 vs ~57 unconditional). ~0.5-0.7 is a good starting point;
0.9 is nearly a copy, 0.2 barely steers. The first loop is always generated
fresh.

Styles live in the `STYLES` dict in `dj.py`; add your own by copying a line.

### Daily

```cron
30 4 * * *  cd /home/colby/MediaSynthesis/headless-dj && .venv/bin/python dj.py --minutes 60 >> mixes/cron.log 2>&1
```

## How it works

`mix.py` is pure DSP with no torch, which is the point: blends can be re-rendered
in seconds without the model.

- **Tempo & timing.** Stable Audio Open takes no BPM control, so its output is
  measured, not trusted. Each loop is **warped onto a constant-BPM beat grid**
  (the Mixxx/Ableton approach): beats are tracked with the requested tempo as
  the prior, refined to sub-frame onset peaks, and the audio is resampled so
  every beat lands exactly on the grid. This matters because SAO loops drift
  off the grid internally — measured up to 258 ms (half a beat) by the loop's
  tail, which is exactly the region a blend uses. Warping fixes it: worst
  kick-to-grid error after warp is ~37 ms. Tempo still drifts across the mix
  (~3 BPM per 15 min), so neighbours differ by < 0.1 BPM and never need
  audible re-adjustment.
- **Key.** The model does not reliably honour key either, so the mix walks the
  Camelot wheel instead and holds each key for `--loops-per-key` loops. Every
  transition is same-key, ±1, or relative major/minor.
- **Downbeat.** Loops start on a detected downbeat: the 4/4 phase that carries
  the most onset energy across the whole loop wins (robust to breakdowns and
  syncopation).
- **Transform (optional).** `--transform-strength` implements real audio
  img2img via SA3's native `init_audio` + `init_noise_level` (the inverse
  scale: `init_noise_level = 1 - strength`, so 0.6 = keep 60% of the previous
  loop). The source audio is encoded with the model's own SAME-L autoencoder
  and mixed into the initial latents, so consecutive loops share timbre and
  structure instead of being generated fresh.
- **Blend.** Over `--xfade-bars`: the high band crossfades equal-power (sin/cos,
  no level dip on uncorrelated material) while the low end hands over once, in a
  short window mid-blend, so two kicks or basslines never fight.
- **High-contrast cut.** When the incoming loop was drawn with a lot of
  audio-to-audio init noise the crossfade is replaced by a hard cut: outgoing
  ends on the beat (30 ms fade), a reverse-reverb swell built from the
  incoming loop's first hit rises over the last 8 beats, and the new loop
  starts at full level.  The gate uses the noise level the generation actually
  used (`slot.noise_level`, so per-retry strength shedding counts) and by
  default flags the **top 10% of this mix's own noise levels**
  (`--contrast-threshold` unset) -- a fixed number does not work because the
  StrengthController drifts: on a real mix 105 of 108 slots sat at strength
  0.75-0.85 (noise 0.15-0.25), so a fixed 0.55 threshold never fired.
  `--contrast-transitions off` restores plain crossfades everywhere; timing /
  offsets (and the deforum timeline) are unchanged.
- **Level.** Each loop is RMS-matched before assembly and the finished mix is
  peak-normalised to -1 dBFS.

## Known ceilings

- **Kick timing accuracy ~37 ms worst case.** The warp anchors on detected beats;
  residual error is onset-envelope frame resolution plus SAO's own soft kick
  timing. Audibly fine for dance music; a finer hop or a proper transient
  detector would shave it further.
- **Key is a prompt hint.** If the model ignores it, two loops can still clash;
  the crossfade is what hides it.
- **RMS, not LUFS.** Per-loop level matching is RMS, not perceived loudness.
  Swap in `pyloudnorm` if level jumps ever bother you.
- **Everything is held in RAM.** A 60 minute mix peaks around 3 GB. Fine here;
  stream to disk if this ever runs somewhere smaller.
## Post-render FX + mastering

`fx.fx()` adds sparse, phrase-locked DJ effects; `fx.master()` then runs the
master bus. Chain order (the ceiling is LAST -- anything that touches samples
after the limiter can push peaks back over it, which is exactly how the old
chain ended up at -0.5 dBFS true peak against a -0.72 dBFS ceiling):

1. low cut (40 Hz, zero phase) -- before anything measures level
2. `resonance_tame()` -- constant-Q dynamic notch on narrow peaks that sit
   `excess_db` above a 1/4-octave smoothed long-term baseline.  Replaces the
   old static 2.5/5/8 kHz cuts, which dulled the top octave (measured: centroid
   486 -> 417 Hz on a real track, and 8-16 kHz at -45 dB rel total) without
   lowering crest factor.  Retuned: 12 dB threshold, Q 8, 4 dB max cut.
3. gain to -16 LUFS integrated, measured with `audio_metrics` (BS.1770-4)
4. `true_peak_limiter()` -- 5 ms lookahead, 80 ms release, 4x-oversampled peak
   detection, ceiling -1.5 dBTP.  `pedalboard.Limiter` is NOT used: it
   normalises its output up to `threshold_db`, so the old
   `threshold = ceiling - (-1.0) = +0.28 dBFS` was a +3.5 dB boost, not a wall.
5. guard -- scales and logs if the limiter still left anything over.

`audio_metrics.py` is the acceptance harness: `python audio_metrics.py
<mixes...>` prints LUFS / short-term max / true peak / PLR / kurtosis / band
balance / persistent-resonance and exits non-zero when a criterion fails.
`music-garden/garden.py levels` caches those numbers for the player, and
`garden.py remaster <id>` / `--all` re-runs the master on existing audio
(keeping a `.pre-remaster.flac` backup).

See `music-garden/garden-audio-safety-chain.md` for the measurements and the
reasoning.

## Shimmer / warmth (master options)

Both default to 0 (off); pass `--shimmer-tame <0..1>` / `--warmth <0..1>` or
set them in `fx.master(cfg={...})`.

- `fx.shimmer_tame()` — dynamic 4-14 kHz rider for the neural-codec sheen/fizzy
  hiss: per frame it compares the 4-14 kHz energy with the 200-2000 Hz mid band,
  and ducks the high band (broadband, not a notch) only while the excess clears
  2 dB over the mix's own median ratio (max 5 dB, 120 ms release).  Unlike a
  static shelf it leaves clean passages alone.
- `fx.warmth()` — tape-ish colour: +1.5 dB low shelf at 250 Hz, -3 dB high
  shelf at 9 kHz, then a gentle asymmetric tanh saturation (4x oversampled,
  2 dB drive, 0.08 bias for even harmonics).  Harmonics instead of hiss.
- `audio_metrics.py` now reports `spectral_tilt_db_oct` (PSD slope 100 Hz-10 kHz,
  more negative = darker) alongside the air-band gate, so "warmer" is visible
  without being gated (the right value is genre-dependent).

A/B on a 2-loop test mix (pre-master tilt -9.30, air -44.4 dB, loud -8.6):
baseline -> shimmer 1.0 moves tilt to -10.08, air -46.9; warmth 1.0 -> tilt
-9.53, air -46.4, kurt max 8.7 -> 7.5; both -> tilt -10.39, air -49.3.  LUFS
stays -16.0 and true peak <= -1.5 dBTP in every case.

## Video

`deforum.py` turns a rendered mix into a Deforum-style video where each loop's
exact Stable Audio prompt drives its matching segment. The prompt is
reconstructed from the mix JSON -- no Stable Audio re-run needed. The frame is
seeded once with text2img, then the video is a continuous img2img drift that
carries across each cut, so nothing resets at a prompt change.

**Loop repeat.** The mixer's `--plays N` plays each groove `N` times before the
next blends in. deforum mirrors this: it renders ONE loop per groove and tiles it
`N` times, so video denoising scales with unique grooves (not the full exclusive
duration). Segments are then crossfaded at the same `--xfade-bars` as the audio
(rather than hard-cut), and the loop's wrap-around is blended seamless. `plays`
is inferred from the mix JSON's `actual_seconds` (the mixer doesn't record it),
so legacy single-play mixes still render the old way.

Works with either CommonCanvas checkpoint: the default `models/CommonCanvas-S-NC`
(SD1.5-style pipeline, Euler A) or `--model models/CommonCanvas-XL-NC` (SDXL,
DPM++ 2M Karras).

```bash
.venv/bin/python test_deforum.py                       # timeline/prompt checks, no GPU
.venv/bin/python deforum.py mixes/mix_....json --dump-plan   # per-slot prompt + timing
.venv/bin/python deforum.py mixes/mix_....json          # render + mux mixes/mix_....mp4
.venv/bin/python deforum.py mixes/mix_....json --model models/CommonCanvas-XL-NC --out mixes/mix_XL.mp4
```

CommonCanvas weights are pulled from the Hub on first run (~7 GB XL, ~4 GB S;
or drop them in `models/CommonCanvas-XL-NC/` / `models/CommonCanvas-S-NC/`).
Per-segment mp4s and the end-of-segment frame (`seg_XXXX_last.png`, used to
resume the chain) are cached under `mixes/<stem>_segments/`, so a long render
picks up where it left off. Useful knobs: `--fps`, `--height`/`--width`,
`--strength` (img2img drift), `--motion`, `--steps`, `--scheduler`, `--max-frames`
(smoke test), `--only`, `--lowvram`.

`--steps` is the *effective* denoise step count. diffusers only runs
`int(num_inference_steps * strength)` of the schedule for img2img, so the
script scales the schedule up internally; otherwise `--steps 20 --strength 0.35`
quietly becomes 8 steps and the frames stay noisy. `--scheduler` defaults to
`auto` -- DPM++ 2M Karras for the XL checkpoint, Euler A for the S one; pass
`--scheduler default` to keep the checkpoint's own, or `euler-a` / `euler` /
`dpmpp-2m` / `dpmpp-2m-karras` / `pndm`.

`--react` (default 0.8) makes the picture follow the music: a per-frame envelope
blends transient onsets with RMS from the mix, and loud frames get a bigger
camera kick plus more img2img noise (so they change more). `--react 0` turns it
off; `--strength` sets the baseline amount of change.
