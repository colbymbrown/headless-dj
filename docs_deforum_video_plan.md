# Deforum-style video from a mix (audio prompt -> CommonCanvas-XL-NC)

Turn one rendered mix into a Deforum-style video where each audio loop's exact
Stable Audio prompt drives the visuals of the matching video segment, via the
CommonCanvas-XL-NC image model.

## The key insight

The stable audio prompt is not stored literally, but it is fully reconstructable.
`Slot.prompt` in `dj.py` builds it as:

    {int(bpm)} BPM loop, {gene_text}, stereo club mix, instrumental

Every mix JSON already stores `gene_text` + `bpm` per slot (plus `detected_bpm`,
`gen_seconds`, `first_beat_s` for timing). So each 8-bar loop becomes one video
segment with its own text prompt. A 30-minute mix = 255 segments; loops are
already beat- and key-matched, so segment cuts line up with the audio crossfades.

## Steps

### 1. Export per-slot prompt + timing
A small script reads a mix JSON and emits `[{t_start, t_end, bpm, key, prompt}]`.
The prompt per slot is reconstructed with the same logic as `Slot.prompt`
(incl. the clause-rotation by `index`). No SAO re-run needed.

### 2. Setup CommonCanvas-XL-NC
Not installed yet (only `sd_xl_base` in checkpoints, no deforum/animate nodes).
It is SDXL-structured, so it loads through the standard SDXL loaders. Download
weights and drop into place.

### 3. Build one keyframe per segment
Render frame 0 of each segment with CommonCanvas using that segment's audio
prompt. Because the prompts were already crafted as (genre, instrumentation,
mood) descriptions, they transfer cleanly as image prompts.

### 4. Deforum-style per-segment video — two options
- **Preferred / lightweight (custom script):** img2img-drift frames (CommonCanvas
  with per-segment prompt), applying zoom/pan/rotate motion keys, and prompt-lerp
  toward the *next* segment's prompt across the trailing bars to mirror the audio
  crossfade. ~24-60 frames per segment, HFA; no new ComfyUI nodes.
- **Heavy:** install ComfyUI-DeForum / AnimateDiff for richer motion, feeding each
  segment's prompt as the animated prompt.

Recommend option A first — reuses the model already being installed and stays fully
deterministic per prompt.

### 5. Sync to audio
Align segment frame counts to each slot's actual duration (`gen_seconds`), push
camera "breath" in/out on detected downbeats (`first_beat_s`), then ffmpeg-assemble
to mp4 and mux the original mix as the soundtrack.

## Output
`mixes/<mix_name>.mp4`: one video per slot, each segment's visuals literally drawn
from the same text prompt that produced its audio loop.

## Notes / risks
- CommonCanvas-XL-NC and Stable Audio prompts are different modalities; a genre +
  instrumentation phrase reads differently to the image model. First pass should
  eyeball a few keyframes per genre and adjust wording if images are off-brief.
- Prompt-lerp weight and camera speed need tuning per BPM (trance at 140 vs deep
  house at 120 want different motion rates).
- Deforum option A keeps everything CPU-friendly after the initial keyframe render;
  option B (AnimateDiff) needs a GPU pass per segment.
