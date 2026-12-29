#!/usr/bin/env python3
"""Deforum-style video from a rendered mix.

Each audio loop's Stable Audio prompt drives the visuals of its matching
segment, via CommonCanvas-XL-NC. See docs_deforum_video_plan.md.

  ./deforum.py mixes/mix_....json --dump-plan          # step 1: timeline, no GPU
  ./deforum.py mixes/mix_....json --max-frames 2       # quick smoke test
  ./deforum.py mixes/mix_....json                      # full render + mux

Segment-level mp4s are cached under videos/<stem>/, so a long render resumes.
"""
import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import mix

sys.path.insert(0, str(Path(__file__).parent.parent / "music-garden"))
import requests
import wiki

# ------------------------------------------------------------------ plan ---


def gene_text(sl):
    if sl.get("gene_text"):
        return sl["gene_text"]
    return ", ".join(x for x in (sl.get("style"), sl.get("variant")) if x)


def slot_prompt(sl, mode="clauses"):
    """Same reconstruction as dj.Slot.prompt (incl. per-slot clause rotation)."""
    clauses = gene_text(sl).split(", ")
    if len(clauses) > 1:
        r = sl["index"] % len(clauses)
        clauses = clauses[r:] + clauses[:r]
    gene = ", ".join(clauses)
    if mode == "full":
        key = f" in {sl['key']}" if sl.get("key") else ""
        return (f"{int(round(sl['bpm']))} BPM loop{key}, {gene}, "
                f"stereo club mix, instrumental")
    return gene


# Visual scene: the garden's LLM (the E4B listener, via wiki.llm_post)
# expands the track title into a scene description. CommonCanvas responds to
# plain image captions, not music jargon, so one vivid scene per video beats
# the old hard-coded world/motif/palette translation. Resolved once in
# main(); every segment shares it so the img2img chain drifts one coherent
# scene.

def scene_prompt(name, gene=None):
    """One vivid scene description for the video, or a bland fallback if the
    LLM is unreachable."""
    subject = (name or gene or "an abstract musical landscape").strip()
    try:
        import listen  # music-garden: starts/stops the E4B server on demand
        with listen.running():
            r = wiki.llm_post({
                "messages": [
                    {"role": "system", "content": "You write visual scene "
                     "descriptions for AI-generated music videos. Given a "
                     "track title, reply with ONLY a vivid one-sentence "
                     "description of a visual scene that fits the music: no "
                     "quotes, no title, no explanation."},
                    {"role": "user", "content": subject},
                ],
                "max_tokens": 80, "temperature": 0.9,
            })
        scene = r.json()["choices"][0]["message"]["content"].strip()
        if scene:
            return scene
    except Exception as e:
        print(f"  (scene prompt failed ({e}); using fallback)", flush=True)
    return (f"abstract flowing visual evoking '{subject}', cinematic "
            f"lighting, rhythmic motion")


def _plays(d):
    """Groove repeats per slot. The mixer doesn't record --plays in the JSON,
    so infer it: play count p makes nominal length p*bars per loop, and the one
    that puts nominal closest to actual_seconds is the one used."""
    if d.get("plays"):
        return int(d["plays"])
    actual = d.get("actual_seconds", 0)
    n = len(d["slots"])
    if actual <= 0 or n == 0:
        return 1
    bars, xf = d["loop_bars"], d["xfade_bars"]
    bar = mix.sec_per_bar(d["bpm"])
    best, besterr = 1, float("inf")
    for p in (1, 2, 3, 4):
        err = abs(1.0 - actual / (((n - 1) * (p * bars - xf) + p * bars) * bar))
        if err < besterr:
            best, besterr = p, err
    return best


def build_timeline(path, mode="clauses", scene=None):
    """Reconstruct [{t_start, t_end, bpm, key, prompt}] from a mix JSON.

    Offsets mirror mix.assemble(): each groove is tiled `plays` times, and loop
    i overlaps loop i+1 by the xfade length. Segment i owns
    [offset_i, offset_{i+1}); each carries its one-loop and full-chunk lengths
    so the render can generate the loop once and tile it. The whole timeline is
    scaled by actual_seconds/nominal so the post-varispeed audio stays in sync.
    """
    d = json.loads(Path(path).read_text())
    slots = d["slots"]
    bars, xfade, sr = d["loop_bars"], d["xfade_bars"], mix.SR
    plays = _plays(d)

    lens = [int(round(plays * bars * mix.sec_per_bar(s["bpm"]) * sr))
            for s in slots]
    taps = [int(round(xfade * mix.sec_per_bar(slots[i + 1]["bpm"]) * sr))
            for i in range(len(slots) - 1)]
    offs = [0]
    for i in range(len(slots) - 1):
        offs.append(offs[-1] + lens[i] - taps[i])
    nominal = (offs[-1] + lens[-1]) / sr
    scale = d.get("actual_seconds", nominal) / nominal if nominal else 1.0

    segs = []
    for i, s in enumerate(slots):
        end_s = (offs[i + 1] if i + 1 < len(slots) else offs[-1] + lens[-1]) / sr
        bar_sec = mix.sec_per_bar(s["bpm"]) * scale
        segs.append({
            "index": i,
            "bpm": s["bpm"],
            "key": s.get("key", ""),
            "prompt": scene if (mode == "visual" and scene) else slot_prompt(s, mode),
            "first_beat_s": s.get("first_beat_s", 0.0),
            "xfade": (taps[i] / sr * scale) if i + 1 < len(slots) else 0.0,
            "t_start": offs[i] / sr * scale,
            "t_end": end_s * scale,
            "loop_sec": bars * bar_sec,
            "chunk_sec": plays * bars * bar_sec,
            "plays": plays,
        })
    return {"source": str(path), "audio": d["path"], "scale": scale,
            "plays": plays, "name": d.get("name", ""),
            "gene": d["slots"][0].get("gene_text", "") if d["slots"] else "",
            "segments": segs}


# --------------------------------------------------------------- camera ---


def camera_params(seg, fps, motion, seed):
    """Per-segment camera speeds, scaled by BPM (140 wants faster motion)."""
    rng = random.Random(seed * 1000003 + seg["index"])
    tempo = seg["bpm"] / 120.0
    ang = rng.uniform(0, 2 * math.pi)
    return {
        "zoom": rng.choice([1, -1]) * motion * 0.0012 * tempo,
        "tx": math.cos(ang) * motion * 0.0018 * tempo,
        "ty": math.sin(ang) * motion * 0.0018 * tempo,
        "rot": rng.choice([1, -1]) * motion * 0.0004 * tempo,
        "breath": 0.018 * motion,
        "beats_per_frame": seg["bpm"] / 60.0 / fps,
        "phase0": -seg["first_beat_s"] * seg["bpm"] / 60.0,
    }


def audio_envelope(path, fps, n_frames, hop=512):
    """Per-frame 0..1 reactivity from the finished mix, blending transient
    onsets (hits) with RMS (sustained loudness). None if the audio is missing."""
    if not path or not Path(path).exists():
        return None
    import librosa
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    times = librosa.frames_to_time(np.arange(len(onset)), sr=sr, hop_length=hop)
    grid = (np.arange(n_frames) + 0.5) / fps

    def norm(v):
        lo, hi = np.percentile(v, 5), np.percentile(v, 98)
        return np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    return np.clip(0.65 * norm(np.interp(grid, times, onset))
                   + 0.35 * norm(np.interp(grid, times, rms)), 0.0, 1.0)


def warp(x, zoom, tx, ty, rot):
    """Affine transform of a [1,3,H,W] tensor in [-1,1] (deforum camera move)."""
    import torch
    import torch.nn.functional as F

    z = min(1.5, max(0.67, zoom))
    c, s = math.cos(rot), math.sin(rot)
    theta = torch.tensor([[[c / z, -s / z, tx], [s / z, c / z, ty]]],
                         dtype=x.dtype, device=x.device)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear",
                         padding_mode="border", align_corners=False)


def pil_to_tensor(img):
    import torch
    a = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)


def tensor_to_pil(t):
    from PIL import Image
    a = ((t.clamp(-1, 1) + 1) * 127.5).round().byte()[0]
    return Image.fromarray(a.permute(1, 2, 0).cpu().numpy())


# ----------------------------------------------------------------- model ---


def model_ref(path):
    """Prefer the local weights dir; otherwise let diffusers pull from the Hub."""
    return path if Path(path).exists() else "common-canvas/CommonCanvas-S-NC"


def detect_family(ref):
    """Read model_index.json to tell the SDXL pipelines from the SD1.5 ones."""
    p = Path(ref) / "model_index.json"
    if not p.exists():
        from huggingface_hub import hf_hub_download
        p = Path(hf_hub_download(ref, "model_index.json"))
    return json.loads(p.read_text())["_class_name"]


def load_pipeline(model, device, lowvram):
    import torch

    ref = model_ref(model)
    family = detect_family(ref)
    kwargs = dict(torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
    if family == "StableDiffusionPipeline":
        from diffusers import (StableDiffusionPipeline,
                               StableDiffusionImg2ImgPipeline)
        txt = StableDiffusionPipeline.from_pretrained(ref, **kwargs)
        img = StableDiffusionImg2ImgPipeline(**txt.components)
    else:
        from diffusers import (StableDiffusionXLPipeline,
                               StableDiffusionXLImg2ImgPipeline)
        txt = StableDiffusionXLPipeline.from_pretrained(ref, **kwargs)
        # Not from_pipe(): in this diffusers version it loses fp16, and the
        # later move upcasts every weight to fp32 (OOM). Sharing components
        # directly keeps one copy of the weights on the GPU.
        img = StableDiffusionXLImg2ImgPipeline(**txt.components)
    if lowvram:
        txt.enable_model_cpu_offload()
    else:
        # Move only the text2img pipeline: the two share modules, and img.to()
        # would upcast the fp16 weights back to fp32 and OOM.
        txt.to(device)
    for p in (txt, img):
        p.set_progress_bar_config(disable=True)
        p.vae.enable_slicing()
    return txt, img, family


# Ancestral/multistep samplers keep more texture than the shipped PNDM at low
# step counts. Default is DPM++ 2M Karras (the usual SDXL pick); pass
# --scheduler default to keep the checkpoint's own.
SCHEDULERS = {
    "auto": None,
    "dpmpp-2m-karras": "DPMSolverMultistepScheduler",
    "euler-a": "EulerAncestralDiscreteScheduler",
    "dpmpp-2m": "DPMSolverMultistepScheduler",
    "euler": "EulerDiscreteScheduler",
    "pndm": "PNDMScheduler",
    "default": None,
}
KARRAS = {"use_karras_sigmas": True, "algorithm_type": "dpmsolver++"}
# Best pick per backbone: SDXL likes DPM++ 2M Karras, the S checkpoint is
# SD1.5/SD2-shaped and does better with Euler Ancestral.
AUTO = {"StableDiffusionPipeline": "euler-a",
        "StableDiffusionXLPipeline": "dpmpp-2m-karras"}


def set_scheduler(txt, img, family, name):
    if name == "auto":
        name = AUTO.get(family, "euler-a")
    cls_name = SCHEDULERS.get(name)
    if not cls_name:
        return name
    import diffusers
    opts = KARRAS if name.endswith("karras") else {}
    # Both pipelines share the scheduler instance, so replace it on each.
    sch = getattr(diffusers, cls_name).from_config(txt.scheduler.config, **opts)
    txt.scheduler = img.scheduler = sch
    return name


def encode(pipe, prompt, device, family):
    """Normalised (prompt, negative, pooled, negative_pooled) embeddings.

    SDXL returns all four; SD1.5 has no pooled embedding, so those are None.
    """
    import torch
    with torch.no_grad():
        out = pipe.encode_prompt(prompt=prompt, device=device,
                                 num_images_per_prompt=1,
                                 do_classifier_free_guidance=True,
                                 negative_prompt="")
    if family == "StableDiffusionPipeline":
        return out[0], out[1], None, None
    return out


def emb_kwargs(emb):
    e, ne, pe, npe = emb
    kw = dict(prompt_embeds=e, negative_prompt_embeds=ne)
    if pe is not None:
        kw.update(pooled_prompt_embeds=pe, negative_pooled_prompt_embeds=npe)
    return kw


def mix_emb(cur, nxt, w):
    e, ne, pe, npe = cur
    if pe is None:
        return lerp(e, nxt[0], w), ne, None, None
    return lerp(e, nxt[0], w), ne, lerp(pe, nxt[2], w), npe


# ---------------------------------------------------------------- render ---


def render(pipe_txt, pipe_img, family, tl, args):
    import torch
    from PIL import Image

    W, H, fps, device = args.width, args.height, args.fps, args.device
    out_dir = Path(args.out).parent / (Path(args.out).stem + "_segments")
    # Cached segments embed the model, geometry and fps they were drawn with;
    # mixing clips from different settings breaks the xfade assemble (it needs
    # uniform dimensions). When the settings change, move the old cache aside
    # and start fresh instead of resuming mismatched segments.
    # v2: seam-blend fix (no duplicated first frame at loop tiles)
    stamp = f"v2 {Path(model_ref(args.model)).name} {family} {W}x{H} {fps}"
    stamp_file = out_dir / "settings.txt"
    old_stamp = stamp_file.read_text().strip() if stamp_file.exists() else (
        "unknown" if out_dir.exists() and any(out_dir.glob("seg_*.mp4")) else None)
    if old_stamp is not None and old_stamp != stamp:
        stale = out_dir.with_name(out_dir.name + "_stale")
        n = 1
        while stale.exists():
            stale = out_dir.with_name(f"{out_dir.name}_stale{n}")
            n += 1
        out_dir.rename(stale)
        print(f"  render settings changed ({old_stamp} -> {stamp}); "
              f"old segments moved to {stale.name}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp_file.write_text(stamp + "\n")
    segs = tl["segments"]
    emb = [encode(pipe_img, s["prompt"], device, family) for s in segs]
    env = (audio_envelope(tl["audio"], fps, int(round(segs[-1]["t_end"] * fps)))
           if args.react > 0 else None)
    if env is None and args.react > 0:
        print("  (no audio for reactivity; --react ignored)", flush=True)
    torch.manual_seed(args.seed)

    prev = None  # last frame of the chain, carried across segment boundaries

    for i, seg in enumerate(segs):
        dest = out_dir / f"seg_{i:04d}.mp4"
        last_png = out_dir / f"seg_{i:04d}_last.png"
        if ((args.only is not None and i != args.only)
                or (dest.exists() and not args.force)):
            if dest.exists():
                print(f"  [{i:3d}] cached {dest.name}", flush=True)
                if last_png.exists():
                    prev = Image.open(last_png).convert("RGB")
            continue

        # Resume: seed the chain from the previous segment's last frame.
        if prev is None and i > 0:
            prev_png = out_dir / f"seg_{i - 1:04d}_last.png"
            if prev_png.exists():
                prev = Image.open(prev_png).convert("RGB")

        plays = int(tl.get("plays", 1))
        if plays > 1:
            # Generate ONE loop per groove, tile it `plays` times to fill the
            # chunk; the crossfade to the next groove happens at assembly, so
            # the rendered frames are the loop, not the whole exclusive run.
            dur = seg["chunk_sec"]
            render_frames = max(1, int(round(seg["loop_sec"] * fps)))
            total_frames = max(1, int(round(dur * fps)))
        else:
            dur = seg["t_end"] - seg["t_start"]
            render_frames = max(1, int(round(dur * fps)))
            total_frames = render_frames
        if args.max_frames:
            render_frames = min(render_frames, args.max_frames)
            total_frames = min(total_frames, args.max_frames)
        taper = min(seg["xfade"], dur)  # prompt-morph window at the tail
        cam = camera_params(seg, fps, args.motion, args.seed)
        base_frame = int(round(seg["t_start"] * fps))
        gen = torch.Generator(device=device).manual_seed(args.seed + i)

        def generate():
            nonlocal prev
            phase = cam["phase0"]
            key, since = prev, 0  # last diffused frame + camera steps since it
            keys = []             # buf indices of diffused frames
            buf = []
            for k in range(render_frames):
                # Loud frames push harder: more noise (=> more change).
                # --steps stays the effective denoise count.
                e = float(env[base_frame + k]) if env is not None else 0.0
                if prev is None:
                    # One text2img seed for the whole video; everything after
                    # is img2img, so the frames keep drifting instead of being
                    # reset at every prompt change.
                    f = pipe_txt(**emb_kwargs(emb[i]),
                                 num_inference_steps=args.steps,
                                 guidance_scale=args.guidance,
                                 width=W, height=H, generator=gen).images[0]
                    key, since = f, 0
                    keys.append(k)
                else:
                    phase += cam["beats_per_frame"]
                    since += 1
                    # Beat-locked zoom in/out; the music only scales its
                    # amplitude, so loud frames pump harder without biasing
                    # the direction (an additive kick just zooms in forever).
                    amp = cam["breath"] * (1.0 + args.react * e)
                    breath = 1.0 + amp * math.sin(2 * math.pi * phase)
                    t = warp(key_tensor(key, W, H, device),
                             (1 + cam["zoom"] * since) * breath,
                             cam["tx"] * since, cam["ty"] * since,
                             cam["rot"] * since)
                    if k % args.cadence == 0:
                        w = 0.0
                        if i + 1 < len(segs) and taper > 0:
                            w = min(1.0, max(0.0,
                                    (k / fps - (dur - taper)) / taper))
                        cur = (mix_emb(emb[i], emb[i + 1], w)
                               if i + 1 < len(segs) else emb[i])
                        # diffusers only runs int(schedule * strength) of the
                        # schedule for img2img, so size the schedule to keep
                        # the effective step count at --steps even as strength
                        # moves.
                        strength = min(0.95, args.strength * (1.0 + args.react * e))
                        f = pipe_img(**emb_kwargs(cur),
                                     image=tensor_to_pil(t), strength=strength,
                                     num_inference_steps=max(1, math.ceil(
                                         args.steps / strength)),
                                     guidance_scale=args.guidance,
                                     generator=gen).images[0]
                        key, since = f, 0
                        keys.append(k)
                    else:
                        # Cadence gap (Deforum diffusion cadence): camera keeps
                        # moving, diffusion is skipped -- smoother + faster.
                        f = tensor_to_pil(t)
                prev = f
                buf.append(to_rgb(f, W, H))
            # Deforum-style gap fill: blend each gap frame (a forward warp of
            # the previous diffused frame) toward the NEXT diffused frame, so
            # content morphs across the gap instead of stepping at diffusion
            # frames. Pure numpy -- no extra diffusion cost. cadence=1 leaves
            # no gaps (range empty).
            fill_gaps(buf, keys)
            if plays > 1 and total_frames > render_frames:
                seamless(buf, 2)  # short tail blend: a long one reads as a freeze
            prev = Image.fromarray(buf[-1])
            for m in range(total_frames):
                yield buf[m % render_frames]

        print(f"  [{i:3d}] {seg['bpm']:.0f} BPM  {total_frames} frames  "
              f"{dur:.1f}s  img2img {args.steps} steps  "
              f"{seg['prompt'][:40]}...", flush=True)
        t0 = time.time()
        encode_segment(dest, generate(), W, H, fps)
        prev.save(last_png)
        print(f"  [{i:3d}] wrote {dest.name} in {time.time() - t0:.0f}s",
              flush=True)


def lerp(a, b, w):
    return a * (1.0 - w) + b * w


def fill_gaps(buf, keys):
    """Deforum-style cadence gap fill: gap frame j (a forward warp of the last
    diffused frame at keys[i]) is blended toward the NEXT diffused frame
    keys[i+1], so content morphs across the gap instead of stepping. No-op for
    cadence=1 (no gaps) and for frames after the last key. Mutates buf."""
    for a, b in zip(keys, keys[1:]):
        for j in range(a + 1, b):
            w = (j - a) / (b - a)
            buf[j] = lerp(buf[j], buf[b], w).round().astype(np.uint8)
    return buf


def seamless(buf, n):
    """Soften the rendered loop's wrap: blend the last `n` frames toward the
    loop's first frame (the audio hard-np-tiles a seamless loop; this fakes
    the seam). Weights stop short of 1 so the last frame is close to -- but
    never equal to -- frame 0: an exact duplicate reads as the first frame
    being held twice as long. Mutates buf in place."""
    if n < 1 or len(buf) < n + 1:
        return buf
    for i in range(n):
        # lerp promotes to float64; cast back so buf stays a uint8 frame buffer
        # (Image.fromarray and ffmpeg's rgb24 feed both require uint8).
        blended = lerp(buf[-n + i], buf[0], (i + 1) / (n + 1))
        buf[-n + i] = blended.round().astype(buf[0].dtype)
    return buf


def to_rgb(pil, W, H):
    from PIL import Image
    return np.asarray(pil.convert("RGB").resize((W, H), Image.LANCZOS))


def key_tensor(pil, W, H, device):
    import torch
    from PIL import Image
    return pil_to_tensor(pil.convert("RGB").resize((W, H), Image.LANCZOS)).to(device)


def encode_segment(dest, frames, W, H, fps):
    tmp = dest.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
           str(tmp)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for arr in frames:
        p.stdin.write(np.ascontiguousarray(arr).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"ffmpeg failed encoding {dest}")
    tmp.replace(dest)


def _mp4_dur(f):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of",
                        "default=noprint_wrappers=1:nokey=1", str(f)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def assemble(tl, out, fade_s=0.0):
    """Mux the finished mix. With `plays > 1` each groove's clip is tiled into a
    full-length chunk, so segments are crossfaded at the same xfade bars as the
    audio rather than hard-concatenated. Legacy single-play mixes hard-concat."""
    out_dir = Path(out).parent / (Path(out).stem + "_segments")
    files = sorted(out_dir.glob("seg_*.mp4"))
    if not files:
        raise SystemExit(f"no segments in {out_dir}; run the render first")

    if tl.get("plays", 1) <= 1:
        listfile = out_dir / "concat.txt"
        listfile.write_text("".join(f"file '{s.resolve()}'\n" for s in files))
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
               "-i", str(listfile), "-i", tl["audio"], "-c:v", "copy",
               "-c:a", "aac", "-b:a", "256k", "-shortest", str(out)]
        subprocess.run(cmd, check=True)
        print(f"wrote {out} ({len(files)} segments)")
        return

    idx = [int(f.stem.split("_")[1]) for f in files]
    dur = [max(_mp4_dur(f), 0.05) for f in files]
    xf = [tl["segments"][idx[i - 1]]["xfade"] for i in range(1, len(files))]

    fc = ["[0:v]settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p[v0]"]
    prev, acc = "v0", dur[0]
    for i in range(1, len(files)):
        d = max(0.05, xf[i - 1])
        off = max(0.0, acc - d)
        fc.append(f"[{i}:v]settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p[in{i}]")
        v = f"v{i}"
        fc.append(f"[{prev}][in{i}]xfade=transition=fade:duration={d:.4f}:"
                  f"offset={off:.4f}[{v}]")
        prev, acc = v, acc + dur[i] - d
    # Fade from/to black to mirror the mix audio's edge fades. `acc` is the
    # assembled video length (same arithmetic as the xfade offsets above).
    fades = ""
    if fade_s > 0:
        fades = (f",fade=t=in:st=0:d={fade_s:.2f}"
                 f",fade=t=out:st={max(0.0, acc - fade_s):.2f}:d={fade_s:.2f}")
    fc.append(f"[{prev}]format=yuv420p{fades}[vout]")

    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for f in files:
        cmd += ["-i", str(f)]
    cmd += ["-i", tl["audio"], "-filter_complex", ";".join(fc),
            "-map", "[vout]", "-map", f"{len(files)}:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-c:a", "aac", "-b:a", "256k", "-shortest", str(out)]
    subprocess.run(cmd, check=True)
    print(f"wrote {out} (xfade, {len(files)} segments)")


# ------------------------------------------------------------------ main ---


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mix_json")
    ap.add_argument("--out", default=None, help="output mp4 (default: mixes/<stem>.mp4)")
    ap.add_argument("--dump-plan", action="store_true",
                    help="print the per-slot prompt/timing plan and exit")
    ap.add_argument("--prompt-mode", choices=["visual", "clauses", "full"],
                    default="visual",
                    help="visual = translated visual prompt (default); "
                         "clauses/full = reuse the audio prompt")
    ap.add_argument("--model", default="models/CommonCanvas-S-NC")
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--react", type=float, default=0.8,
                    help="how hard the music drives motion + change (0 = off)")
    ap.add_argument("--steps", type=int, default=20,
                    help="effective denoise steps per frame (text2img + img2img)")
    ap.add_argument("--cadence", type=int, default=1,
                    help="diffuse every Nth frame; in-between frames get camera "
                         "motion only (Deforum diffusion cadence: faster + less "
                         "flicker, less detail; 1 = diffuse every frame)")
    ap.add_argument("--scheduler", choices=list(SCHEDULERS), default="auto",
                    help="auto = dpmpp-2m-karras for XL, euler-a for S")
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--motion", type=float, default=1.0, help="camera speed scale")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0, help="per segment (smoke test)")
    ap.add_argument("--only", type=int, default=None, help="render one segment")
    ap.add_argument("--force", action="store_true", help="ignore cached segments")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lowvram", action="store_true")
    ap.add_argument("--fade", type=float, default=1.5,
                    help="seconds of fade from/to black at the video edges "
                         "(mirrors the mix audio's edge fades; 0 = off)")
    ap.add_argument("--no-mux", action="store_true", help="skip audio muxing")
    args = ap.parse_args()

    tl = build_timeline(args.mix_json, args.prompt_mode)
    if args.dump_plan:
        print(json.dumps(tl["segments"], indent=1))
        return
    if args.out is None:
        args.out = str(Path(args.mix_json).with_suffix(".mp4"))
    if args.prompt_mode == "visual":
        # One scene per video. Persisted next to the output so a resumed
        # render (cached segments) reuses the same scene instead of drawing
        # a fresh one that no longer matches the already-rendered segments.
        scene_file = Path(args.out).with_suffix(".scene.txt")
        if scene_file.exists():
            scene = scene_file.read_text().strip()
            print(f"scene (cached): {scene}")
        else:
            scene = scene_prompt(tl.get("name"), tl.get("gene"))
            print(f"scene: {scene}")
            scene_file.write_text(scene)
        for s in tl["segments"]:
            s["prompt"] = scene

    print(f"{len(tl['segments'])} segments, scale {tl['scale']:.4f}")
    import vram
    # Wait + allocation under the cross-process load lock so this can't race
    # an SA3 mix's load and OOM it (or be OOM'd by it) mid-allocation.
    with vram.gpu_load_lock():
        vram.wait_for_vram(target_gb=6.0)  # don't OOM into a concurrent SA3 mix
        pipe_txt, pipe_img, family = load_pipeline(args.model, args.device, args.lowvram)
    print(f"backend {family}  scheduler {set_scheduler(pipe_txt, pipe_img, family, args.scheduler)}")
    render(pipe_txt, pipe_img, family, tl, args)
    if not args.no_mux:
        assemble(tl, args.out, fade_s=args.fade)


if __name__ == "__main__":
    main()