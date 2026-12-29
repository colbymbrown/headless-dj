#!/usr/bin/env python3
"""Timeline/prompt reconstruction checks for deforum.py (no GPU, no torch)."""
import json
from pathlib import Path

import deforum
from dj import Slot

ROOT = Path(__file__).parent


def _slot(json_slot, mode):
    """deforum's reconstruction vs dj.Slot.prompt for one JSON slot."""
    s = Slot(index=json_slot["index"], gene_id=json_slot.get("gene_id", 0),
             gene_text=deforum.gene_text(json_slot), bpm=json_slot["bpm"],
             key=json_slot.get("key", ""), camelot=json_slot.get("camelot", ""),
             seed=0, gen_seconds=0.0, loop_bars=json_slot["loop_bars"])
    return s.prompt, deforum.slot_prompt(json_slot, mode)


def test_prompt_matches_slot():
    for f in sorted((ROOT / "mixes").glob("*.json")):
        d = json.loads(f.read_text())
        for sl in d["slots"][:4]:
            assert _slot(sl, "full")[0] == _slot(sl, "full")[1], (f, sl["index"])
        sl = d["slots"][0]
        full = _slot(sl, "full")[1]
        clauses = _slot(sl, "clauses")[1]
        assert clauses in full and "BPM loop" not in clauses


def test_timeline_offsets_are_contiguous_and_end_at_audio():
    f = ROOT / "mixes/mix_2026-09-20_200713_30min.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    tl = deforum.build_timeline(f)
    segs = tl["segments"]
    assert abs(segs[0]["t_start"]) < 1e-9
    assert abs(segs[-1]["t_end"] - d["actual_seconds"]) < 1e-6
    for a, b in zip(segs, segs[1:]):
        assert abs(a["t_end"] - b["t_start"]) < 1e-9
    assert len(segs) == len(d["slots"])


def test_clause_rotation_cycles():
    sl = {"index": 0, "gene_text": "a, b, c", "bpm": 120}
    assert deforum.slot_prompt(sl) == "a, b, c"
    assert deforum.slot_prompt({**sl, "index": 1}) == "b, c, a"
    assert deforum.slot_prompt({**sl, "index": 3}) == "a, b, c"


def test_visual_mode_uses_one_scene():
    """--prompt-mode visual (current behavior): one scene, resolved once per
    video, replaces EVERY segment's prompt. The old per-segment world/motif/
    palette translation is gone; slot_prompt only backs clauses/full."""
    import tempfile
    d = {"path": "x.flac", "actual_seconds": 40.0, "name": "t", "bpm": 120.0,
         "loop_bars": 8, "xfade_bars": 4, "plays": 2,
         "slots": [{"index": i, "gene_id": 0, "gene_text": "a, b, c",
                    "bpm": 120.0, "key": "C major", "camelot": "8B",
                    "seed": 1, "gen_seconds": 16.0, "loop_bars": 8}
                   for i in range(2)]}
    tmp = Path(tempfile.mkdtemp()) / "mix.json"
    tmp.write_text(json.dumps(d))
    tl = deforum.build_timeline(tmp, mode="visual", scene="neon alley at dusk")
    assert {s["prompt"] for s in tl["segments"]} == {"neon alley at dusk"}
    # without a resolved scene, visual mode falls back to the clause prompt
    # (clause rotation still applies per slot index)
    tl2 = deforum.build_timeline(tmp, mode="visual")
    assert [s["prompt"] for s in tl2["segments"]] == ["a, b, c", "b, c, a"]


def test_plays_inference_and_loop_tiling():
    # The mixer doesn't record --plays, so infer it from duration.
    f = ROOT / "mixes/mix_2026-09-21_210819_5min.json"
    if f.exists():
        assert deforum.build_timeline(f)["plays"] == 2
    # legacy single-play mix stays 1
    f1 = ROOT / "mixes/mix_2026-09-20_200713_30min.json"
    if f1.exists():
        assert deforum.build_timeline(f1)["plays"] == 1
    # chunk covers plays loops; seamless wrap makes buf[-1] == buf[0]
    import numpy as np
    buf = [np.full((4, 4, 3), i, np.uint8) for i in range(6)]
    deforum.seamless(buf, 2)
    # tail blends toward frame 0 but never reaches it: an exact duplicate
    # would read as the first frame being held twice as long
    assert not np.array_equal(buf[0], buf[-1])
    assert np.abs(buf[-1].astype(int) - buf[0].astype(int)).max() <= 2
    assert buf[-1].dtype == np.uint8  # lerp must not promote the frame buffer
    seq = [buf[m % 6] for m in range(10)]  # tile 6 frames to 10
    assert len(seq) == 10 and np.array_equal(seq[9], buf[3])


def test_fill_gaps_morphs_toward_next_key():
    import numpy as np
    # keys (diffused frames) at 0, 3, 6; gap frames blend monotonically toward
    # the next key, stay uint8, and keys themselves are untouched
    buf = [np.full((2, 2, 3), 0, np.uint8),
           np.full((2, 2, 3), 10, np.uint8),
           np.full((2, 2, 3), 20, np.uint8),
           np.full((2, 2, 3), 100, np.uint8),
           np.full((2, 2, 3), 110, np.uint8),
           np.full((2, 2, 3), 120, np.uint8),
           np.full((2, 2, 3), 200, np.uint8)]
    out = deforum.fill_gaps(buf, [0, 3, 6])
    assert out[0][0, 0, 0] == 0 and out[3][0, 0, 0] == 100   # keys untouched
    v = [int(f[0, 0, 0]) for f in out]
    assert v[1] == 40 and v[2] == 73          # (1-w)*gap + w*key, w = 1/3, 2/3
    assert v[4] == 140 and v[5] == 173
    assert all(f.dtype == np.uint8 for f in out)
    assert deforum.fill_gaps(list(buf), [0, 1, 2]) == buf  # cadence=1: no-op


def test_xfade_assembly_single_clip():
    """plays>1 assemble builds an ffmpeg xfade chain; a single clip still
    resolves (n=1, no xfade)."""
    import subprocess, tempfile, os
    d = tempfile.mkdtemp()
    segd = os.path.join(d, "out_segments")
    os.makedirs(segd)
    clip = os.path.join(segd, "seg_0000.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "color=c=red:s=64x64:d=0.5", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", clip], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=0.5", os.path.join(d, "a.wav")],
                   check=True)
    out = os.path.join(d, "out.mp4")
    deforum.assemble({"audio": os.path.join(d, "a.wav"), "plays": 2, "scale": 1.0,
                      "segments": [{"xfade": 0.2}]}, out)
    assert os.path.exists(out)


if __name__ == "__main__":
    test_prompt_matches_slot()
    test_timeline_offsets_are_contiguous_and_end_at_audio()
    test_clause_rotation_cycles()
    test_visual_mode_uses_one_scene()
    test_fill_gaps_morphs_toward_next_key()
    test_plays_inference_and_loop_tiling()
    test_xfade_assembly_single_clip()
    print("deforum timeline checks passed")