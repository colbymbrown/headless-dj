"""GPU VRAM check: estimate what Stable Audio needs and wait if the GPU is busy."""


def get_vram(device="cuda"):
    """(total, free) in bytes for the first CUDA device. Free counts other
    processes' usage too -- matters now that the garden can render SA3
    concurrently."""
    import torch
    i = torch.cuda.current_device() if device == "cuda" else 0
    free, total = torch.cuda.mem_get_info(i)
    return total, free


def estimate_stable_audio_vram(gen_seconds=47.0, steps=8):
    """Rough VRAM needed for Stable Audio 3 medium (model + one generation).

    SA3 medium needs ~11 GB free on a 12 GB card (same figure render.py in
    music-garden uses). The model footprint dominates; duration/steps barely
    move the needle for our loop lengths.
    """
    return int(11.0e9)


def wait_for_vram(target_gb=6.0, poll_s=5, device="cuda"):
    """Block until at least `target_gb` GB of free VRAM is available.

    Prints a progress line every poll cycle so the user knows something is
    happening while waiting for another process to finish.
    """
    total, free = get_vram(device)
    target = int(target_gb * 1e9)
    if free >= target:
        return

    print(f"GPU busy: {free / 1e9:.1f}/{total / 1e9:.1f} GB free "
          f"(need ~{target_gb:.0f} GB), waiting...", flush=True)
    import time
    while True:
        time.sleep(poll_s)
        total, free = get_vram(device)
        if free >= target:
            print(f"GPU ready: {free / 1e9:.1f}/{total / 1e9:.1f} GB free", flush=True)
            return
        print(f"  still waiting... {free / 1e9:.1f}/{total / 1e9:.1f} GB free", flush=True)


from contextlib import contextmanager


@contextmanager
def gpu_load_lock():
    """Cross-process exclusive lock around a GPU model load: the
    wait-for-VRAM check and the allocation must be atomic, or two jobs can
    both pass their free-VRAM snapshot and OOM each other mid-load (e.g. a
    deforum load racing a mix's SA3 load). Blocks until the other loader
    finishes; released on context exit or process death.

    Usage:  with vram.gpu_load_lock():  <wait for VRAM>  <load model>
    """
    import fcntl
    from pathlib import Path
    lock = Path(__file__).parent / ".gpu-load.lock"
    f = open(lock, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()
