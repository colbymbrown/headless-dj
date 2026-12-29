#!/usr/bin/env python3
"""Delete loop files for mixes older than 5 days that aren't favorited."""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MIXES = ROOT / "mixes"
LOOPS = ROOT / "loops"
FAVORITES_FILE = ROOT / "favorites.json"
MAX_AGE_DAYS = 5


def load_favorites():
    try:
        return set(json.loads(FAVORITES_FILE.read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        return set()


def mix_date(name):
    """Extract date from 'mix_YYYY-MM-DD_...'."""
    parts = name.replace(".flac", "").split("_")
    if len(parts) >= 2:
        try:
            return time.mktime(time.strptime(parts[1], "%Y-%m-%d"))
        except ValueError:
            pass
    return 0


def main():
    cutoff = time.time() - MAX_AGE_DAYS * 86400
    favorites = load_favorites()
    deleted_loops = set()

    for json_path in MIXES.glob("*.json"):
        mix_name = json_path.name.replace(".json", ".flac")
        if mix_name in favorites:
            continue
        if mix_date(mix_name) >= cutoff:
            continue

        data = json.loads(json_path.read_text())
        for slot in data.get("slots", []):
            loop_path = ROOT / slot["path"]
            if loop_path.exists():
                deleted_loops.add(loop_path)

    for lp in sorted(deleted_loops):
        print(f"rm {lp}")
        lp.unlink()

    print(f"\nDeleted {len(deleted_loops)} loop file(s)")


if __name__ == "__main__":
    main()
