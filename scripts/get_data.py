"""Download the SkillCorner Liga ACB 2025/26 open dataset into ./data (or $ACB_DATA_DIR).

Source: https://github.com/SkillCorner/opendata-basketball (MIT, (c) SkillCorner).
The data is NOT stored in this repository; run this script once after cloning.

Usage:
    python scripts/get_data.py                 # everything (~400 MB, tracking included)
    python scripts/get_data.py --no-tracking   # aggregates + events only (~35 MB)
    python scripts/get_data.py --games 114243 191313

Only the Python standard library is used, so it runs before `pip install`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO = "SkillCorner/opendata-basketball"
# Pinned commit for reproducibility. Update it on purpose if SkillCorner publishes fixes.
REF = "4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66"

RAW = f"https://raw.githubusercontent.com/{REPO}/{REF}"
LFS = f"https://media.githubusercontent.com/media/{REPO}/{REF}"  # Git LFS files

# Same rule as acb.config.data_dir(): $ACB_DATA_DIR if set, else <repo>/data.
DATA_DIR = Path(os.environ.get("ACB_DATA_DIR") or Path(__file__).resolve().parents[1] / "data")

STATIC_FILES = [
    "data/matches.json",
    "data/player_id_aliases.csv",
    "data/aggregates/acb_shotsaggregates_20252026.csv",
    "data/aggregates/acb_drivesaggregates_20252026.csv",
    "data/aggregates/acb_picksaggregates_20252026.csv",
]


def download(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  skip  {dest.relative_to(DATA_DIR)} (exists)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  get   {dest.relative_to(DATA_DIR)}")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    # Guard against saving an LFS pointer instead of the real file.
    if tmp.stat().st_size < 1024 and tmp.read_bytes().startswith(b"version https://git-lfs"):
        tmp.unlink()
        raise RuntimeError(f"Got an LFS pointer instead of data for {url}")
    tmp.replace(dest)


def local_path(repo_path: str) -> Path:
    # repo paths start with "data/"; mirror them under DATA_DIR
    return DATA_DIR / Path(repo_path).relative_to("data")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--no-tracking", action="store_true", help="skip the large XY tracking files")
    ap.add_argument("--games", nargs="*", type=int, help="only these game ids (default: all 10)")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()

    print(f"Downloading {REPO}@{REF[:7]} into {DATA_DIR}")
    for p in STATIC_FILES:
        download(f"{RAW}/{p}", local_path(p), args.force)

    games = [m["id"] for m in json.loads(local_path("data/matches.json").read_text())]
    if args.games:
        unknown = set(args.games) - set(games)
        if unknown:
            print(f"Unknown game ids: {sorted(unknown)}. Available: {games}", file=sys.stderr)
            return 1
        games = args.games

    for g in games:
        base = f"data/matches/{g}/{g}"
        download(f"{RAW}/{base}_game_data.json", local_path(f"{base}_game_data.json"), args.force)
        download(
            f"{RAW}/{base}_dynamic_events.json",
            local_path(f"{base}_dynamic_events.json"),
            args.force,
        )
        if not args.no_tracking:
            download(
                f"{LFS}/{base}_tracking_data.jsonl.gz",
                local_path(f"{base}_tracking_data.jsonl.gz"),
                args.force,
            )

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
