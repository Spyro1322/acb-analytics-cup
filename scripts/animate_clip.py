"""Render a tracking clip to a GIF (or MP4 if ffmpeg is installed).

Examples:
    python scripts/animate_clip.py --game 114243 --drive drive-114243-1-0
    python scripts/animate_clip.py --game 114243 --pick pick-114243-1-3 --trails
    python scripts/animate_clip.py --game 114243 --frames 1600 1750 --out outputs/clips/x.gif

Clips go to outputs/clips/ (gitignored) by default.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from acb.animate import Trails, animate
from acb.config import FPS
from acb.io import load_events


def _event_window(game: int, family: str, event_id: str, pad: float) -> tuple[int, int]:
    ev = load_events(game, family)
    row = ev[ev["id"] == event_id]
    if row.empty:
        raise SystemExit(f"No {family} event {event_id!r} in game {game}")
    r = row.iloc[0]
    start = int(r["startFrame"] if "startFrame" in r else r["frame"])
    end = int(r["endFrame"] if "endFrame" in r else r["frame"])
    p = round(pad * FPS)
    return start - p, end + p


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--game", type=int, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--frames", nargs=2, type=int, metavar=("START", "END"))
    g.add_argument("--drive", help="drive event id, e.g. drive-114243-1-0")
    g.add_argument("--pick", help="pick event id, e.g. pick-114243-1-3")
    ap.add_argument("--pad", type=float, default=2.0, help="seconds before/after the event")
    ap.add_argument("--step", type=int, default=2, help="render every n-th frame")
    ap.add_argument("--trails", action="store_true", help="draw 1 s player trails")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.frames:
        start, end = args.frames
        name = f"{args.game}_{start}_{end}"
    elif args.drive:
        start, end = _event_window(args.game, "drives", args.drive, args.pad)
        name = args.drive
    else:
        start, end = _event_window(args.game, "picks", args.pick, args.pad)
        name = args.pick

    out = args.out or ROOT / "outputs" / "clips" / f"{name}.gif"
    overlays = [Trails(seconds=1.0)] if args.trails else []
    animate(args.game, start, end, overlays=overlays, out=out, step=args.step)
    print(f"Wrote {out} (frames {start}-{end})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
