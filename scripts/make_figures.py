"""Regenerate the README figures in ``docs/figures/`` from saved outputs.

1. ``ghost_drive.png``: one drive moment with the real defenders and their
   ghosts (``outputs/ghost/<tag>/{moments,defenders}.parquet``; the scene is
   rebuilt from tracking), each moved ghost labelled with the points its move is
   worth on its own (leave-one-out share; needs a batch run with
   ``--attribute``).
2. ``help_rule.png``: the when-to-help curves (``help_curve.csv`` from
   ``scripts/help_rule.py``; the second tag as a dashed ghost line).

Nothing is re-fitted here; run the batch, ``check_rules.py`` and
``help_rule.py`` first (``scripts/run_all.py`` does all of it).

    python scripts/make_figures.py
    python scripts/make_figures.py --event drive-114099-2-9 --out outputs/figures/try
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acb.figures import ghost_moment, help_curves
from acb.optimise import game_scenes

ROOT = Path(__file__).resolve().parents[1]
# Picked for clear geometry (no crossing moves, ghosts apart) among drives where
# the ghost protects the rim and gives up weak-side help that the real defence had.
EVENT = "drive-179612-2-22"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tag", default="default")
    p.add_argument("--event", default=EVENT, help="drive moment for figure 1")
    p.add_argument("--help-tags", nargs="+", default=["default", "wide"])
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = p.parse_args()

    src = ROOT / "outputs" / "ghost" / args.tag
    m = pd.read_parquet(src / "moments.parquet").set_index("event_id").loc[args.event]
    d = pd.read_parquet(src / "defenders.parquet")
    d = d[d["event_id"] == args.event].set_index("def_id")
    kind = args.event.split("-")[0]
    scene = next(
        s for s in game_scenes(int(m["game_id"]), kinds=(kind,)) if s.meta["event_id"] == args.event
    )
    ghost = d.loc[list(scene.defender_ids), ["x_ghost", "y_ghost"]].to_numpy(float)
    assert np.allclose(d.loc[list(scene.defender_ids), ["x", "y"]].to_numpy(float), scene.defenders)
    shares = d["share"].dropna().to_dict()
    title = "Where the help should have been: one ACB drive, 0.5 s after it starts"
    subtitle = (
        f"Shot-value model, value of the offence's best option: {m['value_actual']:.2f} pts "
        f"against the real defence, {m['value_ghost']:.2f} against the ghosts "
        f"(gap {m['gap']:.2f}).\nGhosts move at most 10.8 ft; the on-ball defender is held. "
        "Labels: points each ghost's move is worth on its own."
    )
    ghost_moment(scene, ghost, shares, args.out / "ghost_drive.png", title, subtitle)
    print(f"figure: {args.out / 'ghost_drive.png'}")

    curves = {}
    for tag in args.help_tags:
        c = pd.read_csv(ROOT / "outputs" / "ghost" / tag / "help_curve.csv")
        curves[tag] = c
    help_curves(curves, args.help_tags, args.out / "help_rule.png")
    print(f"figure: {args.out / 'help_rule.png'}")


if __name__ == "__main__":
    main()
