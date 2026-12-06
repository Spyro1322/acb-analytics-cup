"""Coaching-rule checks of the ghost defenders, with clips to look at.

Reads a batch from ``scripts/run_optimiser.py`` (``outputs/ghost/<tag>/``),
rebuilds each moment's scene, and scores the rules in ``acb.rules`` on the real
and on the ghost positions. Writes ``rules.parquet`` (one row per applicable
defender x rule) and ``rules_summary.csv`` (pass rates, real vs ghost, with
game-clustered bootstrap CIs on the difference) to the same folder.

With ``--clips N`` it also renders, to ``outputs/clips/ghost/<tag>/``, a PNG of
the moment and a GIF of the event (pausing on the moment) for N moments: half
with the largest gaps, half where the ghost breaks a rule the real defence
kept. ``--events`` picks moments by id instead.

    python scripts/check_rules.py --clips 8
    python scripts/check_rules.py --events drive-114243-1-0 --tag default
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acb.animate import GhostDefenders, animate, draw_frame
from acb.config import FPS
from acb.help import assignments_at
from acb.io import load_events, load_tracking
from acb.optimise import game_scenes
from acb.rules import RULES, check_moment
from acb.validate import cluster_bootstrap

ROOT = Path(__file__).resolve().parents[1]
SHORT = {"goal_side": "goal", "weak_side_help": "help", "strong_corner_stay": "corner"}


def _summary(rules: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows = []
    for rule in RULES:
        d = rules[rules["rule"] == rule]
        if d.empty:
            continue
        boot = cluster_bootstrap(d, lambda x: x["ghost"].mean() - x["actual"].mean(), n=n_boot)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(
            {
                "rule": rule,
                "n": len(d),
                "actual": d["actual"].mean(),
                "ghost": d["ghost"].mean(),
                "diff": d["ghost"].mean() - d["actual"].mean(),
                "ci_low": lo,
                "ci_high": hi,
                "kept_by_real_broken_by_ghost": (d["actual"] & ~d["ghost"]).mean(),
                "broken_by_real_fixed_by_ghost": (~d["actual"] & d["ghost"]).mean(),
            }
        )
    return pd.DataFrame(rows)


def _labels(r: pd.DataFrame) -> dict[int, str]:
    """Per defender: rules the ghost passes (+) or breaks (-)."""
    out: dict[int, str] = {}
    for _, x in r[r["def_id"].notna()].iterrows():
        mark = "+" if x["ghost"] else "-"
        out[int(x["def_id"])] = (
            out.get(int(x["def_id"]), "") + f" {mark}{SHORT[x['rule']]}"
        ).strip()
    return out


def _title(m: pd.Series, r: pd.DataFrame) -> str:
    rates = r.groupby("rule")[["actual", "ghost"]].mean()
    parts = [f"{SHORT.get(k, 'rim')} {v.actual:.0%}->{v.ghost:.0%}" for k, v in rates.iterrows()]
    return (
        f"{m['event_id']}  gap {m['gap']:.3f} pts  ({m['value_actual']:.2f} -> "
        f"{m['value_ghost']:.2f})\nrules real->ghost: " + ", ".join(parts)
    )


def _render(m, scene, ghost, r, events, out_dir: Path) -> None:
    sign = scene.meta["sign"]
    ghosts = {
        d: tuple(ghost[i] * sign) for i, d in enumerate(scene.defender_ids) if not scene.fixed[i]
    }
    layer = GhostDefenders(scene.meta["frame"], ghosts, _labels(r))
    fig = draw_frame(scene.meta["frame"], int(m["game_id"]), overlays=[layer])
    fig.set_size_inches(9, 5.9)
    fig.subplots_adjust(top=0.86)
    fig.suptitle(_title(m, r), fontsize=8, y=0.995, va="top")
    fig.savefig(out_dir / f"{m['event_id']}.png", dpi=130)
    plt.close(fig)
    e = events[m["event_id"]]
    start = int(e.get("startFrame", e.get("frame"))) - FPS
    end = int(e.get("endFrame", e.get("frame"))) + FPS
    end = max(end, scene.meta["frame"] + FPS)
    layer = GhostDefenders(scene.meta["frame"], ghosts, _labels(r))
    animate(
        int(m["game_id"]), start, end, overlays=[layer], out=out_dir / f"{m['event_id']}.gif",
        step=2, pause={scene.meta["frame"]: 2.5},
    )  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tag", default="default")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--clips", type=int, default=0, help="moments to render")
    p.add_argument("--events", nargs="*", default=[], help="render these event ids")
    args = p.parse_args()

    src = ROOT / "outputs" / "ghost" / args.tag
    moments = pd.read_parquet(src / "moments.parquet")
    defenders = pd.read_parquet(src / "defenders.parquet")
    ghost_xy = {
        (e, int(d)): (x, y)
        for e, d, x, y in defenders[["event_id", "def_id", "x_ghost", "y_ghost"]].itertuples(
            index=False
        )
    }
    kinds = tuple(moments["kind"].unique())
    wanted = set(moments["event_id"])

    scenes, ghosts, checks, events = {}, {}, [], {}
    for g in moments["game_id"].unique():
        tracking = load_tracking(int(g))
        matchups = load_events(int(g), "matchups")
        for fam in ("drives", "picks"):
            ev = load_events(int(g), fam)
            events.update({r["id"]: r for _, r in ev.iterrows()})
        for s in game_scenes(int(g), tracking, kinds):
            e = s.meta["event_id"]
            if e not in wanted:
                continue
            m = matchups[matchups["chanceId"] == s.meta["chance_id"]]
            ghost = np.array([ghost_xy[(e, d)] for d in s.defender_ids], float)
            scenes[e], ghosts[e] = s, ghost
            checks.append(
                check_moment(s, ghost, assignments_at(m, s.meta["frame"])).assign(game_id=int(g))
            )
    rules = pd.concat(checks, ignore_index=True)
    rules.to_parquet(src / "rules.parquet", index=False)
    summary = _summary(rules, args.boot)
    summary.to_csv(src / "rules_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(scenes)} moments, {len(rules)} rule checks")
    print(summary.round(3).to_string(index=False))

    pick = list(args.events)
    if args.clips and not pick:
        by_gap = moments.sort_values("gap", ascending=False)["event_id"]
        broke = rules[rules["actual"] & ~rules["ghost"]]["event_id"].value_counts().index
        pick = list(by_gap[: args.clips - args.clips // 2])
        pick += [e for e in broke if e not in pick][: args.clips // 2]
    if pick:
        out_dir = ROOT / "outputs" / "clips" / "ghost" / args.tag
        out_dir.mkdir(parents=True, exist_ok=True)
        mi = moments.set_index("event_id", drop=False)
        for e in pick:
            r = rules[rules["event_id"] == e]
            _render(mi.loc[e], scenes[e], ghosts[e], r, events, out_dir)
            print(f"rendered {e}")
        print(f"clips in {out_dir}")


if __name__ == "__main__":
    main()
