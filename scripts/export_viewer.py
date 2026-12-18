"""Build the standalone what-if viewer: ``outputs/viewer/index.html``.

One HTML file, no server and no dependencies: open it in a browser. It embeds
tracking snippets, so it is written to ``outputs/`` (gitignored), never to git.

Moments: the README drive, plus drives and picks at spread-out quantiles of
the gap (10th to 90th percentile) among moments where every player's tracking
error is at most 2 ft. ``--events`` picks them by id instead.

    python scripts/export_viewer.py
    python scripts/export_viewer.py --events drive-179612-2-22 pick-114086-4-125
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acb.io import load_rosters, load_tracking
from acb.optimise import BestOptionObjective, game_scenes
from acb.value import fit_value_models
from acb.viewer import build_html, moment_payload, objective_params

ROOT = Path(__file__).resolve().parents[1]
GHOST = ROOT / "outputs" / "ghost"
README_EVENT = "drive-179612-2-22"
TAGS = {"drive": "default", "pick": "picks"}


def _period(p: int) -> str:
    return f"Q{p}" if p <= 4 else ("OT" if p == 5 else f"OT{p - 4}")


def _pick(moments: pd.DataFrame, n: int) -> list[str]:
    clean = moments[moments["max_pred_error"] <= 2.0].sort_values("gap")
    qs = np.linspace(0.1, 0.9, n)
    return [clean["event_id"].iloc[int(q * (len(clean) - 1))] for q in qs]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--events", nargs="*", default=[])
    p.add_argument("--drives", type=int, default=6)
    p.add_argument("--picks", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "viewer" / "index.html")
    args = p.parse_args()

    moments = {k: pd.read_parquet(GHOST / t / "moments.parquet") for k, t in TAGS.items()}
    defenders = {k: pd.read_parquet(GHOST / t / "defenders.parquet") for k, t in TAGS.items()}
    events = list(args.events) or [README_EVENT] + [
        e for e in _pick(moments["drive"], args.drives) if e != README_EVENT
    ] + _pick(moments["pick"], args.picks)
    kind_of = {e: e.split("-")[0] for e in events}
    m_all = pd.concat(moments.values()).set_index("event_id")

    surface, contest = fit_value_models()
    objective = BestOptionObjective(surface, contest)
    payload = {}
    for g in sorted({int(m_all.loc[e, "game_id"]) for e in events}):
        tracking = load_tracking(g)
        rosters = load_rosters(g)
        names = {int(r.raw_player_id): f"#{r.jersey} {r.name}" for r in rosters.itertuples()}
        teams = dict(zip(rosters["team_id"], rosters["team_name"]))
        wanted = {e for e in events if int(m_all.loc[e, "game_id"]) == g}
        kinds = tuple(sorted({kind_of[e] for e in wanted}))
        for s in game_scenes(g, tracking, kinds):
            e = s.meta["event_id"]
            if e not in wanted:
                continue
            d = defenders[kind_of[e]]
            d = d[d["event_id"] == e].set_index("def_id")
            ghost = d.loc[list(s.defender_ids), ["x_ghost", "y_ghost"]].to_numpy(float)
            m = m_all.loc[e]
            at = tracking[tracking["frame"] == s.meta["frame"]].iloc[0]
            clock = float(at["game_clock"])
            extra = (
                f" · {s.meta['category']} / {s.meta['end_type']}" if kind_of[e] == "pick" else ""
            )
            title = (
                f"{kind_of[e].title()} · {teams.get(s.meta['def_team_id'], '?')} defending · "
                f"{_period(int(at['period']))} {int(clock // 60)}:{int(clock % 60):02d} · "
                f"gap {m['gap']:.2f}{extra}"
            )
            pl = moment_payload(objective, s, ghost, tracking, names, title)
            assert abs(pl["value_actual"] - m["value_actual"]) < 1e-6, e
            assert abs(pl["value_ghost"] - m["value_ghost"]) < 1e-6, e
            payload[e] = pl
            print(f"{e}: {len(pl['frames'])} frames, gap {m['gap']:.3f}")
    missing = [e for e in events if e not in payload]
    if missing:
        raise SystemExit(f"no scene rebuilt for {missing}")
    out = build_html([payload[e] for e in events], objective_params(objective), args.out)
    print(f"viewer: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
