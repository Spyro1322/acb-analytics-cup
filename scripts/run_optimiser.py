"""Ghost defenders for every drive and/or pick: positioning gap per moment and per defender.

Writes to ``outputs/ghost/<tag>/``:

* ``moments.parquet``: one row per moment (value actual / ghost, gap, metadata).
* ``defenders.parquet``: one row per moment x defender (real and ghost position,
  distance moved and, with ``--attribute``, the leave-one-out share of the gap).

Examples::

    python scripts/run_optimiser.py --games 114243 --limit 20
    python scripts/run_optimiser.py --attribute --jobs 8
    python scripts/run_optimiser.py --set drive_stop=0 --tag no_drive_stop
    python scripts/run_optimiser.py --kinds pick --attribute --jobs 8 --tag picks
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from acb.io import list_games, load_tracking
from acb.optimise import (
    BestOptionObjective,
    DualAnnealing,
    MovementConstraint,
    Scene,
    attribute,
    game_scenes,
    optimise,
)
from acb.value import fit_value_models

OUT = Path(__file__).resolve().parents[1] / "outputs" / "ghost"

_STATE: dict = {}


def _init(objective: BestOptionObjective, algorithm: DualAnnealing, do_attr: bool) -> None:
    _STATE.update(objective=objective, algorithm=algorithm, attribute=do_attr)


def _solve(scene: Scene) -> tuple[dict, list[dict]]:
    obj, alg = _STATE["objective"], _STATE["algorithm"]
    con = MovementConstraint()
    r = optimise(scene, obj, con, alg)
    drive = {
        **scene.meta,
        "value_actual": r.value_actual,
        "value_ghost": r.value_ghost,
        "gap": r.gap,
        "nfev": r.nfev,
        "max_sep_violation": r.max_sep_violation,
    }
    shares = {}
    if _STATE["attribute"]:
        a = attribute(scene, obj, con, alg, full=r)
        shares = dict(zip(a["def_idx"], a["share"]))
    defenders = [
        {
            "event_id": scene.meta["event_id"],
            "game_id": scene.meta["game_id"],
            "def_id": scene.defender_ids[i],
            "on_ball": bool(scene.fixed[i]),
            "x": scene.defenders[i, 0],
            "y": scene.defenders[i, 1],
            "x_ghost": r.ghost[i, 0],
            "y_ghost": r.ghost[i, 1],
            "moved_ft": r.moved_ft[i],
            "share": shares.get(i, np.nan),
        }
        for i in range(len(scene.defender_ids))
    ]
    return drive, defenders


def _parse_set(items: list[str]) -> dict:
    types = {f.name: f.type for f in fields(BestOptionObjective)}
    out = {}
    for item in items:
        key, val = item.split("=", 1)
        if key not in types or key in ("surface", "contest"):
            raise SystemExit(f"unknown objective parameter: {key}")
        out[key] = val.lower() in ("1", "true", "yes") if types[key] == "bool" else float(val)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--games", type=int, nargs="*", help="game ids (default: all)")
    p.add_argument("--kinds", nargs="+", default=["drive"], choices=["drive", "pick"])
    p.add_argument("--limit", type=int, help="max moments per game (for quick checks)")
    p.add_argument("--attribute", action="store_true", help="leave-one-out shares (5x slower)")
    p.add_argument("--maxiter", type=int, default=300, help="dual_annealing iterations")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1, help="worker processes")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="objective overrides")
    p.add_argument("--tag", default="default", help="output sub-folder")
    args = p.parse_args()

    t0 = time.time()
    surface, contest = fit_value_models()
    objective = replace(BestOptionObjective(surface, contest), **_parse_set(args.set))
    algorithm = DualAnnealing(maxiter=args.maxiter, seed=args.seed)
    print(f"value models fitted in {time.time() - t0:.0f} s")

    scenes = []
    for g in args.games or list_games():
        gs = list(game_scenes(g, load_tracking(g), tuple(args.kinds)))
        scenes += gs[: args.limit] if args.limit else gs
        print(f"game {g}: {len(gs)} scenes")

    t0 = time.time()
    init = (objective, algorithm, args.attribute)
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=init) as ex:
            results = list(ex.map(_solve, scenes, chunksize=4))
    else:
        _init(*init)
        results = [_solve(s) for s in scenes]
    print(f"{len(scenes)} moments optimised in {time.time() - t0:.0f} s")

    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    moments = pd.DataFrame([d for d, _ in results])
    defenders = pd.DataFrame([row for _, rows in results for row in rows])
    moments.to_parquet(out / "moments.parquet", index=False)
    defenders.to_parquet(out / "defenders.parquet", index=False)
    print(
        f"mean gap {moments['gap'].mean():.3f} pts (median {moments['gap'].median():.3f}); "
        f"written to {out}"
    )


if __name__ == "__main__":
    main()
