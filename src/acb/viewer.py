"""Export ghost moments to the standalone what-if viewer (``acb/viewer_assets/``).

The viewer is one HTML file: scrub through a drive or pick, see the real
defenders and their ghosts, drag a defender and watch the offence's
best-option value update. Only :meth:`BestOptionObjective._evaluate` is ported
to JavaScript (``viewer_assets/objective.js``). Everything that depends on the
attackers alone (option spots, contest coefficients, lanes) is precomputed here
by :meth:`BestOptionObjective._prepare` and embedded, so the two
implementations share one source of truth. On load the page re-evaluates every
moment at the real and the ghost positions and checks the result against the
Python values embedded alongside.

The generated page contains tracking snippets, so it goes to ``outputs/``
(gitignored), never into git.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from acb.optimise import HALF_LENGTH, HALF_WIDTH, BestOptionObjective, MovementConstraint, Scene
from acb.value import (
    CORNER_THREE_Y,
    CORNER_X_END,
    HOOP_X,
    PAINT_HALF_WIDTH,
    PAINT_X_END,
    RA_RADIUS,
    THREE_RADIUS,
)

VIEWER_DIR = Path(__file__).parent / "viewer_assets"
PARAMS = ("temperature", "drive_stop", "drive_sigma", "lane_sigma", "lane_max_deflect")


def _json(x):
    if isinstance(x, np.ndarray):
        return np.round(x.astype(float), 6).tolist() if x.dtype != bool else x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def prepared(objective: BestOptionObjective, scene: Scene) -> dict:
    """The objective's per-scene precomputation, JSON-ready (no labels)."""
    p = objective._prepare(scene)
    out = {k: _json(v) for k, v in p.items() if k != "labels"}
    out["n_options"] = len(p["labels"])
    return out


def objective_params(objective: BestOptionObjective) -> dict:
    """Scalars ``objective.js`` needs besides :func:`prepared`, plus the court geometry."""
    out = {k: float(getattr(objective, k)) for k in PARAMS}
    out["include_passes"] = bool(objective.include_passes)
    out["court"] = court()
    return out


def court() -> dict:
    """FIBA court geometry (ft, attack frame) for drawing, from the package constants."""
    return {
        "half_length": HALF_LENGTH,
        "half_width": HALF_WIDTH,
        "hoop_x": HOOP_X,
        "ra_radius": RA_RADIUS,
        "paint_half_width": PAINT_HALF_WIDTH,
        "paint_x_end": PAINT_X_END,
        "three_radius": THREE_RADIUS,
        "corner_y": CORNER_THREE_Y,
        "corner_x_end": CORNER_X_END,
    }


def _xy(pos: pd.DataFrame, ids: tuple) -> list:
    """Rounded positions for ``ids`` (None for a player not in this frame)."""
    return [
        [round(float(v), 2) for v in pos.loc[i].to_numpy().ravel()[:2]] if i in pos.index else None
        for i in ids
    ]


def _frames(scene: Scene, tracking: pd.DataFrame, start: int, end: int, step: int) -> list:
    sign = scene.meta["sign"]
    t = tracking[(tracking["frame"] >= start) & (tracking["frame"] <= end)]
    out = []
    for f, rows in t.groupby("frame"):
        if (f - start) % step:
            continue
        pos = rows.set_index("raw_player_id")[["x", "y"]] * sign
        ball = rows[rows["team"] == "ball"]

        out.append(
            {
                "f": int(f),
                "clock": float(rows["game_clock"].iloc[0]),
                "att": _xy(pos, scene.attacker_ids),
                "def": _xy(pos, scene.defender_ids),
                "ball": [round(float(ball["x"].iloc[0] * sign), 2),
                         round(float(ball["y"].iloc[0] * sign), 2)]
                if len(ball) else None,
            }
        )  # fmt: skip
    return out


def _timeline(
    objective: BestOptionObjective, scene: Scene, tracking: pd.DataFrame, frames: list
) -> list:
    """Value at the real positions frame by frame, holding the moment's handler."""
    speed = tracking.set_index(["frame", "raw_player_id"])["speed"]
    handler = scene.attacker_ids[scene.ball]
    out = []
    for fr in frames:
        if any(p is None for p in fr["att"] + fr["def"]):
            out.append(None)
            continue
        v = speed.get((fr["f"], handler), np.nan)
        s = replace(
            scene,
            attackers=np.array(fr["att"], float),
            defenders=np.array(fr["def"], float),
            driver_speed=float(v) if np.isfinite(v) else 12.0,
        )
        out.append(round(objective.bind(s)(s.defenders), 4))
    return out


def moment_payload(
    objective: BestOptionObjective,
    scene: Scene,
    ghost: np.ndarray,
    tracking: pd.DataFrame,
    names: dict[int, str],
    title: str,
    before_s: float = 2.0,
    after_s: float = 2.0,
    step: int = 2,
    fps: int = 25,
) -> dict:
    """Everything the viewer needs for one moment (attack frame, hoop at -x)."""
    frame = scene.meta["frame"]
    start, end = frame - int(before_s * fps), frame + int(after_s * fps)
    start += (frame - start) % step  # keep the moment frame on the grid
    frames = _frames(scene, tracking, start, end, step)
    f = objective.bind(scene)
    labels = objective._prepare(scene)["labels"]
    opt_names = ["Rim (" + names.get(scene.attacker_ids[scene.ball], "handler") + ")"] + [
        names.get(int(lab.split("_", 1)[1]), lab) for lab in labels[1:]
    ]
    return {
        "id": scene.meta["event_id"],
        "kind": scene.meta["kind"],
        "title": title,
        "frame": int(frame),
        "frames": frames,
        "timeline": _timeline(objective, scene, tracking, frames),
        "attacker_names": [names.get(i, str(i)) for i in scene.attacker_ids],
        "defender_names": [names.get(i, str(i)) for i in scene.defender_ids],
        "ball": int(scene.ball),
        "attackers": _json(scene.attackers),
        "real": _json(scene.defenders),
        "ghost": _json(np.asarray(ghost, float)),
        "fixed": _json(scene.fixed),
        "radius": MovementConstraint().radius,
        "prep": prepared(objective, scene),
        "option_names": opt_names,
        "value_actual": f(scene.defenders),
        "value_ghost": f(np.asarray(ghost, float)),
    }


def build_html(moments: list[dict], params: dict, out: Path) -> Path:
    """Write the viewer with ``moments`` and the objective's ``params`` embedded."""
    html = (VIEWER_DIR / "template.html").read_text(encoding="utf-8")
    js = (VIEWER_DIR / "objective.js").read_text(encoding="utf-8")
    data = json.dumps({"params": params, "moments": moments}, separators=(",", ":"))
    html = html.replace("/*OBJECTIVE_JS*/", js).replace("/*DATA_JSON*/", data)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
