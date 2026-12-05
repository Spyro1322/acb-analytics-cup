"""Readers for the SkillCorner ACB open data (game data, events, tracking).

Tracking is returned in a tidy long format, one row per (frame, entity), where
the entity is a player or the ball. Column names are snake_case; ``frame`` is the
tracking ``frameIdx`` and joins to ``frame`` / ``startFrame`` / ``endFrame`` in
the event tables. Event tables keep SkillCorner's original column names so the
data dictionary applies directly.
"""

from __future__ import annotations

import gzip
import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from acb.config import cache_dir, data_dir

#: Bump when the tidy tracking schema changes, to invalidate parquet caches.
_TRACKING_CACHE_VERSION = 1

TRACKING_COLUMNS = [
    "game_id",
    "frame",
    "period",
    "game_clock",
    "shot_clock",
    "clock_stopped",
    "wall_clock_ms",
    "team",  # "home", "away" or "ball"
    "team_id",
    "player_id",  # canonical id (aliases merged); <NA> for the ball
    "raw_player_id",  # id as delivered in this game
    "jersey",
    "x",
    "y",
    "z",
    "speed",
    "pred_error",
    "detected",
]


def _game_dir(game_id: int) -> Path:
    path = data_dir() / "matches" / str(game_id)
    if not path.is_dir():
        raise FileNotFoundError(f"No data for game {game_id} at {path}")
    return path


def list_games() -> list[int]:
    """Game ids listed in ``matches.json``."""
    matches = json.loads((data_dir() / "matches.json").read_text(encoding="utf-8"))
    return [int(m["id"]) for m in matches]


@cache
def load_aliases() -> dict[int, int]:
    """Map every aliased ``player_id`` to its canonical id (see KNOWN_ISSUES.md)."""
    df = pd.read_csv(data_dir() / "player_id_aliases.csv")
    return dict(zip(df["player_id"].astype(int), df["canonical_player_id"].astype(int)))


def canonical_id(player_id: int) -> int:
    """Canonical player id; ids without an alias map to themselves."""
    return load_aliases().get(int(player_id), int(player_id))


def load_game_data(game_id: int) -> dict:
    """Raw ``{game_id}_game_data.json`` as a dict."""
    path = _game_dir(game_id) / f"{game_id}_game_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_rosters(game_id: int) -> pd.DataFrame:
    """One row per rostered player: team side, team id, ids, name, jersey."""
    gd = load_game_data(game_id)
    rows = []
    for side in ("home", "away"):
        team = gd[f"{side}Team"]
        for p in team["players"]:
            rows.append(
                {
                    "game_id": game_id,
                    "team": side,
                    "team_id": team["teamId"],
                    "team_name": team["teamName"],
                    "player_id": canonical_id(p["playerId"]),
                    "raw_player_id": p["playerId"],
                    "name": f"{p['firstName']} {p['lastName']}".strip(),
                    "jersey": str(p["jersey"]),
                }
            )
    return pd.DataFrame(rows)


@cache
def _load_events_raw(game_id: int) -> dict[str, list[dict]]:
    path = _game_dir(game_id) / f"{game_id}_dynamic_events.json"
    return json.loads(path.read_text(encoding="utf-8"))


def event_families(game_id: int) -> list[str]:
    """Names of the event tables in a game's dynamic events file."""
    return list(_load_events_raw(game_id))


def load_events(game_id: int, family: str) -> pd.DataFrame:
    """One event table (e.g. ``"drives"``, ``"picks"``, ``"matchups"``) as a DataFrame.

    Nested fields (such as ``location``) are kept as Python objects. Column names
    are SkillCorner's; check ``docs/data_dictionary/{family}.md`` before use.
    """
    events = _load_events_raw(game_id)
    if family not in events:
        raise KeyError(f"Unknown event family {family!r}. Available: {sorted(events)}")
    return pd.DataFrame(events[family])


def _parse_tracking(path: Path, game_id: int, team_ids: dict[str, int]) -> pd.DataFrame:
    """Parse the raw JSONL into the tidy long format (live frames only)."""
    cols: dict[str, list] = {c: [] for c in TRACKING_COLUMNS}
    aliases = load_aliases()

    def add(rec: dict, team: str, obj: dict) -> None:
        x, y, z = obj["xyz"]
        pid = obj.get("playerId")
        cols["game_id"].append(game_id)
        cols["frame"].append(rec["frameIdx"])
        cols["period"].append(rec["period"])
        cols["game_clock"].append(rec["gameClock"])
        cols["shot_clock"].append(rec["shotClock"])
        cols["clock_stopped"].append(rec["gameClockStopped"])
        cols["wall_clock_ms"].append(rec["wallClock"])
        cols["team"].append(team)
        cols["team_id"].append(team_ids.get(team))
        cols["player_id"].append(aliases.get(pid, pid) if pid is not None else None)
        cols["raw_player_id"].append(pid)
        cols["jersey"].append(obj.get("jersey"))
        cols["x"].append(x)
        cols["y"].append(y)
        cols["z"].append(z)
        cols["speed"].append(obj.get("speed"))
        cols["pred_error"].append(obj.get("predError"))
        cols["detected"].append(bool(obj.get("isDetected")))

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if not rec["homePlayers"] and not rec["awayPlayers"]:
                continue  # dead time
            for team in ("home", "away"):
                for p in rec[f"{team}Players"]:
                    add(rec, team, p)
            if rec["ball"]:
                add(rec, "ball", rec["ball"])

    df = pd.DataFrame(cols)
    for c in ("team_id", "player_id", "raw_player_id"):
        df[c] = df[c].astype("Int64")
    df["team"] = df["team"].astype("category")
    for c in ("x", "y", "z", "speed", "pred_error", "game_clock", "shot_clock"):
        df[c] = df[c].astype(np.float64)
    return df


def load_tracking(game_id: int, refresh: bool = False) -> pd.DataFrame:
    """Tidy tracking for one game: live frames only, one row per (frame, entity).

    The first call parses the gzipped JSONL (tens of seconds) and caches it as
    parquet under ``<data>/cache``; later calls read the cache. Player ids are
    canonical (aliases merged); ``raw_player_id`` keeps the delivered id.
    Positions are raw. See :mod:`acb.tracking` for smoothing and quality flags.
    """
    src = _game_dir(game_id) / f"{game_id}_tracking_data.jsonl.gz"
    if not src.exists():
        raise FileNotFoundError(
            f"No tracking file for game {game_id}. Run `python scripts/get_data.py --games {game_id}`."
        )
    out = cache_dir() / f"{game_id}_tracking_v{_TRACKING_CACHE_VERSION}.parquet"
    if not refresh and out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return pd.read_parquet(out)

    gd = load_game_data(game_id)
    team_ids = {"home": gd["homeTeam"]["teamId"], "away": gd["awayTeam"]["teamId"]}
    df = _parse_tracking(src, game_id, team_ids)
    df.to_parquet(out, index=False)
    return df
