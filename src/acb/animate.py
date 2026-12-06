"""Court animations of tracking clips with plug-in overlays.

An overlay is any object with two methods::

    setup(ax, ctx) -> None             # create artists once
    update(frame, rows, ctx) -> list   # move them for one frame, return changed artists

``rows`` is the tidy tracking of that frame (empty on dead-ball frames) and
``ctx`` is a :class:`ClipContext`. The base layers (players, ball, clock) are
overlays too, so ghost defenders, help lines and so on plug in the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

# No backend is forced here: matplotlib falls back to Agg without a display, and
# forcing Agg would stop notebooks from showing figures inline.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import animation
from mplbasketball import Court

from acb.config import FPS

HOME_COLOR = "#1f77b4"
AWAY_COLOR = "#d62728"
BALL_COLOR = "#ff7f0e"
COURT_HALF_LENGTH_FT = 91.86 / 2  # FIBA 28 m
COURT_HALF_WIDTH_FT = 49.21 / 2  # FIBA 15 m


@dataclass
class ClipContext:
    """Shared state handed to every overlay."""

    tracking: pd.DataFrame  # tracking for the clip (plus any history overlays need)
    start_frame: int
    end_frame: int
    team_names: dict[str, str] = field(default_factory=dict)  # "home"/"away" -> name


class Overlay(Protocol):
    """Interface for anything drawn on top of the court."""

    def setup(self, ax: plt.Axes, ctx: ClipContext) -> None: ...

    def update(self, frame: int, rows: pd.DataFrame, ctx: ClipContext) -> list: ...


class Players:
    """Players as filled circles coloured by team, with jersey numbers."""

    def __init__(self, size: float = 220, labels: bool = True) -> None:
        self.size = size
        self.labels = labels

    def setup(self, ax: plt.Axes, ctx: ClipContext) -> None:
        self.ax = ax
        self.scat = ax.scatter([], [], s=self.size, edgecolors="white", linewidths=1.2, zorder=5)
        self.texts = [
            ax.text(
                0,
                0,
                "",
                ha="center",
                va="center",
                color="white",
                fontsize=7,
                weight="bold",
                zorder=6,
            )
            for _ in range(12)  # 10 on court, slack for overlapping substitution frames
        ]

    def update(self, frame: int, rows: pd.DataFrame, ctx: ClipContext) -> list:
        p = rows[rows["team"] != "ball"]
        xy = p[["x", "y"]].to_numpy() if len(p) else np.empty((0, 2))
        colors = np.where(p["team"].to_numpy() == "home", HOME_COLOR, AWAY_COLOR)
        self.scat.set_offsets(xy)
        self.scat.set_facecolors(colors if len(p) else [])
        for i, t in enumerate(self.texts):
            if self.labels and i < len(p):
                t.set_position(xy[i])
                t.set_text(str(p["jersey"].iloc[i]))
            else:
                t.set_text("")
        return [self.scat, *self.texts]


class Ball:
    """The ball; marker grows with height."""

    def setup(self, ax: plt.Axes, ctx: ClipContext) -> None:
        self.scat = ax.scatter([], [], s=60, c=BALL_COLOR, edgecolors="black", zorder=7)

    def update(self, frame: int, rows: pd.DataFrame, ctx: ClipContext) -> list:
        b = rows[rows["team"] == "ball"]
        if len(b):
            self.scat.set_offsets(b[["x", "y"]].to_numpy())
            self.scat.set_sizes([60 + 6 * max(float(b["z"].iloc[0]), 0.0)])
        else:
            self.scat.set_offsets(np.empty((0, 2)))
        return [self.scat]


class Clock:
    """Period, game clock, shot clock and frame number in the title area."""

    def setup(self, ax: plt.Axes, ctx: ClipContext) -> None:
        self.text = ax.text(
            0,
            COURT_HALF_WIDTH_FT + 4.0,
            "",
            ha="center",
            va="bottom",
            fontsize=9,
            family="monospace",
        )

    def update(self, frame: int, rows: pd.DataFrame, ctx: ClipContext) -> list:
        if len(rows):
            r = rows.iloc[0]
            gc = float(r["game_clock"])
            sc = "--" if pd.isna(r["shot_clock"]) else f"{float(r['shot_clock']):4.1f}"
            label = f"Q{int(r['period'])}  {int(gc // 60):02d}:{gc % 60:04.1f}  shot {sc}  frame {frame}"
        else:
            label = f"dead ball  frame {frame}"
        self.text.set_text(label)
        return [self.text]


class Trails:
    """Fading paths of each player over the last ``seconds`` (example plug-in overlay)."""

    def __init__(self, seconds: float = 1.0, team: str | None = None) -> None:
        self.n = round(seconds * FPS)
        self.team = team

    def setup(self, ax: plt.Axes, ctx: ClipContext) -> None:
        t = ctx.tracking
        t = t[t["team"] != "ball"] if self.team is None else t[t["team"] == self.team]
        self.tracks = {
            (team, pid): g.set_index("frame")[["x", "y"]]
            for (team, pid), g in t.groupby(["team", "player_id"], observed=True)
        }
        self.lines = {
            k: ax.plot(
                [],
                [],
                lw=1.5,
                alpha=0.5,
                zorder=4,
                color=HOME_COLOR if k[0] == "home" else AWAY_COLOR,
            )[0]
            for k in self.tracks
        }

    def update(self, frame: int, rows: pd.DataFrame, ctx: ClipContext) -> list:
        for k, tr in self.tracks.items():
            seg = tr.loc[frame - self.n : frame] if frame in tr.index else tr.iloc[:0]
            self.lines[k].set_data(seg["x"].to_numpy(), seg["y"].to_numpy())
        return list(self.lines.values())


class GhostDefenders:
    """Ghost positions from the optimiser, shown from ``frame`` on.

    ``ghosts`` maps a defender's ``raw_player_id`` to their ghost ``(x, y)`` in
    tracking coordinates (attack-frame ghosts times the moment's ``sign``).
    Each ghost is a hollow circle in the defence's colour, joined by a dashed
    line to where that defender is in the current frame. ``labels`` adds a
    short text per defender (e.g. which coaching rules the ghost passes).
    """

    def __init__(
        self,
        frame: int,
        ghosts: dict[int, tuple[float, float]],
        labels: dict[int, str] | None = None,
    ) -> None:
        self.frame = frame
        self.ghosts = ghosts
        self.labels = labels or {}

    def setup(self, ax: plt.Axes, ctx: ClipContext) -> None:
        t = ctx.tracking
        side = t.loc[t["raw_player_id"].isin(list(self.ghosts)), "team"]
        color = HOME_COLOR if len(side) and side.iloc[0] == "home" else AWAY_COLOR
        xy = np.array(list(self.ghosts.values()), float).reshape(-1, 2)
        self.scat = ax.scatter(
            xy[:, 0], xy[:, 1], s=220, facecolors="none", edgecolors=color,
            linewidths=1.8, linestyles="--", zorder=4,
        )  # fmt: skip
        self.lines = {
            k: ax.plot([], [], ls=":", lw=1.4, color=color, zorder=4)[0] for k in self.ghosts
        }
        self.texts = {
            k: ax.text(x, y - 2.6, self.labels.get(k, ""), ha="center", va="top", fontsize=6,
                       color=color, zorder=6)
            for k, (x, y) in self.ghosts.items()
        }  # fmt: skip
        self.scat.set_visible(False)

    def update(self, frame: int, rows: pd.DataFrame, ctx: ClipContext) -> list:
        on = frame >= self.frame
        self.scat.set_visible(on)
        pos = rows.set_index("raw_player_id")[["x", "y"]] if len(rows) else None
        for k, (gx, gy) in self.ghosts.items():
            line, text = self.lines[k], self.texts[k]
            text.set_visible(on)
            if on and pos is not None and k in pos.index:
                x, y = pos.loc[k].to_numpy(float).ravel()[:2]
                line.set_data([x, gx], [y, gy])
            else:
                line.set_data([], [])
        return [self.scat, *self.lines.values(), *self.texts.values()]


def default_overlays() -> list[Overlay]:
    """Base layers: players, ball, clock."""
    return [Players(), Ball(), Clock()]


def _court_axes(figsize: tuple[float, float] = (9, 5.2)) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.06, top=0.99)
    Court(court_type="fiba", origin="center", units="ft").draw(ax=ax, orientation="h")
    ax.set_xlim(-COURT_HALF_LENGTH_FT - 5, COURT_HALF_LENGTH_FT + 5)
    ax.set_ylim(-COURT_HALF_WIDTH_FT - 4, COURT_HALF_WIDTH_FT + 8)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _context(
    game_id: int | None, start: int, end: int, tracking: pd.DataFrame | None, history: int
) -> ClipContext:
    if tracking is None:
        if game_id is None:
            raise ValueError("Pass game_id or tracking")
        from acb.io import load_game_data, load_tracking

        tracking = load_tracking(game_id)
        gd = load_game_data(game_id)
        names = {"home": gd["homeTeam"]["teamName"], "away": gd["awayTeam"]["teamName"]}
    else:
        names = {}
    clip = tracking[tracking["frame"].between(start - history, end)]
    return ClipContext(clip, start, end, names)


def _legend(ax: plt.Axes, ctx: ClipContext) -> None:
    if ctx.team_names:
        for side, color in (("home", HOME_COLOR), ("away", AWAY_COLOR)):
            ax.scatter([], [], c=color, s=60, label=ctx.team_names[side])
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False, fontsize=8
        )


def _setup(
    game_id, start, end, overlays, base, tracking, history
) -> tuple[plt.Figure, ClipContext, list[Overlay], dict[int, pd.DataFrame]]:
    ctx = _context(game_id, start, end, tracking, history)
    layers = (default_overlays() if base else []) + list(overlays)
    fig, ax = _court_axes()
    for layer in layers:
        layer.setup(ax, ctx)
    _legend(ax, ctx)
    by_frame = {int(f): g for f, g in ctx.tracking.groupby("frame")}
    return fig, ctx, layers, by_frame


def draw_frame(
    frame: int,
    game_id: int | None = None,
    overlays: list[Overlay] = (),
    base: bool = True,
    tracking: pd.DataFrame | None = None,
    history: int = 2 * FPS,
) -> plt.Figure:
    """Draw a single frame (for static figures). Returns the figure."""
    fig, ctx, layers, by_frame = _setup(game_id, frame, frame, overlays, base, tracking, history)
    rows = by_frame.get(frame, ctx.tracking.iloc[:0])
    for layer in layers:
        layer.update(frame, rows, ctx)
    return fig


def animate(
    game_id: int | None,
    start_frame: int,
    end_frame: int,
    overlays: list[Overlay] = (),
    out: str | Path | None = None,
    base: bool = True,
    step: int = 1,
    fps: float | None = None,
    tracking: pd.DataFrame | None = None,
    history: int = 2 * FPS,
    dpi: int = 100,
    pause: dict[int, float] | None = None,
) -> animation.FuncAnimation:
    """Animate frames ``start_frame..end_frame`` (inclusive) of a game.

    ``overlays`` are drawn on top of the base layers (players, ball, clock;
    disable with ``base=False``). ``step`` skips frames to keep files small;
    ``fps`` defaults to real time (25 / step). If ``out`` ends in ``.gif`` the
    clip is written with Pillow, ``.mp4`` needs ffmpeg. ``tracking`` lets you
    pass a pre-loaded or modified tidy frame instead of loading ``game_id``;
    ``history`` frames before the start are kept for overlays such as trails.
    ``pause`` holds the given frames for that many seconds (e.g. the moment a
    ghost overlay appears).
    """
    if end_frame < start_frame:
        raise ValueError("end_frame must be >= start_frame")
    if out is not None and Path(out).suffix.lower() not in (".gif", ".mp4"):
        raise ValueError("out must end in .gif or .mp4")
    fig, ctx, layers, by_frame = _setup(
        game_id, start_frame, end_frame, overlays, base, tracking, history
    )
    empty = ctx.tracking.iloc[:0]
    frames = list(range(start_frame, end_frame + 1, step))
    rate = fps if fps is not None else FPS / step
    for f, sec in sorted((pause or {}).items(), reverse=True):
        if f in frames:
            i = frames.index(f)
            frames[i:i] = [f] * round(sec * rate)

    def _update(frame: int) -> list:
        rows = by_frame.get(frame, empty)
        artists: list = []
        for layer in layers:
            artists.extend(layer.update(frame, rows, ctx))
        return artists

    anim = animation.FuncAnimation(fig, _update, frames=frames, blit=False)
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".gif":
            writer = animation.PillowWriter(fps=rate)
        else:
            writer = animation.FFMpegWriter(fps=rate)
        anim.save(out, writer=writer, dpi=dpi)
        plt.close(fig)
    return anim
