"""Animator tests on synthetic tracking (no SkillCorner files needed)."""

import numpy as np
import pandas as pd
import pytest

from acb.animate import GhostDefenders, Trails, animate, draw_frame


def _synthetic(frames=range(10, 30), dead=(20, 21)):
    rows = []
    for f in frames:
        if f in dead:
            continue
        for i in range(10):
            team = "home" if i < 5 else "away"
            rows.append(
                {
                    "frame": f,
                    "team": team,
                    "player_id": i + 1,
                    "jersey": str(i),
                    "x": -40 + 8 * i + 0.2 * f,
                    "y": (i % 5) * 8 - 16,
                    "z": 0.0,
                    "period": 1,
                    "game_clock": 600 - f / 25,
                    "shot_clock": 24.0,
                    "pred_error": 1.0,
                }
            )
        rows.append(
            {
                "frame": f,
                "team": "ball",
                "player_id": pd.NA,
                "jersey": None,
                "x": 0.0,
                "y": 0.0,
                "z": 5.0,
                "period": 1,
                "game_clock": 600 - f / 25,
                "shot_clock": None,
                "pred_error": 2.0,
            }
        )
    df = pd.DataFrame(rows)
    df["player_id"] = df["player_id"].astype("Int64")
    df["team"] = df["team"].astype("category")
    return df


class Recorder:
    """Minimal custom overlay: records what it is given."""

    def __init__(self):
        self.calls = []

    def setup(self, ax, ctx):
        self.line = ax.plot([], [])[0]

    def update(self, frame, rows, ctx):
        self.calls.append((frame, len(rows)))
        return [self.line]


def test_custom_overlay_sees_every_frame_and_dead_frames(tmp_path):
    rec = Recorder()
    out = tmp_path / "clip.gif"
    animate(None, 15, 25, overlays=[rec, Trails()], out=out, tracking=_synthetic())
    assert out.exists() and out.stat().st_size > 0
    seen = dict(rec.calls)  # matplotlib may call frame 15 more than once (init)
    assert sorted(seen) == list(range(15, 26))
    assert seen[20] == 0 and seen[21] == 0  # dead frames get empty rows
    assert seen[15] == 11  # 10 players + ball


def test_step_and_bad_args(tmp_path):
    rec = Recorder()
    animate(None, 10, 29, overlays=[rec], out=tmp_path / "c.gif", step=5, tracking=_synthetic())
    assert sorted(dict(rec.calls)) == [10, 15, 20, 25]
    with pytest.raises(ValueError):
        animate(None, 20, 10, tracking=_synthetic())
    with pytest.raises(ValueError):
        animate(None, 10, 12, out=tmp_path / "c.avi", tracking=_synthetic())


def test_draw_frame_places_players():
    fig = draw_frame(12, tracking=_synthetic())
    scat = fig.axes[0].collections
    offsets = [c.get_offsets() for c in scat if len(c.get_offsets()) == 10]
    assert offsets, "players not drawn"
    np.testing.assert_allclose(offsets[0][:, 0], -40 + 8 * np.arange(10) + 0.2 * 12)


def test_ghost_overlay_appears_at_its_frame_and_pause_repeats(tmp_path):
    t = _synthetic().assign(raw_player_id=lambda d: d["player_id"])
    ghost = GhostDefenders(16, {7: (10.0, 5.0), 8: (12.0, -5.0)}, {7: "+goal"})
    rec = Recorder()
    animate(
        None, 14, 18, overlays=[ghost, rec], out=tmp_path / "g.gif", tracking=t, pause={16: 0.2}
    )
    frames = [f for f, _ in rec.calls]
    assert frames.count(16) >= 5  # 0.2 s at 25 fps held on the ghost frame
    assert ghost.scat.get_visible()
    x, y = ghost.lines[7].get_data()
    assert list(x)[-1] == 10.0 and list(y)[-1] == 5.0
    assert ghost.texts[7].get_text() == "+goal"
