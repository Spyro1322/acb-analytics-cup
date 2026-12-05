"""Unit tests for acb.tracking on synthetic data (no SkillCorner files needed)."""

import numpy as np
import pandas as pd
import pytest

from acb.config import FPS
from acb.tracking import (
    assign_possessions,
    flag_quality,
    frame_quality,
    possession_signs,
    smooth,
    to_attack_frame,
)


def _track(frames, x, y, player_id=1, team="home", pred_error=1.0):
    n = len(frames)
    return pd.DataFrame(
        {
            "frame": frames,
            "team": [team] * n,
            "player_id": pd.array([player_id if team != "ball" else None] * n, dtype="Int64"),
            "x": np.asarray(x, float),
            "y": np.asarray(y, float),
            "pred_error": np.broadcast_to(pred_error, n).astype(float),
            "detected": [True] * n,
        }
    )


def test_constant_velocity_is_recovered():
    frames = np.arange(100)
    t = frames / FPS
    df = _track(frames, 3.0 * t, -4.0 * t)  # 5 ft/s
    out = smooth(df)
    np.testing.assert_allclose(out["vx"], 3.0, atol=1e-9)
    np.testing.assert_allclose(out["vy"], -4.0, atol=1e-9)
    np.testing.assert_allclose(out["speed_s"], 5.0, atol=1e-9)


def test_noise_is_reduced():
    rng = np.random.default_rng(0)
    frames = np.arange(500)
    truth = 10 * np.sin(frames / 50)
    df = _track(frames, truth + rng.normal(0, 0.5, 500), np.zeros(500))
    out = smooth(df)
    assert np.abs(out["x_s"] - truth).mean() < 0.5 * np.abs(df["x"] - truth).mean()


def test_filter_does_not_bridge_gaps():
    # Two separate stints at very different positions, with a frame gap between.
    a = _track(np.arange(0, 50), np.zeros(50), np.zeros(50))
    b = _track(np.arange(80, 130), np.full(50, 40.0), np.zeros(50))
    out = smooth(pd.concat([a, b], ignore_index=True))
    np.testing.assert_allclose(out.loc[out["frame"] < 50, "x_s"], 0.0, atol=1e-9)
    np.testing.assert_allclose(out.loc[out["frame"] >= 80, "x_s"], 40.0, atol=1e-9)
    np.testing.assert_allclose(out["vx"], 0.0, atol=1e-9)


def test_players_are_smoothed_independently():
    frames = np.arange(60)
    p1 = _track(frames, np.zeros(60), np.zeros(60), player_id=1)
    p2 = _track(frames, np.full(60, 20.0), np.zeros(60), player_id=2, team="away")
    out = smooth(pd.concat([p1, p2], ignore_index=True))
    np.testing.assert_allclose(out.loc[out["player_id"] == 1, "x_s"], 0.0, atol=1e-9)
    np.testing.assert_allclose(out.loc[out["player_id"] == 2, "x_s"], 20.0, atol=1e-9)


def test_short_track_and_ball_stay_raw():
    rng = np.random.default_rng(1)
    short = _track(np.arange(5), rng.normal(size=5), rng.normal(size=5))
    ball = _track(np.arange(50), rng.normal(size=50), rng.normal(size=50), team="ball")
    out = smooth(pd.concat([short, ball], ignore_index=True))
    np.testing.assert_allclose(out["x_s"], out["x"])
    assert out["vx"].notna().all()


def test_bad_window_rejected():
    with pytest.raises(ValueError):
        smooth(_track(np.arange(20), np.zeros(20), np.zeros(20)), window=10)


def test_quality_gate():
    df = pd.concat(
        [
            _track([0, 1], [0, 0], [0, 0], player_id=1, pred_error=[1.0, 3.5]),
            _track([0, 1], [0, 0], [0, 0], player_id=2, pred_error=[-0.01, 2.0]),
            _track([0, 1], [0, 0], [0, 0], team="ball", pred_error=[9.0, 9.0]),
        ],
        ignore_index=True,
    )
    flagged = flag_quality(df)
    assert flagged["reliable"].tolist() == [True, False, True, True, False, False]
    fq = frame_quality(df)  # ball excluded
    assert fq.loc[0, "n_players"] == 2 and fq.loc[0, "n_unreliable"] == 0
    assert fq.loc[1, "n_unreliable"] == 1
    assert fq.loc[1, "max_pred_error"] == 3.5


def _two_possessions():
    # Frames 0-9: home (team 1) attacks the left hoop; 10-19: away (team 2), right hoop.
    # Frames 20-24 are outside any possession.
    rows = []
    for f in range(25):
        rows.append({"frame": f, "team": "home", "team_id": 1, "x": 10.0, "y": 5.0})
        rows.append({"frame": f, "team": "away", "team_id": 2, "x": -20.0, "y": -3.0})
        rows.append({"frame": f, "team": "ball", "team_id": None, "x": 1.0, "y": 1.0})
    df = pd.DataFrame(rows)
    df["team_id"] = df["team_id"].astype("Int64")
    pos = pd.DataFrame(
        {
            "id": ["p0", "p1"],
            "startFrame": [0, 10],
            "endFrame": [9, 19],
            "offTeamId": [1, 2],
            "leftHoop": [True, False],
        }
    )
    return df, pos


def test_assign_possessions():
    df, pos = _two_possessions()
    out = assign_possessions(df, pos)
    f5, f15, f22 = (out[out["frame"] == f] for f in (5, 15, 22))
    assert set(f5["possession_id"]) == {"p0"} and set(f15["possession_id"]) == {"p1"}
    assert f22["possession_id"].isna().all() and f22["att_sign"].isna().all()
    for frame_rows, attacking in ((f5, "home"), (f15, "away")):
        off = frame_rows.set_index("team")["offense"]
        assert bool(off[attacking])
        assert not bool(off[{"home": "away", "away": "home"}[attacking]])
        assert pd.isna(off["ball"])
    assert set(f5["att_sign"]) == {1} and set(f15["att_sign"]) == {-1}


def test_to_attack_frame_rotates_180():
    df, pos = _two_possessions()
    df["vx"], df["vy"] = 2.0, -1.0
    out = to_attack_frame(assign_possessions(df, pos))
    home = out[out["team"] == "home"].set_index("frame")
    assert (home.loc[5, "x"], home.loc[5, "y"]) == (10.0, 5.0)  # left hoop: unchanged
    assert (home.loc[15, "x"], home.loc[15, "y"]) == (-10.0, -5.0)  # right hoop: rotated
    assert (home.loc[15, "vx"], home.loc[15, "vy"]) == (-2.0, 1.0)
    assert np.isnan(home.loc[22, "x"])


def test_explicit_sign_and_possession_signs():
    df, pos = _two_possessions()
    signs = possession_signs(pos)
    assert signs.to_dict() == {"p0": 1, "p1": -1}
    out = to_attack_frame(df, sign=signs["p1"])  # no assign_possessions needed
    assert (out["x"] == -df["x"]).all() and (out["y"] == -df["y"]).all()
    with pytest.raises(ValueError):
        to_attack_frame(df, sign=2)
