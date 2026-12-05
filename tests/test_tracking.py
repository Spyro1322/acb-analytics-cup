"""Unit tests for acb.tracking on synthetic data (no SkillCorner files needed)."""

import numpy as np
import pandas as pd
import pytest

from acb.config import FPS
from acb.tracking import flag_quality, frame_quality, smooth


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
