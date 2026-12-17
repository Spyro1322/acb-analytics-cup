"""Typical-defender model on synthetic pairs."""

import numpy as np
import pandas as pd
import pytest

from acb.baseline import TypicalDefender, features
from acb.value import HOOP_X, HOOP_Y

HOOP = np.array([HOOP_X, HOOP_Y])


def _pairs(n=6000, seed=0):
    """Defenders sit 30% of the way from their man to the hoop, plus a pull to the ball."""
    rng = np.random.default_rng(seed)
    man = np.column_stack([rng.uniform(-44, -5, n), rng.uniform(-24, 24, n)])
    ball = np.column_stack([rng.uniform(-40, -10, n), rng.uniform(-20, 20, n)])
    d = man + 0.3 * (HOOP - man) + 0.1 * (ball - man) + rng.normal(0, 0.3, (n, 2))
    return pd.DataFrame(
        {"mx": man[:, 0], "my": man[:, 1], "bx": ball[:, 0], "by": ball[:, 1],
         "dx_def": d[:, 0], "dy_def": d[:, 1]}
    )  # fmt: skip


def test_features_columns():
    X = features(np.array([[HOOP_X, 3.0]]), np.array([[HOOP_X + 4.0, 0.0]]))
    assert list(X.columns) == ["mx", "my", "bx", "by", "man_hoop", "man_ball", "ball_hoop"]
    np.testing.assert_allclose(X[["man_hoop", "man_ball", "ball_hoop"]].iloc[0], [3, 5, 4])


def test_typical_defender_learns_the_rule():
    m = TypicalDefender(velocity=False, max_iter=200).fit(_pairs())
    test = _pairs(500, seed=1)
    man, ball = test[["mx", "my"]].to_numpy(), test[["bx", "by"]].to_numpy()
    true = man + 0.3 * (HOOP - man) + 0.1 * (ball - man)
    err = np.hypot(*(m.predict(man, ball) - true).T)
    assert np.median(err) < 0.6


def test_prediction_is_mirror_symmetric_and_broadcasts_the_ball():
    m = TypicalDefender(velocity=False, max_iter=50).fit(_pairs(2000))
    man = np.array([[-30.0, 10.0], [-20.0, -5.0]])
    ball = np.array([-25.0, 4.0])
    p = m.predict(man, ball)
    q = m.predict(man * [1, -1], ball * [1, -1])
    np.testing.assert_allclose(p, q * [1, -1], atol=1e-9)
    assert p.shape == (2, 2)


def test_velocity_model_uses_the_drive():
    """Defenders sink towards the hoop when the ball moves at it; only velocity can tell."""
    rng = np.random.default_rng(3)
    p = _pairs(6000, seed=3)
    v = np.column_stack([rng.normal(0, 8, len(p)), rng.normal(0, 8, len(p))])
    ball = p[["bx", "by"]].to_numpy()
    to_hoop = (HOOP - ball) / np.linalg.norm(HOOP - ball, axis=1, keepdims=True)
    approach = (v * to_hoop).sum(axis=1)
    sink = 0.2 * np.clip(approach, 0, None)[:, None] * to_hoop
    p[["dx_def", "dy_def"]] += sink
    p["bvx"], p["bvy"] = v[:, 0], v[:, 1]
    fast, static = TypicalDefender(max_iter=200).fit(p), TypicalDefender(velocity=False).fit(p)
    man, b = np.array([[-25.0, 15.0]]), np.array([-20.0, 5.0])
    v_drive = 15 * (HOOP - b) / np.linalg.norm(HOOP - b)
    still = fast.predict(man, b, [0.0, 0.0])
    drive = fast.predict(man, b, v_drive)
    assert np.hypot(*(drive - HOOP).T)[0] < np.hypot(*(still - HOOP).T)[0] - 1.0
    with pytest.raises(ValueError):
        fast.predict(man, b)
    assert static.predict(man, b).shape == (1, 2)
