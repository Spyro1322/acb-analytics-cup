"""Calibration helper tests on synthetic data."""

import numpy as np
import pandas as pd

from acb.calibrate import closing_predict, logo_linear_errors, one_se_choice


def test_closing_predict_shrinks_towards_floor():
    d = np.array([1.0, 10.0, 10.0])
    t = np.array([1.0, 0.0, 5.0])
    out = closing_predict(np.array([2.0, 0.5]), d, t)
    assert out[0] == 1.0  # already inside the floor: unchanged
    assert out[1] == 10.0  # no time: unchanged
    assert 2.0 < out[2] < 2.01  # long time: at the floor


def test_logo_linear_errors_hold_out_each_group():
    rng = np.random.default_rng(0)
    v = rng.normal(size=200)
    groups = np.repeat(np.arange(4), 50)
    y = 2 * v + 1
    np.testing.assert_allclose(logo_linear_errors(v, y, groups), 0, atol=1e-18)
    noisy = logo_linear_errors(v, y + rng.normal(size=200), groups)
    assert (noisy > 0).all()


def test_one_se_choice_prefers_most_local_within_tolerance():
    table = pd.DataFrame(
        {
            "stop": [0.3, 0.45, 0.3, 0.9],
            "sigma": [14.0, 4.8, 2.5, 4.8],
            "diff": [0.0, 0.003, 0.02, 0.001],
            "se": [0.0, 0.004, 0.004, 0.004],
        }
    )
    pick = one_se_choice(table, ["sigma", "stop"])
    assert (pick["stop"], pick["sigma"]) == (0.45, 4.8)
