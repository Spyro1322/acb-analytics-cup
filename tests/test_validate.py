"""Validation helper tests on synthetic data."""

import numpy as np
import pandas as pd

from acb.validate import cluster_bootstrap, ols


def test_ols_recovers_coefficients():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    df["y"] = 1.0 + 2.0 * df["a"] - 0.5 * df["b"]
    np.testing.assert_allclose(ols(df, "y", ["a", "b"]), [1.0, 2.0, -0.5], atol=1e-10)


def test_cluster_bootstrap_resamples_whole_groups():
    df = pd.DataFrame({"game_id": np.repeat([1, 2, 3], 4), "v": np.repeat([0.0, 1.0, 2.0], 4)})
    # Every resample is made of whole groups, so the size is always a multiple of 4
    # and the group means are always one of the original values.
    sizes = cluster_bootstrap(df, len, n=50)
    assert set(sizes) == {12}
    means = cluster_bootstrap(
        df, lambda d: d.groupby("game_id")["v"].mean().isin([0, 1, 2]).all(), n=50
    )
    assert means.all()
