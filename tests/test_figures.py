"""README figure functions render from synthetic inputs (no SkillCorner files needed)."""

import numpy as np
import pandas as pd

from acb.figures import ghost_moment, help_curves
from acb.optimise import Scene


def test_ghost_moment_writes_png(tmp_path):
    att = np.array([[-20.0, 5], [-25, 20], [-38, -22], [-30, -10], [-35, 15]])
    dfn = att + np.array([-3.0, 0])
    ghost = dfn.copy()
    ghost[1:3] += [[-5, -6], [4, 3]]
    scene = Scene(att, dfn, ball=0, fixed=np.array([True, False, False, False, False]),
                  defender_ids=(1, 2, 3, 4, 5))  # fmt: skip
    out = tmp_path / "ghost.png"
    ghost_moment(scene, ghost, {2: 0.04, 3: 0.0}, out, "title", "subtitle")
    assert out.stat().st_size > 10_000


def test_help_curves_writes_png(tmp_path):
    grid = np.arange(12.0, 36.01, 1.0)
    rows = []
    for shooter in (True, False):
        for side in ("actual", "ghost"):
            p = 1 / (1 + np.exp(0.2 * (grid - (20 if side == "ghost" else 28))))
            rows.append(pd.DataFrame({"shooter": shooter, "side": side, "handler_dist": grid,
                                      "p": p, "p_low": p - 0.05, "p_high": p + 0.05}))  # fmt: skip
    curves = pd.concat(rows, ignore_index=True)
    out = tmp_path / "help.png"
    help_curves({"a": curves, "b": curves}, ["a", "b"], out)
    assert out.stat().st_size > 10_000
