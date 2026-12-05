"""Unit tests for acb.value on synthetic inputs (no SkillCorner files needed)."""

import numpy as np
import pandas as pd
import pytest

from acb.value import (
    CORNER_THREE_Y,
    HOOP_X,
    THREE_RADIUS,
    ZONES,
    ContestModel,
    LeagueTables,
    ValueSurface,
    fouled_miss_rates,
    ft_points_per_attempt,
    is_three,
    zone_of,
)


def test_zone_of_landmarks():
    pts = {
        (HOOP_X + 1, 0): "restricted_area",
        (HOOP_X + 8, 3): "paint_non_ra",
        (HOOP_X + 18, 12): "mid_range",
        (HOOP_X + 1, CORNER_THREE_Y + 1): "corner_3",
        (HOOP_X + 1, -(CORNER_THREE_Y + 1)): "corner_3",
        (HOOP_X + THREE_RADIUS + 2, 0): "above_break_3",
        (HOOP_X + 36, 0): "far",
        (5, 0): "backcourt",
    }
    xy = np.array(list(pts))
    assert zone_of(xy[:, 0], xy[:, 1]).tolist() == list(pts.values())


def test_three_point_line():
    # just inside / outside the arc at the top, and the straight corner segment
    assert not is_three(HOOP_X + THREE_RADIUS - 0.1, 0)
    assert is_three(HOOP_X + THREE_RADIUS + 0.1, 0)
    assert not is_three(HOOP_X, CORNER_THREE_Y - 0.1)
    assert is_three(HOOP_X, CORNER_THREE_Y + 0.1)


def _league():
    zones = pd.DataFrame(
        {"attempts": 100.0, "fg": [0.65, 0.5, 0.4, 0.38, 0.35, 0.1, 0.05], "pps": 1.0},
        index=pd.Index(ZONES, name="zone"),
    )
    contest = pd.DataFrame(
        {
            "k": [2, 2, 3, 3],
            "contested": [True, False, True, False],
            "attempts": [700.0, 300.0, 700.0, 300.0],
            "fg": [0.45, 0.70, 0.33, 0.38],
        }
    ).set_index(["k", "contested"])
    return LeagueTables(zones, contest, ft_pct=0.75, fouled_miss_rate=0.1)


def test_value_surface_ordering_and_fouled_miss_deflation():
    league = _league()
    no_ft = pd.Series(dtype=float)
    zero = pd.Series(0.0, index=list(ZONES))
    zero_cls = pd.Series(0.0, index=league.contest.index)
    vs = ValueSurface.from_tables(league, no_ft, zero, zero_cls).table
    assert (vs["fg_open"] >= vs["fg_contested"]).all()
    assert vs.loc["restricted_area", "v_open"] > vs.loc["mid_range", "v_open"]
    # contest effect is larger for 2s than for 3s here, as in the league table
    gap = vs["fg_open"] - vs["fg_contested"]
    assert gap["restricted_area"] > gap["above_break_3"]
    # deflating by fouled misses lowers FG%
    fm = pd.Series(0.2, index=list(ZONES))
    vs2 = ValueSurface.from_tables(league, no_ft, fm, zero_cls).table
    assert (vs2["fg_open"] < vs["fg_open"]).all()


def test_expected_points_mixes_contest_states():
    league = _league()
    vs = ValueSurface.from_tables(
        league,
        pd.Series(dtype=float),
        pd.Series(0.0, index=list(ZONES)),
        pd.Series(0.0, index=league.contest.index),
    )
    x, y = np.array([HOOP_X + 1]), np.array([0.0])
    row = vs.table.loc["restricted_area"]
    assert vs.expected_points(x, y, 1.0)[0] == pytest.approx(row["v_contested"])
    assert vs.expected_points(x, y, 0.0)[0] == pytest.approx(row["v_open"])
    mid = vs.expected_points(x, y, 0.5)[0]
    assert mid == pytest.approx((row["v_contested"] + row["v_open"]) / 2)


def _shots():
    return pd.DataFrame(
        {
            "zone": ["restricted_area"] * 4 + ["above_break_3"] * 4,
            "three": [False] * 4 + [True] * 4,
            "contested": [True, True, False, False] * 2,
            "fouled": [True, False, True, False, False, False, False, False],
            "outcome": [False, True, True, False, False, True, False, True],
        }
    )


def test_ft_points_and_fouled_miss_rates():
    s = _shots()
    ft = ft_points_per_attempt(s, ft_pct=0.5)
    assert ft[(2, True)] == pytest.approx(0.5)  # one fouled miss: 2 FT * 0.5, over 2 shots
    assert ft[(2, False)] == pytest.approx(0.25)  # one and-one: 1 FT * 0.5, over 2 shots
    assert ft[(3, True)] == 0
    by_zone, by_class = fouled_miss_rates(s, league_rate=0.25)
    assert (by_zone * s["zone"].value_counts()).sum() / len(s) == pytest.approx(0.25)
    assert by_zone["above_break_3"] == 0 and by_class[(2, True)] > 0


def test_contest_model_decreases_with_distance():
    rng = np.random.default_rng(0)
    d = rng.uniform(0, 15, 2000)
    three = rng.random(2000) < 0.4
    p = 1 / (1 + np.exp(d - 5))
    df = pd.DataFrame(
        {"def_dist": d, "three": three, "closing_speed": 0.0, "contested": rng.random(2000) < p}
    )
    m = ContestModel(use_speed=False).fit(df)
    grid = pd.DataFrame({"def_dist": [1.0, 5.0, 12.0], "three": False, "closing_speed": 0.0})
    pred = m.predict(grid)
    assert pred[0] > pred[1] > pred[2]
