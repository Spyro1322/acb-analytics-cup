"""Breakdown helpers on synthetic batch outputs (no SkillCorner files needed)."""

import numpy as np
import pandas as pd

from acb.breakdown import (
    coverage_table,
    defender_roles,
    player_shares,
    quality_check,
    role_excess,
    role_table,
    seed_comparison,
)
from acb.value import HOOP_X


def _defenders(event="pick-1-1-0", on_ball=1):
    # def 1..5; def 3 nearest the hoop
    xy = [(-20, 5), (-25, 10), (HOOP_X + 3, 0), (-30, -15), (-28, 18)]
    return pd.DataFrame(
        {
            "event_id": event,
            "game_id": 1,
            "chance_id": 1,
            "def_id": [1, 2, 3, 4, 5],
            "on_ball": [d == on_ball for d in range(1, 6)],
            "x": [p[0] for p in xy],
            "y": [p[1] for p in xy],
            "moved_ft": 5.0,
            "share": [np.nan, 0.05, 0.01, 0.02, 0.03],
        }
    )


def test_roles_second_low_man_and_help():
    d = _defenders()
    labels = pd.DataFrame(
        {"screenerDefId": [2], "ballhandlerDefId": [1]}, index=pd.Index(["pick-1-1-0"])
    )
    role = defender_roles(d, labels)
    assert list(role) == ["on_ball", "second", "low_man", "help", "help"]
    assert list(defender_roles(d)) == ["on_ball", "help", "low_man", "help", "help"]


def test_roles_after_switch_use_original_ball_defender():
    d = _defenders(on_ball=2)  # screener's defender switched onto the handler
    labels = pd.DataFrame(
        {"screenerDefId": [2], "ballhandlerDefId": [1]}, index=pd.Index(["pick-1-1-0"])
    )
    role = defender_roles(d, labels)
    assert role.iloc[0] == "second" and role.iloc[1] == "on_ball"


def test_role_table_and_excess():
    d = _defenders()
    labels = pd.DataFrame(
        {"screenerDefId": [2], "ballhandlerDefId": [1]}, index=pd.Index(["pick-1-1-0"])
    )
    d["role"] = defender_roles(d, labels)
    d["cov"] = "over"
    t = role_table(d, "cov").set_index("role")
    assert t.loc["second", "top_mover"] == 1.0
    ex = role_excess(d, pd.Series("pick", index=d.index))
    assert np.isclose(ex[d["role"] == "help"].sum(), 0.0)
    assert np.isclose(ex[d["role"] == "second"].iloc[0], 0.0)


def test_player_shares_flags_and_names():
    rows = []
    for c in range(40):
        for pid, s in ((10, 0.08), (11, 0.02)):
            rows.append({"game_id": 1, "chance_id": c, "def_id": pid, "on_ball": False,
                         "share": s + 0.001 * (c % 3), "moved_ft": 5.0})  # fmt: skip
    d = pd.DataFrame(rows)
    d["excess"] = d["share"] - d["share"].mean()
    names = pd.DataFrame({"def_id": [10, 11], "name": ["A", "B"], "team": ["X", "Y"]})
    out = player_shares(d, names, min_n=30, n_boot=200)
    assert list(out["name"]) == ["A", "B"]
    assert out["differs"].all()
    assert (out["excess_low"] <= out["excess"]).all() and (
        out["excess"] <= out["excess_high"]
    ).all()


def test_coverage_and_quality_tables():
    rng = np.random.default_rng(0)
    m = pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(60)],
            "game_id": np.repeat([1, 2, 3], 20),
            "cov": ["over"] * 50 + ["blitz"] * 10,
            "gap": rng.normal(0.1, 0.02, 60),
            "value_actual": 1.0,
            "value_ghost": 0.9,
            "max_pred_error": np.linspace(0.5, 4.0, 60),
        }
    )
    cov = coverage_table(m, "cov", min_n=20, n_boot=100)
    assert list(cov["coverage"]) == ["over"]
    q = quality_check(m, thresholds=(None, 3.0), n_boot=100)
    assert list(q["moments"]) == [60, int((m["max_pred_error"] <= 3.0).sum())]


def test_seed_comparison_identical_runs():
    d = _defenders("drive-1-1-0")
    d["x_ghost"], d["y_ghost"] = d["x"] + 1.0, d["y"]
    m = pd.DataFrame({"event_id": ["drive-1-1-0", "drive-1-1-1"], "game_id": [1, 2],
                      "gap": [0.10, 0.12]})  # fmt: skip
    d2 = pd.concat([d, d.assign(event_id="drive-1-1-1")], ignore_index=True)
    shifted = d2.assign(x_ghost=d2["x_ghost"] + 2.0)
    out = seed_comparison(
        {"base": (m, d2, None), "s1": (m.assign(gap=m["gap"] + 0.01), shifted, None)},
        "base",
        n_boot=50,
    ).set_index("tag")
    assert out.loc["base", "ghost_shift_median_ft"] == 0.0
    assert np.isclose(out.loc["s1", "ghost_shift_median_ft"], 2.0)
    assert np.isclose(out.loc["s1", "gap_corr_with_base"], 1.0)
