"""Help detector tests on a synthetic drive (no SkillCorner files needed)."""

import numpy as np
import pandas as pd

from acb.help import HelpRule, _longest_run, _segment_distance, assignments_at, drive_help

N = 30  # frames


def _scene():
    """Driver 1 attacks the rim; defender 11 helps into the lane; 12-14 stay home."""
    f = np.arange(N)
    track = {
        # attackers (home)
        1: (np.linspace(-15, -36, N), np.zeros(N)),  # driver
        2: (np.full(N, -30.0), np.full(N, 20.0)),  # wing, guarded by the helper
        3: (np.full(N, -40.0), np.full(N, -22.0)),  # corner
        4: (np.full(N, -15.0), np.full(N, 15.0)),
        5: (np.full(N, -15.0), np.full(N, -15.0)),
        # defenders (away)
        10: (np.linspace(-13, -34, N), np.zeros(N)),  # on-ball, trails the driver
        11: (np.linspace(-30, -33, N), np.linspace(18, 2, N)),  # leaves 2, steps into lane
        12: (np.full(N, -39.0), np.full(N, -20.0)),
        13: (np.full(N, -17.0), np.full(N, 14.0)),
        14: (np.full(N, -17.0), np.full(N, -14.0)),
    }
    rows = []
    for pid, (x, y) in track.items():
        team = "home" if pid < 10 else "away"
        rows += [
            {"frame": int(i), "team": team, "raw_player_id": pid, "x": x[i], "y": y[i]} for i in f
        ]
    tracking = pd.DataFrame(rows)
    matchups = pd.DataFrame(
        {
            "startFrame": 0,
            "endFrame": N,
            "defPlayerId": [10, 11, 12, 13, 14],
            "offPlayerId": [1, 2, 3, 4, 5],
        }
    )
    drive = pd.Series({"id": "d1", "startFrame": 0, "endFrame": N - 1, "ballhandlerId": 1})
    return drive, tracking, matchups


def test_helper_is_detected_and_others_are_not():
    drive, tracking, matchups = _scene()
    out = drive_help(drive, tracking, matchups, sign=1).set_index("def_id")
    assert 10 not in out.index  # on-ball defender is excluded
    assert out.loc[11, "helped"]
    assert not out.loc[[12, 13, 14], "helped"].any()
    assert out.loc[11, "max_leave_ft"] > 10
    assert out.loc[11, "assigned_id"] == 2


def test_sign_rotates_into_attack_frame():
    # Mirror the whole scene (as tracking would be when the offense attacks +x);
    # with sign=-1 the result must be identical.
    drive, tracking, matchups = _scene()
    mirrored = tracking.assign(x=-tracking["x"], y=-tracking["y"])
    a = drive_help(drive, tracking, matchups, sign=1)
    b = drive_help(drive, mirrored, matchups, sign=-1)
    pd.testing.assert_frame_equal(a, b)


def test_stricter_rule_drops_brief_help():
    drive, tracking, matchups = _scene()
    strict = HelpRule(min_frames=N + 1)
    assert not drive_help(drive, tracking, matchups, 1, strict)["helped"].any()
    leave = HelpRule(min_leave_ft=100)
    assert not drive_help(drive, tracking, matchups, 1, leave)["helped"].any()


def test_incomplete_matchups_give_empty_result():
    drive, tracking, matchups = _scene()
    assert drive_help(drive, tracking, matchups.iloc[:4], sign=1).empty


def test_helpers():
    assert _longest_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)) == (3, 4)
    assert _longest_run(np.zeros(3, bool))[0] == 0
    p = np.array([[0.0, 5.0], [10.0, 3.0]])
    a = np.array([[0.0, 0.0], [0.0, 0.0]])
    b = np.array([[10.0, 0.0], [5.0, 0.0]])
    np.testing.assert_allclose(_segment_distance(p, a, b), [5.0, np.hypot(5, 3)])
    m = pd.DataFrame(
        {"startFrame": [0, 10], "endFrame": [20, 20], "defPlayerId": [7, 7], "offPlayerId": [1, 2]}
    )
    assert assignments_at(m, 5) == {7: 1}
    assert assignments_at(m, 15) == {7: 2}  # latest interval wins
