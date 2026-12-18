"""Viewer export and JavaScript objective parity (synthetic scene, no SkillCorner files).

The parity test runs the JavaScript port in V8 when ``py_mini_racer`` is
importable (``pip install mini-racer``); it is not a project dependency, so the
test is skipped otherwise. The page itself repeats the check on real moments.
"""

import json

import numpy as np
import pandas as pd
import pytest

from acb.optimise import BestOptionObjective, Scene
from acb.value import ZONES, ContestModel, ValueSurface
from acb.viewer import VIEWER_DIR, build_html, objective_params, prepared


@pytest.fixture(scope="module")
def objective():
    v = {"restricted_area": (1.25, 1.60), "paint_non_ra": (0.90, 1.30), "mid_range": (0.80, 1.20),
         "corner_3": (1.10, 1.25), "above_break_3": (1.00, 1.15), "far": (0.40, 0.40),
         "backcourt": (0.15, 0.15)}  # fmt: skip
    table = pd.DataFrame(
        {
            "pts": [3 if "3" in z or z in ("far", "backcourt") else 2 for z in ZONES],
            "v_contested": [v[z][0] for z in ZONES],
            "v_open": [v[z][1] for z in ZONES],
        },
        index=pd.Index(ZONES, name="zone"),
    )
    rng = np.random.default_rng(0)
    d = rng.uniform(0, 15, 2000)
    three = rng.random(2000) < 0.4
    p = 1 / (1 + np.exp(-(3.0 - 0.6 * d + 1.5 * three)))
    shots = pd.DataFrame({"def_dist": d, "three": three, "contested": rng.random(2000) < p})
    return BestOptionObjective(ValueSurface(table), ContestModel().fit(shots))


def _scene():
    attackers = np.array(
        [[-25.0, 5.0], [-40.0, 22.5], [-40.0, -22.5], [-22.0, -18.0], [-15.0, 10.0]]
    )
    defenders = np.array([[-23.0, 5.0], [-30.0, 2.0], [-37.0, -19.0], [-24.0, -14.0], [-18.0, 9.0]])
    return Scene(attackers, defenders, ball=0, fixed=np.array([True, False, False, False, False]),
                 driver_speed=14.0, attacker_ids=(1, 2, 3, 4, 5),
                 defender_ids=(11, 12, 13, 14, 15))  # fmt: skip


def test_prepared_is_json(objective):
    prep = prepared(objective, _scene())
    back = json.loads(json.dumps(prep))
    assert back["n_options"] == 5 and len(back["targets"]) == 5
    assert back["lane_def"] == [False, True, True, True, True]
    params = json.loads(json.dumps(objective_params(objective)))
    assert params["drive_stop"] == objective.drive_stop and "court" in params


def test_build_html_fills_placeholders(tmp_path, objective):
    out = build_html([{"id": "drive-x"}], objective_params(objective), tmp_path / "v.html")
    html = out.read_text(encoding="utf-8")
    assert "/*DATA_JSON*/" not in html and "/*OBJECTIVE_JS*/" not in html
    assert "drive-x" in html and "function evaluateObjective" in html


def test_javascript_objective_matches_python(objective):
    mr = pytest.importorskip("py_mini_racer")
    ctx = mr.MiniRacer()
    ctx.eval((VIEWER_DIR / "objective.js").read_text(encoding="utf-8"))
    s = _scene()
    prep = json.dumps(prepared(objective, s))
    params = json.dumps(objective_params(objective))
    f = objective.bind(s)
    rng = np.random.default_rng(1)
    for _ in range(25):
        d = s.defenders + np.r_[[[0, 0]], rng.normal(0, 5, (4, 2))]
        js = json.loads(
            ctx.eval(
                f"JSON.stringify(evaluateObjective({prep}, {params}, {json.dumps(d.tolist())}))"
            )
        )
        assert abs(js["value"] - f(d)) < 1e-5
        py = objective.options(s, d)
        np.testing.assert_allclose(js["options"], py["value"], atol=1e-5)
        np.testing.assert_allclose(js["weight"], py["weight"], atol=1e-5)
