# %% [markdown]
# # Value surface and contest calibration (exploration)
# Run as a script or cell by cell (VS Code / Jupyter "percent" format).
# Builds the shot table for all 10 games, checks the zone classifier, the
# value table, and compares contest models with leave-one-game-out CV.

# %%
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from acb.config import data_dir
from acb.io import list_games
from acb.value import (
    REGION_TO_ZONE,
    ContestModel,
    ValueSurface,
    fouled_miss_rates,
    ft_points_per_attempt,
    league_shot_tables,
    shot_features,
)

pd.set_option("display.width", 160)
shots = pd.concat([shot_features(g) for g in list_games()], ignore_index=True)
print("shots", len(shots), "missing tracking", shots["closing_speed"].isna().sum())

# %% Zone classifier vs SkillCorner regions
exp = shots["region"].map(REGION_TO_ZONE)
agree = (exp == shots["zone"]).mean()
print(f"zone agreement with event regions: {agree:.3%}")
print(pd.crosstab(exp, shots["zone"]))

# %% Tracking distance vs event closestDefDist
d = (shots["def_dist_trk"] - shots["def_dist"]).abs()
print("def dist |trk - event| median/p95:", d.median().round(3), d.quantile(0.95).round(3))

# %% League tables and value surface
agg = pd.read_csv(data_dir() / "aggregates" / "acb_shotsaggregates_20252026.csv")
league = league_shot_tables(agg)
ft_pct = league.ft_pct
ft = ft_points_per_attempt(shots, ft_pct)
fm_zone, fm_class = fouled_miss_rates(shots, league.fouled_miss_rate)
vs = ValueSurface.from_tables(league, ft, fm_zone, fm_class)
print(league.zones.round(3), league.contest.round(3), f"FT% {ft_pct:.3f}", ft.round(3), sep="\n\n")
print(f"league fouled-miss rate {league.fouled_miss_rate:.3f}")
print(fm_zone.round(3), fm_class.round(3), sep="\n")
print(vs.table.round(3))

# %% Contest models: leave-one-game-out CV
cv = shots.dropna(subset=["closing_speed"])
models = {
    "distance only": ContestModel(use_speed=False),
    "distance + closing": ContestModel(use_speed=True),
}
pred = {k: np.zeros(len(cv)) for k in ["base rate", *models]}
for g in cv["game_id"].unique():
    tr, te = cv["game_id"] != g, cv["game_id"] == g
    pred["base rate"][te.to_numpy()] = cv.loc[tr, "contested"].mean()
    for name, m in models.items():
        pred[name][te.to_numpy()] = m.fit(cv[tr]).predict(cv[te])
y = cv["contested"].astype(int)
for name, p in pred.items():
    print(f"{name:20s} log loss {log_loss(y, p):.4f}  brier {brier_score_loss(y, p):.4f}")

# %% Calibration of expected value vs actual points (incl. FT), by zone
best = ContestModel().fit(cv)
cv = cv.assign(p_c=best.predict(cv))
t = vs.table.loc[cv["zone"]]
cv = cv.assign(
    ev=cv["p_c"] * t["v_contested"].to_numpy() + (1 - cv["p_c"]) * t["v_open"].to_numpy()
)
cv = cv.assign(
    actual=cv["pts"]
    + np.where(cv["fouled"], np.where(cv["outcome"], 1, np.where(cv["three"], 3, 2)), 0) * ft_pct
)
print(cv.groupby("zone")[["ev", "actual"]].agg(["mean", "size"]).round(3))
print("overall ev / actual:", cv["ev"].mean().round(3), cv["actual"].mean().round(3))
