# Ghost Help: where ACB help defenders should have been

> SkillCorner Analytics Cup, basketball track (Liga Endesa ACB 2025/26) · **Video:** [Watch on YouTube](https://www.youtube.com/watch?v=YGJb46nzOWM) · **Interactive viewer:** see [Build on it](#build-on-it)

## Why this question

Once a drive or pick beats the first defender, the other four decide what the offence gets. Help rules such as "a foot in the paint on the weak side" grew up with NBA and NCAA shot values. ACB is different: a *contested* rim attempt is worth 1.25 points, more than an *open* corner three (1.22), and a contest barely changes a three's value. So: **when a drive or pick creates an advantage, where should ACB defenders have been, and how many points does a shot-value model say their positioning cost?**

## Data

Only SkillCorner's ACB 2025/26 open data: tracking and events for 10 games (25 fps), plus season aggregates for league shot values. That gives 659 drive moments and 1,474 pick moments, each 0.5 s after the drive starts or the screen is set.

## Method

1. **Value the offence's options.** A shot-value surface (zone × contested, with free throws) plus contest and closeout models fitted on tracking. The offence's value is a soft maximum over a rim attack and each teammate's catch-and-shoot. A defender in the driving lane cuts the rim option; that term was calibrated once on chance points, then fixed.
2. **Ghost defenders.** Simulated annealing moves the four off-ball defenders, each at most 10.8 ft (about 0.5 s of sprinting; the on-ball defender is held), to minimise that value. **Gap** = value against real positions − value against ghosts. Leave-one-out re-optimisation gives each defender's share.
3. **Checks the optimiser never sees:**
   - four coaching rules;
   - when-to-help curves;
   - a **typical ACB defender**: gradient boosting on 375,785 matchup frames, held out by game, median error 2.97 ft. It splits the gap into *habit* (real − typical) and *scheme* (typical − ghost).

CIs are 95%, from game-clustered bootstraps.

## Results

**The model says positioning cost 0.116 points per drive (0.113–0.119) and 0.101 per pick.** About two-thirds of that comes from the driving-lane assumption: with it switched off, the drive gap is 0.037. Ghosts move a median of 8.7 ft, and the biggest mover accounts for about half of a moment's gap.

![One drive: real defenders (blue) and ghosts (orange)](docs/figures/ghost_drive.png)

**Ghosts guard ACB's best shots and give up "pack the paint".** On drives, real → ghost:
- rim protected: 76% → 93%;
- strong-corner shooter covered: 74% → 85%;
- weak-side help: 51% → 34%;
- goal side: 92% → 74%.

Picks show the same pattern, more strongly (weak-side help 46% → 20%).

**When to help.** If the weak-side man is behind the arc, the ghost stays home until the driver is inside about 15 ft. At 25 ft, 41% of real defenders are already helping, against 18% of ghosts. If he is inside the arc, the ghost sinks from 26 ft, while real defenders sink from 31 ft.

![When to help: weak-side defenders, real vs ghost](docs/figures/help_rule.png)

**This is the league's scheme, not bad defenders.** Real defenders stand where the typical ACB defender stands: habit −0.005 points per drive (−0.008 to −0.002) against scheme 0.121. Team habits span only −0.015 to +0.004.

**Pick coverages change who should move, not how much.** The gap is 0.099–0.105 across over, under, switch, show and soft. The screener's defender is the biggest mover in 84% (soft) to 94% (switch) of pick moments, with a mean share of 0.05 against 0.018 for the low man.

**Robustness.**
- With every player's tracking error under 2 ft (82% of drives), the gap is 0.115 and rule rates move by about 1 point at most.
- Two other random seeds give the same gap (0.116); per-moment gaps correlate at 0.997 or more and rule rates move by under 2 points.
- Raw per-player shares mostly reflect role, since bigs guard screeners. Within role, 20 of 142 defenders differ from average, against about 7 expected by chance, so we don't rank players.

## What it means

For ACB coaches, the model's advice is:
- Guarding a weak-side shooter, stay home until the driver is inside about 15 ft.
- Guarding a non-shooter, sink from about 26 ft.
- On picks, the screener's defender matters most.

For analysts, a learned norm plus an optimiser separates "out of position" from "the whole league defends this way"; here it is the latter.

## Limitations

- **The gap is a model counterfactual, not a validated cost.** With 10 games, the per-chance link to outcomes is underpowered: over drives and picks, corr with xPts is −0.02 (−0.09 to 0.05). Instead, the components are validated: value surface, contest model, closeout model, and a help detector (lift 1.68 on kick-out receivers).
- **The weak-side result rests on the driving-lane assumption.** It disappears with that term off.
- **"Shooter" means a man behind the arc.** No 3P% is used, since only SkillCorner data is allowed.
- **The typical defender is per player,** so it cannot express coordinated rotations.
- **The ghosts ignore** passing lanes, fouls, rebounding and the offence's reaction.

## Build on it

Objective, constraint and search are swappable classes (`src/acb/optimise.py`), so other leagues' shot values or a learned value model drop in. Also included:
- a court animator with plug-in overlays;
- a coaching-rule checker;
- the typical-defender baseline;
- a what-if viewer (drag a defender, watch the value update): `run_all.py` writes `outputs/viewer/index.html`, one file for any browser.

Tests run without the data.

## Reproduce

Requires Python 3.11+.

```bash
git clone https://github.com/Spyro1322/acb-analytics-cup.git
cd acb-analytics-cup
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/get_data.py       # SkillCorner data into ./data (~400 MB, pinned commit)
pytest                           # unit tests, no data needed
python scripts/run_all.py --jobs 8   # every result and both figures (several hours)
```

`run_all.py --list` shows the steps; finished ones are skipped. `ACB_DATA_DIR` moves the data.

## License

MIT ([LICENSE.md](LICENSE.md)). Data © SkillCorner ([opendata-basketball](https://github.com/SkillCorner/opendata-basketball), MIT), not included here. Libraries are pinned in `requirements.txt`; no third-party code is copied.
