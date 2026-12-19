# Ghost Help: numbers for the README and the video

Every number here comes from `outputs/` (regenerate with `python scripts/run_all.py`) or from `docs/decisions.md`. CIs are 95%, game-clustered bootstrap unless noted. Values are in points: the shot-value model's value of the offence's best option at that moment.

## Data and scope

- 10 tracked ACB 2025/26 games (25 fps); league shot tables from the season aggregates.
- 659 drive moments and 1,474 pick moments (0.5 s after the drive starts or the screen is set); 1,229 chances in total.

## Method in one line per piece

1. **Value surface:** expected points by FIBA zone × contested, with free throws. In ACB a contested rim attempt (1.25) is worth more than an open corner three (1.22); a contest barely changes 3-point value.
2. **Contest and closing model:** distance → contest probability, plus how fast a defender closes out (2s: floor 2.0 ft, τ 0.59 s; 3s: floor 2.5 ft, τ 0.88 s).
3. **Drive-lane term:** a defender in the driver's lane stops the rim option (stop 0.45, σ 4.8 ft), calibrated on chance points and then held fixed.
4. **Objective:** a soft maximum over the offence's options (rim + every catch-and-shoot).
5. **Ghosts:** simulated annealing moves the four off-ball defenders (≤ 10.8 ft each, ~0.5 s of running; the on-ball defender is held) to minimise that value. Gap = value against real positions − value against ghosts.
6. **Attribution:** re-optimise with one defender held, which gives that defender's share.
7. **Outside checks the optimiser never sees:** coaching rules, a when-to-help curve, and a learned "typical ACB defender".

## Results

**Gap (model-implied cost of positioning), drives:**
- Mean gap 0.116 pts (0.113–0.119), median 0.110. Value 0.98 against the real defence, 0.87 against the ghosts.
- Sensitivity: drive-lane term off (`stop0`) 0.037; `wide` 0.107. About two-thirds of the gap comes from the drive-lane term. Team rankings agree between default and wide (rank correlation 0.85, 17 teams).
- Picks: 0.101 (0.099–0.104).

**Ghosts move:**
- A median of 8.7 ft; 37% hit the 10.8 ft cap. About 3.8 of 4 off-ball defenders move more than 3 ft.
- The biggest single mover accounts for about half of the gap (median 0.48).

**Coaching rules (real → ghost, difference with CI):**

| Rule | Drives (659) | Picks (1,474) |
|---|---|---|
| Rim protected | 76% → 93% (+17, +13 to +21) | 85% → 98% (+13, +11 to +15) |
| Strong-corner stay | 74% → 85% (+11, +4 to +20) | 74% → 91% (+17, +11 to +24) |
| Weak-side help (foot in the paint) | 51% → 34% (−17, −21 to −13) | 46% → 20% (−27, −30 to −23) |
| Goal side | 92% → 74% (−18, −20 to −17) | 92% → 69% (−23, −24 to −21) |

Reading: the ghosts guard the two most valuable ACB shots (rim, corner three) more, and give up "pack the paint".

**When to help (drives, weak-side defender, figure 2):**
- Man is a shooter (behind the arc): the ghost stays home until the driver is inside ~15 ft (crossover 14.4 ft, 11.7–16.4). At 25 ft, 41% of real defenders are already in help vs 18% of ghosts.
- Man inside the arc: the ghost sinks from 26.1 ft (24.2–28.1); real defenders sink from 30.9 ft (29.0–34.5). Paired difference −4.8 ft (−7.9 to −3.6).
- The result holds for `wide` and vanishes with `stop0`.

**Habit vs scheme (typical-defender baseline):**
- A boosted model of where an ACB defender usually stands, given his man and the ball, trained on 375,785 matchup frames and held out by game: median error 2.97 ft (vs 7.11 for "on his man").
- Drives: gap 0.116 = habit −0.005 (−0.008 to −0.002) + scheme 0.121.
- Picks: gap 0.101 = habit −0.006 (−0.009 to −0.004) + scheme 0.107.
- So real defenders stand where ACB defenders normally stand. The gap is league norm vs model, not good vs bad teams: team habits range from −0.015 to +0.004 across drives and picks.

**Pick coverages** (`outputs/ghost/picks/coverage*.csv`):
- The gap barely depends on the coverage label: 0.099–0.105 across over 975, under 269, switch 213, show 595 and soft 643 (ice 13; blitz too rare).
- What changes is who should move. The pick's second defender (the screener's defender, or the ball handler's original defender after a switch) is the biggest mover in 84% (soft) to 94% (switch) of moments. Mean share 0.05 vs 0.018 for the low man and 0.026 for other help.
- The guess "the fix is always the low man" is not supported.

**Tracking quality** (`quality.csv`): with every player's predError ≤ 2 ft (538 of 659 drives, 1,252 of 1,474 picks):
- drive gap 0.115 (vs 0.116), pick gap 0.100 (vs 0.101), habit and scheme unchanged;
- rule rates move by at most about 1 point.

**Players** (`outputs/ghost/players.csv`, drives + picks, ≥ 30 off-ball moments, 142 players):
- Raw shares rank roles: bigs, who guard screeners, sit at 0.044 vs 0.028 for help defenders.
- Within role and moment kind, 20 of 142 players' CIs exclude zero, against about 7 expected by chance.
- Weak evidence for individual differences; don't rank players.

**Seeds** (`outputs/ghost/seeds.csv`, drive batch re-run with optimiser seeds 1 and 2 vs seed 0):
- gap 0.116 (0.113–0.119) for all three;
- per-moment gap correlation with seed 0: 0.997 and 0.998;
- ghosts move a median of 0.01 ft between seeds, but only about 81% land within 3 ft (the objective is flat in places);
- ghost rule rates move by under 2 points (largest: strong-corner stay 85.1% → 83.5%).

## Limits (say these out loud)

- **The gap is not outcome-validated.** Per chance over drives and picks (fixed parameters, `outputs/ghost/validation/`), corr(gap, xPts) is −0.02 (−0.09 to 0.05) and corr(gap, points) −0.01 (−0.05 to 0.04); the actual value does track xPts (0.10, 0.04 to 0.14). Drives alone gave 0.00 (−0.10 to 0.09). With 10 games that test is underpowered: about 1,000 independent chances are needed for 80% power. Cross-fitted parameters were unstable once picks were added. The pieces are validated separately: value surface, contest model, closing model, and the help detector (lift 1.68 on kick-out receivers).
- **The weak-side result depends on an assumption:** it comes from the drive-lane term plus ACB shot values, and with the term off it disappears.
- **"Shooter" means a man behind the arc.** No 3P% is used, since only SkillCorner data is allowed.
- **The typical defender is per player and averaged,** so it cannot express coordinated rotations (typical rim protection 68% vs real 76% on drives).
- **The ghosts ignore** passing lanes, fouls, offensive rebounding, and the offence reacting to the new positions.

## Open-source potential

- Pluggable `Objective` / `Constraint` / `Algorithm` classes: swap in another value model or league.
- Animator overlays, a coaching-rule checker, a typical-defender baseline, and one command to reproduce everything (`scripts/run_all.py`).
- Unit tests run without the data.
