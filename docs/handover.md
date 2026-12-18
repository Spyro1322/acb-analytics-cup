# Handover: project context so far

Summary of the planning done in claude.ai (Nov–Dec 2026) so any new session starts with the full picture. Decisions are also in `docs/decisions.md`.

## The idea: Ghost Help

**Question:** when a drive or pick creates an advantage, where should the defenders have been, and how many points does a shot-value model say their positioning cost? (Reframed 6 Dec: the points gap is model-implied, not outcome-validated; drives are the headline, picks an extension. See `docs/decisions.md`.)

1. **Value surface** V(zone, contest): expected points per shot by court zone and contest level. Aggregates give zone and contest *separately* (no cross), so build V from zone points-per-shot plus a contest adjustment, or fit on the 1,459 event shots (`distance`, `closestDefDist`, `contestLevel`, `shotQuality`).
2. **Objective** for a frame: expected value of the offense's best option (soft-max over the 5 attackers of V, weighted by a simple pass-reachability term), plus a rim-protection term.
3. **Constraints:** each defender moves at most (observed max smoothed speed × reaction window, ~0.4–0.6 s); on-ball defender fixed; no overlaps.
4. **Optimise** with simulated annealing (`scipy.optimize.dual_annealing`), plus one baseline (random search or CMA-ES style).
5. **Defensive Positioning Gap** = objective(actual) − objective(optimal); per-defender attribution by leave-one-out re-optimisation.
6. **Validation:** does the gap predict actual chance points / shot quality across the 10 games (game-clustered bootstrap)? Do optimal moves match coaching heuristics (tag the roller, sink from strong-side corner)? Show sensitivity to 2–3 objective variants.

**Components:**
- **Loader:** tidy tracking frames, alias merge, Savitzky-Golay smoothing, quality gate on `predError` > ~3 ft.
- **Help detector** (from the matchup idea): rule-based "defender leaves assignment to help" on top of SkillCorner `matchups`.
- **Animator:** `animate(game_id, start_frame, end_frame, overlays=[...])` with plug-in overlays (ghost defenders, help lines). Generate clips from code; don't commit large videos.

**Package angle:** Objective / Constraint / Algorithm classes, mirroring the DataballPy module from Amar Shah's Cup 1.0 winner, so the winner's grant could become a package or a PR. Present the objective as a swappable modelling choice, not ground truth.

## Why this idea (competitive landscape, Nov 2026)

- Cup 1.0 (football) winner: Amar Shah, simulated annealing for positional optimisation, needing no training data, later a DataballPy module. Two of four research finalists used optimisation / counterfactual framing.
- Already done publicly on this ACB data, so avoid as a headline: shot quality / xFG (and several repos show 10 games can't resolve small effects), space conceded per pick coverage ("Price of a Coverage"), EPV / action value, shot-vs-pass decision value, closeout speed and outcome, physical load, rebounding, dashboards.
- Not found: counterfactual defensive positioning in basketball; probabilistic help-state models validated against SkillCorner matchups.

## Data facts (checked against the data repo)

- 10 games: chances 2,055 · shots 1,459 · picks 1,520 · drives 660 · closeouts 601 · matchups 14,416 rows.
- Tracking (game 114243): ~52% of frames live; every live frame has 10 players + ball; 82.6% positions detected; `predError` mean 1.56 ft, p90 3.06 ft, 10.3% > 3 ft. Per-player `speed` (ft/s) is provided.
- Every drive start and pick frame has full 10-player tracking.
- `matchups` gives hard defender→attacker intervals covering ~99% of frontcourt frames, median 4.2 s; assignments change in 56% of chances. No probabilities, no help states.
- Validation signal: picks labelled `switch` show a new defender on the handler 2 s later 69% of the time vs 3% for non-switch picks.
- `contestLevel` is not a clean function of `closestDefDist` (light median 4.1 ft vs average 4.5 ft), so model contest probabilistically.
- No labelled help defender on drives: derive it from tracking + matchups.
- Pick coverages: bhrDefType over 1004, under 280, switch 218, ice 14, blitz 4. Avoid anything needing ice/blitz samples.
- Coordinates in feet, origin at centre court; offensive hoop at negative x for the event's offense. Events' `frame` = tracking `frameIdx`.
- Gotchas: compute team scores from `shots` + `free_throws`; `passes.toReceiverId` is the intercepting defender; `closeouts.touchWallClock` is a string; merge `player_id_aliases.csv`.

## Build plan (13 days from 5 Dec)

| Days | Work |
|---|---|
| 5–6 Dec | Loader + quality gate; basic animator tested on game 114243 |
| 7–8 Dec | Value surface + distance→contest calibration; unit tests |
| 9–10 Dec | Help detector on matchups + drives |
| 10–12 Dec | Objective / Constraint / Algorithm classes; optimiser; sanity checks on hand-picked possessions |
| 12–13 Dec | Batch run over all drive/pick frames; gap per defender/team; validation; objective sensitivity |
| 14 Dec | Ghost overlays, 3–4 clips, the 2 README figures (annotated ghost frame + leaderboard or validation plot) |
| 15 Dec | Clean-environment run, `scripts/run_all.py`, README draft (my words, ≤1000 words) |
| 16 Dec | Script and record the ≤3-min video |
| 17 Dec | Submit (a day early) |

## Status at the end of 5 Dec

Done and pushed (about 4 days ahead of the plan above). Details, findings and limitations live in the notebooks; decisions in `docs/decisions.md`.

| Component | Code | Notebook | Key result |
|---|---|---|---|
| Loader, quality gate, smoothing | `acb.io`, `acb.tracking` | `01_tracking_loader` | 77,023 live frames/game with 10 players; flag `predError` > 3 ft, don't drop |
| Coordinate flip | `acb.tracking.possession_signs`, `to_attack_frame` | `01_tracking_loader` | 2,089 of 2,092 drive/shot locations match events |
| Animator | `acb.animate`, `scripts/animate_clip.py` | `01_tracking_loader` | plug-in overlays, GIF output |
| Value surface + contest model | `acb.value` | `02_value_surface` | predicted 1.12 vs actual 1.10 points per shot |
| Help detector | `acb.help` | `03_help_detector` | kick-outs go to a helper's man at 1.68× chance (95% CI 1.50–1.89) |

Known weaknesses to carry forward: mid-range value over-predicted (0.97 vs 0.84); the zone + contest combination is an assumption (sensitivity needed); the help detector over-detects with 3+ helpers; 3 drives have a suspect `leftHoop`.

## Optimiser (defaults approved 6 Dec; built, see `acb.optimise` and notebook 04)

1. **Moment:** 0.5 s into each drive (652 drives with full matchups); picks (screen frame + 0.5 s) second.
2. **Objective:** expected value of the offense's best option, as a soft maximum (tunable temperature) over: the driver's rim shot from the value surface, contested by the nearest defender; and each other attacker's catch-and-shoot value at their spot, scaled down by defenders near the passing lane. Variants for sensitivity.
3. **Constraints:** on-ball defender fixed; the other four move at most 21.6 ft/s × 0.5 s ≈ 11 ft from their real position; in bounds; at least 3 ft apart.
4. **Search:** `scipy.optimize.dual_annealing` over 8 coordinates, random search as baseline; Objective / Constraint / Algorithm as swappable classes.
5. **Outputs:** positioning gap = value(actual) − value(optimised); per-defender attribution by re-optimising with each defender left in place; ghost overlays on 3–4 hand-picked drives as a sanity check against coaching rules.

## Open items

- Confirm the exact submission cut-off time on the submissions site / Discord.
- Whether a GIF counts as one of the two README figures (assume yes).
- Drive-lane stop: fixed at 0.45, σ 4.8 ft after the drives + picks validation (6 Dec); the points gap is reported as model-implied.
- Coaching-rule checks done (7 Dec): ghosts protect the rim and corner shooters more, but leave the weak-side paint. When-to-help curves (17 Dec) measure when; the typical-defender baseline (17 Dec) shows the gap is league norm vs model, not team vs team. Same pattern on picks.
- README figures (18 Dec): `docs/figures/ghost_drive.png` (one drive, real vs ghost) and `docs/figures/help_rule.png`, both from `scripts/make_figures.py`. Numbers for the README and video: `docs/factsheet.md`.
