# Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-11-25 | Enter Europe region (Paris final), solo. | Registered; Paris is reachable in person, which the rules require. |
| 2026-11-25 | Project direction: "Ghost Help", counterfactual optimisation of defensive positions at drive/pick moments, with a rule-based help detector and an animator as components. | Optimisation framing won Analytics Cup 1.0; nobody has done it for basketball; needs no training data, so 10 tracking games are enough. Shot-quality, coverage-space and EPV ideas are already crowded (see `docs/handover.md`). |
| 2026-12-05 | Pin `pyarrow==21.0.0` (was 26.0.1). | pyarrow 26 requires numpy>=2, but mplbasketball requires numpy<2, so `import pyarrow` failed after a clean install. 21.0.0 tested with numpy 1.26.4. |
| 2026-12-05 | Add `scipy==1.16.3`. | Savitzky-Golay smoothing for tracking and tested optimisers (`dual_annealing`) instead of hand-rolled ones. Tested with numpy 1.26.4. |
| 2026-12-05 | Video limit is 3 minutes, not 1; deadline 18 Dec 2026. | Updated official rules. CLAUDE.md updated to match. |
| 2026-12-05 | Tracking loader: tidy long format (one row per frame × entity, live frames only), canonical player ids via `player_id_aliases.csv`, parquet cache in `<data>/cache`, data path from `$ACB_DATA_DIR` (default `./data`). | Parsing one game's JSONL takes about 25 s; the cache loads in about 2 s. Long format joins directly to events on `frame`. |
| 2026-12-05 | Quality gate: a position is `reliable` if `predError` <= 3 ft (row flag, nothing dropped); `frame_quality` summarises per frame. | 10.3% of player positions in 114243 exceed 3 ft; only 61% of live frames have all 10 players under it (80% with at most 1 over), so dropping frames is too costly. Downstream code decides per use. About 1% of `predError` values are slightly negative (noise) and pass. |
| 2026-12-05 | Savitzky-Golay smoothing (11 frames, order 2) per player stint, split at frame gaps; ball left raw. Used mainly for velocity vectors. | SkillCorner positions are already smooth: the filter moves them by a median of 0.003 ft, and our speed matches their `speed` (r = 0.9994). They give no velocity direction, which the reach constraints need. |
