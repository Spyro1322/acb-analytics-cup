# Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-11-25 | Enter Europe region (Paris final), solo. | Registered; Paris is reachable in person, which the rules require. |
| 2026-11-25 | Project direction: "Ghost Help", counterfactual optimisation of defensive positions at drive/pick moments, with a rule-based help detector and an animator as components. | Optimisation framing won Analytics Cup 1.0; nobody has done it for basketball; needs no training data, so 10 tracking games are enough. Shot-quality, coverage-space and EPV ideas are already crowded (see `docs/handover.md`). |
| 2026-12-05 | Pin `pyarrow==21.0.0` (was 26.0.1). | pyarrow 26 requires numpy>=2, but mplbasketball requires numpy<2, so `import pyarrow` failed after a clean install. 21.0.0 tested with numpy 1.26.4. |
| 2026-12-05 | Add `scipy==1.16.3`. | Savitzky-Golay smoothing for tracking and tested optimisers (`dual_annealing`) instead of hand-rolled ones. Tested with numpy 1.26.4. |
| 2026-12-05 | Video limit is 3 minutes, not 1; deadline 18 Dec 2026. | Updated official rules. CLAUDE.md updated to match. |
