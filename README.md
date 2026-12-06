# Ghost Help

> SkillCorner Analytics Cup, basketball track (Liga Endesa ACB 2025/26)

**Video pitch:** [YouTube link]

## Question

When a drive or pick creates an advantage, where should ACB defenders have been, and how many points did their positioning cost?

## Data

This project uses only the SkillCorner Liga Endesa ACB 2025/26 dataset provided for the Analytics Cup ([SkillCorner/opendata-basketball](https://github.com/SkillCorner/opendata-basketball), MIT). Data © SkillCorner. The data is not included in this repository; `scripts/get_data.py` downloads it from a pinned commit.

## Method

_TBD_

## Results

_TBD (max 2 figures/tables in the whole README)_

## Status (work in progress, remove before submission)

- [x] Tracking loader: tidy frames, merged player ids, smoothing, `predError` quality flags (`src/acb/io.py`, `src/acb/tracking.py`)
- [x] Court animator with plug-in overlays (`src/acb/animate.py`, `scripts/animate_clip.py`)
- [x] Value surface and contest calibration (`src/acb/value.py`)
- [x] Help detector on drives (`src/acb/help.py`)
- [x] Optimiser, positioning gap and per-defender attribution (`src/acb/optimise.py`, `scripts/run_optimiser.py`)
- [x] Gap validation against chance outcomes (`scripts/validate_gap.py`; no validated link, see `docs/decisions.md`)
- [x] Coaching-rule checks and ghost clips (`src/acb/rules.py`, `scripts/check_rules.py`)
- [ ] Pick batch, figures, `scripts/run_all.py`

## Reproduce

Requires Python 3.11+.

```bash
git clone https://github.com/Spyro1322/acb-analytics-cup.git
cd acb-analytics-cup
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                 # makes `import acb` work in notebooks
python scripts/get_data.py       # downloads SkillCorner data into ./data (~400 MB)
pytest                           # unit tests, no data needed
python scripts/animate_clip.py --game 114243 --drive drive-114243-1-0 --trails   # GIF in outputs/clips/
python scripts/run_optimiser.py --attribute --jobs 8   # ghost defenders for every drive (~1 h on 8 cores)
python scripts/check_rules.py --clips 8               # coaching-rule checks + ghost clips
python scripts/validate_gap.py --jobs 8               # gap vs chance outcomes (~1 h)
```

Set `ACB_DATA_DIR` to keep the data somewhere other than `./data`. `scripts/run_all.py` (full results and figures) is not written yet.

## License

MIT. See [LICENSE.md](LICENSE.md).
