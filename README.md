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
python scripts/run_all.py --jobs 8   # every result and both README figures (several hours on 8 cores)
```

`run_all.py --list` shows the steps (ghost batches for drives, picks and two sensitivity variants; gap validation; coaching-rule checks with clips; when-to-help curves; typical-defender baseline; figures) and what each writes to `outputs/`. Finished steps are skipped, so an interrupted run resumes. Figures go to `docs/figures/`. To watch one drive: `python scripts/animate_clip.py --game 114243 --drive drive-114243-1-0 --trails`.

Set `ACB_DATA_DIR` to keep the data somewhere other than `./data`.

## License

MIT. See [LICENSE.md](LICENSE.md).
