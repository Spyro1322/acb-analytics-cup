# [Project title]

> SkillCorner Analytics Cup, basketball track (Liga Endesa ACB 2025/26)

**Video pitch:** [YouTube link]

## Question

_One or two sentences: what we ask and why it matters to coaches or analysts._

## Data

This project uses only the SkillCorner Liga Endesa ACB 2025/26 dataset provided for the Analytics Cup ([SkillCorner/opendata-basketball](https://github.com/SkillCorner/opendata-basketball), MIT). Data © SkillCorner. The data is not included in this repository; `scripts/get_data.py` downloads it from a pinned commit.

## Method

_TBD_

## Results

_TBD (max 2 figures/tables in the whole README)_

## Reproduce

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/get_data.py       # downloads SkillCorner data into ./data (~400 MB)
python scripts/run_all.py
```

## License

MIT. See [LICENSE.md](LICENSE.md).