"""Render the video's text cards as 1920x1080 PNGs into ``outputs/cards/``.

Same palette as the README figures and the viewer: near-black and grey text on
white, blue for real defenders and orange for ghosts used only as markers, and a
blue/orange bar on the left edge of every card. Numbers come from the saved
outputs (run ``scripts/run_all.py`` first) so the cards match the README.

    python scripts/make_cards.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle, Rectangle

from acb.figures import GHOST, INK, INK2, REAL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
W, H, M = 1920, 1080, 120  # px; M = margin
FONT = "DejaVu Sans"  # ships with matplotlib, so cards render the same everywhere
PT = 72 / 100  # px -> pt at dpi 100
REPO = "github.com/Spyro1322/acb-analytics-cup"


def _canvas() -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((0, H / 2), 18, H / 2, color=REAL, lw=0))
    ax.add_patch(Rectangle((0, 0), 18, H / 2, color=GHOST, lw=0))
    return fig, ax


def _text(ax, x, y, s, px, color=INK, weight="normal", **kw):
    ax.text(x, y, s, fontsize=px * PT, color=color, fontweight=weight, family=FONT,
            va="top", ha=kw.pop("ha", "left"), linespacing=1.35, **kw)  # fmt: skip


def _save(fig, name: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=100, facecolor="white")
    plt.close(fig)
    print(f"card: {out / name}")


def _numbers() -> dict:
    g = OUT / "ghost"
    typ = pd.read_csv(g / "default" / "typical_summary.csv").set_index("stat")["estimate"]
    roles = pd.read_csv(g / "picks" / "coverage_roles.csv")
    second = roles[(roles["role"] == "second") & roles["coverage"].isin(
        ["over", "under", "switch", "show", "soft"])]["top_mover"]  # fmt: skip
    return {
        "drives": len(pd.read_parquet(g / "default" / "moments.parquet")),
        "picks": len(pd.read_parquet(g / "picks" / "moments.parquet")),
        "habit": typ["mean habit"],
        "scheme": typ["mean scheme"],
        "second_lo": second.min(),
        "second_hi": second.max(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT / "cards")
    args = p.parse_args()
    n = _numbers()

    # 0: title
    fig, ax = _canvas()
    _text(ax, M, 640, "Ghost Help", 96, weight="bold")
    _text(ax, M, 500, "Where ACB help defenders should have been", 52, color=INK2)
    _text(ax, M, 200, "Spiros  ·  SkillCorner Analytics Cup  ·  Basketball", 34, color=INK2)
    _save(fig, "card0_title.png", args.out)

    # 1: the question and the data
    fig, ax = _canvas()
    _text(ax, M, 820, "When a drive or pick creates an advantage,\nwhere should ACB defenders "
          "have been,\nand what did their positioning cost?", 64, weight="bold")  # fmt: skip
    _text(ax, M, 330, f"SkillCorner ACB 2025/26 open data  ·  10 tracked games  ·  "
          f"{n['drives']:,} drives  ·  {n['picks']:,} picks", 34, color=INK2)  # fmt: skip
    _save(fig, "card1_question.png", args.out)

    # 2: habit vs scheme
    fig, ax = _canvas()
    _text(ax, M, 900, "Habit vs scheme", 64, weight="bold")
    _text(ax, W - M, 900, "points per drive", 34, color=INK2, ha="right")
    rows = [
        (REAL, "Real vs typical ACB defender", f"{n['habit']:+.3f}".replace("-", "−"),
         "defenders stand where the league stands"),
        (GHOST, "Typical defender vs ghost", f"{n['scheme']:.3f}",
         "the gap is the league's scheme"),
    ]  # fmt: skip
    for k, (color, label, value, note) in enumerate(rows):
        y = 700 - 210 * k
        ax.add_patch(Circle((M + 16, y - 26), 16, color=color, lw=0))
        _text(ax, M + 60, y, label, 48)
        _text(ax, W - M, y, value, 48, weight="bold", ha="right")
        _text(ax, M + 60, y - 72, note, 36, color=INK2)
    _text(ax, M, 250, f"Picks: the screener's defender is the biggest mover in "
          f"{100 * n['second_lo']:.0f}–{100 * n['second_hi']:.0f}% of moments", 38)  # fmt: skip
    _save(fig, "card2_habit_scheme.png", args.out)

    # 3: limits
    fig, ax = _canvas()
    _text(ax, M, 840, "Limits", 64, weight="bold")
    bullets = [
        "A model counterfactual: 10 games can't validate\nthe cost on the scoreboard",
        "The weak-side result depends on the driving-lane assumption",
        '"Shooter" = man behind the arc (no 3P% used)',
    ]
    y = 680
    for b in bullets:
        _text(ax, M, y, "•", 44)
        _text(ax, M + 50, y, b, 44)
        y -= 75 * (b.count("\n") + 1) + 45
    _save(fig, "card3_limits.png", args.out)

    # 4: takeaways
    fig, ax = _canvas()
    _text(ax, M, 880, "For ACB coaches", 56, weight="bold")
    _text(ax, M, 780, "Guarding a weak-side shooter, stay home until the driver\n"
          "is inside ~15 ft. Guarding a non-shooter, sink from ~26 ft.", 44)  # fmt: skip
    _text(ax, M, 520, "For analysts", 56, weight="bold")
    _text(ax, M, 420, "A learned norm + an optimiser separates \"out of position\"\n"
          "from \"how the league defends\".", 44)  # fmt: skip
    _save(fig, "card4_takeaways.png", args.out)

    # 5: repo
    fig, ax = _canvas()
    _text(ax, W / 2, 600, REPO, 64, weight="bold", ha="center")
    _text(ax, W / 2, 470, "Open source (MIT)  ·  one command reproduces every number", 38,
          color=INK2, ha="center")  # fmt: skip
    _save(fig, "card5_repo.png", args.out)


if __name__ == "__main__":
    main()
