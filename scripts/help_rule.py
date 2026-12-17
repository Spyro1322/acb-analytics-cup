"""When should a weak-side defender sink into the paint? Real defenders vs ghosts.

Reads ``rules.parquet`` from ``scripts/check_rules.py`` for each tag and fits,
separately for weak-side men behind the arc ("shooter") and inside it, the
probability that the defender is in help position (within 3 ft of the paint)
as a logistic function of the ball handler's distance to the hoop, for the real
and the ghost positions. ``d50`` is the distance at which that probability
crosses one half. CIs: game-clustered bootstrap.

Writes ``outputs/ghost/<tag>/help_{threshold,curve}.csv`` and the figure
``outputs/figures/help_rule.png`` (real vs ghost for the first tag; the second
tag, if given, as a dashed ghost line).

    python scripts/help_rule.py --tags default wide stop0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acb.rules import help_fit, weak_side
from acb.validate import cluster_bootstrap

ROOT = Path(__file__).resolve().parents[1]
GRID = np.arange(12.0, 36.01, 0.5)
REAL, GHOST = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated default palette)
INK, INK2 = "#191919", "#666666"
MAX_DIST = 40.0  # drop the few drives that start beyond 40 ft


def _fits(w: pd.DataFrame, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curves and d50 per (shooter, side); real and ghost share bootstrap resamples."""
    thr, curves = [], []
    k = len(GRID) + 1
    for shooter, d in w.groupby("shooter"):

        def both(x: pd.DataFrame) -> np.ndarray:
            return np.concatenate([help_fit(x, "actual", GRID), help_fit(x, "ghost", GRID)])

        est, boot = both(d), cluster_bootstrap(d, both, n=n_boot)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        diff = boot[:, k] - boot[:, 0]  # ghost d50 - real d50, paired
        for j, side in enumerate(("actual", "ghost")):
            sl = slice(j * k, (j + 1) * k)
            e, low, high = est[sl], lo[sl], hi[sl]
            thr.append(
                {
                    "shooter": shooter,
                    "side": side,
                    "n": len(d),
                    "rate": d[side].mean(),
                    "d50": e[0],
                    "d50_low": low[0],
                    "d50_high": high[0],
                }
            )
            curves.append(
                pd.DataFrame(
                    {
                        "shooter": shooter,
                        "side": side,
                        "handler_dist": GRID,
                        "p": e[1:],
                        "p_low": low[1:],
                        "p_high": high[1:],
                    }
                )
            )
        thr.append(
            {
                "shooter": shooter,
                "side": "ghost - actual",
                "n": len(d),
                "rate": d["ghost"].mean() - d["actual"].mean(),
                "d50": est[k] - est[0],
                "d50_low": np.nanpercentile(diff, 2.5),
                "d50_high": np.nanpercentile(diff, 97.5),
            }
        )
    return pd.DataFrame(thr), pd.concat(curves, ignore_index=True)


def _figure(curves: dict[str, pd.DataFrame], tags: list[str], out: Path) -> None:
    main = curves[tags[0]]
    alt = curves[tags[1]] if len(tags) > 1 else None
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    titles = {True: "Own man behind the arc", False: "Own man inside the arc"}
    for ax, shooter in zip(axes, (True, False)):
        for side, color, label in (("actual", REAL, "Real defenders"), ("ghost", GHOST, "Ghost")):
            c = main[(main["shooter"] == shooter) & (main["side"] == side)]
            ax.fill_between(
                c["handler_dist"], c["p_low"], c["p_high"], color=color, alpha=0.15, lw=0
            )
            ax.plot(c["handler_dist"], c["p"], color=color, lw=2, label=label)
            ax.text(c["handler_dist"].iloc[-1] + 0.4, c["p"].iloc[-1], label, color=INK,
                    fontsize=8, va="center")  # fmt: skip
        if alt is not None:
            c = alt[(alt["shooter"] == shooter) & (alt["side"] == "ghost")]
            ax.plot(c["handler_dist"], c["p"], color=GHOST, lw=1.2, ls="--",
                    label=f"Ghost ({tags[1]})")  # fmt: skip
        ax.axhline(0.5, color=INK2, lw=0.6, ls=":")
        ax.set_title(titles[shooter], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Ball handler's distance to the hoop (ft)", fontsize=8, color=INK2)
        ax.set_xlim(GRID[0], GRID[-1] + 7)
        ax.set_xticks(np.arange(15, GRID[-1] + 1, 5))
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7, colors=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#cccccc")
    axes[0].set_ylabel("P(weak-side defender in help)", fontsize=8, color=INK2)
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle(
        "Weak-side help 0.5 s into ACB drives: real defenders vs ghosts (bands: 95% CI, games)",
        fontsize=9, color=INK, x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tags", nargs="+", default=["default", "wide"])
    p.add_argument("--boot", type=int, default=1000)
    args = p.parse_args()

    pd.set_option("display.width", 200)
    curves = {}
    for tag in args.tags:
        src = ROOT / "outputs" / "ghost" / tag
        w = weak_side(pd.read_parquet(src / "rules.parquet"))
        w = w[w["handler_dist"] <= MAX_DIST]
        thr, curves[tag] = _fits(w, args.boot)
        thr.to_csv(src / "help_threshold.csv", index=False)
        curves[tag].to_csv(src / "help_curve.csv", index=False)
        print(f"\n{tag}: {len(w)} weak-side defender-moments")
        print(thr.round(3).to_string(index=False))
    out = ROOT / "outputs" / "figures" / "help_rule.png"
    _figure(curves, args.tags, out)
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main()
