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

import numpy as np
import pandas as pd

from acb.figures import help_curves
from acb.rules import help_fit, weak_side
from acb.validate import cluster_bootstrap

ROOT = Path(__file__).resolve().parents[1]
GRID = np.arange(12.0, 36.01, 0.5)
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
    help_curves(curves, args.tags, out)
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main()
