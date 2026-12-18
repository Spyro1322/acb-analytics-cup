"""README figures: one drive with its ghost defenders, and the when-to-help curves.

Colours follow the validated default palette: categorical slot 1 (blue) for the
real defenders and slot 2 (orange) for the ghosts; attackers are neutral grey so
the two defences carry the colour. Text stays in the ink colours.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from mplbasketball import Court

from acb.optimise import Scene

REAL, GHOST = "#257de0", "#f47230"  # categorical slots 1 and 2
INK, INK2 = "#191919", "#666666"
ATTACK = "#a3a3a3"
SURFACE = "white"


def _save(fig: plt.Figure, out: Path, dpi: int = 150) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)


def ghost_moment(
    scene: Scene,
    ghost: np.ndarray,
    shares: dict[int, float],
    out: Path,
    title: str,
    subtitle: str,
) -> None:
    """Half court at one moment: attackers, real defenders and their ghosts.

    ``scene`` and ``ghost`` (5, 2) are in the attack frame (hoop at negative x).
    ``shares`` maps a defender id to the points their move is worth on its own
    (``acb.optimise.attribute``); each moved ghost is labelled with it.
    """
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    Court(court_type="fiba", origin="center", units="ft").draw(
        ax=ax, orientation="h", line_color="#9e9e9e", line_width=0.25
    )
    pts = np.vstack([scene.attackers, scene.defenders, ghost])
    ax.set_xlim(-48.5, min(1.0, max(-12.0, pts[:, 0].max() + 5)))
    ax.set_ylim(-27.5, 27.5)
    ax.set_aspect("equal")
    ax.axis("off")

    ring = {"edgecolors": SURFACE, "linewidths": 1.5, "s": 190}
    ax.scatter(*scene.attackers.T, color=ATTACK, zorder=3, **ring)
    hx, hy = scene.attackers[scene.ball]
    ax.scatter([hx], [hy], s=520, facecolors="none", edgecolors=INK, linewidths=1.4, zorder=3)

    for i, d in enumerate(scene.defender_ids):
        real, gh = scene.defenders[i], ghost[i]
        step = gh - real
        if scene.fixed[i] or np.hypot(*step) <= 1.0:
            continue
        ax.annotate("", gh, real, zorder=2,
                    arrowprops={"arrowstyle": "-|>", "color": GHOST, "lw": 1.4,
                                "shrinkA": 7, "shrinkB": 7})  # fmt: skip
        ax.scatter(*gh, color=GHOST, zorder=4, **ring)
        share = shares.get(int(d), np.nan)
        if np.isfinite(share) and share >= 0.005:
            u = step / np.hypot(*step)  # label beyond the ghost, along the move
            ax.annotate(f"{share:.2f}", gh, xytext=tuple(18 * u), textcoords="offset points",
                        ha="center", va="center", fontsize=8, color=INK)  # fmt: skip
    ax.scatter(*scene.defenders.T, color=REAL, zorder=4, **ring)

    handles = [
        Line2D([], [], ls="", marker="o", ms=9, color=ATTACK, label="Attackers"),
        Line2D([], [], ls="", marker="o", ms=9, color=REAL, label="Real defenders"),
        Line2D([], [], ls="", marker="o", ms=9, color=GHOST, label="Ghost defenders (model)"),
        Line2D([], [], ls="", marker="o", ms=13, mfc="none", mec=INK, label="Ball handler"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4,
              frameon=False, fontsize=8, labelcolor=INK)  # fmt: skip
    fig.suptitle(title, x=0.03, ha="left", fontsize=10, color=INK)
    fig.text(0.03, 0.915, subtitle, ha="left", va="top", fontsize=8, color=INK2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08)
    _save(fig, out)


def help_curves(curves: dict[str, pd.DataFrame], tags: list[str], out: Path) -> None:
    """When-to-help curves, real vs ghost, for men behind vs inside the arc.

    ``curves[tag]`` is ``help_curve.csv`` from ``scripts/help_rule.py``. The
    first tag is drawn with CI bands; a second, if given, as a dashed ghost line.
    """
    main = curves[tags[0]]
    alt = curves[tags[1]] if len(tags) > 1 else None
    grid = np.sort(main["handler_dist"].unique())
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
        ax.set_xlim(grid[0], grid[-1] + 7)
        ax.set_xticks(np.arange(15, grid[-1] + 1, 5))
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
    _save(fig, out)
