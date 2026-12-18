# Ghost Help: shot list

Goes with `docs/video_script.md` (same five sections, same timings). Record each section as its own clip, then join them in Clipchamp.

## Before recording

- **Viewer:** open `outputs/viewer/index.html` (regenerate it with `python scripts/export_viewer.py` if it's missing). The first moment, "Drive · Malaga defending · Q2 1:09 · gap 0.14", is the README drive.
- **Browser:** press F11 for full screen, then zoom (Ctrl + / −) until the court and the right-hand panel both fit. Hide the bookmarks bar.
- **Windows:** turn on Do Not Disturb so no notifications pop up. Close other tabs.
- **Viewer state at the start of section 1:**
  - **Ghosts** and **Options** both *unticked* (they are revealed in section 3);
  - slider dragged fully left.
- **Cards to make in Clipchamp:** white background, dark text, one font. The text for each is below.

## 1 · 0:00–0:25 Why this problem (viewer)

| Line in the script | On screen |
|---|---|
| "A drive just beat the first defender…" | Press **Play**. The drive runs for about 2 s and pauses by itself at the frozen moment. |
| "…decided by the other four." | Slowly move the mouse over the four blue off-ball defenders (tooltips show names). |
| "Coaches teach them rules…" to the end | Hold still on the frozen court. |

## 2 · 0:25–0:45 The question and the data (card)

**Card 1**, held for the whole section:

> **When a drive or pick creates an advantage, where should ACB defenders have been, and what did their positioning cost?**
> SkillCorner ACB 2025/26 open data · 10 tracked games · 659 drives · 1,474 picks

## 3 · 0:45–1:25 How I solved it (viewer, frozen moment)

| Line in the script | On screen |
|---|---|
| "First, I value everything the offence can do…" | Tick **Options**. Diamonds appear on the rim and on each teammate. |
| "…a rim attack…" | Hover the diamond at the rim (tooltip: Rim, #8 Montero). |
| "…or a catch-and-shoot by any teammate." | Hover the **bold** diamond: #13 Darius Thompson, value 1.11, the offence's best option. |
| "Each option's value depends on how contested…" | Point at the options table in the panel (Contest ft, P(through) columns). |
| "Then I let an optimiser move the four off-ball defenders…" | Tick **Ghosts**. Orange dots appear, joined to each defender by a dashed line. |
| "…each at most half a second of sprinting…" | Drag **#27 Chris Duarte** (the blue defender above the paint, upper left) onto his orange dot near the top corner. The dashed circle is his limit. The big number drops from **1.01** to **0.97**, and "Gap closed" shows **30%**: one defender's move. |
| "Those are the ghosts. The gap between real and ghost…" | Press **Snap to ghosts**: **0.87**, gap closed **100%**. |

If a drag goes wrong, press **Reset to real** and redo the line.

## 4 · 1:25–2:25 What I found (figures and a card)

| Line in the script | On screen | Hold |
|---|---|---|
| "On drives the gap is about a tenth of a point… leave the weak-side paint." | `docs/figures/ghost_drive.png`, full screen | ~20 s |
| "So I asked *when* to help… 18 percent of ghosts." | `docs/figures/help_rule.png`, full screen. While saying "15 feet", point at the left panel where the orange curve crosses 0.5. | ~20 s |
| "Is this bad defending? No…" to the end of the section | **Card 2** (below) | ~20 s |

**Card 2:**

> **Habit vs scheme (points per drive)**
> Real vs typical ACB defender: −0.005 → defenders stand where the league stands
> Typical vs ghost: 0.121 → the gap is the league's scheme
> Picks: the screener's defender is the biggest mover in 84–94% of picks

## 5 · 2:25–3:00 Implications and open source

| Line in the script | On screen | Hold |
|---|---|---|
| "This is a model counterfactual… driving-lane assumption." | **Card 3** (below) | ~10 s |
| "But it gives ACB coaches… how the league defends." | **Card 4** (below) | ~10 s |
| "Everything is open source…" | The GitHub repo page, scrolled slowly down the README. Then cut to the viewer for 3–4 s while you drag one defender. | ~12 s |
| (end) | **Card 5**: `github.com/Spyro1322/acb-analytics-cup` | ~3 s |

**Card 3:**

> **Limits**
> · A model counterfactual: 10 games can't validate the cost on the scoreboard
> · The weak-side result depends on the driving-lane assumption
> · "Shooter" = man behind the arc (no 3P% used)

**Card 4:**

> **For ACB coaches:** guarding a weak-side shooter, stay home until the driver is inside ~15 ft. Guarding a non-shooter, sink from ~26 ft.
> **For analysts:** a learned norm + an optimiser separates "out of position" from "how the league defends".

## Final checks

- Total length is **under 3:00**: check it on the Clipchamp timeline before exporting.
- Export at 1080p, upload to YouTube, and paste the link into the README header (`[YouTube link]`).
- The cards' numbers must match the README. If the seed results add a robustness line to the README, you can add it to Card 3 too.
