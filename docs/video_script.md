# Ghost Help: video script (3:00 max)

Voiceover about 420 words, which takes about 2:50 at a calm pace. Numbers match `docs/README_draft.md`; if a number changes there, change it here. **[On screen]** lines are what to show; everything else is what you say.

---

## 0:00–0:25 Why this problem

**[On screen]** Card 0 (title) for the intro line, then the viewer: the README drive playing up to the frozen moment, as the driver beats his man.

Hi, I'm Spiros, and this is Ghost Help, a look at help defence in the ACB through tracking data.

A drive just beat the first defender. The other four decide what happens next. Coaches teach them rules: a foot in the paint, don't help off the corner. Those rules grew up with NBA and college shot values. In the ACB the numbers are different. A *contested* layup is worth 1.25 points, more than an *open* corner three, and a contest barely changes what a three is worth.

## 0:25–0:45 The question and the data

**[On screen]** Card 1 (the question).

So I asked: when a drive or a pick creates an advantage, where should ACB defenders have been, and how many points does a shot-value model say their positioning cost? I used only SkillCorner's open ACB data: tracking for ten games, about 650 drives and 1,500 picks.

## 0:45–1:25 How I solved it

**[On screen]** Viewer at the frozen moment: hover the diamonds, then drag one blue defender and watch the value change.

First, I value everything the offence can do at that moment: a rim attack, or a catch-and-shoot by any teammate. Each option depends on how contested it will be, and whether a helper sits in the lane. Then I let an optimiser move the four off-ball defenders, each at most half a second of sprinting, to make the offence's best option as bad as possible. Those are the ghosts. The gap between real and ghost is the model's cost of positioning.

**[On screen]** Press "Snap to ghosts".

## 1:25–2:25 What I found

**[On screen]** Figure 1 (`docs/figures/ghost_drive.png`).

On drives the gap is about a tenth of a point. The ghosts protect the rim more often, 76 to 93 percent of the time, and stay with corner shooters. But they give up the textbook rule: they leave the weak-side paint.

**[On screen]** Figure 2 (`docs/figures/help_rule.png`).

So I asked *when* to help. If your man is a shooter, the ghost stays home until the driver is inside about 15 feet. At 25 feet, 41 percent of real defenders are already helping, against 18 percent of ghosts.

**[On screen]** Card 2 (habit vs scheme).

Is this bad defending? No. I trained a model of where a typical ACB defender stands, and real defenders stand right there. Almost the whole gap is the league's scheme, not individual mistakes. On picks, the coverage barely changes the gap; what matters is the screener's defender.

## 2:25–3:00 Implications and open source

**[On screen]** Card 3 (limits), Card 4 (takeaways), the GitHub repo and the viewer, then Card 5 (repo URL).

This is a model counterfactual. Ten games are too few to prove the cost on the scoreboard, and the weak-side result depends on my driving-lane assumption. But it gives ACB coaches a concrete, testable rule: stay home on shooters until about 15 feet. And it gives analysts a way to separate "out of position" from "how the league defends". Everything is open source: the model's pieces are swappable, the what-if viewer runs in any browser, and one command reproduces every number.

---

## Recording notes

- Record the screen first, then the voice over it. Keep each section's visual on screen for its whole section.
- Open the viewer from `outputs/viewer/index.html` (run `python scripts/export_viewer.py` if it is missing). The README drive is the first moment in the dropdown.
- Rule 6: this must be you, in your words. Change any sentence that doesn't sound like you, and change the README to match.
- After the seed results come in, optionally add "and the results hold across random seeds and tracking-quality filters" to the last section, if they do.
