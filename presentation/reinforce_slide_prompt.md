Create one PowerPoint slide (.pptx) that shows every REINFORCE experiment I ran as a git graph. It must match a DQN slide my teammate already made, so the two can sit side by side in our presentation. My experiment log is attached (or in the repository); take every experiment from it, in the order it was run.

## The metaphor

- `main` is the line of working results. It starts at "drone environment ready".
- Each branch is a goal, named in short kebab-case like a git branch (for example `no-masking`, `reward-baseline`, `bigger-maps`). The name says what the branch tries to achieve or change.
- Each commit on a branch is one training run/experiment from the log.
- A branch that reaches its goal merges back into `main`, with a bold label naming the result (for example "merge: one drone delivers").
- A branch can fork from another branch when the next idea builds on the previous one (for example, a fix tried after a failed branch).
- A branch that was abandoned ends with "✕ stopped" instead of merging.

## Layout (16:9 wide, 13.33 × 7.5 in)

- Title at top left, Cambria 28 pt bold, e.g. "How we got drones to deliver: every REINFORCE experiment as a git graph".
- Below it, a one-line subtitle in grey 12 pt Calibri: "Each branch is a goal, each commit one training run. Results: success rate or deliveries on held-out evaluation seeds." To the right on the same line, a legend with three dots: success, partial, failed.
- If there are more than about 18 commits, split the graph into two rows ("Phase 1 · …" on top, "Phase 2 · …" below). Each row has its own `main` line (dark, 4 pt, arrow at the right end), its phase title in bold 12 pt at top left above the line, and a small dark `main` tag just below the first main commit. Otherwise use a single row.
- Below each main line are two branch lanes, A and B. Consecutive branches alternate between lanes so a fork is visible as a step down or up.
- Commits are evenly spaced in time order along the x axis, with branches placed one after another so their x ranges never overlap.
- Forks and merges are drawn as right angles: vertical from the parent commit to the lane, then horizontal along the lane. Never draw diagonals, which cross labels.
- Commit labels: lane A labels sit above the line, lane B labels below, so connector lines never cross text. Each label is centered on its dot, about 0.8 in wide, with a short name of at most 2 lines (Calibri 10 pt, dark grey) and the result on the last line (10 pt bold, in the result color).
- Branch tags: rounded rectangles filled with the branch color, white Courier New 10 pt bold text, placed between the two lanes (below lane A, above lane B) at the start of the branch.
- Main merge commits are larger dark dots (0.28 in) with a bold 11 pt label above the main line.

## Colors

- Background white, text `24292F`, muted text `57606A`, main line `24292F`.
- Commit dots (0.2 in, white outline) are colored by result only: success `1F883D`, partial `BF8700`, failed `CF222E`.
- Each branch gets its own line and tag color. Avoid green, yellow and red so they don't look like results, for example `6E7781`, `8250DF`, `0EA5E9`, `0969DA`, `953800`, `BF3989`, `4338CA`, `0E7490`.

## Results on the commits

- Use held-out evaluation results, not training reward: success rate (e.g. `0%`, `80%`), successes over episodes (e.g. `20/20`), or mean deliveries over the target (e.g. `1.8 / 3`).
- If an experiment used several training seeds, sum the episodes across seeds (e.g. 3 seeds × 20 episodes → `60/60`).
- Success means the goal of that experiment was met. Partial means clear progress but not the goal. Failed means no meaningful progress.

## Speaker notes

Add speaker notes with a short walkthrough: what each branch tried, what failed, and what finally worked.

## Quality checks

- No text may overflow its box or the slide, no label may overlap a line or another label, and keep at least about 0.4 in margin to the slide edges.
- Use only Calibri, Cambria and Courier New. No font below 10 pt.
- No decorative stripes and no underline under the title.
- Render the slide to an image and inspect it before finishing. Fix any overlaps.

## If you can access the repository

`presentation/make_experiment_tree.js` builds the DQN version with pptxgenjs, and all its experiment data is in the `halves` table at the top. Copy it to `presentation/make_reinforce_tree.js`, replace the table and the title, subtitle and speaker notes with the REINFORCE experiments, and write `presentation/reinforce_experiment_tree.pptx`. That keeps both slides identical in style.
