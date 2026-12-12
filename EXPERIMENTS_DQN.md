# Experiment log

Record the question, settings, and results of each training run here. The
run configurations are in `runs/` and can be committed. Generated models and
TensorBoard logs are ignored by Git and need separate backup if needed.

## Shared setup

- Environment: tiny warehouse, centralized vanilla Stable-Baselines3 DQN.
- Actions: seven per drone; no action masking.
- Episode: target K = 3 deliveries, maximum N = 500 steps.
- Rewards: individual rewards summed for the team, including action costs.
- Seed: 42. Checkpoint evaluation uses five fixed seeds starting at 10042,
  every 10,000 training steps.
- Versions for the runs below: Stable-Baselines3 2.7.1, PyTorch 2.8.0.

## Two-drone baseline

- Run: `runs/first-dqn`; two drones, two active requests, 200,000 steps.
- Question: Can unmasked DQN learn deliveries with two drones?
- Result: The recorded training and evaluation delivery averages stayed at
  zero. The last evaluation average reward was -10 and success rate was 0%.
- Observation: In a replay, a drone picked up an unrequested box and turned.
  Another evaluation remained in the same cells throughout the episode.

## One-drone baseline

- Run: `runs/one-drone-dqn`; one drone, two active requests, 200,000 steps.
- Question: Does removing coordination between drones help DQN learn deliveries?
- Result: The recorded training and evaluation delivery averages stayed at
  zero. The last evaluation average reward was -5 and success rate was 0%.

## One-drone longer run

- Run: `runs/one-drone-long`; one drone, two active requests, 1,000,000 steps.
- Question: Does allowing more training and exploration help the drone deliver?
- Final result: At 1,000,000 steps, the five evaluation episodes averaged zero
  deliveries, a 0% success rate, a reward of -5, and 500 steps per episode.
  Evaluation delivery averages stayed at zero throughout training.
- Training observation: A recorded training delivery average reached 0.25
  in at least one logging interval, indicating at least one delivery during
  training. The final logged training delivery average was zero.
- Conclusion: This run occasionally delivered during training, but the final
  policy did not learn to deliver in the five evaluation scenarios.

## One-drone longer exploration

- Run: `runs/one-drone-long-exploration`; one drone, two active requests,
  1,000,000 steps.
- Question: Does decreasing exploration over 50% of training instead of 10%
  help the drone learn deliveries?
- Settings: exploration starts at 100% and decreases to 5% over 500,000 steps;
  other settings match the one-drone longer run above.
- Result: The five evaluation episodes at the final checkpoint averaged zero
  deliveries, a 0% success rate, and reward -5.12. All recorded evaluation
  delivery averages were zero. At least one delivery occurred in each of seven
  training logging intervals; the final training delivery average was zero.
- Conclusion: With this seed and evaluation set, the longer exploration
  schedule did not produce successful evaluation deliveries. The comparable
  10% schedule also had zero evaluation deliveries at its final checkpoint.

## One-drone easy-start run

- Question: Can unmasked DQN learn to deliver a requested box it is already
  carrying from a nearby storage cell?
- Setup: `--start-mode easy` samples a box and heading with a ground route of
  3–6 actions to a goal, including turns. The drone starts at the box's storage
  cell already carrying it. That box is the only active request. The episode
  ends on the first delivery (K = 1) or after 500 steps (N = 500). Actions and
  rewards follow the shared setup above.
- Checkpoints: `evaluation/` reports easy starts on separate evaluation seeds.
  `evaluation_random/` uses the same seeds and one-delivery, one-request task
  with ordinary random starts. `best_model.zip` is selected by mean reward on
  easy starts. Compare success rates and episode lengths for both start modes.
- Result: After 200,000 steps, none of the 20 checkpoints recorded a delivery
  on either evaluation set. Deliveries appeared in seven training logging
  intervals. The final easy-start evaluation averaged -5 reward and 0% success.

```sh
.venv/bin/python train.py train --start-mode easy --drones 1 \
  --target-deliveries 1 --max-steps 500 --total-timesteps 200000 \
  --seed 42 --exploration-fraction 0.1 --output-dir runs/one-drone-easy-start
```

To evaluate the final model on fresh seeds, run the same command once with
`--start-mode easy` and once with `--start-mode random`:

```sh
.venv/bin/python train.py evaluate runs/one-drone-easy-start \
  --start-mode random --episodes 20 --seed 100000
```

## One-step delivery check

- Question: Can unmasked DQN learn to select `FORWARD` when it immediately
  delivers the requested box?
- Setup: `--start-mode adjacent` starts one drone on the ground one cell from
  a goal, facing it and carrying the only requested box. One `FORWARD` action
  completes the episode with a net reward of +9.95. The usual actions and
  rewards apply, with K = 1 and N = 500.
- Checkpoints: `evaluation/` reports adjacent starts. `evaluation_random/`
  reports transfer to random starts with the same delivery target and request
  count. On adjacent starts, 100% success with mean length 1 is the diagnostic.
- Result: Every checkpoint had 100% success in one move on the five adjacent
  evaluation seeds. Random starts had 0% success. On seed 10042, the best
  checkpoint moved from `(5, 9)` to goal `(5, 10)` with `FORWARD`.

```sh
.venv/bin/python train.py train --start-mode adjacent --drones 1 \
  --target-deliveries 1 --max-steps 500 --total-timesteps 20000 \
  --seed 42 --exploration-fraction 0.1 --eval-freq 1000 \
  --output-dir runs/one-drone-adjacent
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-adjacent/tensorboard
```

## Two-step delivery check

- Question: Can DQN learn to take a move that costs 0.05 before the next move
  earns the delivery reward?
- Setup: `--start-mode two-step` starts the drone carrying the requested box
  on a clear aisle exactly two cells from a goal, facing it. Two consecutive
  `FORWARD` actions complete the delivery. The training budget and other
  settings match the one-step check.
- Compare `evaluation/success` and `evaluation/length`. A 100% success rate
  with mean length 2 indicates immediate delivery on every checkpoint seed.
- Result: All 20 checkpoints delivered in exactly two moves on all five
  two-step evaluation seeds. Mean evaluation reward was +9.90. Random starts
  remained at 0% success.

```sh
.venv/bin/python train.py train --start-mode two-step --drones 1 \
  --target-deliveries 1 --max-steps 500 --total-timesteps 20000 \
  --seed 42 --exploration-fraction 0.1 --eval-freq 1000 \
  --output-dir runs/one-drone-two-step
```

## Across-corridor delivery check

- Question: Can DQN learn to turn toward the goal before moving forward twice?
- Setup: `--start-mode across-corridor` starts one drone in the aisle across
  from the requested box's storage cell, already carrying the box and facing
  back toward that cell. The left-hand start needs `LEFT, FORWARD, FORWARD`.
  The right-hand start needs `RIGHT, FORWARD, FORWARD`. The run keeps the
  two-step training budget, rewards, one request, and K = 1.
- Check `evaluation/success` and `evaluation/length`. A 100% success rate with
  mean length 3 indicates the shortest delivery on every checkpoint seed.
  `evaluation_random/` continues to measure transfer to random starts.
- Result: Across 20 checkpoints, the learned policy made no evaluation
  deliveries from either start mode. Across-corridor evaluations averaged
  -5 reward and 500 steps at every checkpoint. Deliveries appeared in three
  training logging intervals. All checkpoints tied on mean reward, so the
  first checkpoint remained `best_model.zip`.
- Diagnostic: On one seed per side (10042 and 10044), the scripted turn and
  two forward actions delivered through the training environment. Neither the
  best nor the final checkpoint left its starting cell on either seed. Even
  one move from the goal with the requested box loaded, both checkpoints
  assigned a higher Q-value to another action than to `FORWARD`.

```sh
.venv/bin/python train.py train --start-mode across-corridor --drones 1 \
  --target-deliveries 1 --max-steps 500 --total-timesteps 20000 \
  --seed 42 --exploration-fraction 0.1 --eval-freq 1000 \
  --output-dir runs/one-drone-across-corridor
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-across-corridor/tensorboard
```

```sh
.venv/bin/python train.py evaluate runs/one-drone-across-corridor \
  --model best --episodes 5 --seed 10042 --render --delay 1 --trace
```

## Inspecting across-corridor training episodes

- Repeat the across-corridor settings with `--record-every 5`. The script saves
  the actual actions from the first completed episode, every fifth completed
  episode, and the first completed episode with a delivery. The recordings
  live in `training_episodes.jsonl` alongside the checkpoint files.
- Compare early and late episodes with the first recorded delivery, if there
  is one. Check whether the drone turns toward the goal, leaves its starting
  cell, and keeps the requested box. Earlier runs have TensorBoard summaries
  and checkpoints, so exact training playback needs a run with recording enabled.
- Result: The recorded repeat completed 20,000 steps and reproduced the
  original across-corridor result. Deliveries appeared in three training
  logging intervals, and both evaluation sets stayed at 0% success.

```sh
.venv/bin/python train.py train --start-mode across-corridor --drones 1 \
  --target-deliveries 1 --max-steps 500 --total-timesteps 20000 \
  --seed 42 --exploration-fraction 0.1 --eval-freq 1000 --record-every 5 \
  --output-dir runs/one-drone-across-corridor-recorded
```

```sh
.venv/bin/python train.py replay runs/one-drone-across-corridor-recorded
.venv/bin/python train.py replay runs/one-drone-across-corridor-recorded \
  --episodes 1 10 30 --render --delay 0.05 --trace
```

## Compact warehouse demo with rotation

- Question: Can DQN learn to pick up and deliver a requested box from random
  starts in a smaller warehouse with the current rotation-based actions?
- Setup: `--layout demo` uses a 3×3 warehouse with two boxes, one active
  request, and one goal. The drone starts unloaded with a random position
  and heading. This run uses K = 1 and N = 500 and the usual action costs.
  The exact map is saved in `config.json` for evaluation and training replay.
- Measure delivery success and episode length. This is a demo setup with one
  requested box and one delivery to finish, so those settings also differ
  from the original one-drone random-start baseline.
- Result: All 40 evaluation checkpoints had 0% success and averaged −5
  reward over 500 steps. Deliveries appeared in eight training logging intervals.

```sh
.venv/bin/python train.py train --layout demo --drones 1 --start-mode random \
  --target-deliveries 1 --max-steps 500 --total-timesteps 200000 \
  --seed 42 --exploration-fraction 0.1 --eval-freq 5000 --record-every 25 \
  --output-dir runs/one-drone-demo
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo \
  --model best --episodes 5 --seed 10042 --render --delay 0.15 --trace
.venv/bin/python train.py replay runs/one-drone-demo
```

## Compact warehouse demo with compass moves

- Question: Does direct movement help DQN learn pickup and delivery on the
  same 3×3 map?
- Setup: `--action-mode compass` replaces `FORWARD`, `LEFT`, and `RIGHT` with
  `NORTH`, `SOUTH`, `WEST`, and `EAST`. These move one cell regardless of
  heading. The same movement costs, rewards, and other actions apply.
- Comparison: Keep the map, random starts, one active request, K, N, seed,
  exploration schedule, and training budget from the rotation run. Compare
  training deliveries, `evaluation/success`, and the best policy's replay.
- Result: Across 40 checkpoints, evaluation success and deliveries stayed at
  zero. Training deliveries appeared in 49 logging intervals, compared with
  eight during the rotation run. The last checkpoint averaged −12.096 reward
  at the 500-step limit.
- Diagnostic: On the five checkpoint seeds, the best model chose `NOOP` on
  1,651 of 2,500 steps and `TOGGLE_LOAD` on the rest. The final model chose
  `EAST` or `WEST` on 1,891 steps. Neither checkpoint delivered on these seeds.

```sh
.venv/bin/python train.py train --layout demo --action-mode compass --drones 1 \
  --start-mode random --target-deliveries 1 --max-steps 500 \
  --total-timesteps 200000 --seed 42 --exploration-fraction 0.1 \
  --eval-freq 5000 --record-every 25 --output-dir runs/one-drone-demo-compass
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo-compass/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo-compass \
  --model best --episodes 5 --seed 10042 --render --delay 0.15 --trace
```

## Compass run with uniform action costs

- Question: Does removing the cost advantage of waiting help DQN learn to
  deliver on the 3×3 map?
- Setup: `--action-cost-mode uniform` charges 0.01 for every action. A blocked
  move or rejected load/unload attempt costs an additional 0.20. A completed
  delivery still earns +10 before the action cost. Keep the other settings
  from the preceding compass run.
- Compare `evaluation/success` and `evaluation/deliveries` across the two runs.
  The reward totals include different costs, so use them to understand
  behavior within each run.
- Result: The run completed 200,000 steps. All 40 evaluation checkpoints
  had zero deliveries and averaged −5 reward over 500 steps. Deliveries
  appeared in 14 training logging intervals.

```sh
.venv/bin/python train.py train --layout demo --action-mode compass \
  --action-cost-mode uniform --drones 1 --start-mode random \
  --target-deliveries 1 --max-steps 500 --total-timesteps 200000 \
  --seed 42 --exploration-fraction 0.1 --eval-freq 5000 --record-every 25 \
  --output-dir runs/one-drone-demo-compass-uniform
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo-compass-uniform/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo-compass-uniform \
  --model best --episodes 5 --seed 10042 --render --delay 0.15 --trace
```

## Masked compass run

- Question: Does limiting DQN to valid actions help it learn delivery from
  random starts on the 3×3 map?
- Setup: `--action-masking` uses the warehouse mask for random exploration,
  greedy choices, and the best next action in DQN's learning target. It also
  disables the extra 0.20 penalty for rejected actions. The base cost stays
  at 0.01, and a delivery still earns +10 before that cost.
- Compare training deliveries and `evaluation/success` with the unmasked
  uniform-cost run. `NOOP` and picking up an unrequested box are legal.
  The mask covers actions invalid in the current state, rather than choices
  that could be unhelpful later.
- Result: This was the first run to deliver in evaluation from random starts.
  At 55,000 steps, the policy delivered on two of five fixed seeds. The final
  checkpoint also delivered on two of five, for 0.4 deliveries per episode and
  40% success. The earlier adjacent and two-step runs delivered from prepared
  starts only.
- Replay: Both the best and final checkpoints delivered the requested box on
  seeds 10042 and 10043 in five and six actions. The episode ended on delivery
  (K = 1), with the box still loaded. On the other three seeds, the policy
  picked up the right-hand box when the left-hand box was requested, then hit
  the time limit with zero deliveries.

```sh
.venv/bin/python train.py train --layout demo --action-mode compass \
  --action-cost-mode uniform --action-masking --drones 1 --start-mode random \
  --target-deliveries 1 --max-steps 500 --total-timesteps 200000 \
  --seed 42 --exploration-fraction 0.1 --eval-freq 5000 --record-every 25 \
  --output-dir runs/one-drone-demo-compass-masked
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo-compass-masked/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo-compass-masked \
  --model best --episodes 5 --seed 10042 --render --delay 0.15 --trace
```

## Masked compass run with K = 3

- Question: Can the drone unload a delivered box and deliver another request
  when the episode continues after the first delivery?
- Setup: Repeat the masked compass run with K = 3 and the same 500-step
  limit, seed, and budget. Use the existing unloading rule and delivery
  reward. After the third delivery the episode ends.
- Check `evaluation/deliveries` for partial progress and `evaluation/success`
  for the share of episodes that deliver all three. In playback, check what
  the drone does between the first and second deliveries.
- Result: At 200,000 steps, evaluation averaged 0.4 deliveries per episode
  and 0% success at reaching three deliveries.

```sh
.venv/bin/python train.py train --layout demo --action-mode compass \
  --action-cost-mode uniform --action-masking --drones 1 --start-mode random \
  --target-deliveries 3 --max-steps 500 --total-timesteps 200000 \
  --seed 42 --exploration-fraction 0.1 --eval-freq 5000 --record-every 25 \
  --output-dir runs/one-drone-demo-compass-masked-k3
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo-compass-masked-k3/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo-compass-masked-k3 \
  --model best --episodes 5 --seed 10042 --render --delay 0.05 --trace
```

To test unloading by hand on the same map and seed:

```sh
.venv/bin/python human_play.py \
  --run-config runs/one-drone-demo-compass-masked-k3/config.json \
  --seed 10042 --display_info
```

1. Press `↑ P ↓ ← ↓` to pick up and deliver the requested box.
2. Press `L` at the goal. The drone stays loaded because the goal is an aisle cell.
3. Press `→ ↑ ↑ L` to return the box to its original storage cell and unload it.
4. Press `← ← P ↓ → ↓` to deliver the next requested box.

## Masked compass run with request features (K = 1)

- Add normalized `dx`, `dy` to the requested box and a flag for carrying it.
  Keep the K = 1 masked compass settings for comparison.
- Evaluate each box on matching starting seeds. Box 1 is top left and box 2
  is top right. Compare the success rate for each initial request.
- Result: The final checkpoint delivered on four of five evaluation seeds
  (80% success), up from two of five in the masked K = 1 run without the
  extra features. The episode ended at the first delivery.

```sh
.venv/bin/python train.py train --layout demo --action-mode compass \
  --action-cost-mode uniform --action-masking --request-features \
  --drones 1 --start-mode random --target-deliveries 1 --max-steps 500 \
  --total-timesteps 200000 --seed 42 --exploration-fraction 0.1 \
  --eval-freq 5000 --record-every 25 --output-dir runs/one-drone-demo-request-features
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo-request-features/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo-request-features \
  --model best --request-boxes 1 2 --episodes 5 --seed 10042
.venv/bin/python train.py evaluate runs/one-drone-demo-request-features \
  --model best --request-boxes 1 2 --episodes 1 --seed 10042 --render --delay 0.05 --trace
```

## Masked compass run with request features (K = 3)

- Test consecutive deliveries with the request features, masking, and
  uniform costs from the K = 1 run. The two boxes alternate as requests.
  The drone has to unload after the first two deliveries to continue.
- Compare with the earlier masked K = 3 run without request features. Use
  `evaluation/deliveries` for partial progress and `evaluation/success` for
  completing all three deliveries before the 500-step limit.
- Result: Mean evaluation deliveries held at 1.0 from 175,000 through
  195,000 steps, then rose to 1.8 at 200,000. The final policy delivered twice
  on four of five seeds and once on the fifth. All five timed out. In the four
  two-delivery episodes, the drone unloaded after the first delivery and
  stayed loaded after the second. Recorded training episode 325 reached all
  three deliveries.

```sh
.venv/bin/python train.py train --layout demo --action-mode compass \
  --action-cost-mode uniform --action-masking --request-features \
  --drones 1 --start-mode random --target-deliveries 3 --max-steps 500 \
  --total-timesteps 200000 --seed 42 --exploration-fraction 0.1 \
  --eval-freq 5000 --record-every 25 --output-dir runs/one-drone-demo-request-features-k3
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo-request-features-k3/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo-request-features-k3 \
  --model best --request-boxes 1 2 --episodes 1 --seed 10042 --render --delay 0.05 --trace
```

To watch the successful training episode:

```sh
.venv/bin/python train.py replay runs/one-drone-demo-request-features-k3 \
  --episodes 325 --render --delay 0.05 --trace
```

## Longer masked K = 3 run with request features

- Increase the training budget to 500,000 steps. Set the exploration fraction
  to 0.04 so exploration still decays over the first 20,000 steps. Keep the
  other settings and evaluation seeds for comparison.
- Look for sustained gains in `evaluation/deliveries` and completion of all
  three deliveries in `evaluation/success`.
- Result: The run completed all 500,000 steps and recorded 100 evaluation
  checkpoints. The policy first reached three deliveries on all five seeds
  at 225,000 steps. Performance varied after that, with the last perfect
  checkpoint at 460,000. From 475,000 steps through the end, evaluations
  averaged 2.0 deliveries and 0% success at reaching three deliveries.
- Playback: `best_model.zip` at 390,000 steps completed all three deliveries in
  25–28 actions on each evaluation seed. `final_model.zip` delivered twice
  and successfully unloaded the second box on every seed, then timed out
  before a third delivery.
- Fresh-seed evaluation of the best checkpoint (seeds 100000–100019):
  **20/20** episodes completed all three deliveries with box 1 (top left) as
  the initial request, and **20/20** did so with box 2 (top right). Each seed
  was tested with both initial requests.

```sh
.venv/bin/python train.py train --layout demo --action-mode compass \
  --action-cost-mode uniform --action-masking --request-features \
  --drones 1 --start-mode random --target-deliveries 3 --max-steps 500 \
  --total-timesteps 500000 --seed 42 --exploration-fraction 0.04 \
  --eval-freq 5000 --record-every 25 --output-dir runs/one-drone-demo-request-features-k3-long
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo-request-features-k3-long/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo-request-features-k3-long \
  --model best --episodes 5 --seed 10042 --render --delay 0.05 --trace
```

## 5×5 demo

- Enlarge the open demo to a 5×5 grid with two symmetric box locations and a
  centered goal. Keep one drone, one active request, compass moves, masking,
  uniform costs, and request features. Keep K = 3, N = 500, and the same seed,
  exploration schedule, and 500,000-step budget.
- Compare deliveries and success during training. Evaluate the best checkpoint
  on the same 20 fresh seeds for each initial request, as in the 3×3 run.
- Result: At 485,000 steps, the best checkpoint completed all three deliveries
  on all five evaluation seeds. At 490,000 steps, success was 60%. The final
  checkpoint averaged 2.4 deliveries and 40% success. The first complete
  evaluation episodes appeared late in the run.
- Fresh-seed evaluation of the best checkpoint (seeds 100000–100019):
  **20/20** completed all three deliveries with box 1 requested first, and
  **20/20** completed them with box 2 requested first on the same seeds.

```sh
.venv/bin/python train.py train --layout demo-5x5 --action-mode compass \
  --action-cost-mode uniform --action-masking --request-features \
  --drones 1 --start-mode random --target-deliveries 3 --max-steps 500 \
  --total-timesteps 500000 --seed 42 --exploration-fraction 0.04 \
  --eval-freq 5000 --record-every 25 --output-dir runs/one-drone-demo-5x5-k3
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo-5x5-k3/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo-5x5-k3 \
  --model best --request-boxes 1 2 --episodes 20 --seed 100000
.venv/bin/python train.py evaluate runs/one-drone-demo-5x5-k3 \
  --model best --request-boxes 1 2 --episodes 1 --seed 10042 --render --delay 0.05 --trace
```

## Optional longer 5×5 run

- First check the existing best checkpoint on the paired fresh seeds. If
  the policy needs improvement, train for 1,000,000 steps with the same
  settings. Use an exploration fraction of 0.02 to keep the original
  20,000-step exploration decay. Compare success across several checkpoints.

```sh
.venv/bin/python train.py train --layout demo-5x5 --action-mode compass \
  --action-cost-mode uniform --action-masking --request-features \
  --drones 1 --start-mode random --target-deliveries 3 --max-steps 500 \
  --total-timesteps 1000000 --seed 42 --exploration-fraction 0.02 \
  --eval-freq 5000 --record-every 25 --output-dir runs/one-drone-demo-5x5-k3-long
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-demo-5x5-k3-long/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-demo-5x5-k3-long \
  --model best --request-boxes 1 2 --episodes 1 --seed 10042 --render --delay 0.05 --trace
```

## Barrier demo with alternating rear requests

- Layout: `--layout barrier` has five rows and three columns. Two rear boxes
  sit above a free aisle, a full row of three boxes, another aisle, and the goal.
- First run: `--request-pool 1 2` picks the first rear box at random and then
  alternates the two rear requests. The middle-row boxes stay movable. Omit
  `--request-pool` in a later run to make all five boxes requestable.
- Keep the masked compass settings from the 5×5 run: 500,000 steps, K = 3,
  uniform costs, and request features. In playback, look for the drone to
  ascend with the box, cross the middle row, and descend before delivering.
- Result: Mean evaluation deliveries peaked at 1.4 at 490,000 and 500,000
  steps. None of the five evaluation seeds reached three deliveries at any
  checkpoint. On 10 matched fresh seeds, neither initial request produced a
  successful episode (0/10 for each box).
- Diagnostic: The best checkpoint unloaded after the first delivery on all
  five checkpoint seeds, but could get stuck in flight on the next delivery
  or while trying to put away the second box. Some exploratory training
  episodes completed all three deliveries.

```sh
.venv/bin/python train.py train --layout barrier --request-pool 1 2 \
  --action-mode compass --action-cost-mode uniform --action-masking \
  --request-features --drones 1 --start-mode random --target-deliveries 3 \
  --max-steps 500 --total-timesteps 500000 --seed 42 --exploration-fraction 0.04 \
  --eval-freq 5000 --record-every 25 --output-dir runs/one-drone-barrier-rear-k3
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-barrier-rear-k3/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-barrier-rear-k3 \
  --model best --request-boxes 1 2 --episodes 10 --seed 100000
.venv/bin/python train.py evaluate runs/one-drone-barrier-rear-k3 \
  --model best --request-boxes 1 2 --episodes 1 --seed 10042 --render --delay 0.15 --trace
```

## Barrier run with task target features

- Keep the barrier map and training settings. Add `--task-target-features`
  to show the drone its current task phase and the offset to the relevant
  target: a requested box when empty, the goal when carrying a requested
  box, or an available storage cell when carrying another box.
- Compare deliveries and full success on the same 10 fresh seeds for each
  initial request. The rewards and action rules stay the same.
- Result: Neither box reached three deliveries on the fresh-seed check
  (0/10 each). The regular evaluation peaked at 1.0 delivery per episode
  and finished at 1.0. The original barrier run reached 1.4 at 490,000 and
  500,000 steps, so it is the stronger candidate for a longer run.

```sh
.venv/bin/python train.py train --layout barrier --request-pool 1 2 \
  --action-mode compass --action-cost-mode uniform --action-masking \
  --request-features --task-target-features --drones 1 --start-mode random \
  --target-deliveries 3 --max-steps 500 --total-timesteps 500000 \
  --seed 42 --exploration-fraction 0.04 --eval-freq 5000 --record-every 25 \
  --output-dir runs/one-drone-barrier-task-target-k3
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-barrier-task-target-k3/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-barrier-task-target-k3 \
  --model best --request-boxes 1 2 --episodes 10 --seed 100000
.venv/bin/python train.py evaluate runs/one-drone-barrier-task-target-k3 \
  --model best --request-boxes 1 2 --episodes 1 --seed 10042 --render --delay 0.15 --trace
```

## Longer barrier run

- Repeat the original barrier setup for 1,000,000 steps with the same seed.
  Use an exploration fraction of 0.02 to keep the 20,000-step decay.
- Compare success and deliveries across checkpoints and repeat the paired
  10-seed evaluation for each rear box at the best checkpoint.
- Result: `best_model.zip` at 575,000 steps completed all three deliveries on
  all five checkpoint seeds, averaging 47.2 actions.
  The final checkpoint at 1,000,000 steps averaged 1.4 deliveries and 0%
  success, so the best checkpoint is the one to use for the demo.
- Fresh-seed evaluation of the best checkpoint (seeds 100000–100009):
  **10/10** successes with box 1 requested first and **10/10** with box 2 on
  the same seeds. Playback showed direct routes over the barrier.

```sh
.venv/bin/python train.py train --layout barrier --request-pool 1 2 \
  --action-mode compass --action-cost-mode uniform --action-masking \
  --request-features --drones 1 --start-mode random --target-deliveries 3 \
  --max-steps 500 --total-timesteps 1000000 --seed 42 --exploration-fraction 0.02 \
  --eval-freq 5000 --record-every 25 --output-dir runs/one-drone-barrier-rear-k3-long
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-barrier-rear-k3-long/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-barrier-rear-k3-long \
  --model best --request-boxes 1 2 --episodes 10 --seed 100000
.venv/bin/python train.py evaluate runs/one-drone-barrier-rear-k3-long \
  --model best --request-boxes 1 2 --episodes 1 --seed 10042 --render --delay 0.15 --trace
```

## Barrier run with all five boxes

- One drone and one active request. Rear boxes 1–2 and barrier-row boxes
  3–5 were eligible for initial and subsequent requests. Kept K = 3,
  N = 500, 1,000,000 training steps, and seed 42.
- `best_model.zip` at 925,000 steps completed all three deliveries on all
  five checkpoint seeds, averaging 47.8 steps. The final checkpoint
  averaged 1.8 deliveries and succeeded on 1/5 seeds.
- The best checkpoint reached **10/10 successes for each of the five
  starting boxes** on paired fresh seeds 100000–100009. All 50 episodes
  finished in 20–54 steps.
- Forced playback on seed 10042 with box 1 first took 354 steps. The drone
  waited 309 steps next to the goal while carrying the third requested box,
  then moved west and delivered.

```sh
.venv/bin/python train.py train --layout barrier --request-pool 1 2 3 4 5 \
  --action-mode compass --action-cost-mode uniform --action-masking \
  --request-features --drones 1 --start-mode random --target-deliveries 3 \
  --max-steps 500 --total-timesteps 1000000 --seed 42 --exploration-fraction 0.02 \
  --eval-freq 5000 --record-every 25 --output-dir runs/one-drone-barrier-all-boxes-k3
```

```sh
.venv/bin/tensorboard --logdir runs/one-drone-barrier-all-boxes-k3/tensorboard
.venv/bin/python train.py evaluate runs/one-drone-barrier-all-boxes-k3 \
  --model best --request-boxes 1 2 3 4 5 --episodes 10 --seed 100000
.venv/bin/python train.py evaluate runs/one-drone-barrier-all-boxes-k3 \
  --model best --request-boxes 1 2 3 4 5 --episodes 1 --seed 10042 --render --delay 0.15 --trace
```

## Two-drone barrier run

- Use the same 3×5 barrier with two shared delivery tables in the bottom
  corners. Start two drones and keep two distinct requests active across
  all five boxes. Each delivery frees a request slot for another box.
- Keep masked compass actions, uniform costs, and request features. A
  single DQN now chooses among 64 joint actions. Keep K = 3 team deliveries,
  N = 500 joint steps, and the previous 1,000,000-step training budget.
- The best checkpoint at 975,000 steps completed all three deliveries on
  **3/5** checkpoint seeds and averaged 2.4 deliveries. The evaluation at
  1,000,000 steps dropped to **0/5**, averaging 0.8 deliveries.
- On 20 fresh seeds (100000–100019), the best checkpoint succeeded on
  **3/20** and averaged 1.55 deliveries. The saved final model succeeded
  on **1/20** and averaged 1.20.
- Playback seed 100000 timed out after two deliveries. At the end, one
  drone moved back and forth while the other repeatedly picked up and put
  down the same box. On seed 100009, both drones contributed to three
  deliveries in 39 steps.

```sh
.venv/bin/python train.py train --layout barrier-two-goals \
  --drones 2 --request-pool 1 2 3 4 5 \
  --action-mode compass --action-cost-mode uniform --action-masking \
  --request-features --start-mode random --target-deliveries 3 \
  --max-steps 500 --total-timesteps 1000000 --seed 42 --exploration-fraction 0.02 \
  --eval-freq 5000 --record-every 25 --output-dir runs/two-drone-barrier-k3
```

```sh
.venv/bin/tensorboard --logdir runs/two-drone-barrier-k3/tensorboard
.venv/bin/python train.py evaluate runs/two-drone-barrier-k3 \
  --model best --episodes 20 --seed 100000
.venv/bin/python train.py evaluate runs/two-drone-barrier-k3 \
  --model best --episodes 1 --seed 100009 --render --delay 0.15 --trace
```

## Two-drone barrier with normalized coordinates

Repeat the two-drone barrier run with `--normalize-coordinates`. On the
three-column, five-row map, both drones and all five boxes report `x / 2`
and `y / 4`. This puts absolute positions on the same scale as the existing
request offsets. Compare the best and final checkpoints on the same 20 seeds
(100000–100019) used for the raw-coordinate run.

| Coordinates | Checkpoint | Successes on 20 comparison seeds | Mean deliveries |
|---|---|---:|---:|
| Raw | Best at 975,000 steps | 3/20 | 1.55 |
| Normalized | Best at 635,000 steps | 0/20 | 0.75 |
| Raw | Final at 1,000,000 steps | 1/20 | 1.20 |
| Normalized | Final at 1,000,000 steps | 0/20 | 1.05 |

The normalized best checkpoint completed three deliveries on two of the five
checkpoint-selection seeds. Neither normalized checkpoint completed three
deliveries on the 20 comparison seeds. With training seed 42, raw coordinates
gave better results on both measures.

```sh
.venv/bin/python train.py train --layout barrier-two-goals \
  --drones 2 --request-pool 1 2 3 4 5 \
  --action-mode compass --action-cost-mode uniform --action-masking \
  --request-features --normalize-coordinates --start-mode random --target-deliveries 3 \
  --max-steps 500 --total-timesteps 1000000 --seed 42 --exploration-fraction 0.02 \
  --eval-freq 5000 --record-every 25 --output-dir runs/two-drone-barrier-k3-normalized
```

## Planned two-drone barrier run with K = 8

- Repeat the raw-coordinate two-drone run with a target of eight team
  deliveries. Keep the two active requests, all five eligible boxes, the
  500-step episode limit, and the 1,000,000-step training budget.
- Evaluate the best checkpoint on the same 20 seeds (100000–100019).
  Record mean deliveries and the fractions reaching at least 3 and at
  least 8. The three-delivery threshold matches the earlier run.

```sh
.venv/bin/python train.py train --layout barrier-two-goals \
  --drones 2 --request-pool 1 2 3 4 5 \
  --action-mode compass --action-cost-mode uniform --action-masking \
  --request-features --start-mode random --target-deliveries 8 \
  --max-steps 500 --total-timesteps 1000000 --seed 42 --exploration-fraction 0.02 \
  --eval-freq 5000 --record-every 25 --output-dir runs/two-drone-barrier-k8
```

```sh
.venv/bin/tensorboard --logdir runs/two-drone-barrier-k8/tensorboard
.venv/bin/python train.py evaluate runs/two-drone-barrier-k8 \
  --model best --episodes 20 --seed 100000
.venv/bin/python train.py evaluate runs/two-drone-barrier-k8 \
  --model best --episodes 1 --seed 100009 --render --delay 0.15 --trace
```

## Two-drone joint action masking run

- Repeat the raw-coordinate K = 3 run with `--joint-action-masking`.
  Filter action pairs that send both drones to the same position at the
  same altitude, including moves into a drone that stays put, or that
  make the drones swap positions. Allow a drone to follow another into a
  cell it vacates. DQN still scores 64 joint actions.
- On the five TensorBoard evaluation seeds, the best joint-mask checkpoint
  (285,000 steps) averaged 2.2 deliveries and succeeded on 2/5. The last
  scheduled evaluation averaged 1.6 deliveries and succeeded on 1/5.

Both runs used training seed 42. The saved models were evaluated greedily on
the same 20 fresh seeds (100000–100019).

| Mask | Checkpoint | Successes | Mean deliveries |
|---|---|---:|---:|
| Per-drone | Best at 975,000 steps | 3/20 | 1.55 |
| Joint | Best at 285,000 steps | 1/20 | 1.55 |
| Per-drone | Final at 1,000,000 steps | 1/20 | 1.20 |
| Joint | Final at 1,000,000 steps | 1/20 | 0.75 |

With the joint mask, the best checkpoint finished exactly two deliveries in
11 episodes, compared with 7 for the original mask. It reached the target in
fewer episodes despite the same mean delivery count. Its successful episode
on seed 100001 took 94 steps.

```sh
.venv/bin/python train.py train --layout barrier-two-goals \
  --drones 2 --request-pool 1 2 3 4 5 \
  --action-mode compass --action-cost-mode uniform --action-masking --joint-action-masking \
  --request-features --start-mode random --target-deliveries 3 \
  --max-steps 500 --total-timesteps 1000000 --seed 42 --exploration-fraction 0.02 \
  --eval-freq 5000 --record-every 25 --output-dir runs/two-drone-barrier-k3-joint-mask
```

```sh
.venv/bin/tensorboard --logdir runs/two-drone-barrier-k3-joint-mask/tensorboard
.venv/bin/python train.py evaluate runs/two-drone-barrier-k3-joint-mask \
  --model best --episodes 20 --seed 100000
.venv/bin/python train.py evaluate runs/two-drone-barrier-k3-joint-mask \
  --model best --episodes 1 --seed 100001 --render --delay 0.15 --trace
```

## Evaluation protocol from here on

Runs above selected `best_model.zip` from five evaluation episodes and used
training seed 42 only, so small differences between them (for example 3/20
vs 1/20) are within run-to-run noise. They are not rerun. From this point:

- Checkpoint evaluation uses **20** fixed seeds (10042–10061), the new
  `--eval-episodes` default, so `best_model.zip` is chosen on 20 episodes.
- Each setting is trained with **three seeds (42, 43, 44)**. Report the mean
  and range over seeds of mean deliveries and success on the 20 fresh seeds
  (100000–100019) for the best and the final checkpoint.

## Two-drone barrier with tuned (Double) DQN

- Question: Do stronger DQN settings than the Stable-Baselines3 defaults
  improve two-drone learning and stop the collapse after the best checkpoint?
- Settings changed from the raw-coordinate two-drone K = 3 run (per-drone
  mask): Q-network 256×256 instead of 64×64; Double DQN targets; learning rate
  2.5e-4 decaying linearly to 0 instead of a constant 1e-4; batch 128 instead
  of 32; target network copied every 2,000 steps instead of 10,000; 20,000
  random valid steps before learning instead of 100; exploration over 15% of
  training (150,000 steps) instead of 2%. Evaluation every 10,000 steps.
- These changes are tested together. Observation and rewards are unchanged,
  so this separates algorithm settings from the per-drone task assignment
  planned next.
- Request pool: all five boxes, two active requests (same as the earlier
  two-drone runs).
- Result: All three seeds learned the task. Evaluation success on the 20
  checkpoint seeds first reached 100% at 520,000 (seed 42), 540,000 (seed 43)
  and 450,000 steps (seed 44), and was 100% at every evaluation from about
  700,000 steps to the end. No seed collapsed at the end of training.

| Setting | Checkpoint | Successes on 20 fresh seeds (per seed) | Mean episode length |
|---|---|---:|---:|
| Default DQN, seed 42 | Best | 3/20 | – |
| Default DQN, seed 42 | Final | 1/20 | – |
| Tuned Double DQN, seeds 42/43/44 | Best | 20/20, 20/20, 20/20 | 18.5, 16.9, 17.7 |
| Tuned Double DQN, seeds 42/43/44 | Final | 20/20, 20/20, 20/20 | 17.5, 16.65, 17.0 |

- Conclusion: The two-drone failure was mainly caused by the default DQN
  settings, not by the task or the observation. The changes were tested
  together, so which settings mattered most is still open.

```sh
for seed in 42 43 44; do
  .venv/bin/python train.py train --layout barrier-two-goals \
    --drones 2 --request-pool 1 2 3 4 5 \
    --action-mode compass --action-cost-mode uniform --action-masking \
    --request-features --start-mode random --target-deliveries 3 \
    --max-steps 500 --total-timesteps 1000000 --seed $seed --exploration-fraction 0.15 \
    --net-arch 256 256 --double-dqn --learning-rate 2.5e-4 --lr-schedule linear \
    --batch-size 128 --target-update-interval 2000 --learning-starts 20000 \
    --eval-freq 10000 --record-every 25 \
    --output-dir runs/two-drone-barrier-k3-tuned-s$seed &
done
wait
```

```sh
.venv/bin/tensorboard --logdir runs --reload_multifile true
for seed in 42 43 44; do for model in best final; do
  echo "seed $seed $model"
  .venv/bin/python train.py evaluate runs/two-drone-barrier-k3-tuned-s$seed \
    --model $model --episodes 20 --seed 100000 | grep -E "^Episode" | \
    awk -F"'deliveries': " '/True/{s++} {split($2,a,","); d+=a[1]} END{print s+0"/20 success, mean deliveries "d/NR}'
done; done
```

## Two-drone barrier K = 8 with tuned Double DQN

- Question: Do the tuned settings that solved K = 3 also handle eight team
  deliveries, where the drones must put boxes back and requests keep changing
  during an episode?
- Settings: Identical to the tuned K = 3 run (all five boxes, two active
  requests, N = 500, 1,000,000 steps, seeds 42/43/44) except K = 8. The budget
  stays at 1,000,000 so the learning-rate decay and exploration schedule match
  the K = 3 run and the default-settings K = 8 run.
- Baseline: The default-settings K = 8 run (`runs/two-drone-barrier-k8`, seed
  42, 5 evaluation episodes) on the 20 fresh seeds: best checkpoint 0/20
  reaching 8 and 1/20 reaching 3 deliveries, mean 1.0 deliveries; final
  checkpoint 0/20 reaching 8 and 1/20 reaching 3, mean 1.35.
- Report: successes (8 deliveries), episodes reaching at least 3, mean
  deliveries and mean length on the 20 fresh seeds for best and final models.

```sh
for seed in 42 43 44; do
  .venv/bin/python train.py train --layout barrier-two-goals \
    --drones 2 --request-pool 1 2 3 4 5 \
    --action-mode compass --action-cost-mode uniform --action-masking \
    --request-features --start-mode random --target-deliveries 8 \
    --max-steps 500 --total-timesteps 1000000 --seed $seed --exploration-fraction 0.15 \
    --net-arch 256 256 --double-dqn --learning-rate 2.5e-4 --lr-schedule linear \
    --batch-size 128 --target-update-interval 2000 --learning-starts 20000 \
    --eval-freq 10000 --record-every 25 \
    --output-dir runs/two-drone-barrier-k8-tuned-s$seed \
    > runs/two-drone-barrier-k8-tuned-s$seed.log 2>&1 &
done
wait
```

```sh
tail -f runs/two-drone-barrier-k8-tuned-s42.log
.venv/bin/tensorboard --logdir runs
for seed in 42 43 44; do for model in best final; do
  printf "seed $seed $model: "
  .venv/bin/python train.py evaluate runs/two-drone-barrier-k8-tuned-s$seed \
    --model $model --episodes 20 --seed 100000 | grep -E "^Episode" | \
    awk -F"'deliveries': " '/True/{s++} {split($2,a,","); d+=a[1]; if(a[1]>=3)t++} END{print s+0"/20 reach 8, "t+0"/20 reach 3, mean deliveries "d/NR}'
done; done
```

- Result (20 fresh seeds 100000–100019):

| Seed | Checkpoint | Reach 8 | Reach ≥ 3 | Mean deliveries | Mean length |
|---|---|---:|---:|---:|---:|
| 42 | Best | 19/20 | 20/20 | 7.95 | 93.7 |
| 42 | Final | 20/20 | 20/20 | 8.00 | 72.8 |
| 43 | Best | 19/20 | 20/20 | 7.95 | 104.7 |
| 43 | Final | 4/20 | 20/20 | 6.90 | 452.4 |
| 44 | Best | 17/20 | 20/20 | 7.65 | 130.8 |
| 44 | Final | 10/20 | 20/20 | 7.45 | 367.8 |

- Conclusion: The tuned settings take K = 8 from 0/20 to 55/60 successes with
  the best checkpoints. Training was not fully stable at 1,000,000 steps:
  two of the three final models often deliver most boxes and then get stuck
  until the 500-step limit. Use the best checkpoint; a larger task should get
  a larger budget.

## 5×7 warehouse, two drones, K = 8

- Layout `--layout warehouse-5x7` (top row first; `X` box, `.` aisle,
  `g` delivery table):

```text
X.X.X
.....
XXXXX
.....
XXXXX
.....
g.g.g
```

- 13 boxes: three rear boxes (IDs 1–3) behind two full barrier rows (IDs
  4–8 and 9–13), three delivery tables at the bottom. All 13 boxes are
  requestable (no `--request-pool`). The flight level is empty, as before.
- Question: Do the tuned settings scale from the 3×5 barrier (5 boxes,
  2 tables) to a map 2.3 times larger with 13 boxes and longer routes?
  This keeps two drones and two active requests, so only the map changes;
  a third drone is the following step.
- Settings: as the tuned K = 8 run, with these changes for the larger task:
  2,000,000 training steps instead of 1,000,000 (K = 8 was not fully stable
  at 1,000,000 on the small map); exploration fraction 0.1 (200,000 steps
  instead of 150,000); evaluation every 20,000 steps to limit evaluation
  time. Network, Double DQN, learning rate 2.5e-4 with linear decay,
  batch 128, target update 2,000, 20,000 warm-up steps, N = 500 and seeds
  42/43/44 unchanged.

```sh
for seed in 42 43 44; do
  .venv/bin/python train.py train --layout warehouse-5x7 --drones 2 \
    --action-mode compass --action-cost-mode uniform --action-masking \
    --request-features --start-mode random --target-deliveries 8 \
    --max-steps 500 --total-timesteps 2000000 --seed $seed --exploration-fraction 0.1 \
    --net-arch 256 256 --double-dqn --learning-rate 2.5e-4 --lr-schedule linear \
    --batch-size 128 --target-update-interval 2000 --learning-starts 20000 \
    --eval-freq 20000 --record-every 25 \
    --output-dir runs/warehouse-5x7-2drones-k8-s$seed \
    > runs/warehouse-5x7-2drones-k8-s$seed.log 2>&1 &
done
wait
```

```sh
for seed in 42 43 44; do for model in best final; do
  printf "seed $seed $model: "
  .venv/bin/python train.py evaluate runs/warehouse-5x7-2drones-k8-s$seed \
    --model $model --episodes 20 --seed 100000 | grep -E "^Episode" | \
    awk -F"'deliveries': " '/True/{s++} {split($2,a,","); d+=a[1]; if(a[1]>=3)t++} END{print s+0"/20 reach 8, "t+0"/20 reach 3, mean deliveries "d/NR}'
done; done
.venv/bin/python train.py evaluate runs/warehouse-5x7-2drones-k8-s42 \
  --model best --episodes 1 --seed 100000 --render --delay 0.2 --trace
```

- Result: Failure on all three seeds. Evaluation success stayed at 0% for
  the whole 2,000,000 steps; evaluation deliveries stayed between 0 and 1 per
  episode (seed 42 peaked at 1.0, seed 43 at 0.75, seed 44 at 0.85) without
  an upward trend after about 200,000 steps. During exploration the drones
  made 0.5–2.5 deliveries per training episode, so rewards were reached,
  but the greedy policy never improved on that. On the 20 fresh seeds the
  best checkpoints averaged 0.55, 0.60 and 0.75 deliveries, with 0/20
  episodes reaching three deliveries on every seed.
- Interpretation: The settings that solved the 3×5 map do not scale to a map
  with 2.3 times the cells, 13 boxes and roughly twice as long delivery
  trips. With only a +10 reward at the end of each trip, the learning signal
  is too sparse for the longer routes.

## Potential-based reward shaping

- Question: Does a dense, policy-preserving shaping reward fix the sparse
  learning signal that made the 5×7 map fail?
- Shaping (`--reward-shaping`, wrapper `PotentialShaping`, training
  environment only): each step adds F = γ·Φ(s') − Φ(s) with γ = 0.99 and
  Φ(s) = −0.1 · Σ remaining task distance over the drones (Ng et al., 1999:
  this does not change the optimal policy, and loops cannot be exploited).
  Remaining distance is Manhattan distance in x/y; altitude is ignored
  because the flight level is open:
  - empty drone: to its requested box plus from that box to the nearest
    table (so picking up the box does not lower Φ). Requests not already
    carried are assigned to the empty drones with the smallest total
    distance, so two drones are not both rewarded for the same box;
  - carrying a requested box: to the nearest table;
  - carrying any other box: to the nearest free storage cell.
  Φ = 0 on terminal (successful) states. Evaluation, `best_model.zip`
  selection and all reported rewards stay unshaped, so results remain
  comparable with the runs above.
- Known side effect: when a drone's task changes after a delivery or after
  putting a box away, Φ drops once by 0.1 per cell to the next target
  (about −1 at most here, against +10 for a delivery).

### Check on the 3×5 barrier map (K = 8)

- Setting: the tuned K = 8 run with shaping, seed 42, 300,000 steps.
  Exploration fraction 0.5 keeps the 150,000-step exploration of the
  1,000,000-step reference; the learning rate decays over 300,000 steps
  instead of 1,000,000, so the comparison is only approximate.
- Reference (unshaped, seed 42) evaluation deliveries: 0.7 at 50,000,
  0.85 at 100,000, 0.95 at 150,000, 1.35 at 200,000, 2.1 at 250,000 and
  2.2 at 300,000 steps; 0% success throughout.
- Pass criterion: shaping does not learn slower than the reference.
- Result: Passed. Evaluation deliveries were 1.0 at 150,000, 1.45 at
  200,000, 2.35 at 250,000 and 2.95 at 300,000 steps, at or above the
  reference at every comparison point (2.95 vs 2.2 at 300,000). On the 20
  fresh seeds the final model averaged 2.75 deliveries (11/20 reaching 3,
  0/20 reaching 8) and the best model 2.45 (8/20 reaching 3, 1/20
  reaching 8). The check was too short for full K = 8 success, which the
  unshaped run first reached much later.

```sh
.venv/bin/python train.py train --layout barrier-two-goals \
  --drones 2 --request-pool 1 2 3 4 5 \
  --action-mode compass --action-cost-mode uniform --action-masking \
  --request-features --start-mode random --target-deliveries 8 \
  --max-steps 500 --total-timesteps 300000 --seed 42 --exploration-fraction 0.5 \
  --net-arch 256 256 --double-dqn --learning-rate 2.5e-4 --lr-schedule linear \
  --batch-size 128 --target-update-interval 2000 --learning-starts 20000 \
  --eval-freq 10000 --reward-shaping --shaping-scale 0.1 \
  --output-dir runs/two-drone-barrier-k8-shaped-check-s42
```

### 5×7 warehouse with shaping (two drones, K = 8)

- Settings identical to the failed 5×7 run; the only change is
  `--reward-shaping --shaping-scale 0.1`. Three seeds, 2,000,000 steps.

```sh
for seed in 42 43 44; do
  .venv/bin/python train.py train --layout warehouse-5x7 --drones 2 \
    --action-mode compass --action-cost-mode uniform --action-masking \
    --request-features --start-mode random --target-deliveries 8 \
    --max-steps 500 --total-timesteps 2000000 --seed $seed --exploration-fraction 0.1 \
    --net-arch 256 256 --double-dqn --learning-rate 2.5e-4 --lr-schedule linear \
    --batch-size 128 --target-update-interval 2000 --learning-starts 20000 \
    --eval-freq 20000 --record-every 25 --reward-shaping --shaping-scale 0.1 \
    --output-dir runs/warehouse-5x7-2drones-k8-shaped-s$seed \
    > runs/warehouse-5x7-2drones-k8-shaped-s$seed.log 2>&1 &
done
wait
```

- Result: Stopped early at about 1,100,000 of 2,000,000 steps, because
  evaluation deliveries had not improved for several hundred thousand
  steps and two seeds were getting worse. Every evaluation episode ran to
  the 500-step limit; no seed reached eight deliveries at any checkpoint.
  No `final_model.zip` exists for these runs.

| Seed | Best checkpoint | Peak eval deliveries | Fresh seeds: mean deliveries | Reach ≥ 3 | Reach 8 | Unshaped best, fresh mean |
|---|---|---:|---:|---:|---:|---:|
| 42 | 460,000 | 1.05 | 0.50 | 0/20 | 0/20 | 0.55 |
| 43 | 600,000 | 1.95 | 1.20 | 2/20 | 0/20 | 0.60 |
| 44 | 220,000 | 0.75 | 0.70 | 1/20 | 0/20 | 0.75 |

- Training reward (shaped) for seeds 42 and 44 fell after about 400,000
  steps (seed 42 from 8.0 to −1.7), long after exploration had ended at
  200,000, so the greedy policies got worse during training rather than
  just learning slowly.
- Conclusion: Shaping helped only partly. Seed 43 doubled its fresh-seed
  deliveries (1.20 vs 0.60) and was the only seed to complete three
  deliveries; seeds 42 and 44 matched the unshaped run. The 5×7 map
  remains a failure case. Since denser rewards alone did not fix it, the
  remaining limit is more likely the centralized DQN itself: one network
  scoring 64 joint actions over a much larger state (13 boxes, 35 cells).
  Next steps would be per-drone value decomposition (VDN) or a shared
  per-drone network with 8 actions, not more training.

## Planned: 5×7 warehouse, three drones

- Run only after the two-drone 5×7 run works. Add a third drone and a third
  active request (one per table): `--drones 3 --requests 3`. The centralized
  DQN then scores 8³ = 512 joint actions instead of 64. If it fails, the
  per-drone task assignment or a per-drone action split (VDN) are the next
  changes. Proposed budget: 3,000,000 steps, exploration fraction 0.1, the
  network enlarged to 512×512, other settings as the two-drone run.

```sh
for seed in 42 43 44; do
  .venv/bin/python train.py train --layout warehouse-5x7 --drones 3 --requests 3 \
    --action-mode compass --action-cost-mode uniform --action-masking \
    --request-features --start-mode random --target-deliveries 8 \
    --max-steps 500 --total-timesteps 3000000 --seed $seed --exploration-fraction 0.1 \
    --net-arch 512 512 --double-dqn --learning-rate 2.5e-4 --lr-schedule linear \
    --batch-size 128 --target-update-interval 2000 --learning-starts 20000 \
    --eval-freq 20000 --record-every 25 \
    --output-dir runs/warehouse-5x7-3drones-k8-s$seed \
    > runs/warehouse-5x7-3drones-k8-s$seed.log 2>&1 &
done
wait
```

## One drone, all five boxes, three seeds (comparison baseline)

- Question: How reliable is the one-drone barrier result across seeds?
  This is the one-drone DQN reference for the comparison with REINFORCE.
- Settings: identical to "Barrier run with all five boxes" (default DQN
  settings, 1,000,000 steps, K = 3, one request, layout `barrier` with one
  table), but trained with seeds 42, 43 and 44 under the evaluation protocol
  above: 20 checkpoint evaluation episodes, evaluated every 10,000 steps
  instead of 5 episodes every 5,000. The original seed-42 run is kept as it is.

```sh
for seed in 42 43 44; do
  .venv/bin/python train.py train --layout barrier --request-pool 1 2 3 4 5 \
    --action-mode compass --action-cost-mode uniform --action-masking \
    --request-features --drones 1 --start-mode random --target-deliveries 3 \
    --max-steps 500 --total-timesteps 1000000 --seed $seed --exploration-fraction 0.02 \
    --eval-freq 10000 --record-every 25 \
    --output-dir runs/one-drone-barrier-all-boxes-k3-s$seed \
    > runs/one-drone-barrier-all-boxes-k3-s$seed.log 2>&1 &
done
wait
```

- Result (20 fresh seeds 100000–100019):

| Seed | Best checkpoint | Best: successes | Best: mean length | Final: successes | Final: mean deliveries |
|---|---|---:|---:|---:|---:|
| 42 | 940,000 | 20/20 | 52.5 | 6/20 | 2.10 |
| 43 | 970,000 | 12/20 | 268.3 | 12/20 | 2.40 |
| 44 | 990,000 | 20/20 | 92.6 | 18/20 | 2.90 |
| Total | | **52/60** | | **36/60** | |

- Conclusion: The one-drone result depends on the seed. Two of three seeds
  reach 20/20 with the best checkpoint; seed 43 never reached 100% on its
  checkpoint seeds and gets 12/20. All best checkpoints come from the last
  60,000 steps, so the default-settings runs were still learning (or
  unstable) at 1,000,000 steps. The final models are clearly weaker
  (36/60), the same late-training instability seen in the two-drone runs
  before tuning. With the tuned settings, two drones reached 60/60 — the
  one-drone runs here use the untuned defaults, so the difference comes
  from the DQN settings, not from the number of drones.

## Settings for comparing with REINFORCE

To compare another algorithm with these DQN results, keep per comparison:
the environment from the run's `config.json` (layout, drones, K, N = 500,
request queue size, request pool 1–5, compass actions, uniform costs,
+10 delivery reward, random starts), the same observation features and
action masking (or state the difference), the 1,000,000-step training
budget, three training seeds, and evaluation on seeds 100000–100019
(20 episodes, greedy actions, unshaped success rate and mean deliveries).

| Comparison | DQN runs | Layout | Requests |
|---|---|---|---:|
| 1 drone, K = 3 | `one-drone-barrier-all-boxes-k3-s42/43/44` (default DQN settings) | `barrier` (1 table) | 1 |
| 2 drones, K = 3 | `two-drone-barrier-k3-tuned-s42/43/44` | `barrier-two-goals` (2 tables) | 2 |
| 2 drones, K = 8 | `two-drone-barrier-k8-tuned-s42/43/44` | `barrier-two-goals` (2 tables) | 2 |

## Comparison with REINFORCE (K = 3, 100 evaluation seeds)

- Agreed protocol with the REINFORCE runs: same environments as below, K = 3,
  1,000,000 training steps, seeds 42/43/44, greedy evaluation on seeds
  100000–100099 (100 episodes, no forced first box), reporting success rate,
  mean deliveries and mean steps of successful episodes. The first 20 seeds
  (100000–100019) are reported too, for comparison with the rest of this log.
- Main comparison uses the **final 1,000,000-step models**: `best_model.zip`
  is chosen with extra evaluation episodes during training, which REINFORCE
  does not get. Best checkpoints are reported separately.
- All DQN runs use the tuned settings (256×256 network, Double DQN, learning
  rate 2.5e-4 with linear decay, batch 128, target update 2,000, 20,000
  warm-up steps, 15% exploration). One drone is retrained with these
  settings (`one-drone-barrier-k3-tuned-s42/43/44`); the default-settings
  one-drone runs above are not used here. Two drones reuse
  `two-drone-barrier-k3-tuned-s42/43/44`.
- Mean deliveries can be slightly above 3: both drones may deliver on the
  same final step.

```sh
.venv/bin/python train.py evaluate runs/<run> --model final --episodes 100 --seed 100000 --summary
```

One drone (`barrier`, one request):

| Seed | Final: success (100) | Final: mean deliveries | Final: steps of successes | Best: success (100) | Best: steps of successes |
|---|---:|---:|---:|---:|---:|
| 42 | 100/100 | 3.00 | 34.9 | 100/100 | 38.9 |
| 43 | 100/100 | 3.00 | 34.9 | 100/100 | 35.0 |
| 44 | 100/100 | 3.00 | 34.9 | 100/100 | 34.9 |
| All | **300/300** | 3.00 | 34.9 | **300/300** | 36.3 |

With the tuned settings one drone is solved on every seed (the default
settings gave 36/60 final models on 20 seeds). All three final models take
the same 34.9 steps on average, which suggests they converged to the same
(near-shortest) routes. Two drones need about half as many steps (16.9),
so the second drone roughly halves the time for three deliveries.

Two drones (`barrier-two-goals`, two requests):

| Seed | Final: success (100) | Final: mean deliveries | Final: steps of successes | Best: success (100) | Best: steps of successes |
|---|---:|---:|---:|---:|---:|
| 42 | 100/100 | 3.00 | 17.5 | 100/100 | 19.1 |
| 43 | 100/100 | 3.02 | 16.6 | 100/100 | 16.5 |
| 44 | 100/100 | 3.02 | 16.6 | 100/100 | 18.0 |
| All | **300/300** | 3.01 | 16.9 | **300/300** | 17.9 |

On the first 20 seeds every model also succeeded 20/20.

## Ablation: which tuning change fixed two drones?

- Question: The tuned settings changed seven DQN settings at once. Which of
  them are needed, and are the environment design choices (action masking,
  request features, compass actions) still needed with a tuned DQN?
- Setup: Leave one out from the tuned two-drone K = 3 run (barrier-two-goals,
  1,000,000 steps, seeds 42/43/44). The unchanged tuned runs
  (`two-drone-barrier-k3-tuned-s42/43/44`) are the reference.

| Name | Change from the tuned settings |
|---|---|
| A0-all-defaults | every DQN setting back to the Stable-Baselines3 default (64×64, plain DQN, lr 1e-4 constant, batch 32, target update 10,000, 100 warm-up steps, 2% exploration) |
| A1-net-64x64 | network 64×64 |
| A2-no-double-dqn | plain DQN target |
| A3-target-update-10000 | target network copied every 10,000 steps |
| A4-constant-lr-1e-4 | learning rate 1e-4, constant |
| A5-batch-32 | batch 32 |
| A6-exploration-2pct | exploration 2% (20,000 steps), 100 warm-up steps |
| B1-no-action-masking | no action masking (invalid actions cost an extra 0.20, as in the unmasked runs above) |
| B2-no-request-features | no request features |
| B3-rotation-actions | rotation actions (turn left/right, forward) instead of compass moves; 7 actions per drone, 49 joint |

- Measured: success of the final models on seeds 100000–100099, the step of
  the first 100% checkpoint evaluation (learning speed), and the share of
  later checkpoint evaluations that stayed at 100% (stability).
- `experiments/run_ablation.py` trains all 30 runs (six at a time, restartable),
  evaluates them and writes `runs/ablation/report.md`.

```sh
OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python experiments/run_ablation.py --parallel 6
.venv/bin/python experiments/run_ablation.py --report-only   # rebuild the table
```

### Results (finished 2026-12-12)

Success is for the final models on seeds 100000–100099: 100 episodes per
training seed, 300 in total. "First 100%" is the training step of the first
checkpoint evaluation (20 episodes) with 100% success. "Stable" is the share of
later checkpoint evaluations that were also at 100%.

| Configuration | Final success | Per seed | Steps per success | Best-model success | First 100% (k steps) | Stable |
|---|---:|---|---:|---:|---|---:|
| Tuned (reference) | 300/300 | 100, 100, 100 | 16.9 | 300/300 | 520, 540, 450 | 82% |
| A0-all-defaults | 6/300 | 2, 1, 3 | 66.2 | 49/300 | never ×3 | n/a |
| A1-net-64x64 | 299/300 | 100, 100, 99 | 22.2 | 300/300 | 530, 450, 790 | 75% |
| A2-no-double-dqn | 300/300 | 100, 100, 100 | 17.6 | 296/300 | 720, 640, 710 | 85% |
| A3-target-update-10000 | 75/300 | 46, 2, 27 | 227.0 | 263/300 | 440, 450, 450 | 4% |
| A4-constant-lr-1e-4 | 298/300 | 100, 100, 98 | 19.4 | 300/300 | 450, 450, 440 | 66% |
| A5-batch-32 | 283/300 | 93, 93, 97 | 50.5 | 278/300 | 940, 770, 740 | 20% |
| A6-exploration-2pct | 289/300 | 100, 100, 89 | 29.1 | 270/300 | 750, 410, never | 63% |
| B1-no-action-masking | 27/300 | 1, 1, 25 | 41.5 | 29/300 | never ×3 | n/a |
| B2-no-request-features | 131/300 | 36, 40, 55 | 88.2 | 144/300 | never ×3 | n/a |
| B3-rotation-actions | 222/300 | 84, 77, 61 | 103.4 | 206/300 | never ×3 | n/a |

Observations:

- No single DQN setting explains the fix. Putting any one setting back alone
  still gives at least 75/300, and five of the six still give 283/300 or more.
  Putting all of them back together (A0) gives 6/300. The tuning changes
  make up for each other. This matches the old default two-drone runs, which
  also failed.
- The target update interval matters most (A3). These runs reach 100% at
  checkpoints just as fast as the reference, but then do not stay there (4%
  stable). The best checkpoints are good (263/300), but the final models
  collapse to 75/300 and need 227 steps per success. With a target that is
  10,000 steps old, the learned policy keeps swinging.
- Batch size 32 (A5) and 2% exploration (A6) still mostly succeed, but they
  learn more slowly, are less stable, and take longer paths (50 and 29 steps
  instead of 17). One A6 seed never reached a 100% checkpoint.
- Network size (A1), Double DQN (A2) and the learning rate schedule (A4) barely
  change the final result. Without Double DQN the first 100% comes later
  (640–720k instead of 450–540k). With a constant learning rate the first 100%
  comes at the same time, but the runs are less stable afterwards (66% instead
  of 82%). A 64×64 network is enough for this task.
- The environment design choices matter more than any single hyperparameter.
  Without action masking (B1) the agent fails even with tuned DQN (27/300).
  Without request features (B2) it delivers only about two boxes per episode
  (131/300). Rotation actions (B3) partly work (222/300), but no run reached a
  100% checkpoint, and the paths are six times longer (103 steps instead of 17).
- Limitation: three seeds per configuration. Differences of a few episodes
  (A1, A2, A4) are within seed noise. The large drops (A0, A3, B1, B2, B3) are
  consistent across all three seeds.

### Hypotheses and results

The hypotheses were written down before the runs started. The reference
(tuned) result is 300/300 success, first 100% at 450–540k steps, 82% stable,
and 16.9 steps per success.

| Ablation | Change from tuned | Hypothesis (before the run) | Final success | First 100% (k steps) | Stable | Steps per success | Held? | Why |
|---|---|---|---:|---|---:|---:|---|---|
| A0 | all DQN settings back to default | fails like the earlier default run (3/20, one seed) | 6/300 | never | n/a | 66 | **Yes** | fails on all three seeds; confirms that the defaults caused the two-drone failure |
| A1 | network 256×256 → 64×64 | too small for 64 joint actions | 299/300 | 450–790 | 75% | 22 | **No** | about as good as tuned; a 64×64 network is enough |
| A2 | Double DQN → plain DQN | overestimated values cause a collapse at the end of training | 300/300 | 640–720 | 85% | 18 | **No** | no collapse (stability as high as tuned); only learns about 150k steps later |
| A3 | target update 2,000 → 10,000 steps | slow targets give slow, unstable learning | 75/300 | 440–450 | 4% | 227 | **Partly** | unstable: yes, the strongest effect of all, and the final models collapse. Slow: no, it reaches 100% as early as tuned |
| A4 | lr 2.5e-4 decaying → 1e-4 constant | the decay stabilizes the end of training | 298/300 | 440–450 | 66% | 19 | **Partly** | the final result is the same, but there are more dips after the first 100% (66% instead of 82%); a small effect |
| A5 | batch 128 → 32 | noisier gradients | 283/300 | 740–940 | 20% | 51 | **Yes** | slowest to learn, rarely stays at 100%, three times longer routes |
| A6 | exploration 15% / 20k warm-up → 2% / 100 | too little exploration for 64 actions | 289/300 | 410, 750, never | 63% | 29 | **Partly** | two seeds are fine, and one seed never reaches 100% (89/100); seed-dependent |
| B1 | no action masking | still needed with tuned DQN | 27/300 | never | n/a | 42 | **Yes** | tuning cannot replace masking |
| B2 | no request features | still needed with tuned DQN | 131/300 | never | n/a | 88 | **Yes** | about 2 of 3 deliveries; the drones do not know which box is wanted |
| B3 | compass → rotation actions | none written down (implicitly: compass still needed) | 222/300 | never | n/a | 103 | **Yes** | mostly works, but never reaches 100% and takes six times longer routes |

In total, 5 hypotheses held, 3 held partly and 2 did not hold. The two that did
not hold are network size (A1) and Double DQN (A2), the two changes that sound
most important. Here they hardly matter. The plain target update interval
matters much more.

## Template for the next run

```text
Run / output folder:
Question:
Settings changed from the baseline:
Training steps and seed:
Evaluation results (deliveries, success rate, reward):
Observations and next question:
```
