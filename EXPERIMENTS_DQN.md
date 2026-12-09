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

## Template for the next run

```text
Run / output folder:
Question:
Settings changed from the baseline:
Training steps and seed:
Evaluation results (deliveries, success rate, reward):
Observations and next question:
```
