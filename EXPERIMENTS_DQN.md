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

## Template for the next run

```text
Run / output folder:
Question:
Settings changed from the baseline:
Training steps and seed:
Evaluation results (deliveries, success rate, reward):
Observations and next question:
```
