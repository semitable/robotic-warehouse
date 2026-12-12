"""Train and evaluate a centralized, unmasked DQN on the drone warehouse."""

import argparse
import json
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from masked_dqn import DoubleDQN, MaskedDQN, MaskedDQNPolicy
from rware.utils.run_env import make_run_env
from rware.utils.wrappers import CentralizedWarehouse, PotentialShaping


DEMO_LAYOUT = "X.X\n...\n.g."
DEMO_LAYOUTS = {
    "demo": DEMO_LAYOUT,
    "demo-5x5": ".....\n.X.X.\n.....\n.....\n..g..",
    "barrier": "X.X\n...\nXXX\n...\n.g.",
    "barrier-two-goals": "X.X\n...\nXXX\n...\ng.g",
    # 13 boxes: three rear boxes behind two full barrier rows; three tables at the bottom.
    "warehouse-5x7": "X.X.X\n.....\nXXXXX\n.....\nXXXXX\n.....\ng.g.g",
}
MULTI_REQUEST_LAYOUTS = ("tiny", "barrier-two-goals", "warehouse-5x7")


class EpisodeStatistics(gym.Wrapper):
    """Attach delivery and blocking totals to the final info of each episode."""

    def reset(self, **kwargs):
        self.blocked_moves = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.blocked_moves += sum(info["blocked_moves"])
        if terminated or truncated:
            info = dict(info)
            info["deliveries"] = self.unwrapped.deliveries_completed
            info["episode_blocked_moves"] = self.blocked_moves
            info["success"] = terminated
        return observation, reward, terminated, truncated, info


class TrainingRecorder(gym.Wrapper):
    """Save selected training episodes as their reset state and actions."""

    def __init__(self, env, path, record_every):
        super().__init__(env)
        self.path = path
        self.record_every = record_every
        self.episode = 0
        self.total_steps = 0
        self.saved_delivery = False

    def reset(self, *, seed=None, options=None):
        self.seed = seed
        self.rng_state = self.unwrapped.np_random.bit_generator.state if seed is None else None
        self.start_step = self.total_steps
        self.actions = []
        observation, info = self.env.reset(seed=seed, options=options)
        self.episode += 1
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.actions.append(int(action))
        self.total_steps += 1
        if terminated or truncated:
            deliveries = info["deliveries"]
            first_delivery = deliveries > 0 and not self.saved_delivery
            if self.episode == 1 or self.episode % self.record_every == 0 or first_delivery:
                record = {"episode": self.episode, "start_step": self.start_step,
                          "seed": self.seed, "rng_state": self.rng_state,
                          "actions": self.actions, "deliveries": deliveries}
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                self.saved_delivery |= deliveries > 0
        return observation, reward, terminated, truncated, info


def make_env(config, render_mode=None):
    return EpisodeStatistics(CentralizedWarehouse(
        make_run_env(config, render_mode), include_action_mask=config.get("action_masking", False),
        include_request_features=config.get("request_features", False),
        include_task_target_features=config.get("task_target_features", False),
        normalize_coordinates=config.get("normalize_coordinates", False),
        joint_action_masking=config.get("joint_action_masking", False),
    ))


def run_episode(model, env, seed, render=False, delay=0.1, log_every=0, requested_box_id=None):
    def greedy_action(observation):
        action, _ = model.predict(observation, deterministic=True)
        return action

    return play_episode(env, seed, greedy_action, render, delay, log_every, requested_box_id)


def play_episode(env, seed, select_action, render, delay, log_every, requested_box_id=None):
    options = {"requested_box_id": requested_box_id} if requested_box_id is not None else None
    observation, _ = env.reset(seed=seed, options=options)
    total_reward = 0.0
    steps = 0
    if log_every:
        warehouse = env.unwrapped
        poses = [(int(a.x), int(a.y), int(a.z), a.dir.name) for a in warehouse.agents]
        requests = [(box.id, int(box.x), int(box.y)) for box in warehouse.request_queue]
        print(f"  step=0 starts={poses} goals={warehouse.goals} requests={requests}", flush=True)
    if render:
        env.render()
        time.sleep(delay)
    while True:
        action = int(select_action(observation))
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if log_every and (steps == 1 or steps % log_every == 0 or terminated or truncated):
            actions = env.env.joint_to_agent_actions(int(action))
            action_names = ", ".join(env.unwrapped.action_type(a).name for a in actions)
            positions = [(int(a.x), int(a.y), int(a.z)) for a in env.unwrapped.agents]
            print(f"  step={steps} actions=({action_names}) positions={positions} "
                  f"reward={total_reward:.2f} deliveries={env.unwrapped.deliveries_completed}",
                  flush=True)
        if render:
            env.render()
            time.sleep(delay)
        if terminated or truncated:
            return {
                "reward": total_reward,
                "length": steps,
                "deliveries": info["deliveries"],
                "blocked_moves": info["episode_blocked_moves"],
                "success": info["success"],
            }


class TrainingMetrics(BaseCallback):
    """Log episode totals and periodically evaluate on separate fixed seeds."""

    def __init__(self, eval_envs, eval_freq, eval_episodes, eval_seed, output_dir):
        super().__init__()
        self.eval_envs = eval_envs
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.eval_seed = eval_seed
        self.output_dir = output_dir
        self.best_reward = -float("inf")

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.logger.record_mean("warehouse/deliveries", info["deliveries"])
                self.logger.record_mean("warehouse/blocked_moves", info["episode_blocked_moves"])
                self.logger.record_mean("warehouse/success", float(info["success"]))

        if self.n_calls % self.eval_freq == 0:
            for prefix, env in self.eval_envs.items():
                results = [run_episode(self.model, env, self.eval_seed + i)
                           for i in range(self.eval_episodes)]
                means = {key: float(np.mean([r[key] for r in results])) for key in results[0]}
                for key, value in means.items():
                    self.logger.record(f"{prefix}/{key}", value)
                print(f"{prefix} at {self.num_timesteps} steps: "
                      f"reward={means['reward']:.2f}, "
                      f"deliveries={means['deliveries']:.2f}, success={means['success']:.0%}")
                if prefix == "evaluation" and means["reward"] > self.best_reward:
                    self.best_reward = means["reward"]
                    self.model.save(self.output_dir / "best_model")
            self.logger.dump(self.num_timesteps)
        return True


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def exploration_fraction(value):
    fraction = float(value)
    if not 0 < fraction <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return fraction


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start_modes = ("random", "easy", "adjacent", "two-step", "across-corridor")
    train = sub.add_parser("train", help="train a new DQN")
    train.add_argument("--total-timesteps", type=positive_int, default=200_000)
    train.add_argument("--exploration-fraction", type=exploration_fraction, default=0.1,
                       help="fraction of training over which exploration decreases (default: 0.1)")
    train.add_argument("--drones", type=int, choices=(1, 2, 3), default=1,
                       help="number of drones (default: 1)")
    train.add_argument("--layout", choices=("tiny", *DEMO_LAYOUTS), default="tiny",
                       help="tiny, barrier-two-goals and warehouse-5x7 use two active requests on random starts")
    train.add_argument("--requests", type=positive_int,
                       help="active requests at a time (default: 2 on multi-request layouts, otherwise 1)")
    train.add_argument("--request-pool", type=positive_int, nargs="+",
                       help="limit requests to these box IDs on random starts")
    train.add_argument("--action-mode", choices=("rotation", "compass"), default="rotation",
                       help="compass uses direct north, south, west and east moves")
    train.add_argument("--action-cost-mode", choices=("standard", "uniform"), default="standard",
                       help="uniform charges a base cost of 0.01 for every action")
    train.add_argument("--action-masking", action="store_true",
                       help="mask invalid actions in DQN and disable the extra invalid-action penalty")
    train.add_argument("--joint-action-masking", action="store_true",
                       help="enable action masking and exclude simultaneous movement conflicts")
    train.add_argument("--request-features", action="store_true",
                       help="include the offset to the requested box and whether the drone carries it")
    train.add_argument("--normalize-coordinates", action="store_true",
                       help="scale absolute drone and box x/y positions to [0, 1] on each axis")
    train.add_argument("--task-target-features", action="store_true",
                       help="include the direction and phase for pickup, delivery, or unloading")
    train.add_argument("--start-mode", choices=start_modes, default="random",
                       help="across-corridor starts loaded on the aisle opposite the requested shelf")
    train.add_argument("--target-deliveries", type=positive_int,
                       help="team deliveries to end an episode (defaults to 1 with one request, otherwise 3)")
    train.add_argument("--max-steps", type=positive_int, default=500, help="N")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--eval-freq", type=positive_int, default=10_000)
    train.add_argument("--eval-episodes", type=positive_int, default=20,
                       help="fixed seeds per checkpoint evaluation; also selects best_model (default: 20)")
    hyper = train.add_argument_group("DQN hyperparameters (defaults match Stable-Baselines3)")
    hyper.add_argument("--net-arch", type=positive_int, nargs="+", default=[64, 64],
                       help="hidden layer sizes of the Q-network (default: 64 64)")
    hyper.add_argument("--learning-rate", type=float, default=1e-4)
    hyper.add_argument("--lr-schedule", choices=("constant", "linear"), default="constant",
                       help="linear decays the learning rate to zero by the end of training")
    hyper.add_argument("--batch-size", type=positive_int, default=32)
    hyper.add_argument("--buffer-size", type=positive_int, default=1_000_000)
    hyper.add_argument("--learning-starts", type=int, default=100,
                       help="random valid actions before the first update (default: 100)")
    hyper.add_argument("--target-update-interval", type=positive_int, default=10_000,
                       help="environment steps between target-network copies (default: 10000)")
    hyper.add_argument("--double-dqn", action="store_true",
                       help="select next actions with the online network")
    hyper.add_argument("--gamma", type=float, default=0.99, help="discount factor (default: 0.99)")
    train.add_argument("--reward-shaping", action="store_true",
                       help="add potential-based shaping toward each drone's task target (training only)")
    train.add_argument("--shaping-scale", type=float, default=0.1,
                       help="shaping reward per cell of remaining task distance (default: 0.1)")
    train.add_argument("--record-every", type=positive_int,
                       help="record the first episode, first episode with a delivery, and every Nth episode")
    train.add_argument("--output-dir", type=Path, default=None)
    evaluate = sub.add_parser("evaluate", help="run a saved model")
    evaluate.add_argument("run_dir", type=Path, help="directory created by the train command")
    evaluate.add_argument("--model", choices=("best", "final"), default="final")
    evaluate.add_argument("--start-mode", choices=start_modes,
                          help="override the start mode saved in the run configuration")
    evaluate.add_argument("--episodes", type=positive_int, default=5)
    evaluate.add_argument("--seed", type=int, default=100_000)
    evaluate.add_argument("--summary", action="store_true",
                          help="print only success rate, mean deliveries and mean steps of successful "
                               "episodes (also for the first 20 seeds when running more)")
    evaluate.add_argument("--request-boxes", type=positive_int, nargs="+",
                          help="evaluate each box ID as the initial request on the same seeds")
    replay = sub.add_parser("replay", help="list or play recorded training episodes")
    replay.add_argument("run_dir", type=Path, help="directory created with train --record-every")
    replay.add_argument("--episodes", type=positive_int, nargs="+",
                        help="training episode numbers to play (omit to list available episodes)")
    for playback in (evaluate, replay):
        playback.add_argument("--render", action="store_true", help="open the warehouse viewer")
        playback.add_argument("--delay", type=float, default=0.1,
                              help="seconds to display the initial state and each step")
        playback.add_argument("--trace", action="store_true", help="print every action instead of every 25 steps")
    args = parser.parse_args()
    if args.command in ("evaluate", "replay") and not 0 <= args.delay < float("inf"):
        sub.choices[args.command].error("--delay must be a finite, non-negative number")
    if args.command == "train":
        args.action_masking |= args.joint_action_masking
        if not 0 < args.gamma <= 1:
            train.error("--gamma must be greater than 0 and at most 1")
        if not 0 < args.shaping_scale < float("inf"):
            train.error("--shaping-scale must be a positive number")
        if not 0 < args.learning_rate < float("inf"):
            train.error("--learning-rate must be a positive number")
        loaded_start = args.start_mode != "random"
        if args.layout in DEMO_LAYOUTS and args.start_mode == "across-corridor":
            train.error(f"--layout {args.layout} has no suitable across-corridor starts")
        if loaded_start and args.request_pool is not None:
            train.error("--request-pool requires --start-mode random")
        two_requests = not loaded_start and args.layout in MULTI_REQUEST_LAYOUTS
        if args.requests is not None and loaded_start:
            train.error("--requests requires --start-mode random")
        args.request_queue_size = args.requests or (2 if two_requests else 1)
        if args.target_deliveries is None:
            args.target_deliveries = 3 if two_requests else 1
        if loaded_start and (args.drones != 1 or args.target_deliveries != 1):
            train.error(f"--start-mode {args.start_mode} requires --drones 1 and --target-deliveries 1")
    return args


def training_config(args):
    return {
        "env_id": f"rware-tiny-{args.drones}ag-v2",
        "layout_name": args.layout,
        "layout": DEMO_LAYOUTS.get(args.layout),
        "action_mode": args.action_mode,
        "action_cost_mode": args.action_cost_mode,
        "start_mode": args.start_mode,
        "request_queue_size": args.request_queue_size,
        "request_pool": args.request_pool,
        "target_deliveries": args.target_deliveries,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "exploration_fraction": args.exploration_fraction,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.05,
        "eval_freq": args.eval_freq,
        "eval_episodes": args.eval_episodes,
        "record_every": args.record_every,
        "eval_seed": args.seed + 10_000,
        "eval_start_modes": [args.start_mode, "random"] if args.start_mode != "random" else ["random"],
        "reward_type": "INDIVIDUAL (summed for the team)",
        "action_masking": args.action_masking,
        "joint_action_masking": args.joint_action_masking,
        "request_features": args.request_features,
        "normalize_coordinates": args.normalize_coordinates,
        "task_target_features": args.task_target_features,
        "penalize_invalid_actions": not args.action_masking,
        "net_arch": args.net_arch,
        "learning_rate": args.learning_rate,
        "lr_schedule": args.lr_schedule,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "learning_starts": args.learning_starts,
        "target_update_interval": args.target_update_interval,
        "double_dqn": args.double_dqn,
        "gamma": args.gamma,
        "reward_shaping": args.reward_shaping,
        "shaping_scale": args.shaping_scale if args.reward_shaping else None,
        "algorithm": ("Stable-Baselines3 " + ("masked " if args.action_masking else "")
                      + ("Double DQN" if args.double_dqn else "DQN")),
        "stable_baselines3_version": stable_baselines3.__version__,
        "torch_version": torch.__version__,
    }


def train(args):
    config = training_config(args)
    output_dir = args.output_dir or Path("runs") / datetime.now().strftime("dqn-%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with ExitStack() as envs:
        env = make_env(config)
        envs.callback(env.close)
        if args.reward_shaping:
            # Training only: evaluation keeps the unshaped reward for comparison.
            env = PotentialShaping(env, gamma=config["gamma"], scale=config["shaping_scale"])
        if args.record_every is not None:
            env = TrainingRecorder(env, output_dir / "training_episodes.jsonl", args.record_every)
        eval_envs = {}
        for mode in config["eval_start_modes"]:
            prefix = "evaluation" if mode == args.start_mode else f"evaluation_{mode}"
            eval_env = make_env({**config, "start_mode": mode})
            envs.callback(eval_env.close)
            eval_envs[prefix] = eval_env
        algorithm = MaskedDQN if args.action_masking else DoubleDQN if args.double_dqn else DQN
        policy = MaskedDQNPolicy if args.action_masking else "MlpPolicy"
        extra = {"double_q": True} if args.double_dqn else {}
        rate = config["learning_rate"]
        learning_rate = (lambda progress: progress * rate) if args.lr_schedule == "linear" else rate
        model = algorithm(policy, env, seed=args.seed, verbose=1,
                          policy_kwargs={"net_arch": config["net_arch"]},
                          learning_rate=learning_rate,
                          batch_size=config["batch_size"],
                          buffer_size=config["buffer_size"],
                          learning_starts=config["learning_starts"],
                          target_update_interval=config["target_update_interval"],
                          gamma=config["gamma"],
                          **extra,
                          tensorboard_log=str(output_dir / "tensorboard"),
                          exploration_fraction=config["exploration_fraction"],
                          exploration_initial_eps=config["exploration_initial_eps"],
                          exploration_final_eps=config["exploration_final_eps"])
        callback = TrainingMetrics(eval_envs, args.eval_freq, args.eval_episodes,
                                   config["eval_seed"], output_dir)
        print(f"Saving run to {output_dir}")
        model.learn(total_timesteps=args.total_timesteps, callback=callback)
        model.save(output_dir / "final_model")
        print(f"Saved final model to {output_dir / 'final_model.zip'}")


def summarize(results):
    """Success rate, mean deliveries and mean length of successful episodes."""
    successes = [r for r in results if r["success"]]
    return {
        "episodes": len(results),
        "success_rate": len(successes) / len(results),
        "mean_deliveries": float(np.mean([r["deliveries"] for r in results])),
        "mean_success_steps": float(np.mean([r["length"] for r in successes])) if successes else None,
    }


def format_summary(summary):
    steps = summary["mean_success_steps"]
    return (f"{summary['episodes']} episodes: success {summary['success_rate']:.0%} "
            f"({round(summary['success_rate'] * summary['episodes'])}/{summary['episodes']}), "
            f"mean deliveries {summary['mean_deliveries']:.2f}, "
            f"mean steps of successful episodes {'n/a' if steps is None else f'{steps:.1f}'}")


def evaluate(args):
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    if args.start_mode is not None:
        config["start_mode"] = args.start_mode
    if args.request_boxes and (config.get("start_mode", "random") != "random"
                               or config.get("request_queue_size", 2) != 1):
        raise SystemExit("--request-boxes requires random starts and one active request.")
    algorithm = (MaskedDQN if config.get("action_masking", False)
                 else DoubleDQN if config.get("double_dqn", False) else DQN)
    model = algorithm.load(args.run_dir / f"{args.model}_model.zip")
    env = make_env(config, render_mode="human" if args.render else None)
    try:
        for box_id in args.request_boxes or [None]:
            results = []
            for i in range(args.episodes):
                seed = args.seed + i
                label = f"seed {seed}" if box_id is None else f"seed {seed}, initial request box {box_id}"
                if not args.summary:
                    print(f"Starting episode {i + 1} ({label})", flush=True)
                result = run_episode(model, env, seed, args.render, args.delay,
                                     log_every=0 if args.summary else 1 if args.trace else 25,
                                     requested_box_id=box_id)
                if not args.summary:
                    print(f"Episode {i + 1} ({label}): {result}", flush=True)
                results.append(result)
            if args.summary:
                prefix = "" if box_id is None else f"Initial request box {box_id}: "
                print(f"{prefix}{format_summary(summarize(results))}", flush=True)
                if len(results) > 20:
                    print(f"{prefix}first {format_summary(summarize(results[:20]))}", flush=True)
            if box_id is not None:
                successes = sum(result["success"] for result in results)
                print(f"Initial request box {box_id}: {successes}/{args.episodes} successful episodes",
                      flush=True)
    finally:
        env.close()


def replay(args):
    path = args.run_dir / "training_episodes.jsonl"
    if not path.is_file():
        raise SystemExit(f"No completed training episodes recorded in {args.run_dir}. "
                         "Use train --record-every to capture episodes for replay.")
    with path.open(encoding="utf-8") as stream:
        records = {r["episode"]: r for r in map(json.loads, stream)}
    if args.episodes is None:
        for number, record in records.items():
            print(f"Episode {number}: starts at training step {record['start_step']}, "
                  f"length={len(record['actions'])}, deliveries={record['deliveries']}")
        return
    missing = [number for number in args.episodes if number not in records]
    if missing:
        raise SystemExit(f"Episodes not recorded: {missing}. Omit --episodes to list recordings.")

    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    env = make_env(config, render_mode="human" if args.render else None)
    try:
        for number in args.episodes:
            record = records[number]
            if record["seed"] is None:
                env.unwrapped.np_random.bit_generator.state = record["rng_state"]
            actions = iter(record["actions"])
            print(f"Training episode {number} (starts at step {record['start_step']})", flush=True)
            try:
                result = play_episode(env, record["seed"], lambda _: next(actions),
                                      args.render, args.delay, 1 if args.trace else 25)
            except StopIteration:
                raise SystemExit(f"Replay diverged from the recording in episode {number}.") from None
            if (result["length"] != len(record["actions"])
                    or result["deliveries"] != record["deliveries"]):
                raise SystemExit(f"Replay diverged from the recording in episode {number}.")
            print(f"Training episode {number}: {result}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    args = parse_args()
    {"train": train, "evaluate": evaluate, "replay": replay}[args.command](args)
