"""Train and evaluate a centralized, unmasked DQN on the drone warehouse."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import rware  # noqa: F401 - register the warehouse environments
import stable_baselines3
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from rware.utils.wrappers import CentralizedWarehouse
from rware.warehouse import Action, RewardType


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


def make_env(config, render_mode=None):
    env = gym.make(
        config["env_id"],
        target_deliveries=config["target_deliveries"],
        max_steps=config["max_steps"],
        max_inactivity_steps=None,
        reward_type=RewardType.INDIVIDUAL,
        request_queue_size=config.get("request_queue_size", 2),
        render_mode=render_mode,
        disable_env_checker=True,
    )
    return EpisodeStatistics(CentralizedWarehouse(env))


def run_episode(model, env, seed, render=False, delay=0.1, log_every=0):
    observation, _ = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    if render:
        env.render()
    while True:
        # Deliberately ignore action masks: this is a vanilla DQN baseline.
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        steps += 1
        if log_every and (steps == 1 or steps % log_every == 0 or terminated or truncated):
            actions = env.env.joint_to_agent_actions(int(action))
            action_names = ", ".join(Action(a).name for a in actions)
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

    def __init__(self, eval_env, eval_freq, eval_episodes, eval_seed, output_dir):
        super().__init__()
        self.eval_env = eval_env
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
            results = [run_episode(self.model, self.eval_env, self.eval_seed + i)
                       for i in range(self.eval_episodes)]
            for key in ("reward", "length", "deliveries", "blocked_moves", "success"):
                self.logger.record(f"evaluation/{key}", np.mean([r[key] for r in results]))
            mean_reward = float(np.mean([r["reward"] for r in results]))
            print(f"Evaluation at {self.num_timesteps} steps: "
                  f"reward={mean_reward:.2f}, "
                  f"deliveries={np.mean([r['deliveries'] for r in results]):.2f}, "
                  f"success={np.mean([r['success'] for r in results]):.0%}")
            if mean_reward > self.best_reward:
                self.best_reward = mean_reward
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
    train = sub.add_parser("train", help="train a new DQN")
    train.add_argument("--total-timesteps", type=positive_int, default=200_000)
    train.add_argument("--exploration-fraction", type=exploration_fraction, default=0.1,
                       help="fraction of training over which exploration decreases (default: 0.1)")
    train.add_argument("--drones", type=int, choices=(1, 2, 3), default=1,
                       help="number of drones (default: 1)")
    train.add_argument("--target-deliveries", type=positive_int, default=3, help="K")
    train.add_argument("--max-steps", type=positive_int, default=500, help="N")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--eval-freq", type=positive_int, default=10_000)
    train.add_argument("--eval-episodes", type=positive_int, default=5)
    train.add_argument("--output-dir", type=Path, default=None)
    evaluate = sub.add_parser("evaluate", help="run a saved model")
    evaluate.add_argument("run_dir", type=Path, help="directory created by the train command")
    evaluate.add_argument("--model", choices=("best", "final"), default="final")
    evaluate.add_argument("--episodes", type=positive_int, default=5)
    evaluate.add_argument("--seed", type=int, default=100_000)
    evaluate.add_argument("--render", action="store_true", help="open the warehouse viewer")
    evaluate.add_argument("--delay", type=float, default=0.1, help="seconds between rendered steps")
    evaluate.add_argument("--trace", action="store_true", help="print every action instead of every 25 steps")
    return parser.parse_args()


def train(args):
    output_dir = args.output_dir or Path("runs") / datetime.now().strftime("dqn-%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "env_id": f"rware-tiny-{args.drones}ag-v2",
        "request_queue_size": 2,
        "target_deliveries": args.target_deliveries,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "exploration_fraction": args.exploration_fraction,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.05,
        "eval_freq": args.eval_freq,
        "eval_episodes": args.eval_episodes,
        "eval_seed": args.seed + 10_000,
        "reward_type": "INDIVIDUAL (summed for the team)",
        "action_masking": False,
        "algorithm": "Stable-Baselines3 vanilla DQN",
        "stable_baselines3_version": stable_baselines3.__version__,
        "torch_version": torch.__version__,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    env = make_env(config)
    eval_env = make_env(config)
    try:
        model = DQN("MlpPolicy", env, seed=args.seed, verbose=1,
                    tensorboard_log=str(output_dir / "tensorboard"),
                    exploration_fraction=config["exploration_fraction"],
                    exploration_initial_eps=config["exploration_initial_eps"],
                    exploration_final_eps=config["exploration_final_eps"])
        callback = TrainingMetrics(eval_env, args.eval_freq, args.eval_episodes,
                                   config["eval_seed"], output_dir)
        print(f"Saving run to {output_dir}")
        model.learn(total_timesteps=args.total_timesteps, callback=callback)
        model.save(output_dir / "final_model")
        print(f"Saved final model to {output_dir / 'final_model.zip'}")
    finally:
        env.close()
        eval_env.close()


def evaluate(args):
    if args.delay < 0:
        raise ValueError("--delay must be non-negative")
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    model = DQN.load(args.run_dir / f"{args.model}_model.zip")
    env = make_env(config, render_mode="human" if args.render else None)
    try:
        for i in range(args.episodes):
            print(f"Starting episode {i + 1} (seed {args.seed + i})", flush=True)
            result = run_episode(model, env, args.seed + i, args.render, args.delay,
                                 log_every=1 if args.trace else 25)
            print(f"Episode {i + 1} (seed {args.seed + i}): {result}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    args = parse_args()
    train(args) if args.command == "train" else evaluate(args)
