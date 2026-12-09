"""Recreate the warehouse from an experiment's saved configuration."""

import gymnasium as gym

from rware.warehouse import RewardType


def make_run_env(config, render_mode=None):
    start_mode = config.get("start_mode", "random")
    return gym.make(
        config["env_id"],
        target_deliveries=config["target_deliveries"],
        max_steps=config["max_steps"],
        max_inactivity_steps=None,
        reward_type=RewardType.INDIVIDUAL,
        request_queue_size=config.get("request_queue_size", 2),
        request_pool=config.get("request_pool"),
        layout=config.get("layout"),
        action_mode=config.get("action_mode", "rotation"),
        action_cost_mode=config.get("action_cost_mode", "standard"),
        penalize_invalid_actions=config.get("penalize_invalid_actions", not config.get("action_masking", False)),
        easy_start=start_mode == "easy",
        straight_start_steps={"adjacent": 1, "two-step": 2}.get(start_mode),
        across_corridor_start=start_mode == "across-corridor",
        render_mode=render_mode,
        disable_env_checker=True,
    )
