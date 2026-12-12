"""Exercise a short train/save/load/evaluate cycle when training extras are installed."""

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("tensorboard")


def test_training_and_saved_policy_evaluation(tmp_path):
    script = Path(__file__).resolve().parents[1] / "train.py"
    run_dir = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(script), "train", "--output-dir", str(run_dir),
         "--total-timesteps", "120", "--max-steps", "4", "--eval-freq", "60",
         "--eval-episodes", "2", "--exploration-fraction", "0.5", "--normalize-coordinates"],
        check=True, capture_output=True, text=True,
    )
    settings = json.loads((run_dir / "config.json").read_text())
    assert settings["action_masking"] is False
    assert settings["normalize_coordinates"] is True
    assert settings["env_id"] == "rware-tiny-1ag-v2"
    assert settings["request_queue_size"] == 2
    assert settings["target_deliveries"] == 3
    assert settings["max_steps"] == 4
    assert settings["exploration_fraction"] == 0.5
    assert settings["exploration_initial_eps"] == 1.0
    assert settings["exploration_final_eps"] == 0.05
    assert (run_dir / "best_model.zip").is_file()
    assert (run_dir / "final_model.zip").is_file()
    from stable_baselines3 import DQN
    model = DQN.load(run_dir / "final_model.zip")
    assert model.exploration_fraction == 0.5
    assert model.exploration_schedule(0.75) == pytest.approx(0.525)
    assert list((run_dir / "tensorboard").rglob("events.out.tfevents.*"))
    result = subprocess.run(
        [sys.executable, str(script), "evaluate", str(run_dir), "--model", "best",
         "--episodes", "2", "--seed", "100000", "--trace"],
        check=True, capture_output=True, text=True,
    )
    assert "Episode 1 (seed 100000)" in result.stdout
    assert "Episode 2 (seed 100001)" in result.stdout
    assert "step=1 actions=(" in result.stdout
    assert "positions=" in result.stdout


def test_coordinate_normalization_changes_only_drone_and_box_xy():
    from train import DEMO_LAYOUTS, make_env

    config = {"env_id": "rware-tiny-2ag-v2", "layout": DEMO_LAYOUTS["barrier-two-goals"],
              "target_deliveries": 3, "max_steps": 500, "action_mode": "compass",
              "action_masking": True, "request_features": True, "task_target_features": True}
    with make_env(config) as raw, make_env({**config, "normalize_coordinates": True}) as normalized:
        original, _ = raw.reset(seed=42)
        scaled, _ = normalized.reset(seed=42)
        height, width = raw.unwrapped.grid_size
        offset = 2 * height * width
        expected = original.copy()
        for entities, stride in ((raw.unwrapped.agents, 6), (raw.unwrapped.shelfs, 4)):
            for entity in entities:
                assert tuple(original[offset:offset + 2]) == (entity.x, entity.y)
                expected[offset:offset + 2] = (entity.x / (width - 1), entity.y / (height - 1))
                offset += stride
        np.testing.assert_array_equal(scaled, expected)
        assert normalized.observation_space.contains(scaled)


def test_recorded_training_episodes_replay_seeded_and_unseeded_resets(tmp_path, capsys):
    from train import TrainingRecorder, make_env, replay
    from rware.warehouse import Action

    config = {"env_id": "rware-tiny-1ag-v2", "start_mode": "adjacent",
              "target_deliveries": 1, "max_steps": 3, "request_queue_size": 1}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    path = tmp_path / "training_episodes.jsonl"
    env = TrainingRecorder(make_env(config), path, record_every=10)
    try:
        for seed, actions in ((42, [Action.NOOP] * 3), (None, [Action.FORWARD]),
                              (None, [Action.NOOP] * 3)):
            env.reset(seed=seed)
            for action in actions:
                env.step(action.value)
    finally:
        env.close()

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(r["episode"], r["start_step"], r["deliveries"]) for r in records] == [(1, 0, 0), (2, 3, 1)]

    args = Namespace(run_dir=tmp_path, episodes=[2, 1], render=False, delay=0, trace=True)
    replay(args)
    output = capsys.readouterr().out
    assert "Training episode 2 (starts at step 3)" in output
    assert "step=1 actions=(FORWARD)" in output
    assert "reward=9.95 deliveries=1" in output
    assert "step=3 actions=(NOOP)" in output


def test_demo_layout_delivers_a_requested_box_from_a_random_start(monkeypatch):
    from train import DEMO_LAYOUT, make_env, parse_args
    from rware.warehouse import Action

    monkeypatch.setattr(sys, "argv", ["train.py", "train", "--layout", "demo"])
    args = parse_args()
    assert args.target_deliveries == 1
    config = {"env_id": "rware-tiny-1ag-v2", "layout": DEMO_LAYOUT,
              "target_deliveries": args.target_deliveries, "max_steps": 500,
              "request_queue_size": 1}
    env = make_env(config)
    try:
        observation, _ = env.reset(seed=42)
        assert env.observation_space.contains(observation)
        assert env.action_space.n == 7
        assert env.unwrapped.grid_size == (3, 3)
        assert len(env.unwrapped.shelfs) == 2
        (box,) = env.unwrapped.request_queue
        (agent,) = env.unwrapped.agents
        assert agent.carrying_shelf is None
        assert (agent.x, agent.y) != (box.x, box.y)

        actions = (Action.FORWARD, Action.FORWARD, Action.TOGGLE_LOAD,
                   Action.RIGHT, Action.FORWARD, Action.RIGHT, Action.FORWARD,
                   Action.LEFT, Action.FORWARD)
        for step, action in enumerate(actions, start=1):
            _, reward, terminated, truncated, info = env.step(action.value)
            assert not any(info["blocked_moves"])
            assert not truncated
            assert terminated == (step == len(actions))
        assert reward == pytest.approx(9.95)
        assert info["deliveries"] == 1
        assert agent.carrying_shelf is box
    finally:
        env.close()


def test_5x5_demo_supports_three_masked_deliveries_and_returns(monkeypatch):
    from rware.warehouse import CompassAction as A
    from train import DEMO_LAYOUTS, make_env, parse_args

    monkeypatch.setattr(sys, "argv", ["train.py", "train", "--layout", "demo-5x5",
                                      "--action-mode", "compass", "--action-cost-mode", "uniform",
                                      "--action-masking", "--request-features", "--target-deliveries", "3"])
    args = parse_args()
    config = {"env_id": "rware-tiny-1ag-v2", "layout": DEMO_LAYOUTS[args.layout],
              "request_queue_size": 1, "target_deliveries": args.target_deliveries,
              "max_steps": args.max_steps, "action_mode": args.action_mode,
              "action_cost_mode": args.action_cost_mode, "action_masking": args.action_masking,
              "request_features": args.request_features}
    env = make_env(config)
    try:
        observation, info = env.reset(seed=42, options={"requested_box_id": 2})
        warehouse = env.unwrapped
        assert warehouse.grid_size == (5, 5)
        assert warehouse.goals == [(2, 4)]
        assert env.action_space.n == 8
        assert env.observation_space.contains(observation)

        def play(actions):
            nonlocal info
            for action in actions:
                assert info["action_mask"][action.value]
                _, reward, terminated, truncated, info = env.step(action.value)
                assert not truncated and not any(info["blocked_moves"])
            return reward, terminated

        play((A.EAST, A.SOUTH, A.TOGGLE_LOAD))
        for count, to_goal, to_box in ((1, A.WEST, A.EAST), (2, A.EAST, A.WEST), (3, A.WEST, A.EAST)):
            reward, terminated = play((A.SOUTH, to_goal, A.SOUTH, A.SOUTH))
            assert reward == pytest.approx(9.99)
            assert warehouse.deliveries_completed == count
            assert terminated == (count == 3)
            if count < 3:
                reward, terminated = play((A.NORTH, A.NORTH, to_box, A.NORTH, A.TOGGLE_LOAD))
                assert reward == pytest.approx(-0.01) and not terminated
                assert warehouse.agents[0].carrying_shelf is None
                play((to_goal, to_goal, A.TOGGLE_LOAD))
    finally:
        env.close()


def test_barrier_demo_alternates_rear_boxes_and_delivers_by_flying():
    from rware.warehouse import CompassAction as A
    from train import DEMO_LAYOUTS, make_env

    config = {"env_id": "rware-tiny-1ag-v2", "layout": DEMO_LAYOUTS["barrier"],
              "request_queue_size": 1, "request_pool": [1, 2], "target_deliveries": 3,
              "max_steps": 500, "action_mode": "compass", "action_cost_mode": "uniform",
              "action_masking": True, "request_features": True, "task_target_features": True}
    env = make_env(config)
    try:
        env.reset(seed=42, options={"requested_box_id": 1})
        assert env.unwrapped.request_queue[0].id == 1
        with pytest.raises(ValueError, match="outside the request pool"):
            env.reset(seed=42, options={"requested_box_id": 3})
        observation, info = env.reset(seed=42, options={"requested_box_id": 2})
        warehouse = env.unwrapped
        (agent,) = warehouse.agents
        assert [(b.x, b.y) for b in warehouse.shelfs] == [(0, 0), (2, 0), (0, 2), (1, 2), (2, 2)]
        assert observation[-13:-8] == pytest.approx((0.5, 0, 1, 0, 0))

        def play(*actions):
            nonlocal observation, info
            for action in actions:
                assert info["action_mask"][action.value]
                observation, reward, terminated, truncated, info = env.step(action.value)
                assert env.observation_space.contains(observation)
                assert not truncated and not any(info["blocked_moves"])
            return reward, terminated

        play(A.EAST, A.TOGGLE_LOAD)
        for count, (box_id, toward_goal, toward_box) in enumerate(
            [(2, A.WEST, A.EAST), (1, A.EAST, A.WEST), (2, A.WEST, A.EAST)], start=1
        ):
            assert agent.carrying_shelf is warehouse.request_queue[0]
            assert agent.carrying_shelf.id == box_id
            goal_dx = 0.5 if box_id == 1 else -0.5
            assert observation[-13:-8] == pytest.approx((goal_dx, 1, 0, 1, 0))
            play(A.SOUTH)
            assert not info["action_mask"][A.SOUTH.value]
            play(A.ASCEND, A.SOUTH)
            assert (agent.y, agent.z) == (2, 1)
            assert not info["action_mask"][A.DESCEND.value]
            reward, terminated = play(A.SOUTH, A.DESCEND, toward_goal, A.SOUTH)
            assert reward == pytest.approx(9.99)
            assert warehouse.deliveries_completed == count
            assert terminated == (count == 3)
            assert warehouse.request_queue[0].id == 3 - box_id
            assert observation[-13:-8] == pytest.approx((-goal_dx, -1, 0, 0, 1))
            if not terminated:
                play(A.NORTH, toward_box, A.ASCEND, A.NORTH, A.NORTH, A.NORTH,
                     A.DESCEND, A.TOGGLE_LOAD)
                assert agent.carrying_shelf is None
                assert observation[-13:-8] == pytest.approx((2 * goal_dx, 0, 1, 0, 0))
                play(toward_goal, toward_goal, A.TOGGLE_LOAD)
    finally:
        env.close()


@pytest.mark.parametrize("joint_action_masking", [False, True])
def test_two_drone_barrier_delivers_parallel_requests(monkeypatch, joint_action_masking):
    from rware.warehouse import CompassAction as A
    from train import make_env, parse_args, training_config

    monkeypatch.setattr(sys, "argv", [
        "train.py", "train", "--layout", "barrier-two-goals", "--drones", "2",
        "--request-pool", "1", "2", "3", "4", "5", "--action-mode", "compass",
        "--action-cost-mode", "uniform", "--request-features",
        "--joint-action-masking" if joint_action_masking else "--action-masking",
    ])
    config = training_config(parse_args())
    assert config["request_queue_size"] == 2
    assert config["target_deliveries"] == 3
    assert config["joint_action_masking"] is joint_action_masking
    assert config["action_masking"] is True
    env = make_env(config)
    try:
        env.reset(seed=42)
        warehouse = env.unwrapped
        assert warehouse.goals == [(0, 4), (2, 4)]
        assert env.action_space.n == 64
        assert len({box.id for box in warehouse.request_queue}) == 2

        # Set up both rear pickups, then use the same joint actions as training.
        rear_boxes = warehouse.shelfs[:2]
        warehouse.request_queue[:] = rear_boxes
        for agent, box in zip(warehouse.agents, rear_boxes):
            agent.x, agent.y = box.x, box.y
        warehouse._recalc_grid()

        def play(left, right):
            action = env.env.agent_to_joint_action((left.value, right.value))
            assert env.env.action_masks()[action]
            observation, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(observation)
            assert not truncated
            return reward, terminated, info

        for action in (A.TOGGLE_LOAD, A.SOUTH, A.ASCEND, A.SOUTH, A.SOUTH, A.DESCEND):
            play(action, action)
        reward, terminated, info = play(A.SOUTH, A.SOUTH)
        assert info["agent_rewards"] == pytest.approx((9.99, 9.99))
        assert reward == pytest.approx(19.98)
        assert warehouse.deliveries_completed == 2 and not terminated
        replacement_ids = {box.id for box in warehouse.request_queue}
        assert len(warehouse.request_queue) == len(replacement_ids) == 2
        assert replacement_ids <= {3, 4, 5}
        assert play(A.NOOP, A.NOOP)[0] == pytest.approx(-0.02)
        assert warehouse.deliveries_completed == 2

        for action in (A.NORTH, A.ASCEND, A.NORTH, A.NORTH, A.NORTH, A.DESCEND, A.TOGGLE_LOAD):
            play(action, action)
        # At least one of the two replacement boxes is on a side of the barrier.
        third_box = next(box for box in warehouse.request_queue if box.x != 1)
        delivering_agent = 0 if third_box.x == 0 else 1
        actions = [A.NOOP, A.NOOP]
        for action in (A.SOUTH, A.SOUTH, A.TOGGLE_LOAD, A.SOUTH, A.SOUTH):
            actions[delivering_agent] = action
            reward, terminated, info = play(*actions)
        assert reward == pytest.approx(9.98)
        assert terminated and info["success"] and info["deliveries"] == 3
    finally:
        env.close()


def test_compass_demo_moves_and_replays_with_compass_action_names(capsys):
    from train import DEMO_LAYOUT, make_env, play_episode
    from rware.warehouse import CompassAction

    config = {"env_id": "rware-tiny-1ag-v2", "layout": DEMO_LAYOUT,
              "action_mode": "compass", "target_deliveries": 1, "max_steps": 500,
              "request_queue_size": 1}
    env = make_env(config)
    try:
        _, info = env.reset(seed=42)
        assert env.action_space.n == 8
        assert info["action_mask"].tolist() == [True, False, True, False, True, True, False, False]

        # The second WEST is blocked by the stationary box at (0, 0).
        actions = iter((CompassAction.EAST, CompassAction.EAST, CompassAction.TOGGLE_LOAD,
                        CompassAction.WEST, CompassAction.WEST, CompassAction.SOUTH,
                        CompassAction.SOUTH))
        result = play_episode(env, 42, lambda _: next(actions).value,
                              render=False, delay=0, log_every=1)
        assert result["length"] == 7
        assert result["blocked_moves"] == 1
        assert result["deliveries"] == 1 and result["success"]
        assert result["reward"] == pytest.approx(9.49)
        output = capsys.readouterr().out
        assert "step=4 actions=(WEST) positions=[(1, 0, 0)]" in output
        assert "step=5 actions=(WEST) positions=[(1, 0, 0)]" in output
        assert "step=7 actions=(SOUTH) positions=[(1, 2, 0)]" in output
    finally:
        env.close()


def test_masked_dqn_filters_warmup_exploration_and_next_state_values(tmp_path):
    import numpy as np
    import torch

    from masked_dqn import MaskedDQN, MaskedDQNPolicy
    from rware.warehouse import CompassAction
    from train import DEMO_LAYOUT, make_env

    config = {"env_id": "rware-tiny-1ag-v2", "layout": DEMO_LAYOUT,
              "action_mode": "compass", "action_cost_mode": "uniform",
              "action_masking": True, "target_deliveries": 1, "max_steps": 500,
              "request_queue_size": 1}
    env = make_env(config)
    try:
        observation, info = env.reset(seed=42)
        mask = info["action_mask"]
        assert env.observation_space.contains(observation)
        assert np.array_equal(observation[-8:], mask)
        model = MaskedDQN(MaskedDQNPolicy, env, buffer_size=16, seed=42)
        with torch.no_grad():
            for network in (model.q_net, model.q_net_target):
                output = network.q_net[-1]
                output.weight.zero_()
                output.bias.zero_()
                output.bias[CompassAction.NORTH.value] = 1000
                output.bias[CompassAction.WEST.value] = 100
                output.bias[CompassAction.EAST.value] = 2

        model._last_obs = observation[None, :]
        model.exploration_rate = 1.0
        for _ in range(20):
            actions, stored_actions = model._sample_action(learning_starts=100)
            assert mask[actions[0]] and np.array_equal(actions, stored_actions)
            sampled, _ = model.predict(observation)
            assert mask[int(sampled)]
        greedy, _ = model.predict(observation, deterministic=True)
        assert int(greedy) == CompassAction.EAST.value

        _, reward, _, _, blocked = env.step(CompassAction.WEST.value)
        assert reward == pytest.approx(-0.01) and blocked["blocked_moves"] == (True,)
        next_observation, _, _, _, _ = env.step(int(greedy))
        _, reward, _, _, _ = env.step(CompassAction.TOGGLE_LOAD.value)
        assert reward == pytest.approx(-0.01)

        target_input, _ = model.policy.obs_to_tensor(next_observation)
        target_values = model.q_net_target(target_input)[0]
        assert torch.isneginf(target_values[CompassAction.NORTH.value])
        assert int(target_values.argmax()) == CompassAction.WEST.value

        model.save(tmp_path / "masked")
        restored = MaskedDQN.load(tmp_path / "masked.zip")
        action, _ = restored.predict(observation, deterministic=True)
        assert int(action) == CompassAction.EAST.value
    finally:
        env.close()


@pytest.mark.parametrize("drones, requests, joint_actions", [(2, None, 64), (3, 3, 512)])
def test_5x7_warehouse_flies_a_rear_box_over_both_barriers(monkeypatch, drones, requests, joint_actions):
    from rware.warehouse import CompassAction as A
    from train import make_env, parse_args, training_config

    argv = ["train.py", "train", "--layout", "warehouse-5x7", "--drones", str(drones),
            "--action-mode", "compass", "--action-cost-mode", "uniform",
            "--action-masking", "--request-features", "--target-deliveries", "8"]
    if requests:
        argv += ["--requests", str(requests)]
    monkeypatch.setattr(sys, "argv", argv)
    config = training_config(parse_args())
    assert config["request_queue_size"] == (requests or 2)
    env = make_env(config)
    try:
        observation, _ = env.reset(seed=42)
        assert env.observation_space.contains(observation)
        warehouse = env.unwrapped
        assert warehouse.grid_size == (7, 5)
        assert len(warehouse.shelfs) == 13
        assert warehouse.goals == [(0, 6), (2, 6), (4, 6)]
        assert env.action_space.n == joint_actions
        assert len({box.id for box in warehouse.request_queue}) == config["request_queue_size"]

        # Drone 1 picks up rear box 1 at (0, 0) and flies it to the table at (0, 6).
        box = warehouse.shelfs[0]
        warehouse.request_queue[0] = box
        drone = warehouse.agents[0]
        drone.x, drone.y, drone.z = box.x, box.y, 0
        for index, other in enumerate(warehouse.agents[1:]):
            other.x, other.y, other.z = 2 * (index + 1), 1, 0
        warehouse._recalc_grid()
        noop = [A.NOOP.value] * drones
        for action in (A.TOGGLE_LOAD, A.SOUTH, A.ASCEND, A.SOUTH, A.SOUTH, A.SOUTH, A.SOUTH,
                       A.DESCEND, A.SOUTH):
            joint = env.env.agent_to_joint_action([action.value, *noop[1:]])
            assert env.env.action_masks()[joint]
            observation, reward, terminated, truncated, info = env.step(joint)
        assert warehouse.deliveries_completed == 1 and (drone.x, drone.y) == (0, 6)
        assert reward == pytest.approx(10 - 0.01 * drones)
    finally:
        env.close()



def _shaped_barrier_env(drones):
    """Barrier map: boxes 1, 2 at (0, 0), (2, 0); 3-5 on row 2; goals (0, 4), (2, 4)."""
    from rware.utils.wrappers import PotentialShaping
    from train import DEMO_LAYOUTS, make_env

    config = {"env_id": f"rware-tiny-{drones}ag-v2", "layout": DEMO_LAYOUTS["barrier-two-goals"],
              "action_mode": "compass", "action_cost_mode": "uniform", "action_masking": True,
              "request_features": True, "target_deliveries": 3, "max_steps": 500,
              "request_queue_size": 2, "request_pool": [1, 2, 3, 4, 5]}
    return PotentialShaping(make_env(config), gamma=0.99, scale=0.1)


def _place(env, positions, requests):
    warehouse = env.unwrapped
    warehouse.request_queue[:] = [warehouse.shelfs[i - 1] for i in requests]
    for agent, (x, y) in zip(warehouse.agents, positions):
        agent.x, agent.y, agent.z, agent.carrying_shelf = x, y, 0, None
    warehouse._recalc_grid()
    env._potential = env.potential()


def test_potential_shaping_rewards_progress_and_keeps_pickup_neutral():
    from rware.warehouse import CompassAction as A

    env = _shaped_barrier_env(1)
    try:
        env.reset(seed=1)
        _place(env, [(1, 1)], [1, 2])
        assert env.task_distances() == [2 + 4]  # to box 1 or 2, then box to a goal

        def step(action, distance):
            _, reward, _, _, info = env.step(action.value)
            assert env.task_distances() == [distance]
            return reward - info["unshaped_reward"]

        assert step(A.WEST, 5) == pytest.approx(0.99 * -0.5 + 0.6)
        assert step(A.EAST, 6) == pytest.approx(0.99 * -0.6 + 0.5)
        step(A.WEST, 5)
        step(A.NORTH, 4)
        # Picking up the requested box leaves the remaining distance unchanged,
        # so the only shaping is the small (1 - gamma) term.
        assert step(A.TOGGLE_LOAD, 4) == pytest.approx(0.01 * 0.1 * 4)
        assert env.unwrapped.agents[0].carrying_shelf is env.unwrapped.shelfs[0]
        # A full loop never earns more than (1 - gamma) per step.
        loop = step(A.EAST, 5) + step(A.WEST, 4)
        assert 0 <= loop < 0.01
    finally:
        env.close()


def test_potential_shaping_assigns_boxes_jointly_and_zeroes_terminal_potential():
    from rware.warehouse import CompassAction as A

    env = _shaped_barrier_env(2)
    try:
        env.reset(seed=3)
        warehouse = env.unwrapped
        # Both drones are nearest to box 3, but the joint assignment sends the
        # first drone to box 1 (5 + 3 = 8 instead of 3 + 7 = 10).
        _place(env, [(0, 1), (0, 3)], [1, 3])
        assert env.task_distances() == [1 + 4, 1 + 2]

        # The first drone carries box 1 after its delivery: back to free cell (0, 0).
        _place(env, [(0, 3), (2, 1)], [2, 3])
        first = warehouse.agents[0]
        first.carrying_shelf = warehouse.shelfs[0]
        warehouse.shelfs[0].x, warehouse.shelfs[0].y = 0, 3
        warehouse._recalc_grid()
        assert env.task_distances() == [3, 5]

        # With box 1 requested, the next step delivers it and ends the episode:
        # phi(s') = 0, so the shaping is -phi(s) = 0.1 * (1 + 5).
        warehouse.request_queue[:] = [warehouse.shelfs[0], warehouse.shelfs[2]]
        warehouse.deliveries_completed = warehouse.target_deliveries - 1
        env._potential = env.potential()
        assert env.task_distances() == [1, 5]
        joint = env.env.env.agent_to_joint_action((A.SOUTH.value, A.NOOP.value))
        _, reward, terminated, _, info = env.step(joint)
        assert terminated and info["deliveries"] == warehouse.target_deliveries
        assert reward - info["unshaped_reward"] == pytest.approx(0.6)
    finally:
        env.close()


def test_evaluation_summary_counts_only_successful_episode_steps():
    from train import format_summary, summarize

    results = [{"success": True, "deliveries": 3, "length": 20},
               {"success": False, "deliveries": 1, "length": 500},
               {"success": True, "deliveries": 3, "length": 40}]
    summary = summarize(results)
    assert summary == {"episodes": 3, "success_rate": pytest.approx(2 / 3),
                       "mean_deliveries": pytest.approx(7 / 3), "mean_success_steps": 30.0}
    assert format_summary(summary) == ("3 episodes: success 67% (2/3), mean deliveries 2.33, "
                                       "mean steps of successful episodes 30.0")
    assert summarize(results[1:2])["mean_success_steps"] is None
    assert format_summary(summarize(results[1:2])).endswith("n/a")
