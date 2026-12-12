import gymnasium as gym
import pytest

import rware  # noqa: F401 - register the warehouse environments
from rware.utils.wrappers import CentralizedWarehouse
from rware.warehouse import Action, Direction


@pytest.mark.parametrize(
    "seed, heading, turn", [(2, Direction.RIGHT, Action.RIGHT), (3, Direction.LEFT, Action.LEFT)]
)
def test_easy_start_carries_requested_box_and_delivers(seed, heading, turn):
    env = CentralizedWarehouse(gym.make(
        "rware-tiny-1ag-v2", easy_start=True, target_deliveries=1,
        request_queue_size=1, disable_env_checker=True,
    ))
    try:
        observation, info = env.reset(seed=seed)
        warehouse = env.unwrapped
        agent = warehouse.agents[0]
        (box,) = warehouse.request_queue
        assert env.observation_space.contains(observation)
        assert (agent.x, agent.y) == (box.x, box.y)
        assert agent.dir is heading and agent.z == 0
        assert agent.carrying_shelf is box
        assert warehouse.deliveries_completed == 0
        assert info["action_mask"][Action.FORWARD.value]

        actions = [Action.FORWARD, Action.FORWARD, turn, Action.FORWARD, Action.FORWARD]
        for index, action in enumerate(actions):
            _, reward, terminated, truncated, info = env.step(action.value)
            assert not any(info["blocked_moves"])
            assert terminated == (index == len(actions) - 1)
            assert not truncated
        assert agent.carrying_shelf is box
        assert warehouse.deliveries_completed == 1
        assert reward == pytest.approx(9.95)
    finally:
        env.close()


@pytest.mark.parametrize("forward_steps", [1, 2])
def test_straight_start_delivers_in_expected_forward_steps(forward_steps):
    env = CentralizedWarehouse(gym.make(
        "rware-tiny-1ag-v2", straight_start_steps=forward_steps, target_deliveries=1,
        request_queue_size=1, disable_env_checker=True,
    ))
    try:
        for seed in range(10):
            observation, info = env.reset(seed=seed)
            warehouse = env.unwrapped
            agent = warehouse.agents[0]
            (box,) = warehouse.request_queue
            assert env.observation_space.contains(observation)
            assert agent.carrying_shelf is box
            assert (agent.x, agent.y) == (box.x, box.y)
            assert (agent.x, agent.y) not in warehouse.goals
            assert agent.z == 0 and warehouse.deliveries_completed == 0
            assert info["action_mask"][Action.FORWARD.value]

            for step in range(1, forward_steps + 1):
                previous = (agent.x, agent.y)
                _, reward, terminated, truncated, info = env.step(Action.FORWARD.value)
                assert (agent.x, agent.y) != previous
                assert terminated == (step == forward_steps)
                assert not truncated
                if step < forward_steps:
                    assert (agent.x, agent.y) not in warehouse.goals
                    assert warehouse.deliveries_completed == 0
                    assert reward == pytest.approx(-0.05)
            assert (agent.x, agent.y) in warehouse.goals
            assert warehouse.deliveries_completed == 1
            assert reward == pytest.approx(9.95)
    finally:
        env.close()


def test_across_corridor_starts_require_a_turn_before_delivery():
    env = CentralizedWarehouse(gym.make(
        "rware-tiny-1ag-v2", across_corridor_start=True, target_deliveries=1,
        request_queue_size=1, disable_env_checker=True,
    ))
    try:
        warehouse = env.unwrapped
        starts = set()
        for seed in range(10):
            env.reset(seed=seed)
            agent = warehouse.agents[0]
            (box,) = warehouse.request_queue
            assert agent.carrying_shelf is box
            assert (agent.x, agent.y) == (box.x, box.y)
            starts.add((agent.x, agent.y, agent.dir))
            assert warehouse.highways[agent.y, agent.x]

            turn = Action.LEFT if agent.dir is Direction.LEFT else Action.RIGHT
            for index, action in enumerate((turn, Action.FORWARD, Action.FORWARD)):
                _, _, terminated, truncated, info = env.step(action.value)
                assert not any(info["blocked_moves"])
                assert terminated == (index == 2)
                assert not truncated
            assert warehouse.deliveries_completed == 1
        assert starts == {(4, 8, Direction.LEFT), (5, 8, Direction.RIGHT)}
    finally:
        env.close()
