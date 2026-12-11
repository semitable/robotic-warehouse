import numpy as np
import pytest

from rware.utils.wrappers import CentralizedWarehouse
from rware.warehouse import Action, CompassAction, RewardType, Warehouse


def make_env(reward_type=RewardType.INDIVIDUAL, **kwargs):
    env = Warehouse(3, 1, 1, 2, 0, 1, 1, 5, 20, reward_type,
                    layout="....\n.XX.\n.gg.", **kwargs)
    return CentralizedWarehouse(env)


@pytest.mark.parametrize("positions, actions, allowed", [
    ([(0, 0, 0), (2, 0, 0)], (CompassAction.EAST, CompassAction.WEST), False),
    ([(0, 0, 0), (1, 0, 0)], (CompassAction.EAST, CompassAction.NOOP), False),
    ([(0, 0, 0), (1, 0, 0)], (CompassAction.EAST, CompassAction.WEST), False),
    ([(0, 0, 0), (1, 0, 0)], (CompassAction.EAST, CompassAction.EAST), True),
    ([(0, 0, 0), (2, 0, 1)], (CompassAction.EAST, CompassAction.WEST), True),
    ([(1, 0, 0), (1, 0, 1)], (CompassAction.ASCEND, CompassAction.DESCEND), False),
    ([(1, 0, 0), (0, 0, 1)], (CompassAction.ASCEND, CompassAction.EAST), False),
], ids=["same destination", "stationary drone", "horizontal swap", "follow",
        "separate altitudes", "vertical swap", "horizontal and vertical conflict"])
def test_joint_action_mask_matches_movement_conflicts(positions, actions, allowed):
    warehouse = Warehouse(3, 1, 1, 2, 0, 1, 1, 5, 20, RewardType.INDIVIDUAL,
                          layout="....\n.XX.\n.gg.", action_mode="compass")
    with CentralizedWarehouse(warehouse, include_action_mask=True, joint_action_masking=True) as env:
        env.reset(seed=4)
        for agent, position in zip(warehouse.agents, positions):
            agent.x, agent.y, agent.z = position
        warehouse._recalc_grid()

        choices = tuple(action.value for action in actions)
        per_agent = warehouse.get_action_masks()
        assert all(per_agent[index, action] for index, action in enumerate(choices))
        joint_action = env.agent_to_joint_action(choices)
        mask = env.action_masks()
        assert mask[0]  # both drones can wait
        assert bool(mask[joint_action]) == allowed

        observation, _, _, _, info = env.step(joint_action)
        assert (not any(info["blocked_moves"])) == allowed
        np.testing.assert_array_equal(info["agent_action_mask"], warehouse.get_action_masks())
        np.testing.assert_array_equal(observation[-env.action_space.n:], info["action_mask"])


def test_observation_contains_full_state_and_tracks_altitude():
    env = make_env()
    observation, _ = env.reset(seed=4)
    base = env.unwrapped
    assert env.observation_space.contains(observation)
    assert env.action_space.n == 49

    # The global observation changes even when a distant shelf's request changes.
    base.request_queue = [base.shelfs[0]]
    first = env._global_observation()
    base.request_queue = [base.shelfs[1]]
    second = env._global_observation()
    assert not np.array_equal(first, second)

    base.agents[0].x, base.agents[0].y = 0, 0
    base.agents[0].z = 0
    base.agents[1].x, base.agents[1].y, base.agents[1].z = 3, 0, 0
    base._recalc_grid()
    before = env._global_observation()
    after, _, _, _, _ = env.step(Action.ASCEND.value * 7 + Action.NOOP.value)
    assert base.agents[0].z == 1
    agent_offset = 2 * np.prod(base.grid_size)
    assert before[agent_offset + 2] == 0
    assert after[agent_offset + 2] == 1
    assert after[-3:].tolist() == [1, 1, -1]
    assert env.observation_space.contains(after)
    env.close()


def test_observation_identifies_elevated_carried_container():
    env = make_env()
    env.reset(seed=1)
    base = env.unwrapped
    agent, other = base.agents
    carried, stationary = base.shelfs
    agent.x, agent.y, agent.z = stationary.x, stationary.y, 1
    carried.x, carried.y = agent.x, agent.y
    agent.carrying_shelf = carried
    other.x, other.y, other.z = 0, 0, 0
    base.request_queue = [carried]
    base._recalc_grid()
    state = env._global_observation()
    shelf_offset = 2 * np.prod(base.grid_size) + 6 * base.n_agents
    assert state[shelf_offset:shelf_offset + 4].tolist() == [agent.x, agent.y, 1, agent.id]
    assert state[shelf_offset + 4:shelf_offset + 8].tolist() == [stationary.x, stationary.y, 0, 0]
    env.close()


def test_joint_actions_address_each_agent_and_reject_invalid_values():
    env = make_env()
    env.reset(seed=1)
    agents = env.unwrapped.agents
    for agent, x in zip(agents, (0, 3)):
        agent.x, agent.y, agent.z = x, 0, 0
    env.unwrapped._recalc_grid()
    env.step(Action.NOOP.value * 7 + Action.ASCEND.value)
    assert [agent.z for agent in agents] == [0, 1]
    with pytest.raises(ValueError):
        env.step(49)
    env.close()


@pytest.mark.parametrize("reward_type", [RewardType.INDIVIDUAL, RewardType.GLOBAL])
def test_joint_reward_counts_delivery_once(reward_type):
    env = make_env(reward_type)
    env.reset(seed=3)
    base = env.unwrapped
    agent, other = base.agents
    shelf = base.shelfs[0]
    agent.x, agent.y, agent.z = 1, 1, 0
    shelf.x, shelf.y = 1, 1
    agent.carrying_shelf = shelf
    agent.dir = next(direction for direction in type(agent.dir) if direction.name == "DOWN")
    other.x, other.y, other.z = 3, 0, 0
    base.request_queue = [shelf]
    base._recalc_grid()
    _, reward, _, _, info = env.step(Action.FORWARD.value * 7 + Action.NOOP.value)
    assert reward == pytest.approx(9.94)
    assert info["agent_rewards"] == pytest.approx((9.95, -0.01) if reward_type == RewardType.INDIVIDUAL else (9.95, 9.99))
    env.close()


def test_delivery_target_terminates_and_progress_resets():
    env = make_env(target_deliveries=2)
    state, _ = env.reset(seed=3)
    base = env.unwrapped
    assert state[-1] == 0

    for expected in (1, 2):
        agent, other = base.agents
        shelf = base.request_queue[0]
        agent.x, agent.y, agent.z = 1, 1, 0
        shelf.x, shelf.y = 1, 1
        agent.carrying_shelf = shelf
        agent.dir = next(direction for direction in type(agent.dir) if direction.name == "DOWN")
        other.x, other.y, other.z = 3, 0, 0
        base._recalc_grid()
        state, reward, terminated, truncated, _ = env.step(Action.FORWARD.value * 7)
        assert reward == pytest.approx(9.94)
        assert state[-1] == expected
        assert terminated == (expected == 2)
        assert not truncated
        # Clear the goal before arranging the next delivery.
        shelf.x, shelf.y = 0, 1
        agent.carrying_shelf = None

    state, _ = env.reset(seed=3)
    assert state[-1] == 0
    env.close()


def test_delivery_and_step_limit_can_happen_together():
    env = CentralizedWarehouse(Warehouse(3, 1, 1, 2, 0, 1, 1, None, 1,
                                       RewardType.INDIVIDUAL, layout="....\n.XX.\n.gg.",
                                       target_deliveries=1))
    env.reset(seed=3)
    base = env.unwrapped
    agent, other = base.agents
    shelf = base.request_queue[0]
    agent.x, agent.y, agent.z = 1, 1, 0
    shelf.x, shelf.y = 1, 1
    agent.carrying_shelf = shelf
    agent.dir = next(direction for direction in type(agent.dir) if direction.name == "DOWN")
    other.x, other.y, other.z = 3, 0, 0
    base._recalc_grid()
    _, _, terminated, truncated, _ = env.step(Action.FORWARD.value * 7)
    assert terminated and truncated
    env.close()


def test_request_features_follow_box_selection_and_pickup():
    base = Warehouse(3, 1, 1, 1, 0, 1, 1, None, 500, RewardType.INDIVIDUAL,
                     layout="X.X\n...\n.g.", action_mode="compass", target_deliveries=1)
    env = CentralizedWarehouse(base, include_action_mask=True, include_request_features=True)
    try:
        left, _ = env.reset(seed=10042, options={"requested_box_id": 1})
        right, _ = env.reset(seed=10042, options={"requested_box_id": 2})
        assert env.observation_space.contains(left)
        assert env.observation_space.contains(right)
        # Swapping the request changes only the two flags and the x offset.
        assert np.flatnonzero(left != right).tolist() == [26, 30, len(left) - 11]
        assert left[-11:-8] == pytest.approx((-1.0, -0.5, 0.0))
        assert right[-11:-8] == pytest.approx((0.0, -0.5, 0.0))

        env.step(CompassAction.NORTH.value)
        loaded, _, _, _, _ = env.step(CompassAction.TOGGLE_LOAD.value)
        assert loaded[-11:-8] == pytest.approx((0.0, 0.0, 1.0))
        for action in (CompassAction.SOUTH, CompassAction.WEST, CompassAction.SOUTH):
            delivered, _, terminated, _, _ = env.step(action.value)
        assert terminated
        assert delivered[-11:-8] == pytest.approx((-0.5, -1.0, 0.0))
    finally:
        env.close()


@pytest.mark.parametrize("target", [0, -1, 1.5, True])
def test_delivery_target_must_be_positive_integer(target):
    with pytest.raises(ValueError):
        make_env(target_deliveries=target)
