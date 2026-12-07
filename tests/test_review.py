import copy
import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import rware  # noqa: F401  (registers the environments)
from rware.utils.wrappers import CentralizedWarehouse
from rware.warehouse import (
    Action,
    Direction,
    ImageLayer,
    ObservationType,
    RewardType,
    _ACTION_COSTS,
    _BLOCKED_MOVE_COST,
    _DELIVERY_REWARD,
)

MOVE_ACTIONS = (Action.FORWARD, Action.ASCEND, Action.DESCEND)
# Biased towards moving and loading so that rollouts reach deliveries and 3D conflicts.
ROLLOUT_PROBS = np.array([0.05, 0.45, 0.1, 0.1, 0.15, 0.075, 0.075])
ROLLOUT_SEEDS = 60


def make_centralized(n_agents=2, **kwargs):
    env = gym.make(f"rware-tiny-{n_agents}ag-v2", disable_env_checker=True, **kwargs)
    return CentralizedWarehouse(env)


def agent_state(agent):
    shelf = agent.carrying_shelf.id if agent.carrying_shelf else 0
    return agent.x, agent.y, agent.z, agent.dir, shelf


def assert_consistent_state(warehouse):
    positions = [(a.x, a.y, a.z) for a in warehouse.agents]
    assert len(set(positions)) == len(positions), f"two drones share a cell: {positions}"
    carried = set()
    for agent in warehouse.agents:
        assert 0 <= agent.x < warehouse.grid_size[1]
        assert 0 <= agent.y < warehouse.grid_size[0]
        assert agent.z in (0, 1)
        if agent.carrying_shelf:
            assert agent.carrying_shelf.id not in carried, "container carried twice"
            carried.add(agent.carrying_shelf.id)
            assert (agent.carrying_shelf.x, agent.carrying_shelf.y) == (agent.x, agent.y)
    stationary = [(s.x, s.y) for s in warehouse.shelfs if s.id not in carried]
    assert len(set(stationary)) == len(stationary), "stationary containers overlap"
    for x, y in stationary:
        assert not warehouse.highways[y, x], f"container left in a corridor at {(x, y)}"
    for agent in warehouse.agents:
        if agent.carrying_shelf and agent.z == 0:
            assert (agent.x, agent.y) not in stationary
    queue = [shelf.id for shelf in warehouse.request_queue]
    assert len(set(queue)) == len(queue) == warehouse.request_queue_size


@pytest.mark.parametrize("n_agents", [1, 2, 3])
@pytest.mark.parametrize("target_deliveries", [None, 3])
def test_centralized_env_passes_gymnasium_checker(n_agents, target_deliveries):
    env = make_centralized(n_agents, max_steps=50, target_deliveries=target_deliveries)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(env, skip_render_check=True)
    messages = [str(w.message) for w in caught if "different from the unwrapped" not in str(w.message)]
    assert messages == []
    assert env.action_space.n == 7 ** n_agents
    env.close()


@pytest.mark.parametrize("n_agents", [1, 2, 3])
def test_joint_action_index_matches_agent_actions(n_agents):
    env = make_centralized(n_agents)
    env.reset(seed=0)
    for joint in range(env.action_space.n):
        actions = env.joint_to_agent_actions(joint)
        assert len(actions) == n_agents
        assert env.agent_to_joint_action(actions) == joint
    if n_agents == 2:
        assert env.joint_to_agent_actions(Action.ASCEND.value * 7 + Action.NOOP.value) == (
            Action.ASCEND.value, Action.NOOP.value)
    env.close()


@pytest.mark.parametrize("n_agents", [1, 2, 3])
def test_joint_mask_is_product_of_agent_masks(n_agents):
    env = make_centralized(n_agents)
    _, info = env.reset(seed=2)
    rng = np.random.default_rng(2)
    for _ in range(60):
        per_agent = env.unwrapped.get_action_masks()
        joint = env.action_masks()
        assert joint.shape == (env.action_space.n,) and joint.dtype == bool
        assert np.array_equal(joint, info["action_mask"])
        for index in range(env.action_space.n):
            actions = env.joint_to_agent_actions(index)
            expected = all(per_agent[i, a] for i, a in enumerate(actions))
            assert joint[index] == expected
        assert per_agent[:, Action.NOOP.value].all()
        action = int(rng.choice(np.flatnonzero(joint)))
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            _, info = env.reset()
    env.close()


@pytest.mark.parametrize("seed", range(20))
def test_masked_actions_never_change_the_state(seed):
    """Every action the mask rules out must be a no-op if it is taken anyway."""
    env = gym.make("rware-tiny-2ag-v2", disable_env_checker=True, max_steps=300)
    warehouse = env.unwrapped
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    checked = 0
    for _ in range(150):
        masks = warehouse.get_action_masks()
        for agent_index in range(warehouse.n_agents):
            for action in np.flatnonzero(~masks[agent_index]):
                trial = copy.deepcopy(warehouse)
                actions = [Action.NOOP.value] * warehouse.n_agents
                actions[agent_index] = int(action)
                before = agent_state(trial.agents[agent_index])
                _, rewards, _, _, info = trial.step(actions)
                assert agent_state(trial.agents[agent_index]) == before, Action(action)
                expected_cost = _ACTION_COSTS[Action(action)]
                if Action(action) in MOVE_ACTIONS:
                    assert info["blocked_moves"][agent_index]
                    expected_cost += _BLOCKED_MOVE_COST
                assert rewards[agent_index] == pytest.approx(-expected_cost)
                checked += 1
        actions = tuple(int(rng.choice(7, p=ROLLOUT_PROBS)) for _ in warehouse.agents)
        _, _, terminated, truncated, _ = env.step(actions)
        if terminated or truncated:
            break
    assert checked > 0


@pytest.mark.parametrize("seed", range(20))
def test_valid_actions_take_effect_when_no_other_drone_interferes(seed):
    env = gym.make("rware-tiny-2ag-v2", disable_env_checker=True, max_steps=300)
    warehouse = env.unwrapped
    env.reset(seed=seed)
    rng = np.random.default_rng(seed + 100)
    for _ in range(150):
        masks = warehouse.get_action_masks()
        for agent_index, agent in enumerate(warehouse.agents):
            for action in (Action.FORWARD, Action.ASCEND, Action.DESCEND, Action.TOGGLE_LOAD):
                if not masks[agent_index, action.value]:
                    continue
                trial = copy.deepcopy(warehouse)
                trial_agent = trial.agents[agent_index]
                trial_agent.req_action = action
                target = (*trial_agent.req_location(trial.grid_size), trial_agent.z)
                if action == Action.ASCEND:
                    target = (trial_agent.x, trial_agent.y, 1)
                elif action == Action.DESCEND:
                    target = (trial_agent.x, trial_agent.y, 0)
                if any((a.x, a.y, a.z) == target for a in trial.agents if a is not trial_agent):
                    continue  # another drone occupies the target; conflicts are not masked
                actions = [Action.NOOP.value] * warehouse.n_agents
                actions[agent_index] = action.value
                before = agent_state(trial_agent)
                trial.step(actions)
                assert agent_state(trial.agents[agent_index]) != before, action
        actions = tuple(int(rng.choice(7, p=ROLLOUT_PROBS)) for _ in warehouse.agents)
        _, _, terminated, truncated, _ = env.step(actions)
        if terminated or truncated:
            break


def masked_guided_actions(warehouse, mask, rng, ignore_mask_prob=0.0):
    """Random valid actions, biased towards loading and moving so rollouts deliver often.

    With probability ``ignore_mask_prob`` a drone instead takes a uniformly random action,
    masked or not, so that invalid actions are exercised as well.
    """
    weights = {Action.TOGGLE_LOAD.value: 8.0, Action.FORWARD.value: 4.0, Action.DESCEND.value: 3.0}
    actions = []
    for agent_mask in mask:
        if rng.random() < ignore_mask_prob:
            actions.append(int(rng.integers(len(Action))))
            continue
        valid = np.flatnonzero(agent_mask)
        p = np.array([weights.get(int(v), 1.0) for v in valid])
        actions.append(int(rng.choice(valid, p=p / p.sum())))
    return tuple(actions)


@pytest.mark.parametrize("reward_type", [RewardType.INDIVIDUAL, RewardType.GLOBAL, RewardType.TWO_STAGE])
def test_random_rollouts_keep_state_consistent_and_rewards_add_up(reward_type):
    n_agents = 3
    deliveries = 0
    returns = 0
    for seed in range(ROLLOUT_SEEDS):
        env = gym.make(f"rware-tiny-{n_agents}ag-v2", disable_env_checker=True,
                       reward_type=reward_type, max_steps=500)
        warehouse = env.unwrapped
        _, info = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(500):
            actions = masked_guided_actions(warehouse, info["action_mask"], rng,
                                            ignore_mask_prob=0.1)
            before = warehouse.deliveries_completed
            awaiting_return = [a.carrying_shelf is not None and a.has_delivered for a in warehouse.agents]
            _, rewards, terminated, truncated, info = env.step(actions)
            assert_consistent_state(warehouse)
            delivered = warehouse.deliveries_completed - before
            returned = sum(1 for agent, waiting in zip(warehouse.agents, awaiting_return)
                           if waiting and agent.carrying_shelf is None)
            deliveries += delivered
            returns += returned
            costs = sum(_ACTION_COSTS[Action(a)] + (_BLOCKED_MOVE_COST if blocked else 0.0)
                        for a, blocked in zip(actions, info["blocked_moves"]))
            gained = sum(rewards) + costs
            if reward_type == RewardType.INDIVIDUAL:
                assert gained == pytest.approx(_DELIVERY_REWARD * delivered)
            elif reward_type == RewardType.GLOBAL:
                assert gained == pytest.approx(_DELIVERY_REWARD * delivered * n_agents)
            else:
                assert gained == pytest.approx(_DELIVERY_REWARD / 2 * (delivered + returned))
            if terminated or truncated:
                break
        env.close()
    assert deliveries > 0
    if reward_type == RewardType.TWO_STAGE:
        assert returns > 0


def place_drone(warehouse, agent, x, y, z=0, direction=Direction.UP, shelf=None):
    """Put a drone (and the container it carries) at a given cell; call _recalc_grid after."""
    agent.x, agent.y, agent.z, agent.dir = x, y, z, direction
    agent.carrying_shelf = shelf
    agent.has_delivered = False
    if shelf is not None:
        shelf.x, shelf.y = x, y


# Literal values from the README, kept independent of the module constants on purpose.
README_DELIVERY = 10.0
README_WAIT_COST = 0.01


@pytest.mark.parametrize("reward_type", [RewardType.INDIVIDUAL, RewardType.GLOBAL])
@pytest.mark.parametrize("seed", range(5))
def test_centralized_team_reward_for_one_delivery(reward_type, seed):
    env = make_centralized(2, reward_type=reward_type, max_steps=50)
    env.reset(seed=seed)
    warehouse = env.unwrapped
    carrier, idle = warehouse.agents
    place_drone(warehouse, carrier, *warehouse.goals[0], shelf=warehouse.request_queue[0])
    place_drone(warehouse, idle, 0, 0)
    warehouse._recalc_grid()

    _, reward, _, _, _ = env.step(env.agent_to_joint_action((Action.NOOP.value, Action.NOOP.value)))

    assert warehouse.deliveries_completed == 1
    assert reward == pytest.approx(README_DELIVERY - 2 * README_WAIT_COST)
    env.close()


@pytest.mark.parametrize("reward_type", [RewardType.INDIVIDUAL, RewardType.GLOBAL])
@pytest.mark.parametrize("seed", range(5))
def test_centralized_team_reward_for_two_deliveries_in_one_step(reward_type, seed):
    env = make_centralized(2, reward_type=reward_type, max_steps=50)
    env.reset(seed=seed)
    warehouse = env.unwrapped
    assert warehouse.request_queue_size == 2
    for agent, goal, shelf in zip(warehouse.agents, warehouse.goals, list(warehouse.request_queue)):
        place_drone(warehouse, agent, *goal, shelf=shelf)
    warehouse._recalc_grid()

    _, reward, _, _, _ = env.step(env.agent_to_joint_action((Action.NOOP.value, Action.NOOP.value)))

    assert warehouse.deliveries_completed == 2
    assert reward == pytest.approx(2 * README_DELIVERY - 2 * README_WAIT_COST)
    env.close()


@pytest.mark.parametrize("requested_goal", [0, 1])
@pytest.mark.parametrize("seed", range(60))
def test_carried_container_is_never_drawn_as_new_request(requested_goal, seed):
    """A drone waiting on a goal with an unrequested container must not be paid."""
    env = gym.make("rware-tiny-2ag-v2", disable_env_checker=True,
                   reward_type=RewardType.INDIVIDUAL, max_steps=50)
    env.reset(seed=seed)
    warehouse = env.unwrapped
    drone_a, drone_b = warehouse.agents
    requested = warehouse.request_queue[0]
    unrequested = next(s for s in warehouse.shelfs if s not in warehouse.request_queue)
    # The goals are checked in order, so both orders are covered: B's goal checked
    # after A's delivery (same-step payout) and before it (payout on a later step).
    goal_a = warehouse.goals[requested_goal]
    goal_b = warehouse.goals[1 - requested_goal]
    place_drone(warehouse, drone_a, *goal_a, shelf=requested)
    place_drone(warehouse, drone_b, *goal_b, shelf=unrequested)
    warehouse._recalc_grid()

    _, rewards, _, _, _ = env.step([Action.NOOP.value, Action.NOOP.value])

    assert warehouse.deliveries_completed == 1
    assert rewards[1] == pytest.approx(-README_WAIT_COST)
    assert unrequested not in warehouse.request_queue
    env.close()


@pytest.mark.parametrize("direction", list(Direction))
def test_direction_and_load_image_layers_use_row_column_order(direction):
    layers = [ImageLayer.AGENT_DIRECTION, ImageLayer.AGENT_LOAD]
    env = gym.make("rware-tiny-2ag-v2", disable_env_checker=True,
                   observation_type=ObservationType.IMAGE,
                   image_observation_layers=layers, image_observation_directional=False)
    env.reset(seed=0)
    warehouse = env.unwrapped
    height, width = warehouse.grid_size
    assert height != width  # a square grid would hide a swapped index
    x, y = 2, height - 1  # bottom row: y is out of range as a column index
    shelf = next(s for s in warehouse.shelfs if s not in warehouse.request_queue)
    place_drone(warehouse, warehouse.agents[0], x, y, direction=direction, shelf=shelf)
    place_drone(warehouse, warehouse.agents[1], 0, 0, z=1)
    warehouse._recalc_grid()

    observations, *_ = env.step([Action.NOOP.value, Action.NOOP.value])

    centre = warehouse.sensor_range
    assert observations[0][0, centre, centre] == direction.value + 1
    assert observations[0][1, centre, centre] == 1.0
    image = warehouse.get_global_image(image_layers=layers, recompute=True)
    assert image[0, y, x] == direction.value + 1
    assert image[1, y, x] == 1.0
    assert image[1].sum() == 1.0  # only the loaded drone is marked
    env.close()


def test_episode_ends_by_target_or_by_time_limit():
    env = make_centralized(2, max_steps=5)
    env.reset(seed=0)
    flags = [env.step(0)[2:4] for _ in range(5)]
    assert flags[:-1] == [(False, False)] * 4
    assert flags[-1] == (False, True)

    env = make_centralized(2, max_steps=500, target_deliveries=1)
    env.reset(seed=0)
    warehouse = env.unwrapped
    shelf = warehouse.request_queue[0]
    agent = warehouse.agents[0]
    goal_x, goal_y = warehouse.goals[0]
    other = warehouse.agents[1]
    if (other.x, other.y) == (goal_x, goal_y):
        other.x, other.y = 0, 0
    agent.x, agent.y, agent.z = goal_x, goal_y, 0
    shelf.x, shelf.y = goal_x, goal_y
    agent.carrying_shelf = shelf
    warehouse._recalc_grid()
    _, reward, terminated, truncated, _ = env.step(0)
    assert terminated and not truncated
    assert reward > 0


def test_seeded_reset_is_reproducible():
    def rollout(seed):
        env = make_centralized(2, max_steps=200)
        observation, _ = env.reset(seed=seed)
        rng = np.random.default_rng(0)
        trace = [observation]
        for _ in range(200):
            observation, _, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
            trace.append(observation)
            if terminated or truncated:
                break
        return np.stack(trace)

    assert np.array_equal(rollout(7), rollout(7))
    assert not np.array_equal(rollout(7)[0], rollout(8)[0])


def test_layout_can_be_left_out_of_the_state():
    full = make_centralized(2)
    compact = CentralizedWarehouse(gym.make("rware-tiny-2ag-v2", disable_env_checker=True),
                                   include_layout=False)
    full_obs, _ = full.reset(seed=3)
    compact_obs, _ = compact.reset(seed=3)
    grid_cells = np.prod(full.unwrapped.grid_size)
    assert full_obs.shape[0] - compact_obs.shape[0] == 2 * grid_cells
    assert np.array_equal(full_obs[2 * grid_cells:], compact_obs)
    assert compact.observation_space.contains(compact_obs)
