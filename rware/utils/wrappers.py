import math
from itertools import combinations, permutations

import gymnasium as gym
import numpy as np

from rware.warehouse import _LAYER_SHELFS


class CentralizedWarehouse(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Expose the full warehouse state and one joint action for all agents.

    The float32 observation has a stable order:
    - row-major highway map, then row-major goal map (only when
      ``include_layout`` is True);
    - for each agent by ID: x, y, z (0 in 2D), direction, carried shelf ID
      (0 means none), and the two-stage delivery flag;
    - for each shelf by ID: x, y, requesting flag, carrying agent ID (0 if
      stationary); carried shelves have the same x/y as their carrier;
    - elapsed steps, inactive steps, and deliveries completed (-1 when the
      corresponding limit or delivery target is off);
    - optionally, per agent: normalized x/y offset to the nearest requested
      shelf and a flag for carrying a requested shelf. An agent carrying a
      requested shelf sees zero offset;
    - optionally, per agent: normalized x/y offset to the current task target
      and flags for pickup, delivery, and putting a box away. The optional
      action mask comes last.

    The joint action is the row-major index of the per-agent actions, so for
    two agents with seven actions each it is ``a0 * 7 + a1``.
    ``action_masks()`` and ``info["action_mask"]`` give the matching boolean
    mask over joint actions. By default it combines the per-agent masks.
    With ``joint_action_masking``, it also excludes simultaneous actions
    with a shared destination or a two-agent position swap.

    With normalize_coordinates enabled, absolute x/y positions are scaled to
    [0, 1] along each map axis. Shelf IDs and agent IDs are one-based, as in
    RWARE. The wrapper requires discrete, message-free actions and supports
    the original 2D RWARE as well as the two-level version.
    """

    def __init__(self, env, include_layout: bool = True, include_action_mask: bool = False,
                 include_request_features: bool = False, include_task_target_features: bool = False,
                 normalize_coordinates: bool = False, joint_action_masking: bool = False):
        gym.utils.RecordConstructorArgs.__init__(
            self, include_layout=include_layout, include_action_mask=include_action_mask,
            include_request_features=include_request_features,
            include_task_target_features=include_task_target_features,
            normalize_coordinates=normalize_coordinates,
            joint_action_masking=joint_action_masking,
        )
        gym.Wrapper.__init__(self, env)
        warehouse = env.unwrapped
        spaces = env.action_space
        if (warehouse.msg_bits != 0
                or not isinstance(spaces, gym.spaces.Tuple)
                or len(spaces.spaces) != warehouse.n_agents
                or not all(isinstance(space, gym.spaces.Discrete) and space.start == 0
                           for space in spaces.spaces)):
            raise ValueError("CentralizedWarehouse requires discrete, message-free actions")

        self.include_layout = include_layout
        self.include_action_mask = include_action_mask
        self.include_request_features = include_request_features
        self.include_task_target_features = include_task_target_features
        height, width = warehouse.grid_size
        self._x_divisor = max(1, width - 1) if normalize_coordinates else 1
        self._y_divisor = max(1, height - 1) if normalize_coordinates else 1
        if include_task_target_features:
            self._storage_cells = [(x, y) for y, x in np.argwhere(warehouse.highways == 0)]
        self._action_counts = tuple(int(space.n) for space in spaces.spaces)
        self.action_space = gym.spaces.Discrete(math.prod(self._action_counts))
        self._joint_actions = None
        if joint_action_masking and warehouse.n_agents > 1:
            self._joint_actions = np.indices(self._action_counts).reshape(warehouse.n_agents, -1)
        self.reward_range = tuple(bound * warehouse.n_agents for bound in warehouse.reward_range)
        self._shelf_count = int(np.count_nonzero(warehouse.highways == 0))
        grid_cells = math.prod(warehouse.grid_size)
        layout_size = 2 * grid_cells if include_layout else 0
        observation_size = layout_size + 6 * warehouse.n_agents + 4 * self._shelf_count + 3
        if include_request_features:
            observation_size += 3 * warehouse.n_agents
        if include_task_target_features:
            observation_size += 5 * warehouse.n_agents
        high = max(
            *warehouse.grid_size,
            self._shelf_count,
            warehouse.n_agents,
            warehouse.max_steps or 0,
            warehouse.max_inactivity_steps or 0,
            getattr(warehouse, "target_deliveries", None) or 0,
        )
        if warehouse.max_steps is None:
            # without a step limit the elapsed and inactive counters are unbounded
            high = np.inf
        self.observation_space = gym.spaces.Box(
            low=-1, high=high, shape=(observation_size,), dtype=np.float32
        )
        if include_action_mask:
            # Keep the mask with each observation so it follows replay-buffer transitions.
            n = self.action_space.n
            self.observation_space = gym.spaces.Box(
                low=np.concatenate((self.observation_space.low, np.zeros(n, dtype=np.float32))),
                high=np.concatenate((self.observation_space.high, np.ones(n, dtype=np.float32))),
                dtype=np.float32,
            )

    def _global_observation(self):
        warehouse = self.env.unwrapped
        values = []
        if self.include_layout:
            goals = np.zeros(warehouse.grid_size, dtype=np.float32)
            for x, y in warehouse.goals:
                goals[y, x] = 1
            values.extend((*warehouse.highways.ravel(), *goals.ravel()))

        agents = sorted(warehouse.agents, key=lambda agent: agent.id)
        carriers = {}
        for agent in agents:
            shelf_id = agent.carrying_shelf.id if agent.carrying_shelf else 0
            if shelf_id:
                carriers[shelf_id] = agent.id
            values.extend((agent.x / self._x_divisor, agent.y / self._y_divisor,
                           getattr(agent, "z", 0), agent.dir.value,
                           shelf_id, int(agent.has_delivered)))

        requests = {shelf.id for shelf in warehouse.request_queue}
        for shelf in sorted(warehouse.shelfs, key=lambda shelf: shelf.id):
            values.extend((shelf.x / self._x_divisor, shelf.y / self._y_divisor,
                           int(shelf.id in requests), carriers.get(shelf.id, 0)))

        values.extend((warehouse._cur_steps if warehouse.max_steps else -1,
                       warehouse._cur_inactive_steps if warehouse.max_inactivity_steps else -1,
                       warehouse.deliveries_completed if getattr(warehouse, "target_deliveries", None) is not None else -1))
        if self.include_request_features:
            height, width = warehouse.grid_size
            for agent in agents:
                if agent.carrying_shelf in warehouse.request_queue:
                    values.extend((0.0, 0.0, 1.0))
                else:
                    requested = min(warehouse.request_queue, key=lambda shelf: (
                        abs(shelf.x - agent.x) + abs(shelf.y - agent.y), shelf.id
                    ), default=None)
                    dx = (requested.x - agent.x) / max(1, width - 1) if requested else 0.0
                    dy = (requested.y - agent.y) / max(1, height - 1) if requested else 0.0
                    values.extend((dx, dy, 0.0))
        if self.include_task_target_features:
            for agent in agents:
                values.extend(self._task_target_features(warehouse, agent, requests))
        return np.asarray(values, dtype=np.float32)

    def _task_target_features(self, warehouse, agent, requests):
        shelf = agent.carrying_shelf
        if shelf is None:
            targets = [(s.x, s.y) for s in warehouse.request_queue]
            phase = (1.0, 0.0, 0.0)
        elif shelf.id in requests:
            targets = warehouse.goals
            phase = (0.0, 1.0, 0.0)
        else:
            # A box already on this drone does not block its own unloading cell.
            targets = [(x, y) for x, y in self._storage_cells
                       if warehouse.grid[_LAYER_SHELFS, y, x] in (0, shelf.id)]
            phase = (0.0, 0.0, 1.0)

        x, y = min(targets, key=lambda xy: (
            abs(xy[0] - agent.x) + abs(xy[1] - agent.y), xy[1], xy[0]
        ), default=(agent.x, agent.y))
        height, width = warehouse.grid_size
        return ((x - agent.x) / max(1, width - 1), (y - agent.y) / max(1, height - 1), *phase)

    def action_masks(self) -> np.ndarray:
        """Boolean mask over joint actions, in the same order as the action index."""
        return self._joint_action_mask(self.env.unwrapped.get_action_masks())

    def _joint_action_mask(self, per_agent) -> np.ndarray:
        joint = per_agent[0]
        for mask in per_agent[1:]:
            joint = np.logical_and.outer(joint, mask).ravel()
        if self._joint_actions is not None:
            warehouse = self.env.unwrapped
            destinations = warehouse.get_action_destinations()
            starts = destinations[:, warehouse.action_type.NOOP.value]
            targets = destinations[np.arange(len(starts))[:, None], self._joint_actions]
            for first, second in combinations(range(len(starts)), 2):
                same_target = (targets[first] == targets[second]).all(axis=-1)
                swap = ((targets[first] == starts[second]).all(axis=-1)
                        & (targets[second] == starts[first]).all(axis=-1))
                joint &= ~(same_target | swap)
        return joint

    def joint_to_agent_actions(self, action) -> tuple:
        return tuple(int(a) for a in np.unravel_index(int(action), self._action_counts))

    def agent_to_joint_action(self, actions) -> int:
        return int(np.ravel_multi_index(tuple(int(a) for a in actions), self._action_counts))

    def _with_mask(self, info):
        info = dict(info)
        per_agent = info.get("action_mask")
        if per_agent is None:
            per_agent = self.env.unwrapped.get_action_masks()
        info["agent_action_mask"] = per_agent
        info["action_mask"] = self._joint_action_mask(per_agent)
        return info

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        info = self._with_mask(info)
        return self._observation(info), info

    def _observation(self, info):
        state = self._global_observation()
        if self.include_action_mask:
            return np.concatenate((state, info["action_mask"]))
        return state

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid joint action: {action!r}")
        actions = self.joint_to_agent_actions(action)
        _, rewards, terminated, truncated, info = self.env.step(actions)
        # GLOBAL shares each delivery reward, but action costs remain per-agent.
        if self.env.unwrapped.reward_type.name == "GLOBAL":
            if "shared_delivery_reward" in info:
                reward = float(sum(rewards) - (len(rewards) - 1) * info["shared_delivery_reward"])
            else:
                reward = float(rewards[0])
        else:
            reward = float(sum(rewards))
        info = self._with_mask(info)
        info["agent_rewards"] = tuple(float(value) for value in rewards)
        return self._observation(info), reward, terminated, truncated, info


class PotentialShaping(gym.Wrapper):
    """Add potential-based reward shaping, F = gamma * phi(s') - phi(s) (Ng et al., 1999).

    phi(s) = -scale * sum over drones of the remaining Manhattan distance of
    the drone's current task, ignoring altitude because the flight level is
    open:
    - empty: to its assigned requested box plus from that box to the nearest
      goal (so picking up the box does not lower phi). Requests not already
      carried are assigned to empty drones with the smallest total distance;
      a drone left without a request contributes zero;
    - carrying a requested box: to the nearest goal;
    - carrying any other box: to the nearest free storage cell.
    Terminal states have phi = 0. The shaping preserves the optimal policy.
    The unshaped reward is kept in ``info["unshaped_reward"]``.
    """

    def __init__(self, env, gamma: float, scale: float):
        super().__init__(env)
        self.gamma = gamma
        self.scale = scale
        warehouse = env.unwrapped
        self._storage_cells = [(int(x), int(y)) for y, x in np.argwhere(warehouse.highways == 0)]
        self._potential = 0.0

    @staticmethod
    def _distance(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _nearest(self, start, cells):
        return min((self._distance(start, cell) for cell in cells), default=0)

    def task_distances(self):
        """Remaining task distance per drone, in agent ID order."""
        warehouse = self.env.unwrapped
        agents = sorted(warehouse.agents, key=lambda agent: agent.id)
        carried = {agent.carrying_shelf for agent in agents if agent.carrying_shelf}
        stationary = {(shelf.x, shelf.y) for shelf in warehouse.shelfs if shelf not in carried}
        free_storage = [cell for cell in self._storage_cells if cell not in stationary]
        requests = [shelf for shelf in warehouse.request_queue if shelf not in carried]
        distances = [0] * len(agents)
        empty = []
        for index, agent in enumerate(agents):
            position = (agent.x, agent.y)
            if agent.carrying_shelf is None:
                empty.append(index)
            elif agent.carrying_shelf in warehouse.request_queue:
                distances[index] = self._nearest(position, warehouse.goals)
            else:
                distances[index] = self._nearest(position, free_storage)

        def trip(index, shelf):
            if shelf is None:
                return 0
            agent = agents[index]
            box = (shelf.x, shelf.y)
            return self._distance((agent.x, agent.y), box) + self._nearest(box, warehouse.goals)

        if empty:
            # Pad with None so drones may stay unassigned when requests run out.
            options = requests + [None] * max(0, len(empty) - len(requests))
            best = min(permutations(options, len(empty)),
                       key=lambda chosen: sum(trip(i, shelf) for i, shelf in zip(empty, chosen)))
            for index, shelf in zip(empty, best):
                distances[index] = trip(index, shelf)
        return distances

    def potential(self):
        return -self.scale * sum(self.task_distances())

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._potential = self.potential()
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        potential = 0.0 if terminated else self.potential()
        info = dict(info)
        info["unshaped_reward"] = reward
        reward = reward + self.gamma * potential - self._potential
        self._potential = potential
        return observation, reward, terminated, truncated, info


class FlattenAgents(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        sa_action_space = [len(self.unwrapped.action_type), *env.msg_bits * (2,)]
        if len(sa_action_space) == 1 and self.unwrapped.n_agents == 1:
            sa_action_space = gym.spaces.Discrete(sa_action_space[0])
        else:
            sa_action_space = gym.spaces.MultiDiscrete(
                self.unwrapped.n_agents * sa_action_space
            )
        self.action_space = sa_action_space

        self.observation_space = gym.spaces.Tuple(
            tuple(space for space in self.observation_space)
        )

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        return np.concatenate(
            [
                gym.spaces.flatten(s, o)
                for s, o in zip(self.observation_space, observation)
            ]
        ), info

    def step(self, action):
        try:
            action = np.split(action, self.unwrapped.n_agents)
        except (AttributeError, IndexError):
            action = [action]

        observation, reward, done, truncated, info = super().step(action)
        observation = np.concatenate(
            [
                gym.spaces.flatten(s, o)
                for s, o in zip(self.observation_space, observation)
            ]
        )
        reward = np.sum(reward)
        return observation, reward, done, truncated, info


class DictAgents(gym.Wrapper):
    def reset(self, **kwargs):
        observation = super().reset(**kwargs)
        digits = int(math.log10(self.unwrapped.n_agents)) + 1
        return {f"agent_{i:{digits}}": obs_i for i, obs_i in enumerate(observation)}

    def step(self, action):
        digits = int(math.log10(self.unwrapped.n_agents)) + 1
        keys = [f"agent_{i:{digits}}" for i in range(self.unwrapped.n_agents)]
        assert keys == sorted(action.keys())

        # unwrap actions
        action = [action[key] for key in sorted(action.keys())]

        # step
        observation, reward, done, truncated, info = super().step(action)

        # wrap observations, rewards and dones
        observation = {
            f"agent_{i:{digits}}": obs_i for i, obs_i in enumerate(observation)
        }
        reward = {f"agent_{i:{digits}}": rew_i for i, rew_i in enumerate(reward)}
        done_dict = {
            f"agent_{i:{digits}}": done for i in range(self.unwrapped.n_agents)
        }
        truncated_dict = {
            f"agent_{i:{digits}}": truncated for i in range(self.unwrapped.n_agents)
        }

        return observation, reward, done_dict, truncated_dict, info


class FlattenSAObservation(gym.ObservationWrapper):
    r"""Observation wrapper that flattens the observation."""

    def __init__(self, env):
        super(FlattenSAObservation, self).__init__(env)

        ma_spaces = []

        for sa_obs in env.observation_space:
            flatdim = gym.spaces.flatdim(sa_obs)
            ma_spaces += [
                gym.spaces.Box(
                    low=-float("inf"),
                    high=float("inf"),
                    shape=(flatdim,),
                    dtype=np.float32,
                )
            ]

        self.observation_space = gym.spaces.Tuple(tuple(ma_spaces))

    def observation(self, observation):
        return [
            gym.spaces.flatten(obs_space, obs)
            for obs_space, obs in zip(self.env.observation_space, observation)
        ]
