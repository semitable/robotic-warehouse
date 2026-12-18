import os
import sys

import gymnasium as gym
import numpy as np
import pytest

from rware.warehouse import Warehouse, RewardType
from rware.utils.wrappers import FlattenAgents, DictAgents


TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(TEST_DIR, os.pardir))
sys.path.insert(0, PROJECT_DIR)


@pytest.fixture
def env_single_agent():
    env = Warehouse(3, 8, 3, 1, 0, 1, 5, None, None, RewardType.GLOBAL)
    env.reset()
    return env


@pytest.fixture
def env_double_agent():
    env = Warehouse(3, 8, 3, 2, 0, 1, 5, None, None, RewardType.GLOBAL)
    env.reset()
    return env


@pytest.fixture
def env_double_agent_with_msg():
    env = Warehouse(3, 8, 3, 2, 2, 1, 5, None, None, RewardType.GLOBAL)
    env.reset()
    return env


def test_flatten_agents_0(env_single_agent):
    env = FlattenAgents(env_single_agent)
    obs, _ = env.reset()
    assert len(obs.shape) == 1
    obs, rew, done, _, _ = env.step(env.action_space.sample())
    assert len(obs.shape) == 1
    assert rew.shape == ()
    assert type(done) is bool


def test_flatten_agents_1(env_double_agent):
    env = FlattenAgents(env_double_agent)
    obs, _ = env.reset()
    assert len(obs.shape) == 1
    obs, rew, done, _, _ = env.step(env.action_space.sample())
    assert len(obs.shape) == 1
    assert rew.shape == ()
    assert type(done) is bool


def test_flatten_agents_2(env_double_agent_with_msg):
    env = FlattenAgents(env_double_agent_with_msg)
    obs, _ = env.reset()
    assert len(obs.shape) == 1
    obs, rew, done, _, _ = env.step(env.action_space.sample())
    assert len(obs.shape) == 1
    assert rew.shape == ()
    assert type(done) is bool


def test_flatten_agents_gym_make():
    env = FlattenAgents(gym.make("rware-tiny-2ag-v2"))
    obs, _ = env.reset(seed=0)
    assert len(obs.shape) == 1
    obs, rew, _, _, _ = env.step(env.action_space.sample())
    assert len(obs.shape) == 1
    assert rew.shape == ()


def test_dict_agents(env_double_agent):
    env = DictAgents(env_double_agent)
    keys = ["agent_0", "agent_1"]
    obs, info = env.reset()
    assert isinstance(info, dict)
    assert list(obs) == keys
    assert all(isinstance(o, np.ndarray) for o in obs.values())

    obs, rew, done, truncated, _ = env.step({key: 0 for key in keys})
    assert list(obs) == list(rew) == list(done) == list(truncated) == keys


def test_dict_agents_zero_padded_keys():
    env = DictAgents(Warehouse(3, 8, 3, 12, 0, 1, 5, None, None, RewardType.GLOBAL))
    keys = [f"agent_{i:02}" for i in range(12)]
    obs, _ = env.reset()
    assert list(obs) == keys

    obs, _, _, _, _ = env.step({key: 0 for key in keys})
    assert list(obs) == keys
