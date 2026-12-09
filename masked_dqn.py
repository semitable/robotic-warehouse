"""Stable-Baselines3 DQN with state-dependent action masks for flat observations."""

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork


class WarehouseFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space, mask_size):
        super().__init__(observation_space, features_dim=observation_space.shape[0] - mask_size)

    def forward(self, observations):
        # The mask constrains action selection without changing the network inputs.
        return observations[..., :self.features_dim]


class MaskedQNetwork(QNetwork):
    def forward(self, observation):
        values = super().forward(observation)
        valid = observation[..., -self.action_space.n:].bool()
        return values.masked_fill(~valid, -float("inf"))


class MaskedDQNPolicy(DQNPolicy):
    def make_features_extractor(self):
        return WarehouseFeatures(self.observation_space, self.action_space.n)

    def make_q_net(self):
        # SB3 uses this for both the policy and the target network.
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return MaskedQNetwork(**net_args).to(self.device)


class MaskedDQN(DQN):
    def _sample_valid_actions(self, observation):
        n = self.action_space.n
        masks = np.asarray(observation[..., -n:], dtype=np.int8).reshape(-1, n)
        actions = [self.action_space.sample(mask=mask) for mask in masks]
        return np.asarray(actions, dtype=np.int64).reshape(observation.shape[:-1])

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # The library samples directly from the action space during warm-up.
        if self.num_timesteps < learning_starts:
            actions = self._sample_valid_actions(self._last_obs)
            return actions, actions
        return super()._sample_action(learning_starts, action_noise, n_envs)

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        if not deterministic and np.random.rand() < self.exploration_rate:
            return self._sample_valid_actions(observation), state
        return self.policy.predict(observation, state, episode_start, deterministic=True)
