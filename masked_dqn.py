"""Stable-Baselines3 DQN with state-dependent action masks for flat observations."""

import numpy as np
import torch as th
import torch.nn.functional as F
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


class DoubleDQN(DQN):
    """DQN with an optional Double DQN target: ``double_q`` selects next actions with the online network."""

    def __init__(self, *args, double_q=False, **kwargs):
        self.double_q = double_q
        super().__init__(*args, **kwargs)

    def train(self, gradient_steps, batch_size=100):
        if not self.double_q:
            return super().train(gradient_steps, batch_size)
        # Same as DQN.train except for the Double DQN target.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
            with th.no_grad():
                # The online network is masked, so the chosen next action is always valid.
                next_actions = self.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
                next_q_values = th.gather(self.q_net_target(replay_data.next_observations),
                                          dim=1, index=next_actions)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values
            current_q_values = th.gather(self.q_net(replay_data.observations),
                                         dim=1, index=replay_data.actions.long())
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


class MaskedDQN(DoubleDQN):
    """DoubleDQN that only explores, acts and bootstraps through valid actions."""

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
