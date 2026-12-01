"""CPU discrete SAC with dynamic legal-action masks for the YC experiment."""

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.logger import configure


class MaskedDiscreteSAC:
    def __init__(self, policy, env, *, seed, verbose=0, tensorboard_log=None, **kwargs):
        self.env = env
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.shape = tuple(map(int, env.observation_space.shape))
        self.n_actions = int(env.action_space.n)
        self.gamma = kwargs.get("gamma", 0.99)
        self.alpha = 0.02
        self.capacity = 10_000
        self.batch_size = 64
        self.warmup = 256
        self.num_timesteps = 0
        self.logger = configure(format_strings=[])
        architecture = kwargs.get("policy_kwargs", {}).get("net_arch") or [64, 64]
        self.actor_layers = architecture.get("pi", [64, 64]) if isinstance(architecture, dict) else architecture
        critic_layers = architecture.get("vf", [64, 64]) if isinstance(architecture, dict) else architecture
        self.activation = kwargs.get("policy_kwargs", {}).get("activation_fn", nn.Tanh)
        self.actor = self._network(self.actor_layers)
        self.critics = nn.ModuleList([self._network(critic_layers) for _ in range(2)])
        self.targets = nn.ModuleList([self._network(critic_layers) for _ in range(2)])
        self.targets.load_state_dict(self.critics.state_dict())
        lr = kwargs.get("learning_rate", 3e-4)
        lr = lr(1.0) if callable(lr) else lr
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=lr)

    def _network(self, layers):
        sizes = [int(np.prod(self.shape)), *layers]
        modules = [nn.Flatten()]
        for left, right in zip(sizes, sizes[1:]):
            modules.extend([nn.Linear(left, right), self.activation()])
        return nn.Sequential(*modules, nn.Linear(sizes[-1], self.n_actions))

    def get_env(self):
        return self.env

    def _distribution(self, obs, mask):
        logits = self.actor(obs).masked_fill(~mask, -torch.inf)
        log_prob = logits.log_softmax(dim=-1)
        return log_prob.exp(), log_prob.masked_fill(~mask, 0)

    def predict(self, observation, *, action_masks, deterministic=False):
        mask = np.asarray(action_masks, dtype=bool).reshape(self.n_actions)
        if not mask.any():
            raise ValueError("No legal action in the current state")
        obs = torch.as_tensor(np.asarray(observation), dtype=torch.float32).reshape(1, *self.shape)
        with torch.no_grad():
            probabilities, _ = self._distribution(obs, torch.as_tensor(mask))
        if deterministic:
            return probabilities.argmax(dim=-1).item(), None
        return torch.multinomial(probabilities, 1).item(), None

    def _update(self, batch):
        obs, masks, actions, rewards, next_obs, next_masks, terminal = batch
        with torch.no_grad():
            probabilities, log_prob = self._distribution(next_obs, next_masks)
            next_q = torch.minimum(self.targets[0](next_obs), self.targets[1](next_obs))
            value = (probabilities * (next_q - self.alpha * log_prob)).sum(dim=1)
            target = rewards + self.gamma * (~terminal) * value
        critic_loss = sum(nn.functional.mse_loss(q(obs).gather(1, actions[:, None]).squeeze(1), target)
                          for q in self.critics)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        with torch.no_grad():
            q_value = torch.minimum(self.critics[0](obs), self.critics[1](obs))
        probabilities, log_prob = self._distribution(obs, masks)
        actor_loss = (probabilities * (self.alpha * log_prob - q_value)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        with torch.no_grad():
            for target_param, param in zip(self.targets.parameters(), self.critics.parameters()):
                target_param.lerp_(param, 0.005)

    def learn(self, *, total_timesteps, callback, reset_num_timesteps=True, progress_bar=False):
        capacity = min(self.capacity, total_timesteps)
        replay = [
            np.empty((capacity, *self.shape), dtype=np.float32),
            np.empty((capacity, self.n_actions), dtype=bool),
            np.empty(capacity, dtype=np.int64),
            np.empty(capacity, dtype=np.float32),
            np.empty((capacity, *self.shape), dtype=np.float32),
            np.empty((capacity, self.n_actions), dtype=bool),
            np.empty(capacity, dtype=bool),
        ]
        callback.init_callback(self)
        obs, _ = self.env.reset()
        mask = np.asarray(self.env.action_masks(), dtype=bool).copy()
        for step in range(total_timesteps):
            if not mask.any():
                raise ValueError("No legal action in training")
            action = (int(self.rng.choice(np.flatnonzero(mask))) if step < self.warmup
                      else self.predict(obs, action_masks=mask)[0])
            index = step % capacity
            replay[0][index] = obs
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            # The baseline episodes end at the simulator boundary.
            next_mask = np.ones_like(mask) if done else np.asarray(self.env.action_masks(), dtype=bool).copy()
            if not next_mask.any():
                raise ValueError("No legal action in a nonterminal next state")
            for column, value in zip(replay[1:], (mask, action, reward, next_obs, next_mask, done)):
                column[index] = value
            if step >= self.warmup:
                indices = self.rng.integers(min(step + 1, capacity), size=self.batch_size)
                self._update([torch.from_numpy(column[indices]) for column in replay])
            self.num_timesteps = step + 1
            if not callback.on_step():
                break
            if done:
                obs, _ = self.env.reset()
                mask = np.asarray(self.env.action_masks(), dtype=bool).copy()
            else:
                obs, mask = next_obs, next_mask
        return self

    def save(self, path):
        # Use the inherited checkpoint filename convention for evaluation discovery.
        torch.save({"shape": self.shape, "n_actions": self.n_actions, "layers": self.actor_layers,
                    "activation": self.activation.__name__, "actor": self.actor.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = cls.__new__(cls)
        model.shape = state["shape"]
        model.n_actions = state["n_actions"]
        model.activation = getattr(nn, state["activation"])
        model.actor = model._network(state["layers"])
        model.actor.load_state_dict(state["actor"])
        model.actor.eval()
        return model

