"""
Proximal Policy Optimization (PPO) Agent (`pulse_rl.agents.ppo_agent`).

Supports both:
  - Continuous 2D action space: outputs ``[DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE]``
    using a squashed Gaussian Actor-Critic network mapped into
    ``[period_min, period_max] x [0.0, 1.0]``.
  - Discrete grid action space: outputs a categorical index into the
    ``(DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE)`` grid.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal, Categorical

from pulse_rl.agents.base import BaseRLAgent, register_agent


class _ActorCriticMLP(nn.Module):
    """Shared/Dual MLP Actor-Critic for Continuous or Discrete Duty-Cycle Control."""

    def __init__(
        self,
        obs_dim: int,
        action_mode: str,
        num_discrete_actions: int,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.action_mode = action_mode
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.actor_backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        if action_mode == "continuous":
            self.actor_mean = nn.Linear(hidden_dim, 2)
            self.actor_log_std = nn.Parameter(torch.zeros(1, 2) - 0.5)
        else:
            self.actor_logits = nn.Linear(hidden_dim, num_discrete_actions)

    def get_value(self, obs_t: torch.Tensor) -> torch.Tensor:
        return self.critic(obs_t).squeeze(-1)


@register_agent("PPO")
class PPOAgent(BaseRLAgent):
    """
    Clipped-objective PPO with Generalized Advantage Estimation (GAE).
    Works seamlessly in both ``continuous`` and ``discrete`` action modes.
    """

    SUPPORTS_CONTINUOUS = True
    SUPPORTS_DISCRETE = True

    def __init__(
        self,
        obs_dim: int = 16,
        action_mode: str = "continuous",
        period_bounds: Tuple[float, float] = (0.5, 12.0),
        num_discrete_actions: int = 30,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.98,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.02,
        value_coef: float = 0.5,
        update_epochs: int = 6,
        minibatch_size: int = 32,
        rollout_horizon: int = 32,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            obs_dim=obs_dim,
            action_mode=action_mode,
            period_bounds=period_bounds,
            num_discrete_actions=num_discrete_actions,
            **kwargs,
        )
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.entropy_coef = float(entropy_coef)
        self.value_coef = float(value_coef)
        self.update_epochs = int(update_epochs)
        self.minibatch_size = int(minibatch_size)
        self.rollout_horizon = max(4, int(rollout_horizon))
        self.device = torch.device(device)

        self.net = _ActorCriticMLP(
            obs_dim=self.obs_dim,
            action_mode=self.action_mode,
            num_discrete_actions=self.num_discrete_actions,
            hidden_dim=int(hidden_dim),
        ).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=float(lr))

        # Rollout storage
        self._buffer: List[Dict[str, Any]] = []
        self._last_raw_u: Optional[np.ndarray] = None
        self._last_log_prob: float = 0.0
        self._last_value: float = 0.0

    def _scale_squashed_to_bounds(self, squashed: np.ndarray) -> np.ndarray:
        """Map ``[-1, 1]^2`` to ``[period_min, period_max] x [0.0, 1.0]``."""
        p_norm = 0.5 * (float(squashed[0]) + 1.0)
        pct_norm = 0.5 * (float(squashed[1]) + 1.0)
        period = self.period_min + p_norm * (self.period_max - self.period_min)
        imu_pct = float(np.clip(pct_norm, 0.0, 1.0))
        return np.array([period, imu_pct], dtype=np.float32)

    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> Any:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            feat = self.net.actor_backbone(obs_t)
            val = float(self.net.get_value(obs_t).item())
            self._last_value = val

            if self.action_mode == "continuous":
                mean = self.net.actor_mean(feat)
                std = torch.exp(torch.clamp(self.net.actor_log_std, -1.6, 1.0))
                dist = Normal(mean, std)
                raw_u = mean if deterministic else dist.sample()
                log_prob = float(dist.log_prob(raw_u).sum(dim=-1).item())
                squashed = torch.tanh(raw_u).squeeze(0).cpu().numpy()
                self._last_raw_u = raw_u.squeeze(0).cpu().numpy()
                self._last_log_prob = log_prob
                return self._scale_squashed_to_bounds(squashed)
            else:
                logits = self.net.actor_logits(feat)
                dist = Categorical(logits=logits)
                act_t = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
                log_prob = float(dist.log_prob(act_t).item())
                act_idx = int(act_t.item())
                self._last_raw_u = np.array([act_idx], dtype=np.int64)
                self._last_log_prob = log_prob
                return act_idx

    def observe_transition(
        self,
        obs: np.ndarray,
        action: Any,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        raw_act = (
            self._last_raw_u
            if self._last_raw_u is not None
            else np.asarray(action, dtype=np.float32)
        )
        self._buffer.append({
            "obs": np.asarray(obs, dtype=np.float32).copy(),
            "raw_action": raw_act.copy(),
            "reward": float(reward),
            "next_obs": np.asarray(next_obs, dtype=np.float32).copy(),
            "done": bool(done),
            "log_prob": float(self._last_log_prob),
            "value": float(self._last_value),
        })

    def update(self) -> Dict[str, float]:
        if len(self._buffer) < self.rollout_horizon:
            return {}

        obs_arr = np.stack([b["obs"] for b in self._buffer], axis=0)
        rewards = np.array([b["reward"] for b in self._buffer], dtype=np.float32)
        dones = np.array([b["done"] for b in self._buffer], dtype=np.float32)
        old_log_probs = np.array([b["log_prob"] for b in self._buffer], dtype=np.float32)
        values = np.array([b["value"] for b in self._buffer], dtype=np.float32)

        with torch.no_grad():
            last_next_obs = torch.as_tensor(
                self._buffer[-1]["next_obs"], dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            next_value = float(self.net.get_value(last_next_obs).item())

        # Compute GAE advantages and returns
        n = len(self._buffer)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            if t == n - 1:
                next_non_terminal = 1.0 - dones[t]
                next_val = next_value
            else:
                next_non_terminal = 1.0 - dones[t]
                next_val = values[t + 1]
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        adv_std = float(np.std(advantages))
        if adv_std > 1e-6:
            advantages = (advantages - float(np.mean(advantages))) / (adv_std + 1e-8)

        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        old_lp_t = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        if self.action_mode == "continuous":
            raw_act_arr = np.stack([b["raw_action"] for b in self._buffer], axis=0)
            act_t = torch.as_tensor(raw_act_arr, dtype=torch.float32, device=self.device)
        else:
            raw_act_arr = np.array([int(b["raw_action"][0]) for b in self._buffer], dtype=np.int64)
            act_t = torch.as_tensor(raw_act_arr, dtype=torch.long, device=self.device)

        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []

        indices = np.arange(n)
        batch_size = min(self.minibatch_size, n)

        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, batch_size):
                mb_idx = indices[start : start + batch_size]
                mb_obs = obs_t[mb_idx]
                mb_act = act_t[mb_idx]
                mb_old_lp = old_lp_t[mb_idx]
                mb_adv = adv_t[mb_idx]
                mb_ret = ret_t[mb_idx]

                feat = self.net.actor_backbone(mb_obs)
                if self.action_mode == "continuous":
                    mean = self.net.actor_mean(feat)
                    std = torch.exp(torch.clamp(self.net.actor_log_std, -1.6, 1.0))
                    dist = Normal(mean, std)
                    new_lp = dist.log_prob(mb_act).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()
                else:
                    logits = self.net.actor_logits(feat)
                    dist = Categorical(logits=logits)
                    new_lp = dist.log_prob(mb_act)
                    entropy = dist.entropy().mean()

                ratio = torch.exp(new_lp - mb_old_lp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                v_pred = self.net.get_value(mb_obs)
                value_loss = 0.5 * ((v_pred - mb_ret) ** 2).mean()

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=0.5)
                self.optimizer.step()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))

        self._buffer.clear()
        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "agent_name": self.AGENT_NAME,
                "action_mode": self.action_mode,
                "obs_dim": self.obs_dim,
                "period_bounds": (self.period_min, self.period_max),
                "num_discrete_actions": self.num_discrete_actions,
                "state_dict": self.net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["state_dict"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
