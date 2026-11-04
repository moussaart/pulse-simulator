"""
Custom RL Architecture Template (`pulse_rl.agents.custom_template`).

Provides a ready-to-customize Recurrent GRU Actor-Critic (`RecurrentPPO`) and a
clear blueprint showing how users can create any custom RL architecture
(MLP, GRU/LSTM, Transformer, or Stable-Baselines3 wrapper) and have it
automatically appear in the PULSE AI Training Window and CLI.

How to add your own RL architecture:
------------------------------------
1. Subclass :class:`pulse_rl.agents.base.BaseRLAgent`
2. Decorate your class with ``@register_agent("MyCustomAgent")``
3. Implement ``select_action``, ``observe_transition``, ``update``, ``save``, ``load``
4. Import your module in ``pulse_rl/agents/__init__.py`` (or pass ``--agent MyCustomAgent``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from pulse_rl.agents.base import BaseRLAgent, register_agent


class _GRUActorCritic(nn.Module):
    """Recurrent GRU Actor-Critic that tracks temporal IMU/error drift across macro-steps."""

    def __init__(self, obs_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.actor_mean = nn.Linear(hidden_dim, 2)
        self.actor_log_std = nn.Parameter(torch.zeros(1, 2) - 0.5)
        self.critic = nn.Linear(hidden_dim, 1)


@register_agent("RecurrentGRU")
class RecurrentGRUAgent(BaseRLAgent):
    """
    Example custom RL architecture using a Recurrent GRU cell to remember past
    macro-step IMU dynamics and error trends when choosing
    ``(DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE)``.
    """

    SUPPORTS_CONTINUOUS = True
    SUPPORTS_DISCRETE = False

    def __init__(
        self,
        obs_dim: int = 16,
        action_mode: str = "continuous",
        period_bounds: Tuple[float, float] = (0.5, 12.0),
        num_discrete_actions: int = 30,
        hidden_dim: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.98,
        rollout_horizon: int = 16,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            obs_dim=obs_dim,
            action_mode="continuous",
            period_bounds=period_bounds,
            num_discrete_actions=num_discrete_actions,
            **kwargs,
        )
        self.hidden_dim = int(hidden_dim)
        self.gamma = float(gamma)
        self.rollout_horizon = max(4, int(rollout_horizon))
        self.device = torch.device(device)

        self.net = _GRUActorCritic(self.obs_dim, self.hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=float(lr))

        self._h: Optional[torch.Tensor] = None
        self._trajectory: List[Dict[str, Any]] = []
        self._last_u: Optional[torch.Tensor] = None

    def _ensure_hidden(self) -> torch.Tensor:
        if self._h is None:
            self._h = torch.zeros(1, self.hidden_dim, device=self.device)
        return self._h

    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        h_prev = self._ensure_hidden().detach()
        with torch.no_grad():
            x = self.net.encoder(obs_t)
            h_next = self.net.gru(x, h_prev)
            self._h = h_next
            mean = self.net.actor_mean(h_next)
            std = torch.exp(torch.clamp(self.net.actor_log_std, -3.0, 1.0))
            dist = Normal(mean, std)
            u = mean if deterministic else dist.sample()
            self._last_u = u.squeeze(0).cpu()
            squashed = torch.tanh(u).squeeze(0).cpu().numpy()

        p_norm = 0.5 * (float(squashed[0]) + 1.0)
        pct_norm = 0.5 * (float(squashed[1]) + 1.0)
        period = self.period_min + p_norm * (self.period_max - self.period_min)
        imu_pct = float(np.clip(pct_norm, 0.0, 1.0))
        return np.array([period, imu_pct], dtype=np.float32)

    def observe_transition(
        self,
        obs: np.ndarray,
        action: Any,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._trajectory.append({
            "obs": np.asarray(obs, dtype=np.float32).copy(),
            "u": (
                self._last_u.clone()
                if self._last_u is not None
                else torch.zeros(2, dtype=torch.float32)
            ),
            "reward": float(reward),
            "done": bool(done),
        })
        if done:
            self._h = None

    def update(self) -> Dict[str, float]:
        if len(self._trajectory) < self.rollout_horizon:
            return {}

        # Unroll GRU across the collected sequence and perform A2C-style update
        h = torch.zeros(1, self.hidden_dim, device=self.device)
        log_probs: List[torch.Tensor] = []
        values: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        rewards: List[float] = []
        dones: List[float] = []

        for step in self._trajectory:
            obs_t = torch.as_tensor(step["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
            u_t = step["u"].to(self.device).unsqueeze(0)
            x = self.net.encoder(obs_t)
            h = self.net.gru(x, h)
            mean = self.net.actor_mean(h)
            std = torch.exp(torch.clamp(self.net.actor_log_std, -3.0, 1.0))
            dist = Normal(mean, std)
            log_probs.append(dist.log_prob(u_t).sum(dim=-1).squeeze(0))
            values.append(self.net.critic(h).squeeze())
            entropies.append(dist.entropy().sum(dim=-1).squeeze(0))
            rewards.append(step["reward"])
            dones.append(1.0 if step["done"] else 0.0)
            if step["done"]:
                h = torch.zeros(1, self.hidden_dim, device=self.device)

        returns: List[float] = [0.0] * len(rewards)
        running_r = float(values[-1].detach().item()) * (1.0 - dones[-1])
        for i in reversed(range(len(rewards))):
            running_r = rewards[i] + self.gamma * running_r * (1.0 - dones[i])
            returns[i] = running_r

        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        val_t = torch.stack(values)
        lp_t = torch.stack(log_probs)
        ent_t = torch.stack(entropies)

        adv_t = (ret_t - val_t.detach())
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

        policy_loss = -(lp_t * adv_t).mean()
        value_loss = 0.5 * ((val_t - ret_t) ** 2).mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * ent_t.mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=0.5)
        self.optimizer.step()

        self._trajectory.clear()
        return {
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "agent_name": self.AGENT_NAME,
                "obs_dim": self.obs_dim,
                "hidden_dim": self.hidden_dim,
                "state_dict": self.net.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["state_dict"])
