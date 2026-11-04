"""
Soft Actor-Critic (SAC) Agent (`pulse_rl.agents.sac_agent`).

Off-policy maximum-entropy RL agent with twin Q-critics and automatic entropy
temperature tuning for continuous 2D bounded control of
``(DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE)``.
"""

from __future__ import annotations

from collections import deque
import random
from typing import Any, Deque, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

from pulse_rl.agents.base import BaseRLAgent, register_agent


class _SACActor(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_layer = nn.Linear(hidden_dim, 2)
        self.log_std_layer = nn.Linear(hidden_dim, 2)

    def sample(
        self, obs_t: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.net(obs_t)
        mean = self.mean_layer(feat)
        log_std = torch.clamp(self.log_std_layer(feat), -5.0, 1.5)
        std = torch.exp(log_std)
        if deterministic:
            u = mean
            log_prob = torch.zeros(obs_t.shape[0], device=obs_t.device)
        else:
            dist = Normal(mean, std)
            u = dist.rsample()
            squashed = torch.tanh(u)
            log_prob = (
                dist.log_prob(u) - torch.log(1.0 - squashed.pow(2) + 1e-6)
            ).sum(dim=-1)
            return squashed, log_prob
        return torch.tanh(u), log_prob


class _TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, obs_t: torch.Tensor, act_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xu = torch.cat([obs_t, act_t], dim=-1)
        return self.q1(xu).squeeze(-1), self.q2(xu).squeeze(-1)


@register_agent("SAC")
class SACAgent(BaseRLAgent):
    """
    Soft Actor-Critic (SAC) for continuous 2D ``[DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE]``.
    """

    SUPPORTS_CONTINUOUS = True
    SUPPORTS_DISCRETE = False

    def __init__(
        self,
        obs_dim: int = 16,
        action_mode: str = "continuous",
        period_bounds: Tuple[float, float] = (0.5, 12.0),
        num_discrete_actions: int = 30,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.98,
        tau: float = 0.01,
        batch_size: int = 32,
        buffer_capacity: int = 20000,
        warmup_steps: int = 16,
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
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.warmup_steps = max(4, int(warmup_steps))
        self.device = torch.device(device)

        self.actor = _SACActor(self.obs_dim, int(hidden_dim)).to(self.device)
        self.critic = _TwinCritic(self.obs_dim, 2, int(hidden_dim)).to(self.device)
        self.critic_target = _TwinCritic(self.obs_dim, 2, int(hidden_dim)).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=float(lr))
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=float(lr))

        # Automatic entropy temperature
        self.target_entropy = -2.0
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=float(lr))

        self.replay_buffer: Deque[Dict[str, Any]] = deque(maxlen=int(buffer_capacity))

    def _to_normalized_act(self, action: Any) -> np.ndarray:
        """Map physical ``[period, imu_pct]`` back into ``[-1, 1]^2``."""
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        p_norm = 2.0 * (float(arr[0]) - self.period_min) / max(self.period_max - self.period_min, 1e-4) - 1.0
        pct_norm = 2.0 * float(arr[1]) - 1.0
        return np.clip(np.array([p_norm, pct_norm], dtype=np.float32), -1.0, 1.0)

    def _to_physical_act(self, squashed: np.ndarray) -> np.ndarray:
        """Map ``[-1, 1]^2`` to ``[period_min, period_max] x [0.0, 1.0]``."""
        p_norm = 0.5 * (float(squashed[0]) + 1.0)
        pct_norm = 0.5 * (float(squashed[1]) + 1.0)
        period = self.period_min + p_norm * (self.period_max - self.period_min)
        imu_pct = float(np.clip(pct_norm, 0.0, 1.0))
        return np.array([period, imu_pct], dtype=np.float32)

    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            squashed, _ = self.actor.sample(obs_t, deterministic=deterministic)
            sq_np = squashed.squeeze(0).cpu().numpy()
        return self._to_physical_act(sq_np)

    def observe_transition(
        self,
        obs: np.ndarray,
        action: Any,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        norm_act = self._to_normalized_act(action)
        self.replay_buffer.append({
            "obs": np.asarray(obs, dtype=np.float32).copy(),
            "act": norm_act,
            "reward": float(reward),
            "next_obs": np.asarray(next_obs, dtype=np.float32).copy(),
            "done": float(done),
        })

    def update(self) -> Dict[str, float]:
        if len(self.replay_buffer) < max(self.warmup_steps, self.batch_size):
            return {}

        batch = random.sample(self.replay_buffer, self.batch_size)
        obs_t = torch.as_tensor(
            np.stack([b["obs"] for b in batch]), dtype=torch.float32, device=self.device
        )
        act_t = torch.as_tensor(
            np.stack([b["act"] for b in batch]), dtype=torch.float32, device=self.device
        )
        rew_t = torch.as_tensor(
            np.array([b["reward"] for b in batch], dtype=np.float32), device=self.device
        )
        next_obs_t = torch.as_tensor(
            np.stack([b["next_obs"] for b in batch]), dtype=torch.float32, device=self.device
        )
        done_t = torch.as_tensor(
            np.array([b["done"] for b in batch], dtype=np.float32), device=self.device
        )

        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_act, next_lp = self.actor.sample(next_obs_t, deterministic=False)
            q1_next, q2_next = self.critic_target(next_obs_t, next_act)
            q_next = torch.min(q1_next, q2_next) - alpha * next_lp
            target_q = rew_t + (1.0 - done_t) * self.gamma * q_next

        q1, q2 = self.critic(obs_t, act_t)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        new_act, log_prob = self.actor.sample(obs_t, deterministic=False)
        q1_pi, q2_pi = self.critic(obs_t, new_act)
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (alpha * log_prob - min_q_pi).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Polyak soft target update
        with torch.no_grad():
            for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_targ.data.mul_(1.0 - self.tau)
                p_targ.data.add_(self.tau * p.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.log_alpha.exp().item()),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "agent_name": self.AGENT_NAME,
                "obs_dim": self.obs_dim,
                "period_bounds": (self.period_min, self.period_max),
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "critic_target" in ckpt:
            self.critic_target.load_state_dict(ckpt["critic_target"])
