"""
Double Dueling Deep Q-Network (`pulse_rl.agents.dqn_agent`).

Off-policy value-based RL agent operating on the discrete 2D grid of
``(DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE)`` candidate pairs.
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

from pulse_rl.agents.base import BaseRLAgent, register_agent


class _DuelingQNet(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.adv_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_actions),
        )

    def forward(self, obs_t: torch.Tensor) -> torch.Tensor:
        feat = self.feature(obs_t)
        v = self.value_stream(feat)
        a = self.adv_stream(feat)
        return v + (a - a.mean(dim=-1, keepdim=True))


@register_agent("DoubleDQN")
class DoubleDQNAgent(BaseRLAgent):
    """
    Double Dueling DQN for discrete ``(DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE)``
    action grids.
    """

    SUPPORTS_CONTINUOUS = False
    SUPPORTS_DISCRETE = True

    def __init__(
        self,
        obs_dim: int = 16,
        action_mode: str = "discrete",
        period_bounds: Tuple[float, float] = (0.5, 12.0),
        num_discrete_actions: int = 30,
        hidden_dim: int = 128,
        lr: float = 5e-4,
        gamma: float = 0.98,
        tau: float = 0.02,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 500,
        batch_size: int = 32,
        buffer_capacity: int = 15000,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            obs_dim=obs_dim,
            action_mode="discrete",
            period_bounds=period_bounds,
            num_discrete_actions=num_discrete_actions,
            **kwargs,
        )
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = max(1, int(eps_decay_steps))
        self.batch_size = int(batch_size)
        self.device = torch.device(device)

        self.q_net = _DuelingQNet(
            self.obs_dim, self.num_discrete_actions, int(hidden_dim)
        ).to(self.device)
        self.target_net = _DuelingQNet(
            self.obs_dim, self.num_discrete_actions, int(hidden_dim)
        ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=float(lr))

        self.replay_buffer: Deque[Dict[str, Any]] = deque(maxlen=int(buffer_capacity))
        self.steps_done = 0

    @property
    def epsilon(self) -> float:
        frac = min(1.0, float(self.steps_done) / float(self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> int:
        self.steps_done += 1
        if not deterministic and random.random() < self.epsilon:
            return random.randrange(self.num_discrete_actions)

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.q_net(obs_t)
            return int(torch.argmax(q_vals, dim=-1).item())

    def observe_transition(
        self,
        obs: np.ndarray,
        action: Any,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        act_idx = int(np.asarray(action).item())
        self.replay_buffer.append({
            "obs": np.asarray(obs, dtype=np.float32).copy(),
            "act": act_idx,
            "reward": float(reward),
            "next_obs": np.asarray(next_obs, dtype=np.float32).copy(),
            "done": float(done),
        })

    def update(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {}

        batch = random.sample(self.replay_buffer, self.batch_size)
        obs_t = torch.as_tensor(
            np.stack([b["obs"] for b in batch]), dtype=torch.float32, device=self.device
        )
        act_t = torch.as_tensor(
            np.array([b["act"] for b in batch], dtype=np.int64), device=self.device
        ).unsqueeze(-1)
        rew_t = torch.as_tensor(
            np.array([b["reward"] for b in batch], dtype=np.float32), device=self.device
        )
        next_obs_t = torch.as_tensor(
            np.stack([b["next_obs"] for b in batch]), dtype=torch.float32, device=self.device
        )
        done_t = torch.as_tensor(
            np.array([b["done"] for b in batch], dtype=np.float32), device=self.device
        )

        q_pred = self.q_net(obs_t).gather(1, act_t).squeeze(-1)

        with torch.no_grad():
            next_actions = torch.argmax(self.q_net(next_obs_t), dim=-1, keepdim=True)
            next_q = self.target_net(next_obs_t).gather(1, next_actions).squeeze(-1)
            q_target = rew_t + (1.0 - done_t) * self.gamma * next_q

        loss = F.smooth_l1_loss(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        with torch.no_grad():
            for p, p_targ in zip(self.q_net.parameters(), self.target_net.parameters()):
                p_targ.data.mul_(1.0 - self.tau)
                p_targ.data.add_(self.tau * p.data)

        return {
            "td_loss": float(loss.item()),
            "epsilon": float(self.epsilon),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "agent_name": self.AGENT_NAME,
                "obs_dim": self.obs_dim,
                "num_discrete_actions": self.num_discrete_actions,
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "steps_done": self.steps_done,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.q_net.load_state_dict(ckpt["q_net"])
        if "target_net" in ckpt:
            self.target_net.load_state_dict(ckpt["target_net"])
        self.steps_done = int(ckpt.get("steps_done", 0))
