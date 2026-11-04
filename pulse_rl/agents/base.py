"""
Pluggable RL Agent Interface & Registry (`pulse_rl.agents.base`).

Allows users to register and swap arbitrary RL architectures (PPO, SAC, Double DQN,
custom PyTorch networks, or Stable-Baselines3 wrappers) using the ``@register_agent``
decorator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Type
import numpy as np


_AGENT_REGISTRY: Dict[str, Type["BaseRLAgent"]] = {}


def register_agent(name: str) -> Callable[[Type["BaseRLAgent"]], Type["BaseRLAgent"]]:
    """Class decorator that registers an RL agent architecture by display/CLI name."""
    def _decorator(cls: Type["BaseRLAgent"]) -> Type["BaseRLAgent"]:
        key = name.strip().lower()
        cls.AGENT_NAME = name
        _AGENT_REGISTRY[key] = cls
        return cls
    return _decorator


def list_registered_agents() -> List[str]:
    """Return all registered agent names in registration order."""
    return [cls.AGENT_NAME for cls in _AGENT_REGISTRY.values()]


def get_agent_class(name: str) -> Type["BaseRLAgent"]:
    """Look up a registered agent class (case-insensitive)."""
    key = name.strip().lower()
    if key in _AGENT_REGISTRY:
        return _AGENT_REGISTRY[key]
    for reg_key, cls in _AGENT_REGISTRY.items():
        if reg_key == key or getattr(cls, "AGENT_NAME", "").lower() == key:
            return cls
    available = ", ".join(list_registered_agents())
    raise KeyError(f"Unknown RL agent {name!r}. Available agents: [{available}]")


def create_agent(
    name: str,
    obs_dim: int = 16,
    action_mode: str = "continuous",
    period_bounds: Tuple[float, float] = (0.5, 12.0),
    num_discrete_actions: int = 30,
    **kwargs: Any,
) -> "BaseRLAgent":
    """Instantiate a registered RL agent by name."""
    cls = get_agent_class(name)
    return cls(
        obs_dim=obs_dim,
        action_mode=action_mode,
        period_bounds=period_bounds,
        num_discrete_actions=num_discrete_actions,
        **kwargs,
    )


class BaseRLAgent(ABC):
    """
    Abstract base class for PULSE duty-cycle RL agents.

    Subclasses implement:
      - ``select_action(obs, deterministic=False)`` -> action compatible with ``PulseDutyCycleEnv``
      - ``observe_transition(obs, action, reward, next_obs, done, info)``
      - ``update()`` -> training metrics dict (e.g. ``{"policy_loss": ..., "value_loss": ...}``)
      - ``save(path)`` / ``load(path)``
    """

    AGENT_NAME: str = "BaseRLAgent"
    SUPPORTS_CONTINUOUS: bool = True
    SUPPORTS_DISCRETE: bool = True

    def __init__(
        self,
        obs_dim: int = 16,
        action_mode: str = "continuous",
        period_bounds: Tuple[float, float] = (0.5, 12.0),
        num_discrete_actions: int = 30,
        **kwargs: Any,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_mode = str(action_mode)
        self.period_min = float(period_bounds[0])
        self.period_max = float(period_bounds[1])
        self.num_discrete_actions = int(num_discrete_actions)
        self.extra_kwargs = dict(kwargs)

    @abstractmethod
    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> Any:
        """Select an action given the current 16-D macro-step observation."""

    def observe_transition(
        self,
        obs: np.ndarray,
        action: Any,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a macro-step transition into the agent's rollout or replay buffer."""

    def update(self) -> Dict[str, float]:
        """Perform a gradient update step if sufficient experience has been collected."""
        return {}

    def save(self, path: str) -> None:
        """Save model weights / optimizer state to ``path``."""

    def load(self, path: str) -> None:
        """Load model weights / optimizer state from ``path``."""
