"""
Pluggable RL Agents for PULSE Duty-Cycle Control (`pulse_rl.agents`).

Importing this package registers all built-in and template architectures:
  - ``PPO`` (Continuous Gaussian or Discrete Categorical Actor-Critic)
  - ``SAC`` (Continuous Soft Actor-Critic with twin Q-networks)
  - ``DoubleDQN`` (Discrete Dueling Double DQN)
  - ``RecurrentGRU`` (Custom GRU Actor-Critic template)
  - ``AdaptiveHeuristic`` (Domain-informed IMU/uncertainty rule controller)
  - ``FixedSchedule`` (Constant schedule baseline)
  - ``AlwaysUWB`` (100% UWB+IMU Fusion baseline)
  - ``AlwaysIMU`` (100% IMU Dead-Reckoning baseline)
"""

from pulse_rl.agents.base import (
    BaseRLAgent,
    register_agent,
    list_registered_agents,
    get_agent_class,
    create_agent,
)
from pulse_rl.agents.ppo_agent import PPOAgent
from pulse_rl.agents.sac_agent import SACAgent
from pulse_rl.agents.dqn_agent import DoubleDQNAgent
from pulse_rl.agents.baselines import (
    FixedScheduleAgent,
    AlwaysUWBAgent,
    AlwaysIMUAgent,
    AdaptiveHeuristicAgent,
)
from pulse_rl.agents.custom_template import RecurrentGRUAgent

__all__ = [
    "BaseRLAgent",
    "register_agent",
    "list_registered_agents",
    "get_agent_class",
    "create_agent",
    "PPOAgent",
    "SACAgent",
    "DoubleDQNAgent",
    "FixedScheduleAgent",
    "AlwaysUWBAgent",
    "AlwaysIMUAgent",
    "AdaptiveHeuristicAgent",
    "RecurrentGRUAgent",
]
