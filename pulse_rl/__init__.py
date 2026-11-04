"""
PULSE Reinforcement Learning Package (`pulse_rl`)

Decoupled RL training and evaluation framework for adaptive UWB/IMU duty-cycling
using ``DutyCycleUwbImuFusionNaAekf2Algorithm`` (``Duty-Cycled UWB-IMU NA-AEKF v2``).

Controls two schedule parameters over the next ``K`` simulation steps:
    - ``DUTY_CYCLE_PERIOD`` (seconds, e.g. 6.0 s)
    - ``IMU_ONLY_PORCENTAGE`` (fraction in [0.0, 1.0], e.g. 0.5)

Supports:
    - External TCP mode (connecting to PULSE's ``AIGymServer`` on port 5555)
    - In-process fast engine mode (wrapping ``AITrainingEngine`` directly)
    - Continuous 2D action space (PPO, SAC, Custom Actor-Critic)
    - Discrete 2D grid action space (PPO, Double Dueling DQN, Baselines)
"""

from pulse_rl.client import PulseTCPClient
from pulse_rl.features import ObservationExtractor, MacroWindowStats
from pulse_rl.rewards import DutyCycleRewardCalculator, RewardWeights
from pulse_rl.env import PulseDutyCycleEnv
from pulse_rl.agents import (
    BaseRLAgent,
    register_agent,
    list_registered_agents,
    create_agent,
)

__all__ = [
    "PulseTCPClient",
    "ObservationExtractor",
    "MacroWindowStats",
    "DutyCycleRewardCalculator",
    "RewardWeights",
    "PulseDutyCycleEnv",
    "BaseRLAgent",
    "register_agent",
    "list_registered_agents",
    "create_agent",
]
