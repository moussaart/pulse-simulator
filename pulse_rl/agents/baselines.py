"""
Baseline & Heuristic Duty-Cycle Agents (`pulse_rl.agents.baselines`).

Provides zero-training reference baselines for benchmarking RL agents on
``DutyCycleUwbImuFusionNaAekf2Algorithm``:
  - ``FixedSchedule``: holds ``DUTY_CYCLE_PERIOD=6.0``, ``IMU_ONLY_PORCENTAGE=0.5``
  - ``AlwaysUWB``: holds ``IMU_ONLY_PORCENTAGE=0.0`` (100% UWB+IMU Fusion)
  - ``AlwaysIMU``: holds ``IMU_ONLY_PORCENTAGE=1.0`` (100% IMU Dead Reckoning)
  - ``AdaptiveHeuristic``: rule-based controller that increases UWB fusion ratio
    during high turning rate / high covariance trace and increases IMU-only sleep
    during stationary ZUPT or smooth straight motion.
"""

from __future__ import annotations

from typing import Any, Tuple
import numpy as np

from pulse_rl.agents.base import BaseRLAgent, register_agent


@register_agent("FixedSchedule")
class FixedScheduleAgent(BaseRLAgent):
    """Constant schedule baseline (default: period=6.0s, imu_only_percentage=0.5)."""

    def __init__(
        self,
        obs_dim: int = 16,
        action_mode: str = "continuous",
        period_bounds: Tuple[float, float] = (0.5, 12.0),
        num_discrete_actions: int = 30,
        fixed_period: float = 6.0,
        fixed_imu_percentage: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            obs_dim=obs_dim,
            action_mode=action_mode,
            period_bounds=period_bounds,
            num_discrete_actions=num_discrete_actions,
            **kwargs,
        )
        self.fixed_period = float(fixed_period)
        self.fixed_imu_percentage = float(fixed_imu_percentage)

    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> Any:
        return {
            "duty_cycle_period": self.fixed_period,
            "imu_only_percentage": self.fixed_imu_percentage,
        }


@register_agent("AlwaysUWB")
class AlwaysUWBAgent(FixedScheduleAgent):
    """100% UWB+IMU Fusion reference baseline (maximum precision, highest energy)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("fixed_period", 6.0)
        kwargs.setdefault("fixed_imu_percentage", 0.0)
        super().__init__(**kwargs)


@register_agent("AlwaysIMU")
class AlwaysIMUAgent(FixedScheduleAgent):
    """100% IMU Dead-Reckoning baseline (minimum energy, unbounded drift)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("fixed_period", 6.0)
        kwargs.setdefault("fixed_imu_percentage", 1.0)
        super().__init__(**kwargs)


@register_agent("AdaptiveHeuristic")
class AdaptiveHeuristicAgent(BaseRLAgent):
    """
    Domain-informed heuristic controller using IMU turning rate, ZUPT stillness,
    and EKF covariance trace from the 16-D observation vector:
      - High ZUPT stillness (`obs[5] > 0.7`): long period (8.0s), high IMU-only (0.85)
      - High turning rate (`obs[2] > 0.4`) or high uncertainty (`obs[9] > 0.35`):
        short period (2.0s), low IMU-only (0.20)
      - Moderate smooth motion: balanced period (5.0s), moderate IMU-only (0.55)
    """

    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> Any:
        gyro_mean_norm = float(obs[2]) if len(obs) > 2 else 0.0
        zupt_ratio = float(obs[5]) if len(obs) > 5 else 0.0
        cov_norm = float(obs[9]) if len(obs) > 9 else 0.0
        err_norm = float(obs[12]) if len(obs) > 12 else 0.0

        if zupt_ratio > 0.7 and cov_norm < 0.3 and err_norm < 0.25:
            period = min(8.0, self.period_max)
            imu_pct = 0.85
        elif gyro_mean_norm > 0.35 or cov_norm > 0.35 or err_norm > 0.30:
            period = max(2.0, self.period_min)
            imu_pct = 0.20
        else:
            period = np.clip(5.0, self.period_min, self.period_max)
            imu_pct = 0.55

        return {
            "duty_cycle_period": float(period),
            "imu_only_percentage": float(imu_pct),
        }
