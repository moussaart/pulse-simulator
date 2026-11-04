"""
Gymnasium-Compatible Duty-Cycle RL Environment (`PulseDutyCycleEnv`).

Controls the two schedule parameters of ``DutyCycleUwbImuFusionNaAekf2Algorithm``
(``Duty-Cycled UWB-IMU NA-AEKF v2``) for the next ``K`` steps:
    - ``DUTY_CYCLE_PERIOD`` (seconds, default 6.0)
    - ``IMU_ONLY_PORCENTAGE`` (fraction in [0.0, 1.0], default 0.5)

Supports:
    - **TCP Mode** (`mode="tcp"`): Connects to PULSE's ``AIGymServer`` on port 5555
      (Protocol v3), driving the standalone ``AITrainingWindow`` or headless worker.
    - **In-Process Engine Mode** (`mode="engine"`): Wraps ``AITrainingEngine`` directly
      for fast, self-contained training or unit testing without socket overhead.
    - **Continuous Action Space** (`action_mode="continuous"`):
      2D action ``[duty_cycle_period, imu_only_percentage]`` in
      ``Box(low=[period_min, 0.0], high=[period_max, 1.0])``.
    - **Discrete Action Space** (`action_mode="discrete"`):
      Discrete grid over ``period_candidates x percentage_candidates``.
    - **Fixed-K or Cycle-Synchronized K**:
      Either holds each RL decision for a fixed ``k_steps`` ticks, or dynamically
      sets ``K = round(DUTY_CYCLE_PERIOD / dt)`` so each RL decision spans one full
      duty cycle.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover - lightweight fallback if gymnasium not installed
    class _StubEnv:
        metadata: Dict[str, Any] = {}
        def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
            pass
        def step(self, action: Any):
            pass
        def close(self):
            pass

    class _StubBox:
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.low = np.asarray(low, dtype=dtype)
            self.high = np.asarray(high, dtype=dtype)
            self.shape = shape if shape is not None else self.low.shape
            self.dtype = dtype
        def sample(self):
            return np.random.uniform(self.low, self.high).astype(self.dtype)

    class _StubDiscrete:
        def __init__(self, n: int):
            self.n = int(n)
        def sample(self) -> int:
            return int(np.random.randint(0, self.n))

    class _StubGym:
        Env = _StubEnv

    class _StubSpaces:
        Box = _StubBox
        Discrete = _StubDiscrete

    gym = _StubGym()  # type: ignore[assignment]
    spaces = _StubSpaces()  # type: ignore[assignment]

from pulse_rl.client import PulseTCPClient
from pulse_rl.features import ObservationExtractor, MacroWindowStats
from pulse_rl.rewards import DutyCycleRewardCalculator, RewardWeights


DEFAULT_PERIOD_GRID: Tuple[float, ...] = (1.0, 2.0, 4.0, 6.0, 8.0, 10.0)
DEFAULT_PERCENTAGE_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.9)


class PulseDutyCycleEnv(gym.Env):
    """
    Gymnasium environment for adaptive UWB/IMU duty-cycling in PULSE.

    At each macro-step, the agent chooses ``(DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE)``
    which is applied across the next ``K`` micro-steps of the simulation.
    """

    metadata = {"render_modes": ["human", None]}

    def __init__(
        self,
        mode: str = "tcp",
        host: str = "127.0.0.1",
        port: int = 5555,
        k_steps: int = 200,
        cycle_synced_k: bool = False,
        max_macro_steps: int = 50,
        action_mode: str = "continuous",
        period_bounds: Tuple[float, float] = (0.5, 12.0),
        period_grid: Sequence[float] = DEFAULT_PERIOD_GRID,
        percentage_grid: Sequence[float] = DEFAULT_PERCENTAGE_GRID,
        default_period: float = 6.0,
        default_imu_percentage: float = 0.5,
        algorithm_name: str = "Duty-Cycled UWB-IMU NA-AEKF v2",
        reward_weights: Optional[RewardWeights] = None,
        include_gt_error_in_obs: bool = True,
        engine_config: Optional[Any] = None,
        dt: float = 0.005,
        tcp_timeout: float = 15.0,
    ) -> None:
        super().__init__()
        if mode not in ("tcp", "engine"):
            raise ValueError(f"mode must be 'tcp' or 'engine', got {mode!r}")
        if action_mode not in ("continuous", "discrete"):
            raise ValueError(
                f"action_mode must be 'continuous' or 'discrete', got {action_mode!r}"
            )

        self.mode = mode
        self.host = str(host)
        self.port = int(port)
        self.k_steps = max(1, int(k_steps))
        self.cycle_synced_k = bool(cycle_synced_k)
        self.max_macro_steps = max(1, int(max_macro_steps))
        self.action_mode = action_mode
        self.period_min = float(period_bounds[0])
        self.period_max = max(float(period_bounds[1]), self.period_min + 0.1)
        self.period_grid = tuple(float(p) for p in period_grid)
        self.percentage_grid = tuple(float(p) for p in percentage_grid)
        self.default_period = float(default_period)
        self.default_imu_percentage = float(default_imu_percentage)
        self.algorithm_name = str(algorithm_name)
        self.dt = float(dt)
        self.tcp_timeout = float(tcp_timeout)

        # Build discrete action table: [(period_0, pct_0), ...] clamped to period_bounds
        self.discrete_action_table: List[Tuple[float, float]] = [
            (
                float(np.clip(p, self.period_min, self.period_max)),
                float(np.clip(pct, 0.0, 1.0)),
            )
            for p in self.period_grid
            for pct in self.percentage_grid
        ]

        # Observation & Reward calculators
        rw = reward_weights or RewardWeights(
            period_max_s=self.period_max, period_min_s=self.period_min
        )
        self.reward_calculator = DutyCycleRewardCalculator(
            rw, period_min=self.period_min, period_max=self.period_max
        )
        self.extractor = ObservationExtractor(
            period_min=self.period_min,
            period_max=self.period_max,
            uwb_ref_power_mW=rw.uwb_ref_power_mW,
            include_gt_error=include_gt_error_in_obs,
            default_dt=self.dt,
        )

        # Spaces
        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(ObservationExtractor.OBSERVATION_DIM,),
            dtype=np.float32,
        )
        if self.action_mode == "continuous":
            self.action_space = spaces.Box(
                low=np.array([self.period_min, 0.0], dtype=np.float32),
                high=np.array([self.period_max, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Discrete(len(self.discrete_action_table))

        # Backends
        self._client: Optional[PulseTCPClient] = None
        self._engine: Optional[Any] = None
        self._engine_config = engine_config

        if self.mode == "engine":
            from src.api.ai_training_engine import AITrainingEngine, TrainingConfig
            cfg = engine_config or TrainingConfig(
                num_agents=1,
                dt=self.dt,
                algorithm=self.algorithm_name,
                movement_pattern="Circular",
                movement_speed=1.0,
                measurement_source="both",
            )
            self.dt = float(cfg.dt)
            self.extractor.default_dt = self.dt
            from src.api.map_snapshot import build_anchors_from_data
            from src.api.ai_training_worker import default_anchor_layout
            extra_anchors = (cfg.extra or {}).get("anchors") if cfg.extra else None
            anchors = build_anchors_from_data(extra_anchors) if extra_anchors else None
            if not anchors:
                anchors = default_anchor_layout(4)
            self._engine = AITrainingEngine(cfg, anchors=anchors)

        # Episode tracking state
        self._macro_step_count = 0
        self._micro_step_count = 0
        self._cumulative_reward = 0.0
        self._current_period = self.default_period
        self._current_imu_pct = self.default_imu_percentage
        self.reward_calculator.reset()
        self._last_state: Optional[Dict[str, Any]] = None
        self._pending_tcp_reward: Optional[Tuple[float, float]] = None

    # ── action decoding ────────────────────────────────────────────────────

    def decode_action(
        self, action: Union[int, float, Sequence[float], np.ndarray, Dict[str, Any]]
    ) -> Tuple[float, float]:
        """
        Convert an agent's raw action into ``(duty_cycle_period, imu_only_percentage)``.

        Supports:
          - Dict with ``{"duty_cycle_period": ..., "imu_only_percentage": ...}``
          - Discrete integer index into ``self.discrete_action_table``
          - Continuous 2D vector in either physical bounds ``[period_min..period_max, 0..1]``
            or normalized ``[-1, 1]`` if passed from a tanh-squashed policy.
        """
        if isinstance(action, dict):
            p = float(action.get("duty_cycle_period", self.default_period))
            pct = float(action.get("imu_only_percentage", self.default_imu_percentage))
            return (
                float(np.clip(p, self.period_min, self.period_max)),
                float(np.clip(pct, 0.0, 1.0)),
            )

        if self.action_mode == "discrete" or isinstance(action, (int, np.integer)):
            idx = int(np.asarray(action).item())
            idx = max(0, min(idx, len(self.discrete_action_table) - 1))
            return self.discrete_action_table[idx]

        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            raise ValueError(f"Expected 2D action [period, imu_only_pct], got shape {arr.shape}")

        raw_p, raw_pct = float(arr[0]), float(arr[1])
        period = float(np.clip(raw_p, self.period_min, self.period_max))
        imu_pct = float(np.clip(raw_pct, 0.0, 1.0))
        return period, imu_pct

    def compute_macro_horizon(self, duty_cycle_period: float) -> int:
        """Return the number of micro-steps ``K`` to execute for this macro-step."""
        if self.cycle_synced_k:
            dt = max(self.dt, 1e-4)
            return max(1, int(round(duty_cycle_period / dt)))
        return self.k_steps

    # ── Gymnasium API ──────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            np.random.seed(seed)

        self._macro_step_count = 0
        self._micro_step_count = 0
        self._cumulative_reward = 0.0
        self._current_period = self.default_period
        self._current_imu_pct = self.default_imu_percentage
        self.reward_calculator.reset()

        if self.mode == "tcp":
            if self._client is None or not self._client.connected:
                self._client = PulseTCPClient(
                    host=self.host, port=self.port, timeout=self.tcp_timeout
                )
                self._client.connect()
                states = self._client.receive_states()
            else:
                states = self._client.reset()
            first_state = states[0] if states else {}
            self._last_state = first_state
        else:
            assert self._engine is not None
            self._engine.reset()
            # Run 1 initial warmup tick with default schedule so we have an initial state
            action_dict = self._build_engine_action(
                self._current_period, self._current_imu_pct, reset_phase=True
            )
            report = self._engine.step([action_dict])
            first_state = self._agent_report_to_state(report["agents"][0])
            self._last_state = first_state

        obs_vec, stats = self.extractor.extract(
            [first_state] if first_state else [],
            current_period=self._current_period,
            current_imu_pct=self._current_imu_pct,
        )
        info = {
            "macro_step": 0,
            "micro_steps": 1,
            "duty_cycle_period": self._current_period,
            "imu_only_percentage": self._current_imu_pct,
            "window_stats": stats,
        }
        return obs_vec, info

    def step(
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        prev_period = self._current_period
        prev_imu_pct = self._current_imu_percentage_safe()

        period, imu_pct = self.decode_action(action)
        self._current_period = period
        self._current_imu_pct = imu_pct

        horizon_k = self.compute_macro_horizon(period)
        window_states: List[Dict[str, Any]] = []

        action_payload = self._build_engine_action(period, imu_pct)

        if self.mode == "tcp":
            assert self._client is not None and self._client.connected
            # Execute K micro-steps over TCP
            for k_idx in range(horizon_k):
                if k_idx == 0 and self._pending_tcp_reward is not None:
                    r_step, r_cum = self._pending_tcp_reward
                    self._pending_tcp_reward = None
                    self._client.send_action(
                        action_payload,
                        step_rewards=[r_step],
                        cumulative_rewards=[r_cum],
                    )
                else:
                    self._client.send_action(action_payload)
                states = self._client.receive_states()
                st = states[0] if states else {}
                self._last_state = st
                window_states.append(st)
                self._micro_step_count += 1
        else:
            assert self._engine is not None
            for k_idx in range(horizon_k):
                report = self._engine.step([action_payload])
                st = self._agent_report_to_state(report["agents"][0])
                self._last_state = st
                window_states.append(st)
                self._micro_step_count += 1

        self._macro_step_count += 1

        obs_vec, stats = self.extractor.extract(
            window_states,
            current_period=period,
            current_imu_pct=imu_pct,
        )
        reward, reward_breakdown = self.reward_calculator.compute(
            stats,
            prev_period_s=prev_period,
            prev_imu_pct=prev_imu_pct,
        )
        self._cumulative_reward += reward

        # If in TCP mode, attach the newly computed macro-step reward to the server
        # on the next action or immediately if episode is ending
        if self.mode == "tcp" and self._client is not None and self._client.connected:
            # Store pending reward telemetry to be piggybacked on the next action
            self._pending_tcp_reward = (reward, self._cumulative_reward)

        terminated = False
        truncated = self._macro_step_count >= self.max_macro_steps

        info: Dict[str, Any] = {
            "macro_step": self._macro_step_count,
            "micro_steps": self._micro_step_count,
            "horizon_k": horizon_k,
            "duty_cycle_period": period,
            "imu_only_percentage": imu_pct,
            "cumulative_reward": self._cumulative_reward,
            "window_stats": stats,
            **reward_breakdown,
        }
        return obs_vec, float(reward), terminated, truncated, info

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    # ── internal helpers ───────────────────────────────────────────────────

    def _current_imu_percentage_safe(self) -> float:
        return float(getattr(self, "_current_imu_pct", self.default_imu_percentage))

    def _build_engine_action(
        self,
        duty_cycle_period: float,
        imu_only_percentage: float,
        reset_phase: bool = False,
    ) -> Dict[str, Any]:
        return {
            "filter": self.algorithm_name,
            "measurement_source": "both",
            "duty_cycle_period": float(duty_cycle_period),
            "imu_only_percentage": float(imu_only_percentage),
            "reset_phase": bool(reset_phase),
        }

    def _agent_report_to_state(self, agent_record: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize an ``AITrainingEngine.step()`` per-agent dict to match TCP state schema."""
        obs = dict(agent_record.get("observation") or {})
        filter_extra = obs.get("filter_extra") or agent_record.get("filter_extra") or {}
        dc = dict(obs.get("duty_cycle") or agent_record.get("duty_cycle") or {})
        for k in (
            "duty_cycle_period",
            "imu_only_percentage",
            "hybrid_percentage",
            "cycle_length",
            "active_window",
            "t_imu",
            "t_uwb",
            "uwb_window_open",
            "mode",
            "cycle_phase_time",
            "time_since_uwb",
            "pos_cov_trace",
        ):
            if k in filter_extra and filter_extra[k] is not None:
                dc[k] = filter_extra[k]

        assert self._engine is not None
        agent_sim = self._engine.agents[0]
        imu = getattr(agent_sim.tag, "imu_data", None)

        def _last(values):
            try:
                return float(values[-1])
            except Exception:
                return 0.0

        obs["imu_data"] = {
            "acceleration": [_last(getattr(imu, key, [])) for key in ("acc_x", "acc_y", "acc_z")],
            "angular_velocity": [_last(getattr(imu, key, [])) for key in ("gyro_x", "gyro_y", "gyro_z")],
            "enabled": bool(getattr(agent_sim.tag, "imu_data_on", True)),
            "yaw": filter_extra.get("yaw", 0.0),
            "gyro_bias": filter_extra.get("gyro_bias", 0.0),
            "zupt_triggered": bool(filter_extra.get("zupt_triggered", False)),
        }
        obs["duty_cycle"] = dc
        return obs
