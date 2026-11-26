import os
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch

from src.core.localization.base_algorithm import AlgorithmInput, AlgorithmOutput
from src.user_algorithms.duty_cycle_uwb_imu_na_aekf_2 import (
    DutyCycleUwbImuFusionNaAekf2Algorithm,
)
from pulse_rl.agents.base import create_agent, get_agent_class
from pulse_rl.agents.dqn_agent import DoubleDQNAgent
from pulse_rl.agents.ppo_agent import PPOAgent
from pulse_rl.agents.sac_agent import SACAgent
from pulse_rl.features import ObservationExtractor


# Discrete (duty_cycle_period, imu_only_percentage) action grid (30 actions)
DEFAULT_PERIOD_GRID: Tuple[float, ...] = (1.0, 2.0, 4.0, 6.0, 8.0, 10.0)
DEFAULT_PERCENTAGE_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.9)
DISCRETE_ACTION_TABLE: List[Tuple[float, float]] = [
    (float(p), float(pct))
    for p in DEFAULT_PERIOD_GRID
    for pct in DEFAULT_PERCENTAGE_GRID
]

# Saved models directory relative to project root
SAVED_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "runs",
    "rl_checkpoints",
    "saved_models",
)

# Preset models available out-of-the-box
PRESET_MODELS: Dict[str, str] = {
    "DoubleDQN": "DoubleDQN_best.pt",
    "SAC":"SAC_best.pt",
    "PPO_continuous": "PPO_cont.pt",
    "PPO_discrete": "PPO_dist.pt",
    "RecrrentGRU":"RecurrentGRU_best.pt"
}


class DutyCycleUwbImuFusionNaAekfRLAlgorithm(DutyCycleUwbImuFusionNaAekf2Algorithm):
    """
    Duty-Cycled NA-AEKF with IMU Speed Dead Reckoning and Dynamic Schedule
    Control powered by an RL model (DoubleDQN, PPO Continuous, PPO Discrete, SAC, etc.).

    Key capabilities:
      - Switch models easily by setting `SELECTED_MODEL` at the top of this class,
        passing `checkpoint_path` or `model_name` to `__init__`, or passing
        `params["model"]` at runtime.
      - Automatically detects agent architecture (DoubleDQN, PPO, SAC) and
        action mode (continuous vs. discrete) directly from the checkpoint file.
      - Extracts a 16-D macro-window observation from IMU dynamics, covariance
        trace, NLOS statistics, and power metrics.
      - Executes pure inference (deterministic, eval mode, no exploration noise).
      - Dynamically updates `duty_cycle_period` and `imu_only_percentage` at
        each decision cycle / macro-window.
    """

    # =========================================================================
    # Model Selection: Change this to choose which model to run!
    # Can be:
    #   1) A key from PRESET_MODELS: "DoubleDQN", "PPO_continuous", "PPO_discrete"
    #   2) A checkpoint filename in 'runs/rl_checkpoints/saved_models/'
    #      (e.g., "DoubleDQN_20261105_0258.pt", "PPObest_training_session_continuous_20261104_2230.pt")
    #   3) An absolute or relative path to any .pt checkpoint file
    # =========================================================================
    SELECTED_MODEL: str = "PPO_continuous"

    # Action boundaries for continuous agents
    PERIOD_BOUNDS: Tuple[float, float] = (0.5, 12.0)
    IMU_PCT_BOUNDS: Tuple[float, float] = (0.0, 0.95)

    # Discrete (duty_cycle_period, imu_only_percentage) action grid (30 actions)
    DEFAULT_PERIOD_GRID = DEFAULT_PERIOD_GRID
    DEFAULT_PERCENTAGE_GRID = DEFAULT_PERCENTAGE_GRID
    DISCRETE_ACTION_TABLE = DISCRETE_ACTION_TABLE

    # Decision scheduling:
    # "cycle"   -> take RL action when each full duty-cycle period elapses
    # "fixed_k" -> take RL action every K_STEPS micro-steps
    DECISION_MODE = "cycle"
    K_STEPS = 200

    @property
    def name(self) -> str:
        model_label = self._model_label or self.SELECTED_MODEL
        return f"Duty-Cycled UWB-IMU NA-AEKF v2 (RL: {model_label})"

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        model_name: Optional[str] = None,
        decision_mode: Optional[str] = None,
        k_steps: Optional[int] = None,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        # Determine model selection
        self.model_selection = model_name or checkpoint_path or self.SELECTED_MODEL
        self.checkpoint_path = self._resolve_model_path(self.model_selection)
        self.decision_mode = decision_mode or self.DECISION_MODE
        self.k_steps = k_steps or self.K_STEPS
        self.device = str(device)

        # Observation extractor (16-D normalized feature vector)
        self._extractor = ObservationExtractor(
            period_min=self.PERIOD_BOUNDS[0],
            period_max=self.PERIOD_BOUNDS[1],
            uwb_ref_power_mW=25.0,
            include_gt_error=True,
            default_dt=0.005,
        )

        # Agent & Model metadata
        self._agent: Optional[Any] = None
        self._agent_name: str = "Unknown"
        self._action_mode: str = "unknown"
        self._model_loaded: bool = False
        self._model_label: str = self.model_selection

        # Macro-window micro-step accumulation buffer
        self._window_states: List[Dict[str, Any]] = []
        self._step_counter = 0
        self._action_count = 0
        self._last_action_idx: Optional[int] = None
        self._last_action_val: Optional[Tuple[float, float]] = None

    @classmethod
    def _resolve_model_path(cls, selection: str) -> str:
        """Resolve a preset name, filename, or filepath into an absolute path."""
        # 1. Check if selection is a known preset key
        if selection in PRESET_MODELS:
            target_filename = PRESET_MODELS[selection]
            candidate = os.path.join(SAVED_MODELS_DIR, target_filename)
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)

        # 2. Check if selection is an existing file (absolute or relative)
        if os.path.isfile(selection):
            return os.path.abspath(selection)

        # 3. Check inside SAVED_MODELS_DIR by filename
        candidate = os.path.join(SAVED_MODELS_DIR, selection)
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)

        # 4. Try adding .pt extension inside SAVED_MODELS_DIR
        candidate_pt = os.path.join(SAVED_MODELS_DIR, f"{selection}.pt")
        if os.path.isfile(candidate_pt):
            return os.path.abspath(candidate_pt)

        # Fallback to direct path
        return os.path.abspath(selection)

    def initialize(self) -> None:
        super().initialize()

        self._window_states = []
        self._step_counter = 0
        self._action_count = 0
        self._last_action_idx = None
        self._last_action_val = None

        self._load_agent()

    def _load_agent(self) -> None:
        """Inspect checkpoint metadata and load the matching RL agent for inference."""
        resolved_path = self._resolve_model_path(self.model_selection)
        self.checkpoint_path = resolved_path

        if not os.path.isfile(resolved_path):
            print(
                f"[RL Agent Warning] Checkpoint file not found: {resolved_path}\n"
                f"  Available presets: {list(PRESET_MODELS.keys())}\n"
                f"  Running with static schedule (period={self.DUTY_CYCLE_PERIOD}s, "
                f"imu_pct={self.IMU_ONLY_PORCENTAGE*100:.1f}%).",
                flush=True,
            )
            self._model_loaded = False
            return

        try:
            ckpt = torch.load(resolved_path, map_location=self.device, weights_only=False)
            agent_name = ckpt.get("agent_name", None)
            action_mode = ckpt.get("action_mode", None)
            num_discrete = ckpt.get("num_discrete_actions", len(self.DISCRETE_ACTION_TABLE))
            period_bounds = ckpt.get("period_bounds", self.PERIOD_BOUNDS)

            # Detect agent architecture if not stored in checkpoint
            if not agent_name:
                if "q_net" in ckpt:
                    agent_name = "DoubleDQN"
                elif "actor" in ckpt and "critic" in ckpt:
                    agent_name = "SAC"
                elif "state_dict" in ckpt:
                    agent_name = "PPO"
                else:
                    agent_name = "DoubleDQN"

            # Detect action mode if not explicitly saved
            if not action_mode:
                if agent_name == "DoubleDQN":
                    action_mode = "discrete"
                elif agent_name in ("SAC", "RecurrentGRU"):
                    action_mode = "continuous"
                elif agent_name == "PPO":
                    sd = ckpt.get("state_dict", {})
                    if any("actor_mean" in k for k in sd.keys()):
                        action_mode = "continuous"
                    else:
                        action_mode = "discrete"
                else:
                    action_mode = "discrete"

            self._agent_name = agent_name
            self._action_mode = action_mode
            self._model_label = os.path.splitext(os.path.basename(resolved_path))[0]

            # Instantiate agent
            if agent_name == "DoubleDQN":
                agent = DoubleDQNAgent(
                    obs_dim=16,
                    action_mode="discrete",
                    period_bounds=period_bounds,
                    num_discrete_actions=num_discrete,
                    device=self.device,
                )
                agent.load(resolved_path)
                agent.q_net.eval()
            elif agent_name == "PPO":
                agent = PPOAgent(
                    obs_dim=16,
                    action_mode=action_mode,
                    period_bounds=period_bounds,
                    num_discrete_actions=num_discrete,
                    device=self.device,
                )
                agent.load(resolved_path)
                agent.net.eval()
            elif agent_name == "SAC":
                agent = SACAgent(
                    obs_dim=16,
                    period_bounds=period_bounds,
                    device=self.device,
                )
                agent.load(resolved_path)
                agent.actor.eval()
            else:
                agent = create_agent(
                    name=agent_name,
                    obs_dim=16,
                    action_mode=action_mode,
                    period_bounds=period_bounds,
                    num_discrete_actions=num_discrete,
                    device=self.device,
                )
                agent.load(resolved_path)

            self._agent = agent
            self._model_loaded = True

            print(
                f"\n{'='*70}\n"
                f"[RL Agent Loaded] Model loaded successfully!\n"
                f"  -> Agent Type      : {self._agent_name}\n"
                f"  -> Action Mode     : {self._action_mode.upper()}\n"
                f"  -> Checkpoint File : {resolved_path}\n"
                f"  -> Initial Schedule: DUTY_CYCLE_PERIOD = {self.DUTY_CYCLE_PERIOD:.2f} s | "
                f"IMU_ONLY_PORCENTAGE = {self.IMU_ONLY_PORCENTAGE * 100:.1f} %\n"
                f"  -> Decision Mode   : {self.decision_mode} (k_steps={self.k_steps})\n"
                f"{'='*70}",
                flush=True,
            )
        except Exception as exc:
            print(f"[RL Agent Error] Failed to load model from {resolved_path}: {exc}", flush=True)
            self._model_loaded = False

    def update(self, input_data: AlgorithmInput) -> AlgorithmOutput:
        """
        Execute one localization tick, accumulate telemetry into the window buffer,
        and query the RL model at cycle or K-step boundaries to update the schedule.
        """
        # Read runtime parameter overrides if provided
        if input_data.params:
            if "model" in input_data.params:
                new_sel = str(input_data.params["model"])
                if new_sel != self.model_selection:
                    self.model_selection = new_sel
                    self._load_agent()
            elif "checkpoint_path" in input_data.params:
                new_sel = str(input_data.params["checkpoint_path"])
                if new_sel != self.model_selection:
                    self.model_selection = new_sel
                    self._load_agent()
            elif "model_name" in input_data.params:
                new_sel = str(input_data.params["model_name"])
                if new_sel != self.model_selection:
                    self.model_selection = new_sel
                    self._load_agent()

            if "decision_mode" in input_data.params:
                self.decision_mode = str(input_data.params["decision_mode"])
            if "k_steps" in input_data.params:
                self.k_steps = int(input_data.params["k_steps"])

        self._step_counter += 1
        dt = float(input_data.dt)
        self._extractor.default_dt = dt

        # Snapshot cycle phase before super().update advances the clock
        prev_cycle_phase = self._cycle_phase_time

        # Run core localization step (NA-AEKF fusion or IMU dead-reckoning)
        out = super().update(input_data)

        # Build micro-step state dictionary for ObservationExtractor
        step_dict = self._build_micro_step_state(input_data, out, dt)
        self._window_states.append(step_dict)

        # Check if a duty cycle completed (clock wrapped) or fixed K steps reached
        cycle_wrapped = bool(self._cycle_phase_time < prev_cycle_phase)
        k_steps_reached = bool(len(self._window_states) >= self.k_steps)

        should_decide = False
        if self.decision_mode == "cycle":
            should_decide = cycle_wrapped and len(self._window_states) >= 5
        else:
            should_decide = k_steps_reached

        if should_decide and self._model_loaded and self._agent is not None:
            self._take_rl_action()

        # Augment extra_data with RL decision telemetry
        if out.extra_data is not None:
            out.extra_data["rl_model_loaded"] = self._model_loaded
            out.extra_data["rl_agent_name"] = self._agent_name
            out.extra_data["rl_action_mode"] = self._action_mode
            out.extra_data["rl_action_count"] = self._action_count
            out.extra_data["rl_last_action_idx"] = self._last_action_idx
            out.extra_data["duty_cycle_period"] = float(self._duty_cycle_period)
            out.extra_data["imu_only_percentage"] = float(self._imu_only_percentage)

        return out

    def _take_rl_action(self) -> None:
        """
        Extract the 16-D state vector from accumulated micro-step telemetry,
        query the active RL model (discrete or continuous), update schedule parameters,
        and print the action result banner to the terminal.
        """
        if not self._window_states or self._agent is None:
            return

        # 1. Extract 16-D normalized observation vector
        obs_vec, stats = self._extractor.extract(
            self._window_states,
            current_period=self._duty_cycle_period,
            current_imu_pct=self._imu_only_percentage,
        )

        # 2. Model inference (deterministic, pure evaluation)
        raw_action = self._agent.select_action(obs_vec, deterministic=True)
        self._action_count += 1

        action_idx_log: Optional[int] = None
        new_period: float
        new_imu_pct: float

        # 3. Handle discrete vs. continuous actions
        # Check if the output is an array of continuous action parameters (e.g., [period, imu_pct])
        raw_arr = np.asarray(raw_action)
        is_continuous = (
            self._action_mode == "continuous"
            or raw_arr.ndim > 0 and raw_arr.size > 1
        )

        if not is_continuous and (isinstance(raw_action, (int, np.integer)) or raw_arr.size == 1):
            action_idx = int(raw_action)
            action_idx_clamped = max(0, min(action_idx, len(self.DISCRETE_ACTION_TABLE) - 1))
            new_period, new_imu_pct = self.DISCRETE_ACTION_TABLE[action_idx_clamped]
            self._last_action_idx = action_idx_clamped
            action_idx_log = action_idx_clamped
        else:
            # Continuous action: array/tuple [period, imu_pct]
            arr = raw_arr.astype(float).flatten()
            new_period = float(np.clip(arr[0], self.PERIOD_BOUNDS[0], self.PERIOD_BOUNDS[1]))
            new_imu_pct = float(np.clip(arr[1], self.IMU_PCT_BOUNDS[0], self.IMU_PCT_BOUNDS[1]))
            self._last_action_idx = None

        self._last_action_val = (new_period, new_imu_pct)

        # 4. Apply new schedule parameters
        self.set_duty_cycle_params(
            duty_cycle_period=new_period,
            imu_only_percentage=new_imu_pct,
            reset_phase=False,
        )

        # 5. Print the new action result to the terminal
        self._print_action_banner(action_idx_log, new_period, new_imu_pct, stats)

        # 6. Reset window buffer for next decision cycle
        self._window_states.clear()

    def _print_action_banner(
        self,
        action_idx: Optional[int],
        new_period: float,
        new_imu_pct: float,
        stats: Any,
    ) -> None:
        """Output detailed action result to terminal."""
        imu_dur = new_period * new_imu_pct
        hybrid_dur = new_period * (1.0 - new_imu_pct)
        action_desc = (
            f"Action Index: {action_idx}"
            if action_idx is not None
            else f"Continuous Action: [{new_period:.2f}s, {new_imu_pct * 100:.1f}%]"
        )

        banner = (
            f"\n{'='*70}\n"
            f"[RL {self._agent_name} Action #{self._action_count}] Micro-Step: {self._step_counter} "
            f"| Sim Time: {self._elapsed_time:.2f}s | Model: {self._model_label}\n"
            f"  Mode                  : {self._action_mode.upper()} ({action_desc})\n"
            f"  New DUTY_CYCLE_PERIOD : {new_period:.2f} s\n"
            f"  New IMU_ONLY_PERCENTAGE: {new_imu_pct * 100:.1f} %\n"
            f"  Schedule Breakdown    : IMU-Only Phase = {imu_dur:.2f} s | Fusion Phase = {hybrid_dur:.2f} s\n"
            f"  Window Context        : Mean Accel={stats.acc_norm_mean:.2f} m/s^2 | "
            f"CovTrace={stats.pos_cov_trace:.4f} | NLOS Ratio={stats.nlos_ratio * 100:.0f}%\n"
            f"{'='*70}"
        )
        print(banner, flush=True)

    def _build_micro_step_state(
        self,
        input_data: AlgorithmInput,
        output: AlgorithmOutput,
        dt: float,
    ) -> Dict[str, Any]:
        """Convert per-tick inputs and outputs into standard ObservationExtractor dict format."""
        extra = output.extra_data or {}
        accel = list(input_data.accel) if input_data.accel is not None else [0.0, 0.0, 0.0]
        gyro = list(input_data.gyro) if input_data.gyro is not None else [0.0, 0.0, 0.0]
        uwb_open = bool(extra.get("uwb_window_open", True))
        yaw_val = float(extra.get("yaw", 0.0))
        bias_val = float(extra.get("gyro_bias", 0.0))
        zupt_val = bool(extra.get("zupt_triggered", False))
        cov_trace = float(extra.get("pos_cov_trace", 0.0))
        time_since_uwb = float(extra.get("time_since_uwb", self._time_since_uwb))

        # Ground truth error if tag position is available
        loc_error = 0.0
        tag = input_data.tag
        if tag is not None and hasattr(tag, "position") and tag.position is not None:
            try:
                gx = float(getattr(tag.position, "x", 0.0))
                gy = float(getattr(tag.position, "y", 0.0))
                px, py = float(output.position[0]), float(output.position[1])
                loc_error = math.hypot(px - gx, py - gy)
            except Exception:
                loc_error = 0.0

        # Estimated power consumption matching reference levels
        power_mW = 25.0 if uwb_open else 1.5

        return {
            "imu_data": {
                "acceleration": accel,
                "angular_velocity": gyro,
                "yaw": yaw_val,
                "gyro_bias": bias_val,
                "zupt_triggered": zupt_val,
            },
            "filter_extra": extra,
            "duty_cycle": {
                "duty_cycle_period": float(self._duty_cycle_period),
                "imu_only_percentage": float(self._imu_only_percentage),
                "uwb_window_open": uwb_open,
                "time_since_uwb": time_since_uwb,
                "pos_cov_trace": cov_trace,
                "mode": extra.get("mode", "fusion" if uwb_open else "dead_reckoning"),
            },
            "energy": {
                "total_power_mW": float(power_mW),
                "step_energy_uJ": float(power_mW * dt * 1000.0),
                "ref_imu_only_power_mW": 1.5,
                "ref_uwb_imu_power_mW": 25.0,
                "uwb_window_open": uwb_open,
            },
            "precision": {
                "localization_error": float(loc_error),
                "pos_cov_trace": cov_trace,
            },
            "nlos_info": {
                "is_los": list(input_data.is_los) if input_data.is_los is not None else [],
            },
        }


