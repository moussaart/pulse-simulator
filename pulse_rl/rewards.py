"""
Multi-Objective Reward Calculator for PULSE Duty-Cycle RL.

Supports 4 selectable reward formulations:
  - "v4_dynamic_adaptive" (Recommended / Default):
      Dynamic context tracking (bidirectional kinematic target guidance),
      sliding action-history window anti-stagnation penalty to prevent
      static policy collapse into a safe average, nonlinear accuracy gate in [0, 1],
      and complete deletion of smoothness penalties so the agent is free to adapt.
  - "v3_gated_context":
      Multiplicative nonlinear accuracy gate coupling energy savings with
      tracking precision, basic context-alignment shaping for ZUPT and turns,
      quadratic target barrier, and standard quadratic smoothness regularization.
  - "v2_normalized_additive":
      Balanced additive [0, 1] normalization of energy and composite error
      (MAE + RMSE) with quadratic target barrier.
  - "v1_linear_legacy":
      Legacy linear penalty formulation on mean error and power ratio.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

from pulse_rl.features import MacroWindowStats


@dataclass
class RewardWeights:
    """Configurable weights for the multi-objective duty-cycle reward."""

    reward_type: str = "v4_dynamic_adaptive"  # "v4_dynamic_adaptive" | "v3_gated_context" | "v2_normalized_additive" | "v1_linear_legacy"

    # Core weights
    w_energy: float = 1.0             # Weight on energy savings term
    w_accuracy: float = 1.0           # Weight on accuracy term
    w_mae: float = 0.5                # Relative contribution of normalized MAE in e_comp
    w_rmse: float = 0.5               # Relative contribution of normalized RMSE in e_comp
    w_violation: float = 4.0          # Target violation penalty weight when e_comp > 1.0
    w_smoothness: float = 0.10        # Penalty on rapid schedule jumps between consecutive macro-steps (v1, v2, v3)
    error_ref_m: float = 0.35         # Reference target error threshold (meters)
    period_max_s: float = 12.0
    period_min_s: float = 0.5
    uwb_ref_power_mW: float = 25.0    # Fallback reference power if not provided by stats

    # Context-alignment shaping parameters (used in v3 and v4)
    w_zupt: float = 0.4               # Penalty weight on keeping UWB awake when stationary
    w_turn: float = 0.3               # Penalty weight on prolonged IMU-only sleeping during sharp turns
    energy_exp: float = 1.2           # Nonlinear exponent on normalized energy savings in v3
    acc_base_bonus: float = 0.3       # Baseline accuracy coefficient in v3: 0.3 * acc_gate

    # Anti-stagnation parameters (v4)
    w_stagnation: float = 0.75        # Weight on sliding window anti-stagnation penalty
    stagnation_min_spread: float = 0.045 # Minimum action standard deviation threshold across window

    # IMU ratio preference parameters (push >= 0.5, penalize < 0.5 and low-IMU history)
    w_high_imu_bonus: float = 0.60       # Bonus when choosing imu_pct >= 0.50 (scaled by acc_gate)
    w_low_imu_penalty: float = 0.80      # Penalty when choosing imu_pct < 0.50
    w_hist_low_imu: float = 0.70         # Sliding window habit penalty if mean(imu_pct) < 0.50
    imu_target_floor: float = 0.50       # Lower floor for kinematic guidance target (never below 0.50)

    # Legacy parameters & aliases
    alpha_error: Optional[float] = None
    beta_energy: Optional[float] = None
    gamma_violation: Optional[float] = None
    error_target_m: Optional[float] = None
    delta_smoothness: Optional[float] = None
    energy_saved_bonus: float = 0.8

    def __post_init__(self) -> None:
        # Normalize reward_type string
        r_type = str(self.reward_type).strip().lower()
        if r_type in ("v4", "4", "dynamic", "adaptive", "v4_dynamic_adaptive", "dynamic_adaptive"):
            self.reward_type = "v4_dynamic_adaptive"
        elif r_type in ("v3", "3", "gated", "v3_gated", "v3_gated_context", "gated_context"):
            self.reward_type = "v3_gated_context"
        elif r_type in ("v2", "2", "normalized", "additive", "v2_normalized_additive", "normalized_additive"):
            self.reward_type = "v2_normalized_additive"
        elif r_type in ("v1", "1", "linear", "legacy", "v1_linear_legacy", "linear_legacy"):
            self.reward_type = "v1_linear_legacy"
        else:
            self.reward_type = "v4_dynamic_adaptive"

        # Apply legacy parameter aliases if provided
        if self.alpha_error is not None:
            self.w_accuracy = float(self.alpha_error)
        if self.beta_energy is not None:
            self.w_energy = float(self.beta_energy)
        if self.gamma_violation is not None:
            self.w_violation = float(self.gamma_violation)
        if self.error_target_m is not None:
            self.error_ref_m = float(self.error_target_m)
        if self.delta_smoothness is not None:
            self.w_smoothness = float(self.delta_smoothness)


class DutyCycleRewardCalculator:
    """
    Computes multi-objective reward and breakdown dictionary for each
    macro-step of ``K`` simulation ticks.
    """

    def __init__(
        self,
        weights: Optional[RewardWeights] = None,
        period_min: float = 0.5,
        period_max: float = 12.0,
    ) -> None:
        self.weights = weights or RewardWeights()
        self.period_min = float(period_min)
        self.period_max = max(float(period_max), self.period_min + 0.1)
        # Sliding history window of last 6 actions: (period_norm, imu_only_pct)
        self.action_history: deque[Tuple[float, float]] = deque(maxlen=6)

    def reset(self) -> None:
        """Clear action history at the beginning of each episode."""
        self.action_history.clear()

    def _get_eta_energy(self, stats: MacroWindowStats) -> float:
        """Extract or calculate normalized energy savings in [0.0, 1.0]."""
        eta = getattr(stats, "normalized_energy_saved", None)
        if eta is not None and eta > 0.0:
            return float(np.clip(eta, 0.0, 1.0))

        ref_uwb = (
            float(stats.ref_uwb_imu_power_mW)
            if getattr(stats, "ref_uwb_imu_power_mW", 0.0) > 0.0
            else max(self.weights.uwb_ref_power_mW, 1.0)
        )
        ref_imu = float(getattr(stats, "ref_imu_only_power_mW", 0.0))
        span = max(ref_uwb - ref_imu, 1e-6)
        return float(np.clip((ref_uwb - stats.mean_power_mW) / span, 0.0, 1.0))

    def _compute_smoothness(
        self,
        stats: MacroWindowStats,
        prev_period_s: Optional[float],
        prev_imu_pct: Optional[float],
    ) -> float:
        """Compute action smoothness regularization penalty."""
        if prev_period_s is None or prev_imu_pct is None:
            return 0.0
        d_period = (stats.duty_cycle_period_s - prev_period_s) / max(self.weights.period_max_s, 1.0)
        d_pct = stats.imu_only_percentage - prev_imu_pct
        return float(-self.weights.w_smoothness * (d_period * d_period + d_pct * d_pct))

    def compute(
        self,
        stats: MacroWindowStats,
        prev_period_s: Optional[float] = None,
        prev_imu_pct: Optional[float] = None,
    ) -> Tuple[float, Dict[str, float]]:
        r_type = self.weights.reward_type
        if r_type == "v1_linear_legacy":
            return self._compute_v1_linear_legacy(stats, prev_period_s, prev_imu_pct)
        elif r_type == "v2_normalized_additive":
            return self._compute_v2_normalized_additive(stats, prev_period_s, prev_imu_pct)
        elif r_type == "v3_gated_context":
            return self._compute_v3_gated_context(stats, prev_period_s, prev_imu_pct)
        else:
            return self._compute_v4_dynamic_adaptive(stats, prev_period_s, prev_imu_pct)

    # ─────────────────────────────────────────────────────────────────────────
    #  v4: Dynamic Context-Tracking + Anti-Stagnation (Recommended)
    # ─────────────────────────────────────────────────────────────────────────
    def _compute_v4_dynamic_adaptive(
        self,
        stats: MacroWindowStats,
        prev_period_s: Optional[float],
        prev_imu_pct: Optional[float],
    ) -> Tuple[float, Dict[str, float]]:
        w = self.weights
        e_ref = max(float(w.error_ref_m), 1e-4)
        mae = float(stats.mean_error_m)
        rmse = float(getattr(stats, "rmse_error_m", mae))
        if rmse < mae:
            rmse = mae

        # 1. Normalized Error & Quadratic Gate
        e_mae_norm = mae / e_ref
        e_rmse_norm = rmse / e_ref
        w_sum = max(w.w_mae + w.w_rmse, 1e-6)
        c_mae = w.w_mae / w_sum
        c_rmse = w.w_rmse / w_sum
        e_comp = float(c_mae * e_mae_norm + c_rmse * e_rmse_norm)
        acc_gate = float(max(0.0, 1.0 - (e_comp ** 2)))

        # 2. Action Normalization & History Recording
        p_span = max(self.period_max - self.period_min, 1e-6)
        period_norm = float(np.clip((stats.duty_cycle_period_s - self.period_min) / p_span, 0.0, 1.0))
        imu_pct = float(np.clip(stats.imu_only_percentage, 0.0, 1.0))
        self.action_history.append((period_norm, imu_pct))

        # 3. Multiplicative Performance Reward
        eta_energy = self._get_eta_energy(stats)
        r_accuracy = float(0.30 * acc_gate)
        r_energy = float(w.w_energy * (eta_energy ** 1.3) * acc_gate)
        r_perf = float(r_accuracy + r_energy)

        # 4. Kinematic Context Target Guidance
        gyro_norm = min(float(getattr(stats, "gyro_z_abs_mean_norm", 0.0)), 1.5)
        acc_std_norm = min(float(getattr(stats, "acc_norm_std", 0.0)) / 3.0, 1.5)
        zupt = float(np.clip(getattr(stats, "zupt_ratio", 0.0), 0.0, 1.0))

        # Kinematic intensity in [0, 1]: 0 = stationary, 0.2 = smooth walk, 1.0 = sharp turn/maneuver
        kin_intensity = float(np.clip((0.65 * gyro_norm + 0.35 * acc_std_norm) * (1.0 - zupt), 0.0, 1.0))

        # Dynamic target: strictly bounded in [imu_target_floor (0.50), 0.95]
        # In calm motion: target ~ 0.95 (maximum sleep)
        # In sharp turns: target ~ 0.50 (minimum sleep allowed; never encourages < 0.50)
        target_imu_pct = float(w.imu_target_floor + (0.95 - w.imu_target_floor) * (1.0 - kin_intensity))
        target_period_norm = float(0.75 * (1.0 - 0.85 * kin_intensity))

        # Context alignment reward: rewards matching current movement regime
        imu_align_err = abs(imu_pct - target_imu_pct)
        period_align_err = abs(period_norm - target_period_norm)
        r_context = float(0.35 * acc_gate * (1.0 - 0.6 * imu_align_err - 0.4 * period_align_err))

        # Explicit ZUPT waste & Turn risk barriers
        r_zupt_waste = float(-0.45 * zupt * (1.0 - imu_pct))
        r_turn_risk = float(-0.40 * gyro_norm * (imu_pct ** 2 + 0.5 * (period_norm ** 2)))
        r_context_total = float(r_context + r_zupt_waste + r_turn_risk)

        # 5. Direct IMU Ratio Push: >= 0.50 is good (bonus), < 0.50 is bad (penalty)
        if imu_pct >= 0.50:
            # Positive reinforcement when choosing high IMU sleep while keeping accuracy gate open
            r_imu_push = float(w.w_high_imu_bonus * (imu_pct - 0.50) * acc_gate)
        else:
            # Direct penalty for operating under 0.50 (wasting UWB power)
            r_imu_push = float(-w.w_low_imu_penalty * (0.50 - imu_pct))

        # 6. History Window Anti-Stagnation & Low-IMU Habit Penalty
        r_stagnation = 0.0
        r_hist_low_imu = 0.0
        mean_hist_imu = imu_pct
        if len(self.action_history) >= 4:
            hist_arr = np.array(self.action_history)
            mean_hist_imu = float(np.mean(hist_arr[:, 1]))
            std_period = float(np.std(hist_arr[:, 0]))
            std_imu = float(np.std(hist_arr[:, 1]))
            action_spread = float(0.5 * (std_period + std_imu))
            min_spread = float(w.stagnation_min_spread)
            if action_spread < min_spread:
                stag_ratio = float(1.0 - (action_spread / min_spread))
                # Harsher multiplier if stuck below 0.55
                if mean_hist_imu < 0.55:
                    lazy_mult = 2.0
                elif mean_hist_imu <= 0.70:
                    lazy_mult = 1.5
                else:
                    lazy_mult = 1.0
                r_stagnation = float(-w.w_stagnation * lazy_mult * (stag_ratio ** 2))

            # History habit penalty: penalizes keeping the average IMU percentage below 0.50 across window
            if mean_hist_imu < 0.50:
                r_hist_low_imu = float(-w.w_hist_low_imu * (0.50 - mean_hist_imu))

        # 7. Smoothness Regularization: Completely deleted per user instruction
        r_smooth = 0.0

        # 8. Capped Target Violation Penalty
        excess_err = max(0.0, e_comp - 1.0)
        r_violation = float(-2.5 * np.tanh(excess_err))

        reward_total = float(
            r_perf + r_context_total + r_imu_push + r_stagnation + r_hist_low_imu + r_violation
        )

        breakdown = {
            "reward_total": reward_total,
            "reward_performance": r_perf,
            "reward_energy": r_energy,
            "reward_accuracy": r_accuracy,
            "reward_context": r_context_total,
            "reward_zupt_waste": r_zupt_waste,
            "reward_turn_risk": r_turn_risk,
            "reward_imu_push": r_imu_push,
            "reward_hist_low_imu": r_hist_low_imu,
            "reward_stagnation": r_stagnation,
            "reward_violation": r_violation,
            "reward_smoothness": r_smooth,
            "acc_gate": acc_gate,
            "kin_intensity": kin_intensity,
            "target_imu_pct": target_imu_pct,
            "target_period_norm": target_period_norm,
            "mean_hist_imu": mean_hist_imu,
            "normalized_energy_saved": eta_energy,
            "composite_error_norm": e_comp,
            "mean_error_m": mae,
            "rmse_error_m": rmse,
            "mean_power_mW": float(stats.mean_power_mW),
            "ref_uwb_imu_power_mW": float(getattr(stats, "ref_uwb_imu_power_mW", 0.0)),
            "ref_imu_only_power_mW": float(getattr(stats, "ref_imu_only_power_mW", 0.0)),
            "power_saved_percent": float(eta_energy * 100.0),
            "uwb_active_ratio": float(stats.uwb_active_ratio),
            "zupt_ratio": zupt,
            "gyro_z_abs_mean_norm": gyro_norm,
            "reward_type": "v4_dynamic_adaptive",
        }
        return reward_total, breakdown

    # ─────────────────────────────────────────────────────────────────────────
    #  v3: Gated Multiplicative + Context-Alignment Shaping
    # ─────────────────────────────────────────────────────────────────────────
    def _compute_v3_gated_context(
        self,
        stats: MacroWindowStats,
        prev_period_s: Optional[float],
        prev_imu_pct: Optional[float],
    ) -> Tuple[float, Dict[str, float]]:
        w = self.weights
        e_ref = max(float(w.error_ref_m), 1e-4)
        mae = float(stats.mean_error_m)
        rmse = float(getattr(stats, "rmse_error_m", mae))
        if rmse < mae:
            rmse = mae

        # 1. Composite Normalized Error (MAE + RMSE)
        e_mae_norm = mae / e_ref
        e_rmse_norm = rmse / e_ref
        w_sum = max(w.w_mae + w.w_rmse, 1e-6)
        c_mae = w.w_mae / w_sum
        c_rmse = w.w_rmse / w_sum
        e_comp = float(c_mae * e_mae_norm + c_rmse * e_rmse_norm)

        # 2. Nonlinear Accuracy Gate in [0, 1] (Flat near 0 error, steep near e_ref)
        acc_gate = float(max(0.0, 1.0 - (e_comp ** 2)))

        # 3. Multiplicative Performance Reward
        eta_energy = self._get_eta_energy(stats)
        r_accuracy = float(w.acc_base_bonus * acc_gate)
        r_energy = float(w.w_energy * (eta_energy ** w.energy_exp) * acc_gate)
        r_perf = float(r_accuracy + r_energy)

        # 4. Context-Alignment Shaping (Movement Pattern Awareness)
        imu_only_pct = float(np.clip(getattr(stats, "imu_only_percentage", 0.5), 0.0, 1.0))
        zupt_ratio = float(np.clip(getattr(stats, "zupt_ratio", 0.0), 0.0, 1.0))
        gyro_norm = getattr(stats, "gyro_z_abs_mean_norm", None)
        if gyro_norm is None:
            gyro_norm = float(getattr(stats, "gyro_z_abs_mean", 0.0)) / 2.0
        gyro_norm = float(gyro_norm)

        # Penalize keeping UWB awake when tag is stationary (ZUPT)
        r_zupt_waste = float(-w.w_zupt * zupt_ratio * (1.0 - imu_only_pct))
        # Penalize long IMU-only sleep during sharp turns (high gyro_z)
        r_turn_risk = float(-w.w_turn * min(gyro_norm, 1.5) * (imu_only_pct ** 2))
        r_context = float(r_zupt_waste + r_turn_risk)

        # 5. Soft-Plus / Quadratic Target Violation Barrier (when e_comp > 1.0)
        excess_err = max(0.0, e_comp - 1.0)
        r_violation = float(-w.w_violation * (excess_err + (excess_err ** 2)))

        # 6. Action Smoothness Penalty (v3 uses standard quadratic smoothness)
        r_smooth = self._compute_smoothness(stats, prev_period_s, prev_imu_pct)

        reward_total = float(r_perf + r_context + r_violation + r_smooth)

        breakdown = {
            "reward_total": reward_total,
            "reward_performance": r_perf,
            "reward_energy": r_energy,
            "reward_accuracy": r_accuracy,
            "reward_context": r_context,
            "reward_zupt_waste": r_zupt_waste,
            "reward_turn_risk": r_turn_risk,
            "reward_stagnation": 0.0,
            "reward_violation": r_violation,
            "reward_smoothness": r_smooth,
            "acc_gate": acc_gate,
            "normalized_energy_saved": eta_energy,
            "composite_error_norm": e_comp,
            "mean_error_m": mae,
            "rmse_error_m": rmse,
            "mean_power_mW": float(stats.mean_power_mW),
            "ref_uwb_imu_power_mW": float(getattr(stats, "ref_uwb_imu_power_mW", 0.0)),
            "ref_imu_only_power_mW": float(getattr(stats, "ref_imu_only_power_mW", 0.0)),
            "power_saved_percent": float(eta_energy * 100.0),
            "uwb_active_ratio": float(stats.uwb_active_ratio),
            "zupt_ratio": zupt_ratio,
            "gyro_z_abs_mean_norm": gyro_norm,
            "reward_type": "v3_gated_context",
        }
        return reward_total, breakdown

    # ─────────────────────────────────────────────────────────────────────────
    #  v2: Normalized Additive Balanced
    # ─────────────────────────────────────────────────────────────────────────
    def _compute_v2_normalized_additive(
        self,
        stats: MacroWindowStats,
        prev_period_s: Optional[float],
        prev_imu_pct: Optional[float],
    ) -> Tuple[float, Dict[str, float]]:
        w = self.weights
        e_ref = max(float(w.error_ref_m), 1e-4)
        mae = float(stats.mean_error_m)
        rmse = float(getattr(stats, "rmse_error_m", mae))
        if rmse < mae:
            rmse = mae

        e_mae_norm = mae / e_ref
        e_rmse_norm = rmse / e_ref
        w_sum = max(w.w_mae + w.w_rmse, 1e-6)
        c_mae = w.w_mae / w_sum
        c_rmse = w.w_rmse / w_sum
        e_comp = float(c_mae * e_mae_norm + c_rmse * e_rmse_norm)

        acc_score = max(0.0, 1.0 - e_comp)
        eta_energy = self._get_eta_energy(stats)
        r_energy = float(w.w_energy * eta_energy)
        r_accuracy = float(w.w_accuracy * acc_score)
        r_perf = float(r_energy + r_accuracy)

        excess = max(0.0, e_comp - 1.0)
        r_violation = float(-w.w_violation * (excess ** 2))
        r_smooth = self._compute_smoothness(stats, prev_period_s, prev_imu_pct)

        reward_total = float(r_perf + r_violation + r_smooth)

        breakdown = {
            "reward_total": reward_total,
            "reward_performance": r_perf,
            "reward_energy": r_energy,
            "reward_accuracy": r_accuracy,
            "reward_context": 0.0,
            "reward_zupt_waste": 0.0,
            "reward_turn_risk": 0.0,
            "reward_stagnation": 0.0,
            "reward_violation": r_violation,
            "reward_smoothness": r_smooth,
            "acc_gate": acc_score,
            "normalized_energy_saved": eta_energy,
            "composite_error_norm": e_comp,
            "mean_error_m": mae,
            "rmse_error_m": rmse,
            "mean_power_mW": float(stats.mean_power_mW),
            "ref_uwb_imu_power_mW": float(getattr(stats, "ref_uwb_imu_power_mW", 0.0)),
            "ref_imu_only_power_mW": float(getattr(stats, "ref_imu_only_power_mW", 0.0)),
            "power_saved_percent": float(eta_energy * 100.0),
            "uwb_active_ratio": float(stats.uwb_active_ratio),
            "zupt_ratio": float(getattr(stats, "zupt_ratio", 0.0)),
            "gyro_z_abs_mean_norm": float(getattr(stats, "gyro_z_abs_mean_norm", 0.0)),
            "reward_type": "v2_normalized_additive",
        }
        return reward_total, breakdown

    # ─────────────────────────────────────────────────────────────────────────
    #  v1: Linear Penalized Legacy
    # ─────────────────────────────────────────────────────────────────────────
    def _compute_v1_linear_legacy(
        self,
        stats: MacroWindowStats,
        prev_period_s: Optional[float],
        prev_imu_pct: Optional[float],
    ) -> Tuple[float, Dict[str, float]]:
        w = self.weights
        mae = float(stats.mean_error_m)
        e_ref = max(float(w.error_ref_m), 1e-4)

        ref_uwb_pwr = (
            float(stats.ref_uwb_imu_power_mW)
            if getattr(stats, "ref_uwb_imu_power_mW", 0.0) > 0.0
            else max(w.uwb_ref_power_mW, 1.0)
        )
        pwr_ratio = float(stats.mean_power_mW / ref_uwb_pwr)

        r_accuracy = float(-w.w_accuracy * mae)
        r_energy = float(-w.w_energy * pwr_ratio)
        r_perf = float(r_accuracy + r_energy)

        excess = max(0.0, mae - e_ref)
        r_violation = float(-w.w_violation * (excess ** 2))
        r_bonus = float(w.energy_saved_bonus if mae <= e_ref else 0.0)
        r_smooth = self._compute_smoothness(stats, prev_period_s, prev_imu_pct)

        reward_total = float(r_perf + r_violation + r_bonus + r_smooth)
        eta_energy = self._get_eta_energy(stats)

        breakdown = {
            "reward_total": reward_total,
            "reward_performance": r_perf,
            "reward_energy": r_energy,
            "reward_accuracy": r_accuracy,
            "reward_context": 0.0,
            "reward_zupt_waste": 0.0,
            "reward_turn_risk": 0.0,
            "reward_stagnation": 0.0,
            "reward_violation": r_violation,
            "reward_smoothness": r_smooth,
            "acc_gate": 1.0 if mae <= e_ref else 0.0,
            "normalized_energy_saved": eta_energy,
            "composite_error_norm": float(mae / e_ref),
            "mean_error_m": mae,
            "rmse_error_m": float(getattr(stats, "rmse_error_m", mae)),
            "mean_power_mW": float(stats.mean_power_mW),
            "ref_uwb_imu_power_mW": ref_uwb_pwr,
            "ref_imu_only_power_mW": float(getattr(stats, "ref_imu_only_power_mW", 0.0)),
            "power_saved_percent": float(eta_energy * 100.0),
            "uwb_active_ratio": float(stats.uwb_active_ratio),
            "zupt_ratio": float(getattr(stats, "zupt_ratio", 0.0)),
            "gyro_z_abs_mean_norm": float(getattr(stats, "gyro_z_abs_mean_norm", 0.0)),
            "reward_type": "v1_linear_legacy",
        }
        return reward_total, breakdown
