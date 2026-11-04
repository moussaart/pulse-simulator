"""
Feature Extraction & Macro-Window Aggregation for PULSE Duty-Cycle RL.

Aggregates ``K`` micro-steps of IMU measurements, energy consumption, and
localization precision/uncertainty into a normalized, scale-invariant feature
vector suitable for PPO, SAC, Double DQN, or custom neural architectures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import math
import numpy as np


@dataclass
class MacroWindowStats:
    """Aggregated telemetry over a macro-step of ``K`` micro-steps."""

    num_steps: int = 0
    total_duration_s: float = 0.0

    # IMU dynamics
    acc_norm_mean: float = 0.0
    acc_norm_std: float = 0.0
    gyro_z_abs_mean: float = 0.0
    gyro_z_abs_max: float = 0.0
    gyro_z_abs_mean_norm: float = 0.0
    heading_change_rad: float = 0.0
    zupt_ratio: float = 0.0
    latest_acc: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    latest_gyro: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    # Energy consumption & reference baselines (in micro-Joules / Joules)
    total_energy_uJ: float = 0.0
    cumulative_energy_J: float = 0.0
    uwb_active_ratio: float = 0.0
    ref_imu_only_cumulative_J: float = 0.0
    ref_uwb_imu_cumulative_J: float = 0.0
    window_energy_agent_uJ: float = 0.0
    window_energy_ref_uwb_uJ: float = 0.0
    window_energy_ref_imu_uJ: float = 0.0
    normalized_energy_saved: float = 0.0

    # Legacy compatibility fields
    mean_power_mW: float = 0.0
    ref_imu_only_power_mW: float = 0.0
    ref_uwb_imu_power_mW: float = 0.0

    # Precision & uncertainty
    mean_error_m: float = 0.0
    rmse_error_m: float = 0.0
    max_error_m: float = 0.0
    final_error_m: float = 0.0
    error_trend_m: float = 0.0
    pos_cov_trace: float = 0.0
    nlos_ratio: float = 0.0
    time_since_uwb_s: float = 0.0

    # Current schedule parameters
    duty_cycle_period_s: float = 6.0
    imu_only_percentage: float = 0.5
    uwb_window_open: bool = True
    mode: str = "fusion"


class ObservationExtractor:
    """
    Converts a sequence of ``K`` micro-step state dictionaries into:
      1. A structured :class:`MacroWindowStats` summary, and
      2. A 16-dimensional ``float32`` feature vector clipped to ``[-5.0, 5.0]``.

    Feature vector layout (16 dimensions):
      [0]  acc_norm_mean          : mean(||a||) - g_offset   (dynamic acceleration excess, m/s^2)
      [1]  acc_norm_std           : std(||a||)               (acceleration std / motion intensity, m/s^2)
      [2]  gyro_z_abs_mean        : mean(|wz|)               (mean yaw turning rate, rad/s)
      [3]  gyro_z_abs_max         : max(|wz|)                (peak yaw turning rate, rad/s)
      [4]  heading_change_norm    : |Δψ| / π                 (net heading rotation in window, [0, 1])
      [5]  zupt_ratio             : mean(I_ZUPT)             (fraction of ticks in ZUPT stillness, [0, 1])
      [6]  acc_xy_mag             : ||a_xy_last||            (latest horizontal acceleration, m/s^2)
      [7]  normalized_energy_saved: (E_max - E_agent) / (E_max - E_min) (normalized energy saved η_energy, [0, 1])
      [8]  uwb_active_ratio       : mean(I_UWB)              (fraction of ticks with UWB active, [0, 1])
      [9]  pos_cov_trace_log      : ln(1 + tr(P_pos))        (log EKF position covariance trace)
      [10] time_since_uwb_norm    : time_since_uwb / T_max   (elapsed time since last UWB update)
      [11] nlos_ratio             : N_NLOS / N_anchors       (fraction of anchors in NLOS, [0, 1])
      [12] mean_error_m           : mean(e_t)                (mean localization error in m; 0 if blinded)
      [13] error_trend_m          : e_K - e_1                (error change across window in m; 0 if blinded)
      [14] period_norm            : (T_period - T_min) / (T_max - T_min) (normalized cycle period, [0, 1])
      [15] imu_only_pct           : ρ_imu                    (IMU-only dead-reckoning ratio, [0, 1])
    """

    OBSERVATION_DIM: int = 16

    def __init__(
        self,
        period_min: float = 0.5,
        period_max: float = 12.0,
        uwb_ref_power_mW: float = 25.0,
        include_gt_error: bool = True,
        default_dt: float = 0.005,
    ) -> None:
        self.period_min = float(period_min)
        self.period_max = max(float(period_max), self.period_min + 1e-3)
        self.uwb_ref_power_mW = max(float(uwb_ref_power_mW), 1.0)
        self.include_gt_error = bool(include_gt_error)
        self.default_dt = float(default_dt)

    def summarize_window(
        self,
        step_states: List[Dict[str, Any]],
        current_period: float = 6.0,
        current_imu_pct: float = 0.5,
    ) -> MacroWindowStats:
        """Aggregate a non-empty list of micro-step state dictionaries."""
        if not step_states:
            return MacroWindowStats(
                duty_cycle_period_s=float(current_period),
                imu_only_percentage=float(current_imu_pct),
            )

        n = len(step_states)
        acc_norms: List[float] = []
        gyro_z_abs: List[float] = []
        zupt_flags: List[float] = []
        yaws: List[float] = []
        powers_mW: List[float] = []
        energies_uJ: List[float] = []
        ref_imu_powers: List[float] = []
        ref_uwb_powers: List[float] = []
        uwb_open_flags: List[float] = []
        errors: List[float] = []
        nlos_ratios: List[float] = []

        for st in step_states:
            imu = st.get("imu_data") or {}
            acc = imu.get("acceleration") or [0.0, 0.0, 0.0]
            gyro = imu.get("angular_velocity") or [0.0, 0.0, 0.0]
            ax = float(acc[0]) if len(acc) > 0 else 0.0
            ay = float(acc[1]) if len(acc) > 1 else 0.0
            az = float(acc[2]) if len(acc) > 2 else 0.0
            gz = float(gyro[2]) if len(gyro) > 2 else 0.0

            acc_norms.append(math.sqrt(ax * ax + ay * ay + az * az))
            gyro_z_abs.append(abs(gz))

            dc = st.get("duty_cycle") or {}
            f_extra = st.get("filter_extra") or {}
            zupt = imu.get("zupt_triggered", f_extra.get("zupt_triggered", False))
            zupt_flags.append(1.0 if zupt else 0.0)

            yaw_val = imu.get("yaw", f_extra.get("yaw", None))
            if yaw_val is not None:
                yaws.append(float(yaw_val))

            energy = st.get("energy") or {}
            p_mw = float(energy.get("total_power_mW") or 0.0)
            e_uj = float(energy.get("step_energy_uJ") or 0.0)
            powers_mW.append(p_mw)
            energies_uJ.append(e_uj)
            if energy.get("ref_imu_only_power_mW") is not None:
                ref_imu_powers.append(float(energy["ref_imu_only_power_mW"]))
            if energy.get("ref_uwb_imu_power_mW") is not None:
                ref_uwb_powers.append(float(energy["ref_uwb_imu_power_mW"]))

            uwb_open = energy.get(
                "uwb_window_open",
                dc.get("uwb_window_open", f_extra.get("uwb_window_open", True)),
            )
            uwb_open_flags.append(1.0 if uwb_open else 0.0)

            prec = st.get("precision") or {}
            err_val = st.get("localization_error", prec.get("localization_error", 0.0))
            if err_val is not None and math.isfinite(float(err_val)):
                errors.append(float(err_val))

            nlos_info = st.get("nlos_info") or {}
            is_los = nlos_info.get("is_los") or []
            if is_los:
                nlos_ratios.append(
                    sum(1.0 for flag in is_los if not bool(flag)) / float(len(is_los))
                )
            else:
                los_dict = st.get("los") or {}
                if isinstance(los_dict, dict) and los_dict:
                    nlos_ratios.append(
                        sum(1.0 for flag in los_dict.values() if not bool(flag))
                        / float(len(los_dict))
                    )

        last = step_states[-1]
        last_imu = last.get("imu_data") or {}
        last_dc = last.get("duty_cycle") or {}
        last_extra = last.get("filter_extra") or {}
        last_prec = last.get("precision") or {}
        last_energy = last.get("energy") or {}

        # Heading change over the K-step window
        if len(yaws) >= 2:
            raw_dyaw = yaws[-1] - yaws[0]
            # Wrap to [-pi, pi]
            heading_change = abs((raw_dyaw + math.pi) % (2.0 * math.pi) - math.pi)
        else:
            heading_change = float(np.mean(gyro_z_abs)) * n * self.default_dt

        pos_cov_trace = last_prec.get(
            "pos_cov_trace",
            last_dc.get("pos_cov_trace", last_extra.get("pos_cov_trace", 0.0)),
        )
        if pos_cov_trace is None or not math.isfinite(float(pos_cov_trace)):
            pos_cov_trace = 0.0

        time_since_uwb = last_dc.get(
            "time_since_uwb", last_extra.get("time_since_uwb", 0.0)
        )
        if time_since_uwb is None or not math.isfinite(float(time_since_uwb)):
            time_since_uwb = 0.0

        period_val = last_dc.get(
            "duty_cycle_period",
            last_extra.get("duty_cycle_period", current_period),
        )
        imu_pct_val = last_dc.get(
            "imu_only_percentage",
            last_extra.get("imu_only_percentage", current_imu_pct),
        )
        mode_val = str(
            last_dc.get("mode", last_extra.get("mode", "fusion")) or "fusion"
        )
        uwb_open_last = bool(
            last_energy.get(
                "uwb_window_open",
                last_dc.get("uwb_window_open", last_extra.get("uwb_window_open", True)),
            )
        )

        cum_j = last_energy.get("cumulative_energy_J")
        if cum_j is None:
            cum_j = float(last_energy.get("cumulative_energy_uJ") or 0.0) / 1e6

        ref_imu_cum_j = last_energy.get("ref_imu_only_cumulative_J")
        if ref_imu_cum_j is None:
            ref_imu_cum_j = float(last_energy.get("ref_imu_only_cumulative_uJ") or 0.0) / 1e6

        ref_uwb_cum_j = last_energy.get("ref_uwb_imu_cumulative_J")
        if ref_uwb_cum_j is None:
            ref_uwb_cum_j = float(last_energy.get("ref_uwb_imu_cumulative_uJ") or 0.0) / 1e6

        mean_err = float(np.mean(errors)) if errors else 0.0
        rmse_err = float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0
        max_err = float(np.max(errors)) if errors else 0.0
        final_err = float(errors[-1]) if errors else 0.0
        err_trend = float(errors[-1] - errors[0]) if len(errors) >= 2 else 0.0

        w_energy_agent = float(np.sum(energies_uJ)) if energies_uJ else 0.0
        w_energy_ref_uwb = (
            float(np.sum([p * self.default_dt * 1000.0 for p in ref_uwb_powers]))
            if ref_uwb_powers
            else w_energy_agent
        )
        w_energy_ref_imu = (
            float(np.sum([p * self.default_dt * 1000.0 for p in ref_imu_powers]))
            if ref_imu_powers
            else 0.0
        )
        energy_span = max(w_energy_ref_uwb - w_energy_ref_imu, 1e-6)
        norm_energy_saved = float(
            np.clip((w_energy_ref_uwb - w_energy_agent) / energy_span, 0.0, 1.0)
        )

        return MacroWindowStats(
            num_steps=n,
            total_duration_s=n * self.default_dt,
            acc_norm_mean=float(np.mean(acc_norms)),
            acc_norm_std=float(np.std(acc_norms)),
            gyro_z_abs_mean=float(np.mean(gyro_z_abs)) if gyro_z_abs else 0.0,
            gyro_z_abs_max=float(np.max(gyro_z_abs)) if gyro_z_abs else 0.0,
            gyro_z_abs_mean_norm=float(np.mean(gyro_z_abs)) if gyro_z_abs else 0.0,
            heading_change_rad=float(heading_change),
            zupt_ratio=float(np.mean(zupt_flags)),
            latest_acc=[float(x) for x in (last_imu.get("acceleration") or [0.0, 0.0, 0.0])[:3]],
            latest_gyro=[float(x) for x in (last_imu.get("angular_velocity") or [0.0, 0.0, 0.0])[:3]],
            mean_power_mW=float(np.mean(powers_mW)),
            total_energy_uJ=float(np.sum(energies_uJ)),
            cumulative_energy_J=float(cum_j),
            uwb_active_ratio=float(np.mean(uwb_open_flags)),
            ref_imu_only_power_mW=float(np.mean(ref_imu_powers)) if ref_imu_powers else 0.0,
            ref_uwb_imu_power_mW=float(np.mean(ref_uwb_powers)) if ref_uwb_powers else 0.0,
            ref_imu_only_cumulative_J=float(ref_imu_cum_j),
            ref_uwb_imu_cumulative_J=float(ref_uwb_cum_j),
            window_energy_agent_uJ=w_energy_agent,
            window_energy_ref_uwb_uJ=w_energy_ref_uwb,
            window_energy_ref_imu_uJ=w_energy_ref_imu,
            normalized_energy_saved=norm_energy_saved,
            mean_error_m=mean_err,
            rmse_error_m=rmse_err,
            max_error_m=max_err,
            final_error_m=final_err,
            error_trend_m=err_trend,
            pos_cov_trace=float(pos_cov_trace),
            nlos_ratio=float(np.mean(nlos_ratios)) if nlos_ratios else 0.0,
            time_since_uwb_s=float(time_since_uwb),
            duty_cycle_period_s=float(period_val if period_val is not None else current_period),
            imu_only_percentage=float(imu_pct_val if imu_pct_val is not None else current_imu_pct),
            uwb_window_open=uwb_open_last,
            mode=mode_val,
        )

    def to_feature_vector(self, stats: MacroWindowStats) -> np.ndarray:
        """Convert :class:`MacroWindowStats` into a 16-D ``float32`` vector."""
        # If acc_norm_mean includes 3D gravity (~9.81 m/s^2), subtract g_offset
        g_offset = 9.81 if stats.acc_norm_mean > 5.0 else 0.0
        acc_excess = stats.acc_norm_mean - g_offset
        acc_std = stats.acc_norm_std
        gyro_mean = stats.gyro_z_abs_mean
        gyro_max = stats.gyro_z_abs_max
        heading_norm = stats.heading_change_rad / math.pi

        ax = stats.latest_acc[0] if len(stats.latest_acc) > 0 else 0.0
        ay = stats.latest_acc[1] if len(stats.latest_acc) > 1 else 0.0
        acc_xy_mag = math.hypot(ax, ay)

        eta_energy = float(np.clip(stats.normalized_energy_saved, 0.0, 1.0))
        cov_log = math.log1p(max(0.0, stats.pos_cov_trace))
        t_uwb_norm = stats.time_since_uwb_s / max(self.period_max, 1.0)

        if self.include_gt_error:
            err_m = stats.mean_error_m
            trend_m = stats.error_trend_m
        else:
            err_m = 0.0
            trend_m = 0.0

        period_norm = (stats.duty_cycle_period_s - self.period_min) / (
            self.period_max - self.period_min
        )

        vec = np.array(
            [
                acc_excess,
                acc_std,
                gyro_mean,
                gyro_max,
                heading_norm,
                stats.zupt_ratio,
                acc_xy_mag,
                eta_energy,
                stats.uwb_active_ratio,
                cov_log,
                t_uwb_norm,
                stats.nlos_ratio,
                err_m,
                trend_m,
                period_norm,
                stats.imu_only_percentage,
            ],
            dtype=np.float32,
        )
        return np.clip(np.nan_to_num(vec, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    def extract(
        self,
        step_states: List[Dict[str, Any]],
        current_period: float = 6.0,
        current_imu_pct: float = 0.5,
    ) -> tuple[np.ndarray, MacroWindowStats]:
        """Convenience method returning ``(feature_vector, window_stats)``."""
        stats = self.summarize_window(step_states, current_period, current_imu_pct)
        return self.to_feature_vector(stats), stats
