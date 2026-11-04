#!/usr/bin/env python3
"""
analyze_pulse_rl.py
===================
Multi-Angle Diagnostic Analysis of Reinforcement Learning Duty-Cycling Agent
(PULSE Indoor Localization Framework).

Academic & Publication-Ready Visual Edition:
- Informative and rich visualization with background scatter points (semi-transparent),
  clear model legends, numerical annotations on operating points/centroids, and shaded zones.
- Single-column standard IEEE/ACM format layout (3.5 in / 90 mm) + expansive standalone plots.
- Hardcoded RMSE tracking threshold strictly 0.20 m.
- Panel 1: Reward Convergence (Rolling Episode Reward + ±1σ Stability Band + raw scatter/curve).
- Panel 2: Tracking Error (MAE, RMSE, and Transient Drift Spike fill) with 0.20 m Threshold & Violation Zone.
- Panel 3: Power Saved Percentage (Rolling trajectory + raw episode scatter).
- Panel 4: Empirical Pareto Frontiers (Error vs. Power Saved) with:
  * Full semi-transparent scatter cloud of all training episodes.
  * Dashed Pareto frontier lines per model.
  * Highlighted optimal compromise points (star markers with callout annotations).
  * Shaded 0.20 m Sweet Spot Box (Err <= 0.20m, Power >= 40%).
- Panel 5: 2D Action Space Density Plot (Last 30 Episodes):
  * Multi-level contour density lines (`sns.kdeplot`).
  * Underlying scatter points of the converged steps.
  * Star centroid with coordinate callout (T_cycle, rho_imu).
- Panel 6: Converged Policy Benchmark Bar Chart:
  * Time-weighted UWB Free Airtime [%]: sum(T_cycle * rho_imu) / sum(T_cycle) * 100
  * Power Saved [%]
  * RMSE Error [cm]
  * Mean Reward
  with numerical value tags on each bar and clean category legends.
"""

from __future__ import annotations

import os
import sys
import glob
import argparse
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns


# ==============================================================================
# 0. Preset Models & Telemetry Mapping Definitions
# ==============================================================================
PRESET_MODELS: Dict[str, str] = {
    "DoubleDQN": "DoubleDQN_87_cont.pt",
    "PPO_continuous": "PPO_continous_126.pt",
    "SAC": "",
    "PPO_discrete": "PPO_discrat_100.pt",
    "RecurrentGRU": "RecurrentGRU_83.pt"
}

MODEL_ALIASES: Dict[str, str] = {
    "recurrentgru": "RecurrentGRU",
    "recrrentgru": "RecurrentGRU",
    "doubledqn": "DoubleDQN",
    "ppo_continuous": "PPO_continuous",
    "ppo_continous": "PPO_continuous",
    "ppo_discrete": "PPO_discrete",
    "ppo_discrate": "PPO_discrete",
    "sac": "SAC",
}

PRESET_LOG_MAPPING: Dict[str, str] = {
    "DoubleDQN": "DoubleDQN_20261106_103623_episodes.csv",
    "PPO_continuous": "PPO_20261106_102520_episodes.csv",
    "SAC": "SAC_20261106_103307_episodes.csv",
    "PPO_discrete": "PPO_20261106_102758_episodes.csv",
    "RecurrentGRU": "RecurrentGRU_20261106_104921_episodes.csv",
}

PRESET_MACRO_MAPPING: Dict[str, str] = {
    "DoubleDQN": "DoubleDQN_20261106_103623_macro.csv",
    "PPO_continuous": "PPO_20261106_102520_macro.csv",
    "SAC": "SAC_20261106_103307_macro.csv",
    "PPO_discrete": "PPO_20261106_102758_macro.csv",
    "RecurrentGRU": "RecurrentGRU_20261106_104921_macro.csv",
}

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "DoubleDQN": "Double DQN",
    "PPO_continuous": "PPO (Continuous)",
    "SAC": "SAC",
    "PPO_discrete": "PPO (Discrete)",
    "RecurrentGRU": "Recurrent PPO (GRU)",
}

# Colorblind-friendly academic palette (distinct, high-contrast)
ACADEMIC_COLORS: Dict[str, str] = {
    "DoubleDQN": "#0173B2",       # Colorblind blue
    "PPO_continuous": "#DE8F05",  # Colorblind amber / orange
    "SAC": "#D55E00",             # Colorblind brick red
    "PPO_discrete": "#029E73",    # Colorblind bluish green
    "RecurrentGRU": "#CC78BC",    # Colorblind purple
}

# Physical Action Limits
PERIOD_LIMITS = (0.0, 12.5)  # seconds
IMU_LIMITS = (-2.0, 102.0)   # percentage [0, 100]


# ==============================================================================
# 1. Academic Matplotlib & Seaborn Theme
# ==============================================================================
def apply_academic_style():
    """Configures Matplotlib and Seaborn for clear, highly readable figures."""
    sns.set_theme(style="ticks", palette="colorblind")
    mpl.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#222222",
        "axes.labelcolor": "#111111",
        "axes.linewidth": 1.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.8,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.85,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.color": "#111111",
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 7.2,
        "legend.framealpha": 0.95,
        "font.family": "sans-serif",
        "font.size": 8.5,
        "mathtext.fontset": "dejavusans",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


# ==============================================================================
# 2. Telemetry Loading & Preprocessing
# ==============================================================================
EXPECTED_COLUMNS = [
    "episode", "episode_reward", "cumulative_reward_total",
    "mean_error_m", "rmse_error_m", "mean_power_mW", "mean_power_saved_percent",
    "mean_period_s", "mean_imu_only_pct", "sim_time_total_s",
    "energy_agent_total_mJ", "energy_ref_uwb_total_mJ", "energy_ref_imu_total_mJ",
    "elapsed_s", "timestamp"
]


def resolve_model_telemetry(
    model_identifier: str,
    logs_dir: str = os.path.join("runs", "rl_checkpoints", "logs"),
    models_dir: str = os.path.join("runs", "rl_checkpoints", "saved_models")
) -> Tuple[str, str, Optional[str]]:
    """Resolves model name/alias/path to (canonical_name, episodes_csv_path, checkpoint_filename)."""
    if os.path.isfile(model_identifier) and model_identifier.endswith(".csv"):
        basename = os.path.basename(model_identifier)
        for preset_name, log_file in PRESET_LOG_MAPPING.items():
            if basename == log_file:
                return preset_name, model_identifier, PRESET_MODELS.get(preset_name)
        inferred_name = os.path.splitext(basename)[0].replace("_episodes", "").replace("_macro", "")
        return inferred_name, model_identifier, None

    norm_id = model_identifier.lower().strip()
    canonical_name = None
    if model_identifier in PRESET_MODELS:
        canonical_name = model_identifier
    elif norm_id in MODEL_ALIASES:
        canonical_name = MODEL_ALIASES[norm_id]
    else:
        for key, ckpt in PRESET_MODELS.items():
            if model_identifier == ckpt or norm_id == ckpt.lower():
                canonical_name = key
                break

    if canonical_name:
        log_csv = PRESET_LOG_MAPPING.get(canonical_name)
        ckpt_file = PRESET_MODELS.get(canonical_name)
        if log_csv:
            csv_path = os.path.join(logs_dir, log_csv)
            if os.path.isfile(csv_path):
                return canonical_name, csv_path, ckpt_file
            if os.path.isfile(log_csv):
                return canonical_name, log_csv, ckpt_file

    if os.path.isdir(logs_dir):
        all_logs = glob.glob(os.path.join(logs_dir, "*_episodes.csv"))
        for log_path in all_logs:
            log_base = os.path.basename(log_path).lower()
            if norm_id in log_base:
                inferred_name = canonical_name or os.path.basename(log_path).replace("_episodes.csv", "")
                return inferred_name, log_path, PRESET_MODELS.get(inferred_name)

    avail_presets = list(PRESET_MODELS.keys())
    avail_logs = [os.path.basename(f) for f in glob.glob(os.path.join(logs_dir, "*_episodes.csv"))] if os.path.isdir(logs_dir) else []
    raise FileNotFoundError(
        f"Could not resolve model telemetry for identifier: '{model_identifier}'\n"
        f"  Available PRESET_MODELS: {avail_presets}\n"
        f"  Available log files in '{logs_dir}': {avail_logs}"
    )


def resolve_macro_telemetry(canonical_name: str, logs_dir: str = os.path.join("runs", "rl_checkpoints", "logs")) -> Optional[str]:
    """Resolves the macro step telemetry CSV file corresponding to a model."""
    macro_name = PRESET_MACRO_MAPPING.get(canonical_name)
    if macro_name:
        path = os.path.join(logs_dir, macro_name)
        if os.path.isfile(path):
            return path
    candidate = os.path.join(logs_dir, f"{canonical_name}_macro.csv")
    if os.path.isfile(candidate):
        return candidate
    matches = glob.glob(os.path.join(logs_dir, f"*{canonical_name}*_macro.csv"))
    if matches:
        return matches[0]
    return None


def calculate_episode_free_airtime(macro_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the exact time-weighted UWB free airtime percentage per episode:
    episode_free_airtime_pct = ( sum(duty_cycle_period * imu_only_percentage) / sum(duty_cycle_period) ) * 100
    """
    def calc_ep(sub: pd.DataFrame) -> float:
        tot_cycle = sub["duty_cycle_period"].sum()
        if tot_cycle <= 1e-9:
            return 0.0
        return float((sub["duty_cycle_period"] * sub["imu_only_percentage"]).sum() / tot_cycle * 100.0)

    ep_series = macro_df.groupby("episode", as_index=False).apply(calc_ep, include_groups=False)
    ep_series.columns = ["episode", "free_airtime_pct"]
    return ep_series


def load_and_preprocess_telemetry(csv_path: str, logs_dir: Optional[str] = None) -> pd.DataFrame:
    """Loads telemetry CSV and computes rolling windows and derived metrics."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Telemetry CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected column(s): {missing}")

    df = df.sort_values("episode").reset_index(drop=True)
    N = len(df)

    W = max(3, N // 12) if N >= 3 else max(1, N)
    df["rolling_window"] = W

    df["reward_rolling_mean"] = df["episode_reward"].rolling(window=W, min_periods=1).mean()
    df["reward_rolling_std"] = df["episode_reward"].rolling(window=W, min_periods=1).std().fillna(0.0)

    df["imu_pct_scaled"] = df["mean_imu_only_pct"] * 100.0
    df["imu_pct_rolling"] = df["imu_pct_scaled"].rolling(window=W, min_periods=1).mean()
    df["period_rolling"] = df["mean_period_s"].rolling(window=W, min_periods=1).mean()

    df["mae_rolling"] = df["mean_error_m"].rolling(window=W, min_periods=1).mean()
    df["rmse_rolling"] = df["rmse_error_m"].rolling(window=W, min_periods=1).mean()
    df["spike_ratio"] = df["rmse_error_m"] / np.maximum(df["mean_error_m"], 1e-6)

    dE_agent = df["energy_agent_total_mJ"].diff()
    dE_uwb = df["energy_ref_uwb_total_mJ"].diff()
    dE_imu = df["energy_ref_imu_total_mJ"].diff()
    dE_agent.iloc[0] = df["energy_agent_total_mJ"].iloc[0]
    dE_uwb.iloc[0] = df["energy_ref_uwb_total_mJ"].iloc[0]
    dE_imu.iloc[0] = df["energy_ref_imu_total_mJ"].iloc[0]
    df["dE_agent_mJ"] = dE_agent
    df["dE_uwb_mJ"] = dE_uwb
    df["dE_imu_mJ"] = dE_imu

    denom = np.maximum(dE_uwb - dE_imu, 1e-6)
    df["eta_energy_pct"] = ((dE_uwb - dE_agent) / denom) * 100.0
    df["eta_rolling"] = df["eta_energy_pct"].rolling(window=W, min_periods=1).mean()
    df["power_saved_rolling"] = df["mean_power_saved_percent"].rolling(window=W, min_periods=1).mean()

    df["elapsed_cum_s"] = df["elapsed_s"].cumsum()
    df["throughput_speedup"] = df["sim_time_total_s"] / np.maximum(df["elapsed_cum_s"], 1e-6)

    macro_path = csv_path.replace("_episodes.csv", "_macro.csv")
    if not os.path.exists(macro_path) and logs_dir:
        base = os.path.basename(csv_path).replace("_episodes.csv", "_macro.csv")
        cand = os.path.join(logs_dir, base)
        if os.path.exists(cand):
            macro_path = cand

    if os.path.exists(macro_path):
        try:
            m_df = pd.read_csv(macro_path)
            if {"episode", "duty_cycle_period", "imu_only_percentage"}.issubset(m_df.columns):
                air_df = calculate_episode_free_airtime(m_df)
                df = df.merge(air_df, on="episode", how="left")
        except Exception:
            pass

    if "free_airtime_pct" not in df.columns:
        df["free_airtime_pct"] = df["imu_pct_scaled"]

    return df


# ==============================================================================
# 3. Empirical Pareto Frontier Computation
# ==============================================================================
def find_pareto_frontier(df: pd.DataFrame, target_error: float = 0.20) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Identifies empirical Pareto-optimal episodes (Maximize Power Saved, Minimize RMSE)."""
    if len(df) == 0:
        return df, None

    points = df[["mean_power_saved_percent", "rmse_error_m"]].values
    n_points = points.shape[0]

    is_dominated = np.zeros(n_points, dtype=bool)
    for i in range(n_points):
        for j in range(n_points):
            if i != j:
                if (points[j, 0] >= points[i, 0] and points[j, 1] <= points[i, 1]) and \
                   (points[j, 0] > points[i, 0] or points[j, 1] < points[i, 1]):
                    is_dominated[i] = True
                    break

    pareto_indices = np.where(~is_dominated)[0]
    pareto_df = df.iloc[pareto_indices].copy()

    max_power = df["mean_power_saved_percent"].max()
    min_rmse = df["rmse_error_m"].min()
    power_span = max(df["mean_power_saved_percent"].max() - df["mean_power_saved_percent"].min(), 1e-6)
    rmse_span = max(df["rmse_error_m"].max() - df["rmse_error_m"].min(), 1e-6)

    distances = []
    for idx, row in pareto_df.iterrows():
        p_norm = (max_power - row["mean_power_saved_percent"]) / power_span
        r_norm = (row["rmse_error_m"] - min_rmse) / rmse_span
        penalty = 3.0 if row["rmse_error_m"] > target_error else 0.0
        d = np.sqrt(p_norm**2 + r_norm**2) + penalty
        distances.append(d)

    best_idx = pareto_df.index[np.argmin(distances)] if len(distances) > 0 else None
    best_row = df.loc[best_idx] if best_idx is not None else None

    return pareto_df, best_row


# ==============================================================================
# 4. Single-Model Academic Plotting Panels
# ==============================================================================
def plot_panel_reward_convergence(df: pd.DataFrame, ax: plt.Axes, title_prefix: str = "(a) ") -> plt.Axes:
    """Panel 1: Reward Convergence (Rolling Episode Reward + Scatter Dots)."""
    episodes = df["episode"]
    W = int(df["rolling_window"].iloc[0])

    # Scatter of raw episode rewards for complete visual transparency
    ax.scatter(episodes, df["episode_reward"], color="#64748B", alpha=0.30, s=12, edgecolors="none", label="Raw Episode")
    ax.plot(episodes, df["reward_rolling_mean"], color="#0173B2", linewidth=1.6, label=f"Rolling Mean (W={W})")

    upper_band = df["reward_rolling_mean"] + df["reward_rolling_std"]
    lower_band = df["reward_rolling_mean"] - df["reward_rolling_std"]
    ax.fill_between(episodes, lower_band, upper_band, color="#0173B2", alpha=0.18, label="±1σ Stability Band")

    ax.axhline(0, color="#64748B", linestyle=":", linewidth=0.9, alpha=0.8, label="Zero Baseline")

    # Final converged value callout
    final_rew = df["reward_rolling_mean"].iloc[-1]
    ax.annotate(f"Final: {final_rew:.1f}", xy=(episodes.iloc[-1], final_rew),
                xytext=(-35, 8), textcoords="offset points",
                fontsize=7.2, fontweight="bold", color="#0173B2",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor="#0173B2", alpha=0.9))

    ax.set_ylabel("Reward")
    ax.set_title(f"{title_prefix}Reward Convergence", loc="left", fontweight="bold")
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, fontsize=6.5)
    return ax


def plot_panel_dual_error(df: pd.DataFrame, ax: plt.Axes, target_error: float = 0.20, title_prefix: str = "(b) ") -> plt.Axes:
    """Panel 2: Tracking Error (MAE, RMSE, Violation Zone)."""
    episodes = df["episode"]

    ax.plot(episodes, df["mean_error_m"], color="#029E73", linewidth=1.2, label="MAE (Mean Error)")
    ax.plot(episodes, df["rmse_error_m"], color="#0173B2", linewidth=1.4, label="RMSE (Root Mean Square)")
    ax.fill_between(episodes, df["mean_error_m"], df["rmse_error_m"], color="#0173B2", alpha=0.18, label="Transient Drift (RMSE-MAE)")

    ax.axhline(target_error, color="#D55E00", linestyle="--", linewidth=1.3, label=f"Target Spec ({target_error:.2f} m)")
    y_max = max(df["rmse_error_m"].max() * 1.1, target_error * 1.35)
    ax.axhspan(target_error, y_max, color="#D55E00", alpha=0.08, label=f"Violation Zone (> {target_error:.2f} m)")
    ax.set_ylim(0, y_max)

    final_rmse = df["rmse_rolling"].iloc[-1]
    ax.annotate(f"Final RMSE: {final_rmse:.3f} m", xy=(episodes.iloc[-1], final_rmse),
                xytext=(-55, 10), textcoords="offset points",
                fontsize=7.0, fontweight="bold", color="#0173B2",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor="#0173B2", alpha=0.9))

    ax.set_ylabel("Error [m]")
    ax.set_title(f"{title_prefix}Tracking Error & Target Spec", loc="left", fontweight="bold")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, fontsize=6.2)
    return ax


def plot_panel_power_saved(df: pd.DataFrame, ax: plt.Axes, title_prefix: str = "(c) ") -> plt.Axes:
    """Panel 3: Power Saved Percentage."""
    episodes = df["episode"]

    ax.scatter(episodes, df["mean_power_saved_percent"], color="#CC78BC", alpha=0.30, s=12, edgecolors="none", label="Raw Episode")
    ax.plot(episodes, df["power_saved_rolling"], color="#0173B2", linewidth=1.5, label="Rolling Mean")

    final_saved = df["power_saved_rolling"].iloc[-1]
    ax.annotate(f"Final: {final_saved:.1f}%", xy=(episodes.iloc[-1], final_saved),
                xytext=(-40, 8), textcoords="offset points",
                fontsize=7.2, fontweight="bold", color="#0173B2",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor="#0173B2", alpha=0.9))

    ax.set_ylabel("Power Saved [%]")
    ax.set_title(f"{title_prefix}Power Saved Trajectory", loc="left", fontweight="bold")
    ax.grid(True)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", frameon=True, fontsize=6.8)
    return ax


def plot_panel_pareto(
    df: pd.DataFrame,
    ax: plt.Axes,
    target_error: float = 0.20,
    sweet_spot_power: float = 40.0,
    title_prefix: str = "(d) "
) -> plt.Axes:
    """Panel 4: Pareto Frontier with Scatter Cloud, Sweet Spot Box, and Annotations."""
    p_min = max(0.0, df["mean_power_saved_percent"].min() - 5)
    p_max = min(100.0, df["mean_power_saved_percent"].max() + 8)
    r_max = max(df["rmse_error_m"].max() * 1.1, target_error * 1.35)

    sweet_w = max(0.0, p_max - sweet_spot_power)
    rect = patches.Rectangle(
        (sweet_spot_power, 0), sweet_w, target_error,
        linewidth=1.2, edgecolor="#029E73", facecolor="#E6F4EA", alpha=0.45,
        linestyle="--", label=f"Sweet Spot (≤{target_error:.2f}m, ≥{sweet_spot_power:.0f}%)"
    )
    ax.add_patch(rect)

    # Full training episode scatter cloud
    scatter = ax.scatter(
        df["mean_power_saved_percent"], df["rmse_error_m"],
        c=df["episode"], cmap="viridis", s=22, alpha=0.75, edgecolors="#333333", linewidth=0.3,
        zorder=3, label="Training Episodes"
    )

    pareto_df, best_pareto = find_pareto_frontier(df, target_error=target_error)
    if len(pareto_df) > 1:
        p_sorted = pareto_df.sort_values("mean_power_saved_percent")
        ax.plot(p_sorted["mean_power_saved_percent"], p_sorted["rmse_error_m"],
                color="#0173B2", linestyle="--", linewidth=1.5, label="Empirical Pareto Front", zorder=4)

    if best_pareto is not None:
        ax.scatter(
            [best_pareto["mean_power_saved_percent"]], [best_pareto["rmse_error_m"]],
            marker="*", s=170, facecolor="#DE8F05", edgecolor="#111111", linewidth=1.2,
            zorder=6, label=f"Best Compromise (Ep {int(best_pareto['episode'])})"
        )
        ax.annotate(
            f"Ep {int(best_pareto['episode'])}\n{best_pareto['mean_power_saved_percent']:.1f}%, {best_pareto['rmse_error_m']:.3f}m",
            xy=(best_pareto["mean_power_saved_percent"], best_pareto["rmse_error_m"]),
            xytext=(-45, 12), textcoords="offset points",
            arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9),
            fontsize=6.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF3C7", edgecolor="#DE8F05", alpha=0.95),
            zorder=7
        )

    ax.set_xlim(p_min, p_max)
    ax.set_ylim(0, r_max)
    ax.set_xlabel("Power Saved [%]")
    ax.set_ylabel("RMSE [m]")
    ax.set_title(f"{title_prefix}Pareto Frontier & Operating Sweet Spot", loc="left", fontweight="bold")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, fontsize=6.2)
    return ax


def plot_panel_action_space_kde_single(
    macro_df: pd.DataFrame,
    ax: plt.Axes,
    color: str = "#0173B2",
    last_n_episodes: int = 30,
    title_prefix: str = "(e) "
) -> plt.Axes:
    """Panel 5: 2D Action Space Density Plot with Underlying Scatter & Centroid Callout."""
    max_ep = macro_df["episode"].max()
    cutoff_ep = max(0, max_ep - last_n_episodes)
    converged = macro_df[macro_df["episode"] > cutoff_ep].copy()

    converged["rho_imu_pct"] = converged["imu_only_percentage"] * 100.0
    converged["t_cycle_s"] = converged["duty_cycle_period"]

    # Underlying scatter points for last 30 episodes
    ax.scatter(
        converged["t_cycle_s"], converged["rho_imu_pct"],
        color=color, alpha=0.15, s=14, edgecolors="none", zorder=2, label="Last 30 Ep Steps"
    )

    sns.kdeplot(
        data=converged,
        x="t_cycle_s",
        y="rho_imu_pct",
        color=color,
        fill=False,
        linewidths=1.3,
        levels=6,
        thresh=0.05,
        clip=((PERIOD_LIMITS[0], PERIOD_LIMITS[1]), (0.0, 100.0)),
        ax=ax,
        zorder=3
    )

    mean_t = converged["t_cycle_s"].mean()
    mean_rho = converged["rho_imu_pct"].mean()

    ax.scatter(
        [mean_t], [mean_rho],
        marker="*", s=180, facecolor=color, edgecolor="#111111",
        linewidth=1.2, zorder=5, label=f"Centroid: ({mean_t:.1f}s, {mean_rho:.0f}%)"
    )

    ax.annotate(
        f"Centroid\n({mean_t:.1f}s, {mean_rho:.0f}%)",
        xy=(mean_t, mean_rho),
        xytext=(10, 10), textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="#111111", lw=0.8),
        fontsize=6.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor=color, alpha=0.9),
        zorder=6
    )

    ax.set_xlim(PERIOD_LIMITS)
    ax.set_ylim(IMU_LIMITS)
    ax.set_xlabel(r"Cycle Period $T_{\mathrm{cycle}}$ [s]")
    ax.set_ylabel(r"IMU Ratio $\rho_{\mathrm{imu}}$ [%]")
    ax.set_title(f"{title_prefix}2D Action Space Density (Last 30 Episodes)", loc="left", fontweight="bold")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, fontsize=6.2)
    return ax


def plot_panel_single_model_benchmark_bars(
    df: pd.DataFrame,
    macro_df: Optional[pd.DataFrame],
    ax: plt.Axes,
    title_prefix: str = "(f) "
) -> plt.Axes:
    """Panel 6: Converged Performance Bar Chart for Single Model."""
    N = len(df)
    p3_idx = max(1, int(np.round(0.60 * N)))
    p3_ep = df.iloc[p3_idx:N] if N > p3_idx else df

    if macro_df is not None:
        air_df = calculate_episode_free_airtime(macro_df)
        p3_air = air_df[air_df["episode"] >= p3_ep["episode"].min()]
        mean_airtime = p3_air["free_airtime_pct"].mean() if len(p3_air) > 0 else p3_ep["imu_pct_scaled"].mean()
    else:
        mean_airtime = p3_ep["free_airtime_pct"].mean() if "free_airtime_pct" in p3_ep.columns else p3_ep["imu_pct_scaled"].mean()

    mean_pwr_saved = p3_ep["mean_power_saved_percent"].mean()
    mean_rmse_cm = p3_ep["rmse_error_m"].mean() * 100.0
    mean_reward = p3_ep["episode_reward"].mean()

    metrics = ["UWB Free\nAirtime [%]", "Power\nSaved [%]", "RMSE\n[cm]", "Reward\n(Mean)"]
    values = [mean_airtime, mean_pwr_saved, mean_rmse_cm, mean_reward]
    colors = ["#029E73", "#0173B2", "#DE8F05", "#CC78BC"]

    x = np.arange(len(metrics))
    bars = ax.bar(x, values, color=colors, width=0.52, edgecolor="#222222", linewidth=0.7, alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold")
    ax.set_ylabel("Metric Value")
    ax.set_title(f"{title_prefix}Converged Benchmark (Final 40% of Episodes)", loc="left", fontweight="bold")
    ax.grid(True, axis="y")

    for bar, val in zip(bars, values):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        offset = 2 if h >= 0 else -2
        ax.annotate(f"{val:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, offset), textcoords="offset points",
                    ha="center", va=va, fontsize=7.2, fontweight="bold", color="#111111")

    return ax


# ==============================================================================
# 5. Comparative Multi-Model Academic Plotting Panels
# ==============================================================================
def plot_comparison_panel1_rewards(datasets: Dict[str, pd.DataFrame], ax: plt.Axes, title_prefix: str = "(a) ") -> plt.Axes:
    """Panel 1: Reward Convergence across Models."""
    for model_name, df in datasets.items():
        color = ACADEMIC_COLORS.get(model_name, "#333333")
        label = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        ax.plot(df["episode"], df["reward_rolling_mean"], color=color, linewidth=1.5, label=label)
    ax.axhline(0, color="#64748B", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.set_ylabel("Rolling Reward")
    ax.set_title(f"{title_prefix}Reward Convergence Trajectories", loc="left", fontweight="bold")
    ax.grid(True)
    return ax


def plot_comparison_panel2_error(
    datasets: Dict[str, pd.DataFrame],
    ax: plt.Axes,
    target_error: float = 0.20,
    title_prefix: str = "(b) "
) -> plt.Axes:
    """Panel 2: Tracking Accuracy (RMSE) with 0.20 m Threshold."""
    max_rmse = 0.0
    for model_name, df in datasets.items():
        color = ACADEMIC_COLORS.get(model_name, "#333333")
        label = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        ax.plot(df["episode"], df["rmse_rolling"], color=color, linewidth=1.5, label=label)
        max_rmse = max(max_rmse, float(df["rmse_rolling"].max()))

    ax.axhline(target_error, color="#D55E00", linestyle="--", linewidth=1.3, label=f"Target Spec ({target_error:.2f} m)")
    y_max = max(max_rmse * 1.1, target_error * 1.35)
    ax.axhspan(target_error, y_max, color="#D55E00", alpha=0.08, label=f"Violation Zone (> {target_error:.2f} m)")
    ax.set_ylim(0, y_max)
    ax.set_ylabel("RMSE [m]")
    ax.set_title(f"{title_prefix}Tracking Error vs. Target Spec", loc="left", fontweight="bold")
    ax.grid(True)
    return ax


def plot_comparison_panel3_power(datasets: Dict[str, pd.DataFrame], ax: plt.Axes, title_prefix: str = "(c) ") -> plt.Axes:
    """Panel 3: Power Saved Percentage."""
    for model_name, df in datasets.items():
        color = ACADEMIC_COLORS.get(model_name, "#333333")
        label = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        ax.plot(df["episode"], df["power_saved_rolling"], color=color, linewidth=1.5, label=label)
    ax.set_ylabel("Power Saved [%]")
    ax.set_title(f"{title_prefix}Power Saved Trajectories", loc="left", fontweight="bold")
    ax.set_ylim(0, 100)
    ax.grid(True)
    return ax


def plot_comparison_panel4_pareto(
    datasets: Dict[str, pd.DataFrame],
    ax: plt.Axes,
    target_error: float = 0.20,
    sweet_spot_power: float = 40.0,
    title_prefix: str = "(d) ",
    include_legend: bool = True
) -> plt.Axes:
    """
    Panel 4: Empirical Pareto Frontiers with:
    - Full scatter clouds per model.
    - Shaded sweet spot box.
    - Frontier lines.
    - Prominent star markers with clear text labels and model legends.
    """
    all_pwr_max = max(df["mean_power_saved_percent"].max() for df in datasets.values())
    p_box_w = max(0.0, min(100.0, all_pwr_max + 8) - sweet_spot_power)
    rect = patches.Rectangle(
        (sweet_spot_power, 0), p_box_w, target_error,
        linewidth=1.2, edgecolor="#029E73", facecolor="#E6F4EA", alpha=0.45,
        linestyle="--", label=f"Sweet Spot Box (≤{target_error:.2f}m, ≥{sweet_spot_power:.0f}%)"
    )
    ax.add_patch(rect)

    for model_name, df in datasets.items():
        color = ACADEMIC_COLORS.get(model_name, "#333333")
        label_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        # Background scatter points for full context
        ax.scatter(df["mean_power_saved_percent"], df["rmse_error_m"],
                   color=color, alpha=0.22, s=18, edgecolors="none")

        pareto_df, best_row = find_pareto_frontier(df, target_error=target_error)
        if len(pareto_df) > 1:
            p_sorted = pareto_df.sort_values("mean_power_saved_percent")
            ax.plot(p_sorted["mean_power_saved_percent"], p_sorted["rmse_error_m"],
                    color=color, linestyle="--", linewidth=1.5, alpha=0.9,
                    label=f"{label_name} Front")
        if best_row is not None:
            ax.scatter([best_row["mean_power_saved_percent"]], [best_row["rmse_error_m"]],
                       color=color, marker="*", s=170, edgecolors="#111111", linewidth=1.2,
                       zorder=6, label=f"{label_name} Best")
            # Text annotation callout for each model's best Pareto point
            ax.annotate(
                f"{label_name}\n({best_row['mean_power_saved_percent']:.0f}%, {best_row['rmse_error_m']:.3f}m)",
                xy=(best_row["mean_power_saved_percent"], best_row["rmse_error_m"]),
                xytext=(8, -8 if best_row["rmse_error_m"] > 0.16 else 6),
                textcoords="offset points",
                fontsize=6.5, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor=color, alpha=0.9),
                zorder=7
            )

    ax.set_xlim(sweet_spot_power - 10, min(100.0, all_pwr_max + 8))
    ax.set_ylim(0, max(0.28, target_error * 1.35))
    ax.set_xlabel("Power Saved [%]")
    ax.set_ylabel("RMSE [m]")
    ax.set_title(f"{title_prefix}Multi-Model Empirical Pareto Frontiers", loc="left", fontweight="bold")
    ax.grid(True)
    if include_legend:
        ax.legend(loc="upper left", frameon=True, fontsize=6.5, ncol=2)
    return ax


def plot_comparison_panel5_action_kde(
    macro_datasets: Dict[str, pd.DataFrame],
    ax: plt.Axes,
    last_n_episodes: int = 30,
    title_prefix: str = "(e) ",
    include_legend: bool = True
) -> plt.Axes:
    """Panel 5: 2D Action Space Density Plot with Contours, Centroids, and Annotations."""
    for model_name, m_df in macro_datasets.items():
        color = ACADEMIC_COLORS.get(model_name, "#333333")
        label_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        max_ep = m_df["episode"].max()
        cutoff_ep = max(0, max_ep - last_n_episodes)
        converged = m_df[m_df["episode"] > cutoff_ep].copy()

        converged["rho_imu_pct"] = converged["imu_only_percentage"] * 100.0
        converged["t_cycle_s"] = converged["duty_cycle_period"]

        # Background scatter points for converged steps
        ax.scatter(converged["t_cycle_s"], converged["rho_imu_pct"],
                   color=color, alpha=0.10, s=12, edgecolors="none", zorder=2)

        if len(converged) > 10:
            sns.kdeplot(
                data=converged,
                x="t_cycle_s",
                y="rho_imu_pct",
                color=color,
                fill=False,
                linewidths=1.3,
                levels=4,
                thresh=0.08,
                clip=((PERIOD_LIMITS[0], PERIOD_LIMITS[1]), (0.0, 100.0)),
                ax=ax,
                zorder=3
            )

        mean_t = converged["t_cycle_s"].mean()
        mean_rho = converged["rho_imu_pct"].mean()
        ax.scatter([mean_t], [mean_rho], marker="*", s=170, facecolor=color,
                   edgecolor="#111111", linewidth=1.2, zorder=5, label=f"{label_name} Centroid")

        ax.annotate(
            f"{label_name}\n({mean_t:.1f}s, {mean_rho:.0f}%)",
            xy=(mean_t, mean_rho),
            xytext=(6, 6), textcoords="offset points",
            fontsize=6.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor=color, alpha=0.88),
            zorder=6
        )

    ax.set_xlim(PERIOD_LIMITS)
    ax.set_ylim(IMU_LIMITS)
    ax.set_xlabel(r"Cycle Period $T_{\mathrm{cycle}}$ [s]")
    ax.set_ylabel(r"IMU Ratio $\rho_{\mathrm{imu}}$ [%]")
    ax.set_title(f"{title_prefix}Converged Action Density (Last 30 Episodes)", loc="left", fontweight="bold")
    ax.grid(True)
    if include_legend:
        ax.legend(loc="upper right", frameon=True, fontsize=6.2, ncol=2)
    return ax


def plot_comparison_panel6_benchmark_bars(
    datasets: Dict[str, pd.DataFrame],
    macro_datasets: Dict[str, pd.DataFrame],
    ax: plt.Axes,
    title_prefix: str = "(f) "
) -> plt.Axes:
    """Panel 6: Converged Policy Benchmark Bar Chart with Exact Values."""
    model_labels = list(datasets.keys())
    m_airtime: List[float] = []
    m_pwr_saved: List[float] = []
    m_rmse_cm: List[float] = []
    m_reward: List[float] = []

    for m in model_labels:
        df = datasets[m]
        N = len(df)
        p3_idx = max(1, int(np.round(0.60 * N)))
        p3 = df.iloc[p3_idx:N] if N > p3_idx else df

        if m in macro_datasets:
            air_df = calculate_episode_free_airtime(macro_datasets[m])
            p3_air = air_df[air_df["episode"] >= p3["episode"].min()]
            mean_air = p3_air["free_airtime_pct"].mean() if len(p3_air) > 0 else p3["imu_pct_scaled"].mean()
        else:
            mean_air = p3["free_airtime_pct"].mean() if "free_airtime_pct" in p3.columns else p3["imu_pct_scaled"].mean()

        m_airtime.append(mean_air)
        m_pwr_saved.append(p3["mean_power_saved_percent"].mean())
        m_rmse_cm.append(p3["rmse_error_m"].mean() * 100.0)
        m_reward.append(p3["episode_reward"].mean())

    x = np.arange(len(model_labels))
    width = 0.20

    metric_colors = ["#029E73", "#0173B2", "#DE8F05", "#CC78BC"]

    bars1 = ax.bar(x - 1.5 * width, m_airtime, width, label="UWB Free Airtime [%]", color=metric_colors[0], edgecolor="#222222", linewidth=0.6, alpha=0.9)
    bars2 = ax.bar(x - 0.5 * width, m_pwr_saved, width, label="Power Saved [%]", color=metric_colors[1], edgecolor="#222222", linewidth=0.6, alpha=0.9)
    bars3 = ax.bar(x + 0.5 * width, m_rmse_cm, width, label="RMSE [cm]", color=metric_colors[2], edgecolor="#222222", linewidth=0.6, alpha=0.9)
    bars4 = ax.bar(x + 1.5 * width, m_reward, width, label="Reward (Mean)", color=metric_colors[3], edgecolor="#222222", linewidth=0.6, alpha=0.9)

    # Add numeric labels to each bar
    for b_list, fmt in [(bars1, "{:.0f}%"), (bars2, "{:.0f}%"), (bars3, "{:.1f}"), (bars4, "{:.0f}")]:
        for bar in b_list:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 1 if h >= 0 else -1
            ax.annotate(fmt.format(h), xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, offset), textcoords="offset points",
                        ha="center", va=va, fontsize=5.8, fontweight="bold", color="#111111")

    ax.set_xticks(x)
    display_names = [MODEL_DISPLAY_NAMES.get(m, m) for m in model_labels]
    ax.set_xticklabels(display_names, rotation=20, ha="right", fontsize=7.2, fontweight="bold")
    ax.set_ylabel("Metric Value")
    ax.set_title(f"{title_prefix}Converged Benchmark (Final 40% of Episodes)", loc="left", fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=True, fontsize=6.2, ncol=2)
    return ax


# ==============================================================================
# 6. Composite & Standalone Academic Figure Assembly
# ==============================================================================
def export_individual_model_plots(
    df: pd.DataFrame,
    macro_df: Optional[pd.DataFrame],
    output_dir: str,
    model_name: Optional[str] = None,
    target_error: float = 0.20,
    sweet_spot_power: float = 40.0,
):
    """
    Exports each of the 6 diagnostic panels independently as standalone academic figures (6x4.5 in).
    """
    os.makedirs(output_dir, exist_ok=True)
    apply_academic_style()

    # 1. Reward Convergence
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=300)
    plot_panel_reward_convergence(df, ax=ax, title_prefix="")
    ax.set_xlabel("Episode")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "01_reward_convergence.png"), dpi=300)
    plt.close(fig)

    # 2. Tracking Error
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=300)
    plot_panel_dual_error(df, ax=ax, target_error=target_error, title_prefix="")
    ax.set_xlabel("Episode")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "02_error_mae_rmse.png"), dpi=300)
    plt.close(fig)

    # 3. Power Saved
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=300)
    plot_panel_power_saved(df, ax=ax, title_prefix="")
    ax.set_xlabel("Episode")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "03_power_saved.png"), dpi=300)
    plt.close(fig)

    # 4. Pareto Frontier
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=300)
    plot_panel_pareto(df, ax=ax, target_error=target_error, sweet_spot_power=sweet_spot_power, title_prefix="")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "04_pareto_frontier.png"), dpi=300)
    plt.close(fig)

    # 5. 2D Action Space Density
    if macro_df is not None:
        fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=300)
        color = ACADEMIC_COLORS.get(model_name or "", "#0173B2")
        plot_panel_action_space_kde_single(macro_df, ax=ax, color=color, title_prefix="")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "05_action_space_2d_density.png"), dpi=300)
        plt.close(fig)

    # 6. Converged Benchmark Bars
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=300)
    plot_panel_single_model_benchmark_bars(df, macro_df=macro_df, ax=ax, title_prefix="")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "06_converged_benchmark_bars.png"), dpi=300)
    plt.close(fig)


def export_individual_comparison_plots(
    datasets: Dict[str, pd.DataFrame],
    macro_datasets: Dict[str, pd.DataFrame],
    output_dir: str,
    target_error: float = 0.20,
    sweet_spot_power: float = 40.0,
):
    """
    Exports each of the 6 cross-model comparison panels independently as standalone clear academic figures.
    """
    os.makedirs(output_dir, exist_ok=True)
    apply_academic_style()

    # 1. Rewards
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    plot_comparison_panel1_rewards(datasets, ax=ax, title_prefix="")
    ax.set_xlabel("Episode")
    ax.legend(frameon=True, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "01_comparative_rewards.png"), dpi=300)
    plt.close(fig)

    # 2. Tracking Error
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    plot_comparison_panel2_error(datasets, ax=ax, target_error=target_error, title_prefix="")
    ax.set_xlabel("Episode")
    ax.legend(frameon=True, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "02_comparative_rmse_tracking.png"), dpi=300)
    plt.close(fig)

    # 3. Power Saved
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    plot_comparison_panel3_power(datasets, ax=ax, title_prefix="")
    ax.set_xlabel("Episode")
    ax.legend(frameon=True, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "03_comparative_power_savings.png"), dpi=300)
    plt.close(fig)

    # 4. Pareto Frontiers with Full Labels and Detailed Legend
    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=300)
    plot_comparison_panel4_pareto(datasets, ax=ax, target_error=target_error, sweet_spot_power=sweet_spot_power, title_prefix="", include_legend=True)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "04_comparative_pareto_frontier.png"), dpi=300)
    plt.close(fig)

    # 5. Action Space 2D Density with Scatter and Centroids
    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=300)
    plot_comparison_panel5_action_kde(macro_datasets, ax=ax, last_n_episodes=30, title_prefix="", include_legend=True)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "05_comparative_action_space_2d.png"), dpi=300)
    plt.close(fig)

    # 6. Benchmark Bars
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    plot_comparison_panel6_benchmark_bars(datasets, macro_datasets=macro_datasets, ax=ax, title_prefix="")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "06_comparative_converged_benchmark_bars.png"), dpi=300)
    plt.close(fig)


def generate_single_column_dashboard(
    df: pd.DataFrame,
    macro_df: Optional[pd.DataFrame],
    model_name: Optional[str] = None,
    target_error: float = 0.20,
    sweet_spot_power: float = 40.0,
    output_path: str = "rl_academic_single_column_dashboard.png",
    show_plot: bool = False
):
    """
    Assembles a publication-ready single-column vertical 6-panel figure (width: 3.5 in / 90 mm).
    """
    apply_academic_style()

    fig, axes = plt.subplots(6, 1, figsize=(3.5, 12.5), dpi=300)

    plot_panel_reward_convergence(df, ax=axes[0], title_prefix="(a) ")
    plot_panel_dual_error(df, ax=axes[1], target_error=target_error, title_prefix="(b) ")
    plot_panel_power_saved(df, ax=axes[2], title_prefix="(c) ")
    plot_panel_pareto(df, ax=axes[3], target_error=target_error, sweet_spot_power=sweet_spot_power, title_prefix="(d) ")

    if macro_df is not None:
        plot_panel_action_space_kde_single(macro_df, ax=axes[4], color=ACADEMIC_COLORS.get(model_name or "", "#0173B2"), title_prefix="(e) ")
    else:
        axes[4].set_title("(e) 2D Action Space Density (N/A)", loc="left", fontweight="bold")

    plot_panel_single_model_benchmark_bars(df, macro_df=macro_df, ax=axes[5], title_prefix="(f) ")

    fig.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[+] Saved Academic Single-Column Figure: {output_path}")

    if show_plot:
        plt.show()

    plt.close(fig)


def generate_multi_model_single_column_dashboard(
    datasets: Dict[str, pd.DataFrame],
    macro_datasets: Dict[str, pd.DataFrame],
    target_error: float = 0.20,
    sweet_spot_power: float = 40.0,
    output_path: str = "rl_models_academic_comparison_single_col.png",
    show_plot: bool = False
):
    """
    Assembles the multi-model cross-comparison publication-ready single-column figure (3.5 in).
    """
    apply_academic_style()

    fig, axes = plt.subplots(6, 1, figsize=(3.5, 13.0), dpi=300)

    plot_comparison_panel1_rewards(datasets, ax=axes[0], title_prefix="(a) ")
    plot_comparison_panel2_error(datasets, ax=axes[1], target_error=target_error, title_prefix="(b) ")
    plot_comparison_panel3_power(datasets, ax=axes[2], title_prefix="(c) ")
    plot_comparison_panel4_pareto(datasets, ax=axes[3], target_error=target_error, sweet_spot_power=sweet_spot_power, title_prefix="(d) ", include_legend=False)
    plot_comparison_panel5_action_kde(macro_datasets, ax=axes[4], last_n_episodes=30, title_prefix="(e) ", include_legend=False)
    plot_comparison_panel6_benchmark_bars(datasets, macro_datasets=macro_datasets, ax=axes[5], title_prefix="(f) ")

    # Consolidated global legend for models above panel 1
    handles = []
    labels = []
    for m in datasets.keys():
        color = ACADEMIC_COLORS.get(m, "#333333")
        h = mpl.lines.Line2D([0], [0], color=color, lw=2.0, marker="*", markersize=8)
        handles.append(h)
        labels.append(MODEL_DISPLAY_NAMES.get(m, m))

    fig.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        ncol=3,
        fontsize=6.8,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.965])

    if output_path:
        out_abs = os.path.abspath(output_path)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        fig.savefig(out_abs, dpi=300, bbox_inches="tight")
        print(f"[+] Saved Academic Multi-Model Single-Column Figure: {out_abs}")

    if show_plot:
        plt.show()

    plt.close(fig)


# ==============================================================================
# 7. Automated ASCII Console Diagnostic Summary Report
# ==============================================================================
def print_console_diagnostic_report(
    df: pd.DataFrame,
    macro_df: Optional[pd.DataFrame] = None,
    model_name: Optional[str] = None,
    target_error: float = 0.20
):
    """Prints a clean ASCII table comparing learning metrics across training phases."""
    N = len(df)
    if N == 0:
        print("[!] Telemetry dataset is empty.")
        return

    idx_p1 = max(1, int(np.round(0.20 * N)))
    idx_p2 = max(idx_p1 + 1, int(np.round(0.60 * N)))
    idx_p2 = min(idx_p2, N)

    phases = [
        ("Phase 1: Warmup / Exploration", df.iloc[0:idx_p1]),
        ("Phase 2: Adaptation",           df.iloc[idx_p1:idx_p2] if idx_p2 > idx_p1 else df.iloc[0:0]),
        ("Phase 3: Converged Policy",     df.iloc[idx_p2:N] if N > idx_p2 else df.iloc[0:0])
    ]

    header_border = "=" * 128
    section_border = "-" * 128
    model_title = f" [{model_name}]" if model_name else ""

    print("\n" + header_border)
    print(f"        PULSE RL ACADEMIC DIAGNOSTIC REPORT: MULTI-PHASE CONVERGENCE{model_title}")
    print(header_border)
    print(f"Total Episodes Analyzed : {N}")
    print(f"Target Accuracy Spec    : RMSE <= {target_error:.2f} m (Updated Academic Target)")
    print(f"Simulation Horizon      : {df['sim_time_total_s'].iloc[-1]:,.1f} s (~{df['sim_time_total_s'].iloc[-1]/3600:.2f} sim hours)")
    print(section_border)

    col_fmt = "{:<29} | {:<10} | {:<16} | {:<8} | {:<8} | {:<9} | {:<11} | {:<8} | {:<8}"
    print(col_fmt.format(
        "Phase Name", "Episodes", "Reward (Mean+/-Std)", "MAE (m)", "RMSE (m)",
        "Compl.%", "Airtime %", "Pwr [mW]", "Saved %"
    ))
    print(section_border)

    for name, p_df in phases:
        if len(p_df) == 0:
            continue
        ep_range = f"{p_df['episode'].iloc[0]}-{p_df['episode'].iloc[-1]}"
        r_mean = p_df["episode_reward"].mean()
        r_std = p_df["episode_reward"].std()
        r_std_str = f"{r_std:4.1f}" if not np.isnan(r_std) else " 0.0"
        r_str = f"{r_mean:6.1f} +/- {r_std_str}"

        mae = p_df["mean_error_m"].mean()
        rmse = p_df["rmse_error_m"].mean()
        compliance = (p_df["rmse_error_m"] <= target_error).mean() * 100.0
        airtime = p_df["free_airtime_pct"].mean() if "free_airtime_pct" in p_df.columns else p_df["imu_pct_scaled"].mean()
        pwr = p_df["mean_power_mW"].mean()
        pwr_saved = p_df["mean_power_saved_percent"].mean()

        print(col_fmt.format(
            name, ep_range, r_str, f"{mae:.4f}", f"{rmse:.4f}",
            f"{compliance:5.1f}%", f"{airtime:5.1f}%", f"{pwr:5.1f}", f"{pwr_saved:5.1f}%"
        ))

    print(section_border)
    print("Legend:")
    print(f"  * Compl.%   = Episodes strictly satisfying target accuracy (RMSE <= {target_error:.2f} m).")
    print("  * Airtime % = Time-weighted fraction of RF channel unoccupied (UWB Free Airtime [%]).")
    print("  * Saved %   = Average power reduction relative to continuous UWB baseline.")
    print(header_border + "\n")


# ==============================================================================
# 8. Command-Line Interface Entrypoint
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="PULSE RL Academic Publication-Ready Figure Generator (IEEE/ACM Double-Column Format & Expanded Plots)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="all",
        help="Model to analyze: 'DoubleDQN', 'PPO_continuous', 'PPO_discrete', 'RecurrentGRU', 'SAC', 'all', or custom CSV"
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Analyze all preset models and build individual single-column figures plus the comparative figure"
    )
    parser.add_argument(
        "--csv", "-c",
        type=str,
        default=None,
        help="Path to specific episode-level metrics CSV file (overrides --model)"
    )
    parser.add_argument(
        "--logs-dir", "-l",
        type=str,
        default=os.path.join("runs", "rl_checkpoints", "logs"),
        help="Directory containing RL training telemetry logs"
    )
    parser.add_argument(
        "--output-dir", "-d",
        type=str,
        default=os.path.join("runs", "rl_checkpoints", "analysis"),
        help="Base directory to save output figures"
    )
    parser.add_argument(
        "--target-error", "-t",
        type=float,
        default=0.20,
        help="Target maximum localization error threshold [m] (updated to 0.20m)"
    )
    parser.add_argument(
        "--sweet-spot-power", "-s",
        type=float,
        default=40.0,
        help="Minimum power saved percentage threshold for the Sweet Spot Box [%]"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output image path or prefix for dashboard PNGs"
    )
    parser.add_argument(
        "--no-individual",
        action="store_true",
        help="Disable exporting individual standalone panel figures"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the interactive Matplotlib window"
    )

    args = parser.parse_args()
    run_all = args.all or (args.model.lower().strip() == "all" and args.csv is None)

    if args.csv is not None:
        print(f"[*] Loading telemetry from CSV: {args.csv}")
        canonical_name, csv_path, _ = resolve_model_telemetry(args.csv, logs_dir=args.logs_dir)
        df = load_and_preprocess_telemetry(csv_path, logs_dir=args.logs_dir)
        macro_path = resolve_macro_telemetry(canonical_name, logs_dir=args.logs_dir)
        macro_df = pd.read_csv(macro_path) if macro_path and os.path.exists(macro_path) else None

        model_dir = os.path.join(args.output_dir, canonical_name)
        if not args.no_individual:
            export_individual_model_plots(
                df=df,
                macro_df=macro_df,
                output_dir=model_dir,
                model_name=canonical_name,
                target_error=args.target_error,
                sweet_spot_power=args.sweet_spot_power
            )

        out_img = args.output or os.path.join(model_dir, f"{canonical_name}_single_column_publication.png")
        generate_single_column_dashboard(
            df=df,
            macro_df=macro_df,
            model_name=canonical_name,
            target_error=args.target_error,
            sweet_spot_power=args.sweet_spot_power,
            output_path=out_img,
            show_plot=args.show
        )
        print_console_diagnostic_report(df, macro_df=macro_df, model_name=canonical_name, target_error=args.target_error)

    elif run_all:
        print("\n" + "=" * 90)
        print("   EXECUTING ACADEMIC REFACTOR FOR ALL PRESET RL MODELS")
        print("   Presets: " + ", ".join(PRESET_MODELS.keys()))
        print("=" * 90)

        datasets: Dict[str, pd.DataFrame] = {}
        macro_datasets: Dict[str, pd.DataFrame] = {}

        for preset_name in PRESET_MODELS.keys():
            try:
                canonical_name, csv_path, _ = resolve_model_telemetry(preset_name, logs_dir=args.logs_dir)
                print(f"\n[*] Processing [{preset_name}] from {csv_path}...")
                df = load_and_preprocess_telemetry(csv_path, logs_dir=args.logs_dir)
                datasets[preset_name] = df

                macro_path = resolve_macro_telemetry(preset_name, logs_dir=args.logs_dir)
                if macro_path and os.path.exists(macro_path):
                    macro_df = pd.read_csv(macro_path)
                    macro_datasets[preset_name] = macro_df
                else:
                    macro_df = None

                model_dir = os.path.join(args.output_dir, preset_name)
                if not args.no_individual:
                    export_individual_model_plots(
                        df=df,
                        macro_df=macro_df,
                        output_dir=model_dir,
                        model_name=preset_name,
                        target_error=args.target_error,
                        sweet_spot_power=args.sweet_spot_power
                    )

                out_img = os.path.join(model_dir, f"{preset_name}_single_column_publication.png")
                generate_single_column_dashboard(
                    df=df,
                    macro_df=macro_df,
                    model_name=preset_name,
                    target_error=args.target_error,
                    sweet_spot_power=args.sweet_spot_power,
                    output_path=out_img,
                    show_plot=args.show
                )
                print_console_diagnostic_report(df, macro_df=macro_df, model_name=preset_name, target_error=args.target_error)
            except Exception as e:
                print(f"[!] Warning: Failed to process model {preset_name}: {e}", file=sys.stderr)

        if datasets:
            global_dir = os.path.join(args.output_dir, "global_comparison")
            if not args.no_individual:
                export_individual_comparison_plots(
                    datasets=datasets,
                    macro_datasets=macro_datasets,
                    output_dir=global_dir,
                    target_error=args.target_error,
                    sweet_spot_power=args.sweet_spot_power
                )

            comp_output = args.output or os.path.join(global_dir, "rl_models_comparison_single_column.png")
            generate_multi_model_single_column_dashboard(
                datasets=datasets,
                macro_datasets=macro_datasets,
                target_error=args.target_error,
                sweet_spot_power=args.sweet_spot_power,
                output_path=comp_output,
                show_plot=args.show
            )
            # Legacy root mirror
            try:
                import shutil
                shutil.copyfile(comp_output, "rl_models_comparison_dashboard.png")
                print(f"[+] Synced copy to: rl_models_comparison_dashboard.png")
            except Exception:
                pass

    else:
        canonical_name, csv_path, _ = resolve_model_telemetry(args.model, logs_dir=args.logs_dir)
        df = load_and_preprocess_telemetry(csv_path, logs_dir=args.logs_dir)
        macro_path = resolve_macro_telemetry(canonical_name, logs_dir=args.logs_dir)
        macro_df = pd.read_csv(macro_path) if macro_path and os.path.exists(macro_path) else None

        model_dir = os.path.join(args.output_dir, canonical_name)
        if not args.no_individual:
            export_individual_model_plots(
                df=df,
                macro_df=macro_df,
                output_dir=model_dir,
                model_name=canonical_name,
                target_error=args.target_error,
                sweet_spot_power=args.sweet_spot_power
            )

        out_img = args.output or os.path.join(model_dir, f"{canonical_name}_single_column_publication.png")
        generate_single_column_dashboard(
            df=df,
            macro_df=macro_df,
            model_name=canonical_name,
            target_error=args.target_error,
            sweet_spot_power=args.sweet_spot_power,
            output_path=out_img,
            show_plot=args.show
        )
        print_console_diagnostic_report(df, macro_df=macro_df, model_name=canonical_name, target_error=args.target_error)


if __name__ == "__main__":
    main()
