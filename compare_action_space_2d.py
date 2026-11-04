#!/usr/bin/env python3
"""
compare_action_space_2d.py
==========================
Multi-Model 2D Action Space Behavior & Policy Comparison Diagnostic
for the PULSE Indoor Localization RL Framework.

Analyzes the 2D action plane (Duty Cycle Period T_cycle vs. IMU-Only Percentage rho_imu)
across all 5 reinforcement learning agents:
  1. DoubleDQN        (Discrete grid Q-learning)
  2. PPO_continuous   (Proximal Policy Optimization, continuous Gaussian policy)
  3. SAC              (Soft Actor-Critic, maximum-entropy continuous policy)
  4. PPO_discrete     (Proximal Policy Optimization, discrete categorical policy)
  5. RecurrentGRU     (Recurrent PPO with GRU hidden state / temporal memory)

Features:
- High-frequency macro telemetry analysis (>20,000 steps per model).
- 2D Action Space Density Heatmaps, Trajectories, and Centroids.
- Intra-Episode Dynamic Action Span (testing for static collapse vs. dynamic adaptation).
- Cross-Model Overlay in the 2D Action Plane with Pareto Sweet-Spot.
- Comparative Marginal Action Distributions.
- Dark scientific aesthetic (#09090B OLED / Zinc palette).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

# Preset mappings matching analyze_pulse_rl.py
PRESET_LOG_MAPPING: Dict[str, str] = {
    "DoubleDQN": "DoubleDQN_20261106_103623_macro.csv",
    "PPO_continuous": "PPO_20261106_102520_macro.csv",
    "SAC": "SAC_20261106_103307_macro.csv",
    "PPO_discrete": "PPO_20261106_102758_macro.csv",
    "RecurrentGRU": "RecurrentGRU_20261106_104921_macro.csv",
}

# Theme palette matching analyze_pulse_rl.py
THEME = {
    "bg_dark": "#09090B",
    "panel_bg": "#121215",
    "panel_border": "#27272A",
    "grid": "#202025",
    "text": "#FAFAFA",
    "text_muted": "#A1A1AA",
    "gold": "#FFD600",
}

MODEL_COLORS: Dict[str, str] = {
    "DoubleDQN": "#00F0FF",       # Electric Cyan
    "PPO_continuous": "#FF9B00",  # Glowing Amber
    "PPO_discrete": "#10B981",    # Emerald Green
    "RecurrentGRU": "#A855F7",    # Violet
    "SAC": "#FF4500",             # Coral Red
}

DEFAULT_LOGS_DIR = os.path.join("runs", "rl_checkpoints", "logs")


def load_model_macro_data(logs_dir: str = DEFAULT_LOGS_DIR) -> Dict[str, pd.DataFrame]:
    """
    Loads macro telemetry CSV files for all preset models.
    """
    datasets: Dict[str, pd.DataFrame] = {}
    for model_name, filename in PRESET_LOG_MAPPING.items():
        fpath = os.path.join(logs_dir, filename)
        if not os.path.isfile(fpath):
            print(f"[Warning] Telemetry file not found for {model_name}: {fpath}")
            continue

        print(f"[DataLoader] Reading {model_name} from: {filename}")
        df = pd.read_csv(fpath)

        # Ensure required columns exist
        if "duty_cycle_period" not in df.columns or "imu_only_percentage" not in df.columns:
            print(f"[Warning] Skipping {model_name}: missing action columns.")
            continue

        # Standardize scaling
        df["imu_pct_scaled"] = df["imu_only_percentage"] * 100.0  # [0, 100]%
        df["period_s"] = df["duty_cycle_period"]

        # Tag training progress (0.0 to 1.0)
        max_ep = df["episode"].max()
        df["progress"] = (df["episode"] - df["episode"].min()) / max(1, max_ep - df["episode"].min())

        datasets[model_name] = df

    return datasets


def compute_behavior_statistics(df: pd.DataFrame) -> Dict[str, float]:
    """
    Computes key behavioral statistics describing a model's policy operating profile.
    """
    N_total = len(df)
    n_episodes = df["episode"].nunique()

    # Converged phase (final 40% of episodes)
    ep_min = df["episode"].min()
    ep_max = df["episode"].max()
    p3_thresh = ep_min + 0.60 * (ep_max - ep_min)
    p3_df = df[df["episode"] >= p3_thresh]
    if len(p3_df) == 0:
        p3_df = df

    # Intra-episode action spans
    grouped = df.groupby("episode")
    ep_imu_spans = grouped["imu_pct_scaled"].agg(lambda s: s.max() - s.min())
    ep_period_spans = grouped["period_s"].agg(lambda s: s.max() - s.min())
    ep_imu_stds = grouped["imu_pct_scaled"].std().fillna(0.0)
    ep_period_stds = grouped["period_s"].std().fillna(0.0)

    # Policy collapsed check
    mean_imu_span = ep_imu_spans.mean()
    mean_period_span = ep_period_spans.mean()

    return {
        "n_steps": float(N_total),
        "n_episodes": float(n_episodes),
        "mean_period": float(df["period_s"].mean()),
        "std_period": float(df["period_s"].std()),
        "mean_imu_pct": float(df["imu_pct_scaled"].mean()),
        "std_imu_pct": float(df["imu_pct_scaled"].std()),
        "converged_period": float(p3_df["period_s"].mean()),
        "converged_period_std": float(p3_df["period_s"].std()),
        "converged_imu_pct": float(p3_df["imu_pct_scaled"].mean()),
        "converged_imu_pct_std": float(p3_df["imu_pct_scaled"].std()),
        "mean_intra_imu_span": float(mean_imu_span),
        "mean_intra_period_span": float(mean_period_span),
        "mean_intra_imu_std": float(ep_imu_stds.mean()),
        "mean_intra_period_std": float(ep_period_stds.mean()),
        "unique_periods": float(df["period_s"].nunique()),
        "unique_imu": float(df["imu_pct_scaled"].nunique()),
        "is_discrete": float(1.0 if df["period_s"].nunique() <= 10 else 0.0),
    }


def plot_action_space_2d_dashboard(
    datasets: Dict[str, pd.DataFrame],
    save_path: str = "action_space_2d_all_models.png",
    show_plot: bool = False
) -> None:
    """
    Creates a 6-panel 3x2 comprehensive 2D Action Space dashboard:
    - Panels 1-5: Individual 2D Action Plane for each model with density, trajectory & confidence ellipses.
    - Panel 6: Master Comparative 2D Overlay with all models, policy centroids & Sweet Spot zone.
    """
    model_names = list(datasets.keys())
    if not model_names:
        print("[Error] No dataset available to plot.")
        return

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(18, 11), facecolor=THEME["bg_dark"])
    axes_flat = axes.flatten()

    # Panels 1 to 5: Individual Model Behavior
    for i, model_name in enumerate(model_names[:5]):
        ax = axes_flat[i]
        ax.set_facecolor(THEME["panel_bg"])
        df = datasets[model_name]
        stats = compute_behavior_statistics(df)
        base_color = MODEL_COLORS.get(model_name, THEME["gold"])

        # Subsample for smooth rendering if large
        step_sample = max(1, len(df) // 4000)
        df_sub = df.iloc[::step_sample]

        # Scatter plot colored by training progress (early: dark/faded, late: bright)
        scatter = ax.scatter(
            df_sub["period_s"],
            df_sub["imu_pct_scaled"],
            c=df_sub["progress"],
            cmap="plasma",
            alpha=0.35,
            s=12,
            edgecolors="none",
            zorder=2
        )

        # Converged centroid & confidence ellipse (1-sigma and 2-sigma)
        c_period = stats["converged_period"]
        c_imu = stats["converged_imu_pct"]
        s_period = max(0.1, stats["converged_period_std"])
        s_imu = max(0.5, stats["converged_imu_pct_std"])

        ellipse_1s = Ellipse(
            (c_period, c_imu),
            width=2 * s_period,
            height=2 * s_imu,
            edgecolor=base_color,
            facecolor=base_color,
            alpha=0.18,
            linewidth=1.5,
            linestyle="--",
            zorder=3
        )
        ellipse_2s = Ellipse(
            (c_period, c_imu),
            width=4 * s_period,
            height=4 * s_imu,
            edgecolor=base_color,
            facecolor="none",
            alpha=0.45,
            linewidth=1.2,
            linestyle=":",
            zorder=3
        )
        ax.add_patch(ellipse_1s)
        ax.add_patch(ellipse_2s)

        # Centroid marker
        ax.scatter(
            [c_period], [c_imu],
            marker="*", s=260,
            color=base_color,
            edgecolors="#FFFFFF",
            linewidth=1.2,
            label=f"Converged Policy ({c_period:.1f}s, {c_imu:.0f}%)",
            zorder=5
        )

        # Classification badge
        if stats["is_discrete"]:
            badge_text = f"DISCRETE GRID ({int(stats['unique_periods'])}x{int(stats['unique_imu'])})"
            badge_color = "#3B82F6"
        elif stats["mean_intra_imu_span"] > 15.0 and stats["mean_intra_period_span"] > 1.5:
            badge_text = "DYNAMIC ADAPTATION"
            badge_color = "#10B981"
        else:
            badge_text = "NARROW EXPLORATION"
            badge_color = "#F59E0B"

        ax.set_title(
            f"{i+1}. {model_name}  [{badge_text}]",
            fontsize=12,
            fontweight="bold",
            color=base_color,
            loc="left",
            pad=8
        )

        # Info Box inside panel
        info_lines = (
            f"Converged: T={c_period:.1f}s, rho={c_imu:.0f}%\n"
            f"Intra-Ep IMU Span: {stats['mean_intra_imu_span']:.1f}%\n"
            f"Intra-Ep Period Span: {stats['mean_intra_period_span']:.2f}s"
        )
        ax.text(
            0.04, 0.94,
            info_lines,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            color=THEME["text"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#18181B", edgecolor=THEME["panel_border"], alpha=0.88),
            zorder=6
        )

        ax.set_xlabel(r"Cycle Period $T_{\rm cycle}$ [s]", fontsize=10, color=THEME["text"])
        ax.set_ylabel(r"IMU-Only Percentage $\rho_{\rm imu}$ [%]", fontsize=10, color=THEME["text"])
        ax.set_xlim(0.0, 12.5)
        ax.set_ylim(-5.0, 105.0)
        ax.grid(True, linestyle="--", linewidth=0.7, color=THEME["grid"], alpha=0.7)
        ax.tick_params(colors=THEME["text_muted"], labelsize=9)
        ax.legend(loc="lower right", fontsize=8, facecolor="#18181B", edgecolor=THEME["panel_border"], labelcolor=THEME["text"])

        for spine in ax.spines.values():
            spine.set_color(THEME["panel_border"])

    # --------------------------------------------------------------------------
    # Panel 6: Master Comparative 2D Overlay
    # --------------------------------------------------------------------------
    ax_comp = axes_flat[5]
    ax_comp.set_facecolor(THEME["panel_bg"])
    ax_comp.set_title(
        "6. Cross-Model Comparative 2D Action Plane",
        fontsize=12,
        fontweight="bold",
        color=THEME["gold"],
        loc="left",
        pad=8
    )

    # Highlight nominal action space and energy-accuracy target zone
    rect_nominal = patches.Rectangle(
        (1.0, 0.0), 9.0, 90.0,
        linewidth=1.2, edgecolor="#3F3F46", facecolor="#1E1E24", alpha=0.35, linestyle="--",
        label="Nominal Action Space [1-10s, 0-90%]", zorder=1
    )
    ax_comp.add_patch(rect_nominal)

    # Pareto Optimal "Sweet Spot" Box (Balanced high IMU-only percentage & safe period)
    rect_sweet = patches.Rectangle(
        (3.0, 45.0), 5.0, 40.0,
        linewidth=1.4, edgecolor=THEME["gold"], facecolor="#FFD600", alpha=0.10, linestyle=":",
        label="Optimal Efficiency Zone (Balanced IMU-Only + Safe Period)", zorder=1
    )
    ax_comp.add_patch(rect_sweet)

    # Plot each model's converged footprint and centroid
    for model_name, df in datasets.items():
        color = MODEL_COLORS.get(model_name, THEME["gold"])
        stats = compute_behavior_statistics(df)
        c_period = stats["converged_period"]
        c_imu = stats["converged_imu_pct"]
        s_period = max(0.2, stats["converged_period_std"])
        s_imu = max(1.0, stats["converged_imu_pct_std"])

        # Shaded footprint ellipse
        footprint = Ellipse(
            (c_period, c_imu),
            width=2.5 * s_period,
            height=2.5 * s_imu,
            edgecolor=color,
            facecolor=color,
            alpha=0.20,
            linewidth=1.8,
            zorder=3
        )
        ax_comp.add_patch(footprint)

        # Star Centroid
        ax_comp.scatter(
            [c_period], [c_imu],
            marker="*", s=280,
            color=color,
            edgecolors="#FFFFFF",
            linewidth=1.2,
            label=f"{model_name} (T={c_period:.1f}s, rho={c_imu:.0f}%)",
            zorder=5
        )

        # Directional shift arrow from warmup (Phase 1) to converged (Phase 3)
        p1_df = df[df["episode"] <= df["episode"].min() + 0.20 * (df["episode"].max() - df["episode"].min())]
        if len(p1_df) > 0:
            p1_period = p1_df["period_s"].mean()
            p1_imu = p1_df["imu_pct_scaled"].mean()
            ax_comp.annotate(
                "",
                xy=(c_period, c_imu),
                xytext=(p1_period, p1_imu),
                arrowprops=dict(
                    arrowstyle="->",
                    color=color,
                    lw=1.5,
                    mutation_scale=12,
                    alpha=0.85
                ),
                zorder=4
            )
            ax_comp.scatter([p1_period], [p1_imu], marker="o", s=35, color=color, alpha=0.6, zorder=4)

    ax_comp.set_xlabel(r"Cycle Period $T_{\rm cycle}$ [s]", fontsize=10, color=THEME["text"])
    ax_comp.set_ylabel(r"IMU-Only Percentage $\rho_{\rm imu}$ [%]", fontsize=10, color=THEME["text"])
    ax_comp.set_xlim(0.0, 12.5)
    ax_comp.set_ylim(-5.0, 105.0)
    ax_comp.grid(True, linestyle="--", linewidth=0.7, color=THEME["grid"], alpha=0.7)
    ax_comp.tick_params(colors=THEME["text_muted"], labelsize=9)

    leg = ax_comp.legend(
        loc="upper right",
        fontsize=8.0,
        facecolor="#18181B",
        edgecolor=THEME["panel_border"],
        labelcolor=THEME["text"]
    )
    leg.get_frame().set_alpha(0.88)

    for spine in ax_comp.spines.values():
        spine.set_color(THEME["panel_border"])

    # Suptitle
    plt.suptitle(
        "PULSE RL Architecture Benchmark: 2D Action Space Behavior & Policy Comparison",
        fontsize=15,
        fontweight="heavy",
        color=THEME["text"],
        y=0.985
    )

    plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=300, facecolor=THEME["bg_dark"], edgecolor="none", bbox_inches="tight")
    print(f"[Plotter] Saved 2D Action Space Comparison Dashboard to: {save_path}")

    if show_plot:
        plt.show()
    plt.close(fig)


def plot_action_space_behavior_diagnostics(
    datasets: Dict[str, pd.DataFrame],
    save_path: str = "action_space_behavior_diagnostics.png",
    show_plot: bool = False
) -> None:
    """
    Generates a 4-panel diagnostic figure analyzing action distributions and dynamic adaptation:
    - Panel A: Marginal Distribution of Cycle Period T_cycle (KDE)
    - Panel B: Marginal Distribution of IMU-Only Percentage rho_imu (KDE)
    - Panel C: Intra-Episode Action Dynamic Span (Delta IMU % and Delta Period s)
    - Panel D: Action Exploration Entropy & Dynamic Adaptability Index
    """
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(14, 10), facecolor=THEME["bg_dark"])
    (ax1, ax2), (ax3, ax4) = axes

    model_names = list(datasets.keys())
    x_period = np.linspace(0.0, 12.0, 300)
    x_imu = np.linspace(0.0, 100.0, 300)

    # --------------------------------------------------------------------------
    # Panel A: Period Marginal KDE Distribution
    # --------------------------------------------------------------------------
    ax1.set_facecolor(THEME["panel_bg"])
    ax1.set_title("A. Marginal Density: Duty Cycle Period", fontsize=11, fontweight="bold", color=THEME["gold"], loc="left")
    ax1.set_xlabel("Cycle Period [s]", color=THEME["text"])
    ax1.set_ylabel("Probability Density", color=THEME["text"])
    ax1.grid(True, linestyle="--", linewidth=0.7, color=THEME["grid"], alpha=0.7)

    for name in model_names:
        df = datasets[name]
        color = MODEL_COLORS.get(name, THEME["gold"])
        data = df["period_s"].dropna().values
        if len(data) > 50:
            try:
                kde = gaussian_kde(data, bw_method=0.15)
                ax1.plot(x_period, kde(x_period), color=color, linewidth=2.2, label=name)
                ax1.fill_between(x_period, kde(x_period), alpha=0.10, color=color)
            except Exception:
                pass

    ax1.set_xlim(0, 12)
    ax1.tick_params(colors=THEME["text_muted"])
    ax1.legend(loc="upper right", fontsize=8.5, facecolor="#18181B", edgecolor=THEME["panel_border"], labelcolor=THEME["text"])

    # --------------------------------------------------------------------------
    # Panel B: IMU-Only Percentage Marginal KDE Distribution
    # --------------------------------------------------------------------------
    ax2.set_facecolor(THEME["panel_bg"])
    ax2.set_title("B. Marginal Density: IMU-Only Percentage", fontsize=11, fontweight="bold", color=THEME["gold"], loc="left")
    ax2.set_xlabel("IMU-Only Percentage [%]", color=THEME["text"])
    ax2.set_ylabel("Probability Density", color=THEME["text"])
    ax2.grid(True, linestyle="--", linewidth=0.7, color=THEME["grid"], alpha=0.7)

    for name in model_names:
        df = datasets[name]
        color = MODEL_COLORS.get(name, THEME["gold"])
        data = df["imu_pct_scaled"].dropna().values
        if len(data) > 50:
            try:
                kde = gaussian_kde(data, bw_method=0.15)
                ax2.plot(x_imu, kde(x_imu), color=color, linewidth=2.2, label=name)
                ax2.fill_between(x_imu, kde(x_imu), alpha=0.10, color=color)
            except Exception:
                pass

    ax2.set_xlim(-5, 105)
    ax2.tick_params(colors=THEME["text_muted"])
    ax2.legend(loc="upper left", fontsize=8.5, facecolor="#18181B", edgecolor=THEME["panel_border"], labelcolor=THEME["text"])

    # --------------------------------------------------------------------------
    # Panel C: Intra-Episode Action Dynamic Span (Bar Chart)
    # --------------------------------------------------------------------------
    ax3.set_facecolor(THEME["panel_bg"])
    ax3.set_title("C. Intra-Episode Dynamic Action Span (Exploration Breadth)", fontsize=11, fontweight="bold", color=THEME["gold"], loc="left")
    ax3.grid(True, axis="y", linestyle="--", linewidth=0.7, color=THEME["grid"], alpha=0.7)

    x_indices = np.arange(len(model_names))
    imu_spans = []
    period_spans = []
    bar_colors = [MODEL_COLORS.get(m, THEME["gold"]) for m in model_names]

    for name in model_names:
        stats = compute_behavior_statistics(datasets[name])
        imu_spans.append(stats["mean_intra_imu_span"])
        period_spans.append(stats["mean_intra_period_span"])

    width = 0.35
    rects1 = ax3.bar(x_indices - width/2, imu_spans, width, label=r"$\Delta$ IMU-Only Span [%]", color="#10B981", alpha=0.85)
    rects2 = ax3.bar(x_indices + width/2, [p * 10 for p in period_spans], width, label=r"$\Delta$ Period Span [s x10]", color="#FFD600", alpha=0.85)

    ax3.set_xticks(x_indices)
    ax3.set_xticklabels(model_names, fontweight="bold", fontsize=9, color=THEME["text"], rotation=15)
    ax3.set_ylabel("Intra-Episode Action Range", color=THEME["text"])
    ax3.tick_params(colors=THEME["text_muted"])
    ax3.legend(loc="upper right", fontsize=8.5, facecolor="#18181B", edgecolor=THEME["panel_border"], labelcolor=THEME["text"])

    for rect in rects1:
        h = rect.get_height()
        ax3.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=8, color="#10B981", fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        ax3.annotate(f"{h/10:.1f}s", xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=8, color="#FFD600", fontweight="bold")

    # --------------------------------------------------------------------------
    # Panel D: Model Behavior Summary Ranking Matrix
    # --------------------------------------------------------------------------
    ax4.set_facecolor(THEME["panel_bg"])
    ax4.set_title("D. Policy Adaptability vs. Operating Strategy", fontsize=11, fontweight="bold", color=THEME["gold"], loc="left")
    ax4.grid(True, linestyle="--", linewidth=0.7, color=THEME["grid"], alpha=0.7)

    for i, name in enumerate(model_names):
        stats = compute_behavior_statistics(datasets[name])
        color = MODEL_COLORS.get(name, THEME["gold"])
        x_val = stats["mean_intra_imu_span"]
        y_val = stats["converged_imu_pct"]

        ax4.scatter([x_val], [y_val], color=color, s=200, edgecolors="#FFFFFF", linewidth=1.2, zorder=4)
        ax4.annotate(
            f"{name}\n(T={stats['converged_period']:.1f}s)",
            xy=(x_val, y_val),
            xytext=(x_val + 1.2, y_val + (2 if i % 2 == 0 else -6)),
            fontsize=8.5,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#18181B", edgecolor=color, alpha=0.85),
            zorder=5
        )

    ax4.set_xlabel(r"Dynamic Adaptability ($\Delta$ Intra-Episode IMU Span [%])", color=THEME["text"])
    ax4.set_ylabel(r"Converged IMU-Only Percentage [%]", color=THEME["text"])
    ax4.set_xlim(0, max(imu_spans) * 1.25)
    ax4.set_ylim(20, 95)
    ax4.tick_params(colors=THEME["text_muted"])

    # Spines
    for ax in (ax1, ax2, ax3, ax4):
        for spine in ax.spines.values():
            spine.set_color(THEME["panel_border"])

    plt.suptitle(
        "PULSE RL Policy Behavior Diagnostic: Action Distribution & Dynamic Adaptability",
        fontsize=14,
        fontweight="heavy",
        color=THEME["text"],
        y=0.985
    )

    plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=300, facecolor=THEME["bg_dark"], edgecolor="none", bbox_inches="tight")
    print(f"[Plotter] Saved Action Space Diagnostics to: {save_path}")

    if show_plot:
        plt.show()
    plt.close(fig)


def print_action_behavior_report(datasets: Dict[str, pd.DataFrame]) -> None:
    """
    Prints a detailed comparative ASCII table highlighting the policy behavior of each model.
    """
    border = "=" * 115
    print("\n" + border)
    print("                     PULSE RL 2D ACTION SPACE POLICY BEHAVIOR & COMPARISON REPORT")
    print(border)

    fmt = "{:<16} | {:<10} | {:<16} | {:<14} | {:<14} | {:<18} | {:<12}"
    print(fmt.format(
        "Model Name", "Type", "Converged (T/rho)", "IMU Span Delta", "Per. Span Delta", "Behavior Profile", "Policy Status"
    ))
    print("-" * 115)

    for name, df in datasets.items():
        st = compute_behavior_statistics(df)
        m_type = "Discrete" if st["is_discrete"] else "Continuous"
        sched = f"{st['converged_period']:.1f}s / {st['converged_imu_pct']:.0f}%"
        imu_span = f"{st['mean_intra_imu_span']:.1f}%"
        p_span = f"{st['mean_intra_period_span']:.2f}s"

        if st["is_discrete"]:
            profile = "Fixed Grid Hopping"
            status = "Grid Dynamic"
        elif st["mean_intra_imu_span"] > 25.0 and st["mean_intra_period_span"] > 2.0:
            profile = "Broad Dynamic Range"
            status = "Dynamic"
        elif st["mean_intra_imu_span"] > 10.0:
            profile = "Targeted Adaptive"
            status = "Adaptive"
        else:
            profile = "Static Anchor"
            status = "Low Variance"

        print(fmt.format(name, m_type, sched, imu_span, p_span, profile, status))

    print(border + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Model 2D Action Space Behavior & Policy Comparison for PULSE RL."
    )
    parser.add_argument(
        "--logs-dir",
        default=DEFAULT_LOGS_DIR,
        help="Path to runs/rl_checkpoints/logs containing *_macro.csv files."
    )
    parser.add_argument(
        "--output-dashboard",
        default="action_space_2d_all_models.png",
        help="Output PNG path for the 6-panel 2D Action Space dashboard."
    )
    parser.add_argument(
        "--output-diagnostics",
        default="action_space_behavior_diagnostics.png",
        help="Output PNG path for the behavior & marginal distributions dashboard."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively."
    )

    args = parser.parse_args()

    # 1. Load data
    datasets = load_model_macro_data(logs_dir=args.logs_dir)
    if not datasets:
        print("[Error] No model macro files could be loaded. Terminating.")
        sys.exit(1)

    # 2. Print summary table
    print_action_behavior_report(datasets)

    # 3. Generate 6-panel 2D Action Space Dashboard
    plot_action_space_2d_dashboard(
        datasets,
        save_path=args.output_dashboard,
        show_plot=args.show
    )

    # 4. Generate Behavior Diagnostics Dashboard
    plot_action_space_behavior_diagnostics(
        datasets,
        save_path=args.output_diagnostics,
        show_plot=args.show
    )

    print("[Done] All 2D action space comparative plots generated successfully.")


if __name__ == "__main__":
    main()

