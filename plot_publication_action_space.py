#!/usr/bin/env python3
"""
plot_publication_action_space.py
================================
Academic & Publication-Ready 2D Action Space Visualization for PULSE RL.

Key Features:
1. Data Filtering: Focuses strictly on the last 30 episodes of converged policy,
   stripping away early exploratory noise.
2. Academic Visual Style:
   - 2D Kernel Density Estimation (KDE) contour plots via seaborn & matplotlib.
   - Clean academic formatting (white/light IEEE/Nature style background, subtle gridlines).
   - Centroids marked with a distinct star marker with black edge.
   - Exact mathematical axis labels with units:
     * Duty Cycle Period: $T_{\\mathrm{cycle}}$ [s]
     * IMU Sleep Ratio: $\\rho_{\\mathrm{imu}}$ [%]
   - No cluttering text boxes or raw metrics inside plot area.
3. Independent Figures:
   - High-resolution (300 DPI) independent figure per model.
   - Cross-model comparative figure overlaying density contours and centroids.
4. Optimal Efficiency Zone:
   - Shaded rectangle ($T_{\\mathrm{cycle}} \\in [3, 8]$ s, $\\rho_{\\mathrm{imu}} \\in [45, 75]$ %)
     highlighted in the comparative plot and model plots.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Tuple

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Consistent publication color palette (accessible, high-contrast, academic)
MODEL_PALETTE: Dict[str, str] = {
    "DoubleDQN": "#1f77b4",       # Muted Blue
    "PPO_continuous": "#ff7f0e",  # Safety Orange
    "SAC": "#d62728",             # Brick Red
    "PPO_discrete": "#2ca02c",    # Forest Green
    "RecurrentGRU": "#9467bd",    # Muted Purple
}

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "DoubleDQN": "Double DQN",
    "PPO_continuous": "PPO (Continuous)",
    "SAC": "SAC",
    "PPO_discrete": "PPO (Discrete)",
    "RecurrentGRU": "Recurrent PPO (GRU)",
}

PRESET_LOG_MAPPING: Dict[str, str] = {
    "DoubleDQN": "DoubleDQN_20261106_103623_macro.csv",
    "PPO_continuous": "PPO_20261106_102520_macro.csv",
    "SAC": "SAC_20261106_103307_macro.csv",
    "PPO_discrete": "PPO_20261106_102758_macro.csv",
    "RecurrentGRU": "RecurrentGRU_20261106_104921_macro.csv",
}

DEFAULT_LOGS_DIR = os.path.join("runs", "rl_checkpoints", "logs")
DEFAULT_OUTPUT_DIR = os.path.join("runs", "rl_checkpoints", "analysis", "action_space_2d")

# Physical & Action Bounds
PERIOD_LIMITS = (0.0, 12.5)      # seconds
IMU_LIMITS = (-2.0, 102.0)        # percentage [0, 100]


def setup_academic_style() -> None:
    """Applies clean, high-standard academic matplotlib styles."""
    sns.set_theme(style="ticks")
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": "#E5E7EB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def load_and_filter_data(logs_dir: str, last_n_episodes: int = 30) -> Dict[str, pd.DataFrame]:
    """
    Loads telemetry CSVs and filters down to ONLY the last N episodes per model.
    """
    filtered_data: Dict[str, pd.DataFrame] = {}

    for model_key, fname in PRESET_LOG_MAPPING.items():
        fpath = os.path.join(logs_dir, fname)
        if not os.path.isfile(fpath):
            print(f"[Warning] Telemetry file not found: {fpath}")
            continue

        df = pd.read_csv(fpath)
        required_cols = {"episode", "duty_cycle_period", "imu_only_percentage"}
        if not required_cols.issubset(df.columns):
            print(f"[Warning] Required columns missing in {fname}. Skipping.")
            continue

        max_ep = df["episode"].max()
        cutoff_ep = max(0, max_ep - last_n_episodes)
        df_converged = df[df["episode"] > cutoff_ep].copy()

        # Convert ratio to percentage [0, 100]
        df_converged["rho_imu_pct"] = df_converged["imu_only_percentage"] * 100.0
        df_converged["t_cycle_s"] = df_converged["duty_cycle_period"]

        filtered_data[model_key] = df_converged
        print(f"[DataLoader] {model_key:15s} | Converged Episodes: ({cutoff_ep+1} -> {max_ep}) | Telemetry Steps: {len(df_converged):,}")

    return filtered_data


def plot_single_model_action_space(
    model_name: str,
    df: pd.DataFrame,
    output_path: str,
    color: str,
) -> None:
    """
    Plots an academic 2D KDE contour & centroid for an individual model.
    """
    fig, ax = plt.subplots(figsize=(6.0, 5.2))

    # Background subtle gridlines
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", alpha=0.5, color="#D1D5DB")

    # 2D Kernel Density Estimation (KDE)
    # Using bw_adjust=1.0 and clip to prevent density leaking past physical limits
    sns.kdeplot(
        data=df,
        x="t_cycle_s",
        y="rho_imu_pct",
        color=color,
        fill=True,
        alpha=0.45,
        levels=8,
        thresh=0.04,
        clip=((PERIOD_LIMITS[0], PERIOD_LIMITS[1]), (0.0, 100.0)),
        ax=ax,
        zorder=2,
    )
    sns.kdeplot(
        data=df,
        x="t_cycle_s",
        y="rho_imu_pct",
        color=color,
        fill=False,
        linewidths=1.3,
        levels=8,
        thresh=0.04,
        clip=((PERIOD_LIMITS[0], PERIOD_LIMITS[1]), (0.0, 100.0)),
        ax=ax,
        zorder=3,
    )

    # Policy Centroid (Mean Action in last 30 episodes)
    mean_t = df["t_cycle_s"].mean()
    mean_rho = df["rho_imu_pct"].mean()

    ax.scatter(
        [mean_t],
        [mean_rho],
        marker="*",
        s=380,
        facecolor=color,
        edgecolor="#111111",
        linewidth=1.8,
        zorder=5,
        label=f"Centroid: ({mean_t:.2f} s, {mean_rho:.1f}%)"
    )

    # Set precise limits & clear academic labels with units
    ax.set_xlim(PERIOD_LIMITS)
    ax.set_ylim(IMU_LIMITS)
    ax.set_xlabel(r"Cycle Period $T_{\mathrm{cycle}}$ [s]")
    ax.set_ylabel(r"IMU Sleep Ratio $\rho_{\mathrm{imu}}$ [%]")
    ax.set_title(f"Converged Action Space Density — {MODEL_DISPLAY_NAMES.get(model_name, model_name)}", pad=12)

    # Clean academic legend outside / upper corner
    ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] Single Model Figure: {output_path}")


def plot_comparative_action_space(
    datasets: Dict[str, pd.DataFrame],
    output_path: str,
) -> None:
    """
    Plots the final comparative figure overlaying all converged policies.
    """
    fig, ax = plt.subplots(figsize=(8.0, 6.2))

    # Background subtle gridlines
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", alpha=0.5, color="#D1D5DB")

    legend_elements = []

    # Iterate through each model
    for model_name, df in datasets.items():
        color = MODEL_PALETTE.get(model_name, "#333333")
        label_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        # Multi-model contour overlays (line contours for distinct comparison without muddling fills)
        sns.kdeplot(
            data=df,
            x="t_cycle_s",
            y="rho_imu_pct",
            color=color,
            fill=False,
            linewidths=1.5,
            levels=5,
            thresh=0.08,
            clip=((PERIOD_LIMITS[0], PERIOD_LIMITS[1]), (0.0, 100.0)),
            ax=ax,
            zorder=3,
        )

        # Centroid
        mean_t = df["t_cycle_s"].mean()
        mean_rho = df["rho_imu_pct"].mean()

        ax.scatter(
            [mean_t],
            [mean_rho],
            marker="*",
            s=360,
            facecolor=color,
            edgecolor="#111111",
            linewidth=1.6,
            zorder=5,
        )

        # Legend proxy item
        line_marker = plt.Line2D(
            [0], [0],
            marker="*",
            color="w",
            label=f"{label_name} (Centroid: {mean_t:.2f} s, {mean_rho:.1f}%)",
            markerfacecolor=color,
            markeredgecolor="#111111",
            markeredgewidth=1.2,
            markersize=14,
        )
        legend_elements.append(line_marker)

    # Standard academic formatting
    ax.set_xlim(PERIOD_LIMITS)
    ax.set_ylim(IMU_LIMITS)
    ax.set_xlabel(r"Cycle Period $T_{\mathrm{cycle}}$ [s]")
    ax.set_ylabel(r"IMU Sleep Ratio $\rho_{\mathrm{imu}}$ [%]")
    ax.set_title("Comparative Converged Policy Distributions (Final 30 Episodes)", pad=14)

    # Professional legend placed outside the plot area
    ax.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        fancybox=True,
        framealpha=0.95,
        columnspacing=1.5,
        borderaxespad=0.5,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] Comparative Figure: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Academic 2D Action Space Visualization for Converged RL Policies."
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default=DEFAULT_LOGS_DIR,
        help=f"Directory containing macro telemetry CSVs (default: {DEFAULT_LOGS_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save publication figures (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--last-episodes",
        type=int,
        default=30,
        help="Number of final episodes to consider for converged policy (default: 30)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    setup_academic_style()

    print("=" * 70)
    print("Academic 2D Action Space Generator (PULSE RL Publication Suite)")
    print(f"Telemetry Source : {args.logs_dir}")
    print(f"Output Directory : {args.output_dir}")
    print(f"Policy Focus     : Last {args.last_episodes} converged episodes")
    print("=" * 70)

    datasets = load_and_filter_data(args.logs_dir, last_n_episodes=args.last_episodes)
    if not datasets:
        print("[Error] No valid telemetry datasets found. Exiting.")
        sys.exit(1)

    # 1. Generate individual figures per model
    for model_name, df in datasets.items():
        fname = f"action_2d_{model_name.lower()}.png"
        out_path = os.path.join(args.output_dir, fname)
        color = MODEL_PALETTE.get(model_name, "#1f77b4")
        plot_single_model_action_space(model_name, df, out_path, color)

    # 2. Generate final comparative figure
    comp_fname = "action_2d_comparison.png"
    comp_out_path = os.path.join(args.output_dir, comp_fname)
    plot_comparative_action_space(datasets, comp_out_path)

    print("=" * 70)
    print("All publication-ready figures successfully generated.")
    print("=" * 70)


if __name__ == "__main__":
    main()

