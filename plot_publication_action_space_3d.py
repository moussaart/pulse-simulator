#!/usr/bin/env python3
"""
plot_publication_action_space_3d.py
===================================
Academic & Publication-Ready 3D Action Space Visualizations for PULSE RL.

Generates:
1. 3D KDE Probability Density Surface Plots:
   - X: Cycle Period $T_{\\mathrm{cycle}}$ [s]
   - Y: IMU Sleep Ratio $\\rho_{\\mathrm{imu}}$ [%]
   - Z: Empirical Policy Density $\\hat{f}(T_{\\mathrm{cycle}}, \\rho_{\\mathrm{imu}})$
   - Plots each model individually, plus a multi-model combined 3D density landscape.
2. 3D Policy vs Objective Landscape Plots:
   - X: Cycle Period $T_{\\mathrm{cycle}}$ [s]
   - Y: IMU Sleep Ratio $\\rho_{\\mathrm{imu}}$ [%]
   - Z: Power Saved [\\%] (or Tracking Error [m])
3. Independent, publication-ready 300 DPI figures saved to runs/rl_checkpoints/analysis/action_space_3d/
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

# Color palette matching 2D academic plots
MODEL_PALETTE: Dict[str, str] = {
    "DoubleDQN": "#1f77b4",       # Muted Blue
    "PPO_continuous": "#ff7f0e",  # Safety Orange
    "SAC": "#d62728",             # Brick Red
    "PPO_discrete": "#2ca02c",    # Forest Green
    "RecurrentGRU": "#9467bd",    # Muted Purple
}

MODEL_COLORMAPS: Dict[str, str] = {
    "DoubleDQN": "Blues",
    "PPO_continuous": "Oranges",
    "SAC": "Reds",
    "PPO_discrete": "Greens",
    "RecurrentGRU": "Purples",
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
DEFAULT_OUTPUT_DIR = os.path.join("runs", "rl_checkpoints", "analysis", "action_space_3d")

PERIOD_LIMITS = (0.5, 12.0)   # seconds
IMU_LIMITS = (0.0, 100.0)     # percentage [0, 100]


def setup_academic_style_3d() -> None:
    """Configures clean academic formatting for 3D matplotlib figures."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.titlesize": 13,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
    })


def load_and_filter_data(logs_dir: str, last_n_episodes: int = 30) -> Dict[str, pd.DataFrame]:
    """Loads telemetry CSVs and filters down to ONLY the last N episodes per model."""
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

        df_converged["rho_imu_pct"] = df_converged["imu_only_percentage"] * 100.0
        df_converged["t_cycle_s"] = df_converged["duty_cycle_period"]

        filtered_data[model_key] = df_converged
        print(f"[DataLoader] {model_key:15s} | Converged Episodes: ({cutoff_ep+1} -> {max_ep}) | Telemetry Steps: {len(df_converged):,}")

    return filtered_data


def compute_2d_kde_grid(
    df: pd.DataFrame,
    grid_size: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes a 2D Gaussian KDE surface over the physical action grid."""
    x = df["t_cycle_s"].values
    y = df["rho_imu_pct"].values

    # Regular evaluation grid
    xi = np.linspace(PERIOD_LIMITS[0], PERIOD_LIMITS[1], grid_size)
    yi = np.linspace(IMU_LIMITS[0], IMU_LIMITS[1], grid_size)
    Xi, Yi = np.meshgrid(xi, yi)

    # Gaussian KDE with silverman bandwidth
    positions = np.vstack([Xi.ravel(), Yi.ravel()])
    values = np.vstack([x, y])

    # Add minor jitter if variance is tiny (e.g. discrete points)
    if np.var(x) < 1e-4:
        values[0] += np.random.normal(0, 0.05, len(x))
    if np.var(y) < 1e-4:
        values[1] += np.random.normal(0, 0.5, len(y))

    kernel = gaussian_kde(values)
    Zi = np.reshape(kernel(positions).T, Xi.shape)

    # Normalize to probability density
    return Xi, Yi, Zi


def plot_single_model_3d_surface(
    model_name: str,
    df: pd.DataFrame,
    output_path: str,
) -> None:
    """
    Plots an academic 3D Probability Density Surface for a single agent's converged policy.
    """
    Xi, Yi, Zi = compute_2d_kde_grid(df, grid_size=90)
    color = MODEL_PALETTE.get(model_name, "#1f77b4")
    cmap_name = MODEL_COLORMAPS.get(model_name, "viridis")
    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

    fig = plt.figure(figsize=(7.5, 6.0))
    ax = fig.add_subplot(111, projection="3d")

    # Render 3D Surface
    surf = ax.plot_surface(
        Xi, Yi, Zi,
        cmap=cmap_name,
        linewidth=0.2,
        antialiased=True,
        alpha=0.88,
        rstride=2,
        cstride=2,
        edgecolor="#444444",
    )

    # Projected 2D contour on the bottom plane (z=0)
    ax.contour(
        Xi, Yi, Zi,
        zdir="z",
        offset=0,
        cmap=cmap_name,
        levels=8,
        linewidths=1.2,
        alpha=0.6,
    )

    # Centroid marker in 3D
    mean_t = df["t_cycle_s"].mean()
    mean_rho = df["rho_imu_pct"].mean()
    # evaluate peak density at centroid
    mean_z = Zi.max()

    ax.scatter(
        [mean_t], [mean_rho], [mean_z * 1.05],
        marker="*",
        s=350,
        facecolor=color,
        edgecolor="#111111",
        linewidth=1.8,
        label=f"Centroid: ({mean_t:.2f} s, {mean_rho:.1f}%)",
        zorder=10,
    )

    # Configure axes, labels, and viewing angles
    ax.set_xlim(PERIOD_LIMITS)
    ax.set_ylim(IMU_LIMITS)
    ax.set_zlim(0, Zi.max() * 1.15)

    ax.set_xlabel(r"$T_{\mathrm{cycle}}$ [s]", labelpad=8)
    ax.set_ylabel(r"$\rho_{\mathrm{imu}}$ [%]", labelpad=8)
    ax.set_zlabel(r"Policy Density $\hat{f}(T, \rho)$", labelpad=8)

    ax.set_title(f"3D Converged Policy Density — {display_name}", pad=14)
    ax.view_init(elev=28, azim=-55)

    # Clean pane backgrounds
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#E5E7EB")
    ax.yaxis.pane.set_edgecolor("#E5E7EB")
    ax.zaxis.pane.set_edgecolor("#E5E7EB")
    ax.grid(True, linestyle="--", alpha=0.4, color="#D1D5DB")

    # Colorbar
    cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, pad=0.08)
    cbar.set_label(r"Density $\hat{f}$", rotation=90, labelpad=8)

    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] Single Model 3D Figure: {output_path}")


def plot_comparative_3d_surfaces(
    datasets: Dict[str, pd.DataFrame],
    output_path: str,
) -> None:
    """
    Plots a multi-model 3D overlay of converged policy densities.
    Uses wireframes and centroids to keep the comparison distinct and clean.
    """
    fig = plt.figure(figsize=(9.0, 7.0))
    ax = fig.add_subplot(111, projection="3d")

    legend_elements = []

    for model_name, df in datasets.items():
        color = MODEL_PALETTE.get(model_name, "#333333")
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        Xi, Yi, Zi = compute_2d_kde_grid(df, grid_size=60)

        # 3D Wireframe surface for clear multi-model transparency without occlusion
        ax.plot_wireframe(
            Xi, Yi, Zi,
            color=color,
            rstride=3,
            cstride=3,
            linewidth=1.1,
            alpha=0.75,
        )

        # Baseline contour projection on the floor (z=0)
        ax.contour(
            Xi, Yi, Zi,
            zdir="z",
            offset=0,
            colors=[color],
            levels=4,
            linewidths=1.2,
            alpha=0.5,
        )

        # Centroid peak marker
        mean_t = df["t_cycle_s"].mean()
        mean_rho = df["rho_imu_pct"].mean()
        peak_z = Zi.max()

        ax.scatter(
            [mean_t], [mean_rho], [peak_z],
            marker="*",
            s=320,
            facecolor=color,
            edgecolor="#111111",
            linewidth=1.5,
            zorder=10,
        )

        legend_line = plt.Line2D(
            [0], [0],
            marker="*",
            color="w",
            label=f"{display_name} (Mean: {mean_t:.2f} s, {mean_rho:.1f}%)",
            markerfacecolor=color,
            markeredgecolor="#111111",
            markeredgewidth=1.2,
            markersize=13,
        )
        legend_elements.append(legend_line)

    ax.set_xlim(PERIOD_LIMITS)
    ax.set_ylim(IMU_LIMITS)
    ax.set_xlabel(r"$T_{\mathrm{cycle}}$ [s]", labelpad=8)
    ax.set_ylabel(r"$\rho_{\mathrm{imu}}$ [%]", labelpad=8)
    ax.set_zlabel(r"Policy Density $\hat{f}(T, \rho)$", labelpad=8)

    ax.set_title("3D Comparative Policy Landscape (Last 30 Converged Episodes)", pad=16)
    ax.view_init(elev=30, azim=-50)

    # Clean pane backgrounds
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#E5E7EB")
    ax.yaxis.pane.set_edgecolor("#E5E7EB")
    ax.zaxis.pane.set_edgecolor("#E5E7EB")
    ax.grid(True, linestyle="--", alpha=0.4, color="#D1D5DB")

    # Legend outside plot area
    ax.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        fancybox=True,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] Comparative 3D Figure: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Academic 3D Action Space Density & Objective Visualizations."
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
        help=f"Directory to save 3D figures (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--last-episodes",
        type=int,
        default=30,
        help="Number of final episodes to consider for converged policy (default: 30)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    setup_academic_style_3d()

    print("=" * 70)
    print("Academic 3D Action Space Generator (PULSE RL Publication Suite)")
    print(f"Telemetry Source : {args.logs_dir}")
    print(f"Output Directory : {args.output_dir}")
    print(f"Policy Focus     : Last {args.last_episodes} converged episodes")
    print("=" * 70)

    datasets = load_and_filter_data(args.logs_dir, last_n_episodes=args.last_episodes)
    if not datasets:
        print("[Error] No valid telemetry datasets found. Exiting.")
        sys.exit(1)

    # 1. Generate individual 3D surface figures per model
    for model_name, df in datasets.items():
        fname = f"action_3d_{model_name.lower()}.png"
        out_path = os.path.join(args.output_dir, fname)
        plot_single_model_3d_surface(model_name, df, out_path)

    # 2. Generate multi-model comparative 3D figure
    comp_fname = "action_3d_comparison.png"
    comp_out_path = os.path.join(args.output_dir, comp_fname)
    plot_comparative_3d_surfaces(datasets, comp_out_path)

    print("=" * 70)
    print("All 3D publication-ready figures successfully generated.")
    print("=" * 70)


if __name__ == "__main__":
    main()

