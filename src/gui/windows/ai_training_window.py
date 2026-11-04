"""
Standalone AI Training & RL Evaluation Window (`AITrainingWindow`).

Opened via the ``🤖 AI`` toolbar button in ``LocalizationApp``.
Receives a one-way deep snapshot of the Main Window's map (anchors, static and
moving NLOS zones with exact RGB colors, planned trajectory path) and parameters
(channel model, energy profile, movement pattern including custom trajectories,
speed, target point, and ``dt``), defaulting to
``"Duty-Cycled UWB-IMU NA-AEKF v2"`` (`DutyCycleUwbImuFusionNaAekf2Algorithm`).

All simulation state, live IMU/UWB measurements, parameters, and RL actions
inside ``AITrainingWindow`` are strictly isolated from the Main Window.
"""

from __future__ import annotations

from collections import deque
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.api.ai_training_facade import AITrainingAPI
from src.api.ai_training_worker import TrainingWorker
from src.core.motion import MotionController
from src.core.uwb.uwb_devices import Position, Tag
from src.gui.theme import COLORS, MODERN_STYLESHEET
from pulse_rl.agents import get_agent_class, list_registered_agents


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RL_CHECKPOINT_DIR = PROJECT_ROOT / "runs" / "rl_checkpoints"
SAVED_MODELS_DIR = RL_CHECKPOINT_DIR / "saved_models"
SAVED_MODELS_REGISTRY = SAVED_MODELS_DIR / "registry.json"

DEFAULT_RL_FILTER = "Duty-Cycled UWB-IMU NA-AEKF v2"
MOVEMENT_PATTERNS = [
    "Circular",
    "Figure 8",
    "Square",
    "Random Walk",
    "Foot Mounted",
    "Fixed Point",
]


class AITrainingWindow(QMainWindow):
    """
    Standalone RL Training & Evaluation Environment Window for PULSE.

    Runs its own isolated ``TrainingWorker`` + ``AIGymServer`` (TCP Protocol v3)
    and optionally spawns/supervises a ``pulse_rl.train`` RL agent process.
    """

    sig_rl_log = pyqtSignal(str)
    sig_rl_event = pyqtSignal(dict)

    def __init__(self, main_app: Any, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.main_app = main_app
        self.api = AITrainingAPI(main_app)

        self.setWindowTitle(
            "PULSE — AI Duty-Cycle RL Training & Simulation Environment"
        )
        self.resize(1500, 900)
        self.setMinimumSize(1180, 760)
        self.setStyleSheet(MODERN_STYLESHEET)

        # Snapshot & Worker state
        self._snapshot: Dict[str, Any] = {}
        self.worker: Optional[TrainingWorker] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._rl_proc: Optional[subprocess.Popen] = None
        self._rl_reader_thread: Optional[threading.Thread] = None
        self._checkpoint_path: Optional[str] = None

        # User-named trained models (persisted in saved_models/registry.json)
        self._saved_models: Dict[str, Dict[str, Any]] = {}
        self._launch_info: Optional[Dict[str, Any]] = None
        self._load_saved_models_registry()

        # CSV-backed cumulative reward / total energy history (read from disk, not RAM)
        self._active_macro_csv: Optional[str] = None
        self._last_plot_refresh: float = 0.0

        # Telemetry history buffers (bounded ring buffers)
        self._max_history = 600
        self._hist_time: Deque[float] = deque(maxlen=self._max_history)
        self._hist_err: Deque[float] = deque(maxlen=self._max_history)
        self._hist_power: Deque[float] = deque(maxlen=self._max_history)
        self._hist_ref_uwb_power: Deque[float] = deque(maxlen=self._max_history)
        self._hist_ref_imu_power: Deque[float] = deque(maxlen=self._max_history)
        self._hist_period: Deque[float] = deque(maxlen=self._max_history)
        self._hist_imu_pct: Deque[float] = deque(maxlen=self._max_history)

        # Cumulative Total Energy buffers (mJ) — Agent vs Always-UWB+IMU vs IMU-Only
        self._hist_cum_energy_mJ: Deque[float] = deque(maxlen=self._max_history)
        self._hist_ref_uwb_energy_mJ: Deque[float] = deque(maxlen=self._max_history)
        self._hist_ref_imu_energy_mJ: Deque[float] = deque(maxlen=self._max_history)

        # Macro-Step & Cumulative Reward buffers
        self._hist_macro_idx: Deque[int] = deque(maxlen=200)
        self._hist_reward: Deque[float] = deque(maxlen=200)
        self._hist_cum_reward: Deque[float] = deque(maxlen=200)
        self._hist_total_cum_reward: Deque[float] = deque(maxlen=200)
        self._hist_ep_reward: Deque[float] = deque(maxlen=100)
        self._running_ep_reward: float = 0.0
        self._running_total_reward: float = 0.0
        self._current_rl_episode: Optional[int] = None

        self._gt_trail_x: Deque[float] = deque(maxlen=400)
        self._gt_trail_y: Deque[float] = deque(maxlen=400)
        self._est_trail_x: Deque[float] = deque(maxlen=400)
        self._est_trail_y: Deque[float] = deque(maxlen=400)
        self._map_zone_items: List[Any] = []
        self._anchor_visuals: Dict[str, Dict[str, Any]] = {}
        self._measurement_lines: Dict[str, pg.PlotDataItem] = {}

        self._build_ui()
        self.sig_rl_log.connect(self._append_log_line)
        self.sig_rl_event.connect(self._on_rl_event)

        # Refresh timer (polls latest frame from isolated worker at 20 Hz)
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(50)
        self._ui_timer.timeout.connect(self._poll_worker_state)

        # Capture initial snapshot from Main Window and start the isolated worker
        self.sync_from_main_window(restart_worker=True)
        self._ui_timer.start()

    # =========================================================================
    #                               UI LAYOUT
    # =========================================================================

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(6)

        # ── Top Status Banner ───────────────────────────────────────────────
        banner = QFrame()
        banner.setStyleSheet(
            f"background-color: {COLORS['panel_bg']}; "
            f"border: 1px solid {COLORS['border']}; border-radius: 4px;"
        )
        banner_layout = QHBoxLayout(banner)
        banner_layout.setContentsMargins(12, 6, 12, 6)
        banner_layout.setSpacing(16)

        self.lbl_isolation = QLabel(
            "🔒 ISOLATED TRAINING ENV (Cloned from Main Window)"
        )
        self.lbl_isolation.setStyleSheet(
            f"color: {COLORS['primary_light']}; font-weight: bold;"
        )
        banner_layout.addWidget(self.lbl_isolation)

        self.lbl_mode_badge = QLabel("🟢 FUSION [UWB + IMU]")
        self.lbl_mode_badge.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.lbl_mode_badge.setStyleSheet(
            f"background-color: #1f4620; color: {COLORS['success']}; "
            "padding: 3px 10px; border-radius: 3px;"
        )
        banner_layout.addWidget(self.lbl_mode_badge)

        self.lbl_schedule_badge = QLabel(
            "DUTY_CYCLE_PERIOD: 6.00 s  |  IMU_ONLY_PORCENTAGE: 0.50 (50%)"
        )
        self.lbl_schedule_badge.setFont(QFont("Consolas", 10, QFont.Bold))
        self.lbl_schedule_badge.setStyleSheet("color: #dcdcaa;")
        banner_layout.addWidget(self.lbl_schedule_badge)

        banner_layout.addStretch()

        self.lbl_tcp_status = QLabel("TCP Gym Server: Starting...")
        self.lbl_tcp_status.setStyleSheet(f"color: {COLORS['text_dim']};")
        banner_layout.addWidget(self.lbl_tcp_status)

        root_layout.addWidget(banner)

        # ── Main 3-Pane Splitter (Left Controls | Center Map | Right Charts) ─
        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter, stretch=1)

        left_panel = self._build_left_sidebar()
        center_panel = self._build_center_map_panel()
        right_panel = self._build_right_telemetry_panel()

        splitter.addWidget(left_panel)
        splitter.addWidget(center_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([350, 590, 560])

    def _build_left_sidebar(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(330)
        scroll.setMaximumWidth(420)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        # 1. Environment & Snapshot Controls
        env_group = QGroupBox("1. Cloned Map, Trajectory & Channel")
        env_form = QFormLayout(env_group)
        env_form.setSpacing(6)

        self.btn_resync = QPushButton("🔄 Re-Sync Map & Params from Main")
        self.btn_resync.setToolTip(
            "Copy current anchors, floorplan/NLOS zones, custom trajectory, channel, and energy config from Main Window"
        )
        self.btn_resync.clicked.connect(lambda: self.sync_from_main_window(restart_worker=True))
        env_form.addRow(self.btn_resync)

        self.lbl_cloned_summary = QLabel("Cloned: --")
        self.lbl_cloned_summary.setWordWrap(True)
        self.lbl_cloned_summary.setFont(QFont("Consolas", 8))
        self.lbl_cloned_summary.setStyleSheet(
            "background-color: #1b1b1c; color: #9cdcfe; padding: 5px; "
            "border: 1px solid #333337; border-radius: 3px;"
        )
        env_form.addRow(self.lbl_cloned_summary)

        self.combo_filter = QComboBox()
        algos = self.api.get_available_algorithms()
        if DEFAULT_RL_FILTER not in algos:
            algos.insert(0, DEFAULT_RL_FILTER)
        self.combo_filter.addItems(algos)
        idx = self.combo_filter.findText(DEFAULT_RL_FILTER)
        if idx >= 0:
            self.combo_filter.setCurrentIndex(idx)
        env_form.addRow("Filter:", self.combo_filter)

        self.combo_pattern = QComboBox()
        self._populate_trajectory_combo()
        self.combo_pattern.currentTextChanged.connect(self._on_pattern_combo_changed)
        env_form.addRow("Trajectory:", self.combo_pattern)

        self.chk_exact_traj = QCheckBox("Exact Trajectory Mode")
        self.chk_exact_traj.setChecked(False)
        env_form.addRow(self.chk_exact_traj)

        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(0.1, 10.0)
        self.spin_speed.setSingleStep(0.2)
        self.spin_speed.setValue(1.0)
        self.spin_speed.setSuffix(" m/s")
        env_form.addRow("Tag Speed:", self.spin_speed)

        self.spin_dt = QDoubleSpinBox()
        self.spin_dt.setDecimals(4)
        self.spin_dt.setRange(0.001, 0.1)
        self.spin_dt.setSingleStep(0.001)
        self.spin_dt.setValue(0.005)
        self.spin_dt.setSuffix(" s")
        env_form.addRow("Sim Step (dt):", self.spin_dt)

        self.spin_tcp_port = QSpinBox()
        self.spin_tcp_port.setRange(1024, 65535)
        self.spin_tcp_port.setValue(5555)
        env_form.addRow("TCP Gym Port:", self.spin_tcp_port)

        self.btn_apply_env = QPushButton("Apply & Restart Worker")
        self.btn_apply_env.clicked.connect(self._restart_worker_with_ui_settings)
        env_form.addRow(self.btn_apply_env)

        layout.addWidget(env_group)

        # 2. Duty-Cycle Schedule & K-Step Horizon Controls
        dc_group = QGroupBox("2. Duty-Cycle & K-Step Horizon")
        dc_form = QFormLayout(dc_group)
        dc_form.setSpacing(6)

        self.spin_k_steps = QSpinBox()
        self.spin_k_steps.setRange(10, 5000)
        self.spin_k_steps.setSingleStep(50)
        self.spin_k_steps.setValue(200)
        self.spin_k_steps.setToolTip(
            "Number of simulation ticks (K) for which each RL decision holds DUTY_CYCLE_PERIOD and IMU_ONLY_PORCENTAGE"
        )
        dc_form.addRow("Horizon K (steps):", self.spin_k_steps)

        self.chk_cycle_sync_k = QCheckBox("Cycle-Synced K = round(Period / dt)")
        self.chk_cycle_sync_k.setChecked(False)
        dc_form.addRow(self.chk_cycle_sync_k)

        bounds_row = QHBoxLayout()
        self.spin_period_min = QDoubleSpinBox()
        self.spin_period_min.setRange(0.2, 10.0)
        self.spin_period_min.setValue(0.5)
        self.spin_period_min.setSuffix(" s")
        self.spin_period_max = QDoubleSpinBox()
        self.spin_period_max.setRange(1.0, 30.0)
        self.spin_period_max.setValue(12.0)
        self.spin_period_max.setSuffix(" s")
        bounds_row.addWidget(self.spin_period_min)
        bounds_row.addWidget(QLabel("to"))
        bounds_row.addWidget(self.spin_period_max)
        dc_form.addRow("Period Bounds:", bounds_row)

        # Manual override controls for interactive testing
        self.spin_manual_period = QDoubleSpinBox()
        self.spin_manual_period.setRange(0.2, 30.0)
        self.spin_manual_period.setSingleStep(0.5)
        self.spin_manual_period.setValue(6.0)
        self.spin_manual_period.setSuffix(" s")
        dc_form.addRow("Manual Period:", self.spin_manual_period)

        self.spin_manual_imu_pct = QDoubleSpinBox()
        self.spin_manual_imu_pct.setRange(0.0, 1.0)
        self.spin_manual_imu_pct.setSingleStep(0.05)
        self.spin_manual_imu_pct.setValue(0.50)
        dc_form.addRow("Manual IMU %:", self.spin_manual_imu_pct)

        self.btn_send_manual = QPushButton("Send Manual Schedule Now")
        self.btn_send_manual.clicked.connect(self._send_manual_schedule)
        dc_form.addRow(self.btn_send_manual)

        layout.addWidget(dc_group)

        # 3. RL Agent Architecture & Multi-Objective Reward
        rl_group = QGroupBox("3. RL Agent & Reward Config")
        rl_form = QFormLayout(rl_group)
        rl_form.setSpacing(6)

        self.combo_agent = QComboBox()
        registered = list_registered_agents()
        self.combo_agent.addItems(
            registered + list(self._saved_models.keys()) + ["External TCP Script"]
        )
        self.combo_agent.setToolTip(
            "Built-in RL architectures, plus your own saved trained models "
            "(selecting one resumes training / evaluates from its weights)."
        )
        rl_form.addRow("RL Architecture:", self.combo_agent)

        self.combo_action_mode = QComboBox()
        self.combo_action_mode.addItems(["continuous", "discrete"])
        rl_form.addRow("Action Space:", self.combo_action_mode)

        self.spin_episodes = QSpinBox()
        self.spin_episodes.setRange(1, 5000)
        self.spin_episodes.setValue(50)
        rl_form.addRow("Episodes:", self.spin_episodes)

        self.spin_macro_per_ep = QSpinBox()
        self.spin_macro_per_ep.setRange(5, 500)
        self.spin_macro_per_ep.setValue(30)
        rl_form.addRow("Macro-Steps/Ep:", self.spin_macro_per_ep)

        self.spin_alpha_err = QDoubleSpinBox()
        self.spin_alpha_err.setRange(0.0, 20.0)
        self.spin_alpha_err.setSingleStep(0.5)
        self.spin_alpha_err.setValue(2.0)
        rl_form.addRow("α (Accuracy Wt):", self.spin_alpha_err)

        self.spin_beta_energy = QDoubleSpinBox()
        self.spin_beta_energy.setRange(0.0, 20.0)
        self.spin_beta_energy.setSingleStep(0.25)
        self.spin_beta_energy.setValue(1.0)
        rl_form.addRow("β (Energy Wt):", self.spin_beta_energy)

        self.spin_err_target = QDoubleSpinBox()
        self.spin_err_target.setRange(0.05, 5.0)
        self.spin_err_target.setSingleStep(0.05)
        self.spin_err_target.setValue(0.35)
        self.spin_err_target.setSuffix(" m")
        rl_form.addRow("Target Error:", self.spin_err_target)

        self.combo_reward_func = QComboBox()
        self.combo_reward_func.addItems([
            "v4: Dynamic Context-Tracking + Anti-Stagnation (Recommended)",
            "v3: Gated Multiplicative + Context",
            "v2: Normalized Additive (Balanced)",
            "v1: Linear Penalized (Legacy)",
        ])
        self.combo_reward_func.setToolTip(
            "v4: Dynamic Context-Tracking + Anti-Stagnation (kinematic target guidance, sliding window anti-stagnation, 0 smoothness drag)\n"
            "v3: Gated Multiplicative (accuracy gate [0,1] couples energy savings; ZUPT & turn-risk context shaping)\n"
            "v2: Normalized Additive (additive [0,1] energy and accuracy terms)\n"
            "v1: Linear Penalized (original unnormalized linear penalties)"
        )
        rl_form.addRow("Reward Formulation:", self.combo_reward_func)

        self.chk_eval_only = QCheckBox("Evaluation Only (Deterministic)")
        rl_form.addRow(self.chk_eval_only)

        ckpt_row = QHBoxLayout()
        self.btn_load_ckpt = QPushButton("📂 Load Checkpoint")
        self.btn_load_ckpt.clicked.connect(self._choose_checkpoint)
        ckpt_row.addWidget(self.btn_load_ckpt)
        rl_form.addRow(ckpt_row)

        train_btn_row = QHBoxLayout()
        self.btn_start_rl = QPushButton("▶ Start RL Agent")
        self.btn_start_rl.setStyleSheet(
            f"background-color: {COLORS['primary']}; font-weight: bold;"
        )
        self.btn_start_rl.clicked.connect(self._start_rl_subprocess)
        self.btn_stop_rl = QPushButton("⏹ Stop RL")
        self.btn_stop_rl.setEnabled(False)
        self.btn_stop_rl.clicked.connect(self._stop_rl_subprocess)
        train_btn_row.addWidget(self.btn_start_rl)
        train_btn_row.addWidget(self.btn_stop_rl)
        rl_form.addRow(train_btn_row)

        layout.addWidget(rl_group)

        # 4. Simulation Playback Controls
        sim_group = QGroupBox("4. Worker Simulation Controls")
        sim_layout = QGridLayout(sim_group)
        self.btn_pause_resume = QPushButton("⏸ Pause Sim")
        self.btn_pause_resume.clicked.connect(self._toggle_worker_pause)
        self.btn_reset_sim = QPushButton("🔁 Reset Episode")
        self.btn_reset_sim.clicked.connect(self._reset_worker_episode)
        self.chk_render_map = QCheckBox("Live Map Rendering")
        self.chk_render_map.setChecked(True)
        self.chk_show_lines = QCheckBox("Show Measurement Lines")
        self.chk_show_lines.setChecked(True)
        self.chk_show_planned = QCheckBox("Show Planned Path")
        self.chk_show_planned.setChecked(True)
        self.chk_show_planned.toggled.connect(self._on_toggle_planned_path)
        sim_layout.addWidget(self.btn_pause_resume, 0, 0)
        sim_layout.addWidget(self.btn_reset_sim, 0, 1)
        sim_layout.addWidget(self.chk_render_map, 1, 0)
        sim_layout.addWidget(self.chk_show_lines, 1, 1)
        sim_layout.addWidget(self.chk_show_planned, 2, 0, 1, 2)

        self.chk_render_plots = QCheckBox("Live Plot Rendering (all charts + map)")
        self.chk_render_plots.setChecked(True)
        self.chk_render_plots.setToolTip(
            "Untick for long training sessions: the charts and map stop redrawing "
            "(saves CPU) while training and CSV logging keep running in the background. "
            "Re-tick to redraw the full history from the CSV."
        )
        self.chk_render_plots.toggled.connect(self._on_toggle_plot_rendering)
        sim_layout.addWidget(self.chk_render_plots, 3, 0, 1, 2)
        layout.addWidget(sim_group)

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    def _build_center_map_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # Summary metric cards row
        cards_row = QHBoxLayout()
        self.lbl_card_err = self._make_mini_card("Localization Error", "0.000 m", COLORS["accent"])
        self.lbl_card_power = self._make_mini_card("Instant Power", "0.00 mW", COLORS["warning"])
        self.lbl_card_saved = self._make_mini_card("Energy Saved", "0.0 %", COLORS["success"])
        self.lbl_card_cov = self._make_mini_card("EKF Uncertainty tr(P)", "0.000", "#c586c0")
        cards_row.addWidget(self.lbl_card_err[0])
        cards_row.addWidget(self.lbl_card_power[0])
        cards_row.addWidget(self.lbl_card_saved[0])
        cards_row.addWidget(self.lbl_card_cov[0])
        layout.addLayout(cards_row)

        # 2D Map Canvas (Matches Main Window's Real-Time Localization View)
        self.map_plot = pg.PlotWidget(title="Cloned Training Map (Isolated from Main Window)")
        self.map_plot.setBackground(COLORS["background"])
        self.map_plot.showGrid(x=True, y=True, alpha=0.3)
        self.map_plot.setLabel("bottom", "X Position (m)")
        self.map_plot.setLabel("left", "Y Position (m)")
        self.map_plot.setAspectLocked(True)
        self.map_plot.addLegend(offset=(-10, 10))

        # Origin (0,0) marker matching Main Window
        self._origin_text = pg.TextItem("(0,0)", color=COLORS["text"], anchor=(0.5, 1.5))
        self._origin_text.setPos(0.0, 0.0)
        self.map_plot.addItem(self._origin_text)

        # Planned Path (blue dashed line matching Main Window)
        self.curve_planned_path = self.map_plot.plot(
            [],
            [],
            pen=pg.mkPen("#007FFF", width=2, style=Qt.DashLine),
            name="Planned Path",
        )
        # Tag Ground Truth History (orange line matching Main Window)
        self.curve_gt_trail = self.map_plot.plot(
            [],
            [],
            pen=pg.mkPen("#ff5500", width=2),
            name="Tag Path History",
        )
        # Estimated Path History (white dashed line matching Main Window)
        self.curve_est_trail = self.map_plot.plot(
            [],
            [],
            pen=pg.mkPen("#ffffff", width=2, style=Qt.DashLine),
            name="Estimated Path History",
        )
        # Current Tag Position (orange circle matching Main Window)
        self.scatter_gt_tag = pg.ScatterPlotItem(
            size=14,
            symbol="o",
            brush=pg.mkBrush("#ff5500"),
            pen=pg.mkPen("#ffffff", width=1.5),
            name="Current Tag Position",
        )
        # Estimated Position (white circle matching Main Window)
        self.scatter_est_tag = pg.ScatterPlotItem(
            size=14,
            symbol="o",
            brush=pg.mkBrush("#ffffff"),
            pen=pg.mkPen("#007FFF", width=1.5),
            name="Estimated Position",
        )
        self.map_plot.addItem(self.scatter_gt_tag)
        self.map_plot.addItem(self.scatter_est_tag)

        layout.addWidget(self.map_plot, stretch=4)

        # Live Measurements Panel (IMU + UWB Ranges & LOS/NLOS per Anchor)
        meas_group = QGroupBox("Live Training Measurements (IMU + UWB Anchors & Channel)")
        meas_layout = QVBoxLayout(meas_group)
        meas_layout.setContentsMargins(8, 6, 8, 6)
        meas_layout.setSpacing(4)

        self.lbl_imu_meas = QLabel(
            "IMU: Acc=(0.00, 0.00, 0.00) m/s² | Gyro=(0.00, 0.00, 0.00) rad/s | Yaw=0.0°"
        )
        self.lbl_imu_meas.setFont(QFont("Consolas", 9))
        self.lbl_imu_meas.setStyleSheet("color: #4ec9b0;")
        meas_layout.addWidget(self.lbl_imu_meas)

        self.lbl_uwb_meas = QLabel("UWB Ranges: Waiting for worker step...")
        self.lbl_uwb_meas.setWordWrap(True)
        self.lbl_uwb_meas.setFont(QFont("Consolas", 9))
        self.lbl_uwb_meas.setStyleSheet("color: #dcdcaa;")
        meas_layout.addWidget(self.lbl_uwb_meas)

        layout.addWidget(meas_group)

        # RL Console Log
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(400)
        self.txt_log.setFont(QFont("Consolas", 9))
        self.txt_log.setStyleSheet(
            "background-color: #141414; color: #d4d4d4; border: 1px solid #3e3e42;"
        )
        self.txt_log.setPlaceholderText(
            "RL Agent & TCP Server telemetry log... Click '▶ Start RL Agent' or connect an external script to port 5555."
        )
        layout.addWidget(self.txt_log, stretch=1)
        return panel

    def _build_right_telemetry_panel(self) -> QWidget:
        """
        Build the right-hand telemetry side panel as a Tabbed Widget (`QTabWidget`):
          - Tab 1 ("📊 Live Telemetry"): Preserves the 4 existing plots:
              1. Localization Error (m) vs Target
              2. Tag Power Consumption (mW) [UWB vs IMU-Only]
              3. RL Schedule: DUTY_CYCLE_PERIOD (s) & IMU_ONLY_PORCENTAGE
              4. RL Macro-Step Reward
          - Tab 2 ("⚡ Total Energy & Cumulative Reward"): Adds the 2 new curves:
              1. Total Energy Consumption (mJ) with two reference curves:
                 - UWB+IMU Always (Upper Reference)
                 - IMU-Only Always (Lower Reference)
                 - RL Agent Actual Total Energy Consumption
              2. Cumulative Reward Function across Macro-Steps
        """
        self.telemetry_tabs = QTabWidget()
        self.telemetry_tabs.setDocumentMode(True)

        # ── TAB 1: Existing 4 Live Telemetry Plots ──────────────────────────
        tab1 = QWidget()
        layout1 = QVBoxLayout(tab1)
        layout1.setContentsMargins(4, 4, 4, 4)
        layout1.setSpacing(6)

        # Plot 1: Localization Error (m)
        self.plot_error = pg.PlotWidget(title="1. Localization Error (m) vs Target")
        self.plot_error.setBackground("#181818")
        self.plot_error.showGrid(x=True, y=True, alpha=0.25)
        self.plot_error.setLabel("left", "Error", units="m")
        self.curve_error = self.plot_error.plot([], [], pen=pg.mkPen("#569cd6", width=2))
        self.line_err_target = pg.InfiniteLine(
            pos=0.35, angle=0, pen=pg.mkPen("#f48771", width=1.5, style=Qt.DashLine)
        )
        self.plot_error.addItem(self.line_err_target)
        layout1.addWidget(self.plot_error)

        # Plot 2: Instantaneous Power Consumption (mW)
        self.plot_power = pg.PlotWidget(title="2. Tag Power Consumption (mW) [UWB vs IMU-Only]")
        self.plot_power.setBackground("#181818")
        self.plot_power.showGrid(x=True, y=True, alpha=0.25)
        self.plot_power.setLabel("left", "Power", units="mW")
        self.curve_power = self.plot_power.plot(
            [], [], pen=pg.mkPen("#dcdcaa", width=2), name="RL Agent Power"
        )
        layout1.addWidget(self.plot_power)

        # Plot 3: RL Duty-Cycle Schedule Parameters
        self.plot_schedule = pg.PlotWidget(
            title="3. RL Schedule: DUTY_CYCLE_PERIOD (s) & IMU_ONLY_PORCENTAGE"
        )
        self.plot_schedule.setBackground("#181818")
        self.plot_schedule.showGrid(x=True, y=True, alpha=0.25)
        self.plot_schedule.addLegend(offset=(10, 5))
        self.curve_period = self.plot_schedule.plot(
            [], [], pen=pg.mkPen("#4ec9b0", width=2), name="Period (s)"
        )
        self.curve_imu_pct = self.plot_schedule.plot(
            [], [], pen=pg.mkPen("#c586c0", width=2), name="IMU_ONLY % (×10)"
        )
        layout1.addWidget(self.plot_schedule)

        # Plot 4: RL Macro-Step Reward
        self.plot_reward = pg.PlotWidget(title="4. RL Macro-Step Reward")
        self.plot_reward.setBackground("#181818")
        self.plot_reward.showGrid(x=True, y=True, alpha=0.25)
        self.plot_reward.setLabel("left", "Reward")
        self.plot_reward.setLabel("bottom", "Macro-Step")
        self.curve_reward = self.plot_reward.plot(
            [], [], pen=pg.mkPen("#89d185", width=2), symbol="o", symbolSize=5
        )
        layout1.addWidget(self.plot_reward)

        self.telemetry_tabs.addTab(tab1, "📊 Live Telemetry (4 Plots)")

        # ── TAB 2: Total Energy Consumption (with 2 Refs) & Cumulative Reward
        tab2 = QWidget()
        layout2 = QVBoxLayout(tab2)
        layout2.setContentsMargins(4, 4, 4, 4)
        layout2.setSpacing(8)

        # Plot 5 (Tab 2, Top): Total Energy Consumption (mJ) with 2 Reference Curves
        self.plot_total_energy = pg.PlotWidget(
            title="1. Total Energy Consumption (mJ) [Agent vs UWB+IMU Always & IMU-Only]"
        )
        self.plot_total_energy.setBackground("#181818")
        self.plot_total_energy.showGrid(x=True, y=True, alpha=0.25)
        self.plot_total_energy.setLabel("left", "Total Energy (mJ)")
        self.plot_total_energy.setLabel("bottom", "Simulation Time (s) — all episodes, from t = 0")
        self.plot_total_energy.addLegend(offset=(10, 10))

        # Reference Curve 1: Always UWB + IMU (upper bound)
        self.curve_energy_ref_uwb = self.plot_total_energy.plot(
            [],
            [],
            pen=pg.mkPen("#f48771", width=2, style=Qt.DashLine),
            name="UWB+IMU Always (Ref)",
        )
        # Actual RL Agent Curve: Duty-Cycled UWB/IMU
        self.curve_energy_agent = self.plot_total_energy.plot(
            [],
            [],
            pen=pg.mkPen("#dcdcaa", width=2.8),
            name="RL Agent Total Energy",
        )
        # Reference Curve 2: Always IMU-Only (lower bound)
        self.curve_energy_ref_imu = self.plot_total_energy.plot(
            [],
            [],
            pen=pg.mkPen("#4ec9b0", width=2, style=Qt.DashLine),
            name="IMU-Only Always (Ref)",
        )
        layout2.addWidget(self.plot_total_energy, stretch=1)

        # Plot 6 (Tab 2, Bottom): Cumulative Reward Function
        self.plot_cum_reward = pg.PlotWidget(
            title="2. Cumulative Reward Function"
        )
        self.plot_cum_reward.setBackground("#181818")
        self.plot_cum_reward.showGrid(x=True, y=True, alpha=0.25)
        self.plot_cum_reward.setLabel("left", "Cumulative Reward")
        self.plot_cum_reward.setLabel("bottom", "Simulation Time (s) — all episodes, from t = 0")
        self.plot_cum_reward.addLegend(offset=(10, 10))

        self.curve_cum_reward = self.plot_cum_reward.plot(
            [],
            [],
            pen=pg.mkPen("#569cd6", width=2.5),
            name="Cumulative Reward (all episodes)",
        )
        self.curve_total_cum_reward = self.plot_cum_reward.plot(
            [],
            [],
            pen=pg.mkPen("#c586c0", width=1.5, style=Qt.DashLine),
            name="Episode Cumulative (resets each episode)",
        )
        layout2.addWidget(self.plot_cum_reward, stretch=1)

        self.telemetry_tabs.addTab(tab2, "⚡ Total Energy & Cumulative Reward")

        return self.telemetry_tabs

    def _make_mini_card(self, title: str, value: str, color: str):
        frame = QFrame()
        frame.setStyleSheet(
            f"background-color: {COLORS['panel_bg']}; "
            f"border: 1px solid {COLORS['border']}; "
            f"border-left: 3px solid {color}; border-radius: 3px;"
        )
        vbox = QVBoxLayout(frame)
        vbox.setContentsMargins(8, 5, 8, 5)
        vbox.setSpacing(2)
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet(f"color: {COLORS['text_dim']}; font-size: 11px;")
        v_lbl = QLabel(value)
        v_lbl.setFont(QFont("Segoe UI", 13, QFont.Bold))
        v_lbl.setStyleSheet(f"color: {color};")
        vbox.addWidget(t_lbl)
        vbox.addWidget(v_lbl)
        return frame, v_lbl

    # =========================================================================
    #               SNAPSHOT SYNC & ISOLATED WORKER MANAGEMENT
    # =========================================================================

    def _populate_trajectory_combo(self, selected: Optional[str] = None) -> None:
        """Populate built-in patterns + all Custom:<name> trajectories."""
        current = selected or self.combo_pattern.currentText()
        patterns = list(MOVEMENT_PATTERNS)
        try:
            for t_name in MotionController.get_available_trajectories():
                custom_item = f"Custom:{t_name}"
                if custom_item not in patterns:
                    patterns.append(custom_item)
        except Exception:
            pass
        if current and current not in patterns:
            patterns.append(current)

        self.combo_pattern.blockSignals(True)
        self.combo_pattern.clear()
        self.combo_pattern.addItems(patterns)
        if current:
            idx = self.combo_pattern.findText(current)
            if idx >= 0:
                self.combo_pattern.setCurrentIndex(idx)
        self.combo_pattern.blockSignals(False)

    def _on_pattern_combo_changed(self, pattern: str) -> None:
        """Update the Planned Path curve when the user selects a different trajectory."""
        if not pattern:
            return
        self._update_planned_path_curve(pattern)

    def _on_toggle_plot_rendering(self, checked: bool) -> None:
        if checked:
            self._append_log_line(
                "[Render] Live plot rendering resumed (history redrawn from CSV)."
            )
            m_list = list(self._hist_macro_idx)
            self.curve_reward.setData(m_list, list(self._hist_reward))
            self._refresh_cumulative_plots(force=True)
        else:
            self._append_log_line(
                "[Render] Live plot rendering paused — training and CSV logging "
                "continue in the background."
            )

    def _on_toggle_planned_path(self, checked: bool) -> None:
        self.curve_planned_path.setVisible(bool(checked))

    def _compute_planned_path_points(self, pattern: str) -> List[List[float]]:
        """Compute planned path coordinates for either Custom:<name> or built-in patterns."""
        # If pattern matches the snapshot's pattern and snapshot already has planned_path, use it
        if (
            pattern == self._snapshot.get("movement_pattern")
            and self._snapshot.get("planned_path")
        ):
            return list(self._snapshot["planned_path"])

        if pattern.startswith("Custom:"):
            traj_name = pattern.split(":", 1)[1]
            pts = MotionController.load_custom_trajectory(traj_name)
            if pts:
                closed = [[float(p[0]), float(p[1])] for p in pts]
                if closed and closed[0] != closed[-1]:
                    closed.append(list(closed[0]))
                return closed
            return []

        speed = max(float(self.spin_speed.value()), 0.1)
        dt = max(float(self.spin_dt.value()), 0.001)
        target_pt = tuple(self._snapshot.get("target_point", (0.0, 0.0)) or (0.0, 0.0))
        side = 8.0
        period = (4.0 * side) / speed
        t_points = np.linspace(0.0, period, 400)
        temp_tag = Tag(Position(0.0, 0.0))
        coords: List[List[float]] = []
        for t_val in t_points:
            MotionController.update_tag_position(
                tag=temp_tag,
                movement_pattern=pattern,
                movement_speed=speed,
                t=float(t_val),
                frequence=1.0 / dt,
                point=(float(target_pt[0]), float(target_pt[1])),
            )
            coords.append([float(temp_tag.position.x), float(temp_tag.position.y)])
        return coords

    def _update_planned_path_curve(self, pattern: Optional[str] = None) -> None:
        pat = pattern or self.combo_pattern.currentText() or "Circular"
        pts = self._compute_planned_path_points(pat)
        if pts:
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            self.curve_planned_path.setData(xs, ys)
        else:
            self.curve_planned_path.setData([], [])
        self.curve_planned_path.setVisible(self.chk_show_planned.isChecked())

    def sync_from_main_window(self, restart_worker: bool = True) -> None:
        """
        Capture a deep, isolated snapshot of the Main Window's map and parameters,
        update the UI controls, redraw static map geometry (floorplan walls, NLOS zones,
        anchors, planned trajectory), and optionally restart the isolated ``TrainingWorker``.
        """
        self._snapshot = self.api.capture_snapshot()

        pattern = str(self._snapshot.get("movement_pattern", "Circular") or "Circular")
        self._populate_trajectory_combo(selected=pattern)

        self.chk_exact_traj.setChecked(bool(self._snapshot.get("exact_trajectory_mode", False)))
        self.spin_speed.setValue(float(self._snapshot.get("movement_speed", 1.0)))
        self.spin_dt.setValue(float(self._snapshot.get("dt", 0.005)))

        # Update Cloned Map / Channel / Energy Summary box
        anchors = self._snapshot.get("anchors", [])
        nlos_zones = self._snapshot.get("nlos_zones", [])
        ch_cfg = self._snapshot.get("channel_config") or {}
        uwb_p = ch_cfg.get("uwb_params") or {}
        pl_p = ch_cfg.get("los_path_loss_params") or {}
        en_cfg = self._snapshot.get("energy_config") or {}
        ui_sum = self._snapshot.get("uwb_ui_summary") or {}

        fc_ghz = float(uwb_p.get("center_frequency", 6.5e9)) / 1e9
        bw_mhz = float(uwb_p.get("bandwidth", 500e6)) / 1e6
        pl_exp = float(pl_p.get("path_loss_exponent", 2.0))
        sh_std = float(pl_p.get("shadow_fading_std", 3.0))
        noise_model = ui_sum.get("noise_model") or uwb_p.get("noise_model", "Hybrid")
        env_name = ui_sum.get("environment") or f"n={pl_exp:.1f}, σ={sh_std:.1f}dB"
        dev_name = en_cfg.get("device_name", "DW1000")
        rng_mode = en_cfg.get("ranging_mode", "SS-TWR")

        anchor_ids_str = ", ".join(str(a.get("id")) for a in anchors) if anchors else "None"
        self.lbl_cloned_summary.setText(
            f"Anchors ({len(anchors)}): {anchor_ids_str}\n"
            f"NLOS / Walls: {len(nlos_zones)} zones | Pattern: {pattern}\n"
            f"UWB: {fc_ghz:.2f} GHz (BW {bw_mhz:.0f} MHz) | {env_name}\n"
            f"Noise: {noise_model} | Energy: {dev_name} ({rng_mode})"
        )

        self._draw_static_map_from_snapshot(auto_range=True)
        self._append_log_line(
            f"[Snapshot] Imported {len(anchors)} anchors ({anchor_ids_str}), "
            f"{len(nlos_zones)} NLOS/wall zones, trajectory='{pattern}', "
            f"UWB={fc_ghz:.2f}GHz (n={pl_exp:.2f}, σ={sh_std:.1f}dB) from Main Window."
        )

        if restart_worker:
            self._restart_worker_with_ui_settings()

    def _draw_static_map_from_snapshot(self, auto_range: bool = False) -> None:
        """Render cloned NLOS zones (floorplan walls/polygons), planned path, and anchors."""
        # 1. Remove previous NLOS zone items
        for item in self._map_zone_items:
            try:
                self.map_plot.removeItem(item)
            except Exception:
                pass
        self._map_zone_items.clear()

        # 2. Remove previous anchor visuals & measurement lines
        for vis in self._anchor_visuals.values():
            for k in ("point", "text"):
                if k in vis:
                    try:
                        self.map_plot.removeItem(vis[k])
                    except Exception:
                        pass
        self._anchor_visuals.clear()

        for line in self._measurement_lines.values():
            try:
                self.map_plot.removeItem(line)
            except Exception:
                pass
        self._measurement_lines.clear()

        all_x: List[float] = []
        all_y: List[float] = []

        # 3. Draw NLOS zones (polygons / floorplan walls / rectangles / moving zones)
        # matching NLOSManager.update_nlos_zones in the Main Window
        for z in self._snapshot.get("nlos_zones", []):
            pts = z.get("points")
            if not pts and all(k in z for k in ("x1", "y1", "x2", "y2")):
                x1, y1, x2, y2 = float(z["x1"]), float(z["y1"]), float(z["x2"]), float(z["y2"])
                pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]
            if pts and len(pts) >= 3:
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                if xs[0] != xs[-1] or ys[0] != ys[-1]:
                    xs.append(xs[0])
                    ys.append(ys[0])
                all_x.extend(xs)
                all_y.extend(ys)
                raw_col = z.get("color", [255, 0, 0])
                if isinstance(raw_col, (list, tuple)) and len(raw_col) >= 3:
                    r, g, b = int(raw_col[0]), int(raw_col[1]), int(raw_col[2])
                else:
                    r, g, b = 255, 0, 0
                zone_item = pg.PlotDataItem(
                    xs,
                    ys,
                    fillLevel=0,
                    brush=pg.mkBrush(r, g, b, 50),
                    pen=pg.mkPen(r, g, b, 255, width=1.5),
                )
                self.map_plot.addItem(zone_item)
                self._map_zone_items.append(zone_item)

        # 4. Draw Planned Path curve
        self._update_planned_path_curve(self.combo_pattern.currentText())
        px, py = self.curve_planned_path.getData()
        if px is not None and py is not None and len(px) > 0:
            all_x.extend(float(v) for v in px)
            all_y.extend(float(v) for v in py)

        # 5. Draw Anchors matching PlotManager.update_anchor_visualization in Main Window
        anchors = self._snapshot.get("anchors", [])
        for a in anchors:
            aid = str(a.get("id", "A"))
            ax = float(a.get("x", 0.0))
            ay = float(a.get("y", 0.0))
            all_x.append(ax)
            all_y.append(ay)

            color = pg.mkColor("#00ff00")
            point = pg.ScatterPlotItem(
                [ax],
                [ay],
                symbol="s",
                size=18,
                pen=pg.mkPen(color, width=2),
                brush=color,
                name=f"Anchor {aid}",
            )
            self.map_plot.addItem(point)

            text = pg.TextItem(
                f"{aid}\n({ax:.1f}, {ay:.1f})",
                color="w",
                anchor=(0.5, 0),
            )
            text.setPos(ax, ay + 0.5)
            self.map_plot.addItem(text)

            self._anchor_visuals[aid] = {
                "point": point,
                "text": text,
                "x": ax,
                "y": ay,
            }

            line = pg.PlotDataItem(
                [],
                [],
                pen=pg.mkPen("w", width=1, style=Qt.DashLine),
            )
            line.setVisible(False)
            self.map_plot.addItem(line)
            self._measurement_lines[aid] = line

        # Fit map bounds to imported floorplan & anchors
        if auto_range and all_x and all_y:
            min_x, max_x = min(all_x), max(all_x)
            min_y, max_y = min(all_y), max(all_y)
            pad_x = max(2.5, (max_x - min_x) * 0.18)
            pad_y = max(2.5, (max_y - min_y) * 0.18)
            self.map_plot.setRange(
                xRange=(min_x - pad_x, max_x + pad_x),
                yRange=(min_y - pad_y, max_y + pad_y),
                padding=0,
            )

    def _restart_worker_with_ui_settings(self) -> None:
        """Stop any running worker and start a fresh isolated ``TrainingWorker``."""
        self._stop_worker()
        self._clear_telemetry_buffers()

        algo_name = self.combo_filter.currentText().strip() or DEFAULT_RL_FILTER
        pattern = self.combo_pattern.currentText().strip() or "Circular"
        speed = float(self.spin_speed.value())
        dt = float(self.spin_dt.value())
        exact_mode = bool(self.chk_exact_traj.isChecked())
        gym_port = int(self.spin_tcp_port.value())

        self._update_planned_path_curve(pattern)

        cfg = self.api.create_engine_config(
            snapshot=self._snapshot,
            algorithm=algo_name,
            movement_pattern=pattern,
            movement_speed=speed,
            dt=dt,
            exact_trajectory_mode=exact_mode,
            measurement_source="both",
        )

        try:
            self.worker = TrainingWorker(
                config=cfg,
                serve_http=False,
                serve_frames=False,
                serve_gym=True,
                gym_host="127.0.0.1",
                gym_port=gym_port,
            )
            services = self.worker.start_services()
            bound_port = services.get("gym_port", gym_port)
            self.lbl_tcp_status.setText(
                f"TCP Gym Server: Listening on 127.0.0.1:{bound_port} (Protocol v3)"
            )
            self.lbl_tcp_status.setStyleSheet(f"color: {COLORS['success']};")
        except Exception as exc:
            # Fallback to ephemeral port if 5555 is already in use
            self._append_log_line(
                f"[Warning] Port {gym_port} busy ({exc}); binding ephemeral TCP port..."
            )
            self.worker = TrainingWorker(
                config=cfg,
                serve_http=False,
                serve_frames=False,
                serve_gym=True,
                gym_host="127.0.0.1",
                gym_port=0,
            )
            services = self.worker.start_services()
            bound_port = services.get("gym_port", 0)
            self.spin_tcp_port.setValue(int(bound_port or gym_port))
            self.lbl_tcp_status.setText(
                f"TCP Gym Server: Listening on 127.0.0.1:{bound_port} (Protocol v3)"
            )
            self.lbl_tcp_status.setStyleSheet(f"color: {COLORS['warning']};")

        # Seed initial schedule on the worker before starting its loop
        self._send_manual_schedule(log=False)

        self._worker_thread = threading.Thread(
            target=self._run_worker_loop, name="PULSE-AITrainingWorker", daemon=True
        )
        self._worker_thread.start()

    def _run_worker_loop(self) -> None:
        """Background thread running the isolated ``TrainingWorker``."""
        w = self.worker
        if w is None:
            return
        while not w.stopped:
            status = w.status
            if status["phase"] == "paused":
                time.sleep(0.05)
                continue
            try:
                frame = w.tick()
                if w.gym is not None and w.gym.connected:
                    w._exchange_with_agent(frame)
                else:
                    # When no TCP RL client is connected, pace simulation at ~60 Hz
                    # so the user can inspect the map and test manual schedules smoothly
                    time.sleep(0.015)
            except Exception as exc:
                self.sig_rl_log.emit(f"[Worker Error] {exc}")
                time.sleep(0.1)

    def _stop_worker(self) -> None:
        if self.worker is not None:
            try:
                self.worker.stop()
            except Exception:
                pass
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self.worker = None
        self._worker_thread = None

    # =========================================================================
    #                     MANUAL & RL SUBPROCESS CONTROLS
    # =========================================================================

    def _send_manual_schedule(self, log: bool = True) -> None:
        if self.worker is None:
            return
        period = float(self.spin_manual_period.value())
        imu_pct = float(self.spin_manual_imu_pct.value())
        algo = self.combo_filter.currentText().strip() or DEFAULT_RL_FILTER
        self.worker.submit_action(
            0,
            {
                "filter": algo,
                "measurement_source": "both",
                "duty_cycle_period": period,
                "imu_only_percentage": imu_pct,
            },
        )
        if log:
            self._append_log_line(
                f"[Manual Action] Set DUTY_CYCLE_PERIOD={period:.2f}s, "
                f"IMU_ONLY_PORCENTAGE={imu_pct:.2f}"
            )

    def _choose_checkpoint(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load RL Agent Checkpoint",
            os.path.join("runs", "rl_checkpoints"),
            "PyTorch Checkpoints (*.pt *.pth);;All Files (*)",
        )
        if path:
            self._checkpoint_path = path
            self._append_log_line(f"[Checkpoint] Selected: {path}")

    def _start_rl_subprocess(self) -> None:
        agent_choice = self.combo_agent.currentText().strip()
        port = int(self.spin_tcp_port.value())

        if agent_choice == "External TCP Script":
            cmd_hint = (
                f"python -m pulse_rl.train --agent PPO --mode tcp --port {port} "
                f"--k-steps {self.spin_k_steps.value()}"
            )
            self._append_log_line(
                f"[External TCP Mode] Server ready on 127.0.0.1:{port}.\n"
                f"Run your custom agent in terminal:\n  {cmd_hint}"
            )
            return

        self._stop_rl_subprocess()

        # Resolve a user-saved model name to its base architecture + weights
        saved_entry = self._saved_models.get(agent_choice)
        base_agent = saved_entry["base_agent"] if saved_entry else agent_choice
        action_mode = (
            saved_entry["action_mode"]
            if saved_entry
            else self.combo_action_mode.currentText().strip()
        )
        action_mode = self._effective_action_mode(base_agent, action_mode)
        save_dir = str(RL_CHECKPOINT_DIR)

        # CSV log identity: a saved model resumes its own log (cumulative totals
        # continue across sessions); a brand-new model starts a fresh log.
        if saved_entry:
            run_name = saved_entry.get("run_name") or re.sub(
                r"[^A-Za-z0-9_.\-]+", "_", agent_choice
            )
        else:
            run_name = f"{base_agent}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        log_dir = RL_CHECKPOINT_DIR / "logs"

        cmd = [
            sys.executable,
            "-m",
            "pulse_rl.train",
            "--agent",
            base_agent,
            "--mode",
            "tcp",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--action-mode",
            action_mode,
            "--save-dir",
            save_dir,
            "--run-name",
            run_name,
            "--log-dir",
            str(log_dir),
            "--k-steps",
            str(self.spin_k_steps.value()),
            "--max-macro-steps",
            str(self.spin_macro_per_ep.value()),
            "--episodes",
            str(self.spin_episodes.value()),
            "--period-min",
            str(self.spin_period_min.value()),
            "--period-max",
            str(self.spin_period_max.value()),
            "--alpha-error",
            str(self.spin_alpha_err.value()),
            "--beta-energy",
            str(self.spin_beta_energy.value()),
            "--error-target",
            str(self.spin_err_target.value()),
            "--reward-type",
            "v1_linear_legacy" if "v1" in self.combo_reward_func.currentText().lower() else (
                "v2_normalized_additive" if "v2" in self.combo_reward_func.currentText().lower() else (
                    "v3_gated_context" if "v3" in self.combo_reward_func.currentText().lower() else "v4_dynamic_adaptive"
                )
            ),
        ]
        if self.chk_cycle_sync_k.isChecked():
            cmd.append("--cycle-synced-k")
        if self.chk_eval_only.isChecked():
            cmd.append("--eval-only")
        if saved_entry and os.path.isfile(saved_entry["path"]):
            cmd.extend(["--load-checkpoint", saved_entry["path"]])
        elif self._checkpoint_path and os.path.isfile(self._checkpoint_path):
            cmd.extend(["--load-checkpoint", self._checkpoint_path])

        self.line_err_target.setPos(float(self.spin_err_target.value()))
        self._append_log_line(f"[RL Launch] {' '.join(cmd)}")

        self._launch_info = {
            "choice": agent_choice,
            "base_agent": base_agent,
            "action_mode": action_mode,
            "save_dir": save_dir,
            "run_name": run_name,
            "eval_only": bool(self.chk_eval_only.isChecked()),
            "t0": time.time(),
            "prompted": False,
        }

        # Point the cumulative plots at this run's CSV (full history from t = 0)
        self._active_macro_csv = str(log_dir / f"{run_name}_macro.csv")
        self._hist_macro_idx.clear()
        self._hist_reward.clear()
        self.curve_cum_reward.setData([], [])
        self.curve_total_cum_reward.setData([], [])
        self.curve_energy_agent.setData([], [])
        self.curve_energy_ref_uwb.setData([], [])
        self.curve_energy_ref_imu.setData([], [])
        self._refresh_cumulative_plots(force=True)
        self._append_log_line(f"[CSV Log] {self._active_macro_csv}")

        try:
            self._rl_proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self.btn_start_rl.setEnabled(False)
            self.btn_stop_rl.setEnabled(True)
            if self._launch_info is not None:
                self._launch_info["pid"] = self._rl_proc.pid
            self._rl_reader_thread = threading.Thread(
                target=self._read_rl_stdout, name="PULSE-RLStdoutReader", daemon=True
            )
            self._rl_reader_thread.start()
        except Exception as exc:
            QMessageBox.critical(self, "RL Launch Error", f"Failed to start RL process:\n{exc}")

    def _read_rl_stdout(self) -> None:
        proc = self._rl_proc
        if proc is None or proc.stdout is None:
            return
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("[PULSE_RL]"):
                json_part = line[len("[PULSE_RL]") :].strip()
                try:
                    payload = json.loads(json_part)
                    self.sig_rl_event.emit(payload)
                    continue
                except Exception:
                    pass
            self.sig_rl_log.emit(line)
        self.sig_rl_event.emit({"event": "process_exited", "pid": proc.pid})

    def _stop_rl_subprocess(self) -> None:
        proc = self._rl_proc
        self._rl_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self.btn_start_rl.setEnabled(True)
        self.btn_stop_rl.setEnabled(False)

    def _toggle_worker_pause(self) -> None:
        if self.worker is None:
            return
        st = self.worker.status
        if st["phase"] == "paused":
            self.worker.resume()
            self.btn_pause_resume.setText("⏸ Pause Sim")
        else:
            self.worker.pause()
            self.btn_pause_resume.setText("▶ Resume Sim")

    def _reset_worker_episode(self) -> None:
        if self.worker is None:
            return
        self.worker.reset()
        if self._rl_proc is None:
            self._active_macro_csv = None  # back to live per-tick energy view
        self._clear_telemetry_buffers()
        self._append_log_line("[Worker] Simulation episode reset.")

    # =========================================================================
    #                        TELEMETRY & PLOT UPDATES
    # =========================================================================

    def _clear_telemetry_buffers(self) -> None:
        self._hist_time.clear()
        self._hist_err.clear()
        self._hist_power.clear()
        self._hist_ref_uwb_power.clear()
        self._hist_ref_imu_power.clear()
        self._hist_period.clear()
        self._hist_imu_pct.clear()
        self._hist_cum_energy_mJ.clear()
        self._hist_ref_uwb_energy_mJ.clear()
        self._hist_ref_imu_energy_mJ.clear()
        self._gt_trail_x.clear()
        self._gt_trail_y.clear()
        self._est_trail_x.clear()
        self._est_trail_y.clear()

    def _poll_worker_state(self) -> None:
        if self.worker is None:
            return
        frame = getattr(self.worker, "_last_frame", None)
        if not isinstance(frame, dict):
            return
        agents = frame.get("agents") or []
        if not agents:
            return
        if not self.chk_render_plots.isChecked():
            return  # headless mode: no redraws; training + CSV logging run unaffected

        ag = agents[0]
        sim_time = float(frame.get("sim_time", 0.0))
        if self._hist_time and sim_time <= self._hist_time[-1]:
            if sim_time < self._hist_time[-1] - 0.1:
                # Episode reset occurred
                self._clear_telemetry_buffers()
            else:
                return

        err = float(ag.get("error") or 0.0)
        energy = ag.get("energy") or {}
        power_mw = float(energy.get("total_power_mW") or 0.0)
        ref_uwb_pwr = float(energy.get("ref_uwb_imu_power_mW") or max(power_mw, 25.0))
        ref_imu_pwr = float(energy.get("ref_imu_only_power_mW") or 19.8)

        # Cumulative total energy in milli-Joules (mJ)
        cum_agent_mj = float(energy.get("cumulative_energy_uJ") or 0.0) / 1000.0
        cum_ref_uwb_mj = float(energy.get("ref_uwb_imu_cumulative_uJ") or 0.0) / 1000.0
        cum_ref_imu_mj = float(energy.get("ref_imu_only_cumulative_uJ") or 0.0) / 1000.0

        f_extra = ag.get("filter_extra") or {}
        dc = ag.get("duty_cycle") or {}
        obs = ag.get("observation") or {}

        period = float(
            f_extra.get(
                "duty_cycle_period",
                dc.get("duty_cycle_period", f_extra.get("cycle_length", 6.0)),
            )
            or 6.0
        )
        imu_pct = float(
            f_extra.get("imu_only_percentage", dc.get("imu_only_percentage", 0.5))
            if f_extra.get("imu_only_percentage", dc.get("imu_only_percentage", None))
            is not None
            else 0.5
        )
        uwb_open = bool(
            energy.get("uwb_window_open", f_extra.get("uwb_window_open", True))
        )
        cov_trace = float(f_extra.get("pos_cov_trace") or 0.0)

        self._hist_time.append(sim_time)
        self._hist_err.append(err)
        self._hist_power.append(power_mw)
        self._hist_ref_uwb_power.append(ref_uwb_pwr)
        self._hist_ref_imu_power.append(ref_imu_pwr)
        self._hist_period.append(period)
        self._hist_imu_pct.append(imu_pct * 10.0)  # Scaled x10 for joint plot readability

        self._hist_cum_energy_mJ.append(cum_agent_mj)
        self._hist_ref_uwb_energy_mJ.append(cum_ref_uwb_mj)
        self._hist_ref_imu_energy_mJ.append(cum_ref_imu_mj)

        # Update top status badges
        if uwb_open:
            self.lbl_mode_badge.setText("🟢 FUSION [UWB + IMU]")
            self.lbl_mode_badge.setStyleSheet(
                f"background-color: #1f4620; color: {COLORS['success']}; "
                "padding: 3px 10px; border-radius: 3px;"
            )
        else:
            self.lbl_mode_badge.setText("🟠 DEAD RECKONING [IMU-ONLY]")
            self.lbl_mode_badge.setStyleSheet(
                "background-color: #4d3319; color: #ce9178; "
                "padding: 3px 10px; border-radius: 3px;"
            )

        self.lbl_schedule_badge.setText(
            f"DUTY_CYCLE_PERIOD: {period:.2f} s  |  "
            f"IMU_ONLY_PORCENTAGE: {imu_pct:.2f} ({imu_pct * 100:.0f}%)"
        )

        # Update mini cards using exact reference UWB+IMU baseline
        self.lbl_card_err[1].setText(f"{err:.3f} m")
        self.lbl_card_power[1].setText(f"{power_mw:.2f} mW")
        if cum_ref_uwb_mj > 1e-6:
            saved_pct = max(0.0, (1.0 - cum_agent_mj / cum_ref_uwb_mj) * 100.0)
            saved_mj = max(0.0, cum_ref_uwb_mj - cum_agent_mj)
        else:
            mean_pwr = float(np.mean(self._hist_power)) if self._hist_power else power_mw
            saved_pct = max(0.0, (1.0 - mean_pwr / max(ref_uwb_pwr, 1.0)) * 100.0)
            saved_mj = 0.0
        self.lbl_card_saved[1].setText(f"{saved_pct:.1f} %")
        self.lbl_card_cov[1].setText(f"{cov_trace:.3f}")

        # Update Total Energy Plot Title with live savings summary
        if self._active_macro_csv is None:
            self.plot_total_energy.setTitle(
                f"1. Total Energy (mJ) — Saved: {saved_mj:.1f} mJ ({saved_pct:.1f}% vs UWB+IMU Always)"
            )

        # Update Live IMU & UWB Measurements Panel
        imu_data = ag.get("imu_data") or obs.get("imu_data") or {}
        acc = imu_data.get("acceleration") or [0.0, 0.0, 0.0]
        gyro = imu_data.get("angular_velocity") or [0.0, 0.0, 0.0]
        yaw_rad = float(imu_data.get("yaw", f_extra.get("yaw", 0.0)) or 0.0)
        yaw_deg = float(np.degrees(yaw_rad))
        zupt = bool(imu_data.get("zupt_triggered", f_extra.get("zupt_triggered", False)))
        if len(acc) >= 3 and len(gyro) >= 3:
            self.lbl_imu_meas.setText(
                f"IMU: Acc=({float(acc[0]):+5.2f}, {float(acc[1]):+5.2f}, {float(acc[2]):+5.2f}) m/s² | "
                f"Gyro=({float(gyro[0]):+5.2f}, {float(gyro[1]):+5.2f}, {float(gyro[2]):+5.2f}) rad/s | "
                f"Yaw={yaw_deg:+6.1f}° {'[ZUPT]' if zupt else ''}"
            )

        raw_records = ag.get("measurements") or []
        los_map: Dict[str, bool] = {}
        uwb_parts: List[str] = []
        if isinstance(raw_records, list) and raw_records:
            for rec in raw_records:
                if not isinstance(rec, dict):
                    continue
                aid = str(rec.get("anchor_id", ""))
                dist = float(rec.get("distance", 0.0))
                is_los = bool(rec.get("is_los", True))
                los_map[aid] = is_los
                tag_str = "LOS" if is_los else "NLOS"
                uwb_parts.append(f"{aid}: {dist:.2f}m [{tag_str}]")
        elif isinstance(obs.get("measurements"), dict):
            m_dict = obs.get("measurements") or {}
            l_dict = obs.get("los") or {}
            for aid, dist in m_dict.items():
                is_los = bool(l_dict.get(aid, True))
                los_map[str(aid)] = is_los
                tag_str = "LOS" if is_los else "NLOS"
                uwb_parts.append(f"{aid}: {float(dist):.2f}m [{tag_str}]")

        if uwb_parts:
            gate_str = "ACTIVE (UWB+IMU)" if uwb_open else "GATED (IMU-ONLY)"
            self.lbl_uwb_meas.setText(f"UWB [{gate_str}]: " + "  |  ".join(uwb_parts))

        # Update 2D Map if enabled
        if self.chk_render_map.isChecked():
            gt = ag.get("true_position")
            est = ag.get("estimated_position") or ag.get("estimate")
            gx = gy = None
            if gt and len(gt) >= 2:
                gx, gy = float(gt[0]), float(gt[1])
                self._gt_trail_x.append(gx)
                self._gt_trail_y.append(gy)
                self.curve_gt_trail.setData(list(self._gt_trail_x), list(self._gt_trail_y))
                self.scatter_gt_tag.setData([gx], [gy])
            if est and len(est) >= 2:
                ex, ey = float(est[0]), float(est[1])
                self._est_trail_x.append(ex)
                self._est_trail_y.append(ey)
                self.curve_est_trail.setData(list(self._est_trail_x), list(self._est_trail_y))
                self.scatter_est_tag.setData([ex], [ey])

            # Update Anchor LOS/NLOS colors (Green = LOS, Red = NLOS) & Measurement Lines
            show_lines = self.chk_show_lines.isChecked()
            for aid, vis in self._anchor_visuals.items():
                is_los = los_map.get(aid, True)
                color = pg.mkColor("#00ff00") if is_los else pg.mkColor("#ff0000")
                vis["point"].setBrush(color)
                vis["point"].setPen(pg.mkPen(color, width=2))

                line = self._measurement_lines.get(aid)
                if line is not None:
                    if show_lines and gx is not None and gy is not None:
                        pen_color = "w" if is_los else "r"
                        style = Qt.DashLine if uwb_open else Qt.DotLine
                        line.setPen(pg.mkPen(pen_color, width=1, style=style))
                        line.setData([vis["x"], gx], [vis["y"], gy])
                        line.setVisible(True)
                    else:
                        line.setVisible(False)

        # Update Tab 1 & Tab 2 telemetry curves
        t_list = list(self._hist_time)
        self.curve_error.setData(t_list, list(self._hist_err))
        self.curve_power.setData(t_list, list(self._hist_power))
        self.curve_period.setData(t_list, list(self._hist_period))
        self.curve_imu_pct.setData(t_list, list(self._hist_imu_pct))

        if self._active_macro_csv is None:
            self.curve_energy_ref_uwb.setData(t_list, list(self._hist_ref_uwb_energy_mJ))
            self.curve_energy_agent.setData(t_list, list(self._hist_cum_energy_mJ))
            self.curve_energy_ref_imu.setData(t_list, list(self._hist_ref_imu_energy_mJ))

        # Support external TCP scripts that piggyback rewards directly on AIGymServer
        if self._rl_proc is None and frame.get("reward_cumulative") is not None:
            ext_cum = float(frame["reward_cumulative"])
            ext_step = float(frame.get("reward_step") or 0.0)
            if not self._hist_cum_reward or abs(ext_cum - self._hist_cum_reward[-1]) > 1e-6:
                idx = (self._hist_macro_idx[-1] + 1) if self._hist_macro_idx else 1
                self._hist_macro_idx.append(idx)
                self._hist_reward.append(ext_step)
                self._hist_cum_reward.append(ext_cum)
                self._running_total_reward += ext_step
                self._hist_total_cum_reward.append(self._running_total_reward)
                m_list = list(self._hist_macro_idx)
                self.curve_reward.setData(m_list, list(self._hist_reward))

    def _on_rl_event(self, payload: Dict[str, Any]) -> None:
        ev = payload.get("event")
        if ev == "run_started":
            r_form = payload.get("reward_type", "v3_gated_context")
            self._append_log_line(f"[RL Started] Run '{payload.get('run_name')}' | Reward Formulation: {r_form}")
        elif ev == "macro_step":
            ep = payload.get("episode")
            if ep is not None and ep != self._current_rl_episode:
                self._current_rl_episode = ep
                self._running_ep_reward = 0.0

            idx = (self._hist_macro_idx[-1] + 1) if self._hist_macro_idx else 1
            rew = float(payload.get("reward", 0.0))
            self._running_ep_reward += rew
            self._running_total_reward += rew
            cum_ep_rew = float(payload.get("cumulative_reward", self._running_ep_reward))

            self._hist_macro_idx.append(idx)
            self._hist_reward.append(rew)
            self._hist_cum_reward.append(cum_ep_rew)
            self._hist_total_cum_reward.append(self._running_total_reward)

            m_list = list(self._hist_macro_idx)
            if self.chk_render_plots.isChecked():
                self.curve_reward.setData(m_list, list(self._hist_reward))
            self._refresh_cumulative_plots(force=False)

            rmse_str = (
                f", RMSE={payload.get('rmse_error_m'):.3f}m"
                if payload.get("rmse_error_m") is not None
                else ""
            )
            gate_str = (
                f", Gate={payload.get('acc_gate'):.2f}"
                if payload.get("acc_gate") is not None
                else ""
            )
            stag_str = (
                f", Stag={payload.get('reward_stagnation'):+.2f}"
                if payload.get("reward_stagnation") is not None and abs(float(payload.get("reward_stagnation"))) > 1e-4
                else ""
            )
            self._append_log_line(
                f"[Ep {payload.get('episode')} | Step {payload.get('macro_step')}] "
                f"Period={payload.get('duty_cycle_period'):.2f}s, "
                f"IMU_ONLY={payload.get('imu_only_percentage'):.2f} | "
                f"Err={payload.get('mean_error_m'):.3f}m{rmse_str}{gate_str}{stag_str}, "
                f"Pwr={payload.get('mean_power_mW'):.2f}mW "
                f"(Saved {payload.get('power_saved_percent'):.1f}%) | "
                f"R={rew:+.3f} (Ep cum={cum_ep_rew:+.2f} | All-episodes cum="
                f"{float(payload.get('cumulative_reward_total', self._running_total_reward)):+.2f})"
            )
        elif ev == "episode_end":
            self._refresh_cumulative_plots(force=True)
            ep_rmse_str = (
                f" | RMSE={payload.get('rmse_error_m'):.3f}m"
                if payload.get("rmse_error_m") is not None
                else ""
            )
            self._append_log_line(
                f"=== Episode {payload.get('episode')} Summary: "
                f"Total Reward={payload.get('episode_reward'):+.2f} | "
                f"Mean Err={payload.get('mean_error_m'):.3f}m{ep_rmse_str} | "
                f"Mean Power Saved={payload.get('mean_power_saved_percent'):.1f}% | "
                f"Avg Schedule=({payload.get('mean_period_s'):.2f}s, "
                f"{payload.get('mean_imu_only_pct'):.2f}) ==="
            )
        elif ev == "process_exited":
            if (
                self._launch_info is not None
                and payload.get("pid") not in (None, self._launch_info.get("pid"))
            ):
                return  # stale exit event from a previously stopped process
            self.btn_start_rl.setEnabled(True)
            self.btn_stop_rl.setEnabled(False)
            self._append_log_line("[RL Process] Finished.")
            self._offer_save_trained_model()

    def _append_log_line(self, text: str) -> None:
        self.txt_log.appendPlainText(text)

    # =========================================================================
    #                 SAVE FINAL TRAINED MODEL UNDER A CUSTOM NAME
    # =========================================================================

    def _refresh_cumulative_plots(self, force: bool = False) -> None:
        """
        Redraw the Tab-2 curves from the run's CSV file (the on-disk source of
        truth): cumulative reward across ALL episodes and total energy of the
        agent vs the two references, each from t = 0 to the latest simulated time.
        """
        path = self._active_macro_csv
        if not path or not self.chk_render_plots.isChecked():
            return
        now = time.time()
        if not force and now - self._last_plot_refresh < 0.5:
            return
        self._last_plot_refresh = now

        cols = (
            "sim_time_total_s",
            "cumulative_reward_total",
            "cumulative_reward_episode",
            "energy_agent_total_mJ",
            "energy_ref_uwb_total_mJ",
            "energy_ref_imu_total_mJ",
        )
        data: Dict[str, List[float]] = {c: [] for c in cols}
        try:
            with open(path, "r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    try:
                        vals = [float(row[c]) for c in cols]
                    except (KeyError, TypeError, ValueError):
                        continue  # header-only / partially written row
                    for c, v in zip(cols, vals):
                        data[c].append(v)
        except OSError:
            return

        n = len(data[cols[0]])
        if n == 0:
            return
        arrs = {c: np.asarray(v, dtype=float) for c, v in data.items()}
        if n > 3000:  # decimate for display only; the CSV keeps every row
            idx = np.unique(np.linspace(0, n - 1, 3000).astype(int))
            arrs = {c: a[idx] for c, a in arrs.items()}

        def with_origin(a: np.ndarray) -> np.ndarray:
            return np.concatenate(([0.0], a))

        t = with_origin(arrs["sim_time_total_s"])
        self.curve_cum_reward.setData(t, with_origin(arrs["cumulative_reward_total"]))
        self.curve_total_cum_reward.setData(t, with_origin(arrs["cumulative_reward_episode"]))
        self.curve_energy_agent.setData(t, with_origin(arrs["energy_agent_total_mJ"]))
        self.curve_energy_ref_uwb.setData(t, with_origin(arrs["energy_ref_uwb_total_mJ"]))
        self.curve_energy_ref_imu.setData(t, with_origin(arrs["energy_ref_imu_total_mJ"]))

        e_agent = float(arrs["energy_agent_total_mJ"][-1])
        e_uwb = float(arrs["energy_ref_uwb_total_mJ"][-1])
        saved = max(0.0, e_uwb - e_agent)
        pct = (saved / e_uwb * 100.0) if e_uwb > 1e-9 else 0.0
        self.plot_total_energy.setTitle(
            f"1. Total Energy (mJ) — Saved {saved:.0f} mJ ({pct:.1f}% vs UWB+IMU Always)"
        )
        self.plot_cum_reward.setTitle(
            f"2. Cumulative Reward (all episodes) = {float(arrs['cumulative_reward_total'][-1]):+.2f}"
        )

    @staticmethod
    def _effective_action_mode(base_agent: str, requested: str) -> str:
        """Mirror ``pulse_rl.train``: fall back if the agent lacks the requested mode."""
        try:
            cls = get_agent_class(base_agent)
        except KeyError:
            return requested
        if requested == "continuous" and not getattr(cls, "SUPPORTS_CONTINUOUS", True):
            return "discrete"
        if requested == "discrete" and not getattr(cls, "SUPPORTS_DISCRETE", True):
            return "continuous"
        return requested

    def _load_saved_models_registry(self) -> None:
        self._saved_models = {}
        try:
            if SAVED_MODELS_REGISTRY.is_file():
                data = json.loads(SAVED_MODELS_REGISTRY.read_text(encoding="utf-8"))
                for name, entry in (data or {}).items():
                    if (
                        isinstance(entry, dict)
                        and entry.get("base_agent")
                        and os.path.isfile(str(entry.get("path", "")))
                    ):
                        self._saved_models[str(name)] = entry
        except Exception:
            self._saved_models = {}

    def _write_saved_models_registry(self) -> None:
        SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        SAVED_MODELS_REGISTRY.write_text(
            json.dumps(self._saved_models, indent=2), encoding="utf-8"
        )

    def _offer_save_trained_model(self) -> None:
        """After a training session ends, let the user name & save the final model."""
        info = self._launch_info
        if not info or info.get("prompted") or info.get("eval_only"):
            return
        info["prompted"] = True

        latest = Path(info["save_dir"]) / f"{info['base_agent'].lower()}_latest.pt"
        if not latest.is_file() or latest.stat().st_mtime < float(info["t0"]) - 1.0:
            self._append_log_line(
                "[Save Model] No trained weights were produced in this session; nothing to save."
            )
            return

        reserved = {n.lower() for n in list_registered_agents()} | {"external tcp script"}
        default_name = f"{info['base_agent']}_{datetime.now().strftime('%Y%m%d_%H%M')}"
        prompt = "Training session finished.\nName for the final trained model (leave Cancel to skip):"

        while True:
            name, ok = QInputDialog.getText(
                self, "Save Trained Model", prompt, text=default_name
            )
            if not ok:
                self._append_log_line(
                    f"[Save Model] Skipped. Latest weights remain at: {latest}"
                )
                return
            name = name.strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\- ]{0,63}", name):
                prompt = "Invalid name. Use letters, digits, space, _ - . (max 64 chars):"
                default_name = name
                continue
            if name.lower() in reserved:
                prompt = f"'{name}' is a built-in architecture name. Choose another name:"
                default_name = name
                continue
            if name in self._saved_models:
                answer = QMessageBox.question(
                    self,
                    "Overwrite Model",
                    f"A saved model named '{name}' already exists. Overwrite it?",
                )
                if answer != QMessageBox.Yes:
                    prompt = "Choose a different name:"
                    default_name = name
                    continue
            break

        try:
            SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            safe_file = re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)
            dest = SAVED_MODELS_DIR / f"{safe_file}.pt"
            shutil.copy2(latest, dest)
        except Exception as exc:
            QMessageBox.critical(self, "Save Model Error", f"Could not save model:\n{exc}")
            return

        self._saved_models[name] = {
            "base_agent": info["base_agent"],
            "action_mode": info["action_mode"],
            "path": str(dest),
            "run_name": info.get("run_name", ""),
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        self._write_saved_models_registry()

        if self.combo_agent.findText(name) < 0:
            ext_idx = self.combo_agent.findText("External TCP Script")
            self.combo_agent.insertItem(
                ext_idx if ext_idx >= 0 else self.combo_agent.count(), name
            )
        self.combo_agent.setCurrentIndex(self.combo_agent.findText(name))
        self._append_log_line(
            f"[Save Model] '{name}' saved to {dest} and added to RL Architecture list "
            f"(base: {info['base_agent']}, {info['action_mode']})."
        )

    # =========================================================================
    #                              WINDOW CLOSE
    # =========================================================================

    def closeEvent(self, event) -> None:
        self._ui_timer.stop()
        self._stop_rl_subprocess()
        self._stop_worker()
        if hasattr(self.main_app, "ai_data_btn") and self.main_app.ai_data_btn is not None:
            try:
                self.main_app.ai_data_btn.blockSignals(True)
                self.main_app.ai_data_btn.setChecked(False)
                self.main_app.ai_data_btn.blockSignals(False)
            except RuntimeError:
                pass
        super().closeEvent(event)
