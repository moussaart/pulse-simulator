"""Qt-free serialization and cloning helpers for map, channel, NLOS, and energy state.

Allows the Main Simulation Window (`LocalizationApp`) to hand an isolated,
JSON-serializable snapshot to the AI Training Window, `AITrainingEngine`, and
`TrainingWorker` subprocesses without sharing mutable references or importing Qt.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.core.uwb.channel_model import ChannelConditions
from src.core.uwb.energy_model import EnergyConfig
from src.core.uwb.Nlos_zones import MovingNLOSZone, NLOSZone, PolygonNLOSZone
from src.core.uwb.uwb_devices import Anchor, Position
from src.core.uwb.uwb_types import PathLossParams, SVModelParams, UWBParameters

__all__ = [
    "DEFAULT_TRAINING_ALGORITHM",
    "build_anchors_from_data",
    "build_channel_from_data",
    "build_energy_config_from_data",
    "clone_channel_conditions",
    "extract_snapshot_from_app",
    "serialize_anchors_list",
    "serialize_channel_conditions",
    "serialize_energy_config",
    "serialize_nlos_zones_list",
]

DEFAULT_TRAINING_ALGORITHM = "Duty-Cycled UWB-IMU NA-AEKF v2"


def serialize_anchors_list(anchors: Sequence[Any]) -> List[Dict[str, Any]]:
    """Serialize a sequence of Anchor objects to JSON-safe dicts."""
    result: List[Dict[str, Any]] = []
    for idx, anchor in enumerate(anchors or ()):
        pos = getattr(anchor, "position", None)
        x = float(getattr(pos, "x", 0.0))
        y = float(getattr(pos, "y", 0.0))
        z = float(getattr(pos, "z", 0.0))
        aid = str(getattr(anchor, "id", f"A{idx + 1}"))
        result.append({"id": aid, "x": x, "y": y, "z": z})
    return result


def build_anchors_from_data(anchors_data: Sequence[Dict[str, Any]]) -> List[Anchor]:
    """Reconstruct independent Anchor instances from serialized dicts."""
    anchors: List[Anchor] = []
    for idx, item in enumerate(anchors_data or ()):
        pos = Position(
            float(item.get("x", 0.0)),
            float(item.get("y", 0.0)),
            float(item.get("z", 0.0)),
        )
        anchor = Anchor(pos)
        anchor.id = str(item.get("id", f"A{idx + 1}"))
        anchors.append(anchor)
    return anchors


def _serialize_sv_params(sv: Optional[SVModelParams]) -> Optional[Dict[str, Any]]:
    if sv is None:
        return None
    return {
        "cluster_arrival_rate": float(getattr(sv, "cluster_arrival_rate", 2.0)),
        "ray_arrival_rate": float(getattr(sv, "ray_arrival_rate", 0.5)),
        "cluster_decay": float(getattr(sv, "cluster_decay", 60e-9)),
        "ray_decay": float(getattr(sv, "ray_decay", 20e-9)),
        "path_loss_exponent": float(getattr(sv, "path_loss_exponent", 2.0)),
        "shadow_fading_std": float(getattr(sv, "shadow_fading_std", 3.0)),
    }


def _build_sv_params(data: Optional[Dict[str, Any]], fallback: SVModelParams) -> SVModelParams:
    if not data or not isinstance(data, dict):
        return deepcopy(fallback)
    return SVModelParams(
        cluster_arrival_rate=float(data.get("cluster_arrival_rate", fallback.cluster_arrival_rate)),
        ray_arrival_rate=float(data.get("ray_arrival_rate", fallback.ray_arrival_rate)),
        cluster_decay=float(data.get("cluster_decay", fallback.cluster_decay)),
        ray_decay=float(data.get("ray_decay", fallback.ray_decay)),
        path_loss_exponent=float(data.get("path_loss_exponent", fallback.path_loss_exponent)),
        shadow_fading_std=float(data.get("shadow_fading_std", fallback.shadow_fading_std)),
    )


def _normalize_color(color: Any, fallback: Tuple[int, int, int] = (255, 0, 0)) -> List[int]:
    if isinstance(color, (list, tuple)) and len(color) >= 3:
        try:
            return [int(color[0]), int(color[1]), int(color[2])]
        except (TypeError, ValueError):
            pass
    if isinstance(color, str):
        c = color.strip().lower()
        if c == "green":
            return [0, 255, 0]
        if c == "orange":
            return [255, 165, 0]
        if c == "yellow":
            return [255, 255, 0]
        if c == "blue":
            return [0, 128, 255]
    return list(fallback)


def serialize_nlos_zones_list(
    channel: Any,
    zone_colors: Optional[Sequence[Tuple[Any, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Serialize all static and moving NLOS zones from a channel or zone_colors list."""
    color_lookup: Dict[int, List[int]] = {}
    if zone_colors:
        for zone_obj, color in zone_colors:
            color_lookup[id(zone_obj)] = _normalize_color(color)

    zones_to_process: List[Tuple[Any, List[int]]] = []
    seen_ids = set()

    if zone_colors:
        for zone_obj, color in zone_colors:
            seen_ids.add(id(zone_obj))
            zones_to_process.append((zone_obj, _normalize_color(color)))

    if channel is not None:
        if isinstance(channel, (list, tuple)):
            for z in channel:
                if id(z) not in seen_ids:
                    seen_ids.add(id(z))
                    default_color = (255, 165, 0) if isinstance(z, MovingNLOSZone) else (255, 0, 0)
                    zones_to_process.append((z, color_lookup.get(id(z), list(default_color))))
        else:
            for z in getattr(channel, "nlos_zones", ()) or ():
                if id(z) not in seen_ids:
                    seen_ids.add(id(z))
                    zones_to_process.append((z, color_lookup.get(id(z), [255, 0, 0])))
            for z in getattr(channel, "moving_nlos_zones", ()) or ():
                if id(z) not in seen_ids:
                    seen_ids.add(id(z))
                    zones_to_process.append((z, color_lookup.get(id(z), [255, 165, 0])))

    serialized: List[Dict[str, Any]] = []
    for zone, color in zones_to_process:
        pl = getattr(zone, "path_loss_params", PathLossParams())
        params: Dict[str, Any] = {
            "path_loss_exponent": float(getattr(pl, "path_loss_exponent", 2.5)),
            "shadow_fading_std": float(getattr(pl, "shadow_fading_std", 4.0)),
            "frequency_decay_factor": float(getattr(pl, "frequency_decay_factor", 1.0)),
            "error_bias": float(getattr(zone, "error_bias", 0.05)),
            "noise_factor": float(getattr(zone, "noise_factor", 1.5)),
            "rms_delay_spread": float(getattr(zone, "rms_delay_spread", 15e-9)),
        }
        sv = getattr(zone, "sv_params", None)
        if sv is not None:
            params["sv_params"] = _serialize_sv_params(sv)

        if isinstance(zone, MovingNLOSZone):
            corners = []
            if hasattr(zone, "get_corners"):
                try:
                    corners = [[float(pt[0]), float(pt[1])] for pt in zone.get_corners()]
                except Exception:
                    corners = []
            serialized.append({
                "type": "moving",
                "initial_pos": list(zone.initial_pos),
                "final_pos": list(zone.final_pos),
                "shape_type": str(zone.shape_type),
                "speed": float(zone.speed),
                "rotation_speed": float(getattr(zone, "rotation_speed", 0.5)),
                "size": float(getattr(zone, "size", 1.0)),
                "width": float(getattr(zone, "width", 1.0)),
                "height": float(getattr(zone, "height", 1.0)),
                "points": corners,
                "color": color,
                "parameters": params,
            })
        elif isinstance(zone, NLOSZone):
            serialized.append({
                "type": "rectangle",
                "x1": float(zone.x1),
                "y1": float(zone.y1),
                "x2": float(zone.x2),
                "y2": float(zone.y2),
                "color": color,
                "parameters": params,
            })
        elif isinstance(zone, PolygonNLOSZone):
            serialized.append({
                "type": "polygon",
                "points": [[float(pt[0]), float(pt[1])] for pt in zone.points],
                "color": color,
                "parameters": params,
            })
    return serialized


def serialize_channel_conditions(channel: Any) -> Dict[str, Any]:
    """Serialize UWBChannelModel / ChannelConditions settings into a JSON dict."""
    if channel is None:
        channel = ChannelConditions()
    uwb: UWBParameters = getattr(channel, "uwb_params", UWBParameters())
    los_pl: PathLossParams = getattr(channel, "los_path_loss_params", PathLossParams())
    return {
        "uwb_params": {
            "center_frequency": float(getattr(uwb, "center_frequency", 6.5e9)),
            "bandwidth": float(getattr(uwb, "bandwidth", 500e6)),
            "tx_power_dbm": float(getattr(uwb, "tx_power_dbm", -41.3)),
            "tx_antenna_gain_dbi": float(getattr(uwb, "tx_antenna_gain_dbi", 0.0)),
            "rx_antenna_gain_dbi": float(getattr(uwb, "rx_antenna_gain_dbi", 0.0)),
            "noise_figure_db": float(getattr(uwb, "noise_figure_db", 6.0)),
            "fixed_noise_std": float(getattr(uwb, "fixed_noise_std", 0.05)),
            "noise_model": str(getattr(uwb, "noise_model", "Hybrid (Signal + Fixed)")),
        },
        "los_path_loss_params": {
            "path_loss_exponent": float(getattr(los_pl, "path_loss_exponent", 2.0)),
            "reference_distance": float(getattr(los_pl, "reference_distance", 1.0)),
            "reference_loss_db": float(getattr(los_pl, "reference_loss_db", -43.9)),
            "shadow_fading_std": float(getattr(los_pl, "shadow_fading_std", 3.0)),
            "frequency_decay_factor": float(getattr(los_pl, "frequency_decay_factor", 1.0)),
        },
        "los_sv_params": _serialize_sv_params(getattr(channel, "los_sv_params", None)),
        "nlos_sv_params": _serialize_sv_params(getattr(channel, "nlos_sv_params", None)),
        "detection_threshold_factor": float(getattr(channel, "detection_threshold_factor", 0.1)),
    }


def build_channel_from_data(
    channel_data: Optional[Dict[str, Any]] = None,
    nlos_zones_data: Optional[Sequence[Dict[str, Any]]] = None,
) -> ChannelConditions:
    """Reconstruct a fresh, isolated ChannelConditions instance with all NLOS zones."""
    channel = ChannelConditions()
    if channel_data and isinstance(channel_data, dict):
        uwb_raw = channel_data.get("uwb_params") or {}
        if isinstance(uwb_raw, dict):
            uwb = channel.uwb_params
            for k in (
                "center_frequency",
                "bandwidth",
                "tx_power_dbm",
                "tx_antenna_gain_dbi",
                "rx_antenna_gain_dbi",
                "noise_figure_db",
                "fixed_noise_std",
            ):
                if k in uwb_raw:
                    setattr(uwb, k, float(uwb_raw[k]))
            if "noise_model" in uwb_raw:
                uwb.noise_model = str(uwb_raw["noise_model"])
            channel.update_uwb_parameters(uwb)

        pl_raw = channel_data.get("los_path_loss_params") or {}
        if isinstance(pl_raw, dict):
            pl = PathLossParams(
                path_loss_exponent=float(pl_raw.get("path_loss_exponent", 2.0)),
                reference_distance=float(pl_raw.get("reference_distance", 1.0)),
                reference_loss_db=float(pl_raw.get("reference_loss_db", -43.9)),
                shadow_fading_std=float(pl_raw.get("shadow_fading_std", 3.0)),
                frequency_decay_factor=float(pl_raw.get("frequency_decay_factor", 1.0)),
            )
            channel.update_path_loss_parameters(pl)

        if channel_data.get("los_sv_params"):
            channel.los_sv_params = _build_sv_params(
                channel_data["los_sv_params"], channel.los_sv_params
            )
            channel.current_sv_params = channel.los_sv_params
        if channel_data.get("nlos_sv_params"):
            channel.nlos_sv_params = _build_sv_params(
                channel_data["nlos_sv_params"], channel.nlos_sv_params
            )
        if "detection_threshold_factor" in channel_data:
            channel.detection_threshold_factor = float(channel_data["detection_threshold_factor"])

    for zone_data in nlos_zones_data or ():
        if not isinstance(zone_data, dict):
            continue
        ztype = str(zone_data.get("type", "rectangle"))
        p = zone_data.get("parameters") or {}
        pl_params = PathLossParams(
            path_loss_exponent=float(p.get("path_loss_exponent", 2.5)),
            shadow_fading_std=float(p.get("shadow_fading_std", 4.0)),
            frequency_decay_factor=float(p.get("frequency_decay_factor", 1.0)),
        )
        sv_params = None
        if p.get("sv_params"):
            sv_params = _build_sv_params(p["sv_params"], channel.nlos_sv_params)
        rms_delay = float(p.get("rms_delay_spread", 15e-9))
        err_bias = float(p.get("error_bias", 0.05))
        noise_fac = float(p.get("noise_factor", 1.5))

        if ztype == "moving":
            zone = MovingNLOSZone(
                initial_position=tuple(zone_data.get("initial_pos", (0.0, 0.0))),
                final_position=tuple(zone_data.get("final_pos", (2.0, 2.0))),
                shape_type=str(zone_data.get("shape_type", "circle")),
                speed=float(zone_data.get("speed", 1.0)),
                error_bias=err_bias,
                noise_factor=noise_fac,
                path_loss_params=pl_params,
                sv_params=sv_params,
                rms_delay_spread=rms_delay,
                width=float(zone_data.get("width", 1.0)),
                height=float(zone_data.get("height", 1.0)),
                size=float(zone_data.get("size", 1.0)),
                rotation_speed=float(zone_data.get("rotation_speed", 0.5)),
            )
            channel.moving_nlos_zones.append(zone)
        elif ztype == "polygon":
            pts = [(float(pt[0]), float(pt[1])) for pt in zone_data.get("points", ())]
            if len(pts) >= 3:
                zone = PolygonNLOSZone(
                    points=pts,
                    error_bias=err_bias,
                    noise_factor=noise_fac,
                    path_loss_params=pl_params,
                    sv_params=sv_params,
                    rms_delay_spread=rms_delay,
                )
                channel.nlos_zones.append(zone)
        else:
            zone = NLOSZone(
                float(zone_data.get("x1", 0.0)),
                float(zone_data.get("y1", 0.0)),
                float(zone_data.get("x2", 1.0)),
                float(zone_data.get("y2", 1.0)),
                error_bias=err_bias,
                noise_factor=noise_fac,
                path_loss_params=pl_params,
                sv_params=sv_params,
                rms_delay_spread=rms_delay,
            )
            channel.nlos_zones.append(zone)

    return channel


def clone_channel_conditions(channel: Any) -> ChannelConditions:
    """Create a deep, independent clone of an existing ChannelConditions instance."""
    if channel is None:
        return ChannelConditions()
    ch_dict = serialize_channel_conditions(channel)
    zones_dict = serialize_nlos_zones_list(channel)
    return build_channel_from_data(ch_dict, zones_dict)


def serialize_energy_config(energy_config: Optional[EnergyConfig]) -> Dict[str, Any]:
    """Serialize an EnergyConfig to a plain JSON-safe dictionary."""
    cfg = energy_config or EnergyConfig()
    return asdict(cfg)


def build_energy_config_from_data(
    data: Optional[Dict[str, Any]],
    dt: Optional[float] = None,
) -> EnergyConfig:
    """Reconstruct EnergyConfig from a dict and optionally sync uwb_frequency_hz with dt."""
    cfg = EnergyConfig()
    if data and isinstance(data, dict):
        valid_fields = {f.name for f in EnergyConfig.__dataclass_fields__.values()}
        for k, v in data.items():
            if k in valid_fields and v is not None:
                setattr(cfg, k, v)
    if dt is not None and float(dt) > 0.0:
        cfg.uwb_frequency_hz = 1.0 / float(dt)
    return cfg


def extract_snapshot_from_app(app: Any) -> Dict[str, Any]:
    """Extract a complete, isolated training configuration snapshot from LocalizationApp."""
    dt = float(getattr(app, "dt", 0.005) or 0.005)
    try:
        ts_slider = getattr(app, "timestep_slider", None)
        if ts_slider is not None:
            val_ms = float(ts_slider.value())
            if val_ms > 0:
                dt = val_ms / 1000.0
    except Exception:
        pass

    movement_pattern = str(getattr(app, "movement_pattern", "Circular") or "Circular")
    try:
        pat_combo = getattr(app, "pattern_combo", None)
        if pat_combo is not None and pat_combo.currentText():
            movement_pattern = str(pat_combo.currentText())
    except Exception:
        pass

    movement_speed = float(getattr(app, "movement_speed", 1.0) or 1.0)
    try:
        spd_slider = getattr(app, "speed_slider", None)
        if spd_slider is not None:
            movement_speed = float(spd_slider.value()) / 10.0
    except Exception:
        pass

    exact_mode = bool(getattr(app, "exact_trajectory_mode", False))
    point = tuple(getattr(app, "point", (0.0, 0.0)) or (0.0, 0.0))

    tag = getattr(app, "tag", None)
    tag_pos = getattr(tag, "position", None)
    start_x = float(getattr(tag_pos, "x", 0.0)) if tag_pos is not None else 0.0
    start_y = float(getattr(tag_pos, "y", 0.0)) if tag_pos is not None else 0.0

    # Extract Planned Trajectory Path points directly from the Main Window plot or MotionController
    planned_path: List[List[float]] = []
    try:
        plot_items = getattr(app, "plot_items", None)
        if isinstance(plot_items, dict) and "trajectory_plan" in plot_items:
            x_data, y_data = plot_items["trajectory_plan"].getData()
            if x_data is not None and y_data is not None and len(x_data) > 0:
                planned_path = [[float(x), float(y)] for x, y in zip(x_data, y_data)]
    except Exception:
        pass

    if not planned_path and movement_pattern.startswith("Custom:"):
        try:
            from src.core.motion import MotionController
            traj_name = movement_pattern.split(":", 1)[1]
            pts = MotionController.load_custom_trajectory(traj_name)
            if pts:
                planned_path = [[float(p[0]), float(p[1])] for p in pts]
                if planned_path and planned_path[0] != planned_path[-1]:
                    planned_path.append(list(planned_path[0]))
        except Exception:
            pass

    anchors = serialize_anchors_list(getattr(app, "anchors", ()))
    channel = getattr(app, "channel_conditions", None)
    nlos_mgr = getattr(app, "nlos_manager", None)
    zone_colors = getattr(nlos_mgr, "zone_colors", None) if nlos_mgr is not None else None
    nlos_zones = serialize_nlos_zones_list(channel, zone_colors=zone_colors)
    channel_config = serialize_channel_conditions(channel)

    # Also capture human-readable UWB channel panel summary
    uwb_ui_summary: Dict[str, Any] = {}
    for attr_name, key in (
        ("channel_combo", "channel"),
        ("environment_combo", "environment"),
        ("noise_model_combo", "noise_model"),
    ):
        w = getattr(app, attr_name, None)
        if w is not None:
            try:
                uwb_ui_summary[key] = str(w.currentText())
            except Exception:
                pass

    energy_calc = getattr(app, "energy_calculator", None)
    energy_cfg_obj = getattr(energy_calc, "config", None) if energy_calc is not None else None
    energy_config = serialize_energy_config(energy_cfg_obj)
    if dt > 0:
        energy_config["uwb_frequency_hz"] = 1.0 / dt

    extra_dict = {
        "source_main_algorithm": str(getattr(app, "algorithm", "Trilateration")),
        "target_point": [float(point[0]), float(point[1])],
        "initial_position": [start_x, start_y],
        "planned_path": planned_path,
        "anchors": anchors,
        "nlos_zones": nlos_zones,
        "channel_config": channel_config,
        "channel": channel_config,
        "uwb_ui_summary": uwb_ui_summary,
        "energy_config": energy_config,
        "energy": energy_config,
        "k_steps": 200,
        "cycle_sync_k": False,
        "default_duty_cycle_period": 6.0,
        "default_imu_only_percentage": 0.5,
    }

    return {
        "algorithm": DEFAULT_TRAINING_ALGORITHM,
        "dt": dt,
        "movement_pattern": movement_pattern,
        "movement_speed": movement_speed,
        "measurement_source": "both",
        "num_agents": 1,
        "start_position": [start_x, start_y],
        "initial_position": [start_x, start_y],
        "target_point": [float(point[0]), float(point[1])],
        "planned_path": planned_path,
        "anchors": anchors,
        "nlos_zones": nlos_zones,
        "channel_config": channel_config,
        "channel": channel_config,
        "uwb_ui_summary": uwb_ui_summary,
        "energy_config": energy_config,
        "energy": energy_config,
        "imu_data_on": True,
        "exact_trajectory_mode": exact_mode,
        "metrics_window": 2000,
        "allow_gpu": True,
        "extra": extra_dict,
    }
